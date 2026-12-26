#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chord_vocab.hpp"
#include "npy_loader.hpp"

namespace chord_gpt::core {

struct StructuredDecodeConfig {
    float change_weight = 2.0f;
    float change_bias = 0.0f;
    float transition_weight = 0.2f;
    float melody_weight = 0.3f;
    float key_weight = 0.0f;
    float pooled_key_weight = 0.0f;
    int top_k = 6;
    float reattack_threshold = 0.7f;
};

struct StructuredPriors {
    // Shape [26, 12, 26] flattened row-major (8112 floats)
    std::vector<float> transition_prior;
    // Shape [84, 313] flattened row-major (26292 floats)
    std::vector<float> key_prior;

    bool has_transition() const { return transition_prior.size() == NUM_QUALITIES * 12 * NUM_QUALITIES; }
    bool has_key() const { return key_prior.size() == NUM_KEYS * TOTAL_CHORD_VOCAB; }

    float transition_at(int prev_q, int root_delta, int next_q) const {
        return transition_prior[(static_cast<std::size_t>(prev_q) * 12 + static_cast<std::size_t>(root_delta)) * NUM_QUALITIES +
                                static_cast<std::size_t>(next_q)];
    }

    float key_at(int key_idx, int chord_id) const {
        return key_prior[static_cast<std::size_t>(key_idx) * TOTAL_CHORD_VOCAB + static_cast<std::size_t>(chord_id)];
    }
};

inline StructuredPriors load_structured_priors(
    const std::filesystem::path& transition_path,
    const std::filesystem::path& key_path) {

    StructuredPriors priors;
    if (!transition_path.empty() && std::filesystem::exists(transition_path)) {
        auto arr = load_npy_f32(transition_path);
        if (arr.data.size() != NUM_QUALITIES * 12 * NUM_QUALITIES) {
            throw std::runtime_error("Unexpected transition_prior.npy size");
        }
        priors.transition_prior = std::move(arr.data);
    }
    if (!key_path.empty() && std::filesystem::exists(key_path)) {
        auto arr = load_npy_f32(key_path);
        if (arr.data.size() != NUM_KEYS * TOTAL_CHORD_VOCAB) {
            throw std::runtime_error("Unexpected key_prior.npy size");
        }
        priors.key_prior = std::move(arr.data);
    }
    return priors;
}

inline StructuredDecodeConfig load_decoder_config_json(const std::filesystem::path& path) {
    StructuredDecodeConfig cfg;
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open decoder.json: " + path.string());
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    auto parse_number = [&](const std::string& key, double& out) -> bool {
        const std::string needle = "\"" + key + "\"";
        const auto pos = text.find(needle);
        if (pos == std::string::npos) return false;
        const auto colon = text.find(':', pos + needle.size());
        if (colon == std::string::npos) return false;
        std::size_t p = colon + 1;
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
        char* end_ptr = nullptr;
        out = std::strtod(text.c_str() + p, &end_ptr);
        return end_ptr != text.c_str() + p;
    };

    double v = 0.0;
    if (parse_number("change_weight", v)) cfg.change_weight = static_cast<float>(v);
    if (parse_number("change_bias", v)) cfg.change_bias = static_cast<float>(v);
    if (parse_number("transition_weight", v)) cfg.transition_weight = static_cast<float>(v);
    if (parse_number("melody_weight", v)) cfg.melody_weight = static_cast<float>(v);
    if (parse_number("key_weight", v)) cfg.key_weight = static_cast<float>(v);
    if (parse_number("pooled_key_weight", v)) cfg.pooled_key_weight = static_cast<float>(v);
    if (parse_number("top_k", v)) cfg.top_k = static_cast<int>(std::llround(v));
    if (parse_number("reattack_threshold", v)) cfg.reattack_threshold = static_cast<float>(v);
    return cfg;
}

inline float logaddexpf_exact(float a, float b) {
    if (a == -std::numeric_limits<float>::infinity()) return b;
    if (b == -std::numeric_limits<float>::infinity()) return a;
    const float m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}

inline std::vector<float> log_softmax_2d(const float* logits, int T, int C) {
    std::vector<float> out(static_cast<std::size_t>(T) * static_cast<std::size_t>(C), 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* src = logits + static_cast<std::size_t>(t) * C;
        float* dst = out.data() + static_cast<std::size_t>(t) * C;
        float max_v = src[0];
        for (int c = 1; c < C; ++c) {
            if (src[c] > max_v) max_v = src[c];
        }
        double sum_exp = 0.0;
        for (int c = 0; c < C; ++c) {
            sum_exp += std::exp(static_cast<double>(src[c] - max_v));
        }
        const float lse = max_v + static_cast<float>(std::log(sum_exp));
        for (int c = 0; c < C; ++c) {
            dst[c] = src[c] - lse;
        }
    }
    return out;
}

inline std::vector<float> softmax_2d(const float* logits, int T, int C) {
    std::vector<float> out(static_cast<std::size_t>(T) * static_cast<std::size_t>(C), 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* src = logits + static_cast<std::size_t>(t) * C;
        float* dst = out.data() + static_cast<std::size_t>(t) * C;
        float max_v = src[0];
        for (int c = 1; c < C; ++c) {
            if (src[c] > max_v) max_v = src[c];
        }
        double sum_exp = 0.0;
        for (int c = 0; c < C; ++c) {
            const double e = std::exp(static_cast<double>(src[c] - max_v));
            dst[c] = static_cast<float>(e);
            sum_exp += e;
        }
        const float inv = static_cast<float>(1.0 / sum_exp);
        for (int c = 0; c < C; ++c) {
            dst[c] *= inv;
        }
    }
    return out;
}

inline std::vector<float> transition_matrix(
    const StructuredPriors* priors,
    const std::vector<int>& candidates) {

    const std::size_t n = candidates.size();
    std::vector<float> mat(n * n, 0.0f);
    if (!priors || !priors->has_transition()) {
        return mat;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const int a = candidates[i];
        if (a < 0 || a >= NUM_CHORD_CLASSES) continue;
        const int a_root = a / NUM_QUALITIES;
        const int a_qual = a % NUM_QUALITIES;
        for (std::size_t j = 0; j < n; ++j) {
            const int b = candidates[j];
            if (b < 0 || b >= NUM_CHORD_CLASSES) continue;
            const int b_root = b / NUM_QUALITIES;
            const int b_qual = b % NUM_QUALITIES;
            const int delta = mod12(b_root - a_root);
            mat[i * n + j] = priors->transition_at(a_qual, delta, b_qual);
        }
    }
    return mat;
}

// Exact C++20 port of harmonizer/structured_decode.py::viterbi_path.
inline std::vector<int> viterbi_path(
    const float* emissions,          // [T, C]
    int T,
    int C,
    const float* change_logits,      // [T] (already shifted by -log(3) if from structured model)
    const StructuredDecodeConfig& cfg = {},
    const StructuredPriors* priors = nullptr,
    const std::vector<uint8_t>* locked_mask = nullptr,
    const std::vector<int>* locked_chord_ids = nullptr) {

    if (T <= 0) {
        return {};
    }
    if ((locked_mask == nullptr) != (locked_chord_ids == nullptr)) {
        throw std::invalid_argument("locked_mask and locked_chord_ids must be provided together");
    }
    if (locked_mask != nullptr) {
        if (static_cast<int>(locked_mask->size()) != T || static_cast<int>(locked_chord_ids->size()) != T) {
            throw std::invalid_argument("locked arrays must have shape [T]");
        }
        for (int t = 0; t < T; ++t) {
            if ((*locked_mask)[t] != 0) {
                const int cid = (*locked_chord_ids)[t];
                if (cid < 0 || cid >= C) {
                    throw std::invalid_argument("locked chord id is outside the emission vocabulary");
                }
            }
        }
    }

    // Build candidate set: union of per-frame top-k + all locked chord IDs.
    std::vector<int> cand;
    if (cfg.top_k > 0 && cfg.top_k < C) {
        std::vector<int> idx(static_cast<std::size_t>(C));
        std::vector<uint8_t> seen(static_cast<std::size_t>(C), 0);
        for (int t = 0; t < T; ++t) {
            const float* row = emissions + static_cast<std::size_t>(t) * C;
            std::iota(idx.begin(), idx.end(), 0);
            const auto nth = idx.begin() + (C - cfg.top_k);
            std::nth_element(idx.begin(), nth, idx.end(),
                             [row](int a, int b) { return row[a] < row[b]; });
            for (int k = C - cfg.top_k; k < C; ++k) {
                seen[static_cast<std::size_t>(idx[k])] = 1;
            }
        }
        if (locked_mask != nullptr) {
            for (int t = 0; t < T; ++t) {
                if ((*locked_mask)[t] != 0) {
                    seen[static_cast<std::size_t>((*locked_chord_ids)[t])] = 1;
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            if (seen[static_cast<std::size_t>(c)]) cand.push_back(c);
        }
    } else {
        cand.resize(static_cast<std::size_t>(C));
        std::iota(cand.begin(), cand.end(), 0);
    }

    const int n = static_cast<int>(cand.size());
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    // Slice emissions [T, n] and enforce hard lock constraints.
    std::vector<float> e(static_cast<std::size_t>(T) * static_cast<std::size_t>(n));
    for (int t = 0; t < T; ++t) {
        const float* src = emissions + static_cast<std::size_t>(t) * C;
        float* dst = e.data() + static_cast<std::size_t>(t) * n;
        const bool is_locked = (locked_mask != nullptr && (*locked_mask)[t] != 0);
        const int target = is_locked ? (*locked_chord_ids)[t] : -1;
        for (int j = 0; j < n; ++j) {
            dst[j] = (is_locked && cand[j] != target) ? kNegInf : src[cand[j]];
        }
    }

    std::vector<float> trans = transition_matrix(priors, cand);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            trans[static_cast<std::size_t>(i) * n + j] =
                (i == j) ? kNegInf : (cfg.transition_weight * trans[static_cast<std::size_t>(i) * n + j]);
        }
    }

    std::vector<float> score(e.begin(), e.begin() + n);
    std::vector<float> next_score(static_cast<std::size_t>(n));
    std::vector<int32_t> back(static_cast<std::size_t>(T) * static_cast<std::size_t>(n), 0);

    for (int t = 1; t < T; ++t) {
        const float z = change_logits[t] + cfg.change_bias;
        const float hold_cost = -logaddexpf_exact(0.0f, z) * cfg.change_weight;
        const float new_cost = -logaddexpf_exact(0.0f, -z) * cfg.change_weight;

        const float* et = e.data() + static_cast<std::size_t>(t) * n;
        int32_t* bt = back.data() + static_cast<std::size_t>(t) * n;

        for (int j = 0; j < n; ++j) {
            float best_val = kNegInf;
            int32_t best_prev = 0;
            for (int prev = 0; prev < n; ++prev) {
                const float c = (prev == j)
                                    ? (score[prev] + hold_cost)
                                    : (score[prev] + trans[static_cast<std::size_t>(prev) * n + j] + new_cost);
                if (c > best_val) {
                    best_val = c;
                    best_prev = prev;
                }
            }
            bt[j] = best_prev;
            next_score[j] = et[j] + best_val;
        }
        score.swap(next_score);
    }

    std::vector<int> result(static_cast<std::size_t>(T), NO_CHORD_ID);
    int best_j = 0;
    float best_final = score[0];
    for (int j = 1; j < n; ++j) {
        if (score[j] > best_final) {
            best_final = score[j];
            best_j = j;
        }
    }
    result[static_cast<std::size_t>(T - 1)] = cand[best_j];
    for (int t = T - 1; t > 0; --t) {
        best_j = back[static_cast<std::size_t>(t) * n + best_j];
        result[static_cast<std::size_t>(t - 1)] = cand[best_j];
    }
    return result;
}

struct CachedNeuralEmissions {
    int chord_steps = 0;
    int chord_stride = 2;
    float change_logit_offset = 1.0986122886681098f;  // std::log(3.0) for Structured; 0.0 for v1/v2
    std::vector<float> chord_313_logits;  // [Tc * 313]
    std::vector<float> change_logits;     // [Tc]
    std::vector<float> key_logits;        // [Tc * 84]
    std::vector<int64_t> mel_pc;          // [Tm]

    bool valid() const {
        return chord_steps > 0 &&
               chord_313_logits.size() == static_cast<std::size_t>(chord_steps) * TOTAL_CHORD_VOCAB &&
               change_logits.size() == static_cast<std::size_t>(chord_steps) &&
               key_logits.size() == static_cast<std::size_t>(chord_steps) * NUM_KEYS;
    }
};

struct DecodedSequence {
    std::vector<int> chord_ids;   // [Tc]
    std::vector<int> bass_pcs;    // [Tc] (root PC when bass head not present)
    std::vector<uint8_t> onsets;  // [Tc]
    int inferred_key_id = 0;      // 0..83 (tonic * 7 + mode)
    bool use_flats = false;
};

// Re-decode from cached ONNX emissions in microseconds without running neural inference.
inline DecodedSequence decode_from_cached_emissions(
    const CachedNeuralEmissions& cached,
    const StructuredDecodeConfig& cfg,
    const StructuredPriors* priors = nullptr,
    const std::vector<uint8_t>* locked_mask = nullptr,
    const std::vector<int>* locked_chord_ids = nullptr,
    bool local_argmax = false) {

    const int Tc = cached.chord_steps;
    DecodedSequence out;
    if (Tc <= 0 || !cached.valid()) {
        return out;
    }

    // 1. Frame log-probabilities
    std::vector<float> lp = log_softmax_2d(cached.chord_313_logits.data(), Tc, TOTAL_CHORD_VOCAB);

    // 2. Soft key probabilities & optional key evidence
    std::vector<float> key_probs = softmax_2d(cached.key_logits.data(), Tc, NUM_KEYS);

    // Whole-song inferred key (mean of frame key probabilities)
    std::vector<float> mean_key_probs(NUM_KEYS, 0.0f);
    for (int t = 0; t < Tc; ++t) {
        const float* kp = key_probs.data() + static_cast<std::size_t>(t) * NUM_KEYS;
        for (int k = 0; k < NUM_KEYS; ++k) {
            mean_key_probs[k] += kp[k];
        }
    }
    const float inv_tc = 1.0f / static_cast<float>(Tc);
    int best_key = 0;
    for (int k = 0; k < NUM_KEYS; ++k) {
        mean_key_probs[k] *= inv_tc;
        if (mean_key_probs[k] > mean_key_probs[best_key]) {
            best_key = k;
        }
    }
    out.inferred_key_id = best_key;
    out.use_flats = tonic_prefers_flats(best_key / NUM_MODES);

    if ((cfg.key_weight != 0.0f || cfg.pooled_key_weight != 0.0f) && (!priors || !priors->has_key())) {
        throw std::invalid_argument("Nonzero key weight requires key_prior.npy");
    }

    if (cfg.key_weight != 0.0f) {
        for (int t = 0; t < Tc; ++t) {
            const float* kp = key_probs.data() + static_cast<std::size_t>(t) * NUM_KEYS;
            float* lp_row = lp.data() + static_cast<std::size_t>(t) * TOTAL_CHORD_VOCAB;
            for (int c = 0; c < TOTAL_CHORD_VOCAB; ++c) {
                float p = 0.0f;
                for (int k = 0; k < NUM_KEYS; ++k) {
                    p += kp[k] * priors->key_at(k, c);
                }
                lp_row[c] += cfg.key_weight * std::log(std::max(1e-9f, p));
            }
        }
    }

    if (cfg.pooled_key_weight != 0.0f) {
        std::vector<float> pooled_ev(TOTAL_CHORD_VOCAB, 0.0f);
        for (int c = 0; c < TOTAL_CHORD_VOCAB; ++c) {
            float p = 0.0f;
            for (int k = 0; k < NUM_KEYS; ++k) {
                p += mean_key_probs[k] * priors->key_at(k, c);
            }
            pooled_ev[c] = cfg.pooled_key_weight * std::log(std::max(1e-9f, p));
        }
        for (int t = 0; t < Tc; ++t) {
            float* lp_row = lp.data() + static_cast<std::size_t>(t) * TOTAL_CHORD_VOCAB;
            for (int c = 0; c < TOTAL_CHORD_VOCAB; ++c) {
                lp_row[c] += pooled_ev[c];
            }
        }
    }

    // 3. Melody-chroma compatibility bonus
    if (cfg.melody_weight != 0.0f && !cached.mel_pc.empty()) {
        const int stride = std::max(1, cached.chord_stride);
        const int mel_len = static_cast<int>(cached.mel_pc.size());
        for (int t = 0; t < Tc; ++t) {
            int active_pcs[8];
            int count = 0;
            const int s0 = t * stride;
            const int s1 = std::min(mel_len, s0 + stride);
            for (int u = s0; u < s1 && count < 8; ++u) {
                const int pc = static_cast<int>(cached.mel_pc[u]);
                if (pc >= 0 && pc < 12) {
                    active_pcs[count++] = pc;
                }
            }
            if (count > 0) {
                float* lp_row = lp.data() + static_cast<std::size_t>(t) * TOTAL_CHORD_VOCAB;
                const float scale = cfg.melody_weight / static_cast<float>(count);
                for (int c = 0; c < TOTAL_CHORD_VOCAB; ++c) {
                    float sum = 0.0f;
                    for (int k = 0; k < count; ++k) {
                        sum += CHORD_CHROMA_MATRIX[c][active_pcs[k]];
                    }
                    lp_row[c] += scale * sum;
                }
            }
        }
    }

    // 4. Undo model-specific change-logit calibration shift (ln(3) for Structured, 0 for v1/v2)
    std::vector<float> calibrated_change(static_cast<std::size_t>(Tc));
    for (int t = 0; t < Tc; ++t) {
        calibrated_change[t] = cached.change_logits[t] - cached.change_logit_offset;
    }

    // 5. Global Viterbi or local argmax
    if (local_argmax) {
        out.chord_ids.resize(static_cast<std::size_t>(Tc));
        for (int t = 0; t < Tc; ++t) {
            if (locked_mask && (*locked_mask)[t]) {
                out.chord_ids[t] = (*locked_chord_ids)[t];
                continue;
            }
            const float* row = lp.data() + static_cast<std::size_t>(t) * TOTAL_CHORD_VOCAB;
            int best_c = 0;
            for (int c = 1; c < TOTAL_CHORD_VOCAB; ++c) {
                if (row[c] > row[best_c]) best_c = c;
            }
            out.chord_ids[t] = best_c;
        }
    } else {
        out.chord_ids = viterbi_path(
            lp.data(), Tc, TOTAL_CHORD_VOCAB,
            calibrated_change.data(), cfg, priors,
            locked_mask, locked_chord_ids);
    }

    // 6. Root bass fallback + onset markers
    out.bass_pcs.resize(static_cast<std::size_t>(Tc));
    out.onsets.resize(static_cast<std::size_t>(Tc), 0);
    for (int t = 0; t < Tc; ++t) {
        const int cid = out.chord_ids[t];
        out.bass_pcs[t] = (cid >= 0 && cid < NUM_CHORD_CLASSES) ? (cid / NUM_QUALITIES) : NO_BASS_ID;
        if (t == 0) {
            out.onsets[t] = (cid < NUM_CHORD_CLASSES) ? 1 : 0;
        } else {
            out.onsets[t] = (cid != out.chord_ids[t - 1] && cid < NUM_CHORD_CLASSES) ? 1 : 0;
        }
    }
    return out;
}

}  // namespace chord_gpt::core
