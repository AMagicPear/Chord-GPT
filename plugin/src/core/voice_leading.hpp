#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <vector>

#include "chord_vocab.hpp"
#include "melody_grid.hpp"

namespace chord_gpt::core {

struct ChordEvent {
    double onset_beat = 0.0;
    double offset_beat = 0.0;
    int chord_id = NO_CHORD_ID;
    int bass_pc = NO_BASS_ID;
};

struct VoicedChord {
    ChordEvent event;
    int bass_midi = 48;
    std::vector<int> upper_notes;
};

inline std::vector<ChordEvent> grid_to_chord_events(
    const std::vector<int>& chord_id,
    const std::vector<int>* chord_bass = nullptr,
    const std::vector<uint8_t>* chord_onset = nullptr,
    int stride = 2,
    int frames_per_beat = FRAMES_PER_BEAT) {

    const int L = static_cast<int>(chord_id.size());
    if (L == 0) return {};

    const double step_beats = static_cast<double>(stride) / static_cast<double>(frames_per_beat);
    auto bass_at = [&](int idx, int cid) -> int {
        if (chord_bass && idx < static_cast<int>(chord_bass->size())) {
            return (*chord_bass)[idx];
        }
        return (cid < NO_CHORD_ID && cid >= 0) ? (cid / NUM_QUALITIES) : NO_BASS_ID;
    };

    std::vector<ChordEvent> events;
    int cur_c = chord_id[0];
    int cur_b = bass_at(0, cur_c);
    int cur_start = 0;

    for (int t = 1; t < L; ++t) {
        const int c = chord_id[t];
        const int b = bass_at(t, c);
        bool is_new = (c != cur_c) || (b != cur_b);
        if (chord_onset && t < static_cast<int>(chord_onset->size()) && (*chord_onset)[t] > 0) {
            is_new = true;
        }
        if (is_new) {
            if (cur_c < NO_CHORD_ID && cur_c >= 0) {
                events.push_back(ChordEvent{cur_start * step_beats, t * step_beats, cur_c, cur_b});
            }
            cur_c = c;
            cur_b = b;
            cur_start = t;
        }
    }

    if (cur_c < NO_CHORD_ID && cur_c >= 0) {
        events.push_back(ChordEvent{cur_start * step_beats, L * step_beats, cur_c, cur_b});
    }
    return events;
}

inline std::vector<ChordEvent> clip_events_to_end(const std::vector<ChordEvent>& events, double end_beat) {
    std::vector<ChordEvent> out;
    out.reserve(events.size());
    for (const auto& e : events) {
        const double off = std::min(e.offset_beat, end_beat);
        if (e.onset_beat < end_beat && off > e.onset_beat) {
            out.push_back(ChordEvent{e.onset_beat, off, e.chord_id, e.bass_pc});
        }
    }
    return out;
}

inline std::vector<int> candidate_bass_notes(int bass_pc, int lo = 36, int hi = 55) {
    std::vector<int> notes;
    const int target_pc = mod12(bass_pc);
    for (int p = lo; p <= hi; ++p) {
        if (p % 12 == target_pc) {
            notes.push_back(p);
        }
    }
    if (notes.empty()) {
        notes.push_back(36 + target_pc);
    }
    return notes;
}

inline std::vector<std::vector<int>> candidate_upper_voicings(
    int root_pc,
    int qual_id,
    int lo = 48,
    int hi = 69,
    int max_span = 15) {

    const auto& q = CANONICAL_QUALITIES[qual_id];
    std::vector<int> rel_pcs;
    rel_pcs.push_back(0);
    for (int i = 0; i < q.num_pcs; ++i) {
        rel_pcs.push_back(q.pcs[i]);
    }
    if (rel_pcs.size() > 4) {
        std::vector<int> filtered;
        for (int pc : rel_pcs) {
            if (pc != 7) filtered.push_back(pc);
        }
        if (filtered.size() > 4) filtered.resize(4);
        rel_pcs = std::move(filtered);
    }

    std::set<int> pc_set;
    for (int pc : rel_pcs) {
        pc_set.insert(mod12(root_pc + pc));
    }
    std::vector<int> target_pcs(pc_set.begin(), pc_set.end());
    const int n_voices = static_cast<int>(target_pcs.size());

    std::set<std::vector<int>> voicings;
    const int oct_lo = lo / 12 - 1;
    const int oct_hi = hi / 12;
    for (int start_oct = oct_lo; start_oct <= oct_hi; ++start_oct) {
        const int base = start_oct * 12;
        for (int inv = 0; inv < n_voices; ++inv) {
            std::vector<int> rotated;
            rotated.reserve(static_cast<std::size_t>(n_voices));
            for (int k = inv; k < n_voices; ++k) rotated.push_back(target_pcs[k]);
            for (int k = 0; k < inv; ++k) rotated.push_back(target_pcs[k]);

            std::vector<int> notes;
            notes.reserve(static_cast<std::size_t>(n_voices));
            int cur = base + rotated[0];
            notes.push_back(cur);
            for (int k = 1; k < n_voices; ++k) {
                const int pc = rotated[k];
                int nxt = cur + mod12(pc - mod12(cur));
                if (nxt == cur) nxt += 12;
                notes.push_back(nxt);
                cur = nxt;
            }
            if (notes.front() >= lo && notes.back() <= hi && (notes.back() - notes.front()) <= max_span) {
                voicings.insert(notes);
            }
            if (n_voices == 4) {
                std::vector<int> d2 = {notes[0], notes[1], notes[2] - 12, notes[3]};
                std::sort(d2.begin(), d2.end());
                if (d2.front() >= lo - 3 && d2.back() <= hi && (d2.back() - d2.front()) <= 19) {
                    voicings.insert(std::move(d2));
                }
            }
        }
    }

    if (voicings.empty()) {
        const int base = 48 + root_pc;
        std::vector<int> notes;
        notes.push_back(base);
        const int take = std::min(3, q.num_intervals);
        for (int i = 0; i < take; ++i) {
            notes.push_back(base + q.intervals[i]);
        }
        voicings.insert(std::move(notes));
    }

    return std::vector<std::vector<int>>(voicings.begin(), voicings.end());
}

inline double voicing_distance(const std::vector<int>& v1, const std::vector<int>& v2) {
    double sum12 = 0.0;
    for (int a : v1) {
        int best = std::abs(a - v2[0]);
        for (std::size_t j = 1; j < v2.size(); ++j) {
            best = std::min(best, std::abs(a - v2[j]));
        }
        sum12 += static_cast<double>(best);
    }
    const double d12 = sum12 / static_cast<double>(std::max<std::size_t>(1, v1.size()));

    double sum21 = 0.0;
    for (int b : v2) {
        int best = std::abs(b - v1[0]);
        for (std::size_t i = 1; i < v1.size(); ++i) {
            best = std::min(best, std::abs(b - v1[i]));
        }
        sum21 += static_cast<double>(best);
    }
    const double d21 = sum21 / static_cast<double>(std::max<std::size_t>(1, v2.size()));

    const double outer = 0.35 * static_cast<double>(std::abs(v1.front() - v2.front()) + std::abs(v1.back() - v2.back()));
    return 0.5 * (d12 + d21) + outer;
}

// Exact C++20 port of harmonizer/voicing.py::voice_chord_progression.
inline std::vector<VoicedChord> voice_chord_progression(
    const std::vector<ChordEvent>& events,
    const std::vector<MelodyNote>* melody_notes = nullptr,
    double bass_center = 45.0,
    double upper_center = 59.0) {

    const std::size_t n = events.size();
    if (n == 0) return {};

    // Local melody floor per chord event
    std::vector<double> mel_floors(n, 72.0);
    if (melody_notes && !melody_notes->empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            const auto& ev = events[i];
            bool found = false;
            int min_midi = 127;
            for (const auto& m : *melody_notes) {
                if (m.onset < ev.offset_beat && m.offset > ev.onset_beat) {
                    if (!found || m.midi < min_midi) {
                        min_midi = m.midi;
                        found = true;
                    }
                }
            }
            mel_floors[i] = found ? static_cast<double>(min_midi) : 72.0;
        }
    }

    // 1. Optimal bass line via DP
    std::vector<std::vector<int>> bass_cands(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto [r, q] = decode_chord_id(events[i].chord_id);
        const int b_pc = (events[i].bass_pc >= 0 && events[i].bass_pc < 12) ? events[i].bass_pc : r;
        bass_cands[i] = candidate_bass_notes(b_pc);
    }

    std::vector<std::vector<double>> b_dp(n);
    std::vector<std::vector<int>> b_back(n);
    b_dp[0].resize(bass_cands[0].size());
    b_back[0].assign(bass_cands[0].size(), 0);
    for (std::size_t j = 0; j < bass_cands[0].size(); ++j) {
        b_dp[0][j] = 0.25 * std::abs(static_cast<double>(bass_cands[0][j]) - bass_center);
    }
    for (std::size_t i = 1; i < n; ++i) {
        b_dp[i].resize(bass_cands[i].size());
        b_back[i].resize(bass_cands[i].size());
        for (std::size_t j = 0; j < bass_cands[i].size(); ++j) {
            const int note = bass_cands[i][j];
            const double unary = 0.15 * std::abs(static_cast<double>(note) - bass_center);
            double best_cost = std::numeric_limits<double>::infinity();
            int best_k = 0;
            for (std::size_t k = 0; k < bass_cands[i - 1].size(); ++k) {
                const double c = b_dp[i - 1][k] + std::abs(static_cast<double>(note - bass_cands[i - 1][k])) + unary;
                if (c < best_cost) {
                    best_cost = c;
                    best_k = static_cast<int>(k);
                }
            }
            b_dp[i][j] = best_cost;
            b_back[i][j] = best_k;
        }
    }

    std::vector<int> chosen_bass(n, 48);
    int cur_idx = 0;
    for (std::size_t j = 1; j < b_dp.back().size(); ++j) {
        if (b_dp.back()[j] < b_dp.back()[cur_idx]) cur_idx = static_cast<int>(j);
    }
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        chosen_bass[i] = bass_cands[i][cur_idx];
        cur_idx = b_back[i][cur_idx];
    }

    // 2. Optimal upper-structure voicing via DP
    std::vector<std::vector<std::vector<int>>> up_cands(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto [r, q] = decode_chord_id(events[i].chord_id);
        const int hi = std::min(72, std::max(60, static_cast<int>(mel_floors[i]) - 2));
        int lo = std::max(48, chosen_bass[i] + 5);
        if (lo > hi - 7) {
            lo = std::max(46, hi - 10);
        }
        up_cands[i] = candidate_upper_voicings(r, q, lo, hi);
    }

    std::vector<std::vector<double>> u_dp(n);
    std::vector<std::vector<int>> u_back(n);
    u_dp[0].resize(up_cands[0].size());
    u_back[0].assign(up_cands[0].size(), 0);
    for (std::size_t j = 0; j < up_cands[0].size(); ++j) {
        const auto& v = up_cands[0][j];
        double sum_p = 0.0;
        for (int p : v) sum_p += static_cast<double>(p);
        const double mean_p = sum_p / static_cast<double>(v.size());
        const double clash = std::max(0.0, static_cast<double>(v.back()) - (mel_floors[0] - 2.0)) * 2.0;
        u_dp[0][j] = 0.2 * std::abs(mean_p - upper_center) + clash;
    }

    for (std::size_t i = 1; i < n; ++i) {
        u_dp[i].resize(up_cands[i].size());
        u_back[i].resize(up_cands[i].size());
        for (std::size_t j = 0; j < up_cands[i].size(); ++j) {
            const auto& v = up_cands[i][j];
            double sum_p = 0.0;
            for (int p : v) sum_p += static_cast<double>(p);
            const double mean_p = sum_p / static_cast<double>(v.size());
            const double clash = std::max(0.0, static_cast<double>(v.back()) - (mel_floors[i] - 2.0)) * 2.0;
            const double unary = 0.15 * std::abs(mean_p - upper_center) + clash;
            double best_cost = std::numeric_limits<double>::infinity();
            int best_k = 0;
            for (std::size_t k = 0; k < up_cands[i - 1].size(); ++k) {
                const double c = u_dp[i - 1][k] + voicing_distance(up_cands[i - 1][k], v) + unary;
                if (c < best_cost) {
                    best_cost = c;
                    best_k = static_cast<int>(k);
                }
            }
            u_dp[i][j] = best_cost;
            u_back[i][j] = best_k;
        }
    }

    std::vector<VoicedChord> result(n);
    cur_idx = 0;
    for (std::size_t j = 1; j < u_dp.back().size(); ++j) {
        if (u_dp.back()[j] < u_dp.back()[cur_idx]) cur_idx = static_cast<int>(j);
    }
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        result[i].event = events[i];
        result[i].bass_midi = chosen_bass[i];
        result[i].upper_notes = up_cands[i][cur_idx];
        cur_idx = u_back[i][cur_idx];
    }
    return result;
}

}  // namespace chord_gpt::core
