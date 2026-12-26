#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/chord_vocab.hpp"
#include "core/melody_grid.hpp"
#include "core/meter_clock.hpp"
#include "core/midi_io.hpp"
#include "core/viterbi_decoder.hpp"
#include "core/voice_leading.hpp"
#include "inference/onnx_engine.hpp"

namespace {

struct TensorBin {
    uint32_t dtype = 0;  // 1=f32, 2=i64, 3=i32, 4=u8
    std::vector<uint64_t> shape;
    std::vector<uint8_t> raw;

    template <typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(raw.data());
    }

    template <typename T>
    std::size_t count() const {
        return raw.size() / sizeof(T);
    }
};

std::map<std::string, TensorBin> load_fixture_bin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open fixture: " + path.string());

    char magic[4];
    ifs.read(magic, 4);
    if (std::memcmp(magic, "CGPF", 4) != 0) throw std::runtime_error("Bad fixture magic");

    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&count), 4);

    std::map<std::string, TensorBin> out;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t name_len = 0;
        ifs.read(reinterpret_cast<char*>(&name_len), 4);
        std::string name(name_len, '\0');
        ifs.read(name.data(), name_len);

        TensorBin tb;
        uint32_t ndim = 0;
        ifs.read(reinterpret_cast<char*>(&tb.dtype), 4);
        ifs.read(reinterpret_cast<char*>(&ndim), 4);
        tb.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            ifs.read(reinterpret_cast<char*>(&tb.shape[d]), 8);
        }
        uint64_t nbytes = 0;
        ifs.read(reinterpret_cast<char*>(&nbytes), 8);
        tb.raw.resize(nbytes);
        if (nbytes > 0) ifs.read(reinterpret_cast<char*>(tb.raw.data()), static_cast<std::streamsize>(nbytes));
        out.emplace(std::move(name), std::move(tb));
    }
    return out;
}

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PARITY FAILURE: " + msg);
    }
}

float max_abs_diff(const float* a, const float* b, std::size_t n) {
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = std::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace chord_gpt;

    const std::filesystem::path repo_root = (argc > 1) ? std::filesystem::path(argv[1])
                                                       : std::filesystem::path(CHORD_GPT_REPO_ROOT);
    const std::filesystem::path assets_dir = repo_root / "plugin/assets";
    const std::filesystem::path fixtures_dir = repo_root / "plugin/tests/fixtures";

    const auto cfg = core::load_decoder_config_json(assets_dir / "decoder.json");
    const auto priors = core::load_structured_priors(assets_dir / "transition_prior.npy", assets_dir / "key_prior.npy");
    require(priors.has_transition(), "transition_prior.npy failed to load");
    require(priors.has_key(), "key_prior.npy failed to load");

    // Verify MeterClock roundtrip invertibility across compound and changing meters
    {
        core::MeterClock clock({{0.0, 6, 8}, {6.0, 4, 4}, {14.0, 3, 4}});
        for (double q : {0.0, 0.5, 1.5, 3.0, 6.0, 7.25, 14.0, 17.5}) {
            const double n = clock.quarter_to_notated(q);
            const double q2 = clock.notated_to_quarter(n);
            require(std::abs(q - q2) < 1e-12, "MeterClock roundtrip failed");
        }
    }

    // Verify hard lock survives top_k=1 pruning (mirrors tests/test_locked_decode.py)
    {
        const float emissions[9] = {
            8.0f, 0.0f, 0.0f,
            8.0f, 7.0f, 0.0f,
            8.0f, 0.0f, 0.0f,
        };
        const float change[3] = {0.0f, 0.0f, 0.0f};
        core::StructuredDecodeConfig lock_cfg;
        lock_cfg.change_weight = 1.0f;
        lock_cfg.transition_weight = 0.0f;
        lock_cfg.top_k = 1;
        const std::vector<uint8_t> mask = {0, 1, 0};
        const std::vector<int> ids = {0, 1, 0};
        const auto p = core::viterbi_path(emissions, 3, 3, change, lock_cfg, nullptr, &mask, &ids);
        require(p.size() == 3 && p[0] == 0 && p[1] == 1 && p[2] == 0, "Hard lock unit test failed");
    }

    inference::OnnxStructuredEngine engine(assets_dir / "equiharm_structured.onnx");

    struct Case {
        std::string tag;
        std::filesystem::path midi_rel;
    };
    const std::vector<Case> cases = {
        {"F", "data/F.mid"},
        {"DD", "data/DD.mid"},
        {"green", "data/green.mid"},
        {"nansan", "data/我去看看南三装修得怎么样了.mid"},
    };

    float worst_feature_err = 0.0f;
    float worst_logit_err = 0.0f;

    for (const auto& tc : cases) {
        const auto midi_path = repo_root / tc.midi_rel;
        const auto fix_path = fixtures_dir / (tc.tag + ".bin");
        const auto fix = load_fixture_bin(fix_path);

        // 1. Load MIDI & build notated melody grid in pure C++
        const auto song = core::load_midi_file(midi_path);
        auto [notated_grid, clock] = core::midi_grid_to_notated(song.melody_notes, song.num_quarters, song.meters);
        const auto aligned = core::align_grid_to_stride(notated_grid, 2);

        const auto& ref_mel_pc = fix.at("mel_pc");
        const auto& ref_prev_iv = fix.at("mel_prev_iv");
        const auto& ref_next_iv = fix.at("mel_next_iv");
        const auto& ref_scalars = fix.at("scalar_feats");
        const auto& ref_meters = fix.at("meter_ids");

        require(aligned.mel_pc.size() == ref_mel_pc.count<int64_t>(), tc.tag + ": Tm mismatch");
        for (std::size_t i = 0; i < aligned.mel_pc.size(); ++i) {
            require(aligned.mel_pc[i] == ref_mel_pc.as<int64_t>()[i], tc.tag + ": mel_pc mismatch at " + std::to_string(i));
            require(aligned.mel_prev_iv[i] == ref_prev_iv.as<int64_t>()[i], tc.tag + ": mel_prev_iv mismatch at " + std::to_string(i));
            require(aligned.mel_next_iv[i] == ref_next_iv.as<int64_t>()[i], tc.tag + ": mel_next_iv mismatch at " + std::to_string(i));
            require(aligned.meter_ids[i] == ref_meters.as<int64_t>()[i], tc.tag + ": meter_ids mismatch at " + std::to_string(i));
        }

        const float feat_err = max_abs_diff(aligned.scalar_feats.data(), ref_scalars.as<float>(), aligned.scalar_feats.size());
        worst_feature_err = std::max(worst_feature_err, feat_err);
        require(feat_err < 1e-5f, tc.tag + ": scalar_feats max err = " + std::to_string(feat_err));

        // 2. Run C++ ONNX Runtime inference
        const auto t0 = std::chrono::steady_clock::now();
        const auto cached = engine.run(aligned);
        const auto t1 = std::chrono::steady_clock::now();
        const double onnx_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto& ref_chord_logits = fix.at("chord_313_logits");
        const auto& ref_change_logits = fix.at("change_logits");
        const auto& ref_key_logits = fix.at("key_logits");

        const float err_chord = max_abs_diff(cached.chord_313_logits.data(), ref_chord_logits.as<float>(), cached.chord_313_logits.size());
        const float err_change = max_abs_diff(cached.change_logits.data(), ref_change_logits.as<float>(), cached.change_logits.size());
        const float err_key = max_abs_diff(cached.key_logits.data(), ref_key_logits.as<float>(), cached.key_logits.size());
        const float max_logit_err = std::max({err_chord, err_change, err_key});
        worst_logit_err = std::max(worst_logit_err, max_logit_err);
        require(max_logit_err < 1e-5f, tc.tag + ": ONNX logit max err = " + std::to_string(max_logit_err));

        // 3. Run C++ Viterbi + DP Voice Leading (unlocked)
        const auto tv0 = std::chrono::steady_clock::now();
        const auto decoded = core::decode_from_cached_emissions(cached, cfg, &priors);
        auto events = core::grid_to_chord_events(decoded.chord_ids, &decoded.bass_pcs, &decoded.onsets, 2, core::FRAMES_PER_BEAT);
        for (auto& ev : events) {
            ev.onset_beat = clock.notated_to_quarter(ev.onset_beat);
            ev.offset_beat = clock.notated_to_quarter(ev.offset_beat);
        }
        events = core::clip_events_to_end(events, song.source_end_quarters);
        const auto voiced = core::voice_chord_progression(events, &song.melody_notes);
        const auto tv1 = std::chrono::steady_clock::now();
        const double viterbi_voicing_us = std::chrono::duration<double, std::micro>(tv1 - tv0).count();

        const auto& ref_path = fix.at("viterbi_path");
        require(decoded.chord_ids.size() == ref_path.count<int32_t>(), tc.tag + ": chord_ids length mismatch");
        for (std::size_t i = 0; i < decoded.chord_ids.size(); ++i) {
            require(decoded.chord_ids[i] == ref_path.as<int32_t>()[i],
                    tc.tag + ": viterbi chord mismatch at step " + std::to_string(i));
        }

        // Verify exact voiced chord sequence & MIDI pitches (100% match!)
        const auto& ref_ev_onsets = fix.at("ev_onsets");
        const auto& ref_ev_offsets = fix.at("ev_offsets");
        const auto& ref_ev_cids = fix.at("ev_cids");
        const auto& ref_ev_bass = fix.at("ev_bass");
        const auto& ref_up_counts = fix.at("upper_counts");
        const auto& ref_up_flat = fix.at("upper_flat");

        require(voiced.size() == ref_ev_cids.count<int32_t>(), tc.tag + ": voiced event count mismatch");
        std::size_t flat_idx = 0;
        for (std::size_t i = 0; i < voiced.size(); ++i) {
            require(std::abs(static_cast<float>(voiced[i].event.onset_beat) - ref_ev_onsets.as<float>()[i]) < 1e-4f,
                    tc.tag + ": event onset mismatch");
            require(std::abs(static_cast<float>(voiced[i].event.offset_beat) - ref_ev_offsets.as<float>()[i]) < 1e-4f,
                    tc.tag + ": event offset mismatch");
            require(voiced[i].event.chord_id == ref_ev_cids.as<int32_t>()[i], tc.tag + ": event chord_id mismatch");
            require(voiced[i].bass_midi == ref_ev_bass.as<int32_t>()[i], tc.tag + ": bass_midi mismatch at event " + std::to_string(i));
            const int cnt = ref_up_counts.as<int32_t>()[i];
            require(static_cast<int>(voiced[i].upper_notes.size()) == cnt, tc.tag + ": upper voice count mismatch");
            for (int k = 0; k < cnt; ++k) {
                require(voiced[i].upper_notes[k] == ref_up_flat.as<int32_t>()[flat_idx++],
                        tc.tag + ": upper note pitch mismatch at event " + std::to_string(i));
            }
        }

        // 4. Verify locked-chord Viterbi re-decode (zero neural inference!)
        const auto& ref_lock_mask = fix.at("locked_mask");
        const auto& ref_lock_ids = fix.at("locked_chord_ids");
        const auto& ref_lock_path = fix.at("locked_viterbi_path");
        std::vector<uint8_t> lock_mask(ref_lock_mask.as<uint8_t>(), ref_lock_mask.as<uint8_t>() + ref_lock_mask.count<uint8_t>());
        std::vector<int> lock_ids(ref_lock_ids.as<int32_t>(), ref_lock_ids.as<int32_t>() + ref_lock_ids.count<int32_t>());

        const auto tl0 = std::chrono::steady_clock::now();
        const auto locked_decoded = core::decode_from_cached_emissions(cached, cfg, &priors, &lock_mask, &lock_ids);
        const auto tl1 = std::chrono::steady_clock::now();
        const double locked_redecode_us = std::chrono::duration<double, std::micro>(tl1 - tl0).count();

        require(locked_decoded.chord_ids.size() == ref_lock_path.count<int32_t>(), tc.tag + ": locked path size mismatch");
        for (std::size_t i = 0; i < locked_decoded.chord_ids.size(); ++i) {
            require(locked_decoded.chord_ids[i] == ref_lock_path.as<int32_t>()[i],
                    tc.tag + ": locked viterbi mismatch at step " + std::to_string(i));
        }

        std::cout << "[PASS] " << tc.tag
                  << " | Tm=" << aligned.T
                  << " | Tc=" << cached.chord_steps
                  << " | events=" << voiced.size()
                  << " | feat_err=" << feat_err
                  << " | logit_err=" << max_logit_err
                  << " | ONNX=" << onnx_ms << "ms"
                  << " | Viterbi+DP=" << viterbi_voicing_us << "us"
                  << " | LockReDecode=" << locked_redecode_us << "us\n";
    }

    std::cout << "\nALL PARITY GATES PASSED! worst_feature_err=" << worst_feature_err
              << ", worst_logit_err=" << worst_logit_err << " (< 1e-5), 100% exact chord & voicing parity.\n";
    return 0;
}
