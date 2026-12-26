#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "chord_vocab.hpp"
#include "meter_clock.hpp"

namespace chord_gpt::core {

struct MelodyNote {
    double onset = 0.0;   // in beats (quarter beats for MIDI, notated beats after MeterClock)
    double offset = 0.0;  // in beats
    int midi = 60;
    int velocity = 92;
};

struct MelodyGrid {
    int T = 0;
    std::vector<int64_t> mel_pc;       // [T]
    std::vector<int64_t> mel_prev_iv;  // [T]
    std::vector<int64_t> mel_next_iv;  // [T]
    std::vector<float> scalar_feats;   // [T * 27], row-major
    std::vector<int64_t> meter_ids;    // [T]
    bool has_melody = false;
};

inline int meter_to_id(int beats_per_bar, int beat_unit) {
    if (beats_per_bar == 4 && beat_unit == 4) return 0;
    if (beats_per_bar == 3 && beat_unit == 4) return 1;
    if (beats_per_bar == 6 && beat_unit == 4) return 2;
    if (beats_per_bar == 6 && beat_unit == 8) return 3;
    if (beats_per_bar == 2 && beat_unit == 4) return 4;
    if (beats_per_bar == 5 && beat_unit == 4) return 5;
    if (beats_per_bar == 12 && beat_unit == 8) return 6;
    return 7;
}

inline int frames_per_bar_from_meter(int beats_per_bar, int beat_unit) {
    if (beat_unit <= 0 || beats_per_bar <= 0) {
        return 16;
    }
    const double quarter_beats = static_cast<double>(beats_per_bar) * (4.0 / static_cast<double>(beat_unit));
    return std::max(4, py_round_int(quarter_beats * static_cast<double>(FRAMES_PER_BEAT)));
}

inline std::pair<std::vector<float>, std::vector<int64_t>> build_metric_features(
    int T,
    const std::vector<MeterEvent>& meters,
    bool notated_beats = false,
    int frames_per_beat = FRAMES_PER_BEAT) {

    struct FrameMeter {
        int frame;
        int bpb;
        int bu;
    };

    std::vector<FrameMeter> meter_events;
    meter_events.reserve(meters.size() + 1);
    for (const auto& m : meters) {
        const int bpb = m.beats_per_bar > 0 ? m.beats_per_bar : 4;
        const int bu = m.beat_unit > 0 ? m.beat_unit : 4;
        meter_events.push_back({py_round_int(m.beat * static_cast<double>(frames_per_beat)), bpb, bu});
    }
    std::stable_sort(meter_events.begin(), meter_events.end(),
                     [](const FrameMeter& a, const FrameMeter& b) { return a.frame < b.frame; });
    if (meter_events.empty() || meter_events.front().frame > 0) {
        meter_events.insert(meter_events.begin(), FrameMeter{0, 4, 4});
    }

    std::vector<float> feats(static_cast<std::size_t>(T) * 20, 0.0f);
    std::vector<int64_t> meter_ids(static_cast<std::size_t>(T), 0);
    if (T <= 0) {
        return {feats, meter_ids};
    }

    auto bar_frames = [notated_beats, frames_per_beat](int n, int d) -> int {
        if (notated_beats) {
            return std::max(frames_per_beat, n * frames_per_beat);
        }
        if (frames_per_beat == FRAMES_PER_BEAT) {
            return frames_per_bar_from_meter(n, d);
        }
        return std::max(frames_per_beat, py_round_int(static_cast<double>(n * frames_per_beat * 4) / static_cast<double>(d)));
    };

    auto primary_stride = [notated_beats, frames_per_beat](int n, int d) -> int {
        if (notated_beats) {
            return (d == 8 && n % 3 == 0) ? (3 * frames_per_beat) : frames_per_beat;
        }
        return (d == 8 && n % 3 == 0) ? py_round_int(static_cast<double>(frames_per_beat) * 1.5) : frames_per_beat;
    };

    std::size_t ev_idx = 0;
    int cur_bpb = meter_events[0].bpb;
    int cur_bu = meter_events[0].bu;
    int fpb = bar_frames(cur_bpb, cur_bu);
    int beat_stride = primary_stride(cur_bpb, cur_bu);
    int bar_idx = 0;
    int pos_in_bar = 0;

    std::vector<int> bar_indices(static_cast<std::size_t>(T), 0);
    std::vector<int> pos_in_bars(static_cast<std::size_t>(T), 0);
    std::vector<int> fpbs(static_cast<std::size_t>(T), 0);
    std::vector<int> bstrides(static_cast<std::size_t>(T), 0);

    for (int t = 0; t < T; ++t) {
        while (ev_idx + 1 < meter_events.size() && meter_events[ev_idx + 1].frame <= t) {
            ++ev_idx;
            cur_bpb = meter_events[ev_idx].bpb;
            cur_bu = meter_events[ev_idx].bu;
            fpb = bar_frames(cur_bpb, cur_bu);
            beat_stride = primary_stride(cur_bpb, cur_bu);
            if (pos_in_bar != 0) {
                ++bar_idx;
                pos_in_bar = 0;
            }
        }
        bar_indices[t] = bar_idx;
        pos_in_bars[t] = pos_in_bar;
        fpbs[t] = fpb;
        bstrides[t] = beat_stride;
        meter_ids[t] = meter_to_id(cur_bpb, cur_bu);

        ++pos_in_bar;
        if (pos_in_bar >= fpb) {
            pos_in_bar = 0;
            ++bar_idx;
        }
    }

    const int total_bars = bar_indices.back() + 1;
    constexpr float kTwoPi = 6.28318530717958647692f;
    const int eighth_mod = std::max(1, frames_per_beat / 2);
    const float denom_progress = std::max(1.0f, static_cast<float>(T - 1));
    const float denom_end = 4.0f * static_cast<float>(frames_per_beat);

    for (int t = 0; t < T; ++t) {
        float* row = feats.data() + static_cast<std::size_t>(t) * 20;
        const int pos = pos_in_bars[t];
        const int cur_fpb = fpbs[t];
        const int half_bar = std::max(1, cur_fpb / 2);
        const float bar_phase = static_cast<float>(pos) / std::max(1.0f, static_cast<float>(cur_fpb));
        const float phr4 = static_cast<float>(bar_indices[t] % 4) / 4.0f;
        const float phr8 = static_cast<float>(bar_indices[t] % 8) / 8.0f;

        row[0] = (pos == 0) ? 1.0f : 0.0f;
        row[1] = (pos == half_bar) ? 1.0f : 0.0f;
        row[2] = ((pos % bstrides[t]) == 0) ? 1.0f : 0.0f;
        row[3] = ((pos % eighth_mod) == 0) ? 1.0f : 0.0f;

        const int sub = ((pos * 4) / frames_per_beat) % 4;
        row[4 + sub] = 1.0f;

        const float ang = kTwoPi * bar_phase;
        row[8] = std::sin(ang);
        row[9] = std::cos(ang);
        row[10] = std::sin(2.0f * ang);
        row[11] = std::cos(2.0f * ang);

        row[12] = std::sin(kTwoPi * phr4);
        row[13] = std::cos(kTwoPi * phr4);
        row[14] = std::sin(kTwoPi * phr8);
        row[15] = std::cos(kTwoPi * phr8);

        row[16] = (bar_indices[t] == 0) ? 1.0f : 0.0f;
        row[17] = (bar_indices[t] == total_bars - 1) ? 1.0f : 0.0f;
        const float tf = static_cast<float>(t);
        row[18] = tf / denom_progress;
        row[19] = std::min(1.0f, (static_cast<float>(T - 1) - tf) / denom_end);
    }

    return {feats, meter_ids};
}

inline MelodyGrid encode_melody_to_grid(
    const std::vector<MelodyNote>& melody,
    double num_beats,
    const std::vector<MeterEvent>& meters = {},
    int frames_per_beat = FRAMES_PER_BEAT) {

    int T = std::max(4, py_round_int(num_beats * static_cast<double>(frames_per_beat)));
    for (const auto& n : melody) {
        const int end_f = py_round_int(n.offset * static_cast<double>(frames_per_beat));
        if (end_f > T) {
            T = end_f;
        }
    }

    MelodyGrid grid;
    grid.T = T;
    grid.mel_pc.assign(static_cast<std::size_t>(T), MEL_REST_PC);
    grid.mel_prev_iv.assign(static_cast<std::size_t>(T), IV_NONE_ID);
    grid.mel_next_iv.assign(static_cast<std::size_t>(T), IV_NONE_ID);
    grid.has_melody = !melody.empty();

    std::vector<float> mel_scalars(static_cast<std::size_t>(T) * 6, 0.0f);

    if (grid.has_melody) {
        struct ParsedNote {
            int s;
            int e;
            int pc;
            int midi;
        };
        std::vector<ParsedNote> parsed;
        parsed.reserve(melody.size());
        for (const auto& n : melody) {
            const int s = std::max(0, py_round_int(n.onset * static_cast<double>(frames_per_beat)));
            int e = std::max(s + 1, py_round_int(n.offset * static_cast<double>(frames_per_beat)));
            e = std::min(T, e);
            if (s >= T) continue;
            const int midi = n.midi;
            const int pc = mod12(midi);
            parsed.push_back({s, e, pc, midi});
        }
        std::stable_sort(parsed.begin(), parsed.end(), [](const ParsedNote& a, const ParsedNote& b) {
            if (a.s != b.s) return a.s < b.s;
            return a.midi > b.midi;
        });

        double med_midi = 60.0;
        if (!parsed.empty()) {
            std::vector<int> pitches_rep;
            for (const auto& p : parsed) {
                const int cnt = std::max(1, p.e - p.s);
                pitches_rep.insert(pitches_rep.end(), static_cast<std::size_t>(cnt), p.midi);
            }
            std::sort(pitches_rep.begin(), pitches_rep.end());
            const std::size_t n = pitches_rep.size();
            if (n % 2 == 1) {
                med_midi = static_cast<double>(pitches_rep[n / 2]);
            } else {
                med_midi = 0.5 * (static_cast<double>(pitches_rep[n / 2 - 1]) + static_cast<double>(pitches_rep[n / 2]));
            }
        }

        for (std::size_t idx = 0; idx < parsed.size(); ++idx) {
            const auto& p = parsed[idx];
            const int dur = std::max(1, p.e - p.s);
            const float rel_oct = static_cast<float>(std::clamp((static_cast<double>(p.midi) - med_midi) / 12.0, -2.5, 2.5));
            const float log_dur = static_cast<float>(std::log2(static_cast<double>(dur) + 1.0) / 5.0);

            int prev_diff = IV_NONE_ID;
            if (idx > 0) {
                prev_diff = std::clamp(p.midi - parsed[idx - 1].midi, -12, 12) + 12;
            }
            int next_diff = IV_NONE_ID;
            float is_phr_end = 1.0f;
            if (idx + 1 < parsed.size()) {
                next_diff = std::clamp(parsed[idx + 1].midi - p.midi, -12, 12) + 12;
                const int gap_after = parsed[idx + 1].s - p.e;
                is_phr_end = (gap_after >= 2 * frames_per_beat) ? 1.0f : 0.0f;
            }

            mel_scalars[static_cast<std::size_t>(p.s) * 6 + 0] = 1.0f;
            for (int f = p.s; f < p.e; ++f) {
                grid.mel_pc[f] = p.pc;
                grid.mel_prev_iv[f] = prev_diff;
                grid.mel_next_iv[f] = next_diff;
                float* row = mel_scalars.data() + static_cast<std::size_t>(f) * 6;
                row[1] = 1.0f;
                row[2] = rel_oct;
                row[3] = log_dur;
                row[4] = (dur > 1) ? (static_cast<float>(f - p.s) / static_cast<float>(dur)) : 0.0f;
                row[5] = is_phr_end;
            }
        }
    }

    auto [metric_feats, meter_ids] = build_metric_features(T, meters, false, frames_per_beat);
    grid.meter_ids = std::move(meter_ids);
    grid.scalar_feats.resize(static_cast<std::size_t>(T) * NUM_SCALAR_FEATS, 0.0f);
    const float has_mel_val = grid.has_melody ? 1.0f : 0.0f;

    for (int t = 0; t < T; ++t) {
        float* dst = grid.scalar_feats.data() + static_cast<std::size_t>(t) * NUM_SCALAR_FEATS;
        const float* m_src = mel_scalars.data() + static_cast<std::size_t>(t) * 6;
        const float* met_src = metric_feats.data() + static_cast<std::size_t>(t) * 20;
        std::copy_n(m_src, 6, dst);
        std::copy_n(met_src, 20, dst + 6);
        dst[26] = has_mel_val;
    }

    return grid;
}

inline std::pair<MelodyGrid, MeterClock> midi_grid_to_notated(
    const std::vector<MelodyNote>& notes,
    double num_quarters,
    const std::vector<MeterEvent>& meters) {

    MeterClock clock(meters, ClockSource::Quarter);
    std::vector<MelodyNote> native;
    native.reserve(notes.size());
    for (const auto& n : notes) {
        MelodyNote nn = n;
        nn.onset = clock.quarter_to_notated(n.onset);
        nn.offset = clock.quarter_to_notated(n.offset);
        native.push_back(nn);
    }
    const double n_beats = clock.quarter_to_notated(num_quarters);
    const auto native_meters = clock.notated_meters();

    MelodyGrid grid = encode_melody_to_grid(native, n_beats, native_meters, FRAMES_PER_BEAT);
    auto [metric_feats, ids] = build_metric_features(grid.T, native_meters, true, FRAMES_PER_BEAT);
    for (int t = 0; t < grid.T; ++t) {
        float* dst = grid.scalar_feats.data() + static_cast<std::size_t>(t) * NUM_SCALAR_FEATS + 6;
        const float* src = metric_feats.data() + static_cast<std::size_t>(t) * 20;
        std::copy_n(src, 20, dst);
    }
    grid.meter_ids = std::move(ids);
    return {std::move(grid), std::move(clock)};
}

// Skyline reduction matching harmonizer/data.py::midi_to_melody_grid.
inline std::vector<MelodyNote> skyline_reduce(std::vector<MelodyNote> spans) {
    std::stable_sort(spans.begin(), spans.end(), [](const MelodyNote& a, const MelodyNote& b) {
        if (a.onset != b.onset) return a.onset < b.onset;
        return a.midi > b.midi;
    });

    std::vector<MelodyNote> melody;
    melody.reserve(spans.size());
    for (auto n : spans) {
        if (n.offset <= n.onset) {
            n.offset = n.onset + 0.25;
        }
        if (!melody.empty() && std::abs(n.onset - melody.back().onset) < 0.05) {
            continue;
        }
        if (!melody.empty() && n.onset < melody.back().offset) {
            melody.back().offset = std::max(melody.back().onset + 0.125, n.onset);
        }
        melody.push_back(n);
    }
    return melody;
}

inline double compute_padded_num_quarters(
    const std::vector<MelodyNote>& melody_notes,
    const std::vector<MeterEvent>& meters) {

    const int bpb = (!meters.empty() && meters.front().beats_per_bar > 0) ? meters.front().beats_per_bar : 4;
    const int bu = (!meters.empty() && meters.front().beat_unit > 0) ? meters.front().beat_unit : 4;
    const int fpb = frames_per_bar_from_meter(bpb, bu);
    const double bar_beats = static_cast<double>(fpb) / static_cast<double>(FRAMES_PER_BEAT);

    double max_end = 0.0;
    for (const auto& n : melody_notes) {
        if (n.offset > max_end) max_end = n.offset;
    }
    const int num_bars = std::max(1, static_cast<int>(std::ceil((max_end - 1e-4) / bar_beats)));
    return static_cast<double>(num_bars) * bar_beats;
}

// Align melody grid length to a multiple of chord_stride (matching build_inference_batch).
inline MelodyGrid align_grid_to_stride(const MelodyGrid& grid, int chord_stride = 2) {
    const int tm_aligned = std::max(chord_stride, (grid.T / chord_stride) * chord_stride);
    if (tm_aligned == grid.T) {
        return grid;
    }
    MelodyGrid out;
    out.T = tm_aligned;
    out.has_melody = grid.has_melody;
    out.mel_pc.assign(static_cast<std::size_t>(tm_aligned), MEL_REST_PC);
    out.mel_prev_iv.assign(static_cast<std::size_t>(tm_aligned), IV_NONE_ID);
    out.mel_next_iv.assign(static_cast<std::size_t>(tm_aligned), IV_NONE_ID);
    out.meter_ids.assign(static_cast<std::size_t>(tm_aligned), 0);
    out.scalar_feats.assign(static_cast<std::size_t>(tm_aligned) * NUM_SCALAR_FEATS, 0.0f);

    const int copy_t = std::min(grid.T, tm_aligned);
    std::copy_n(grid.mel_pc.begin(), copy_t, out.mel_pc.begin());
    std::copy_n(grid.mel_prev_iv.begin(), copy_t, out.mel_prev_iv.begin());
    std::copy_n(grid.mel_next_iv.begin(), copy_t, out.mel_next_iv.begin());
    std::copy_n(grid.meter_ids.begin(), copy_t, out.meter_ids.begin());
    std::copy_n(grid.scalar_feats.begin(), static_cast<std::size_t>(copy_t) * NUM_SCALAR_FEATS, out.scalar_feats.begin());
    return out;
}

}  // namespace chord_gpt::core
