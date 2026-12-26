#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "chord_vocab.hpp"
#include "melody_grid.hpp"
#include "meter_clock.hpp"
#include "voice_leading.hpp"

namespace chord_gpt::core {

struct MidiSongData {
    int ticks_per_beat = 480;
    double bpm = 120.0;
    double source_end_quarters = 0.0;
    double num_quarters = 4.0;
    std::vector<MeterEvent> meters;
    std::vector<MelodyNote> melody_notes;
};

namespace detail {

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline uint32_t read_vlq(const uint8_t* data, std::size_t size, std::size_t& pos) {
    uint32_t value = 0;
    for (int i = 0; i < 4 && pos < size; ++i) {
        const uint8_t b = data[pos++];
        value = (value << 7) | (b & 0x7Fu);
        if ((b & 0x80u) == 0) break;
    }
    return value;
}

inline void write_be16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

inline void write_be32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

inline void write_vlq(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t tmp[5];
    int n = 0;
    tmp[n++] = static_cast<uint8_t>(v & 0x7Fu);
    while ((v >>= 7) > 0) {
        tmp[n++] = static_cast<uint8_t>((v & 0x7Fu) | 0x80u);
    }
    for (int i = n - 1; i >= 0; --i) {
        buf.push_back(tmp[i]);
    }
}

}  // namespace detail

// Pure C++ Standard MIDI File reader matching harmonizer/data.py::midi_to_melody_grid.
inline MidiSongData load_midi_file(
    const std::filesystem::path& path,
    int track_index = -1,
    int forced_num = 0,
    int forced_den = 0) {

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open MIDI file: " + path.string());
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (bytes.size() < 14 || std::string(reinterpret_cast<const char*>(bytes.data()), 4) != "MThd") {
        throw std::runtime_error("Invalid MIDI header: " + path.string());
    }

    const uint32_t header_len = detail::read_be32(bytes.data() + 4);
    const uint16_t num_tracks = detail::read_be16(bytes.data() + 10);
    const uint16_t division = detail::read_be16(bytes.data() + 12);
    if ((division & 0x8000u) != 0) {
        throw std::runtime_error("SMPTE time division MIDI files are not supported");
    }
    const int tpb = std::max(1, static_cast<int>(division));

    MidiSongData song;
    song.ticks_per_beat = tpb;
    song.bpm = 120.0;

    std::size_t pos = 8 + header_len;
    uint64_t max_track_ticks = 0;
    std::vector<std::pair<int, std::vector<MelodyNote>>> track_notes;

    for (uint16_t tr = 0; tr < num_tracks && pos + 8 <= bytes.size(); ++tr) {
        if (std::string(reinterpret_cast<const char*>(bytes.data() + pos), 4) != "MTrk") {
            break;
        }
        const uint32_t trk_len = detail::read_be32(bytes.data() + pos + 4);
        pos += 8;
        const std::size_t trk_end = std::min(bytes.size(), pos + trk_len);

        uint64_t abs_t = 0;
        uint8_t running_status = 0;
        std::map<int, std::pair<uint64_t, int>> active;  // note -> (start_tick, velocity)
        std::vector<MelodyNote> spans;

        while (pos < trk_end) {
            abs_t += detail::read_vlq(bytes.data(), trk_end, pos);
            if (pos >= trk_end) break;

            uint8_t status = bytes[pos];
            if ((status & 0x80u) != 0) {
                ++pos;
                if (status < 0xF0u) running_status = status;
            } else {
                status = running_status;
            }

            if (status == 0xFFu) {
                if (pos >= trk_end) break;
                const uint8_t meta_type = bytes[pos++];
                const uint32_t len = detail::read_vlq(bytes.data(), trk_end, pos);
                if (pos + len > trk_end) break;
                if (meta_type == 0x58u && len >= 2) {
                    const int num = bytes[pos];
                    const int den = 1 << bytes[pos + 1];
                    song.meters.push_back(MeterEvent{static_cast<double>(abs_t) / static_cast<double>(tpb), num, den});
                } else if (meta_type == 0x51u && len == 3 && abs_t == 0) {
                    const uint32_t us_per_beat = (static_cast<uint32_t>(bytes[pos]) << 16) |
                                                 (static_cast<uint32_t>(bytes[pos + 1]) << 8) |
                                                 static_cast<uint32_t>(bytes[pos + 2]);
                    if (us_per_beat > 0) {
                        song.bpm = 60000000.0 / static_cast<double>(us_per_beat);
                    }
                }
                pos += len;
            } else if (status == 0xF0u || status == 0xF7u) {
                const uint32_t len = detail::read_vlq(bytes.data(), trk_end, pos);
                pos = std::min(trk_end, pos + len);
            } else {
                const uint8_t msg_type = status & 0xF0u;
                if (msg_type == 0xC0u || msg_type == 0xD0u) {
                    if (pos < trk_end) ++pos;
                } else if (msg_type == 0x80u || msg_type == 0x90u || msg_type == 0xA0u ||
                           msg_type == 0xB0u || msg_type == 0xE0u) {
                    if (pos + 2 > trk_end) break;
                    const uint8_t d1 = bytes[pos++];
                    const uint8_t d2 = bytes[pos++];
                    if (msg_type == 0x90u && d2 > 0) {
                        auto it = active.find(d1);
                        if (it != active.end()) {
                            spans.push_back(MelodyNote{
                                static_cast<double>(it->second.first) / static_cast<double>(tpb),
                                static_cast<double>(abs_t) / static_cast<double>(tpb),
                                static_cast<int>(d1),
                                it->second.second,
                            });
                        }
                        active[d1] = {abs_t, static_cast<int>(d2)};
                    } else if (msg_type == 0x80u || (msg_type == 0x90u && d2 == 0)) {
                        auto it = active.find(d1);
                        if (it != active.end()) {
                            spans.push_back(MelodyNote{
                                static_cast<double>(it->second.first) / static_cast<double>(tpb),
                                static_cast<double>(abs_t) / static_cast<double>(tpb),
                                static_cast<int>(d1),
                                it->second.second,
                            });
                            active.erase(it);
                        }
                    }
                }
            }
        }

        for (const auto& [pitch, st_vel] : active) {
            spans.push_back(MelodyNote{
                static_cast<double>(st_vel.first) / static_cast<double>(tpb),
                static_cast<double>(abs_t) / static_cast<double>(tpb),
                pitch,
                st_vel.second,
            });
        }
        if (abs_t > max_track_ticks) max_track_ticks = abs_t;
        if (!spans.empty()) {
            track_notes.emplace_back(static_cast<int>(tr), std::move(spans));
        }
        pos = trk_end;
    }

    if (forced_num > 0 && forced_den > 0) {
        song.meters = {MeterEvent{0.0, forced_num, forced_den}};
    } else if (song.meters.empty()) {
        song.meters = {MeterEvent{0.0, 4, 4}};
    } else {
        std::stable_sort(song.meters.begin(), song.meters.end(),
                         [](const MeterEvent& a, const MeterEvent& b) { return a.beat < b.beat; });
    }

    if (track_notes.empty()) {
        throw std::runtime_error("No notes found in MIDI file: " + path.string());
    }

    std::vector<MelodyNote> chosen_spans;
    if (track_index >= 0) {
        bool found = false;
        for (const auto& [idx, sp] : track_notes) {
            if (idx == track_index) {
                chosen_spans = sp;
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Track has no notes in MIDI file");
        }
    } else {
        double best_mean = -1e9;
        for (const auto& [idx, sp] : track_notes) {
            double sum = 0.0;
            for (const auto& n : sp) sum += static_cast<double>(n.midi);
            const double mean = sum / static_cast<double>(sp.size());
            if (mean > best_mean) {
                best_mean = mean;
                chosen_spans = sp;
            }
        }
    }

    song.melody_notes = skyline_reduce(std::move(chosen_spans));
    song.source_end_quarters = static_cast<double>(max_track_ticks) / static_cast<double>(tpb);
    song.num_quarters = compute_padded_num_quarters(song.melody_notes, song.meters);
    return song;
}

// Write a clean 2-track Standard MIDI File (Melody + Voice-Led Chords with chord symbol text).
inline void write_harmonized_midi_file(
    const std::filesystem::path& out_path,
    const std::vector<VoicedChord>& voiced,
    const std::vector<MelodyNote>& melody_notes,
    double bpm = 120.0,
    const std::vector<MeterEvent>& meters = {},
    bool use_flats = false,
    bool include_melody = true,
    int chord_velocity = 66,
    int bass_velocity = 74) {

    constexpr int tpb = 480;

    struct RawEvent {
        uint64_t tick;
        int order;
        std::vector<uint8_t> bytes;
    };

    auto build_track_chunk = [](std::vector<RawEvent>& evs) {
        std::stable_sort(evs.begin(), evs.end(), [](const RawEvent& a, const RawEvent& b) {
            if (a.tick != b.tick) return a.tick < b.tick;
            return a.order < b.order;
        });
        std::vector<uint8_t> data;
        uint64_t prev = 0;
        for (const auto& e : evs) {
            detail::write_vlq(data, static_cast<uint32_t>(e.tick - prev));
            data.insert(data.end(), e.bytes.begin(), e.bytes.end());
            prev = e.tick;
        }
        // End of Track
        detail::write_vlq(data, 0);
        data.push_back(0xFF);
        data.push_back(0x2F);
        data.push_back(0x00);

        std::vector<uint8_t> chunk;
        chunk.insert(chunk.end(), {'M', 'T', 'r', 'k'});
        detail::write_be32(chunk, static_cast<uint32_t>(data.size()));
        chunk.insert(chunk.end(), data.begin(), data.end());
        return chunk;
    };

    auto make_text_meta = [](uint8_t meta_type, const std::string& text) {
        std::vector<uint8_t> b = {0xFF, meta_type};
        detail::write_vlq(b, static_cast<uint32_t>(text.size()));
        b.insert(b.end(), text.begin(), text.end());
        return b;
    };

    std::vector<std::vector<uint8_t>> tracks;

    // Track 0: Tempo, Time Signature, and optional Melody
    {
        std::vector<RawEvent> evs;
        evs.push_back({0, 0, make_text_meta(0x03, "Melody")});

        const uint32_t us_per_beat = static_cast<uint32_t>(std::llround(60000000.0 / std::max(20.0, bpm)));
        evs.push_back({0, 0, {0xFF, 0x51, 0x03,
                              static_cast<uint8_t>((us_per_beat >> 16) & 0xFF),
                              static_cast<uint8_t>((us_per_beat >> 8) & 0xFF),
                              static_cast<uint8_t>(us_per_beat & 0xFF)}});

        const auto active_meters = meters.empty() ? std::vector<MeterEvent>{{0.0, 4, 4}} : meters;
        for (const auto& m : active_meters) {
            uint8_t den_pow = 2;
            int d = m.beat_unit;
            uint8_t p = 0;
            while (d > 1) { d >>= 1; ++p; }
            if ((1 << p) == m.beat_unit) den_pow = p;
            const uint64_t tick = static_cast<uint64_t>(std::max(0, py_round_int(m.beat * tpb)));
            evs.push_back({tick, 0, {0xFF, 0x58, 0x04, static_cast<uint8_t>(m.beats_per_bar), den_pow, 24, 8}});
        }

        if (include_melody) {
            evs.push_back({0, 1, {0xC0, 0x00}});  // Acoustic Grand Piano on ch 0
            for (const auto& n : melody_notes) {
                const uint64_t st = static_cast<uint64_t>(std::max(0, py_round_int(n.onset * tpb)));
                const uint64_t en = std::max(st + 1, static_cast<uint64_t>(std::max(0, py_round_int(n.offset * tpb))));
                const uint8_t pitch = static_cast<uint8_t>(std::clamp(n.midi, 0, 127));
                const uint8_t vel = static_cast<uint8_t>(std::clamp(n.velocity, 1, 127));
                evs.push_back({st, 2, {0x90, pitch, vel}});
                evs.push_back({en, 1, {0x80, pitch, 0x00}});
            }
        }
        tracks.push_back(build_track_chunk(evs));
    }

    // Track 1: EquiHarm Chords (ch 1)
    {
        std::vector<RawEvent> evs;
        evs.push_back({0, 0, make_text_meta(0x03, "EquiHarm Chords")});
        evs.push_back({0, 1, {0xC1, 0x04}});  // Electric Piano 1 on ch 1

        const int release_gap = std::max(1, tpb / 32);
        for (const auto& vc : voiced) {
            const uint64_t st = static_cast<uint64_t>(std::max(0, py_round_int(vc.event.onset_beat * tpb)));
            const uint64_t raw_en = static_cast<uint64_t>(std::max(0, py_round_int(vc.event.offset_beat * tpb)));
            const uint64_t en = (raw_en > st + static_cast<uint64_t>(release_gap))
                                    ? (raw_en - static_cast<uint64_t>(release_gap))
                                    : (st + 1);
            const std::string sym = chord_to_symbol(vc.event.chord_id, vc.event.bass_pc, use_flats);
            evs.push_back({st, 0, make_text_meta(0x01, sym)});

            const uint8_t bass_p = static_cast<uint8_t>(std::clamp(vc.bass_midi, 0, 127));
            evs.push_back({st, 2, {0x91, bass_p, static_cast<uint8_t>(std::clamp(bass_velocity, 1, 127))}});
            evs.push_back({en, 1, {0x81, bass_p, 0x00}});

            for (int p : vc.upper_notes) {
                if (p == vc.bass_midi) continue;
                const uint8_t up = static_cast<uint8_t>(std::clamp(p, 0, 127));
                evs.push_back({st, 2, {0x91, up, static_cast<uint8_t>(std::clamp(chord_velocity, 1, 127))}});
                evs.push_back({en, 1, {0x81, up, 0x00}});
            }
        }
        tracks.push_back(build_track_chunk(evs));
    }

    std::vector<uint8_t> file_bytes;
    file_bytes.insert(file_bytes.end(), {'M', 'T', 'h', 'd'});
    detail::write_be32(file_bytes, 6);
    detail::write_be16(file_bytes, 1);  // Format 1
    detail::write_be16(file_bytes, static_cast<uint16_t>(tracks.size()));
    detail::write_be16(file_bytes, static_cast<uint16_t>(tpb));
    for (const auto& tr : tracks) {
        file_bytes.insert(file_bytes.end(), tr.begin(), tr.end());
    }

    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to write MIDI file: " + out_path.string());
    }
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
}

}  // namespace chord_gpt::core
