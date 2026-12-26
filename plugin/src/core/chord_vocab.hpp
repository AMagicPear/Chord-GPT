#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace chord_gpt::core {

constexpr int NUM_QUALITIES = 26;
constexpr int NUM_PITCH_CLASSES = 12;
constexpr int NUM_CHORD_CLASSES = NUM_PITCH_CLASSES * NUM_QUALITIES;  // 312
constexpr int NO_CHORD_ID = NUM_CHORD_CLASSES;                        // 312
constexpr int TOTAL_CHORD_VOCAB = NUM_CHORD_CLASSES + 1;              // 313
constexpr int NO_ROOT_ID = 12;
constexpr int NO_QUALITY_ID = NUM_QUALITIES;
constexpr int NO_BASS_ID = 12;
constexpr int NUM_MODES = 7;
constexpr int NUM_KEYS = NUM_PITCH_CLASSES * NUM_MODES;  // 84

constexpr int FRAMES_PER_BEAT = 4;
constexpr int MEL_REST_PC = 12;
constexpr int IV_NONE_ID = 25;
constexpr int NUM_METERS = 8;
constexpr int NUM_SCALAR_FEATS = 27;

enum class TriadFamily : uint8_t {
    Maj = 0,
    Min = 1,
    Dim = 2,
    Aug = 3,
    Sus = 4,
    Power = 5,
};

struct ChordQuality {
    int id;
    const char* name;
    const char* symbol;
    int num_pcs;
    std::array<int, 5> pcs;        // sorted relative pitch classes in 1..11
    int num_intervals;
    std::array<int, 5> intervals;  // canonical root-position semitone offsets (excluding 0)
    TriadFamily triad;
};

constexpr std::array<ChordQuality, NUM_QUALITIES> CANONICAL_QUALITIES = {{
    {0,  "maj",      "",         2, {4, 7, 0, 0, 0},     2, {4, 7, 0, 0, 0},      TriadFamily::Maj},
    {1,  "min",      "m",        2, {3, 7, 0, 0, 0},     2, {3, 7, 0, 0, 0},      TriadFamily::Min},
    {2,  "min7",     "m7",       3, {3, 7, 10, 0, 0},    3, {3, 7, 10, 0, 0},     TriadFamily::Min},
    {3,  "dom7",     "7",        3, {4, 7, 10, 0, 0},    3, {4, 7, 10, 0, 0},     TriadFamily::Maj},
    {4,  "maj7",     "maj7",     3, {4, 7, 11, 0, 0},    3, {4, 7, 11, 0, 0},     TriadFamily::Maj},
    {5,  "sus4",     "sus4",     2, {5, 7, 0, 0, 0},     2, {5, 7, 0, 0, 0},      TriadFamily::Sus},
    {6,  "add9",     "add9",     3, {2, 4, 7, 0, 0},     3, {4, 7, 14, 0, 0},     TriadFamily::Maj},
    {7,  "dim",      "dim",      2, {3, 6, 0, 0, 0},     2, {3, 6, 0, 0, 0},      TriadFamily::Dim},
    {8,  "sus2",     "sus2",     2, {2, 7, 0, 0, 0},     2, {2, 7, 0, 0, 0},      TriadFamily::Sus},
    {9,  "m7b5",     "m7b5",     3, {3, 6, 10, 0, 0},    3, {3, 6, 10, 0, 0},     TriadFamily::Dim},
    {10, "7sus4",    "7sus4",    3, {5, 7, 10, 0, 0},    3, {5, 7, 10, 0, 0},     TriadFamily::Sus},
    {11, "min9",     "m9",       4, {2, 3, 7, 10, 0},    4, {3, 7, 10, 14, 0},    TriadFamily::Min},
    {12, "madd9",    "madd9",    3, {2, 3, 7, 0, 0},     3, {3, 7, 14, 0, 0},     TriadFamily::Min},
    {13, "maj9",     "maj9",     4, {2, 4, 7, 11, 0},    4, {4, 7, 11, 14, 0},    TriadFamily::Maj},
    {14, "dom11",    "11",       5, {2, 4, 5, 7, 10},    5, {4, 7, 10, 14, 17},   TriadFamily::Maj},
    {15, "7sus2",    "7sus2",    3, {2, 7, 10, 0, 0},    3, {2, 7, 10, 0, 0},     TriadFamily::Sus},
    {16, "min11",    "m11",      5, {2, 3, 5, 7, 10},    5, {3, 7, 10, 14, 17},   TriadFamily::Min},
    {17, "maj7sus2", "maj7sus2", 3, {2, 7, 11, 0, 0},    3, {2, 7, 11, 0, 0},     TriadFamily::Sus},
    {18, "dim7",     "dim7",     3, {3, 6, 9, 0, 0},     3, {3, 6, 9, 0, 0},      TriadFamily::Dim},
    {19, "dom9",     "9",        4, {2, 4, 7, 10, 0},    4, {4, 7, 10, 14, 0},    TriadFamily::Maj},
    {20, "sus24",    "sus24",    3, {2, 5, 7, 0, 0},     3, {2, 5, 7, 0, 0},      TriadFamily::Sus},
    {21, "power",    "5",        1, {7, 0, 0, 0, 0},     1, {7, 0, 0, 0, 0},      TriadFamily::Power},
    {22, "aug",      "aug",      2, {4, 8, 0, 0, 0},     2, {4, 8, 0, 0, 0},      TriadFamily::Aug},
    {23, "maj6",     "6",        3, {4, 7, 9, 0, 0},     3, {4, 7, 9, 0, 0},      TriadFamily::Maj},
    {24, "minmaj7",  "mMaj7",    3, {3, 7, 11, 0, 0},    3, {3, 7, 11, 0, 0},     TriadFamily::Min},
    {25, "dom7b9",   "7b9",      4, {1, 4, 7, 10, 0},    4, {4, 7, 10, 13, 0},    TriadFamily::Maj},
}};

constexpr std::array<const char*, NUM_PITCH_CLASSES> PC_NAMES_SHARP = {
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
};

constexpr std::array<const char*, NUM_PITCH_CLASSES> PC_NAMES_FLAT = {
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
};

constexpr std::array<const char*, NUM_MODES> MODE_NAMES = {
    "major", "minor", "mixolydian", "dorian", "phrygian", "lydian", "other"
};

constexpr int py_mod(int a, int m) {
    int r = a % m;
    return r < 0 ? r + m : r;
}

constexpr int mod12(int x) {
    return py_mod(x, 12);
}

inline int py_round_int(double x) {
    // IEEE-754 round-half-to-even, matching Python 3 round(float).
    const double f = std::floor(x);
    const double diff = x - f;
    if (diff > 0.5) return static_cast<int>(f) + 1;
    if (diff < 0.5) return static_cast<int>(f);
    const int fi = static_cast<int>(f);
    return (fi % 2 == 0) ? fi : (fi + 1);
}

constexpr std::pair<int, int> decode_chord_id(int chord_id) {
    if (chord_id == NO_CHORD_ID || chord_id < 0 || chord_id >= NUM_CHORD_CLASSES) {
        return {NO_ROOT_ID, NO_QUALITY_ID};
    }
    return {chord_id / NUM_QUALITIES, chord_id % NUM_QUALITIES};
}

constexpr int encode_chord_id(int root_pc, int quality_id) {
    if (root_pc < 0 || root_pc >= NUM_PITCH_CLASSES || quality_id < 0 || quality_id >= NUM_QUALITIES) {
        return NO_CHORD_ID;
    }
    return root_pc * NUM_QUALITIES + quality_id;
}

constexpr int transpose_chord_id(int chord_id, int semitones) {
    if (chord_id == NO_CHORD_ID || chord_id < 0 || chord_id >= NUM_CHORD_CLASSES) {
        return NO_CHORD_ID;
    }
    auto [r, q] = decode_chord_id(chord_id);
    return mod12(r + semitones) * NUM_QUALITIES + q;
}

constexpr std::array<std::array<float, 12>, TOTAL_CHORD_VOCAB> make_chord_chroma_matrix() {
    std::array<std::array<float, 12>, TOTAL_CHORD_VOCAB> mat{};
    for (int r = 0; r < 12; ++r) {
        for (int q = 0; q < NUM_QUALITIES; ++q) {
            const int cid = r * NUM_QUALITIES + q;
            mat[cid][r] = 1.0f;
            for (int i = 0; i < CANONICAL_QUALITIES[q].num_pcs; ++i) {
                mat[cid][(r + CANONICAL_QUALITIES[q].pcs[i]) % 12] = 1.0f;
            }
        }
    }
    return mat;
}

inline constexpr auto CHORD_CHROMA_MATRIX = make_chord_chroma_matrix();

inline bool tonic_prefers_flats(int tonic_pc) {
    return tonic_pc == 1 || tonic_pc == 3 || tonic_pc == 5 || tonic_pc == 8 || tonic_pc == 10;
}

inline std::string chord_to_symbol(int chord_id, int bass_pc = NO_BASS_ID, bool use_flats = false) {
    if (chord_id == NO_CHORD_ID || chord_id < 0 || chord_id >= NUM_CHORD_CLASSES) {
        return "N.C.";
    }
    auto [r, q] = decode_chord_id(chord_id);
    const auto& names = use_flats ? PC_NAMES_FLAT : PC_NAMES_SHARP;
    std::string sym = std::string(names[r]) + CANONICAL_QUALITIES[q].symbol;
    if (bass_pc >= 0 && bass_pc < 12 && bass_pc != r) {
        sym += "/";
        sym += names[bass_pc];
    }
    return sym;
}

inline std::string key_id_to_string(int key_id) {
    if (key_id < 0 || key_id >= NUM_KEYS) {
        return "C major";
    }
    const int tonic = key_id / NUM_MODES;
    const int mode = key_id % NUM_MODES;
    const auto& names = tonic_prefers_flats(tonic) ? PC_NAMES_FLAT : PC_NAMES_SHARP;
    return std::string(names[tonic]) + " " + MODE_NAMES[mode];
}

}  // namespace chord_gpt::core
