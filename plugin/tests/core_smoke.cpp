#include <cassert>
#include <cmath>
#include <iostream>

#include "core/chord_vocab.hpp"
#include "core/melody_grid.hpp"
#include "core/meter_clock.hpp"
#include "core/viterbi_decoder.hpp"
#include "core/voice_leading.hpp"

int main() {
    using namespace chord_gpt::core;

    assert(chord_to_symbol(encode_chord_id(0, 0)) == "C");
    assert(chord_to_symbol(encode_chord_id(9, 2)) == "Am7");
    assert(chord_to_symbol(encode_chord_id(7, 3), 11) == "G7/B");
    assert(chord_to_symbol(NO_CHORD_ID) == "N.C.");

    MeterClock clock({{0.0, 6, 8}});
    assert(std::abs(clock.quarter_to_notated(3.0) - 6.0) < 1e-12);
    assert(std::abs(clock.notated_to_quarter(6.0) - 3.0) < 1e-12);

    std::vector<MelodyNote> notes = {{0.0, 1.0, 60, 90}, {1.0, 2.0, 64, 90}, {2.0, 4.0, 67, 90}};
    auto [grid, clk] = midi_grid_to_notated(notes, 4.0, {{0.0, 4, 4}});
    assert(grid.T == 16);
    assert(grid.mel_pc[0] == 0);
    assert(grid.mel_pc[4] == 4);
    assert(grid.mel_pc[8] == 7);

    auto voiced = voice_chord_progression({{0.0, 2.0, encode_chord_id(0, 0), 0}, {2.0, 4.0, encode_chord_id(7, 3), 7}}, &notes);
    assert(voiced.size() == 2);
    assert(!voiced[0].upper_notes.empty());

    std::cout << "Chord-GPT core smoke test passed\n";
    return 0;
}
