#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace chord_gpt::audio {

// Flat POD note event for zero-allocation real-time playback & MIDI Out.
struct TimedNote {
    double onset_beat = 0.0;
    double offset_beat = 0.0;
    uint8_t midi = 60;
    uint8_t velocity = 72;
    uint8_t is_melody = 0;  // 1 = melody, 0 = chord/bass accompaniment
    uint8_t channel = 1;    // 1-based MIDI channel
};

struct AudioTimelineSlot {
    static constexpr std::size_t kMaxNotes = 4096;

    std::array<TimedNote, kMaxNotes> notes{};
    std::size_t note_count = 0;
    double length_beats = 16.0;
    double bpm = 120.0;
    int time_sig_num = 4;
    int time_sig_den = 4;
    uint64_t generation = 0;

    void clear() noexcept {
        note_count = 0;
        length_beats = 16.0;
    }

    bool push_note(const TimedNote& n) noexcept {
        if (note_count >= kMaxNotes) return false;
        notes[note_count++] = n;
        return true;
    }
};

// Lock-free wait-free Triple Buffer.
// Writer fills back slot and calls publish(); audio thread calls read() with zero locks,
// zero heap allocation, and zero deallocation/refcount drops.
template <typename T>
class TripleBuffer {
public:
    TripleBuffer() = default;

    // Writer thread: get writable slot.
    T& write_slot() noexcept { return slots_[write_idx_]; }

    // Writer thread: atomically publish write_slot() for the reader.
    void publish() noexcept {
        const uint8_t desired = static_cast<uint8_t>(write_idx_ | kDirtyBit);
        const uint8_t prev = shared_.exchange(desired, std::memory_order_acq_rel);
        write_idx_ = static_cast<uint8_t>(prev & kIndexMask);
    }

    // Audio (reader) thread: acquire latest published slot if dirty, and return const ref.
    const T& read_slot() noexcept {
        const uint8_t cur = shared_.load(std::memory_order_acquire);
        if ((cur & kDirtyBit) != 0) {
            const uint8_t prev = shared_.exchange(read_idx_, std::memory_order_acq_rel);
            read_idx_ = static_cast<uint8_t>(prev & kIndexMask);
        }
        return slots_[read_idx_];
    }

private:
    static constexpr uint8_t kIndexMask = 0x03u;
    static constexpr uint8_t kDirtyBit = 0x04u;

    std::array<T, 3> slots_{};
    uint8_t write_idx_ = 0;
    std::atomic<uint8_t> shared_{1};
    uint8_t read_idx_ = 2;
};

struct CapturedMidiEvent {
    double beat = 0.0;
    uint8_t midi = 60;
    uint8_t velocity = 90;
    uint8_t is_note_on = 1;
};

// Lock-free Single-Producer Single-Consumer ring buffer for MIDI capture (Audio -> UI/Worker).
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two");

public:
    bool push(const T& item) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        const std::size_t next = (h + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;  // full
        }
        buffer_[h] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& out) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire)) {
            return false;  // empty
        }
        out = buffer_[t];
        tail_.store((t + 1) & kMask, std::memory_order_release);
        return true;
    }

    void reset() noexcept {
        tail_.store(head_.load(std::memory_order_acquire), std::memory_order_release);
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;
    std::array<T, Capacity> buffer_{};
    std::atomic<std::size_t> head_{0};
    std::atomic<std::size_t> tail_{0};
};

}  // namespace chord_gpt::audio
