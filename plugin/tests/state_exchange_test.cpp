#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#include "audio/preview_synth.hpp"
#include "audio/state_exchange.hpp"
#include "core/midi_io.hpp"
#include "inference/inference_worker.hpp"

int main(int argc, char** argv) {
    using namespace chord_gpt;

    // 1. TripleBuffer lock-free concurrency test
    {
        audio::TripleBuffer<audio::AudioTimelineSlot> tb;
        std::atomic<bool> done{false};
        std::thread writer([&]() {
            for (uint64_t gen = 1; gen <= 2000; ++gen) {
                auto& s = tb.write_slot();
                s.clear();
                s.generation = gen;
                s.length_beats = static_cast<double>(gen % 64 + 4);
                s.push_note(audio::TimedNote{0.0, 1.0, static_cast<uint8_t>(gen % 128), 80, 0, 1});
                tb.publish();
            }
            done.store(true, std::memory_order_release);
        });

        uint64_t last_gen = 0;
        while (!done.load(std::memory_order_acquire)) {
            const auto& r = tb.read_slot();
            assert(r.generation >= last_gen);
            if (r.generation > 0) {
                assert(r.note_count == 1);
                assert(r.notes[0].midi == static_cast<uint8_t>(r.generation % 128));
            }
            last_gen = r.generation;
        }
        writer.join();
        const auto& final_slot = tb.read_slot();
        assert(final_slot.generation == 2000);
    }

    // 2. SPSC ring buffer test
    {
        audio::SpscRingBuffer<audio::CapturedMidiEvent, 64> q;
        for (int i = 0; i < 63; ++i) {
            assert(q.push(audio::CapturedMidiEvent{static_cast<double>(i), static_cast<uint8_t>(60 + (i % 12)), 90, 1}));
        }
        assert(!q.push(audio::CapturedMidiEvent{}));  // full
        for (int i = 0; i < 63; ++i) {
            audio::CapturedMidiEvent ev;
            assert(q.pop(ev));
            assert(ev.beat == static_cast<double>(i));
        }
        audio::CapturedMidiEvent dummy;
        assert(!q.pop(dummy));
    }

    // 3. PreviewSynth polyphony & NaN-free rendering test
    {
        audio::PreviewSynth synth;
        synth.prepare(48000.0);
        synth.note_on(48, 80, false);
        synth.note_on(60, 70, false);
        synth.note_on(64, 70, false);
        synth.note_on(67, 70, false);
        synth.note_on(72, 95, true);

        std::vector<float> left(512, 0.0f);
        std::vector<float> right(512, 0.0f);
        synth.render(left.data(), right.data(), 512, 0.7f);

        float peak = 0.0f;
        for (int i = 0; i < 512; ++i) {
            assert(std::isfinite(left[i]) && std::isfinite(right[i]));
            peak = std::max(peak, std::abs(left[i]));
        }
        assert(peak > 0.01f && peak <= 1.0f);
    }

    // 4. End-to-end InferenceWorker async FullInference + FastRedecode + TripleBuffer publish
    {
        const std::filesystem::path repo_root = (argc > 1) ? std::filesystem::path(argv[1])
                                                           : std::filesystem::path(CHORD_GPT_REPO_ROOT);
        audio::TripleBuffer<audio::AudioTimelineSlot> audio_buf;
        inference::InferenceWorker worker(&audio_buf);
        std::string err;
        const bool ok = worker.load_assets(repo_root / "plugin/assets", &err);
        if (!ok) {
            std::cerr << "Failed to load assets: " << err << "\n";
            return 1;
        }

        std::mutex mu;
        std::condition_variable cv;
        int published = 0;
        worker.set_publish_callback([&](const std::shared_ptr<const inference::HarmonizationSnapshot>&) {
            std::lock_guard<std::mutex> lk(mu);
            ++published;
            cv.notify_one();
        });

        const auto song = core::load_midi_file(repo_root / "data/green.mid");
        inference::InferenceRequest req;
        req.kind = inference::InferenceRequest::Kind::FullInference;
        req.source_name = "green.mid";
        req.bpm = song.bpm;
        req.source_end_quarters = song.source_end_quarters;
        req.meters = song.meters;
        req.melody_notes = song.melody_notes;
        req.decode_cfg = worker.default_config();
        worker.submit(std::move(req));

        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return published >= 1; });
        }

        auto snap1 = worker.latest_snapshot();
        assert(snap1 && !snap1->voiced.empty());
        const auto& slot1 = audio_buf.read_slot();
        assert(slot1.generation == snap1->generation);
        assert(slot1.note_count > 0);

        // Now trigger FastRedecode with a locked chord at step 0..8 (C major = 0)
        inference::InferenceRequest fast;
        fast.kind = inference::InferenceRequest::Kind::FastRedecode;
        fast.decode_cfg = worker.default_config();
        fast.locked_mask.assign(static_cast<std::size_t>(snap1->chord_steps), 0);
        fast.locked_chord_ids.assign(static_cast<std::size_t>(snap1->chord_steps), core::NO_CHORD_ID);
        for (int t = 0; t < std::min(8, snap1->chord_steps); ++t) {
            fast.locked_mask[t] = 1;
            fast.locked_chord_ids[t] = 0;  // C major
        }
        worker.submit(std::move(fast));

        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return published >= 2; });
        }

        auto snap2 = worker.latest_snapshot();
        assert(snap2 && snap2->generation > snap1->generation);
        assert(snap2->step_chord_ids[0] == 0);
        assert(snap2->last_decode_us < 50000.0);  // well under 50ms (typically <1ms)

        const auto& slot2 = audio_buf.read_slot();
        assert(slot2.generation == snap2->generation);

        std::cout << "[PASS] InferenceWorker async FullInference (" << snap1->last_onnx_ms
                  << " ms) + FastRedecode (" << snap2->last_decode_us
                  << " us) + Lock-Free TripleBuffer verified.\n";

        // 5. Verify hot-swapping across every bundled model version (including NotatedBeat + LegacyQuarter)
        const auto models = worker.available_models();
        assert(models.size() >= 4);
        int expected_pub = published;
        for (const auto& m : models) {
            if (m.id == snap2->model_id) continue;
            inference::InferenceRequest sw;
            sw.kind = inference::InferenceRequest::Kind::SwitchModel;
            sw.target_model = m;
            sw.decode_cfg = worker.default_config();
            worker.submit(std::move(sw));

            ++expected_pub;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return published >= expected_pub; });
            }
            auto sw_snap = worker.latest_snapshot();
            assert(sw_snap && sw_snap->model_id == m.id);
            assert(!sw_snap->voiced.empty());
            std::cout << "[PASS] Hot-switched model -> " << m.name
                      << " (" << sw_snap->last_onnx_ms << " ms NN, "
                      << sw_snap->voiced.size() << " chords)\n";
        }
    }

    std::cout << "Chord-GPT state exchange & worker tests passed\n";
    return 0;
}
