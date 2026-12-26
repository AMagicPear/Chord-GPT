#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "audio/state_exchange.hpp"
#include "core/chord_vocab.hpp"
#include "core/melody_grid.hpp"
#include "core/meter_clock.hpp"
#include "core/viterbi_decoder.hpp"
#include "core/voice_leading.hpp"
#include "inference/model_registry.hpp"
#include "inference/onnx_engine.hpp"

namespace chord_gpt::inference {

struct HarmonizationSnapshot {
    uint64_t generation = 0;
    double bpm = 120.0;
    double length_quarters = 16.0;
    double source_end_quarters = 16.0;
    int chord_steps = 0;
    int chord_stride = 2;
    int inferred_key_id = 0;
    bool use_flats = false;
    double last_onnx_ms = 0.0;
    double last_decode_us = 0.0;
    std::string model_id;
    std::string model_name;
    TimeUnit model_time_unit = TimeUnit::NotatedBeat;
    std::string source_name;
    std::string status_message;

    std::vector<core::MeterEvent> meters;
    std::vector<core::MelodyNote> melody_notes;
    std::vector<int> step_chord_ids;        // [Tc]
    std::vector<uint8_t> locked_mask;       // [Tc]
    std::vector<int> locked_chord_ids;      // [Tc]
    std::vector<core::VoicedChord> voiced;  // Quarter-beat chord events + DP voicings
};

struct InferenceRequest {
    enum class Kind {
        FullInference,  // Melody/meter changed -> run ONNX + cache emissions + Viterbi + DP voicing
        FastRedecode,   // Only locks or decoder params changed -> zero ONNX, microsecond Viterbi + DP
        SwitchModel,    // Hot-swap ONNX model on worker thread, then re-harmonize existing melody
    };

    Kind kind = Kind::FullInference;
    uint64_t request_id = 0;
    ModelSpec target_model;  // Used when kind == SwitchModel
    std::string source_name;
    double bpm = 120.0;
    double source_end_quarters = 0.0;
    std::vector<core::MeterEvent> meters;
    std::vector<core::MelodyNote> melody_notes;
    core::StructuredDecodeConfig decode_cfg;
    std::vector<uint8_t> locked_mask;
    std::vector<int> locked_chord_ids;
};

class InferenceWorker {
public:
    using PublishCallback = std::function<void(const std::shared_ptr<const HarmonizationSnapshot>&)>;

    explicit InferenceWorker(audio::TripleBuffer<audio::AudioTimelineSlot>* audio_buffer = nullptr)
        : audio_buffer_(audio_buffer) {
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~InferenceWorker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    InferenceWorker(const InferenceWorker&) = delete;
    InferenceWorker& operator=(const InferenceWorker&) = delete;

    // Discover bundled + user models, load priors, and load the default ONNX model.
    bool load_assets(
        const std::filesystem::path& assets_dir,
        std::string* error_out = nullptr,
        const std::filesystem::path& user_models_dir = {}) {

        std::lock_guard<std::mutex> lk(engine_mu_);
        try {
            const auto trans_path = assets_dir / "transition_prior.npy";
            const auto key_path = assets_dir / "key_prior.npy";
            const auto dec_path = assets_dir / "decoder.json";

            if (std::filesystem::exists(dec_path)) {
                default_cfg_ = core::load_decoder_config_json(dec_path);
            }
            priors_ = core::load_structured_priors(trans_path, key_path);

            catalog_ = discover_models(assets_dir, user_models_dir);
            if (catalog_.models.empty()) {
                assets_loaded_.store(false, std::memory_order_release);
                if (error_out) *error_out = "No ONNX models found in " + assets_dir.string();
                return false;
            }

            const ModelSpec* initial = &catalog_.models.front();
            for (const auto& m : catalog_.models) {
                if (m.id == catalog_.default_model_id) {
                    initial = &m;
                    break;
                }
            }

            auto engine = std::make_unique<OnnxStructuredEngine>();
            engine->load_spec(*initial);
            model_ = std::move(engine);
            active_spec_ = *initial;
            assets_loaded_.store(true, std::memory_order_release);
            return true;
        } catch (const std::exception& e) {
            assets_loaded_.store(false, std::memory_order_release);
            if (error_out) *error_out = e.what();
            return false;
        }
    }

    std::vector<ModelSpec> available_models() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return catalog_.models;
    }

    ModelSpec active_model() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return active_spec_;
    }

    // Register a custom model in the catalog (if not already present) and return its spec.
    ModelSpec register_custom_model(const std::filesystem::path& onnx_path) {
        ModelSpec spec = make_custom_model_spec(onnx_path);
        std::lock_guard<std::mutex> lk(engine_mu_);
        for (auto& existing : catalog_.models) {
            if (existing.onnx_path == spec.onnx_path) {
                return existing;
            }
        }
        catalog_.models.push_back(spec);
        return spec;
    }

    bool find_model_by_id(const std::string& id, ModelSpec& out) const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        for (const auto& m : catalog_.models) {
            if (m.id == id) {
                out = m;
                return true;
            }
        }
        return false;
    }

    bool is_model_loaded() const noexcept { return assets_loaded_.load(std::memory_order_acquire); }
    bool is_busy() const noexcept { return busy_.load(std::memory_order_acquire); }
    core::StructuredDecodeConfig default_config() const { return default_cfg_; }

    void set_publish_callback(PublishCallback cb) {
        std::lock_guard<std::mutex> lk(cb_mu_);
        on_publish_ = std::move(cb);
    }

    uint64_t submit(InferenceRequest req) {
        const uint64_t id = ++next_request_id_;
        req.request_id = id;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (has_pending_ && pending_.kind == InferenceRequest::Kind::SwitchModel &&
                req.kind != InferenceRequest::Kind::SwitchModel) {
                // Keep pending model switch, update decode/melody fields so both take effect together.
                if (req.kind == InferenceRequest::Kind::FullInference) {
                    pending_.source_name = std::move(req.source_name);
                    pending_.bpm = req.bpm;
                    pending_.source_end_quarters = req.source_end_quarters;
                    pending_.meters = std::move(req.meters);
                    pending_.melody_notes = std::move(req.melody_notes);
                }
                pending_.decode_cfg = req.decode_cfg;
                pending_.locked_mask = std::move(req.locked_mask);
                pending_.locked_chord_ids = std::move(req.locked_chord_ids);
                pending_.request_id = id;
            } else if (has_pending_ && pending_.kind == InferenceRequest::Kind::FullInference &&
                       req.kind == InferenceRequest::Kind::FastRedecode) {
                pending_.decode_cfg = req.decode_cfg;
                pending_.locked_mask = std::move(req.locked_mask);
                pending_.locked_chord_ids = std::move(req.locked_chord_ids);
                pending_.request_id = id;
            } else {
                pending_ = std::move(req);
                has_pending_ = true;
            }
        }
        cv_.notify_one();
        return id;
    }

    std::shared_ptr<const HarmonizationSnapshot> latest_snapshot() const {
        std::lock_guard<std::mutex> lk(snap_mu_);
        return latest_snapshot_;
    }

private:
    void publish_to_audio_buffer(const HarmonizationSnapshot& snap) {
        if (!audio_buffer_) return;
        auto& slot = audio_buffer_->write_slot();
        slot.clear();
        slot.generation = snap.generation;
        slot.length_beats = std::max(4.0, snap.length_quarters);
        slot.bpm = snap.bpm;
        if (!snap.meters.empty()) {
            slot.time_sig_num = snap.meters.front().beats_per_bar;
            slot.time_sig_den = snap.meters.front().beat_unit;
        }

        for (const auto& m : snap.melody_notes) {
            audio::TimedNote tn;
            tn.onset_beat = m.onset;
            tn.offset_beat = std::max(m.onset + 0.05, m.offset);
            tn.midi = static_cast<uint8_t>(std::clamp(m.midi, 0, 127));
            tn.velocity = static_cast<uint8_t>(std::clamp(m.velocity, 1, 127));
            tn.is_melody = 1;
            tn.channel = 1;
            slot.push_note(tn);
        }

        constexpr double kReleaseGap = 1.0 / 32.0;
        for (const auto& vc : snap.voiced) {
            const double st = std::max(0.0, vc.event.onset_beat);
            const double en = std::max(st + 0.05, vc.event.offset_beat - kReleaseGap);

            audio::TimedNote bass_n;
            bass_n.onset_beat = st;
            bass_n.offset_beat = en;
            bass_n.midi = static_cast<uint8_t>(std::clamp(vc.bass_midi, 0, 127));
            bass_n.velocity = 74;
            bass_n.is_melody = 0;
            bass_n.channel = 2;
            slot.push_note(bass_n);

            for (int p : vc.upper_notes) {
                if (p == vc.bass_midi) continue;
                audio::TimedNote cn;
                cn.onset_beat = st;
                cn.offset_beat = en;
                cn.midi = static_cast<uint8_t>(std::clamp(p, 0, 127));
                cn.velocity = 66;
                cn.is_melody = 0;
                cn.channel = 2;
                slot.push_note(cn);
            }
        }
        audio_buffer_->publish();
    }

    void run_loop() {
        while (true) {
            InferenceRequest req;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || has_pending_; });
                if (stop_) break;
                req = std::move(pending_);
                has_pending_ = false;
            }

            busy_.store(true, std::memory_order_release);
            auto snap = std::make_shared<HarmonizationSnapshot>();
            snap->generation = ++generation_;

            try {
                std::lock_guard<std::mutex> eng_lk(engine_mu_);
                bool force_full = (req.kind == InferenceRequest::Kind::FullInference);

                if (req.kind == InferenceRequest::Kind::SwitchModel) {
                    auto new_engine = std::make_unique<OnnxStructuredEngine>();
                    new_engine->load_spec(req.target_model);
                    model_ = std::move(new_engine);
                    active_spec_ = req.target_model;
                    assets_loaded_.store(true, std::memory_order_release);
                    cached_emissions_ = {};
                    force_full = true;
                    if (!req.melody_notes.empty()) {
                        cached_source_name_ = req.source_name;
                        cached_bpm_ = req.bpm > 10.0 ? req.bpm : 120.0;
                        cached_meters_ = req.meters.empty() ? std::vector<core::MeterEvent>{{0.0, 4, 4}} : req.meters;
                        cached_melody_ = req.melody_notes;
                        cached_num_quarters_ = core::compute_padded_num_quarters(cached_melody_, cached_meters_);
                        cached_source_end_ = (req.source_end_quarters > 0.0) ? req.source_end_quarters : cached_num_quarters_;
                    }
                }

                snap->model_id = active_spec_.id;
                snap->model_name = active_spec_.name;
                snap->model_time_unit = active_spec_.time_unit;

                if (!model_ || !model_->is_loaded()) {
                    snap->status_message = "Model not loaded (equiharm_structured.onnx missing)";
                } else {
                    const int stride = model_->chord_stride();
                    if (req.kind == InferenceRequest::Kind::FullInference) {
                        cached_source_name_ = req.source_name;
                        cached_bpm_ = req.bpm > 10.0 ? req.bpm : 120.0;
                        cached_meters_ = req.meters.empty()
                                             ? std::vector<core::MeterEvent>{{0.0, 4, 4}}
                                             : req.meters;
                        cached_melody_ = req.melody_notes;
                        cached_num_quarters_ = core::compute_padded_num_quarters(cached_melody_, cached_meters_);
                        cached_source_end_ = (req.source_end_quarters > 0.0) ? req.source_end_quarters : cached_num_quarters_;
                    }

                    if (force_full || !cached_emissions_.valid()) {
                        if (cached_melody_.empty()) {
                            cached_emissions_ = {};
                            snap->status_message = "Switched to " + active_spec_.name + " — drop a .mid or click Record";
                        } else {
                            core::MelodyGrid grid;
                            if (active_spec_.time_unit == TimeUnit::NotatedBeat) {
                                auto [notated_grid, clock] =
                                    core::midi_grid_to_notated(cached_melody_, cached_num_quarters_, cached_meters_);
                                cached_clock_ = std::move(clock);
                                grid = std::move(notated_grid);
                            } else {
                                cached_clock_ = core::MeterClock({{0.0, 4, 4}}, core::ClockSource::Quarter);
                                grid = core::encode_melody_to_grid(cached_melody_, cached_num_quarters_, cached_meters_);
                            }

                            const auto aligned = core::align_grid_to_stride(grid, stride);
                            const auto t0 = std::chrono::steady_clock::now();
                            cached_emissions_ = model_->run(aligned);
                            const auto t1 = std::chrono::steady_clock::now();
                            last_onnx_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        }
                    }

                    if (cached_emissions_.valid()) {
                        const int Tc = cached_emissions_.chord_steps;
                        std::vector<uint8_t> lock_mask(static_cast<std::size_t>(Tc), 0);
                        std::vector<int> lock_ids(static_cast<std::size_t>(Tc), core::NO_CHORD_ID);
                        const std::size_t copy_n = std::min<std::size_t>(Tc, std::min(req.locked_mask.size(), req.locked_chord_ids.size()));
                        for (std::size_t i = 0; i < copy_n; ++i) {
                            if (req.locked_mask[i] != 0 && req.locked_chord_ids[i] >= 0 &&
                                req.locked_chord_ids[i] < core::TOTAL_CHORD_VOCAB) {
                                lock_mask[i] = 1;
                                lock_ids[i] = req.locked_chord_ids[i];
                            }
                        }

                        const auto tv0 = std::chrono::steady_clock::now();
                        const auto decoded = core::decode_from_cached_emissions(
                            cached_emissions_, req.decode_cfg, &priors_, &lock_mask, &lock_ids);

                        auto events = core::grid_to_chord_events(
                            decoded.chord_ids, &decoded.bass_pcs, &decoded.onsets, stride, core::FRAMES_PER_BEAT);
                        if (active_spec_.time_unit == TimeUnit::NotatedBeat) {
                            for (auto& ev : events) {
                                ev.onset_beat = cached_clock_.notated_to_quarter(ev.onset_beat);
                                ev.offset_beat = cached_clock_.notated_to_quarter(ev.offset_beat);
                            }
                        }
                        events = core::clip_events_to_end(events, cached_source_end_);
                        auto voiced = core::voice_chord_progression(events, &cached_melody_);
                        const auto tv1 = std::chrono::steady_clock::now();
                        const double decode_us = std::chrono::duration<double, std::micro>(tv1 - tv0).count();

                        snap->bpm = cached_bpm_;
                        snap->length_quarters = cached_num_quarters_;
                        snap->source_end_quarters = cached_source_end_;
                        snap->chord_steps = Tc;
                        snap->chord_stride = stride;
                        snap->inferred_key_id = decoded.inferred_key_id;
                        snap->use_flats = decoded.use_flats;
                        snap->last_onnx_ms = last_onnx_ms_;
                        snap->last_decode_us = decode_us;
                        snap->source_name = cached_source_name_;
                        snap->meters = cached_meters_;
                        snap->melody_notes = cached_melody_;
                        snap->step_chord_ids = decoded.chord_ids;
                        snap->locked_mask = std::move(lock_mask);
                        snap->locked_chord_ids = std::move(lock_ids);
                        snap->voiced = std::move(voiced);
                        snap->status_message =
                            (req.kind == InferenceRequest::Kind::FastRedecode)
                                ? ("[" + active_spec_.name + "] Re-decoded in " +
                                   std::to_string(static_cast<int>(decode_us)) + " us (0 ms NN)")
                                : ("[" + active_spec_.name + "] " +
                                   std::to_string(static_cast<int>(last_onnx_ms_)) + " ms NN + " +
                                   std::to_string(static_cast<int>(decode_us)) + " us Viterbi");
                    }
                }
            } catch (const std::exception& e) {
                snap->status_message = std::string("Error: ") + e.what();
            }

            publish_to_audio_buffer(*snap);

            {
                std::lock_guard<std::mutex> slk(snap_mu_);
                latest_snapshot_ = snap;
            }

            PublishCallback cb;
            {
                std::lock_guard<std::mutex> clk(cb_mu_);
                cb = on_publish_;
            }
            if (cb) {
                cb(snap);
            }

            busy_.store(false, std::memory_order_release);
        }
    }

    audio::TripleBuffer<audio::AudioTimelineSlot>* audio_buffer_ = nullptr;

    mutable std::mutex engine_mu_;
    ModelCatalog catalog_;
    ModelSpec active_spec_;
    std::unique_ptr<InferenceModel> model_;
    core::StructuredPriors priors_;
    core::StructuredDecodeConfig default_cfg_;

    // Cached neural emissions for microsecond re-decode without re-running ONNX
    core::CachedNeuralEmissions cached_emissions_;
    core::MeterClock cached_clock_;
    std::vector<core::MeterEvent> cached_meters_;
    std::vector<core::MelodyNote> cached_melody_;
    std::string cached_source_name_;
    double cached_bpm_ = 120.0;
    double cached_num_quarters_ = 16.0;
    double cached_source_end_ = 16.0;
    double last_onnx_ms_ = 0.0;

    std::mutex mu_;
    std::condition_variable cv_;
    InferenceRequest pending_;
    bool has_pending_ = false;
    bool stop_ = false;

    mutable std::mutex snap_mu_;
    std::shared_ptr<const HarmonizationSnapshot> latest_snapshot_;

    std::mutex cb_mu_;
    PublishCallback on_publish_;

    std::atomic<uint64_t> next_request_id_{0};
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> assets_loaded_{false};
    std::atomic<bool> busy_{false};
    std::thread worker_;
};

}  // namespace chord_gpt::inference
