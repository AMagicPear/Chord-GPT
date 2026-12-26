#include "audio/plugin_processor.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#if JUCE_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/midi_io.hpp"
#include "ui/plugin_editor.hpp"

namespace chord_gpt::audio {

namespace {

constexpr const char* kParamChangeWeight = "change_weight";
constexpr const char* kParamChangeBias = "change_bias";
constexpr const char* kParamTransitionWeight = "transition_weight";
constexpr const char* kParamMelodyWeight = "melody_weight";
constexpr const char* kParamPreviewEnabled = "preview_enabled";
constexpr const char* kParamPreviewMelody = "preview_melody";
constexpr const char* kParamMidiOutEnabled = "midi_out_enabled";
constexpr const char* kParamPreviewGain = "preview_gain";

}  // namespace

juce::AudioProcessorValueTreeState::ParameterLayout ChordGPTAudioProcessor::createParameterLayout() {
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{kParamChangeWeight, 1}, "Harmonic Stability",
        juce::NormalisableRange<float>(0.0f, 5.0f, 0.05f), 2.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{kParamChangeBias, 1}, "Change Density",
        juce::NormalisableRange<float>(-3.0f, 3.0f, 0.05f), 0.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{kParamTransitionWeight, 1}, "Transition Prior",
        juce::NormalisableRange<float>(0.0f, 1.5f, 0.02f), 0.2f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{kParamMelodyWeight, 1}, "Melody Fit",
        juce::NormalisableRange<float>(0.0f, 1.5f, 0.02f), 0.3f));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{kParamPreviewEnabled, 1}, "Preview Synth", true));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{kParamPreviewMelody, 1}, "Preview Melody", true));
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{kParamMidiOutEnabled, 1}, "MIDI Out", true));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{kParamPreviewGain, 1}, "Preview Volume",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.72f));
    return {params.begin(), params.end()};
}

namespace {

std::filesystem::path juceFileToFsPath(const juce::File& file) {
#if JUCE_WINDOWS
    return std::filesystem::path(file.getFullPathName().toWideCharPointer());
#else
    return std::filesystem::path(file.getFullPathName().toStdString());
#endif
}

void preloadBundledOnnxRuntime() {
#if JUCE_WINDOWS
    static std::once_flag once;
    std::call_once(once, []() {
        const auto exe_dir = juceFileToFsPath(
            juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory());
        const auto ort_dll = exe_dir / L"onnxruntime.dll";
        std::error_code ec;
        if (std::filesystem::exists(ort_dll, ec)) {
            ::LoadLibraryExW(ort_dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    });
#endif
}

}  // namespace

std::filesystem::path ChordGPTAudioProcessor::locateAssetsDirectory() {
    std::vector<std::filesystem::path> candidates;

    const auto exe_file = juce::File::getSpecialLocation(juce::File::currentExecutableFile);
    const std::filesystem::path exe_dir = juceFileToFsPath(exe_file.getParentDirectory());
    // macOS bundle: Contents/MacOS/<binary> -> Contents/Resources/assets
    // Windows VST3: Contents/x86_64-win/<binary> -> Contents/Resources/assets
    candidates.push_back(exe_dir.parent_path() / "Resources" / "assets");
    candidates.push_back(exe_dir / "assets");

    const auto app_file = juce::File::getSpecialLocation(juce::File::currentApplicationFile);
    const std::filesystem::path app_path = juceFileToFsPath(app_file);
    candidates.push_back(app_path / "Contents" / "Resources" / "assets");
    candidates.push_back(app_path.parent_path() / "assets");

#ifdef CHORD_GPT_DEFAULT_ASSETS_DIR
    candidates.push_back(std::filesystem::path(CHORD_GPT_DEFAULT_ASSETS_DIR));
#endif

    for (const auto& dir : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(dir / "equiharm_structured.onnx", ec)) {
            return dir;
        }
    }
    return candidates.empty() ? std::filesystem::path{} : candidates.front();
}

std::filesystem::path ChordGPTAudioProcessor::locateUserModelsDirectory() {
    const auto app_data = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    return juceFileToFsPath(app_data.getChildFile("Application Support/Chord-GPT/models"));
#else
    return juceFileToFsPath(app_data.getChildFile("Chord-GPT/models"));
#endif
}

ChordGPTAudioProcessor::ChordGPTAudioProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts_(*this, nullptr, "ChordGPTParams", createParameterLayout()),
      worker_(&audio_timeline_) {

    preloadBundledOnnxRuntime();

    apvts_.addParameterListener(kParamChangeWeight, this);
    apvts_.addParameterListener(kParamChangeBias, this);
    apvts_.addParameterListener(kParamTransitionWeight, this);
    apvts_.addParameterListener(kParamMelodyWeight, this);

    worker_.set_publish_callback([this](const std::shared_ptr<const inference::HarmonizationSnapshot>& snap) {
        if (snap && snap->chord_steps > 0) {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (static_cast<int>(locked_mask_.size()) != snap->chord_steps) {
                locked_mask_ = snap->locked_mask;
                locked_chord_ids_ = snap->locked_chord_ids;
            }
        }
        ui_change_counter_.fetch_add(1, std::memory_order_release);
    });

    const auto assets_dir = locateAssetsDirectory();
    const auto user_models_dir = locateUserModelsDirectory();
    std::string err;
    if (worker_.load_assets(assets_dir, &err, user_models_dir)) {
        const auto active = worker_.active_model();
        init_status_ = active.name + " ready (" + std::to_string(worker_.available_models().size()) + " models available)";
    } else {
        init_status_ = "Model load failed: " + err;
    }
}

ChordGPTAudioProcessor::~ChordGPTAudioProcessor() {
    apvts_.removeParameterListener(kParamChangeWeight, this);
    apvts_.removeParameterListener(kParamChangeBias, this);
    apvts_.removeParameterListener(kParamTransitionWeight, this);
    apvts_.removeParameterListener(kParamMelodyWeight, this);
}

void ChordGPTAudioProcessor::prepareToPlay(double sampleRate, int /*samplesPerBlock*/) {
    sample_rate_ = std::max(8000.0, sampleRate);
    preview_synth_.prepare(sample_rate_);
    active_melody_notes_.fill(false);
    active_chord_notes_.fill(false);
    prev_beat_ = -1.0;
    was_playing_ = false;
}

void ChordGPTAudioProcessor::releaseResources() {
    preview_synth_.reset();
    active_melody_notes_.fill(false);
    active_chord_notes_.fill(false);
}

bool ChordGPTAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto& out = layouts.getMainOutputChannelSet();
    return out == juce::AudioChannelSet::stereo() || out == juce::AudioChannelSet::mono();
}

void ChordGPTAudioProcessor::flushAllActiveNotes(juce::MidiBuffer& midiOut, int sampleOffset) noexcept {
    const bool midi_out_on = apvts_.getRawParameterValue(kParamMidiOutEnabled)->load() > 0.5f;
    for (int p = 0; p < 128; ++p) {
        if (active_chord_notes_[p]) {
            preview_synth_.note_off(p, false);
            if (midi_out_on) {
                midiOut.addEvent(juce::MidiMessage::noteOff(1, p), sampleOffset);
            }
            active_chord_notes_[p] = false;
        }
        if (active_melody_notes_[p]) {
            preview_synth_.note_off(p, true);
            active_melody_notes_[p] = false;
        }
    }
}

void ChordGPTAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    buffer.clear();

    const int num_samples = buffer.getNumSamples();
    if (num_samples <= 0) return;

    // 1. Read host playhead (or fallback to internal Standalone transport)
    const auto& slot = audio_timeline_.read_slot();
    double bpm = slot.bpm > 10.0 ? slot.bpm : 120.0;
    bool playing = false;
    double block_start_beat = internal_playhead_beat_.load(std::memory_order_relaxed);
    bool using_host = false;

    if (auto* ph = getPlayHead()) {
        if (auto pos = ph->getPosition()) {
            if (auto host_bpm = pos->getBpm(); host_bpm.hasValue() && *host_bpm > 10.0) {
                bpm = *host_bpm;
                last_host_bpm_.store(bpm, std::memory_order_relaxed);
            }
            if (auto ts = pos->getTimeSignature(); ts.hasValue() && ts->numerator > 0 && ts->denominator > 0) {
                last_host_ts_num_.store(ts->numerator, std::memory_order_relaxed);
                last_host_ts_den_.store(ts->denominator, std::memory_order_relaxed);
            }
            if (pos->getIsPlaying() && pos->getPpqPosition().hasValue()) {
                playing = true;
                using_host = true;
                block_start_beat = *pos->getPpqPosition();
            }
        }
    }

    host_playing_.store(using_host, std::memory_order_relaxed);
    if (!using_host) {
        playing = internal_playing_.load(std::memory_order_acquire);
    }

    const double beats_per_sample = (bpm / 60.0) / sample_rate_;
    const double block_beats = static_cast<double>(num_samples) * beats_per_sample;

    // 2. Capture incoming MIDI notes into lock-free SPSC queue when armed
    const bool capturing = capture_armed_.load(std::memory_order_acquire);
    if (capturing) {
        for (const auto metadata : midiMessages) {
            const auto msg = metadata.getMessage();
            const double ev_beat = block_start_beat + static_cast<double>(metadata.samplePosition) * beats_per_sample;
            if (msg.isNoteOn()) {
                double expected = -1.0;
                capture_origin_beat_.compare_exchange_strong(expected, ev_beat, std::memory_order_acq_rel);
                CapturedMidiEvent ev;
                ev.beat = ev_beat;
                ev.midi = static_cast<uint8_t>(msg.getNoteNumber());
                ev.velocity = static_cast<uint8_t>(std::max(1, static_cast<int>(msg.getVelocity())));
                ev.is_note_on = 1;
                if (capture_queue_.push(ev)) {
                    captured_note_count_.fetch_add(1, std::memory_order_relaxed);
                }
                if (apvts_.getRawParameterValue(kParamPreviewEnabled)->load() > 0.5f) {
                    preview_synth_.note_on(msg.getNoteNumber(), msg.getVelocity(), true);
                }
            } else if (msg.isNoteOff()) {
                CapturedMidiEvent ev;
                ev.beat = ev_beat;
                ev.midi = static_cast<uint8_t>(msg.getNoteNumber());
                ev.velocity = 0;
                ev.is_note_on = 0;
                capture_queue_.push(ev);
                preview_synth_.note_off(msg.getNoteNumber(), true);
            }
        }
    }

    // Output MIDI buffer (replaces incoming MIDI with generated chords when midi_out_enabled)
    juce::MidiBuffer generated_midi;
    const bool preview_on = apvts_.getRawParameterValue(kParamPreviewEnabled)->load() > 0.5f;
    const bool preview_melody = apvts_.getRawParameterValue(kParamPreviewMelody)->load() > 0.5f;
    const bool midi_out_on = apvts_.getRawParameterValue(kParamMidiOutEnabled)->load() > 0.5f;
    const float preview_gain = apvts_.getRawParameterValue(kParamPreviewGain)->load();

    // 3. Handle transport stop, generation switch, or seek jump cleanly
    if (slot.generation != active_generation_) {
        flushAllActiveNotes(generated_midi, 0);
        active_generation_ = slot.generation;
    }

    if (!playing) {
        if (was_playing_) {
            flushAllActiveNotes(generated_midi, 0);
            was_playing_ = false;
            prev_beat_ = -1.0;
        }
        // Keep internal clock moving during Standalone capture even if playback isn't running
        if (!using_host && capturing) {
            internal_playhead_beat_.store(block_start_beat + block_beats, std::memory_order_relaxed);
        }
    } else {
        const double loop_len = std::max(4.0, slot.length_beats);
        double win_start = block_start_beat;
        if (!using_host) {
            win_start = std::fmod(std::max(0.0, win_start), loop_len);
        }
        double win_end = win_start + block_beats;

        // Detect seek/loop discontinuity
        if (was_playing_ && prev_beat_ >= 0.0 && std::abs(win_start - prev_beat_) > 0.125) {
            flushAllActiveNotes(generated_midi, 0);
        }

        auto schedule_range = [&](double r0, double r1, int sample_base) {
            for (std::size_t i = 0; i < slot.note_count; ++i) {
                const auto& n = slot.notes[i];
                const bool is_mel = (n.is_melody != 0);
                // Note Off
                if (n.offset_beat >= r0 && n.offset_beat < r1) {
                    const int s_off = std::clamp(
                        sample_base + static_cast<int>((n.offset_beat - r0) / beats_per_sample),
                        0, num_samples - 1);
                    if (is_mel) {
                        if (active_melody_notes_[n.midi]) {
                            preview_synth_.note_off(n.midi, true);
                            active_melody_notes_[n.midi] = false;
                        }
                    } else {
                        if (active_chord_notes_[n.midi]) {
                            preview_synth_.note_off(n.midi, false);
                            if (midi_out_on) {
                                generated_midi.addEvent(juce::MidiMessage::noteOff(1, n.midi), s_off);
                            }
                            active_chord_notes_[n.midi] = false;
                        }
                    }
                }
                // Note On
                if (n.onset_beat >= r0 && n.onset_beat < r1) {
                    const int s_on = std::clamp(
                        sample_base + static_cast<int>((n.onset_beat - r0) / beats_per_sample),
                        0, num_samples - 1);
                    if (is_mel) {
                        if (preview_on && preview_melody) {
                            preview_synth_.note_on(n.midi, n.velocity, true);
                            active_melody_notes_[n.midi] = true;
                        }
                    } else {
                        if (preview_on) {
                            preview_synth_.note_on(n.midi, n.velocity, false);
                        }
                        if (midi_out_on) {
                            generated_midi.addEvent(
                                juce::MidiMessage::noteOn(1, n.midi, static_cast<juce::uint8>(n.velocity)), s_on);
                        }
                        active_chord_notes_[n.midi] = true;
                    }
                }
            }
        };

        if (!using_host && win_end >= loop_len) {
            const double first_len = loop_len - win_start;
            const int split_sample = std::clamp(static_cast<int>(first_len / beats_per_sample), 0, num_samples - 1);
            schedule_range(win_start, loop_len, 0);
            flushAllActiveNotes(generated_midi, split_sample);
            schedule_range(0.0, win_end - loop_len, split_sample);
            const double wrapped = std::fmod(win_end, loop_len);
            internal_playhead_beat_.store(wrapped, std::memory_order_relaxed);
            current_playhead_beat_.store(wrapped, std::memory_order_relaxed);
            prev_beat_ = wrapped;
        } else {
            schedule_range(win_start, win_end, 0);
            if (!using_host) {
                internal_playhead_beat_.store(win_end, std::memory_order_relaxed);
            }
            current_playhead_beat_.store(win_end, std::memory_order_relaxed);
            prev_beat_ = win_end;
        }
        was_playing_ = true;
    }

    if (midi_out_on) {
        midiMessages.swapWith(generated_midi);
    } else {
        midiMessages.clear();
    }

    // 4. Render built-in preview synth
    if (preview_on || capturing) {
        float* left = buffer.getWritePointer(0);
        float* right = buffer.getNumChannels() > 1 ? buffer.getWritePointer(1) : nullptr;
        preview_synth_.render(left, right, num_samples, preview_gain);
    }
}

juce::AudioProcessorEditor* ChordGPTAudioProcessor::createEditor() {
    return new ui::ChordGPTPluginEditor(*this);
}

core::StructuredDecodeConfig ChordGPTAudioProcessor::readDecodeConfigFromParams() const {
    auto cfg = worker_.default_config();
    cfg.change_weight = apvts_.getRawParameterValue(kParamChangeWeight)->load();
    cfg.change_bias = apvts_.getRawParameterValue(kParamChangeBias)->load();
    cfg.transition_weight = apvts_.getRawParameterValue(kParamTransitionWeight)->load();
    cfg.melody_weight = apvts_.getRawParameterValue(kParamMelodyWeight)->load();
    return cfg;
}

void ChordGPTAudioProcessor::parameterChanged(const juce::String& /*parameterID*/, float /*newValue*/) {
    // Parameter tweaks trigger microsecond Viterbi re-decode without re-running ONNX!
    submitFastRedecode();
}

void ChordGPTAudioProcessor::submitFastRedecode() {
    inference::InferenceRequest req;
    req.kind = inference::InferenceRequest::Kind::FastRedecode;
    req.decode_cfg = readDecodeConfigFromParams();
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (melody_notes_.empty()) return;
        req.locked_mask = locked_mask_;
        req.locked_chord_ids = locked_chord_ids_;
    }
    worker_.submit(std::move(req));
}

void ChordGPTAudioProcessor::submitFullInference(
    std::string source_name,
    double bpm,
    double source_end_quarters,
    std::vector<core::MeterEvent> meters,
    std::vector<core::MelodyNote> melody) {

    inference::InferenceRequest req;
    req.kind = inference::InferenceRequest::Kind::FullInference;
    req.source_name = source_name;
    req.bpm = bpm;
    req.source_end_quarters = source_end_quarters;
    req.meters = meters;
    req.melody_notes = melody;
    req.decode_cfg = readDecodeConfigFromParams();

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        source_name_ = std::move(source_name);
        song_bpm_ = bpm;
        source_end_quarters_ = source_end_quarters;
        meters_ = std::move(meters);
        melody_notes_ = std::move(melody);
        req.locked_mask = locked_mask_;
        req.locked_chord_ids = locked_chord_ids_;
    }

    worker_.submit(std::move(req));
}

bool ChordGPTAudioProcessor::loadMidiFile(const juce::File& file, juce::String* error_out) {
    try {
        const auto song = core::load_midi_file(file.getFullPathName().toStdString());
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            locked_mask_.clear();
            locked_chord_ids_.clear();
        }
        setPlayheadBeat(0.0);
        submitFullInference(
            file.getFileName().toStdString(),
            song.bpm,
            song.source_end_quarters,
            song.meters,
            song.melody_notes);
        return true;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return false;
    }
}

bool ChordGPTAudioProcessor::exportHarmonizedMidi(const juce::File& targetFile, bool includeMelody) const {
    const auto snap = worker_.latest_snapshot();
    if (!snap || snap->voiced.empty()) {
        return false;
    }
    try {
        core::write_harmonized_midi_file(
            targetFile.getFullPathName().toStdString(),
            snap->voiced,
            snap->melody_notes,
            snap->bpm,
            snap->meters,
            snap->use_flats,
            includeMelody);
        return true;
    } catch (...) {
        return false;
    }
}

void ChordGPTAudioProcessor::setCaptureArmed(bool armed) {
    const bool was_armed = capture_armed_.exchange(armed, std::memory_order_acq_rel);
    if (armed && !was_armed) {
        capture_queue_.reset();
        captured_note_count_.store(0, std::memory_order_relaxed);
        capture_origin_beat_.store(-1.0, std::memory_order_relaxed);
        if (!host_playing_.load(std::memory_order_relaxed)) {
            internal_playhead_beat_.store(0.0, std::memory_order_relaxed);
        }
        ui_change_counter_.fetch_add(1, std::memory_order_release);
    } else if (!armed && was_armed) {
        finishCaptureAndHarmonize();
        ui_change_counter_.fetch_add(1, std::memory_order_release);
    }
}

void ChordGPTAudioProcessor::finishCaptureAndHarmonize() {
    std::vector<CapturedMidiEvent> raw;
    CapturedMidiEvent ev;
    while (capture_queue_.pop(ev)) {
        raw.push_back(ev);
    }
    if (raw.empty()) return;

    const int ts_num = std::max(1, last_host_ts_num_.load(std::memory_order_relaxed));
    const int ts_den = std::max(1, last_host_ts_den_.load(std::memory_order_relaxed));
    const double bpm = last_host_bpm_.load(std::memory_order_relaxed);
    const double bar_beats = static_cast<double>(core::frames_per_bar_from_meter(ts_num, ts_den)) / 4.0;

    // Align capture origin down to the nearest bar boundary so rhythmic phase is preserved
    double min_beat = raw.front().beat;
    for (const auto& r : raw) min_beat = std::min(min_beat, r.beat);
    const double bar_origin = std::floor(min_beat / bar_beats) * bar_beats;

    std::map<int, std::pair<double, int>> active;
    std::vector<core::MelodyNote> spans;
    double last_beat = 0.0;

    for (const auto& r : raw) {
        const double rel_b = std::max(0.0, r.beat - bar_origin);
        last_beat = std::max(last_beat, rel_b);
        if (r.is_note_on) {
            auto it = active.find(r.midi);
            if (it != active.end()) {
                spans.push_back(core::MelodyNote{it->second.first, std::max(it->second.first + 0.125, rel_b), r.midi, it->second.second});
            }
            active[r.midi] = {rel_b, static_cast<int>(r.velocity)};
        } else {
            auto it = active.find(r.midi);
            if (it != active.end()) {
                spans.push_back(core::MelodyNote{it->second.first, std::max(it->second.first + 0.125, rel_b), r.midi, it->second.second});
                active.erase(it);
            }
        }
    }
    for (const auto& [pitch, st_vel] : active) {
        spans.push_back(core::MelodyNote{st_vel.first, std::max(st_vel.first + 0.5, last_beat + 0.25), pitch, st_vel.second});
    }

    auto melody = core::skyline_reduce(std::move(spans));
    if (melody.empty()) return;

    const std::vector<core::MeterEvent> meters = {{0.0, ts_num, ts_den}};
    const double padded = core::compute_padded_num_quarters(melody, meters);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        locked_mask_.clear();
        locked_chord_ids_.clear();
    }
    setPlayheadBeat(0.0);
    submitFullInference("Captured Take", bpm, padded, meters, std::move(melody));
}

void ChordGPTAudioProcessor::setInternalPlaying(bool playing) {
    internal_playing_.store(playing, std::memory_order_release);
}

void ChordGPTAudioProcessor::setPlayheadBeat(double beat) {
    const double clamped = std::max(0.0, beat);
    internal_playhead_beat_.store(clamped, std::memory_order_relaxed);
    current_playhead_beat_.store(clamped, std::memory_order_relaxed);
}

void ChordGPTAudioProcessor::lockChordSpan(int start_step, int end_step, int chord_id) {
    if (chord_id < 0 || chord_id >= core::TOTAL_CHORD_VOCAB) return;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        const int req_len = std::max(static_cast<int>(locked_mask_.size()), end_step);
        if (static_cast<int>(locked_mask_.size()) < req_len) {
            locked_mask_.resize(static_cast<std::size_t>(req_len), 0);
            locked_chord_ids_.resize(static_cast<std::size_t>(req_len), core::NO_CHORD_ID);
        }
        const int s = std::max(0, start_step);
        const int e = std::min(req_len, end_step);
        for (int t = s; t < e; ++t) {
            locked_mask_[t] = 1;
            locked_chord_ids_[t] = chord_id;
        }
    }
    submitFastRedecode();
}

void ChordGPTAudioProcessor::unlockChordSpan(int start_step, int end_step) {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        const int n = static_cast<int>(locked_mask_.size());
        const int s = std::max(0, start_step);
        const int e = std::min(n, end_step);
        for (int t = s; t < e; ++t) {
            locked_mask_[t] = 0;
            locked_chord_ids_[t] = core::NO_CHORD_ID;
        }
    }
    submitFastRedecode();
}

void ChordGPTAudioProcessor::clearAllLocks() {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        std::fill(locked_mask_.begin(), locked_mask_.end(), static_cast<uint8_t>(0));
        std::fill(locked_chord_ids_.begin(), locked_chord_ids_.end(), core::NO_CHORD_ID);
    }
    submitFastRedecode();
}

void ChordGPTAudioProcessor::triggerReharmonize() {
    std::string src;
    double bpm = 120.0;
    double end_q = 16.0;
    std::vector<core::MeterEvent> meters;
    std::vector<core::MelodyNote> melody;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (melody_notes_.empty()) return;
        src = source_name_;
        bpm = song_bpm_;
        end_q = source_end_quarters_;
        meters = meters_;
        melody = melody_notes_;
    }
    submitFullInference(std::move(src), bpm, end_q, std::move(meters), std::move(melody));
}

bool ChordGPTAudioProcessor::selectModelById(const juce::String& modelId) {
    inference::ModelSpec spec;
    if (!worker_.find_model_by_id(modelId.toStdString(), spec)) {
        return false;
    }

    inference::InferenceRequest req;
    req.kind = inference::InferenceRequest::Kind::SwitchModel;
    req.target_model = spec;
    req.decode_cfg = readDecodeConfigFromParams();
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        req.source_name = source_name_;
        req.bpm = song_bpm_;
        req.source_end_quarters = source_end_quarters_;
        req.meters = meters_;
        req.melody_notes = melody_notes_;
        req.locked_mask = locked_mask_;
        req.locked_chord_ids = locked_chord_ids_;
    }
    worker_.submit(std::move(req));
    return true;
}

bool ChordGPTAudioProcessor::loadCustomModelFile(const juce::File& onnxFile) {
    if (!onnxFile.existsAsFile()) return false;
    const auto spec = worker_.register_custom_model(onnxFile.getFullPathName().toStdString());
    return selectModelById(juce::String(spec.id));
}

juce::String ChordGPTAudioProcessor::initStatusMessage() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return init_status_;
}

void ChordGPTAudioProcessor::getStateInformation(juce::MemoryBlock& destData) {
    juce::ValueTree root("ChordGPTState");
    root.addChild(apvts_.copyState(), -1, nullptr);

    const auto active = worker_.active_model();
    juce::ValueTree modelTree("Model");
    modelTree.setProperty("id", juce::String(active.id), nullptr);
    if (active.is_custom) {
        modelTree.setProperty("custom_path", juce::String(active.onnx_path.string()), nullptr);
    }
    root.addChild(modelTree, -1, nullptr);

    std::lock_guard<std::mutex> lk(state_mu_);
    juce::ValueTree songTree("Song");
    songTree.setProperty("source_name", juce::String(source_name_), nullptr);
    songTree.setProperty("bpm", song_bpm_, nullptr);
    songTree.setProperty("source_end_quarters", source_end_quarters_, nullptr);

    juce::ValueTree metersTree("Meters");
    for (const auto& m : meters_) {
        juce::ValueTree mt("M");
        mt.setProperty("beat", m.beat, nullptr);
        mt.setProperty("num", m.beats_per_bar, nullptr);
        mt.setProperty("den", m.beat_unit, nullptr);
        metersTree.addChild(mt, -1, nullptr);
    }
    songTree.addChild(metersTree, -1, nullptr);

    juce::ValueTree notesTree("Melody");
    for (const auto& n : melody_notes_) {
        juce::ValueTree nt("N");
        nt.setProperty("on", n.onset, nullptr);
        nt.setProperty("off", n.offset, nullptr);
        nt.setProperty("midi", n.midi, nullptr);
        nt.setProperty("vel", n.velocity, nullptr);
        notesTree.addChild(nt, -1, nullptr);
    }
    songTree.addChild(notesTree, -1, nullptr);

    juce::ValueTree locksTree("Locks");
    locksTree.setProperty("steps", static_cast<int>(locked_mask_.size()), nullptr);
    for (std::size_t i = 0; i < locked_mask_.size(); ++i) {
        if (locked_mask_[i] != 0) {
            juce::ValueTree lt("L");
            lt.setProperty("t", static_cast<int>(i), nullptr);
            lt.setProperty("cid", locked_chord_ids_[i], nullptr);
            locksTree.addChild(lt, -1, nullptr);
        }
    }
    songTree.addChild(locksTree, -1, nullptr);
    root.addChild(songTree, -1, nullptr);

    if (auto xml = root.createXml()) {
        copyXmlToBinary(*xml, destData);
    }
}

void ChordGPTAudioProcessor::setStateInformation(const void* data, int sizeInBytes) {
    auto xml = getXmlFromBinary(data, sizeInBytes);
    if (!xml) return;

    const auto root = juce::ValueTree::fromXml(*xml);
    if (!root.isValid()) return;

    if (const auto paramsTree = root.getChildWithName(apvts_.state.getType()); paramsTree.isValid()) {
        apvts_.replaceState(paramsTree);
    }

    // Restore selected model version (bundled or custom .onnx) before re-running inference
    bool switched_model = false;
    if (const auto modelTree = root.getChildWithName("Model"); modelTree.isValid()) {
        const juce::String custom_path = modelTree.getProperty("custom_path", "").toString();
        const juce::String saved_id = modelTree.getProperty("id", "").toString();
        if (custom_path.isNotEmpty() && juce::File(custom_path).existsAsFile()) {
            const auto spec = worker_.register_custom_model(custom_path.toStdString());
            if (spec.id != worker_.active_model().id) {
                switched_model = selectModelById(juce::String(spec.id));
            }
        } else if (saved_id.isNotEmpty() && saved_id.toStdString() != worker_.active_model().id) {
            switched_model = selectModelById(saved_id);
        }
    }

    const auto songTree = root.getChildWithName("Song");
    if (!songTree.isValid()) return;

    std::string src = songTree.getProperty("source_name", "Restored Song").toString().toStdString();
    double bpm = static_cast<double>(songTree.getProperty("bpm", 120.0));
    double end_q = static_cast<double>(songTree.getProperty("source_end_quarters", 16.0));

    std::vector<core::MeterEvent> meters;
    if (const auto metersTree = songTree.getChildWithName("Meters"); metersTree.isValid()) {
        for (int i = 0; i < metersTree.getNumChildren(); ++i) {
            const auto mt = metersTree.getChild(i);
            meters.push_back(core::MeterEvent{
                static_cast<double>(mt.getProperty("beat", 0.0)),
                static_cast<int>(mt.getProperty("num", 4)),
                static_cast<int>(mt.getProperty("den", 4)),
            });
        }
    }
    if (meters.empty()) meters.push_back({0.0, 4, 4});

    std::vector<core::MelodyNote> melody;
    if (const auto notesTree = songTree.getChildWithName("Melody"); notesTree.isValid()) {
        melody.reserve(static_cast<std::size_t>(notesTree.getNumChildren()));
        for (int i = 0; i < notesTree.getNumChildren(); ++i) {
            const auto nt = notesTree.getChild(i);
            melody.push_back(core::MelodyNote{
                static_cast<double>(nt.getProperty("on", 0.0)),
                static_cast<double>(nt.getProperty("off", 0.5)),
                static_cast<int>(nt.getProperty("midi", 60)),
                static_cast<int>(nt.getProperty("vel", 92)),
            });
        }
    }

    std::vector<uint8_t> lmask;
    std::vector<int> lids;
    if (const auto locksTree = songTree.getChildWithName("Locks"); locksTree.isValid()) {
        const int steps = static_cast<int>(locksTree.getProperty("steps", 0));
        if (steps > 0) {
            lmask.assign(static_cast<std::size_t>(steps), 0);
            lids.assign(static_cast<std::size_t>(steps), core::NO_CHORD_ID);
            for (int i = 0; i < locksTree.getNumChildren(); ++i) {
                const auto lt = locksTree.getChild(i);
                const int t = static_cast<int>(lt.getProperty("t", -1));
                const int cid = static_cast<int>(lt.getProperty("cid", core::NO_CHORD_ID));
                if (t >= 0 && t < steps && cid >= 0 && cid < core::TOTAL_CHORD_VOCAB) {
                    lmask[t] = 1;
                    lids[t] = cid;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        locked_mask_ = std::move(lmask);
        locked_chord_ids_ = std::move(lids);
    }

    if (!melody.empty()) {
        submitFullInference(std::move(src), bpm, end_q, std::move(meters), std::move(melody));
    }
    (void)switched_model;
}

}  // namespace chord_gpt::audio

// JUCE plugin entry point
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new chord_gpt::audio::ChordGPTAudioProcessor();
}
