#pragma once

#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <juce_audio_processors/juce_audio_processors.h>

#include "audio/preview_synth.hpp"
#include "audio/state_exchange.hpp"
#include "core/melody_grid.hpp"
#include "core/meter_clock.hpp"
#include "core/viterbi_decoder.hpp"
#include "inference/inference_worker.hpp"

namespace chord_gpt::audio {

class ChordGPTAudioProcessor final : public juce::AudioProcessor,
                                     private juce::AudioProcessorValueTreeState::Listener {
public:
    ChordGPTAudioProcessor();
    ~ChordGPTAudioProcessor() override;

    // juce::AudioProcessor interface
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Chord-GPT"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return true; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.5; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // APVTS & high-level UI control API (message thread)
    juce::AudioProcessorValueTreeState& apvts() noexcept { return apvts_; }

    bool loadMidiFile(const juce::File& file, juce::String* error_out = nullptr);
    bool exportHarmonizedMidi(const juce::File& targetFile, bool includeMelody = true) const;

    // Host/Standalone real-time MIDI capture
    void setCaptureArmed(bool armed);
    bool isCaptureArmed() const noexcept { return capture_armed_.load(std::memory_order_acquire); }
    int capturedEventCount() const noexcept { return captured_note_count_.load(std::memory_order_acquire); }

    // Internal audition transport (for Standalone or when DAW transport is stopped)
    void setInternalPlaying(bool playing);
    bool isInternalPlaying() const noexcept { return internal_playing_.load(std::memory_order_acquire); }
    void setPlayheadBeat(double beat);
    double currentPlayheadBeat() const noexcept { return current_playhead_beat_.load(std::memory_order_acquire); }
    bool isHostPlaying() const noexcept { return host_playing_.load(std::memory_order_acquire); }

    // Zero-neural-recomputation chord locking
    void lockChordSpan(int start_step, int end_step, int chord_id);
    void unlockChordSpan(int start_step, int end_step);
    void clearAllLocks();
    void triggerReharmonize();

    // Model version management (hot-swappable without audio glitches)
    std::vector<inference::ModelSpec> availableModels() const { return worker_.available_models(); }
    inference::ModelSpec activeModel() const { return worker_.active_model(); }
    bool selectModelById(const juce::String& modelId);
    bool loadCustomModelFile(const juce::File& onnxFile);

    // Snapshot & status for UI
    std::shared_ptr<const inference::HarmonizationSnapshot> latestSnapshot() const {
        return worker_.latest_snapshot();
    }
    bool isModelLoaded() const noexcept { return worker_.is_model_loaded(); }
    bool isInferenceBusy() const noexcept { return worker_.is_busy(); }
    juce::String initStatusMessage() const;
    uint64_t uiChangeCounter() const noexcept { return ui_change_counter_.load(std::memory_order_acquire); }

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    static std::filesystem::path locateAssetsDirectory();
    static std::filesystem::path locateUserModelsDirectory();

private:
    void parameterChanged(const juce::String& parameterID, float newValue) override;
    core::StructuredDecodeConfig readDecodeConfigFromParams() const;
    void submitFastRedecode();
    void submitFullInference(std::string source_name,
                             double bpm,
                             double source_end_quarters,
                             std::vector<core::MeterEvent> meters,
                             std::vector<core::MelodyNote> melody);
    void finishCaptureAndHarmonize();
    void flushAllActiveNotes(juce::MidiBuffer& midiOut, int sampleOffset) noexcept;

    juce::AudioProcessorValueTreeState apvts_;

    TripleBuffer<AudioTimelineSlot> audio_timeline_;
    SpscRingBuffer<CapturedMidiEvent, 2048> capture_queue_;
    PreviewSynth preview_synth_;
    inference::InferenceWorker worker_;

    // Audio-thread playback state (strictly POD, zero allocation)
    double sample_rate_ = 44100.0;
    double prev_beat_ = -1.0;
    uint64_t active_generation_ = 0;
    bool was_playing_ = false;
    std::array<bool, 128> active_melody_notes_{};
    std::array<bool, 128> active_chord_notes_{};

    // Atomic flags shared with UI
    std::atomic<bool> capture_armed_{false};
    std::atomic<int> captured_note_count_{0};
    std::atomic<bool> internal_playing_{false};
    std::atomic<bool> host_playing_{false};
    std::atomic<double> current_playhead_beat_{0.0};
    std::atomic<double> internal_playhead_beat_{0.0};
    std::atomic<double> capture_origin_beat_{-1.0};
    std::atomic<double> last_host_bpm_{120.0};
    std::atomic<int> last_host_ts_num_{4};
    std::atomic<int> last_host_ts_den_{4};
    std::atomic<uint64_t> ui_change_counter_{0};

    // Message-thread owned song & lock state (serialized in DAW project state)
    mutable std::mutex state_mu_;
    std::string source_name_ = "Untitled";
    double song_bpm_ = 120.0;
    double source_end_quarters_ = 16.0;
    std::vector<core::MeterEvent> meters_{{0.0, 4, 4}};
    std::vector<core::MelodyNote> melody_notes_;
    std::vector<uint8_t> locked_mask_;
    std::vector<int> locked_chord_ids_;
    std::string init_status_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ChordGPTAudioProcessor)
};

}  // namespace chord_gpt::audio
