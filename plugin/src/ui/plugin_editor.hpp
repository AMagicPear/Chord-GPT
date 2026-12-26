#pragma once

#include <memory>

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>

#include "audio/plugin_processor.hpp"
#include "ui/c12_vinyl_widget.hpp"
#include "ui/equiharm_theme.hpp"
#include "ui/midi_drag_button.hpp"
#include "ui/timeline_canvas.hpp"

namespace chord_gpt::ui {

class ChordGPTPluginEditor final : public juce::AudioProcessorEditor,
                                   private juce::Timer {
public:
    explicit ChordGPTPluginEditor(audio::ChordGPTAudioProcessor& processor);
    ~ChordGPTPluginEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void timerCallback() override;
    void refreshFromSnapshot();
    void updateVinylWidget();
    void populateModelSelector();

    EquiHarmLookAndFeel look_and_feel_;
    audio::ChordGPTAudioProcessor& processor_;
    uint64_t last_ui_counter_ = 0;
    std::vector<inference::ModelSpec> listed_models_;
    static constexpr int kLoadCustomModelItemId = 9999;

    // Top bar controls
    juce::Label title_label_;
    juce::ComboBox model_selector_;
    juce::Label key_meter_badge_;
    juce::TextButton open_midi_btn_{"Open MIDI"};
    juce::TextButton record_btn_{"Record"};
    juce::TextButton play_btn_{"Play"};
    juce::TextButton clear_locks_btn_{"Clear Locks"};
    MidiDragButton drag_midi_btn_;

    // Decoder & playback controls
    juce::Slider stability_slider_;
    juce::Label stability_label_;
    juce::Slider density_slider_;
    juce::Label density_label_;
    juce::Slider transition_slider_;
    juce::Label transition_label_;
    juce::Slider melody_fit_slider_;
    juce::Label melody_fit_label_;
    juce::Slider volume_slider_;
    juce::Label volume_label_;

    juce::ToggleButton preview_toggle_{"Synth"};
    juce::ToggleButton melody_toggle_{"Melody"};
    juce::ToggleButton midi_out_toggle_{"MIDI Out"};
    juce::TextButton zoom_out_btn_{"-"};
    juce::TextButton zoom_in_btn_{"+"};

    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stability_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> density_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> transition_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> melody_fit_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> volume_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> preview_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> melody_att_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> midi_out_att_;

    TimelineCanvas canvas_;
    C12VinylWidget vinyl_widget_;
    juce::Label status_label_;
    juce::Label locks_label_;

    juce::Rectangle<float> param_strip_bounds_;
    juce::Rectangle<float> key_badge_bounds_;

    std::unique_ptr<juce::FileChooser> file_chooser_;
    juce::TooltipWindow tooltip_window_{this, 600};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ChordGPTPluginEditor)
};

}  // namespace chord_gpt::ui
