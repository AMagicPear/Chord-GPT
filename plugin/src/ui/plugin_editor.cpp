#include "ui/plugin_editor.hpp"

#include "core/chord_vocab.hpp"

namespace chord_gpt::ui {

namespace {

void styleDarkButton(juce::TextButton& btn, juce::Colour bg = juce::Colour(0xFF222938)) {
    btn.setWantsKeyboardFocus(false);
    btn.setColour(juce::TextButton::buttonColourId, bg);
    btn.setColour(juce::TextButton::buttonOnColourId, bg.brighter(0.25f));
    btn.setColour(juce::TextButton::textColourOffId, juce::Colours::white);
    btn.setColour(juce::TextButton::textColourOnId, juce::Colours::white);
}

void styleLinearSlider(juce::Slider& s, juce::Label& lbl, const juce::String& name) {
    s.setWantsKeyboardFocus(false);
    s.setSliderStyle(juce::Slider::LinearHorizontal);
    s.setTextBoxStyle(juce::Slider::TextBoxRight, false, 40, 18);
    s.setColour(juce::Slider::backgroundColourId, juce::Colour(0xFF1D2331));
    s.setColour(juce::Slider::trackColourId, juce::Colour(0xFF2DD4BF));
    s.setColour(juce::Slider::thumbColourId, juce::Colour(0xFFE2E8F0));
    s.setColour(juce::Slider::textBoxTextColourId, juce::Colour(0xFFCBD5E1));
    s.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);

    lbl.setText(name, juce::dontSendNotification);
    lbl.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    lbl.setColour(juce::Label::textColourId, juce::Colour(0xFF94A3B8));
    lbl.setJustificationType(juce::Justification::centredLeft);
}

}  // namespace

ChordGPTPluginEditor::ChordGPTPluginEditor(audio::ChordGPTAudioProcessor& processor)
    : AudioProcessorEditor(&processor),
      processor_(processor),
      drag_midi_btn_(
          [this](const juce::File& f) { return processor_.exportHarmonizedMidi(f, true); },
          [this]() {
              auto s = processor_.latestSnapshot();
              return s && !s->voiced.empty();
          }),
      canvas_(processor) {

    setWantsKeyboardFocus(false);
    setResizable(true, true);
    setResizeLimits(860, 440, 1800, 1100);
    setSize(1080, 560);

    // Header
    title_label_.setText("CHORD-GPT", juce::dontSendNotification);
    title_label_.setFont(juce::FontOptions(17.0f, juce::Font::bold));
    title_label_.setColour(juce::Label::textColourId, juce::Colours::white);
    addAndMakeVisible(title_label_);

    // Model version selector dropdown
    model_selector_.setWantsKeyboardFocus(false);
    model_selector_.setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xFF1C2332));
    model_selector_.setColour(juce::ComboBox::textColourId, juce::Colour(0xFFE2E8F0));
    model_selector_.setColour(juce::ComboBox::outlineColourId, juce::Colour(0xFF334155));
    model_selector_.setColour(juce::ComboBox::arrowColourId, juce::Colour(0xFF5EEAD4));
    model_selector_.onChange = [this]() {
        const int sel = model_selector_.getSelectedId();
        if (sel == kLoadCustomModelItemId) {
            file_chooser_ = std::make_unique<juce::FileChooser>(
                "Select Custom EquiHarm ONNX Model", juce::File{}, "*.onnx");
            file_chooser_->launchAsync(
                juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this](const juce::FileChooser& fc) {
                    const auto f = fc.getResult();
                    if (f.existsAsFile()) {
                        status_label_.setText("Loading custom model: " + f.getFileName() + "...",
                                              juce::dontSendNotification);
                        processor_.loadCustomModelFile(f);
                    }
                    populateModelSelector();
                });
            return;
        }
        const int idx = sel - 1;
        if (idx >= 0 && idx < static_cast<int>(listed_models_.size())) {
            const auto& chosen = listed_models_[static_cast<std::size_t>(idx)];
            if (chosen.id != processor_.activeModel().id) {
                status_label_.setText("Switching model to " + juce::String(chosen.name) + "...",
                                      juce::dontSendNotification);
                processor_.selectModelById(juce::String(chosen.id));
            }
        }
    };
    addAndMakeVisible(model_selector_);
    populateModelSelector();

    key_meter_badge_.setText("Ready", juce::dontSendNotification);
    key_meter_badge_.setFont(juce::FontOptions(12.0f, juce::Font::bold));
    key_meter_badge_.setColour(juce::Label::textColourId, juce::Colour(0xFF5EEAD4));
    key_meter_badge_.setColour(juce::Label::backgroundColourId, juce::Colour(0xFF16252B));
    key_meter_badge_.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(key_meter_badge_);

    // Action buttons
    styleDarkButton(open_midi_btn_);
    open_midi_btn_.onClick = [this]() {
        file_chooser_ = std::make_unique<juce::FileChooser>(
            "Open Melody MIDI", juce::File{}, "*.mid;*.midi");
        file_chooser_->launchAsync(
            juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
            [this](const juce::FileChooser& fc) {
                const auto f = fc.getResult();
                if (f.existsAsFile()) {
                    juce::String err;
                    if (!processor_.loadMidiFile(f, &err)) {
                        status_label_.setText("MIDI load failed: " + err, juce::dontSendNotification);
                    }
                }
            });
    };
    addAndMakeVisible(open_midi_btn_);

    styleDarkButton(record_btn_, juce::Colour(0xFF4A1D24));
    record_btn_.onClick = [this]() {
        processor_.setCaptureArmed(!processor_.isCaptureArmed());
    };
    addAndMakeVisible(record_btn_);

    styleDarkButton(play_btn_, juce::Colour(0xFF1E3A5F));
    play_btn_.onClick = [this]() {
        processor_.setInternalPlaying(!processor_.isInternalPlaying());
    };
    addAndMakeVisible(play_btn_);

    styleDarkButton(clear_locks_btn_);
    clear_locks_btn_.onClick = [this]() {
        processor_.clearAllLocks();
    };
    addAndMakeVisible(clear_locks_btn_);

    addAndMakeVisible(drag_midi_btn_);

    // Sliders + APVTS attachments
    styleLinearSlider(stability_slider_, stability_label_, "Stability");
    styleLinearSlider(density_slider_, density_label_, "Density");
    styleLinearSlider(transition_slider_, transition_label_, "Transition");
    styleLinearSlider(melody_fit_slider_, melody_fit_label_, "Melody Fit");
    styleLinearSlider(volume_slider_, volume_label_, "Vol");

    for (auto* c : std::initializer_list<juce::Component*>{
             &stability_slider_, &stability_label_, &density_slider_, &density_label_,
             &transition_slider_, &transition_label_, &melody_fit_slider_, &melody_fit_label_,
             &volume_slider_, &volume_label_}) {
        addAndMakeVisible(*c);
    }

    auto& apvts = processor_.apvts();
    stability_att_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, "change_weight", stability_slider_);
    density_att_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, "change_bias", density_slider_);
    transition_att_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, "transition_weight", transition_slider_);
    melody_fit_att_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, "melody_weight", melody_fit_slider_);
    volume_att_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, "preview_gain", volume_slider_);

    for (auto* tb : {&preview_toggle_, &melody_toggle_, &midi_out_toggle_}) {
        tb->setWantsKeyboardFocus(false);
        tb->setColour(juce::ToggleButton::textColourId, juce::Colour(0xFFCBD5E1));
        tb->setColour(juce::ToggleButton::tickColourId, juce::Colour(0xFF2DD4BF));
        addAndMakeVisible(*tb);
    }
    preview_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "preview_enabled", preview_toggle_);
    melody_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "preview_melody", melody_toggle_);
    midi_out_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "midi_out_enabled", midi_out_toggle_);

    styleDarkButton(zoom_out_btn_);
    styleDarkButton(zoom_in_btn_);
    zoom_out_btn_.onClick = [this]() { canvas_.zoomBy(0.8f); };
    zoom_in_btn_.onClick = [this]() { canvas_.zoomBy(1.25f); };
    addAndMakeVisible(zoom_out_btn_);
    addAndMakeVisible(zoom_in_btn_);

    addAndMakeVisible(canvas_);

    status_label_.setText(processor_.initStatusMessage(), juce::dontSendNotification);
    status_label_.setFont(juce::FontOptions(11.5f));
    status_label_.setColour(juce::Label::textColourId, juce::Colour(0xFF94A3B8));
    addAndMakeVisible(status_label_);

    locks_label_.setText("Locks: 0 | Right-click chord to lock/unlock", juce::dontSendNotification);
    locks_label_.setFont(juce::FontOptions(11.5f));
    locks_label_.setColour(juce::Label::textColourId, juce::Colour(0xFF64748B));
    locks_label_.setJustificationType(juce::Justification::centredRight);
    addAndMakeVisible(locks_label_);

    refreshFromSnapshot();
    startTimerHz(30);
}

ChordGPTPluginEditor::~ChordGPTPluginEditor() {
    stopTimer();
}

void ChordGPTPluginEditor::paint(juce::Graphics& g) {
    g.fillAll(juce::Colour(0xFF141821));

    // Subtle panel behind parameter strip
    g.setColour(juce::Colour(0xFF1A1F2C));
    g.fillRoundedRectangle(12.0f, 54.0f, static_cast<float>(getWidth() - 24), 46.0f, 7.0f);
    g.setColour(juce::Colour(0xFF262D3D));
    g.drawRoundedRectangle(12.0f, 54.0f, static_cast<float>(getWidth() - 24), 46.0f, 7.0f, 1.0f);
}

void ChordGPTPluginEditor::resized() {
    auto area = getLocalBounds().reduced(12);

    // Top bar (36 px)
    auto top = area.removeFromTop(36);
    title_label_.setBounds(top.removeFromLeft(112));
    model_selector_.setBounds(top.removeFromLeft(245).reduced(2, 3));
    top.removeFromLeft(6);
    key_meter_badge_.setBounds(top.removeFromLeft(132).reduced(2, 4));
    top.removeFromLeft(8);

    drag_midi_btn_.setBounds(top.removeFromRight(92).reduced(2, 2));
    clear_locks_btn_.setBounds(top.removeFromRight(86).reduced(2, 2));
    play_btn_.setBounds(top.removeFromRight(66).reduced(2, 2));
    record_btn_.setBounds(top.removeFromRight(90).reduced(2, 2));
    open_midi_btn_.setBounds(top.removeFromRight(84).reduced(2, 2));

    area.removeFromTop(8);

    // Parameter strip (46 px)
    auto params = area.removeFromTop(46).reduced(8, 4);
    auto place_slider = [](juce::Rectangle<int> r, juce::Label& l, juce::Slider& s) {
        l.setBounds(r.removeFromTop(14));
        s.setBounds(r);
    };

    const int slider_w = std::max(105, (params.getWidth() - 320) / 5);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), stability_label_, stability_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), density_label_, density_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), transition_label_, transition_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), melody_fit_label_, melody_fit_slider_);
    place_slider(params.removeFromLeft(std::max(90, slider_w - 15)).reduced(3, 0), volume_label_, volume_slider_);

    zoom_in_btn_.setBounds(params.removeFromRight(28).reduced(1, 6));
    zoom_out_btn_.setBounds(params.removeFromRight(28).reduced(1, 6));
    midi_out_toggle_.setBounds(params.removeFromRight(80));
    melody_toggle_.setBounds(params.removeFromRight(74));
    preview_toggle_.setBounds(params.removeFromRight(68));

    area.removeFromTop(8);

    // Bottom status bar (22 px)
    auto footer = area.removeFromBottom(22);
    locks_label_.setBounds(footer.removeFromRight(320));
    status_label_.setBounds(footer);

    area.removeFromBottom(6);

    // Main timeline canvas fills remaining space
    canvas_.setBounds(area);
}

void ChordGPTPluginEditor::populateModelSelector() {
    listed_models_ = processor_.availableModels();
    const auto active = processor_.activeModel();

    model_selector_.clear(juce::dontSendNotification);
    int selected_id = 0;
    for (std::size_t i = 0; i < listed_models_.size(); ++i) {
        const int item_id = static_cast<int>(i) + 1;
        model_selector_.addItem(juce::String(listed_models_[i].name), item_id);
        if (listed_models_[i].id == active.id) {
            selected_id = item_id;
        }
    }
    model_selector_.addSeparator();
    model_selector_.addItem("Load Custom .onnx...", kLoadCustomModelItemId);
    if (selected_id > 0) {
        model_selector_.setSelectedId(selected_id, juce::dontSendNotification);
    }
}

void ChordGPTPluginEditor::refreshFromSnapshot() {
    auto snap = processor_.latestSnapshot();
    canvas_.setSnapshot(snap);
    drag_midi_btn_.repaint();
    populateModelSelector();

    if (!snap) {
        status_label_.setText(processor_.initStatusMessage(), juce::dontSendNotification);
        return;
    }

    if (!snap->voiced.empty()) {
        const std::string key_str = core::key_id_to_string(snap->inferred_key_id);
        const int num = snap->meters.empty() ? 4 : snap->meters.front().beats_per_bar;
        const int den = snap->meters.empty() ? 4 : snap->meters.front().beat_unit;
        key_meter_badge_.setText(
            juce::String(key_str) + "  ·  " + juce::String(num) + "/" + juce::String(den),
            juce::dontSendNotification);
    }

    int locked_spans = 0;
    bool in_lock = false;
    for (uint8_t m : snap->locked_mask) {
        if (m && !in_lock) {
            ++locked_spans;
            in_lock = true;
        } else if (!m) {
            in_lock = false;
        }
    }
    locks_label_.setText(
        "Locks: " + juce::String(locked_spans) + "  |  Click chord to edit/lock",
        juce::dontSendNotification);

    if (!snap->status_message.empty()) {
        juce::String prefix = snap->source_name.empty() ? "" : (juce::String(snap->source_name) + " — ");
        status_label_.setText(prefix + juce::String(snap->status_message), juce::dontSendNotification);
    }
}

void ChordGPTPluginEditor::timerCallback() {
    const uint64_t c = processor_.uiChangeCounter();
    if (c != last_ui_counter_) {
        last_ui_counter_ = c;
        refreshFromSnapshot();
    }

    canvas_.setPlayheadBeat(processor_.currentPlayheadBeat());

    const bool armed = processor_.isCaptureArmed();
    if (armed) {
        record_btn_.setButtonText("Stop (" + juce::String(processor_.capturedEventCount()) + ")");
        record_btn_.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFFDC2626));
    } else {
        record_btn_.setButtonText("Record");
        record_btn_.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF4A1D24));
    }

    const bool playing = processor_.isHostPlaying() || processor_.isInternalPlaying();
    play_btn_.setButtonText(playing ? "Stop" : "Play");
}

}  // namespace chord_gpt::ui
