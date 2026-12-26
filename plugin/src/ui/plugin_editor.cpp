#include "ui/plugin_editor.hpp"

#include "core/chord_vocab.hpp"

namespace chord_gpt::ui {

namespace {

void stylePopButton(juce::TextButton& btn,
                    juce::Colour bg = palette::kCreamCard,
                    juce::Colour text = palette::kInk) {
    btn.setWantsKeyboardFocus(false);
    btn.setColour(juce::TextButton::buttonColourId, bg);
    btn.setColour(juce::TextButton::buttonOnColourId, bg.brighter(0.10f));
    btn.setColour(juce::TextButton::textColourOffId, text);
    btn.setColour(juce::TextButton::textColourOnId, text);
}

void styleLinearSlider(juce::Slider& s,
                       juce::Label& lbl,
                       const juce::String& name,
                       juce::Colour trackCol = palette::kIndigo,
                       juce::Colour thumbCol = palette::kGold) {
    s.setWantsKeyboardFocus(false);
    s.setSliderStyle(juce::Slider::LinearHorizontal);
    s.setTextBoxStyle(juce::Slider::TextBoxRight, false, 40, 18);
    s.setColour(juce::Slider::backgroundColourId, palette::kCreamAlt);
    s.setColour(juce::Slider::trackColourId, trackCol);
    s.setColour(juce::Slider::thumbColourId, thumbCol);
    s.setColour(juce::Slider::textBoxTextColourId, palette::kInk);
    s.setColour(juce::Slider::textBoxBackgroundColourId, palette::kCreamBg);
    s.setColour(juce::Slider::textBoxOutlineColourId, palette::kInk.withAlpha(0.22f));

    lbl.setText(name, juce::dontSendNotification);
    lbl.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    lbl.setColour(juce::Label::textColourId, palette::kInk);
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

    setLookAndFeel(&look_and_feel_);
    setWantsKeyboardFocus(false);
    setResizable(true, true);
    setResizeLimits(920, 460, 1800, 1100);
    setSize(1140, 580);

    // Header brand title ("ChordGPT" in electric indigo, matching the cover typography)
    title_label_.setText("ChordGPT", juce::dontSendNotification);
    title_label_.setFont(juce::FontOptions(24.0f, juce::Font::bold));
    title_label_.setColour(juce::Label::textColourId, palette::kIndigo);
    title_label_.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(title_label_);

    // Model version selector dropdown
    model_selector_.setWantsKeyboardFocus(false);
    model_selector_.setColour(juce::ComboBox::backgroundColourId, palette::kCreamCard);
    model_selector_.setColour(juce::ComboBox::textColourId, palette::kInk);
    model_selector_.setColour(juce::ComboBox::outlineColourId, palette::kInk);
    model_selector_.setColour(juce::ComboBox::arrowColourId, palette::kIndigo);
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

    // Key & meter badge (text only; yellow ribbon card is drawn in paint())
    key_meter_badge_.setText("Ready", juce::dontSendNotification);
    key_meter_badge_.setFont(juce::FontOptions(12.2f, juce::Font::bold));
    key_meter_badge_.setColour(juce::Label::textColourId, palette::kInk);
    key_meter_badge_.setColour(juce::Label::backgroundColourId, juce::Colours::transparentBlack);
    key_meter_badge_.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(key_meter_badge_);

    // Action buttons
    stylePopButton(open_midi_btn_, palette::kCreamCard, palette::kInk);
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

    stylePopButton(record_btn_, palette::kCoralSoft, palette::kInk);
    record_btn_.onClick = [this]() {
        processor_.setCaptureArmed(!processor_.isCaptureArmed());
    };
    addAndMakeVisible(record_btn_);

    stylePopButton(play_btn_, palette::kIndigo, palette::kWhite);
    play_btn_.onClick = [this]() {
        processor_.setInternalPlaying(!processor_.isInternalPlaying());
    };
    addAndMakeVisible(play_btn_);

    stylePopButton(clear_locks_btn_, palette::kCreamCard, palette::kInk);
    clear_locks_btn_.onClick = [this]() {
        processor_.clearAllLocks();
    };
    addAndMakeVisible(clear_locks_btn_);

    addAndMakeVisible(drag_midi_btn_);

    // Sliders + APVTS attachments
    styleLinearSlider(stability_slider_, stability_label_, "Stability", palette::kIndigo, palette::kGold);
    styleLinearSlider(density_slider_, density_label_, "Density", palette::kIndigo, palette::kGold);
    styleLinearSlider(transition_slider_, transition_label_, "Transition", palette::kIndigo, palette::kGold);
    styleLinearSlider(melody_fit_slider_, melody_fit_label_, "Melody Fit", palette::kIndigo, palette::kGold);
    styleLinearSlider(volume_slider_, volume_label_, "Vol", palette::kCoral, palette::kGold);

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
        addAndMakeVisible(*tb);
    }
    preview_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "preview_enabled", preview_toggle_);
    melody_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "preview_melody", melody_toggle_);
    midi_out_att_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "midi_out_enabled", midi_out_toggle_);

    stylePopButton(zoom_out_btn_, palette::kCreamBg, palette::kInk);
    stylePopButton(zoom_in_btn_, palette::kCreamBg, palette::kInk);
    zoom_out_btn_.onClick = [this]() { canvas_.zoomBy(0.8f); };
    zoom_in_btn_.onClick = [this]() { canvas_.zoomBy(1.25f); };
    addAndMakeVisible(zoom_out_btn_);
    addAndMakeVisible(zoom_in_btn_);

    addAndMakeVisible(canvas_);
    addAndMakeVisible(vinyl_widget_);

    status_label_.setText(processor_.initStatusMessage(), juce::dontSendNotification);
    status_label_.setFont(juce::FontOptions(11.5f, juce::Font::bold));
    status_label_.setColour(juce::Label::textColourId, palette::kInkMuted);
    addAndMakeVisible(status_label_);

    locks_label_.setText("Locks: 0  |  Click chord to edit/lock", juce::dontSendNotification);
    locks_label_.setFont(juce::FontOptions(11.5f, juce::Font::bold));
    locks_label_.setColour(juce::Label::textColourId, palette::kIndigo);
    locks_label_.setJustificationType(juce::Justification::centredRight);
    addAndMakeVisible(locks_label_);

    refreshFromSnapshot();
    startTimerHz(60);
}

ChordGPTPluginEditor::~ChordGPTPluginEditor() {
    stopTimer();
    setLookAndFeel(nullptr);
}

void ChordGPTPluginEditor::paint(juce::Graphics& g) {
    // Warm cream background matching EquiHarm-cover.png
    g.fillAll(palette::kCreamBg);

    // Subtle cover-style sparkles next to the "EquiHarm" brand title
    const auto title_b = title_label_.getBounds().toFloat();
    drawSparkle(g, title_b.getRight() + 6.0f, title_b.getY() + 11.0f, 8.5f, palette::kGold);
    drawSparkle(g, title_b.getRight() + 15.0f, title_b.getBottom() - 9.0f, 4.5f, palette::kInk);
    drawSparkle(g, title_b.getRight() + 26.0f, title_b.getY() + 14.0f, 6.5f, palette::kCoral);

    // Yellow highlight badge behind key_meter_badge_ (cover yellow ribbon motif)
    if (!key_badge_bounds_.isEmpty()) {
        auto pill = key_badge_bounds_.withTrimmedRight(2.0f).withTrimmedBottom(2.0f);
        drawPopCard(g, pill, 8.0f, palette::kGold, palette::kInk, 1.8f, 2.0f);
    }

    // Pop-vector cream card behind parameter strip
    if (!param_strip_bounds_.isEmpty()) {
        auto card = param_strip_bounds_.withTrimmedRight(2.5f).withTrimmedBottom(2.5f);
        drawPopCard(g, card, 10.0f, palette::kCreamCard, palette::kInk, 1.8f, 2.5f);
    }

    // Cover-style 5-bar indigo waveform icon in the bottom-left footer
    const auto status_b = status_label_.getBounds().toFloat();
    drawWaveformIcon(g,
                     juce::Rectangle<float>(16.0f, status_b.getCentreY() - 8.0f, 20.0f, 16.0f),
                     palette::kIndigo);
}

void ChordGPTPluginEditor::resized() {
    auto area = getLocalBounds().reduced(14, 12);

    // Top bar (38 px)
    auto top = area.removeFromTop(38);
    title_label_.setBounds(top.removeFromLeft(122));
    top.removeFromLeft(30);  // Room for cover sparkles next to title

    drag_midi_btn_.setBounds(top.removeFromRight(92).reduced(1, 2));
    clear_locks_btn_.setBounds(top.removeFromRight(86).reduced(1, 2));
    play_btn_.setBounds(top.removeFromRight(66).reduced(1, 2));
    record_btn_.setBounds(top.removeFromRight(86).reduced(1, 2));
    open_midi_btn_.setBounds(top.removeFromRight(82).reduced(1, 2));
    top.removeFromRight(8);

    const int badge_w = 122;
    const int model_w = std::clamp(top.getWidth() - badge_w - 8, 130, 240);
    model_selector_.setBounds(top.removeFromLeft(model_w).reduced(0, 2));
    top.removeFromLeft(8);
    key_badge_bounds_ = top.removeFromLeft(badge_w).reduced(0, 3).toFloat();
    key_meter_badge_.setBounds(key_badge_bounds_.withTrimmedRight(2.0f).withTrimmedBottom(2.0f).toNearestInt());

    area.removeFromTop(8);

    // Parameter strip (52 px)
    auto param_box = area.removeFromTop(52);
    param_strip_bounds_ = param_box.toFloat();
    auto params = param_box.withTrimmedRight(2).withTrimmedBottom(2).reduced(10, 5);
    auto place_slider = [](juce::Rectangle<int> r, juce::Label& l, juce::Slider& s) {
        l.setBounds(r.removeFromTop(14));
        s.setBounds(r);
    };

    const int toggles_and_zoom_w = 296;
    const int slider_w = std::max(100, (params.getWidth() - toggles_and_zoom_w) / 5);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), stability_label_, stability_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), density_label_, density_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), transition_label_, transition_slider_);
    place_slider(params.removeFromLeft(slider_w).reduced(3, 0), melody_fit_label_, melody_fit_slider_);
    place_slider(params.removeFromLeft(std::max(88, slider_w - 10)).reduced(3, 0), volume_label_, volume_slider_);

    zoom_in_btn_.setBounds(params.removeFromRight(30).reduced(1, 5));
    zoom_out_btn_.setBounds(params.removeFromRight(30).reduced(1, 5));
    params.removeFromRight(4);
    midi_out_toggle_.setBounds(params.removeFromRight(84));
    melody_toggle_.setBounds(params.removeFromRight(76));
    preview_toggle_.setBounds(params.removeFromRight(70));

    area.removeFromTop(10);

    // Bottom status bar (22 px)
    auto footer = area.removeFromBottom(22);
    footer.removeFromLeft(28);  // Room for waveform emblem
    locks_label_.setBounds(footer.removeFromRight(310));
    status_label_.setBounds(footer);

    area.removeFromBottom(8);

    // Main workspace: Timeline on left, signature Indigo C12 Vinyl & Cat panel on right
    auto side = area.removeFromRight(192);
    area.removeFromRight(10);
    vinyl_widget_.setBounds(side);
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
        updateVinylWidget();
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

    updateVinylWidget();
}

void ChordGPTPluginEditor::updateVinylWidget() {
    auto snap = processor_.latestSnapshot();
    if (!snap || snap->voiced.empty()) {
        vinyl_widget_.setChord(core::NO_CHORD_ID, core::NO_BASS_ID, false, false, {}, false);
        return;
    }

    int idx = canvas_.hoveredChordIndex();
    const bool is_hover = (idx >= 0 && idx < static_cast<int>(snap->voiced.size()));
    if (!is_hover) {
        const double beat = processor_.currentPlayheadBeat();
        idx = 0;
        for (std::size_t i = 0; i < snap->voiced.size(); ++i) {
            const auto& ev = snap->voiced[i].event;
            if (beat >= ev.onset_beat && beat < ev.offset_beat) {
                idx = static_cast<int>(i);
                break;
            }
        }
    }

    const auto& vc = snap->voiced[static_cast<std::size_t>(idx)];
    const auto& names = snap->use_flats ? core::PC_NAMES_FLAT : core::PC_NAMES_SHARP;
    juce::String voicing;
    voicing << names[core::mod12(vc.bass_midi)] << (vc.bass_midi / 12 - 1);
    for (int p : vc.upper_notes) {
        voicing << " · " << names[core::mod12(p)] << (p / 12 - 1);
    }

    // Check if this chord span is locked
    bool locked = false;
    const double step_beats = static_cast<double>(snap->chord_stride) / static_cast<double>(core::FRAMES_PER_BEAT);
    const int s0 = std::clamp(core::py_round_int(vc.event.onset_beat / step_beats),
                              0, std::max(0, static_cast<int>(snap->locked_mask.size()) - 1));
    if (s0 >= 0 && s0 < static_cast<int>(snap->locked_mask.size())) {
        locked = (snap->locked_mask[static_cast<std::size_t>(s0)] != 0);
    }

    vinyl_widget_.setChord(vc.event.chord_id, vc.event.bass_pc, snap->use_flats, locked, voicing, is_hover);
}

void ChordGPTPluginEditor::timerCallback() {
    const uint64_t c = processor_.uiChangeCounter();
    if (c != last_ui_counter_) {
        last_ui_counter_ = c;
        refreshFromSnapshot();
    }

    const double playhead = processor_.currentPlayheadBeat();
    canvas_.setPlayheadBeat(playhead);
    updateVinylWidget();

    const bool armed = processor_.isCaptureArmed();
    const bool playing = processor_.isHostPlaying() || processor_.isInternalPlaying();
    vinyl_widget_.tickAnimation(1.0f / 60.0f, playhead, playing, armed);

    if (armed) {
        record_btn_.setButtonText("Stop (" + juce::String(processor_.capturedEventCount()) + ")");
        record_btn_.setColour(juce::TextButton::buttonColourId, palette::kCoral);
        record_btn_.setColour(juce::TextButton::textColourOffId, palette::kWhite);
    } else {
        record_btn_.setButtonText("Record");
        record_btn_.setColour(juce::TextButton::buttonColourId, palette::kCoralSoft);
        record_btn_.setColour(juce::TextButton::textColourOffId, palette::kInk);
    }

    play_btn_.setButtonText(playing ? "Stop" : "Play");
    if (playing) {
        play_btn_.setColour(juce::TextButton::buttonColourId, palette::kGold);
        play_btn_.setColour(juce::TextButton::textColourOffId, palette::kInk);
    } else {
        play_btn_.setColour(juce::TextButton::buttonColourId, palette::kIndigo);
        play_btn_.setColour(juce::TextButton::textColourOffId, palette::kWhite);
    }
}

}  // namespace chord_gpt::ui
