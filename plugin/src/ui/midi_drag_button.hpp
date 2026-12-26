#pragma once

#include <functional>
#include <juce_gui_basics/juce_gui_basics.h>

namespace chord_gpt::ui {

// Button that exports harmonized chords+melody to a temporary .mid file and initiates
// native OS external drag-and-drop directly onto a DAW track (Logic Pro / Ableton / Reaper).
class MidiDragButton final : public juce::Component,
                             public juce::SettableTooltipClient {
public:
    using ExportFn = std::function<bool(const juce::File& target)>;
    using HasDataFn = std::function<bool()>;

    MidiDragButton(ExportFn exportFn, HasDataFn hasDataFn)
        : export_fn_(std::move(exportFn)), has_data_fn_(std::move(hasDataFn)) {
        setWantsKeyboardFocus(false);
        setMouseCursor(juce::MouseCursor::DraggingHandCursor);
        setTooltip("Drag onto a DAW MIDI track (or click to save .mid)");
    }

    void paint(juce::Graphics& g) override {
        const bool ready = has_data_fn_ && has_data_fn_();
        const auto bounds = getLocalBounds().toFloat().reduced(1.0f);

        juce::Colour bg = ready ? juce::Colour(0xFF1F6F78) : juce::Colour(0xFF232936);
        if (ready && hovered_) bg = bg.brighter(0.15f);
        if (ready && dragging_) bg = bg.darker(0.1f);

        g.setColour(bg);
        g.fillRoundedRectangle(bounds, 6.0f);

        g.setColour(ready ? juce::Colour(0xFF4FD1C5) : juce::Colour(0xFF3A4254));
        g.drawRoundedRectangle(bounds, 6.0f, 1.0f);

        g.setColour(ready ? juce::Colours::white : juce::Colour(0xFF7B8599));
        g.setFont(juce::FontOptions(12.5f, juce::Font::bold));
        g.drawText(dragging_ ? "Drop in DAW..." : "Drag .mid", bounds, juce::Justification::centred);
    }

    void mouseEnter(const juce::MouseEvent&) override {
        hovered_ = true;
        repaint();
    }

    void mouseExit(const juce::MouseEvent&) override {
        hovered_ = false;
        repaint();
    }

    void mouseDown(const juce::MouseEvent& e) override {
        drag_started_ = false;
        mouse_down_pos_ = e.getPosition();
    }

    void mouseDrag(const juce::MouseEvent& e) override {
        if (drag_started_ || !has_data_fn_ || !has_data_fn_() || !export_fn_) return;
        if (e.getPosition().getDistanceFrom(mouse_down_pos_) < 5) return;

        drag_started_ = true;
        dragging_ = true;
        repaint();

        const auto temp_dir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                  .getChildFile("ChordGPT_Exports");
        temp_dir.createDirectory();
        const auto out_file = temp_dir.getChildFile(
            "ChordGPT_" + juce::String(juce::Time::currentTimeMillis()) + ".mid");

        if (export_fn_(out_file)) {
            juce::DragAndDropContainer::performExternalDragDropOfFiles(
                juce::StringArray{out_file.getFullPathName()}, false, this);
        }

        dragging_ = false;
        repaint();
    }

    void mouseUp(const juce::MouseEvent& e) override {
        if (drag_started_ || !has_data_fn_ || !has_data_fn_() || !export_fn_) return;
        if (!getLocalBounds().contains(e.getPosition())) return;

        // Simple click opens a save dialog as a convenient alternative to dragging
        file_chooser_ = std::make_unique<juce::FileChooser>(
            "Export Harmonized MIDI",
            juce::File::getSpecialLocation(juce::File::userDesktopDirectory).getChildFile("harmonized.mid"),
            "*.mid");
        file_chooser_->launchAsync(
            juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles |
                juce::FileBrowserComponent::warnAboutOverwriting,
            [this](const juce::FileChooser& fc) {
                const auto f = fc.getResult();
                if (f != juce::File{}) {
                    export_fn_(f.withFileExtension(".mid"));
                }
            });
    }

private:
    ExportFn export_fn_;
    HasDataFn has_data_fn_;
    bool hovered_ = false;
    bool dragging_ = false;
    bool drag_started_ = false;
    juce::Point<int> mouse_down_pos_;
    std::unique_ptr<juce::FileChooser> file_chooser_;
};

}  // namespace chord_gpt::ui
