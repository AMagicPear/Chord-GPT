#pragma once

#include <functional>
#include <juce_gui_basics/juce_gui_basics.h>

#include "ui/equiharm_theme.hpp"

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
        auto bounds = getLocalBounds().toFloat().reduced(1.5f, 1.5f);
        auto box = bounds.withTrimmedRight(2.0f).withTrimmedBottom(2.0f);
        if (ready && dragging_) {
            box = box.translated(1.5f, 1.5f);
        }

        juce::Colour bg = ready ? palette::kGold : palette::kCreamAlt;
        if (ready && hovered_) bg = bg.brighter(0.08f);
        if (ready && dragging_) bg = palette::kGoldDark;

        const float radius = 8.0f;
        if (!ready || !dragging_) {
            g.setColour(ready ? palette::kInk : palette::kInk.withAlpha(0.35f));
            g.fillRoundedRectangle(box.translated(2.0f, 2.0f), radius);
        }

        g.setColour(bg);
        g.fillRoundedRectangle(box, radius);

        g.setColour(ready ? palette::kInk : palette::kInkMuted.withAlpha(0.6f));
        g.drawRoundedRectangle(box, radius, 1.8f);

        // Grip dots icon on the left when ready
        if (ready && !dragging_) {
            g.setColour(palette::kInk);
            const float gx = box.getX() + 8.5f;
            const float cy = box.getCentreY();
            for (int r = -1; r <= 1; ++r) {
                for (int c = 0; c < 2; ++c) {
                    g.fillEllipse(gx + static_cast<float>(c) * 3.8f,
                                  cy + static_cast<float>(r) * 3.8f - 1.1f,
                                  2.2f, 2.2f);
                }
            }
        }

        g.setColour(ready ? palette::kInk : palette::kInkMuted);
        g.setFont(juce::FontOptions(12.2f, juce::Font::bold));
        auto text_area = (ready && !dragging_) ? box.withTrimmedLeft(14.0f) : box;
        g.drawText(dragging_ ? "Drop..." : "Drag .mid", text_area, juce::Justification::centred);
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
