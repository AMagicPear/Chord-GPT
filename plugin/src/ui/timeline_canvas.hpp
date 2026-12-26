#pragma once

#include <memory>
#include <vector>

#include <juce_gui_basics/juce_gui_basics.h>

#include "audio/plugin_processor.hpp"

namespace chord_gpt::ui {

class TimelineCanvas final : public juce::Component,
                             public juce::FileDragAndDropTarget {
public:
    explicit TimelineCanvas(audio::ChordGPTAudioProcessor& processor);

    void setSnapshot(std::shared_ptr<const inference::HarmonizationSnapshot> snap);
    void setPlayheadBeat(double beat);
    void setPixelsPerBeat(float ppb);
    float pixelsPerBeat() const noexcept { return pixels_per_beat_; }
    void zoomBy(float factor);
    int hoveredChordIndex() const noexcept { return hovered_chord_idx_; }

    // juce::Component
    void paint(juce::Graphics& g) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseExit(const juce::MouseEvent& e) override;
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

    // juce::FileDragAndDropTarget (drag-in .mid directly onto canvas)
    bool isInterestedInFileDrag(const juce::StringArray& files) override;
    void fileDragEnter(const juce::StringArray& files, int x, int y) override;
    void fileDragExit(const juce::StringArray& files) override;
    void filesDropped(const juce::StringArray& files, int x, int y) override;

private:
    struct ChordHitBox {
        juce::Rectangle<float> bounds;
        int event_index = -1;
        int start_step = 0;
        int end_step = 0;
        int chord_id = core::NO_CHORD_ID;
        bool is_locked = false;
    };

    float beatToX(double beat) const noexcept;
    double xToBeat(float x) const noexcept;
    void rebuildChordHitBoxes();
    void showChordPickerMenu(const ChordHitBox& box);
    float maxScrollX() const noexcept;

    audio::ChordGPTAudioProcessor& processor_;
    std::shared_ptr<const inference::HarmonizationSnapshot> snapshot_;

    float pixels_per_beat_ = 46.0f;
    float scroll_x_ = 0.0f;
    double playhead_beat_ = 0.0;
    bool file_drag_hover_ = false;
    int hovered_chord_idx_ = -1;
    std::vector<ChordHitBox> chord_boxes_;

    static constexpr float kRulerHeight = 28.0f;
    static constexpr float kChordLaneHeight = 78.0f;
    static constexpr float kLeftPadding = 12.0f;
};

}  // namespace chord_gpt::ui
