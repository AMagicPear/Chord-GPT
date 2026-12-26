#include "ui/timeline_canvas.hpp"

#include <algorithm>
#include <cmath>

#include "core/chord_vocab.hpp"
#include "core/meter_clock.hpp"

namespace chord_gpt::ui {

TimelineCanvas::TimelineCanvas(audio::ChordGPTAudioProcessor& processor)
    : processor_(processor) {
    setWantsKeyboardFocus(false);
}

void TimelineCanvas::setSnapshot(std::shared_ptr<const inference::HarmonizationSnapshot> snap) {
    snapshot_ = std::move(snap);
    scroll_x_ = std::clamp(scroll_x_, 0.0f, maxScrollX());
    rebuildChordHitBoxes();
    repaint();
}

void TimelineCanvas::setPlayheadBeat(double beat) {
    if (std::abs(beat - playhead_beat_) > 1e-4) {
        playhead_beat_ = beat;
        repaint();
    }
}

void TimelineCanvas::setPixelsPerBeat(float ppb) {
    pixels_per_beat_ = std::clamp(ppb, 18.0f, 128.0f);
    scroll_x_ = std::clamp(scroll_x_, 0.0f, maxScrollX());
    rebuildChordHitBoxes();
    repaint();
}

void TimelineCanvas::zoomBy(float factor) {
    setPixelsPerBeat(pixels_per_beat_ * factor);
}

float TimelineCanvas::beatToX(double beat) const noexcept {
    return kLeftPadding + static_cast<float>(beat) * pixels_per_beat_ - scroll_x_;
}

double TimelineCanvas::xToBeat(float x) const noexcept {
    return std::max(0.0, static_cast<double>(x - kLeftPadding + scroll_x_) / static_cast<double>(pixels_per_beat_));
}

float TimelineCanvas::maxScrollX() const noexcept {
    const double total_beats = (snapshot_ && snapshot_->length_quarters > 0.0) ? snapshot_->length_quarters : 16.0;
    const float content_w = kLeftPadding * 2.0f + static_cast<float>(total_beats) * pixels_per_beat_;
    return std::max(0.0f, content_w - static_cast<float>(getWidth()));
}

void TimelineCanvas::rebuildChordHitBoxes() {
    chord_boxes_.clear();
    if (!snapshot_ || snapshot_->voiced.empty()) return;

    const float chord_top = static_cast<float>(getHeight()) - kChordLaneHeight + 6.0f;
    const float chord_h = kChordLaneHeight - 14.0f;
    const bool use_notated = (snapshot_->model_time_unit == inference::TimeUnit::NotatedBeat);
    core::MeterClock clock(snapshot_->meters, core::ClockSource::Quarter);
    const double step_beats = static_cast<double>(snapshot_->chord_stride) / static_cast<double>(core::FRAMES_PER_BEAT);

    for (std::size_t i = 0; i < snapshot_->voiced.size(); ++i) {
        const auto& vc = snapshot_->voiced[i];
        const float x0 = beatToX(vc.event.onset_beat);
        const float x1 = beatToX(vc.event.offset_beat);

        const double b0 = use_notated ? clock.quarter_to_notated(vc.event.onset_beat) : vc.event.onset_beat;
        const double b1 = use_notated ? clock.quarter_to_notated(vc.event.offset_beat) : vc.event.offset_beat;
        const int s0 = std::clamp(core::py_round_int(b0 / step_beats), 0, std::max(0, snapshot_->chord_steps - 1));
        const int s1 = std::clamp(std::max(s0 + 1, core::py_round_int(b1 / step_beats)), s0 + 1, snapshot_->chord_steps);

        bool locked = false;
        for (int t = s0; t < s1 && t < static_cast<int>(snapshot_->locked_mask.size()); ++t) {
            if (snapshot_->locked_mask[t] != 0) {
                locked = true;
                break;
            }
        }

        ChordHitBox box;
        box.bounds = juce::Rectangle<float>(x0 + 1.5f, chord_top, std::max(10.0f, x1 - x0 - 3.0f), chord_h);
        box.event_index = static_cast<int>(i);
        box.start_step = s0;
        box.end_step = s1;
        box.chord_id = vc.event.chord_id;
        box.is_locked = locked;
        chord_boxes_.push_back(box);
    }
}

void TimelineCanvas::resized() {
    scroll_x_ = std::clamp(scroll_x_, 0.0f, maxScrollX());
    rebuildChordHitBoxes();
}

void TimelineCanvas::paint(juce::Graphics& g) {
    const auto bounds = getLocalBounds().toFloat();
    const float w = bounds.getWidth();
    const float h = bounds.getHeight();

    // Background panels
    g.setColour(juce::Colour(0xFF10131A));
    g.fillRoundedRectangle(bounds, 8.0f);

    const float piano_top = kRulerHeight;
    const float piano_h = std::max(40.0f, h - kRulerHeight - kChordLaneHeight);
    const float chord_top = piano_top + piano_h;

    // Ruler strip
    g.setColour(juce::Colour(0xFF181D27));
    g.fillRect(0.0f, 0.0f, w, kRulerHeight);

    // Chord lane strip
    g.setColour(juce::Colour(0xFF141822));
    g.fillRect(0.0f, chord_top, w, kChordLaneHeight);

    // Horizontal dividers
    g.setColour(juce::Colour(0xFF262D3D));
    g.drawHorizontalLine(static_cast<int>(piano_top), 0.0f, w);
    g.drawHorizontalLine(static_cast<int>(chord_top), 0.0f, w);

    const double total_beats = (snapshot_ && snapshot_->length_quarters > 0.0) ? snapshot_->length_quarters : 16.0;
    const int ts_num = (snapshot_ && !snapshot_->meters.empty()) ? snapshot_->meters.front().beats_per_bar : 4;
    const int ts_den = (snapshot_ && !snapshot_->meters.empty()) ? snapshot_->meters.front().beat_unit : 4;
    const double bar_quarters = static_cast<double>(core::frames_per_bar_from_meter(ts_num, ts_den)) / 4.0;
    const double beat_step = (ts_den == 8 && ts_num % 3 == 0) ? 1.5 : 1.0;

    // Draw bar & beat gridlines
    const int num_bars = static_cast<int>(std::ceil(total_beats / std::max(0.5, bar_quarters))) + 1;
    g.setFont(juce::FontOptions(11.0f));
    for (int bar = 0; bar <= num_bars; ++bar) {
        const double bar_q = static_cast<double>(bar) * bar_quarters;
        const float bx = beatToX(bar_q);
        if (bx >= -40.0f && bx <= w + 40.0f) {
            g.setColour(juce::Colour(0xFF2B3345));
            g.drawVerticalLine(static_cast<int>(bx), 0.0f, h);
            g.setColour(juce::Colour(0xFF94A3B8));
            g.drawText(juce::String(bar + 1), static_cast<int>(bx) + 4, 5, 34, 18, juce::Justification::centredLeft);
        }
        // Sub-beat lines inside bar
        for (double sub = beat_step; sub < bar_quarters - 1e-4; sub += beat_step) {
            const float sx = beatToX(bar_q + sub);
            if (sx >= 0.0f && sx <= w) {
                g.setColour(juce::Colour(0xFF1C2230));
                g.drawVerticalLine(static_cast<int>(sx), piano_top, chord_top);
            }
        }
    }

    // Empty state prompt
    if (!snapshot_ || snapshot_->melody_notes.empty()) {
        g.setColour(juce::Colour(0xFF8B97AD));
        g.setFont(juce::FontOptions(16.0f, juce::Font::bold));
        g.drawText("Drop a .mid file here, click Open MIDI, or arm Record",
                   juce::Rectangle<float>(0.0f, piano_top, w, piano_h),
                   juce::Justification::centred);
        g.setFont(juce::FontOptions(12.5f));
        g.setColour(juce::Colour(0xFF5F6B82));
        g.drawText("Click any generated chord below to lock it and re-harmonize the entire progression in <1 ms",
                   juce::Rectangle<float>(0.0f, chord_top, w, kChordLaneHeight),
                   juce::Justification::centred);
    } else {
        // Compute melody pitch range
        int min_p = 127;
        int max_p = 0;
        for (const auto& n : snapshot_->melody_notes) {
            min_p = std::min(min_p, n.midi);
            max_p = std::max(max_p, n.midi);
        }
        min_p = std::max(24, min_p - 3);
        max_p = std::min(108, std::max(min_p + 14, max_p + 3));
        const int span = std::max(12, max_p - min_p + 1);
        const float row_h = (piano_h - 14.0f) / static_cast<float>(span);

        // Subtle C-octave lines
        for (int p = min_p; p <= max_p; ++p) {
            if (p % 12 == 0) {
                const float y = piano_top + 7.0f + static_cast<float>(max_p - p) * row_h;
                g.setColour(juce::Colour(0xFF1D2434));
                g.drawHorizontalLine(static_cast<int>(y), 0.0f, w);
            }
        }

        // Draw melody notes
        for (const auto& n : snapshot_->melody_notes) {
            const float x0 = beatToX(n.onset);
            const float x1 = beatToX(n.offset);
            if (x1 < 0.0f || x0 > w) continue;

            const float y = piano_top + 7.0f + static_cast<float>(max_p - n.midi) * row_h;
            const float nh = std::clamp(row_h * 0.88f, 4.0f, 16.0f);
            const juce::Rectangle<float> rect(x0, y, std::max(4.0f, x1 - x0 - 1.0f), nh);

            g.setColour(juce::Colour(0xFF38BDF8));
            g.fillRoundedRectangle(rect, 3.0f);
            g.setColour(juce::Colour(0xFFBAE6FD).withAlpha(0.55f));
            g.drawRoundedRectangle(rect, 3.0f, 0.8f);
        }

        // Draw chord blocks in the bottom chord lane
        rebuildChordHitBoxes();
        for (const auto& box : chord_boxes_) {
            if (box.bounds.getRight() < 0.0f || box.bounds.getX() > w) continue;
            const auto& vc = snapshot_->voiced[static_cast<std::size_t>(box.event_index)];
            const bool is_hover = (box.event_index == hovered_chord_idx_);

            juce::Colour fill = box.is_locked ? juce::Colour(0xFF3A2B13) : juce::Colour(0xFF1B2B34);
            juce::Colour border = box.is_locked ? juce::Colour(0xFFF59E0B) : juce::Colour(0xFF2DD4BF);
            if (is_hover) {
                fill = fill.brighter(0.18f);
                border = border.brighter(0.25f);
            }

            g.setColour(fill);
            g.fillRoundedRectangle(box.bounds, 6.0f);
            g.setColour(border);
            g.drawRoundedRectangle(box.bounds, 6.0f, box.is_locked ? 1.8f : 1.0f);

            const std::string sym = core::chord_to_symbol(vc.event.chord_id, vc.event.bass_pc, snapshot_->use_flats);
            g.setColour(juce::Colours::white);
            g.setFont(juce::FontOptions(14.5f, juce::Font::bold));
            g.drawText(juce::String(sym),
                       box.bounds.withTrimmedTop(6.0f).withHeight(22.0f).reduced(5.0f, 0.0f),
                       juce::Justification::centredLeft, true);

            // Show lock badge or DP voicing note summary
            if (box.bounds.getWidth() > 44.0f) {
                if (box.is_locked) {
                    g.setColour(juce::Colour(0xFFFBBF24));
                    g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
                    g.drawText("LOCKED",
                               box.bounds.withTrimmedBottom(6.0f).withTop(box.bounds.getBottom() - 20.0f).reduced(5.0f, 0.0f),
                               juce::Justification::centredLeft, true);
                } else {
                    juce::String voicing_txt;
                    const auto& names = snapshot_->use_flats ? core::PC_NAMES_FLAT : core::PC_NAMES_SHARP;
                    voicing_txt << names[core::mod12(vc.bass_midi)] << (vc.bass_midi / 12 - 1);
                    for (int p : vc.upper_notes) {
                        voicing_txt << " " << names[core::mod12(p)] << (p / 12 - 1);
                    }
                    g.setColour(juce::Colour(0xFF7FA7B5));
                    g.setFont(juce::FontOptions(9.5f));
                    g.drawText(voicing_txt,
                               box.bounds.withTrimmedBottom(5.0f).withTop(box.bounds.getBottom() - 20.0f).reduced(5.0f, 0.0f),
                               juce::Justification::centredLeft, true);
                }
            }
        }
    }

    // Playhead cursor
    const float px = beatToX(playhead_beat_);
    if (px >= 0.0f && px <= w) {
        g.setColour(juce::Colour(0xFFF43F5E));
        g.drawLine(px, 0.0f, px, h, 2.0f);
        juce::Path tri;
        tri.addTriangle(px - 5.0f, 0.0f, px + 5.0f, 0.0f, px, 8.0f);
        g.fillPath(tri);
    }

    // File drag-over highlight
    if (file_drag_hover_) {
        g.setColour(juce::Colour(0xFF38BDF8).withAlpha(0.16f));
        g.fillRoundedRectangle(bounds, 8.0f);
        g.setColour(juce::Colour(0xFF38BDF8));
        g.drawRoundedRectangle(bounds.reduced(1.5f), 8.0f, 2.5f);
    } else {
        g.setColour(juce::Colour(0xFF262D3D));
        g.drawRoundedRectangle(bounds.reduced(0.5f), 8.0f, 1.0f);
    }
}

void TimelineCanvas::mouseMove(const juce::MouseEvent& e) {
    int found = -1;
    const auto pt = e.position;
    for (const auto& box : chord_boxes_) {
        if (box.bounds.contains(pt)) {
            found = box.event_index;
            break;
        }
    }
    if (found != hovered_chord_idx_) {
        hovered_chord_idx_ = found;
        setMouseCursor(found >= 0 ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void TimelineCanvas::mouseExit(const juce::MouseEvent&) {
    if (hovered_chord_idx_ != -1) {
        hovered_chord_idx_ = -1;
        setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void TimelineCanvas::mouseDown(const juce::MouseEvent& e) {
    const auto pt = e.position;

    // Click in top bar ruler scrubs playhead
    if (pt.y <= kRulerHeight) {
        processor_.setPlayheadBeat(xToBeat(pt.x));
        return;
    }

    // Check chord blocks
    for (const auto& box : chord_boxes_) {
        if (box.bounds.contains(pt)) {
            if (e.mods.isRightButtonDown() || e.mods.isAltDown()) {
                // Quick toggle lock/unlock of current chord
                if (box.is_locked) {
                    processor_.unlockChordSpan(box.start_step, box.end_step);
                } else {
                    processor_.lockChordSpan(box.start_step, box.end_step, box.chord_id);
                }
            } else {
                showChordPickerMenu(box);
            }
            return;
        }
    }
}

void TimelineCanvas::showChordPickerMenu(const ChordHitBox& box) {
    const bool use_flats = snapshot_ && snapshot_->use_flats;
    const auto& pc_names = use_flats ? core::PC_NAMES_FLAT : core::PC_NAMES_SHARP;

    juce::PopupMenu menu;
    const std::string cur_sym = core::chord_to_symbol(box.chord_id, core::NO_BASS_ID, use_flats);

    if (box.is_locked) {
        menu.addItem(1, "Unlock This Chord (" + juce::String(cur_sym) + ")");
    } else {
        menu.addItem(2, "Lock Current Chord (" + juce::String(cur_sym) + ")");
    }
    menu.addItem(3, "Unlock All Chords");
    menu.addSeparator();

    // Curated common qualities first in each root submenu, plus all 26 canonical qualities
    constexpr int kQuickQualities[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 19, 22, 23};
    for (int r = 0; r < 12; ++r) {
        juce::PopupMenu root_sub;
        for (int q : kQuickQualities) {
            const int cid = core::encode_chord_id(r, q);
            const std::string label = core::chord_to_symbol(cid, core::NO_BASS_ID, use_flats);
            const bool is_cur = (cid == box.chord_id);
            root_sub.addItem(1000 + cid, juce::String(label), true, is_cur);
        }
        menu.addSubMenu("Set " + juce::String(pc_names[r]) + "...", root_sub);
    }
    menu.addSeparator();
    menu.addItem(1000 + core::NO_CHORD_ID, "Lock as N.C. (No Chord)");

    const int s0 = box.start_step;
    const int s1 = box.end_step;
    const int cur_cid = box.chord_id;
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(this),
                       [this, s0, s1, cur_cid](int result) {
                           if (result == 1) {
                               processor_.unlockChordSpan(s0, s1);
                           } else if (result == 2) {
                               processor_.lockChordSpan(s0, s1, cur_cid);
                           } else if (result == 3) {
                               processor_.clearAllLocks();
                           } else if (result >= 1000 && result <= 1000 + core::NO_CHORD_ID) {
                               processor_.lockChordSpan(s0, s1, result - 1000);
                           }
                       });
}

void TimelineCanvas::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) {
    if (e.mods.isCommandDown() || e.mods.isCtrlDown()) {
        zoomBy(wheel.deltaY > 0.0f ? 1.15f : (1.0f / 1.15f));
    } else {
        const float delta = (std::abs(wheel.deltaX) > std::abs(wheel.deltaY)) ? -wheel.deltaX : -wheel.deltaY;
        scroll_x_ = std::clamp(scroll_x_ + delta * 180.0f, 0.0f, maxScrollX());
        rebuildChordHitBoxes();
        repaint();
    }
}

bool TimelineCanvas::isInterestedInFileDrag(const juce::StringArray& files) {
    for (const auto& f : files) {
        if (f.endsWithIgnoreCase(".mid") || f.endsWithIgnoreCase(".midi")) {
            return true;
        }
    }
    return false;
}

void TimelineCanvas::fileDragEnter(const juce::StringArray&, int, int) {
    file_drag_hover_ = true;
    repaint();
}

void TimelineCanvas::fileDragExit(const juce::StringArray&) {
    file_drag_hover_ = false;
    repaint();
}

void TimelineCanvas::filesDropped(const juce::StringArray& files, int, int) {
    file_drag_hover_ = false;
    repaint();
    for (const auto& path : files) {
        if (path.endsWithIgnoreCase(".mid") || path.endsWithIgnoreCase(".midi")) {
            processor_.loadMidiFile(juce::File(path));
            break;
        }
    }
}

}  // namespace chord_gpt::ui
