#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <juce_gui_basics/juce_gui_basics.h>

#include "core/chord_vocab.hpp"
#include "ui/equiharm_theme.hpp"

namespace chord_gpt::ui {

// Live animated EquiHarm C12 pitch-class vinyl wheel & headphone-cat mascot panel,
// directly inspired by the EquiHarm cover artwork.
class C12VinylWidget final : public juce::Component {
public:
    C12VinylWidget() {
        setWantsKeyboardFocus(false);
        setInterceptsMouseClicks(false, false);
    }

    // Updates the displayed chord. Pass NO_CHORD_ID to show the signature C-E-G idle triad.
    void setChord(int chord_id,
                  int bass_pc,
                  bool use_flats,
                  bool is_locked,
                  const juce::String& voicing_summary = {},
                  bool is_hovered = false) {
        const bool chord_changed = (chord_id != chord_id_ || bass_pc != bass_pc_);
        if (!chord_changed && use_flats == use_flats_ &&
            is_locked == is_locked_ && voicing_summary == voicing_summary_ && is_hovered == is_hovered_) {
            return;
        }
        if (chord_changed) {
            chord_pop_ = 1.0f;
            ear_twitch_ = 1.0f;
        }
        chord_id_ = chord_id;
        bass_pc_ = bass_pc;
        use_flats_ = use_flats;
        is_locked_ = is_locked;
        voicing_summary_ = voicing_summary;
        is_hovered_ = is_hovered;
        repaint();
    }

    // Advances smooth animations (called at ~60 Hz from editor timer).
    void tickAnimation(float dt_sec, double playhead_beat, bool is_playing, bool is_recording) {
        dt_sec = std::clamp(dt_sec, 0.001f, 0.08f);
        anim_time_ += dt_sec;
        playhead_beat_ = playhead_beat;
        is_playing_ = is_playing;
        is_recording_ = is_recording;

        // Smooth activity blend (0 = idle, 1 = playing/recording)
        const float target_energy = (is_playing || is_recording) ? 1.0f : 0.0f;
        energy_ += (target_energy - energy_) * std::min(1.0f, dt_sec * 8.0f);

        // Vinyl rotation: steady spin while playing, gentle slow drift when idle
        const float spin_speed = is_playing ? 2.4f : (is_recording ? 1.3f : 0.22f);
        vinyl_angle_ = std::fmod(vinyl_angle_ + dt_sec * spin_speed, juce::MathConstants<float>::twoPi);

        // Decay chord-change elastic pop & ear twitch
        chord_pop_ *= std::exp(-dt_sec * 9.5f);
        if (chord_pop_ < 0.002f) chord_pop_ = 0.0f;

        ear_twitch_ *= std::exp(-dt_sec * 7.0f);
        if (ear_twitch_ < 0.002f) ear_twitch_ = 0.0f;

        // Beat-synced pulse (strong thump on each beat while playing)
        if (is_playing) {
            const float beat_frac = static_cast<float>(playhead_beat - std::floor(playhead_beat));
            const float target_pulse = std::exp(-beat_frac * 5.2f);
            beat_pulse_ += (target_pulse - beat_pulse_) * std::min(1.0f, dt_sec * 24.0f);
        } else if (is_recording) {
            beat_pulse_ = 0.5f + 0.5f * std::sin(anim_time_ * 6.5f);
        } else {
            beat_pulse_ *= std::exp(-dt_sec * 6.0f);
        }

        // Organic eye blink cycle every ~3.8 seconds
        blink_timer_ -= dt_sec;
        if (blink_timer_ <= 0.0f) {
            blink_phase_ = 1.0f;
            // Vary next blink interval organically between 2.8s and 4.8s
            const float pseudo = 0.5f + 0.5f * std::sin(anim_time_ * 3.17f);
            blink_timer_ = 2.8f + pseudo * 2.0f;
        }
        if (blink_phase_ > 0.0f) {
            blink_phase_ = std::max(0.0f, blink_phase_ - dt_sec * 6.5f);
        }

        // Smooth pupil glance toward active root note on the vinyl
        int root_pc = 0;
        if (chord_id_ >= 0 && chord_id_ < core::NUM_CHORD_CLASSES) {
            root_pc = core::decode_chord_id(chord_id_).first;
        }
        const float root_angle = -juce::MathConstants<float>::halfPi +
                                 static_cast<float>(root_pc) * (juce::MathConstants<float>::twoPi / 12.0f);
        const float target_gx = (is_playing || is_hovered_)
            ? std::cos(root_angle) * 2.2f
            : std::sin(anim_time_ * 0.7f) * 1.4f;
        const float target_gy = (is_playing || is_hovered_)
            ? (1.2f + std::sin(root_angle) * 1.2f)
            : (0.4f + std::cos(anim_time_ * 0.55f) * 0.6f);
        pupil_gx_ += (target_gx - pupil_gx_) * std::min(1.0f, dt_sec * 7.5f);
        pupil_gy_ += (target_gy - pupil_gy_) * std::min(1.0f, dt_sec * 7.5f);

        repaint();
    }

    void paint(juce::Graphics& g) override {
        const auto bounds = getLocalBounds().toFloat().reduced(1.0f);
        auto card = bounds.withTrimmedRight(2.5f).withTrimmedBottom(2.5f);
        const float w = card.getWidth();
        const float h = card.getHeight();
        const float radius = 12.0f;

        // Hard offset shadow + indigo card
        drawPopCard(g, card, radius, palette::kIndigo, palette::kInk, 2.0f, 2.5f);

        // Clip decorative elements inside the indigo card
        {
            juce::Graphics::ScopedSaveState ss(g);
            juce::Path clip;
            clip.addRoundedRectangle(card.reduced(1.0f), radius - 1.0f);
            g.reduceClipRegion(clip);

            // Subtle pulsing concentric vinyl-wave arcs in upper-right corner (cover motif)
            const float arc_alpha = 0.10f + 0.07f * beat_pulse_;
            g.setColour(palette::kWhite.withAlpha(arc_alpha));
            for (int i = 0; i < 3; ++i) {
                const float r = 34.0f + static_cast<float>(i) * 16.0f + beat_pulse_ * 3.0f;
                g.drawEllipse(card.getRight() - r * 0.45f, card.getY() - r * 0.55f, r * 2.0f, r * 2.0f, 1.3f);
            }

            // Twinkling cover sparkles (boosted slightly on chord change)
            const float tw1 = 0.80f + 0.25f * std::sin(anim_time_ * 3.1f) + chord_pop_ * 0.25f;
            const float tw2 = 0.80f + 0.25f * std::sin(anim_time_ * 2.4f + 2.1f) + chord_pop_ * 0.20f;
            const float tw3 = 0.78f + 0.28f * std::sin(anim_time_ * 3.7f + 4.2f) + beat_pulse_ * 0.20f;
            drawSparkle(g, card.getRight() - 18.0f, card.getY() + 24.0f, 7.2f * tw1, palette::kGold);
            drawSparkle(g, card.getX() + 18.0f, card.getY() + 56.0f, 5.8f * tw2, palette::kCreamBg);
            drawSparkle(g, card.getRight() - 22.0f, card.getBottom() - 96.0f, 4.8f * tw3, palette::kGoldSoft);
        }

        // Compute vertical layout: center Cat + C12 Vinyl cleanly above the chord readout
        const float cx = card.getCentreX();
        const float readout_h = 68.0f;
        const float art_h = std::max(150.0f, h - readout_h - 14.0f);
        const float vinyl_r = std::clamp(std::min(w * 0.39f, (art_h - 14.0f) / 3.45f), 38.0f, 68.0f);
        const float group_h = 3.31f * vinyl_r;
        const float group_top = card.getY() + (art_h - group_h) * 0.5f;
        const float vinyl_cy = group_top + 2.31f * vinyl_r;
        const float cat_scale = vinyl_r / 58.0f;
        const float cat_cy = vinyl_cy - vinyl_r - 28.0f * cat_scale;

        drawCatMascot(g, cx, cat_cy, cat_scale);
        drawVinylWheel(g, cx, vinyl_cy, vinyl_r);
        drawCatPaws(g, cx, vinyl_cy, vinyl_r);

        // Chord readout panel at the bottom
        auto readout = juce::Rectangle<float>(card.getX() + 10.0f,
                                              card.getBottom() - readout_h - 6.0f,
                                              w - 20.0f,
                                              readout_h);
        drawChordReadout(g, readout);
    }

private:
    void drawCatMascot(juce::Graphics& g, float cx, float cy, float s) const {
        // Musical head bob & gentle groove sway
        const float idle_breath = std::sin(anim_time_ * 2.0f) * 1.4f * s;
        const float beat_bob = beat_pulse_ * 3.8f * s * energy_;
        const float head_dy = idle_breath * (1.0f - energy_ * 0.6f) + beat_bob;

        const float sway_rad = is_playing_
            ? std::sin(static_cast<float>(playhead_beat_) * juce::MathConstants<float>::pi) * 0.055f
            : std::sin(anim_time_ * 1.1f) * 0.018f;

        juce::Graphics::ScopedSaveState ss(g);
        g.addTransform(juce::AffineTransform::rotation(sway_rad, cx, cy + 28.0f * s)
                           .translated(0.0f, head_dy));

        const float head_w = 84.0f * s;
        const float head_h = 64.0f * s;

        // Headphone arch (subtle outward pulse on beat)
        const float cup_bump = beat_pulse_ * 1.6f * s * energy_;
        const float band_rx = 48.0f * s + cup_bump * 0.5f;
        const float band_ry = 45.0f * s;
        const float band_cy = cy + 4.0f * s;
        juce::Path band;
        band.addCentredArc(cx, band_cy, band_rx, band_ry, 0.0f,
                           -juce::MathConstants<float>::halfPi,
                           juce::MathConstants<float>::halfPi, true);
        g.setColour(palette::kInk);
        g.strokePath(band, juce::PathStrokeType(11.0f * s, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(palette::kGold);
        g.strokePath(band, juce::PathStrokeType(6.4f * s, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        // Cat ears (with subtle twitch on chord changes)
        const float twitch_off = std::sin(ear_twitch_ * juce::MathConstants<float>::pi * 2.0f) * ear_twitch_ * 3.5f * s;
        auto drawEar = [&](float dir) {
            const float tip_dx = (dir > 0.0f) ? twitch_off : -twitch_off * 0.5f;
            juce::Path outer;
            outer.startNewSubPath(cx + dir * 38.0f * s, cy - 2.0f * s);
            outer.lineTo(cx + dir * 34.0f * s + tip_dx, cy - 35.0f * s);
            outer.lineTo(cx + dir * 10.0f * s, cy - 18.0f * s);
            outer.closeSubPath();
            g.setColour(palette::kInk);
            g.fillPath(outer);

            juce::Path inner;
            inner.startNewSubPath(cx + dir * 32.5f * s, cy - 8.0f * s);
            inner.lineTo(cx + dir * 30.0f * s + tip_dx * 0.75f, cy - 26.0f * s);
            inner.lineTo(cx + dir * 16.5f * s, cy - 16.0f * s);
            inner.closeSubPath();
            g.setColour(palette::kCoral);
            g.fillPath(inner);
        };
        drawEar(-1.0f);
        drawEar(1.0f);

        // Cat head silhouette
        g.setColour(palette::kInk);
        g.fillRoundedRectangle(cx - head_w * 0.5f, cy - 24.0f * s, head_w, head_h, 26.0f * s);

        // Headphone earcups (bounce slightly outward on the beat)
        auto drawCup = [&](float dir) {
            const float cup_w = 17.5f * s;
            const float cup_h = 33.0f * s + cup_bump;
            const float cup_x = cx + dir * band_rx - cup_w * 0.5f;
            const float cup_y = cy - 4.0f * s - cup_bump * 0.5f;
            const juce::Rectangle<float> cup(cup_x, cup_y, cup_w, cup_h);
            g.setColour(palette::kGold);
            g.fillRoundedRectangle(cup, 7.0f * s);
            g.setColour(palette::kInk);
            g.drawRoundedRectangle(cup, 7.0f * s, 2.2f * s);

            // Coral cushion stripe (brightens when recording or on beat)
            const float pad_w = 6.5f * s;
            const float pad_x = (dir < 0.0f) ? (cup.getRight() - pad_w - 2.0f * s) : (cup.getX() + 2.0f * s);
            const auto pad_col = is_recording_
                ? palette::kCoral.brighter(0.22f * beat_pulse_)
                : palette::kCoral;
            g.setColour(pad_col);
            g.fillRoundedRectangle(pad_x, cup_y + 4.0f * s, pad_w, cup_h - 8.0f * s, 3.2f * s);
        };
        drawCup(-1.0f);
        drawCup(1.0f);

        // Big cream eyes with natural blink + subtle pupil tracking
        const float blink_amt = std::sin(blink_phase_ * juce::MathConstants<float>::pi);
        const float eye_open = std::clamp(1.0f - blink_amt * 1.15f, 0.0f, 1.0f);

        auto drawEye = [&](float dir) {
            const float ex = cx + dir * 17.5f * s;
            const float ey = cy + 1.5f * s;
            const float ew = 19.5f * s;
            const float eh = 24.5f * s;

            if (eye_open < 0.14f) {
                // Cute curved happy blink line
                juce::Path arc;
                arc.startNewSubPath(ex - ew * 0.42f, ey + 2.0f * s);
                arc.quadraticTo(ex, ey - 4.5f * s, ex + ew * 0.42f, ey + 2.0f * s);
                g.setColour(palette::kCreamBg);
                g.strokePath(arc, juce::PathStrokeType(2.6f * s, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
                return;
            }

            const float cur_eh = eh * eye_open;
            g.setColour(palette::kCreamBg);
            g.fillEllipse(ex - ew * 0.5f, ey - cur_eh * 0.5f, ew, cur_eh);

            // Pupil (tracks active root on the vinyl)
            const float pw = 10.2f * s;
            const float ph = std::min(cur_eh * 0.85f, 14.5f * s);
            const float px = ex + pupil_gx_ * s - dir * 0.8f * s;
            const float py = ey + pupil_gy_ * s;
            g.setColour(palette::kInk);
            g.fillEllipse(px - pw * 0.5f, py - ph * 0.5f, pw, ph);

            // Catchlight
            if (eye_open > 0.45f) {
                g.setColour(palette::kCreamBg);
                g.fillEllipse(px - 3.0f * s, py - 4.8f * s, 3.5f * s, 3.5f * s);
            }
        };
        drawEye(-1.0f);
        drawEye(1.0f);

        // Cute coral nose
        juce::Path nose;
        const float ny = cy + 12.0f * s;
        nose.addTriangle(cx - 3.2f * s, ny - 1.5f * s,
                         cx + 3.2f * s, ny - 1.5f * s,
                         cx, ny + 2.2f * s);
        g.setColour(palette::kCoral);
        g.fillPath(nose);

        // Cute cream 'w' smile
        juce::Path smile;
        smile.startNewSubPath(cx - 7.5f * s, ny + 3.0f * s);
        smile.quadraticTo(cx - 3.5f * s, ny + 7.2f * s, cx, ny + 2.8f * s);
        smile.quadraticTo(cx + 3.5f * s, ny + 7.2f * s, cx + 7.5f * s, ny + 3.0f * s);
        g.setColour(palette::kCreamBg);
        g.strokePath(smile, juce::PathStrokeType(1.7f * s, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        // Blush dashes (3 tiny angled coral marks on each cheek)
        g.setColour(palette::kCoral);
        for (float dir : {-1.0f, 1.0f}) {
            for (int i = 0; i < 3; ++i) {
                const float bx = cx + dir * (15.5f + static_cast<float>(i) * 3.8f) * s;
                const float by = cy + 17.5f * s;
                g.drawLine(bx, by + 2.0f * s, bx + 1.5f * s, by - 2.0f * s, 1.5f * s);
            }
        }

        // Whiskers (subtle wiggle with beat)
        const float whisker_wiggle = std::sin(anim_time_ * 4.0f) * 0.8f * s + beat_pulse_ * 1.4f * s * energy_;
        g.setColour(palette::kCreamBg);
        for (float dir : {-1.0f, 1.0f}) {
            const float wx0 = cx + dir * 31.0f * s;
            const float wx1 = cx + dir * 46.0f * s;
            g.drawLine(wx0, cy + 13.0f * s, wx1, cy + 10.5f * s - whisker_wiggle, 1.5f * s);
            g.drawLine(wx0, cy + 17.0f * s, wx1, cy + 19.0f * s + whisker_wiggle * 0.6f, 1.5f * s);
        }
    }

    void drawCatPaws(juce::Graphics& g, float cx, float cy, float r) const {
        const float paw_w = r * 0.29f;
        const float paw_h = r * 0.27f;

        // Alternate left/right paw rhythmic tap when playing
        const float tap_wave = is_playing_
            ? std::sin(static_cast<float>(playhead_beat_) * juce::MathConstants<float>::pi)
            : 0.0f;

        for (float dir : {-1.0f, 1.0f}) {
            const float paw_tap = is_playing_
                ? std::max(0.0f, dir * tap_wave) * 3.2f
                : (std::sin(anim_time_ * 2.0f + dir) * 0.5f);
            const float px = cx + dir * (r * 0.99f) - paw_w * 0.5f;
            const float py = cy - r * 0.50f - paw_tap;
            const juce::Rectangle<float> paw(px, py, paw_w, paw_h);
            g.setColour(palette::kInk);
            g.fillRoundedRectangle(paw, paw_w * 0.45f);
            g.setColour(palette::kCreamBg);
            g.drawRoundedRectangle(paw, paw_w * 0.45f, 1.6f);

            // Little toe lines
            const float ty0 = paw.getBottom() - paw_h * 0.34f;
            const float ty1 = paw.getBottom() - 2.0f;
            g.drawLine(paw.getCentreX() - paw_w * 0.16f, ty0, paw.getCentreX() - paw_w * 0.16f, ty1, 1.2f);
            g.drawLine(paw.getCentreX() + paw_w * 0.16f, ty0, paw.getCentreX() + paw_w * 0.16f, ty1, 1.2f);
        }
    }

    void drawVinylWheel(juce::Graphics& g, float cx, float cy, float r) const {
        // Outer dark ink vinyl disc
        g.setColour(palette::kInk);
        g.fillEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f);

        // Spinning vinyl grooves & subtle specular sheen arcs
        {
            juce::Graphics::ScopedSaveState ss(g);
            g.addTransform(juce::AffineTransform::rotation(vinyl_angle_, cx, cy));

            g.setColour(palette::kWhite.withAlpha(0.09f));
            for (float frac : {0.88f, 0.78f, 0.68f}) {
                const float gr = r * frac;
                g.drawEllipse(cx - gr, cy - gr, gr * 2.0f, gr * 2.0f, 0.9f);
            }

            // Rotating specular sheen highlights so the spin is unmistakably visible
            g.setColour(palette::kWhite.withAlpha(is_playing_ ? 0.22f : 0.12f));
            for (float base_ang : {0.35f, juce::MathConstants<float>::pi + 0.35f}) {
                for (float frac : {0.86f, 0.75f}) {
                    juce::Path sheen;
                    sheen.addCentredArc(cx, cy, r * frac, r * frac, 0.0f, base_ang, base_ang + 0.62f, true);
                    g.strokePath(sheen, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
                }
            }
        }

        // Chord-change expanding golden ripple ring
        if (chord_pop_ > 0.02f) {
            const float ripple_r = r * (0.48f + (1.0f - chord_pop_) * 0.52f);
            g.setColour(palette::kGold.withAlpha(chord_pop_ * 0.55f));
            g.drawEllipse(cx - ripple_r, cy - ripple_r, ripple_r * 2.0f, ripple_r * 2.0f, 2.0f);
        }

        // Golden outer edge stroke
        g.setColour(palette::kGold);
        g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 2.2f);

        // Coral inner vinyl label ring (subtle beat pulse)
        const float label_r = r * (0.48f + beat_pulse_ * 0.022f * energy_);
        g.setColour(palette::kCoral);
        g.fillEllipse(cx - label_r, cy - label_r, label_r * 2.0f, label_r * 2.0f);
        g.setColour(palette::kCreamBg);
        g.drawEllipse(cx - label_r, cy - label_r, label_r * 2.0f, label_r * 2.0f, 1.4f);

        // Dark inner center
        const float core_r = r * 0.37f;
        g.setColour(palette::kInk);
        g.fillEllipse(cx - core_r, cy - core_r, core_r * 2.0f, core_r * 2.0f);

        // Tiny rotating tone-dot on inner label so spin reads clearly even in center
        {
            const float dot_a = vinyl_angle_;
            const float dr = r * 0.425f;
            const float dx = cx + std::cos(dot_a) * dr;
            const float dy = cy + std::sin(dot_a) * dr;
            g.setColour(palette::kGold.withAlpha(0.85f));
            g.fillEllipse(dx - 1.8f, dy - 1.8f, 3.6f, 3.6f);
        }

        // Center golden spindle dot
        const float spindle_r = r * (0.085f + beat_pulse_ * 0.015f * energy_);
        g.setColour(palette::kGold);
        g.fillEllipse(cx - spindle_r, cy - spindle_r, spindle_r * 2.0f, spindle_r * 2.0f);

        // Determine active pitch classes (default to C-E-G triad like the cover when idle)
        std::array<bool, 12> active{};
        std::vector<int> ordered_pcs;
        int root_pc = 0;

        if (chord_id_ >= 0 && chord_id_ < core::NUM_CHORD_CLASSES) {
            const auto [root, qid] = core::decode_chord_id(chord_id_);
            root_pc = root;
            const auto& qual = core::CANONICAL_QUALITIES[static_cast<std::size_t>(qid)];
            active[static_cast<std::size_t>(root)] = true;
            ordered_pcs.push_back(root);
            for (int i = 0; i < qual.num_pcs; ++i) {
                const int pc = core::mod12(root + qual.pcs[static_cast<std::size_t>(i)]);
                if (!active[static_cast<std::size_t>(pc)]) {
                    active[static_cast<std::size_t>(pc)] = true;
                    ordered_pcs.push_back(pc);
                }
            }
            std::sort(ordered_pcs.begin(), ordered_pcs.end());
        } else {
            root_pc = 0;
            active[0] = active[4] = active[7] = true;
            ordered_pcs = {0, 4, 7};
        }

        const float node_ring_r = r * 0.72f;
        auto pcPos = [&](int pc) -> juce::Point<float> {
            const float angle = -juce::MathConstants<float>::halfPi +
                                static_cast<float>(pc) * (juce::MathConstants<float>::twoPi / 12.0f);
            return {cx + std::cos(angle) * node_ring_r, cy + std::sin(angle) * node_ring_r};
        };

        // Draw golden polygon connecting active pitch classes (glows briefly on chord change)
        if (ordered_pcs.size() >= 2) {
            juce::Path poly;
            const auto first = pcPos(ordered_pcs.front());
            poly.startNewSubPath(first);
            for (std::size_t i = 1; i < ordered_pcs.size(); ++i) {
                poly.lineTo(pcPos(ordered_pcs[i]));
            }
            if (ordered_pcs.size() >= 3) {
                poly.closeSubPath();
                g.setColour(palette::kGold.withAlpha(0.15f + chord_pop_ * 0.22f + beat_pulse_ * 0.08f * energy_));
                g.fillPath(poly);
            }
            g.setColour(palette::kGold);
            g.strokePath(poly, juce::PathStrokeType(2.2f + chord_pop_ * 1.1f,
                                                    juce::PathStrokeType::curved,
                                                    juce::PathStrokeType::rounded));
        }

        // Draw 12 pitch-class nodes (fixed clock positions for easy reading, pop on chord change)
        const auto& pc_names = use_flats_ ? core::PC_NAMES_FLAT : core::PC_NAMES_SHARP;
        const float pop_scale = 1.0f + chord_pop_ * 0.16f + beat_pulse_ * 0.05f * energy_;
        for (int pc = 0; pc < 12; ++pc) {
            const auto pt = pcPos(pc);
            if (!active[static_cast<std::size_t>(pc)]) {
                const float dot_r = std::max(2.6f, r * 0.055f);
                g.setColour(palette::kCreamBg.withAlpha(0.88f));
                g.fillEllipse(pt.x - dot_r, pt.y - dot_r, dot_r * 2.0f, dot_r * 2.0f);
            } else {
                const bool is_root = (pc == root_pc);
                const float nr = std::max(7.5f, r * (is_root ? 0.165f : 0.145f)) * pop_scale;
                g.setColour(palette::kGold);
                g.fillEllipse(pt.x - nr, pt.y - nr, nr * 2.0f, nr * 2.0f);
                g.setColour(is_root ? palette::kCoral : palette::kInk);
                g.drawEllipse(pt.x - nr, pt.y - nr, nr * 2.0f, nr * 2.0f, is_root ? 2.0f : 1.3f);

                g.setColour(palette::kInk);
                g.setFont(juce::FontOptions(std::clamp(r * 0.16f, 8.2f, 10.5f), juce::Font::bold));
                g.drawFittedText(juce::String(pc_names[static_cast<std::size_t>(pc)]),
                                 juce::Rectangle<float>(pt.x - nr, pt.y - nr, nr * 2.0f, nr * 2.0f).toNearestInt(),
                                 juce::Justification::centred, 1);
            }
        }
    }

    void drawChordReadout(juce::Graphics& g, juce::Rectangle<float> area) const {
        // Cream pill box inside the indigo panel
        g.setColour(palette::kInk);
        g.fillRoundedRectangle(area.translated(1.5f, 1.5f), 8.0f);
        g.setColour(is_locked_ ? palette::kGold : palette::kCreamCard);
        g.fillRoundedRectangle(area, 8.0f);
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(area, 8.0f, 1.7f);

        const bool has_chord = (chord_id_ >= 0 && chord_id_ < core::NUM_CHORD_CLASSES);
        const juce::String sym = has_chord
            ? juce::String(core::chord_to_symbol(chord_id_, bass_pc_, use_flats_))
            : juce::String("C");

        // Top mini label
        const juce::String tag = !has_chord ? "C12 EQUIVARIANT"
                               : is_hovered_ ? "PREVIEW CHORD"
                               : is_locked_  ? "LOCKED CHORD"
                                             : "ACTIVE CHORD";
        g.setColour(is_locked_ ? palette::kInk : palette::kIndigo);
        g.setFont(juce::FontOptions(9.2f, juce::Font::bold));
        g.drawText(tag, area.withTrimmedTop(5.0f).withHeight(13.0f), juce::Justification::centred, false);

        // Big chord symbol
        g.setColour(palette::kInk);
        g.setFont(juce::FontOptions(20.0f, juce::Font::bold));
        g.drawFittedText(sym,
                         area.withTrimmedTop(18.0f).withHeight(26.0f).reduced(6.0f, 0.0f).toNearestInt(),
                         juce::Justification::centred, 1);

        // Voicing summary or subtitle
        const juce::String sub = voicing_summary_.isNotEmpty()
            ? voicing_summary_
            : (has_chord ? juce::String("C12 pitch polygon") : juce::String("C · E · G triad"));
        g.setColour(is_locked_ ? palette::kInk.withAlpha(0.75f) : palette::kInkMuted);
        g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        g.drawFittedText(sub,
                         area.withTop(area.getBottom() - 18.0f).reduced(6.0f, 0.0f).toNearestInt(),
                         juce::Justification::centred, 1);
    }

    int chord_id_ = core::NO_CHORD_ID;
    int bass_pc_ = core::NO_BASS_ID;
    bool use_flats_ = false;
    bool is_locked_ = false;
    bool is_hovered_ = false;
    juce::String voicing_summary_;

    // Animation state
    float anim_time_ = 0.0f;
    float vinyl_angle_ = 0.0f;
    float beat_pulse_ = 0.0f;
    float chord_pop_ = 0.0f;
    float ear_twitch_ = 0.0f;
    float energy_ = 0.0f;
    float blink_timer_ = 2.6f;
    float blink_phase_ = 0.0f;
    float pupil_gx_ = 0.0f;
    float pupil_gy_ = 0.5f;
    double playhead_beat_ = 0.0;
    bool is_playing_ = false;
    bool is_recording_ = false;
};

}  // namespace chord_gpt::ui
