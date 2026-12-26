#pragma once

#include <cmath>
#include <juce_gui_basics/juce_gui_basics.h>

namespace chord_gpt::ui {

namespace palette {

inline const juce::Colour kCreamBg      {0xFFFFF6E2};  // Warm cream canvas
inline const juce::Colour kCreamCard    {0xFFFFFBF2};  // Elevated card surface
inline const juce::Colour kCreamAlt     {0xFFF5E9CE};  // Secondary warm tan strip
inline const juce::Colour kStaffLine    {0xFFE4D6B8};  // Delicate warm staff/grid line
inline const juce::Colour kGridMajor    {0xFFC9BA9B};  // Bar grid line

inline const juce::Colour kInk          {0xFF17192B};  // Deep midnight navy-ink
inline const juce::Colour kInkSoft      {0xFF282B42};  // Slightly lighter ink (vinyl grooves)
inline const juce::Colour kInkMuted     {0xFF5A5F78};  // Secondary text

inline const juce::Colour kIndigo       {0xFF4F46E5};  // Signature EquiHarm blue-violet
inline const juce::Colour kIndigoDark   {0xFF3C34C2};  // Pressed / deep indigo
inline const juce::Colour kIndigoLight  {0xFF7B74F2};  // Hover / highlight indigo
inline const juce::Colour kIndigoSoft   {0xFFECEBFF};  // Soft indigo card tint

inline const juce::Colour kGold         {0xFFFFCE3A};  // Sunny marigold yellow
inline const juce::Colour kGoldDark     {0xFFE5B11D};  // Pressed gold
inline const juce::Colour kGoldSoft     {0xFFFFF2C2};  // Soft yellow tint

inline const juce::Colour kCoral        {0xFFFF614A};  // Coral vermilion accent
inline const juce::Colour kCoralDark    {0xFFE04832};  // Pressed coral
inline const juce::Colour kCoralSoft    {0xFFFFE5DF};  // Soft coral tint

inline const juce::Colour kWhite        {0xFFFFFFFF};

}  // namespace palette

// Draws a 4-point pop-vector sparkle centered at (cx, cy).
inline void drawSparkle(juce::Graphics& g, float cx, float cy, float radius, juce::Colour colour) {
    juce::Path p;
    const float inner = radius * 0.28f;
    p.startNewSubPath(cx, cy - radius);
    p.quadraticTo(cx + inner * 0.35f, cy - inner * 0.35f, cx + radius, cy);
    p.quadraticTo(cx + inner * 0.35f, cy + inner * 0.35f, cx, cy + radius);
    p.quadraticTo(cx - inner * 0.35f, cy + inner * 0.35f, cx - radius, cy);
    p.quadraticTo(cx - inner * 0.35f, cy - inner * 0.35f, cx, cy - radius);
    p.closeSubPath();
    g.setColour(colour);
    g.fillPath(p);
}

// Draws the 5-bar indigo waveform emblem from the bottom-left of the cover.
inline void drawWaveformIcon(juce::Graphics& g, juce::Rectangle<float> bounds, juce::Colour colour) {
    constexpr float kHeights[5] = {0.38f, 0.72f, 1.0f, 0.65f, 0.34f};
    const float bar_w = std::max(2.0f, bounds.getWidth() / 9.5f);
    const float gap = (bounds.getWidth() - bar_w * 5.0f) / 4.0f;
    const float cy = bounds.getCentreY();

    g.setColour(colour);
    for (int i = 0; i < 5; ++i) {
        const float bh = std::max(bar_w, bounds.getHeight() * kHeights[i]);
        const float x = bounds.getX() + static_cast<float>(i) * (bar_w + gap);
        g.fillRoundedRectangle(x, cy - bh * 0.5f, bar_w, bh, bar_w * 0.5f);
    }
}

// Draws a flat pop-vector card with thick ink outline and crisp hard offset shadow.
inline void drawPopCard(juce::Graphics& g,
                        juce::Rectangle<float> bounds,
                        float radius,
                        juce::Colour fill,
                        juce::Colour border = palette::kInk,
                        float borderWidth = 1.8f,
                        float shadowOffset = 2.5f) {
    if (shadowOffset > 0.0f) {
        g.setColour(palette::kInk);
        g.fillRoundedRectangle(bounds.translated(shadowOffset, shadowOffset), radius);
    }
    g.setColour(fill);
    g.fillRoundedRectangle(bounds, radius);
    g.setColour(border);
    g.drawRoundedRectangle(bounds, radius, borderWidth);
}

class EquiHarmLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    EquiHarmLookAndFeel() {
        setColour(juce::ResizableWindow::backgroundColourId, palette::kCreamBg);
        setColour(juce::Label::textColourId, palette::kInk);
        setColour(juce::TooltipWindow::backgroundColourId, palette::kInk);
        setColour(juce::TooltipWindow::textColourId, palette::kCreamBg);
        setColour(juce::TooltipWindow::outlineColourId, palette::kGold);

        setColour(juce::PopupMenu::backgroundColourId, palette::kCreamCard);
        setColour(juce::PopupMenu::textColourId, palette::kInk);
        setColour(juce::PopupMenu::highlightedBackgroundColourId, palette::kGold);
        setColour(juce::PopupMenu::highlightedTextColourId, palette::kInk);
        setColour(juce::PopupMenu::headerTextColourId, palette::kIndigo);

        setColour(juce::ComboBox::backgroundColourId, palette::kCreamCard);
        setColour(juce::ComboBox::textColourId, palette::kInk);
        setColour(juce::ComboBox::outlineColourId, palette::kInk);
        setColour(juce::ComboBox::arrowColourId, palette::kIndigo);

        setColour(juce::Slider::backgroundColourId, palette::kCreamAlt);
        setColour(juce::Slider::trackColourId, palette::kIndigo);
        setColour(juce::Slider::thumbColourId, palette::kGold);
        setColour(juce::Slider::textBoxTextColourId, palette::kInk);
        setColour(juce::Slider::textBoxBackgroundColourId, palette::kCreamBg);
        setColour(juce::Slider::textBoxOutlineColourId, palette::kInk.withAlpha(0.25f));
    }

    void drawButtonBackground(juce::Graphics& g,
                              juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override {
        auto bounds = button.getLocalBounds().toFloat().reduced(1.5f, 1.5f);
        const float radius = 8.0f;
        const float shadow = shouldDrawButtonAsDown ? 0.5f : 2.0f;
        auto box = bounds.withTrimmedRight(2.0f).withTrimmedBottom(2.0f);
        if (shouldDrawButtonAsDown) {
            box = box.translated(1.5f, 1.5f);
        }

        juce::Colour fill = backgroundColour;
        if (!button.isEnabled()) {
            fill = palette::kCreamAlt;
        } else if (shouldDrawButtonAsDown) {
            fill = fill.darker(0.08f);
        } else if (shouldDrawButtonAsHighlighted) {
            fill = fill.brighter(0.08f);
        }

        if (shadow > 0.5f) {
            g.setColour(palette::kInk);
            g.fillRoundedRectangle(box.translated(shadow, shadow), radius);
        }
        g.setColour(fill);
        g.fillRoundedRectangle(box, radius);
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(box, radius, 1.8f);
    }

    void drawButtonText(juce::Graphics& g,
                        juce::TextButton& button,
                        bool /*shouldDrawButtonAsHighlighted*/,
                        bool shouldDrawButtonAsDown) override {
        auto bounds = button.getLocalBounds().toFloat().reduced(1.5f, 1.5f)
                          .withTrimmedRight(2.0f).withTrimmedBottom(2.0f);
        if (shouldDrawButtonAsDown) {
            bounds = bounds.translated(1.5f, 1.5f);
        }

        const auto font = juce::Font(juce::FontOptions(12.2f, juce::Font::bold));
        g.setFont(font);
        const auto text_col = button.findColour(button.getToggleState()
                                                    ? juce::TextButton::textColourOnId
                                                    : juce::TextButton::textColourOffId);
        g.setColour(button.isEnabled() ? text_col : palette::kInkMuted);
        g.drawFittedText(button.getButtonText(),
                         bounds.reduced(5.0f, 1.0f).toNearestInt(),
                         juce::Justification::centred, 1);
    }

    void drawToggleButton(juce::Graphics& g,
                          juce::ToggleButton& button,
                          bool shouldDrawButtonAsHighlighted,
                          bool shouldDrawButtonAsDown) override {
        auto bounds = button.getLocalBounds().toFloat().reduced(1.5f, 3.0f);
        auto box = bounds.withTrimmedRight(1.5f).withTrimmedBottom(1.5f);
        if (shouldDrawButtonAsDown) {
            box = box.translated(1.0f, 1.0f);
        }

        const bool on = button.getToggleState();
        const float radius = box.getHeight() * 0.5f;

        juce::Colour fill = on ? palette::kGold : palette::kCreamBg;
        if (shouldDrawButtonAsHighlighted) {
            fill = on ? fill.brighter(0.07f) : palette::kCreamAlt;
        }

        if (!shouldDrawButtonAsDown) {
            g.setColour(palette::kInk);
            g.fillRoundedRectangle(box.translated(1.5f, 1.5f), radius);
        }
        g.setColour(fill);
        g.fillRoundedRectangle(box, radius);
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(box, radius, 1.6f);

        // Status dot on the left of the pill
        const float dot_d = 7.5f;
        const float dot_x = box.getX() + 7.5f;
        const float dot_y = box.getCentreY() - dot_d * 0.5f;
        g.setColour(on ? palette::kIndigo : palette::kCreamAlt);
        g.fillEllipse(dot_x, dot_y, dot_d, dot_d);
        g.setColour(palette::kInk);
        g.drawEllipse(dot_x, dot_y, dot_d, dot_d, 1.3f);

        g.setColour(palette::kInk);
        g.setFont(juce::FontOptions(11.2f, juce::Font::bold));
        g.drawFittedText(button.getButtonText(),
                         box.withTrimmedLeft(18.0f).withTrimmedRight(5.0f).toNearestInt(),
                         juce::Justification::centredLeft, 1);
    }

    void drawComboBox(juce::Graphics& g,
                      int width,
                      int height,
                      bool isButtonDown,
                      int /*buttonX*/,
                      int /*buttonY*/,
                      int /*buttonW*/,
                      int /*buttonH*/,
                      juce::ComboBox& box) override {
        auto bounds = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height))
                          .reduced(1.5f, 1.5f);
        auto pill = bounds.withTrimmedRight(2.0f).withTrimmedBottom(2.0f);
        if (isButtonDown) {
            pill = pill.translated(1.0f, 1.0f);
        }

        const float radius = 8.0f;
        if (!isButtonDown) {
            g.setColour(palette::kInk);
            g.fillRoundedRectangle(pill.translated(2.0f, 2.0f), radius);
        }
        g.setColour(box.findColour(juce::ComboBox::backgroundColourId));
        g.fillRoundedRectangle(pill, radius);
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(pill, radius, 1.8f);

        // Chevron arrow
        const float cx = pill.getRight() - 13.0f;
        const float cy = pill.getCentreY();
        juce::Path arrow;
        arrow.startNewSubPath(cx - 4.0f, cy - 2.0f);
        arrow.lineTo(cx, cy + 2.5f);
        arrow.lineTo(cx + 4.0f, cy - 2.0f);
        g.setColour(palette::kIndigo);
        g.strokePath(arrow, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    juce::Font getComboBoxFont(juce::ComboBox&) override {
        return juce::Font(juce::FontOptions(12.2f, juce::Font::bold));
    }

    void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override {
        label.setBounds(8, 2, box.getWidth() - 28, box.getHeight() - 5);
        label.setFont(getComboBoxFont(box));
        label.setColour(juce::Label::textColourId, palette::kInk);
    }

    void drawPopupMenuBackground(juce::Graphics& g, int width, int height) override {
        const auto r = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
        g.setColour(palette::kCreamCard);
        g.fillRoundedRectangle(r, 8.0f);
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(r.reduced(0.9f), 8.0f, 1.8f);
    }

    void drawLinearSlider(juce::Graphics& g,
                          int x,
                          int y,
                          int width,
                          int height,
                          float sliderPos,
                          float /*minSliderPos*/,
                          float /*maxSliderPos*/,
                          const juce::Slider::SliderStyle style,
                          juce::Slider& slider) override {
        if (style != juce::Slider::LinearHorizontal) {
            LookAndFeel_V4::drawLinearSlider(g, x, y, width, height, sliderPos, 0.0f, 0.0f, style, slider);
            return;
        }

        const float track_h = 8.0f;
        const float track_y = static_cast<float>(y) + (static_cast<float>(height) - track_h) * 0.5f;
        const juce::Rectangle<float> track(static_cast<float>(x) + 4.0f,
                                           track_y,
                                           std::max(10.0f, static_cast<float>(width) - 8.0f),
                                           track_h);

        // Background track
        g.setColour(palette::kCreamAlt);
        g.fillRoundedRectangle(track, track_h * 0.5f);

        // Active fill
        const float clamped_pos = std::clamp(sliderPos, track.getX(), track.getRight());
        const float fill_w = std::max(0.0f, clamped_pos - track.getX());
        if (fill_w > 1.0f) {
            g.setColour(slider.findColour(juce::Slider::trackColourId));
            g.fillRoundedRectangle(track.withWidth(fill_w), track_h * 0.5f);
        }

        // Ink track outline
        g.setColour(palette::kInk);
        g.drawRoundedRectangle(track, track_h * 0.5f, 1.5f);

        // Pop-vector circular thumb
        const float thumb_d = 14.0f;
        const juce::Rectangle<float> thumb(clamped_pos - thumb_d * 0.5f,
                                           track.getCentreY() - thumb_d * 0.5f,
                                           thumb_d,
                                           thumb_d);
        g.setColour(palette::kInk);
        g.fillEllipse(thumb.translated(1.0f, 1.2f));
        g.setColour(slider.findColour(juce::Slider::thumbColourId));
        g.fillEllipse(thumb);
        g.setColour(palette::kInk);
        g.drawEllipse(thumb, 1.8f);
    }

    juce::Label* createSliderTextBox(juce::Slider& slider) override {
        auto* l = LookAndFeel_V4::createSliderTextBox(slider);
        l->setFont(juce::FontOptions(10.8f, juce::Font::bold));
        l->setColour(juce::Label::textColourId, palette::kInk);
        l->setColour(juce::Label::backgroundColourId, palette::kCreamBg);
        l->setColour(juce::Label::outlineColourId, palette::kInk.withAlpha(0.22f));
        return l;
    }
};

}  // namespace chord_gpt::ui
