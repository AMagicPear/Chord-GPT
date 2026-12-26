#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace chord_gpt::audio {

// Lightweight 16-voice Electric Piano / Sine preview synthesizer.
// Zero dynamic allocations, safe to call directly on the real-time audio thread.
class PreviewSynth {
public:
    static constexpr int kNumVoices = 16;

    void prepare(double sample_rate) noexcept {
        sample_rate_ = std::max(8000.0, sample_rate);
        all_notes_off();
    }

    void all_notes_off() noexcept {
        for (auto& v : voices_) {
            if (v.state != VoiceState::Idle) {
                v.state = VoiceState::Release;
            }
        }
    }

    void reset() noexcept {
        for (auto& v : voices_) {
            v = Voice{};
        }
    }

    void note_on(int midi_note, int velocity, bool is_melody) noexcept {
        if (midi_note < 0 || midi_note > 127 || velocity <= 0) return;

        // Reuse voice playing same pitch+role, else find idle, else steal oldest/quietest.
        Voice* target = nullptr;
        for (auto& v : voices_) {
            if (v.state != VoiceState::Idle && v.midi == midi_note && v.is_melody == is_melody) {
                target = &v;
                break;
            }
        }
        if (!target) {
            for (auto& v : voices_) {
                if (v.state == VoiceState::Idle) {
                    target = &v;
                    break;
                }
            }
        }
        if (!target) {
            target = &voices_[0];
            for (auto& v : voices_) {
                if (v.env < target->env) target = &v;
            }
        }

        const double freq = 440.0 * std::pow(2.0, (static_cast<double>(midi_note) - 69.0) / 12.0);
        target->midi = midi_note;
        target->is_melody = is_melody;
        target->velocity = static_cast<float>(velocity) / 127.0f;
        target->phase = 0.0;
        target->phase_inc = (2.0 * 3.14159265358979323846 * freq) / sample_rate_;
        target->env = 0.0f;
        target->tine_env = 1.0f;
        target->state = VoiceState::Attack;
    }

    void note_off(int midi_note, bool is_melody) noexcept {
        for (auto& v : voices_) {
            if (v.state != VoiceState::Idle && v.midi == midi_note && v.is_melody == is_melody) {
                v.state = VoiceState::Release;
            }
        }
    }

    void render(float* left, float* right, int num_samples, float master_gain) noexcept {
        const float attack_step = static_cast<float>(1.0 / (0.008 * sample_rate_));
        const float decay_mul = static_cast<float>(std::exp(-1.0 / (0.85 * sample_rate_)));
        const float release_mul = static_cast<float>(std::exp(-1.0 / (0.14 * sample_rate_)));
        const float tine_mul = static_cast<float>(std::exp(-1.0 / (0.09 * sample_rate_)));
        constexpr float kSustainLevel = 0.42f;
        constexpr double kTwoPi = 6.28318530717958647692;

        for (int i = 0; i < num_samples; ++i) {
            float sample = 0.0f;
            for (auto& v : voices_) {
                if (v.state == VoiceState::Idle) continue;

                switch (v.state) {
                    case VoiceState::Attack:
                        v.env += attack_step;
                        if (v.env >= 1.0f) {
                            v.env = 1.0f;
                            v.state = VoiceState::Decay;
                        }
                        break;
                    case VoiceState::Decay:
                        v.env = kSustainLevel + (v.env - kSustainLevel) * decay_mul;
                        break;
                    case VoiceState::Release:
                        v.env *= release_mul;
                        if (v.env < 1e-4f) {
                            v.env = 0.0f;
                            v.state = VoiceState::Idle;
                            continue;
                        }
                        break;
                    case VoiceState::Idle:
                        continue;
                }

                // Warm Rhodes-style EP tone: fundamental + subtle 2nd & 3rd bell harmonic
                const float s1 = static_cast<float>(std::sin(v.phase));
                const float s2 = static_cast<float>(std::sin(2.0 * v.phase));
                const float s3 = static_cast<float>(std::sin(3.0 * v.phase));
                const float tone = v.is_melody
                                       ? (s1 + 0.30f * s2 * v.tine_env + 0.16f * s3 * v.tine_env)
                                       : (s1 + 0.22f * s2 + 0.08f * s3 * v.tine_env);

                v.phase += v.phase_inc;
                if (v.phase >= kTwoPi) v.phase -= kTwoPi;
                v.tine_env *= tine_mul;

                const float role_gain = v.is_melody ? 0.24f : 0.14f;
                sample += tone * v.env * v.velocity * role_gain;
            }

            // Soft limiter to prevent clipping when dense chords + melody play together
            const float out = std::tanh(sample * master_gain);
            if (left) left[i] += out;
            if (right) right[i] += out;
        }
    }

private:
    enum class VoiceState : uint8_t { Idle, Attack, Decay, Release };

    struct Voice {
        VoiceState state = VoiceState::Idle;
        int midi = 60;
        bool is_melody = false;
        float velocity = 0.0f;
        double phase = 0.0;
        double phase_inc = 0.0;
        float env = 0.0f;
        float tine_env = 0.0f;
    };

    double sample_rate_ = 44100.0;
    std::array<Voice, kNumVoices> voices_{};
};

}  // namespace chord_gpt::audio
