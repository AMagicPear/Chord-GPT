#pragma once

#include <algorithm>
#include <vector>

namespace chord_gpt::core {

struct MeterEvent {
    double beat = 0.0;
    int beats_per_bar = 4;
    int beat_unit = 4;
};

enum class ClockSource {
    Quarter,
    Notated,
};

// Piecewise linear, invertible clock matching harmonizer/timebase.py::MeterClock.
class MeterClock {
public:
    explicit MeterClock(std::vector<MeterEvent> meters = {}, ClockSource source = ClockSource::Quarter) {
        std::stable_sort(meters.begin(), meters.end(),
                         [](const MeterEvent& a, const MeterEvent& b) { return a.beat < b.beat; });
        if (meters.empty() || meters.front().beat > 0.0) {
            meters.insert(meters.begin(), MeterEvent{0.0, 4, 4});
        }
        quarters_.reserve(meters.size());
        notated_.reserve(meters.size());
        meters_.reserve(meters.size());

        for (const auto& ev : meters) {
            const double t = ev.beat;
            double q = t;
            double n = t;
            if (!meters_.empty()) {
                if (source == ClockSource::Quarter) {
                    q = t;
                    n = quarter_to_notated(q);
                } else {
                    n = t;
                    q = notated_to_quarter(n);
                }
            }
            quarters_.push_back(q);
            notated_.push_back(n);
            meters_.push_back(ev);
        }
    }

    double quarter_to_notated(double q) const {
        const auto it = std::upper_bound(quarters_.begin(), quarters_.end(), q);
        const std::size_t idx = (it == quarters_.begin()) ? 0 : static_cast<std::size_t>(it - quarters_.begin() - 1);
        const double den = static_cast<double>(meters_[idx].beat_unit);
        return notated_[idx] + (q - quarters_[idx]) * den / 4.0;
    }

    double notated_to_quarter(double n) const {
        const auto it = std::upper_bound(notated_.begin(), notated_.end(), n);
        const std::size_t idx = (it == notated_.begin()) ? 0 : static_cast<std::size_t>(it - notated_.begin() - 1);
        const double den = static_cast<double>(meters_[idx].beat_unit);
        return quarters_[idx] + (n - notated_[idx]) * 4.0 / den;
    }

    std::vector<MeterEvent> notated_meters() const {
        std::vector<MeterEvent> out = meters_;
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i].beat = notated_[i];
        }
        return out;
    }

    const std::vector<MeterEvent>& meters() const { return meters_; }

private:
    std::vector<double> quarters_;
    std::vector<double> notated_;
    std::vector<MeterEvent> meters_;
};

}  // namespace chord_gpt::core
