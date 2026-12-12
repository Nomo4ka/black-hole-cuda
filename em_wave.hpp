#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace em {

// Внешняя область Шварцшильда в единицах G = M = c = 1.
// Горизонт r = 2 соответствует x → −∞ в координате Редже — Уилера.
inline double tortoiseAt(double radius) {
    return radius + 2.0 * std::log((radius - 2.0) / 2.0);
}

inline double radiusAt(double x) {
    // В переменной q = log((r−2)/2) уравнение для радиуса имеет вид q + exp(q) = x/2 − 1.
    const double target = 0.5 * x - 1.0;
    double q = target > 1.0 ? std::log(target) : target;
    for (int i = 0; i < 12; ++i) {
        const double ex = std::exp(q);
        const double correction = (q + ex - target) / (1.0 + ex);
        q -= correction;
        if (std::abs(correction) < 1e-14) break;
    }
    return 2.0 * (1.0 + std::exp(q));
}

// Радиальная амплитуда осесимметричной электрической дипольной моды поля Максвелла.
// Ψ_tt = Ψ_xx − V Ψ, V = (1−2/r) l(l+1)/r², l = 1.
class Wave {
public:
    static constexpr double xMin() { return -65.0; }
    static constexpr double xMax() { return 115.0; }
    static constexpr double dx() { return (xMax() - xMin()) / intervals; }
    static constexpr double dt() { return 0.75 * dx(); }

    Wave() : potential_(intervals + 1), previous_(intervals + 1),
             current_(intervals + 1), next_(intervals + 1), velocity_(intervals + 1) {
        for (std::size_t i = 0; i <= intervals; ++i) {
            const double r = radiusAt(xMin() + static_cast<double>(i) * dx());
            potential_[i] = 2.0 * (1.0 - 2.0 / r) / (r * r);
        }
        reset();
    }

    void reset() {
        steps_ = 0;
        constexpr double sigma = 7.0;
        constexpr double k = 0.25;
        const double center = tortoiseAt(28.0);
        for (std::size_t i = 0; i <= intervals; ++i) {
            const double z = xMin() + static_cast<double>(i) * dx() - center;
            const double envelope = std::exp(-0.5 * z * z / (sigma * sigma));
            const double co = std::cos(k * z);
            const double si = std::sin(k * z);
            const double gradient = z / (sigma * sigma);
            current_[i] = envelope * co;
            // Начальное Ψ_t = Ψ_x задаёт пакет, направленный к убывающим x.
            velocity_[i] = envelope * (-gradient * co - k * si);
            const double second = envelope *
                ((gradient * gradient - 1.0 / (sigma * sigma) - k * k) * co + 2.0 * gradient * k * si);
            const double acceleration = second - potential_[i] * current_[i];
            previous_[i] = current_[i] - dt() * velocity_[i] + 0.5 * dt() * dt() * acceleration;
        }
    }

    void step() {
        constexpr double courant = dt() / dx();
        constexpr double courantSquared = courant * courant;
        constexpr double dtSquared = dt() * dt();
        for (std::size_t i = 1; i < intervals; ++i) {
            const double curvature = current_[i - 1] - 2.0 * current_[i] + current_[i + 1];
            next_[i] = 2.0 * current_[i] - previous_[i] + courantSquared * curvature
                     - dtSquared * potential_[i] * current_[i];
        }

        // На обоих удалённых концах сетки волна выходит через условие Зоммерфельда.
        constexpr double boundary = (courant - 1.0) / (courant + 1.0);
        next_[0] = current_[1] + boundary * (next_[1] - current_[0]);
        next_[intervals] = current_[intervals - 1]
                         + boundary * (next_[intervals - 1] - current_[intervals]);
        previous_.swap(current_);
        current_.swap(next_);
        ++steps_;

        // Синхронизируем Ψ_t с Ψ: центрируем разностную скорость на новом временном слое.
        constexpr double invDxSquared = 1.0 / (dx() * dx());
        for (std::size_t i = 1; i < intervals; ++i) {
            const double curvature = (current_[i - 1] - 2.0 * current_[i] + current_[i + 1]) * invDxSquared;
            const double acceleration = curvature - potential_[i] * current_[i];
            velocity_[i] = (current_[i] - previous_[i]) / dt() + 0.5 * dt() * acceleration;
        }
        velocity_.front() = (current_[1] - current_[0]) / dx();
        velocity_.back() = -(current_[intervals] - current_[intervals - 1]) / dx();
    }

    double time() const { return static_cast<double>(steps_) * dt(); }
    const std::vector<double>& values() const { return current_; }
    const std::vector<double>& velocity() const { return velocity_; }

private:
    static constexpr std::size_t intervals = 1800;
    std::vector<double> potential_;
    std::vector<double> previous_;
    std::vector<double> current_;
    std::vector<double> next_;
    std::vector<double> velocity_;
    std::uint64_t steps_{};
};

} // namespace em
