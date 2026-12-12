#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define LENS_HD __host__ __device__
#else
#define LENS_HD
#endif

namespace lens {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double criticalImpact = 5.196152422706631881;
inline constexpr double diskInner = 6.0;
inline constexpr double diskOuter = 18.0;

struct Pixel {
    std::uint8_t red;
    std::uint8_t green;
    std::uint8_t blue;
};
static_assert(sizeof(Pixel) == 3);

template<class T>
struct Vec3 {
    T x;
    T y;
    T z;
};

template<class T>
struct View {
    Vec3<T> radial;
    Vec3<T> right;
    Vec3<T> up;
    T radius;
    T lapse;
    T halfHeight;
    T aspect;
    T diskTime{};
};
static_assert(std::is_trivially_copyable_v<View<double>>);

template<class T, class U>
LENS_HD constexpr View<T> castView(const View<U>& source) {
    const auto vector = [](const Vec3<U>& v) {
        return Vec3<T>{static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z)};
    };
    return {vector(source.radial), vector(source.right), vector(source.up),
            static_cast<T>(source.radius), static_cast<T>(source.lapse),
            static_cast<T>(source.halfHeight), static_cast<T>(source.aspect),
            static_cast<T>(source.diskTime)};
}

LENS_HD constexpr Pixel shadowPixel() {
    return {2, 4, 8};
}

// Варианты для float удерживают обычные лучи в одинарной точности на GPU.
LENS_HD inline float root(float x) { return ::sqrtf(x); }
LENS_HD inline double root(double x) { return ::sqrt(x); }
LENS_HD inline float sine(float x) { return ::sinf(x); }
LENS_HD inline double sine(double x) { return ::sin(x); }
LENS_HD inline float cosine(float x) { return ::cosf(x); }
LENS_HD inline double cosine(double x) { return ::cos(x); }
LENS_HD inline float exponential(float x) { return ::expf(x); }
LENS_HD inline double exponential(double x) { return ::exp(x); }
LENS_HD inline float arcSine(float x) { return ::asinf(x); }
LENS_HD inline double arcSine(double x) { return ::asin(x); }
LENS_HD inline float angleOf(float y, float x) { return ::atan2f(y, x); }
LENS_HD inline double angleOf(double y, double x) { return ::atan2(y, x); }

template<class T>
LENS_HD constexpr T absolute(T value) {
    return value < T(0) ? -value : value;
}

template<class T>
LENS_HD constexpr T clamp(T value, T minimum, T maximum) {
    if (value < minimum) return minimum;
    if (value > maximum) return maximum;
    return value;
}

template<class T>
struct Orbit {
    T u;
    T slope;
};

template<class T>
LENS_HD Orbit<T> advanceOrbit(const Orbit<T>& state, T h) {
    // Угловая форма нулевой геодезической. u = 1/r, u'' = 3u² - u.
    // Метод Рунге — Кутты проходит через радиальный разворот непрерывно.
    const auto acceleration = [](T u) { return u * (T(3) * u - T(1)); };
    const T half = h * T(0.5);
    const T k1 = acceleration(state.u);
    const T k2 = acceleration(state.u + half * state.slope);
    const T k3 = acceleration(state.u + half * (state.slope + half * k1));
    const T k4 = acceleration(state.u + h * (state.slope + half * k2));
    const T sixth = h / T(6);
    return {state.u + h * (state.slope + sixth * (k1 + k2 + k3)),
            state.slope + sixth * (k1 + T(2) * k2 + T(2) * k3 + k4)};
}

template<class T>
LENS_HD Vec3<T> directionAt(const Vec3<T>& radial, const Vec3<T>& tangent, T angle) {
    const T c = cosine(angle);
    const T s = sine(angle);
    return {c * radial.x + s * tangent.x, c * radial.y + s * tangent.y,
            c * radial.z + s * tangent.z};
}

LENS_HD inline std::uint32_t mixBits(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

template<class T>
LENS_HD Pixel skyColor(const Vec3<T>& direction) {
    // Процедурный фон закреплён на небесной сфере.
    constexpr int columns = 1400;
    constexpr int rows = 700;
    const T x = T(columns) * (T(0.5) + angleOf(direction.z, direction.x) / T(2 * pi));
    const T y = T(rows) * (T(0.5) + arcSine(clamp(direction.y, T(-1), T(1))) / T(pi));
    const int column = static_cast<int>(x);
    const int row = clamp(static_cast<int>(y), 0, rows - 1);
    const std::uint32_t noise = mixBits(static_cast<std::uint32_t>(row * columns + column % columns));
    const T latitude = direction.y - T(0.25) * direction.x;
    const T base = T(5) + T(5) * exponential(T(-11) * latitude * latitude);
    T light = T(0);
    if ((noise & 31u) < 3u) {
        const T offsetX = T(0.32) + T(0.36 / 255.0) * T((noise >> 5) & 255u);
        const T offsetY = T(0.32) + T(0.36 / 255.0) * T((noise >> 13) & 255u);
        const T dx = x - T(column) - offsetX;
        const T dy = y - T(row) - offsetY;
        const T strength = T(46) + T((noise >> 21) & 127u);
        light = strength * exponential(T(-23) * (dx * dx + dy * dy));
    }
    return {static_cast<std::uint8_t>(base + T(0.80) * light),
            static_cast<std::uint8_t>(base + T(3) + T(0.91) * light),
            static_cast<std::uint8_t>(base + T(10) + light)};
}

template<class T>
LENS_HD Pixel diskColor(T radius, const Vec3<T>& position, T lambda, T observerLapse, T diskTime) {
    const T omega = T(1) / (radius * root(radius));
    // Узор переносится веществом диска. Внутренние кольца вращаются быстрее внешних.
    const T azimuth = angleOf(position.z, position.x) + omega * diskTime;
    const T warmth = (T(diskOuter) - radius) / T(diskOuter - diskInner);
    const T innerEdge = clamp((radius - T(diskInner)) * T(2), T(0), T(1));
    const T outerEdge = clamp((T(diskOuter) - radius) * T(0.9), T(0), T(1));
    const T bands = T(0.68) + T(0.20) * sine(T(5.5) * radius + T(1.6) * sine(T(7) * azimuth))
                            + T(0.12) * sine(T(16) * radius - T(5) * azimuth);
    // g учитывает частотный сдвиг вещества на круговой орбите вокруг оси Y.
    const T g = root(T(1) - T(3) / radius) / (observerLapse * (T(1) - omega * lambda));
    const T g2 = g * g;
    const T intensity = (T(0.30) + T(1.65) * warmth) * bands * innerEdge * outerEdge * g2 * g2;
    const auto channel = [intensity](T tone) {
        return static_cast<std::uint8_t>(T(255) * root(T(1) - exponential(-tone * intensity)));
    };
    return {channel(T(3.1)), channel(T(0.65) + T(1.25) * warmth), channel(T(0.14) + T(0.55) * warmth)};
}

template<class T>
LENS_HD Pixel tracePixel(const View<T>& view, T screenX, T screenY, bool drawDisk = true) {
    const T x = screenX * view.halfHeight * view.aspect;
    const T y = screenY * view.halfHeight;
    const T lateral = root(x * x + y * y);
    if (lateral < T(1e-12)) return shadowPixel();
    const Vec3<T> tangent{(x * view.right.x + y * view.up.x) / lateral, y * view.up.y / lateral,
                          (x * view.right.z + y * view.up.z) / lateral};
    const T cosAngle = T(1) / root(T(1) + lateral * lateral);
    const T b = view.radius * lateral * cosAngle / view.lapse;
    Orbit<T> state{T(1) / view.radius, cosAngle / b};

    // Пересечения с плоскостью диска находятся по углу, шаг до них укорачивается.
    T crossing = angleOf(-view.radial.y, tangent.y);
    if (crossing <= T(1e-9)) crossing += T(pi);
    if (crossing <= T(1e-9)) crossing += T(pi);
    const bool crossesDisk = drawDisk && (absolute(view.radial.y) + absolute(tangent.y) > T(1e-10));
    const T lambda = -b * (view.radial.z * tangent.x - view.radial.x * tangent.z);
    const T stepSize = b < T(0.04 / 0.09) ? T(0.09) * b : T(0.04);
    T angle = T(0);
    for (int i = 0; i < 1400; ++i) {
        const bool atDisk = crossesDisk && crossing - angle <= stepSize;
        const T h = atDisk ? crossing - angle : stepSize;
        const Orbit<T> next = advanceOrbit(state, h);
        if (next.u >= T(0.5)) return shadowPixel();
        if (next.u <= T(0)) {
            const T lastAngle = angle + h * state.u / (state.u - next.u);
            return skyColor(directionAt(view.radial, tangent, lastAngle));
        }
        angle = atDisk ? crossing : angle + h;
        if (atDisk) {
            const T radius = T(1) / next.u;
            if (radius >= T(diskInner) && radius <= T(diskOuter)) {
                return diskColor(radius, directionAt(view.radial, tangent, angle),
                                 lambda, view.lapse, view.diskTime);
            }
            crossing += T(pi);
        }
        state = next;
    }
    return shadowPixel();
}

} // namespace lens

#undef LENS_HD
