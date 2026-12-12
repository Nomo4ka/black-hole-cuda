#pragma once
#include <cstdint>
#include "em_volume.hpp"
namespace em {
struct Sample {
    int index{-1};
    float fraction{}, electric{}, magnetic{};
};
// Неподвижная шкала позволяет сравнивать амплитуду в разные моменты времени.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned shade(Sample p, const double* field, bool magnetic) {
    if (p.index < 0) return 0x020307;
    double v = (field[p.index] + p.fraction * (field[p.index+1] - field[p.index]))
             * (magnetic ? p.magnetic : p.electric);
    double a = v < 0 ? -v : v;
    unsigned s = static_cast<unsigned>(245 * a / (a + 0.001));
    unsigned red = 8 + (v > 0 ? s : s/6);
    unsigned green = 12 + s/2;
    unsigned blue = 18 + (v < 0 ? s*9/10 : s/10);
    return (red << 16) | (green << 8) | blue;
}
#ifdef BLACK_HOLE_CUDA
struct FieldGpu {
    Sample* map{};
    float* shells{};
    float* travel{};
    bool drawVolume(const float*, unsigned*, int, Orbit, bool);
    double* values{};
    unsigned* pixels{};
    bool initialize(const Sample*, int, int);
    bool draw(const double*, int, unsigned*, int, bool);
    ~FieldGpu();
};
#endif
}
