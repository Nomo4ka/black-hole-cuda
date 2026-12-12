#pragma once

#include "lens_math.hpp"

// Контекст и рабочие буферы принадлежат потоку, который создаёт объект.
class CudaLens {
public:
    CudaLens() noexcept;
    ~CudaLens() noexcept;

    CudaLens(const CudaLens&) = delete;
    CudaLens& operator=(const CudaLens&) = delete;

    bool available() const noexcept;

    // out указывает на первый пиксель полосы, но координаты лучей относятся ко всему кадру.
    bool render(const lens::View<double>& view, lens::Pixel* out, int width, int fullHeight,
                int rowStart, int rowCount) noexcept;

private:
    struct Buffers;
    Buffers* buffers{};
};
