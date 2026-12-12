#include "lens_cuda.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <new>

namespace {

constexpr int blockWidth = 32;
constexpr int blockHeight = 8;

__global__ void traceRows(lens::View<float> view, lens::View<double> preciseView,
                          lens::Pixel* frame, int width, int fullHeight, int rowStart,
                          int rowCount) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int localY = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || localY >= rowCount) return;

    const int y = rowStart + localY;
    const float screenX = (2.0f * x + 1.0f) / width - 1.0f;
    const float screenY = (2.0f * y + 1.0f) / fullHeight - 1.0f;
    const float horizontal = screenX * view.halfHeight * view.aspect;
    const float vertical = screenY * view.halfHeight;
    const float offsetSquared = horizontal * horizontal + vertical * vertical;
    const float radiusOverLapse = view.radius / view.lapse;
    const float impactSquared = radiusOverLapse * radiusOverLapse * offsetSquared /
                                (1.0f + offsetSquared);

    // Около границы тени малое изменение b меняет исход луча. В этой узкой области
    // используем двойную точность для начальных условий и всех шагов Рунге — Кутты.
    constexpr float lower = static_cast<float>(lens::criticalImpact - 0.035);
    constexpr float upper = static_cast<float>(lens::criticalImpact + 0.035);
    lens::Pixel pixel;
    if (impactSquared >= lower * lower && impactSquared <= upper * upper) {
        const double preciseX = (2.0 * x + 1.0) / width - 1.0;
        const double preciseY = (2.0 * y + 1.0) / fullHeight - 1.0;
        // У границы тени усредняем четыре направления внутри пикселя.
        int red=0, green=0, blue=0;
        for (int sample=0; sample<4; ++sample) {
            double dx=(sample & 1 ? 0.5 : -0.5)/width;
            double dy=(sample & 2 ? 0.5 : -0.5)/fullHeight;
            auto color=lens::tracePixel(preciseView, preciseX+dx, preciseY+dy);
            red+=color.red;
            green+=color.green;
            blue+=color.blue;
        }
        pixel={static_cast<unsigned char>((red+2)/4), static_cast<unsigned char>((green+2)/4),
               static_cast<unsigned char>((blue+2)/4)};
    } else {
        pixel = lens::tracePixel(view, screenX, screenY);
    }

    frame[static_cast<std::size_t>(localY) * width + x] = pixel;
}

} // namespace

struct CudaLens::Buffers {
    ~Buffers() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        releaseStorage();
        if (complete) cudaEventDestroy(complete);
        if (stream) cudaStreamDestroy(stream);
    }

    void releaseStorage() noexcept {
        if (staging) cudaFreeHost(staging);
        if (devicePixels) cudaFree(devicePixels);
        staging = nullptr;
        devicePixels = nullptr;
        capacity = 0;
    }

    bool reserve(std::size_t bytes) noexcept {
        if (bytes <= capacity) return true;

        // Предыдущая полоса уже скопирована. Переиспользуем память, пока размер полосы
        // помещается в буфер, а при росте освобождаем старый буфер перед выделением нового.
        releaseStorage();
        if (cudaMalloc(reinterpret_cast<void**>(&devicePixels), bytes) != cudaSuccess) {
            return false;
        }
        capacity = bytes;
        void* pinned = nullptr;
        if (cudaMallocHost(&pinned, bytes) == cudaSuccess) {
            staging = pinned;
        } else {
            // Синхронное копирование в обычную память остаётся доступным при нехватке
            // закреплённой памяти. Само ядро продолжает работать на GPU.
            cudaGetLastError();
        }
        return true;
    }

    cudaStream_t stream{};
    cudaEvent_t complete{};
    lens::Pixel* devicePixels{};
    void* staging{};
    std::size_t capacity{};
};

CudaLens::CudaLens() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return;

    for (int device = 0; device < count; ++device) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
            properties.major * 10 + properties.minor < 75 ||
            cudaSetDevice(device) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, traceRows) != cudaSuccess ||
            attributes.maxThreadsPerBlock < blockWidth * blockHeight) {
            cudaGetLastError();
            continue;
        }

        auto* candidate = new (std::nothrow) Buffers;
        if (!candidate) return;
        if (cudaStreamCreateWithFlags(&candidate->stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&candidate->complete,
                                     cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess) {
            buffers = candidate;
            return;
        }
        delete candidate;
        cudaGetLastError();
    }
}

CudaLens::~CudaLens() noexcept {
    delete buffers;
}

bool CudaLens::available() const noexcept {
    return buffers != nullptr;
}

bool CudaLens::render(const lens::View<double>& view, lens::Pixel* out, int width, int fullHeight,
                      int rowStart, int rowCount) noexcept {
    if (!buffers || !out || width <= 0 || fullHeight <= 0 || rowStart < 0 ||
        rowCount <= 0 || rowCount > fullHeight || rowStart > fullHeight - rowCount) {
        return false;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * sizeof(lens::Pixel);
    if (std::numeric_limits<std::size_t>::max() / rowBytes < static_cast<std::size_t>(rowCount)) {
        return false;
    }
    const std::size_t bytes = rowBytes * static_cast<std::size_t>(rowCount);
    const auto disable = [this] {
        delete buffers;
        buffers = nullptr;
        return false;
    };
    if (!buffers->reserve(bytes)) return disable();

    const dim3 block(blockWidth, blockHeight);
    const dim3 grid(1u + (static_cast<unsigned>(width) - 1u) / block.x,
                    1u + (static_cast<unsigned>(rowCount) - 1u) / block.y);
    const lens::View<float> floatView = lens::castView<float>(view);
    traceRows<<<grid, block, 0, buffers->stream>>>(
        floatView, view, buffers->devicePixels, width, fullHeight, rowStart, rowCount);
    if (cudaGetLastError() != cudaSuccess) return disable();

    if (buffers->staging) {
        if (cudaMemcpyAsync(buffers->staging, buffers->devicePixels, bytes, cudaMemcpyDeviceToHost,
                            buffers->stream) != cudaSuccess ||
            cudaEventRecord(buffers->complete, buffers->stream) != cudaSuccess ||
            cudaEventSynchronize(buffers->complete) != cudaSuccess) {
            return disable();
        }
        std::memcpy(out, buffers->staging, bytes);
    } else {
        if (cudaEventRecord(buffers->complete, buffers->stream) != cudaSuccess ||
            cudaEventSynchronize(buffers->complete) != cudaSuccess ||
            cudaMemcpy(out, buffers->devicePixels, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return disable();
        }
    }
    return true;
}

#include "em_pixel.hpp"
namespace em {
__global__ void fieldPixels(const Sample* map, const double* field, unsigned* out, int count, bool magnetic) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = shade(map[i], field, magnetic);
}
bool FieldGpu::initialize(const Sample* source, int count, int nodes) {
    return cudaMalloc(&shells,shellCount*sizeof(float)) == cudaSuccess &&
           cudaMalloc(&map, count*sizeof(Sample)) == cudaSuccess &&
           cudaMalloc(&values, nodes*sizeof(double)) == cudaSuccess &&
           cudaMalloc(&pixels, count*sizeof(unsigned)) == cudaSuccess &&
           cudaMemcpy(map, source, count*sizeof(Sample), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool FieldGpu::draw(const double* field, int nodes, unsigned* out, int count, bool magnetic) {
    if (cudaMemcpy(values, field, nodes*sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    fieldPixels<<<(count+255)/256,256>>>(map, values, pixels, count, magnetic);
    return cudaGetLastError()==cudaSuccess &&
           cudaMemcpy(out, pixels, count*sizeof(unsigned), cudaMemcpyDeviceToHost)==cudaSuccess;
}
__global__ void volumeKernel(const float* shells, unsigned* pixels, int side, Orbit camera, bool magnetic) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<side*side) pixels[i]=volumePixel(i,side,camera,shells,magnetic);
}
bool FieldGpu::drawVolume(const float* host, unsigned* out, int side, Orbit camera, bool magnetic) {
    if (cudaMemcpy(shells,host,shellCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    if (camera.travel) {
        if (!travel && (cudaMalloc(&travel,2*tableSize*sizeof(float))!=cudaSuccess ||
            cudaMemcpy(travel,camera.travel,2*tableSize*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)) return false;
        camera.travel=travel;
    }
    volumeKernel<<<(side*side+255)/256,256>>>(shells,pixels,side,camera,magnetic);
    return cudaGetLastError()==cudaSuccess &&
           cudaMemcpy(out,pixels,side*side*sizeof(unsigned),cudaMemcpyDeviceToHost)==cudaSuccess;
}
FieldGpu::~FieldGpu() {
    if (travel) cudaFree(travel);
    if (shells) cudaFree(shells);
    if (pixels) cudaFree(pixels);
    if (values) cudaFree(values);
    if (map) cudaFree(map);
}
}
