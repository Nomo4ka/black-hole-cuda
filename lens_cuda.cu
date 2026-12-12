#include "lens_cuda.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <new>

namespace {

constexpr int blockWidth = 8;
constexpr int blockHeight = 8;

__global__ void traceRows(lens::View<float> view, unsigned* queue,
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
    const unsigned index=static_cast<unsigned>(localY)*width+x;
    if (impactSquared >= lower * lower && impactSquared <= upper * upper) {
        queue[1+atomicAdd(queue,1u)]=index;
        return;
    }
    frame[index]=lens::tracePixel(view,screenX,screenY);
}

// Собираем дорогие лучи в плотные группы, чтобы остальные потоки
// не ждали четырёх проходов двойной точности внутри каждой группы.
__global__ void traceRing(lens::View<double> preciseView,const unsigned* queue,
                          lens::Pixel* frame,int width,int fullHeight,int rowStart) {
    // Четыре соседних потока рассчитывают субпиксели одного луча.
    const unsigned lane = threadIdx.x % 4;
    const unsigned mask = 15u << (threadIdx.x % 32 - lane);
    const unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    for (unsigned i = first; i < queue[0]; i += blockDim.x * gridDim.x / 4) {
        const unsigned index = queue[i + 1];
        const int x = index % width;
        const int y = rowStart + index / width;
        const double preciseX = (2.0 * x + 1.0) / width - 1.0;
        const double preciseY = (2.0 * y + 1.0) / fullHeight - 1.0;
        const double dx = (lane & 1 ? 0.5 : -0.5) / width;
        const double dy = (lane & 2 ? 0.5 : -0.5) / fullHeight;
        const auto color = lens::tracePixel(preciseView, preciseX + dx, preciseY + dy);
        // Для суммы четырёх байтов достаточно десяти бит на канал.
        unsigned sum = color.red | (unsigned(color.green) << 10) | (unsigned(color.blue) << 20);
        sum += __shfl_xor_sync(mask, sum, 1, 4);
        sum += __shfl_xor_sync(mask, sum, 2, 4);
        if (lane == 0) {
            sum += 2u + (2u << 10) + (2u << 20);
            frame[index] = {static_cast<unsigned char>(sum >> 2),
                            static_cast<unsigned char>(sum >> 12),
                            static_cast<unsigned char>(sum >> 22)};
        }
    }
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
        if (queue) cudaFree(queue);
        queue = nullptr;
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
        if (cudaMalloc(&queue,(bytes/sizeof(lens::Pixel)+1)*sizeof(unsigned))!=cudaSuccess) return false;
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
    unsigned* queue{};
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
    if (static_cast<std::size_t>(width)*rowCount >= std::numeric_limits<unsigned>::max()) return false;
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
    if(cudaMemsetAsync(buffers->queue,0,sizeof(unsigned),buffers->stream)!=cudaSuccess) return disable();
    traceRows<<<grid, block, 0, buffers->stream>>>(
        floatView, buffers->queue, buffers->devicePixels, width, fullHeight, rowStart, rowCount);
    if (cudaGetLastError() != cudaSuccess) return disable();

    traceRing<<<256,64,0,buffers->stream>>>(view,buffers->queue,buffers->devicePixels,width,fullHeight,rowStart);
    if(cudaGetLastError()!=cudaSuccess) return disable();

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
