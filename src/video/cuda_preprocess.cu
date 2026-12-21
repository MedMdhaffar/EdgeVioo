#include "edgevio/video_preprocess.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace edgevio {
namespace {
void checked(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

struct Axis {
    int lo, hi, weight;
};

Axis sample(int dst, int source_size, int target_size, bool horizontal) {
    float coord = static_cast<float>((dst + 0.5) * source_size / target_size - 0.5);
    int lo = static_cast<int>(std::floor(coord));
    float fraction = coord - lo;
    // OpenCV clamps horizontal offsets, and replicates rows at vertical edges.
    if (horizontal && (lo < 0 || lo >= source_size - 1)) fraction = 0;
    int hi = std::min(source_size - 1, lo + 1);
    return {std::max(0, lo), hi, static_cast<int>(std::nearbyint(fraction * 2048.f))};
}

struct Layout {
    int width, height;
    Axis xs[crop_count][crop_side], ys[crop_count][crop_side];

    Layout(int w, int h) : width(w), height(h) {
        if (w < 1 || h < 1 || w > 8192 || h > 8192)
            throw std::invalid_argument("Invalid RGB dimensions");
        const double scale = 256.0 / std::min(w, h);
        const int rw = static_cast<int>(std::nearbyint(w * scale));
        const int rh = static_cast<int>(std::nearbyint(h * scale));
        const int dx = rw - crop_side, dy = rh - crop_side;
        const int left[] = {dx / 2, 0, dx, 0, dx};
        const int top[] = {dy / 2, 0, 0, dy, dy};
        for (int c = 0; c < crop_count; ++c) {
            for (int i = 0; i < crop_side; ++i) {
                xs[c][i] = sample(left[c]+i, w, rw, true);
                ys[c][i] = sample(top[c]+i, h, rh, false);
            }
        }
    }
    std::size_t bytes() const { return std::size_t(width)*height*3*frames_per_clip; }
};

__host__ __device__ inline void pixel(const Layout& layout, const unsigned char* frames,
                                     int crop, int t, int x, int y, float* out) {
    const Axis a = layout.xs[crop][x], b = layout.ys[crop][y];
    const auto* row0 = frames + (std::size_t(t)*layout.height + b.lo)*layout.width*3;
    const auto* row1 = frames + (std::size_t(t)*layout.height + b.hi)*layout.width*3;
    for (int ch = 0; ch < 3; ++ch) {
        int i = 3*a.lo + ch, j = 3*a.hi + ch;
        int upper = row0[i]*(2048-a.weight) + row0[j]*a.weight;
        int lower = row1[i]*(2048-a.weight) + row1[j]*a.weight;
        // Match the staged integer shifts of uint8 INTER_LINEAR before normalization.
        int value = ((((upper >> 4)*(2048-b.weight)) >> 16)
                   + (((lower >> 4)*b.weight) >> 16) + 2) >> 2;
        int index = ((ch*frames_per_clip+t)*crop_side+y)*crop_side+x;
        out[index] = float(value)*(2.0f/255.0f) - 1.0f;
    }
}

__global__ void pack_kernel(const Layout* layout, const unsigned char* frames,
                            int first, float* out) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= crop_side || y >= crop_side) return;
    int n = blockIdx.z / frames_per_clip;
    pixel(*layout, frames, first+n, blockIdx.z % frames_per_clip, x, y, out+n*crop_elements);
}
}

void pack_cpu(const unsigned char* frames, int width, int height, int crop, float* output) {
    if (!frames || !output || crop < 0 || crop >= crop_count)
        throw std::invalid_argument("Invalid crop");
    Layout layout(width, height);
    for (int t = 0; t < frames_per_clip; ++t)
        for (int y = 0; y < crop_side; ++y)
            for (int x = 0; x < crop_side; ++x)
                pixel(layout, frames, crop, t, x, y, output);
}

struct VideoPreprocess::State {
    cudaStream_t stream{};
    Layout* layout{};
    unsigned char* frames{};
    std::size_t bytes{};
    bool ready = false;
    ~State() {
        if (frames) cudaStreamSynchronize(stream);
        if (frames) cudaFree(frames);
        if (layout) cudaFree(layout);
    }
};

VideoPreprocess::VideoPreprocess(int width, int height, cudaStream_t stream)
    : state(new State) {
    Layout host(width,height);
    state->stream = stream;
    state->bytes = host.bytes();
    checked(cudaMalloc(&state->layout, sizeof(Layout)), "Layout allocation");
    checked(cudaMemcpyAsync(state->layout, &host, sizeof(Layout), cudaMemcpyHostToDevice,
                            stream), "Layout upload");
    checked(cudaStreamSynchronize(stream), "Layout ready");
    checked(cudaMalloc(&state->frames, state->bytes), "RGB allocation");
}
VideoPreprocess::~VideoPreprocess() = default;

void VideoPreprocess::upload(const unsigned char* frames, std::size_t bytes) {
    if (!frames || bytes != state->bytes) throw std::invalid_argument("Invalid RGB clip size");
    checked(cudaMemcpyAsync(state->frames, frames, bytes, cudaMemcpyHostToDevice,
                            state->stream), "RGB upload");
    state->ready = true;
}

void VideoPreprocess::pack(int first, int count, float* output, std::size_t elements) {
    if (!state->ready || !output || first < 0 || count < 1 || count > crop_count ||
        first > crop_count-count || elements != std::size_t(count)*crop_elements)
        throw std::invalid_argument("Invalid CUDA crop request");
    dim3 block(32, 8);
    dim3 grid((crop_side+31)/32, (crop_side+7)/8, frames_per_clip*count);
    pack_kernel<<<grid,block,0,state->stream>>>(state->layout, state->frames, first, output);
    checked(cudaGetLastError(), "RGB pack launch");
}
}
