#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>

namespace edgevio {
constexpr int crop_side = 224;
constexpr int frames_per_clip = 16;
constexpr int crop_count = 5;
constexpr int crop_elements = 3 * frames_per_clip * crop_side * crop_side;

// Packed RGB8 frames, chronological. Keep the caller's stream alive until destruction.
class VideoPreprocess {
public:
    VideoPreprocess(int width, int height, cudaStream_t stream);
    ~VideoPreprocess();
    void upload(const unsigned char* frames, std::size_t bytes);
    void pack(int first_crop, int count, float* device_output, std::size_t elements);
private:
    struct State;
    std::unique_ptr<State> state;
};

// CPU execution of the same pixel arithmetic for offline fixture validation.
void pack_cpu(const unsigned char* frames, int width, int height, int crop, float* output);
}
