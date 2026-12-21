#include "edgevio/hlc_detector.hpp"
#include <limits>

int main() {
    using edgevio::scene_score;
    if (scene_score({}) != 0.5) return 1;
    // Mean of probabilities is 0.6, while sigmoid of the mean is near one.
    if (std::abs(scene_score({1000,1000,-1000,0,0}) - 0.6) > 1e-12) return 1;
    try {
        scene_score({std::numeric_limits<float>::quiet_NaN(),0,0,0,0});
    } catch (const std::runtime_error&) {
        return 0;
    }
    return 1;
}
