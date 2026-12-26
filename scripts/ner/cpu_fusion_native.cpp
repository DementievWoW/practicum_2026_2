// Fused FP32 inference for cpu_fusion.Fusion; weights use PyTorch layout.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace {
inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}
}

extern "C" void cpu_fusion_forward(
    const float* input, float* output, std::size_t batch, std::size_t length,
    std::size_t tags, bool early, bool lr, int workers,
    const float* cw, const float* cb, const float* mw, const float* mb,
    const float* ow, const float* ob) noexcept {
    const auto plane = length * tags;
    if (!plane) return;
    const std::span<const float> data(input, batch * plane * 3);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::size_t j = 0; j < batch * plane; ++j) {
        const auto token = (j / tags) % length;
        const auto center = 3 * j;
        float hidden[8];
        for (int h = 0; h < 8; ++h) {
            float value = cb[h];
            const auto* w = cw + 9 * h;
            for (int k = 0; k < 3; ++k) {
                if ((k == 0 && token == 0) || (k == 2 && token + 1 == length)) continue;
                const auto at = k == 0 ? center - 3 * tags : k == 2 ? center + 3 * tags : center;
                value += w[k] * data[at];
                if (early) {
                    value += w[3 + k] * data[at + 1];
                    if (lr) value += w[6 + k] * data[at + 2];
                }
            }
            hidden[h] = silu(value);
        }
        float correction = ob[0];
        for (int h = 0; h < 8; ++h) {
            const auto* w = mw + 10 * h;
            float value = mb[h];
            for (int i = 0; i < 8; ++i) value += w[i] * hidden[i];
            if (!early) {
                value += w[8] * data[center + 1];
                if (lr) value += w[9] * data[center + 2];
            }
            correction += ow[h] * silu(value);
        }
        output[j] = std::log(std::max(data[center], 1e-8f)) + correction;
    }
}
