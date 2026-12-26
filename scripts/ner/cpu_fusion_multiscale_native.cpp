// FP32 multiscale fusion inference; input/output use contiguous PyTorch layout.
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }
}

extern "C" void cpu_fusion_multiscale_forward(
    const float* input, float* output, std::size_t batch, std::size_t length,
    std::size_t tags, int workers, const float* gates,
    const float* cw, const float* cb, const float* mw, const float* mb,
    const float* ow, const float* ob) noexcept {
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::size_t sequence = 0; sequence < batch * tags; ++sequence) {
        const auto n = sequence / tags;
        const auto tag = sequence % tags;
        for (std::size_t token = 0; token < length; ++token) {
            float hidden[8]{};
            const auto center = ((n * length + token) * tags + tag) * 3;
            for (int scale = 0; scale < 3; ++scale) {
                const int dilation = 1 << scale;
                for (int h = 0; h < 8; ++h) {
                    float value = cb[scale * 8 + h];
                    for (int channel = 0; channel < 3; ++channel) {
                        for (int k = 0; k < 3; ++k) {
                            const auto pos = static_cast<std::ptrdiff_t>(token) + (k - 1) * dilation;
                            if (pos < 0 || pos >= static_cast<std::ptrdiff_t>(length)) continue;
                            const auto at = ((n * length + static_cast<std::size_t>(pos)) * tags + tag) * 3;
                            const auto wi = (((scale * 8 + h) * 3 + channel) * 3 + k);
                            value += cw[wi] * input[at + channel];
                        }
                    }
                    hidden[h] += gates[scale] * silu(value);
                }
            }
            float correction = ob[0];
            for (int h = 0; h < 8; ++h) {
                float value = mb[h];
                for (int i = 0; i < 8; ++i) value += mw[h * 10 + i] * hidden[i];
                value += mw[h * 10 + 8] * input[center + 1];
                value += mw[h * 10 + 9] * input[center + 2];
                correction += ow[h] * silu(value);
            }
            output[(n * length + token) * tags + tag] =
                std::log(std::max(input[center], 1e-8f)) + correction;
        }
    }
}
