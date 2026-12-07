#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef ROUTED_TAIL_VULKAN
#include "ggml-vulkan.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

float sample(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<int>(state >> 16) - 32768) / 32768.0f;
}

void check(ggml_backend_t backend, int k) {
    constexpr int m = 128;
    constexpr int n = 274;
    constexpr int experts = 2;
    // The experts receive 257 and 17 columns. The inputs are interleaved.
    std::vector<int32_t> ids(n, 0);
    for (int i = 0; i < 17; ++i) {
        ids[i * 16 + 7] = 1;
    }
    std::printf("%s M=%d N=%d K=%d routed=[257,17]\n", ggml_backend_name(backend), m, n, k);
    std::fflush(stdout);

    const ggml_init_params params = {4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "Could not allocate the graph context.");
    auto * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, k, m, experts);
    auto * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, 1, n);
    auto * route = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n);
    auto * dst = ggml_mul_mat_id(ctx.get(), a, b, route);
    auto * graph = ggml_new_graph_custom(ctx.get(), 4, false);
    ggml_build_forward_expand(graph, dst);
    require(ggml_backend_supports_op(backend, dst), "This backend does not support the routed product.");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    require(buffer != nullptr, "Could not allocate tensors.");

    uint32_t state = 0x31a7a5fe;
    std::vector<ggml_fp16_t> weights(experts * m * k);
    std::vector<float> rows(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = ggml_fp32_to_fp16(sample(state) * 0.0625f);
        rows[i] = ggml_fp16_to_fp32(weights[i]);
    }
    std::vector<float> input(n * k);
    for (float & v : input) {
        v = sample(state);
    }
    ggml_backend_tensor_set(a, weights.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, input.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(route, ids.data(), 0, ggml_nbytes(route));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "The routed product failed.");
    std::vector<float> output(n * m);
    ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));

    double err2 = 0, ref2 = 0, max_abs = 0;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double ref = 0;
            const float * weight = rows.data() + (ids[col] * m + row) * k;
            for (int i = 0; i < k; ++i) {
                ref += static_cast<double>(weight[i]) * input[col * k + i];
            }
            const float actual = output[col * m + row];
            require(std::isfinite(actual), "The routed product contains a nonfinite value.");
            const double err = std::abs(actual - ref);
            err2 += err * err;
            ref2 += ref * ref;
            if (err > max_abs) {
                max_abs = err;
            }
        }
    }
    const double rms = std::sqrt(err2 / ref2);
    std::printf("Compared %zu values with CPU reference: relative RMS %.8g, max absolute error %.8g\n",
                output.size(), rms, max_abs);
    require(rms < 0.005 && max_abs < 0.01, "The routed product differs from the CPU reference.");
}
}

int main(int argc, char ** argv) {
    if (argc != 3 || (std::strcmp(argv[2], "256") && std::strcmp(argv[2], "258"))) {
        std::fprintf(stderr, "Usage: %s <backend-name> <256|258>\n", argv[0]);
        return 2;
    }
    try {
        ggml_backend_dev_t device;
#ifdef ROUTED_TAIL_VULKAN
        if (std::strcmp(argv[1], "Vulkan0") == 0) {
            auto * reg = ggml_backend_vk_reg();
            require(reg && ggml_backend_reg_dev_count(reg) == 1, "Select one Vulkan device.");
            device = ggml_backend_reg_dev_get(reg, 0);
        } else
#endif
        {
            device = ggml_backend_dev_by_name(argv[1]);
        }
        require(device != nullptr, "Could not find the requested backend.");
        const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
        require(backend != nullptr, "Could not initialize the requested backend.");
        check(backend.get(), std::strcmp(argv[2], "256") == 0 ? 256 : 258);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
