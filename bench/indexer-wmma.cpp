#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int width = 128;
constexpr int heads = 4;
constexpr int repeats = 15;
constexpr float masked = -std::numeric_limits<float>::infinity();

struct shape {
    int keys;
    int queries;
    int streams;
    int masks;
};

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

float sample(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352du;
    i ^= i >> 15;
    i *= 0x846ca68bu;
    i ^= i >> 16;
    return (int(i & 65535u) - 32768) / 65536.0f;
}

void compute(ggml_backend_t backend, ggml_cgraph * graph) {
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Could not compute the scores.");
    ggml_backend_synchronize(backend);
}

void run(ggml_backend_t backend, shape s, bool timing) {
    auto * ctx = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true});
    require(ctx != nullptr, "Could not allocate the graph context.");
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, s.queries, s.streams);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 1, s.keys, s.streams);
    auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, heads, s.queries, 1, s.streams);
    auto * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.keys, s.queries, 1, s.masks);
    auto * out = ggml_lightning_indexer(ctx, q, k, w, m);
    require(ggml_backend_supports_op(backend, out), "Vulkan does not support this indexer shape.");
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "Could not allocate the Vulkan tensors.");
    std::vector<float> q_data(ggml_nelements(q));
    std::vector<float> k_data(ggml_nelements(k));
    std::vector<float> w_data(ggml_nelements(w));
    std::vector<ggml_fp16_t> m_data(ggml_nelements(m));
    for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = sample(uint32_t(i) + 0x10000000u);
    for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = sample(uint32_t(i) + 0x20000000u);
    for (size_t i = 0; i < w_data.size(); ++i) w_data[i] = sample(uint32_t(i) + 0x30000000u);
    for (int stream = 0; stream < s.masks; ++stream) {
        for (int token = 0; token < s.queries; ++token) {
            for (int key = 0; key < s.keys; ++key) {
                const float bias = (key + 3 * token + 7 * stream) % 17 == 0 ? masked :
                    0.125f * sample(uint32_t(key + 11 * token + 97 * stream));
                m_data[(stream * s.queries + token) * s.keys + key] = ggml_fp32_to_fp16(bias);
            }
        }
    }
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_data.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, m_data.data(), 0, ggml_nbytes(m));
    compute(backend, graph);

    if (timing) {
        for (int i = 0; i < 3; ++i) compute(backend, graph);
        std::array<double, repeats> ms{};
        for (double & elapsed : ms) {
            const auto begin = std::chrono::steady_clock::now();
            compute(backend, graph);
            elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        }
        std::sort(ms.begin(), ms.end());
        std::printf("time keys=%d queries=%d median-ms=%.5f min-ms=%.5f max-ms=%.5f n=%d\n",
                    s.keys, s.queries, ms[repeats / 2], ms.front(), ms.back(), repeats);
    } else {
        std::vector<float> scores(ggml_nelements(out));
        ggml_backend_tensor_get(out, scores.data(), 0, ggml_nbytes(out));
        double error = 0, power = 0, max_error = 0;
        size_t checked = 0, masked_count = 0;
        for (int stream = 0; stream < s.streams; ++stream) {
            for (int token = 0; token < s.queries; ++token) {
                for (int key = 0; key < s.keys; ++key) {
                    const float gpu = scores[(stream * s.queries + token) * s.keys + key];
                    const float bias = ggml_fp16_to_fp32(m_data[((stream % s.masks) * s.queries + token) * s.keys + key]);
                    if (bias == masked) {
                        require(gpu == masked, "A masked score is not negative infinity.");
                        ++masked_count;
                        continue;
                    }
                    require(std::isfinite(gpu), "A live score is not finite.");
                    if (s.keys > 1100 && key != s.keys - 1 && (key * 17 + token * 23) % 127 != 0) continue;
                    double cpu = 0;
                    for (int head = 0; head < heads; ++head) {
                        double dot = 0;
                        const float * query = &q_data[((stream * s.queries + token) * heads + head) * width];
                        const float * key_row = &k_data[(stream * s.keys + key) * width];
                        for (int j = 0; j < width; ++j) dot += double(query[j]) * key_row[j];
                        cpu += std::max(dot, 0.0) * w_data[(stream * s.queries + token) * heads + head];
                    }
                    cpu += bias;
                    const double diff = std::abs(gpu - cpu);
                    error += diff * diff;
                    power += cpu * cpu;
                    max_error = std::max(max_error, diff);
                    ++checked;
                }
            }
        }
        const double rms = std::sqrt(error / power);
        require(checked > 0 && masked_count > 0 && rms < 0.002 && max_error < 0.003,
                "The indexer scores exceed the CPU error limit.");
        std::printf("check keys=%d queries=%d streams=%d masks=%d compared=%zu masked=%zu rms=%.6f max=%.6f\n",
                    s.keys, s.queries, s.streams, s.masks, checked, masked_count, rms, max_error);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "time"))) {
        std::fprintf(stderr, "Usage: %s check|time\n", argv[0]);
        return 2;
    }
    try {
        auto reg = ggml_backend_vk_reg();
        require(reg != nullptr && ggml_backend_reg_dev_count(reg) == 1, "Select one Vulkan device.");
        auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
        require(backend != nullptr, "Could not initialize the Vulkan device.");
        if (std::strcmp(argv[1], "check") == 0) {
            for (const shape s : {shape{1091, 33, 2, 1}, {1091, 65, 2, 2}, {42627, 896, 1, 1}}) run(backend, s, false);
        } else {
            for (const int keys : {4992, 16384, 42624}) run(backend, {keys, 896, 1, 1}, true);
        }
        ggml_backend_free(backend);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
