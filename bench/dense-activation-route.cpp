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
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
struct shape {
    ggml_type weight_type;
    int m;
    int n;
    int k;
};

constexpr int repeats = 20;

enum route { default_route, f16 };
const char * name(route arm) { return arm == f16 ? "min-f16" : "default"; }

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

std::vector<float> check(shape s, ggml_tensor * out, const std::vector<uint8_t> & weights,
                         const std::vector<float> & activations, route arm) {
    const auto [weight_type, m, n, k] = s;
    std::vector<float> actual(m * n);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    require(std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }),
            "The matrix product contains nonfinite values.");
    const size_t row_size = ggml_row_size(weight_type, k);
    const auto to_float = ggml_get_type_traits(weight_type)->to_float;
    std::vector<float> row(k);
    double max_abs = 0;
    double error2 = 0;
    double reference2 = 0;
    constexpr int checked_rows = 32;
    constexpr int checked_cols = 29;
    for (int i = 0; i < checked_rows; ++i) {
        const int r = i * (m - 1) / (checked_rows - 1);
        to_float(weights.data() + r * row_size, row.data(), k);
        for (int j = 0; j < checked_cols; ++j) {
            const int c = j * (n - 1) / (checked_cols - 1);
            double reference = 0;
            for (int p = 0; p < k; ++p) {
                reference += static_cast<double>(row[p]) * activations[c * k + p];
            }
            const double error = actual[c * m + r] - reference;
            max_abs = std::max(max_abs, std::abs(error));
            error2 += error * error;
            reference2 += reference * reference;
        }
    }
    const double relative_rms = std::sqrt(error2 / reference2);
    std::printf("%s CPU samples=%d max-abs=%.7g relative-rms=%.7g\n", name(arm),
                checked_rows * checked_cols, max_abs, relative_rms);
    require(relative_rms < 0.015, "The relative RMS error exceeds 1.5 percent.");
    return actual;
}

void compute(ggml_backend_t backend, ggml_cgraph * graph) {
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "The Vulkan matrix product failed.");
}

void run(ggml_backend_t backend, shape s, const char * mode, const char * snapshot) {
    const auto [weight_type, m, n, k] = s;
    auto * ctx = ggml_init({4 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(4, false), nullptr, true});
    require(ctx != nullptr, "Could not allocate the graph context.");
    auto * a = ggml_new_tensor_2d(ctx, weight_type, k, m);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_set_name(a, "synthetic-weights");
    ggml_set_name(b, "synthetic-f32");
    std::array<ggml_tensor *, 2> out{};
    std::array<ggml_cgraph *, 2> graphs{};
    for (route arm : {default_route, f16}) {
        auto * product = ggml_mul_mat(ctx, a, b);
        if (arm == f16) {
            require(ggml_prec_set_src(product, GGML_PREC_F16, 1), "Could not set the input precision.");
        }
        require(ggml_backend_supports_op(backend, product), "Vulkan does not support the matrix product.");
        ggml_set_name(product, name(arm));
        out[arm] = product;
        graphs[arm] = ggml_new_graph_custom(ctx, 4, false);
        ggml_build_forward_expand(graphs[arm], product);
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "Could not allocate the Vulkan tensors.");
    uint32_t state = 0x31a7a5fe;
    std::vector<float> rows(m * k);
    const float weight_scale = std::sqrt(static_cast<float>(k));
    std::generate(rows.begin(), rows.end(), [&] { return sample(state) / weight_scale; });
    std::vector<uint8_t> weights(ggml_nbytes(a));
    require(ggml_quantize_chunk(weight_type, rows.data(), weights.data(), 0, m, k, nullptr) == weights.size(),
            "Could not quantize the weights.");
    ggml_backend_tensor_set(a, weights.data(), 0, weights.size());
    std::vector<float> activations(n * k);
    std::generate(activations.begin(), activations.end(), [&] { return sample(state); });
    ggml_backend_tensor_set(b, activations.data(), 0, ggml_nbytes(b));
    const bool paired = std::strcmp(mode, "pair") == 0;
    const bool timed = std::strcmp(mode, "time-default") == 0;
    for (route arm : {default_route, f16}) {
        if (paired || std::strcmp(mode, name(arm)) == 0 || (timed && arm == default_route)) {
            compute(backend, graphs[arm]);
            const auto actual = check(s, out[arm], weights, activations, arm);
            if (snapshot != nullptr) {
                auto * file = std::fopen(snapshot, "wb");
                require(file != nullptr, "Could not open the output snapshot.");
                const size_t written = std::fwrite(actual.data(), sizeof(float), actual.size(), file);
                const int result = std::fclose(file);
                require(written == actual.size() && result == 0, "Could not write the output snapshot.");
            }
        }
    }
    auto time = [&](route arm) {
        using clock = std::chrono::steady_clock;
        for (int i = 0; i < 4; ++i) {
            compute(backend, graphs[arm]);
        }
        std::array<double, repeats> ms{};
        for (double & elapsed : ms) {
            const auto begin = clock::now();
            compute(backend, graphs[arm]);
            elapsed = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%s wall-ms min=%.4f median=%.4f max=%.4f n=%d\n", name(arm),
                    ms.front(), (ms[repeats / 2 - 1] + ms[repeats / 2]) / 2, ms.back(), repeats);
    };
    if (paired) {
        for (route arm : {default_route, f16, f16, default_route, f16, default_route, default_route, f16}) {
            time(arm);
        }
    } else if (timed) {
        time(default_route);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) {
    const struct { const char * name; shape dims; } cases[] = {
        {"iq4", {GGML_TYPE_IQ4_XS, 12288, 896, 2048}},
        {"q8-down", {GGML_TYPE_Q8_0, 260, 896, 8192}},
        {"q8-up", {GGML_TYPE_Q8_0, 8192, 896, 256}},
        {"majorana-q2-k", {GGML_TYPE_Q2_K, 3072, 1024, 2304}},
        {"q4-k-12288", {GGML_TYPE_Q4_K, 12288, 896, 2048}},
        {"q4-k-8192", {GGML_TYPE_Q4_K, 8192, 896, 2048}},
        {"q4-k-2048", {GGML_TYPE_Q4_K, 2048, 896, 4096}},
        {"q5-k-12288", {GGML_TYPE_Q5_K, 12288, 896, 2048}},
        {"q5-k-8192", {GGML_TYPE_Q5_K, 8192, 896, 2048}},
        {"q5-k-2048", {GGML_TYPE_Q5_K, 2048, 896, 4096}},
        {"q5-k-short", {GGML_TYPE_Q5_K, 8192, 896, 256}},
        {"q6-k-2048", {GGML_TYPE_Q6_K, 2048, 896, 4096}},
        {"q8-shared-down", {GGML_TYPE_Q8_0, 2048, 896, 512}},
        {"q8-shared-gate-up", {GGML_TYPE_Q8_0, 512, 896, 2048}},
    };
    auto selected = std::end(cases);
    if (argc == 3 || argc == 4) {
        selected = std::find_if(std::begin(cases), std::end(cases),
                                [&](const auto & c) { return std::strcmp(c.name, argv[1]) == 0; });
    }
    const bool snapshot = argc == 4 && std::strcmp(argv[2], "default") == 0;
    if (selected == std::end(cases) || (!snapshot && (argc != 3 || (std::strcmp(argv[2], "pair") &&
            std::strcmp(argv[2], "default") && std::strcmp(argv[2], "min-f16") && std::strcmp(argv[2], "time-default"))))) {
        std::fprintf(stderr, "Usage: %s <shape> pair|default|min-f16|time-default\n"
                             "       %s <shape> default <snapshot>\nShapes:", argv[0], argv[0]);
        for (const auto & c : cases) {
            std::fprintf(stderr, " %s", c.name);
        }
        std::fputc('\n', stderr);
        return 2;
    }
    try {
        auto reg = ggml_backend_vk_reg();
        require(reg != nullptr, "Could not load the Vulkan backend.");
        require(ggml_backend_reg_dev_count(reg) == 1, "Select one Vulkan device.");
        auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
        require(backend != nullptr, "Could not initialize the Vulkan device.");
        run(backend, selected->dims, argv[2], snapshot ? argv[3] : nullptr);
        ggml_backend_free(backend);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
