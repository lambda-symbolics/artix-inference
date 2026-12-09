#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

void check(ggml_backend_t backend, ggml_type type, int n, bool skewed, bool perf, bool majorana = false,
           const char * output_path = nullptr, bool skipped = false) {
    const int m = majorana ? 2304 : 512;
    const bool routed_input = majorana && type == GGML_TYPE_Q4_0;
    const int k = routed_input ? 1152 : majorana ? 2304 : 2048;
    const int experts = majorana ? 128 : 256;
    constexpr int used = 8, banks = 4;
    const ggml_init_params params = {4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "Could not allocate the graph context.");
    auto * a = ggml_new_tensor_3d(ctx.get(), type, k, m, experts);
    const int input_routes = routed_input ? used : 1;
    auto * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, input_routes, n);
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, n);
    auto * dst = ggml_mul_mat_id(ctx.get(), a, b, ids);
    auto * graph = ggml_new_graph_custom(ctx.get(), 4, false);
    ggml_build_forward_expand(graph, dst);
    require(ggml_backend_supports_op(backend, dst), "This backend does not support the routed product.");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    require(buffer != nullptr, "Could not allocate tensors.");

    uint32_t state = skipped ? 0x4da62c19 : 0x31a7a5fe;
    const size_t row_bytes = ggml_row_size(type, k);
    const size_t bank_bytes = m * row_bytes;
    std::vector<uint8_t> weights(banks * bank_bytes);
    std::vector<float> rows(banks * m * k);
    std::vector<float> imatrix(k, 1.0f);
    for (float & v : rows) {
        v = sample(state) / std::sqrt(static_cast<float>(k));
    }
    require(ggml_quantize_chunk(type, rows.data(), weights.data(), 0, banks * m, k, imatrix.data()) == weights.size(),
            "Could not quantize the weights.");
    const auto to_float = ggml_get_type_traits(type)->to_float;
    for (int r = 0; r < banks * m; ++r) {
        to_float(weights.data() + r * row_bytes, rows.data() + r * k, k);
    }
    for (int e = 0; e < experts; ++e) {
        ggml_backend_tensor_set(a, weights.data() + (e % banks) * bank_bytes, e * bank_bytes, bank_bytes);
    }
    std::vector<float> input(n * input_routes * k);
    for (float & v : input) {
        v = sample(state);
    }
    std::vector<int32_t> route(n * used);
    const int skew_end = majorana ? (97 * n + 255) / 256 : 97;
    for (int t = 0; t < n; ++t) {
        const int base = skewed && t < skew_end ? 32 : (t * 13 + t / 11) % experts;
        for (int j = 0; j < used; ++j) {
            route[t * used + j] = skipped && (t + j * 7) % 17 == 0 ? -1 : (base + j * 19) % experts;
        }
    }
    ggml_backend_tensor_set(b, input.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
    const auto compute = [&]() {
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "The routed product failed.");
    };
    if (perf) {
        using clock = std::chrono::steady_clock;
        constexpr size_t warmups = 3, runs = 17;
        for (size_t i = 0; i < warmups; ++i) {
            compute();
        }
        std::vector<double> ms;
        ms.reserve(runs);
        for (size_t i = 0; i < runs; ++i) {
            const auto start = clock::now();
            compute();
            ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - start).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%s %s runs=%zu median-ms=%.6f min-ms=%.6f max-ms=%.6f\n",
                    ggml_type_name(type), skewed ? "skewed" : "balanced", runs, ms[runs / 2], ms.front(), ms.back());
        return;
    }

    std::vector<float> output(n * used * m, std::numeric_limits<float>::quiet_NaN());
    ggml_backend_tensor_set(dst, output.data(), 0, ggml_nbytes(dst));
    compute();
    ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
    for (size_t i = 0; i < route.size(); ++i) {
        if (route[i] == -1) {
            for (int r = 0; r < m; ++r) {
                require(output[i * m + r] == 0.0f, "The output for a skipped route is not zero.");
            }
        }
    }
    for (float v : output) {
        require(std::isfinite(v), "The routed product contains a nonfinite value.");
    }
    double err2 = 0, ref2 = 0;
    constexpr int tokens = 37, checked_rows = 11;
    int next = 0, samples = 0;
    for (int t = 0; t < n; ++t) {
        const bool evenly_spaced = next < tokens && t == next * (n - 1) / (tokens - 1);
        const bool at_boundary = skewed && (t == 15 || t == 16 || t == 31 || t == 32 ||
                                            t == 63 || t == 64 || t == skew_end - 1 || t == skew_end);
        if (!evenly_spaced && !at_boundary) {
            continue;
        }
        next += evenly_spaced;
        for (int j = 0; j < used; ++j) {
            if (route[t * used + j] == -1) {
                continue;
            }
            const int a_bank = route[t * used + j] % banks;
            for (int l = 0; l < checked_rows; ++l) {
                const int r = l * (m - 1) / (checked_rows - 1);
                const float * row = rows.data() + (a_bank * m + r) * k;
                double ref = 0;
                for (int p = 0; p < k; ++p) {
                    ref += static_cast<double>(row[p]) * input[(t * input_routes + j % input_routes) * k + p];
                }
                const double err = output[(t * used + j) * m + r] - ref;
                err2 += err * err;
                ref2 += ref * ref;
                ++samples;
            }
        }
    }
    const double rms = std::sqrt(err2 / ref2);
    std::printf("%s M=%d N=%d K=%d finite=%zu CPU-samples=%d relative-RMS=%.8g\n",
                ggml_type_name(type), m, n, k, output.size(), samples, rms);
    require(rms < 0.015, "The relative RMS error exceeds 1.5 percent.");
    if (output_path != nullptr) {
        std::FILE * file = std::fopen(output_path, "wb");
        require(file != nullptr, "Could not open the fixture output file.");
        const size_t written = std::fwrite(output.data(), sizeof(float), output.size(), file);
        const int status = std::fclose(file);
        require(written == output.size() && status == 0, "Could not write the fixture output.");
    }
}
} // namespace

int main(int argc, char ** argv) {
    const bool majorana = argc >= 4 && std::strcmp(argv[1], "majorana") == 0;
    const bool majorana_width = majorana && (argc == 6 || (argc == 7 && std::strcmp(argv[5], "check") == 0)) &&
            (std::strcmp(argv[2], "q2_k") == 0 || std::strcmp(argv[2], "q4_0") == 0) &&
            (std::strcmp(argv[3], "256") == 0 || std::strcmp(argv[3], "512") == 0 ||
             std::strcmp(argv[3], "768") == 0 || std::strcmp(argv[3], "1024") == 0);
    const bool write_output = majorana && (majorana_width ? argc == 7 : argc == 5 && std::strcmp(argv[3], "check") == 0);
    const int layout = majorana_width ? 4 : 2;
    const int mode = layout + 1;
    const bool routed_tile = (argc == 4 || write_output || majorana_width) && (majorana || std::strcmp(argv[1], "896") == 0) &&
            (std::strcmp(argv[layout], "balanced") == 0 || std::strcmp(argv[layout], "skewed") == 0 ||
             (majorana_width && std::strcmp(argv[layout], "skipped") == 0 && std::strcmp(argv[mode], "check") == 0)) &&
            (std::strcmp(argv[mode], "check") == 0 || std::strcmp(argv[mode], "perf") == 0);
    if (!routed_tile && (argc != 2 || (std::strcmp(argv[1], "512") && std::strcmp(argv[1], "896")))) {
        std::fprintf(stderr, "Usage: %s <512|896>\n"
                             "       %s <896|majorana> <balanced|skewed> <check|perf>\n"
                             "       %s majorana <balanced|skewed> check <output-file>\n"
                             "       %s majorana <q2_k|q4_0> <256|512|768|1024> <balanced|skewed> <check [output-file]|perf>\n"
                             "       %s majorana <q2_k|q4_0> <256|512|768|1024> skipped check [output-file]\n",
                             argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    try {
        auto reg = ggml_backend_vk_reg();
        require(reg != nullptr && ggml_backend_reg_dev_count(reg) == 1, "Select one Vulkan device.");
        const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr), ggml_backend_free);
        require(backend != nullptr, "Could not initialize the Vulkan device.");
        const int n = std::strcmp(argv[1], "512") == 0 ? 512 : 896;
        if (majorana) {
            const ggml_type type = majorana_width && std::strcmp(argv[2], "q4_0") == 0 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q2_K;
            const int width = majorana_width ? std::atoi(argv[3]) : 256;
            const bool skipped = std::strcmp(argv[layout], "skipped") == 0;
            check(backend.get(), type, width, skipped || std::strcmp(argv[layout], "skewed") == 0,
                  std::strcmp(argv[mode], "perf") == 0, true, write_output ? argv[mode + 1] : nullptr, skipped);
        } else if (routed_tile) {
            for (ggml_type type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S}) {
                check(backend.get(), type, n, std::strcmp(argv[2], "skewed") == 0, std::strcmp(argv[3], "perf") == 0);
            }
        } else {
            for (ggml_type type : {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S,
                                  GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_XXS}) {
                check(backend.get(), type, n, false, false);
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
