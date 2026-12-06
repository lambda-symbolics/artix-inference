#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int queries = 896;
constexpr int picks = 512;
constexpr int repeats = 21;
constexpr float masked = -std::numeric_limits<float>::infinity();

enum class scores { distinct, tied, sparse };

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

std::vector<float> make_scores(int width, scores kind) {
    std::vector<float> input(width * queries);
    for (int q = 0; q < queries; ++q) {
        const int valid = kind == scores::sparse ? q % (picks + 1) : width - (queries - 1 - q) / 4;
        for (int p = 0; p < width; ++p) {
            uint32_t x = (p * 40503u + q * 8191u) & 65535u;
            x ^= x >> 7;
            x = x * 257u & 65535u;
            input[q * width + p] = p >= valid ? masked : static_cast<float>(kind == scores::tied ? x / 1024 : x);
        }
    }
    return input;
}

void compute(ggml_backend_t backend, ggml_cgraph * graph) {
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "The Vulkan top-k failed.");
}

void check(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * out, int width,
           const std::vector<float> & input, const char * name) {
    std::vector<int32_t> result(queries * picks);
    std::vector<int32_t> repeat(queries * picks);
    compute(backend, graph);
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    compute(backend, graph);
    ggml_backend_tensor_get(out, repeat.data(), 0, ggml_nbytes(out));

    uint64_t live_hash = 14695981039346656037ull;
    int tied_rows = 0;
    std::vector<float> reference(width);
    for (int q = 0; q < queries; ++q) {
        const float * row = input.data() + q * width;
        std::copy_n(row, width, reference.begin());
        std::nth_element(reference.begin(), reference.begin() + picks, reference.end(), std::greater<float>());
        const float next = reference[picks];
        std::sort(reference.begin(), reference.begin() + picks);
        if (reference[0] != masked && reference[0] == next) {
            ++tied_rows;
        }
        auto first = result.begin() + q * picks;
        auto again = repeat.begin() + q * picks;
        std::sort(first, first + picks);
        std::sort(again, again + picks);
        require(std::equal(first, first + picks, again), "The selected set changed between runs.");
        require(*first >= 0 && first[picks - 1] < width, "A selected index is outside the score row.");
        require(std::adjacent_find(first, first + picks) == first + picks, "A selected index was repeated.");
        std::array<float, picks> selected{};
        for (int i = 0; i < picks; ++i) {
            const int p = first[i];
            selected[i] = row[p];
            if (row[p] != masked) {
                live_hash ^= static_cast<uint32_t>(q * width + p);
                live_hash *= 1099511628211ull;
            }
        }
        std::sort(selected.begin(), selected.end());
        require(std::equal(selected.begin(), selected.end(), reference.begin()), "The selected scores differ from CPU.");
    }
    std::printf("%s cols=%d rows=%d finite-tie-rows=%d live-hash=%016llx\n", name, width, queries, tied_rows,
                static_cast<unsigned long long>(live_hash));
}

void run(ggml_backend_t backend, int width, bool timing) {
    auto * ctx = ggml_init({2 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true});
    require(ctx != nullptr, "Could not allocate the graph context.");
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, queries);
    auto * out = ggml_top_k(ctx, input, picks);
    ggml_set_name(out, "indexer_top_k-0");
    require(ggml_backend_supports_op(backend, out), "Vulkan does not support this top-k shape.");
    auto * graph = ggml_new_graph_custom(ctx, 4, false);
    ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "Could not allocate the Vulkan score and index tensors.");
    if (timing) {
        for (const auto kind : {scores::distinct, scores::tied}) {
            const auto data = make_scores(width, kind);
            ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
            for (int i = 0; i < 4; ++i) {
                compute(backend, graph);
            }
            std::array<double, repeats> ms{};
            for (double & elapsed : ms) {
                const auto begin = std::chrono::steady_clock::now();
                compute(backend, graph);
                elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            }
            std::sort(ms.begin(), ms.end());
            std::printf("%s cols=%d wall-ms min=%.4f median=%.4f max=%.4f n=%d\n", kind == scores::distinct ? "distinct" : "tied",
                        width, ms.front(), ms[repeats / 2], ms.back(), repeats);
        }
    } else {
        for (const auto kind : {scores::distinct, scores::tied, scores::sparse}) {
            const auto data = make_scores(width, kind);
            ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
            check(backend, graph, out, width, data,
                  kind == scores::distinct ? "distinct" : kind == scores::tied ? "tied" : "sparse");
        }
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
        for (const int width : {4992, 16384, 32768, 42624}) {
            run(backend, width, std::strcmp(argv[1], "time") == 0);
        }
        ggml_backend_free(backend);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
