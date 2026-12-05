// Estimate Qwen depth-one MTP on the pinned llama.cpp build without loading weights.
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "speculative.h"
#include <algorithm>
#include <cstdio>

int main(int argc, char **argv) {
    common_init();
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_SERVER)) return 1;
    const auto &types = p.speculative.types;
    std::fprintf(stderr, "types=%s parallel=%d depth=%d separate_draft=%d\n",
                 common_speculative_type_name_str(types).c_str(), p.n_parallel,
                 common_speculative_n_max(&p.speculative), int(p.speculative.has_dft()));
    if (p.n_parallel != 1 || std::count(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != 1 ||
        common_speculative_n_max(&p.speculative) != 1 || p.speculative.has_dft()) return 2;
    llama_backend_init();
    const auto limits = common_speculative_get_output_limits(p.n_batch, 1, 1);
    p.n_outputs_max = limits.total;
    p.n_outputs_max_per_seq = limits.per_seq;
    const auto paths = p.model.get_paths();
    const auto mp = common_model_params_to_llama(p);
    size_t combined = 0;
    for (bool draft : {false, true}) {
        auto args = draft ? common_base_params_to_speculative(p) : p;
        auto cp = common_context_params_to_llama(args);
        if (draft) {
            cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            cp.n_rs_seq = 0;
        }
        const auto rows = common_fit_measure(paths, &mp, &cp, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
        bool found = false;
        for (const auto &row : rows) {
            if (row.name != "Vulkan0" || row.kind != common_memory_breakdown_row::DEVICE) continue;
            const size_t weights = draft ? 0 : row.model; // same model for both contexts
            std::printf("%s model_bytes=%zu context_bytes=%zu compute_bytes=%zu\n",
                        draft ? "draft" : "target", weights, row.context, row.compute);
            combined += weights + row.context + row.compute;
            found = true;
        }
        if (!found) return 3;
    }
    std::printf("combined_bytes=%zu\n", combined);
}
