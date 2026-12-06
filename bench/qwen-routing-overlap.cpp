#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

constexpr int batch_size = 512;
constexpr int expert_count = 256;
constexpr std::array<int, 4> depths{16384, 32768, 77824, 131072};

struct sample {
    int depth = 0;
    int routing_layers = 0;
    int indexer_layers = 0;
    bool active = false;
    bool valid = true;
};

struct ids_matrix {
    int width;
    int height;
    std::vector<int32_t> data;
};

size_t tiled_union(const ids_matrix & ids, int q) {
    std::vector<int32_t> tile;
    tile.reserve(q * ids.width);
    size_t count = 0;
    for (int first = 0; first < ids.height; first += q) {
        const int last = std::min(first + q, ids.height);
        tile.assign(ids.data.begin() + first * ids.width, ids.data.begin() + last * ids.width);
        std::sort(tile.begin(), tile.end());
        count += std::unique(tile.begin(), tile.end()) - tile.begin();
    }
    return count;
}

// Count distinct pools by how many queries in the same group selected them.
std::vector<size_t> pool_membership(const ids_matrix & ids, int group_width) {
    std::vector<size_t> by_queries(group_width);
    std::vector<int32_t> tile;
    tile.reserve(group_width * ids.width);
    for (int first = 0; first < ids.height; first += group_width) {
        const int last = std::min(first + group_width, ids.height);
        tile.assign(ids.data.begin() + first * ids.width, ids.data.begin() + last * ids.width);
        std::sort(tile.begin(), tile.end());
        for (auto begin = tile.begin(); begin != tile.end();) {
            auto end = std::find_if(begin, tile.end(), [&](int32_t id) { return id != *begin; });
            ++by_queries[end - begin - 1];
            begin = end;
        }
    }
    return by_queries;
}

std::array<int, 5> routing_counts(const ids_matrix & ids) {
    std::array<int, expert_count> counts{};
    for (int32_t id : ids.data) {
        ++counts[id];
    }
    std::array<int, 5> totals{};
    for (int count : counts) {
        totals[0] += count != 0;
        totals[1] = std::max(totals[1], count);
        totals[2] += (count + 15) / 16;
        totals[3] += (count + 31) / 32;
        totals[4] += (count + 63) / 64;
    }
    return totals;
}

bool collect(ggml_tensor * t, bool ask, void * context) {
    auto & s = *static_cast<sample *>(context);
    const std::string_view name = ggml_get_name(t);
    const bool route = name.starts_with("ffn_moe_topk-");
    const bool pool = name.starts_with("indexer_top_k-");
    if (ask) {
        return s.active && (route || pool) && t->ne[1] == batch_size;
    }
    const int width = route ? 8 : 512;
    if (t->type != GGML_TYPE_I32 || t->ne[0] != width || t->ne[1] != batch_size ||
            t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) ||
            t->nb[1] < width * sizeof(int32_t) || (!route && (t->op != GGML_OP_TOP_K || !t->src[0]))) {
        std::fprintf(stderr, "Unexpected selection tensor: %s\n", t->name);
        s.valid = false;
        return false;
    }
    std::vector<unsigned char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    ids_matrix ids{width, batch_size, std::vector<int32_t>(width * batch_size)};
    const int64_t bound = route ? expert_count : t->src[0]->ne[0];
    for (int row = 0; row < batch_size; ++row) {
        auto * begin = ids.data.data() + row * width;
        std::memcpy(begin, bytes.data() + row * t->nb[1], width * sizeof(int32_t));
        std::sort(begin, begin + width);
        if (begin[0] < 0 || begin[width - 1] >= bound || std::adjacent_find(begin, begin + width) != begin + width) {
            std::fprintf(stderr, "Invalid selection IDs: %s\n", t->name);
            s.valid = false;
            return false;
        }
    }
    if (route) {
        const auto counts = routing_counts(ids);
        std::printf("route %d %s %zu %d %d %d %d %d\n", s.depth, t->name, ids.data.size(),
                    counts[0], counts[1], counts[2], counts[3], counts[4]);
        ++s.routing_layers;
    } else {
        std::printf("pool %d %s %lld %zu %zu %zu %zu\n", s.depth, t->name, static_cast<long long>(bound),
                    ids.data.size(), tiled_union(ids, 4), tiled_union(ids, 8), tiled_union(ids, 16));
        for (int group : {2, 4, 8}) {
            std::printf("membership %d %s %d", s.depth, t->name, group);
            for (size_t count : pool_membership(ids, group)) {
                std::printf(" %zu", count);
            }
            std::putchar('\n');
        }
        ++s.indexer_layers;
    }
    return true;
}

int measure(const common_params & p) {
    sample s;
    auto config = p;
    config.cb_eval = collect;
    config.cb_eval_user_data = &s;
    config.warmup = false;
    auto model = common_init_from_params(config);
    auto * ctx = model->context();
    if (!ctx || llama_n_ctx(ctx) != 176128) {
        return 2;
    }
    const auto * vocab = llama_model_get_vocab(model->model());
    auto tokens = common_tokenize(ctx, p.prompt, llama_vocab_get_add_bos(vocab), false);
    if (tokens.size() < static_cast<size_t>(depths.back())) {
        std::fprintf(stderr, "Provide at least %d tokens of text.\n", depths.back());
        return 2;
    }
    common_batch batch(ctx);
    for (int first = 0; first < depths.back(); first += batch_size) {
        s.depth = first + batch_size;
        s.active = std::find(depths.begin(), depths.end(), s.depth) != depths.end();
        s.routing_layers = s.indexer_layers = 0;
        batch.clear();
        for (int i = first; i < s.depth; ++i) {
            batch.add(tokens[i], i, 0, i == s.depth - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return 3;
        }
        if (s.active) {
            llama_synchronize(ctx);
            if (!s.valid || s.routing_layers == 0 || s.indexer_layers == 0) {
                std::fprintf(stderr, "Incomplete sample at %d tokens: %d routed layers, %d indexer layers\n",
                             s.depth, s.routing_layers, s.indexer_layers);
                return 3;
            }
        }
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
        const ids_matrix ids{2, 3, {0, 1, 0, 2, 1, 2}};
        return tiled_union(ids, 1) != 6 || tiled_union(ids, 2) != 5 || tiled_union(ids, 4) != 3 ||
            routing_counts(ids) != std::array<int, 5>{3, 2, 3, 3, 3} ||
            pool_membership(ids, 2) != std::vector<size_t>{4, 1} ||
            pool_membership(ids, 4) != std::vector<size_t>{0, 3, 0, 0};
    }
    common_init();
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_COMMON) || p.n_batch != batch_size || p.n_ubatch != batch_size) {
        return 1;
    }
    llama_backend_init();
    const int result = measure(p);
    llama_backend_free();
    return result;
}
