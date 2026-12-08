#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int batch_size = 896;
constexpr int context_size = 176128;
constexpr int capture_end = 146 * batch_size;
constexpr std::string_view attention_name = "fattn_qsa_rows-";
static_assert(std::endian::native == std::endian::little);

struct capture {
    explicit capture(const char * directory) : directory(directory) {}
    std::string directory;
    std::map<int, std::string> files;
    bool active = false;
    bool valid = true;
};

bool write_rows(capture & s, const ggml_tensor * t) {
    const std::string_view suffix = std::string_view(t->name).substr(attention_name.size());
    int layer = -1;
    const auto parsed = std::from_chars(suffix.data(), suffix.data() + suffix.size(), layer);
    if (parsed.ec != std::errc{} || parsed.ptr != suffix.data() + suffix.size() || layer < 0 || s.files.count(layer)) {
        return false;
    }
    const auto * q = t->src[0];
    const auto * k = t->src[1];
    const auto * v = t->src[2];
    const auto * rows = t->src[5];
    if (t->op != GGML_OP_FLASH_ATTN_QUERY_ROWS || !q || !k || !v || !rows || t->src[3] ||
            rows->op != GGML_OP_TOP_K_ROWS || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) ||
            rows->name != std::string("indexer_rows-") + std::to_string(layer) ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
            q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 || q->ne[1] != batch_size ||
            rows->ne[1] != batch_size || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || k->ne[2] < 1 || k->ne[2] > 4 ||
            q->ne[2] != 8 * k->ne[2] || k->ne[2] != v->ne[2] || k->ne[1] != v->ne[1] ||
            rows->ne[0] < 1 || rows->ne[0] > 2051 || k->ne[1] < capture_end || k->ne[1] > context_size) {
        return false;
    }
    int32_t row_bound;
    std::memcpy(&row_bound, rows->op_params, sizeof(row_bound));
    if (row_bound != k->ne[1]) {
        return false;
    }

    const int slots = int(rows->ne[0]);
    std::vector<int32_t> ids(size_t(slots) * batch_size);
    ggml_backend_tensor_get(rows, ids.data(), 0, ids.size() * sizeof(ids[0]));
    size_t visits = 0;
    for (int query = 0; query < batch_size; ++query) {
        int32_t prev = -1;
        bool pad = false;
        for (int i = 0; i < slots; ++i) {
            const int32_t id = ids[size_t(query) * slots + i];
            if (id == -1) {
                pad = true;
            } else if (pad || id <= prev || id >= row_bound) {
                return false;
            } else {
                prev = id;
                ++visits;
            }
        }
    }
    if (!visits) {
        return false;
    }

    const std::string path = s.directory + "/layer-" + std::to_string(layer) + ".rows";
    const std::string part = path + ".part";
    FILE * f = std::fopen(part.c_str(), "wbx");
    if (!f) {
        return false;
    }
    const bool written = std::fprintf(f, "QSA_ROWS_V1 %d %d %d %d %d\n", layer, batch_size, slots,
                                      row_bound, int(k->ne[2])) > 0 &&
                         std::fwrite(ids.data(), sizeof(ids[0]), ids.size(), f) == ids.size();
    if (std::fclose(f) != 0 || !written || std::rename(part.c_str(), path.c_str()) != 0) {
        std::remove(part.c_str());
        return false;
    }
    s.files.emplace(layer, path);
    std::fprintf(stderr, "Captured QSA layer=%d kv=%d queries=%d capacity=%d kv_heads=%d visits=%zu\n",
                 layer, row_bound, batch_size, slots, int(k->ne[2]), visits);
    return true;
}

bool collect(ggml_tensor * t, bool ask, void * data) {
    auto & s = *static_cast<capture *>(data);
    if (ask) {
        return s.active && std::string_view(t->name).starts_with(attention_name);
    }
    if (!write_rows(s, t)) {
        std::fprintf(stderr, "Could not capture rows consumed by %s.\n", t->name);
        s.valid = false;
    }
    return true;
}

int measure(common_params p, const char * directory) {
    capture s(directory);
    p.cb_eval = collect;
    p.cb_eval_user_data = &s;
    p.warmup = false;
    auto model = common_init_from_params(p);
    auto * ctx = model->context();
    if (!ctx || llama_n_ctx(ctx) != context_size) {
        return 2;
    }
    const auto * vocab = llama_model_get_vocab(model->model());
    const auto tokens = common_tokenize(ctx, p.prompt, llama_vocab_get_add_bos(vocab), false);
    if (tokens.size() < capture_end) {
        std::fprintf(stderr, "Provide at least %d tokens of text.\n", capture_end);
        return 2;
    }
    common_batch batch(ctx);
    for (int first = 0; first < capture_end; first += batch_size) {
        const int end = first + batch_size;
        s.active = end == capture_end;
        if (s.active) {
            llama_synchronize(ctx);
            std::fprintf(stderr, "Begin QSA capture: [%d,%d)\n", first, end);
        }
        batch.clear();
        for (int i = first; i < end; ++i) {
            batch.add(tokens[i], i, 0, i == end - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return 3;
        }
    }
    llama_synchronize(ctx);
    if (!s.valid || s.files.empty()) {
        return 3;
    }
    std::fprintf(stderr, "End QSA capture: layers=%zu\n", s.files.size());
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s CAPTURE_DIRECTORY LLAMA_OPTIONS...\n", argv[0]);
        return 1;
    }
    const char * directory = argv[1];
    argv[1] = argv[0];
    common_init();
    common_params p;
    if (!common_params_parse(argc - 1, argv + 1, p, LLAMA_EXAMPLE_COMMON) ||
            p.n_batch != batch_size || p.n_ubatch != batch_size) {
        return 1;
    }
    llama_backend_init();
    const int result = measure(p, directory);
    llama_backend_free();
    return result;
}
