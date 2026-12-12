// FLUNG 8B, one sequence per request.
#include "ternary.h"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flung {
constexpr int D = 3584, M = 9600, V = 151936, L = 34, T = 128, Heads = 56, Limit = 16384;
constexpr int Threads = 256;
constexpr float DefaultTemperature = .3f;

struct ContextOptions {
    bool sparse = false, q8 = false;
    bool recall = false, rebase = false, prune = false;
    float position_scale = 1, log_theta = 13.28771238f;

    ContextOptions() {
        const char *text = std::getenv("FLUNG_CONTEXT");
        if (!text) return;
        std::istringstream input(text);
        std::string option;
        bool scaled = false;
        while (std::getline(input, option, ',')) {
            if (option == "ring") sparse = true;
            else if (option == "q8") q8 = true;
            else if (option == "recall") recall = true;
            else if (option == "rebase") rebase = true;
            else if (option == "prune") prune = true;
            else if (!scaled && option == "linear4") {
                position_scale = .25f;
                scaled = true;
            } else if (!scaled && option == "ntk4") {
                log_theta += 2.f * 32 / 31;
                scaled = true;
            } else throw std::runtime_error("Invalid FLUNG_CONTEXT option: " + option);
        }
        if ((recall || rebase) && !(sparse && q8))
            throw std::runtime_error("Use ring,q8 for recall or rebase");
        if (prune && !sparse) throw std::runtime_error("Use ring for prune");
    }

    int limit() const { return sparse ? 176128 : Limit; }
};

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void check(rocblas_status e) {
    if (e != rocblas_status_success) throw std::runtime_error(rocblas_status_to_string(e));
}

// Accumulate reductions in FP32, even with half-precision inputs.
template<bool Max = false> __device__ float reduce(float x) {
    __shared__ float partial[Threads / 32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float y = __shfl_xor(x, i, 32);
        x = Max ? fmaxf(x, y) : x + y;
    }
    __syncthreads();
    if (tid % 32 == 0) partial[tid / 32] = x;
    __syncthreads();
    x = partial[tid % (Threads / 32)];
    for (int i = Threads / 64; i; i >>= 1) {
        float y = __shfl_xor(x, i, 32);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Store full group-4 blocks in the order used by wave().
__device__ int packed_index(int i, int width) {
    return ((i%width/16)*T + i/width)*16 + i%16;
}

// Combine the previous gated residual, layer normalization and next modulation.
// The residual can exceed 200,000 at layer 25. Store it in FP32.
__global__ void norm(float *x, H *out, const H *branch, const H *gate, const H *mod,
                     bool packed = false, const float *parts = nullptr) {
    int base = blockIdx.x * D + threadIdx.x;
    float r[D / Threads];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < D / Threads; ++j) {
        int i = base + j * Threads;
        H value;
        if (parts) {
            float total = parts[i];
            for (int p = 1; p < 4; ++p) total += parts[p*T*D+i];
            value = H(.5f * total);
        } else value = branch[i];
        float v = gate ? x[i] + float(value) * float(gate[i % D]) : float(value);
        r[j] = v;
        sum += v;
        x[i] = v;
    }
    float mean = reduce(sum) / D;
    float variance = 0;
    #pragma unroll
    for (float &v : r) { v -= mean; variance += v * v; }
    float inv = rsqrtf(reduce(variance) / D + 1e-6f);
    #pragma unroll
    for (int j = 0; j < D / Threads; ++j) {
        int i = base + j * Threads;
        float v = r[j] * inv;
        if (mod) v = (1.f + float(mod[D + i % D])) * v + float(mod[i % D]);
        out[packed ? packed_index(i,D) : i] = H(v);
    }
}

__global__ void swiglu(const H *x, H *y, bool packed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i + i / M * M;
    float a = x[j];
    y[packed ? packed_index(i,M) : i] = H(a / (1 + expf(-a)) * float(x[j+M]));
}

// One wave handles a complete head. Only clean blocks advance the cache cursor.
__global__ void prepare(const H *qkv, H *query, H *key, H *value, const H *scale,
                        int start, int position, int capacity, int count, const float *parts,
                        float position_scale, float log_theta) {
    auto load = [&](int i) {
        return parts ? H(.5f * (parts[i] + parts[i + T*3*D])) : qkv[i];
    };
    int h = blockIdx.x % Heads, r = blockIdx.x / Heads, lane = threadIdx.x;
    int base = r*3*D + h*64 + lane*2;
    int dst = (h * capacity + start + r)*64 + lane*2;
    float s, c;
    sincosf((position + r) * position_scale * exp2f(-log_theta * lane / 32), &s, &c);
    for (int j = 0; j < 2; ++j) {
        float a = load(base+j*D), b = load(base+j*D+1);
        float sq = a*a + b*b;
        for (int i = 16; i; i >>= 1) sq += __shfl_xor(sq, i, 32);
        float inv = rsqrtf(sq / 64 + 1e-6f);
        a *= inv * float(scale[j*64 + lane*2]);
        b *= inv * float(scale[j*64 + lane*2 + 1]);
        H *pair = j ? key + dst : query + (h * count + r)*64 + lane*2;
        pair[0] = H(c*a - s*b);
        pair[1] = H(s*a + c*b);
    }
    value[dst] = load(base+2*D);
    value[dst+1] = load(base+2*D+1);
}

// Keep up to four scores per thread in registers through both reductions.
template<int Count> __global__ void short_softmax(H *scores, int n) {
    H *row = scores + blockIdx.x*n;
    float a[Count], mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        int i = threadIdx.x + j*Threads;
        a[j] = i < n ? float(row[i]) : -INFINITY;
        mx = fmaxf(mx, a[j]);
    }
    mx = reduce<true>(mx);
    float sum = 0;
    #pragma unroll
    for (float &v : a) {
        v = expf(v - mx);
        sum += v;
    }
    float inv = 1.f / reduce(sum);
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        int i = threadIdx.x + j*Threads;
        if (i < n) row[i] = H(a[j] * inv);
    }
}

__global__ void softmax(H *scores, int n) {
    H *row = scores + blockIdx.x*n;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += Threads) mx = fmaxf(mx, row[i]);
    mx = reduce<true>(mx);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += Threads) sum += expf(float(row[i]) - mx);
    float inv = 1.f / reduce(sum);
    for (int i = threadIdx.x; i < n; i += Threads) row[i] = H(expf(float(row[i]) - mx) * inv);
}

__global__ void transpose_heads(const H *x, H *out, int count, bool packed) {
    int i = blockIdx.x * Threads + threadIdx.x;
    out[packed ? packed_index(i,D) : i] = x[((i % D / 64) * count + i / D)*64 + i % 64];
}

__device__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Fresh arrival noise and independent backtrack noise add as Gaussians.
// The result at time s has mean (1-s) * hint and standard deviation s.
__global__ void state(H *out, const H *embedding, const H *hint, const int *ids,
                      float sigma, uint32_t seed) {
    int i = blockIdx.x * Threads + threadIdx.x;
    int j = i + i/D*D;
    float h = ids ? float(embedding[ids[i/D]*D + i%D]) : float(hint[i]);
    float v = h;
    if (!ids) {
        seed = hash32(seed);
        float u = (hash32(2*i + seed) + 1.f) * 0x1p-32f;
        float t = hash32(2*i+1 + seed) * (6.28318530718f * 0x1p-32f);
        v = (1 - sigma)*h + sigma*sqrtf(-2*logf(u))*cosf(t);
    }
    out[j] = H(v);
    out[j+D] = H(h);
}

__global__ void bias(H *x, const H *b, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] += b[i % width];
}

// Count entries in the preceding vocabulary stripes, first within each wave,
// then across the eight waves. Both scans use integer counts.
__device__ int preceding(int n, int *totals) {
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    int sum = n;
    for (int d = 1; d < 32; d *= 2) {
        int v = __shfl_up(sum, d, 32);
        if (lane >= d) sum += v;
    }
    if (lane == 31) totals[wave] = sum;
    __syncthreads();
    int prefix = sum - n;
    for (int i = 0; i < wave; ++i) prefix += totals[i];
    return prefix;
}

// Find the 90% nucleus by radix selection over the ordered half logits.
// Compact the selected ids for a sparse expectation over the embedding table.
template<bool Default>
__global__ void nucleus(const H *logits, int *ids, int *indices, float *mass, int *count, float temperature) {
    if constexpr (Default) temperature = DefaultTemperature;
    int r = blockIdx.x, t = threadIdx.x;
    const H *x = logits + r*V;
    float maxval = -INFINITY;
    int best = V;
    #pragma unroll 8
    for (int i = t; i < V; i += Threads) {
        if (float(x[i]) > maxval) { maxval = x[i]; best = i; }
    }
    float mx = reduce<true>(maxval);
    int top = int(-reduce<true>(maxval == mx ? -float(best) : -float(V)));
    if (t == 0) ids[r] = top;
    float sum = 0;
    #pragma unroll 8
    for (int i = t; i < V; i += Threads) sum += expf((float(x[i]) - mx) / temperature);
    float goal = .9f * reduce(sum);
    if (!isfinite(goal) || !isfinite(mx)) {
        if (!t) { count[r] = 0; ids[r] = -1; }
        return;
    }
    if (goal <= 1.f) {
        if (!t) { count[r] = 1; indices[r*V] = top; mass[r*V] = 1; }
        return;
    }
    // Fixed point makes the histogram independent of the order of the adds.
    // All V weights are at most one, so even a single bin fits in 62 bits.
    using Mass = unsigned long long;
    constexpr float unit = 0x1p44f;
    __shared__ Mass hist[256], need;
    __shared__ int cut, used;
    if (!t) { need = Mass(goal * unit); cut = 0; }
    __syncthreads();
    for (int shift = 8; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        #pragma unroll 4
        for (int i = t; i < V; i += Threads) {
            unsigned bits = __builtin_bit_cast(uint16_t, x[i]);
            unsigned key = bits ^ ((bits & 32768) ? 65535 : 32768);
            if ((key >> (shift+8)) == (unsigned(cut) >> (shift+8))) {
                float p = expf((float(x[i]) - mx) / temperature);
                if (p >= 0.5f / unit) atomicAdd(hist + ((key >> shift) & 255), Mass(p*unit + .5f));
            }
        }
        __syncthreads();
        if (!t) {
            int j = 255;
            while (j > 0 && need > hist[j]) { need -= hist[j]; --j; }
            cut |= j << shift;
        }
        __syncthreads();
    }
    // Break ties at the cutoff by ascending vocabulary index.
    __shared__ int ties[Threads/32], offsets[Threads/32];
    int bits = cut ^ ((cut & 32768) ? 32768 : 65535);
    float threshold = __builtin_bit_cast(H, uint16_t(bits));
    float edge = expf((threshold - mx) / temperature);
    int keep = max(1, int(ceilf(float(need) / (unit * fmaxf(edge, 1e-30f)))));
    constexpr int stripe = (V + Threads - 1) / Threads;
    int start = t*stripe, end = min(start + stripe, V);
    int equal = 0, above = 0;
    static_assert(stripe % 2 == 0 && V % 2 == 0);
    auto pairs = reinterpret_cast<const H2 *>(x);
    #pragma unroll 8
    for (int i = start/2; i < end/2; ++i) {
        H2 pair = pairs[i];
        for (int j = 0; j < 2; ++j) {
            equal += float(pair[j]) == threshold;
            above += float(pair[j]) > threshold;
        }
    }
    int rank = preceding(equal, ties);
    int size = above + min(equal, max(0, keep-rank));
    int offset = preceding(size, offsets);
    if (t == Threads-1) used = offset + size;
    sum = 0;
    int next = r*V + offset;
    if (!size) end = start;
    #pragma unroll 4
    for (int i = start/2; i < end/2; ++i) {
        H2 pair = pairs[i];
        for (int j = 0; j < 2; ++j) {
            float v = pair[j];
            if (v > threshold || (v == threshold && rank++ < keep)) {
                indices[next] = 2*i+j;
                float p = expf((v - mx) / temperature);
                sum += p;
                mass[next++] = p;
            }
        }
    }
    float total = reduce(sum);
    __syncthreads();
    if (!t) count[r] = used;
    for (int i = t; i < used; i += Threads) mass[r*V+i] /= total;
}

__global__ void expectation(const H *embed, H *hint, const int *indices, const float *mass,
                            const int *count) {
    int i = blockIdx.x * Threads + threadIdx.x, r = i / D;
    float v = 0;
    for (int j = r*V; j < r*V + count[r]; ++j)
        v += mass[j] * float(embed[indices[j]*D + i%D]);
    hint[i] = H(v);
}

template<class A> struct Buffer {
    A *data = nullptr;
    explicit Buffer(size_t n) {
        if (!n) return;
        size_t free, total;
        check(hipMemGetInfo(&free, &total));
        if (free < n * sizeof(A) + (640ul << 20)) throw std::runtime_error("Insufficient GPU memory");
        check(hipMalloc(&data, n * sizeof(A)));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { (void)hipFree(data); }
    operator A *() const { return data; }
};

struct Reader {
    std::ifstream file;
    int steps, planes;
    bool small_groups;
    size_t bytes, cursor = 0;
    char *base = nullptr;
    Buffer<int> overflow{1};

    explicit Reader(const char *path) : file(path, std::ios::binary | std::ios::ate) {
        if (!file) throw std::runtime_error("Cannot open model");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        auto length = file.tellg();
        file.seekg(0);
        char magic[8];
        file.read(magic, 8);
        file.read(reinterpret_cast<char *>(&steps), 4);
        file.read(reinterpret_cast<char *>(&planes), 4);
        small_groups = !std::memcmp(magic, "FLUNG04", 8);
        if ((small_groups ? planes != 1 : std::memcmp(magic, "FLUNG01", 8) != 0)
            || (steps != 16 && steps != 32 && steps != 64)
            || (planes != 1 && planes != 2)) throw std::runtime_error("Invalid model header");
        size_t group_bytes = small_groups ? 12 : 6*planes;
        size_t layer = (6ul * D * (steps+1) + 128) * 2 + (4ul*D + 3ul*M)*D/16*group_bytes;
        bytes = L*layer + (2ul*D*D + D + 2ul*V*D + V)*2;
        if (size_t(length) != bytes + 16) throw std::runtime_error("Incorrect model size");
    }
    void upload(char *target) {
        base = target;
        if (small_groups) check(hipMemset(overflow, 0, sizeof(int)));
        std::vector<char> page(16 << 20);
        for (size_t offset = 0; offset < bytes; offset += page.size()) {
            size_t n = std::min(bytes-offset, page.size());
            file.read(page.data(), n);
            check(hipMemcpy(target+offset, page.data(), n, hipMemcpyHostToDevice));
        }
    }
    template<class A = H> const A *take(size_t n) {
        const A *p = reinterpret_cast<const A *>(base + cursor);
        cursor += n * sizeof(A);
        if (cursor > bytes) throw std::runtime_error("Invalid tensor extent");
        return p;
    }
    Matrix matrix(int n, int k) {
        Matrix w{};
        for (int i = 0; i < planes; ++i) {
            w.word[i] = take<uint32_t>(n*k/16);
            w.scale[i] = take(n*k/(small_groups ? 4 : 16));
            if (small_groups)
                recode<<<n*k/16/256, 256>>>(const_cast<uint32_t *>(w.word[i]), w.scale[i], overflow);
        }
        return w;
    }
};

struct Layer {
    const H *attn, *mlp, *scale;
    Matrix qkv, proj, up, down;
};

// Store one scale per token and head. Quantize keys after rotation.
struct Q8Head {
    int8_t data[64];
    float scale;
};

__global__ void compress(const H *src, Q8Head *dst, int start, int capacity) {
    int index = blockIdx.y*capacity + start + blockIdx.x;
    int lane = threadIdx.x;
    float a = src[index*64 + lane*2], b = src[index*64 + lane*2+1];
    float peak = fmaxf(fabsf(a), fabsf(b));
    for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    float inv = peak ? 127.f / peak : 0;
    if (!lane) dst[index].scale = peak / 127.f;
    dst[index].data[lane*2] = int8_t(roundf(a * inv));
    dst[index].data[lane*2+1] = int8_t(roundf(b * inv));
}

__global__ void expand(const Q8Head *src, H *dst, int capacity) {
    int index = blockIdx.y*capacity + blockIdx.x;
    int lane = threadIdx.x;
    float scale = src[index].scale;
    dst[index*64 + lane*2] = H(scale * src[index].data[lane*2]);
    dst[index*64 + lane*2+1] = H(scale * src[index].data[lane*2+1]);
}

// Denoise shorter reply blocks without changing the prompt grid.
int reply_block(std::istream &in, bool sparse) {
    in >> std::ws;
    if (in.peek() != ':') return T;
    if (sparse) throw std::runtime_error("Use dense attention for short reply blocks");
    std::string field;
    in >> field;
    if (field == ":64") return 64;
    if (field == ":32") return 32;
    throw std::runtime_error("Expected :32 or :64 after the seed");
}

// Apply the temperature to the estimate of the clean embedding at each step.
float read_temperature(std::istream &in) {
    in >> std::ws;
    if (in.peek() != '^') return DefaultTemperature;
    std::string field;
    in >> field;
    const char *end = field.data()+field.size();
    float value;
    auto parsed = std::from_chars(field.data()+1, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !(value >= .05f && value <= 1.f))
        throw std::runtime_error("Expected ^ followed by a temperature from 0.05 to 1");
    return value;
}

// An optional @offset after the seed selects the first token of the saved span.
int read_offset(std::istream &in, bool recall) {
    in >> std::ws;
    if (in.peek() != '@') return -1;
    if (!recall) throw std::runtime_error("Use recall for an explicit offset");
    std::string field;
    in >> field;
    const char *end = field.data()+field.size();
    int offset;
    auto parsed = std::from_chars(field.data()+1, end, offset);
    if (parsed.ec != std::errc{} || parsed.ptr != end || offset < 1)
        throw std::runtime_error("Expected @ followed by a positive token offset");
    return offset;
}

// Rank complete blocks by the distinct tokens shared with the last 20 prompt IDs.
// Skip the blocks that are still visible during the final prompt block.
int recall_start(const std::vector<int> &prompt, int first, int recent) {
    int length = int(prompt.size());
    if (length <= first + recent) return -1;
    int blocks = (length-first)/T - 1;
    std::vector<double> score(blocks);
    std::vector<int> anchor(blocks), frequency(blocks, blocks+1);
    std::vector<int> hits;
    for (auto q = prompt.end()-20; q != prompt.end(); ++q) {
        if (std::find(q+1, prompt.end(), *q) != prompt.end()) continue;
        hits.clear();
        for (int i = 0; i < blocks; ++i) {
            auto begin = prompt.begin() + first + i*T;
            if (std::find(begin, begin+T, *q) != begin+T) hits.push_back(i);
        }
        if (hits.empty()) continue;
        double weight = std::log((blocks+1.) / hits.size());
        for (int i : hits) {
            score[i] += weight;
            if (int(hits.size()) < frequency[i]) {
                frequency[i] = int(hits.size());
                anchor[i] = *q;
            }
        }
    }
    auto best = std::max_element(score.begin(), score.end());
    int block = int(best-score.begin());
    int start = first + block*T;
    if (*best == 0 || start >= length-recent) return -1;
    // Center on the rarest match so a fact can cross a block boundary.
    auto begin = prompt.begin()+start;
    int center = int(std::find(begin, begin+T, anchor[block])-prompt.begin());
    return std::clamp(center-T/2, first, length-recent-T);
}

// Move keys by a relative RoPE rotation. Values have no position component.
__global__ void shift_keys(H *key, int capacity, int offset, int delta,
                           float position_scale, float log_theta) {
    int lane = threadIdx.x;
    int index = (blockIdx.y*capacity + offset + blockIdx.x)*64 + 2*lane;
    float a = key[index], b = key[index+1], s, c;
    sincosf(delta * position_scale * exp2f(-log_theta * lane / 32), &s, &c);
    key[index] = H(c*a - s*b);
    key[index+1] = H(s*a + c*b);
}

struct Cache {
    static constexpr int Recent = 7*T;
    int pad, first, capacity;
    Buffer<H> kv, scores;
    Buffer<Q8Head> packed;
    int saved = -1;

    Cache(int prompt, int budget, const ContextOptions &options) :
        pad((T-prompt%T)%T), first(T-pad),
        capacity(options.sparse ? std::min(first+Recent, prompt+budget) : prompt+budget),
        kv(2ul*(options.q8 ? 1 : L)*capacity*D), scores(Heads*T*capacity),
        packed(options.q8 ? 2ul*L*capacity*Heads : 0) {}

    // Keep the first block. Reuse the same slots for every step of a noisy block.
    int slot(int start) const {
        return start < capacity ? start : first + (start-first)%Recent;
    }

    // A block can affect the next six blocks through one attention layer.
    // Keep every layer of the first block, the saved span and the final ring.
    int prefill_depth(int start, int length) const {
        if (start == 0) return L;
        int distance = length - Recent - start;
        if (start < saved + T && saved >= 0) {
            int block = first + (saved - first) / T * T;
            distance = std::min(distance, block - start);
        }
        if (distance <= 0) return L;
        constexpr int reach = Recent - T;
        return std::max(0, L - (distance + reach - 1) / reach);
    }
    void roundtrip(H *key, int layer, int offset, int m, int n) {
        Q8Head *store = packed.data + 2ul*layer*capacity*Heads;
        compress<<<dim3(m, 2*Heads), 32>>>(key, store, offset, capacity);
        if (n) expand<<<dim3(n, 2*Heads), 32>>>(store, key, capacity);
    }

    // Copy all layers and both K and V as rows of heads. The spare block is
    // outside the attention window until the last prompt block.
    void copy_block(Q8Head *dst, int to, const Q8Head *src, int from, int count) {
        check(hipMemcpy2DAsync(dst, to*sizeof(Q8Head), src, from*sizeof(Q8Head),
                               count*sizeof(Q8Head), 2*L*Heads, hipMemcpyDeviceToDevice));
    }

    void save_overlap(Q8Head *spare, int start, int m) {
        int begin = std::max(start, saved), end = std::min(start+m, saved+T);
        if (begin < end)
            copy_block(spare+(begin-saved), T, packed.data+slot(begin), capacity, end-begin);
    }

    void rephase(H *key, int length, const ContextOptions &options) const {
        int oldest = length-Recent;
        shift_keys<<<dim3(first, Heads), 32>>>(key, capacity, 0, oldest-first,
                                               options.position_scale, options.log_theta);
        if (saved >= 0) {
            int target = oldest+T;
            shift_keys<<<dim3(T, Heads), 32>>>(key, capacity, slot(target), target-saved,
                                               options.position_scale, options.log_theta);
        }
    }
};

// Sample step three of full blocks near the start of the sequence.
struct StepProfile {
    enum Stage { input, qkv, attention, proj, up, down, other, head, sample, hint, stages };
    static constexpr int limit = 7*L + 8;
    hipEvent_t events[limit]{};
    double ms[stages]{};
    int used = 0;
    Stage tags[limit];
    bool active = false;

    void start() {
        if (!events[0]) for (auto &e : events) check(hipEventCreate(&e));
        active = true;
        used = 0;
        check(hipEventRecord(events[0]));
    }
    void mark(Stage stage) {
        if (!active) return;
        if (++used >= limit) throw std::runtime_error("Too many profile intervals");
        tags[used] = stage;
        check(hipEventRecord(events[used]));
    }
    void report() {
        active = false;
        check(hipEventSynchronize(events[used]));
        std::fill_n(ms, stages, 0.0);
        for (int i = 1; i <= used; ++i) {
            float elapsed;
            check(hipEventElapsedTime(&elapsed, events[i-1], events[i]));
            ms[tags[i]] += elapsed;
        }
        std::fprintf(stderr, "step_ms input=%.3f qkv=%.3f attention=%.3f proj=%.3f up=%.3f down=%.3f "
                     "other=%.3f head=%.3f sample=%.3f hint=%.3f\n", ms[input], ms[qkv], ms[attention],
                     ms[proj], ms[up], ms[down], ms[other], ms[head], ms[sample], ms[hint]);
    }
    ~StepProfile() { for (auto e : events) if (e) (void)hipEventDestroy(e); }
};

struct Engine {
    ContextOptions options;
    float temperature = DefaultTemperature;
    Buffer<char> weights;
    Layer layers[L];
    const H *input, *in_bias, *output, *out_bias, *embed;
    int steps, planes;
    bool small_groups;
    rocblas_handle handle;
    Buffer<float> x{T*D};
    Buffer<H> y{T*D}, branch{T*D}, wide{T*2*M}, inner{T*M};
    Buffer<H16> packed{T*M/16};
    // Four QKV splits at 96 rows need more scratch than two at 128.
    Buffer<float> parts{4*96*3*D};
    const char *trace = std::getenv("FLUNG_TRACE");
    StepProfile profile;
    bool profiling = std::getenv("FLUNG_PROFILE") != nullptr;
    Buffer<H> query{T*D}, context{T*D}, hint{T*D}, logits{T*V};
    Buffer<int> ids{T}, indices{T*V}, counts{T};
    Buffer<float> mass{T*V};

    explicit Engine(Reader &r) : weights(r.bytes), steps(r.steps), planes(r.planes) {
        small_groups = r.small_groups;
        r.upload(weights);
        for (Layer &l : layers) {
            l.attn = r.take((steps+1)*3*D);
            l.mlp = r.take((steps+1)*3*D);
            l.scale = r.take(128);
            l.qkv = r.matrix(3*D, D);
            l.proj = r.matrix(D, D);
            l.up = r.matrix(2*M, D);
            l.down = r.matrix(D, M);
        }
        input = r.take(2*D*D);
        in_bias = r.take(D);
        output = r.take(V*D);
        out_bias = r.take(V);
        embed = r.take(V*D);
        if (r.cursor != r.bytes) throw std::runtime_error("Unused model data");
        if (small_groups) {
            int status;
            check(hipMemcpy(&status, r.overflow, sizeof(int), hipMemcpyDeviceToHost));
            if (status) throw std::runtime_error("Group-4 scale too large to double in FP16");
        }
        check(rocblas_create_handle(&handle));
    }
    ~Engine() { rocblas_destroy_handle(handle); }

    static constexpr auto half = rocblas_datatype_f16_r;
    static constexpr auto fp32 = rocblas_datatype_f32_r;
    static constexpr auto trans = rocblas_operation_transpose;
    static constexpr auto plain = rocblas_operation_none;

    void dense(int m, int n, int k, const H *src, const H *w, const H *b, H *dst) {
        float one = 1, zero = 0;
        check(rocblas_gemm_ex(handle, trans, plain, n, m, k, &one, w, half, k, src, half, k,
              &zero, dst, half, n, dst, half, n, fp32, rocblas_gemm_algo_standard, 0, 0));
        bias<<<m*n/128, 128>>>(dst, b, n);
    }

    void attend(Cache &cache, H *key, H *value, int m, int n) {
        float one = 1, zero = 0, inv = .125f;
        int stride = cache.capacity*64;
        H *s = cache.scores;
        check(rocblas_gemm_strided_batched_ex(handle, trans, plain, n, m, 64, &inv,
            key, half, 64, stride, query.data, half, 64, m*64, &zero,
            s, half, n, m*n, s, half, n, m*n, Heads, fp32, rocblas_gemm_algo_standard, 0, 0));
        if (n <= 2*Threads) short_softmax<2><<<Heads*m, Threads>>>(s, n);
        else if (n <= 4*Threads) short_softmax<4><<<Heads*m, Threads>>>(s, n);
        else softmax<<<Heads*m, Threads>>>(s, n);
        check(rocblas_gemm_strided_batched_ex(handle, plain, plain, 64, m, n, &one,
            value, half, 64, stride, s, half, n, m*n, &zero, context.data, half, 64, m*64,
            context.data, half, 64, m*64, Heads, fp32, rocblas_gemm_algo_standard, 0, 0));
        transpose_heads<<<m*D/Threads, Threads>>>(context.data, y.data, m, small_groups && m == T);
    }

    // Pad the inputs to a multiple of 32. Ignore outputs beyond the block.
    template<int Height> void partial(const H *src, Matrix w, H *dst, int n, int k) {
        constexpr int m = Height, Rows = Height/16;
        constexpr int Cols = Height == 32 ? 1 : 2;
        if (n == D) project_tile<8,Rows,2>(src, w, dst, m, n, k, packed.data, parts.data);
        else if (n == 3*D) project_tile<4,Rows,2>(src, w, dst, m, n, k, packed.data, parts.data);
        else project_tile<1,Rows,Cols>(src, w, dst, m, n, k, packed.data, nullptr);
    }

    template<int P> void project(const H *src, Matrix w, H *dst, int m, int n, int k) {
        if constexpr (P == 4) {
            if (m == T) {
                auto tile = reinterpret_cast<const H16 *>(src);
                if (n == D) project_packed<4,4,2,false>(tile, w, dst, T, n, k, parts);
                else if (n == 3*D) project_packed<2,4,2,false>(tile, w, dst, T, n, k, parts);
                else project_packed<1>(tile, w, dst, T, n, k, nullptr);
                return;
            }
            if (m <= 32) return partial<32>(src, w, dst, n, k);
            if (m <= 64) return partial<64>(src, w, dst, n, k);
            if (m <= 96) return partial<96>(src, w, dst, n, k);
            if (n == D) project_tile<4>(src, w, dst, T, n, k, packed.data, parts.data);
            else if (n == 3*D) project_tile<2>(src, w, dst, T, n, k, packed.data, parts.data);
            else project_tile<1>(src, w, dst, T, n, k, packed.data, nullptr);
            return;
        }
        if (m <= 32) launch<P,2,4>(src, w, dst, m, n, k);
        else if (n == D || m <= 64) launch<P,4,4>(src, w, dst, m, n, k);
        else launch<P>(src, w, dst, m, n, k);
    }
    template<int P> void forward(Cache &cache, int start, int m, int step, uint32_t seed,
                                 int rebase_length = 0, int depth = L) {
        if (profiling && step == 3 && m == T && start < T*2) profile.start();
        float dt = .99f / steps;
        float sigma = 1 - (1 - 5*dt) * (step-1)*dt;
        state<<<m*D/Threads, Threads>>>(wide.data, embed, hint.data, step ? nullptr : ids.data, sigma, seed);
        dense(m, D, 2*D, wide, input, in_bias, branch);
        profile.mark(StepProfile::input);
        const H *gate = nullptr;
        bool full = P == 4 && m == T;
        const float *partial_branch = full ? parts.data : nullptr;
        int offset = cache.slot(start), width = std::min(start+m, cache.capacity);
        for (int i = 0; i < L; ++i) {
            const Layer &l = layers[i];
            const H *a = l.attn + step*3*D, *b = l.mlp + step*3*D;
            norm<<<m, Threads>>>(x.data, y.data, branch.data, gate, a, full, gate ? partial_branch : nullptr);
            profile.mark(StepProfile::other);
            project<P>(y, l.qkv, wide, m, 3*D, D);
            profile.mark(StepProfile::qkv);
            H *key = cache.kv.data + (options.q8 ? 0 : 2ul*i*cache.capacity*D);
            H *value = key + cache.capacity*D;
            prepare<<<m*Heads, 32>>>(wide.data, query.data, key, value, l.scale,
                                     offset, start+cache.pad, cache.capacity, m, full ? parts.data : nullptr,
                                     options.position_scale, options.log_theta);
            bool done = !step && i + 1 == depth;
            if (options.q8) cache.roundtrip(key, i, offset, m, done ? 0 : width);
            if (done) return;
            if (rebase_length) cache.rephase(key, rebase_length, options);
            attend(cache, key, value, m, width);
            profile.mark(StepProfile::attention);
            project<P>(y, l.proj, branch, m, D, D);
            profile.mark(StepProfile::proj);
            norm<<<m, Threads>>>(x.data, y.data, branch.data, a+2*D, b, full, partial_branch);
            profile.mark(StepProfile::other);
            project<P>(y, l.up, wide, m, 2*M, D);
            profile.mark(StepProfile::up);
            swiglu<<<m*M/128, 128>>>(wide.data, inner.data, full);
            project<P>(inner, l.down, branch, m, D, M);
            profile.mark(StepProfile::down);
            gate = b+2*D;
        }
        norm<<<m, Threads>>>(x.data, y.data, branch.data, gate, nullptr, false, partial_branch);
        norm<<<m, Threads>>>(x.data, branch.data, y.data, nullptr, nullptr);
        dense(m, V, D, branch, output, out_bias, logits);
        profile.mark(StepProfile::head);
        if (temperature == DefaultTemperature)
            nucleus<true><<<m, Threads>>>(logits.data, ids.data, indices.data, mass.data, counts.data, temperature);
        else
            nucleus<false><<<m, Threads>>>(logits.data, ids.data, indices.data, mass.data, counts.data, temperature);
        profile.mark(StepProfile::sample);
        expectation<<<m*D/Threads, Threads>>>(embed, hint.data, indices.data, mass.data, counts.data);
        if (profile.active) {
            profile.mark(StepProfile::hint);
            profile.report();
        }
        if (trace) {
            std::vector<H> host(m*V);
            check(hipMemcpy(host.data(), logits, m*V*sizeof(H), hipMemcpyDeviceToHost));
            std::ofstream file(trace, std::ios::binary);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.write(reinterpret_cast<const char *>(host.data()), m*V*sizeof(H));
            check(hipMemcpy(host.data(), hint, m*D*sizeof(H), hipMemcpyDeviceToHost));
            file.write(reinterpret_cast<const char *>(host.data()), m*D*sizeof(H));
            file.close();
            trace = nullptr;
        }
    }

    using Clock = std::chrono::steady_clock;
    static Clock::time_point sync() {
        check(hipGetLastError());
        check(hipDeviceSynchronize());
        return Clock::now();
    }

    template<int P> void generate(const std::vector<int> &prompt, int budget, uint32_t seed,
                                  int offset, int block) {
        int length = int(prompt.size());
        Cache cache(length, budget, options);
        auto begin = sync();
        if (offset >= 0) {
            if (offset < cache.first || offset > length-Cache::Recent-T)
                throw std::runtime_error("The recall span must fit between the first and recent blocks");
            cache.saved = offset;
        } else if (options.recall) {
            cache.saved = recall_start(prompt, cache.first, Cache::Recent);
        }
        Buffer<Q8Head> spare(cache.saved < 0 ? 0 : 2ul*L*Heads*T);
        int rebase = options.rebase && length > cache.first+Cache::Recent ? length : 0;
        if (options.recall || options.rebase)
            std::fprintf(stderr, "recall_start=%d rebase_length=%d\n", cache.saved, rebase);
        for (int start = 0; start < length;) {
            int m = start == 0 ? T-cache.pad : T;
            int depth = options.prune ? cache.prefill_depth(start, length) : L;
            if (!depth) {
                start += m;
                continue;
            }
            check(hipMemcpy(ids, prompt.data()+start, m*sizeof(int), hipMemcpyHostToDevice));
            bool last = start+m == length;
            if (last && cache.saved >= 0) {
                int target = cache.slot(length-Cache::Recent+T);
                cache.copy_block(cache.packed.data+target, cache.capacity, spare.data, T, T);
            }
            forward<P>(cache, start, m, 0, 0, last ? rebase : 0, depth);
            if (cache.saved >= 0) cache.save_overlap(spare.data, start, m);
            start += m;
        }
        auto ready = sync();
        std::vector<int> reply;
        const char *watch = std::getenv("FLUNG_STEPS");
        bool show_steps = watch && std::strcmp(watch, "1") == 0;
        int calls = 0, evaluated = 0;
        for (int pos = 0; pos < budget; pos += block) {
            int m = std::min(block, budget-pos);
            std::array<int, T> prev{}, current{};
            check(hipMemsetAsync(hint, 0, m*D*sizeof(H)));
            int unchanged = 0;
            for (int step = 1; step <= steps; ++step) {
                forward<P>(cache, length+pos, m, step, seed, rebase);
                seed += 2*T*D;
                ++calls;
                check(hipGetLastError());
                check(hipMemcpy(current.data(), ids, m*sizeof(int), hipMemcpyDeviceToHost));
                if (*std::min_element(current.begin(), current.begin()+m) < 0)
                    throw std::runtime_error("Nonfinite logits");
                if (show_steps) {
                    std::cout << "step " << pos << ' ' << step;
                    for (int i = 0; i < m; ++i) std::cout << ' ' << current[i];
                    std::cout << std::endl;
                }
                unchanged = step > 1 && prev == current ? unchanged+1 : 0;
                if (unchanged >= 4) break;
                prev = current;
            }
            evaluated += m;
            auto end = std::find(current.begin(), current.begin()+m, 151645);
            reply.insert(reply.end(), current.begin(), end);
            if (end != current.begin()+m || evaluated == budget) break;
            forward<P>(cache, length+pos, m, 0, 0, rebase);
            // The next reply block overwrites the retrieved block in the ring.
            cache.saved = -1;
        }
        auto done = sync();
        double pre = std::chrono::duration<double>(ready-begin).count();
        double gen = std::chrono::duration<double>(done-ready).count();
        std::fprintf(stderr, "layout=%d prompt=%d prefill_ms=%.2f prompt/s=%.2f calls=%d "
                     "decode_ms=%.2f positions=%d positions/s=%.2f reply=%zu reply/s=%.2f\n",
                     P, length, pre*1000, length/pre, calls, gen*1000, evaluated, evaluated/gen,
                     reply.size(), reply.size()/gen);
        for (int id : reply) std::cout << id << ' ';
        std::cout << std::endl;
    }

    void request(const std::string &line) {
        std::istringstream in(line);
        int p, budget, token;
        uint32_t seed;
        if (!(in >> p >> budget >> seed) || p < 1 || p > planes || budget < 1 || budget >= options.limit())
            throw std::runtime_error("Expected plane count, token budget and seed");
        int block = reply_block(in, options.sparse);
        int offset = read_offset(in, options.recall);
        temperature = read_temperature(in);
        std::vector<int> prompt;
        while (in >> std::ws && !in.eof()) {
            if (!(in >> token) || token < 0 || token >= V || prompt.size() >= size_t(options.limit()-budget))
                throw std::runtime_error("Invalid token or context length");
            prompt.push_back(token);
        }
        if (prompt.empty()) throw std::runtime_error("Empty prompt");
        if (small_groups) generate<4>(prompt, budget, seed, offset, block);
        else if (p == 1) generate<1>(prompt, budget, seed, offset, block);
        else generate<2>(prompt, budget, seed, offset, block);
    }
};
} // namespace flung

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("Usage: flung model.bin requests.txt");
    flung::Reader reader(argv[1]);
    flung::Engine engine(reader);
    std::ifstream requests(argv[2]);
    if (!requests) throw std::runtime_error("Cannot open requests");
    std::string line;
    while (std::getline(requests, line)) engine.request(line);
    if (requests.bad()) throw std::runtime_error("Error reading requests");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
