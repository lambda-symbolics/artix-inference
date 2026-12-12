#include "ternary.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace flung;

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template<class T> T *copy(const std::vector<T> &host) {
    T *gpu;
    check(hipMalloc(&gpu, host.size() * sizeof(T)));
    check(hipMemcpy(gpu, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return gpu;
}

// Compare sign selection and a single scale per group against WMMA.
// Each lane reuses the same 16 trits across eight tokens.
__global__ void signed_sum(const H16 *x, Matrix w, H *y, int n, int k) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int base = blockIdx.y * 8;
    float accum[8] = {};
    for (int g = 0; g < k/16; ++g) {
        int p = g*n + col;
        uint32_t bits = w.word[0][p];
        H4 scales = reinterpret_cast<const H4 *>(w.scale[0])[p];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            H16 v = x[(base+i)*(k/16)+g];
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                float total = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int a = group*4+j;
                    int code = (bits >> ((a/2)*2 + (a%2)*16)) & 3;
                    float value = v[a];
                    total += code == 1 ? 0.f : (code == 2 ? value : -value);
                }
                accum[i] += total * float(scales[group]);
            }
        }
    }
    for (int i = 0; i < 8; ++i) y[(base+i)*n+col] = H(accum[i]);
}

// Split = 0 selects the shared tile, -1 selects direct signed additions.
template<int P, int T, int W, int Split = 0> void test(int n, int k, int m = 128) {
    static_assert(!Split || P == 4);
    constexpr int planes = P == 4 ? 1 : P, scales = P == 4 ? 4 : 1;
    std::mt19937 rng(173);
    std::vector<H> x(m*k), y(m*n);
    std::vector<uint32_t> code[2];
    std::vector<H> scale[2];
    Matrix w = {};
    for (auto &v : x) v = (int(rng() % 9) - 4) * .125f;
    for (int p = 0; p < planes; ++p) {
        code[p].resize(n*k/16);
        scale[p].resize(n*k/16*scales);
        for (auto &v : code[p])
            for (int j = 0; j < 16; ++j) v |= (rng() % 3) << (2*j);
        for (auto &v : scale[p]) v = (int(rng() % 7) - 3) * .015625f;
        w.word[p] = copy(code[p]);
        w.scale[p] = copy(scale[p]);
        if constexpr (Split > 0) {
            int status = 0;
            int *overflow = copy(std::vector<int>{0});
            recode<<<n*k/16/256, 256>>>(const_cast<uint32_t *>(w.word[p]), w.scale[p], overflow);
            check(hipMemcpy(&status, overflow, sizeof(int), hipMemcpyDeviceToHost));
            check(hipFree(overflow));
            if (status) throw std::runtime_error("Scale overflow");
        }
    }
    H *input = copy(x), *output = copy(y);
    H *scratch = Split > 0 ? copy(x) : nullptr;
    float *parts = Split > 1 ? copy(std::vector<float>(m*n*Split)) : nullptr;
    auto op = [&] {
        if constexpr (Split < 0) {
            signed_sum<<<dim3(n/128, m/8), 128>>>(reinterpret_cast<H16 *>(input), w, output, n, k);
        } else if constexpr (Split > 0) {
            project_tile<Split,T,W>(input, w, output, m, n, k, reinterpret_cast<H16 *>(scratch), parts);
        } else launch<P,T,W>(input, w, output, m, n, k);
    };
    op();
    check(hipMemcpy(y.data(), output, y.size()*sizeof(H), hipMemcpyDeviceToHost));
    for (int i = 0; i < (k == 128 ? m*n : 1024); ++i) {
        int idx = k == 128 ? i : rng() % (m*n);
        float dot = 0;
        for (int j = 0; j < k; ++j) {
            int g = j / 16 * n + idx % n;
            int shift = j % 16 / 2 * 2 + j % 2 * 16;
            for (int p = 0; p < planes; ++p) {
                int trit = int((code[p][g] >> shift) & 3) - 1;
                int s = g*scales + (j%16)*scales/16;
                dot += float(x[idx/n*k + j]) * trit * float(scale[p][s]);
            }
        }
        // Cancellation on gfx1101 can leave one FP16 subnormal at zero.
        if (dot == 0 && std::abs(float(y[idx])) == 0x1p-24f) continue;
        if (H(dot) != y[idx]) {
            fprintf(stderr, "layout=%d tile=%dx%d M=%d N=%d K=%d index=%d GPU=%g CPU=%g\n",
                    P, T*16, W*16, m, n, k, idx, double(y[idx]), double(H(dot)));
            throw std::runtime_error("Projection mismatch");
        }
    }
    hipEvent_t a, b;
    check(hipEventCreate(&a));
    check(hipEventCreate(&b));
    std::vector<float> times;
    for (int rep = 0; rep < 7; ++rep) {
        check(hipEventRecord(a));
        for (int i = 0; i < 10; ++i) op();
        check(hipEventRecord(b));
        check(hipEventSynchronize(b));
        float ms;
        check(hipEventElapsedTime(&ms, a, b));
        times.push_back(ms / 10);
    }
    std::sort(times.begin(), times.end());
    if (Split < 0) printf("signed sum ");
    else if (Split > 0) printf("wave tile=%dx%d split=%d ", T*16, W*16, Split);
    else printf("shared tile=%dx%d ", T*16, W*16);
    printf("layout=%d M=%d N=%d K=%d %.3f ms %.2f dense TFLOP/s\n", P, m, n, k,
           times[3], 2.0*m*n*k / times[3] / 1e9);
    check(hipEventDestroy(a));
    check(hipEventDestroy(b));
    for (int p = 0; p < planes; ++p) {
        check(hipFree(const_cast<uint32_t *>(w.word[p])));
        check(hipFree(const_cast<H *>(w.scale[p])));
    }
    if (parts) check(hipFree(parts));
    if (scratch) check(hipFree(scratch));
    check(hipFree(input));
    check(hipFree(output));
}

// Put the exceptional scale in the last group of the last word.
void check_scale(float last, int expected) {
    auto words = copy(std::vector<uint32_t>(256));
    std::vector<H> scales(1024, 32752);
    scales.back() = H(last);
    auto device = copy(scales);
    auto overflow = copy(std::vector<int>{0});
    recode<<<1, 256>>>(words, device, overflow);
    int status;
    check(hipMemcpy(&status, overflow, sizeof(int), hipMemcpyDeviceToHost));
    check(hipFree(words));
    check(hipFree(device));
    check(hipFree(overflow));
    if (status != expected) throw std::runtime_error("Incorrect scale overflow flag");
}

int main() try {
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, 0));
    if (std::string(prop.gcnArchName).substr(0, 7) != "gfx1101") return 2;
    printf("%s\n", prop.name);
    check_scale(-32752, 0);
    check_scale(32768, 1);
    check_scale(-32768, 1);
    check_scale(INFINITY, 1);
    check_scale(NAN, 1);
    test<1,8,8>(256, 128);
    test<2,8,8>(256, 128);
    test<1,8,8>(19200, 3584);
    test<1,4,8>(19200, 3584);
    test<1,8,4>(19200, 3584);
    test<1,4,4>(19200, 3584);
    test<1,8,8>(3584, 9600);
    test<2,8,8>(19200, 3584);
    test<4,8,8>(256, 128);
    test<4,8,8>(19200, 3584);
    test<4,8,8>(3584, 9600);
    test<4,8,4>(3584, 9600);
    test<4,4,4>(3584, 9600);
    test<4,8,4>(3584, 3584);
    test<4,8,8>(3584, 3584);
    test<4,4,4>(3584, 3584);
    test<4,4,4>(19200, 3584);
    test<4,4,4>(10752, 3584);
    test<4,8,8>(10752, 3584);
    test<4,2,8>(19200, 3584, 32);
    test<4,2,2>(3584, 9600, 32);
    test<2,2,4>(3584, 9600, 32);
    test<1,2,4>(3584, 9600, 32);
    test<4,4,2,1>(256, 128);
    test<4,4,2,4>(256, 128);
    test<4,4,2,1>(19200, 3584);
    test<4,4,2,2>(10752, 3584);
    test<4,4,2,4>(3584, 3584);
    test<4,4,2,4>(3584, 9600);
    test<4,1,1,-1>(256, 128);
    test<4,1,1,-1>(3584, 3584);
    test<4,1,1,-1>(19200, 3584);
    test<4,2,1,1>(256, 128, 32);
    test<4,2,2,4>(256, 128, 32);
    test<4,2,2,8>(256, 128, 32);
    test<4,2,4>(10752, 3584, 32);
    test<4,2,2,4>(10752, 3584, 32);
    test<4,2,4>(3584, 3584, 32);
    test<4,2,2,8>(3584, 3584, 32);
    test<4,2,4>(19200, 3584, 32);
    test<4,2,1,1>(19200, 3584, 32);
    test<4,2,4>(3584, 9600, 32);
    test<4,2,2,8>(3584, 9600, 32);
    test<4,4,2,1>(256, 128, 64);
    test<4,4,2,4>(256, 128, 64);
    test<4,4,2,8>(256, 128, 64);
    test<4,4,4>(10752, 3584, 64);
    test<4,4,2,4>(10752, 3584, 64);
    test<4,4,4>(3584, 3584, 64);
    test<4,4,2,8>(3584, 3584, 64);
    test<4,4,4>(19200, 3584, 64);
    test<4,4,2,1>(19200, 3584, 64);
    test<4,4,4>(3584, 9600, 64);
    test<4,4,2,8>(3584, 9600, 64);
    test<4,6,2,1>(256, 128, 96);
    test<4,6,2,4>(256, 128, 96);
    test<4,6,2,8>(256, 128, 96);
    test<4,6,2,4>(10752, 3584, 96);
    test<4,6,2,8>(3584, 3584, 96);
    test<4,6,2,1>(19200, 3584, 96);
    test<4,6,2,8>(3584, 9600, 96);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}