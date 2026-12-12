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

template<int P, int T, int W> void test(int n, int k) {
    const int m = 128;
    std::mt19937 rng(173);
    std::vector<H> x(m*k), y(m*n);
    std::vector<uint32_t> code[2];
    std::vector<H> scale[2];
    Matrix w = {};
    for (auto &v : x) v = (int(rng() % 9) - 4) * .125f;
    for (int p = 0; p < P; ++p) {
        code[p].resize(n*k/16);
        scale[p].resize(n*k/16);
        for (auto &v : code[p])
            for (int j = 0; j < 16; ++j) v |= (rng() % 3) << (2*j);
        for (auto &v : scale[p]) v = (int(rng() % 7) - 3) * .015625f;
        w.word[p] = copy(code[p]);
        w.scale[p] = copy(scale[p]);
    }
    H *input = copy(x), *output = copy(y);
    auto op = [&] { launch<P,T,W>(input, w, output, m, n, k); };
    op();
    check(hipMemcpy(y.data(), output, y.size()*sizeof(H), hipMemcpyDeviceToHost));
    for (int i = 0; i < (k == 128 ? m*n : 1024); ++i) {
        int idx = k == 128 ? i : rng() % (m*n);
        float dot = 0;
        for (int j = 0; j < k; ++j) {
            int g = j / 16 * n + idx % n;
            int shift = j % 16 / 2 * 2 + j % 2 * 16;
            for (int p = 0; p < P; ++p) {
                int trit = int((code[p][g] >> shift) & 3) - 1;
                dot += float(x[idx/n*k + j]) * trit * float(scale[p][g]);
            }
        }
        if (H(dot) != y[idx]) throw std::runtime_error("WMMA mismatch at " + std::to_string(idx));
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
    printf("planes=%d tile=%dx%d M=%d N=%d K=%d %.3f ms %.2f TFLOP/s\n", P,T*16,W*16,m,n,k,
           times[3], 2.0*m*n*k / times[3] / 1e9);
    check(hipEventDestroy(a));
    check(hipEventDestroy(b));
    for (int p = 0; p < P; ++p) {
        check(hipFree(const_cast<uint32_t *>(w.word[p])));
        check(hipFree(const_cast<H *>(w.scale[p])));
    }
    check(hipFree(input));
    check(hipFree(output));
}

int main() {
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, 0));
    if (std::string(prop.gcnArchName).substr(0, 7) != "gfx1101") return 2;
    printf("%s\n", prop.name);
    test<1,8,8>(256, 128);
    test<2,8,8>(256, 128);
    test<1,8,8>(19200, 3584);
    test<1,4,8>(19200, 3584);
    test<1,8,4>(19200, 3584);
    test<1,4,4>(19200, 3584);
    test<1,8,8>(3584, 9600);
    test<2,8,8>(19200, 3584);
}