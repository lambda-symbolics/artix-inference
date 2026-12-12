#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace flung {
using H = _Float16;
using H2 = H __attribute__((ext_vector_type(2)));
using H16 = H __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

// One 32-bit word and one FP16 scale per 16 input channels, adjacent
// output channels contiguous. A second residual plane is optional.
struct Matrix {
    const uint32_t *word[2];
    const H *scale[2];
};

using H4 = H __attribute__((ext_vector_type(4)));

template<class Scale>
__device__ inline H16 expand(uint32_t bits, Scale scales) {
    H16 v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Insert both two-bit codes into the significands of 1024.0h.
        uint32_t pair = ((bits >> (2*i)) & 0x00030003u) | 0x64006400u;
        H2 trits = __builtin_bit_cast(H2, pair) - H2{1025, 1025};
        H scale;
        if constexpr (sizeof(Scale) == sizeof(H)) scale = scales;
        else scale = scales[i/2];
        v[2*i] = trits[0] * scale;
        v[2*i+1] = trits[1] * scale;
    }
    return v;
}

// Layout 4 has four scales per word in a single plane.
template<int Planes>
__device__ inline H16 unpack(Matrix w, int index) {
    if constexpr (Planes == 4)
        return expand(w.word[0][index], reinterpret_cast<const H4 *>(w.scale[0])[index]);
    H16 v = expand(w.word[0][index], w.scale[0][index]);
    if constexpr (Planes == 2)
        v += expand(w.word[1][index], w.scale[1][index]);
    return v;
}

// Each wave computes 16 columns. All waves share the input tile. Read
// groups in pairs so both halves of a wave can fetch complete vectors.
template<int Planes, int Tiles, int Waves>
__global__ __launch_bounds__(32 * Waves) void multiply(const H *__restrict__ x, Matrix w,
                                                        H *__restrict__ y, int n, int k) {
    constexpr int Rows = 16 * Tiles;
    __shared__ H16 input[2][Rows + 1];
    int tid = threadIdx.x, lane = tid % 32, row = lane % 16;
    int col = blockIdx.x * (16 * Waves) + (tid / 32) * 16 + row;
    int base = blockIdx.y * Rows;
    F8 accum[Tiles] = {};
    for (int g = 0; g < k / 16; g += 2) {
        int offset = g * n + col;
        H16 a = unpack<Planes>(w, offset);
        H16 b = unpack<Planes>(w, offset + n);
        __syncthreads();
        for (int p = tid; p < Rows * 2; p += 32 * Waves) {
            auto ptr = reinterpret_cast<const H16 *>(x + (base + p / 2) * k);
            input[p % 2][p / 2] = ptr[g + p % 2];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            H16 left = input[0][16*i + row];
            accum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(left, a, accum[i]);
        }
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            H16 left = input[1][16*i + row];
            accum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(left, b, accum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Tiles; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            y[(base + i*16 + j*2 + lane/16) * n + col] = H(accum[i][j]);
}

template<int Planes, int Tiles = 8, int Waves = 8>
inline void launch(const H *x, Matrix w, H *y, int m, int n, int k) {
    // The allocator pads the final token tile. All FLUNG widths divide by 128.
    dim3 grid(n / (16 * Waves), (m + Tiles * 16 - 1) / (Tiles * 16));
    multiply<Planes, Tiles, Waves><<<grid, 32 * Waves>>>(x, w, y, n, k);
}
} // namespace flung