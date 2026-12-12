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

// Stage 16-element vectors in reduction order for independent waves.
__global__ void reorder(const H16 *x, H16 *packed, int m, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    packed[(i % groups)*m + i/groups] = x[i];
}

// Map the file codes 0, 1, 2 to 11, 00, 01. In the top two bits of a
// half these stand for -2, 0, 2. Halve the dot product before rounding.
__global__ void recode(uint32_t *words, const H *scales, int *overflow) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = words[i];
    uint32_t nonzero = ~v & 0x55555555u;
    for (int j = 0; j < 4; ++j)
        if (!(fabsf(float(scales[4*i+j])) <= 32752.f)) atomicExch(overflow, 1);
    words[i] = nonzero | ((nonzero << 1) & ~v);
}

// One wave owns a tile. Split the reduction for narrow projections so more
// waves can run at once. Round to half only after combining the partial sums.
template<int Split, int Rows, int Cols>
__global__ void wave(const H16 *__restrict__ x, Matrix w, H *__restrict__ y,
                     int m, int n, int k, float *parts) {
    int lane = threadIdx.x, row = lane % 16;
    int base = blockIdx.x * Rows * 16;
    // Each lane reads Cols adjacent channels in one vector per array.
    int col = blockIdx.y * 16 + row;
    F8 accum[Rows][Cols] = {};
    int groups = k / (16 * Split);
    int start = blockIdx.z * groups;
    x += base + row;
    using Codes = uint32_t __attribute__((ext_vector_type(Cols)));
    using Scales = H __attribute__((ext_vector_type(4*Cols)));
    static_assert(Cols == 1 || Cols == 2);
    auto words = reinterpret_cast<const Codes *>(w.word[0]) + col;
    auto scales = reinterpret_cast<const Scales *>(w.scale[0]) + col;
    #pragma unroll 4
    for (int g = start; g < start + groups; ++g) {
        Codes code = words[g*(n/Cols)];
        Scales scale = scales[g*(n/Cols)];
        H16 a[Rows];
        #pragma unroll
        for (int i = 0; i < Rows; ++i) a[i] = x[g*m + i*16];
        #pragma unroll
        for (int j = 0; j < Cols; ++j) {
            H16 b;
            unsigned bits = code[j];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                H2 v = __builtin_bit_cast(H2, (bits << (14-2*p)) & 0xc000c000u);
                b[p*2] = v[0]*scale[4*j+p/2];
                b[p*2+1] = v[1]*scale[4*j+p/2];
            }
            #pragma unroll
            for (int i = 0; i < Rows; ++i)
                accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b, accum[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i)
        #pragma unroll
        for (int l = 0; l < 8; ++l)
            #pragma unroll
            for (int j = 0; j < Cols; ++j) {
                int p = (base + i*16 + l*2 + lane/16)*n + col*Cols + j;
                if constexpr (Split == 1) y[p] = H(.5f * accum[i][j][l]);
                else parts[blockIdx.z*m*n + p] = accum[i][j][l];
            }
}

template<int Split> __global__ void combine(const float *parts, H *y, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = parts[i];
    for (int j = 1; j < Split; ++j) a += parts[j*size+i];
    y[i] = H(.5f * a);
}

template<int Split, int Rows = 4, int Cols = 2, bool Merge = true>
inline void project_packed(const H16 *packed, Matrix w, H *dst, int m, int n, int k, float *parts) {
    dim3 grid(m/(16*Rows), n/(16*Cols), Split);
    wave<Split, Rows, Cols><<<grid, 32>>>(packed, w, dst, m, n, k, parts);
    if constexpr (Split > 1 && Merge) combine<Split><<<m*n/256, 256>>>(parts, dst, m*n);
}

template<int Split, int Rows = 4, int Cols = 2>
inline void project_tile(const H *src, Matrix w, H *dst, int m, int n, int k,
                         H16 *packed, float *parts) {
    reorder<<<m*k/16/128, 128>>>(reinterpret_cast<const H16 *>(src), packed, m, k/16);
    project_packed<Split,Rows,Cols>(packed, w, dst, m, n, k, parts);
}
} // namespace flung