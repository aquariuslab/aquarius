#include <cuda_runtime.h>
#include <stdint.h>

// Loaded at runtime into __constant__ memory so nvcc cannot fold gates algebraically.
// Runtime values: m0 = 0, m1 = 1, m2 = 0 (and 0x00000000, 0xFFFFFFFF, 0x00000000 for 32-bit packed).
// Starting from a = 0, each 4-gate block exercises all 4 NAND input pairs exactly once:
//   y0 = NAND(a, m0)  -> (0, 0) -> 1
//   y1 = NAND(a, m1)  -> (0, 1) -> 1
//   y2 = NAND(y0, m2) -> (1, 0) -> 1
//   y3 = NAND(y1, y2) -> (1, 1) -> 0  (becomes next a = 0)
__constant__ uint8_t c_m8[4];
__constant__ uint32_t c_m32[4];

__device__ __forceinline__ uint8_t eval_a10_nand(uint8_t a_bit, uint8_t b_bit) {
    float p = ((float)a_bit + (float)b_bit) * (1.0f / 3.0f);
    return (p < 0.5f) ? (uint8_t)1 : (uint8_t)0;
}

__global__ void direct_a10_nand_kernel(
    uint8_t* __restrict__ state_a,
    uint8_t* __restrict__ out_packed,
    int M,
    int n_blocks4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    uint8_t a = state_a[idx];
    uint8_t m0 = c_m8[0];
    uint8_t m1 = c_m8[1];
    uint8_t m2 = c_m8[2];
    uint8_t y0 = 0, y1 = 0, y2 = 0;
    #pragma unroll 4
    for (int t = 0; t < n_blocks4; ++t) {
        y0 = eval_a10_nand(a, m0);
        y1 = eval_a10_nand(a, m1);
        y2 = eval_a10_nand(y0, m2);
        a  = eval_a10_nand(y1, y2);
    }
    state_a[idx] = a;
    out_packed[idx] = (uint8_t)((y0) | (y1 << 1) | (y2 << 2) | (a << 3));
}

__global__ void native_bool_nand_scalar_kernel(
    uint8_t* __restrict__ state_a,
    uint8_t* __restrict__ out_packed,
    int M,
    int n_blocks4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    uint8_t a = state_a[idx];
    uint8_t m0 = c_m8[0];
    uint8_t m1 = c_m8[1];
    uint8_t m2 = c_m8[2];
    uint8_t y0 = 0, y1 = 0, y2 = 0;
    #pragma unroll 4
    for (int t = 0; t < n_blocks4; ++t) {
        uint32_t t0 = (~((uint32_t)a & (uint32_t)m0)) & 1u;
        asm volatile("" : "+r"(t0));
        uint32_t t1 = (~((uint32_t)a & (uint32_t)m1)) & 1u;
        asm volatile("" : "+r"(t1));
        uint32_t t2 = (~(t0 & (uint32_t)m2)) & 1u;
        asm volatile("" : "+r"(t2));
        uint32_t t3 = (~(t1 & t2)) & 1u;
        asm volatile("" : "+r"(t3));
        y0 = (uint8_t)t0;
        y1 = (uint8_t)t1;
        y2 = (uint8_t)t2;
        a  = (uint8_t)t3;
    }
    state_a[idx] = a;
    out_packed[idx] = (uint8_t)((y0) | (y1 << 1) | (y2 << 2) | (a << 3));
}

__global__ void native_bool_nand_packed32_kernel(
    uint32_t* __restrict__ state_a,
    uint32_t* __restrict__ out_y0,
    uint32_t* __restrict__ out_y1,
    uint32_t* __restrict__ out_y2,
    int M,
    int n_blocks4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    uint32_t a = state_a[idx];
    uint32_t m0 = c_m32[0];
    uint32_t m1 = c_m32[1];
    uint32_t m2 = c_m32[2];
    uint32_t y0 = 0, y1 = 0, y2 = 0;
    #pragma unroll 4
    for (int t = 0; t < n_blocks4; ++t) {
        y0 = ~(a & m0);
        asm volatile("" : "+r"(y0));
        y1 = ~(a & m1);
        asm volatile("" : "+r"(y1));
        y2 = ~(y0 & m2);
        asm volatile("" : "+r"(y2));
        a  = ~(y1 & y2);
        asm volatile("" : "+r"(a));
    }
    state_a[idx] = a;
    out_y0[idx] = y0;
    out_y1[idx] = y1;
    out_y2[idx] = y2;
}

extern "C" {

int upload_gate_masks(const uint8_t* m8, const uint32_t* m32) {
    cudaError_t err = cudaMemcpyToSymbol(c_m8, m8, 4 * sizeof(uint8_t));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_m32, m32, 4 * sizeof(uint32_t));
    return (int)err;
}

int launch_direct_a10_nand(uint8_t* state_a, uint8_t* out_packed, int M, int n_blocks4) {
    int block = 256;
    int grid = (M + block - 1) / block;
    direct_a10_nand_kernel<<<grid, block>>>(state_a, out_packed, M, n_blocks4);
    return (int)cudaGetLastError();
}

int launch_native_bool_scalar(uint8_t* state_a, uint8_t* out_packed, int M, int n_blocks4) {
    int block = 256;
    int grid = (M + block - 1) / block;
    native_bool_nand_scalar_kernel<<<grid, block>>>(state_a, out_packed, M, n_blocks4);
    return (int)cudaGetLastError();
}

int launch_native_bool_packed32(
    uint32_t* state_a, uint32_t* out_y0, uint32_t* out_y1, uint32_t* out_y2, int M, int n_blocks4
) {
    int block = 256;
    int grid = (M + block - 1) / block;
    native_bool_nand_packed32_kernel<<<grid, block>>>(state_a, out_y0, out_y1, out_y2, M, n_blocks4);
    return (int)cudaGetLastError();
}

}  // extern "C"
