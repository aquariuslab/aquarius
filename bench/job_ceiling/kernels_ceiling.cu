#include <cuda_runtime.h>
#include <stdint.h>

struct LevelOp {
    uint8_t kind;  // 0 = single junction, 1 = synchronous 2-junction SR pair
    uint8_t out0;
    uint8_t a0;
    uint8_t b0;
    uint8_t out1;
    uint8_t a1;
    uint8_t b1;
    uint8_t pad;
};

__constant__ LevelOp c_ops_p1[256];
__constant__ LevelOp c_ops_p2[256];
__constant__ uint8_t c_reg_a_q[8];
__constant__ uint8_t c_reg_b_q[8];
__constant__ uint8_t c_jun_a[200];
__constant__ uint8_t c_jun_b[200];
__constant__ uint8_t c_init_204[204];

__device__ __forceinline__ uint8_t eval_a10(uint8_t a_bit, uint8_t b_bit) {
    float p = ((float)a_bit + (float)b_bit) * (1.0f / 3.0f);
    return (p < 0.5f) ? (uint8_t)1 : (uint8_t)0;
}

__global__ void fib_native_kernel_64(
    uint8_t* __restrict__ A,
    uint8_t* __restrict__ B,
    int64_t M,
    int64_t n_ticks
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;
    uint8_t a = A[idx];
    uint8_t b = B[idx];
    #pragma unroll 8
    for (int64_t t = 0; t < n_ticks; ++t) {
        uint8_t nxt = (uint8_t)(a + b);
        a = b;
        b = nxt;
    }
    A[idx] = a;
    B[idx] = b;
}

__global__ void init_junction_soa_kernel_64(
    uint8_t* __restrict__ sig_soa,
    int64_t M
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;
    for (int s = 0; s < 204; ++s) {
        sig_soa[(size_t)s * (size_t)M + (size_t)idx] = c_init_204[s];
    }
}

__global__ void fib_junction_kernel_64(
    uint8_t* __restrict__ sig_soa,
    int64_t M,
    int n_ops_p1,
    int n_ops_p2,
    int64_t n_ticks
) {
    constexpr int BLOCK = 128;
    __shared__ uint8_t s_sig[204][BLOCK];

    int tx = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * (int64_t)BLOCK + (int64_t)tx;
    if (idx >= M) return;

    for (int s = 0; s < 204; ++s) {
        s_sig[s][tx] = sig_soa[(size_t)s * (size_t)M + (size_t)idx];
    }

    for (int64_t t = 0; t < n_ticks; ++t) {
        // Phase 1: Phi1 = 1, Phi2 = 0
        s_sig[200][tx] = 0;
        s_sig[201][tx] = 1;
        s_sig[202][tx] = 1;
        s_sig[203][tx] = 0;
        for (int i = 0; i < n_ops_p1; ++i) {
            LevelOp op = c_ops_p1[i];
            if (op.kind == 0) {
                uint8_t a = s_sig[op.a0][tx];
                uint8_t b = s_sig[op.b0][tx];
                s_sig[op.out0][tx] = eval_a10(a, b);
            } else {
                uint8_t a0 = s_sig[op.a0][tx];
                uint8_t b0 = s_sig[op.b0][tx];
                uint8_t a1 = s_sig[op.a1][tx];
                uint8_t b1 = s_sig[op.b1][tx];
                uint8_t y0 = eval_a10(a0, b0);
                uint8_t y1 = eval_a10(a1, b1);
                s_sig[op.out0][tx] = y0;
                s_sig[op.out1][tx] = y1;
            }
        }

        // Phase 2: Phi1 = 0, Phi2 = 1
        s_sig[200][tx] = 0;
        s_sig[201][tx] = 1;
        s_sig[202][tx] = 0;
        s_sig[203][tx] = 1;
        for (int i = 0; i < n_ops_p2; ++i) {
            LevelOp op = c_ops_p2[i];
            if (op.kind == 0) {
                uint8_t a = s_sig[op.a0][tx];
                uint8_t b = s_sig[op.b0][tx];
                s_sig[op.out0][tx] = eval_a10(a, b);
            } else {
                uint8_t a0 = s_sig[op.a0][tx];
                uint8_t b0 = s_sig[op.b0][tx];
                uint8_t a1 = s_sig[op.a1][tx];
                uint8_t b1 = s_sig[op.b1][tx];
                uint8_t y0 = eval_a10(a0, b0);
                uint8_t y1 = eval_a10(a1, b1);
                s_sig[op.out0][tx] = y0;
                s_sig[op.out1][tx] = y1;
            }
        }
    }

    for (int s = 0; s < 204; ++s) {
        sig_soa[(size_t)s * (size_t)M + (size_t)idx] = s_sig[s][tx];
    }
}

__global__ void verify_native_regs_kernel_64(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    int64_t M,
    uint8_t exp_a,
    uint8_t exp_b,
    unsigned long long* __restrict__ mismatches
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;
    if (A[idx] != exp_a || B[idx] != exp_b) {
        atomicAdd(mismatches, 1ULL);
    }
}

__global__ void verify_junction_all_kernel_64(
    const uint8_t* __restrict__ sig_soa,
    int64_t M,
    uint8_t exp_a,
    uint8_t exp_b,
    int check_a10,
    unsigned long long* __restrict__ reg_mismatches,
    unsigned long long* __restrict__ a10_mismatches
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;
    uint8_t a = 0;
    uint8_t b = 0;
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
        uint8_t ba = sig_soa[(size_t)c_reg_a_q[bit] * (size_t)M + (size_t)idx];
        uint8_t bb = sig_soa[(size_t)c_reg_b_q[bit] * (size_t)M + (size_t)idx];
        a |= (uint8_t)(ba << bit);
        b |= (uint8_t)(bb << bit);
    }
    if (a != exp_a || b != exp_b) {
        atomicAdd(reg_mismatches, 1ULL);
    }
    if (check_a10) {
        unsigned int bad = 0;
        for (int j = 0; j < 200; ++j) {
            uint8_t ja = sig_soa[(size_t)c_jun_a[j] * (size_t)M + (size_t)idx];
            uint8_t jb = sig_soa[(size_t)c_jun_b[j] * (size_t)M + (size_t)idx];
            uint8_t y = eval_a10(ja, jb);
            if (sig_soa[(size_t)j * (size_t)M + (size_t)idx] != y) bad++;
        }
        if (bad > 0) {
            atomicAdd(a10_mismatches, (unsigned long long)bad);
        }
    }
}

extern "C" {

int upload_netlist_constants_dev(
    int device_id,
    const LevelOp* ops_p1, int n_ops_p1,
    const LevelOp* ops_p2, int n_ops_p2,
    const uint8_t* reg_a_q,
    const uint8_t* reg_b_q,
    const uint8_t* jun_a,
    const uint8_t* jun_b,
    const uint8_t* init_204
) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_ops_p1, ops_p1, n_ops_p1 * sizeof(LevelOp));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_ops_p2, ops_p2, n_ops_p2 * sizeof(LevelOp));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_reg_a_q, reg_a_q, 8 * sizeof(uint8_t));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_reg_b_q, reg_b_q, 8 * sizeof(uint8_t));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_jun_a, jun_a, 200 * sizeof(uint8_t));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_jun_b, jun_b, 200 * sizeof(uint8_t));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_init_204, init_204, 204 * sizeof(uint8_t));
    return (int)err;
}

int launch_fib_native_dev(int device_id, uint8_t* A, uint8_t* B, int64_t M, int64_t n_ticks) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    fib_native_kernel_64<<<grid, block>>>(A, B, M, n_ticks);
    return (int)cudaGetLastError();
}

int launch_init_junction_dev(int device_id, uint8_t* sig_soa, int64_t M) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    init_junction_soa_kernel_64<<<grid, block>>>(sig_soa, M);
    return (int)cudaGetLastError();
}

int launch_fib_junction_dev(int device_id, uint8_t* sig_soa, int64_t M, int n_ops_p1, int n_ops_p2, int64_t n_ticks) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int block = 128;
    int grid = (int)((M + block - 1) / block);
    fib_junction_kernel_64<<<grid, block>>>(sig_soa, M, n_ops_p1, n_ops_p2, n_ticks);
    return (int)cudaGetLastError();
}

int launch_verify_native_dev(
    int device_id, const uint8_t* A, const uint8_t* B, int64_t M,
    uint8_t exp_a, uint8_t exp_b, unsigned long long* mismatches
) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    verify_native_regs_kernel_64<<<grid, block>>>(A, B, M, exp_a, exp_b, mismatches);
    return (int)cudaGetLastError();
}

int launch_verify_junction_dev(
    int device_id, const uint8_t* sig_soa, int64_t M,
    uint8_t exp_a, uint8_t exp_b, int check_a10,
    unsigned long long* reg_mismatches, unsigned long long* a10_mismatches
) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    verify_junction_all_kernel_64<<<grid, block>>>(sig_soa, M, exp_a, exp_b, check_a10, reg_mismatches, a10_mismatches);
    return (int)cudaGetLastError();
}

}  // extern "C"
