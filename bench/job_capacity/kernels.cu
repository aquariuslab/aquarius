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

__device__ __forceinline__ uint8_t eval_a10(uint8_t a_bit, uint8_t b_bit) {
    float p = ((float)a_bit + (float)b_bit) * (1.0f / 3.0f);
    return (p < 0.5f) ? (uint8_t)1 : (uint8_t)0;
}

__global__ void fib_native_kernel(
    uint8_t* __restrict__ A,
    uint8_t* __restrict__ B,
    int M,
    int n_ticks
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    uint8_t a = A[idx];
    uint8_t b = B[idx];
    #pragma unroll 8
    for (int t = 0; t < n_ticks; ++t) {
        uint8_t nxt = (uint8_t)(a + b);
        a = b;
        b = nxt;
    }
    A[idx] = a;
    B[idx] = b;
}

__global__ void fib_junction_kernel(
    uint8_t* __restrict__ sig_soa,
    int M,
    int n_ops_p1,
    int n_ops_p2,
    int n_ticks
) {
    constexpr int BLOCK = 128;
    __shared__ uint8_t s_sig[204][BLOCK];

    int tx = threadIdx.x;
    int idx = blockIdx.x * BLOCK + tx;
    if (idx >= M) return;

    for (int s = 0; s < 204; ++s) {
        s_sig[s][tx] = sig_soa[(size_t)s * (size_t)M + (size_t)idx];
    }

    for (int t = 0; t < n_ticks; ++t) {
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

__global__ void extract_regs_kernel(
    const uint8_t* __restrict__ sig_soa,
    uint8_t* __restrict__ out_A,
    uint8_t* __restrict__ out_B,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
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
    out_A[idx] = a;
    out_B[idx] = b;
}

__global__ void verify_a10_kernel(
    const uint8_t* __restrict__ sig_soa,
    int M,
    unsigned long long* __restrict__ mismatch_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    unsigned int local_bad = 0;
    for (int j = 0; j < 200; ++j) {
        uint8_t a = sig_soa[(size_t)c_jun_a[j] * (size_t)M + (size_t)idx];
        uint8_t b = sig_soa[(size_t)c_jun_b[j] * (size_t)M + (size_t)idx];
        uint8_t y = eval_a10(a, b);
        if (sig_soa[(size_t)j * (size_t)M + (size_t)idx] != y) {
            local_bad++;
        }
    }
    if (local_bad > 0) {
        atomicAdd(mismatch_count, (unsigned long long)local_bad);
    }
}

extern "C" {

int upload_netlist_constants(
    const LevelOp* ops_p1, int n_ops_p1,
    const LevelOp* ops_p2, int n_ops_p2,
    const uint8_t* reg_a_q,
    const uint8_t* reg_b_q,
    const uint8_t* jun_a,
    const uint8_t* jun_b
) {
    cudaError_t err;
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
    return (int)err;
}

int launch_fib_native(uint8_t* A, uint8_t* B, int M, int n_ticks) {
    int block = 256;
    int grid = (M + block - 1) / block;
    fib_native_kernel<<<grid, block>>>(A, B, M, n_ticks);
    return (int)cudaGetLastError();
}

int launch_fib_junction(uint8_t* sig_soa, int M, int n_ops_p1, int n_ops_p2, int n_ticks) {
    int block = 128;
    int grid = (M + block - 1) / block;
    fib_junction_kernel<<<grid, block>>>(sig_soa, M, n_ops_p1, n_ops_p2, n_ticks);
    return (int)cudaGetLastError();
}

int launch_extract_regs(const uint8_t* sig_soa, uint8_t* out_A, uint8_t* out_B, int M) {
    int block = 256;
    int grid = (M + block - 1) / block;
    extract_regs_kernel<<<grid, block>>>(sig_soa, out_A, out_B, M);
    return (int)cudaGetLastError();
}

int launch_verify_a10(const uint8_t* sig_soa, int M, unsigned long long* mismatch_count) {
    int block = 256;
    int grid = (M + block - 1) / block;
    verify_a10_kernel<<<grid, block>>>(sig_soa, M, mismatch_count);
    return (int)cudaGetLastError();
}

}  // extern "C"
