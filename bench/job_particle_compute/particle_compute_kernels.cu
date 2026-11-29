#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Exact Aquarius circulation constants matching generate_exact_data.py & FlowParticles.ts
static constexpr float TAU_F = 6.28318530717958647692f;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float INV_TAU_F = 0.15915494309189533577f;
static constexpr float R_VESSEL_F = 1.60f;
static constexpr float H_VESSEL_F = 0.96f;
static constexpr float R_RING_F = 8.40f;
static constexpr float TAU_PER_SEC_F = 2.4f;
static constexpr float OMEGA_SWIRL_F = 0.52359877559829887308f;  // pi / 6
static constexpr int TABLE_W = 2048;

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

__constant__ float c_shell_a[5];
__constant__ float c_shell_omega_psi[5];
__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];
__constant__ float c_psi_base[204];
__constant__ float c_lam_base[204];

__constant__ LevelOp c_ops_p1[256];
__constant__ LevelOp c_ops_p2[256];
__constant__ uint8_t c_reg_a_q[8];
__constant__ uint8_t c_reg_b_q[8];
__constant__ uint8_t c_jun_a[200];
__constant__ uint8_t c_jun_b[200];
__constant__ uint8_t c_init_204[204];

__device__ __forceinline__ float wrap_tau(float x) {
    return x - TAU_F * floorf(x * INV_TAU_F);
}

__device__ __forceinline__ float particle_psi_base(int sig, int64_t idx) {
    return wrap_tau(c_psi_base[sig] + (float)(idx & 1023LL) * (TAU_F / 1024.0f));
}

__device__ __forceinline__ float particle_lam0(int sig, int64_t idx) {
    return wrap_tau(c_lam_base[sig] + (float)((idx >> 10) & 1023LL) * (TAU_F / 1024.0f));
}

__device__ __forceinline__ float lookup_theta(
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    int shell,
    float phase
) {
    float phaseMod = wrap_tau(phase);
    float idxF = phaseMod * (INV_TAU_F * (float)TABLE_W);
    int i0 = ((int)floorf(idxF)) & (TABLE_W - 1);
    float frac = idxF - floorf(idxF);
    int off = shell * TABLE_W + i0;
    float t0 = tab0[off];
    float t1 = tab1[off];
    return t0 + frac * (t1 - t0);
}

// Forward exact closed-form Aquarius circulation position (FlowParticles.ts lines 628-652)
__device__ __forceinline__ void eval_particle_pos(
    int sig,
    int64_t idx,
    float psi0,
    float tau,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    float& xw,
    float& yw,
    float& zl
) {
    int shell = sig % 5;
    int vessel = sig % 12;
    float aVal = c_shell_a[shell];
    float omegaPsi = c_shell_omega_psi[shell];

    float phase = psi0 + omegaPsi * tau;
    float theta = lookup_theta(tab0, tab1, shell, phase);

    float cs = cosf(theta);
    float sn = sinf(theta);
    float u = 0.5f - aVal * cs;
    float su = sqrtf(fmaxf(u, 1e-6f));
    float w = aVal * sn / su;

    float lam = particle_lam0(sig, idx) + tau * OMEGA_SWIRL_F;
    float xl = su * sinf(lam) * R_VESSEL_F;
    float yl = su * cosf(lam) * R_VESSEL_F;
    zl = w * H_VESSEL_F;

    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];
    xw = cn * R_RING_F + xl * cn - yl * snp;
    yw = snp * R_RING_F + xl * snp + yl * cn;
}

// Read 1 bit strictly from a particle's 3D world position (xw, yw, zl) at circulation time tau
__device__ __forceinline__ uint8_t read_bit_from_pos(
    int sig,
    int64_t idx,
    float xw,
    float yw,
    float zl,
    float tau,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1
) {
    int shell = sig % 5;
    int vessel = sig % 12;
    float aVal = c_shell_a[shell];
    float omegaPsi = c_shell_omega_psi[shell];
    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];

    // Invert vessel ring transform -> local (xl, yl, zl)
    float dx = xw - cn * R_RING_F;
    float dy = yw - snp * R_RING_F;
    float xl = dx * cn + dy * snp;
    float yl = -dx * snp + dy * cn;

    // Recover (u, w) and meridional angle theta strictly from 3D position
    float u = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w = zl / H_VESSEL_F;
    float su = sqrtf(fmaxf(u, 1e-6f));
    float cos_th = (0.5f - u) / aVal;
    float sin_th = (w * su) / aVal;
    float th_meas = atan2f(sin_th, cos_th);
    if (th_meas < 0.0f) th_meas += TAU_F;

    // Expected meridional angle for bit=0 vs bit=1 (+pi phase offset) at time tau
    float ph0 = particle_psi_base(sig, idx) + omegaPsi * tau;
    float th0 = lookup_theta(tab0, tab1, shell, ph0);
    float th1 = lookup_theta(tab0, tab1, shell, ph0 + PI_F);

    float d0 = wrap_tau(fabsf(th_meas - th0));
    if (d0 > PI_F) d0 = TAU_F - d0;
    float d1 = wrap_tau(fabsf(th_meas - th1));
    if (d1 > PI_F) d1 = TAU_F - d1;
    return (d1 < d0) ? (uint8_t)1 : (uint8_t)0;
}

// Write 1 bit as a +pi phase offset into psi0 and update the particle's 3D world position at tau
__device__ __forceinline__ void write_bit_to_particle(
    int sig,
    int64_t idx,
    int64_t M,
    uint8_t bit,
    float tau,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    float* __restrict__ psi0_soa,
    float* __restrict__ pos_x_soa,
    float* __restrict__ pos_y_soa,
    float* __restrict__ pos_z_soa
) {
    float p0 = wrap_tau(particle_psi_base(sig, idx) + (bit ? PI_F : 0.0f));
    float xw, yw, zl;
    eval_particle_pos(sig, idx, p0, tau, tab0, tab1, xw, yw, zl);
    size_t off = (size_t)sig * (size_t)M + (size_t)idx;
    psi0_soa[off] = p0;
    pos_x_soa[off] = xw;
    pos_y_soa[off] = yw;
    pos_z_soa[off] = zl;
}

__device__ __forceinline__ uint8_t eval_a10(uint8_t a_bit, uint8_t b_bit) {
    float p = ((float)a_bit + (float)b_bit) * (1.0f / 3.0f);
    return (p < 0.5f) ? (uint8_t)1 : (uint8_t)0;
}

// Initialize all 204 particles per machine from settled (A=0, B=1) state at t=0
__global__ void init_particle_fib_kernel(
    float* __restrict__ psi0_soa,
    float* __restrict__ pos_x_soa,
    float* __restrict__ pos_y_soa,
    float* __restrict__ pos_z_soa,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    int64_t M
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;
    for (int s = 0; s < 204; ++s) {
        write_bit_to_particle(
            s, idx, M, c_init_204[s], 0.0f, tab0, tab1,
            psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa
        );
    }
}

// Execute n_ticks full Fibonacci clock ticks inside the particle engine:
//   1. Advance the exact closed-form circulation flow for all 204 particles between ticks.
//   2. Phase 1 (Phi1=1, Phi2=0) & Phase 2 (Phi1=0, Phi2=1): read every junction input bit
//      strictly from 3D particle positions, evaluate Theorem A10, and write every output bit
//      back as a +pi phase offset (updating its 3D world position).
__global__ void particle_fib_ticks_kernel(
    float* __restrict__ psi0_soa,
    float* __restrict__ pos_x_soa,
    float* __restrict__ pos_y_soa,
    float* __restrict__ pos_z_soa,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    int64_t M,
    int n_ops_p1,
    int n_ops_p2,
    int64_t start_tick,
    int n_ticks
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;

    for (int step = 0; step < n_ticks; ++step) {
        int64_t cur_tick = start_tick + (int64_t)step + 1LL;
        // Exact 30.0 s (900-frame) rational closure period preserves float32 precision indefinitely
        float t_sec = (float)(cur_tick % 900LL) * (1.0f / 30.0f);
        float tau = t_sec * TAU_PER_SEC_F;

        // 1. Advance the closed-form circulation flow for all 204 particles between ticks
        for (int s = 0; s < 204; ++s) {
            size_t off = (size_t)s * (size_t)M + (size_t)idx;
            float p0 = psi0_soa[off];
            float xw, yw, zl;
            eval_particle_pos(s, idx, p0, tau, tab0, tab1, xw, yw, zl);
            pos_x_soa[off] = xw;
            pos_y_soa[off] = yw;
            pos_z_soa[off] = zl;
        }

        // 2. Phase 1 (Phi1=1, Phi2=0)
        write_bit_to_particle(200, idx, M, 0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(201, idx, M, 1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(202, idx, M, 1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(203, idx, M, 0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);

        for (int i = 0; i < n_ops_p1; ++i) {
            LevelOp op = c_ops_p1[i];
            if (op.kind == 0) {
                size_t oa = (size_t)op.a0 * (size_t)M + (size_t)idx;
                size_t ob = (size_t)op.b0 * (size_t)M + (size_t)idx;
                uint8_t a = read_bit_from_pos(op.a0, idx, pos_x_soa[oa], pos_y_soa[oa], pos_z_soa[oa], tau, tab0, tab1);
                uint8_t b = read_bit_from_pos(op.b0, idx, pos_x_soa[ob], pos_y_soa[ob], pos_z_soa[ob], tau, tab0, tab1);
                uint8_t y = eval_a10(a, b);
                write_bit_to_particle(op.out0, idx, M, y, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
            } else {
                size_t oa0 = (size_t)op.a0 * (size_t)M + (size_t)idx;
                size_t ob0 = (size_t)op.b0 * (size_t)M + (size_t)idx;
                size_t oa1 = (size_t)op.a1 * (size_t)M + (size_t)idx;
                size_t ob1 = (size_t)op.b1 * (size_t)M + (size_t)idx;
                uint8_t a0 = read_bit_from_pos(op.a0, idx, pos_x_soa[oa0], pos_y_soa[oa0], pos_z_soa[oa0], tau, tab0, tab1);
                uint8_t b0 = read_bit_from_pos(op.b0, idx, pos_x_soa[ob0], pos_y_soa[ob0], pos_z_soa[ob0], tau, tab0, tab1);
                uint8_t a1 = read_bit_from_pos(op.a1, idx, pos_x_soa[oa1], pos_y_soa[oa1], pos_z_soa[oa1], tau, tab0, tab1);
                uint8_t b1 = read_bit_from_pos(op.b1, idx, pos_x_soa[ob1], pos_y_soa[ob1], pos_z_soa[ob1], tau, tab0, tab1);
                uint8_t y0 = eval_a10(a0, b0);
                uint8_t y1 = eval_a10(a1, b1);
                write_bit_to_particle(op.out0, idx, M, y0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
                write_bit_to_particle(op.out1, idx, M, y1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
            }
        }

        // 3. Phase 2 (Phi1=0, Phi2=1)
        write_bit_to_particle(200, idx, M, 0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(201, idx, M, 1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(202, idx, M, 0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
        write_bit_to_particle(203, idx, M, 1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);

        for (int i = 0; i < n_ops_p2; ++i) {
            LevelOp op = c_ops_p2[i];
            if (op.kind == 0) {
                size_t oa = (size_t)op.a0 * (size_t)M + (size_t)idx;
                size_t ob = (size_t)op.b0 * (size_t)M + (size_t)idx;
                uint8_t a = read_bit_from_pos(op.a0, idx, pos_x_soa[oa], pos_y_soa[oa], pos_z_soa[oa], tau, tab0, tab1);
                uint8_t b = read_bit_from_pos(op.b0, idx, pos_x_soa[ob], pos_y_soa[ob], pos_z_soa[ob], tau, tab0, tab1);
                uint8_t y = eval_a10(a, b);
                write_bit_to_particle(op.out0, idx, M, y, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
            } else {
                size_t oa0 = (size_t)op.a0 * (size_t)M + (size_t)idx;
                size_t ob0 = (size_t)op.b0 * (size_t)M + (size_t)idx;
                size_t oa1 = (size_t)op.a1 * (size_t)M + (size_t)idx;
                size_t ob1 = (size_t)op.b1 * (size_t)M + (size_t)idx;
                uint8_t a0 = read_bit_from_pos(op.a0, idx, pos_x_soa[oa0], pos_y_soa[oa0], pos_z_soa[oa0], tau, tab0, tab1);
                uint8_t b0 = read_bit_from_pos(op.b0, idx, pos_x_soa[ob0], pos_y_soa[ob0], pos_z_soa[ob0], tau, tab0, tab1);
                uint8_t a1 = read_bit_from_pos(op.a1, idx, pos_x_soa[oa1], pos_y_soa[oa1], pos_z_soa[oa1], tau, tab0, tab1);
                uint8_t b1 = read_bit_from_pos(op.b1, idx, pos_x_soa[ob1], pos_y_soa[ob1], pos_z_soa[ob1], tau, tab0, tab1);
                uint8_t y0 = eval_a10(a0, b0);
                uint8_t y1 = eval_a10(a1, b1);
                write_bit_to_particle(op.out0, idx, M, y0, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
                write_bit_to_particle(op.out1, idx, M, y1, tau, tab0, tab1, psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa);
            }
        }
    }
}

// Verify registers (A, B) and optionally all 200 A10 junctions strictly from 3D particle positions
__global__ void verify_particle_fib_kernel(
    const float* __restrict__ pos_x_soa,
    const float* __restrict__ pos_y_soa,
    const float* __restrict__ pos_z_soa,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    int64_t M,
    int64_t cur_tick,
    uint8_t exp_a,
    uint8_t exp_b,
    int check_a10,
    unsigned long long* __restrict__ reg_mismatches,
    unsigned long long* __restrict__ a10_mismatches
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= M) return;

    float t_sec = (float)(cur_tick % 900LL) * (1.0f / 30.0f);
    float tau = t_sec * TAU_PER_SEC_F;

    uint8_t reg_a = 0;
    uint8_t reg_b = 0;
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
        int sa = (int)c_reg_a_q[bit];
        int sb = (int)c_reg_b_q[bit];
        size_t oa = (size_t)sa * (size_t)M + (size_t)idx;
        size_t ob = (size_t)sb * (size_t)M + (size_t)idx;
        uint8_t ba = read_bit_from_pos(sa, idx, pos_x_soa[oa], pos_y_soa[oa], pos_z_soa[oa], tau, tab0, tab1);
        uint8_t bb = read_bit_from_pos(sb, idx, pos_x_soa[ob], pos_y_soa[ob], pos_z_soa[ob], tau, tab0, tab1);
        reg_a |= (uint8_t)(ba << bit);
        reg_b |= (uint8_t)(bb << bit);
    }
    if (reg_a != exp_a || reg_b != exp_b) {
        atomicAdd(reg_mismatches, 1ULL);
    }

    if (check_a10) {
        unsigned int bad = 0;
        for (int j = 0; j < 200; ++j) {
            int ja = (int)c_jun_a[j];
            int jb = (int)c_jun_b[j];
            size_t oa = (size_t)ja * (size_t)M + (size_t)idx;
            size_t ob = (size_t)jb * (size_t)M + (size_t)idx;
            size_t oj = (size_t)j * (size_t)M + (size_t)idx;
            uint8_t a = read_bit_from_pos(ja, idx, pos_x_soa[oa], pos_y_soa[oa], pos_z_soa[oa], tau, tab0, tab1);
            uint8_t b = read_bit_from_pos(jb, idx, pos_x_soa[ob], pos_y_soa[ob], pos_z_soa[ob], tau, tab0, tab1);
            uint8_t y = read_bit_from_pos(j, idx, pos_x_soa[oj], pos_y_soa[oj], pos_z_soa[oj], tau, tab0, tab1);
            if (y != eval_a10(a, b)) bad++;
        }
        if (bad > 0) {
            atomicAdd(a10_mismatches, (unsigned long long)bad);
        }
    }
}

extern "C" {

int upload_particle_compute_constants(
    const float* shell_a,
    const float* shell_omega_psi,
    const float* vessel_cos,
    const float* vessel_sin,
    const float* psi_base,
    const float* lam_base,
    const LevelOp* ops_p1, int n_ops_p1,
    const LevelOp* ops_p2, int n_ops_p2,
    const uint8_t* reg_a_q,
    const uint8_t* reg_b_q,
    const uint8_t* jun_a,
    const uint8_t* jun_b,
    const uint8_t* init_204
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_shell_a, shell_a, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_omega_psi, shell_omega_psi, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_psi_base, psi_base, 204 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_lam_base, lam_base, 204 * sizeof(float));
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

int launch_init_particle_fib(
    float* psi0_soa, float* pos_x_soa, float* pos_y_soa, float* pos_z_soa,
    const float* tab0, const float* tab1, int64_t M
) {
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    init_particle_fib_kernel<<<grid, block>>>(psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa, tab0, tab1, M);
    return (int)cudaGetLastError();
}

int launch_particle_fib_ticks(
    float* psi0_soa, float* pos_x_soa, float* pos_y_soa, float* pos_z_soa,
    const float* tab0, const float* tab1,
    int64_t M, int n_ops_p1, int n_ops_p2, int64_t start_tick, int n_ticks
) {
    int block = 128;
    int grid = (int)((M + block - 1) / block);
    particle_fib_ticks_kernel<<<grid, block>>>(
        psi0_soa, pos_x_soa, pos_y_soa, pos_z_soa, tab0, tab1, M, n_ops_p1, n_ops_p2, start_tick, n_ticks
    );
    return (int)cudaGetLastError();
}

int launch_verify_particle_fib(
    const float* pos_x_soa, const float* pos_y_soa, const float* pos_z_soa,
    const float* tab0, const float* tab1,
    int64_t M, int64_t cur_tick, uint8_t exp_a, uint8_t exp_b, int check_a10,
    unsigned long long* reg_mismatches, unsigned long long* a10_mismatches
) {
    int block = 256;
    int grid = (int)((M + block - 1) / block);
    verify_particle_fib_kernel<<<grid, block>>>(
        pos_x_soa, pos_y_soa, pos_z_soa, tab0, tab1, M, cur_tick, exp_a, exp_b, check_a10, reg_mismatches, a10_mismatches
    );
    return (int)cudaGetLastError();
}

}  // extern "C"
