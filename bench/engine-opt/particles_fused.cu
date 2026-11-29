// Custom fused Aquarius exact-circulation particle engine CUDA kernels.
// Fuses write -> advance (exact rational-closure 3D circulation) -> 3D geometric read & exact verify
// in a single pass, particle state held in registers, precomputed (val, slope) float2 inverse-phase
// and forward-phase tables in shared memory (1 shell + 1 vessel per 512-thread block, uniform across
// all 60 (shell, vessel) pairs, 2 blocks/SM = 100% occupancy on Tesla T4).
// Supports Binary (K=2, 1 bit), Ternary (K=3, log2(3) bits), and Twelve-branch (K=12, log2(12) bits).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float TAU_F = 6.28318530717958647692f;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float HALF_PI_F = 1.57079632679489661923f;
static constexpr float INV_TAU_F = 0.15915494309189533577f;
static constexpr float R_VESSEL_F = 1.60f;
static constexpr float INV_R_VESSEL2_F = 1.0f / (1.60f * 1.60f);
static constexpr float H_VESSEL_F = 0.96f;
static constexpr float INV_H_VESSEL_F = 1.0f / 0.96f;
static constexpr float R_RING_F = 8.40f;
static constexpr float TAU_PER_SEC_F = 2.4f;
static constexpr float OMEGA_SWIRL_F = 0.52359877559829887308f; // pi / 6
static constexpr float DT_STEP_F = 1.0f / 30.0f;
static constexpr float DT_TAU_F = DT_STEP_F * TAU_PER_SEC_F;    // 0.08f
static constexpr float SWIRL_DT_F = OMEGA_SWIRL_F * DT_TAU_F;
static constexpr int TABLE_W = 2048;
static constexpr float INV_TAU_TAB_F = INV_TAU_F * (float)TABLE_W;

__constant__ float c_shell_a[5];
__constant__ float c_shell_inv_a[5];
__constant__ float c_shell_omega_psi[5];
__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];

// Single-LDS.64 periodic linear lookup using precomputed float2{val, slope} table in shared memory.
// ((int)floorf(u)) & 2047 wraps modulo 2048 automatically for any positive or negative angle,
// eliminating redundant wrap_tau() before every lookup.
__device__ __forceinline__ float lookup_smem_f2(const float2* __restrict__ s_tab, float angle) {
    float u = angle * INV_TAU_TAB_F;
    float fl = floorf(u);
    int i0 = ((int)fl) & (TABLE_W - 1);
    float frac = u - fl;
    float2 p = s_tab[i0];
    return fmaf(frac, p.y, p.x);
}

// Branchless minimax atan2(y, x) mapped directly into [0, 2*pi).
// Input (cos_th, sin_th) lies on the unit circle (max(|x|,|y|) >= 0.7071), so division is
// always finite and well-conditioned. Degree-9 odd minimax error < 1.2e-5 rad (> 20,000x margin for K=12).
__device__ __forceinline__ float atan2_fast_pos(float y, float x) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mx = fmaxf(ax, ay);
    float mn = fminf(ax, ay);
    float a = __fdividef(mn, mx);
    float s = a * a;
    float r = fmaf(0.0208351f, s, -0.0851330f);
    r = fmaf(r, s, 0.1801410f);
    r = fmaf(r, s, -0.3302995f);
    r = fmaf(r, s, 0.9998660f);
    r = r * a;
    if (ay > ax) r = HALF_PI_F - r;
    if (x < 0.0f) r = PI_F - r;
    if (y < 0.0f) r = TAU_F - r;
    return r;
}

// Optimization fence on 3D world position (xw, yw, zl) so nvcc/ptxas CANNOT algebraically cancel
// the forward vessel-ring rotation with the inverse vessel-ring rotation in the readback stage.
__device__ __forceinline__ void barrier_3d(float& xw, float& yw, float& zl) {
    asm volatile("" : "+f"(xw), "+f"(yw), "+f"(zl));
}

// 1. Primary Fused Write -> Advance (T=1) -> 3D Geometric Read & Exact Verify in registers!
// Every cycle writes state s in {0..K-1}, advances 1 closed-form rational-closure step to 3D world
// coordinates (xw, yw, zl), reads s_rec strictly back from (xw, yw, zl), checks s_rec == s,
// and rotates s = (s_rec + 1) % K (creating a true loop-carried dependency across every cycle).
// 512 threads/block x 2 blocks/SM = 1,024 threads/SM (100% occupancy on Tesla T4 with 64 KB smem).
template<int K>
__global__ void __launch_bounds__(512, 2) particles_fused_rw1_kernel(
    const float* __restrict__ psi_base_in,
    const float* __restrict__ lam0_in,
    const uint8_t* __restrict__ state_in,
    const float2* __restrict__ tab_th_f2,   // [5 * 2048] {theta, dtheta}
    const float2* __restrict__ tab_psi_f2,  // [5 * 2048] {psi, dpsi}
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    uint8_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count
) {
    constexpr float BRANCH_STEP = TAU_F / (float)K;

    int shell = (int)(blockIdx.x % 5u);
    int vessel = (int)((blockIdx.x / 5u) % 12u);

    __shared__ float2 s_th[TABLE_W];
    __shared__ float2 s_psi[TABLE_W];

    const float2* g_th = tab_th_f2 + shell * TABLE_W;
    const float2* g_psi = tab_psi_f2 + shell * TABLE_W;
    for (int i = threadIdx.x; i < TABLE_W; i += blockDim.x) {
        s_th[i] = g_th[i];
        s_psi[i] = g_psi[i];
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    // Warp-uniform shell & vessel constants hoisted into registers
    const float aVal = c_shell_a[shell];
    const float invA = c_shell_inv_a[shell];
    const float half_invA = 0.5f * invA;
    const float invH_invA = INV_H_VESSEL_F * invA;
    const float omega_dt = c_shell_omega_psi[shell] * DT_TAU_F;
    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    // Particle state held completely in registers across all cycles
    float psi_b = psi_base_in[idx];
    float lam0 = lam0_in[idx];
    int s = (int)state_in[idx];
    if (s >= K) s %= K;

    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    unsigned int local_err = 0u;
    int global_step = 0;

    #pragma unroll 1
    for (int cyc = 0; cyc < n_cycles; ++cyc) {
        // 1. WRITE state s in {0..K-1} as exact meridional phase branch offset
        float psi0 = fmaf((float)s, BRANCH_STEP, psi_b);

        // 2. ADVANCE 1 exact closed-form rational-closure step to 3D world position (xw, yw, zl)
        global_step = (global_step + 1) & 16383;
        float step_f = (float)global_step;
        float om_tau = step_f * omega_dt;
        float phase = psi0 + om_tau;
        float theta = lookup_smem_f2(s_th, phase);

        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float lam = fmaf(step_f, SWIRL_DT_F, lam0);
        float snl, csl;
        __sincosf(lam, &snl, &csl);

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        zl = w * H_VESSEL_F;
        xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));
        barrier_3d(xw, yw, zl);

        // 3. READ state strictly back from 3D world position (xw, yw, zl)
        float dx = xw - x_ring;
        float dy = yw - y_ring;
        float xl_r = fmaf(dx, cn, dy * snp);
        float yl_r = fmaf(-dx, snp, dy * cn);

        float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
        float u_rc = fmaxf(u_r, 1e-6f);
        float su_r = u_rc * rsqrtf(u_rc);
        float cos_th = fmaf(-u_r, invA, half_invA);
        float sin_th = (zl * su_r) * invH_invA;
        float th_meas = atan2_fast_pos(sin_th, cos_th);

        float psi_meas = lookup_smem_f2(s_psi, th_meas);
        float turn = (psi_meas - (psi_b + om_tau)) * INV_TAU_F;
        float frac_turn = turn - floorf(turn);
        int s_rec = (int)rintf(frac_turn * (float)K);
        if (s_rec >= K) s_rec = 0;

        if (s_rec != s) local_err++;

        // Rotate across all K branches -> loop-carried dependency on every cycle
        s = s_rec + 1;
        if (s >= K) s = 0;
    }

    out_xw[idx] = xw;
    out_yw[idx] = yw;
    out_zl[idx] = zl;
    state_out[idx] = (uint8_t)s;

    if (local_err > 0u) {
        atomicAdd(error_count, (unsigned long long)local_err);
    }
}

// 2. Multi-step fused advance (write once -> advance T_steps in registers -> 3D read & verify at end).
// Anti-DCE guarantee: #pragma unroll 1 AND accumulates a live 3D trajectory sum (sum_x, sum_y, sum_z)
// across EVERY step st = 1..T_steps, materialized to out_chk[idx] and cross-checked against CPU!
// Only s_th[2048] (16 KB) resides in shared memory -> 2 blocks x 512 = 100% occupancy in 32 KB smem!
template<int K>
__global__ void __launch_bounds__(512, 2) particles_fused_advance_only_kernel(
    const float* __restrict__ psi_base_in,
    const float* __restrict__ lam0_in,
    const uint8_t* __restrict__ state_in,
    const float2* __restrict__ tab_th_f2,   // [5 * 2048]
    const float2* __restrict__ tab_psi_f2,  // [5 * 2048]
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    float* __restrict__ out_chk,
    uint8_t* __restrict__ state_out,
    int64_t N,
    int T_steps,
    unsigned long long* __restrict__ error_count
) {
    constexpr float BRANCH_STEP = TAU_F / (float)K;

    int shell = (int)(blockIdx.x % 5u);
    int vessel = (int)((blockIdx.x / 5u) % 12u);

    __shared__ float2 s_th[TABLE_W];
    const float2* g_th = tab_th_f2 + shell * TABLE_W;
    for (int i = threadIdx.x; i < TABLE_W; i += blockDim.x) {
        s_th[i] = g_th[i];
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    const float aVal = c_shell_a[shell];
    const float invA = c_shell_inv_a[shell];
    const float half_invA = 0.5f * invA;
    const float invH_invA = INV_H_VESSEL_F * invA;
    const float omega_dt = c_shell_omega_psi[shell] * DT_TAU_F;
    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    float psi_b = psi_base_in[idx];
    float lam0 = lam0_in[idx];
    int s = (int)state_in[idx];
    if (s >= K) s %= K;

    float psi0 = fmaf((float)s, BRANCH_STEP, psi_b);
    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    float om_tau = 0.0f;

    #pragma unroll 1
    for (int st = 1; st <= T_steps; ++st) {
        float step_f = (float)(st & 16383);
        om_tau = step_f * omega_dt;
        float theta = lookup_smem_f2(s_th, psi0 + om_tau);

        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float lam = fmaf(step_f, SWIRL_DT_F, lam0);
        float snl, csl;
        __sincosf(lam, &snl, &csl);

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        zl = w * H_VESSEL_F;
        xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));

        // Live 3D trajectory integral: mathematically forbids skipping any step st
        sum_x += xw;
        sum_y += yw;
        sum_z += zl;
    }

    // Exact 3D geometric readback & verification at final step T_steps
    barrier_3d(xw, yw, zl);
    float dx = xw - x_ring;
    float dy = yw - y_ring;
    float xl_r = fmaf(dx, cn, dy * snp);
    float yl_r = fmaf(-dx, snp, dy * cn);
    float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    float u_rc = fmaxf(u_r, 1e-6f);
    float su_r = u_rc * rsqrtf(u_rc);
    float cos_th = fmaf(-u_r, invA, half_invA);
    float sin_th = (zl * su_r) * invH_invA;
    float th_meas = atan2_fast_pos(sin_th, cos_th);

    // One-time read of tab_psi_f2 from global/L2 at kernel exit
    const float2* g_psi = tab_psi_f2 + shell * TABLE_W;
    float u_p = th_meas * INV_TAU_TAB_F;
    float fl_p = floorf(u_p);
    int i0_p = ((int)fl_p) & (TABLE_W - 1);
    float2 pp = g_psi[i0_p];
    float psi_meas = fmaf(u_p - fl_p, pp.y, pp.x);

    float turn = (psi_meas - (psi_b + om_tau)) * INV_TAU_F;
    float frac_turn = turn - floorf(turn);
    int s_rec = (int)rintf(frac_turn * (float)K);
    if (s_rec >= K) s_rec = 0;

    out_xw[idx] = xw;
    out_yw[idx] = yw;
    out_zl[idx] = zl;
    out_chk[idx] = sum_x + sum_y + sum_z;
    state_out[idx] = (uint8_t)s_rec;

    if (s_rec != s) {
        atomicAdd(error_count, 1ULL);
    }
}

extern "C" {

int configure_particle_kernels() {
    // Request 64 KB shared memory carveout for particles_fused_rw1_kernel so 2 x 32 KB blocks/SM = 100% occupancy!
    cudaError_t err;
    err = cudaFuncSetAttribute(particles_fused_rw1_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_rw1_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_rw1_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    return (int)err;
}

int query_particle_occupancy(int K, int mode) {
    int blocks_per_sm = 0;
    if (mode == 0) {
        if (K == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_rw1_kernel<2>, 512, 0);
        else if (K == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_rw1_kernel<3>, 512, 0);
        else if (K == 12) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_rw1_kernel<12>, 512, 0);
    } else {
        if (K == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_advance_only_kernel<2>, 512, 0);
        else if (K == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_advance_only_kernel<3>, 512, 0);
        else if (K == 12) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, particles_fused_advance_only_kernel<12>, 512, 0);
    }
    return blocks_per_sm;
}

int upload_particle_constants(
    const float* shell_a,
    const float* shell_inv_a,
    const float* shell_omega_psi,
    const float* vessel_cos,
    const float* vessel_sin
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_shell_a, shell_a, 5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_inv_a, shell_inv_a, 5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_omega_psi, shell_omega_psi, 5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float)); return (int)err;
}

int launch_particles_fused_rw1(
    int K,
    const float* psi_base, const float* lam0, const uint8_t* state_in,
    const float2* tab_th_f2, const float2* tab_psi_f2,
    float* out_xw, float* out_yw, float* out_zl, uint8_t* state_out,
    int64_t N, int n_cycles, unsigned long long* error_count,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (K == 2) {
        particles_fused_rw1_kernel<2><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, state_out, N, n_cycles, error_count);
    } else if (K == 3) {
        particles_fused_rw1_kernel<3><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, state_out, N, n_cycles, error_count);
    } else if (K == 12) {
        particles_fused_rw1_kernel<12><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, state_out, N, n_cycles, error_count);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int launch_particles_fused_advance(
    int K,
    const float* psi_base, const float* lam0, const uint8_t* state_in,
    const float2* tab_th_f2, const float2* tab_psi_f2,
    float* out_xw, float* out_yw, float* out_zl, float* out_chk, uint8_t* state_out,
    int64_t N, int T_steps, unsigned long long* error_count,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (K == 2) {
        particles_fused_advance_only_kernel<2><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, out_chk, state_out, N, T_steps, error_count);
    } else if (K == 3) {
        particles_fused_advance_only_kernel<3><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, out_chk, state_out, N, T_steps, error_count);
    } else if (K == 12) {
        particles_fused_advance_only_kernel<12><<<grid, block, 0, stream>>>(
            psi_base, lam0, state_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, out_chk, state_out, N, T_steps, error_count);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

} // extern "C"
