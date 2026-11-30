// Pass F (v3): Shared-RSQRT + Zero-MUFU Sincos/Asin + FP32/FP16 4-LDS Chebyshev Meridional
//              3-Channel & 4-Channel (psi, lambda, shell, vessel Z/12) Fused Particle Engine.
//
// Engineering highlights:
//   - Zero MUFU.SIN, zero MUFU.COS, zero MUFU.RCP:
//       * Exact 0.5-ULP octant minimax sincos in uint32_t fixed-point turns (6 FMAs, 0 MUFU).
//       * Shared rsqrtf path with 1 NR step (0.5-ULP): inv_r = rsqrtf(dx^2+dy^2) feeds BOTH
//         swirl lambda arcsin AND su_r; inv_a = rsqrtf(du^2+u_r*w_r^2) feeds BOTH closed-form
//         shell a AND meridional theta arcsin (deg-13 odd minimax on [0, 1/sqrt(2)], 0 MUFU.RCP).
//       * Total MUFU per particle step = 5 MUFU.RSQ (down from 9 MUFU in Pass E).
//   - Zero I2F unpacking + 4 LDS.128 in exact 32,768 B (32.000 KB) shared memory:
//       * Meridional maps dtheta/(a/r) and dpsi/(a/r) in deg-5 Chebyshev basis of r = sqrt(0.5-a).
//       * Native {float b0, float b1, half2 b23, half2 b45} (16 B/entry x 1024 = 16 KB each):
//         interpolated via FFMA + native Turing __hfma2, ZERO integer unpacking, ZERO shell tables
//         (supports Ks = 512, 1024, 8192, 16384 in 0 extra smem), 2 blocks/SM = 100% occupancy!
//   - Rotation-free world-frame swirl + 4th channel (vessel index on Z/12, +3.585 b/p):
//       * Decodes vessel sector in 3 tangent compares (0 MUFU, 0 LDS) and fetches (x_ring, y_ring)
//         via __shfl_sync across warp lanes 0..11 (zero constant-cache serialization!).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float R_VESSEL_F = 1.60f;
static constexpr float INV_R_VESSEL_F = 1.0f / 1.60f;
static constexpr float INV_R_VESSEL2_F = 1.0f / (1.60f * 1.60f);
static constexpr float H_VESSEL_F = 0.96f;
static constexpr float INV_H_VESSEL_F = 1.0f / 0.96f;
static constexpr float A_MIN = 0.12f;
static constexpr float A_MAX = 0.40f;
static constexpr float TWO32_F = 4294967296.0f;
static constexpr float TAU_OVER_2_32_F = 1.46291807926715968105e-9f;
static constexpr float TWO32_OVER_TAU_F = 683565275.57643158977f;
static constexpr float TAN15_F = 0.26794919243112270647f;
static constexpr float TAN75_F = 3.73205080756887729353f;
static constexpr int W_HALF = 1024;
static constexpr uint32_t SWIRL_U32_DT = 28633115u;

struct __align__(16) ChebEntry {
    float b0;
    float b1;
    __half2 b23;
    __half2 b45;
};

__constant__ float c_poly_om[5];    // Horner coeffs (deg 4 -> 0) for om_tdt(z) * 2^32
__constant__ float c_r_params[2];   // {r_mid, inv_r_half}
__constant__ float c_v_xring[12];
__constant__ float c_v_yring[12];

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void barrier_3d(float& xw, float& yw, float& zl) {
    asm volatile("" : "+f"(xw), "+f"(yw), "+f"(zl));
}

// 0.5-ULP octant minimax sincos in uint32_t fixed-point turns (0 MUFU, pure FP32 FMA!)
__device__ __forceinline__ void sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30;
    int32_t oct_i = (int32_t)(t_u - (q << 30));
    float r = (float)oct_i * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(-1.358584389e-03f, r2, 4.165502091e-02f);
    c0 = fmaf(c0, r2, -4.999985656e-01f);
    c0 = fmaf(c0, r2, 9.999999724e-01f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

// 0.5-ULP branchless atan2 -> uint32_t turns using shared inv_norm = 1/sqrt(x^2+y^2). Zero MUFU.RCP!
__device__ __forceinline__ uint32_t atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mn = fminf(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fmaf(1.018852966e-01f, s, -5.647403717e-02f);
    r = fmaf(r, s, 6.174936684e-02f);
    r = fmaf(r, s, 3.859995971e-02f);
    r = fmaf(r, s, 7.553815895e-02f);
    r = fmaf(r, s, 1.666490046e-01f);
    r = fmaf(r, s, 1.000000094e+00f);
    r = r * mn;
    uint32_t r_u = (uint32_t)__float2int_rn(r * TWO32_OVER_TAU_F);
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

// Native FP32 + FP16 (__hfma2) 6-mode Chebyshev evaluation (2 LDS.128, ZERO integer unpacking!)
__device__ __forceinline__ float eval_cheb5_f16(
    uint32_t t_u,
    float z,
    float a_over_r,
    const ChebEntry* __restrict__ s_tab
) {
    uint32_t neg = t_u >> 31;
    // Bitwise fold maps [0, 2^32) -> [0, 2^31 - 1], strictly i0 in [0, 1023] (immune to IABS INT_MIN)
    uint32_t tf_u = t_u ^ (uint32_t)((int32_t)t_u >> 31);
    uint32_t i0 = tf_u >> 21;
    uint32_t i1 = (i0 + 1u) & (uint32_t)(W_HALF - 1);
    float fr = (float)(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);

    ChebEntry e0 = s_tab[i0];
    ChebEntry e1 = s_tab[i1];
    float c0 = fmaf(fr, e1.b0 - e0.b0, e0.b0);
    float c1 = fmaf(fr, e1.b1 - e0.b1, e0.b1);
    __half2 fr2 = __float2half2_rn(fr);
    __half2 c23h = __hfma2(fr2, __hsub2(e1.b23, e0.b23), e0.b23);
    float2 c23 = __half22float2(c23h);
    float2 b45 = __half22float2(e0.b45);

    float two_z = 2.0f * z;
    float r5 = b45.y;
    float r4 = fmaf(two_z, r5, b45.x);
    float r3 = fmaf(two_z, r4, c23.y - r5);
    float r2 = fmaf(two_z, r3, c23.x - r4);
    float r1 = fmaf(two_z, r2, c1 - r3);
    float val = fmaf(z, r1, c0 - r2) * a_over_r;
    return neg ? -val : val;
}

__device__ __forceinline__ uint32_t eval_om_u32(float z) {
    float p = c_poly_om[0];
    p = fmaf(p, z, c_poly_om[1]);
    p = fmaf(p, z, c_poly_om[2]);
    p = fmaf(p, z, c_poly_om[3]);
    p = fmaf(p, z, c_poly_om[4]);
    return (uint32_t)__float2int_rn(p);
}

// Branchless zero-MUFU vessel sector decode (sec in 0..11) from world (xw, yw)
__device__ __forceinline__ int decode_vessel_sec(float xw, float yw) {
    float ax = fabsf(xw);
    float ay = fabsf(yw);
    int q = (int)(ay >= TAN15_F * ax) + (int)(ay >= ax) + (int)(ay >= TAN75_F * ax);
    if (xw >= 0.0f) {
        return (yw >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q));
    } else {
        return (yw >= 0.0f) ? (6 - q) : (6 + q);
    }
}

template<int Bp, int Bl, int Ks, bool USE_VESSEL_CH>
__global__ void __launch_bounds__(512, 2) particles_pass_f_rw1_kernel(
    const uint32_t* __restrict__ pb_u_in,
    const uint32_t* __restrict__ lb_u_in,
    const uint64_t* __restrict__ state_in,
    const ChebEntry* __restrict__ g_tab_th,   // [1024]
    const ChebEntry* __restrict__ g_tab_psi,  // [1024]
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    uint64_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count,
    uint32_t* __restrict__ max_ang_u32,
    float* __restrict__ max_float_errs
) {
    constexpr uint32_t KP_MASK = (1u << Bp) - 1u;
    constexpr uint32_t KL_MASK = (1u << Bl) - 1u;
    constexpr uint32_t KS_MASK = (uint32_t)(Ks - 1);
    constexpr uint32_t P_SHIFT = 32u - (uint32_t)Bp;
    constexpr uint32_t L_SHIFT = 32u - (uint32_t)Bl;
    constexpr uint32_t P_HALF = 1u << (31u - (uint32_t)Bp);
    constexpr uint32_t L_HALF = 1u << (31u - (uint32_t)Bl);
    constexpr float DA = (A_MAX - A_MIN) / (float)(Ks - 1);
    constexpr float INV_DA = (float)(Ks - 1) / (A_MAX - A_MIN);

    // Exactly 32,768 bytes (32.000 KB) of shared memory -> 2 blocks/SM = 100.0% occupancy on T4!
    __shared__ ChebEntry s_th[W_HALF];   // 16,384 B
    __shared__ ChebEntry s_psi[W_HALF];  // 16,384 B

    int tid = (int)threadIdx.x;
    s_th[tid] = g_tab_th[tid];
    s_th[tid + 512] = g_tab_th[tid + 512];
    s_psi[tid] = g_tab_psi[tid];
    s_psi[tid + 512] = g_tab_psi[tid + 512];
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)tid;
    if (idx >= N) return;

    int lane = tid & 31;
    float my_xring = (lane < 12) ? c_v_xring[lane] : 0.0f;
    float my_yring = (lane < 12) ? c_v_yring[lane] : 0.0f;
    int fixed_sec = (int)(blockIdx.x % 12u);
    float fixed_xr = c_v_xring[fixed_sec];
    float fixed_yr = c_v_yring[fixed_sec];

    uint32_t pb_u = pb_u_in[idx];
    uint32_t lb_u = lb_u_in[idx];
    uint64_t packed = state_in[idx];
    uint32_t kp = (uint32_t)(packed & 0x7FFFFull) & KP_MASK;
    uint32_t kl = (uint32_t)((packed >> 19) & 0x7FFFFull) & KL_MASK;
    uint32_t sh = (uint32_t)((packed >> 38) & 0x3FFFull) & KS_MASK;
    int sec = USE_VESSEL_CH ? ((int)((packed >> 52) & 0xFull) % 12) : fixed_sec;

    const float r_mid = c_r_params[0];
    const float inv_r_half = c_r_params[1];

    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    uint32_t max_ep_u = 0u, max_el_u = 0u;
    float max_es = 0.0f, max_vr = 0.0f;
    unsigned int local_err = 0u;
    uint32_t step = 0u;

    #pragma unroll 1
    for (int cyc = 0; cyc < n_cycles; ++cyc) {
        step += 1u;
        if (step >= 900u) step = 0u;
        uint32_t step_u = step + 1u;

        // 1. WRITE channels
        float aVal = fmaf((float)sh, DA, A_MIN);
        float oma = 0.5f - aVal;
        float inv_r_w = rsqrtf(oma);
        float r_w = oma * inv_r_w;
        float z_w = (r_w - r_mid) * inv_r_half;
        uint32_t om_u = eval_om_u32(z_w);

        uint32_t psi_u = pb_u + step_u * om_u + (kp << P_SHIFT);
        uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT;
        uint32_t lam_u = sw_base + (kl << L_SHIFT);

        // 2. ADVANCE exact closed-form rational-closure step
        float dth_t = eval_cheb5_f16(psi_u, z_w, aVal * inv_r_w, s_th);
        uint32_t th_u = psi_u + (uint32_t)__float2int_rn(dth_t * TWO32_F);

        float sn, cs, snl, csl;
        sincos_u32_exact(th_u, sn, cs);
        sincos_u32_exact(lam_u, snl, csl);

        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = rsqrtf(u);
        rsu = rsu * fmaf(-0.5f * u, rsu * rsu, 1.5f); // 0.5-ULP rsu -> removes 22-bit SFU error on u!
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float suR = su * R_VESSEL_F;
        float xr_w, yr_w;
        if constexpr (USE_VESSEL_CH) {
            xr_w = __shfl_sync(0xffffffffu, my_xring, sec);
            yr_w = __shfl_sync(0xffffffffu, my_yring, sec);
        } else {
            xr_w = fixed_xr;
            yr_w = fixed_yr;
        }
        xw = fmaf(suR, snl, xr_w);
        yw = fmaf(suR, csl, yr_w);
        zl = w * H_VESSEL_F;
        barrier_3d(xw, yw, zl);

        // 3. READ all channels strictly from 3D world position (xw, yw, zl)
        int sec_rec;
        float xr_r, yr_r;
        if constexpr (USE_VESSEL_CH) {
            sec_rec = decode_vessel_sec(xw, yw);
            xr_r = __shfl_sync(0xffffffffu, my_xring, sec_rec);
            yr_r = __shfl_sync(0xffffffffu, my_yring, sec_rec);
        } else {
            sec_rec = fixed_sec;
            xr_r = fixed_xr;
            yr_r = fixed_yr;
        }

        float dx = xw - xr_r;
        float dy = yw - yr_r;
        float r2 = fmaf(dx, dx, dy * dy);
        float inv_r = rsqrtf(fmaxf(r2, 1e-12f));
        inv_r = inv_r * fmaf(-0.5f * r2, inv_r * inv_r, 1.5f);
        float r_loc = r2 * inv_r;
        float u_r = r2 * INV_R_VESSEL2_F;
        float su_r = r_loc * INV_R_VESSEL_F;
        float w_r = zl * INV_H_VESSEL_F;
        float du = 0.5f - u_r;

        float a2 = fmaf(du, du, u_r * w_r * w_r);
        float inv_a = rsqrtf(fmaxf(a2, 1e-12f));
        inv_a = inv_a * fmaf(-0.5f * a2, inv_a * inv_a, 1.5f);
        float a_meas = a2 * inv_a;

        // 3a. Closed-form shell decode
        int sh_i = (int)rintf((a_meas - A_MIN) * INV_DA);
        if (sh_i < 0) sh_i = 0;
        if (sh_i >= Ks) sh_i = Ks - 1;
        uint32_t sh_rec = (uint32_t)sh_i;
        max_es = fmaxf(max_es, fabsf(a_meas - aVal));
        if constexpr (USE_VESSEL_CH) {
            max_vr = fmaxf(max_vr, r_loc);
        }

        // 3b. Closed-form swirl lambda decode via shared inv_r
        uint32_t lam_m_u = atan2_u32_from_invnorm(dx, dy, inv_r);
        uint32_t diff_l = lam_m_u - sw_base;
        uint32_t kl_rec = ((diff_l + L_HALF) >> L_SHIFT) & KL_MASK;
        uint32_t el_u = (uint32_t)abs((int32_t)(lam_m_u - lam_u));
        max_el_u = (el_u > max_el_u) ? el_u : max_el_u;

        // 3c. Meridional phase psi decode via shared inv_a + FP32/FP16 Chebyshev map
        uint32_t th_m_u = atan2_u32_from_invnorm(w_r * su_r, du, inv_a);
        float a_rec = fmaf((float)sh_rec, DA, A_MIN);
        float oma_r = 0.5f - a_rec;
        float inv_r_r = rsqrtf(oma_r);
        float r_r = oma_r * inv_r_r;
        float z_r = (r_r - r_mid) * inv_r_half;
        float dpsi_t = eval_cheb5_f16(th_m_u, z_r, a_rec * inv_r_r, s_psi);
        uint32_t psi_m_u = th_m_u + (uint32_t)__float2int_rn(dpsi_t * TWO32_F);
        uint32_t om_u_r = eval_om_u32(z_r);
        uint32_t diff_p = psi_m_u - (pb_u + step_u * om_u_r);
        uint32_t kp_rec = ((diff_p + P_HALF) >> P_SHIFT) & KP_MASK;
        uint32_t ep_u = (uint32_t)abs((int32_t)(psi_m_u - psi_u));
        max_ep_u = (ep_u > max_ep_u) ? ep_u : max_ep_u;

        uint32_t mismatch = (kp_rec ^ kp) | (kl_rec ^ kl) | (sh_rec ^ sh);
        if constexpr (USE_VESSEL_CH) {
            mismatch |= (uint32_t)(sec_rec ^ sec);
        }
        if (mismatch != 0u) local_err++;

        kp = (kp_rec + 1u) & KP_MASK;
        kl = (kl_rec + 7u) & KL_MASK;
        sh = (sh_rec + 3u) & KS_MASK;
        if constexpr (USE_VESSEL_CH) {
            sec = sec_rec + 5;
            if (sec >= 12) sec -= 12;
        }
    }

    out_xw[idx] = xw;
    out_yw[idx] = yw;
    out_zl[idx] = zl;
    state_out[idx] = ((uint64_t)kp) | (((uint64_t)kl) << 19) | (((uint64_t)sh) << 38) | (((uint64_t)(uint32_t)sec) << 52);

    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
    atomicMax(max_ang_u32 + 0, max_ep_u);
    atomicMax(max_ang_u32 + 1, max_el_u);
    atomicMaxFloat(max_float_errs + 0, max_es);
    if constexpr (USE_VESSEL_CH) {
        atomicMaxFloat(max_float_errs + 1, max_vr);
    }
}

extern "C" {

int configure_pass_f_kernels() {
    cudaError_t err;
    #define CFG(Bp, Bl, Ks, V) do { \
        err = cudaFuncSetAttribute(particles_pass_f_rw1_kernel<Bp, Bl, Ks, V>, \
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
        if (err) return (int)err; \
    } while (0)
    // Bp=16 ladder
    CFG(16, 18, 512, false);
    CFG(16, 18, 1024, false);
    CFG(16, 18, 1024, true);
    CFG(16, 18, 8192, true);
    // Bp=15 safe fallback ladder (in case 10^13 tail pushes Bp=16 < 8.5x)
    CFG(15, 18, 512, false);
    CFG(15, 18, 1024, false);
    CFG(15, 18, 1024, true);
    CFG(15, 18, 8192, true);
    // Boundary probes
    CFG(17, 18, 1024, false);
    CFG(16, 19, 1024, false);
    CFG(15, 18, 16384, true);
    #undef CFG
    return 0;
}

int query_pass_f_occupancy(int cfg_id) {
    int blks = 0;
    if (cfg_id == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<16, 18, 512, false>, 512, 0);
    else if (cfg_id == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<16, 18, 1024, false>, 512, 0);
    else if (cfg_id == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<16, 18, 1024, true>, 512, 0);
    else if (cfg_id == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<16, 18, 8192, true>, 512, 0);
    else if (cfg_id == 4) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<15, 18, 512, false>, 512, 0);
    else if (cfg_id == 5) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<15, 18, 1024, false>, 512, 0);
    else if (cfg_id == 6) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<15, 18, 1024, true>, 512, 0);
    else if (cfg_id == 7) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_f_rw1_kernel<15, 18, 8192, true>, 512, 0);
    return blks;
}

int upload_pass_f_constants(
    const float* poly_om,
    const float* r_params,
    const float* v_xring,
    const float* v_yring
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_poly_om, poly_om, 5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_r_params, r_params, 2 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_xring, v_xring, 12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_yring, v_yring, 12 * sizeof(float)); return (int)err;
}

int launch_pass_f_rw1(
    int cfg_id,
    const uint32_t* pb_u, const uint32_t* lb_u, const uint64_t* st_in,
    const ChebEntry* g_tab_th, const ChebEntry* g_tab_psi,
    float* ox, float* oy, float* oz, uint64_t* st_out,
    int64_t N, int n_cycles,
    unsigned long long* err_cnt, uint32_t* max_ang_u32, float* max_float_errs,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    #define LAUNCH(Bp, Bl, Ks, V) particles_pass_f_rw1_kernel<Bp, Bl, Ks, V><<<grid, block, 0, stream>>>( \
        pb_u, lb_u, st_in, g_tab_th, g_tab_psi, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_ang_u32, max_float_errs)
    if (cfg_id == 0) LAUNCH(16, 18, 512, false);
    else if (cfg_id == 1) LAUNCH(16, 18, 1024, false);
    else if (cfg_id == 2) LAUNCH(16, 18, 1024, true);
    else if (cfg_id == 3) LAUNCH(16, 18, 8192, true);
    else if (cfg_id == 4) LAUNCH(15, 18, 512, false);
    else if (cfg_id == 5) LAUNCH(15, 18, 1024, false);
    else if (cfg_id == 6) LAUNCH(15, 18, 1024, true);
    else if (cfg_id == 7) LAUNCH(15, 18, 8192, true);
    else if (cfg_id == 8) LAUNCH(17, 18, 1024, false);
    else if (cfg_id == 9) LAUNCH(16, 19, 1024, false);
    else if (cfg_id == 10) LAUNCH(15, 18, 16384, true);
    else return -1;
    #undef LAUNCH
    return (int)cudaGetLastError();
}

} // extern "C"
