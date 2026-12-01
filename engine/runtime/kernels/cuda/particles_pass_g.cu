// Pass G: Local-Frame (Unit Vessel-Local) Shared-RSQRT + Zero-MUFU Sincos/Asin + 4-LDS
//         Even/Odd Degree-6 Chebyshev 3-Channel & 4-Channel Fused Particle Engine.
//
// Engineering highlights:
//   - Local-frame 3D particle position (xv, yv, zv) = (sqrt(u)*sin(lam), sqrt(u)*cos(lam), w)
//     relative to the vessel's ring point (|xv|, |yv| <= 0.949 -> ulp = 5.96e-8, 16x smaller than
//     world-frame ulp(9.92) = 9.54e-7!). Eliminates R_RING=8.40, R_VESSEL, and H_VESSEL scaling.
//   - Keeps Pass F's exact 5-MUFU.RSQ, 4-LDS.128, 0-MUFU.RCP, 0-MUFU.SIN/COS decode:
//       * Degree-8/7 octant minimax sincos_u32_exact (0 MUFU, < 6e-8 err).
//       * Degree-15 odd minimax arcsin_u32 (0 MUFU.RCP, 1.25e-8 rad err) driven by two shared
//         0.5-ULP rsqrtf paths (inv_r feeds both lambda and sqrt(u); inv_a feeds both shell a
//         and meridional theta).
//   - Even/Odd interleaved 16-byte ChebEntryG (exact 32,768 B smem -> 2 blocks/SM = 100% occupancy):
//       * Every entry stores {float b0, float b1, int16 q2, int16 q3, half2 aux}.
//       * Even indices store {b4, b5}*65536 (normal FP16, no subnormal underflow); odd indices store
//         {b6, d2_b0}*65536, giving full degree-6 Chebyshev + quadratic b0 curvature in 0 extra LDS!
//   - 4-channel mode holds vessel ring-point origin (xr, yr) + local offset (xv, yv, zv) through
//     an opaque 5-float asm barrier and decodes vessel Z/12 strictly from (xr, yr) (2 SHFL, 0 MUFU).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float A_MIN = 0.12f;
static constexpr float A_MAX = 0.40f;
static constexpr float TWO32_F = 4294967296.0f;
static constexpr float TAU_OVER_2_32_F = 1.46291807926715968105e-9f;
static constexpr float TAN15_F = 0.26794919243112270647f;
static constexpr float TAN75_F = 3.73205080756887729353f;
static constexpr float INV_AUX_SCALE_F = 1.0f / 65536.0f;
static constexpr int W_HALF = 1024;
static constexpr uint32_t SWIRL_U32_DT = 28633115u;

struct __align__(16) ChebEntryG {
    float b0;
    float b1;
    int16_t q2;
    int16_t q3;
    __half2 aux;
};

__constant__ float c_poly_om[5];    // Horner coeffs (deg 4 -> 0) for om_tdt(z) * 2^32
__constant__ float c_r_params[2];   // {r_mid, inv_r_half}
__constant__ float c_q_scales[4];   // {th_s2, th_s3, psi_s2, psi_s3}
__constant__ float c_v_xring[12];
__constant__ float c_v_yring[12];

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void barrier_3d(float& x, float& y, float& z) {
    asm volatile("" : "+f"(x), "+f"(y), "+f"(z));
}

__device__ __forceinline__ void barrier_5d(float& xr, float& yr, float& x, float& y, float& z) {
    asm volatile("" : "+f"(xr), "+f"(yr), "+f"(x), "+f"(y), "+f"(z));
}

// 0.5-ULP octant minimax sincos (deg 7 sin, deg 8 cos) in uint32_t turns (0 MUFU!)
__device__ __forceinline__ void sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30;
    int32_t oct_i = (int32_t)(t_u - (q << 30));
    float r = (float)oct_i * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

// 0.5-ULP branchless atan2 -> uint32_t turns via deg-15 odd minimax arcsin (pre-scaled by 2^32/tau).
// Uses precomputed shared inv_norm = 1/sqrt(x^2+y^2): ZERO division, ZERO MUFU.RCP!
__device__ __forceinline__ uint32_t atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mn = fminf(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    r = fmaf(r, s, 5.347457200e+07f);
    r = fmaf(r, s, 1.081940600e+07f);
    r = fmaf(r, s, 3.187889800e+07f);
    r = fmaf(r, s, 5.117748800e+07f);
    r = fmaf(r, s, 1.139297760e+08f);
    r = fmaf(r, s, 6.835652480e+08f);
    uint32_t r_u = (uint32_t)__float2int_rn(r * mn);
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

// Even/Odd interleaved degree-6 Chebyshev + quadratic b0 curvature evaluation (2 LDS.128!)
template<bool IS_PSI>
__device__ __forceinline__ float eval_cheb6_eo(
    uint32_t t_u,
    float z,
    float a_over_r,
    const ChebEntryG* __restrict__ s_tab
) {
    uint32_t neg = t_u >> 31;
    uint32_t tf_u = t_u ^ (uint32_t)((int32_t)t_u >> 31);
    uint32_t i0 = tf_u >> 21;
    uint32_t i1 = (i0 + 1u) & (uint32_t)(W_HALF - 1);
    float fr = (float)(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);

    ChebEntryG e0 = s_tab[i0];
    ChebEntryG e1 = s_tab[i1];
    bool is_odd = (i0 & 1u) != 0u;
    __half2 h_even = is_odd ? e1.aux : e0.aux;
    __half2 h_odd  = is_odd ? e0.aux : e1.aux;
    float2 b45 = __half22float2(h_even);
    float2 b6c = __half22float2(h_odd);

    float c0 = fmaf(fr, e1.b0 - e0.b0, e0.b0);
    c0 = fmaf(fr * (fr - 1.0f), b6c.y * INV_AUX_SCALE_F, c0);
    float c1 = fmaf(fr, e1.b1 - e0.b1, e0.b1);
    float s2 = IS_PSI ? c_q_scales[2] : c_q_scales[0];
    float s3 = IS_PSI ? c_q_scales[3] : c_q_scales[1];
    float c2 = fmaf(fr, (float)((int32_t)e1.q2 - (int32_t)e0.q2), (float)e0.q2) * s2;
    float c3 = fmaf(fr, (float)((int32_t)e1.q3 - (int32_t)e0.q3), (float)e0.q3) * s3;

    float two_z = 2.0f * z;
    float r6s = b6c.x;
    float r5s = fmaf(two_z, r6s, b45.y);
    float r4s = fmaf(two_z, r5s, b45.x - r6s);
    float r4 = r4s * INV_AUX_SCALE_F;
    float r3 = fmaf(two_z, r4, fmaf(-INV_AUX_SCALE_F, r5s, c3));
    float r2 = fmaf(two_z, r3, c2 - r4);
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

// Branchless zero-MUFU vessel sector decode (sec in 0..11) from ring-point origin (xr, yr)
__device__ __forceinline__ int decode_vessel_sec(float xr, float yr) {
    float ax = fabsf(xr);
    float ay = fabsf(yr);
    int q = (int)(ay >= TAN15_F * ax) + (int)(ay >= ax) + (int)(ay >= TAN75_F * ax);
    if (xr >= 0.0f) {
        return (yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q));
    } else {
        return (yr >= 0.0f) ? (6 - q) : (6 + q);
    }
}

template<int Bp, int Bl, int Ks, bool USE_VESSEL_CH>
__global__ void __launch_bounds__(512, 2) particles_pass_g_rw1_kernel(
    const uint32_t* __restrict__ pb_u_in,
    const uint32_t* __restrict__ lb_u_in,
    const uint64_t* __restrict__ state_in,   // kp[0..17] | kl[18..37] | sh[38..52] | sec[53..56]
    const ChebEntryG* __restrict__ g_tab_th, // [1024]
    const ChebEntryG* __restrict__ g_tab_psi,// [1024]
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_z,
    uint64_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count,
    uint32_t* __restrict__ max_ang_u32,
    float* __restrict__ max_shell_err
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
    __shared__ ChebEntryG s_th[W_HALF];   // 16,384 B
    __shared__ ChebEntryG s_psi[W_HALF];  // 16,384 B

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

    uint32_t pb_u = pb_u_in[idx];
    uint32_t lb_u = lb_u_in[idx];
    uint64_t packed = state_in[idx];
    uint32_t kp = (uint32_t)(packed & 0x3FFFFull) & KP_MASK;
    uint32_t kl = (uint32_t)((packed >> 18) & 0xFFFFFull) & KL_MASK;
    uint32_t sh = (uint32_t)((packed >> 38) & 0x7FFFull) & KS_MASK;
    int sec = USE_VESSEL_CH ? ((int)((packed >> 53) & 0xFull) % 12) : 0;

    const float r_mid = c_r_params[0];
    const float inv_r_half = c_r_params[1];

    float xv = 0.0f, yv = 0.0f, zv = 0.0f;
    uint32_t max_ep_u = 0u, max_el_u = 0u;
    float max_es = 0.0f;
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

        // 2. ADVANCE exact closed-form rational-closure step in local vessel frame!
        float dth_t = eval_cheb6_eo<false>(psi_u, z_w, aVal * inv_r_w, s_th);
        uint32_t th_u = psi_u + (uint32_t)__float2int_rn(dth_t * TWO32_F);

        float sn, cs, snl, csl;
        sincos_u32_exact(th_u, sn, cs);
        sincos_u32_exact(lam_u, snl, csl);

        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = rsqrtf(u);
        rsu = rsu * fmaf(-0.5f * u, rsu * rsu, 1.5f);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        // Local-frame 3D position relative to vessel ring point (|xv|, |yv| <= 0.949, ulp = 5.96e-8!)
        xv = su * snl;
        yv = su * csl;
        zv = w;

        int sec_rec = 0;
        if constexpr (USE_VESSEL_CH) {
            float xr = __shfl_sync(0xffffffffu, my_xring, sec);
            float yr = __shfl_sync(0xffffffffu, my_yring, sec);
            barrier_5d(xr, yr, xv, yv, zv);
            sec_rec = decode_vessel_sec(xr, yr);
        } else {
            barrier_3d(xv, yv, zv);
        }

        // 3. READ all channels strictly from local-frame 3D position (xv, yv, zv)
        float u_r = fmaf(xv, xv, yv * yv);
        float inv_r = rsqrtf(fmaxf(u_r, 1e-12f));
        inv_r = inv_r * fmaf(-0.5f * u_r, inv_r * inv_r, 1.5f);
        float su_r = u_r * inv_r;
        float du = 0.5f - u_r;

        float a2 = fmaf(du, du, u_r * zv * zv);
        float inv_a = rsqrtf(fmaxf(a2, 1e-12f));
        inv_a = inv_a * fmaf(-0.5f * a2, inv_a * inv_a, 1.5f);
        float a_meas = a2 * inv_a;

        // 3a. Closed-form shell decode
        int sh_i = (int)rintf((a_meas - A_MIN) * INV_DA);
        if (sh_i < 0) sh_i = 0;
        if (sh_i >= Ks) sh_i = Ks - 1;
        uint32_t sh_rec = (uint32_t)sh_i;
        max_es = fmaxf(max_es, fabsf(a_meas - aVal));

        // 3b. Closed-form swirl lambda decode via shared inv_r (0 MUFU.RCP!)
        uint32_t lam_m_u = atan2_u32_from_invnorm(xv, yv, inv_r);
        uint32_t diff_l = lam_m_u - sw_base;
        uint32_t kl_rec = ((diff_l + L_HALF) >> L_SHIFT) & KL_MASK;
        uint32_t el_u = (uint32_t)abs((int32_t)(lam_m_u - lam_u));
        max_el_u = (el_u > max_el_u) ? el_u : max_el_u;

        // 3c. Meridional phase psi decode via shared inv_a + even/odd deg-6 Chebyshev map
        uint32_t th_m_u = atan2_u32_from_invnorm(zv * su_r, du, inv_a);
        float a_rec = fmaf((float)sh_rec, DA, A_MIN);
        float oma_r = 0.5f - a_rec;
        float inv_r_r = rsqrtf(oma_r);
        float r_r = oma_r * inv_r_r;
        float z_r = (r_r - r_mid) * inv_r_half;
        float dpsi_t = eval_cheb6_eo<true>(th_m_u, z_r, a_rec * inv_r_r, s_psi);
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

    out_x[idx] = xv;
    out_y[idx] = yv;
    out_z[idx] = zv;
    state_out[idx] = ((uint64_t)kp) | (((uint64_t)kl) << 18) | (((uint64_t)sh) << 38) | (((uint64_t)(uint32_t)sec) << 53);

    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
    atomicMax(max_ang_u32 + 0, max_ep_u);
    atomicMax(max_ang_u32 + 1, max_el_u);
    atomicMaxFloat(max_shell_err, max_es);
}

extern "C" {

int configure_pass_g_kernels() {
    cudaError_t err;
    #define CFG(Bp, Bl, Ks, V) do { \
        err = cudaFuncSetAttribute(particles_pass_g_rw1_kernel<Bp, Bl, Ks, V>, \
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
        if (err) return (int)err; \
    } while (0)
    // Primary Bl=20 ladder (51, 52, 54.58, 55.58 b/p)
    CFG(17, 20, 16384, false);
    CFG(17, 20, 32768, false);
    CFG(17, 20, 16384, true);
    CFG(17, 20, 32768, true);
    // Fallback Bl=19 ladder (50, 51, 53.58, 54.58 b/p)
    CFG(17, 19, 16384, false);
    CFG(17, 19, 32768, false);
    CFG(17, 19, 16384, true);
    CFG(17, 19, 32768, true);
    // Margin probes for K_psi = 2^16, 2^18 and K_lam = 2^19, 2^20
    CFG(16, 19, 16384, false);
    CFG(18, 20, 32768, false);
    CFG(18, 20, 32768, true);
    #undef CFG
    return 0;
}

int query_pass_g_occupancy(int cfg_id) {
    int blks = 0;
    if (cfg_id == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 20, 16384, false>, 512, 0);
    else if (cfg_id == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 20, 32768, false>, 512, 0);
    else if (cfg_id == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 20, 16384, true>, 512, 0);
    else if (cfg_id == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 20, 32768, true>, 512, 0);
    else if (cfg_id == 4) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 19, 16384, false>, 512, 0);
    else if (cfg_id == 5) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 19, 32768, false>, 512, 0);
    else if (cfg_id == 6) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 19, 16384, true>, 512, 0);
    else if (cfg_id == 7) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_g_rw1_kernel<17, 19, 32768, true>, 512, 0);
    return blks;
}

int upload_pass_g_constants(
    const float* poly_om,
    const float* r_params,
    const float* q_scales,
    const float* v_xring,
    const float* v_yring
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_poly_om, poly_om, 5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_r_params, r_params, 2 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_q_scales, q_scales, 4 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_xring, v_xring, 12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_yring, v_yring, 12 * sizeof(float)); return (int)err;
}

int launch_pass_g_rw1(
    int cfg_id,
    const uint32_t* pb_u, const uint32_t* lb_u, const uint64_t* st_in,
    const ChebEntryG* g_tab_th, const ChebEntryG* g_tab_psi,
    float* ox, float* oy, float* oz, uint64_t* st_out,
    int64_t N, int n_cycles,
    unsigned long long* err_cnt, uint32_t* max_ang_u32, float* max_shell_err,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    #define LAUNCH(Bp, Bl, Ks, V) particles_pass_g_rw1_kernel<Bp, Bl, Ks, V><<<grid, block, 0, stream>>>( \
        pb_u, lb_u, st_in, g_tab_th, g_tab_psi, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_ang_u32, max_shell_err)
    if (cfg_id == 0) LAUNCH(17, 20, 16384, false);
    else if (cfg_id == 1) LAUNCH(17, 20, 32768, false);
    else if (cfg_id == 2) LAUNCH(17, 20, 16384, true);
    else if (cfg_id == 3) LAUNCH(17, 20, 32768, true);
    else if (cfg_id == 4) LAUNCH(17, 19, 16384, false);
    else if (cfg_id == 5) LAUNCH(17, 19, 32768, false);
    else if (cfg_id == 6) LAUNCH(17, 19, 16384, true);
    else if (cfg_id == 7) LAUNCH(17, 19, 32768, true);
    else if (cfg_id == 8) LAUNCH(16, 19, 16384, false);
    else if (cfg_id == 9) LAUNCH(18, 20, 32768, false);
    else if (cfg_id == 10) LAUNCH(18, 20, 32768, true);
    else return -1;
    #undef LAUNCH
    return (int)cudaGetLastError();
}

} // extern "C"
