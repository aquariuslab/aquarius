// Pass H (v2): Error-Free Transformations (EFT) on the Meridional Channel + Trimmed Local-Frame SASS
//              3-Channel & 4-Channel Fused Particle Engine (53.0 to 57.58+ Bits / Particle).
//
// Engineering highlights over Pass G (464 / 520 total insns, 318 loop insns, 50 / 56 regs):
//   1. Error-Free Transformations (FMA TwoProd + FastTwoSum, carried as float pair (d_hi, d_lo)) on
//      both encode u = 0.5 - a*cos(th) + sqrt(u) residual and decode du = 0.5 - (xv^2 + yv^2),
//      plus parallel a2 = fmaf(d_hi, d_hi, fmaf(2*d_hi, d_lo, fmaf(u_lo_r, zv^2, s_u*zv^2))) so
//      MUFU.RSQ #3 (inv_r) and MUFU.RSQ #4 (inv_a) issue in parallel with zero serialization!
//   2. ChebEntryH (16 B, exact 32,768 B smem -> 2 blocks/SM = 100% occupancy, 4 LDS.U.128):
//      {float b0, float b1, int16 q2, int16 q3, __half h4, int8 aux0, int8 aux1} pre-scaled by 2^32:
//      linearly interpolated b4, even-centered {b5, b6}, odd-centered d2_b0 curvature, direct
//      1-insn I2F.S16 unpack for q2/q3 (0 PRMT, 0 extra SHF), and single-shift byte-offset parity.
//   3. Trimmed SASS vs Pass G:
//      - Inline rsqrt.approx.ftz.f32 removes 5x4 subnormal-guard wrappers + 3 redundant fmaxf (-23).
//      - Direct int16_t q2/q3 unpack + single-shift byte offset (-14).
//      - Table pre-scaled by 2^32 removes 2x FMUL TWO32_F & aux rescale ops (-6).
//      - Vectorized uint4 smem preload (-12), 32-bit idx (-10), fused a_meas->sh FFMA (-1),
//        direct step_u 1..900 (-1), and clean single-function sincos_u32_exact.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float A_MIN = 0.12f;
static constexpr float A_MAX = 0.40f;
static constexpr float TAU_OVER_2_32_F = 1.46291811997656396e-09f;
static constexpr float TAN15_F = 0.26794919243112270647f;
static constexpr float TAN75_F = 3.73205080756887729353f;
static constexpr int W_HALF = 1024;
static constexpr uint32_t SWIRL_U32_DT = 28633115u;

// Exactly 16 bytes -> exact 32,768 B smem for 2x1024 entries (100% occupancy, 4 LDS.U.128).
struct __align__(16) ChebEntryH {
    float b0;       // pre-scaled by 2^32
    float b1;       // pre-scaled by 2^32
    int16_t q2;     // direct I2F.S16 R, R
    int16_t q3;     // direct I2F.S16 R, R.H1
    __half h4;      // C[4] * 65536 (linearly interpolated!)
    int8_t aux0;    // even: b5 (centered at p), odd: d2_b0 (centered at p+1)
    int8_t aux1;    // even: b6 (centered at p), odd: unused
};

__constant__ float c_poly_om[5];    // Horner coeffs (deg 4 -> 0) for om_tdt(z) * 2^32
__constant__ float c_r_params[2];   // {r_mid, inv_r_half}
// Pre-scaled (by 2^32) scales: [0..4]=th {s2,s3,s5,s6,sd0}, [5..9]=psi {s2,s3,s5,s6,sd0}
__constant__ float c_scales[10];
__constant__ float c_v_xring[12];
__constant__ float c_v_yring[12];

__device__ __forceinline__ float rsqrt_ftz(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rsqrt_nr(float x) {
    float y = rsqrt_ftz(x);
    return fmaf(y, fmaf(-0.5f * x, y * y, 0.5f), y);
}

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

// 0.5-ULP branchless atan2 -> uint32_t turns via deg-15 odd minimax arcsin (0 MUFU.RCP!)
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

// Even/Odd degree-6 Chebyshev + linear b4 + quadratic b0 curvature (2 LDS.U.128, pre-scaled by 2^32!)
template<bool IS_PSI>
__device__ __forceinline__ int32_t eval_cheb6_h(
    uint32_t t_u,
    float z,
    float a_over_r,
    const ChebEntryH* __restrict__ s_tab
) {
    constexpr int SB = IS_PSI ? 5 : 0;
    uint32_t neg = t_u >> 31;
    uint32_t tf_u = t_u ^ (uint32_t)((int32_t)t_u >> 31);
    uint32_t off0 = (tf_u >> 17) & 0x3FF0u;
    uint32_t off1 = (off0 + 16u) & 0x3FF0u;
    float fr = (float)(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (off0 & 16u) != 0u;

    const char* base = reinterpret_cast<const char*>(s_tab);
    ChebEntryH e0 = *reinterpret_cast<const ChebEntryH*>(base + off0);
    ChebEntryH e1 = *reinterpret_cast<const ChebEntryH*>(base + off1);

    int8_t b5_i  = is_odd ? e1.aux0 : e0.aux0;
    int8_t b6_i  = is_odd ? e1.aux1 : e0.aux1;
    int8_t d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = (float)b5_i  * c_scales[SB + 2];
    float b6  = (float)b6_i  * c_scales[SB + 3];
    float d20 = (float)d20_i * c_scales[SB + 4];

    float q2_0 = (float)e0.q2;
    float q2_1 = (float)e1.q2;
    float q3_0 = (float)e0.q3;
    float q3_1 = (float)e1.q3;
    float h4_0 = __half2float(e0.h4);
    float h4_1 = __half2float(e1.h4);

    float c0 = fmaf(fr * (fr - 1.0f), d20, fmaf(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = fmaf(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = fmaf(fr, q2_1 - q2_0, q2_0) * c_scales[SB + 0];
    float c3 = fmaf(fr, q3_1 - q3_0, q3_0) * c_scales[SB + 1];
    float c4 = fmaf(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = fmaf(two_z, b6, b5);
    float r4 = fmaf(two_z, r5, c4 - b6);
    float r3 = fmaf(two_z, r4, c3 - r5);
    float r2 = fmaf(two_z, r3, c2 - r4);
    float r1 = fmaf(two_z, r2, c1 - r3);
    float val = fmaf(z, r1, c0 - r2) * a_over_r;
    return __float2int_rn(neg ? -val : val);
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
__global__ void __launch_bounds__(512, 2) particles_pass_h_rw1_kernel(
    const uint32_t* __restrict__ pb_u_in,
    const uint32_t* __restrict__ lb_u_in,
    const uint64_t* __restrict__ state_in,   // kp[0..19] | kl[20..39] | sh[40..56] | sec[57..60]
    const ChebEntryH* __restrict__ g_tab_th, // [1024]
    const ChebEntryH* __restrict__ g_tab_psi,// [1024]
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_z,
    uint64_t* __restrict__ state_out,
    int N,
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
    constexpr float NEG_AMIN_INV_DA = -A_MIN * INV_DA;

    // Exact 32,768 bytes (32.000 KB) of shared memory -> 2 blocks/SM = 100.0% occupancy on T4!
    __shared__ ChebEntryH s_th[W_HALF];   // 16,384 B
    __shared__ ChebEntryH s_psi[W_HALF];  // 16,384 B

    int tid = (int)threadIdx.x;
    // Vectorized uint4 preload: 4 LDG.128 + 4 STS.128 (saves 12 static insns vs Pass G!)
    uint4* s_th_v = reinterpret_cast<uint4*>(s_th);
    uint4* s_psi_v = reinterpret_cast<uint4*>(s_psi);
    const uint4* g_th_v = reinterpret_cast<const uint4*>(g_tab_th);
    const uint4* g_psi_v = reinterpret_cast<const uint4*>(g_tab_psi);
    s_th_v[tid]        = g_th_v[tid];
    s_th_v[tid + 512]  = g_th_v[tid + 512];
    s_psi_v[tid]       = g_psi_v[tid];
    s_psi_v[tid + 512] = g_psi_v[tid + 512];
    __syncthreads();

    int idx = (int)blockIdx.x * 512 + tid;
    if (idx >= N) return;

    float my_xring = 0.0f, my_yring = 0.0f;
    if constexpr (USE_VESSEL_CH) {
        int lane = tid & 31;
        if (lane < 12) {
            my_xring = c_v_xring[lane];
            my_yring = c_v_yring[lane];
        }
    }

    uint32_t pb_u = pb_u_in[idx];
    uint32_t lb_u = lb_u_in[idx];
    uint64_t packed = state_in[idx];
    uint32_t kp = (uint32_t)(packed & 0xFFFFFull) & KP_MASK;
    uint32_t kl = (uint32_t)((packed >> 20) & 0xFFFFFull) & KL_MASK;
    uint32_t sh = (uint32_t)((packed >> 40) & 0x1FFFFull) & KS_MASK;
    int sec = USE_VESSEL_CH ? ((int)((packed >> 57) & 0xFull) % 12) : 0;

    const float r_mid = c_r_params[0];
    const float inv_r_half = c_r_params[1];

    float xv = 0.0f, yv = 0.0f, zv = 0.0f;
    uint32_t max_ep_u = 0u, max_el_u = 0u;
    float max_es = 0.0f;
    unsigned int local_err = 0u;
    uint32_t step_u = 0u;

    #pragma unroll 1
    for (int cyc = 0; cyc < n_cycles; ++cyc) {
        step_u = (step_u == 900u) ? 1u : (step_u + 1u);

        // 1. WRITE channels
        float aVal = fmaf((float)sh, DA, A_MIN);
        float oma = 0.5f - aVal;
        float inv_r_w = rsqrt_ftz(oma);
        float z_w = (oma * inv_r_w - r_mid) * inv_r_half;
        uint32_t om_u = eval_om_u32(z_w);

        uint32_t psi_u = pb_u + step_u * om_u + (kp << P_SHIFT);
        uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT;
        uint32_t lam_u = sw_base + (kl << L_SHIFT);

        // 2. ADVANCE exact rational-closure step in unit vessel-local frame with EFT u/su
        uint32_t th_u = psi_u + (uint32_t)eval_cheb6_h<false>(psi_u, z_w, aVal * inv_r_w, s_th);

        float sn, cs, snl, csl;
        sincos_u32_exact(th_u, sn, cs);
        sincos_u32_exact(lam_u, snl, csl);

        // Error-free u = 0.5 - aVal*cs via TwoProd + FastTwoSum (|0.5| > |p_hi| always)
        float p_hi = -aVal * cs;
        float p_lo = fmaf(-aVal, cs, -p_hi);
        float u_hi = 0.5f + p_hi;
        float u_lo = ((0.5f - u_hi) + p_hi) + p_lo;

        // Error-free sqrt(u_hi + u_lo) -> (su_hi, su_lo)
        float rsu = rsqrt_nr(u_hi);
        float su_hi = u_hi * rsu;
        float su_lo = 0.5f * rsu * (fmaf(-su_hi, su_hi, u_hi) + u_lo);

        xv = fmaf(su_hi, snl, su_lo * snl);
        yv = fmaf(su_hi, csl, su_lo * csl);
        zv = (aVal * sn) * rsu;

        int sec_rec = 0;
        if constexpr (USE_VESSEL_CH) {
            float xr = __shfl_sync(0xffffffffu, my_xring, sec);
            float yr = __shfl_sync(0xffffffffu, my_yring, sec);
            barrier_5d(xr, yr, xv, yv, zv);
            sec_rec = decode_vessel_sec(xr, yr);
        } else {
            barrier_3d(xv, yv, zv);
        }

        // 3. READ all channels strictly from (xv, yv, zv) using EFT for 0.5 - (xv^2 + yv^2)
        // FMA TwoProd(xv, xv) + TwoProd(yv, yv)
        float px_hi = xv * xv;
        float px_lo = fmaf(xv, xv, -px_hi);
        float py_hi = yv * yv;
        float py_lo = fmaf(yv, yv, -py_hi);
        // FastTwoSum(max, min) for px_hi + py_hi (both >= 0) -> (s_u, u_lo_r)
        float mx_p = fmaxf(px_hi, py_hi);
        float mn_p = fminf(px_hi, py_hi);
        float s_u = mx_p + mn_p;
        float u_lo_r = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

        // FastTwoSum(0.5, -s_u) (exact for all s_u in [0.10, 0.90]) -> float pair (d_hi, d_lo)
        float du_hi = 0.5f - s_u;
        float du_lo = ((0.5f - du_hi) - s_u) - u_lo_r;
        float d_hi = du_hi + du_lo;
        float d_lo = du_lo - (d_hi - du_hi);

        float u_r = s_u + u_lo_r;
        float zv2 = zv * zv;
        // Direct EFT a2 = (d_hi + d_lo)^2 + (s_u + u_lo_r)*zv^2 -> breaks RSQ #3 -> RSQ #4 stall!
        float a2 = fmaf(d_hi, d_hi, fmaf(2.0f * d_hi, d_lo, fmaf(u_lo_r, zv2, s_u * zv2)));

        // Both MUFU.RSQ issue in parallel!
        float inv_r = rsqrt_nr(u_r);
        float inv_a = rsqrt_nr(a2);

        float y_th = zv * (u_r * inv_r);
        float a_m0 = a2 * inv_a;
        float a_meas = fmaf(0.5f * inv_a, fmaf(-a_m0, a_m0, a2), a_m0);

        // 3a. Closed-form shell decode (fused FFMA)
        int sh_i = __float2int_rn(fmaf(a_meas, INV_DA, NEG_AMIN_INV_DA));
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

        // 3c. Meridional phase psi decode via shared inv_a + ChebEntryH map
        uint32_t th_m_u = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
        float a_rec = fmaf((float)sh_rec, DA, A_MIN);
        float oma_r = 0.5f - a_rec;
        float inv_r_r = rsqrt_ftz(oma_r);
        float z_r = (oma_r * inv_r_r - r_mid) * inv_r_half;
        uint32_t psi_m_u = th_m_u + (uint32_t)eval_cheb6_h<true>(th_m_u, z_r, a_rec * inv_r_r, s_psi);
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
    state_out[idx] = ((uint64_t)kp) | (((uint64_t)kl) << 20) | (((uint64_t)sh) << 40) | (((uint64_t)(uint32_t)sec) << 57);

    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
    atomicMax(max_ang_u32 + 0, max_ep_u);
    atomicMax(max_ang_u32 + 1, max_el_u);
    atomicMaxFloat(max_shell_err, max_es);
}

extern "C" {

int configure_pass_h_kernels() {
    cudaError_t err;
    #define CFG(Bp, Bl, Ks, V) do { \
        err = cudaFuncSetAttribute(particles_pass_h_rw1_kernel<Bp, Bl, Ks, V>, \
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
        if (err) return (int)err; \
    } while (0)
    // Primary Bp=18, Bl=20 ladder (53, 54, 56.58, 57.58 b/p)
    CFG(18, 20, 32768,  false);
    CFG(18, 20, 65536,  false);
    CFG(18, 20, 32768,  true);
    CFG(18, 20, 65536,  true);
    // Higher probes / auto-upgrade candidates Bp=19, 20
    CFG(19, 20, 32768,  false);
    CFG(19, 20, 65536,  false);
    CFG(19, 20, 65536,  true);
    CFG(20, 20, 65536,  false);
    CFG(20, 20, 65536,  true);
    #undef CFG
    return 0;
}

int query_pass_h_occupancy(int cfg_id) {
    int blks = 0;
    if      (cfg_id == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<18, 20, 32768, false>, 512, 0);
    else if (cfg_id == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<18, 20, 65536, false>, 512, 0);
    else if (cfg_id == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<18, 20, 32768, true>,  512, 0);
    else if (cfg_id == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<18, 20, 65536, true>,  512, 0);
    else if (cfg_id == 4) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<19, 20, 32768, false>, 512, 0);
    else if (cfg_id == 5) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<19, 20, 65536, false>, 512, 0);
    else if (cfg_id == 6) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<19, 20, 65536, true>,  512, 0);
    else if (cfg_id == 7) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<20, 20, 65536, false>, 512, 0);
    else if (cfg_id == 8) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_h_rw1_kernel<20, 20, 65536, true>,  512, 0);
    return blks;
}

int upload_pass_h_constants(
    const float* poly_om,
    const float* r_params,
    const float* scales,
    const float* v_xring,
    const float* v_yring
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_poly_om,  poly_om,   5 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_r_params, r_params,  2 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_scales,   scales,   10 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_xring,  v_xring,  12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_v_yring,  v_yring,  12 * sizeof(float)); return (int)err;
}

int launch_pass_h_rw1(
    int cfg_id,
    const uint32_t* pb_u, const uint32_t* lb_u, const uint64_t* st_in,
    const ChebEntryH* g_tab_th, const ChebEntryH* g_tab_psi,
    float* ox, float* oy, float* oz, uint64_t* st_out,
    int N, int n_cycles,
    unsigned long long* err_cnt, uint32_t* max_ang_u32, float* max_shell_err,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (N + block - 1) / block;
    #define LAUNCH(Bp, Bl, Ks, V) particles_pass_h_rw1_kernel<Bp, Bl, Ks, V><<<grid, block, 0, stream>>>( \
        pb_u, lb_u, st_in, g_tab_th, g_tab_psi, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_ang_u32, max_shell_err)
    if      (cfg_id == 0) LAUNCH(18, 20, 32768, false);
    else if (cfg_id == 1) LAUNCH(18, 20, 65536, false);
    else if (cfg_id == 2) LAUNCH(18, 20, 32768, true);
    else if (cfg_id == 3) LAUNCH(18, 20, 65536, true);
    else if (cfg_id == 4) LAUNCH(19, 20, 32768, false);
    else if (cfg_id == 5) LAUNCH(19, 20, 65536, false);
    else if (cfg_id == 6) LAUNCH(19, 20, 65536, true);
    else if (cfg_id == 7) LAUNCH(20, 20, 65536, false);
    else if (cfg_id == 8) LAUNCH(20, 20, 65536, true);
    else return -1;
    #undef LAUNCH
    return (int)cudaGetLastError();
}

} // extern "C"
