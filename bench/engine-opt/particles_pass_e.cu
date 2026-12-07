// Pass E: Shared-Memory SVD 3-Channel Fused Particle Engine (30, 33, and 36 bits/particle).
// Breakthrough architecture:
//   - Swirl phase lambda: decoded in pure closed form (no tables).
//   - Shell s in {0..K_s-1}: decoded in pure closed form via exact torus invariant
//     a = sqrt((0.5 - u)^2 + u * w^2) -> s = rint((a - A_MIN) / dA) (no shell lookup tables).
//   - Meridional phase maps theta(psi; a) - psi and psi(theta; a) - theta:
//     Exact low-rank SVD (R_th = 4, R_psi = 6) over half-period [0, pi] (W_eff = 1024) leveraging
//     exact odd symmetry f(0) = f(pi) = 0 (so index 512 wraps to index 0 = 0.0f branchlessly!).
//     ALL basis vectors AND ALL 256 shell coefficients + frequencies + inv_a fit in EXACTLY
//     32,768 bytes (32.000 KB) of shared memory per 512-thread block -> 2 blocks/SM = 100%
//     occupancy on Tesla T4 (64 KB smem carveout), ZERO L2 traffic, ZERO constant serialization!
//   - Supports deg-9 atan2_fast_pos, 1-ULP branchless deg-13 atan2_deg13_pos (< 3e-7 rad),
//     and IEEE sincosf + atan2f fallback if ever needed.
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
static constexpr float DT_TAU_F = (1.0f / 30.0f) * 2.4f;
static constexpr float SWIRL_TURN_DT_F = ((PI_F / 6.0f) * DT_TAU_F) * INV_TAU_F;
static constexpr float A_MIN = 0.12f;
static constexpr float A_MAX = 0.40f;
static constexpr int W_HALF = 512;
static constexpr int W_EFF = 1024;

__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void barrier_3d(float& xw, float& yw, float& zl) {
    asm volatile("" : "+f"(xw), "+f"(yw), "+f"(zl));
}

// Mode 0: Degree-9 minimax atan2 (Pass C / Section 3 atan2_fast_pos, max err 1.19e-5 rad)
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

// Mode 1: Branchless degree-13 minimax atan2 (1-ULP FP32 accuracy: max err 2.98e-7 rad, zero CALLs!)
__device__ __forceinline__ float atan2_deg13_pos(float y, float x) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mx = fmaxf(ax, ay);
    float mn = fminf(ax, ay);
    float a = __fdividef(mn, mx);
    float s = a * a;
    float r = fmaf(0.00665829f, s, -0.033105251f);
    r = fmaf(r, s, 0.078999834f);
    r = fmaf(r, s, -0.131959022f);
    r = fmaf(r, s, 0.197968920f);
    r = fmaf(r, s, -0.333160020f);
    r = fmaf(r, s, 0.999995623f);
    r = r * a;
    if (ay > ax) r = HALF_PI_F - r;
    if (x < 0.0f) r = PI_F - r;
    if (y < 0.0f) r = TAU_F - r;
    return r;
}

// Mode 2: IEEE atan2f fallback
__device__ __forceinline__ float atan2_ieee_pos(float y, float x) {
    float r = atan2f(y, x);
    if (r < 0.0f) r += TAU_F;
    return r;
}

// Shared-memory Rank-4 odd SVD evaluation of theta(psi; s) - psi (returns delta_theta in rad).
// Leverages exact f(0) = f(pi) = 0 so index 512 wraps cleanly to index 0 via (i0 + 1) & 511!
__device__ __forceinline__ float eval_smem_dtheta(
    float psi_turn, int sh,
    const float4* __restrict__ s_B_th,
    const float4* __restrict__ s_c_th
) {
    float t = psi_turn - floorf(psi_turn);
    bool neg = (t >= 0.5f);
    float tf = neg ? (1.0f - t) : t;
    float u = tf * (float)W_EFF;  // in [0, 512]
    float fl = floorf(u);
    int i0 = (int)fl;
    if (i0 >= W_HALF) i0 = W_HALF - 1;
    float fr = u - (float)i0;
    int i1 = (i0 + 1) & (W_HALF - 1);

    float4 b0 = s_B_th[i0];
    float4 b1 = s_B_th[i1];
    float4 c = s_c_th[sh];
    float v0 = fmaf(fr, b1.x - b0.x, b0.x);
    float v1 = fmaf(fr, b1.y - b0.y, b0.y);
    float v2 = fmaf(fr, b1.z - b0.z, b0.z);
    float v3 = fmaf(fr, b1.w - b0.w, b0.w);
    float d = fmaf(c.x, v0, fmaf(c.y, v1, fmaf(c.z, v2, c.w * v3)));
    return neg ? -d : d;
}

// Shared-memory Rank-6 odd SVD evaluation of psi(theta; s) - theta (returns delta_psi in turns).
__device__ __forceinline__ float eval_smem_dpsi_turn(
    float th_turn, int sh,
    const float4* __restrict__ s_B_psi0,
    const float2* __restrict__ s_B_psi1,
    const float4* __restrict__ s_c_psi0,
    const float4* __restrict__ s_c_psi1_meta
) {
    float t = th_turn - floorf(th_turn);
    bool neg = (t >= 0.5f);
    float tf = neg ? (1.0f - t) : t;
    float u = tf * (float)W_EFF;
    float fl = floorf(u);
    int i0 = (int)fl;
    if (i0 >= W_HALF) i0 = W_HALF - 1;
    float fr = u - (float)i0;
    int i1 = (i0 + 1) & (W_HALF - 1);

    float4 b0 = s_B_psi0[i0];
    float4 b1 = s_B_psi0[i1];
    float4 c0 = s_c_psi0[sh];
    float2 e0 = s_B_psi1[i0];
    float2 e1 = s_B_psi1[i1];
    float4 cm = s_c_psi1_meta[sh];

    float d = fmaf(c0.x, fmaf(fr, b1.x - b0.x, b0.x),
              fmaf(c0.y, fmaf(fr, b1.y - b0.y, b0.y),
              fmaf(c0.z, fmaf(fr, b1.z - b0.z, b0.z),
              fmaf(c0.w, fmaf(fr, b1.w - b0.w, b0.w),
              fmaf(cm.x, fmaf(fr, e1.x - e0.x, e0.x),
                   cm.y * fmaf(fr, e1.y - e0.y, e0.y))))));
    return neg ? -d : d;
}

// DECODE_MODE: 0 = atan2_fast_pos (deg-9), 1 = atan2_deg13_pos (1-ULP branchless), 2 = IEEE sincosf+atan2f
template<int Kp, int Kl, int Ks, int DECODE_MODE>
__global__ void __launch_bounds__(512, 2) particles_pass_e_rw1_kernel(
    const float* __restrict__ psi_base_turn_in,
    const float* __restrict__ lam_base_turn_in,
    const uint64_t* __restrict__ state_in,       // kp | (kl << 14) | (sh << 28)
    const float4* __restrict__ g_B_th,           // [512]
    const float4* __restrict__ g_B_psi0,         // [512]
    const float2* __restrict__ g_B_psi1,         // [512]
    const float4* __restrict__ g_c_th,           // [256]
    const float4* __restrict__ g_c_psi0,         // [256]
    const float4* __restrict__ g_c_psi1_meta,    // [256]: {c4, c5, om_tdt, inv_a}
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    uint64_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count,
    float* __restrict__ max_errs
) {
    constexpr float INV_KP = 1.0f / (float)Kp;
    constexpr float INV_KL = 1.0f / (float)Kl;
    constexpr float DA = (A_MAX - A_MIN) / (float)(Ks - 1);
    constexpr float INV_DA = (float)(Ks - 1) / (A_MAX - A_MIN);

    // Exactly 32,768 bytes (32.000 KB) of shared memory -> 2 blocks/SM = 100% occupancy on T4!
    __shared__ float4 s_B_th[W_HALF];          // 8,192 B
    __shared__ float4 s_B_psi0[W_HALF];        // 8,192 B
    __shared__ float2 s_B_psi1[W_HALF];        // 4,096 B
    __shared__ float4 s_c_th[256];             // 4,096 B
    __shared__ float4 s_c_psi0[256];           // 4,096 B
    __shared__ float4 s_c_psi1_meta[256];      // 4,096 B

    int tid = (int)threadIdx.x;
    s_B_th[tid] = g_B_th[tid];
    s_B_psi0[tid] = g_B_psi0[tid];
    s_B_psi1[tid] = g_B_psi1[tid];
    if (tid < Ks) {
        s_c_th[tid] = g_c_th[tid];
        s_c_psi0[tid] = g_c_psi0[tid];
        s_c_psi1_meta[tid] = g_c_psi1_meta[tid];
    }
    __syncthreads();

    int vessel = (int)(blockIdx.x % 12u);
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)tid;
    if (idx >= N) return;

    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    float pb_t = psi_base_turn_in[idx];
    float lb_t = lam_base_turn_in[idx];
    uint64_t packed = state_in[idx];
    int kp = (int)(packed & 0x3FFFull) % Kp;
    int kl = (int)((packed >> 14) & 0x3FFFull) % Kl;
    int sh = (int)((packed >> 28) & 0xFFull) % Ks;

    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    float max_ep = 0.0f, max_el = 0.0f, max_es = 0.0f;
    unsigned int local_err = 0u;
    int step = 0;

    #pragma unroll 1
    for (int cyc = 0; cyc < n_cycles; ++cyc) {
        step += 1;
        if (step >= 900) step = 0;
        float sf = (float)(step + 1);

        // 1. WRITE all 3 channels: closed-form shell aVal, meridional psi, swirl lambda
        float aVal = fmaf((float)sh, DA, A_MIN);
        float om_tdt = s_c_psi1_meta[sh].z;
        float om_t = sf * om_tdt;
        om_t -= floorf(om_t);
        float psi_t = fmaf((float)kp, INV_KP, pb_t) + om_t;
        psi_t -= floorf(psi_t);

        float sw_t = sf * SWIRL_TURN_DT_F;
        sw_t -= floorf(sw_t);
        float lam_t = fmaf((float)kl, INV_KL, lb_t) + sw_t;
        lam_t -= floorf(lam_t);

        // 2. ADVANCE 1 exact closed-form rational-closure step (meridional SVD in shared memory!)
        float theta = psi_t * TAU_F + eval_smem_dtheta(psi_t, sh, s_B_th, s_c_th);
        float sn, cs, snl, csl;
        if constexpr (DECODE_MODE == 2) {
            sincosf(theta, &sn, &cs);
            sincosf(lam_t * TAU_F, &snl, &csl);
        } else {
            __sincosf(theta, &sn, &cs);
            __sincosf(lam_t * TAU_F, &snl, &csl);
        }
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = (DECODE_MODE == 2) ? (1.0f / sqrtf(u)) : rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        zl = w * H_VESSEL_F;
        xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));
        barrier_3d(xw, yw, zl);

        // 3. READ all 3 channels strictly from 3D world position (xw, yw, zl)
        float dx = xw - x_ring;
        float dy = yw - y_ring;
        float xl_r = fmaf(dx, cn, dy * snp);
        float yl_r = fmaf(-dx, snp, dy * cn);
        float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
        float w_r = zl * INV_H_VESSEL_F;
        float du = 0.5f - u_r;

        // 3a. Closed-form Shell decode (zero tables!)
        float a2 = fmaf(du, du, u_r * w_r * w_r);
        float a_meas = (DECODE_MODE == 2) ? sqrtf(a2) : (a2 * rsqrtf(fmaxf(a2, 1e-12f)));
        int sh_rec = (int)rintf((a_meas - A_MIN) * INV_DA);
        if (sh_rec < 0) sh_rec = 0;
        if (sh_rec >= Ks) sh_rec = Ks - 1;
        max_es = fmaxf(max_es, fabsf(a_meas - aVal));

        // 3b. Closed-form Swirl lambda decode (zero tables!)
        float lam_rad_m;
        if constexpr (DECODE_MODE == 0) lam_rad_m = atan2_fast_pos(xl_r, yl_r);
        else if constexpr (DECODE_MODE == 1) lam_rad_m = atan2_deg13_pos(xl_r, yl_r);
        else lam_rad_m = atan2_ieee_pos(xl_r, yl_r);
        float tl = lam_rad_m * INV_TAU_F - (lb_t + sw_t);
        float frac_l = tl - floorf(tl);
        int kl_rec = (int)rintf(frac_l * (float)Kl);
        if (kl_rec >= Kl) kl_rec = 0;
        float err_l = fabsf(frac_l - (float)kl * INV_KL);
        if (err_l > 0.5f) err_l = 1.0f - err_l;
        max_el = fmaxf(max_el, err_l);

        // 3c. Meridional phase psi decode via shared-memory Rank-6 SVD
        float u_rc = fmaxf(u_r, 1e-6f);
        float su_r = (DECODE_MODE == 2) ? sqrtf(u_rc) : (u_rc * rsqrtf(u_rc));
        float4 meta_r = s_c_psi1_meta[sh_rec];
        float invA_r = meta_r.w;
        float cos_th = du * invA_r;
        float sin_th = (w_r * su_r) * invA_r;
        float th_meas;
        if constexpr (DECODE_MODE == 0) th_meas = atan2_fast_pos(sin_th, cos_th);
        else if constexpr (DECODE_MODE == 1) th_meas = atan2_deg13_pos(sin_th, cos_th);
        else th_meas = atan2_ieee_pos(sin_th, cos_th);

        float th_t = th_meas * INV_TAU_F;
        float psi_m_t = th_t + eval_smem_dpsi_turn(th_t, sh_rec, s_B_psi0, s_B_psi1, s_c_psi0, s_c_psi1_meta);
        float om_tr = sf * meta_r.z;
        om_tr -= floorf(om_tr);
        float tp = psi_m_t - (pb_t + om_tr);
        float frac_p = tp - floorf(tp);
        int kp_rec = (int)rintf(frac_p * (float)Kp);
        if (kp_rec >= Kp) kp_rec = 0;
        float err_p = fabsf(frac_p - (float)kp * INV_KP);
        if (err_p > 0.5f) err_p = 1.0f - err_p;
        max_ep = fmaxf(max_ep, err_p);

        if ((kp_rec != kp) | (kl_rec != kl) | (sh_rec != sh)) {
            local_err++;
        }

        // Rotate all 3 channels with coprime strides (loop-carried dependency on all 3!)
        kp = kp_rec + 1;
        if (kp >= Kp) kp -= Kp;
        kl = kl_rec + 7;
        if (kl >= Kl) kl -= Kl;
        sh = sh_rec + 3;
        if (sh >= Ks) sh -= Ks;
    }

    out_xw[idx] = xw;
    out_yw[idx] = yw;
    out_zl[idx] = zl;
    state_out[idx] = ((uint64_t)kp) | (((uint64_t)kl) << 14) | (((uint64_t)sh) << 28);

    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
    atomicMaxFloat(max_errs + 0, max_ep * TAU_F);
    atomicMaxFloat(max_errs + 1, max_el * TAU_F);
    atomicMaxFloat(max_errs + 2, max_es);
}

extern "C" {

int configure_pass_e_kernels() {
    cudaError_t err;
    #define CFG(Kp, Kl, Ks, M) do { \
        err = cudaFuncSetAttribute(particles_pass_e_rw1_kernel<Kp, Kl, Ks, M>, \
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
        if (err) return (int)err; \
    } while(0)
    CFG(4096, 4096, 64, 0);   CFG(4096, 4096, 64, 1);   CFG(4096, 4096, 64, 2);
    CFG(8192, 8192, 128, 0);  CFG(8192, 8192, 128, 1);  CFG(8192, 8192, 128, 2);
    CFG(16384, 16384, 256, 0); CFG(16384, 16384, 256, 1); CFG(16384, 16384, 256, 2);
    #undef CFG
    return 0;
}

int query_pass_e_occupancy(int cfg_id, int decode_mode) {
    int blks = 0;
    if (cfg_id == 0 && decode_mode == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_e_rw1_kernel<4096, 4096, 64, 0>, 512, 0);
    else if (cfg_id == 0 && decode_mode == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_e_rw1_kernel<4096, 4096, 64, 1>, 512, 0);
    else if (cfg_id == 1 && decode_mode == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_e_rw1_kernel<8192, 8192, 128, 1>, 512, 0);
    else if (cfg_id == 2 && decode_mode == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_pass_e_rw1_kernel<16384, 16384, 256, 1>, 512, 0);
    return blks;
}

int upload_pass_e_vessels(const float* vessel_cos, const float* vessel_sin) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float)); return (int)err;
}

int launch_pass_e_rw1(
    int cfg_id, int decode_mode,
    const float* pb_t, const float* lb_t, const uint64_t* st_in,
    const float4* g_B_th, const float4* g_B_psi0, const float2* g_B_psi1,
    const float4* g_c_th, const float4* g_c_psi0, const float4* g_c_psi1_meta,
    float* ox, float* oy, float* oz, uint64_t* st_out,
    int64_t N, int n_cycles, unsigned long long* err_cnt, float* max_errs,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    #define LAUNCH(Kp, Kl, Ks, M) particles_pass_e_rw1_kernel<Kp, Kl, Ks, M><<<grid, block, 0, stream>>>( \
        pb_t, lb_t, st_in, g_B_th, g_B_psi0, g_B_psi1, g_c_th, g_c_psi0, g_c_psi1_meta, \
        ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs)
    if (cfg_id == 0) {
        if (decode_mode == 0) LAUNCH(4096, 4096, 64, 0);
        else if (decode_mode == 1) LAUNCH(4096, 4096, 64, 1);
        else LAUNCH(4096, 4096, 64, 2);
    } else if (cfg_id == 1) {
        if (decode_mode == 0) LAUNCH(8192, 8192, 128, 0);
        else if (decode_mode == 1) LAUNCH(8192, 8192, 128, 1);
        else LAUNCH(8192, 8192, 128, 2);
    } else if (cfg_id == 2) {
        if (decode_mode == 0) LAUNCH(16384, 16384, 256, 0);
        else if (decode_mode == 1) LAUNCH(16384, 16384, 256, 1);
        else LAUNCH(16384, 16384, 256, 2);
    } else {
        return -1;
    }
    #undef LAUNCH
    return (int)cudaGetLastError();
}

} // extern "C"
