// Pass C: Three-Channel Fused Aquarius Exact-Circulation Particle Engine (9.49 to 30.00 b/p).
// Each particle carries 3 independent physical channels encoded in 3D world position (xw, yw, zl):
//   1. Meridional phase psi  : K_psi    levels in {12, 64, 256, 1024, 4096}
//   2. Swirl phase lambda    : K_lambda levels in {12, 64, 256, 1024, 4096}
//   3. Shell radius a_s      : K_s      levels in {5, 16, 64}
// Ladder: (12,12,5)=9.49 b/p, (64,64,16)=16 b/p, (256,256,64)=22 b/p,
//         (1024,1024,64)=26 b/p, (4096,4096,64)=30 b/p.
// Wrapped-turn arithmetic ([0, 1)) eliminates multi-thousand-radian FP32 cancellation.
// Tracks exact worst-case decode error per channel across every single check in the run.
// Supports both fast decode (atan2_fast_pos + __sincosf + W=2048) and accurate decode
// (IEEE atan2f + sincosf + W=4096) for automatic rerun if any channel margin < 8x.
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
static constexpr float DT_TAU_F = (1.0f / 30.0f) * 2.4f;               // 0.08f
static constexpr float SWIRL_TURN_DT_F = ((PI_F / 6.0f) * DT_TAU_F) * INV_TAU_F;
static constexpr float A_UNIF_MIN = 0.12f;
static constexpr float A_UNIF_MAX = 0.44f;

__constant__ float c_shell_a[64];
__constant__ float c_shell_inv_a[64];
__constant__ float c_shell_om_tdt[64];  // turns per step = DT_TAU / P_s
__constant__ float c_a5_mids[4];        // exact midpoints for canonical K_s = 5 shells
__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void barrier_3d(float& xw, float& yw, float& zl) {
    asm volatile("" : "+f"(xw), "+f"(yw), "+f"(zl));
}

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

__device__ __forceinline__ float atan2_exact_pos(float y, float x) {
    float r = atan2f(y, x);
    if (r < 0.0f) r += TAU_F;
    return r;
}

template<int W>
__device__ __forceinline__ float lookup_ro_f2_turns(const float2* __restrict__ tab, int shell, float turns) {
    float u = turns * (float)W;
    float fl = floorf(u);
    int i0 = ((int)fl) & (W - 1);
    float frac = u - fl;
    float2 p = __ldg(tab + shell * W + i0);
    return fmaf(frac, p.y, p.x);
}

template<int Ks>
__device__ __forceinline__ int decode_shell(float a_meas) {
    if constexpr (Ks == 5) {
        return (a_meas > c_a5_mids[0]) + (a_meas > c_a5_mids[1]) +
               (a_meas > c_a5_mids[2]) + (a_meas > c_a5_mids[3]);
    } else {
        constexpr float INV_DA = (float)(Ks - 1) / (A_UNIF_MAX - A_UNIF_MIN);
        int s = (int)rintf((a_meas - A_UNIF_MIN) * INV_DA);
        if (s < 0) s = 0;
        if (s >= Ks) s = Ks - 1;
        return s;
    }
}

// Primary 3-Channel Fused Write -> Advance (T=1) -> 3D Geometric Read & Exact Verify in registers.
// Every cycle updates all 3 channels with coprime strides (kp+1, kl+7, s+3) -> loop-carried
// dependency across every channel & every cycle, zero DCE possible.
template<int Kp, int Kl, int Ks, int W, bool EXACT_DECODE>
__global__ void __launch_bounds__(512, 2) particles_3ch_rw1_kernel(
    const float* __restrict__ psi_base_turn_in,  // [N] in [0, 1)
    const float* __restrict__ lam_base_turn_in,  // [N] in [0, 1)
    const uint32_t* __restrict__ state_in,       // packed: kp | (kl << 12) | (s << 24)
    const float2* __restrict__ tab_th_f2,        // [Ks * W] {theta, dtheta} in rad
    const float2* __restrict__ tab_psi_t_f2,     // [Ks * W] {psi_turn, dpsi_turn} in [0, 1)
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    uint32_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count,
    float* __restrict__ max_errs                 // [3]: max_err_psi_rad, max_err_lam_rad, max_err_shell_a
) {
    constexpr float INV_KP = 1.0f / (float)Kp;
    constexpr float INV_KL = 1.0f / (float)Kl;
    constexpr float INV_TAU_W = INV_TAU_F * (float)W;

    int vessel = (int)(blockIdx.x % 12u);
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    float pb_t = psi_base_turn_in[idx];
    float lb_t = lam_base_turn_in[idx];
    uint32_t packed = state_in[idx];
    int kp = (int)(packed & 0xFFFu) % Kp;
    int kl = (int)((packed >> 12) & 0xFFFu) % Kl;
    int sh = (int)((packed >> 24) & 0xFFu) % Ks;

    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    float max_ep = 0.0f, max_el = 0.0f, max_es = 0.0f;
    unsigned int local_err = 0u;
    int step = 0;

    #pragma unroll 1
    for (int cyc = 0; cyc < n_cycles; ++cyc) {
        step += 1;
        if (step >= 900) step = 0; // exact 900-frame (30.0 s) rational closure period
        float sf = (float)(step + 1);

        // 1. WRITE all 3 channels: shell sh, meridional phase kp, swirl phase kl
        float aVal = c_shell_a[sh];
        float om_t = sf * c_shell_om_tdt[sh];
        om_t -= floorf(om_t);
        float psi_t = fmaf((float)kp, INV_KP, pb_t) + om_t;

        float sw_t = sf * SWIRL_TURN_DT_F;
        sw_t -= floorf(sw_t);
        float lam_t = fmaf((float)kl, INV_KL, lb_t) + sw_t;
        lam_t -= floorf(lam_t);

        // 2. ADVANCE 1 exact closed-form rational-closure step to 3D world position (xw, yw, zl)
        float theta = lookup_ro_f2_turns<W>(tab_th_f2, sh, psi_t);
        float sn, cs, snl, csl;
        if constexpr (EXACT_DECODE) {
            sincosf(theta, &sn, &cs);
            sincosf(lam_t * TAU_F, &snl, &csl);
        } else {
            __sincosf(theta, &sn, &cs);
            __sincosf(lam_t * TAU_F, &snl, &csl);
        }
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = EXACT_DECODE ? (1.0f / sqrtf(u)) : rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        zl = w * H_VESSEL_F;
        xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));
        barrier_3d(xw, yw, zl);

        // 3. READ all 3 channels strictly back from 3D world position (xw, yw, zl)
        float dx = xw - x_ring;
        float dy = yw - y_ring;
        float xl_r = fmaf(dx, cn, dy * snp);
        float yl_r = fmaf(-dx, snp, dy * cn);
        float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
        float w_r = zl * INV_H_VESSEL_F;
        float du = 0.5f - u_r;

        // 3a. Decode Shell s from exact torus invariant a = sqrt((0.5 - u)^2 + u * w^2)
        float a2 = fmaf(du, du, u_r * w_r * w_r);
        float a_meas = EXACT_DECODE ? sqrtf(a2) : (a2 * rsqrtf(fmaxf(a2, 1e-12f)));
        int sh_rec = decode_shell<Ks>(a_meas);
        float err_s = fabsf(a_meas - aVal);
        max_es = fmaxf(max_es, err_s);

        // 3b. Decode Swirl phase lambda from (xl_r, yl_r)
        float lam_rad_m = EXACT_DECODE ? atan2_exact_pos(xl_r, yl_r) : atan2_fast_pos(xl_r, yl_r);
        float tl = lam_rad_m * INV_TAU_F - (lb_t + sw_t);
        float frac_l = tl - floorf(tl);
        int kl_rec = (int)rintf(frac_l * (float)Kl);
        if (kl_rec >= Kl) kl_rec = 0;
        float err_l = fabsf(frac_l - (float)kl * INV_KL);
        if (err_l > 0.5f) err_l = 1.0f - err_l;
        max_el = fmaxf(max_el, err_l);

        // 3c. Decode Meridional phase psi using recovered shell sh_rec
        float u_rc = fmaxf(u_r, 1e-6f);
        float su_r = EXACT_DECODE ? sqrtf(u_rc) : (u_rc * rsqrtf(u_rc));
        float invA_r = c_shell_inv_a[sh_rec];
        float cos_th = du * invA_r;
        float sin_th = (w_r * su_r) * invA_r;
        float th_meas = EXACT_DECODE ? atan2_exact_pos(sin_th, cos_th) : atan2_fast_pos(sin_th, cos_th);

        float u_p = th_meas * INV_TAU_W;
        float fl_p = floorf(u_p);
        int j0 = ((int)fl_p) & (W - 1);
        float2 pp = __ldg(tab_psi_t_f2 + sh_rec * W + j0);
        float psi_m_t = fmaf(u_p - fl_p, pp.y, pp.x);

        float om_tr = sf * c_shell_om_tdt[sh_rec];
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

        // Rotate all 3 channels with coprime strides (loop-carried dependency on all 3 channels!)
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
    state_out[idx] = ((uint32_t)kp) | (((uint32_t)kl) << 12) | (((uint32_t)sh) << 24);

    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
    atomicMaxFloat(max_errs + 0, max_ep * TAU_F);
    atomicMaxFloat(max_errs + 1, max_el * TAU_F);
    atomicMaxFloat(max_errs + 2, max_es);
}

// Multi-step advance for 3-channel particles (write once -> advance T_steps with live 3D trajectory
// integral -> 3-channel 3D geometric read & exact verify at end).
template<int Kp, int Kl, int Ks, int W, bool EXACT_DECODE>
__global__ void __launch_bounds__(512, 2) particles_3ch_advance_only_kernel(
    const float* __restrict__ psi_base_turn_in,
    const float* __restrict__ lam_base_turn_in,
    const uint32_t* __restrict__ state_in,
    const float2* __restrict__ tab_th_f2,
    const float2* __restrict__ tab_psi_t_f2,
    float* __restrict__ out_xw,
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    float* __restrict__ out_chk,
    uint32_t* __restrict__ state_out,
    int64_t N,
    int T_steps,
    unsigned long long* __restrict__ error_count,
    float* __restrict__ max_errs
) {
    constexpr float INV_KP = 1.0f / (float)Kp;
    constexpr float INV_KL = 1.0f / (float)Kl;
    constexpr float INV_TAU_W = INV_TAU_F * (float)W;

    int vessel = (int)(blockIdx.x % 12u);
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    float pb_t = psi_base_turn_in[idx];
    float lb_t = lam_base_turn_in[idx];
    uint32_t packed = state_in[idx];
    int kp = (int)(packed & 0xFFFu) % Kp;
    int kl = (int)((packed >> 12) & 0xFFFu) % Kl;
    int sh = (int)((packed >> 24) & 0xFFu) % Ks;

    float aVal = c_shell_a[sh];
    float om_tdt = c_shell_om_tdt[sh];
    float psi0_t = fmaf((float)kp, INV_KP, pb_t);
    float lam0_t = fmaf((float)kl, INV_KL, lb_t);

    float xw = 0.0f, yw = 0.0f, zl = 0.0f;
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    float om_t = 0.0f, sw_t = 0.0f;
    int step = 0;

    #pragma unroll 1
    for (int st = 0; st < T_steps; ++st) {
        step += 1;
        if (step >= 900) step = 0;
        float sf = (float)(step + 1);

        om_t = sf * om_tdt;
        om_t -= floorf(om_t);
        float theta = lookup_ro_f2_turns<W>(tab_th_f2, sh, psi0_t + om_t);

        sw_t = sf * SWIRL_TURN_DT_F;
        sw_t -= floorf(sw_t);
        float lam_t = lam0_t + sw_t;
        lam_t -= floorf(lam_t);

        float sn, cs, snl, csl;
        if constexpr (EXACT_DECODE) {
            sincosf(theta, &sn, &cs);
            sincosf(lam_t * TAU_F, &snl, &csl);
        } else {
            __sincosf(theta, &sn, &cs);
            __sincosf(lam_t * TAU_F, &snl, &csl);
        }
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = EXACT_DECODE ? (1.0f / sqrtf(u)) : rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        zl = w * H_VESSEL_F;
        xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));

        sum_x += xw;
        sum_y += yw;
        sum_z += zl;
    }

    barrier_3d(xw, yw, zl);
    float dx = xw - x_ring;
    float dy = yw - y_ring;
    float xl_r = fmaf(dx, cn, dy * snp);
    float yl_r = fmaf(-dx, snp, dy * cn);
    float u_r = fmaf(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    float w_r = zl * INV_H_VESSEL_F;
    float du = 0.5f - u_r;

    float a2 = fmaf(du, du, u_r * w_r * w_r);
    float a_meas = EXACT_DECODE ? sqrtf(a2) : (a2 * rsqrtf(fmaxf(a2, 1e-12f)));
    int sh_rec = decode_shell<Ks>(a_meas);
    float err_s = fabsf(a_meas - aVal);

    float lam_rad_m = EXACT_DECODE ? atan2_exact_pos(xl_r, yl_r) : atan2_fast_pos(xl_r, yl_r);
    float tl = lam_rad_m * INV_TAU_F - (lb_t + sw_t);
    float frac_l = tl - floorf(tl);
    int kl_rec = (int)rintf(frac_l * (float)Kl);
    if (kl_rec >= Kl) kl_rec = 0;
    float err_l = fabsf(frac_l - (float)kl * INV_KL);
    if (err_l > 0.5f) err_l = 1.0f - err_l;

    float u_rc = fmaxf(u_r, 1e-6f);
    float su_r = EXACT_DECODE ? sqrtf(u_rc) : (u_rc * rsqrtf(u_rc));
    float invA_r = c_shell_inv_a[sh_rec];
    float th_meas = EXACT_DECODE ? atan2_exact_pos((w_r * su_r) * invA_r, du * invA_r)
                                 : atan2_fast_pos((w_r * su_r) * invA_r, du * invA_r);
    float u_p = th_meas * INV_TAU_W;
    float fl_p = floorf(u_p);
    int j0 = ((int)fl_p) & (W - 1);
    float2 pp = __ldg(tab_psi_t_f2 + sh_rec * W + j0);
    float psi_m_t = fmaf(u_p - fl_p, pp.y, pp.x);

    float sf_end = (float)(step + 1);
    float om_tr = sf_end * c_shell_om_tdt[sh_rec];
    om_tr -= floorf(om_tr);
    float tp = psi_m_t - (pb_t + om_tr);
    float frac_p = tp - floorf(tp);
    int kp_rec = (int)rintf(frac_p * (float)Kp);
    if (kp_rec >= Kp) kp_rec = 0;
    float err_p = fabsf(frac_p - (float)kp * INV_KP);
    if (err_p > 0.5f) err_p = 1.0f - err_p;

    out_xw[idx] = xw;
    out_yw[idx] = yw;
    out_zl[idx] = zl;
    out_chk[idx] = sum_x + sum_y + sum_z;
    state_out[idx] = ((uint32_t)kp_rec) | (((uint32_t)kl_rec) << 12) | (((uint32_t)sh_rec) << 24);

    if ((kp_rec != kp) | (kl_rec != kl) | (sh_rec != sh)) {
        atomicAdd(error_count, 1ULL);
    }
    atomicMaxFloat(max_errs + 0, err_p * TAU_F);
    atomicMaxFloat(max_errs + 1, err_l * TAU_F);
    atomicMaxFloat(max_errs + 2, err_s);
}

extern "C" {

int upload_3ch_constants(
    int Ks,
    const float* shell_a,
    const float* shell_inv_a,
    const float* shell_om_tdt,
    const float* a5_mids,
    const float* vessel_cos,
    const float* vessel_sin
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_shell_a, shell_a, Ks * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_inv_a, shell_inv_a, Ks * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_om_tdt, shell_om_tdt, Ks * sizeof(float)); if (err) return (int)err;
    if (a5_mids != nullptr) {
        err = cudaMemcpyToSymbol(c_a5_mids, a5_mids, 4 * sizeof(float)); if (err) return (int)err;
    }
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float)); if (err) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float)); return (int)err;
}

int launch_3ch_rw1(
    int ladder_id, int exact_decode,
    const float* pb_t, const float* lb_t, const uint32_t* st_in,
    const float2* tab_th, const float2* tab_psi_t,
    float* ox, float* oy, float* oz, uint32_t* st_out,
    int64_t N, int n_cycles, unsigned long long* err_cnt, float* max_errs,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (!exact_decode) {
        switch (ladder_id) {
            case 0: particles_3ch_rw1_kernel<12, 12, 5, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 1: particles_3ch_rw1_kernel<64, 64, 16, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 2: particles_3ch_rw1_kernel<256, 256, 64, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 3: particles_3ch_rw1_kernel<1024, 1024, 64, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 4: particles_3ch_rw1_kernel<4096, 4096, 64, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            default: return -1;
        }
    } else {
        switch (ladder_id) {
            case 0: particles_3ch_rw1_kernel<12, 12, 5, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 1: particles_3ch_rw1_kernel<64, 64, 16, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 2: particles_3ch_rw1_kernel<256, 256, 64, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 3: particles_3ch_rw1_kernel<1024, 1024, 64, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            case 4: particles_3ch_rw1_kernel<4096, 4096, 64, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, st_out, N, n_cycles, err_cnt, max_errs); break;
            default: return -1;
        }
    }
    return (int)cudaGetLastError();
}

int launch_3ch_advance(
    int ladder_id, int exact_decode,
    const float* pb_t, const float* lb_t, const uint32_t* st_in,
    const float2* tab_th, const float2* tab_psi_t,
    float* ox, float* oy, float* oz, float* ochk, uint32_t* st_out,
    int64_t N, int T_steps, unsigned long long* err_cnt, float* max_errs,
    cudaStream_t stream
) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (!exact_decode) {
        switch (ladder_id) {
            case 0: particles_3ch_advance_only_kernel<12, 12, 5, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, N, T_steps, err_cnt, max_errs); break;
            case 4: particles_3ch_advance_only_kernel<4096, 4096, 64, 2048, false><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, N, T_steps, err_cnt, max_errs); break;
            default: return -1;
        }
    } else {
        switch (ladder_id) {
            case 0: particles_3ch_advance_only_kernel<12, 12, 5, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, N, T_steps, err_cnt, max_errs); break;
            case 4: particles_3ch_advance_only_kernel<4096, 4096, 64, 4096, true><<<grid, block, 0, stream>>>(pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, N, T_steps, err_cnt, max_errs); break;
            default: return -1;
        }
    }
    return (int)cudaGetLastError();
}

} // extern "C"
