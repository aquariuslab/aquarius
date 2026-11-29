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
static constexpr float OMEGA_SWIRL_F = 0.52359877559829887308f; // pi / 6 (Theorem A5)
static constexpr int TABLE_W = 2048;

__constant__ float c_shell_a[5];
__constant__ float c_shell_mid[4];
__constant__ float c_shell_omega_psi[5];
__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];

__device__ __forceinline__ float wrap_tau(float x) {
    return x - TAU_F * floorf(x * INV_TAU_F);
}

__device__ __forceinline__ float ang_dist(float a, float b) {
    float d = wrap_tau(fabsf(a - b));
    return (d > PI_F) ? (TAU_F - d) : d;
}

// Deterministic per-particle uniform baseline clock phase in [0, 2*pi)
__device__ __forceinline__ float hash_to_tau(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    x = x ^ (x >> 16);
    return (float)(x & 0x00FFFFFFu) * (TAU_F / 16777216.0f);
}

__device__ __forceinline__ float base_psi(int64_t idx) {
    return hash_to_tau((uint32_t)idx);
}

__device__ __forceinline__ float base_lam(int64_t idx) {
    return hash_to_tau((uint32_t)idx ^ 0xA5A55A5Au);
}

__device__ __forceinline__ float lookup_table_periodic(
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    int shell,
    float angle
) {
    float aMod = wrap_tau(angle);
    float idxF = aMod * (INV_TAU_F * (float)TABLE_W);
    int i0 = ((int)floorf(idxF)) & (TABLE_W - 1);
    float frac = idxF - floorf(idxF);
    int off = shell * TABLE_W + i0;
    float t0 = tab0[off];
    float t1 = tab1[off];
    return t0 + frac * (t1 - t0);
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    atomicMin((int*)addr, __float_as_int(val));
}

// Initialize particle state for static load (no symbols encoded, shell = idx % 5)
__global__ void init_static_particles_kernel(
    float* __restrict__ psi0_out,
    float* __restrict__ lam0_out,
    uint8_t* __restrict__ shell_out,
    int64_t N
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    psi0_out[idx] = base_psi(idx);
    lam0_out[idx] = base_lam(idx);
    shell_out[idx] = (uint8_t)(idx % 5);
}

// Write independent channel symbols (meridional psi, swirl lam, optional shell 0..4)
// Packed in sym_in[idx] = s_psi + B_psi * (s_lam + B_lam * s_shell)
__global__ void write_channels_kernel(
    const uint16_t* __restrict__ sym_in,
    float* __restrict__ psi0_out,
    float* __restrict__ lam0_out,
    uint8_t* __restrict__ shell_out,
    int64_t N,
    int B_psi,
    int B_lam,
    int use_shell
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int code = (int)sym_in[idx];
    int s_psi = code % B_psi;
    int rem = code / B_psi;
    int s_lam = (B_lam > 1) ? (rem % B_lam) : 0;
    int sh = (use_shell != 0) ? (rem / B_lam) : (int)(idx % 5);

    float p0 = base_psi(idx) + (float)s_psi * (TAU_F / (float)B_psi);
    float l0 = base_lam(idx) + ((B_lam > 1) ? ((float)s_lam * (TAU_F / (float)B_lam)) : 0.0f);

    psi0_out[idx] = wrap_tau(p0);
    lam0_out[idx] = wrap_tau(l0);
    shell_out[idx] = (uint8_t)sh;
}

// Advance all N particles by exact closed-form circulation to t_sec (positions only)
__global__ void advance_particles_step_kernel(
    const float* __restrict__ psi0,
    const float* __restrict__ lam0,
    const uint8_t* __restrict__ shell_arr,
    const float* __restrict__ inv_tab0,
    const float* __restrict__ inv_tab1,
    float* __restrict__ pos_x,
    float* __restrict__ pos_y,
    float* __restrict__ pos_z,
    int64_t N,
    float t_sec
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int shell = (int)shell_arr[idx];
    int vessel = (int)(idx % 12);
    float aVal = c_shell_a[shell];
    float omegaPsi = c_shell_omega_psi[shell];

    float tau = t_sec * TAU_PER_SEC_F;
    float phase = psi0[idx] + omegaPsi * tau;
    float theta = lookup_table_periodic(inv_tab0, inv_tab1, shell, phase);

    float cs = cosf(theta);
    float sn = sinf(theta);
    float u = 0.5f - aVal * cs;
    float su = sqrtf(fmaxf(u, 1e-6f));
    float w = aVal * sn / su;

    float lam = lam0[idx] + tau * OMEGA_SWIRL_F;
    float xl = su * sinf(lam) * R_VESSEL_F;
    float yl = su * cosf(lam) * R_VESSEL_F;
    float zl = w * H_VESSEL_F;

    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];
    pos_x[idx] = cn * R_RING_F + xl * cn - yl * snp;
    pos_y[idx] = snp * R_RING_F + xl * snp + yl * cn;
    pos_z[idx] = zl;
}

// Read ALL active channels strictly from 3D world position (pos_x, pos_y, pos_z) alone:
//   1. Invert vessel ring transform -> local (xl, yl, zl) -> (u, w).
//   2. Channel 3 (Shell, if use_shell): a_meas = sqrt((0.5 - u)^2 + u*w^2) -> Voronoi decode in {0..4}.
//   3. Channel 2 (Swirl lambda, if B_lam > 1): lam_meas = atan2(xl, yl) -> delta_lam -> sym_lam.
//   4. Channel 1 (Meridional psi): th_meas = atan2(w*sqrt(u), 0.5 - u) -> fwd_tab[sh_rec](th_meas) -> delta_psi -> sym_psi.
// Never reads psi0, lam0, or shell_arr!
__global__ void read_and_verify_channels_kernel(
    const float* __restrict__ fwd_tab0,
    const float* __restrict__ fwd_tab1,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    const float* __restrict__ pos_z,
    const uint16_t* __restrict__ sym_in,
    uint16_t* __restrict__ sym_out,
    int64_t N,
    int B_psi,
    int B_lam,
    int use_shell,
    float t_sec,
    unsigned long long* __restrict__ err_counts // [total, psi_err, lam_err, shell_err]
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int vessel = (int)(idx % 12);
    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];

    // Invert vessel ring transform -> local (xl, yl, zl)
    float dx = pos_x[idx] - cn * R_RING_F;
    float dy = pos_y[idx] - snp * R_RING_F;
    float xl = dx * cn + dy * snp;
    float yl = -dx * snp + dy * cn;
    float zl = pos_z[idx];

    float u = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w = zl / H_VESSEL_F;
    float du = 0.5f - u;
    float tau = t_sec * TAU_PER_SEC_F;

    // Channel 3: shell index from torus invariant a_meas = sqrt((0.5 - u)^2 + u*w^2)
    int sh_rec;
    if (use_shell != 0) {
        float a_meas = sqrtf(du * du + u * w * w);
        sh_rec = (int)(a_meas >= c_shell_mid[0])
               + (int)(a_meas >= c_shell_mid[1])
               + (int)(a_meas >= c_shell_mid[2])
               + (int)(a_meas >= c_shell_mid[3]);
    } else {
        sh_rec = (int)(idx % 5);
    }

    // Channel 2: swirl phase (Theorem A5) directly from local (xl, yl)
    int s_lam_rec = 0;
    if (B_lam > 1) {
        float lam_meas = atan2f(xl, yl);
        if (lam_meas < 0.0f) lam_meas += TAU_F;
        float delta_lam = wrap_tau(lam_meas - base_lam(idx) - tau * OMEGA_SWIRL_F);
        float sc_l = delta_lam * ((float)B_lam * INV_TAU_F);
        s_lam_rec = ((int)floorf(sc_l + 0.5f)) % B_lam;
        if (s_lam_rec < 0) s_lam_rec += B_lam;
    }

    // Channel 1: meridional phase using recovered shell sh_rec
    float su = sqrtf(fmaxf(u, 1e-6f));
    float th_meas = atan2f(w * su, du);
    if (th_meas < 0.0f) th_meas += TAU_F;
    float psi_meas = lookup_table_periodic(fwd_tab0, fwd_tab1, sh_rec, th_meas);
    float delta_psi = wrap_tau(psi_meas - base_psi(idx) - c_shell_omega_psi[sh_rec] * tau);
    float sc_p = delta_psi * ((float)B_psi * INV_TAU_F);
    int s_psi_rec = ((int)floorf(sc_p + 0.5f)) % B_psi;
    if (s_psi_rec < 0) s_psi_rec += B_psi;

    uint16_t code_rec = (uint16_t)(s_psi_rec + B_psi * (s_lam_rec + B_lam * (use_shell ? sh_rec : 0)));
    sym_out[idx] = code_rec;

    uint16_t code_in = sym_in[idx];
    if (code_rec != code_in) {
        atomicAdd(&err_counts[0], 1ULL);
        int ci = (int)code_in;
        int s_psi_in = ci % B_psi;
        int rem = ci / B_psi;
        int s_lam_in = (B_lam > 1) ? (rem % B_lam) : 0;
        int sh_in = (use_shell != 0) ? (rem / B_lam) : (int)(idx % 5);
        if (s_psi_rec != s_psi_in) atomicAdd(&err_counts[1], 1ULL);
        if (B_lam > 1 && s_lam_rec != s_lam_in) atomicAdd(&err_counts[2], 1ULL);
        if (use_shell != 0 && sh_rec != sh_in) atomicAdd(&err_counts[3], 1ULL);
    }
}

// Helper: compute local 3D coordinates for a given (shell, psi_at_t, lam_at_t)
__device__ __forceinline__ void eval_local_3d(
    const float* __restrict__ inv_tab0,
    const float* __restrict__ inv_tab1,
    int sh,
    float psi_t,
    float lam_t,
    float& xl_o,
    float& yl_o,
    float& zl_o
) {
    float aVal = c_shell_a[sh];
    float th = lookup_table_periodic(inv_tab0, inv_tab1, sh, psi_t);
    float u = 0.5f - aVal * cosf(th);
    float su = sqrtf(fmaxf(u, 1e-6f));
    float w = aVal * sinf(th) / su;
    xl_o = su * sinf(lam_t) * R_VESSEL_F;
    yl_o = su * cosf(lam_t) * R_VESSEL_F;
    zl_o = w * H_VESSEL_F;
}

// Exhaustive worst-case readout margin audit across ALL N particles for every channel:
//   stats_out[0] = max_err_psi_rad     stats_out[1] = min_sep_psi_rad
//   stats_out[2] = max_err_lam_rad     stats_out[3] = min_sep_lam_rad
//   stats_out[4] = max_err_shell_a     stats_out[5] = min_sep_shell_a
//   stats_out[6] = max_err_3d_m        stats_out[7] = min_sep_3d_m (nearest adjacent state across ALL active channels)
__global__ void audit_channels_margin_kernel(
    const float* __restrict__ inv_tab0,
    const float* __restrict__ inv_tab1,
    const float* __restrict__ fwd_tab0,
    const float* __restrict__ fwd_tab1,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    const float* __restrict__ pos_z,
    const uint16_t* __restrict__ sym_in,
    int64_t N,
    int B_psi,
    int B_lam,
    int use_shell,
    float t_sec,
    float* __restrict__ stats_out
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int vessel = (int)(idx % 12);
    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];
    float tau = t_sec * TAU_PER_SEC_F;

    // Decode from 3D world position alone
    float dx = pos_x[idx] - cn * R_RING_F;
    float dy = pos_y[idx] - snp * R_RING_F;
    float xl = dx * cn + dy * snp;
    float yl = -dx * snp + dy * cn;
    float zl = pos_z[idx];

    float u_m = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w_m = zl / H_VESSEL_F;
    float du_m = 0.5f - u_m;
    float a_meas = sqrtf(du_m * du_m + u_m * w_m * w_m);

    int sh_rec = (use_shell != 0)
        ? ((int)(a_meas >= c_shell_mid[0]) + (int)(a_meas >= c_shell_mid[1])
         + (int)(a_meas >= c_shell_mid[2]) + (int)(a_meas >= c_shell_mid[3]))
        : (int)(idx % 5);

    float lam_meas = atan2f(xl, yl);
    if (lam_meas < 0.0f) lam_meas += TAU_F;

    float su_m = sqrtf(fmaxf(u_m, 1e-6f));
    float th_meas = atan2f(w_m * su_m, du_m);
    if (th_meas < 0.0f) th_meas += TAU_F;
    float psi_meas = lookup_table_periodic(fwd_tab0, fwd_tab1, sh_rec, th_meas);

    // Ground truth from sym_in
    int ci = (int)sym_in[idx];
    int s_psi = ci % B_psi;
    int rem = ci / B_psi;
    int s_lam = (B_lam > 1) ? (rem % B_lam) : 0;
    int sh_true = (use_shell != 0) ? (rem / B_lam) : (int)(idx % 5);

    float step_psi = TAU_F / (float)B_psi;
    float step_lam = (B_lam > 1) ? (TAU_F / (float)B_lam) : 0.0f;

    float bp = base_psi(idx);
    float bl = base_lam(idx);
    float psi_true = wrap_tau(bp + (float)s_psi * step_psi + c_shell_omega_psi[sh_true] * tau);
    float lam_true = wrap_tau(bl + (float)s_lam * step_lam + tau * OMEGA_SWIRL_F);

    float err_psi = ang_dist(psi_meas, psi_true);
    float err_lam = (B_lam > 1) ? ang_dist(lam_meas, lam_true) : 0.0f;
    float err_a = (use_shell != 0) ? fabsf(a_meas - c_shell_a[sh_true]) : 0.0f;

    float min_sep_a = 1e9f;
    if (use_shell != 0) {
        if (sh_true > 0) {
            float da = fabsf(c_shell_a[sh_true] - c_shell_a[sh_true - 1]);
            if (da < min_sep_a) min_sep_a = da;
        }
        if (sh_true < 4) {
            float da = fabsf(c_shell_a[sh_true + 1] - c_shell_a[sh_true]);
            if (da < min_sep_a) min_sep_a = da;
        }
    } else {
        min_sep_a = 0.0f;
    }

    // True 3D local position and 3D error
    float xl_t, yl_t, zl_t;
    eval_local_3d(inv_tab0, inv_tab1, sh_true, psi_true, lam_true, xl_t, yl_t, zl_t);
    float err_3d = sqrtf((xl - xl_t) * (xl - xl_t) + (yl - yl_t) * (yl - yl_t) + (zl - zl_t) * (zl - zl_t));

    // Nearest 3D neighbor across ALL active channels (psi +-1, lam +-1, shell +-1)
    float min_sep_3d = 1e9f;
    // 1) Adjacent meridional psi branches
    for (int dk = -1; dk <= 1; dk += 2) {
        int nb = (s_psi + dk + B_psi) % B_psi;
        float psi_nb = wrap_tau(bp + (float)nb * step_psi + c_shell_omega_psi[sh_true] * tau);
        float xn, yn, zn;
        eval_local_3d(inv_tab0, inv_tab1, sh_true, psi_nb, lam_true, xn, yn, zn);
        float d3 = sqrtf((xl_t - xn) * (xl_t - xn) + (yl_t - yn) * (yl_t - yn) + (zl_t - zn) * (zl_t - zn));
        if (d3 < min_sep_3d) min_sep_3d = d3;
    }
    // 2) Adjacent swirl lam branches
    if (B_lam > 1) {
        for (int dk = -1; dk <= 1; dk += 2) {
            int nb = (s_lam + dk + B_lam) % B_lam;
            float lam_nb = wrap_tau(bl + (float)nb * step_lam + tau * OMEGA_SWIRL_F);
            float xn, yn, zn;
            eval_local_3d(inv_tab0, inv_tab1, sh_true, psi_true, lam_nb, xn, yn, zn);
            float d3 = sqrtf((xl_t - xn) * (xl_t - xn) + (yl_t - yn) * (yl_t - yn) + (zl_t - zn) * (zl_t - zn));
            if (d3 < min_sep_3d) min_sep_3d = d3;
        }
    }
    // 3) Adjacent rational shell branches (same psi0 and lam0, shell +- 1)
    if (use_shell != 0) {
        for (int ds = -1; ds <= 1; ds += 2) {
            int sh_nb = sh_true + ds;
            if (sh_nb >= 0 && sh_nb <= 4) {
                float psi_nb = wrap_tau(bp + (float)s_psi * step_psi + c_shell_omega_psi[sh_nb] * tau);
                float xn, yn, zn;
                eval_local_3d(inv_tab0, inv_tab1, sh_nb, psi_nb, lam_true, xn, yn, zn);
                float d3 = sqrtf((xl_t - xn) * (xl_t - xn) + (yl_t - yn) * (yl_t - yn) + (zl_t - zn) * (zl_t - zn));
                if (d3 < min_sep_3d) min_sep_3d = d3;
            }
        }
    }

    // Block-level reduction
    __shared__ float s_max_psi[256];
    __shared__ float s_max_lam[256];
    __shared__ float s_max_a[256];
    __shared__ float s_min_sep_a[256];
    __shared__ float s_max_3d[256];
    __shared__ float s_min_sep_3d[256];

    int tx = threadIdx.x;
    s_max_psi[tx] = err_psi;
    s_max_lam[tx] = err_lam;
    s_max_a[tx] = err_a;
    s_min_sep_a[tx] = min_sep_a;
    s_max_3d[tx] = err_3d;
    s_min_sep_3d[tx] = min_sep_3d;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride && (idx + stride < N)) {
            if (s_max_psi[tx + stride] > s_max_psi[tx]) s_max_psi[tx] = s_max_psi[tx + stride];
            if (s_max_lam[tx + stride] > s_max_lam[tx]) s_max_lam[tx] = s_max_lam[tx + stride];
            if (s_max_a[tx + stride] > s_max_a[tx]) s_max_a[tx] = s_max_a[tx + stride];
            if (s_min_sep_a[tx + stride] < s_min_sep_a[tx]) s_min_sep_a[tx] = s_min_sep_a[tx + stride];
            if (s_max_3d[tx + stride] > s_max_3d[tx]) s_max_3d[tx] = s_max_3d[tx + stride];
            if (s_min_sep_3d[tx + stride] < s_min_sep_3d[tx]) s_min_sep_3d[tx] = s_min_sep_3d[tx + stride];
        }
        __syncthreads();
    }

    if (tx == 0) {
        atomicMaxFloat(&stats_out[0], s_max_psi[0]);
        atomicMinFloat(&stats_out[1], step_psi);
        atomicMaxFloat(&stats_out[2], s_max_lam[0]);
        atomicMinFloat(&stats_out[3], step_lam);
        atomicMaxFloat(&stats_out[4], s_max_a[0]);
        atomicMinFloat(&stats_out[5], s_min_sep_a[0]);
        atomicMaxFloat(&stats_out[6], s_max_3d[0]);
        atomicMinFloat(&stats_out[7], s_min_sep_3d[0]);
    }
}

extern "C" {

int upload_channel_constants(
    const float* shell_a,
    const float* shell_mid,
    const float* shell_omega_psi,
    const float* vessel_cos,
    const float* vessel_sin
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_shell_a, shell_a, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_mid, shell_mid, 4 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_omega_psi, shell_omega_psi, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float));
    return (int)err;
}

int launch_init_static_particles(float* psi0, float* lam0, uint8_t* shell_out, int64_t N) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    init_static_particles_kernel<<<grid, block>>>(psi0, lam0, shell_out, N);
    return (int)cudaGetLastError();
}

int launch_write_channels(
    const uint16_t* sym_in, float* psi0_out, float* lam0_out, uint8_t* shell_out,
    int64_t N, int B_psi, int B_lam, int use_shell
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    write_channels_kernel<<<grid, block>>>(sym_in, psi0_out, lam0_out, shell_out, N, B_psi, B_lam, use_shell);
    return (int)cudaGetLastError();
}

int launch_advance_particles_step(
    const float* psi0, const float* lam0, const uint8_t* shell_arr,
    const float* inv_tab0, const float* inv_tab1,
    float* pos_x, float* pos_y, float* pos_z, int64_t N, float t_sec
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    advance_particles_step_kernel<<<grid, block>>>(
        psi0, lam0, shell_arr, inv_tab0, inv_tab1, pos_x, pos_y, pos_z, N, t_sec
    );
    return (int)cudaGetLastError();
}

int launch_read_verify_channels(
    const float* fwd_tab0, const float* fwd_tab1,
    const float* pos_x, const float* pos_y, const float* pos_z,
    const uint16_t* sym_in, uint16_t* sym_out,
    int64_t N, int B_psi, int B_lam, int use_shell, float t_sec, unsigned long long* err_counts
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    read_and_verify_channels_kernel<<<grid, block>>>(
        fwd_tab0, fwd_tab1, pos_x, pos_y, pos_z, sym_in, sym_out, N, B_psi, B_lam, use_shell, t_sec, err_counts
    );
    return (int)cudaGetLastError();
}

int launch_audit_channels_margin(
    const float* inv_tab0, const float* inv_tab1,
    const float* fwd_tab0, const float* fwd_tab1,
    const float* pos_x, const float* pos_y, const float* pos_z,
    const uint16_t* sym_in, int64_t N, int B_psi, int B_lam, int use_shell, float t_sec, float* stats_out
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    audit_channels_margin_kernel<<<grid, block>>>(
        inv_tab0, inv_tab1, fwd_tab0, fwd_tab1, pos_x, pos_y, pos_z, sym_in, N, B_psi, B_lam, use_shell, t_sec, stats_out
    );
    return (int)cudaGetLastError();
}

}  // extern "C"
