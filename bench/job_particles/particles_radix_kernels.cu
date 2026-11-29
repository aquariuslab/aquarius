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
static constexpr float OMEGA_SWIRL_F = 0.52359877559829887308f; // pi / 6
static constexpr int TABLE_W = 2048;

__constant__ float c_shell_a[5];
__constant__ float c_shell_period[5];
__constant__ float c_shell_omega_psi[5];  // TAU / period
__constant__ float c_vessel_cos[12];
__constant__ float c_vessel_sin[12];

__device__ __forceinline__ float wrap_tau(float x) {
    return x - TAU_F * floorf(x * INV_TAU_F);
}

__device__ __forceinline__ float ang_dist(float a, float b) {
    float d = wrap_tau(fabsf(a - b));
    return (d > PI_F) ? (TAU_F - d) : d;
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

// Atomic max/min for non-negative IEEE-754 floats
__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    atomicMax((int*)addr, __float_as_int(val));
}

__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    atomicMin((int*)addr, __float_as_int(val));
}

// Write symbol sym_in[i] in {0 .. radix-1} as phase offset 2*pi*sym/radix into psi0[i]
__global__ void write_radix_symbols_kernel(
    const float* __restrict__ psi_base,
    const uint8_t* __restrict__ syms_in,
    float* __restrict__ psi0_out,
    int64_t N,
    int radix
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    float step = TAU_F / (float)radix;
    float p = psi_base[idx] + (float)syms_in[idx] * step;
    psi0_out[idx] = wrap_tau(p);
}

// Advance all N particles to t_sec (positions only, exact FlowParticles.ts formula)
__global__ void advance_particles_step_kernel(
    const float* __restrict__ psi0,
    const float* __restrict__ lam0,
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

    int shell = (int)(idx % 5);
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

// O(1) radix-B readout strictly from 3D world position (pos_x, pos_y, pos_z):
//   (x_w, y_w, z_l) -> local (x_l, y_l, z_l) -> (u, w) -> theta_meas -> psi_meas (forward table)
//   -> delta_psi = wrap(psi_meas - psi_base - omega_psi * tau) -> nearest branch k in {0..radix-1}.
__global__ void read_and_verify_radix_kernel(
    const float* __restrict__ psi_base,
    const float* __restrict__ fwd_tab0,
    const float* __restrict__ fwd_tab1,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    const float* __restrict__ pos_z,
    const uint8_t* __restrict__ syms_in,
    uint8_t* __restrict__ syms_out,
    int64_t N,
    int radix,
    float t_sec,
    unsigned long long* __restrict__ error_count
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int shell = (int)(idx % 5);
    int vessel = (int)(idx % 12);
    float aVal = c_shell_a[shell];
    float omegaPsi = c_shell_omega_psi[shell];
    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];

    // Invert vessel ring transform -> local (xl, yl, zl)
    float dx = pos_x[idx] - cn * R_RING_F;
    float dy = pos_y[idx] - snp * R_RING_F;
    float xl = dx * cn + dy * snp;
    float yl = -dx * snp + dy * cn;
    float zl = pos_z[idx];

    // Recover (u, w) -> meridional angle theta strictly from 3D world position
    float u = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w = zl / H_VESSEL_F;
    float su = sqrtf(fmaxf(u, 1e-6f));
    float cos_th = (0.5f - u) / aVal;
    float sin_th = (w * su) / aVal;
    float th_meas = atan2f(sin_th, cos_th);
    if (th_meas < 0.0f) th_meas += TAU_F;

    // Map theta_meas -> rectified phase psi_meas via exact forward shell table psi(theta)
    float psi_meas = lookup_table_periodic(fwd_tab0, fwd_tab1, shell, th_meas);
    float tau = t_sec * TAU_PER_SEC_F;
    float delta_psi = wrap_tau(psi_meas - psi_base[idx] - omegaPsi * tau);

    float scaled = delta_psi * ((float)radix * INV_TAU_F);
    int sym_rec = ((int)floorf(scaled + 0.5f)) % radix;
    if (sym_rec < 0) sym_rec += radix;

    syms_out[idx] = (uint8_t)sym_rec;
    if ((uint8_t)sym_rec != syms_in[idx]) {
        atomicAdd(error_count, 1ULL);
    }
}

// Exact worst-case readout margin audit across ALL N particles:
//   Computes global:
//     - max readout error in rectified phase psi (rad), meridional angle theta (rad), and 3D position (m)
//     - min adjacent-branch separation in rectified phase psi (rad), meridional angle theta (rad), and 3D position (m)
__global__ void audit_radix_margin_kernel(
    const float* __restrict__ psi_base,
    const float* __restrict__ lam0,
    const float* __restrict__ inv_tab0,
    const float* __restrict__ inv_tab1,
    const float* __restrict__ fwd_tab0,
    const float* __restrict__ fwd_tab1,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    const float* __restrict__ pos_z,
    const uint8_t* __restrict__ syms_in,
    int64_t N,
    int radix,
    float t_sec,
    float* __restrict__ stats_out  // [max_err_psi, min_sep_psi, max_err_th, min_sep_th, max_err_3d, min_sep_3d]
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int shell = (int)(idx % 5);
    int vessel = (int)(idx % 12);
    float aVal = c_shell_a[shell];
    float omegaPsi = c_shell_omega_psi[shell];
    float cn = c_vessel_cos[vessel];
    float snp = c_vessel_sin[vessel];
    float tau = t_sec * TAU_PER_SEC_F;
    float lam = lam0[idx] + tau * OMEGA_SWIRL_F;
    float sn_lam = sinf(lam);
    float cs_lam = cosf(lam);

    float dx = pos_x[idx] - cn * R_RING_F;
    float dy = pos_y[idx] - snp * R_RING_F;
    float xl = dx * cn + dy * snp;
    float yl = -dx * snp + dy * cn;
    float zl = pos_z[idx];

    float u_m = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w_m = zl / H_VESSEL_F;
    float su_m = sqrtf(fmaxf(u_m, 1e-6f));
    float th_meas = atan2f((w_m * su_m) / aVal, (0.5f - u_m) / aVal);
    if (th_meas < 0.0f) th_meas += TAU_F;
    float psi_meas = lookup_table_periodic(fwd_tab0, fwd_tab1, shell, th_meas);

    float step = TAU_F / (float)radix;
    float base_t = psi_base[idx] + omegaPsi * tau;
    int sym = (int)syms_in[idx];
    float psi_true = wrap_tau(base_t + (float)sym * step);
    float th_true = lookup_table_periodic(inv_tab0, inv_tab1, shell, psi_true);

    // Readout errors (psi, theta, 3D local meters)
    float err_psi = ang_dist(psi_meas, psi_true);
    float err_th = ang_dist(th_meas, th_true);

    float u_t = 0.5f - aVal * cosf(th_true);
    float su_t = sqrtf(fmaxf(u_t, 1e-6f));
    float w_t = aVal * sinf(th_true) / su_t;
    float xl_t = su_t * sn_lam * R_VESSEL_F;
    float yl_t = su_t * cs_lam * R_VESSEL_F;
    float zl_t = w_t * H_VESSEL_F;
    float err_3d = sqrtf((xl - xl_t) * (xl - xl_t) + (yl - yl_t) * (yl - yl_t) + (zl - zl_t) * (zl - zl_t));

    // Distance to nearest OTHER branch (sym-1 and sym+1 mod radix) in psi, theta, and 3D meters
    float min_sep_th = TAU_F;
    float min_sep_3d = 1e9f;
    for (int dk = -1; dk <= 1; dk += 2) {
        int nb = (sym + dk + radix) % radix;
        float psi_nb = wrap_tau(base_t + (float)nb * step);
        float th_nb = lookup_table_periodic(inv_tab0, inv_tab1, shell, psi_nb);
        float dth = ang_dist(th_true, th_nb);
        if (dth < min_sep_th) min_sep_th = dth;

        float u_n = 0.5f - aVal * cosf(th_nb);
        float su_n = sqrtf(fmaxf(u_n, 1e-6f));
        float w_n = aVal * sinf(th_nb) / su_n;
        float xl_n = su_n * sn_lam * R_VESSEL_F;
        float yl_n = su_n * cs_lam * R_VESSEL_F;
        float zl_n = w_n * H_VESSEL_F;
        float d3 = sqrtf((xl_t - xl_n) * (xl_t - xl_n) + (yl_t - yl_n) * (yl_t - yl_n) + (zl_t - zl_n) * (zl_t - zl_n));
        if (d3 < min_sep_3d) min_sep_3d = d3;
    }

    // Block-level reduction to avoid global atomic contention across 536M threads
    __shared__ float s_max_psi[256];
    __shared__ float s_max_th[256];
    __shared__ float s_min_sep_th[256];
    __shared__ float s_max_3d[256];
    __shared__ float s_min_sep_3d[256];

    int tx = threadIdx.x;
    s_max_psi[tx] = err_psi;
    s_max_th[tx] = err_th;
    s_min_sep_th[tx] = min_sep_th;
    s_max_3d[tx] = err_3d;
    s_min_sep_3d[tx] = min_sep_3d;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride && (idx + stride < N)) {
            if (s_max_psi[tx + stride] > s_max_psi[tx]) s_max_psi[tx] = s_max_psi[tx + stride];
            if (s_max_th[tx + stride] > s_max_th[tx]) s_max_th[tx] = s_max_th[tx + stride];
            if (s_min_sep_th[tx + stride] < s_min_sep_th[tx]) s_min_sep_th[tx] = s_min_sep_th[tx + stride];
            if (s_max_3d[tx + stride] > s_max_3d[tx]) s_max_3d[tx] = s_max_3d[tx + stride];
            if (s_min_sep_3d[tx + stride] < s_min_sep_3d[tx]) s_min_sep_3d[tx] = s_min_sep_3d[tx + stride];
        }
        __syncthreads();
    }

    if (tx == 0) {
        atomicMaxFloat(&stats_out[0], s_max_psi[0]);
        atomicMinFloat(&stats_out[1], step);
        atomicMaxFloat(&stats_out[2], s_max_th[0]);
        atomicMinFloat(&stats_out[3], s_min_sep_th[0]);
        atomicMaxFloat(&stats_out[4], s_max_3d[0]);
        atomicMinFloat(&stats_out[5], s_min_sep_3d[0]);
    }
}

extern "C" {

int upload_aquarius_constants(
    const float* shell_a,
    const float* shell_period,
    const float* shell_omega_psi,
    const float* vessel_cos,
    const float* vessel_sin
) {
    cudaError_t err;
    err = cudaMemcpyToSymbol(c_shell_a, shell_a, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_period, shell_period, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_shell_omega_psi, shell_omega_psi, 5 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_cos, vessel_cos, 12 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_vessel_sin, vessel_sin, 12 * sizeof(float));
    return (int)err;
}

int launch_write_radix_symbols(const float* psi_base, const uint8_t* syms_in, float* psi0_out, int64_t N, int radix) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    write_radix_symbols_kernel<<<grid, block>>>(psi_base, syms_in, psi0_out, N, radix);
    return (int)cudaGetLastError();
}

int launch_advance_particles_step(
    const float* psi0, const float* lam0, const float* inv_tab0, const float* inv_tab1,
    float* pos_x, float* pos_y, float* pos_z, int64_t N, float t_sec
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    advance_particles_step_kernel<<<grid, block>>>(psi0, lam0, inv_tab0, inv_tab1, pos_x, pos_y, pos_z, N, t_sec);
    return (int)cudaGetLastError();
}

int launch_read_verify_radix(
    const float* psi_base, const float* fwd_tab0, const float* fwd_tab1,
    const float* pos_x, const float* pos_y, const float* pos_z,
    const uint8_t* syms_in, uint8_t* syms_out, int64_t N, int radix, float t_sec, unsigned long long* error_count
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    read_and_verify_radix_kernel<<<grid, block>>>(
        psi_base, fwd_tab0, fwd_tab1, pos_x, pos_y, pos_z, syms_in, syms_out, N, radix, t_sec, error_count
    );
    return (int)cudaGetLastError();
}

int launch_audit_radix_margin(
    const float* psi_base, const float* lam0,
    const float* inv_tab0, const float* inv_tab1,
    const float* fwd_tab0, const float* fwd_tab1,
    const float* pos_x, const float* pos_y, const float* pos_z,
    const uint8_t* syms_in, int64_t N, int radix, float t_sec, float* stats_out
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    audit_radix_margin_kernel<<<grid, block>>>(
        psi_base, lam0, inv_tab0, inv_tab1, fwd_tab0, fwd_tab1, pos_x, pos_y, pos_z, syms_in, N, radix, t_sec, stats_out
    );
    return (int)cudaGetLastError();
}

}  // extern "C"
