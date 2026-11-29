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

__device__ __forceinline__ float lookup_theta(
    const float* __restrict__ tab0,  // [5 * TABLE_W]
    const float* __restrict__ tab1,  // [5 * TABLE_W]
    int shell,
    float phase
) {
    float phaseMod = phase - TAU_F * floorf(phase * INV_TAU_F);
    float idxF = phaseMod * (INV_TAU_F * (float)TABLE_W);
    int i0 = ((int)floorf(idxF)) & (TABLE_W - 1);
    float frac = idxF - floorf(idxF);
    int off = shell * TABLE_W + i0;
    float t0 = tab0[off];
    float t1 = tab1[off];
    return t0 + frac * (t1 - t0);
}

// Write state (1 bit per particle) as a +pi phase offset into psi0[i]
__global__ void write_particle_bits_kernel(
    const float* __restrict__ psi_base,
    const uint8_t* __restrict__ bits_in,
    float* __restrict__ psi0_out,
    int64_t N
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    float p = psi_base[idx] + (bits_in[idx] ? PI_F : 0.0f);
    psi0_out[idx] = p - TAU_F * floorf(p * INV_TAU_F);
}

// Advance all N particles by 1 time step to t_sec (positions only, exact FlowParticles.ts formula)
__global__ void advance_particles_step_kernel(
    const float* __restrict__ psi0,
    const float* __restrict__ lam0,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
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
    float theta = lookup_theta(tab0, tab1, shell, phase);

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

// Read each bit back strictly from its 3D world position (pos_x, pos_y, pos_z) at time t_sec
// and compare against bits_in[idx].
__global__ void read_and_verify_particle_bits_kernel(
    const float* __restrict__ psi_base,
    const float* __restrict__ tab0,
    const float* __restrict__ tab1,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    const float* __restrict__ pos_z,
    const uint8_t* __restrict__ bits_in,
    uint8_t* __restrict__ bits_out,
    int64_t N,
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

    // Recover (u, w) and meridional angle theta strictly from 3D position
    float u = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
    float w = zl / H_VESSEL_F;
    float su = sqrtf(fmaxf(u, 1e-6f));
    float cos_th = (0.5f - u) / aVal;
    float sin_th = (w * su) / aVal;
    float th_meas = atan2f(sin_th, cos_th);
    if (th_meas < 0.0f) th_meas += TAU_F;

    // Expected theta for bit=0 vs bit=1 at t_sec
    float tau = t_sec * TAU_PER_SEC_F;
    float ph0 = psi_base[idx] + omegaPsi * tau;
    float th0 = lookup_theta(tab0, tab1, shell, ph0);
    float th1 = lookup_theta(tab0, tab1, shell, ph0 + PI_F);

    auto ang_dist = [](float a, float b) -> float {
        float d = fabsf(a - b);
        d = d - TAU_F * floorf(d * INV_TAU_F);
        return (d > PI_F) ? (TAU_F - d) : d;
    };
    float d0 = ang_dist(th_meas, th0);
    float d1 = ang_dist(th_meas, th1);
    uint8_t bit_rec = (d1 < d0) ? (uint8_t)1 : (uint8_t)0;
    bits_out[idx] = bit_rec;
    if (bit_rec != bits_in[idx]) {
        atomicAdd(error_count, 1ULL);
    }
}

// Direct GPU memory bit write + read-back kernels (1 byte/bit and 32-bit packed)
__global__ void mem_write_u8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    dst[idx] = src[idx];
}

__global__ void mem_read_verify_u8_kernel(
    const uint8_t* __restrict__ src,
    const uint8_t* __restrict__ dst,
    int64_t N,
    unsigned long long* __restrict__ error_count
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    if (dst[idx] != src[idx]) atomicAdd(error_count, 1ULL);
}

__global__ void mem_write_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int64_t n_words) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= n_words) return;
    dst[idx] = src[idx];
}

__global__ void mem_read_verify_u32_kernel(
    const uint32_t* __restrict__ src,
    const uint32_t* __restrict__ dst,
    int64_t n_words,
    unsigned long long* __restrict__ error_count
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= n_words) return;
    uint32_t diff = dst[idx] ^ src[idx];
    if (diff != 0u) atomicAdd(error_count, (unsigned long long)__popc(diff));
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

int launch_write_particle_bits(const float* psi_base, const uint8_t* bits_in, float* psi0_out, int64_t N) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    write_particle_bits_kernel<<<grid, block>>>(psi_base, bits_in, psi0_out, N);
    return (int)cudaGetLastError();
}

int launch_advance_particles_step(
    const float* psi0, const float* lam0, const float* tab0, const float* tab1,
    float* pos_x, float* pos_y, float* pos_z, int64_t N, float t_sec
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    advance_particles_step_kernel<<<grid, block>>>(psi0, lam0, tab0, tab1, pos_x, pos_y, pos_z, N, t_sec);
    return (int)cudaGetLastError();
}

int launch_read_verify_particle_bits(
    const float* psi_base, const float* tab0, const float* tab1,
    const float* pos_x, const float* pos_y, const float* pos_z,
    const uint8_t* bits_in, uint8_t* bits_out, int64_t N, float t_sec, unsigned long long* error_count
) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    read_and_verify_particle_bits_kernel<<<grid, block>>>(
        psi_base, tab0, tab1, pos_x, pos_y, pos_z, bits_in, bits_out, N, t_sec, error_count
    );
    return (int)cudaGetLastError();
}

int launch_mem_write_u8(const uint8_t* src, uint8_t* dst, int64_t N) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    mem_write_u8_kernel<<<grid, block>>>(src, dst, N);
    return (int)cudaGetLastError();
}

int launch_mem_read_verify_u8(const uint8_t* src, const uint8_t* dst, int64_t N, unsigned long long* error_count) {
    int block = 256;
    int grid = (int)((N + block - 1) / block);
    mem_read_verify_u8_kernel<<<grid, block>>>(src, dst, N, error_count);
    return (int)cudaGetLastError();
}

int launch_mem_write_u32(const uint32_t* src, uint32_t* dst, int64_t n_words) {
    int block = 256;
    int grid = (int)((n_words + block - 1) / block);
    mem_write_u32_kernel<<<grid, block>>>(src, dst, n_words);
    return (int)cudaGetLastError();
}

int launch_mem_read_verify_u32(const uint32_t* src, const uint32_t* dst, int64_t n_words, unsigned long long* error_count) {
    int block = 256;
    int grid = (int)((n_words + block - 1) / block);
    mem_read_verify_u32_kernel<<<grid, block>>>(src, dst, n_words, error_count);
    return (int)cudaGetLastError();
}

}  // extern "C"
