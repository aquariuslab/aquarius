// Matched baselines for Section 3 (Aquarius Fused Particle Engine):
//   1. On-chip native bit stores at exact N = 983,040 particles/GPU, same bits/particle (K in {2,3,12})
//      and same kernel structure (write -> read -> exact verify -> rotate every step), in both:
//        - Shared memory (volatile STS/LDS every step, 1 state/lane + 32-bit packed binary)
//        - Registers (asm volatile barrier every step, 1 state/lane + 32-bit packed binary)
//   2. Large-N DRAM-streaming fused particle engine at exact N = 536,870,912 particles/GPU:
//        - fused_dram_state: streams (psi_base, lam0, state_in -> state_out) = 10 B/particle through DRAM
//        - fused_dram_pos:   also materializes (pos_x, pos_y, pos_z) = 22 B/particle through DRAM
//      Beside matched DRAM native baselines at the exact same N = 536,870,912 particles/GPU:
//        - native_dram_u8_1pass (K in {2,3,12}, 1 B/particle ping-pong read+verify+rotate+write)
//        - native_dram_u8_2pass (K = 2, exact job_particles mem_write_u8 + mem_read_verify_u8)
//        - native_dram_u32_1pass (32 binary particles/word, 16,777,216 words = 64 MiB/buf)
//        - native_dram_u32_2pass (exact job_particles mem_write_u32 + mem_read_verify_u32)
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

__device__ __forceinline__ float lookup_smem_f2(const float2* __restrict__ s_tab, float angle) {
    float u = angle * INV_TAU_TAB_F;
    float fl = floorf(u);
    int i0 = ((int)fl) & (TABLE_W - 1);
    float frac = u - fl;
    float2 p = s_tab[i0];
    return fmaf(frac, p.y, p.x);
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

__device__ __forceinline__ void barrier_3d(float& xw, float& yw, float& zl) {
    asm volatile("" : "+f"(xw), "+f"(yw), "+f"(zl));
}

// ============================================================================
// PART A: ON-CHIP NATIVE BIT STORES (exact N = 983,040 particles/GPU)
// ============================================================================

// A1. On-chip Shared-Memory Native Store (1 state/lane, K in {2, 3, 12}, 512 threads/block, 100% occ)
// Unrolled 4x (n_cycles must be multiple of 4) so loop branch overhead never handicaps baseline;
// volatile __shared__ guarantees 4 real STS + 4 real LDS + 4 exact checks per loop iteration!
template<int K>
__global__ void __launch_bounds__(512, 2) native_smem_rw1_kernel(
    const uint8_t* __restrict__ state_in,
    uint8_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count
) {
    __shared__ volatile uint32_t s_store[512];
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;
    int tid = (int)threadIdx.x;

    int s = (int)state_in[idx];
    if (s >= K) s %= K;
    unsigned int local_err = 0u;

    int groups = n_cycles >> 2;
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            s_store[tid] = (uint32_t)s;
            int s_rec = (int)s_store[tid];
            if (s_rec != s) local_err++;
            s = s_rec + 1;
            if (s >= K) s = 0;
        }
    }
    int rem = n_cycles & 3;
    for (int u = 0; u < rem; ++u) {
        s_store[tid] = (uint32_t)s;
        int s_rec = (int)s_store[tid];
        if (s_rec != s) local_err++;
        s = s_rec + 1;
        if (s >= K) s = 0;
    }

    state_out[idx] = (uint8_t)s;
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// A2. On-chip Register Native Store (1 state/lane, K in {2, 3, 12}, 512 threads/block, 100% occ)
// asm volatile("+r") forces genuine per-step register write/read & exact verification (zero folding).
template<int K>
__global__ void __launch_bounds__(512, 2) native_reg_rw1_kernel(
    const uint8_t* __restrict__ state_in,
    uint8_t* __restrict__ state_out,
    int64_t N,
    int n_cycles,
    unsigned long long* __restrict__ error_count
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= N) return;

    int s = (int)state_in[idx];
    if (s >= K) s %= K;
    unsigned int local_err = 0u;

    int groups = n_cycles >> 2;
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t slot;
            asm volatile("mov.b32 %0, %1;" : "=r"(slot) : "r"((uint32_t)s));
            int s_rec = (int)slot;
            if (s_rec != s) local_err++;
            s = s_rec + 1;
            if (s >= K) s = 0;
        }
    }
    int rem = n_cycles & 3;
    for (int u = 0; u < rem; ++u) {
        uint32_t slot;
        asm volatile("mov.b32 %0, %1;" : "=r"(slot) : "r"((uint32_t)s));
        int s_rec = (int)slot;
        if (s_rec != s) local_err++;
        s = s_rec + 1;
        if (s >= K) s = 0;
    }

    state_out[idx] = (uint8_t)s;
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// A3. On-chip Bit-Packed Shared-Memory Store (32 binary particles/lane, N_words = N / 32 = 30,720)
// 240 blocks x 128 threads = 6 blocks/SM on 40-SM T4 -> exact same N = 983,040 binary particles!
__global__ void __launch_bounds__(128, 6) native_smem_u32_packed_kernel(
    const uint32_t* __restrict__ words_in,
    uint32_t* __restrict__ words_out,
    int64_t n_words,
    int n_cycles,
    unsigned long long* __restrict__ error_count
) {
    __shared__ volatile uint32_t s_store[128];
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= n_words) return;
    int tid = (int)threadIdx.x;

    uint32_t w = words_in[idx];
    unsigned int local_err = 0u;

    int groups = n_cycles >> 2;
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            s_store[tid] = w;
            uint32_t r = s_store[tid];
            uint32_t diff = r ^ w;
            if (diff != 0u) local_err += (unsigned int)__popc(diff);
            w = ~r;
        }
    }
    int rem = n_cycles & 3;
    for (int u = 0; u < rem; ++u) {
        s_store[tid] = w;
        uint32_t r = s_store[tid];
        uint32_t diff = r ^ w;
        if (diff != 0u) local_err += (unsigned int)__popc(diff);
        w = ~r;
    }

    words_out[idx] = w;
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// A4. On-chip Bit-Packed Register Store (32 binary particles/lane, N_words = N / 32 = 30,720)
__global__ void __launch_bounds__(128, 6) native_reg_u32_packed_kernel(
    const uint32_t* __restrict__ words_in,
    uint32_t* __restrict__ words_out,
    int64_t n_words,
    int n_cycles,
    unsigned long long* __restrict__ error_count
) {
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= n_words) return;

    uint32_t w = words_in[idx];
    unsigned int local_err = 0u;

    int groups = n_cycles >> 2;
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t slot;
            asm volatile("mov.b32 %0, %1;" : "=r"(slot) : "r"(w));
            uint32_t diff = slot ^ w;
            if (diff != 0u) local_err += (unsigned int)__popc(diff);
            w = ~slot;
        }
    }
    int rem = n_cycles & 3;
    for (int u = 0; u < rem; ++u) {
        uint32_t slot;
        asm volatile("mov.b32 %0, %1;" : "=r"(slot) : "r"(w));
        uint32_t diff = slot ^ w;
        if (diff != 0u) local_err += (unsigned int)__popc(diff);
        w = ~slot;
    }

    words_out[idx] = w;
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// ============================================================================
// PART B: LARGE-N DRAM-STREAMING FUSED PARTICLE ENGINE (N = 536,870,912 / GPU)
// ============================================================================
// Uses 1,920 persistent grid-stride blocks (32 x 60 (shell, vessel) pairs, 512 threads/block,
// 2 blocks/SM = 100% occupancy on Tesla T4). Each block loads its 32 KB float2 phase tables ONCE
// into shared memory and streams ~546 coalesced tiles of 512 particles through GDDR6 DRAM!
// Because grid = 1,920 is a multiple of 60, every particle idx always maps to a fixed (shell, vessel).

template<int K, bool WRITE_POS>
__global__ void __launch_bounds__(512, 2) particles_fused_dram_kernel(
    const float* __restrict__ psi_base_in,
    const float* __restrict__ lam0_in,
    const uint8_t* __restrict__ state_in,
    const float2* __restrict__ tab_th_f2,   // [5 * 2048]
    const float2* __restrict__ tab_psi_f2,  // [5 * 2048]
    float* __restrict__ out_xw,             // non-null iff WRITE_POS
    float* __restrict__ out_yw,
    float* __restrict__ out_zl,
    uint8_t* __restrict__ state_out,
    int64_t N,
    int global_step,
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

    const float aVal = c_shell_a[shell];
    const float invA = c_shell_inv_a[shell];
    const float half_invA = 0.5f * invA;
    const float invH_invA = INV_H_VESSEL_F * invA;
    const float step_f = (float)(global_step & 16383);
    const float om_tau = step_f * (c_shell_omega_psi[shell] * DT_TAU_F);
    const float swirl_tau = step_f * SWIRL_DT_F;
    const float cn = c_vessel_cos[vessel];
    const float snp = c_vessel_sin[vessel];
    const float x_ring = cn * R_RING_F;
    const float y_ring = snp * R_RING_F;

    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;

    #pragma unroll 1
    for (int64_t idx = base; idx < N; idx += stride) {
        // Stream particle state in from GDDR6 DRAM
        float psi_b = psi_base_in[idx];
        float lam0 = lam0_in[idx];
        int s = (int)state_in[idx];

        // 1. WRITE state s in {0..K-1} as meridional phase branch offset
        float psi0 = fmaf((float)s, BRANCH_STEP, psi_b);

        // 2. ADVANCE 1 exact closed-form rational-closure step to 3D world position (xw, yw, zl)
        float theta = lookup_smem_f2(s_th, psi0 + om_tau);
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float u = fmaxf(fmaf(-aVal, cs, 0.5f), 1e-6f);
        float rsu = rsqrtf(u);
        float su = u * rsu;
        float w = (aVal * sn) * rsu;

        float lam = lam0 + swirl_tau;
        float snl, csl;
        __sincosf(lam, &snl, &csl);

        float suR = su * R_VESSEL_F;
        float xl = suR * snl;
        float yl = suR * csl;
        float zl = w * H_VESSEL_F;
        float xw = fmaf(xl, cn, fmaf(-yl, snp, x_ring));
        float yw = fmaf(xl, snp, fmaf(yl, cn, y_ring));

        if constexpr (WRITE_POS) {
            out_xw[idx] = xw;
            out_yw[idx] = yw;
            out_zl[idx] = zl;
        }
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

        int s_next = s_rec + 1;
        if (s_next >= K) s_next = 0;
        state_out[idx] = (uint8_t)s_next;
    }

    if (local_err > 0u) {
        atomicAdd(error_count, (unsigned long long)local_err);
    }
}

// ============================================================================
// PART C: MATCHED LARGE-N DRAM NATIVE BASELINES (N = 536,870,912 / GPU)
// ============================================================================

// C1. 1-Pass Ping-Pong DRAM Native Store (1 byte/particle, K in {2, 3, 12}, same structure as fused_dram_state)
// Reads state_in[idx] (1 B), verifies s < K, rotates s_next = (s + 1) % K, writes state_out[idx] (1 B).
// Host verifies final state_out == (state_init + total_steps) % K across all 536,870,912 particles!
template<int K>
__global__ void __launch_bounds__(512, 2) native_dram_u8_1pass_kernel(
    const uint8_t* __restrict__ state_in,
    uint8_t* __restrict__ state_out,
    int64_t N,
    unsigned long long* __restrict__ error_count
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;
    for (int64_t idx = base; idx < N; idx += stride) {
        int s = (int)state_in[idx];
        if ((unsigned int)s >= (unsigned int)K) local_err++;
        int s_next = s + 1;
        if (s_next >= K) s_next = 0;
        state_out[idx] = (uint8_t)s_next;
    }
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// C2. 1-Pass Ping-Pong DRAM Native Bit-Packed Store (32 binary particles/word, 16,777,216 words = 64 MiB/buf)
__global__ void __launch_bounds__(512, 2) native_dram_u32_1pass_kernel(
    const uint32_t* __restrict__ words_in,
    uint32_t* __restrict__ words_out,
    int64_t n_words
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    for (int64_t idx = base; idx < n_words; idx += stride) {
        words_out[idx] = ~words_in[idx];
    }
}

// C3. Exact job_particles 2-Pass DRAM Baseline (mem_write + mem_read_verify for uint8 & uint32)
__global__ void mem_write_u8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t N) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    for (int64_t idx = base; idx < N; idx += stride) {
        dst[idx] = src[idx];
    }
}

__global__ void mem_read_verify_u8_kernel(
    const uint8_t* __restrict__ src,
    const uint8_t* __restrict__ dst,
    int64_t N,
    unsigned long long* __restrict__ error_count
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;
    for (int64_t idx = base; idx < N; idx += stride) {
        if (dst[idx] != src[idx]) local_err++;
    }
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

__global__ void mem_write_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int64_t n_words) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    for (int64_t idx = base; idx < n_words; idx += stride) {
        dst[idx] = src[idx];
    }
}

__global__ void mem_read_verify_u32_kernel(
    const uint32_t* __restrict__ src,
    const uint32_t* __restrict__ dst,
    int64_t n_words,
    unsigned long long* __restrict__ error_count
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;
    for (int64_t idx = base; idx < n_words; idx += stride) {
        uint32_t diff = dst[idx] ^ src[idx];
        if (diff != 0u) local_err += (unsigned int)__popc(diff);
    }
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

// End-to-end exactness checker across ALL N particles after multi-step ping-pong:
// Verifies cur[idx] == (init[idx] + offset) % K (for u8) or cur[idx] == (parity ? ~init[idx] : init[idx]) (for u32).
__global__ void verify_final_u8_kernel(
    const uint8_t* __restrict__ init_buf,
    const uint8_t* __restrict__ cur_buf,
    int64_t N,
    int K,
    int offset_mod_K,
    unsigned long long* __restrict__ error_count
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;
    for (int64_t idx = base; idx < N; idx += stride) {
        int exp_s = ((int)init_buf[idx] + offset_mod_K) % K;
        if ((int)cur_buf[idx] != exp_s) local_err++;
    }
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

__global__ void verify_final_u32_kernel(
    const uint32_t* __restrict__ init_buf,
    const uint32_t* __restrict__ cur_buf,
    int64_t n_words,
    int parity,
    unsigned long long* __restrict__ error_count
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    int64_t base = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    unsigned int local_err = 0u;
    for (int64_t idx = base; idx < n_words; idx += stride) {
        uint32_t exp_w = parity ? ~init_buf[idx] : init_buf[idx];
        uint32_t diff = cur_buf[idx] ^ exp_w;
        if (diff != 0u) local_err += (unsigned int)__popc(diff);
    }
    if (local_err > 0u) atomicAdd(error_count, (unsigned long long)local_err);
}

extern "C" {

int configure_matched_kernels() {
    cudaError_t err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<12, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); if (err) return (int)err;
    err = cudaFuncSetAttribute(particles_fused_dram_kernel<12, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); return (int)err;
}

int query_matched_occupancy(int which) {
    int blks = 0;
    if (which == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, native_smem_rw1_kernel<2>, 512, 0);
    else if (which == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, native_reg_rw1_kernel<2>, 512, 0);
    else if (which == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, native_smem_u32_packed_kernel, 128, 0);
    else if (which == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, native_reg_u32_packed_kernel, 128, 0);
    else if (which == 4) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_fused_dram_kernel<12, false>, 512, 0);
    else if (which == 5) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, particles_fused_dram_kernel<12, true>, 512, 0);
    return blks;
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

// --- On-chip native launchers ---
int launch_native_smem_rw1(int K, const uint8_t* st_in, uint8_t* st_out, int64_t N, int n_cycles, unsigned long long* err, cudaStream_t stream) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (K == 2) native_smem_rw1_kernel<2><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else if (K == 3) native_smem_rw1_kernel<3><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else if (K == 12) native_smem_rw1_kernel<12><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else return -1;
    return (int)cudaGetLastError();
}

int launch_native_reg_rw1(int K, const uint8_t* st_in, uint8_t* st_out, int64_t N, int n_cycles, unsigned long long* err, cudaStream_t stream) {
    int block = 512;
    int grid = (int)((N + block - 1) / block);
    if (K == 2) native_reg_rw1_kernel<2><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else if (K == 3) native_reg_rw1_kernel<3><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else if (K == 12) native_reg_rw1_kernel<12><<<grid, block, 0, stream>>>(st_in, st_out, N, n_cycles, err);
    else return -1;
    return (int)cudaGetLastError();
}

int launch_native_smem_u32_packed(const uint32_t* w_in, uint32_t* w_out, int64_t n_words, int n_cycles, unsigned long long* err, cudaStream_t stream) {
    int block = 128;
    int grid = (int)((n_words + block - 1) / block);
    native_smem_u32_packed_kernel<<<grid, block, 0, stream>>>(w_in, w_out, n_words, n_cycles, err);
    return (int)cudaGetLastError();
}

int launch_native_reg_u32_packed(const uint32_t* w_in, uint32_t* w_out, int64_t n_words, int n_cycles, unsigned long long* err, cudaStream_t stream) {
    int block = 128;
    int grid = (int)((n_words + block - 1) / block);
    native_reg_u32_packed_kernel<<<grid, block, 0, stream>>>(w_in, w_out, n_words, n_cycles, err);
    return (int)cudaGetLastError();
}

// --- DRAM-streaming batched launchers (queue `n_steps` back-to-back on stream -> zero Python launch gap!) ---
int launch_fused_dram_batch(
    int K, int write_pos,
    const float* psi_base, const float* lam0,
    uint8_t* state_a, uint8_t* state_b,
    const float2* tab_th_f2, const float2* tab_psi_f2,
    float* out_xw, float* out_yw, float* out_zl,
    int64_t N, int start_step, int n_steps,
    unsigned long long* err, cudaStream_t stream
) {
    int block = 512;
    int grid = 1920; // 32 x 60 (shell, vessel) pairs = 24 full waves on 40-SM T4 @ 2 blocks/SM
    for (int i = 0; i < n_steps; ++i) {
        int step_id = start_step + i + 1;
        uint8_t* s_in = ((start_step + i) & 1) ? state_b : state_a;
        uint8_t* s_out = ((start_step + i) & 1) ? state_a : state_b;
        if (write_pos) {
            if (K == 2) particles_fused_dram_kernel<2, true><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, s_out, N, step_id, err);
            else if (K == 3) particles_fused_dram_kernel<3, true><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, s_out, N, step_id, err);
            else if (K == 12) particles_fused_dram_kernel<12, true><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, out_xw, out_yw, out_zl, s_out, N, step_id, err);
            else return -1;
        } else {
            if (K == 2) particles_fused_dram_kernel<2, false><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, nullptr, nullptr, nullptr, s_out, N, step_id, err);
            else if (K == 3) particles_fused_dram_kernel<3, false><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, nullptr, nullptr, nullptr, s_out, N, step_id, err);
            else if (K == 12) particles_fused_dram_kernel<12, false><<<grid, block, 0, stream>>>(psi_base, lam0, s_in, tab_th_f2, tab_psi_f2, nullptr, nullptr, nullptr, s_out, N, step_id, err);
            else return -1;
        }
    }
    return (int)cudaGetLastError();
}

int launch_native_dram_u8_1pass_batch(
    int K, uint8_t* buf_a, uint8_t* buf_b, int64_t N, int start_step, int n_steps,
    unsigned long long* err, cudaStream_t stream
) {
    int block = 512;
    int grid = 1920;
    for (int i = 0; i < n_steps; ++i) {
        uint8_t* s_in = ((start_step + i) & 1) ? buf_b : buf_a;
        uint8_t* s_out = ((start_step + i) & 1) ? buf_a : buf_b;
        if (K == 2) native_dram_u8_1pass_kernel<2><<<grid, block, 0, stream>>>(s_in, s_out, N, err);
        else if (K == 3) native_dram_u8_1pass_kernel<3><<<grid, block, 0, stream>>>(s_in, s_out, N, err);
        else if (K == 12) native_dram_u8_1pass_kernel<12><<<grid, block, 0, stream>>>(s_in, s_out, N, err);
        else return -1;
    }
    return (int)cudaGetLastError();
}

int launch_native_dram_u32_1pass_batch(
    uint32_t* buf_a, uint32_t* buf_b, int64_t n_words, int start_step, int n_steps, cudaStream_t stream
) {
    int block = 512;
    int grid = 1920;
    for (int i = 0; i < n_steps; ++i) {
        uint32_t* s_in = ((start_step + i) & 1) ? buf_b : buf_a;
        uint32_t* s_out = ((start_step + i) & 1) ? buf_a : buf_b;
        native_dram_u32_1pass_kernel<<<grid, block, 0, stream>>>(s_in, s_out, n_words);
    }
    return (int)cudaGetLastError();
}

int launch_native_dram_u8_2pass_batch(
    const uint8_t* src, uint8_t* dst, int64_t N, int n_steps, unsigned long long* err, cudaStream_t stream
) {
    int block = 512;
    int grid = 1920;
    for (int i = 0; i < n_steps; ++i) {
        mem_write_u8_kernel<<<grid, block, 0, stream>>>(src, dst, N);
        mem_read_verify_u8_kernel<<<grid, block, 0, stream>>>(src, dst, N, err);
    }
    return (int)cudaGetLastError();
}

int launch_native_dram_u32_2pass_batch(
    const uint32_t* src, uint32_t* dst, int64_t n_words, int n_steps, unsigned long long* err, cudaStream_t stream
) {
    int block = 512;
    int grid = 1920;
    for (int i = 0; i < n_steps; ++i) {
        mem_write_u32_kernel<<<grid, block, 0, stream>>>(src, dst, n_words);
        mem_read_verify_u32_kernel<<<grid, block, 0, stream>>>(src, dst, n_words, err);
    }
    return (int)cudaGetLastError();
}

int launch_verify_final_u8(const uint8_t* init_buf, const uint8_t* cur_buf, int64_t N, int K, int offset_mod_K, unsigned long long* err, cudaStream_t stream) {
    verify_final_u8_kernel<<<1920, 512, 0, stream>>>(init_buf, cur_buf, N, K, offset_mod_K, err);
    return (int)cudaGetLastError();
}

int launch_verify_final_u32(const uint32_t* init_buf, const uint32_t* cur_buf, int64_t n_words, int parity, unsigned long long* err, cudaStream_t stream) {
    verify_final_u32_kernel<<<1920, 512, 0, stream>>>(init_buf, cur_buf, n_words, parity, err);
    return (int)cudaGetLastError();
}

} // extern "C"
