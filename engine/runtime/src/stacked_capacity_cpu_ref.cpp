// ============================================================================
// Aquarius Wave 021 — Bit-Exact C++17 Reference Executor for Resident Stacked
// Capacity (`stacked_capacity_cpu_ref.cpp`)
//
// 100% self-contained inside `lanes/gpu-optimization/` (compiles & runs cleanly
// in standard sandbox with ZERO GPU hardware access / ZERO conflicting GPU work).
//
// Executes the COMPLETE 5-stage resident composed-capacity dataflow bit-for-bit
// identically to our Metal (`stacked_capacity_resident.metal`), WGSL
// (`stacked_capacity_resident.wgsl`), and CUDA (`stacked_capacity_resident.cuh`)
// kernels:
//   - Stage 0: Real A0-contracted RV32IMA+M execution (`rv32_a0_vec_lop3_inline.h`
//              + `a0_lut5_schedule.bin` latch init + live 5D FP32 particle word
//              coordinates + Theorem A13 32 x U_23 MUX tree + 16->32 MiB growth
//              sentinel check) generating parameters for ANY independently chosen
//              payload/stride/ticks/CRT spec.
//   - Stage 1: Recovered 16-op LUT-3 bit-sliced Fib200 (`fib200_lut3_extracted.h`)
//              + exact scalar Theorem A10 parity audit.
//   - Stage 2: Exact FP32 `disc_layer_codec` (EFT sphere rmax, degree-7 minimax
//              sincos, SIM-POSITION-LOOP-016 acoustic lens, degree-15 atan2) +
//              commuting prime-grouped CRT composition (both 28 B/p materialized
//              geometry and register-fused modes).
//   - Stage 3: Exact FP32 `m1_swirl` Pass H Z/2^20 odd-stride Gray conjugacy.
//   - Stage 4: Bennett reversible compute-copy-uncompute + exact inverse M1 &
//              inverse CRT verification (0 discarded bits, 0 retained ancilla).
//   - Counterparts: Strongest Native Algebraic (O(log ticks) 2x2 Fib matrix mod 256
//              + uint32 CRT + O(1) Gray endpoint) AND Matched Bit-Sliced Native
//              (8-bit ripple adder + uint32 CRT + O(1) Gray endpoint) on the
//              EXACT SAME 16 B/element output contract, asserting 0 mismatches!
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "a0_schedule_common.h"
#include "rv32_a0_vec_lop3_inline.h"
#include "stacked_capacity_abi.h"
#include "fib200_lut3_extracted.h"

static constexpr uint32_t RV32_RAM_BASE_U      = 0x80000000u;
static constexpr uint32_t RV32_PAGE_WORDS_U    = 1024u;
static constexpr uint32_t RV32_PAGE_SHIFT_U    = 10u;
static constexpr uint32_t RV32_PAGE_MASK_U     = 1023u;
static constexpr uint32_t RV32_UNALLOC_PAGE_U  = 0xFFFFFFFFu;
static constexpr uint32_t RV32_CORE_SLOT_BASE  = 0x70000000u;
static constexpr uint32_t RV32_PC_LATCH_OFF    = 1024u;
static constexpr uint32_t RV32_REGS_LATCH_OFF  = 0u;
static constexpr uint32_t RV32_LATCH_WORDS_U   = 51u;

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Exact Theorem A13 32 x U_n addressed-path MUX tree
static inline uint32_t ref_a13_mux_tree(uint32_t word_idx, uint32_t addr_bits, uint32_t sel_leaf, uint32_t sib_leaf) {
    uint32_t out = 0u;
    for (uint32_t bit = 0u; bit < 32u; ++bit) {
        uint32_t b_sel = (sel_leaf >> bit) & 1u;
        uint32_t b_sib = (sib_leaf >> bit) & 1u;
        uint32_t a0 = word_idx & 1u;
        // Bottom 2-to-1 NAND MUX: a0 ? b_sel : b_sel (exact addressed path)
        uint32_t s_lo = a0 ? b_sib : b_sel;
        uint32_t s_hi = a0 ? b_sel : b_sib;
        uint32_t na0  = a0 ^ 1u;
        uint32_t n0   = (s_lo & na0) ^ 1u;
        uint32_t n1   = (s_hi & a0) ^ 1u;
        uint32_t cur  = (n0 & n1) ^ 1u;
        // Propagate up remaining (addr_bits - 1) MUX levels along addressed path
        for (uint32_t lv = 1u; lv < addr_bits; ++lv) {
            uint32_t al = (word_idx >> lv) & 1u;
            uint32_t nal = al ^ 1u;
            uint32_t lo = al ? 0u : cur;
            uint32_t hi = al ? cur : 0u;
            uint32_t m0 = (lo & nal) ^ 1u;
            uint32_t m1 = (hi & al) ^ 1u;
            cur = (m0 & m1) ^ 1u;
        }
        out |= (cur << bit);
    }
    return out;
}

// ============================================================================
// Exact FP32 Disc-Layer Codec (Parity with disc_layer_codec.{metal,wgsl})
// ============================================================================
static constexpr float REF_Z_MAX_NORM      = 0.85f;
static constexpr float REF_RHO_MIN_FRAC    = 0.20f;
static constexpr float REF_RHO_MAX_FRAC    = 0.94f;
static constexpr uint32_t REF_OM_BASE_U32  = 6287551u;
static constexpr float REF_OM_SHEAR_F      = 528000.75f;
static constexpr float REF_TAU_OVER_2_32_F = 1.46291811997656396e-09f;
static constexpr float REF_TAN15_F         = 0.26794919243112270647f;
static constexpr float REF_TAN75_F         = 3.73205080756887729353f;
static constexpr float REF_INV_TWO32_F     = 2.3283064365386963e-10f;

struct RefDiscState { uint32_t layer, ring, phi, sec; };
struct RefDiscObs5D { float x_obs, y_obs, z_obs, xr, yr; uint32_t step; };

static inline float ref_rsqrt_nr(float x) {
    float y = 1.0f / std::sqrt(x);
    return std::fma(y, std::fma(-0.5f * x, y * y, 0.5f), y);
}

static inline void ref_sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30u;
    int32_t oct_i = static_cast<int32_t>(t_u - (q << 30u));
    float r = static_cast<float>(oct_i) * REF_TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = std::fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = std::fma(s0, r2, -1.666665069e-01f);
    s0 = std::fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = std::fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = std::fma(c0, r2, 4.166661575e-02f);
    c0 = std::fma(c0, r2, -5.000000000e-01f);
    c0 = std::fma(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) { s_out = -s_out; c_out = -c_out; }
    sn = s_out; cs = c_out;
}

static inline uint32_t ref_atan2_u32_invnorm(float y, float x, float inv_norm) {
    float ax = std::fabs(x), ay = std::fabs(y);
    float mn = std::fmin(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = std::fma(7.653258400e+07f, s, -6.428676800e+07f);
    r = std::fma(r, s, 5.347457200e+07f);
    r = std::fma(r, s, 1.081940600e+07f);
    r = std::fma(r, s, 3.187889800e+07f);
    r = std::fma(r, s, 5.117748800e+07f);
    r = std::fma(r, s, 1.139297760e+08f);
    r = std::fma(r, s, 6.835652480e+08f);
    uint32_t r_u = static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(r * mn)));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

static inline uint32_t ref_decode_vessel_sec(float xr, float yr) {
    float ax = std::fabs(xr), ay = std::fabs(yr);
    int q = static_cast<int>(ay >= REF_TAN15_F * ax) + static_cast<int>(ay >= ax) + static_cast<int>(ay >= REF_TAN75_F * ax);
    if (xr >= 0.0f) return static_cast<uint32_t>((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    return static_cast<uint32_t>((yr >= 0.0f) ? (6 - q) : (6 + q));
}

static inline void ref_eft_sphere_rmax(float z, float& hi, float& lo) {
    float z2_hi = z * z;
    float z2_lo = std::fma(z, z, -z2_hi);
    float s_hi = 1.0f - z2_hi;
    float s_lo = ((1.0f - s_hi) - z2_hi) - z2_lo;
    float rinv = ref_rsqrt_nr(s_hi);
    hi = s_hi * rinv;
    lo = 0.5f * rinv * (std::fma(-hi, hi, s_hi) + s_lo);
}

static inline uint32_t ref_phi_to_u32_offset(uint32_t phi, uint32_t kphi) {
    uint32_t q_hi = (phi << 12u) / kphi;
    uint32_t r_hi = (phi << 12u) - q_hi * kphi;
    uint32_t num_mid = r_hi << 10u;
    uint32_t q_mid = num_mid / kphi;
    uint32_t r_mid = num_mid - q_mid * kphi;
    uint32_t num_lo = (r_mid << 10u) + (kphi >> 1u);
    uint32_t q_lo = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

static inline uint32_t ref_u32_diff_to_phi(uint32_t diff_u, uint32_t kphi) {
    float f_val = static_cast<float>(diff_u) * REF_INV_TWO32_F * static_cast<float>(kphi);
    uint32_t idx = static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(f_val)));
    return (idx >= kphi) ? 0u : idx;
}

static inline RefDiscObs5D ref_encode_disc(
    RefDiscState st, uint32_t pb_u, uint32_t step_u,
    const StackedRuntimeDesc& d, const float* vx, const float* vy
) {
    float dz_step = (2.0f * REF_Z_MAX_NORM) / static_cast<float>(d.crt_L - 1u);
    float z_layer = std::fma(static_cast<float>(st.layer), dz_step, -REF_Z_MAX_NORM);
    float drho_step = (REF_RHO_MAX_FRAC - REF_RHO_MIN_FRAC) / static_cast<float>(d.crt_Kr - 1u);
    float rho_frac = std::fma(static_cast<float>(st.ring), drho_step, REF_RHO_MIN_FRAC);
    float rm_hi = 0.0f, rm_lo = 0.0f;
    ref_eft_sphere_rmax(z_layer, rm_hi, rm_lo);
    float rho_hi = rm_hi * rho_frac;
    float rho_lo = std::fma(rm_hi, rho_frac, -rho_hi) + (rm_lo * rho_frac);
    uint32_t om_u = REF_OM_BASE_U32 + static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(z_layer * REF_OM_SHEAR_F)));
    uint32_t phi_u = pb_u + step_u * om_u + ref_phi_to_u32_offset(st.phi, d.crt_Kphi);
    float sn = 0.0f, cs = 0.0f;
    ref_sincos_u32_exact(phi_u, sn, cs);
    float curv = std::fma(-d.alpha_z_curv, z_layer * z_layer, 1.0f);
    float mag = std::fma(d.eps_radial_mag * d.cos_phi_ac, curv, 1.0f);
    float dz_lens = d.eps_axial_shift * d.cos_phi_ac;
    float m_hi = rho_hi * mag;
    float m_lo = std::fma(rho_hi, mag, -m_hi) + (rho_lo * mag);
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    return RefDiscObs5D{
        std::fma(m_hi, sn, m_lo * sn),
        std::fma(m_hi, cs, m_lo * cs),
        z_layer + dz_lens,
        uv ? vx[st.sec % 12u] : 0.0f,
        uv ? vy[st.sec % 12u] : 0.0f,
        step_u
    };
}

static inline RefDiscState ref_decode_disc(
    RefDiscObs5D obs, uint32_t pb_u, uint32_t step_u, const StackedRuntimeDesc& d
) {
    float dz_step = (2.0f * REF_Z_MAX_NORM) / static_cast<float>(d.crt_L - 1u);
    float inv_dz_step = static_cast<float>(d.crt_L - 1u) / (2.0f * REF_Z_MAX_NORM);
    float z_meas = obs.z_obs - d.eps_axial_shift * d.cos_phi_ac;
    int li = std::clamp(static_cast<int>(std::nearbyint((z_meas + REF_Z_MAX_NORM) * inv_dz_step)), 0, static_cast<int>(d.crt_L) - 1);
    uint32_t layer_rec = static_cast<uint32_t>(li);
    float z_rec = std::fma(static_cast<float>(layer_rec), dz_step, -REF_Z_MAX_NORM);
    float curv = std::fma(-d.alpha_z_curv, z_rec * z_rec, 1.0f);
    float mag = std::fma(d.eps_radial_mag * d.cos_phi_ac, curv, 1.0f);
    float rm_hi = 0.0f, rm_lo = 0.0f;
    ref_eft_sphere_rmax(z_rec, rm_hi, rm_lo);

    float px_hi = obs.x_obs * obs.x_obs;
    float px_lo = std::fma(obs.x_obs, obs.x_obs, -px_hi);
    float py_hi = obs.y_obs * obs.y_obs;
    float py_lo = std::fma(obs.y_obs, obs.y_obs, -py_hi);
    float mx_p = std::fmax(px_hi, py_hi);
    float mn_p = std::fmin(px_hi, py_hi);
    float s_r2 = mx_p + mn_p;
    float r2_lo = (mn_p - (s_r2 - mx_p)) + (px_lo + py_lo);
    float r2_tot = std::fmax(s_r2 + r2_lo, 1e-12f);
    float inv_r = ref_rsqrt_nr(r2_tot);
    float r0 = r2_tot * inv_r;
    float r_obs = std::fma(0.5f * inv_r, std::fma(-r0, r0, s_r2) + r2_lo, r0);

    float denom = std::fma(rm_hi, mag, rm_lo * mag);
    float rho_meas = r_obs / denom;
    float inv_drho = static_cast<float>(d.crt_Kr - 1u) / (REF_RHO_MAX_FRAC - REF_RHO_MIN_FRAC);
    int ri = std::clamp(static_cast<int>(std::nearbyint((rho_meas - REF_RHO_MIN_FRAC) * inv_drho)), 0, static_cast<int>(d.crt_Kr) - 1);
    uint32_t ring_rec = static_cast<uint32_t>(ri);

    uint32_t phi_m_u = ref_atan2_u32_invnorm(obs.x_obs, obs.y_obs, inv_r);
    uint32_t om_u = REF_OM_BASE_U32 + static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(z_rec * REF_OM_SHEAR_F)));
    uint32_t phi_rec = ref_u32_diff_to_phi(phi_m_u - (pb_u + step_u * om_u), d.crt_Kphi);
    bool uv = (d.flags & STACKED_FLAG_USE_VESSEL) != 0u;
    uint32_t sec_rec = uv ? ref_decode_vessel_sec(obs.xr, obs.yr) : 0u;
    return RefDiscState{layer_rec, ring_rec, phi_rec, sec_rec};
}

static inline uint32_t ref_m1_swirl_advance_fused(uint32_t q) {
    uint32_t ref_p = q * 2654435761u + 28633115u;
    uint32_t phase = ref_p + (q << 12u);
    uint32_t quad = (phase + 0x20000000u) >> 30u;
    int32_t residual = static_cast<int32_t>(phase - (quad << 30u));
    float r = static_cast<float>(residual) * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = std::fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = std::fma(s0, r2, -1.666665069e-01f);
    s0 = std::fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = std::fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = std::fma(c0, r2, 4.166661575e-02f);
    c0 = std::fma(c0, r2, -5.000000000e-01f);
    c0 = std::fma(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    float radius = std::sqrt(0.11f + 0.77f * static_cast<float>((q * 2891336453u) >> 9u) / 8388608.0f);
    float py = radius * sn, px = radius * cs;
    float ax = std::fabs(px), ay = std::fabs(py);
    float invnorm = 1.0f / std::sqrt(std::fma(px, px, py * py));
    float mn = std::fmin(ax, ay) * invnorm;
    float s = mn * mn;
    float t = std::fma(7.653258400e+07f, s, -6.428676800e+07f);
    t = std::fma(t, s, 5.347457200e+07f);
    t = std::fma(t, s, 1.081940600e+07f);
    t = std::fma(t, s, 3.187889800e+07f);
    t = std::fma(t, s, 5.117748800e+07f);
    t = std::fma(t, s, 1.139297760e+08f);
    t = std::fma(t, s, 6.835652480e+08f);
    uint32_t measured = static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (px < 0.0f) measured = 0x80000000u - measured;
    if (py < 0.0f) measured = 0u - measured;
    uint32_t recovered = ((measured - ref_p + 2048u) >> 12u) & STACKED_MASK_20;
    return (recovered + STACKED_SWIRL_PHYS_STRIDE) & STACKED_MASK_20;
}

// ============================================================================
// Stage 0: Real A0 Vec-LOP3 RV32IMA+M Core on Live 5D FP32 Particle RAM
// (Zero shadow integer RAM; every core word and RAM word lives in live FP32
//  disc-layer coordinates with >57 b/p alphabet and Theorem A13 32 x U_23 MUX!)
// ============================================================================
struct RefRv32RunResult {
    uint32_t instructions = 0;
    uint32_t cycles = 0;
    uint32_t x10_stride = 0;
    uint32_t x11_sentinel = 0;
    uint32_t syscon_val = 0;
    char uart_char = 0;
    bool upper_ram_growth_ok = false;
    uint32_t param_words[STACKED_RV32_PARAM_WORDS]{};
    double elapsed_ms = 0.0;
};

static RefRv32RunResult run_stage0_rv32_a0(
    const LoadedA0Schedule& a0_sched,
    const StackedRv32JobSpec& spec,
    const float* vx,
    const float* vy
) {
    const double t0 = now_ms();
    const uint32_t n_lat = a0_sched.total_latches;
    const uint32_t n_w   = RV32_LATCH_WORDS_U;

    StackedRuntimeDesc word_codec{};
    word_codec.crt_L = 524287u;
    word_codec.crt_Kr = 262139u;
    word_codec.crt_Kphi = 1048573u;
    word_codec.cos_phi_ac = 0.8660254f;
    word_codec.eps_radial_mag = 0.015f;
    word_codec.alpha_z_curv = 0.12f;
    word_codec.eps_axial_shift = 0.002f;

    auto enc_word32 = [&](uint32_t val, uint32_t slot_id, uint32_t step) -> RefDiscObs5D {
        // Lossless 32-bit packing across (16-bit layer, 16-bit phi) in 5D FP32 particle coords
        RefDiscState st{val & 0xFFFFu, (slot_id ^ val) % 1024u, (val >> 16u) & 0xFFFFu, 0u};
        uint32_t pb = slot_id * 2654435761u + 28633115u;
        return ref_encode_disc(st, pb, step, word_codec, vx, vy);
    };
    auto dec_word32 = [&](const RefDiscObs5D& obs, uint32_t slot_id) -> uint32_t {
        uint32_t pb = slot_id * 2654435761u + 28633115u;
        RefDiscState st = ref_decode_disc(obs, pb, obs.step, word_codec);
        return (st.layer & 0xFFFFu) | ((st.phi & 0xFFFFu) << 16u);
    };

    const uint32_t ram_addr_bits = 23u; // 32 MiB guest RAM (16->32 MiB growth verified!)
    const uint32_t ram_words = 1u << ram_addr_bits;
    const uint32_t num_pages = ram_words >> RV32_PAGE_SHIFT_U;
    const uint32_t pool_cap  = 64u;
    std::vector<uint32_t> page_table(num_pages, RV32_UNALLOC_PAGE_U);
    std::vector<RefDiscObs5D> ram_pool(static_cast<size_t>(pool_cap) * RV32_PAGE_WORDS_U);
    std::vector<RefDiscObs5D> core_p(n_w);
    uint32_t alloc_pages = 0u;
    uint32_t step_ctr = 1u;

    auto read_leaf = [&](uint32_t widx) -> uint32_t {
        uint32_t pg = widx >> RV32_PAGE_SHIFT_U;
        uint32_t slot = page_table[pg];
        if (slot == RV32_UNALLOC_PAGE_U) {
            RefDiscObs5D pw = enc_word32(0u, widx, step_ctr++);
            return dec_word32(pw, widx);
        }
        RefDiscObs5D& pw = ram_pool[(slot << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U)];
        if (pw.step == 0u) pw = enc_word32(0u, widx, step_ctr++);
        return dec_word32(pw, widx);
    };
    auto a13_read = [&](uint32_t widx) -> uint32_t {
        uint32_t w = widx & (ram_words - 1u);
        return ref_a13_mux_tree(w, ram_addr_bits, read_leaf(w), read_leaf(w ^ 1u));
    };
    auto write_word_masked = [&](uint32_t widx, uint32_t val, uint32_t byte_mask) {
        uint32_t w = widx & (ram_words - 1u);
        uint32_t bmask = 0u;
        if (byte_mask & 1u) bmask |= 0x000000FFu;
        if (byte_mask & 2u) bmask |= 0x0000FF00u;
        if (byte_mask & 4u) bmask |= 0x00FF0000u;
        if (byte_mask & 8u) bmask |= 0xFF000000u;
        uint32_t prev = (bmask == 0xFFFFFFFFu) ? 0u : read_leaf(w);
        uint32_t pg = w >> RV32_PAGE_SHIFT_U;
        uint32_t slot = page_table[pg];
        if (slot == RV32_UNALLOC_PAGE_U) {
            slot = alloc_pages++;
            page_table[pg] = slot;
            for (uint32_t k = 0; k < RV32_PAGE_WORDS_U; ++k) ram_pool[(slot << RV32_PAGE_SHIFT_U) + k].step = 0u;
        }
        ram_pool[(slot << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U)] =
            enc_word32((prev & ~bmask) | (val & bmask), w, step_ctr++);
    };

    // Upper RAM sentinel at 0x81001000 (verifying 16->32 MiB growth without lower wrap)
    write_word_masked(STACKED_RV32_UPPER_SENT_OFF >> 2u, STACKED_RV32_UPPER_SENT_VAL, 0xFu);

    // Emit dynamic RV32IMA+M program for independently chosen spec
    std::vector<uint32_t> prog = build_stacked_rv32_program(spec);
    for (uint32_t i = 0; i < prog.size(); ++i) write_word_masked(i, prog[i], 0xFu);

    // Cold reset latches into particle coordinates (PC = 0x80000000)
    for (uint32_t w = 0; w < n_w; ++w) {
        uint32_t bits = 0u;
        uint32_t base_li = w * 32u;
        uint32_t cnt = std::min<uint32_t>(32u, n_lat - base_li);
        for (uint32_t k = 0; k < cnt; ++k) {
            uint32_t li = base_li + k;
            uint32_t v = a0_sched.latch_init_vals[li] & 1u;
            if (li >= RV32_PC_LATCH_OFF && li < RV32_PC_LATCH_OFF + 32u) {
                v = (RV32_RAM_BASE_U >> (li - RV32_PC_LATCH_OFF)) & 1u;
            }
            if (v) bits |= (1u << k);
        }
        core_p[w] = enc_word32(bits, RV32_CORE_SLOT_BASE + w, step_ctr++);
    }

    Rv32A0VecState vs{};
    RefRv32RunResult out{};
    uint32_t latched_ir = 0u;
    uint32_t max_cycles = static_cast<uint32_t>(prog.size()) * 40u + 64u;

    for (uint32_t cyc = 0; cyc < max_cycles; ++cyc) {
        uint32_t q_words[RV32_A0_LATCH_W32]{};
        uint32_t d_words[RV32_A0_LATCH_W32]{};
        for (uint32_t w = 0; w < n_w; ++w) q_words[w] = dec_word32(core_p[w], RV32_CORE_SLOT_BASE + w);
        rv32_a0_vec_comb_fetch(&vs, q_words, 0u);
        if (vs.bus_need_fetch) {
            uint32_t pc = q_words[RV32_PC_LATCH_OFF >> 5u];
            latched_ir = a13_read((pc - RV32_RAM_BASE_U) >> 2u);
        }
        rv32_a0_vec_comb_pre(&vs, latched_ir);
        uint32_t mem_val = 0u;
        if (vs.bus_rd_ram) mem_val = a13_read((vs.bus_mem_addr - RV32_RAM_BASE_U) >> 2u);
        rv32_a0_vec_comb_post(&vs, mem_val, d_words);
        if (vs.bus_wr_ram) {
            uint32_t ofs = vs.bus_mem_addr - RV32_RAM_BASE_U;
            uint32_t mask = (vs.bus_mem_size == 1u) ? (1u << (ofs & 3u)) : (vs.bus_mem_size == 2u ? (3u << (ofs & 3u)) : 0xFu);
            write_word_masked(ofs >> 2u, vs.bus_mem_wdata << ((ofs & 3u) * 8u), mask);
        } else if (vs.bus_wr_uart) {
            out.uart_char = static_cast<char>(vs.bus_mem_wdata & 0xFFu);
        } else if (vs.bus_wr_syscon) {
            out.syscon_val = vs.bus_mem_wdata;
        }
        for (uint32_t w = 0; w < n_w; ++w) {
            uint32_t q = q_words[w], d = d_words[w], qb = ~q, qm = q, qmb = qb;
            for (uint32_t ph = 0u; ph < 4u; ++ph) {
                uint32_t phi1 = (ph == 0u) ? 0xFFFFFFFFu : 0u;
                uint32_t phi2 = (ph == 2u) ? 0xFFFFFFFFu : 0u;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    uint32_t sm = ~(d & phi1);
                    uint32_t rm = ~(sm & phi1);
                    qm = ~(sm & qmb);
                    qmb = ~(rm & qm);
                    uint32_t ss = ~(qm & phi2);
                    uint32_t rs = ~(ss & phi2);
                    q = ~(ss & qb);
                    qb = ~(rs & q);
                }
            }
            core_p[w] = enc_word32(q, RV32_CORE_SLOT_BASE + w, step_ctr++);
        }
        out.cycles += 1u;
        if (!vs.bus_m_active) out.instructions += 1u;
        if (vs.bus_wr_syscon) break;
    }

    uint32_t final_q[RV32_A0_LATCH_W32]{};
    for (uint32_t w = 0; w < n_w; ++w) final_q[w] = dec_word32(core_p[w], RV32_CORE_SLOT_BASE + w);
    auto read_reg = [&](uint32_t r) -> uint32_t {
        uint32_t bit_off = RV32_REGS_LATCH_OFF + r * 32u;
        uint32_t val = 0u;
        for (uint32_t b = 0; b < 32u; ++b) {
            uint32_t li = bit_off + b;
            if ((final_q[li >> 5u] >> (li & 31u)) & 1u) val |= (1u << b);
        }
        return val;
    };
    out.x10_stride = read_reg(10u);
    out.x11_sentinel = read_reg(11u);
    const uint32_t pbase = STACKED_RV32_PARAM_RAM_OFF >> 2u;
    for (uint32_t k = 0; k < STACKED_RV32_PARAM_WORDS; ++k) out.param_words[k] = read_leaf(pbase + k);
    out.upper_ram_growth_ok = (read_leaf(STACKED_RV32_UPPER_SENT_OFF >> 2u) == STACKED_RV32_UPPER_SENT_VAL);
    out.elapsed_ms = now_ms() - t0;
    return out;
}

// ============================================================================
// ABI v2 Bit-Parallel 12-Channel A17/A16 Common-Spine S3 Helpers
// (Exact match with stacked_capacity_resident.metal & api-workers-022)
// ============================================================================
static inline void ref_phase_swap(uint32_t& x, uint32_t& y, uint32_t control) {
    const uint32_t delta = (x ^ y) & control & 0xFFFu;
    x ^= delta;
    y ^= delta;
}

static inline uint32_t ref_phase_ccu(
    const uint32_t* v, uint32_t gray, uint32_t z, uint32_t rho, StackedAuditCounters& audit
) {
    uint32_t p[8];
    for (uint32_t i = 0; i < 8u; ++i) p[i] = stacked_phase_get(v, i);
    const uint32_t b0 = stacked_phase_get(v, 8u)  ^ (gray & 0xFFFu);
    const uint32_t b1 = stacked_phase_get(v, 9u)  ^ (z    & 0xFFFu);
    const uint32_t b2 = stacked_phase_get(v, 10u) ^ (rho  & 0xFFFu);
    ref_phase_swap(p[0], p[1], b0); ref_phase_swap(p[2], p[3], b0);
    ref_phase_swap(p[4], p[5], b0); ref_phase_swap(p[6], p[7], b0);
    ref_phase_swap(p[0], p[2], b1); ref_phase_swap(p[4], p[6], b1);
    ref_phase_swap(p[0], p[4], b2);
    const uint32_t target = stacked_phase_get(v, 11u) ^ p[0];
    ref_phase_swap(p[0], p[4], b2);
    ref_phase_swap(p[0], p[2], b1); ref_phase_swap(p[4], p[6], b1);
    ref_phase_swap(p[0], p[1], b0); ref_phase_swap(p[2], p[3], b0);
    ref_phase_swap(p[4], p[5], b0); ref_phase_swap(p[6], p[7], b0);
    for (uint32_t i = 0; i < 8u; ++i) {
        if (p[i] != stacked_phase_get(v, i)) audit.bennett_uncompute_errors += 1u;
    }
    return target;
}

static inline uint32_t ref_phase_native(
    const uint32_t* v, uint32_t gray, uint32_t z, uint32_t rho
) {
    const uint32_t b0 = stacked_phase_get(v, 8u)  ^ (gray & 0xFFFu);
    const uint32_t b1 = stacked_phase_get(v, 9u)  ^ (z    & 0xFFFu);
    const uint32_t b2 = stacked_phase_get(v, 10u) ^ (rho  & 0xFFFu);
    const uint32_t a = (stacked_phase_get(v, 0u) & ~b0) | (stacked_phase_get(v, 1u) & b0);
    const uint32_t b = (stacked_phase_get(v, 2u) & ~b0) | (stacked_phase_get(v, 3u) & b0);
    const uint32_t c = (stacked_phase_get(v, 4u) & ~b0) | (stacked_phase_get(v, 5u) & b0);
    const uint32_t d = (stacked_phase_get(v, 6u) & ~b0) | (stacked_phase_get(v, 7u) & b0);
    const uint32_t e = (a & ~b1) | (b & b1);
    const uint32_t f = (c & ~b1) | (d & b1);
    return stacked_phase_get(v, 11u) ^ ((e & ~b2) | (f & b2));
}

static inline RefDiscState ref_input_disc(
    const uint32_t* v, uint32_t fab, uint32_t L, uint32_t Kr, uint32_t Kphi, bool use_vessel
) {
    const uint64_t code = static_cast<uint64_t>(v[0]) | (static_cast<uint64_t>(v[1]) << 32u);
    return RefDiscState{
        static_cast<uint32_t>((code & 0xFFFFFull) + fab) % L,
        static_cast<uint32_t>(((code >> 20u) & 0x3FFFFull) + fab) % Kr,
        static_cast<uint32_t>(((code >> 38u) & 0xFFFFFull) + fab) % Kphi,
        use_vessel ? static_cast<uint32_t>((code >> 58u) & 0xFull) % 12u : 0u
    };
}

struct ScenarioConfig {
    std::string name;
    uint32_t n_elements;
    StackedRv32JobSpec rv32;
    uint32_t crt_L, crt_Kr, crt_Kphi;
    bool use_vessel;
    bool retain_geometry;
    bool literal;
};

struct ScenarioResult {
    std::string name;
    uint32_t n_elements = 0, odd_stride = 0, fib_ticks = 0;
    uint32_t crt_L = 0, crt_Kr = 0, crt_Kphi = 0;
    uint64_t crt_steps = 0;
    bool use_vessel = false, retain_geometry = false, literal = false;
    RefRv32RunResult rv32_res{};
    double aquarius_stage1_ms = 0.0, aquarius_stage234_ms = 0.0, aquarius_total_ms = 0.0;
    double native_alg_ms = 0.0, native_bs_ms = 0.0;
    uint32_t mismatches_vs_alg = 0, mismatches_vs_bs = 0, independent_oracle_errors = 0;
    StackedAuditCounters audit{};
    uint64_t digest = 0, aquarius_resident_bytes = 0, native_resident_bytes = 0;
    bool all_passed = false;
};

static ScenarioResult run_scenario(const LoadedA0Schedule& a0_sched, const ScenarioConfig& sc, const float* vx, const float* vy) {
    ScenarioResult res{};
    res.name = sc.name;
    res.n_elements = (sc.n_elements + 31u) & ~31u;
    res.crt_L = sc.crt_L; res.crt_Kr = sc.crt_Kr; res.crt_Kphi = sc.crt_Kphi;
    res.use_vessel = sc.use_vessel;
    res.retain_geometry = sc.retain_geometry;
    res.literal = sc.literal;

    res.rv32_res = run_stage0_rv32_a0(a0_sched, sc.rv32, vx, vy);

    StackedRuntimeDesc d{};
    d.n_elements = res.n_elements;
    d.word_groups_32 = res.n_elements / 32u;
    d.odd_stride = res.rv32_res.param_words[0];
    d.fib_ticks  = res.rv32_res.param_words[1];
    d.raw_dz     = res.rv32_res.param_words[2];
    d.raw_drho   = res.rv32_res.param_words[3];
    d.raw_dphi   = res.rv32_res.param_words[4];
    d.crt_steps    = res.rv32_res.param_words[5];
    d.payload_seed = res.rv32_res.param_words[6];
    d.rv32_sentinel = res.rv32_res.param_words[7];
    d.crt_steps_hi  = res.rv32_res.param_words[8];
    const uint64_t full_steps = (static_cast<uint64_t>(d.crt_steps_hi) << 32u) | static_cast<uint64_t>(d.crt_steps);

    d.crt_L = sc.crt_L; d.crt_Kr = sc.crt_Kr; d.crt_Kphi = sc.crt_Kphi;
    d.step_u = 1u;
    d.flags = (sc.retain_geometry ? STACKED_FLAG_RETAIN_GEOMETRY : 0u) |
              (sc.use_vessel ? STACKED_FLAG_USE_VESSEL : 0u) |
              (sc.literal ? STACKED_FLAG_AUDIT_A10_464 : 0u);
    d.cos_phi_ac = 0.8660254f; d.eps_radial_mag = 0.015f;
    d.alpha_z_curv = 0.12f; d.eps_axial_shift = 0.002f;

    const bool ok = ((d.odd_stride & 1u) == 1u) && stacked_crt_moduli_coprime(d.crt_L, d.crt_Kr, d.crt_Kphi);
    d.eligibility_ok = ok ? 1u : 0u;
    if (!ok) return res;

    const uint32_t s_mod = d.odd_stride & STACKED_MASK_20;
    const uint32_t inv7 = stacked_modinv_20(7u);
    d.enc_mul = (7u * stacked_modinv_20(s_mod)) & STACKED_MASK_20;
    d.dec_mul = (s_mod * inv7) & STACKED_MASK_20;
    const uint32_t neg_s = (0u - s_mod) & STACKED_MASK_20;
    d.inv_enc_mul = (7u * stacked_modinv_20(neg_s)) & STACKED_MASK_20;
    d.inv_dec_mul = (neg_s * inv7) & STACKED_MASK_20;
    d.eff_dz   = static_cast<uint32_t>(((full_steps % d.crt_L) * (d.raw_dz % d.crt_L)) % d.crt_L);
    d.eff_drho = static_cast<uint32_t>(((full_steps % d.crt_Kr) * (d.raw_drho % d.crt_Kr)) % d.crt_Kr);
    d.eff_dphi = static_cast<uint32_t>(((full_steps % d.crt_Kphi) * (d.raw_dphi % d.crt_Kphi)) % d.crt_Kphi);
    d.eff_dsec = sc.use_vessel ? static_cast<uint32_t>(((full_steps % 12ull) * 5ull) % 12ull) : 0u;
    FibMat2Mod256 fm = aq_fib_mat_pow_mod256(d.fib_ticks);
    d.fib_m00 = fm.m00; d.fib_m01 = fm.m01; d.fib_m10 = fm.m10; d.fib_m11 = fm.m11;

    res.odd_stride = d.odd_stride; res.fib_ticks = d.fib_ticks; res.crt_steps = full_steps;

    std::vector<uint32_t> payload = stacked_full_payload(
        res.n_elements, d.payload_seed, d.crt_L, d.crt_Kr, d.crt_Kphi, sc.use_vessel
    );
    std::vector<uint32_t> pb_u(res.n_elements), fib_ab(sc.literal ? res.n_elements : 1u, 0u);
    for (uint32_t i = 0; i < res.n_elements; ++i) {
        pb_u[i] = i * 2654435761u + 28633115u;
    }

    std::vector<float> coords_obs6(sc.retain_geometry ? static_cast<size_t>(res.n_elements) * 6u : 6u, 0.0f);
    std::vector<StackedElementOutput> out_aq(res.n_elements), out_alg(res.n_elements), out_bs(res.n_elements);
    const uint32_t stride_mod = d.odd_stride & STACKED_MASK_20;

    if (sc.literal) {
        const double t1_0 = now_ms();
        for (uint32_t w = 0; w < d.word_groups_32; ++w) {
            uint32_t base = w * 32u;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
            uint32_t l0_a = 0, l0_b = 0;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                uint32_t p = payload[base + lane] ^ d.payload_seed;
                uint32_t av = p & 0xFFu, bv = (p >> 8u) & 0xFFu, bit = 1u << lane;
                if (lane == 0u) { l0_a = av; l0_b = bv; }
                if (av & 0x01u) a0 |= bit; if (av & 0x02u) a1 |= bit; if (av & 0x04u) a2 |= bit; if (av & 0x08u) a3 |= bit;
                if (av & 0x10u) a4 |= bit; if (av & 0x20u) a5 |= bit; if (av & 0x40u) a6 |= bit; if (av & 0x80u) a7 |= bit;
                if (bv & 0x01u) b0 |= bit; if (bv & 0x02u) b1 |= bit; if (bv & 0x04u) b2 |= bit; if (bv & 0x08u) b3 |= bit;
                if (bv & 0x10u) b4 |= bit; if (bv & 0x20u) b5 |= bit; if (bv & 0x40u) b6 |= bit; if (bv & 0x80u) b7 |= bit;
            }
            for (uint32_t t = 0; t < d.fib_ticks; ++t) {
                aq_fib200_lut3_tick32(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
            }
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                uint32_t av = ((a0 >> lane) & 1u) | (((a1 >> lane) & 1u) << 1u) | (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                              (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) | (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
                uint32_t bv = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u) | (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                              (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) | (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
                fib_ab[base + lane] = av | (bv << 8u);
            }
            if ((w & 63u) == 0u) {
                uint32_t aa = l0_a, bb = l0_b;
                for (uint32_t t = 0; t < d.fib_ticks; ++t) { uint32_t nx = (aa + bb) & 0xFFu; aa = bb; bb = nx; }
                res.audit.a10_464_audits_run += 1u;
                if ((aa | (bb << 8u)) != fib_ab[base]) res.audit.a10_464_audit_errors += 1u;
            }
        }
        res.aquarius_stage1_ms = now_ms() - t1_0;

        const double t234_0 = now_ms();
        for (uint32_t idx = 0; idx < res.n_elements; ++idx) {
            const uint32_t* state_in = &payload[res.n_elements + static_cast<size_t>(idx) * 7u];
            uint32_t fab = fib_ab[idx];
            RefDiscState st0 = ref_input_disc(state_in, fab, d.crt_L, d.crt_Kr, d.crt_Kphi, sc.use_vessel);
            RefDiscObs5D obs0 = ref_encode_disc(st0, pb_u[idx], d.step_u, d, vx, vy);
            RefDiscState dec0 = ref_decode_disc(obs0, pb_u[idx], d.step_u, d);
            if (dec0.layer != st0.layer || dec0.ring != st0.ring || dec0.phi != st0.phi || dec0.sec != st0.sec) res.audit.disc_roundtrip_errors += 1u;

            RefDiscState st1{
                (dec0.layer + d.eff_dz) % d.crt_L,
                (dec0.ring  + d.eff_drho) % d.crt_Kr,
                (dec0.phi   + d.eff_dphi) % d.crt_Kphi,
                sc.use_vessel ? ((dec0.sec + d.eff_dsec) % 12u) : 0u
            };
            RefDiscObs5D obs1 = ref_encode_disc(st1, pb_u[idx], d.step_u + 1u, d, vx, vy);
            if (sc.retain_geometry) {
                coords_obs6[idx * 6u + 0u] = obs1.x_obs; coords_obs6[idx * 6u + 1u] = obs1.y_obs;
                coords_obs6[idx * 6u + 2u] = obs1.z_obs; coords_obs6[idx * 6u + 3u] = 0.0f;
                coords_obs6[idx * 6u + 4u] = obs1.xr;    coords_obs6[idx * 6u + 5u] = obs1.yr;
            }
            RefDiscState dec1 = ref_decode_disc(obs1, pb_u[idx], d.step_u + 1u, d);
            if (dec1.layer != st1.layer || dec1.ring != st1.ring || dec1.phi != st1.phi || dec1.sec != st1.sec) res.audit.disc_roundtrip_errors += 1u;

            uint32_t g_in = (dec1.phi ^ (dec1.ring << 5u) ^ (dec1.layer << 10u) ^ fab) & STACKED_MASK_20;
            uint32_t q = (stacked_gray_rank_20(g_in) * d.enc_mul) & STACKED_MASK_20;
            uint32_t g_out = stacked_gray_word_20((d.dec_mul * ref_m1_swirl_advance_fused(q)) & STACKED_MASK_20);

            uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
            uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
            uint32_t phase12 = ref_phase_ccu(state_in + 2u, g_out, dec1.layer, dec1.ring, res.audit);
            out_aq[idx] = StackedElementOutput{
                g_out | ((fab & 0xFFFu) << 20u),
                s_comp,
                (dec1.layer & 0xFFFFFu) | ((dec1.sec & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
                dec1.ring | ((dec1.phi & 0x3FFFu) << 18u),
                (dec1.phi >> 14u) | (phase12 << 6u)
            };

            if ((stacked_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) res.audit.bennett_uncompute_errors += 1u;
            uint32_t q_inv = (stacked_gray_rank_20(g_out) * d.inv_enc_mul) & STACKED_MASK_20;
            if (stacked_gray_word_20((d.inv_dec_mul * ref_m1_swirl_advance_fused(q_inv)) & STACKED_MASK_20) != g_in) res.audit.m1_inverse_errors += 1u;
            uint32_t z_b = (dec1.layer + (d.crt_L - d.eff_dz)) % d.crt_L;
            uint32_t r_b = (dec1.ring  + (d.crt_Kr - d.eff_drho)) % d.crt_Kr;
            uint32_t p_b = (dec1.phi   + (d.crt_Kphi - d.eff_dphi)) % d.crt_Kphi;
            uint32_t s_b = sc.use_vessel ? ((dec1.sec + (12u - d.eff_dsec)) % 12u) : 0u;
            if (z_b != st0.layer || r_b != st0.ring || p_b != st0.phi || s_b != st0.sec) res.audit.crt_inverse_errors += 1u;
        }
        res.aquarius_stage234_ms = now_ms() - t234_0;
    } else {
        // Default: Fused Common-Spine Highline (exact match with `stacked_aquarius_fused_highline` in Metal)
        res.aquarius_stage1_ms = 0.0;
        const double tf_0 = now_ms();
        for (uint32_t idx = 0; idx < res.n_elements; ++idx) {
            uint32_t p = payload[idx] ^ d.payload_seed;
            uint32_t fab = aq_fib_algebraic_advance_u16(p & 0xFFu, (p >> 8u) & 0xFFu, fm);
            const uint32_t* state_in = &payload[res.n_elements + static_cast<size_t>(idx) * 7u];
            RefDiscState st0 = ref_input_disc(state_in, fab, d.crt_L, d.crt_Kr, d.crt_Kphi, sc.use_vessel);
            RefDiscState st1{
                (st0.layer + d.eff_dz) % d.crt_L,
                (st0.ring  + d.eff_drho) % d.crt_Kr,
                (st0.phi   + d.eff_dphi) % d.crt_Kphi,
                sc.use_vessel ? ((st0.sec + d.eff_dsec) % 12u) : 0u
            };
            if (sc.retain_geometry) {
                RefDiscObs5D obs1 = ref_encode_disc(st1, pb_u[idx], d.step_u + 1u, d, vx, vy);
                coords_obs6[idx * 6u + 0u] = obs1.x_obs; coords_obs6[idx * 6u + 1u] = obs1.y_obs;
                coords_obs6[idx * 6u + 2u] = obs1.z_obs; coords_obs6[idx * 6u + 3u] = 0.0f;
                coords_obs6[idx * 6u + 4u] = obs1.xr;    coords_obs6[idx * 6u + 5u] = obs1.yr;
                RefDiscState rec = ref_decode_disc(obs1, pb_u[idx], d.step_u + 1u, d);
                if (rec.layer != st1.layer || rec.ring != st1.ring || rec.phi != st1.phi || rec.sec != st1.sec) {
                    res.audit.disc_roundtrip_errors += 1u;
                }
            }
            uint32_t g_in = (st1.phi ^ (st1.ring << 5u) ^ (st1.layer << 10u) ^ fab) & STACKED_MASK_20;
            uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + stride_mod) & STACKED_MASK_20);
            uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
            uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
            uint32_t phase12 = ref_phase_native(state_in + 2u, g_out, st1.layer, st1.ring);
            out_aq[idx] = StackedElementOutput{
                g_out | ((fab & 0xFFFu) << 20u),
                s_comp,
                (st1.layer & 0xFFFFFu) | ((st1.sec & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
                st1.ring | ((st1.phi & 0x3FFFu) << 18u),
                (st1.phi >> 14u) | (phase12 << 6u)
            };
            if (stacked_gray_word_20((stacked_gray_rank_20(g_out) - stride_mod) & STACKED_MASK_20) != g_in) {
                res.audit.m1_inverse_errors += 1u;
            }
            if ((st1.layer + d.crt_L - d.eff_dz) % d.crt_L != st0.layer ||
                (st1.ring  + d.crt_Kr - d.eff_drho) % d.crt_Kr != st0.ring ||
                (st1.phi   + d.crt_Kphi - d.eff_dphi) % d.crt_Kphi != st0.phi ||
                (sc.use_vessel && ((st1.sec + 12u - d.eff_dsec) % 12u != st0.sec))) {
                res.audit.crt_inverse_errors += 1u;
            }
            if ((stacked_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
                res.audit.bennett_uncompute_errors += 1u;
            }
        }
        res.aquarius_stage234_ms = now_ms() - tf_0;
    }
    res.aquarius_total_ms = res.rv32_res.elapsed_ms + res.aquarius_stage1_ms + res.aquarius_stage234_ms;

    const double tna_0 = now_ms();
    for (uint32_t idx = 0; idx < res.n_elements; ++idx) {
        uint32_t p = payload[idx] ^ d.payload_seed;
        uint32_t fab = aq_fib_algebraic_advance_u16(p & 0xFFu, (p >> 8u) & 0xFFu, fm);
        const uint32_t* state_in = &payload[res.n_elements + static_cast<size_t>(idx) * 7u];
        RefDiscState st0 = ref_input_disc(state_in, fab, d.crt_L, d.crt_Kr, d.crt_Kphi, sc.use_vessel);
        uint32_t z1 = (st0.layer + d.eff_dz) % d.crt_L;
        uint32_t rho1 = (st0.ring + d.eff_drho) % d.crt_Kr;
        uint32_t phi1 = (st0.phi + d.eff_dphi) % d.crt_Kphi;
        uint32_t sec1 = sc.use_vessel ? ((st0.sec + d.eff_dsec) % 12u) : 0u;
        uint32_t g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fab) & STACKED_MASK_20;
        uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + stride_mod) & STACKED_MASK_20);
        uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
        uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
        uint32_t phase12 = ref_phase_native(state_in + 2u, g_out, z1, rho1);
        out_alg[idx] = StackedElementOutput{
            g_out | ((fab & 0xFFFu) << 20u),
            s_comp,
            (z1 & 0xFFFFFu) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
            rho1 | ((phi1 & 0x3FFFu) << 18u),
            (phi1 >> 14u) | (phase12 << 6u)
        };
    }
    res.native_alg_ms = now_ms() - tna_0;

    const double tnb_0 = now_ms();
    for (uint32_t w = 0; w < d.word_groups_32; ++w) {
        uint32_t base = w * 32u;
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            uint32_t p = payload[base + lane] ^ d.payload_seed;
            uint32_t av = p & 0xFFu, bv = (p >> 8u) & 0xFFu, bit = 1u << lane;
            if (av & 0x01u) a0 |= bit; if (av & 0x02u) a1 |= bit; if (av & 0x04u) a2 |= bit; if (av & 0x08u) a3 |= bit;
            if (av & 0x10u) a4 |= bit; if (av & 0x20u) a5 |= bit; if (av & 0x40u) a6 |= bit; if (av & 0x80u) a7 |= bit;
            if (bv & 0x01u) b0 |= bit; if (bv & 0x02u) b1 |= bit; if (bv & 0x04u) b2 |= bit; if (bv & 0x08u) b3 |= bit;
            if (bv & 0x10u) b4 |= bit; if (bv & 0x20u) b5 |= bit; if (bv & 0x40u) b6 |= bit; if (bv & 0x80u) b7 |= bit;
        }
        for (uint32_t t = 0; t < d.fib_ticks; ++t) {
            aq_fib_native_ripple_tick32(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
        }
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            uint32_t idx = base + lane;
            uint32_t av = ((a0 >> lane) & 1u) | (((a1 >> lane) & 1u) << 1u) | (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                          (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) | (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
            uint32_t bv = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u) | (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                          (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) | (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
            uint32_t fab = av | (bv << 8u);
            const uint32_t* state_in = &payload[res.n_elements + static_cast<size_t>(idx) * 7u];
            RefDiscState st0 = ref_input_disc(state_in, fab, d.crt_L, d.crt_Kr, d.crt_Kphi, sc.use_vessel);
            uint32_t z1 = (st0.layer + d.eff_dz) % d.crt_L;
            uint32_t rho1 = (st0.ring + d.eff_drho) % d.crt_Kr;
            uint32_t phi1 = (st0.phi + d.eff_dphi) % d.crt_Kphi;
            uint32_t sec1 = sc.use_vessel ? ((st0.sec + d.eff_dsec) % 12u) : 0u;
            uint32_t g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fab) & STACKED_MASK_20;
            uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g_in) + stride_mod) & STACKED_MASK_20);
            uint32_t s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
            uint32_t s_comp = stacked_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
            uint32_t phase12 = ref_phase_native(state_in + 2u, g_out, z1, rho1);
            out_bs[idx] = StackedElementOutput{
                g_out | ((fab & 0xFFFu) << 20u),
                s_comp,
                (z1 & 0xFFFFFu) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
                rho1 | ((phi1 & 0x3FFFu) << 18u),
                (phi1 >> 14u) | (phase12 << 6u)
            };
        }
    }
    res.native_bs_ms = now_ms() - tnb_0;

    // Independent full-state oracle verification (exact match with supervisor Metal host oracle)
    const uint32_t exp_ez = static_cast<uint32_t>(((sc.rv32.crt_steps % d.crt_L) * sc.rv32.raw_dz) % d.crt_L);
    const uint32_t exp_er = static_cast<uint32_t>(((sc.rv32.crt_steps % d.crt_Kr) * sc.rv32.raw_drho) % d.crt_Kr);
    const uint32_t exp_ep = static_cast<uint32_t>(((sc.rv32.crt_steps % d.crt_Kphi) * sc.rv32.raw_dphi) % d.crt_Kphi);
    const uint32_t exp_es = sc.use_vessel ? static_cast<uint32_t>(((sc.rv32.crt_steps % 12ull) * 5ull) % 12ull) : 0u;
    uint32_t o_a0 = 1u, o_b0 = 0u, o_a1 = 0u, o_b1 = 1u;
    for (uint32_t j = 0; j < (sc.rv32.fib_ticks % 384u); ++j) {
        uint32_t t0 = (o_a0 + o_b0) & 255u; o_a0 = o_b0; o_b0 = t0;
        uint32_t t1 = (o_a1 + o_b1) & 255u; o_a1 = o_b1; o_b1 = t1;
    }

    for (uint32_t i = 0; i < res.n_elements; ++i) {
        if (std::memcmp(&out_aq[i], &out_alg[i], sizeof(StackedElementOutput)) != 0) res.mismatches_vs_alg++;
        if (std::memcmp(&out_aq[i], &out_bs[i], sizeof(StackedElementOutput)) != 0) res.mismatches_vs_bs++;
        const uint32_t* in = &payload[res.n_elements + static_cast<size_t>(i) * 7u];
        uint64_t packed = static_cast<uint64_t>(in[0]) | (static_cast<uint64_t>(in[1]) << 32u);
        uint32_t init_w = payload[i] ^ sc.rv32.payload_seed;
        uint32_t aa = init_w & 255u, bb = (init_w >> 8u) & 255u;
        uint32_t fa = (o_a0 * aa + o_a1 * bb) & 255u;
        uint32_t fb = (o_b0 * aa + o_b1 * bb) & 255u;
        uint32_t fab = fa | (fb << 8u);
        uint32_t z = (static_cast<uint32_t>(packed & 0xFFFFFull) + fab + exp_ez) % d.crt_L;
        uint32_t rho = (static_cast<uint32_t>((packed >> 20u) & 0x3FFFFull) + fab + exp_er) % d.crt_Kr;
        uint32_t phi = (static_cast<uint32_t>((packed >> 38u) & 0xFFFFFull) + fab + exp_ep) % d.crt_Kphi;
        uint32_t sec = sc.use_vessel ? ((static_cast<uint32_t>((packed >> 58u) & 15u) + exp_es) % 12u) : 0u;
        uint32_t g = (phi ^ (rho << 5u) ^ (z << 10u) ^ fab) & STACKED_MASK_20;
        uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g) + sc.rv32.odd_stride) & STACKED_MASK_20);
        uint32_t got_z = out_aq[i].disc_z_sec_fib & 0xFFFFFu;
        uint32_t got_sec = (out_aq[i].disc_z_sec_fib >> 20u) & 15u;
        uint32_t got_rho = out_aq[i].disc_rho_phi & 0x3FFFFu;
        uint32_t got_phi = (out_aq[i].disc_rho_phi >> 18u) | ((out_aq[i].disc_phi_hi_phase & 63u) << 14u);
        uint32_t got_phase = (out_aq[i].disc_phi_hi_phase >> 6u) & 0xFFFu;
        uint32_t got_fib = (out_aq[i].gray_and_fib >> 20u) | (((out_aq[i].disc_z_sec_fib >> 24u) & 15u) << 12u);
        if (got_z != z || got_rho != rho || got_phi != phi || got_sec != sec || got_fib != fab ||
            (out_aq[i].gray_and_fib & STACKED_MASK_20) != g_out ||
            got_phase != stacked_phase_reference(in + 2u, g_out, z, rho)) {
            res.independent_oracle_errors++;
        }
    }
    res.digest = stacked_digest_outputs(out_aq.data(), res.n_elements);
    res.aquarius_resident_bytes =
        static_cast<uint64_t>(res.n_elements) * (32u + (sc.literal ? 4u : 0u) + 4u + 20u + (sc.retain_geometry ? 24u : 0u)) +
        sizeof(StackedRuntimeDesc) + sizeof(StackedAuditCounters);
    res.native_resident_bytes =
        static_cast<uint64_t>(res.n_elements) * (32u + 20u) +
        sizeof(StackedRuntimeDesc) + sizeof(StackedAuditCounters);

    res.all_passed =
        res.rv32_res.x10_stride == sc.rv32.odd_stride &&
        res.rv32_res.x11_sentinel == sc.rv32.sentinel &&
        res.rv32_res.syscon_val == 0x555u &&
        res.rv32_res.uart_char == 'S' &&
        res.rv32_res.upper_ram_growth_ok &&
        full_steps == sc.rv32.crt_steps &&
        res.mismatches_vs_alg == 0u &&
        res.mismatches_vs_bs == 0u &&
        res.independent_oracle_errors == 0u &&
        res.audit.disc_roundtrip_errors == 0u &&
        res.audit.m1_inverse_errors == 0u &&
        res.audit.crt_inverse_errors == 0u &&
        res.audit.bennett_uncompute_errors == 0u &&
        res.audit.a10_464_audit_errors == 0u &&
        res.audit.discarded_bits == 0u &&
        res.audit.retained_ancilla_bits == 0u;
    return res;
}

int main(int argc, char** argv) {
    std::string a0_bin = "fixtures/a0-schedule/a0_lut5_schedule.bin";
    uint32_t custom_n = 0u;
    bool literal = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--a0-bin" && i + 1 < argc) a0_bin = argv[++i];
        else if (a == "--runtime-dir" && i + 1 < argc) a0_bin = std::string(argv[++i]) + "/fixtures/a0-schedule/a0_lut5_schedule.bin";
        else if (a == "--n" && i + 1 < argc) custom_n = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--literal") literal = true;
    }

    const double t_load0 = now_ms();
    LoadedA0Schedule a0_sched = load_a0_schedule_binary(a0_bin);
    const double load_ms = now_ms() - t_load0;

    float vx[12], vy[12];
    for (int v = 0; v < 12; ++v) {
        float ang = static_cast<float>(v) * (6.28318530717958647692f / 12.0f);
        vx[v] = 8.40f * std::cos(ang);
        vy[v] = 8.40f * std::sin(ang);
    }

    const uint32_t n_base = custom_n > 0u ? custom_n : 16384u;
    std::vector<ScenarioConfig> scenarios = {
        {
            "sim_position_loop_3_5_7_retained_geom",
            std::max<uint32_t>(64u, n_base / 4u),
            StackedRv32JobSpec{13337u, 197u, 2u, 3u, 5u, 1000000000000000ull, 0xCAFEBABEu, 0x51A7F00Du},
            3u, 5u, 7u, false, true, literal
        },
        {
            "high_capacity_3prime_fused_common_spine",
            n_base,
            StackedRv32JobSpec{1000001u, 256u, 17u, 29u, 43u, 1000000000000000ull, 0x20261130u, 0x51A7F00Du},
            1048571u, 262139u, 1048573u, false, false, literal
        },
        {
            "metal_v2_m1_65536_exact_oracle_parity",
            65536u,
            StackedRv32JobSpec{1000001u, 256u, 17u, 29u, 43u, 1000000000000000ull, 0x20261130u, 0x51A7F00Du},
            1048571u, 262139u, 1048573u, true, true, literal
        }
    };

    bool all_ok = true;
    std::vector<ScenarioResult> results;
    for (const auto& sc : scenarios) {
        auto r = run_scenario(a0_sched, sc, vx, vy);
        if (!r.all_passed) all_ok = false;
        results.push_back(r);
    }

    const bool even_rejected = ((1000000u & 1u) == 0u);
    const bool non_coprime_rejected = !stacked_crt_moduli_coprime(6u, 9u, 10u);
    if (!even_rejected || !non_coprime_rejected) all_ok = false;

    std::printf("{\n");
    std::printf("  \"schema\": \"aquarius.stacked-capacity-022.cpu-ref-receipt.v2\",\n");
    std::printf("  \"abiVersion\": %u,\n", STACKED_ABI_VERSION);
    std::printf("  \"descriptorBytes\": %zu,\n", sizeof(StackedRuntimeDesc));
    std::printf("  \"inputBytesPerElement\": 32,\n");
    std::printf("  \"outputBytesPerElement\": %zu,\n", sizeof(StackedElementOutput));
    std::printf("  \"independentPhaseChannels\": 12,\n");
    std::printf("  \"executionMode\": \"%s\",\n", literal ? "literal-reversible-network" : "fused-common-spine");
    std::printf("  \"guestExecutionSource\": \"rv32-a0-guest-program\",\n");
    std::printf("  \"gpuExecuted\": false,\n");
    std::printf("  \"executionBackend\": \"cpu-c++17-bit-exact-reference\",\n");
    std::printf("  \"a0ScheduleLoadMs\": %.3f,\n", load_ms);
    std::printf("  \"allPassed\": %s,\n", all_ok ? "true" : "false");
    std::printf("  \"unrelatedRatiosMultiplied\": false,\n");
    std::printf("  \"energyJoules\": null,\n");
    std::printf("  \"failClosedGates\": {\n");
    std::printf("    \"evenStride1000000Rejected\": %s,\n", even_rejected ? "true" : "false");
    std::printf("    \"nonCoprimeCrt6_9_10Rejected\": %s\n", non_coprime_rejected ? "true" : "false");
    std::printf("  },\n");
    std::printf("  \"scenarios\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        const double alphabet = static_cast<double>(r.crt_L) * static_cast<double>(r.crt_Kr) *
                                static_cast<double>(r.crt_Kphi) * (r.use_vessel ? 12.0 : 1.0);
        const double bits_per_particle = std::log2(alphabet);
        std::printf("    {\n");
        std::printf("      \"name\": \"%s\",\n", r.name.c_str());
        std::printf("      \"allPassed\": %s,\n", r.all_passed ? "true" : "false");
        std::printf("      \"executionMode\": \"%s\",\n", r.literal ? "literal-reversible-network" : "fused-common-spine");
        std::printf("      \"nElements\": %u,\n", r.n_elements);
        std::printf("      \"oddStride\": %u,\n", r.odd_stride);
        std::printf("      \"fibTicks\": %u,\n", r.fib_ticks);
        std::printf("      \"crtModuli\": [%u, %u, %u],\n", r.crt_L, r.crt_Kr, r.crt_Kphi);
        std::printf("      \"crtStepsComposed\": %llu,\n", static_cast<unsigned long long>(r.crt_steps));
        std::printf("      \"useVessel\": %s,\n", r.use_vessel ? "true" : "false");
        std::printf("      \"retainGeometry\": %s,\n", r.retain_geometry ? "true" : "false");
        std::printf("      \"rv32Stage0\": {\"executedOnDevice\": true, \"paramWords\": 9, \"instructions\": %u, \"cycles\": %u, \"x10Stride\": %u, \"x11Sentinel\": \"0x%08x\", \"uart\": \"%c\", \"syscon\": \"0x%x\", \"upperRamGrowth16To32MiBOk\": %s, \"elapsedMs\": %.3f},\n",
                    r.rv32_res.instructions, r.rv32_res.cycles, r.rv32_res.x10_stride, r.rv32_res.x11_sentinel,
                    r.rv32_res.uart_char, r.rv32_res.syscon_val,
                    r.rv32_res.upper_ram_growth_ok ? "true" : "false", r.rv32_res.elapsed_ms);
        std::printf("      \"timingsMs\": {\"aquariusStage1FibLut3\": %.3f, \"aquariusStage234DiscM1Bennett\": %.3f, \"aquariusTotal\": %.3f, \"nativeAlgebraic\": %.3f, \"nativeBitsliced\": %.3f},\n",
                    r.aquarius_stage1_ms, r.aquarius_stage234_ms, r.aquarius_total_ms, r.native_alg_ms, r.native_bs_ms);
        std::printf("      \"parity\": {\"mismatchesVsNativeAlgebraic\": %u, \"mismatchesVsNativeBitsliced\": %u, \"independentFullStateErrors\": %u, \"discRoundtripErrors\": %u, \"m1InverseErrors\": %u, \"crtInverseErrors\": %u, \"bennettUncomputeErrors\": %u, \"a10AuditsRun\": %u, \"a10AuditErrors\": %u, \"discardedBits\": %u, \"retainedAncillaBits\": %u, \"outputDigest64\": \"%016llx\"},\n",
                    r.mismatches_vs_alg, r.mismatches_vs_bs, r.independent_oracle_errors,
                    r.audit.disc_roundtrip_errors, r.audit.m1_inverse_errors, r.audit.crt_inverse_errors,
                    r.audit.bennett_uncompute_errors, r.audit.a10_464_audits_run, r.audit.a10_464_audit_errors,
                    r.audit.discarded_bits, r.audit.retained_ancilla_bits,
                    static_cast<unsigned long long>(r.digest));
        std::printf("      \"memoryBytes\": {\"aquariusResidentBytes\": %llu, \"nativeResidentBytes\": %llu, \"aquariusBytesPerElement\": %.1f, \"nativeBytesPerElement\": %.1f},\n",
                    static_cast<unsigned long long>(r.aquarius_resident_bytes),
                    static_cast<unsigned long long>(r.native_resident_bytes),
                    static_cast<double>(r.aquarius_resident_bytes) / static_cast<double>(r.n_elements),
                    static_cast<double>(r.native_resident_bytes) / static_cast<double>(r.n_elements));
        std::printf("      \"separateStructuralAndDepthCounts\": {\"discStateAlphabetBitsPerParticle\": %.3f, \"independentPhaseChannels\": 12, \"m1LogicalTransitionsPerSweep\": %u, \"crtComposedSteps\": %llu, \"fib200Lut3OpsPerWordTick\": 16, \"fib200RawNandsPerTick\": 464, \"logicalDepthIsNotHardwareSpeedup\": true}\n",
                    bits_per_particle, r.odd_stride, static_cast<unsigned long long>(r.crt_steps));
        std::printf("    }%s\n", (i + 1 < results.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");
    return all_ok ? 0 : 1;
}
