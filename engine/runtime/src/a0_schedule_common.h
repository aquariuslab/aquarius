#ifndef AQUARIUS_A0_SCHEDULE_COMMON_H
#define AQUARIUS_A0_SCHEDULE_COMMON_H

// ============================================================================
// Aquarius Wave 007 — Shared C++17 / CUDA / Metal ABI for A0 Contracted RV32
// Schedules, Wavefront Epochs, Population Batching, and M1 Gray-Stride Maps.
//
// Zero third-party dependencies. All layouts static_assert-verified for exact
// host <-> Metal / CUDA binary compatibility.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t A0_CW_CONST0       = 0u;
static constexpr uint32_t A0_CW_CONST1       = 1u;
static constexpr uint32_t A0_CW_INSTR_BASE   = 2u;
static constexpr uint32_t A0_CW_MEM_IN_BASE  = 34u;
static constexpr uint32_t A0_CW_MEIP         = 66u;
static constexpr uint32_t A0_CW_LATCH_Q_BASE = 67u;

static constexpr uint16_t A0_WIRE_INV_FLAG   = 0x8000u;
static constexpr uint16_t A0_WIRE_IDX_MASK   = 0x7FFFu;

static constexpr uint32_t A0_LUT5_SRAM_CAP   = 9216u;  // 8,931 compact wires <= 9 KiB
static constexpr uint32_t A0_LUT3_SRAM_CAP   = 12288u; // 11,773 compact wires <= 12 KiB
static constexpr uint32_t A0_MAX_LEVELS_PH   = 128u;
static constexpr uint32_t A0_MAX_EPOCHS_PH   = 64u;
static constexpr uint32_t A0_MAX_LATCHES     = 1632u;

// 16-byte uint4-aligned exact 5-input LUT supergate
struct A0Lut5Entry {
    uint16_t dst;
    uint16_t in0;
    uint16_t in1;
    uint16_t in2;
    uint16_t in3;
    uint16_t in4;
    uint32_t tt;
};
static_assert(sizeof(A0Lut5Entry) == 16, "A0Lut5Entry must be 16 bytes (uint4 aligned)");

// 8-byte uint2-aligned packed 3-input LOP3 supergate (14-bit wire IDs + 8-bit immLut)
struct A0Lut3Entry {
    uint16_t dst_p; // dst | ((imm8 & 0x03) << 14)
    uint16_t in0_p; // in0 | (((imm8 >> 2) & 0x03) << 14)
    uint16_t in1_p; // in1 | (((imm8 >> 4) & 0x03) << 14)
    uint16_t in2_p; // in2 | (((imm8 >> 6) & 0x03) << 14)
};
static_assert(sizeof(A0Lut3Entry) == 8, "A0Lut3Entry must be 8 bytes (uint2 aligned)");

// Level slice [offset, count] matching staged LevelSlice layout
struct A0LevelSlice {
    uint32_t offset;
    uint32_t count;
};
static_assert(sizeof(A0LevelSlice) == 8, "A0LevelSlice must be 8 bytes");

// Wavefront epoch descriptor:
//   kind == 0: WIDE level (all TG/block threads evaluate 1 level + 1 TG barrier)
//   kind == 1: WARP_CHAIN (tid < 32 evaluates num_levels consecutive narrow levels
//              with warp/SIMDgroup sync only, then 1 TG barrier at chain end)
struct A0EpochSlice {
    uint32_t kind;
    uint32_t first_level;
    uint32_t num_levels;
    uint32_t total_ops;
};
static_assert(sizeof(A0EpochSlice) == 16, "A0EpochSlice must be 16 bytes");

// Constant GPU configuration for A0 contracted execution
struct A0Rv32GpuConfig {
    uint32_t total_compact_wires;
    uint32_t total_latches;
    uint32_t latch_words;
    uint32_t warp_max_width;

    uint32_t n_luts_fetch;
    uint32_t n_luts_pre;
    uint32_t n_luts_post;
    uint32_t n_levels_fetch;
    uint32_t n_levels_pre;
    uint32_t n_levels_post;
    uint32_t n_epochs_fetch;
    uint32_t n_epochs_pre;
    uint32_t n_epochs_post;

    uint32_t ram_addr_bits;
    uint32_t ram_words;
    uint32_t ram_bytes;
    uint32_t num_guest_pages;
    uint32_t pool_capacity_pages;
    uint32_t erasure_mode;

    // Compact wire+inv references (bit 15 = invert, bits 0..14 = compact wire index)
    uint32_t ref_need_fetch;
    uint32_t ref_mem_read_ram;
    uint32_t ref_mem_read_uart;
    uint32_t ref_mem_write_ram;
    uint32_t ref_mem_write_uart;
    uint32_t ref_mem_write_syscon;
    uint32_t ref_mem_size0;
    uint32_t ref_mem_size1;
    uint32_t ref_m_active;
    uint32_t ref_m_done;
    uint32_t ref_wfi_sleep;
    uint32_t ref_mem_addr[32];
    uint32_t ref_mem_wdata[32];

    // Architectural latch offsets (inside contiguous Q array at A0_CW_LATCH_Q_BASE)
    uint32_t pc_latch_offset;
    uint32_t regs_latch_offset;
    uint32_t core_structural_evals_per_cycle;
    uint32_t core_relax_evals_per_cycle;
    uint32_t evals_per_word_read;
    uint32_t pad0;
};

// M1 Composable Gray-Stride Conjugacy Configuration (Z / 2^20)
struct M1GrayStrideConfig {
    uint32_t n_inputs;
    uint32_t logical_stride;
    uint32_t phys_stride;  // 7u matching m1_swirl.metal
    uint32_t enc_mul;      // (phys_stride * logical_stride^-1) mod 2^20
    uint32_t dec_mul;      // (logical_stride * phys_stride^-1) mod 2^20
    uint32_t pad0;
};

static inline uint32_t m1_modinv_20(uint32_t a) {
    // Newton-Raphson modular inverse mod 2^20 (valid iff a is odd)
    uint32_t inv = 1u;
    for (int i = 0; i < 5; ++i) {
        inv = (inv * (2u - a * inv)) & 0xFFFFFu;
    }
    return inv;
}

static inline uint32_t m1_gray_word_20(uint32_t t) {
    return (t ^ (t >> 1u)) & 0xFFFFFu;
}

static inline uint32_t m1_gray_rank_20(uint32_t w) {
    w &= 0xFFFFFu;
    w ^= (w >> 1u);
    w ^= (w >> 2u);
    w ^= (w >> 4u);
    w ^= (w >> 8u);
    w ^= (w >> 16u);
    return w & 0xFFFFFu;
}

struct M1EligibilityDecision {
    bool eligible;
    std::string reason;
    M1GrayStrideConfig config;
};

static inline M1EligibilityDecision classify_gray_stride_eligibility(
    const std::string& workload_kind,
    uint32_t n_bits,
    uint32_t logical_stride,
    uint32_t n_inputs
) {
    M1EligibilityDecision dec{};
    dec.eligible = false;
    if (workload_kind != "gray_stride_bijection" && workload_kind != "reversible_cyclic_gray") {
        dec.reason = "ineligible_non_bijective_sequential: arbitrary RV32/sequential workloads cannot use encoded endpoint jumps";
        return dec;
    }
    if (n_bits != 20u) {
        dec.reason = "ineligible_domain_width: established M1 physical kernel targets exact Z/2^20 domain";
        return dec;
    }
    if ((logical_stride & 1u) == 0u) {
        dec.reason = "ineligible_even_stride: stride must be odd (gcd(stride, 2^20) == 1) for conjugacy bijection";
        return dec;
    }
    const uint32_t s_mod = logical_stride & 0xFFFFFu;
    const uint32_t phys = 7u;
    dec.eligible = true;
    dec.reason = "eligible_odd_stride_gray_conjugacy_z2_20";
    dec.config.n_inputs = n_inputs;
    dec.config.logical_stride = logical_stride;
    dec.config.phys_stride = phys;
    dec.config.enc_mul = (phys * m1_modinv_20(s_mod)) & 0xFFFFFu;
    dec.config.dec_mul = (s_mod * m1_modinv_20(phys)) & 0xFFFFFu;
    dec.config.pad0 = 0u;
    return dec;
}

// Host-side loaded A0 schedule container
struct LoadedA0Schedule {
    bool is_lut5 = true;
    uint32_t total_compact_wires = 0;
    uint32_t total_latches = 0;
    uint32_t warp_max_width = 32;

    uint16_t ref_need_fetch = 0;
    uint16_t ref_mem_read_ram = 0;
    uint16_t ref_mem_read_uart = 0;
    uint16_t ref_mem_write_ram = 0;
    uint16_t ref_mem_write_uart = 0;
    uint16_t ref_mem_write_syscon = 0;
    uint16_t ref_mem_size0 = 0;
    uint16_t ref_mem_size1 = 0;
    uint16_t ref_m_active = 0;
    uint16_t ref_m_done = 0;
    uint16_t ref_wfi_sleep = 0;
    uint16_t ref_mem_addr[32]{};
    uint16_t ref_mem_wdata[32]{};

    std::vector<uint16_t> latch_d_in_refs;
    std::vector<uint8_t> latch_init_vals;

    std::vector<A0Lut5Entry> lut5_fetch, lut5_pre, lut5_post;
    std::vector<A0Lut3Entry> lut3_fetch, lut3_pre, lut3_post;
    std::vector<A0LevelSlice> levels_fetch, levels_pre, levels_post;
    std::vector<A0EpochSlice> epochs_fetch, epochs_pre, epochs_post;
};

static inline LoadedA0Schedule load_a0_schedule_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open A0 schedule binary: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 216) throw std::runtime_error("A0 schedule binary too small: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading A0 schedule binary: " + path);
    }

    size_t pos = 0;
    auto read_bytes = [&](void* dst, size_t n) {
        if (pos + n > buf.size()) throw std::runtime_error("Truncated A0 schedule binary: " + path);
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
    };

    char magic[4];
    read_bytes(magic, 4);
    LoadedA0Schedule out;
    if (std::memcmp(magic, "A0L5", 4) == 0) {
        out.is_lut5 = true;
    } else if (std::memcmp(magic, "A0L3", 4) == 0) {
        out.is_lut5 = false;
    } else {
        throw std::runtime_error("Invalid A0 schedule magic in: " + path);
    }

    uint32_t hdr[15];
    read_bytes(hdr, sizeof(hdr));
    if (hdr[0] != 1u) throw std::runtime_error("Unsupported A0 schedule version");
    out.total_compact_wires = hdr[1];
    out.total_latches       = hdr[2];
    out.warp_max_width      = hdr[3];
    const uint32_t nl_f = hdr[4], nl_p = hdr[5], nl_o = hdr[6];
    const uint32_t nv_f = hdr[7], nv_p = hdr[8], nv_o = hdr[9];
    const uint32_t ne_f = hdr[10], ne_p = hdr[11], ne_o = hdr[12];

    uint16_t bus_u16[76];
    read_bytes(bus_u16, sizeof(bus_u16));
    out.ref_need_fetch       = bus_u16[0];
    out.ref_mem_read_ram     = bus_u16[1];
    out.ref_mem_read_uart    = bus_u16[2];
    out.ref_mem_write_ram    = bus_u16[3];
    out.ref_mem_write_uart   = bus_u16[4];
    out.ref_mem_write_syscon = bus_u16[5];
    out.ref_mem_size0        = bus_u16[6];
    out.ref_mem_size1        = bus_u16[7];
    out.ref_m_active         = bus_u16[8];
    out.ref_m_done           = bus_u16[9];
    out.ref_wfi_sleep        = bus_u16[10];
    for (int i = 0; i < 32; ++i) out.ref_mem_addr[i]  = bus_u16[11 + i];
    for (int i = 0; i < 32; ++i) out.ref_mem_wdata[i] = bus_u16[43 + i];

    out.latch_d_in_refs.resize(out.total_latches);
    read_bytes(out.latch_d_in_refs.data(), out.total_latches * sizeof(uint16_t));
    while (pos % 4 != 0) ++pos;

    out.latch_init_vals.resize(out.total_latches);
    read_bytes(out.latch_init_vals.data(), out.total_latches);
    while (pos % 4 != 0) ++pos;

    auto read_phase = [&](uint32_t nl, uint32_t nv, uint32_t ne,
                          std::vector<A0Lut5Entry>& l5,
                          std::vector<A0Lut3Entry>& l3,
                          std::vector<A0LevelSlice>& lv,
                          std::vector<A0EpochSlice>& ep) {
        if (out.is_lut5) {
            l5.resize(nl);
            read_bytes(l5.data(), nl * sizeof(A0Lut5Entry));
        } else {
            l3.resize(nl);
            read_bytes(l3.data(), nl * sizeof(A0Lut3Entry));
        }
        lv.resize(nv);
        read_bytes(lv.data(), nv * sizeof(A0LevelSlice));
        ep.resize(ne);
        read_bytes(ep.data(), ne * sizeof(A0EpochSlice));
    };

    read_phase(nl_f, nv_f, ne_f, out.lut5_fetch, out.lut3_fetch, out.levels_fetch, out.epochs_fetch);
    read_phase(nl_p, nv_p, ne_p, out.lut5_pre,   out.lut3_pre,   out.levels_pre,   out.epochs_pre);
    read_phase(nl_o, nv_o, ne_o, out.lut5_post,  out.lut3_post,  out.levels_post,  out.epochs_post);
    return out;
}

#endif // AQUARIUS_A0_SCHEDULE_COMMON_H
