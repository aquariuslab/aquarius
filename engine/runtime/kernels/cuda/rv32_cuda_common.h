// ============================================================================
// Aquarius R04/R05 CUDA Backend — Shared ABI, IR/Geometry Loader, SHA-256 & JSON
//
// Zero external library dependencies (pure C++17 + CUDA runtime).
// Struct layouts match lanes/gpu/kernels/rv32_particle_metal.metal and
// lanes/gpu/src/rv32_metal_host.mm byte-for-byte.
// ============================================================================
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace aquarius_cuda {

static constexpr uint32_t RV32_RAM_BASE_U     = 0x80000000u;
static constexpr uint32_t RV32_UART_BASE_U    = 0x10000000u;
static constexpr uint32_t RV32_PAGE_WORDS_U   = 1024u;
static constexpr uint32_t RV32_PAGE_SHIFT_U   = 10u;
static constexpr uint32_t RV32_PAGE_MASK_U    = 1023u;
static constexpr uint32_t RV32_UNALLOC_PAGE_U = 0xFFFFFFFFu;
static constexpr uint32_t RV32_CORE_SLOT_BASE = 0x70000000u;
static constexpr uint32_t RV32_UART_BUF_CAP   = 4096u;
static constexpr uint32_t RV32_LATCH_WORDS_U  = 51u;
static constexpr uint32_t RV32_TG_SIG_CAP     = 32016u; // 32,010 active compact wires

// Max level counts for constant-memory broadcast arrays
static constexpr uint32_t RV32_MAX_LEVELS_FETCH = 256u;
static constexpr uint32_t RV32_MAX_LEVELS_PRE   = 384u;
static constexpr uint32_t RV32_MAX_LEVELS_POST  = 160u;

// Status codes returned by fused GPU step kernels
static constexpr uint32_t RV32_STATUS_OK             = 0u;
static constexpr uint32_t RV32_STATUS_POOL_EXHAUSTED = 1u;
static constexpr uint32_t RV32_STATUS_RAM_OOB        = 2u;
static constexpr uint32_t RV32_STATUS_UART_TX_FULL   = 3u;
static constexpr uint32_t RV32_STATUS_SYSCON_STOP    = 4u;
static constexpr uint32_t RV32_STATUS_PROMPT_REACHED = 5u;

// Frozen Linux 6.5.12 image/DTB canonical hashes
static constexpr const char* EXPECTED_IMAGE_SHA256 =
    "fde1da0e0853490161a01b1cda0aa15901d36678ec4779f5295b4d617562ec56";
static constexpr const char* EXPECTED_DTB_SHA256 =
    "281f31c17a144cc5968b4e5f4ce3348fafb8a6c0586d3b6c5d261a545e2dc1d6";

static constexpr const char* EXPECTED_INSN0_SHA256 =
    "af8982f5042a851c4cb35eba281ce82e3efaad6c6819e4555926c058d05f5ad4";
static constexpr const char* EXPECTED_INSN200_SHA256 =
    "03bdf588f8e810b4ce4208f12dff71be49756e196ba12189b75bbe93c3324602";
static constexpr const char* EXPECTED_INSN2000_SHA256 =
    "71c4324b8abc426beacb302c4ef419f3aa4a17241b7d5af83c93779f9b55047e";

struct BootCheckpointSpec {
    uint32_t index;
    const char* event;
    uint64_t instructions;
    uint64_t cycles;
    const char* full_state_sha256;
};

// Exact 7 checkpoints from aquarius-rv32/boot/receipt.json (commit 5d5d6ec)
static constexpr BootCheckpointSpec CANONICAL_BOOT_CHECKPOINTS[7] = {
    { 1u, "checkpoint", 10000000ull, 11024485ull, "988ee507975a9e5b0a9cc37a8e567ad7beef80a3c2490e26aae09e570fe42190" },
    { 2u, "checkpoint", 20000000ull, 21857768ull, "9b1bf5e3f4a67fd142e357e86a9f21118af0289f2b0d311497d35a05731394d9" },
    { 3u, "checkpoint", 30000000ull, 35035008ull, "0b44867e1b1c9dd26fba795db81066fb06c42cf3bc0059a60ce7cceb465cd9f7" },
    { 4u, "checkpoint", 40000000ull, 46473709ull, "c97948fd46686dd92fe006b64aaf7fdfd00abf4d14d0e0231818061beb4408f5" },
    { 5u, "prompt",     47804055ull, 55392603ull, "5e72d2ef980b428f522c50cac0e81e7a28bb83efbd554f562ecee8ec8c5458d1" },
    { 6u, "checkpoint", 50000000ull, 57833078ull, "6978f1fc7b0af218b2bfac62e8db89f7443e7bbfb0f493b509b07d2f2ad37b73" },
    { 7u, "complete",   51304055ull, 59329721ull, "a3a78a6adaa54f128c4a08d63264d73cb4c392e17109247f860cd7c4e68c5620" },
};

// ============================================================================
// GPU-Shared Structs (exact layout parity with Metal & staged R02 CUDA)
// ============================================================================
struct alignas(16) ChebEntryH {
    float b0;       // pre-scaled by 2^32
    float b1;       // pre-scaled by 2^32
    int16_t q2;
    int16_t q3;
#if defined(__CUDACC__)
    __half h4;
#else
    uint16_t h4_bits; // IEEE-754 binary16 raw bits for host/static validation
#endif
    int8_t aux0;    // even: b5, odd: d2_b0
    int8_t aux1;    // even: b6, odd: unused
};
static_assert(sizeof(ChebEntryH) == 16, "ChebEntryH must be 16 bytes");

struct PassDConstants {
    float shell_a[5];
    float shell_inv_a[5];
    float shell_om_tdt[5];
    float vessel_cos[12];
    float vessel_sin[12];
    uint32_t n_machines;
    uint32_t n_steps;
    uint32_t step_offset;
    uint32_t mode_flags;
};

struct PassHParams {
    float poly_om[5];
    float r_params[2];
    float scales[10];
    float v_xring[12];
    float v_yring[12];
    uint32_t N;
    uint32_t n_cycles;
    uint32_t Bp;
    uint32_t Bl;
    uint32_t Ks;
    uint32_t use_vessel;
};

struct GateEntry {
    uint16_t dst;
    uint16_t a;
    uint16_t b;
    uint16_t pad;
};
static_assert(sizeof(GateEntry) == 8, "GateEntry layout");

struct LevelSlice {
    uint32_t offset;
    uint32_t count;
};
static_assert(sizeof(LevelSlice) == 8, "LevelSlice layout");

struct LatchEntry {
    uint16_t sm, rm, qm, qmb;
    uint16_t ss, rs, q, qb;
    uint16_t d_in, init_val, pad0, pad1;
};
static_assert(sizeof(LatchEntry) == 24, "LatchEntry layout");

// Pass H authoritative particle coordinate for one 32-bit word (1 particle = 24 bytes)
struct ParticleWordH {
    float xv, yv, zv, xr, yr;
    uint32_t step;
};
static_assert(sizeof(ParticleWordH) == 24, "ParticleWordH layout");

// Pass D authoritative particle coordinates for one 32-bit word (2 particles = 28 bytes)
struct ParticleWordD {
    float x0, y0, z0, x1, y1, z1;
    uint32_t step;
};
static_assert(sizeof(ParticleWordD) == 28, "ParticleWordD layout");

struct Rv32GpuConfig {
    uint32_t total_signals;
    uint32_t total_latches;
    uint32_t latch_words;
    uint32_t num_levels_fetch;
    uint32_t num_levels_pre;
    uint32_t num_levels_post;
    uint32_t ram_addr_bits;
    uint32_t ram_words;
    uint32_t ram_bytes;
    uint32_t num_guest_pages;
    uint32_t pool_capacity_pages;
    uint32_t erasure_mode; // 0 = discard-labeled, 1 = reversible-log

    uint32_t ext_const0;
    uint32_t ext_const1;
    uint32_t ext_phi1;
    uint32_t ext_phi2;
    uint32_t ext_instr_base;
    uint32_t ext_mem_in_base;
    uint32_t ext_meip;

    uint32_t bus_need_fetch;
    uint32_t bus_mem_read_ram;
    uint32_t bus_mem_read_uart;
    uint32_t bus_mem_write_ram;
    uint32_t bus_mem_write_uart;
    uint32_t bus_mem_write_syscon;
    uint32_t bus_mem_size0;
    uint32_t bus_mem_size1;
    uint32_t bus_m_active;
    uint32_t bus_mem_addr[32];
    uint32_t bus_mem_wdata[32];

    uint32_t pc_latch_offset;
    uint32_t regs_latch_offset;
    uint32_t priv_latch_offset;
    uint32_t wfi_latch_offset;
    uint32_t mstatus_mie_off;
    uint32_t mstatus_mpie_off;
    uint32_t mstatus_mpp_off;
    uint32_t mie_msie_off;
    uint32_t mie_mtie_off;
    uint32_t mie_meie_off;
    uint32_t mtvec_base_off;
    uint32_t mtvec_base_width;
    uint32_t mtvec_mode_off;
    uint32_t mcounteren_off;
    uint32_t mcounteren_width;
    uint32_t mcountinhibit_cy_off;
    uint32_t mcountinhibit_ir_off;
    uint32_t mscratch_off;
    uint32_t mepc_off;
    uint32_t mepc_width;
    uint32_t mcause_off;
    uint32_t mtval_off;
    uint32_t mcycle_off;
    uint32_t minstret_off;
    uint32_t mtime_off;
    uint32_t mtimecmp_off;
    uint32_t msip_off;
    uint32_t lr_valid_off;
    uint32_t lr_addr_off;
    uint32_t lr_addr_width;
    uint32_t m_active_latch_offset;

    uint32_t core_structural_evals_per_cycle;
    uint32_t core_relax_evals_per_cycle;
    uint32_t evals_per_word_read;
};

struct Rv32GpuState {
    uint32_t max_instructions;
    uint32_t max_cycles;
    uint32_t stop_on_syscon;
    uint32_t reset_entry_pc;
    uint32_t reset_dtb_pa;
    uint32_t has_linux_dtb;

    uint32_t batch_instructions;
    uint32_t batch_cycles;
    uint32_t status_code;
    uint32_t fault_addr;

    uint32_t step_counter;
    uint32_t allocated_pages;
    uint32_t dirty_pages;
    uint32_t ext_meip;
    uint32_t uart_rx_valid;
    uint32_t uart_rx_byte;
    uint32_t uart_rx_head;
    uint32_t uart_rx_tail;
    uint32_t uart_tx_valid;
    uint32_t uart_tx_byte;
    uint32_t uart_tx_count;
    uint32_t syscon_written;
    uint32_t syscon_val;
    uint32_t insn_cyc_carry;

    uint64_t total_cycles;
    uint64_t total_instructions;
    uint64_t total_core_structural_evals;
    uint64_t total_core_relax_evals;
    uint64_t core_particle_encode_ops;
    uint64_t core_particle_decode_ops;
    uint64_t core_discarded_bits;
    uint64_t mem_total_word_reads;
    uint64_t mem_total_word_writes;
    uint64_t mem_total_junction_evals;
    uint64_t mem_particle_encode_ops;
    uint64_t mem_particle_decode_ops;
    uint64_t mem_particle_roundtrip_ops;
    uint64_t mem_discarded_bits;
    uint64_t mem_retained_ancilla_bits;

    float last_core_coords[6];
    uint32_t last_core_coord_len;
    // Prompt detection control & sliding 4-byte UART TX window ("~ # " / "/ # ")
    uint32_t stop_on_prompt;
    uint32_t uart_tail4;
    uint32_t prompt_detected;
    // Persisted fetched IR word across multi-cycle M-extension batch splits
    uint32_t latched_ir_word;
    uint32_t pad_tail[3];
};
static_assert(offsetof(Rv32GpuState, total_cycles) == 96, "Rv32GpuState uint64 alignment");
static_assert(sizeof(Rv32GpuState) == 272, "Rv32GpuState size");

struct Rv32ArchSnapshotGpu {
    uint32_t x[32];
    uint32_t pc;
    uint32_t priv;
    uint32_t wfi;
    uint32_t mstatus;
    uint32_t mie;
    uint32_t mtvec;
    uint32_t mcounteren;
    uint32_t mcountinhibit;
    uint32_t mscratch;
    uint32_t mepc;
    uint32_t mcause;
    uint32_t mtval;
    uint32_t pad_align0;
    uint64_t mcycle;
    uint64_t minstret;
    uint64_t mtime;
    uint64_t mtimecmp;
    uint32_t msip;
    uint32_t lr_valid;
    uint32_t lr_addr;
    uint32_t ext_meip;
    uint32_t uart_rx_valid;
    uint32_t uart_rx_byte;
    uint32_t uart_tx_valid;
    uint32_t uart_tx_byte;
    uint32_t syscon_val;
    uint32_t syscon_written;
};
static_assert(offsetof(Rv32ArchSnapshotGpu, mcycle) == 184, "Rv32ArchSnapshotGpu alignment");

struct BulkLoadParams {
    uint32_t base_word_idx;
    uint32_t num_words;
    uint32_t base_step;
    uint32_t pad;
};

struct AllocPagesParams {
    uint32_t count;
    uint32_t mark_dirty;
};

struct WriteBytesParams {
    uint32_t base_ofs;
    uint32_t byte_len;
};

// ============================================================================
// Standalone FIPS 180-4 SHA-256 (zero external OpenSSL/CommonCrypto dependency)
// ============================================================================
struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
};

inline uint32_t sha256_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline void sha256_transform(Sha256Ctx& ctx, const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha256_rotr(m[i - 15], 7) ^ sha256_rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = sha256_rotr(m[i - 2], 17) ^ sha256_rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx.state[0], b = ctx.state[1], c = ctx.state[2], d = ctx.state[3];
    uint32_t e = ctx.state[4], f = ctx.state[5], g = ctx.state[6], h = ctx.state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + m[i];
        uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx.state[0] += a; ctx.state[1] += b; ctx.state[2] += c; ctx.state[3] += d;
    ctx.state[4] += e; ctx.state[5] += f; ctx.state[6] += g; ctx.state[7] += h;
}

inline void sha256_init(Sha256Ctx& ctx) {
    ctx.datalen = 0;
    ctx.bitlen = 0;
    ctx.state[0] = 0x6a09e667u; ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u; ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu; ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu; ctx.state[7] = 0x5be0cd19u;
}

inline void sha256_update(Sha256Ctx& ctx, const void* ptr, size_t len) {
    const uint8_t* bytes = static_cast<const uint8_t*>(ptr);
    size_t i = 0;
    if (ctx.datalen > 0) {
        while (i < len && ctx.datalen < 64) {
            ctx.data[ctx.datalen++] = bytes[i++];
        }
        if (ctx.datalen == 64) {
            sha256_transform(ctx, ctx.data);
            ctx.bitlen += 512ull;
            ctx.datalen = 0;
        }
    }
    while (i + 64 <= len) {
        sha256_transform(ctx, bytes + i);
        ctx.bitlen += 512ull;
        i += 64;
    }
    while (i < len) {
        ctx.data[ctx.datalen++] = bytes[i++];
    }
}

inline std::string sha256_final_hex(Sha256Ctx& ctx) {
    size_t i = ctx.datalen;
    ctx.bitlen += static_cast<uint64_t>(ctx.datalen) * 8ull;
    ctx.data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx.data[i++] = 0u;
        sha256_transform(ctx, ctx.data);
        i = 0;
    }
    while (i < 56) ctx.data[i++] = 0u;
    for (int j = 7; j >= 0; --j) {
        ctx.data[56 + (7 - j)] = static_cast<uint8_t>((ctx.bitlen >> (j * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx.data);

    static const char* HEX = "0123456789abcdef";
    std::string out(64, '0');
    for (int k = 0; k < 8; ++k) {
        uint32_t w = ctx.state[k];
        for (int b = 0; b < 4; ++b) {
            uint8_t byte = static_cast<uint8_t>((w >> (24 - b * 8)) & 0xFFu);
            out[(k * 4 + b) * 2 + 0] = HEX[byte >> 4];
            out[(k * 4 + b) * 2 + 1] = HEX[byte & 0xF];
        }
    }
    return out;
}

inline std::string sha256_bytes_hex(const void* data, size_t len) {
    Sha256Ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, data, len);
    return sha256_final_hex(ctx);
}

inline std::string computeCanonicalStateSha256(
    const Rv32ArchSnapshotGpu& st,
    const uint32_t* ramWords,
    size_t ramWordCount
) {
    uint8_t hdr[178];
    size_t off = 0;
    auto putU32 = [&](uint32_t v) {
        hdr[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        hdr[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        hdr[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        hdr[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        off += 4;
    };
    auto putU64 = [&](uint64_t v) {
        putU32(static_cast<uint32_t>(v & 0xFFFFFFFFull));
        putU32(static_cast<uint32_t>(v >> 32));
    };
    for (int r = 0; r < 32; ++r) putU32(st.x[r]);
    putU32(st.pc);
    hdr[off++] = static_cast<uint8_t>(st.priv & 0xFFu);
    hdr[off++] = static_cast<uint8_t>(st.wfi & 0xFFu);
    putU32(st.mstatus);
    putU32(st.mie);
    putU32(st.mtvec);
    putU32(st.mscratch);
    putU32(st.mepc);
    putU32(st.mcause);
    putU32(st.mtval);
    putU64(st.mtime);
    putU64(st.mtimecmp);

    Sha256Ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, hdr, off);
    sha256_update(ctx, ramWords, ramWordCount * sizeof(uint32_t));
    return sha256_final_hex(ctx);
}

// ============================================================================
// Base64 Encode/Decode (for NDJSON --serve & boot_trace.jsonl)
// ============================================================================
inline std::string base64Encode(const uint8_t* data, size_t len) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (len == 0) return "";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i < len) {
        uint32_t a = data[i++];
        uint32_t b = (i < len) ? data[i++] : 0u;
        uint32_t c = (i < len) ? data[i++] : 0u;
        uint32_t triple = (a << 16) | (b << 8) | c;
        out.push_back(T[(triple >> 18) & 0x3Fu]);
        out.push_back(T[(triple >> 12) & 0x3Fu]);
        out.push_back(T[(triple >> 6) & 0x3Fu]);
        out.push_back(T[triple & 0x3Fu]);
    }
    size_t rem = len % 3;
    if (rem == 1) {
        out[out.size() - 2] = '=';
        out[out.size() - 1] = '=';
    } else if (rem == 2) {
        out[out.size() - 1] = '=';
    }
    return out;
}

inline std::vector<uint8_t> base64Decode(const std::string& b64) {
    static const int8_t DEC[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char ch : b64) {
        if (ch == '=') break;
        int8_t d = DEC[ch];
        if (d < 0) continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser & Escaper
// ============================================================================
struct JsonVal {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool has(const std::string& k) const {
        return type == Type::Object && obj.find(k) != obj.end();
    }
    const JsonVal& at(const std::string& k) const {
        auto it = obj.find(k);
        if (type != Type::Object || it == obj.end()) {
            throw std::runtime_error("Missing JSON key: " + k);
        }
        return it->second;
    }
    const JsonVal& at(size_t i) const {
        if (type != Type::Array || i >= arr.size()) {
            throw std::runtime_error("JSON array index out of bounds");
        }
        return arr[i];
    }
    uint32_t u32() const { return static_cast<uint32_t>(num); }
    uint64_t u64() const { return static_cast<uint64_t>(num); }
    float f32() const { return static_cast<float>(num); }
    bool boolean() const { return b; }
    const std::string& s() const { return str; }
};

class JsonParser {
    const std::string& src_;
    size_t pos_ = 0;

    void skipWs() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }
    char peek() {
        skipWs();
        return (pos_ < src_.size()) ? src_[pos_] : '\0';
    }
    std::string parseString() {
        skipWs();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            throw std::runtime_error("JSON expected '\"'");
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON unterminated escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) throw std::runtime_error("JSON bad \\u");
                        unsigned code = std::stoul(src_.substr(pos_, 4), nullptr, 16);
                        pos_ += 4;
                        if (code < 0x80u) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }
    JsonVal parseValue() {
        char c = peek();
        if (c == '"') {
            JsonVal v; v.type = JsonVal::Type::String; v.str = parseString(); return v;
        }
        if (c == '{') {
            ++pos_;
            JsonVal v; v.type = JsonVal::Type::Object;
            if (peek() == '}') { ++pos_; return v; }
            while (true) {
                std::string k = parseString();
                if (peek() != ':') throw std::runtime_error("JSON expected ':'");
                ++pos_;
                v.obj[k] = parseValue();
                char nxt = peek();
                if (nxt == ',') { ++pos_; continue; }
                if (nxt == '}') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos_;
            JsonVal v; v.type = JsonVal::Type::Array;
            if (peek() == ']') { ++pos_; return v; }
            while (true) {
                v.arr.push_back(parseValue());
                char nxt = peek();
                if (nxt == ',') { ++pos_; continue; }
                if (nxt == ']') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; JsonVal v; v.type = JsonVal::Type::Bool; v.b = true; return v;
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; JsonVal v; v.type = JsonVal::Type::Bool; v.b = false; return v;
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; JsonVal v; v.type = JsonVal::Type::Null; return v;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const char* start = src_.c_str() + pos_;
            char* endp = nullptr;
            double d = std::strtod(start, &endp);
            if (endp == start) throw std::runtime_error("JSON bad number");
            pos_ = static_cast<size_t>(endp - src_.c_str());
            JsonVal v; v.type = JsonVal::Type::Number; v.num = d; return v;
        }
        throw std::runtime_error(std::string("JSON unexpected char: ") + c);
    }

public:
    explicit JsonParser(const std::string& s) : src_(s) {}
    JsonVal parse() { return parseValue(); }
};

inline JsonVal parseJsonString(const std::string& s) {
    JsonParser p(s);
    return p.parse();
}

inline std::string jsonEscape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// ============================================================================
// File I/O & Staged IR + Geometry Asset Loader (Reusable on Host & Tests)
// ============================================================================
inline std::vector<uint8_t> readBinFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) throw std::runtime_error("Failed to stat file: " + path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed to read binary file: " + path);
    }
    return buf;
}

inline std::string readTextFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open text file: " + path);
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct LoadedIrAndGeometry {
    Rv32GpuConfig cfg = {};
    PassHParams hp = {};
    PassDConstants dc = {};
    uint32_t coreJunctions = 41667u;
    uint64_t ramLogicalJunctions = 671088512ull;

    std::vector<GateEntry> gFetch, gPre, gPost;
    std::vector<LevelSlice> lFetch, lPre, lPost;
    std::vector<LatchEntry> latches;

    std::vector<uint8_t> hTabTh, hTabPsi;
    std::vector<uint8_t> dTabTh, dTabPsi, dSigPsi, dSigLam;
};

inline LoadedIrAndGeometry loadStagedIrAndGeometry(const std::string& runtimeDir, uint32_t poolCapacityPages) {
    LoadedIrAndGeometry out;
    const std::string irDir = runtimeDir + "/fixtures/rv32-ir";
    const JsonVal manifest = parseJsonString(readTextFile(irDir + "/manifest.json"));
    const JsonVal levelsJson = parseJsonString(readTextFile(irDir + "/levels.json"));

    const JsonVal& counts = manifest.at("counts");
    const JsonVal& ext    = manifest.at("external_wires");
    const JsonVal& bus    = manifest.at("bus_io");
    const JsonVal& mem    = manifest.at("memory");
    const JsonVal& arch   = manifest.at("arch_state");

    Rv32GpuConfig& cfg = out.cfg;
    cfg.total_signals       = counts.at("total_signals").u32();
    cfg.total_latches       = counts.at("total_latches").u32();
    cfg.latch_words         = (cfg.total_latches + 31u) / 32u;
    cfg.ram_addr_bits       = mem.at("ram_addr_bits").u32();
    cfg.ram_words           = mem.at("ram_words").u32();
    cfg.ram_bytes           = mem.at("ram_bytes").u32();
    cfg.num_guest_pages     = cfg.ram_words >> RV32_PAGE_SHIFT_U;
    cfg.pool_capacity_pages = std::min(poolCapacityPages, cfg.num_guest_pages);
    cfg.erasure_mode        = 0u;
    out.coreJunctions       = counts.at("total_core_junctions").u32();
    out.ramLogicalJunctions = mem.at("total_ram_junctions").u64();

    cfg.ext_const0      = ext.at("const0").u32();
    cfg.ext_const1      = ext.at("const1").u32();
    cfg.ext_phi1        = ext.at("phi1").u32();
    cfg.ext_phi2        = ext.at("phi2").u32();
    cfg.ext_instr_base  = ext.at("instr_base").u32();
    cfg.ext_mem_in_base = ext.at("mem_in_base").u32();
    cfg.ext_meip        = ext.at("meip").u32();

    cfg.bus_need_fetch       = bus.at("need_fetch").u32();
    cfg.bus_mem_read_ram     = bus.at("mem_read_ram").u32();
    cfg.bus_mem_read_uart    = bus.at("mem_read_uart").u32();
    cfg.bus_mem_write_ram    = bus.at("mem_write_ram").u32();
    cfg.bus_mem_write_uart   = bus.at("mem_write_uart").u32();
    cfg.bus_mem_write_syscon = bus.at("mem_write_syscon").u32();
    cfg.bus_mem_size0        = bus.at("mem_size").at(0).u32();
    cfg.bus_mem_size1        = bus.at("mem_size").at(1).u32();
    cfg.bus_m_active         = bus.at("m_active").u32();
    for (size_t i = 0; i < 32; ++i) {
        cfg.bus_mem_addr[i]  = bus.at("mem_addr").at(i).u32();
        cfg.bus_mem_wdata[i] = bus.at("mem_wdata").at(i).u32();
    }

    cfg.pc_latch_offset      = arch.at("pc").at("latch_offset").u32();
    cfg.regs_latch_offset    = arch.at("regs").at("latch_offset").u32();
    cfg.priv_latch_offset    = arch.at("priv").at("latch_offset").u32();
    cfg.wfi_latch_offset     = arch.at("wfi").at("latch_offset").u32();
    cfg.mstatus_mie_off      = arch.at("mstatus").at("mie").at("latch_offset").u32();
    cfg.mstatus_mpie_off     = arch.at("mstatus").at("mpie").at("latch_offset").u32();
    cfg.mstatus_mpp_off      = arch.at("mstatus").at("mpp").at("latch_offset").u32();
    cfg.mie_msie_off         = arch.at("mie").at("msie").at("latch_offset").u32();
    cfg.mie_mtie_off         = arch.at("mie").at("mtie").at("latch_offset").u32();
    cfg.mie_meie_off         = arch.at("mie").at("meie").at("latch_offset").u32();
    cfg.mtvec_base_off       = arch.at("mtvec").at("base").at("latch_offset").u32();
    cfg.mtvec_base_width     = arch.at("mtvec").at("base").at("width").u32();
    cfg.mtvec_mode_off       = arch.at("mtvec").at("mode").at("latch_offset").u32();
    cfg.mcounteren_off       = arch.at("mcounteren").at("latch_offset").u32();
    cfg.mcounteren_width     = arch.at("mcounteren").at("width").u32();
    cfg.mcountinhibit_cy_off = arch.at("mcountinhibit").at("cy").at("latch_offset").u32();
    cfg.mcountinhibit_ir_off = arch.at("mcountinhibit").at("ir").at("latch_offset").u32();
    cfg.mscratch_off         = arch.at("mscratch").at("latch_offset").u32();
    cfg.mepc_off             = arch.at("mepc").at("latch_offset").u32();
    cfg.mepc_width           = arch.at("mepc").at("width").u32();
    cfg.mcause_off           = arch.at("mcause").at("latch_offset").u32();
    cfg.mtval_off            = arch.at("mtval").at("latch_offset").u32();
    cfg.mcycle_off           = arch.at("mcycle").at("latch_offset").u32();
    cfg.minstret_off         = arch.at("minstret").at("latch_offset").u32();
    cfg.mtime_off            = arch.at("mtime").at("latch_offset").u32();
    cfg.mtimecmp_off         = arch.at("mtimecmp").at("latch_offset").u32();
    cfg.msip_off             = arch.at("msip").at("latch_offset").u32();
    cfg.lr_valid_off         = arch.at("lr_valid").at("latch_offset").u32();
    cfg.lr_addr_off          = arch.at("lr_addr").at("latch_offset").u32();
    cfg.lr_addr_width        = arch.at("lr_addr").at("width").u32();
    cfg.m_active_latch_offset = arch.has("m_active") ? arch.at("m_active").at("latch_offset").u32() : 1514u;

    cfg.core_structural_evals_per_cycle = counts.at("core_structural_evals_per_cycle").u32();
    cfg.core_relax_evals_per_cycle      = counts.at("core_relax_evals_per_cycle").u32();
    cfg.evals_per_word_read             = mem.at("evals_per_word_read").u32();

    auto loadGates = [&](const std::string& binName) {
        auto raw = readBinFile(irDir + "/" + binName);
        size_t n = raw.size() / 6;
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<GateEntry> res(n);
        for (size_t i = 0; i < n; ++i) {
            res[i] = { u16[i * 3 + 0], u16[i * 3 + 1], u16[i * 3 + 2], 0u };
        }
        return res;
    };
    auto loadLevels = [&](const std::string& key) {
        const JsonVal& arr = levelsJson.at(key).at("levels");
        std::vector<LevelSlice> res;
        res.reserve(arr.arr.size());
        for (const auto& pair : arr.arr) {
            res.push_back({ pair.at(0).u32(), pair.at(1).u32() });
        }
        return res;
    };

    out.gFetch = loadGates("gates_fetch.bin");
    out.gPre   = loadGates("gates_pre.bin");
    out.gPost  = loadGates("gates_post.bin");
    out.lFetch = loadLevels("comb_fetch");
    out.lPre   = loadLevels("comb_pre");
    out.lPost  = loadLevels("comb_post");

    cfg.num_levels_fetch = static_cast<uint32_t>(out.lFetch.size());
    cfg.num_levels_pre   = static_cast<uint32_t>(out.lPre.size());
    cfg.num_levels_post  = static_cast<uint32_t>(out.lPost.size());
    if (cfg.num_levels_fetch > RV32_MAX_LEVELS_FETCH ||
        cfg.num_levels_pre > RV32_MAX_LEVELS_PRE ||
        cfg.num_levels_post > RV32_MAX_LEVELS_POST) {
        throw std::runtime_error("IR level count exceeds constant-memory table capacity");
    }

    auto lRaw = readBinFile(irDir + "/latches.bin");
    size_t nLatches = lRaw.size() / 20;
    const uint16_t* lu16 = reinterpret_cast<const uint16_t*>(lRaw.data());
    out.latches.resize(nLatches);
    for (size_t i = 0; i < nLatches; ++i) {
        out.latches[i] = {
            lu16[i * 10 + 0], lu16[i * 10 + 1], lu16[i * 10 + 2], lu16[i * 10 + 3],
            lu16[i * 10 + 4], lu16[i * 10 + 5], lu16[i * 10 + 6], lu16[i * 10 + 7],
            lu16[i * 10 + 8], lu16[i * 10 + 9], 0u, 0u
        };
    }

    // Lossless wire compaction: 9,726 latch-internal wires execute purely in registers,
    // compacting the 32,010 active wires into [0..32009] inside on-chip shared memory!
    std::vector<int32_t> wireMap(cfg.total_signals, -1);
    uint32_t nextCompact = 0;
    auto remap = [&](uint32_t oldW) -> uint16_t {
        if (oldW >= wireMap.size()) throw std::runtime_error("Wire index out of bounds during compaction");
        if (wireMap[oldW] < 0) wireMap[oldW] = static_cast<int32_t>(nextCompact++);
        return static_cast<uint16_t>(wireMap[oldW]);
    };
    uint32_t extCount = ext.at("count").u32();
    for (uint32_t i = 0; i < extCount; ++i) {
        wireMap[i] = static_cast<int32_t>(nextCompact++);
    }
    cfg.bus_need_fetch       = remap(cfg.bus_need_fetch);
    cfg.bus_mem_read_ram     = remap(cfg.bus_mem_read_ram);
    cfg.bus_mem_read_uart    = remap(cfg.bus_mem_read_uart);
    cfg.bus_mem_write_ram    = remap(cfg.bus_mem_write_ram);
    cfg.bus_mem_write_uart   = remap(cfg.bus_mem_write_uart);
    cfg.bus_mem_write_syscon = remap(cfg.bus_mem_write_syscon);
    cfg.bus_mem_size0        = remap(cfg.bus_mem_size0);
    cfg.bus_mem_size1        = remap(cfg.bus_mem_size1);
    cfg.bus_m_active         = remap(cfg.bus_m_active);
    for (int i = 0; i < 32; ++i) {
        cfg.bus_mem_addr[i]  = remap(cfg.bus_mem_addr[i]);
        cfg.bus_mem_wdata[i] = remap(cfg.bus_mem_wdata[i]);
    }
    for (auto& g : out.gFetch) { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
    for (auto& g : out.gPre)   { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
    for (auto& g : out.gPost)  { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
    for (auto& L : out.latches) {
        L.q    = remap(L.q);
        L.qb   = remap(L.qb);
        L.d_in = remap(L.d_in);
    }
    if (nextCompact > RV32_TG_SIG_CAP) {
        throw std::runtime_error("Compact active wire count exceeds 32016 shared-memory cap");
    }
    cfg.total_signals = nextCompact;

    // Load staged R02 geometry tables (Pass H + Pass D)
    const std::string geomDir = runtimeDir + "/fixtures/geometry";
    const JsonVal tMan = parseJsonString(readTextFile(geomDir + "/tables_manifest.json"));
    const JsonVal& ph = tMan.at("pass_h");
    for (size_t i = 0; i < 5; ++i) out.hp.poly_om[i] = ph.at("poly_om").at(i).f32();
    for (size_t i = 0; i < 2; ++i) out.hp.r_params[i] = ph.at("r_params").at(i).f32();
    for (size_t i = 0; i < 10; ++i) out.hp.scales[i] = ph.at("scales").at(i).f32();
    for (size_t i = 0; i < 12; ++i) {
        out.hp.v_xring[i] = ph.at("v_xring").at(i).f32();
        out.hp.v_yring[i] = ph.at("v_yring").at(i).f32();
    }
    out.hp.N = 1u;
    out.hp.n_cycles = 1u;
    out.hp.Bp = 18u;
    out.hp.Bl = 20u;
    out.hp.Ks = 32768u;
    out.hp.use_vessel = 1u;

    const JsonVal& pd = tMan.at("pass_d");
    for (size_t i = 0; i < 5; ++i) {
        out.dc.shell_a[i]      = pd.at("shell_a").at(i).f32();
        out.dc.shell_inv_a[i]  = pd.at("shell_inv_a").at(i).f32();
        out.dc.shell_om_tdt[i] = pd.at("shell_om_tdt").at(i).f32();
    }
    for (size_t i = 0; i < 12; ++i) {
        out.dc.vessel_cos[i] = pd.at("vessel_cos").at(i).f32();
        out.dc.vessel_sin[i] = pd.at("vessel_sin").at(i).f32();
    }

    out.hTabTh  = readBinFile(geomDir + "/pass_h_tab_th.bin");
    out.hTabPsi = readBinFile(geomDir + "/pass_h_tab_psi.bin");
    out.dTabTh  = readBinFile(geomDir + "/pass_d_tab_th_f2.bin");
    out.dTabPsi = readBinFile(geomDir + "/pass_d_tab_psi_t_f2.bin");
    out.dSigPsi = readBinFile(geomDir + "/pass_d_sig_psi.bin");
    out.dSigLam = readBinFile(geomDir + "/pass_d_sig_lam.bin");

    return out;
}

// ============================================================================
// Theorem A0 Contracted Schedule ABI & Binary Loader (LUT5 / LUT3 / Vec-LOP3)
// Exact binary layout parity with lanes/gpu-optimization/artifacts/*.bin,
// upgraded with strict alignas(16)/alignas(8) for safe CUDA uint4/uint2 loads.
// ============================================================================
static constexpr uint32_t A0_CW_CONST0       = 0u;
static constexpr uint32_t A0_CW_CONST1       = 1u;
static constexpr uint32_t A0_CW_INSTR_BASE   = 2u;
static constexpr uint32_t A0_CW_MEM_IN_BASE  = 34u;
static constexpr uint32_t A0_CW_MEIP         = 66u;
static constexpr uint32_t A0_CW_LATCH_Q_BASE = 67u;

static constexpr uint32_t A0_LUT5_SRAM_CAP   = 9216u;  // 8,931 compact wires <= 9 KiB
static constexpr uint32_t A0_LUT3_SRAM_CAP   = 12288u; // 11,773 compact wires <= 12 KiB
static constexpr uint32_t A0_MAX_LEVELS_PH   = 128u;
static constexpr uint32_t A0_MAX_EPOCHS_PH   = 64u;

struct alignas(16) A0Lut5Entry {
    uint16_t dst;
    uint16_t in0;
    uint16_t in1;
    uint16_t in2;
    uint16_t in3;
    uint16_t in4;
    uint32_t tt;
};
static_assert(sizeof(A0Lut5Entry) == 16 && alignof(A0Lut5Entry) == 16, "A0Lut5Entry must be 16B aligned");

struct alignas(8) A0Lut3Entry {
    uint16_t dst_p;
    uint16_t in0_p;
    uint16_t in1_p;
    uint16_t in2_p;
};
static_assert(sizeof(A0Lut3Entry) == 8 && alignof(A0Lut3Entry) == 8, "A0Lut3Entry must be 8B aligned");

struct A0LevelSlice {
    uint32_t offset;
    uint32_t count;
};
static_assert(sizeof(A0LevelSlice) == 8, "A0LevelSlice must be 8 bytes");

struct A0EpochSlice {
    uint32_t kind;        // 0 = WIDE (all block threads + __syncthreads), 1 = WARP_CHAIN (__syncwarp)
    uint32_t first_level;
    uint32_t num_levels;
    uint32_t total_ops;
};
static_assert(sizeof(A0EpochSlice) == 16, "A0EpochSlice must be 16 bytes");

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

    uint32_t pc_latch_offset;
    uint32_t regs_latch_offset;
    uint32_t m_active_latch_offset;
    uint32_t core_structural_evals_per_cycle;
    uint32_t core_relax_evals_per_cycle;
    uint32_t evals_per_word_read;
};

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

inline LoadedA0Schedule loadA0ScheduleBinary(const std::string& path) {
    std::vector<uint8_t> buf = readBinFile(path);
    if (buf.size() < 216) throw std::runtime_error("A0 schedule binary too small: " + path);

    size_t pos = 0;
    auto readBytes = [&](void* dst, size_t n) {
        if (pos + n > buf.size()) throw std::runtime_error("Truncated A0 schedule binary: " + path);
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
    };

    char magic[4];
    readBytes(magic, 4);
    LoadedA0Schedule out;
    if (std::memcmp(magic, "A0L5", 4) == 0) out.is_lut5 = true;
    else if (std::memcmp(magic, "A0L3", 4) == 0) out.is_lut5 = false;
    else throw std::runtime_error("Invalid A0 schedule magic in: " + path);

    uint32_t hdr[15];
    readBytes(hdr, sizeof(hdr));
    if (hdr[0] != 1u) throw std::runtime_error("Unsupported A0 schedule version in: " + path);
    out.total_compact_wires = hdr[1];
    out.total_latches       = hdr[2];
    out.warp_max_width      = hdr[3];
    const uint32_t nl_f = hdr[4], nl_p = hdr[5], nl_o = hdr[6];
    const uint32_t nv_f = hdr[7], nv_p = hdr[8], nv_o = hdr[9];
    const uint32_t ne_f = hdr[10], ne_p = hdr[11], ne_o = hdr[12];
    if (nv_f > A0_MAX_LEVELS_PH || nv_p > A0_MAX_LEVELS_PH || nv_o > A0_MAX_LEVELS_PH ||
        ne_f > A0_MAX_EPOCHS_PH || ne_p > A0_MAX_EPOCHS_PH || ne_o > A0_MAX_EPOCHS_PH) {
        throw std::runtime_error("A0 schedule levels/epochs exceed constant-memory table capacity");
    }

    uint16_t bus_u16[76];
    readBytes(bus_u16, sizeof(bus_u16));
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
    readBytes(out.latch_d_in_refs.data(), out.total_latches * sizeof(uint16_t));
    while (pos % 4 != 0) ++pos;

    out.latch_init_vals.resize(out.total_latches);
    readBytes(out.latch_init_vals.data(), out.total_latches);
    while (pos % 4 != 0) ++pos;

    auto readPhase = [&](uint32_t nl, uint32_t nv, uint32_t ne,
                         std::vector<A0Lut5Entry>& l5,
                         std::vector<A0Lut3Entry>& l3,
                         std::vector<A0LevelSlice>& lv,
                         std::vector<A0EpochSlice>& ep) {
        if (out.is_lut5) {
            l5.resize(nl);
            readBytes(l5.data(), nl * sizeof(A0Lut5Entry));
        } else {
            l3.resize(nl);
            readBytes(l3.data(), nl * sizeof(A0Lut3Entry));
        }
        lv.resize(nv);
        readBytes(lv.data(), nv * sizeof(A0LevelSlice));
        ep.resize(ne);
        readBytes(ep.data(), ne * sizeof(A0EpochSlice));
    };

    readPhase(nl_f, nv_f, ne_f, out.lut5_fetch, out.lut3_fetch, out.levels_fetch, out.epochs_fetch);
    readPhase(nl_p, nv_p, ne_p, out.lut5_pre,   out.lut3_pre,   out.levels_pre,   out.epochs_pre);
    readPhase(nl_o, nv_o, ne_o, out.lut5_post,  out.lut3_post,  out.levels_post,  out.epochs_post);
    return out;
}

inline A0Rv32GpuConfig buildA0GpuConfig(const LoadedA0Schedule& sc, const Rv32GpuConfig& baseCfg) {
    A0Rv32GpuConfig c{};
    c.total_compact_wires = sc.total_compact_wires;
    c.total_latches       = sc.total_latches;
    c.latch_words         = (sc.total_latches + 31u) / 32u;
    c.warp_max_width      = sc.warp_max_width;
    c.n_luts_fetch        = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_fetch.size() : sc.lut3_fetch.size());
    c.n_luts_pre          = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_pre.size()   : sc.lut3_pre.size());
    c.n_luts_post         = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_post.size()  : sc.lut3_post.size());
    c.n_levels_fetch      = static_cast<uint32_t>(sc.levels_fetch.size());
    c.n_levels_pre        = static_cast<uint32_t>(sc.levels_pre.size());
    c.n_levels_post       = static_cast<uint32_t>(sc.levels_post.size());
    c.n_epochs_fetch      = static_cast<uint32_t>(sc.epochs_fetch.size());
    c.n_epochs_pre        = static_cast<uint32_t>(sc.epochs_pre.size());
    c.n_epochs_post       = static_cast<uint32_t>(sc.epochs_post.size());
    c.ram_addr_bits       = baseCfg.ram_addr_bits;
    c.ram_words           = baseCfg.ram_words;
    c.ram_bytes           = baseCfg.ram_bytes;
    c.num_guest_pages     = baseCfg.num_guest_pages;
    c.pool_capacity_pages = baseCfg.pool_capacity_pages;
    c.erasure_mode        = baseCfg.erasure_mode;

    c.ref_need_fetch       = sc.ref_need_fetch;
    c.ref_mem_read_ram     = sc.ref_mem_read_ram;
    c.ref_mem_read_uart    = sc.ref_mem_read_uart;
    c.ref_mem_write_ram    = sc.ref_mem_write_ram;
    c.ref_mem_write_uart   = sc.ref_mem_write_uart;
    c.ref_mem_write_syscon = sc.ref_mem_write_syscon;
    c.ref_mem_size0        = sc.ref_mem_size0;
    c.ref_mem_size1        = sc.ref_mem_size1;
    c.ref_m_active         = sc.ref_m_active;
    c.ref_m_done           = sc.ref_m_done;
    c.ref_wfi_sleep        = sc.ref_wfi_sleep;
    for (int i = 0; i < 32; ++i) {
        c.ref_mem_addr[i]  = sc.ref_mem_addr[i];
        c.ref_mem_wdata[i] = sc.ref_mem_wdata[i];
    }
    c.pc_latch_offset                 = baseCfg.pc_latch_offset;
    c.regs_latch_offset               = baseCfg.regs_latch_offset;
    c.m_active_latch_offset           = baseCfg.m_active_latch_offset;
    c.core_structural_evals_per_cycle = baseCfg.core_structural_evals_per_cycle;
    c.core_relax_evals_per_cycle      = baseCfg.core_relax_evals_per_cycle;
    c.evals_per_word_read             = baseCfg.evals_per_word_read;
    return c;
}

// ============================================================================
// Durable S3/NFS Filesystem Helpers (Recursive mkdir + fsync Atomic Rename)
// ============================================================================
inline bool mkdirRecursive(const std::string& dirPath) {
    if (dirPath.empty()) return true;
    std::string cur;
    size_t i = 0;
    if (dirPath[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i <= dirPath.size()) {
        size_t slash = dirPath.find('/', i);
        std::string part = (slash == std::string::npos) ? dirPath.substr(i) : dirPath.substr(i, slash - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
    return true;
}

inline void fsyncParentDir(const std::string& filePath) {
    size_t slash = filePath.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : filePath.substr(0, slash));
    int dfd = open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

inline bool atomicWriteFile(const std::string& path, const void* data, size_t len) {
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        if (!mkdirRecursive(path.substr(0, slash))) return false;
    }
    std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < len) {
        ssize_t n = write(fd, ptr + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            unlink(tmp.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (fsync(fd) != 0) {
        close(fd);
        unlink(tmp.c_str());
        return false;
    }
    if (close(fd) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    fsyncParentDir(path);
    return true;
}

// ============================================================================
// Durable Binary Checkpoint Format & Atomic Save / Verified Resume
// Codec-independent (persists decoded 51 latch words + UART RX ring + 16 MiB
// guest RAM + Rv32GpuState counters & harness cursors; zero device pointers).
// ============================================================================
static constexpr char AQ_CKPT_MAGIC[8] = { 'A', 'Q', 'C', 'U', 'C', 'K', '0', '1' };
static constexpr uint32_t AQ_CKPT_VERSION = 1u;

struct AqCudaCheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t codec_id;       // 0 = pass_h, 1 = pass_d
    uint32_t schedule_id;    // 0 = baseline, 1 = a0-lut5, 2 = a0-lut3, 3 = a0-vec
    uint32_t ram_bytes;
    uint32_t ram_words;
    uint32_t total_latches;
    uint32_t latch_words;
    uint32_t core_junctions;
    uint32_t uart_rx_cap;
    uint64_t payload_bytes;

    // Exact GPU state counters, UART RX/TX state, prompt tail4, latched_ir_word
    Rv32GpuState gpu_state;

    // Harness cursor & timing metadata
    uint64_t seq;
    uint32_t checkpoint_count;
    uint32_t prompt_reached;
    uint64_t prompt_insn;
    uint64_t prompt_cycles;
    uint64_t cmd_pos;
    uint64_t next_cmd_char_insn;
    uint64_t uart_bytes_total;
    uint64_t kernel_launches;
    double elapsed_wall_ms;
    double elapsed_gpu_ms;
    double elapsed_host_orch_ms;
    double reset_to_prompt_ms;
    double prompt_gpu_ms;
    uint32_t prompt_timing_valid;
    uint32_t reserved0;

    char profile[32];
    char after_prompt_cmd[256];
    char state_sha256[65];
    char payload_sha256[65];
    uint8_t reserved1[6];
};
static_assert(sizeof(AqCudaCheckpointHeader) == 864, "AqCudaCheckpointHeader fixed 16-byte-aligned layout");

inline bool saveCudaCheckpoint(
    const std::string& path,
    AqCudaCheckpointHeader hdr,
    const uint32_t* coreLatchWords,
    const uint8_t* uartRxRing,
    const uint32_t* ramWords
) {
    std::memcpy(hdr.magic, AQ_CKPT_MAGIC, 8);
    hdr.version = AQ_CKPT_VERSION;
    hdr.header_bytes = static_cast<uint32_t>(sizeof(AqCudaCheckpointHeader));
    const size_t coreBytes = static_cast<size_t>(hdr.latch_words) * sizeof(uint32_t);
    const size_t rxBytes   = static_cast<size_t>(hdr.uart_rx_cap);
    const size_t ramBytes  = static_cast<size_t>(hdr.ram_words) * sizeof(uint32_t);
    hdr.payload_bytes = static_cast<uint64_t>(coreBytes + rxBytes + ramBytes);

    Sha256Ctx pctx;
    sha256_init(pctx);
    sha256_update(pctx, coreLatchWords, coreBytes);
    sha256_update(pctx, uartRxRing, rxBytes);
    sha256_update(pctx, ramWords, ramBytes);
    std::string psha = sha256_final_hex(pctx);
    std::memset(hdr.payload_sha256, 0, sizeof(hdr.payload_sha256));
    std::memcpy(hdr.payload_sha256, psha.c_str(), 64);

    std::vector<uint8_t> blob;
    blob.resize(sizeof(AqCudaCheckpointHeader) + static_cast<size_t>(hdr.payload_bytes));
    size_t off = 0;
    std::memcpy(blob.data() + off, &hdr, sizeof(hdr)); off += sizeof(hdr);
    std::memcpy(blob.data() + off, coreLatchWords, coreBytes); off += coreBytes;
    std::memcpy(blob.data() + off, uartRxRing, rxBytes); off += rxBytes;
    std::memcpy(blob.data() + off, ramWords, ramBytes);
    return atomicWriteFile(path, blob.data(), blob.size());
}

inline bool loadCudaCheckpoint(
    const std::string& path,
    AqCudaCheckpointHeader& outHdr,
    std::vector<uint32_t>& outCoreLatchWords,
    std::vector<uint8_t>& outUartRxRing,
    std::vector<uint32_t>& outRamWords,
    std::string& outError
) {
    std::vector<uint8_t> blob;
    try {
        blob = readBinFile(path);
    } catch (const std::exception& ex) {
        outError = ex.what();
        return false;
    }
    if (blob.size() < sizeof(AqCudaCheckpointHeader)) {
        outError = "Checkpoint file smaller than header";
        return false;
    }
    AqCudaCheckpointHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, AQ_CKPT_MAGIC, 8) != 0) {
        outError = "Checkpoint magic mismatch";
        return false;
    }
    if (hdr.version != AQ_CKPT_VERSION || hdr.header_bytes != sizeof(AqCudaCheckpointHeader)) {
        outError = "Checkpoint version/header size mismatch";
        return false;
    }
    if (hdr.latch_words != RV32_LATCH_WORDS_U || hdr.uart_rx_cap != RV32_UART_BUF_CAP || hdr.ram_words == 0u) {
        outError = "Checkpoint geometry dimensions invalid";
        return false;
    }
    const size_t coreBytes = static_cast<size_t>(hdr.latch_words) * sizeof(uint32_t);
    const size_t rxBytes   = static_cast<size_t>(hdr.uart_rx_cap);
    const size_t ramBytes  = static_cast<size_t>(hdr.ram_words) * sizeof(uint32_t);
    const uint64_t expectPayload = static_cast<uint64_t>(coreBytes + rxBytes + ramBytes);
    if (hdr.payload_bytes != expectPayload || blob.size() != sizeof(hdr) + expectPayload) {
        outError = "Checkpoint payload length mismatch";
        return false;
    }
    const uint8_t* payloadPtr = blob.data() + sizeof(hdr);
    std::string obsPayloadSha = sha256_bytes_hex(payloadPtr, static_cast<size_t>(expectPayload));
    if (std::strncmp(obsPayloadSha.c_str(), hdr.payload_sha256, 64) != 0) {
        outError = "Checkpoint payload SHA-256 integrity check failed";
        return false;
    }

    outHdr = hdr;
    outCoreLatchWords.resize(hdr.latch_words);
    outUartRxRing.resize(hdr.uart_rx_cap);
    outRamWords.resize(hdr.ram_words);
    size_t off = 0;
    std::memcpy(outCoreLatchWords.data(), payloadPtr + off, coreBytes); off += coreBytes;
    std::memcpy(outUartRxRing.data(),     payloadPtr + off, rxBytes);   off += rxBytes;
    std::memcpy(outRamWords.data(),       payloadPtr + off, ramBytes);
    return true;
}

// ============================================================================
// False-Positive-Free /proc/meminfo Parser & R05 Shell Transcript Verifier
// Inspects ONLY UART output emitted AFTER the first shell prompt ("~ # "/" / # ")
// so kernel boot banner & echoed command strings can never cause false passes.
// ============================================================================
struct MeminfoParsed {
    bool found = false;
    int64_t totalKb = -1;
    int64_t freeKb = -1;
    int64_t availableKb = -1;
};

inline MeminfoParsed parseGuestMeminfoFromUart(const std::string& uartText) {
    MeminfoParsed res;
    auto parseLineField = [&](const char* key) -> int64_t {
        std::istringstream in(uartText);
        std::string line;
        int64_t foundVal = -1;
        const size_t klen = std::strlen(key);
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.compare(0, klen, key) == 0) {
                size_t p = klen;
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
                char* endp = nullptr;
                long long v = std::strtoll(line.c_str() + p, &endp, 10);
                if (endp != line.c_str() + p && v >= 0) foundVal = static_cast<int64_t>(v);
            }
        }
        return foundVal;
    };
    res.totalKb = parseLineField("MemTotal:");
    res.freeKb = parseLineField("MemFree:");
    res.availableKb = parseLineField("MemAvailable:");
    if (res.availableKb < 0 && res.freeKb >= 0) res.availableKb = res.freeKb;
    res.found = (res.totalKb > 0 && res.freeKb >= 0);
    return res;
}

struct R05TranscriptCheck {
    bool hasPrompt = false;
    bool hasPwd = false;
    bool hasUname = false;
    bool hasMeminfo = false;
    bool hasFree = false;
    bool hasFileRw = false;
    bool hasCalc = false;
    bool allPassed = false;
    MeminfoParsed meminfo{};
};

inline R05TranscriptCheck verifyR05PostPromptTranscript(const std::string& fullUartLog) {
    R05TranscriptCheck r{};
    size_t p1 = fullUartLog.find("~ # ");
    size_t p2 = fullUartLog.find("/ # ");
    size_t pPos = std::min(p1, p2);
    if (pPos == std::string::npos) return r;
    r.hasPrompt = true;

    std::string post = fullUartLog.substr(pPos + 4);
    r.meminfo = parseGuestMeminfoFromUart(post);
    r.hasMeminfo = r.meminfo.found;

    bool sawFreeHeader = false;
    std::istringstream in(post);
    std::string line;
    bool firstLine = true;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (firstLine) {
            // Skip the echoed command line immediately following "~ # "
            firstLine = false;
            continue;
        }
        if (line == "/" || line == "/root") r.hasPwd = true;
        if (line.rfind("Linux ", 0) == 0 && line.find("6.5.12mini-rv32ima") != std::string::npos) {
            r.hasUname = true;
        }
        if (line.find("total") != std::string::npos &&
            line.find("used") != std::string::npos &&
            line.find("free") != std::string::npos) {
            sawFreeHeader = true;
        }
        if (sawFreeHeader && line.rfind("Mem:", 0) == 0) {
            r.hasFree = true;
        }
        if (line == "aquarius_r05_ok") r.hasFileRw = true;
        if (line == "42881") r.hasCalc = true;
    }
    r.allPassed = (r.hasPrompt && r.hasPwd && r.hasUname && r.hasMeminfo && r.hasFree && r.hasFileRw && r.hasCalc);
    return r;
}

} // namespace aquarius_cuda
