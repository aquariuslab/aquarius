// ============================================================================
// Aquarius Wave 008 — Full Native Metal GPU Host for A0-Contracted RV32 Kernels
// (`rv32_metal_host_a0.mm`)
//
// Built directly on the hardware-verified R04 Metal host template
// (`worktrees/aquarius-engine/aquarius/engine/runtime/src/rv32_metal_host.mm`),
// extending it with actual contracted Theorem A0 LUT5 GPU command-buffer
// dispatch, GPU-private buffers, bit-exact parity, hardware GPU timestamps,
// multi-machine independent population dispatch, and PERFORMANCE-POLICY-007
// adaptive allocation & operating-point analysis.
//
// Concatenates read-only staged R02/R04 Metal shaders + lane A0 overlay shader:
//   - runtime/kernels/metal/pass_d.metal (+ fib200_a10.metal.inc)
//   - runtime/kernels/metal/pass_gh.metal
//   - runtime/kernels/metal/rv32_particle_metal.metal
//   - lanes/gpu-optimization/kernels/metal/rv32_particle_metal_a0.metal
//
// Modes:
//   --probe     : Reports Metal GPU device capabilities (exits 0 cleanly if
//                 IOKit is unavailable in a sandboxed environment).
//   --verify-a0 : Lightweight real-workload hardware verification suite:
//                   1. Directed RV32IMA+M+UART+SYSCON+misaligned-RAM parity
//                      (Pass H Baseline vs A0 LUT5 + Pass D A0 LUT5)
//                   2. Frozen Linux 6.5.12 cold boot parity & speedup
//                      (sha0, sha200, sha2000; 503-barrier Baseline vs
//                      35-barrier A0 LUT5 Pass H & Pass D)
//                   3. Multi-machine A0 population dispatch (N=1..maxPop in
//                      1 Metal compute dispatch, preallocated reusable pools,
//                      distinct RV32M+RAM+loop+SYSCON per machine, zero fake
//                      idle/seed work) + PERFORMANCE-POLICY-007 operating point
//                   4. Dynamic GPU-private guest RAM 16->32 MiB growth &
//                      upper-RAM no-wrap sentinel verification
//   --serve     : Persistent NDJSON stdio daemon compatible with R04
//                 MetalParticleRv32Adapter (defaults to A0 LUT5 schedule).
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "a0_schedule_common.h"

static constexpr uint32_t RV32_RAM_BASE     = 0x80000000u;
static constexpr uint32_t RV32_PAGE_WORDS   = 1024u;
static constexpr uint32_t RV32_PAGE_SHIFT   = 10u;
static constexpr uint32_t RV32_UART_BUF_CAP = 4096u;

static const char* EXPECTED_INSN0_SHA256 =
    "af8982f5042a851c4cb35eba281ce82e3efaad6c6819e4555926c058d05f5ad4";
static const char* EXPECTED_INSN200_SHA256 =
    "03bdf588f8e810b4ce4208f12dff71be49756e196ba12189b75bbe93c3324602";
static const char* EXPECTED_INSN2000_SHA256 =
    "71c4324b8abc426beacb302c4ef419f3aa4a17241b7d5af83c93779f9b55047e";

// ============================================================================
// Exact Metal Shader ABI Structs (byte-for-byte parity with R04 Metal shaders)
// ============================================================================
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

struct ParticleWordH {
    float xv, yv, zv, xr, yr;
    uint32_t step;
};
static_assert(sizeof(ParticleWordH) == 24, "ParticleWordH layout");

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
    uint32_t erasure_mode;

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
    uint32_t pad_tail;
};
static_assert(offsetof(Rv32GpuState, total_cycles) == 96, "Rv32GpuState ulong alignment");
static_assert(sizeof(Rv32GpuState) == 248, "Rv32GpuState Metal shader size must be 248 B");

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
static_assert(sizeof(Rv32ArchSnapshotGpu) <= 512, "Rv32ArchSnapshotGpu fits in 512 B stride");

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

struct A0PopulationParams {
    uint32_t num_machines;
    uint32_t pages_per_machine_table;
    uint32_t pool_pages_per_machine;
    uint32_t pad0;
};
static_assert(sizeof(A0PopulationParams) == 16, "A0PopulationParams layout");
static_assert(sizeof(A0Rv32GpuConfig) == 400, "A0Rv32GpuConfig layout");

// ============================================================================
// File, Timing, JSON & SHA-256 Helpers
// ============================================================================
static inline double nowMs() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline double safeFinite(double v) {
    return std::isfinite(v) ? v : 0.0;
}

static bool fileExists(const std::string& path) {
    std::ifstream ifs(path);
    return static_cast<bool>(ifs);
}

static std::vector<uint8_t> readBinFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static std::string readTextFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open text file: " + path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

static NSDictionary* readJsonDict(const std::string& path) {
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!data) {
        throw std::runtime_error("Failed to read JSON file: " + path);
    }
    NSError* err = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
        throw std::runtime_error("Invalid JSON in " + path + ": " +
                                 (err ? std::string(err.localizedDescription.UTF8String) : "not a dictionary"));
    }
    return static_cast<NSDictionary*>(obj);
}

static std::string computeCanonicalStateSha256(const Rv32ArchSnapshotGpu& st, const uint32_t* ramWords, size_t ramWordCount) {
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
    for (int r = 0; r < 32; r++) putU32(st.x[r]);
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

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, hdr, static_cast<CC_LONG>(off));
    CC_SHA256_Update(&ctx, ramWords, static_cast<CC_LONG>(ramWordCount * sizeof(uint32_t)));
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);

    static const char* HEX = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) {
        out[2 * i]     = HEX[digest[i] >> 4];
        out[2 * i + 1] = HEX[digest[i] & 0xF];
    }
    return out;
}

static std::string toJsonLine(id obj, bool pretty = false) {
    NSError* err = nil;
    NSJSONWritingOptions opts = pretty ? (NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys) : 0;
    NSData* d = [NSJSONSerialization dataWithJSONObject:obj options:opts error:&err];
    if (!d) return "{\"ok\":false,\"error\":\"json_serialize_failed\"}";
    return std::string(reinterpret_cast<const char*>(d.bytes), d.length);
}

static A0Rv32GpuConfig buildA0Config(const LoadedA0Schedule& sc, const Rv32GpuConfig& baseCfg) {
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
    c.core_structural_evals_per_cycle = baseCfg.core_structural_evals_per_cycle;
    c.core_relax_evals_per_cycle      = baseCfg.core_relax_evals_per_cycle;
    c.evals_per_word_read             = baseCfg.evals_per_word_read;
    c.pad0                            = 0u;
    return c;
}

static uint32_t clampTgSizeSimd32(uint32_t requested, uint32_t maxThreads) {
    uint32_t capped = std::min(requested, maxThreads);
    uint32_t aligned = (capped / 32u) * 32u;
    return std::max(32u, aligned);
}

// ============================================================================
// Shared Compiled Metal Context (Single Compile + Single GPU Table Upload!)
// ============================================================================
struct MetalA0SharedContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // R04 helper & baseline pipelines
    id<MTLComputePipelineState> pInitPageTable = nil;
    id<MTLComputePipelineState> pClearPoolH = nil;
    id<MTLComputePipelineState> pClearPoolD = nil;
    id<MTLComputePipelineState> pAllocPages = nil;
    id<MTLComputePipelineState> pBulkEncodeH = nil;
    id<MTLComputePipelineState> pBulkEncodeD = nil;
    id<MTLComputePipelineState> pWriteBytesH = nil;
    id<MTLComputePipelineState> pWriteBytesD = nil;
    id<MTLComputePipelineState> pResetH = nil;
    id<MTLComputePipelineState> pResetD = nil;
    id<MTLComputePipelineState> pStepBaselineH = nil;
    id<MTLComputePipelineState> pStepBaselineD = nil;
    id<MTLComputePipelineState> pExportSnapH = nil;
    id<MTLComputePipelineState> pExportSnapD = nil;
    id<MTLComputePipelineState> pExportRamH = nil;
    id<MTLComputePipelineState> pExportRamD = nil;

    // A0 contracted pipelines
    id<MTLComputePipelineState> pStepA0Lut5H = nil;
    id<MTLComputePipelineState> pStepA0Lut5D = nil;
    id<MTLComputePipelineState> pStepPopA0Lut5H = nil;

    // Host copies of static configs & schedules
    Rv32GpuConfig baseCfg = {};
    A0Rv32GpuConfig baseA0Cfg = {};
    PassHParams hp = {};
    PassDConstants dc = {};
    LoadedA0Schedule a0Lut5;

    uint32_t coreJunctions = 41667u;
    uint64_t ramLogicalJunctions = 671088512ull;

    // Shared immutable GPU buffers (geometry, R04 IR, A0 LUT5 schedule)
    id<MTLBuffer> bHp = nil;
    id<MTLBuffer> bDc = nil;
    id<MTLBuffer> bHTabTh = nil;
    id<MTLBuffer> bHTabPsi = nil;
    id<MTLBuffer> bDTabTh = nil;
    id<MTLBuffer> bDTabPsi = nil;
    id<MTLBuffer> bDSigPsi = nil;
    id<MTLBuffer> bDSigLam = nil;

    id<MTLBuffer> bGatesFetch = nil;
    id<MTLBuffer> bLevelsFetch = nil;
    id<MTLBuffer> bGatesPre = nil;
    id<MTLBuffer> bLevelsPre = nil;
    id<MTLBuffer> bGatesPost = nil;
    id<MTLBuffer> bLevelsPost = nil;
    id<MTLBuffer> bLatches = nil;

    id<MTLBuffer> bA0LutsFetch = nil;
    id<MTLBuffer> bA0LevelsFetch = nil;
    id<MTLBuffer> bA0EpochsFetch = nil;
    id<MTLBuffer> bA0LutsPre = nil;
    id<MTLBuffer> bA0LevelsPre = nil;
    id<MTLBuffer> bA0EpochsPre = nil;
    id<MTLBuffer> bA0LutsPost = nil;
    id<MTLBuffer> bA0LevelsPost = nil;
    id<MTLBuffer> bA0EpochsPost = nil;
    id<MTLBuffer> bA0LatchDInRefs = nil;

    double loadIrAndGeometryMs = 0.0;
    double loadA0ScheduleMs = 0.0;
    double metalCompileMs = 0.0;
    double uploadTablesMs = 0.0;

    id<MTLBuffer> uploadPrivate(const void* data, size_t len) const {
        id<MTLBuffer> stage = [device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        id<MTLBuffer> priv  = [device newBufferWithLength:len options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:len];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return priv;
    }

    id<MTLComputePipelineState> makePipe(const char* name) const {
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel function: ") + name);
        }
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            throw std::runtime_error(std::string("Pipeline creation failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        return p;
    }

    void init(id<MTLDevice> dev, const std::string& runtimeDir, const std::string& laneDir, uint32_t defaultPoolPages) {
        device = dev;
        queue = [device newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }

        // 1. Load canonical RV32 IR & R02 geometry tables (R04 template)
        const double tIr0 = nowMs();
        std::string irDir = runtimeDir + "/fixtures/rv32-ir";
        NSDictionary* manifest = readJsonDict(irDir + "/manifest.json");
        NSDictionary* levelsJson = readJsonDict(irDir + "/levels.json");

        NSDictionary* counts = manifest[@"counts"];
        NSDictionary* ext    = manifest[@"external_wires"];
        NSDictionary* bus    = manifest[@"bus_io"];
        NSDictionary* mem    = manifest[@"memory"];
        NSDictionary* arch   = manifest[@"arch_state"];

        baseCfg = {};
        baseCfg.total_signals       = [counts[@"total_signals"] unsignedIntValue];
        baseCfg.total_latches       = [counts[@"total_latches"] unsignedIntValue];
        baseCfg.latch_words         = (baseCfg.total_latches + 31u) / 32u;
        baseCfg.ram_addr_bits       = [mem[@"ram_addr_bits"] unsignedIntValue];
        baseCfg.ram_words           = [mem[@"ram_words"] unsignedIntValue];
        baseCfg.ram_bytes           = [mem[@"ram_bytes"] unsignedIntValue];
        baseCfg.num_guest_pages     = baseCfg.ram_words >> RV32_PAGE_SHIFT;
        baseCfg.pool_capacity_pages = std::min(defaultPoolPages, baseCfg.num_guest_pages);
        baseCfg.erasure_mode        = 0u;
        coreJunctions               = [counts[@"total_core_junctions"] unsignedIntValue];
        ramLogicalJunctions         = [mem[@"total_ram_junctions"] unsignedLongLongValue];

        baseCfg.ext_const0      = [ext[@"const0"] unsignedIntValue];
        baseCfg.ext_const1      = [ext[@"const1"] unsignedIntValue];
        baseCfg.ext_phi1        = [ext[@"phi1"] unsignedIntValue];
        baseCfg.ext_phi2        = [ext[@"phi2"] unsignedIntValue];
        baseCfg.ext_instr_base  = [ext[@"instr_base"] unsignedIntValue];
        baseCfg.ext_mem_in_base = [ext[@"mem_in_base"] unsignedIntValue];
        baseCfg.ext_meip        = [ext[@"meip"] unsignedIntValue];

        baseCfg.bus_need_fetch       = [bus[@"need_fetch"] unsignedIntValue];
        baseCfg.bus_mem_read_ram     = [bus[@"mem_read_ram"] unsignedIntValue];
        baseCfg.bus_mem_read_uart    = [bus[@"mem_read_uart"] unsignedIntValue];
        baseCfg.bus_mem_write_ram    = [bus[@"mem_write_ram"] unsignedIntValue];
        baseCfg.bus_mem_write_uart   = [bus[@"mem_write_uart"] unsignedIntValue];
        baseCfg.bus_mem_write_syscon = [bus[@"mem_write_syscon"] unsignedIntValue];
        baseCfg.bus_mem_size0        = [bus[@"mem_size"][0] unsignedIntValue];
        baseCfg.bus_mem_size1        = [bus[@"mem_size"][1] unsignedIntValue];
        baseCfg.bus_m_active         = [bus[@"m_active"] unsignedIntValue];
        for (int i = 0; i < 32; i++) {
            baseCfg.bus_mem_addr[i]  = [bus[@"mem_addr"][i] unsignedIntValue];
            baseCfg.bus_mem_wdata[i] = [bus[@"mem_wdata"][i] unsignedIntValue];
        }

        baseCfg.pc_latch_offset      = [arch[@"pc"][@"latch_offset"] unsignedIntValue];
        baseCfg.regs_latch_offset    = [arch[@"regs"][@"latch_offset"] unsignedIntValue];
        baseCfg.priv_latch_offset    = [arch[@"priv"][@"latch_offset"] unsignedIntValue];
        baseCfg.wfi_latch_offset     = [arch[@"wfi"][@"latch_offset"] unsignedIntValue];
        baseCfg.mstatus_mie_off      = [arch[@"mstatus"][@"mie"][@"latch_offset"] unsignedIntValue];
        baseCfg.mstatus_mpie_off     = [arch[@"mstatus"][@"mpie"][@"latch_offset"] unsignedIntValue];
        baseCfg.mstatus_mpp_off      = [arch[@"mstatus"][@"mpp"][@"latch_offset"] unsignedIntValue];
        baseCfg.mie_msie_off         = [arch[@"mie"][@"msie"][@"latch_offset"] unsignedIntValue];
        baseCfg.mie_mtie_off         = [arch[@"mie"][@"mtie"][@"latch_offset"] unsignedIntValue];
        baseCfg.mie_meie_off         = [arch[@"mie"][@"meie"][@"latch_offset"] unsignedIntValue];
        baseCfg.mtvec_base_off       = [arch[@"mtvec"][@"base"][@"latch_offset"] unsignedIntValue];
        baseCfg.mtvec_base_width     = [arch[@"mtvec"][@"base"][@"width"] unsignedIntValue];
        baseCfg.mtvec_mode_off       = [arch[@"mtvec"][@"mode"][@"latch_offset"] unsignedIntValue];
        baseCfg.mcounteren_off       = [arch[@"mcounteren"][@"latch_offset"] unsignedIntValue];
        baseCfg.mcounteren_width     = [arch[@"mcounteren"][@"width"] unsignedIntValue];
        baseCfg.mcountinhibit_cy_off = [arch[@"mcountinhibit"][@"cy"][@"latch_offset"] unsignedIntValue];
        baseCfg.mcountinhibit_ir_off = [arch[@"mcountinhibit"][@"ir"][@"latch_offset"] unsignedIntValue];
        baseCfg.mscratch_off         = [arch[@"mscratch"][@"latch_offset"] unsignedIntValue];
        baseCfg.mepc_off             = [arch[@"mepc"][@"latch_offset"] unsignedIntValue];
        baseCfg.mepc_width           = [arch[@"mepc"][@"width"] unsignedIntValue];
        baseCfg.mcause_off           = [arch[@"mcause"][@"latch_offset"] unsignedIntValue];
        baseCfg.mtval_off            = [arch[@"mtval"][@"latch_offset"] unsignedIntValue];
        baseCfg.mcycle_off           = [arch[@"mcycle"][@"latch_offset"] unsignedIntValue];
        baseCfg.minstret_off         = [arch[@"minstret"][@"latch_offset"] unsignedIntValue];
        baseCfg.mtime_off            = [arch[@"mtime"][@"latch_offset"] unsignedIntValue];
        baseCfg.mtimecmp_off         = [arch[@"mtimecmp"][@"latch_offset"] unsignedIntValue];
        baseCfg.msip_off             = [arch[@"msip"][@"latch_offset"] unsignedIntValue];
        baseCfg.lr_valid_off         = [arch[@"lr_valid"][@"latch_offset"] unsignedIntValue];
        baseCfg.lr_addr_off          = [arch[@"lr_addr"][@"latch_offset"] unsignedIntValue];
        baseCfg.lr_addr_width        = [arch[@"lr_addr"][@"width"] unsignedIntValue];

        baseCfg.core_structural_evals_per_cycle = [counts[@"core_structural_evals_per_cycle"] unsignedIntValue];
        baseCfg.core_relax_evals_per_cycle      = [counts[@"core_relax_evals_per_cycle"] unsignedIntValue];
        baseCfg.evals_per_word_read             = [mem[@"evals_per_word_read"] unsignedIntValue];

        auto loadGates = [&](const std::string& binName) {
            auto raw = readBinFile(irDir + "/" + binName);
            size_t n = raw.size() / 6;
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw.data());
            std::vector<GateEntry> out(n);
            for (size_t i = 0; i < n; i++) {
                out[i] = { u16[i * 3 + 0], u16[i * 3 + 1], u16[i * 3 + 2], 0u };
            }
            return out;
        };
        auto loadLevels = [&](NSString* key) {
            NSArray* arr = levelsJson[key][@"levels"];
            std::vector<LevelSlice> out;
            out.reserve(arr.count);
            for (NSArray* pair in arr) {
                out.push_back({ [pair[0] unsignedIntValue], [pair[1] unsignedIntValue] });
            }
            return out;
        };

        auto gFetch = loadGates("gates_fetch.bin");
        auto gPre   = loadGates("gates_pre.bin");
        auto gPost  = loadGates("gates_post.bin");
        auto lFetch = loadLevels(@"comb_fetch");
        auto lPre   = loadLevels(@"comb_pre");
        auto lPost  = loadLevels(@"comb_post");

        baseCfg.num_levels_fetch = static_cast<uint32_t>(lFetch.size());
        baseCfg.num_levels_pre   = static_cast<uint32_t>(lPre.size());
        baseCfg.num_levels_post  = static_cast<uint32_t>(lPost.size());

        auto lRaw = readBinFile(irDir + "/latches.bin");
        size_t nLatches = lRaw.size() / 20;
        const uint16_t* lu16 = reinterpret_cast<const uint16_t*>(lRaw.data());
        std::vector<LatchEntry> latches(nLatches);
        for (size_t i = 0; i < nLatches; i++) {
            latches[i] = {
                lu16[i * 10 + 0], lu16[i * 10 + 1], lu16[i * 10 + 2], lu16[i * 10 + 3],
                lu16[i * 10 + 4], lu16[i * 10 + 5], lu16[i * 10 + 6], lu16[i * 10 + 7],
                lu16[i * 10 + 8], lu16[i * 10 + 9], 0u, 0u
            };
        }

        // Lossless R04 wire-index compaction (32,010 active wires <= 32,016 TG SRAM cap)
        std::vector<int32_t> wireMap(baseCfg.total_signals, -1);
        uint32_t nextCompact = 0;
        auto remap = [&](uint32_t oldW) -> uint16_t {
            if (wireMap[oldW] < 0) wireMap[oldW] = static_cast<int32_t>(nextCompact++);
            return static_cast<uint16_t>(wireMap[oldW]);
        };
        uint32_t extCount = [ext[@"count"] unsignedIntValue];
        for (uint32_t i = 0; i < extCount; i++) {
            wireMap[i] = static_cast<int32_t>(nextCompact++);
        }
        baseCfg.bus_need_fetch       = remap(baseCfg.bus_need_fetch);
        baseCfg.bus_mem_read_ram     = remap(baseCfg.bus_mem_read_ram);
        baseCfg.bus_mem_read_uart    = remap(baseCfg.bus_mem_read_uart);
        baseCfg.bus_mem_write_ram    = remap(baseCfg.bus_mem_write_ram);
        baseCfg.bus_mem_write_uart   = remap(baseCfg.bus_mem_write_uart);
        baseCfg.bus_mem_write_syscon = remap(baseCfg.bus_mem_write_syscon);
        baseCfg.bus_mem_size0        = remap(baseCfg.bus_mem_size0);
        baseCfg.bus_mem_size1        = remap(baseCfg.bus_mem_size1);
        baseCfg.bus_m_active         = remap(baseCfg.bus_m_active);
        for (int i = 0; i < 32; i++) {
            baseCfg.bus_mem_addr[i]  = remap(baseCfg.bus_mem_addr[i]);
            baseCfg.bus_mem_wdata[i] = remap(baseCfg.bus_mem_wdata[i]);
        }
        for (auto& g : gFetch) { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
        for (auto& g : gPre)   { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
        for (auto& g : gPost)  { g.dst = remap(g.dst); g.a = remap(g.a); g.b = remap(g.b); }
        for (auto& L : latches) {
            L.q    = remap(L.q);
            L.qb   = remap(L.qb);
            L.d_in = remap(L.d_in);
        }
        if (nextCompact > 32016u) {
            throw std::runtime_error("Compact baseline wire count exceeds 32016 SRAM cap");
        }
        baseCfg.total_signals = nextCompact;

        // Load staged R02 geometry tables (Pass H + Pass D)
        std::string geomDir = runtimeDir + "/fixtures/geometry";
        NSDictionary* tMan = readJsonDict(geomDir + "/tables_manifest.json");
        NSDictionary* ph = tMan[@"pass_h"];
        hp = {};
        for (int i = 0; i < 5; i++) hp.poly_om[i] = [ph[@"poly_om"][i] floatValue];
        for (int i = 0; i < 2; i++) hp.r_params[i] = [ph[@"r_params"][i] floatValue];
        for (int i = 0; i < 10; i++) hp.scales[i] = [ph[@"scales"][i] floatValue];
        for (int i = 0; i < 12; i++) {
            hp.v_xring[i] = [ph[@"v_xring"][i] floatValue];
            hp.v_yring[i] = [ph[@"v_yring"][i] floatValue];
        }
        hp.N = 1u;
        hp.n_cycles = 1u;
        hp.Bp = 18u;
        hp.Bl = 20u;
        hp.Ks = 32768u;
        hp.use_vessel = 1u;

        NSDictionary* pd = tMan[@"pass_d"];
        dc = {};
        for (int i = 0; i < 5; i++) {
            dc.shell_a[i]      = [pd[@"shell_a"][i] floatValue];
            dc.shell_inv_a[i]  = [pd[@"shell_inv_a"][i] floatValue];
            dc.shell_om_tdt[i] = [pd[@"shell_om_tdt"][i] floatValue];
        }
        for (int i = 0; i < 12; i++) {
            dc.vessel_cos[i] = [pd[@"vessel_cos"][i] floatValue];
            dc.vessel_sin[i] = [pd[@"vessel_sin"][i] floatValue];
        }

        auto hTh  = readBinFile(geomDir + "/pass_h_tab_th.bin");
        auto hPsi = readBinFile(geomDir + "/pass_h_tab_psi.bin");
        auto dTh  = readBinFile(geomDir + "/pass_d_tab_th_f2.bin");
        auto dPsi = readBinFile(geomDir + "/pass_d_tab_psi_t_f2.bin");
        auto dSP  = readBinFile(geomDir + "/pass_d_sig_psi.bin");
        auto dSL  = readBinFile(geomDir + "/pass_d_sig_lam.bin");
        loadIrAndGeometryMs = nowMs() - tIr0;

        // 2. Load compiled A0 LUT5 binary schedule
        const double tA0 = nowMs();
        std::string a0BinPath = laneDir + "/artifacts/a0_lut5_schedule.bin";
        if (!fileExists(a0BinPath)) {
            a0BinPath = runtimeDir + "/fixtures/a0-schedule/a0_lut5_schedule.bin";
        }
        a0Lut5 = load_a0_schedule_binary(a0BinPath);
        if (!a0Lut5.is_lut5) {
            throw std::runtime_error("Expected A0L5 schedule binary at: " + a0BinPath);
        }
        if (a0Lut5.total_compact_wires > A0_LUT5_SRAM_CAP) {
            throw std::runtime_error("A0 LUT5 compact wire count exceeds 9216 SRAM cap");
        }
        baseA0Cfg = buildA0Config(a0Lut5, baseCfg);
        loadA0ScheduleMs = nowMs() - tA0;

        // 3. Compile combined R02 + R04 + A0 Metal shaders ONCE
        const double tComp0 = nowMs();
        std::string metalDir = runtimeDir + "/kernels/metal";
        std::string passD = readTextFile(metalDir + "/pass_d.metal");
        std::string fibInc = readTextFile(metalDir + "/fib200_a10.metal.inc");
        const std::string incNeedle = "#include \"fib200_a10.metal.inc\"";
        size_t pos = passD.find(incNeedle);
        if (pos != std::string::npos) {
            passD.replace(pos, incNeedle.size(), fibInc);
        }
        std::string passGH  = readTextFile(metalDir + "/pass_gh.metal");
        std::string rv32Src = readTextFile(metalDir + "/rv32_particle_metal.metal");

        std::string a0MetalPath = laneDir + "/kernels/metal/rv32_particle_metal_a0.metal";
        if (!fileExists(a0MetalPath)) {
            a0MetalPath = metalDir + "/rv32_particle_metal_a0.metal";
        }
        std::string a0Src = readTextFile(a0MetalPath);

        std::string combined = passD + "\n// --- STAGED PASS G/H ---\n" + passGH +
                               "\n// --- RV32 PARTICLE GPU ---\n" + rv32Src +
                               "\n// --- A0 CONTRACTED OVERLAY ---\n" + a0Src;

        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        NSError* err = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:combined.c_str()]
                                       options:opts
                                         error:&err];
        if (!library) {
            throw std::runtime_error(std::string("Metal shader compile failed: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }

        pInitPageTable  = makePipe("rv32_gpu_init_page_table");
        pClearPoolH     = makePipe("rv32_gpu_clear_pool_steps_h");
        pClearPoolD     = makePipe("rv32_gpu_clear_pool_steps_d");
        pAllocPages     = makePipe("rv32_gpu_alloc_pages");
        pBulkEncodeH    = makePipe("rv32_gpu_bulk_encode_words_h");
        pBulkEncodeD    = makePipe("rv32_gpu_bulk_encode_words_d");
        pWriteBytesH    = makePipe("rv32_gpu_write_bytes_h");
        pWriteBytesD    = makePipe("rv32_gpu_write_bytes_d");
        pResetH         = makePipe("rv32_gpu_reset_cold_h");
        pResetD         = makePipe("rv32_gpu_reset_cold_d");
        pStepBaselineH  = makePipe("rv32_gpu_step_fused_h");
        pStepBaselineD  = makePipe("rv32_gpu_step_fused_d");
        pExportSnapH    = makePipe("rv32_gpu_export_snapshot_h");
        pExportSnapD    = makePipe("rv32_gpu_export_snapshot_d");
        pExportRamH     = makePipe("rv32_gpu_export_ram_h");
        pExportRamD     = makePipe("rv32_gpu_export_ram_d");
        pStepA0Lut5H    = makePipe("rv32_gpu_step_fused_a0_lut5_h");
        pStepA0Lut5D    = makePipe("rv32_gpu_step_fused_a0_lut5_d");
        pStepPopA0Lut5H = makePipe("rv32_gpu_step_population_a0_lut5_h");
        metalCompileMs  = nowMs() - tComp0;

        // 4. Upload read-only tables into GPU-private memory
        const double tUp0 = nowMs();
        bHp = [device newBufferWithBytes:&hp length:sizeof(hp) options:MTLResourceStorageModeShared];
        bDc = [device newBufferWithBytes:&dc length:sizeof(dc) options:MTLResourceStorageModeShared];

        bHTabTh  = uploadPrivate(hTh.data(), hTh.size());
        bHTabPsi = uploadPrivate(hPsi.data(), hPsi.size());
        bDTabTh  = uploadPrivate(dTh.data(), dTh.size());
        bDTabPsi = uploadPrivate(dPsi.data(), dPsi.size());
        bDSigPsi = uploadPrivate(dSP.data(), dSP.size());
        bDSigLam = uploadPrivate(dSL.data(), dSL.size());

        bGatesFetch  = uploadPrivate(gFetch.data(), gFetch.size() * sizeof(GateEntry));
        bLevelsFetch = uploadPrivate(lFetch.data(), lFetch.size() * sizeof(LevelSlice));
        bGatesPre    = uploadPrivate(gPre.data(), gPre.size() * sizeof(GateEntry));
        bLevelsPre   = uploadPrivate(lPre.data(), lPre.size() * sizeof(LevelSlice));
        bGatesPost   = uploadPrivate(gPost.data(), gPost.size() * sizeof(GateEntry));
        bLevelsPost  = uploadPrivate(lPost.data(), lPost.size() * sizeof(LevelSlice));
        bLatches     = uploadPrivate(latches.data(), latches.size() * sizeof(LatchEntry));

        bA0LutsFetch    = uploadPrivate(a0Lut5.lut5_fetch.data(), a0Lut5.lut5_fetch.size() * sizeof(A0Lut5Entry));
        bA0LevelsFetch  = uploadPrivate(a0Lut5.levels_fetch.data(), a0Lut5.levels_fetch.size() * sizeof(A0LevelSlice));
        bA0EpochsFetch  = uploadPrivate(a0Lut5.epochs_fetch.data(), a0Lut5.epochs_fetch.size() * sizeof(A0EpochSlice));
        bA0LutsPre      = uploadPrivate(a0Lut5.lut5_pre.data(), a0Lut5.lut5_pre.size() * sizeof(A0Lut5Entry));
        bA0LevelsPre    = uploadPrivate(a0Lut5.levels_pre.data(), a0Lut5.levels_pre.size() * sizeof(A0LevelSlice));
        bA0EpochsPre    = uploadPrivate(a0Lut5.epochs_pre.data(), a0Lut5.epochs_pre.size() * sizeof(A0EpochSlice));
        bA0LutsPost     = uploadPrivate(a0Lut5.lut5_post.data(), a0Lut5.lut5_post.size() * sizeof(A0Lut5Entry));
        bA0LevelsPost   = uploadPrivate(a0Lut5.levels_post.data(), a0Lut5.levels_post.size() * sizeof(A0LevelSlice));
        bA0EpochsPost   = uploadPrivate(a0Lut5.epochs_post.data(), a0Lut5.epochs_post.size() * sizeof(A0EpochSlice));
        bA0LatchDInRefs = uploadPrivate(a0Lut5.latch_d_in_refs.data(), a0Lut5.latch_d_in_refs.size() * sizeof(uint16_t));
        uploadTablesMs  = nowMs() - tUp0;
    }

    uint64_t baselineIrTableBytes() const {
        return bGatesFetch.length + bLevelsFetch.length + bGatesPre.length +
               bLevelsPre.length + bGatesPost.length + bLevelsPost.length + bLatches.length;
    }

    uint64_t a0ScheduleTableBytes() const {
        return bA0LutsFetch.length + bA0LevelsFetch.length + bA0EpochsFetch.length +
               bA0LutsPre.length + bA0LevelsPre.length + bA0EpochsPre.length +
               bA0LutsPost.length + bA0LevelsPost.length + bA0EpochsPost.length +
               bA0LatchDInRefs.length;
    }
};

// ============================================================================
// Single-Machine Metal RV32 Engine (Supports Baseline 503-Bar & A0 LUT5 35-Bar)
// ============================================================================
struct TimingBreakdown {
    double compileMs = 0.0;
    double loadMs = 0.0;
    double resetMs = 0.0;
    double hostWallExecMs = 0.0;
    double gpuKernelExecMs = 0.0;
    double hostOrchestrationMs = 0.0;
    uint64_t commandBuffersSubmitted = 0;
    uint64_t computeDispatches = 0;
};

class MetalRv32A0Engine {
public:
    enum class CodecFamily { PassH, PassD };
    enum class ScheduleMode { Baseline503, A0Lut5_35 };

    const MetalA0SharedContext* ctx = nullptr;
    CodecFamily codec = CodecFamily::PassH;
    ScheduleMode schedule = ScheduleMode::A0Lut5_35;
    uint32_t tgSize = 256u;
    uint32_t poolCapacityPages = 1536u;

    Rv32GpuConfig cfg = {};
    A0Rv32GpuConfig a0Cfg = {};
    uint64_t ramLogicalJunctions = 671088512ull;

    // Per-engine config buffers
    id<MTLBuffer> bCfg = nil;
    id<MTLBuffer> bA0Cfg = nil;

    // GPU-private authoritative machine state buffers (CPU cannot dereference!)
    id<MTLBuffer> bSig = nil;
    id<MTLBuffer> bCoreCoordsH = nil;
    id<MTLBuffer> bCoreCoordsD = nil;
    id<MTLBuffer> bPageTable = nil;
    id<MTLBuffer> bDirtyPages = nil;
    id<MTLBuffer> bRamPoolH = nil;
    id<MTLBuffer> bRamPoolD = nil;

    // Shared control / IO / read-only projection buffers
    id<MTLBuffer> bState = nil;
    id<MTLBuffer> bUartRx = nil;
    id<MTLBuffer> bUartTx = nil;
    id<MTLBuffer> bSnapOut = nil;
    id<MTLBuffer> bDenseRamOut = nil;

    std::vector<uint8_t> loadedImage;
    std::vector<uint8_t> loadedDtb;
    uint32_t entryPc = RV32_RAM_BASE;
    uint32_t dtbPa = 0u;
    std::vector<uint8_t> hostUartTxAccum;
    std::string uartPromptTail;
    bool promptReachedInRun = false;

    TimingBreakdown timing;

    void init(const MetalA0SharedContext* sharedCtx, CodecFamily codecFam, ScheduleMode schedMode,
              uint32_t reqTgSize, uint32_t poolPages) {
        ctx = sharedCtx;
        codec = codecFam;
        schedule = schedMode;
        cfg = ctx->baseCfg;
        poolCapacityPages = std::min(poolPages, cfg.num_guest_pages);
        cfg.pool_capacity_pages = poolCapacityPages;
        a0Cfg = ctx->baseA0Cfg;
        a0Cfg.pool_capacity_pages = poolCapacityPages;
        ramLogicalJunctions = ctx->ramLogicalJunctions;
        timing.compileMs = ctx->metalCompileMs;

        id<MTLComputePipelineState> stepPipe = activeStepPipeline();
        tgSize = clampTgSizeSimd32(reqTgSize, static_cast<uint32_t>(stepPipe.maxTotalThreadsPerThreadgroup));

        bCfg   = [ctx->device newBufferWithBytes:&cfg length:sizeof(cfg) options:MTLResourceStorageModeShared];
        bA0Cfg = [ctx->device newBufferWithBytes:&a0Cfg length:sizeof(a0Cfg) options:MTLResourceStorageModeShared];

        bSig        = [ctx->device newBufferWithLength:cfg.total_signals options:MTLResourceStorageModePrivate];
        bPageTable  = [ctx->device newBufferWithLength:cfg.num_guest_pages * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        bDirtyPages = [ctx->device newBufferWithLength:cfg.num_guest_pages options:MTLResourceStorageModePrivate];

        size_t poolWords = static_cast<size_t>(cfg.pool_capacity_pages) * RV32_PAGE_WORDS;
        if (codec == CodecFamily::PassH) {
            bCoreCoordsH = [ctx->device newBufferWithLength:cfg.latch_words * sizeof(ParticleWordH) options:MTLResourceStorageModePrivate];
            bRamPoolH    = [ctx->device newBufferWithLength:poolWords * sizeof(ParticleWordH) options:MTLResourceStorageModePrivate];
        } else {
            bCoreCoordsD = [ctx->device newBufferWithLength:cfg.latch_words * sizeof(ParticleWordD) options:MTLResourceStorageModePrivate];
            bRamPoolD    = [ctx->device newBufferWithLength:poolWords * sizeof(ParticleWordD) options:MTLResourceStorageModePrivate];
        }

        bState       = [ctx->device newBufferWithLength:sizeof(Rv32GpuState) options:MTLResourceStorageModeShared];
        bUartRx      = [ctx->device newBufferWithLength:RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bUartTx      = [ctx->device newBufferWithLength:RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bSnapOut     = [ctx->device newBufferWithLength:sizeof(Rv32ArchSnapshotGpu) options:MTLResourceStorageModeShared];
        bDenseRamOut = [ctx->device newBufferWithLength:static_cast<size_t>(cfg.ram_words) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        std::memset(bState.contents, 0, sizeof(Rv32GpuState));
        reinterpret_cast<Rv32GpuState*>(bState.contents)->step_counter = 1u;

        clearGpuMemoryPages();
    }

    void setScheduleMode(ScheduleMode schedMode, uint32_t reqTgSize) {
        schedule = schedMode;
        id<MTLComputePipelineState> stepPipe = activeStepPipeline();
        tgSize = clampTgSizeSimd32(reqTgSize, static_cast<uint32_t>(stepPipe.maxTotalThreadsPerThreadgroup));
    }

    id<MTLComputePipelineState> activeStepPipeline() const {
        if (schedule == ScheduleMode::A0Lut5_35) {
            return (codec == CodecFamily::PassH) ? ctx->pStepA0Lut5H : ctx->pStepA0Lut5D;
        }
        return (codec == CodecFamily::PassH) ? ctx->pStepBaselineH : ctx->pStepBaselineD;
    }

    void syncConfigsToGpu() {
        a0Cfg.ram_addr_bits       = cfg.ram_addr_bits;
        a0Cfg.ram_words           = cfg.ram_words;
        a0Cfg.ram_bytes           = cfg.ram_bytes;
        a0Cfg.num_guest_pages     = cfg.num_guest_pages;
        a0Cfg.pool_capacity_pages = cfg.pool_capacity_pages;
        a0Cfg.erasure_mode        = cfg.erasure_mode;
        std::memcpy(bCfg.contents, &cfg, sizeof(cfg));
        std::memcpy(bA0Cfg.contents, &a0Cfg, sizeof(a0Cfg));
    }

    void clearGpuMemoryPages() {
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        st->allocated_pages = 0u;
        st->dirty_pages = 0u;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:ctx->pInitPageTable];
        [enc setBuffer:bCfg offset:0 atIndex:0];
        [enc setBuffer:bPageTable offset:0 atIndex:1];
        [enc setBuffer:bDirtyPages offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cfg.num_guest_pages, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t totalPoolWords = cfg.pool_capacity_pages * RV32_PAGE_WORDS;
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:ctx->pClearPoolH];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:bRamPoolH offset:0 atIndex:1];
        } else {
            [enc setComputePipelineState:ctx->pClearPoolD];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:bRamPoolD offset:0 atIndex:1];
        }
        [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    void loadKernel(const std::vector<uint8_t>& image, const std::vector<uint8_t>& dtb) {
        const double t0 = nowMs();
        loadedImage = image;
        loadedDtb = dtb;
        uint32_t dtbPtr = ((cfg.ram_bytes - static_cast<uint32_t>(dtb.size()) - 256u) & ~15u);
        entryPc = RV32_RAM_BASE;
        dtbPa = RV32_RAM_BASE + dtbPtr;
        timing.loadMs = nowMs() - t0;
    }

    void growPoolCapacity(uint32_t newPoolPages) {
        uint32_t targetPages = std::min(std::max(newPoolPages, cfg.pool_capacity_pages), cfg.num_guest_pages);
        if (targetPages <= cfg.pool_capacity_pages) return;
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        uint32_t oldAllocatedPages = st->allocated_pages;
        uint32_t totalPoolWords = targetPages * RV32_PAGE_WORDS;

        if (codec == CodecFamily::PassH) {
            id<MTLBuffer> nextPool = [ctx->device newBufferWithLength:static_cast<size_t>(totalPoolWords) * sizeof(ParticleWordH)
                                                              options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->pClearPoolH];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:nextPool offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (oldAllocatedPages > 0u) {
                size_t copyBytes = static_cast<size_t>(oldAllocatedPages) * RV32_PAGE_WORDS * sizeof(ParticleWordH);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:bRamPoolH sourceOffset:0 toBuffer:nextPool destinationOffset:0 size:copyBytes];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            bRamPoolH = nextPool;
        } else {
            id<MTLBuffer> nextPool = [ctx->device newBufferWithLength:static_cast<size_t>(totalPoolWords) * sizeof(ParticleWordD)
                                                              options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->pClearPoolD];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:nextPool offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (oldAllocatedPages > 0u) {
                size_t copyBytes = static_cast<size_t>(oldAllocatedPages) * RV32_PAGE_WORDS * sizeof(ParticleWordD);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:bRamPoolD sourceOffset:0 toBuffer:nextPool destinationOffset:0 size:copyBytes];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            bRamPoolD = nextPool;
        }

        poolCapacityPages = targetPages;
        cfg.pool_capacity_pages = targetPages;
        syncConfigsToGpu();
    }

    struct GrowRamResult {
        uint32_t oldBytes;
        uint32_t newBytes;
        uint32_t addrBits;
    };

    GrowRamResult growGuestRam(uint32_t newGuestBytes) {
        if (newGuestBytes < cfg.ram_bytes || (newGuestBytes & (newGuestBytes - 1u)) != 0u) {
            return { cfg.ram_bytes, cfg.ram_bytes, cfg.ram_addr_bits };
        }
        uint32_t oldBytes = cfg.ram_bytes;
        if (newGuestBytes == oldBytes) {
            return { oldBytes, oldBytes, cfg.ram_addr_bits };
        }
        uint32_t oldNumPages = cfg.num_guest_pages;
        uint32_t newWords = newGuestBytes >> 2u;
        uint32_t newAddrBits = 0u;
        while ((1u << newAddrBits) < newWords) newAddrBits++;
        uint32_t newNumPages = newWords >> RV32_PAGE_SHIFT;

        cfg.ram_bytes = newGuestBytes;
        cfg.ram_words = newWords;
        cfg.ram_addr_bits = newAddrBits;
        cfg.num_guest_pages = newNumPages;
        ramLogicalJunctions = 32ull * ((1ull << newAddrBits) - 1ull);
        syncConfigsToGpu();

        id<MTLBuffer> nextPageTable = [ctx->device newBufferWithLength:static_cast<size_t>(newNumPages) * sizeof(uint32_t)
                                                               options:MTLResourceStorageModePrivate];
        id<MTLBuffer> nextDirtyPages = [ctx->device newBufferWithLength:newNumPages
                                                                options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pInitPageTable];
        [enc setBuffer:bCfg offset:0 atIndex:0];
        [enc setBuffer:nextPageTable offset:0 atIndex:1];
        [enc setBuffer:nextDirtyPages offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(newNumPages, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:bPageTable sourceOffset:0 toBuffer:nextPageTable destinationOffset:0 size:static_cast<size_t>(oldNumPages) * sizeof(uint32_t)];
        [blit copyFromBuffer:bDirtyPages sourceOffset:0 toBuffer:nextDirtyPages destinationOffset:0 size:oldNumPages];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        bPageTable = nextPageTable;
        bDirtyPages = nextDirtyPages;
        bDenseRamOut = [ctx->device newBufferWithLength:static_cast<size_t>(newWords) * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        return { oldBytes, newGuestBytes, newAddrBits };
    }

    void bulkLoadImageBytesToGpu(uint32_t ofs, const std::vector<uint8_t>& data) {
        if (data.empty()) return;
        if ((ofs & 3u) == 0u && (data.size() & 3u) == 0u) {
            uint32_t baseWord = ofs >> 2u;
            uint32_t numWords = static_cast<uint32_t>(data.size() >> 2u);
            const uint32_t* words = reinterpret_cast<const uint32_t*>(data.data());

            std::vector<uint32_t> pagesToAlloc;
            uint32_t lastPage = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < numWords; i++) {
                if (words[i] != 0u) {
                    uint32_t pidx = (baseWord + i) >> RV32_PAGE_SHIFT;
                    if (pidx != lastPage) {
                        pagesToAlloc.push_back(pidx);
                        lastPage = pidx;
                    }
                }
            }
            if (pagesToAlloc.empty()) return;

            auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
            if (st->allocated_pages + pagesToAlloc.size() > cfg.pool_capacity_pages) {
                growPoolCapacity(static_cast<uint32_t>(st->allocated_pages + pagesToAlloc.size() + 256u));
            }
            uint32_t baseStep = st->step_counter;
            st->step_counter += numWords;

            id<MTLBuffer> bPageList = [ctx->device newBufferWithBytes:pagesToAlloc.data()
                                                               length:pagesToAlloc.size() * sizeof(uint32_t)
                                                              options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSrcWords = [ctx->device newBufferWithBytes:words
                                                               length:numWords * sizeof(uint32_t)
                                                              options:MTLResourceStorageModeShared];

            AllocPagesParams ap = { static_cast<uint32_t>(pagesToAlloc.size()), 1u };
            BulkLoadParams lp = { baseWord, numWords, baseStep, 0u };

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:ctx->pAllocPages];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            [enc setBuffer:bPageList offset:0 atIndex:2];
            [enc setBuffer:bPageTable offset:0 atIndex:3];
            [enc setBuffer:bDirtyPages offset:0 atIndex:4];
            [enc setBuffer:bState offset:0 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            if (codec == CodecFamily::PassH) {
                [enc setComputePipelineState:ctx->pBulkEncodeH];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:ctx->bHp offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc setBuffer:ctx->bHTabTh offset:0 atIndex:3];
                [enc setBuffer:bSrcWords offset:0 atIndex:4];
                [enc setBuffer:bPageTable offset:0 atIndex:5];
                [enc setBuffer:bRamPoolH offset:0 atIndex:6];
            } else {
                [enc setComputePipelineState:ctx->pBulkEncodeD];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:ctx->bDc offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc setBuffer:ctx->bDTabTh offset:0 atIndex:3];
                [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:4];
                [enc setBuffer:ctx->bDSigLam offset:0 atIndex:5];
                [enc setBuffer:bSrcWords offset:0 atIndex:6];
                [enc setBuffer:bPageTable offset:0 atIndex:7];
                [enc setBuffer:bRamPoolD offset:0 atIndex:8];
            }
            [enc dispatchThreads:MTLSizeMake(numWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        } else {
            writeMemoryBytes(RV32_RAM_BASE + ofs, data.data(), data.size());
        }
    }

    void writeMemoryBytes(uint32_t physAddr, const uint8_t* data, size_t len) {
        if (len == 0) return;
        uint32_t ofs = physAddr - RV32_RAM_BASE;
        id<MTLBuffer> bSrc = [ctx->device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        WriteBytesParams wp = { ofs, static_cast<uint32_t>(len) };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:ctx->pWriteBytesH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc setBuffer:ctx->bHTabTh offset:0 atIndex:3];
            [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:4];
            [enc setBuffer:bSrc offset:0 atIndex:5];
            [enc setBuffer:bPageTable offset:0 atIndex:6];
            [enc setBuffer:bDirtyPages offset:0 atIndex:7];
            [enc setBuffer:bRamPoolH offset:0 atIndex:8];
            [enc setBuffer:bState offset:0 atIndex:9];
        } else {
            [enc setComputePipelineState:ctx->pWriteBytesD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bDc offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc setBuffer:ctx->bDTabTh offset:0 atIndex:3];
            [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:4];
            [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:5];
            [enc setBuffer:ctx->bDSigLam offset:0 atIndex:6];
            [enc setBuffer:bSrc offset:0 atIndex:7];
            [enc setBuffer:bPageTable offset:0 atIndex:8];
            [enc setBuffer:bDirtyPages offset:0 atIndex:9];
            [enc setBuffer:bRamPoolD offset:0 atIndex:10];
            [enc setBuffer:bState offset:0 atIndex:11];
        }
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    static bool hasTrailingShellPrompt(const std::string& s) {
        const char* patterns[2] = { "~ # ", "/ # " };
        for (const char* pat : patterns) {
            constexpr size_t plen = 4u;
            if (s.size() >= plen && s.compare(s.size() - plen, plen, pat) == 0) {
                size_t pos = s.size() - plen;
                if (pos == 0 || s[pos - 1] == '\n' || s[pos - 1] == '\r') return true;
            }
        }
        return false;
    }

    static bool hasRealShellPrompt(const std::string& s) {
        const char* patterns[2] = { "~ # ", "/ # " };
        for (const char* pat : patterns) {
            size_t pos = 0;
            while ((pos = s.find(pat, pos)) != std::string::npos) {
                if (pos == 0 || s[pos - 1] == '\n' || s[pos - 1] == '\r') return true;
                pos += 1;
            }
        }
        return false;
    }

    void resetCold(uint32_t customEntryPc = 0u) {
        const double t0 = nowMs();
        hostUartTxAccum.clear();
        uartPromptTail.clear();
        promptReachedInRun = false;
        timing.hostWallExecMs = 0.0;
        timing.gpuKernelExecMs = 0.0;
        timing.hostOrchestrationMs = 0.0;
        timing.commandBuffersSubmitted = 0;
        timing.computeDispatches = 0;

        bool hasKernel = (!loadedImage.empty() && !loadedDtb.empty());
        if (hasKernel) {
            clearGpuMemoryPages();
            bulkLoadImageBytesToGpu(0u, loadedImage);
            bulkLoadImageBytesToGpu(dtbPa - RV32_RAM_BASE, loadedDtb);
        } else {
            clearGpuMemoryPages();
        }

        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        st->reset_entry_pc = (customEntryPc != 0u) ? customEntryPc : entryPc;
        st->reset_dtb_pa = dtbPa;
        st->has_linux_dtb = hasKernel ? 1u : 0u;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:ctx->pResetH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBuffer:ctx->bHTabTh offset:0 atIndex:2];
            [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:3];
            [enc setBuffer:ctx->bLatches offset:0 atIndex:4];
            [enc setBuffer:bSig offset:0 atIndex:5];
            [enc setBuffer:bCoreCoordsH offset:0 atIndex:6];
            [enc setBuffer:bState offset:0 atIndex:7];
        } else {
            [enc setComputePipelineState:ctx->pResetD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bDc offset:0 atIndex:1];
            [enc setBuffer:ctx->bDTabTh offset:0 atIndex:2];
            [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:3];
            [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:4];
            [enc setBuffer:ctx->bDSigLam offset:0 atIndex:5];
            [enc setBuffer:ctx->bLatches offset:0 atIndex:6];
            [enc setBuffer:bSig offset:0 atIndex:7];
            [enc setBuffer:bCoreCoordsD offset:0 atIndex:8];
            [enc setBuffer:bState offset:0 atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        timing.resetMs = nowMs() - t0;
    }

    void writeUart(const uint8_t* bytes, size_t len) {
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        uint8_t* rx = reinterpret_cast<uint8_t*>(bUartRx.contents);
        for (size_t i = 0; i < len; i++) {
            rx[st->uart_rx_tail % RV32_UART_BUF_CAP] = bytes[i];
            st->uart_rx_tail += 1u;
        }
    }

    struct AdvanceOut {
        uint32_t instructions = 0;
        uint32_t cycles = 0;
        double wallMs = 0.0;
        double gpuMs = 0.0;
        double hostOrchMs = 0.0;
        uint32_t statusCode = 0;
        uint32_t dispatches = 0;
        bool sysconWritten = false;
        uint32_t sysconVal = 0;
        bool promptReached = false;
        std::vector<uint8_t> uartTx;
    };

    AdvanceOut advance(uint32_t maxInstructions, uint32_t maxCycles = 0xFFFFFFFFu,
                       uint32_t batchInsns = 0u, bool stopOnSyscon = false, bool stopAtPrompt = false) {
        AdvanceOut res;
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        uint32_t remInsns = maxInstructions;
        uint32_t remCycs = maxCycles;
        uint32_t chunkSize = (batchInsns == 0u)
            ? (stopAtPrompt ? (maxInstructions <= 256u ? 1u : 64u) : maxInstructions)
            : batchInsns;

        const double tWall0 = nowMs();

        while (remInsns > 0u && remCycs > 0u) {
            uint32_t thisInsns = std::min(remInsns, chunkSize);
            st->max_instructions = thisInsns;
            st->max_cycles = remCycs;
            st->stop_on_syscon = stopOnSyscon ? 1u : 0u;
            st->uart_tx_count = 0u;

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (schedule == ScheduleMode::A0Lut5_35) {
                if (codec == CodecFamily::PassH) {
                    [enc setComputePipelineState:ctx->pStepA0Lut5H];
                    [enc setBuffer:bA0Cfg offset:0 atIndex:0];
                    [enc setBuffer:bCfg offset:0 atIndex:1];
                    [enc setBuffer:ctx->bHp offset:0 atIndex:2];
                    [enc setBuffer:ctx->bHTabTh offset:0 atIndex:3];
                    [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:4];
                    [enc setBuffer:ctx->bA0LutsFetch offset:0 atIndex:5];
                    [enc setBuffer:ctx->bA0LevelsFetch offset:0 atIndex:6];
                    [enc setBuffer:ctx->bA0EpochsFetch offset:0 atIndex:7];
                    [enc setBuffer:ctx->bA0LutsPre offset:0 atIndex:8];
                    [enc setBuffer:ctx->bA0LevelsPre offset:0 atIndex:9];
                    [enc setBuffer:ctx->bA0EpochsPre offset:0 atIndex:10];
                    [enc setBuffer:ctx->bA0LutsPost offset:0 atIndex:11];
                    [enc setBuffer:ctx->bA0LevelsPost offset:0 atIndex:12];
                    [enc setBuffer:ctx->bA0EpochsPost offset:0 atIndex:13];
                    [enc setBuffer:ctx->bA0LatchDInRefs offset:0 atIndex:14];
                    [enc setBuffer:bCoreCoordsH offset:0 atIndex:15];
                    [enc setBuffer:bPageTable offset:0 atIndex:16];
                    [enc setBuffer:bDirtyPages offset:0 atIndex:17];
                    [enc setBuffer:bRamPoolH offset:0 atIndex:18];
                    [enc setBuffer:bUartRx offset:0 atIndex:19];
                    [enc setBuffer:bUartTx offset:0 atIndex:20];
                    [enc setBuffer:bState offset:0 atIndex:21];
                } else {
                    [enc setComputePipelineState:ctx->pStepA0Lut5D];
                    [enc setBuffer:bA0Cfg offset:0 atIndex:0];
                    [enc setBuffer:bCfg offset:0 atIndex:1];
                    [enc setBuffer:ctx->bDc offset:0 atIndex:2];
                    [enc setBuffer:ctx->bDTabTh offset:0 atIndex:3];
                    [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:4];
                    [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:5];
                    [enc setBuffer:ctx->bDSigLam offset:0 atIndex:6];
                    [enc setBuffer:ctx->bA0LutsFetch offset:0 atIndex:7];
                    [enc setBuffer:ctx->bA0LevelsFetch offset:0 atIndex:8];
                    [enc setBuffer:ctx->bA0EpochsFetch offset:0 atIndex:9];
                    [enc setBuffer:ctx->bA0LutsPre offset:0 atIndex:10];
                    [enc setBuffer:ctx->bA0LevelsPre offset:0 atIndex:11];
                    [enc setBuffer:ctx->bA0EpochsPre offset:0 atIndex:12];
                    [enc setBuffer:ctx->bA0LutsPost offset:0 atIndex:13];
                    [enc setBuffer:ctx->bA0LevelsPost offset:0 atIndex:14];
                    [enc setBuffer:ctx->bA0EpochsPost offset:0 atIndex:15];
                    [enc setBuffer:ctx->bA0LatchDInRefs offset:0 atIndex:16];
                    [enc setBuffer:bCoreCoordsD offset:0 atIndex:17];
                    [enc setBuffer:bPageTable offset:0 atIndex:18];
                    [enc setBuffer:bDirtyPages offset:0 atIndex:19];
                    [enc setBuffer:bRamPoolD offset:0 atIndex:20];
                    [enc setBuffer:bUartRx offset:0 atIndex:21];
                    [enc setBuffer:bUartTx offset:0 atIndex:22];
                    [enc setBuffer:bState offset:0 atIndex:23];
                }
            } else {
                if (codec == CodecFamily::PassH) {
                    [enc setComputePipelineState:ctx->pStepBaselineH];
                    [enc setBuffer:bCfg offset:0 atIndex:0];
                    [enc setBuffer:ctx->bHp offset:0 atIndex:1];
                    [enc setBuffer:ctx->bHTabTh offset:0 atIndex:2];
                    [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:3];
                    [enc setBuffer:ctx->bGatesFetch offset:0 atIndex:4];
                    [enc setBuffer:ctx->bLevelsFetch offset:0 atIndex:5];
                    [enc setBuffer:ctx->bGatesPre offset:0 atIndex:6];
                    [enc setBuffer:ctx->bLevelsPre offset:0 atIndex:7];
                    [enc setBuffer:ctx->bGatesPost offset:0 atIndex:8];
                    [enc setBuffer:ctx->bLevelsPost offset:0 atIndex:9];
                    [enc setBuffer:ctx->bLatches offset:0 atIndex:10];
                    [enc setBuffer:bSig offset:0 atIndex:11];
                    [enc setBuffer:bCoreCoordsH offset:0 atIndex:12];
                    [enc setBuffer:bPageTable offset:0 atIndex:13];
                    [enc setBuffer:bDirtyPages offset:0 atIndex:14];
                    [enc setBuffer:bRamPoolH offset:0 atIndex:15];
                    [enc setBuffer:bUartRx offset:0 atIndex:16];
                    [enc setBuffer:bUartTx offset:0 atIndex:17];
                    [enc setBuffer:bState offset:0 atIndex:18];
                } else {
                    [enc setComputePipelineState:ctx->pStepBaselineD];
                    [enc setBuffer:bCfg offset:0 atIndex:0];
                    [enc setBuffer:ctx->bDc offset:0 atIndex:1];
                    [enc setBuffer:ctx->bDTabTh offset:0 atIndex:2];
                    [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:3];
                    [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:4];
                    [enc setBuffer:ctx->bDSigLam offset:0 atIndex:5];
                    [enc setBuffer:ctx->bGatesFetch offset:0 atIndex:6];
                    [enc setBuffer:ctx->bLevelsFetch offset:0 atIndex:7];
                    [enc setBuffer:ctx->bGatesPre offset:0 atIndex:8];
                    [enc setBuffer:ctx->bLevelsPre offset:0 atIndex:9];
                    [enc setBuffer:ctx->bGatesPost offset:0 atIndex:10];
                    [enc setBuffer:ctx->bLevelsPost offset:0 atIndex:11];
                    [enc setBuffer:ctx->bLatches offset:0 atIndex:12];
                    [enc setBuffer:bSig offset:0 atIndex:13];
                    [enc setBuffer:bCoreCoordsD offset:0 atIndex:14];
                    [enc setBuffer:bPageTable offset:0 atIndex:15];
                    [enc setBuffer:bDirtyPages offset:0 atIndex:16];
                    [enc setBuffer:bRamPoolD offset:0 atIndex:17];
                    [enc setBuffer:bUartRx offset:0 atIndex:18];
                    [enc setBuffer:bUartTx offset:0 atIndex:19];
                    [enc setBuffer:bState offset:0 atIndex:20];
                }
            }

            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (cb.status == MTLCommandBufferStatusError) {
                std::fprintf(stderr, "ERROR: Metal command buffer error: %s\n",
                             cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                res.statusCode = 99u;
                break;
            }

            double gpuSec = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
            res.gpuMs += gpuSec * 1000.0;
            res.dispatches += 1u;
            timing.commandBuffersSubmitted += 1;
            timing.computeDispatches += 1;

            bool hitPromptThisBatch = false;
            if (st->uart_tx_count > 0u) {
                const uint8_t* tx = reinterpret_cast<const uint8_t*>(bUartTx.contents);
                res.uartTx.insert(res.uartTx.end(), tx, tx + st->uart_tx_count);
                hostUartTxAccum.insert(hostUartTxAccum.end(), tx, tx + st->uart_tx_count);
                for (uint32_t i = 0; i < st->uart_tx_count; i++) {
                    if (tx[i] != 0u) {
                        uartPromptTail.push_back(static_cast<char>(tx[i]));
                        if (hasTrailingShellPrompt(uartPromptTail)) {
                            hitPromptThisBatch = true;
                            promptReachedInRun = true;
                        }
                    }
                }
                if (uartPromptTail.size() > 256) {
                    uartPromptTail.erase(0, uartPromptTail.size() - 128);
                }
                if (!promptReachedInRun && hasRealShellPrompt(uartPromptTail)) {
                    promptReachedInRun = true;
                }
            }

            res.instructions += st->batch_instructions;
            res.cycles += st->batch_cycles;
            remInsns = (remInsns > st->batch_instructions) ? (remInsns - st->batch_instructions) : 0u;
            remCycs  = (remCycs > st->batch_cycles) ? (remCycs - st->batch_cycles) : 0u;
            res.statusCode = st->status_code;
            res.promptReached = promptReachedInRun;

            if (stopAtPrompt && hitPromptThisBatch) break;
            if (st->status_code == 1u && cfg.pool_capacity_pages < cfg.num_guest_pages) {
                uint32_t nextPool = std::min(cfg.num_guest_pages,
                                             std::max(cfg.pool_capacity_pages * 2u, cfg.pool_capacity_pages + 512u));
                growPoolCapacity(nextPool);
                st->status_code = 0u;
                res.statusCode = 0u;
                continue;
            }
            if (st->status_code == 3u) {
                st->status_code = 0u;
                continue;
            }
            if (st->status_code != 0u) break;
            if (st->batch_cycles == 0u) break;
        }

        res.wallMs = nowMs() - tWall0;
        res.hostOrchMs = std::max(0.0, res.wallMs - res.gpuMs);
        res.sysconWritten = (st->syscon_written != 0u);
        res.sysconVal = st->syscon_val;
        res.promptReached = promptReachedInRun;

        timing.hostWallExecMs += res.wallMs;
        timing.gpuKernelExecMs += res.gpuMs;
        timing.hostOrchestrationMs += res.hostOrchMs;
        return res;
    }

    Rv32ArchSnapshotGpu snapshot() const {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:ctx->pExportSnapH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:2];
            [enc setBuffer:bCoreCoordsH offset:0 atIndex:3];
            [enc setBuffer:bState offset:0 atIndex:4];
            [enc setBuffer:bSnapOut offset:0 atIndex:5];
        } else {
            [enc setComputePipelineState:ctx->pExportSnapD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bDc offset:0 atIndex:1];
            [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:2];
            [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:3];
            [enc setBuffer:ctx->bDSigLam offset:0 atIndex:4];
            [enc setBuffer:bCoreCoordsD offset:0 atIndex:5];
            [enc setBuffer:bState offset:0 atIndex:6];
            [enc setBuffer:bSnapOut offset:0 atIndex:7];
        }
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return *reinterpret_cast<const Rv32ArchSnapshotGpu*>(bSnapOut.contents);
    }

    void exportDenseRamToShared() const {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:ctx->pExportRamH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:2];
            [enc setBuffer:bPageTable offset:0 atIndex:3];
            [enc setBuffer:bRamPoolH offset:0 atIndex:4];
            [enc setBuffer:bDenseRamOut offset:0 atIndex:5];
        } else {
            [enc setComputePipelineState:ctx->pExportRamD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bDc offset:0 atIndex:1];
            [enc setBuffer:ctx->bDTabPsi offset:0 atIndex:2];
            [enc setBuffer:ctx->bDSigPsi offset:0 atIndex:3];
            [enc setBuffer:ctx->bDSigLam offset:0 atIndex:4];
            [enc setBuffer:bPageTable offset:0 atIndex:5];
            [enc setBuffer:bRamPoolD offset:0 atIndex:6];
            [enc setBuffer:bDenseRamOut offset:0 atIndex:7];
        }
        [enc dispatchThreads:MTLSizeMake(cfg.ram_words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    std::vector<uint8_t> readMemoryBytes(uint32_t physAddr, size_t len) const {
        std::vector<uint8_t> out(len, 0u);
        if (len == 0 || physAddr < RV32_RAM_BASE) return out;
        uint32_t ofs = physAddr - RV32_RAM_BASE;
        if (ofs >= cfg.ram_bytes) return out;
        exportDenseRamToShared();
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(bDenseRamOut.contents);
        size_t avail = std::min(len, static_cast<size_t>(cfg.ram_bytes - ofs));
        std::memcpy(out.data(), raw + ofs, avail);
        return out;
    }

    std::string computeStateSha256() const {
        Rv32ArchSnapshotGpu snap = snapshot();
        exportDenseRamToShared();
        return computeCanonicalStateSha256(snap, reinterpret_cast<const uint32_t*>(bDenseRamOut.contents), cfg.ram_words);
    }

    uint64_t residentGpuBytes() const {
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        uint64_t wordBytes = (codec == CodecFamily::PassH) ? sizeof(ParticleWordH) : sizeof(ParticleWordD);
        uint64_t sharedTables = (codec == CodecFamily::PassH) ? (32768ull + 164ull) : (163840ull + 1756ull);
        uint64_t scheduleTables = (schedule == ScheduleMode::A0Lut5_35)
            ? ctx->a0ScheduleTableBytes()
            : ctx->baselineIrTableBytes();
        uint64_t coreBytes = static_cast<uint64_t>(cfg.latch_words) * wordBytes;
        uint64_t committedRamParticleBytes = static_cast<uint64_t>(st->allocated_pages) * RV32_PAGE_WORDS * wordBytes;
        uint64_t pageMetaBytes = bPageTable.length + bDirtyPages.length;
        uint64_t sigBytes = (schedule == ScheduleMode::A0Lut5_35) ? 0ull : bSig.length;
        return sharedTables + scheduleTables + sigBytes + coreBytes + committedRamParticleBytes + pageMetaBytes;
    }

    uint64_t allocatedGpuPoolBytes() const {
        return (codec == CodecFamily::PassH) ? bRamPoolH.length : bRamPoolD.length;
    }

    NSDictionary* buildObservationDict() const {
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        const bool isH = (codec == CodecFamily::PassH);
        const bool isA0 = (schedule == ScheduleMode::A0Lut5_35);
        const uint32_t ppw = isH ? 1u : 2u;
        const uint64_t allocWords = static_cast<uint64_t>(st->allocated_pages) * RV32_PAGE_WORDS;
        const uint64_t totalParticleOps = st->core_particle_encode_ops + st->core_particle_decode_ops +
                                          st->mem_particle_encode_ops + st->mem_particle_decode_ops;
        NSMutableArray* coordsArr = [NSMutableArray array];
        for (uint32_t i = 0; i < st->last_core_coord_len; i++) {
            [coordsArr addObject:@(safeFinite(st->last_core_coords[i]))];
        }
        NSString* adapterName = isA0
            ? (isH ? @"metal-gpu-particle-rv32-a0-lut5-pass_h-coordinate"
                   : @"metal-gpu-particle-rv32-a0-lut5-pass_d-coordinate")
            : (isH ? @"metal-gpu-particle-rv32-baseline-pass_h-coordinate"
                   : @"metal-gpu-particle-rv32-baseline-pass_d-coordinate");
        return @{
            @"adapter": adapterName,
            @"scheduleMode": isA0 ? @"a0_lut5_35bar" : @"baseline_nand_503bar",
            @"tgBarriersPerCycle": @(isA0 ? (a0Cfg.n_epochs_fetch + a0Cfg.n_epochs_pre + a0Cfg.n_epochs_post) : 503u),
            @"tgSramBytes": @(isA0 ? a0Cfg.total_compact_wires : cfg.total_signals),
            @"gpuDevice": ctx->device.name ?: @"Apple Metal GPU",
            @"coreCodecFamily": isH ? @"pass_h" : @"pass_d",
            @"memoryCodecFamily": isH ? @"pass_h" : @"pass_d",
            @"actualMode": @"coordinate",
            @"erasureMode": cfg.erasure_mode == 0u ? @"discard-labeled" : @"reversible-log",
            @"bufferOwnership": @"metal-gpu-private",
            @"threadgroupSize": @(tgSize),
            @"counts": @{
                @"coreJunctions": @(ctx->coreJunctions),
                @"ramLogicalJunctions": @(ramLogicalJunctions),
                @"totalLogicalJunctions": @(static_cast<uint64_t>(ctx->coreJunctions) + ramLogicalJunctions),
                @"instructions": @(st->total_instructions),
                @"cycles": @(st->total_cycles),
                @"coreStructuralEvals": @(st->total_core_structural_evals),
                @"coreRelaxEvals": @(st->total_core_relax_evals),
                @"coreLatchWordCount": @(cfg.latch_words),
                @"coreAllocatedParticles": @(cfg.latch_words * ppw),
                @"coreParticleEncodeOps": @(st->core_particle_encode_ops),
                @"coreParticleDecodeOps": @(st->core_particle_decode_ops),
                @"totalParticleOps": @(totalParticleOps),
                @"coreDiscardedBits": @(st->core_discarded_bits),
                @"ramWordReads": @(st->mem_total_word_reads),
                @"ramWordWrites": @(st->mem_total_word_writes),
                @"ramJunctionEvals": @(st->mem_total_junction_evals),
                @"ramParticleEncodeOps": @(st->mem_particle_encode_ops),
                @"ramParticleDecodeOps": @(st->mem_particle_decode_ops),
                @"ramParticleRoundtripOps": @(st->mem_particle_roundtrip_ops),
                @"ramDiscardedBits": @(st->mem_discarded_bits),
                @"ramRetainedAncillaBits": @(st->mem_retained_ancilla_bits),
            },
            @"memory": @{
                @"logicalGuestBytes": @(cfg.ram_bytes),
                @"allocatedPages": @(st->allocated_pages),
                @"dirtyPages": @(st->dirty_pages),
                @"poolCapacityPages": @(cfg.pool_capacity_pages),
                @"allocatedWords": @(allocWords),
                @"allocatedParticles": @(allocWords * ppw),
                @"researchAlphabetBitsPerParticle": isH ? @(57.584962500721154) : @(16.0),
                @"bitsPerParticle": isH ? @(56.584962500721154) : @(16.0),
                @"usableGuestPayloadBitsPerWord": @(32u),
                @"advertisesUnusedStateBitsAsGuestRam": @NO,
                @"particlesPerWord32": @(ppw),
                @"measuredResidentGpuBytes": @(residentGpuBytes()),
                @"allocatedGpuPoolBytes": @(allocatedGpuPoolBytes()),
            },
            @"lastCoreCoords": coordsArr,
            @"time": @{
                @"compileMs": @(safeFinite(timing.compileMs)),
                @"loadMs": @(safeFinite(timing.loadMs)),
                @"resetMs": @(safeFinite(timing.resetMs)),
                @"hostWallExecMs": @(safeFinite(timing.hostWallExecMs)),
                @"gpuKernelExecMs": @(safeFinite(timing.gpuKernelExecMs)),
                @"hostOrchestrationMs": @(safeFinite(timing.hostOrchestrationMs)),
                @"commandBuffersSubmitted": @(timing.commandBuffersSubmitted),
                @"computeDispatches": @(timing.computeDispatches),
            },
        };
    }
};

// ============================================================================
// Preallocated Reusable GPU-Private Multi-Machine A0 Population Pool
// (PERFORMANCE-POLICY-007: warm reusable pools, zero CPU-core cap, zero fake
//  idle/seed work, 256-byte aligned buffer bindings across all helper dispatches)
// ============================================================================
struct PopulationRunResult {
    uint32_t machines = 0;
    uint32_t tgSize = 0;
    uint32_t insnsPerMachine = 0;
    uint64_t totalInstructions = 0;
    uint64_t totalCycles = 0;
    uint32_t verifiedOk = 0;
    double setupMs = 0.0;
    double wallMs = 0.0;
    double gpuMs = 0.0;
    double hostOrchMs = 0.0;
    double aggregateGpuInsnsPerSec = 0.0;
    double aggregateWallInsnsPerSec = 0.0;
    double scalingVs1Gpu = 1.0;
    double efficiencyPerEngineGpu = 1.0;
    uint64_t committedParticleRamBytes = 0;
    uint64_t allocatedPoolBytes = 0;
    uint32_t maxStatusCode = 0;
};

class MetalA0PopulationPool {
public:
    static constexpr size_t ALIGNED_STATE_STRIDE = 256u;  // >= sizeof(Rv32GpuState)=248, 256-aligned
    static constexpr size_t ALIGNED_CORE_STRIDE  = 1280u; // >= 51*24=1224, 256-aligned
    static constexpr size_t ALIGNED_SNAP_STRIDE  = 512u;  // >= sizeof(Rv32ArchSnapshotGpu), 256-aligned
    static constexpr size_t ALIGNED_PROG_STRIDE  = 256u;  // >= 16*4=64, 256-aligned

    const MetalA0SharedContext* ctx = nullptr;
    uint32_t maxMachines = 0;
    uint32_t pagesPerMachineTable = 4096u;
    uint32_t poolPagesPerMachine = 16u;
    uint32_t popTgSize = 256u;

    Rv32GpuConfig popCfg = {};
    A0Rv32GpuConfig popA0Cfg = {};

    id<MTLBuffer> bPopCfg = nil;
    id<MTLBuffer> bPopA0Cfg = nil;
    id<MTLBuffer> bPopParams = nil;

    // GPU-private multi-machine state arrays
    id<MTLBuffer> bAllCoreCoords = nil;
    id<MTLBuffer> bAllPageTables = nil;
    id<MTLBuffer> bAllDirtyPages = nil;
    id<MTLBuffer> bAllRamPools = nil;

    // Shared control / IO arrays
    id<MTLBuffer> bAllUartRx = nil;
    id<MTLBuffer> bAllUartTx = nil;
    id<MTLBuffer> bAllStates = nil;

    // 256-byte aligned scratch buffers for single-CB setup & verification
    id<MTLBuffer> bTmpSig = nil;
    id<MTLBuffer> bTmpCoreH = nil;
    id<MTLBuffer> bTmpResetState = nil;
    id<MTLBuffer> bAlignedStates = nil;
    id<MTLBuffer> bAlignedCores = nil;
    id<MTLBuffer> bAlignedSnaps = nil;
    id<MTLBuffer> bAlignedProgs = nil;
    id<MTLBuffer> bPageListZero = nil;

    double poolAllocMs = 0.0;

    void init(const MetalA0SharedContext* sharedCtx, uint32_t maxM, uint32_t poolPagesPerM, uint32_t reqTgSize) {
        const double t0 = nowMs();
        ctx = sharedCtx;
        maxMachines = std::max(1u, maxM);
        pagesPerMachineTable = ctx->baseCfg.num_guest_pages; // 4096 pages = 16 MiB guest addressability
        poolPagesPerMachine = std::max(4u, poolPagesPerM);
        popTgSize = clampTgSizeSimd32(reqTgSize, static_cast<uint32_t>(ctx->pStepPopA0Lut5H.maxTotalThreadsPerThreadgroup));

        popCfg = ctx->baseCfg;
        popCfg.num_guest_pages = pagesPerMachineTable;
        popCfg.pool_capacity_pages = poolPagesPerMachine;

        popA0Cfg = ctx->baseA0Cfg;
        popA0Cfg.num_guest_pages = pagesPerMachineTable;
        popA0Cfg.pool_capacity_pages = poolPagesPerMachine;

        bPopCfg    = [ctx->device newBufferWithBytes:&popCfg length:sizeof(popCfg) options:MTLResourceStorageModeShared];
        bPopA0Cfg  = [ctx->device newBufferWithBytes:&popA0Cfg length:sizeof(popA0Cfg) options:MTLResourceStorageModeShared];
        bPopParams = [ctx->device newBufferWithLength:sizeof(A0PopulationParams) options:MTLResourceStorageModeShared];

        const size_t coreBytesPerM = static_cast<size_t>(popCfg.latch_words) * sizeof(ParticleWordH);
        const size_t ptBytesPerM   = static_cast<size_t>(pagesPerMachineTable) * sizeof(uint32_t);
        const size_t poolBytesPerM = static_cast<size_t>(poolPagesPerMachine) * RV32_PAGE_WORDS * sizeof(ParticleWordH);

        bAllCoreCoords = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * coreBytesPerM options:MTLResourceStorageModePrivate];
        bAllPageTables = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * ptBytesPerM options:MTLResourceStorageModePrivate];
        bAllDirtyPages = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * pagesPerMachineTable options:MTLResourceStorageModePrivate];
        bAllRamPools   = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * poolBytesPerM options:MTLResourceStorageModePrivate];

        bAllUartRx = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bAllUartTx = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bAllStates = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * sizeof(Rv32GpuState) options:MTLResourceStorageModeShared];

        bTmpSig        = [ctx->device newBufferWithLength:popCfg.total_signals options:MTLResourceStorageModePrivate];
        bTmpCoreH      = [ctx->device newBufferWithLength:coreBytesPerM options:MTLResourceStorageModePrivate];
        bTmpResetState = [ctx->device newBufferWithLength:ALIGNED_STATE_STRIDE options:MTLResourceStorageModeShared];
        bAlignedStates = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * ALIGNED_STATE_STRIDE options:MTLResourceStorageModeShared];
        bAlignedCores  = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * ALIGNED_CORE_STRIDE options:MTLResourceStorageModePrivate];
        bAlignedSnaps  = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * ALIGNED_SNAP_STRIDE options:MTLResourceStorageModeShared];
        bAlignedProgs  = [ctx->device newBufferWithLength:static_cast<size_t>(maxMachines) * ALIGNED_PROG_STRIDE options:MTLResourceStorageModeShared];

        uint32_t pageZero = 0u;
        bPageListZero = [ctx->device newBufferWithBytes:&pageZero length:sizeof(pageZero) options:MTLResourceStorageModeShared];
        poolAllocMs = nowMs() - t0;
    }

    PopulationRunResult runIndependentWorkload(uint32_t numMachines, uint32_t loopIters = 60u) {
        if (numMachines == 0u || numMachines > maxMachines) {
            throw std::runtime_error("Population numMachines out of preallocated pool bounds");
        }
        PopulationRunResult out{};
        out.machines = numMachines;
        out.tgSize = popTgSize;
        const uint32_t insnsPerMachine = 8u + loopIters * 2u + 2u; // 130 when loopIters == 60
        out.insnsPerMachine = insnsPerMachine;

        const size_t coreBytesPerM = static_cast<size_t>(popCfg.latch_words) * sizeof(ParticleWordH);
        const size_t ptBytesPerM   = static_cast<size_t>(pagesPerMachineTable) * sizeof(uint32_t);
        const size_t poolBytesPerM = static_cast<size_t>(poolPagesPerMachine) * RV32_PAGE_WORDS * sizeof(ParticleWordH);

        // 1. Setup all N independent machines with distinct RV32M+RAM+loop+SYSCON programs
        const double ts0 = nowMs();
        std::vector<uint32_t> expectedMul(numMachines, 0u);
        uint8_t* progBase = reinterpret_cast<uint8_t*>(bAlignedProgs.contents);
        std::memset(progBase, 0, static_cast<size_t>(numMachines) * ALIGNED_PROG_STRIDE);

        for (uint32_t m = 0; m < numMachines; ++m) {
            const uint32_t a = 3u + m;
            const uint32_t b = 5u + (m * 2u);
            expectedMul[m] = a * b;
            uint32_t loopProg[16] = {
                (a << 20u) | 0x00000293u,          // 0: addi t0(x5), x0, a
                (b << 20u) | 0x00000313u,          // 1: addi t1(x6), x0, b
                0x026283b3u,                       // 2: mul  t2(x7), t0, t1 -> x7 = a*b (multi-cycle RV32M!)
                0x80001437u,                       // 3: lui  s0(x8), 0x80001 (scratch page 1 -> demand-allocates on GPU!)
                0x00742023u,                       // 4: sw   t2, 0(s0)
                0x00042503u,                       // 5: lw   a0(x10), 0(s0) -> x10 = a*b (via A13 MUX tree)
                0x00000e13u,                       // 6: addi x28, x0, 0
                (loopIters << 20u) | 0x00000e93u,  // 7: addi x29, x0, loopIters
                0x001e0e13u,                       // 8: addi x28, x28, 1
                0xffde4ee3u,                       // 9: blt  x28, x29, -4
                0x11100737u,                       // 10: lui a4(x14), 0x11100 (SYSCON)
                0x00772023u,                       // 11: sw  t2, 0(a4) -> SYSCON = a*b
                0x00000013u, 0x00000013u, 0x00000013u, 0x00000013u,
            };
            std::memcpy(progBase + static_cast<size_t>(m) * ALIGNED_PROG_STRIDE, loopProg, sizeof(loopProg));
        }

        // CB 1: Reset canonical core state once -> blit to all N machines + init all N page tables + clear RAM pools
        auto* tmpResetSt = reinterpret_cast<Rv32GpuState*>(bTmpResetState.contents);
        std::memset(tmpResetSt, 0, sizeof(Rv32GpuState));
        tmpResetSt->reset_entry_pc = RV32_RAM_BASE;
        tmpResetSt->reset_dtb_pa   = 0u;
        tmpResetSt->has_linux_dtb  = 0u;
        tmpResetSt->step_counter   = 1u;

        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:ctx->pResetH];
            [enc setBuffer:bPopCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBuffer:ctx->bHTabTh offset:0 atIndex:2];
            [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:3];
            [enc setBuffer:ctx->bLatches offset:0 atIndex:4];
            [enc setBuffer:bTmpSig offset:0 atIndex:5];
            [enc setBuffer:bTmpCoreH offset:0 atIndex:6];
            [enc setBuffer:bTmpResetState offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(popTgSize, 1, 1)];

            [enc setComputePipelineState:ctx->pInitPageTable];
            [enc setBuffer:bPopCfg offset:0 atIndex:0];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [enc setBuffer:bAllPageTables offset:static_cast<NSUInteger>(m * ptBytesPerM) atIndex:1];
                [enc setBuffer:bAllDirtyPages offset:static_cast<NSUInteger>(m * pagesPerMachineTable) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(pagesPerMachineTable, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            uint32_t totalPoolWords = numMachines * poolPagesPerMachine * RV32_PAGE_WORDS;
            [enc setComputePipelineState:ctx->pClearPoolH];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:bAllRamPools offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [blit copyFromBuffer:bTmpCoreH
                        sourceOffset:0
                            toBuffer:bAllCoreCoords
                   destinationOffset:static_cast<NSUInteger>(m * coreBytesPerM)
                                size:coreBytesPerM];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Prepare per-machine 256-byte aligned states for pAllocPages + pBulkEncodeH
        uint8_t* alignedStBase = reinterpret_cast<uint8_t*>(bAlignedStates.contents);
        for (uint32_t m = 0; m < numMachines; ++m) {
            std::memcpy(alignedStBase + static_cast<size_t>(m) * ALIGNED_STATE_STRIDE, tmpResetSt, sizeof(Rv32GpuState));
        }

        // CB 2: Allocate page 0 & bulk-encode distinct 16-word program into each machine's GPU-private Pass H pool
        {
            AllocPagesParams ap = { 1u, 1u };
            BulkLoadParams lp   = { 0u, 16u, tmpResetSt->step_counter, 0u };

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:ctx->pAllocPages];
            [enc setBuffer:bPopCfg offset:0 atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            [enc setBuffer:bPageListZero offset:0 atIndex:2];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [enc setBuffer:bAllPageTables offset:static_cast<NSUInteger>(m * ptBytesPerM) atIndex:3];
                [enc setBuffer:bAllDirtyPages offset:static_cast<NSUInteger>(m * pagesPerMachineTable) atIndex:4];
                [enc setBuffer:bAlignedStates offset:static_cast<NSUInteger>(m * ALIGNED_STATE_STRIDE) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }

            [enc setComputePipelineState:ctx->pBulkEncodeH];
            [enc setBuffer:bPopCfg offset:0 atIndex:0];
            [enc setBuffer:ctx->bHp offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof(lp) atIndex:2];
            [enc setBuffer:ctx->bHTabTh offset:0 atIndex:3];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [enc setBuffer:bAlignedProgs offset:static_cast<NSUInteger>(m * ALIGNED_PROG_STRIDE) atIndex:4];
                [enc setBuffer:bAllPageTables offset:static_cast<NSUInteger>(m * ptBytesPerM) atIndex:5];
                [enc setBuffer:bAllRamPools offset:static_cast<NSUInteger>(m * poolBytesPerM) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Pack 248-byte Rv32GpuState array for `all_states` in population kernel
        auto* packedStates = reinterpret_cast<Rv32GpuState*>(bAllStates.contents);
        for (uint32_t m = 0; m < numMachines; ++m) {
            const auto* srcSt = reinterpret_cast<const Rv32GpuState*>(alignedStBase + static_cast<size_t>(m) * ALIGNED_STATE_STRIDE);
            packedStates[m] = *srcSt;
            packedStates[m].step_counter += 16u;
            packedStates[m].max_instructions = insnsPerMachine;
            packedStates[m].max_cycles = insnsPerMachine * 4u + 128u;
            packedStates[m].stop_on_syscon = 0u;
            packedStates[m].uart_tx_count = 0u;
        }

        auto* popP = reinterpret_cast<A0PopulationParams*>(bPopParams.contents);
        popP->num_machines = numMachines;
        popP->pages_per_machine_table = pagesPerMachineTable;
        popP->pool_pages_per_machine = poolPagesPerMachine;
        popP->pad0 = 0u;

        out.setupMs = nowMs() - ts0;

        // 2. Timed single-command-buffer GPU population dispatch (N threadgroups = N independent RV32 machines!)
        const double te0 = nowMs();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pStepPopA0Lut5H];
        [enc setBuffer:bPopA0Cfg offset:0 atIndex:0];
        [enc setBuffer:bPopCfg offset:0 atIndex:1];
        [enc setBuffer:bPopParams offset:0 atIndex:2];
        [enc setBuffer:ctx->bHp offset:0 atIndex:3];
        [enc setBuffer:ctx->bHTabTh offset:0 atIndex:4];
        [enc setBuffer:ctx->bHTabPsi offset:0 atIndex:5];
        [enc setBuffer:ctx->bA0LutsFetch offset:0 atIndex:6];
        [enc setBuffer:ctx->bA0LevelsFetch offset:0 atIndex:7];
        [enc setBuffer:ctx->bA0EpochsFetch offset:0 atIndex:8];
        [enc setBuffer:ctx->bA0LutsPre offset:0 atIndex:9];
        [enc setBuffer:ctx->bA0LevelsPre offset:0 atIndex:10];
        [enc setBuffer:ctx->bA0EpochsPre offset:0 atIndex:11];
        [enc setBuffer:ctx->bA0LutsPost offset:0 atIndex:12];
        [enc setBuffer:ctx->bA0LevelsPost offset:0 atIndex:13];
        [enc setBuffer:ctx->bA0EpochsPost offset:0 atIndex:14];
        [enc setBuffer:ctx->bA0LatchDInRefs offset:0 atIndex:15];
        [enc setBuffer:bAllCoreCoords offset:0 atIndex:16];
        [enc setBuffer:bAllPageTables offset:0 atIndex:17];
        [enc setBuffer:bAllDirtyPages offset:0 atIndex:18];
        [enc setBuffer:bAllRamPools offset:0 atIndex:19];
        [enc setBuffer:bAllUartRx offset:0 atIndex:20];
        [enc setBuffer:bAllUartTx offset:0 atIndex:21];
        [enc setBuffer:bAllStates offset:0 atIndex:22];
        [enc dispatchThreadgroups:MTLSizeMake(numMachines, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(popTgSize, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        out.wallMs = nowMs() - te0;

        if (cb.status == MTLCommandBufferStatusError) {
            throw std::runtime_error(std::string("Population Metal command buffer error: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        double gpuSec = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
        out.gpuMs = gpuSec * 1000.0;
        out.hostOrchMs = std::max(0.0, out.wallMs - out.gpuMs);

        // 3. Single-CB GPU snapshot export & exact per-machine parity verification (all N/N machines)
        for (uint32_t m = 0; m < numMachines; ++m) {
            std::memcpy(alignedStBase + static_cast<size_t>(m) * ALIGNED_STATE_STRIDE, &packedStates[m], sizeof(Rv32GpuState));
        }
        {
            id<MTLCommandBuffer> vcb = [ctx->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [vcb blitCommandEncoder];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [blit copyFromBuffer:bAllCoreCoords
                        sourceOffset:static_cast<NSUInteger>(m * coreBytesPerM)
                            toBuffer:bAlignedCores
                   destinationOffset:static_cast<NSUInteger>(m * ALIGNED_CORE_STRIDE)
                                size:coreBytesPerM];
            }
            [blit endEncoding];

            id<MTLComputeCommandEncoder> venc = [vcb computeCommandEncoder];
            [venc setComputePipelineState:ctx->pExportSnapH];
            [venc setBuffer:bPopCfg offset:0 atIndex:0];
            [venc setBuffer:ctx->bHp offset:0 atIndex:1];
            [venc setBuffer:ctx->bHTabPsi offset:0 atIndex:2];
            for (uint32_t m = 0; m < numMachines; ++m) {
                [venc setBuffer:bAlignedCores offset:static_cast<NSUInteger>(m * ALIGNED_CORE_STRIDE) atIndex:3];
                [venc setBuffer:bAlignedStates offset:static_cast<NSUInteger>(m * ALIGNED_STATE_STRIDE) atIndex:4];
                [venc setBuffer:bAlignedSnaps offset:static_cast<NSUInteger>(m * ALIGNED_SNAP_STRIDE) atIndex:5];
                [venc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            [venc endEncoding];
            [vcb commit];
            [vcb waitUntilCompleted];
        }

        const uint8_t* snapBase = reinterpret_cast<const uint8_t*>(bAlignedSnaps.contents);
        uint64_t totalAllocPages = 0;
        for (uint32_t m = 0; m < numMachines; ++m) {
            const auto& st = packedStates[m];
            const auto& sn = *reinterpret_cast<const Rv32ArchSnapshotGpu*>(snapBase + static_cast<size_t>(m) * ALIGNED_SNAP_STRIDE);
            out.totalInstructions += st.total_instructions;
            out.totalCycles += st.total_cycles;
            totalAllocPages += st.allocated_pages;
            out.maxStatusCode = std::max(out.maxStatusCode, st.status_code);
            bool ok = (st.status_code == 0u &&
                       st.total_instructions == insnsPerMachine &&
                       st.total_cycles > insnsPerMachine &&
                       sn.x[7] == expectedMul[m] &&
                       sn.x[10] == expectedMul[m] &&
                       sn.x[28] == loopIters &&
                       st.syscon_written == 1u &&
                       st.syscon_val == expectedMul[m]);
            if (ok) out.verifiedOk += 1u;
        }
        out.aggregateGpuInsnsPerSec  = (out.gpuMs > 0.0) ? (static_cast<double>(out.totalInstructions) * 1000.0 / out.gpuMs) : 0.0;
        out.aggregateWallInsnsPerSec = (out.wallMs > 0.0) ? (static_cast<double>(out.totalInstructions) * 1000.0 / out.wallMs) : 0.0;
        out.committedParticleRamBytes = totalAllocPages * RV32_PAGE_WORDS * sizeof(ParticleWordH);
        out.allocatedPoolBytes = static_cast<uint64_t>(numMachines) * poolBytesPerM;
        return out;
    }
};

// ============================================================================
// Verification & Benchmark Suite (`--verify-a0`)
// ============================================================================
static int runVerifyA0Suite(id<MTLDevice> device, const std::string& runtimeDir, const std::string& laneDir,
                            uint32_t reqTgSize, uint32_t extendedInsns, uint32_t poolPages,
                            uint32_t maxPop, bool includePassD, const std::string& outPath) {
    MetalA0SharedContext ctx;
    ctx.init(device, runtimeDir, laneDir, poolPages);

    std::string bootDir = runtimeDir + "/fixtures/boot";
    auto image = readBinFile(bootDir + "/Image");
    auto dtb   = readBinFile(bootDir + "/aquarius_16mb.dtb");

    const uint32_t directedProg[16] = {
        0x00700293u, // addi t0, x0, 7
        0x00600313u, // addi t1, x0, 6
        0x026283b3u, // mul  t2, t0, t1       -> x7 = 42 (multi-cycle RV32M)
        0x80001437u, // lui  s0, 0x80001      -> RAM scratch 0x80001000
        0xdeadc4b7u, // lui  s1, 0xdeadc
        0xeef48493u, // addi s1, s1, -273     -> s1 = 0xdeadbeef
        0x00942023u, // sw   s1, 0(s0)
        0x00142503u, // lw   a0, 1(s0)        -> misaligned load -> 0x00deadbe
        0x007410a3u, // sh   t2, 1(s0)        -> misaligned halfword store (42 = 0x002a)
        0x00042583u, // lw   a1, 0(s0)        -> 0xde002aef
        0x10000637u, // lui  a2, 0x10000      -> UART base
        0x04100693u, // addi a3, x0, 'A'
        0x00d60023u, // sb   a3, 0(a2)        -> UART TX 'A'
        0x11100737u, // lui  a4, 0x11100      -> SYSCON base
        0x55500793u, // addi a5, x0, 0x555
        0x00f72023u, // sw   a5, 0(a4)        -> SYSCON = 0x555
    };
    constexpr uint32_t numDirected = 16u;

    int failures = 0;

    // ------------------------------------------------------------------------
    // 1. Pass H: Same-Workload Baseline (503 barriers) vs A0 LUT5 (35 barriers)
    // ------------------------------------------------------------------------
    MetalRv32A0Engine engH;
    engH.init(&ctx, MetalRv32A0Engine::CodecFamily::PassH, MetalRv32A0Engine::ScheduleMode::Baseline503, reqTgSize, poolPages);

    auto runDirected = [&](MetalRv32A0Engine& eng, std::string& shaOut) -> NSDictionary* {
        eng.loadedImage.clear();
        eng.loadedDtb.clear();
        eng.resetCold(RV32_RAM_BASE);
        eng.writeMemoryBytes(RV32_RAM_BASE, reinterpret_cast<const uint8_t*>(directedProg), sizeof(directedProg));
        auto dRes = eng.advance(numDirected, 0xFFFFFFFFu, numDirected, false);
        auto dSnap = eng.snapshot();
        shaOut = eng.computeStateSha256();
        std::string dUart(dRes.uartTx.begin(), dRes.uartTx.end());
        bool ok = (dRes.statusCode == 0u &&
                   dRes.instructions == numDirected &&
                   dRes.cycles > numDirected &&
                   dSnap.x[5] == 7u && dSnap.x[6] == 6u && dSnap.x[7] == 42u &&
                   dSnap.x[10] == 0x00deadbeu && dSnap.x[11] == 0xde002aefu &&
                   dUart == "A" && dRes.sysconWritten && dRes.sysconVal == 0x555u);
        if (!ok) failures++;
        return @{
            @"pass": @(ok),
            @"instructions": @(dRes.instructions),
            @"cycles": @(dRes.cycles),
            @"x7_mul": @(dSnap.x[7]),
            @"x10_misaligned_lw": @(dSnap.x[10]),
            @"x11_after_misaligned_sh": @(dSnap.x[11]),
            @"uart": [NSString stringWithUTF8String:dUart.c_str()],
            @"sysconVal": @(dRes.sysconVal),
            @"sha256": [NSString stringWithUTF8String:shaOut.c_str()],
            @"wallMs": @(safeFinite(dRes.wallMs)),
            @"gpuMs": @(safeFinite(dRes.gpuMs)),
            @"hostOrchMs": @(safeFinite(dRes.hostOrchMs)),
        };
    };

    std::string dirShaBaseH, dirShaA0H;
    NSDictionary* dirBaseH = runDirected(engH, dirShaBaseH);
    engH.setScheduleMode(MetalRv32A0Engine::ScheduleMode::A0Lut5_35, reqTgSize);
    NSDictionary* dirA0H   = runDirected(engH, dirShaA0H);
    bool directedBitExactH = (dirShaBaseH == dirShaA0H);
    if (!directedBitExactH) failures++;

    // Frozen Linux 6.5.12 cold boot: 200 insns & extendedInsns (Baseline vs A0 LUT5 Pass H)
    auto runLinuxPassH = [&](MetalRv32A0Engine::ScheduleMode mode, uint32_t insnTarget) -> NSDictionary* {
        engH.setScheduleMode(mode, reqTgSize);
        engH.loadKernel(image, dtb);
        engH.resetCold();
        std::string sha0 = engH.computeStateSha256();
        bool sha0Ok = (sha0 == EXPECTED_INSN0_SHA256);
        if (!sha0Ok) failures++;

        auto r200 = engH.advance(200u, 0xFFFFFFFFu, 200u, false);
        std::string sha200 = engH.computeStateSha256();
        bool sha200Ok = (r200.statusCode == 0u && r200.instructions == 200u && r200.cycles == 200u &&
                         sha200 == EXPECTED_INSN200_SHA256);
        if (!sha200Ok) failures++;

        NSMutableDictionary* d = [NSMutableDictionary dictionaryWithDictionary:@{
            @"scheduleMode": (mode == MetalRv32A0Engine::ScheduleMode::A0Lut5_35) ? @"a0_lut5_35bar" : @"baseline_nand_503bar",
            @"tgSize": @(engH.tgSize),
            @"tgBarriersPerCycle": @(mode == MetalRv32A0Engine::ScheduleMode::A0Lut5_35
                                     ? (ctx.baseA0Cfg.n_epochs_fetch + ctx.baseA0Cfg.n_epochs_pre + ctx.baseA0Cfg.n_epochs_post)
                                     : 503u),
            @"tgSramBytes": @(mode == MetalRv32A0Engine::ScheduleMode::A0Lut5_35
                              ? ctx.baseA0Cfg.total_compact_wires : ctx.baseCfg.total_signals),
            @"resetMs": @(safeFinite(engH.timing.resetMs)),
            @"sha0": [NSString stringWithUTF8String:sha0.c_str()],
            @"sha0Match": @(sha0Ok),
            @"linux200": @{
                @"instructions": @(r200.instructions),
                @"cycles": @(r200.cycles),
                @"dispatches": @(r200.dispatches),
                @"sha200": [NSString stringWithUTF8String:sha200.c_str()],
                @"sha200Match": @(sha200Ok),
                @"wallMs": @(safeFinite(r200.wallMs)),
                @"gpuMs": @(safeFinite(r200.gpuMs)),
                @"hostOrchMs": @(safeFinite(r200.hostOrchMs)),
                @"gpuInsnsPerSec": @(r200.gpuMs > 0.0 ? (200.0 * 1000.0 / r200.gpuMs) : 0.0),
            },
            @"observation": engH.buildObservationDict(),
        }];

        if (insnTarget > 200u) {
            uint32_t rem = insnTarget - 200u;
            auto rRest = engH.advance(rem, 0xFFFFFFFFu, std::min(rem, 2000u), false);
            std::string shaExt = engH.computeStateSha256();
            auto snapExt = engH.snapshot();
            uint32_t totalI = r200.instructions + rRest.instructions;
            uint32_t totalC = r200.cycles + rRest.cycles;
            double totalGpuMs = r200.gpuMs + rRest.gpuMs;
            double totalWallMs = r200.wallMs + rRest.wallMs;
            double totalOrchMs = r200.hostOrchMs + rRest.hostOrchMs;
            bool shaExtOk = (rRest.statusCode == 0u && totalI == insnTarget &&
                             (insnTarget != 2000u || shaExt == EXPECTED_INSN2000_SHA256));
            if (!shaExtOk) failures++;

            d[@"linuxExtended"] = @{
                @"requestedInstructions": @(insnTarget),
                @"instructions": @(totalI),
                @"cycles": @(totalC),
                @"dispatches": @(r200.dispatches + rRest.dispatches),
                @"pc": @(snapExt.pc),
                @"sha256": [NSString stringWithUTF8String:shaExt.c_str()],
                @"shaMatch": @(shaExtOk),
                @"wallMs": @(safeFinite(totalWallMs)),
                @"gpuMs": @(safeFinite(totalGpuMs)),
                @"hostOrchMs": @(safeFinite(totalOrchMs)),
                @"gpuInsnsPerSec": @(totalGpuMs > 0.0 ? (static_cast<double>(totalI) * 1000.0 / totalGpuMs) : 0.0),
                @"observation": engH.buildObservationDict(),
            };
        }
        return d;
    };

    NSDictionary* linuxBaseH = runLinuxPassH(MetalRv32A0Engine::ScheduleMode::Baseline503, extendedInsns);
    NSDictionary* linuxA0H   = runLinuxPassH(MetalRv32A0Engine::ScheduleMode::A0Lut5_35, extendedInsns);

    double base200GpuMs = [linuxBaseH[@"linux200"][@"gpuMs"] doubleValue];
    double a0200GpuMs   = [linuxA0H[@"linux200"][@"gpuMs"] doubleValue];
    double speedup200Gpu = (a0200GpuMs > 0.0) ? (base200GpuMs / a0200GpuMs) : 0.0;

    double speedupExtGpu = speedup200Gpu;
    if (extendedInsns > 200u) {
        double baseExtGpuMs = [linuxBaseH[@"linuxExtended"][@"gpuMs"] doubleValue];
        double a0ExtGpuMs   = [linuxA0H[@"linuxExtended"][@"gpuMs"] doubleValue];
        speedupExtGpu = (a0ExtGpuMs > 0.0) ? (baseExtGpuMs / a0ExtGpuMs) : 0.0;
    }

    // ------------------------------------------------------------------------
    // 2. Pass D A0 LUT5 Verification (Directed + Frozen Linux 200 insns)
    // ------------------------------------------------------------------------
    NSDictionary* passDReport = @{ @"skipped": @YES };
    if (includePassD) {
        MetalRv32A0Engine engD;
        engD.init(&ctx, MetalRv32A0Engine::CodecFamily::PassD, MetalRv32A0Engine::ScheduleMode::A0Lut5_35, reqTgSize, poolPages);
        std::string dirShaA0D;
        NSDictionary* dirA0D = runDirected(engD, dirShaA0D);
        bool dirDMatch = (dirShaA0D == dirShaBaseH);
        if (!dirDMatch) failures++;

        engD.loadKernel(image, dtb);
        engD.resetCold();
        std::string sha0D = engD.computeStateSha256();
        bool sha0DOk = (sha0D == EXPECTED_INSN0_SHA256);
        if (!sha0DOk) failures++;

        auto r200D = engD.advance(200u, 0xFFFFFFFFu, 200u, false);
        std::string sha200D = engD.computeStateSha256();
        bool sha200DOk = (r200D.statusCode == 0u && r200D.instructions == 200u && r200D.cycles == 200u &&
                          sha200D == EXPECTED_INSN200_SHA256);
        if (!sha200DOk) failures++;

        passDReport = @{
            @"skipped": @NO,
            @"scheduleMode": @"a0_lut5_35bar",
            @"tgSize": @(engD.tgSize),
            @"directed": dirA0D,
            @"directedBitExactVsPassH": @(dirDMatch),
            @"linux200": @{
                @"sha0": [NSString stringWithUTF8String:sha0D.c_str()],
                @"sha0Match": @(sha0DOk),
                @"sha200": [NSString stringWithUTF8String:sha200D.c_str()],
                @"sha200Match": @(sha200DOk),
                @"instructions": @(r200D.instructions),
                @"cycles": @(r200D.cycles),
                @"dispatches": @(r200D.dispatches),
                @"wallMs": @(safeFinite(r200D.wallMs)),
                @"gpuMs": @(safeFinite(r200D.gpuMs)),
                @"hostOrchMs": @(safeFinite(r200D.hostOrchMs)),
                @"gpuInsnsPerSec": @(r200D.gpuMs > 0.0 ? (200.0 * 1000.0 / r200D.gpuMs) : 0.0),
            },
            @"observation": engD.buildObservationDict(),
        };
    }

    // ------------------------------------------------------------------------
    // 3. Dynamic GPU-Private Guest RAM Growth (16 -> 32 MiB No-Wrap Check)
    // ------------------------------------------------------------------------
    engH.loadedImage.clear();
    engH.loadedDtb.clear();
    engH.resetCold(RV32_RAM_BASE);
    const uint32_t sentinelLo = 0xA055C0DEu;
    const uint32_t sentinelHi = 0xCAFE2026u;
    engH.writeMemoryBytes(RV32_RAM_BASE + 0x100u, reinterpret_cast<const uint8_t*>(&sentinelLo), 4u);
    auto growRes = engH.growGuestRam(32u * 1024u * 1024u);
    engH.writeMemoryBytes(RV32_RAM_BASE + 0x01000100u, reinterpret_cast<const uint8_t*>(&sentinelHi), 4u);
    auto rbLoBytes = engH.readMemoryBytes(RV32_RAM_BASE + 0x100u, 4u);
    auto rbHiBytes = engH.readMemoryBytes(RV32_RAM_BASE + 0x01000100u, 4u);
    uint32_t rbLo = 0u, rbHi = 0u;
    std::memcpy(&rbLo, rbLoBytes.data(), 4u);
    std::memcpy(&rbHi, rbHiBytes.data(), 4u);
    bool ramGrowOk = (growRes.oldBytes == 16u * 1024u * 1024u &&
                      growRes.newBytes == 32u * 1024u * 1024u &&
                      growRes.addrBits == 23u &&
                      rbLo == sentinelLo &&
                      rbHi == sentinelHi);
    if (!ramGrowOk) failures++;

    NSDictionary* ramGrowReport = @{
        @"pass": @(ramGrowOk),
        @"oldGuestBytes": @(growRes.oldBytes),
        @"newGuestBytes": @(growRes.newBytes),
        @"newAddrBits": @(growRes.addrBits),
        @"lowerSentinelPreserved": @(rbLo == sentinelLo),
        @"upperSentinelNoWrap": @(rbHi == sentinelHi),
    };

    // ------------------------------------------------------------------------
    // 4. Multi-Machine A0 Population Dispatch & PERFORMANCE-POLICY-007 Analysis
    // ------------------------------------------------------------------------
    NSMutableArray* popRowsJson = [NSMutableArray array];
    std::vector<PopulationRunResult> popRows;
    double popPoolAllocMs = 0.0;
    uint32_t popKneeMachines = 1u;
    double popKneeIps = 0.0;
    uint32_t popOptMachines = 1u;
    double popOptIps = 0.0;
    double popOptGainOverKnee = 1.0;

    if (maxPop >= 1u) {
        MetalA0PopulationPool popPool;
        popPool.init(&ctx, maxPop, 16u, reqTgSize);
        popPoolAllocMs = popPool.poolAllocMs;

        std::vector<uint32_t> sweep;
        for (uint32_t n = 1u; n <= maxPop; n <<= 1u) sweep.push_back(n);
        if (sweep.empty() || sweep.back() != maxPop) sweep.push_back(maxPop);

        double base1Ips = 0.0;
        for (uint32_t nm : sweep) {
            auto r = popPool.runIndependentWorkload(nm, 60u);
            if (nm == 1u) base1Ips = r.aggregateGpuInsnsPerSec;
            r.scalingVs1Gpu = (base1Ips > 0.0) ? (r.aggregateGpuInsnsPerSec / base1Ips) : 1.0;
            r.efficiencyPerEngineGpu = r.scalingVs1Gpu / static_cast<double>(nm);
            if (r.verifiedOk != nm || r.maxStatusCode != 0u) failures++;
            popRows.push_back(r);

            [popRowsJson addObject:@{
                @"machines": @(r.machines),
                @"tgSize": @(r.tgSize),
                @"insnsPerMachine": @(r.insnsPerMachine),
                @"totalInstructions": @(r.totalInstructions),
                @"totalCycles": @(r.totalCycles),
                @"verifiedOk": @(r.verifiedOk),
                @"allVerified": @(r.verifiedOk == r.machines),
                @"setupMs": @(safeFinite(r.setupMs)),
                @"wallMs": @(safeFinite(r.wallMs)),
                @"gpuMs": @(safeFinite(r.gpuMs)),
                @"hostOrchMs": @(safeFinite(r.hostOrchMs)),
                @"aggregateGpuInsnsPerSec": @(safeFinite(r.aggregateGpuInsnsPerSec)),
                @"aggregateWallInsnsPerSec": @(safeFinite(r.aggregateWallInsnsPerSec)),
                @"scalingVs1Gpu": @(safeFinite(r.scalingVs1Gpu)),
                @"efficiencyPerEngineGpu": @(safeFinite(r.efficiencyPerEngineGpu)),
                @"committedParticleRamBytes": @(r.committedParticleRamBytes),
                @"allocatedPoolBytes": @(r.allocatedPoolBytes),
            }];
        }

        if (!popRows.empty()) {
            popKneeMachines = popRows[0].machines;
            popKneeIps = popRows[0].aggregateGpuInsnsPerSec;
            popOptMachines = popRows[0].machines;
            popOptIps = popRows[0].aggregateGpuInsnsPerSec;
            for (const auto& r : popRows) {
                if (r.efficiencyPerEngineGpu >= 0.65) {
                    popKneeMachines = r.machines;
                    popKneeIps = r.aggregateGpuInsnsPerSec;
                }
                if (r.aggregateGpuInsnsPerSec > popOptIps) {
                    popOptMachines = r.machines;
                    popOptIps = r.aggregateGpuInsnsPerSec;
                }
            }
            popOptGainOverKnee = (popKneeIps > 0.0) ? (popOptIps / popKneeIps) : 1.0;
        }
    }

    // ------------------------------------------------------------------------
    // Assemble Complete Hardware Receipt JSON
    // ------------------------------------------------------------------------
    const uint32_t a0Lut5Ops = ctx.baseA0Cfg.n_luts_fetch + ctx.baseA0Cfg.n_luts_pre + ctx.baseA0Cfg.n_luts_post;
    const uint32_t a0TgBarriers = ctx.baseA0Cfg.n_epochs_fetch + ctx.baseA0Cfg.n_epochs_pre + ctx.baseA0Cfg.n_epochs_post;

    NSDictionary* report = @{
        @"schema": @"aquarius.metal-a0-hardware-verify.v1",
        @"ok": @(failures == 0),
        @"allPassed": @(failures == 0),
        @"failures": @(failures),
        @"metalAvailable": @YES,
        @"gpuDevice": device.name ?: @"Apple Metal GPU",
        @"maxThreadsPerThreadgroup": @(static_cast<unsigned long>(device.maxThreadsPerThreadgroup.width)),
        @"maxThreadgroupMemoryLength": @(static_cast<unsigned long>(device.maxThreadgroupMemoryLength)),
        @"recommendedMaxWorkingSetSize": @(static_cast<unsigned long long>(device.recommendedMaxWorkingSetSize)),
        @"psoMaxThreads": @{
            @"baselinePassH": @(static_cast<unsigned long>(ctx.pStepBaselineH.maxTotalThreadsPerThreadgroup)),
            @"a0Lut5PassH": @(static_cast<unsigned long>(ctx.pStepA0Lut5H.maxTotalThreadsPerThreadgroup)),
            @"a0Lut5PassD": @(static_cast<unsigned long>(ctx.pStepA0Lut5D.maxTotalThreadsPerThreadgroup)),
            @"a0Lut5PopulationPassH": @(static_cast<unsigned long>(ctx.pStepPopA0Lut5H.maxTotalThreadsPerThreadgroup)),
        },
        @"setupTimingMs": @{
            @"loadIrAndGeometryMs": @(safeFinite(ctx.loadIrAndGeometryMs)),
            @"loadA0ScheduleMs": @(safeFinite(ctx.loadA0ScheduleMs)),
            @"metalCompileMs": @(safeFinite(ctx.metalCompileMs)),
            @"uploadTablesMs": @(safeFinite(ctx.uploadTablesMs)),
            @"populationPoolAllocMs": @(safeFinite(popPoolAllocMs)),
        },
        @"a0ScheduleSummary": @{
            @"a0CompactWires": @(ctx.baseA0Cfg.total_compact_wires),
            @"a0Lut5Ops": @(a0Lut5Ops),
            @"a0TgBarriers": @(a0TgBarriers),
            @"baselineTgBarriers": @(503u),
            @"barrierReductionFactor": @(503.0 / static_cast<double>(std::max(1u, a0TgBarriers))),
            @"a0ScheduleTableBytes": @(ctx.a0ScheduleTableBytes()),
            @"baselineIrTableBytes": @(ctx.baselineIrTableBytes()),
        },
        @"directedParityPassH": @{
            @"baseline": dirBaseH,
            @"a0Lut5": dirA0H,
            @"bitExactMatch": @(directedBitExactH),
        },
        @"linuxComparisonPassH": @{
            @"baseline503": linuxBaseH,
            @"a0Lut5_35": linuxA0H,
            @"gpuSpeedup200": @(safeFinite(speedup200Gpu)),
            @"gpuSpeedupExtended": @(safeFinite(speedupExtGpu)),
        },
        @"passD_a0Lut5": passDReport,
        @"guestRamGrowthCheck": ramGrowReport,
        @"populationA0PassH": @{
            @"preallocatedReusablePool": @YES,
            @"maxPoolMachines": @(maxPop),
            @"poolPagesPerMachine": @(16u),
            @"countsIdleOrSeedWork": @NO,
            @"cappedByHostCpuCores": @NO,
            @"rows": popRowsJson,
        },
        @"performancePolicy007": @{
            @"chosenSingleMachineOperatingPoint": @{
                @"codec": @"pass_h",
                @"schedule": (speedupExtGpu >= 1.0) ? @"a0_lut5_35bar" : @"baseline_nand_503bar",
                @"tgSize": @(engH.tgSize),
                @"gpuSpeedupVsBaseline503": @(safeFinite(speedupExtGpu)),
                @"rationale": @"Same-device Metal GPU head-to-head selects fastest verified single-machine operating point with Pass H (24 B/word vs 28 B/word Pass D) and 9 KiB A0 TG SRAM (3.58x smaller than 32 KiB baseline).",
            },
            @"chosenPopulationOperatingPoint": @{
                @"economicKneeMachines": @(popKneeMachines),
                @"throughputOptimumMachines": @(popOptMachines),
                @"throughputOptimumAggregateGpuInsnsPerSec": @(safeFinite(popOptIps)),
                @"gainOptimumOverKneeRatio": @(safeFinite(popOptGainOverKnee)),
                @"stoppedAtEconomicKnee": @NO,
                @"countsIdleOrSeedWork": @NO,
                @"cappedByHostCpuCores": @NO,
            },
            @"densityAccounting": @{
                @"pass_h": @{
                    @"researchAlphabetBitsPerParticle": @(57.584962500721154),
                    @"activeProfileBitsPerParticle": @(56.584962500721154),
                    @"usableGuestPayloadBitsPerWord": @(32u),
                    @"residentBytesPerWord32": @(24u),
                    @"advertisesUnusedStateBitsAsGuestRam": @NO,
                },
                @"pass_d": @{
                    @"researchAlphabetBitsPerParticle": @(16.0),
                    @"activeProfileBitsPerParticle": @(16.0),
                    @"usableGuestPayloadBitsPerWord": @(32u),
                    @"residentBytesPerWord32": @(28u),
                    @"advertisesUnusedStateBitsAsGuestRam": @NO,
                },
            },
        },
    };

    std::string jsonStr = toJsonLine(report, true);
    if (!outPath.empty()) {
        std::ofstream ofs(outPath);
        if (!ofs) {
            std::fprintf(stderr, "WARNING: Failed to write report to %s\n", outPath.c_str());
        } else {
            ofs << jsonStr << "\n";
        }
    }
    std::printf("%s\n", jsonStr.c_str());
    return (failures == 0) ? 0 : 1;
}

// ============================================================================
// Persistent NDJSON Daemon Mode (`--serve`) — Compatible with R04 + A0 Population
// ============================================================================
static std::vector<uint8_t> decodeBase64(NSString* b64) {
    if (!b64) return {};
    NSData* d = [[NSData alloc] initWithBase64EncodedString:b64 options:0];
    if (!d) return {};
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(d.bytes);
    return std::vector<uint8_t>(ptr, ptr + d.length);
}

static NSString* encodeBase64(const std::vector<uint8_t>& v) {
    if (v.empty()) return @"";
    NSData* d = [NSData dataWithBytes:v.data() length:v.size()];
    return [d base64EncodedStringWithOptions:0];
}

static int runServeMode(id<MTLDevice> device, const std::string& runtimeDir, const std::string& laneDir,
                        MetalRv32A0Engine::CodecFamily fam, MetalRv32A0Engine::ScheduleMode sched,
                        uint32_t tg, uint32_t poolPages) {
    MetalA0SharedContext ctx;
    ctx.init(device, runtimeDir, laneDir, poolPages);

    MetalRv32A0Engine eng;
    eng.init(&ctx, fam, sched, tg, poolPages);

    std::unique_ptr<MetalA0PopulationPool> popPool;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        @autoreleasepool {
            NSError* err = nil;
            NSData* raw = [NSData dataWithBytes:line.data() length:line.size()];
            NSDictionary* req = [NSJSONSerialization JSONObjectWithData:raw options:0 error:&err];
            if (!req || ![req isKindOfClass:[NSDictionary class]]) {
                std::printf("{\"ok\":false,\"error\":\"invalid_json\"}\n");
                std::fflush(stdout);
                continue;
            }
            NSString* op = req[@"op"];
            if ([op isEqualToString:@"ping"]) {
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"gpuDevice": device.name ?: @"Apple Metal GPU",
                    @"codec": (fam == MetalRv32A0Engine::CodecFamily::PassD) ? @"pass_d" : @"pass_h",
                    @"scheduleMode": (eng.schedule == MetalRv32A0Engine::ScheduleMode::A0Lut5_35) ? @"a0_lut5_35bar" : @"baseline_nand_503bar",
                    @"tgSize": @(eng.tgSize),
                    @"ramBytes": @(eng.cfg.ram_bytes),
                    @"addrBits": @(eng.cfg.ram_addr_bits),
                    @"poolCapacityPages": @(eng.cfg.pool_capacity_pages),
                    @"compileMs": @(safeFinite(eng.timing.compileMs)),
                    @"observation": eng.buildObservationDict(),
                }).c_str());
            } else if ([op isEqualToString:@"loadKernel"]) {
                std::vector<uint8_t> img = req[@"imagePath"]
                    ? readBinFile([req[@"imagePath"] UTF8String])
                    : decodeBase64(req[@"imageBase64"]);
                std::vector<uint8_t> dtb = req[@"dtbPath"]
                    ? readBinFile([req[@"dtbPath"] UTF8String])
                    : decodeBase64(req[@"dtbBase64"]);
                eng.loadKernel(img, dtb);
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"entryPc": @(eng.entryPc),
                    @"dtbPa": @(eng.dtbPa),
                    @"loadMs": @(safeFinite(eng.timing.loadMs)),
                }).c_str());
            } else if ([op isEqualToString:@"readMemory"]) {
                uint32_t addr = [req[@"physAddr"] unsignedIntValue];
                uint32_t len = req[@"length"] ? [req[@"length"] unsignedIntValue] : 4u;
                auto bytes = eng.readMemoryBytes(addr, len);
                std::printf("%s\n", toJsonLine(@{ @"ok": @YES, @"dataBase64": encodeBase64(bytes) }).c_str());
            } else if ([op isEqualToString:@"writeMemory"]) {
                uint32_t addr = [req[@"physAddr"] unsignedIntValue];
                auto bytes = decodeBase64(req[@"dataBase64"]);
                eng.writeMemoryBytes(addr, bytes.data(), bytes.size());
                std::printf("{\"ok\":true}\n");
            } else if ([op isEqualToString:@"growMemory"]) {
                uint32_t newBytes = [req[@"newGuestBytes"] unsignedIntValue];
                auto g = eng.growGuestRam(newBytes);
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"oldBytes": @(g.oldBytes),
                    @"newBytes": @(g.newBytes),
                    @"addrBits": @(g.addrBits),
                }).c_str());
            } else if ([op isEqualToString:@"resetCold"]) {
                uint32_t epc = req[@"entryPc"] ? [req[@"entryPc"] unsignedIntValue] : 0u;
                eng.resetCold(epc);
                std::printf("%s\n", toJsonLine(@{ @"ok": @YES, @"resetMs": @(safeFinite(eng.timing.resetMs)) }).c_str());
            } else if ([op isEqualToString:@"advance"]) {
                uint32_t maxI = req[@"maxInstructions"] ? [req[@"maxInstructions"] unsignedIntValue] : 1u;
                uint32_t maxC = req[@"maxCycles"] ? [req[@"maxCycles"] unsignedIntValue] : 0xFFFFFFFFu;
                uint32_t batch = req[@"batchSize"] ? [req[@"batchSize"] unsignedIntValue] : 0u;
                bool stopSys = req[@"stopOnSyscon"] ? [req[@"stopOnSyscon"] boolValue] : false;
                bool stopPrompt = req[@"stopAtPrompt"] ? [req[@"stopAtPrompt"] boolValue] : false;
                auto r = eng.advance(maxI, maxC, batch, stopSys, stopPrompt);
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"instructions": @(r.instructions),
                    @"cycles": @(r.cycles),
                    @"elapsedMs": @(safeFinite(r.wallMs)),
                    @"gpuKernelMs": @(safeFinite(r.gpuMs)),
                    @"hostOrchestrationMs": @(safeFinite(r.hostOrchMs)),
                    @"dispatches": @(r.dispatches),
                    @"statusCode": @(r.statusCode),
                    @"sysconWritten": @(r.sysconWritten),
                    @"sysconVal": @(r.sysconVal),
                    @"promptReached": @(r.promptReached),
                    @"uartTxBase64": encodeBase64(r.uartTx),
                }).c_str());
            } else if ([op isEqualToString:@"runPopulation"]) {
                uint32_t nMachines = req[@"machines"] ? [req[@"machines"] unsignedIntValue] : 8u;
                uint32_t loopIters = req[@"loopIters"] ? [req[@"loopIters"] unsignedIntValue] : 60u;
                if (!popPool || popPool->maxMachines < nMachines) {
                    popPool = std::make_unique<MetalA0PopulationPool>();
                    popPool->init(&ctx, std::max(32u, nMachines), 16u, tg);
                }
                auto r = popPool->runIndependentWorkload(nMachines, loopIters);
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @(r.verifiedOk == r.machines && r.maxStatusCode == 0u),
                    @"machines": @(r.machines),
                    @"verifiedOk": @(r.verifiedOk),
                    @"totalInstructions": @(r.totalInstructions),
                    @"totalCycles": @(r.totalCycles),
                    @"setupMs": @(safeFinite(r.setupMs)),
                    @"wallMs": @(safeFinite(r.wallMs)),
                    @"gpuMs": @(safeFinite(r.gpuMs)),
                    @"hostOrchMs": @(safeFinite(r.hostOrchMs)),
                    @"aggregateGpuInsnsPerSec": @(safeFinite(r.aggregateGpuInsnsPerSec)),
                }).c_str());
            } else if ([op isEqualToString:@"readUart"]) {
                NSString* b64 = encodeBase64(eng.hostUartTxAccum);
                eng.hostUartTxAccum.clear();
                std::printf("%s\n", toJsonLine(@{ @"ok": @YES, @"dataBase64": b64 }).c_str());
            } else if ([op isEqualToString:@"writeUart"]) {
                auto bytes = decodeBase64(req[@"dataBase64"]);
                eng.writeUart(bytes.data(), bytes.size());
                std::printf("{\"ok\":true}\n");
            } else if ([op isEqualToString:@"snapshot"]) {
                auto s = eng.snapshot();
                NSMutableArray* xArr = [NSMutableArray arrayWithCapacity:32];
                for (int i = 0; i < 32; i++) [xArr addObject:@(s.x[i])];
                std::printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"snapshot": @{
                        @"x": xArr,
                        @"pc": @(s.pc),
                        @"priv": @(s.priv),
                        @"wfi": @(s.wfi),
                        @"mstatus": @(s.mstatus),
                        @"mie": @(s.mie),
                        @"mtvec": @(s.mtvec),
                        @"mcounteren": @(s.mcounteren),
                        @"mcountinhibit": @(s.mcountinhibit),
                        @"mscratch": @(s.mscratch),
                        @"mepc": @(s.mepc),
                        @"mcause": @(s.mcause),
                        @"mtval": @(s.mtval),
                        @"mcycle": [NSString stringWithFormat:@"%llu", static_cast<unsigned long long>(s.mcycle)],
                        @"minstret": [NSString stringWithFormat:@"%llu", static_cast<unsigned long long>(s.minstret)],
                        @"mtime": [NSString stringWithFormat:@"%llu", static_cast<unsigned long long>(s.mtime)],
                        @"mtimecmp": [NSString stringWithFormat:@"%llu", static_cast<unsigned long long>(s.mtimecmp)],
                        @"msip": @(s.msip),
                        @"lr_valid": @(s.lr_valid),
                        @"lr_addr": @(s.lr_addr),
                        @"ext_meip": @(s.ext_meip),
                        @"uart_rx_valid": @(s.uart_rx_valid),
                        @"uart_rx_byte": @(s.uart_rx_byte),
                        @"uart_tx_valid": @(s.uart_tx_valid),
                        @"uart_tx_byte": @(s.uart_tx_byte),
                        @"syscon_val": @(s.syscon_val),
                        @"syscon_written": @(s.syscon_written),
                    }
                }).c_str());
            } else if ([op isEqualToString:@"computeStateSha256"]) {
                std::string sha = eng.computeStateSha256();
                std::printf("%s\n", toJsonLine(@{ @"ok": @YES, @"sha256": [NSString stringWithUTF8String:sha.c_str()] }).c_str());
            } else if ([op isEqualToString:@"observe"]) {
                std::printf("%s\n", toJsonLine(@{ @"ok": @YES, @"observation": eng.buildObservationDict() }).c_str());
            } else if ([op isEqualToString:@"dispose"]) {
                std::printf("{\"ok\":true}\n");
                std::fflush(stdout);
                break;
            } else {
                std::printf("{\"ok\":false,\"error\":\"unknown_op\"}\n");
            }
            std::fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode        = "--probe";
        std::string runtimeDir  = "worktrees/aquarius-engine/aquarius/engine/runtime";
        std::string laneDir     = "lanes/gpu-optimization";
        std::string codecStr    = "pass_h";
        std::string schedStr    = "a0_lut5";
        std::string outPath;
        uint32_t tgSize         = 256u;
        uint32_t insns          = 2000u;
        uint32_t poolPages      = 1536u;
        uint32_t maxPop         = 32u;
        bool includePassD       = true;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--probe" || a == "--verify-a0" || a == "--serve") mode = a;
            else if (a == "--runtime-dir" && i + 1 < argc) runtimeDir = argv[++i];
            else if (a == "--lane-dir" && i + 1 < argc) laneDir = argv[++i];
            else if (a == "--codec" && i + 1 < argc) codecStr = argv[++i];
            else if (a == "--schedule" && i + 1 < argc) schedStr = argv[++i];
            else if (a == "--tg-size" && i + 1 < argc) tgSize = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--insns" && i + 1 < argc) insns = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--pool-pages" && i + 1 < argc) poolPages = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--max-pop" && i + 1 < argc) maxPop = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--skip-pass-d") includePassD = false;
            else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::printf("{\"ok\":false,\"metalAvailable\":false,\"reason\":\"MTLCreateSystemDefaultDevice returned nil (IOKit unavailable in current sandbox)\"}\n");
            return (mode == "--probe") ? 0 : 1;
        }

        if (mode == "--probe") {
            std::printf("{\"ok\":true,\"metalAvailable\":true,\"gpuDevice\":\"%s\",\"maxThreadsPerThreadgroup\":%lu,\"maxThreadgroupMemoryLength\":%lu,\"recommendedMaxWorkingSetSize\":%llu}\n",
                        [[device name] UTF8String],
                        static_cast<unsigned long>([device maxThreadsPerThreadgroup].width),
                        static_cast<unsigned long>([device maxThreadgroupMemoryLength]),
                        static_cast<unsigned long long>([device recommendedMaxWorkingSetSize]));
            return 0;
        }

        try {
            if (mode == "--serve") {
                auto fam = (codecStr == "pass_d") ? MetalRv32A0Engine::CodecFamily::PassD : MetalRv32A0Engine::CodecFamily::PassH;
                auto sc  = (schedStr == "baseline") ? MetalRv32A0Engine::ScheduleMode::Baseline503 : MetalRv32A0Engine::ScheduleMode::A0Lut5_35;
                return runServeMode(device, runtimeDir, laneDir, fam, sc, tgSize, poolPages);
            }
            return runVerifyA0Suite(device, runtimeDir, laneDir, tgSize, insns, poolPages, maxPop, includePassD, outPath);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", ex.what());
            return 2;
        }
    }
}
