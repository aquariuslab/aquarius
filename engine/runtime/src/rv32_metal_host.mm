// ============================================================================
// Aquarius R04/R05 Native Metal GPU Host Adapter (`rv32_metal_host.mm`)
//
// Drives the canonical RV32IMA levelized IR + Pass H / Pass D geometric
// particle codecs on Apple Silicon Metal GPU with strict GPU-private particle
// state ownership (`MTLResourceStorageModePrivate`), hardware GPU timestamps
// (`GPUStartTime`/`GPUEndTime`), and two interfaces:
//
//   1. `--verify`: Self-contained verification & benchmark suite:
//        - Directed dependent RV32IMA+M+UART+SYSCON+misaligned-RAM journey
//        - Frozen Linux 6.5.12 cold boot verification at insn=0 and insn=200
//          against canonical C oracle SHA-256 hashes (both Pass H & Pass D)
//        - Fused vs per-cycle dispatch + TG_SIZE sweep + extended boot window
//          separating GPU hardware compute time from host orchestration overhead
//   2. `--serve`: Persistent NDJSON stdio protocol consumed by TypeScript
//      `MetalParticleRv32Adapter` (zero restart overhead across API calls).
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

static constexpr uint32_t RV32_RAM_BASE        = 0x80000000u;
static constexpr uint32_t RV32_PAGE_WORDS      = 1024u;
static constexpr uint32_t RV32_PAGE_SHIFT      = 10u;
static constexpr uint32_t RV32_UART_BUF_CAP    = 4096u;

static const char* EXPECTED_INSN0_SHA256 =
    "af8982f5042a851c4cb35eba281ce82e3efaad6c6819e4555926c058d05f5ad4";
static const char* EXPECTED_INSN200_SHA256 =
    "03bdf588f8e810b4ce4208f12dff71be49756e196ba12189b75bbe93c3324602";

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
static_assert(sizeof(Rv32GpuState) == 248, "Rv32GpuState size");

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
// File & Crypto Helpers
// ============================================================================
static std::vector<uint8_t> readBinFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fprintf(stderr, "ERROR: Failed to open binary file: %s\n", path.c_str());
        exit(2);
    }
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static std::string readTextFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        fprintf(stderr, "ERROR: Failed to open text file: %s\n", path.c_str());
        exit(2);
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static NSDictionary* readJsonDict(const std::string& path) {
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!data) {
        fprintf(stderr, "ERROR: Failed to read JSON: %s\n", path.c_str());
        exit(2);
    }
    NSError* err = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
        fprintf(stderr, "ERROR: Invalid JSON in %s: %s\n", path.c_str(), err.description.UTF8String);
        exit(2);
    }
    return (NSDictionary*)obj;
}

static std::string computeCanonicalStateSha256(const Rv32ArchSnapshotGpu& st, const uint32_t* ramWords, size_t ramWordCount) {
    uint8_t hdr[178];
    size_t off = 0;
    auto putU32 = [&](uint32_t v) {
        hdr[off + 0] = (uint8_t)(v & 0xFFu);
        hdr[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
        hdr[off + 2] = (uint8_t)((v >> 16) & 0xFFu);
        hdr[off + 3] = (uint8_t)((v >> 24) & 0xFFu);
        off += 4;
    };
    auto putU64 = [&](uint64_t v) {
        putU32((uint32_t)(v & 0xFFFFFFFFull));
        putU32((uint32_t)(v >> 32));
    };
    for (int r = 0; r < 32; r++) putU32(st.x[r]);
    putU32(st.pc);
    hdr[off++] = (uint8_t)(st.priv & 0xFFu);
    hdr[off++] = (uint8_t)(st.wfi & 0xFFu);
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
    CC_SHA256_Update(&ctx, hdr, (CC_LONG)off);
    CC_SHA256_Update(&ctx, ramWords, (CC_LONG)(ramWordCount * sizeof(uint32_t)));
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

// ============================================================================
// Metal GPU RV32 Engine Class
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

class MetalRv32Engine {
public:
    enum class CodecFamily { PassH, PassD };

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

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
    id<MTLComputePipelineState> pStepFusedH = nil;
    id<MTLComputePipelineState> pStepFusedD = nil;
    id<MTLComputePipelineState> pExportSnapH = nil;
    id<MTLComputePipelineState> pExportSnapD = nil;
    id<MTLComputePipelineState> pExportRamH = nil;
    id<MTLComputePipelineState> pExportRamD = nil;

    // Constant & read-only GPU-private IR / geometry tables
    Rv32GpuConfig cfg = {};
    PassHParams hp = {};
    PassDConstants dc = {};

    id<MTLBuffer> bCfg = nil;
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

    // GPU-private authoritative machine state buffers (CPU cannot dereference!)
    id<MTLBuffer> bSig = nil;
    id<MTLBuffer> bCoreCoordsH = nil;
    id<MTLBuffer> bCoreCoordsD = nil;
    id<MTLBuffer> bPageTable = nil;
    id<MTLBuffer> bDirtyPages = nil;
    id<MTLBuffer> bRamPoolH = nil;
    id<MTLBuffer> bRamPoolD = nil;

    // Shared control / IO / read-only snapshot projection buffers
    id<MTLBuffer> bState = nil;
    id<MTLBuffer> bUartRx = nil;
    id<MTLBuffer> bUartTx = nil;
    id<MTLBuffer> bSnapOut = nil;
    id<MTLBuffer> bDenseRamOut = nil;

    CodecFamily codec = CodecFamily::PassH;
    uint32_t tgSize = 64;
    uint32_t poolCapacityPages = 1536; // 6 MiB committed page pool on GPU (expandable to 4096 = 16 MiB)
    uint32_t coreJunctions = 41667;
    uint64_t ramLogicalJunctions = 671088512ull;

    std::vector<uint8_t> loadedImage;
    std::vector<uint8_t> loadedDtb;
    uint32_t entryPc = RV32_RAM_BASE;
    uint32_t dtbPa = 0;
    std::vector<uint8_t> hostUartTxAccum;
    std::string uartPromptTail;
    bool promptReachedInRun = false;

    TimingBreakdown timing;

    id<MTLBuffer> uploadPrivate(const void* data, size_t len) {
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

    id<MTLComputePipelineState> makePipe(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "ERROR: Missing Metal kernel function %s\n", name);
            exit(2);
        }
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "ERROR: Pipeline creation failed for %s: %s\n", name, err.description.UTF8String);
            exit(2);
        }
        return p;
    }

    void init(const std::string& runtimeDir, const std::string& gpuMetalPath, CodecFamily codecFam, uint32_t tg, uint32_t poolPages) {
        codec = codecFam;
        tgSize = tg;
        poolCapacityPages = poolPages;

        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "ERROR: No local Metal GPU device available.\n");
            exit(3);
        }
        queue = [device newCommandQueue];

        auto tComp0 = std::chrono::steady_clock::now();

        // Assemble Metal source directly from staged pass_d.metal + pass_gh.metal + lanes/gpu kernel
        std::string metalDir = runtimeDir + "/kernels/metal";
        std::string passD = readTextFile(metalDir + "/pass_d.metal");
        std::string fibInc = readTextFile(metalDir + "/fib200_a10.metal.inc");
        const std::string incNeedle = "#include \"fib200_a10.metal.inc\"";
        size_t pos = passD.find(incNeedle);
        if (pos != std::string::npos) passD.replace(pos, incNeedle.size(), fibInc);

        std::string passGH = readTextFile(metalDir + "/pass_gh.metal");
        std::string rv32Src = readTextFile(gpuMetalPath);

        std::string combined = passD + "\n// --- STAGED PASS G/H ---\n" + passGH + "\n// --- RV32 PARTICLE GPU ---\n" + rv32Src;

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:combined.c_str()] options:opts error:&err];
        if (!library) {
            fprintf(stderr, "ERROR: Metal shader compile failed:\n%s\n", err.description.UTF8String);
            exit(2);
        }

        pInitPageTable = makePipe("rv32_gpu_init_page_table");
        pClearPoolH    = makePipe("rv32_gpu_clear_pool_steps_h");
        pClearPoolD    = makePipe("rv32_gpu_clear_pool_steps_d");
        pAllocPages    = makePipe("rv32_gpu_alloc_pages");
        pBulkEncodeH   = makePipe("rv32_gpu_bulk_encode_words_h");
        pBulkEncodeD   = makePipe("rv32_gpu_bulk_encode_words_d");
        pWriteBytesH   = makePipe("rv32_gpu_write_bytes_h");
        pWriteBytesD   = makePipe("rv32_gpu_write_bytes_d");
        pResetH        = makePipe("rv32_gpu_reset_cold_h");
        pResetD        = makePipe("rv32_gpu_reset_cold_d");
        pStepFusedH    = makePipe("rv32_gpu_step_fused_h");
        pStepFusedD    = makePipe("rv32_gpu_step_fused_d");
        pExportSnapH   = makePipe("rv32_gpu_export_snapshot_h");
        pExportSnapD   = makePipe("rv32_gpu_export_snapshot_d");
        pExportRamH    = makePipe("rv32_gpu_export_ram_h");
        pExportRamD    = makePipe("rv32_gpu_export_ram_d");

        auto tComp1 = std::chrono::steady_clock::now();
        timing.compileMs = std::chrono::duration<double, std::milli>(tComp1 - tComp0).count();

        // Load canonical RV32 IR manifest, levels, gates, latches
        std::string irDir = runtimeDir + "/fixtures/rv32-ir";
        NSDictionary* manifest = readJsonDict(irDir + "/manifest.json");
        NSDictionary* levelsJson = readJsonDict(irDir + "/levels.json");

        NSDictionary* counts = manifest[@"counts"];
        NSDictionary* ext = manifest[@"external_wires"];
        NSDictionary* bus = manifest[@"bus_io"];
        NSDictionary* mem = manifest[@"memory"];
        NSDictionary* arch = manifest[@"arch_state"];

        cfg.total_signals = [counts[@"total_signals"] unsignedIntValue];
        cfg.total_latches = [counts[@"total_latches"] unsignedIntValue];
        cfg.latch_words = (cfg.total_latches + 31u) / 32u;
        cfg.ram_addr_bits = [mem[@"ram_addr_bits"] unsignedIntValue];
        cfg.ram_words = [mem[@"ram_words"] unsignedIntValue];
        cfg.ram_bytes = [mem[@"ram_bytes"] unsignedIntValue];
        cfg.num_guest_pages = cfg.ram_words >> RV32_PAGE_SHIFT;
        cfg.pool_capacity_pages = std::min(poolCapacityPages, cfg.num_guest_pages);
        cfg.erasure_mode = 0u;
        coreJunctions = [counts[@"total_core_junctions"] unsignedIntValue];
        ramLogicalJunctions = [mem[@"total_ram_junctions"] unsignedLongLongValue];

        cfg.ext_const0 = [ext[@"const0"] unsignedIntValue];
        cfg.ext_const1 = [ext[@"const1"] unsignedIntValue];
        cfg.ext_phi1 = [ext[@"phi1"] unsignedIntValue];
        cfg.ext_phi2 = [ext[@"phi2"] unsignedIntValue];
        cfg.ext_instr_base = [ext[@"instr_base"] unsignedIntValue];
        cfg.ext_mem_in_base = [ext[@"mem_in_base"] unsignedIntValue];
        cfg.ext_meip = [ext[@"meip"] unsignedIntValue];

        cfg.bus_need_fetch = [bus[@"need_fetch"] unsignedIntValue];
        cfg.bus_mem_read_ram = [bus[@"mem_read_ram"] unsignedIntValue];
        cfg.bus_mem_read_uart = [bus[@"mem_read_uart"] unsignedIntValue];
        cfg.bus_mem_write_ram = [bus[@"mem_write_ram"] unsignedIntValue];
        cfg.bus_mem_write_uart = [bus[@"mem_write_uart"] unsignedIntValue];
        cfg.bus_mem_write_syscon = [bus[@"mem_write_syscon"] unsignedIntValue];
        cfg.bus_mem_size0 = [bus[@"mem_size"][0] unsignedIntValue];
        cfg.bus_mem_size1 = [bus[@"mem_size"][1] unsignedIntValue];
        cfg.bus_m_active = [bus[@"m_active"] unsignedIntValue];
        for (int i = 0; i < 32; i++) {
            cfg.bus_mem_addr[i] = [bus[@"mem_addr"][i] unsignedIntValue];
            cfg.bus_mem_wdata[i] = [bus[@"mem_wdata"][i] unsignedIntValue];
        }

        cfg.pc_latch_offset = [arch[@"pc"][@"latch_offset"] unsignedIntValue];
        cfg.regs_latch_offset = [arch[@"regs"][@"latch_offset"] unsignedIntValue];
        cfg.priv_latch_offset = [arch[@"priv"][@"latch_offset"] unsignedIntValue];
        cfg.wfi_latch_offset = [arch[@"wfi"][@"latch_offset"] unsignedIntValue];
        cfg.mstatus_mie_off = [arch[@"mstatus"][@"mie"][@"latch_offset"] unsignedIntValue];
        cfg.mstatus_mpie_off = [arch[@"mstatus"][@"mpie"][@"latch_offset"] unsignedIntValue];
        cfg.mstatus_mpp_off = [arch[@"mstatus"][@"mpp"][@"latch_offset"] unsignedIntValue];
        cfg.mie_msie_off = [arch[@"mie"][@"msie"][@"latch_offset"] unsignedIntValue];
        cfg.mie_mtie_off = [arch[@"mie"][@"mtie"][@"latch_offset"] unsignedIntValue];
        cfg.mie_meie_off = [arch[@"mie"][@"meie"][@"latch_offset"] unsignedIntValue];
        cfg.mtvec_base_off = [arch[@"mtvec"][@"base"][@"latch_offset"] unsignedIntValue];
        cfg.mtvec_base_width = [arch[@"mtvec"][@"base"][@"width"] unsignedIntValue];
        cfg.mtvec_mode_off = [arch[@"mtvec"][@"mode"][@"latch_offset"] unsignedIntValue];
        cfg.mcounteren_off = [arch[@"mcounteren"][@"latch_offset"] unsignedIntValue];
        cfg.mcounteren_width = [arch[@"mcounteren"][@"width"] unsignedIntValue];
        cfg.mcountinhibit_cy_off = [arch[@"mcountinhibit"][@"cy"][@"latch_offset"] unsignedIntValue];
        cfg.mcountinhibit_ir_off = [arch[@"mcountinhibit"][@"ir"][@"latch_offset"] unsignedIntValue];
        cfg.mscratch_off = [arch[@"mscratch"][@"latch_offset"] unsignedIntValue];
        cfg.mepc_off = [arch[@"mepc"][@"latch_offset"] unsignedIntValue];
        cfg.mepc_width = [arch[@"mepc"][@"width"] unsignedIntValue];
        cfg.mcause_off = [arch[@"mcause"][@"latch_offset"] unsignedIntValue];
        cfg.mtval_off = [arch[@"mtval"][@"latch_offset"] unsignedIntValue];
        cfg.mcycle_off = [arch[@"mcycle"][@"latch_offset"] unsignedIntValue];
        cfg.minstret_off = [arch[@"minstret"][@"latch_offset"] unsignedIntValue];
        cfg.mtime_off = [arch[@"mtime"][@"latch_offset"] unsignedIntValue];
        cfg.mtimecmp_off = [arch[@"mtimecmp"][@"latch_offset"] unsignedIntValue];
        cfg.msip_off = [arch[@"msip"][@"latch_offset"] unsignedIntValue];
        cfg.lr_valid_off = [arch[@"lr_valid"][@"latch_offset"] unsignedIntValue];
        cfg.lr_addr_off = [arch[@"lr_addr"][@"latch_offset"] unsignedIntValue];
        cfg.lr_addr_width = [arch[@"lr_addr"][@"width"] unsignedIntValue];

        cfg.core_structural_evals_per_cycle = [counts[@"core_structural_evals_per_cycle"] unsignedIntValue];
        cfg.core_relax_evals_per_cycle = [counts[@"core_relax_evals_per_cycle"] unsignedIntValue];
        cfg.evals_per_word_read = [mem[@"evals_per_word_read"] unsignedIntValue];

        auto loadGates = [&](const std::string& binName) {
            auto raw = readBinFile(irDir + "/" + binName);
            size_t n = raw.size() / 6;
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw.data());
            std::vector<GateEntry> out(n);
            for (size_t i = 0; i < n; i++) {
                out[i] = { u16[i * 3 + 0], u16[i * 3 + 1], u16[i * 3 + 2], 0 };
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

        cfg.num_levels_fetch = (uint32_t)lFetch.size();
        cfg.num_levels_pre   = (uint32_t)lPre.size();
        cfg.num_levels_post  = (uint32_t)lPost.size();

        auto lRaw = readBinFile(irDir + "/latches.bin");
        size_t nLatches = lRaw.size() / 20;
        const uint16_t* lu16 = reinterpret_cast<const uint16_t*>(lRaw.data());
        std::vector<LatchEntry> latches(nLatches);
        for (size_t i = 0; i < nLatches; i++) {
            latches[i] = {
                lu16[i*10+0], lu16[i*10+1], lu16[i*10+2], lu16[i*10+3],
                lu16[i*10+4], lu16[i*10+5], lu16[i*10+6], lu16[i*10+7],
                lu16[i*10+8], lu16[i*10+9], 0, 0
            };
        }

        // Lossless wire-index compaction: 9,726 latch-internal wires (sm/rm/qm/qmb/ss/rs)
        // execute purely in registers during 4-phase relaxation and are never read by
        // combinational gates. Compacting the remaining 32,010 active wires into [0..32009]
        // fits the ENTIRE signal state inside Apple Silicon's 32 KiB on-chip threadgroup SRAM!
        std::vector<int32_t> wireMap(cfg.total_signals, -1);
        uint32_t nextCompact = 0;
        auto remap = [&](uint32_t oldW) -> uint16_t {
            if (wireMap[oldW] < 0) wireMap[oldW] = (int32_t)(nextCompact++);
            return (uint16_t)wireMap[oldW];
        };
        // Keep external wires 0..68 identity-mapped and contiguous (instr_base+0..31, mem_in_base+0..31)
        uint32_t extCount = [ext[@"count"] unsignedIntValue];
        for (uint32_t i = 0; i < extCount; i++) {
            wireMap[i] = (int32_t)(nextCompact++);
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
        for (int i = 0; i < 32; i++) {
            cfg.bus_mem_addr[i]  = remap(cfg.bus_mem_addr[i]);
            cfg.bus_mem_wdata[i] = remap(cfg.bus_mem_wdata[i]);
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
            fprintf(stderr, "ERROR: Compact active wire count %u exceeds 32016 threadgroup SRAM cap\n", nextCompact);
            exit(2);
        }
        cfg.total_signals = nextCompact;

        // Clamp tgSize to pipeline hardware limit (with 32 KiB TG SRAM)
        id<MTLComputePipelineState> stepPipe = (codec == CodecFamily::PassH) ? pStepFusedH : pStepFusedD;
        uint32_t maxTg = (uint32_t)stepPipe.maxTotalThreadsPerThreadgroup;
        if (tgSize > maxTg) tgSize = maxTg;

        // Upload read-only compacted IR tables into GPU-private memory
        bCfg         = [device newBufferWithBytes:&cfg length:sizeof(cfg) options:MTLResourceStorageModeShared];
        bGatesFetch  = uploadPrivate(gFetch.data(), gFetch.size() * sizeof(GateEntry));
        bLevelsFetch = uploadPrivate(lFetch.data(), lFetch.size() * sizeof(LevelSlice));
        bGatesPre    = uploadPrivate(gPre.data(), gPre.size() * sizeof(GateEntry));
        bLevelsPre   = uploadPrivate(lPre.data(), lPre.size() * sizeof(LevelSlice));
        bGatesPost   = uploadPrivate(gPost.data(), gPost.size() * sizeof(GateEntry));
        bLevelsPost  = uploadPrivate(lPost.data(), lPost.size() * sizeof(LevelSlice));
        bLatches     = uploadPrivate(latches.data(), latches.size() * sizeof(LatchEntry));

        // Load staged R02 geometry tables (Pass H + Pass D)
        std::string geomDir = runtimeDir + "/fixtures/geometry";
        NSDictionary* tMan = readJsonDict(geomDir + "/tables_manifest.json");
        NSDictionary* ph = tMan[@"pass_h"];
        for (int i = 0; i < 5; i++) hp.poly_om[i] = [ph[@"poly_om"][i] floatValue];
        for (int i = 0; i < 2; i++) hp.r_params[i] = [ph[@"r_params"][i] floatValue];
        for (int i = 0; i < 10; i++) hp.scales[i] = [ph[@"scales"][i] floatValue];
        for (int i = 0; i < 12; i++) {
            hp.v_xring[i] = [ph[@"v_xring"][i] floatValue];
            hp.v_yring[i] = [ph[@"v_yring"][i] floatValue];
        }
        hp.N = 1;
        hp.n_cycles = 1;
        hp.Bp = 18;
        hp.Bl = 20;
        hp.Ks = 32768;
        hp.use_vessel = 1;

        NSDictionary* pd = tMan[@"pass_d"];
        for (int i = 0; i < 5; i++) {
            dc.shell_a[i] = [pd[@"shell_a"][i] floatValue];
            dc.shell_inv_a[i] = [pd[@"shell_inv_a"][i] floatValue];
            dc.shell_om_tdt[i] = [pd[@"shell_om_tdt"][i] floatValue];
        }
        for (int i = 0; i < 12; i++) {
            dc.vessel_cos[i] = [pd[@"vessel_cos"][i] floatValue];
            dc.vessel_sin[i] = [pd[@"vessel_sin"][i] floatValue];
        }

        bHp = [device newBufferWithBytes:&hp length:sizeof(hp) options:MTLResourceStorageModeShared];
        bDc = [device newBufferWithBytes:&dc length:sizeof(dc) options:MTLResourceStorageModeShared];

        auto hTh  = readBinFile(geomDir + "/pass_h_tab_th.bin");
        auto hPsi = readBinFile(geomDir + "/pass_h_tab_psi.bin");
        auto dTh  = readBinFile(geomDir + "/pass_d_tab_th_f2.bin");
        auto dPsi = readBinFile(geomDir + "/pass_d_tab_psi_t_f2.bin");
        auto dSP  = readBinFile(geomDir + "/pass_d_sig_psi.bin");
        auto dSL  = readBinFile(geomDir + "/pass_d_sig_lam.bin");

        bHTabTh  = uploadPrivate(hTh.data(), hTh.size());
        bHTabPsi = uploadPrivate(hPsi.data(), hPsi.size());
        bDTabTh  = uploadPrivate(dTh.data(), dTh.size());
        bDTabPsi = uploadPrivate(dPsi.data(), dPsi.size());
        bDSigPsi = uploadPrivate(dSP.data(), dSP.size());
        bDSigLam = uploadPrivate(dSL.data(), dSL.size());

        // Allocate GPU-private authoritative machine state buffers
        bSig       = [device newBufferWithLength:cfg.total_signals options:MTLResourceStorageModePrivate];
        bPageTable = [device newBufferWithLength:cfg.num_guest_pages * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        bDirtyPages= [device newBufferWithLength:cfg.num_guest_pages options:MTLResourceStorageModePrivate];

        size_t poolWords = (size_t)cfg.pool_capacity_pages * RV32_PAGE_WORDS;
        if (codec == CodecFamily::PassH) {
            bCoreCoordsH = [device newBufferWithLength:cfg.latch_words * sizeof(ParticleWordH) options:MTLResourceStorageModePrivate];
            bRamPoolH    = [device newBufferWithLength:poolWords * sizeof(ParticleWordH) options:MTLResourceStorageModePrivate];
        } else {
            bCoreCoordsD = [device newBufferWithLength:cfg.latch_words * sizeof(ParticleWordD) options:MTLResourceStorageModePrivate];
            bRamPoolD    = [device newBufferWithLength:poolWords * sizeof(ParticleWordD) options:MTLResourceStorageModePrivate];
        }

        // Control / IO / Snapshot buffers
        bState       = [device newBufferWithLength:sizeof(Rv32GpuState) options:MTLResourceStorageModeShared];
        bUartRx      = [device newBufferWithLength:RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bUartTx      = [device newBufferWithLength:RV32_UART_BUF_CAP options:MTLResourceStorageModeShared];
        bSnapOut     = [device newBufferWithLength:sizeof(Rv32ArchSnapshotGpu) options:MTLResourceStorageModeShared];
        bDenseRamOut = [device newBufferWithLength:(size_t)cfg.ram_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(bState.contents, 0, sizeof(Rv32GpuState));
        reinterpret_cast<Rv32GpuState*>(bState.contents)->step_counter = 1;

        clearGpuMemoryPages();
    }

    void clearGpuMemoryPages() {
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        st->allocated_pages = 0;
        st->dirty_pages = 0;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:pInitPageTable];
        [enc setBuffer:bCfg offset:0 atIndex:0];
        [enc setBuffer:bPageTable offset:0 atIndex:1];
        [enc setBuffer:bDirtyPages offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cfg.num_guest_pages, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t totalPoolWords = cfg.pool_capacity_pages * RV32_PAGE_WORDS;
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:pClearPoolH];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:bRamPoolH offset:0 atIndex:1];
        } else {
            [enc setComputePipelineState:pClearPoolD];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:bRamPoolD offset:0 atIndex:1];
        }
        [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    void loadKernel(const std::vector<uint8_t>& image, const std::vector<uint8_t>& dtb) {
        auto t0 = std::chrono::steady_clock::now();
        loadedImage = image;
        loadedDtb = dtb;
        uint32_t dtbPtr = ((cfg.ram_bytes - (uint32_t)dtb.size() - 256u) & ~15u);
        entryPc = RV32_RAM_BASE;
        dtbPa = RV32_RAM_BASE + dtbPtr;
        auto t1 = std::chrono::steady_clock::now();
        timing.loadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void bulkLoadImageBytesToGpu(uint32_t ofs, const std::vector<uint8_t>& data) {
        if (data.empty()) return;
        // Pad to 4-byte aligned word array if aligned
        if ((ofs & 3u) == 0u && (data.size() & 3u) == 0u) {
            uint32_t baseWord = ofs >> 2u;
            uint32_t numWords = (uint32_t)(data.size() >> 2u);
            const uint32_t* words = reinterpret_cast<const uint32_t*>(data.data());

            // Collect non-zero guest page indices to allocate on GPU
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
            uint32_t baseStep = st->step_counter;
            st->step_counter += numWords;

            id<MTLBuffer> bPageList = [device newBufferWithBytes:pagesToAlloc.data()
                                                          length:pagesToAlloc.size() * sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSrcWords = [device newBufferWithBytes:words
                                                          length:numWords * sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];

            AllocPagesParams ap = { (uint32_t)pagesToAlloc.size(), 1u };
            BulkLoadParams lp = { baseWord, numWords, baseStep, 0u };

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pAllocPages];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            [enc setBuffer:bPageList offset:0 atIndex:2];
            [enc setBuffer:bPageTable offset:0 atIndex:3];
            [enc setBuffer:bDirtyPages offset:0 atIndex:4];
            [enc setBuffer:bState offset:0 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            if (codec == CodecFamily::PassH) {
                [enc setComputePipelineState:pBulkEncodeH];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:bHp offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc setBuffer:bHTabTh offset:0 atIndex:3];
                [enc setBuffer:bSrcWords offset:0 atIndex:4];
                [enc setBuffer:bPageTable offset:0 atIndex:5];
                [enc setBuffer:bRamPoolH offset:0 atIndex:6];
            } else {
                [enc setComputePipelineState:pBulkEncodeD];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:bDc offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc setBuffer:bDTabTh offset:0 atIndex:3];
                [enc setBuffer:bDSigPsi offset:0 atIndex:4];
                [enc setBuffer:bDSigLam offset:0 atIndex:5];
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
        id<MTLBuffer> bSrc = [device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        WriteBytesParams wp = { ofs, (uint32_t)len };

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:pWriteBytesH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bHp offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc setBuffer:bHTabTh offset:0 atIndex:3];
            [enc setBuffer:bHTabPsi offset:0 atIndex:4];
            [enc setBuffer:bSrc offset:0 atIndex:5];
            [enc setBuffer:bPageTable offset:0 atIndex:6];
            [enc setBuffer:bDirtyPages offset:0 atIndex:7];
            [enc setBuffer:bRamPoolH offset:0 atIndex:8];
            [enc setBuffer:bState offset:0 atIndex:9];
        } else {
            [enc setComputePipelineState:pWriteBytesD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bDc offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc setBuffer:bDTabTh offset:0 atIndex:3];
            [enc setBuffer:bDTabPsi offset:0 atIndex:4];
            [enc setBuffer:bDSigPsi offset:0 atIndex:5];
            [enc setBuffer:bDSigLam offset:0 atIndex:6];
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
            const size_t plen = 4u;
            if (s.size() >= plen && s.compare(s.size() - plen, plen, pat) == 0) {
                size_t pos = s.size() - plen;
                if (pos == 0 || s[pos - 1] == '\n' || s[pos - 1] == '\r') {
                    return true;
                }
            }
        }
        return false;
    }

    static bool hasRealShellPrompt(const std::string& s) {
        const char* patterns[2] = { "~ # ", "/ # " };
        for (const char* pat : patterns) {
            size_t pos = 0;
            while ((pos = s.find(pat, pos)) != std::string::npos) {
                if (pos == 0 || s[pos - 1] == '\n' || s[pos - 1] == '\r') {
                    return true;
                }
                pos += 1;
            }
        }
        return false;
    }

    void resetCold(uint32_t customEntryPc = 0) {
        auto t0 = std::chrono::steady_clock::now();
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
            bulkLoadImageBytesToGpu(0, loadedImage);
            bulkLoadImageBytesToGpu(dtbPa - RV32_RAM_BASE, loadedDtb);
        } else {
            clearGpuMemoryPages();
        }

        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        st->reset_entry_pc = (customEntryPc != 0u) ? customEntryPc : entryPc;
        st->reset_dtb_pa = dtbPa;
        st->has_linux_dtb = hasKernel ? 1u : 0u;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:pResetH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bHp offset:0 atIndex:1];
            [enc setBuffer:bHTabTh offset:0 atIndex:2];
            [enc setBuffer:bHTabPsi offset:0 atIndex:3];
            [enc setBuffer:bLatches offset:0 atIndex:4];
            [enc setBuffer:bSig offset:0 atIndex:5];
            [enc setBuffer:bCoreCoordsH offset:0 atIndex:6];
            [enc setBuffer:bState offset:0 atIndex:7];
        } else {
            [enc setComputePipelineState:pResetD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bDc offset:0 atIndex:1];
            [enc setBuffer:bDTabTh offset:0 atIndex:2];
            [enc setBuffer:bDTabPsi offset:0 atIndex:3];
            [enc setBuffer:bDSigPsi offset:0 atIndex:4];
            [enc setBuffer:bDSigLam offset:0 atIndex:5];
            [enc setBuffer:bLatches offset:0 atIndex:6];
            [enc setBuffer:bSig offset:0 atIndex:7];
            [enc setBuffer:bCoreCoordsD offset:0 atIndex:8];
            [enc setBuffer:bState offset:0 atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        auto t1 = std::chrono::steady_clock::now();
        timing.resetMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void writeUart(const uint8_t* bytes, size_t len) {
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        uint8_t* rx = reinterpret_cast<uint8_t*>(bUartRx.contents);
        for (size_t i = 0; i < len; i++) {
            rx[st->uart_rx_tail % RV32_UART_BUF_CAP] = bytes[i];
            st->uart_rx_tail += 1u;
        }
    }

    void growPoolCapacity(uint32_t newPoolPages) {
        uint32_t targetPages = std::min(std::max(newPoolPages, cfg.pool_capacity_pages), cfg.num_guest_pages);
        if (targetPages <= cfg.pool_capacity_pages) return;
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        uint32_t oldAllocatedPages = st->allocated_pages;
        uint32_t totalPoolWords = targetPages * RV32_PAGE_WORDS;

        if (codec == CodecFamily::PassH) {
            id<MTLBuffer> nextPool = [device newBufferWithLength:(size_t)totalPoolWords * sizeof(ParticleWordH)
                                                         options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pClearPoolH];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:nextPool offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (oldAllocatedPages > 0) {
                size_t copyBytes = (size_t)oldAllocatedPages * RV32_PAGE_WORDS * sizeof(ParticleWordH);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:bRamPoolH sourceOffset:0 toBuffer:nextPool destinationOffset:0 size:copyBytes];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            bRamPoolH = nextPool;
        } else {
            id<MTLBuffer> nextPool = [device newBufferWithLength:(size_t)totalPoolWords * sizeof(ParticleWordD)
                                                         options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pClearPoolD];
            [enc setBytes:&totalPoolWords length:sizeof(totalPoolWords) atIndex:0];
            [enc setBuffer:nextPool offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(totalPoolWords, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (oldAllocatedPages > 0) {
                size_t copyBytes = (size_t)oldAllocatedPages * RV32_PAGE_WORDS * sizeof(ParticleWordD);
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
        memcpy(bCfg.contents, &cfg, sizeof(cfg));
    }

    struct GrowRamResult {
        uint32_t oldBytes;
        uint32_t newBytes;
        uint32_t addrBits;
    };

    GrowRamResult growGuestRam(uint32_t newGuestBytes) {
        if (newGuestBytes < cfg.ram_bytes || (newGuestBytes & (newGuestBytes - 1u)) != 0u) {
            fprintf(stderr, "ERROR: Invalid growGuestRam target %u (current %u)\n", newGuestBytes, cfg.ram_bytes);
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
        memcpy(bCfg.contents, &cfg, sizeof(cfg));

        id<MTLBuffer> nextPageTable = [device newBufferWithLength:(size_t)newNumPages * sizeof(uint32_t)
                                                          options:MTLResourceStorageModePrivate];
        id<MTLBuffer> nextDirtyPages = [device newBufferWithLength:newNumPages
                                                           options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pInitPageTable];
        [enc setBuffer:bCfg offset:0 atIndex:0];
        [enc setBuffer:nextPageTable offset:0 atIndex:1];
        [enc setBuffer:nextDirtyPages offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(newNumPages, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:bPageTable sourceOffset:0 toBuffer:nextPageTable destinationOffset:0 size:(size_t)oldNumPages * sizeof(uint32_t)];
        [blit copyFromBuffer:bDirtyPages sourceOffset:0 toBuffer:nextDirtyPages destinationOffset:0 size:oldNumPages];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        bPageTable = nextPageTable;
        bDirtyPages = nextDirtyPages;
        bDenseRamOut = [device newBufferWithLength:(size_t)newWords * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];

        return { oldBytes, newGuestBytes, newAddrBits };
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
                       uint32_t batchInsns = 0, bool stopOnSyscon = false, bool stopAtPrompt = false) {
        AdvanceOut res;
        auto* st = reinterpret_cast<Rv32GpuState*>(bState.contents);
        uint32_t remInsns = maxInstructions;
        uint32_t remCycs = maxCycles;
        uint32_t chunkSize = (batchInsns == 0u)
            ? (stopAtPrompt ? (maxInstructions <= 256u ? 1u : 64u) : maxInstructions)
            : batchInsns;

        auto tWall0 = std::chrono::steady_clock::now();

        while (remInsns > 0 && remCycs > 0) {
            uint32_t thisInsns = std::min(remInsns, chunkSize);
            st->max_instructions = thisInsns;
            st->max_cycles = remCycs;
            st->stop_on_syscon = stopOnSyscon ? 1u : 0u;
            st->uart_tx_count = 0u;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (codec == CodecFamily::PassH) {
                [enc setComputePipelineState:pStepFusedH];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:bHp offset:0 atIndex:1];
                [enc setBuffer:bHTabTh offset:0 atIndex:2];
                [enc setBuffer:bHTabPsi offset:0 atIndex:3];
                [enc setBuffer:bGatesFetch offset:0 atIndex:4];
                [enc setBuffer:bLevelsFetch offset:0 atIndex:5];
                [enc setBuffer:bGatesPre offset:0 atIndex:6];
                [enc setBuffer:bLevelsPre offset:0 atIndex:7];
                [enc setBuffer:bGatesPost offset:0 atIndex:8];
                [enc setBuffer:bLevelsPost offset:0 atIndex:9];
                [enc setBuffer:bLatches offset:0 atIndex:10];
                [enc setBuffer:bSig offset:0 atIndex:11];
                [enc setBuffer:bCoreCoordsH offset:0 atIndex:12];
                [enc setBuffer:bPageTable offset:0 atIndex:13];
                [enc setBuffer:bDirtyPages offset:0 atIndex:14];
                [enc setBuffer:bRamPoolH offset:0 atIndex:15];
                [enc setBuffer:bUartRx offset:0 atIndex:16];
                [enc setBuffer:bUartTx offset:0 atIndex:17];
                [enc setBuffer:bState offset:0 atIndex:18];
            } else {
                [enc setComputePipelineState:pStepFusedD];
                [enc setBuffer:bCfg offset:0 atIndex:0];
                [enc setBuffer:bDc offset:0 atIndex:1];
                [enc setBuffer:bDTabTh offset:0 atIndex:2];
                [enc setBuffer:bDTabPsi offset:0 atIndex:3];
                [enc setBuffer:bDSigPsi offset:0 atIndex:4];
                [enc setBuffer:bDSigLam offset:0 atIndex:5];
                [enc setBuffer:bGatesFetch offset:0 atIndex:6];
                [enc setBuffer:bLevelsFetch offset:0 atIndex:7];
                [enc setBuffer:bGatesPre offset:0 atIndex:8];
                [enc setBuffer:bLevelsPre offset:0 atIndex:9];
                [enc setBuffer:bGatesPost offset:0 atIndex:10];
                [enc setBuffer:bLevelsPost offset:0 atIndex:11];
                [enc setBuffer:bLatches offset:0 atIndex:12];
                [enc setBuffer:bSig offset:0 atIndex:13];
                [enc setBuffer:bCoreCoordsD offset:0 atIndex:14];
                [enc setBuffer:bPageTable offset:0 atIndex:15];
                [enc setBuffer:bDirtyPages offset:0 atIndex:16];
                [enc setBuffer:bRamPoolD offset:0 atIndex:17];
                [enc setBuffer:bUartRx offset:0 atIndex:18];
                [enc setBuffer:bUartTx offset:0 atIndex:19];
                [enc setBuffer:bState offset:0 atIndex:20];
            }
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "ERROR: Metal command buffer error: %s\n", cb.error.description.UTF8String);
                res.statusCode = 99;
                break;
            }

            double gpuSec = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
            res.gpuMs += gpuSec * 1000.0;
            res.dispatches += 1u;
            timing.commandBuffersSubmitted += 1;
            timing.computeDispatches += 1;

            // Drain UART TX buffer
            bool hitPromptThisBatch = false;
            if (st->uart_tx_count > 0) {
                const uint8_t* tx = reinterpret_cast<const uint8_t*>(bUartTx.contents);
                res.uartTx.insert(res.uartTx.end(), tx, tx + st->uart_tx_count);
                hostUartTxAccum.insert(hostUartTxAccum.end(), tx, tx + st->uart_tx_count);
                for (uint32_t i = 0; i < st->uart_tx_count; i++) {
                    if (tx[i] != 0u) {
                        uartPromptTail.push_back((char)tx[i]);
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

            if (stopAtPrompt && hitPromptThisBatch) {
                break;
            }
            if (st->status_code == 1u && cfg.pool_capacity_pages < cfg.num_guest_pages) {
                // Auto-grow GPU-private demand pool without losing existing particle state
                uint32_t nextPool = std::min(cfg.num_guest_pages, std::max(cfg.pool_capacity_pages * 2u, cfg.pool_capacity_pages + 512u));
                growPoolCapacity(nextPool);
                st->status_code = 0u;
                res.statusCode = 0u;
                continue;
            }
            if (st->status_code == 3u) {
                // UART TX buffer drained above, continue!
                st->status_code = 0u;
                continue;
            }
            if (st->status_code != 0u) {
                break;
            }
            if (st->batch_cycles == 0u) break;
        }

        auto tWall1 = std::chrono::steady_clock::now();
        res.wallMs = std::chrono::duration<double, std::milli>(tWall1 - tWall0).count();
        res.hostOrchMs = std::max(0.0, res.wallMs - res.gpuMs);
        res.sysconWritten = (st->syscon_written != 0u);
        res.sysconVal = st->syscon_val;
        res.promptReached = promptReachedInRun;

        timing.hostWallExecMs += res.wallMs;
        timing.gpuKernelExecMs += res.gpuMs;
        timing.hostOrchestrationMs += res.hostOrchMs;
        return res;
    }

    Rv32ArchSnapshotGpu snapshot() {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:pExportSnapH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bHp offset:0 atIndex:1];
            [enc setBuffer:bHTabPsi offset:0 atIndex:2];
            [enc setBuffer:bCoreCoordsH offset:0 atIndex:3];
            [enc setBuffer:bState offset:0 atIndex:4];
            [enc setBuffer:bSnapOut offset:0 atIndex:5];
        } else {
            [enc setComputePipelineState:pExportSnapD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bDc offset:0 atIndex:1];
            [enc setBuffer:bDTabPsi offset:0 atIndex:2];
            [enc setBuffer:bDSigPsi offset:0 atIndex:3];
            [enc setBuffer:bDSigLam offset:0 atIndex:4];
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

    void exportDenseRamToShared() {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (codec == CodecFamily::PassH) {
            [enc setComputePipelineState:pExportRamH];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bHp offset:0 atIndex:1];
            [enc setBuffer:bHTabPsi offset:0 atIndex:2];
            [enc setBuffer:bPageTable offset:0 atIndex:3];
            [enc setBuffer:bRamPoolH offset:0 atIndex:4];
            [enc setBuffer:bDenseRamOut offset:0 atIndex:5];
        } else {
            [enc setComputePipelineState:pExportRamD];
            [enc setBuffer:bCfg offset:0 atIndex:0];
            [enc setBuffer:bDc offset:0 atIndex:1];
            [enc setBuffer:bDTabPsi offset:0 atIndex:2];
            [enc setBuffer:bDSigPsi offset:0 atIndex:3];
            [enc setBuffer:bDSigLam offset:0 atIndex:4];
            [enc setBuffer:bPageTable offset:0 atIndex:5];
            [enc setBuffer:bRamPoolD offset:0 atIndex:6];
            [enc setBuffer:bDenseRamOut offset:0 atIndex:7];
        }
        [enc dispatchThreads:MTLSizeMake(cfg.ram_words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    std::vector<uint8_t> readMemoryBytes(uint32_t physAddr, size_t len) {
        std::vector<uint8_t> out(len, 0u);
        if (len == 0 || physAddr < RV32_RAM_BASE) return out;
        uint32_t ofs = physAddr - RV32_RAM_BASE;
        if (ofs >= cfg.ram_bytes) return out;
        exportDenseRamToShared();
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(bDenseRamOut.contents);
        size_t avail = std::min(len, (size_t)(cfg.ram_bytes - ofs));
        memcpy(out.data(), raw + ofs, avail);
        return out;
    }

    std::string computeStateSha256() {
        Rv32ArchSnapshotGpu snap = snapshot();
        exportDenseRamToShared();
        return computeCanonicalStateSha256(snap, reinterpret_cast<const uint32_t*>(bDenseRamOut.contents), cfg.ram_words);
    }

    uint64_t residentGpuBytes() const {
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        uint64_t wordBytes = (codec == CodecFamily::PassH) ? sizeof(ParticleWordH) : sizeof(ParticleWordD);
        uint64_t sharedTables = (codec == CodecFamily::PassH) ? (32768ull + 164ull) : (163840ull + 1756ull);
        uint64_t irTables = bGatesFetch.length + bLevelsFetch.length + bGatesPre.length +
                            bLevelsPre.length + bGatesPost.length + bLevelsPost.length + bLatches.length;
        uint64_t coreBytes = (uint64_t)cfg.latch_words * wordBytes;
        uint64_t committedRamParticleBytes = (uint64_t)st->allocated_pages * RV32_PAGE_WORDS * wordBytes;
        uint64_t pageMetaBytes = bPageTable.length + bDirtyPages.length;
        return sharedTables + irTables + bSig.length + coreBytes + committedRamParticleBytes + pageMetaBytes;
    }

    uint64_t allocatedGpuPoolBytes() const {
        return (codec == CodecFamily::PassH) ? bRamPoolH.length : bRamPoolD.length;
    }

    NSDictionary* buildObservationDict() const {
        const auto* st = reinterpret_cast<const Rv32GpuState*>(bState.contents);
        bool isH = (codec == CodecFamily::PassH);
        uint32_t ppw = isH ? 1u : 2u;
        uint64_t allocWords = (uint64_t)st->allocated_pages * RV32_PAGE_WORDS;
        uint64_t totalParticleOps = st->core_particle_encode_ops + st->core_particle_decode_ops +
                                    st->mem_particle_encode_ops + st->mem_particle_decode_ops;
        NSMutableArray* coordsArr = [NSMutableArray array];
        for (uint32_t i = 0; i < st->last_core_coord_len; i++) {
            [coordsArr addObject:@(st->last_core_coords[i])];
        }
        return @{
            @"adapter": isH ? @"metal-gpu-particle-rv32-pass_h-coordinate" : @"metal-gpu-particle-rv32-pass_d-coordinate",
            @"gpuDevice": device.name ?: @"Apple Metal GPU",
            @"coreCodecFamily": isH ? @"pass_h" : @"pass_d",
            @"memoryCodecFamily": isH ? @"pass_h" : @"pass_d",
            @"actualMode": @"coordinate",
            @"erasureMode": cfg.erasure_mode == 0 ? @"discard-labeled" : @"reversible-log",
            @"bufferOwnership": @"metal-gpu-private",
            @"threadgroupSize": @(tgSize),
            @"counts": @{
                @"coreJunctions": @(coreJunctions),
                @"ramLogicalJunctions": @(ramLogicalJunctions),
                @"totalLogicalJunctions": @((uint64_t)coreJunctions + ramLogicalJunctions),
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
                @"bitsPerParticle": isH ? @(56.584962500721154) : @(16.0),
                @"particlesPerWord32": @(ppw),
                @"measuredResidentGpuBytes": @(residentGpuBytes()),
                @"allocatedGpuPoolBytes": @(allocatedGpuPoolBytes()),
            },
            @"lastCoreCoords": coordsArr,
            @"time": @{
                @"compileMs": @(timing.compileMs),
                @"loadMs": @(timing.loadMs),
                @"resetMs": @(timing.resetMs),
                @"hostWallExecMs": @(timing.hostWallExecMs),
                @"gpuKernelExecMs": @(timing.gpuKernelExecMs),
                @"hostOrchestrationMs": @(timing.hostOrchestrationMs),
                @"commandBuffersSubmitted": @(timing.commandBuffersSubmitted),
                @"computeDispatches": @(timing.computeDispatches),
            },
        };
    }
};

static std::string toJsonLine(id obj) {
    NSError* err = nil;
    NSData* d = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&err];
    if (!d) return "{\"error\":\"json_serialize_failed\"}";
    return std::string(reinterpret_cast<const char*>(d.bytes), d.length);
}

// ============================================================================
// Verification & Benchmark Mode (`--verify`)
// ============================================================================
static int runVerificationSuite(const std::string& runtimeDir, const std::string& gpuMetalPath, uint32_t extendedInsns) {
    std::string bootDir = runtimeDir + "/fixtures/boot";
    auto image = readBinFile(bootDir + "/Image");
    auto dtb   = readBinFile(bootDir + "/aquarius_16mb.dtb");

    NSMutableDictionary* report = [NSMutableDictionary dictionary];
    int failures = 0;

    // 1. Directed Dependent RV32IMA+M+UART+SYSCON+Misaligned-RAM Journey (Pass H & Pass D)
    const uint32_t directedProg[] = {
        0x00700293u, // addi t0, x0, 7
        0x00600313u, // addi t1, x0, 6
        0x026283b3u, // mul  t2, t0, t1       -> x7 = 42 (multi-cycle RV32M!)
        0x80001437u, // lui  s0, 0x80001      -> RAM scratch 0x80001000
        0xdeadc4b7u, // lui  s1, 0xdeadc
        0xeef48493u, // addi s1, s1, -273     -> s1 = 0xdeadbeef
        0x00942023u, // sw   s1, 0(s0)        -> store aligned word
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
    const uint32_t numDirected = sizeof(directedProg) / sizeof(directedProg[0]);

    auto runCodecVerification = [&](MetalRv32Engine::CodecFamily fam, const char* famName) -> NSDictionary* {
        MetalRv32Engine eng;
        eng.init(runtimeDir, gpuMetalPath, fam, 512, 1536);

        // Directed test
        eng.resetCold(RV32_RAM_BASE);
        eng.writeMemoryBytes(RV32_RAM_BASE, reinterpret_cast<const uint8_t*>(directedProg), sizeof(directedProg));
        auto dRes = eng.advance(numDirected, 0xFFFFFFFFu, numDirected, false);
        auto dSnap = eng.snapshot();
        std::string dUart(dRes.uartTx.begin(), dRes.uartTx.end());
        bool directedOk = (dRes.instructions == numDirected &&
                           dRes.cycles > numDirected && // mul is multi-cycle!
                           dSnap.x[5] == 7u && dSnap.x[6] == 6u && dSnap.x[7] == 42u &&
                           dSnap.x[10] == 0x00deadbeu && dSnap.x[11] == 0xde002aefu &&
                           dUart == "A" && dRes.sysconWritten && dRes.sysconVal == 0x555u);
        if (!directedOk) failures++;

        // Frozen Linux 6.5.12 cold boot: insn 0 -> insn 200 (fused single dispatch)
        eng.loadKernel(image, dtb);
        eng.resetCold();
        std::string sha0 = eng.computeStateSha256();
        bool sha0Ok = (sha0 == EXPECTED_INSN0_SHA256);
        if (!sha0Ok) failures++;

        auto b200 = eng.advance(200, 0xFFFFFFFFu, 200, false);
        std::string sha200 = eng.computeStateSha256();
        bool sha200Ok = (sha200 == EXPECTED_INSN200_SHA256 && b200.instructions == 200 && b200.cycles == 200);
        if (!sha200Ok) failures++;

        NSDictionary* obs200 = eng.buildObservationDict();

        fprintf(stderr,
            "[%s] GPU=%s | directed=%s (insns=%u cyc=%u mul=%u misalign=0x%08x uart='%s' syscon=0x%x) | "
            "linux200: sha0=%s sha200=%s | wall=%.3fms gpu=%.3fms hostOrch=%.3fms (%.1f insns/s GPU)\n",
            famName, eng.device.name.UTF8String,
            directedOk ? "PASS" : "FAIL",
            dRes.instructions, dRes.cycles, dSnap.x[7], dSnap.x[11], dUart.c_str(), dRes.sysconVal,
            sha0Ok ? "MATCH" : "MISMATCH",
            sha200Ok ? "MATCH" : "MISMATCH",
            b200.wallMs, b200.gpuMs, b200.hostOrchMs,
            b200.gpuMs > 0.0 ? (200.0 * 1000.0 / b200.gpuMs) : 0.0);

        return @{
            @"codec": [NSString stringWithUTF8String:famName],
            @"gpuDevice": eng.device.name ?: @"unknown",
            @"directed": @{
                @"pass": @(directedOk),
                @"instructions": @(dRes.instructions),
                @"cycles": @(dRes.cycles),
                @"x5": @(dSnap.x[5]),
                @"x6": @(dSnap.x[6]),
                @"x7_mul": @(dSnap.x[7]),
                @"x10_misaligned_lw": @(dSnap.x[10]),
                @"x11_after_misaligned_sh": @(dSnap.x[11]),
                @"uart": [NSString stringWithUTF8String:dUart.c_str()],
                @"sysconVal": @(dRes.sysconVal),
                @"wallMs": @(dRes.wallMs),
                @"gpuMs": @(dRes.gpuMs),
                @"hostOrchMs": @(dRes.hostOrchMs),
            },
            @"linux200": @{
                @"sha0": [NSString stringWithUTF8String:sha0.c_str()],
                @"sha0Match": @(sha0Ok),
                @"sha200": [NSString stringWithUTF8String:sha200.c_str()],
                @"sha200Match": @(sha200Ok),
                @"instructions": @(b200.instructions),
                @"cycles": @(b200.cycles),
                @"dispatches": @(b200.dispatches),
                @"wallMs": @(b200.wallMs),
                @"gpuMs": @(b200.gpuMs),
                @"hostOrchMs": @(b200.hostOrchMs),
                @"gpuInsnsPerSec": @(b200.gpuMs > 0.0 ? (200.0 * 1000.0 / b200.gpuMs) : 0.0),
                @"observation": obs200,
            },
        };
    };

    report[@"pass_h"] = runCodecVerification(MetalRv32Engine::CodecFamily::PassH, "pass_h");
    report[@"pass_d"] = runCodecVerification(MetalRv32Engine::CodecFamily::PassD, "pass_d");

    // 2. Optimization Study on Pass H: Per-cycle host-orchestrated (batch=1) vs Fused (batch=200) + TG_SIZE sweep
    NSMutableArray* tgSweep = [NSMutableArray array];
    const uint32_t tgSizes[] = { 32, 64, 128, 256, 512, 1024 };
    for (uint32_t tg : tgSizes) {
        MetalRv32Engine eng;
        eng.init(runtimeDir, gpuMetalPath, MetalRv32Engine::CodecFamily::PassH, tg, 1536);
        if (eng.tgSize != tg) continue; // skip if clamped above hardware maxTotalThreadsPerThreadgroup
        eng.loadKernel(image, dtb);

        // Unfused per-cycle host dispatch (200 command buffers x 1 instruction)
        eng.resetCold();
        auto unfused = eng.advance(200, 0xFFFFFFFFu, 1, false);
        std::string shaUnfused = eng.computeStateSha256();
        bool unfusedOk = (shaUnfused == EXPECTED_INSN200_SHA256);
        if (!unfusedOk) failures++;

        // Fused single-dispatch (1 command buffer x 200 instructions)
        eng.resetCold();
        auto fused = eng.advance(200, 0xFFFFFFFFu, 200, false);
        std::string shaFused = eng.computeStateSha256();
        bool fusedOk = (shaFused == EXPECTED_INSN200_SHA256);
        if (!fusedOk) failures++;

        fprintf(stderr,
            "[TG=%3u] unfused(200 CBs): wall=%.3fms gpu=%.3fms host=%.3fms | "
            "fused(1 CB): wall=%.3fms gpu=%.3fms host=%.3fms (%.2fx speedup, %.1f insns/s GPU)\n",
            tg, unfused.wallMs, unfused.gpuMs, unfused.hostOrchMs,
            fused.wallMs, fused.gpuMs, fused.hostOrchMs,
            fused.wallMs > 0.0 ? (unfused.wallMs / fused.wallMs) : 0.0,
            fused.gpuMs > 0.0 ? (200.0 * 1000.0 / fused.gpuMs) : 0.0);

        [tgSweep addObject:@{
            @"tgSize": @(tg),
            @"unfused_200cb": @{
                @"sha200Match": @(unfusedOk),
                @"dispatches": @(unfused.dispatches),
                @"wallMs": @(unfused.wallMs),
                @"gpuMs": @(unfused.gpuMs),
                @"hostOrchMs": @(unfused.hostOrchMs),
            },
            @"fused_1cb": @{
                @"sha200Match": @(fusedOk),
                @"dispatches": @(fused.dispatches),
                @"wallMs": @(fused.wallMs),
                @"gpuMs": @(fused.gpuMs),
                @"hostOrchMs": @(fused.hostOrchMs),
                @"gpuInsnsPerSec": @(fused.gpuMs > 0.0 ? (200.0 * 1000.0 / fused.gpuMs) : 0.0),
                @"wallSpeedupVsUnfused": @(fused.wallMs > 0.0 ? (unfused.wallMs / fused.wallMs) : 0.0),
            },
        }];
    }
    report[@"optimization_sweep_pass_h"] = tgSweep;

    // 3. Extended Linux Boot Window on best TG_SIZE (Pass H)
    if (extendedInsns > 200) {
        // Pick fastest TG size from sweep
        uint32_t bestTg = 64;
        double bestGpu = 1e18;
        for (NSDictionary* row in tgSweep) {
            double g = [row[@"fused_1cb"][@"gpuMs"] doubleValue];
            if (g > 0.0 && g < bestGpu) {
                bestGpu = g;
                bestTg = [row[@"tgSize"] unsignedIntValue];
            }
        }
        MetalRv32Engine eng;
        eng.init(runtimeDir, gpuMetalPath, MetalRv32Engine::CodecFamily::PassH, bestTg, 2048);
        eng.loadKernel(image, dtb);
        eng.resetCold();
        auto extRes = eng.advance(extendedInsns, 0xFFFFFFFFu, std::min(extendedInsns, 2000u), false);
        auto extSnap = eng.snapshot();
        std::string extSha = eng.computeStateSha256();
        fprintf(stderr,
            "[EXTENDED PassH TG=%u] insns=%u cyc=%u dispatches=%u pc=0x%08x wall=%.3fms gpu=%.3fms host=%.3fms (%.1f insns/s GPU) sha=%s\n",
            bestTg, extRes.instructions, extRes.cycles, extRes.dispatches, extSnap.pc,
            extRes.wallMs, extRes.gpuMs, extRes.hostOrchMs,
            extRes.gpuMs > 0.0 ? (extRes.instructions * 1000.0 / extRes.gpuMs) : 0.0,
            extSha.c_str());

        report[@"extended_linux_pass_h"] = @{
            @"tgSize": @(bestTg),
            @"requestedInstructions": @(extendedInsns),
            @"instructions": @(extRes.instructions),
            @"cycles": @(extRes.cycles),
            @"dispatches": @(extRes.dispatches),
            @"pc": @(extSnap.pc),
            @"sha256": [NSString stringWithUTF8String:extSha.c_str()],
            @"wallMs": @(extRes.wallMs),
            @"gpuMs": @(extRes.gpuMs),
            @"hostOrchMs": @(extRes.hostOrchMs),
            @"gpuInsnsPerSec": @(extRes.gpuMs > 0.0 ? (extRes.instructions * 1000.0 / extRes.gpuMs) : 0.0),
            @"observation": eng.buildObservationDict(),
        };
    }

    report[@"allPassed"] = @(failures == 0);
    report[@"failures"] = @(failures);

    printf("%s\n", toJsonLine(report).c_str());
    return failures == 0 ? 0 : 1;
}

// ============================================================================
// Persistent NDJSON Daemon Mode (`--serve`) for TypeScript Runtime Adapter
// ============================================================================
static std::vector<uint8_t> decodeBase64(NSString* b64) {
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

static int runServeMode(const std::string& runtimeDir, const std::string& gpuMetalPath,
                        MetalRv32Engine::CodecFamily fam, uint32_t tg, uint32_t poolPages) {
    MetalRv32Engine eng;
    eng.init(runtimeDir, gpuMetalPath, fam, tg, poolPages);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        @autoreleasepool {
            NSError* err = nil;
            NSData* raw = [NSData dataWithBytes:line.data() length:line.size()];
            NSDictionary* req = [NSJSONSerialization JSONObjectWithData:raw options:0 error:&err];
            if (!req || ![req isKindOfClass:[NSDictionary class]]) {
                printf("{\"ok\":false,\"error\":\"invalid_json\"}\n");
                fflush(stdout);
                continue;
            }
            NSString* op = req[@"op"];
            if ([op isEqualToString:@"ping"]) {
                printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"gpuDevice": eng.device.name ?: @"Apple Metal GPU",
                    @"codec": (fam == MetalRv32Engine::CodecFamily::PassD) ? @"pass_d" : @"pass_h",
                    @"tgSize": @(eng.tgSize),
                    @"ramBytes": @(eng.cfg.ram_bytes),
                    @"addrBits": @(eng.cfg.ram_addr_bits),
                    @"poolCapacityPages": @(eng.cfg.pool_capacity_pages),
                    @"compileMs": @(eng.timing.compileMs),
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
                printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"entryPc": @(eng.entryPc),
                    @"dtbPa": @(eng.dtbPa),
                    @"loadMs": @(eng.timing.loadMs),
                }).c_str());
            } else if ([op isEqualToString:@"readMemory"]) {
                uint32_t addr = [req[@"physAddr"] unsignedIntValue];
                uint32_t len = req[@"length"] ? [req[@"length"] unsignedIntValue] : 4u;
                auto bytes = eng.readMemoryBytes(addr, len);
                printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"dataBase64": encodeBase64(bytes),
                }).c_str());
            } else if ([op isEqualToString:@"writeMemory"]) {
                uint32_t addr = [req[@"physAddr"] unsignedIntValue];
                auto bytes = decodeBase64(req[@"dataBase64"]);
                eng.writeMemoryBytes(addr, bytes.data(), bytes.size());
                printf("{\"ok\":true}\n");
            } else if ([op isEqualToString:@"growMemory"]) {
                uint32_t newBytes = [req[@"newGuestBytes"] unsignedIntValue];
                auto g = eng.growGuestRam(newBytes);
                printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"oldBytes": @(g.oldBytes),
                    @"newBytes": @(g.newBytes),
                    @"addrBits": @(g.addrBits),
                }).c_str());
            } else if ([op isEqualToString:@"resetCold"]) {
                uint32_t epc = req[@"entryPc"] ? [req[@"entryPc"] unsignedIntValue] : 0u;
                eng.resetCold(epc);
                printf("%s\n", toJsonLine(@{ @"ok": @YES, @"resetMs": @(eng.timing.resetMs) }).c_str());
            } else if ([op isEqualToString:@"advance"]) {
                uint32_t maxI = req[@"maxInstructions"] ? [req[@"maxInstructions"] unsignedIntValue] : 1u;
                uint32_t maxC = req[@"maxCycles"] ? [req[@"maxCycles"] unsignedIntValue] : 0xFFFFFFFFu;
                uint32_t batch = req[@"batchSize"] ? [req[@"batchSize"] unsignedIntValue] : 0u;
                bool stopSys = req[@"stopOnSyscon"] ? [req[@"stopOnSyscon"] boolValue] : false;
                bool stopPrompt = req[@"stopAtPrompt"] ? [req[@"stopAtPrompt"] boolValue] : false;
                auto r = eng.advance(maxI, maxC, batch, stopSys, stopPrompt);
                printf("%s\n", toJsonLine(@{
                    @"ok": @YES,
                    @"instructions": @(r.instructions),
                    @"cycles": @(r.cycles),
                    @"elapsedMs": @(r.wallMs),
                    @"gpuKernelMs": @(r.gpuMs),
                    @"hostOrchestrationMs": @(r.hostOrchMs),
                    @"dispatches": @(r.dispatches),
                    @"statusCode": @(r.statusCode),
                    @"sysconWritten": @(r.sysconWritten),
                    @"sysconVal": @(r.sysconVal),
                    @"promptReached": @(r.promptReached),
                    @"uartTxBase64": encodeBase64(r.uartTx),
                }).c_str());
            } else if ([op isEqualToString:@"readUart"]) {
                NSString* b64 = encodeBase64(eng.hostUartTxAccum);
                eng.hostUartTxAccum.clear();
                printf("%s\n", toJsonLine(@{ @"ok": @YES, @"dataBase64": b64 }).c_str());
            } else if ([op isEqualToString:@"writeUart"]) {
                auto bytes = decodeBase64(req[@"dataBase64"]);
                eng.writeUart(bytes.data(), bytes.size());
                printf("{\"ok\":true}\n");
            } else if ([op isEqualToString:@"snapshot"]) {
                auto s = eng.snapshot();
                NSMutableArray* xArr = [NSMutableArray arrayWithCapacity:32];
                for (int i = 0; i < 32; i++) [xArr addObject:@(s.x[i])];
                printf("%s\n", toJsonLine(@{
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
                        @"mcycle": [NSString stringWithFormat:@"%llu", s.mcycle],
                        @"minstret": [NSString stringWithFormat:@"%llu", s.minstret],
                        @"mtime": [NSString stringWithFormat:@"%llu", s.mtime],
                        @"mtimecmp": [NSString stringWithFormat:@"%llu", s.mtimecmp],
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
                printf("%s\n", toJsonLine(@{ @"ok": @YES, @"sha256": [NSString stringWithUTF8String:sha.c_str()] }).c_str());
            } else if ([op isEqualToString:@"observe"]) {
                printf("%s\n", toJsonLine(@{ @"ok": @YES, @"observation": eng.buildObservationDict() }).c_str());
            } else if ([op isEqualToString:@"dispose"]) {
                printf("{\"ok\":true}\n");
                fflush(stdout);
                break;
            } else {
                printf("{\"ok\":false,\"error\":\"unknown_op\"}\n");
            }
            fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode = "verify";
        std::string runtimeDir;
        std::string gpuMetalPath;
        std::string codecStr = "pass_h";
        uint32_t tgSize = 512;
        uint32_t poolPages = 1536;
        uint32_t extendedInsns = 2000;

        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "--verify") mode = "verify";
            else if (arg == "--serve") mode = "serve";
            else if (arg == "--runtime-dir" && i + 1 < argc) runtimeDir = argv[++i];
            else if (arg == "--metal-kernel" && i + 1 < argc) gpuMetalPath = argv[++i];
            else if (arg == "--codec" && i + 1 < argc) codecStr = argv[++i];
            else if (arg == "--tg-size" && i + 1 < argc) tgSize = (uint32_t)atoi(argv[++i]);
            else if (arg == "--pool-pages" && i + 1 < argc) poolPages = (uint32_t)atoi(argv[++i]);
            else if (arg == "--extended-insns" && i + 1 < argc) extendedInsns = (uint32_t)atoi(argv[++i]);
        }

        if (runtimeDir.empty() || gpuMetalPath.empty()) {
            fprintf(stderr, "Usage: %s [--verify|--serve] --runtime-dir <dir> --metal-kernel <file> [--codec pass_h|pass_d] [--tg-size 64] [--pool-pages 1536] [--extended-insns 2000]\n", argv[0]);
            return 2;
        }

        auto fam = (codecStr == "pass_d") ? MetalRv32Engine::CodecFamily::PassD : MetalRv32Engine::CodecFamily::PassH;
        if (mode == "serve") {
            return runServeMode(runtimeDir, gpuMetalPath, fam, tgSize, poolPages);
        }
        return runVerificationSuite(runtimeDir, gpuMetalPath, extendedInsns);
    }
}
