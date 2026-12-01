// ============================================================================
// Aquarius Wave 009 — Native CUDA A0-Contracted GPU Host & R05 Cold Boot Harness
// (`lanes/gpu/cuda/rv32_cuda_host.cu`)
//
// Drives canonical RV32IMA IR + Theorem A0 contracted schedules (`a0-lut5`
// default, `a0-lut3`, `a0-vec`, or `baseline`) on Pass H (56.585 b/p) / Pass D
// (16 b/p) GPU-private particle coordinates (`cudaMalloc`; zero shadow integer
// RAM/latch arrays in coordinate mode).
//
// CLI Modes:
//   1. `--verify`: Directed RV32IMA+M+UART+SYSCON+misaligned-RAM + frozen Linux
//      6.5.12 cold boot at insn=0, 200, 2000 + head-to-head single-machine
//      comparison of baseline (503 barriers) vs A0 LUT5 (35 barriers) vs
//      A0 LUT3 (50 barriers) vs A0 Vec-LOP3 (0 comb barriers, PTX lop3.b32).
//   2. `--boot-linux`: Full R05 cold boot harness from original Image + DTB
//      (cold reset ALWAYS default; opt-in `--resume <ckpt.aqcp>` explicitly
//      labeled), enforcing BUILD.md §4 timing law, verifying all 7 canonical
//      checkpoints from boot/receipt.json, live UART shell + /proc/meminfo +
//      R05 acceptance commands, atomic S3 binary checkpoints, and atomic
//      `cold-boot.json` + durable `boot_trace.jsonl` + `boot_uart.log`.
//   3. `--serve`: Persistent NDJSON stdio daemon consumed by TypeScript
//      `CudaParticleRv32Adapter` (including `growMemory` & A0 schedule selection).
// ============================================================================

#include "rv32_particle_cuda_a0_overlay.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace aquarius_cuda;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA ERROR %s:%d (%s): %s\n", __FILE__, __LINE__,  \
                    #call, cudaGetErrorString(err__));                          \
            exit(3);                                                            \
        }                                                                       \
    } while (0)

static double nowWallEpochSec() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration<double>(now).count();
}

static std::string isoTimestampNow() {
    std::time_t t = std::time(nullptr);
    std::tm gmt{};
    gmtime_r(&t, &gmt);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &gmt);
    return std::string(buf);
}

static bool fileExists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

static std::string jsonNullableDouble(bool valid, double val) {
    if (!valid) return "null";
    std::ostringstream os;
    os << std::fixed << std::setprecision(6) << val;
    return os.str();
}

struct CudaTimingBreakdown {
    double fetchMs = 0.0;
    double compileMs = 0.0;
    double allocateMs = 0.0;
    double loadMs = 0.0;
    double resetMs = 0.0;
    double hostWallExecMs = 0.0;
    double gpuKernelExecMs = 0.0;
    double hostOrchestrationMs = 0.0;
    uint64_t kernelLaunches = 0;
};

enum class ScheduleMode : uint32_t {
    Baseline = 0u,
    A0Lut5   = 1u,
    A0Lut3   = 2u,
    A0Vec    = 3u,
};

static const char* scheduleModeName(ScheduleMode m) {
    switch (m) {
        case ScheduleMode::A0Lut5:   return "a0-lut5";
        case ScheduleMode::A0Lut3:   return "a0-lut3";
        case ScheduleMode::A0Vec:    return "a0-vec";
        case ScheduleMode::Baseline:
        default:                     return "baseline";
    }
}

static ScheduleMode parseScheduleMode(const std::string& s) {
    if (s == "a0-lut5" || s == "a0_lut5" || s == "lut5") return ScheduleMode::A0Lut5;
    if (s == "a0-lut3" || s == "a0_lut3" || s == "lut3") return ScheduleMode::A0Lut3;
    if (s == "a0-vec"  || s == "a0_vec"  || s == "vec")  return ScheduleMode::A0Vec;
    if (s == "baseline" || s == "levelized-nand" || s == "nand") return ScheduleMode::Baseline;
    throw std::runtime_error("Unknown --schedule mode: " + s + " (expected a0-lut5|a0-lut3|a0-vec|baseline)");
}

static uint32_t scheduleBarriersPerCycle(ScheduleMode m) {
    switch (m) {
        case ScheduleMode::A0Lut5:   return 35u;
        case ScheduleMode::A0Lut3:   return 50u;
        case ScheduleMode::A0Vec:    return 0u;
        case ScheduleMode::Baseline:
        default:                     return 503u;
    }
}

static std::string resolveA0ArtifactsDir(const std::string& runtimeDir, const std::string& explicitDir) {
    if (!explicitDir.empty()) return explicitDir;
    const std::string cand1 = runtimeDir + "/fixtures/a0-schedules";
    if (fileExists(cand1 + "/a0_lut5_schedule.bin")) return cand1;
    const std::string cand2 = runtimeDir + "/../../../../lanes/gpu-optimization/artifacts";
    if (fileExists(cand2 + "/a0_lut5_schedule.bin")) return cand2;
    const std::string cand3 = "lanes/gpu-optimization/artifacts";
    if (fileExists(cand3 + "/a0_lut5_schedule.bin")) return cand3;
    const std::string cand4 = "../../lanes/gpu-optimization/artifacts";
    if (fileExists(cand4 + "/a0_lut5_schedule.bin")) return cand4;
    return "";
}

// ============================================================================
// CUDA GPU RV32 Engine Class (Baseline + A0 Contracted LUT5/LUT3/Vec-LOP3)
// ============================================================================
class CudaRv32Engine {
public:
    enum class CodecFamily { PassH, PassD };

    int deviceId = 0;
    cudaDeviceProp devProp = {};
    cudaStream_t stream = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;

    Rv32GpuConfig cfg = {};
    A0Rv32GpuConfig a0Cfg = {};
    PassHParams hp = {};
    PassDConstants dc = {};
    CodecFamily codec = CodecFamily::PassH;
    ScheduleMode schedule = ScheduleMode::A0Lut5;
    uint32_t blockSize = 256;
    uint32_t poolCapacityPages = 4096;
    uint32_t coreJunctions = 41667u;
    uint64_t ramLogicalJunctions = 671088512ull;
    std::string a0ArtifactsDir;
    bool hasA0Lut5 = false;
    bool hasA0Lut3 = false;

    // Device-private read-only IR & geometry tables
    ChebEntryH*  dHTabTh = nullptr;
    ChebEntryH*  dHTabPsi = nullptr;
    PassDFloat2* dDTabTh = nullptr;
    PassDFloat2* dDTabPsi = nullptr;
    float*       dDSigPsi = nullptr;
    float*       dDSigLam = nullptr;

    GateEntry*   dGatesFetch = nullptr;
    GateEntry*   dGatesPre = nullptr;
    GateEntry*   dGatesPost = nullptr;
    LatchEntry*  dLatches = nullptr;
    size_t       irTableBytes = 0;

    // Device-private A0 contracted tables
    A0Lut5Entry* dA0Lut5Fetch = nullptr;
    A0Lut5Entry* dA0Lut5Pre = nullptr;
    A0Lut5Entry* dA0Lut5Post = nullptr;
    A0Lut3Entry* dA0Lut3Fetch = nullptr;
    A0Lut3Entry* dA0Lut3Pre = nullptr;
    A0Lut3Entry* dA0Lut3Post = nullptr;
    uint16_t*    dA0LatchRefs = nullptr;
    size_t       a0TableBytes = 0;
    LoadedA0Schedule hostA0Lut5{};
    LoadedA0Schedule hostA0Lut3{};

    // Device-private authoritative machine state buffers (unmappable by host CPU)
    ParticleWordH* dCoreCoordsH = nullptr;
    ParticleWordD* dCoreCoordsD = nullptr;
    uint32_t*      dPageTable = nullptr;
    uint8_t*       dDirtyPages = nullptr;
    ParticleWordH* dRamPoolH = nullptr;
    ParticleWordD* dRamPoolD = nullptr;

    // Control / IO / Read-only snapshot projection buffers
    Rv32GpuState*        dState = nullptr;
    Rv32GpuState         hState = {};
    uint8_t*             dUartRx = nullptr;
    uint8_t*             dUartTx = nullptr;
    Rv32ArchSnapshotGpu* dSnapOut = nullptr;
    uint32_t*            dCoreWordsOut = nullptr;
    uint32_t*            dDenseRamOut = nullptr;
    std::vector<uint32_t> hDenseRamOut;
    std::vector<uint8_t>  hUartTxScratch;

    std::vector<uint8_t> loadedImage;
    std::vector<uint8_t> loadedDtb;
    std::string imageSha256;
    std::string dtbSha256;
    uint32_t entryPc = RV32_RAM_BASE_U;
    uint32_t dtbPa = 0u;
    std::vector<uint8_t> hostUartTxAccum;

    CudaTimingBreakdown timing;
    bool initialized = false;

    ~CudaRv32Engine() {
        dispose();
    }

    template<typename T>
    T* uploadDevice(const void* data, size_t bytes) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        if (bytes > 0) CUDA_CHECK(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice));
        return ptr;
    }

    void uploadActiveA0Constants(const LoadedA0Schedule& sc) {
        a0Cfg = buildA0GpuConfig(sc, cfg);
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_cfg, &a0Cfg, sizeof(a0Cfg)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_fetch, sc.levels_fetch.data(), sc.levels_fetch.size() * sizeof(A0LevelSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_pre,   sc.levels_pre.data(),   sc.levels_pre.size()   * sizeof(A0LevelSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_post,  sc.levels_post.data(),  sc.levels_post.size()  * sizeof(A0LevelSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_fetch, sc.epochs_fetch.data(), sc.epochs_fetch.size() * sizeof(A0EpochSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_pre,   sc.epochs_pre.data(),   sc.epochs_pre.size()   * sizeof(A0EpochSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_post,  sc.epochs_post.data(),  sc.epochs_post.size()  * sizeof(A0EpochSlice)));
    }

    void syncA0CfgSymbol() {
        if (schedule == ScheduleMode::A0Lut5 && hasA0Lut5) {
            uploadActiveA0Constants(hostA0Lut5);
        } else if (schedule == ScheduleMode::A0Lut3 && hasA0Lut3) {
            uploadActiveA0Constants(hostA0Lut3);
        } else if (schedule == ScheduleMode::A0Vec) {
            a0Cfg.total_latches = cfg.total_latches;
            a0Cfg.latch_words = cfg.latch_words;
            a0Cfg.ram_addr_bits = cfg.ram_addr_bits;
            a0Cfg.ram_words = cfg.ram_words;
            a0Cfg.ram_bytes = cfg.ram_bytes;
            a0Cfg.num_guest_pages = cfg.num_guest_pages;
            a0Cfg.pool_capacity_pages = cfg.pool_capacity_pages;
            a0Cfg.erasure_mode = cfg.erasure_mode;
            a0Cfg.pc_latch_offset = cfg.pc_latch_offset;
            a0Cfg.regs_latch_offset = cfg.regs_latch_offset;
            a0Cfg.m_active_latch_offset = cfg.m_active_latch_offset;
            a0Cfg.core_structural_evals_per_cycle = cfg.core_structural_evals_per_cycle;
            a0Cfg.core_relax_evals_per_cycle = cfg.core_relax_evals_per_cycle;
            a0Cfg.evals_per_word_read = cfg.evals_per_word_read;
            CUDA_CHECK(cudaMemcpyToSymbol(c_a0_cfg, &a0Cfg, sizeof(a0Cfg)));
        }
    }

    void init(const std::string& runtimeDir, CodecFamily codecFam, uint32_t blkSize,
              uint32_t poolPages, int devId = 0,
              ScheduleMode schedMode = ScheduleMode::A0Lut5,
              const std::string& a0DirOverride = "") {
        codec = codecFam;
        schedule = schedMode;
        blockSize = blkSize;
        poolCapacityPages = poolPages;
        deviceId = devId;

        if (codec == CodecFamily::PassD && (schedule == ScheduleMode::A0Lut3 || schedule == ScheduleMode::A0Vec)) {
            throw std::runtime_error("Pass D supports --schedule a0-lut5 or baseline (use --codec pass_h for a0-lut3/a0-vec)");
        }
#if !AQ_ENABLE_A0_VEC
        if (schedule == ScheduleMode::A0Vec) {
            throw std::runtime_error("Binary compiled with AQ_ENABLE_A0_VEC=0; rebuild with rv32_a0_vec_lop3_inline.h enabled");
        }
#endif

        int devCount = 0;
        cudaError_t err = cudaGetDeviceCount(&devCount);
        if (err != cudaSuccess || devCount <= 0) {
            fprintf(stderr, "ERROR: No CUDA GPU device accessible (%s).\n", cudaGetErrorString(err));
            exit(3);
        }
        if (deviceId >= devCount) deviceId = 0;
        CUDA_CHECK(cudaSetDevice(deviceId));
        CUDA_CHECK(cudaGetDeviceProperties(&devProp, deviceId));
        if (blockSize > static_cast<uint32_t>(devProp.maxThreadsPerBlock)) {
            blockSize = static_cast<uint32_t>(devProp.maxThreadsPerBlock);
        }

        auto tComp0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaEventCreate(&evStart));
        CUDA_CHECK(cudaEventCreate(&evStop));

        LoadedIrAndGeometry loaded = loadStagedIrAndGeometry(runtimeDir, poolCapacityPages);
        cfg = loaded.cfg;
        hp  = loaded.hp;
        dc  = loaded.dc;
        coreJunctions = loaded.coreJunctions;
        ramLogicalJunctions = loaded.ramLogicalJunctions;

        a0ArtifactsDir = resolveA0ArtifactsDir(runtimeDir, a0DirOverride);
        if (schedule == ScheduleMode::A0Lut5) {
            if (a0ArtifactsDir.empty() || !fileExists(a0ArtifactsDir + "/a0_lut5_schedule.bin")) {
                throw std::runtime_error("A0 LUT5 schedule requested but a0_lut5_schedule.bin not found (pass --a0-artifacts-dir)");
            }
            hostA0Lut5 = loadA0ScheduleBinary(a0ArtifactsDir + "/a0_lut5_schedule.bin");
            hasA0Lut5 = true;
        } else if (schedule == ScheduleMode::A0Lut3) {
            if (a0ArtifactsDir.empty() || !fileExists(a0ArtifactsDir + "/a0_lut3_schedule.bin")) {
                throw std::runtime_error("A0 LUT3 schedule requested but a0_lut3_schedule.bin not found (pass --a0-artifacts-dir)");
            }
            hostA0Lut3 = loadA0ScheduleBinary(a0ArtifactsDir + "/a0_lut3_schedule.bin");
            hasA0Lut3 = true;
        }

        CUDA_CHECK(cudaMemcpyToSymbol(c_cfg, &cfg, sizeof(cfg)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_hp, &hp, sizeof(hp)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_dc, &dc, sizeof(dc)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_levels_fetch, loaded.lFetch.data(), loaded.lFetch.size() * sizeof(LevelSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_levels_pre,   loaded.lPre.data(),   loaded.lPre.size()   * sizeof(LevelSlice)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_levels_post,  loaded.lPost.data(),  loaded.lPost.size()  * sizeof(LevelSlice)));
        syncA0CfgSymbol();

        auto tComp1 = std::chrono::steady_clock::now();
        timing.compileMs = std::chrono::duration<double, std::milli>(tComp1 - tComp0).count();

        auto tAlloc0 = std::chrono::steady_clock::now();
        dGatesFetch = uploadDevice<GateEntry>(loaded.gFetch.data(), loaded.gFetch.size() * sizeof(GateEntry));
        dGatesPre   = uploadDevice<GateEntry>(loaded.gPre.data(),   loaded.gPre.size()   * sizeof(GateEntry));
        dGatesPost  = uploadDevice<GateEntry>(loaded.gPost.data(),  loaded.gPost.size()  * sizeof(GateEntry));
        dLatches    = uploadDevice<LatchEntry>(loaded.latches.data(), loaded.latches.size() * sizeof(LatchEntry));
        irTableBytes = loaded.gFetch.size() * sizeof(GateEntry) +
                       loaded.gPre.size() * sizeof(GateEntry) +
                       loaded.gPost.size() * sizeof(GateEntry) +
                       loaded.latches.size() * sizeof(LatchEntry) +
                       (loaded.lFetch.size() + loaded.lPre.size() + loaded.lPost.size()) * sizeof(LevelSlice);

        if (hasA0Lut5) {
            dA0Lut5Fetch = uploadDevice<A0Lut5Entry>(hostA0Lut5.lut5_fetch.data(), hostA0Lut5.lut5_fetch.size() * sizeof(A0Lut5Entry));
            dA0Lut5Pre   = uploadDevice<A0Lut5Entry>(hostA0Lut5.lut5_pre.data(),   hostA0Lut5.lut5_pre.size()   * sizeof(A0Lut5Entry));
            dA0Lut5Post  = uploadDevice<A0Lut5Entry>(hostA0Lut5.lut5_post.data(),  hostA0Lut5.lut5_post.size()  * sizeof(A0Lut5Entry));
            dA0LatchRefs = uploadDevice<uint16_t>(hostA0Lut5.latch_d_in_refs.data(), hostA0Lut5.latch_d_in_refs.size() * sizeof(uint16_t));
            a0TableBytes = (hostA0Lut5.lut5_fetch.size() + hostA0Lut5.lut5_pre.size() + hostA0Lut5.lut5_post.size()) * sizeof(A0Lut5Entry)
                         + hostA0Lut5.latch_d_in_refs.size() * sizeof(uint16_t);
        } else if (hasA0Lut3) {
            dA0Lut3Fetch = uploadDevice<A0Lut3Entry>(hostA0Lut3.lut3_fetch.data(), hostA0Lut3.lut3_fetch.size() * sizeof(A0Lut3Entry));
            dA0Lut3Pre   = uploadDevice<A0Lut3Entry>(hostA0Lut3.lut3_pre.data(),   hostA0Lut3.lut3_pre.size()   * sizeof(A0Lut3Entry));
            dA0Lut3Post  = uploadDevice<A0Lut3Entry>(hostA0Lut3.lut3_post.data(),  hostA0Lut3.lut3_post.size()  * sizeof(A0Lut3Entry));
            dA0LatchRefs = uploadDevice<uint16_t>(hostA0Lut3.latch_d_in_refs.data(), hostA0Lut3.latch_d_in_refs.size() * sizeof(uint16_t));
            a0TableBytes = (hostA0Lut3.lut3_fetch.size() + hostA0Lut3.lut3_pre.size() + hostA0Lut3.lut3_post.size()) * sizeof(A0Lut3Entry)
                         + hostA0Lut3.latch_d_in_refs.size() * sizeof(uint16_t);
        }

        dHTabTh  = uploadDevice<ChebEntryH>(loaded.hTabTh.data(), loaded.hTabTh.size());
        dHTabPsi = uploadDevice<ChebEntryH>(loaded.hTabPsi.data(), loaded.hTabPsi.size());
        dDTabTh  = uploadDevice<PassDFloat2>(loaded.dTabTh.data(), loaded.dTabTh.size());
        dDTabPsi = uploadDevice<PassDFloat2>(loaded.dTabPsi.data(), loaded.dTabPsi.size());
        dDSigPsi = uploadDevice<float>(loaded.dSigPsi.data(), loaded.dSigPsi.size());
        dDSigLam = uploadDevice<float>(loaded.dSigLam.data(), loaded.dSigLam.size());

        CUDA_CHECK(cudaMalloc(&dPageTable,  cfg.num_guest_pages * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dDirtyPages, cfg.num_guest_pages * sizeof(uint8_t)));

        size_t poolWords = static_cast<size_t>(cfg.pool_capacity_pages) * RV32_PAGE_WORDS_U;
        if (codec == CodecFamily::PassH) {
            CUDA_CHECK(cudaMalloc(&dCoreCoordsH, cfg.latch_words * sizeof(ParticleWordH)));
            CUDA_CHECK(cudaMalloc(&dRamPoolH,    poolWords * sizeof(ParticleWordH)));
        } else {
            CUDA_CHECK(cudaMalloc(&dCoreCoordsD, cfg.latch_words * sizeof(ParticleWordD)));
            CUDA_CHECK(cudaMalloc(&dRamPoolD,    poolWords * sizeof(ParticleWordD)));
        }

        CUDA_CHECK(cudaMalloc(&dState,        sizeof(Rv32GpuState)));
        CUDA_CHECK(cudaMalloc(&dUartRx,       RV32_UART_BUF_CAP));
        CUDA_CHECK(cudaMalloc(&dUartTx,       RV32_UART_BUF_CAP));
        CUDA_CHECK(cudaMalloc(&dSnapOut,      sizeof(Rv32ArchSnapshotGpu)));
        CUDA_CHECK(cudaMalloc(&dCoreWordsOut, cfg.latch_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dDenseRamOut,  static_cast<size_t>(cfg.ram_words) * sizeof(uint32_t)));
        hDenseRamOut.resize(cfg.ram_words, 0u);
        hUartTxScratch.resize(RV32_UART_BUF_CAP, 0u);

        CUDA_CHECK(cudaMemset(dUartRx, 0, RV32_UART_BUF_CAP));
        std::memset(&hState, 0, sizeof(hState));
        hState.step_counter = 1u;
        CUDA_CHECK(cudaMemcpy(dState, &hState, sizeof(hState), cudaMemcpyHostToDevice));
        clearGpuMemoryPages();

        auto tAlloc1 = std::chrono::steady_clock::now();
        timing.allocateMs = std::chrono::duration<double, std::milli>(tAlloc1 - tAlloc0).count();
        initialized = true;
    }

    void dispose() {
        if (!initialized) return;
        cudaFree(dHTabTh); dHTabTh = nullptr;
        cudaFree(dHTabPsi); dHTabPsi = nullptr;
        cudaFree(dDTabTh); dDTabTh = nullptr;
        cudaFree(dDTabPsi); dDTabPsi = nullptr;
        cudaFree(dDSigPsi); dDSigPsi = nullptr;
        cudaFree(dDSigLam); dDSigLam = nullptr;
        cudaFree(dGatesFetch); dGatesFetch = nullptr;
        cudaFree(dGatesPre); dGatesPre = nullptr;
        cudaFree(dGatesPost); dGatesPost = nullptr;
        cudaFree(dLatches); dLatches = nullptr;
        cudaFree(dA0Lut5Fetch); dA0Lut5Fetch = nullptr;
        cudaFree(dA0Lut5Pre); dA0Lut5Pre = nullptr;
        cudaFree(dA0Lut5Post); dA0Lut5Post = nullptr;
        cudaFree(dA0Lut3Fetch); dA0Lut3Fetch = nullptr;
        cudaFree(dA0Lut3Pre); dA0Lut3Pre = nullptr;
        cudaFree(dA0Lut3Post); dA0Lut3Post = nullptr;
        cudaFree(dA0LatchRefs); dA0LatchRefs = nullptr;
        cudaFree(dCoreCoordsH); dCoreCoordsH = nullptr;
        cudaFree(dCoreCoordsD); dCoreCoordsD = nullptr;
        cudaFree(dPageTable); dPageTable = nullptr;
        cudaFree(dDirtyPages); dDirtyPages = nullptr;
        cudaFree(dRamPoolH); dRamPoolH = nullptr;
        cudaFree(dRamPoolD); dRamPoolD = nullptr;
        cudaFree(dState); dState = nullptr;
        cudaFree(dUartRx); dUartRx = nullptr;
        cudaFree(dUartTx); dUartTx = nullptr;
        cudaFree(dSnapOut); dSnapOut = nullptr;
        cudaFree(dCoreWordsOut); dCoreWordsOut = nullptr;
        cudaFree(dDenseRamOut); dDenseRamOut = nullptr;
        if (evStart) { cudaEventDestroy(evStart); evStart = nullptr; }
        if (evStop)  { cudaEventDestroy(evStop);  evStop = nullptr; }
        if (stream)  { cudaStreamDestroy(stream); stream = nullptr; }
        initialized = false;
    }

    bool growPool(uint32_t newCapacityPages) {
        newCapacityPages = std::min(newCapacityPages, cfg.num_guest_pages);
        if (newCapacityPages <= cfg.pool_capacity_pages) return false;
        size_t oldWords = static_cast<size_t>(cfg.pool_capacity_pages) * RV32_PAGE_WORDS_U;
        size_t newWords = static_cast<size_t>(newCapacityPages) * RV32_PAGE_WORDS_U;
        uint32_t addWords = static_cast<uint32_t>(newWords - oldWords);
        uint32_t grid = (addWords + 255u) / 256u;

        if (codec == CodecFamily::PassH) {
            ParticleWordH* nextPool = nullptr;
            CUDA_CHECK(cudaMalloc(&nextPool, newWords * sizeof(ParticleWordH)));
            CUDA_CHECK(cudaMemcpyAsync(nextPool, dRamPoolH, oldWords * sizeof(ParticleWordH), cudaMemcpyDeviceToDevice, stream));
            rv32_cuda_clear_pool_steps_h<<<grid, 256, 0, stream>>>(static_cast<uint32_t>(oldWords), addWords, nextPool);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(dRamPoolH);
            dRamPoolH = nextPool;
        } else {
            ParticleWordD* nextPool = nullptr;
            CUDA_CHECK(cudaMalloc(&nextPool, newWords * sizeof(ParticleWordD)));
            CUDA_CHECK(cudaMemcpyAsync(nextPool, dRamPoolD, oldWords * sizeof(ParticleWordD), cudaMemcpyDeviceToDevice, stream));
            rv32_cuda_clear_pool_steps_d<<<grid, 256, 0, stream>>>(static_cast<uint32_t>(oldWords), addWords, nextPool);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(dRamPoolD);
            dRamPoolD = nextPool;
        }
        cfg.pool_capacity_pages = newCapacityPages;
        poolCapacityPages = newCapacityPages;
        CUDA_CHECK(cudaMemcpyToSymbol(c_cfg, &cfg, sizeof(cfg)));
        syncA0CfgSymbol();
        return true;
    }

    // Elastic logical guest RAM growth (preserves all live particle pages without wrap/alias)
    void growMemory(uint32_t newGuestBytes, uint32_t& outOldBytes, uint32_t& outNewBytes, uint32_t& outAddrBits) {
        outOldBytes = cfg.ram_bytes;
        uint32_t targetBytes = cfg.ram_bytes;
        uint32_t targetBits  = cfg.ram_addr_bits;
        while (targetBytes < newGuestBytes && targetBits < 28u) {
            targetBytes <<= 1u;
            targetBits  += 1u;
        }
        if (targetBytes <= cfg.ram_bytes) {
            outNewBytes = cfg.ram_bytes;
            outAddrBits = cfg.ram_addr_bits;
            return;
        }
        uint32_t newRamWords = targetBytes >> 2u;
        uint32_t newPages    = newRamWords >> RV32_PAGE_SHIFT_U;
        uint32_t oldPages    = cfg.num_guest_pages;

        std::vector<uint32_t> nextPt(newPages, RV32_UNALLOC_PAGE_U);
        std::vector<uint8_t>  nextDirty(newPages, 0u);
        CUDA_CHECK(cudaMemcpyAsync(nextPt.data(), dPageTable, oldPages * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(nextDirty.data(), dDirtyPages, oldPages * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        uint32_t* dNextPt = uploadDevice<uint32_t>(nextPt.data(), newPages * sizeof(uint32_t));
        uint8_t*  dNextDirty = uploadDevice<uint8_t>(nextDirty.data(), newPages * sizeof(uint8_t));
        uint32_t* dNextDense = nullptr;
        CUDA_CHECK(cudaMalloc(&dNextDense, static_cast<size_t>(newRamWords) * sizeof(uint32_t)));

        cudaFree(dPageTable);   dPageTable = dNextPt;
        cudaFree(dDirtyPages);  dDirtyPages = dNextDirty;
        cudaFree(dDenseRamOut); dDenseRamOut = dNextDense;
        hDenseRamOut.resize(newRamWords, 0u);

        cfg.ram_bytes       = targetBytes;
        cfg.ram_words       = newRamWords;
        cfg.ram_addr_bits   = targetBits;
        cfg.num_guest_pages = newPages;
        // A13 32 x U_n tree: 4*(2^n - 1) junctions/bit * 32 bits; 4*n evals/bit * 32 bits
        cfg.evals_per_word_read = 128u * targetBits + 64u;
        ramLogicalJunctions = 128ull * ((1ull << targetBits) - 1ull);
        CUDA_CHECK(cudaMemcpyToSymbol(c_cfg, &cfg, sizeof(cfg)));
        syncA0CfgSymbol();

        outNewBytes = cfg.ram_bytes;
        outAddrBits = cfg.ram_addr_bits;
    }

    void syncStateToDevice() {
        CUDA_CHECK(cudaMemcpyAsync(dState, &hState, sizeof(hState), cudaMemcpyHostToDevice, stream));
    }

    void syncStateFromDevice() {
        CUDA_CHECK(cudaMemcpyAsync(&hState, dState, sizeof(hState), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void clearGpuMemoryPages() {
        hState.allocated_pages = 0u;
        hState.dirty_pages = 0u;
        syncStateToDevice();

        uint32_t gridPages = (cfg.num_guest_pages + 255u) / 256u;
        rv32_cuda_init_page_table<<<gridPages, 256, 0, stream>>>(dPageTable, dDirtyPages);

        uint32_t totalPoolWords = cfg.pool_capacity_pages * RV32_PAGE_WORDS_U;
        uint32_t gridWords = (totalPoolWords + 255u) / 256u;
        if (codec == CodecFamily::PassH) {
            rv32_cuda_clear_pool_steps_h<<<gridWords, 256, 0, stream>>>(0u, totalPoolWords, dRamPoolH);
        } else {
            rv32_cuda_clear_pool_steps_d<<<gridWords, 256, 0, stream>>>(0u, totalPoolWords, dRamPoolD);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void loadKernel(const std::vector<uint8_t>& image, const std::vector<uint8_t>& dtb, double fetchMs = 0.0) {
        auto t0 = std::chrono::steady_clock::now();
        loadedImage = image;
        loadedDtb = dtb;
        imageSha256 = sha256_bytes_hex(image.data(), image.size());
        dtbSha256   = sha256_bytes_hex(dtb.data(), dtb.size());
        uint32_t dtbPtr = ((cfg.ram_bytes - static_cast<uint32_t>(dtb.size()) - 256u) & ~15u);
        entryPc = RV32_RAM_BASE_U;
        dtbPa   = RV32_RAM_BASE_U + dtbPtr;
        auto t1 = std::chrono::steady_clock::now();
        timing.fetchMs = fetchMs;
        timing.loadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void bulkLoadWordsToGpu(uint32_t baseWord, const uint32_t* words, uint32_t numWords) {
        if (numWords == 0u) return;
        std::vector<uint32_t> pagesToAlloc;
        uint32_t lastPage = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < numWords; ++i) {
            if (words[i] != 0u) {
                uint32_t pidx = (baseWord + i) >> RV32_PAGE_SHIFT_U;
                if (pidx != lastPage) {
                    pagesToAlloc.push_back(pidx);
                    lastPage = pidx;
                }
            }
        }
        if (pagesToAlloc.empty()) return;

        if (hState.allocated_pages + pagesToAlloc.size() > cfg.pool_capacity_pages) {
            growPool(static_cast<uint32_t>(hState.allocated_pages + pagesToAlloc.size() + 256u));
        }

        uint32_t baseStep = hState.step_counter;
        hState.step_counter += numWords;
        syncStateToDevice();

        uint32_t* dPageList = uploadDevice<uint32_t>(pagesToAlloc.data(), pagesToAlloc.size() * sizeof(uint32_t));
        uint32_t* dSrcWords = uploadDevice<uint32_t>(words, static_cast<size_t>(numWords) * sizeof(uint32_t));

        AllocPagesParams ap = { static_cast<uint32_t>(pagesToAlloc.size()), 1u };
        BulkLoadParams lp = { baseWord, numWords, baseStep, 0u };

        rv32_cuda_alloc_pages<<<1, 1, 0, stream>>>(ap, dPageList, dPageTable, dDirtyPages, dState);
        uint32_t grid = (numWords + 255u) / 256u;
        if (codec == CodecFamily::PassH) {
            rv32_cuda_bulk_encode_words_h<<<grid, 256, 0, stream>>>(lp, dHTabTh, dSrcWords, dPageTable, dRamPoolH);
        } else {
            rv32_cuda_bulk_encode_words_d<<<grid, 256, 0, stream>>>(lp, dDTabTh, dDSigPsi, dDSigLam, dSrcWords, dPageTable, dRamPoolD);
        }
        syncStateFromDevice();
        cudaFree(dPageList);
        cudaFree(dSrcWords);
    }

    void bulkLoadImageBytesToGpu(uint32_t ofs, const std::vector<uint8_t>& data) {
        if (data.empty()) return;
        if ((ofs & 3u) == 0u && (data.size() & 3u) == 0u) {
            bulkLoadWordsToGpu(ofs >> 2u, reinterpret_cast<const uint32_t*>(data.data()),
                               static_cast<uint32_t>(data.size() >> 2u));
        } else {
            writeMemoryBytes(RV32_RAM_BASE_U + ofs, data.data(), data.size());
        }
    }

    void writeMemoryBytes(uint32_t physAddr, const uint8_t* data, size_t len) {
        if (len == 0) return;
        uint32_t ofs = physAddr - RV32_RAM_BASE_U;
        uint8_t* dSrc = uploadDevice<uint8_t>(data, len);
        WriteBytesParams wp = { ofs, static_cast<uint32_t>(len) };
        syncStateToDevice();
        if (codec == CodecFamily::PassH) {
            rv32_cuda_write_bytes_h<<<1, 1, 0, stream>>>(wp, dHTabTh, dHTabPsi, dSrc, dPageTable, dDirtyPages, dRamPoolH, dState);
        } else {
            rv32_cuda_write_bytes_d<<<1, 1, 0, stream>>>(wp, dDTabTh, dDTabPsi, dDSigPsi, dDSigLam, dSrc, dPageTable, dDirtyPages, dRamPoolD, dState);
        }
        syncStateFromDevice();
        cudaFree(dSrc);
    }

    std::vector<uint8_t> readMemoryBytes(uint32_t physAddr, uint32_t len) {
        if (len == 0) return {};
        uint32_t ofs = physAddr - RV32_RAM_BASE_U;
        if (ofs + len > cfg.ram_bytes) return {};
        uint32_t firstWord = ofs >> 2u;
        uint32_t lastWord = (ofs + len - 1u) >> 2u;
        uint32_t wordCount = lastWord - firstWord + 1u;

        uint32_t grid = (wordCount + 255u) / 256u;
        if (codec == CodecFamily::PassH) {
            rv32_cuda_export_ram_range_h<<<grid, 256, 0, stream>>>(firstWord, wordCount, dHTabPsi, dPageTable, dRamPoolH, dDenseRamOut);
        } else {
            rv32_cuda_export_ram_range_d<<<grid, 256, 0, stream>>>(firstWord, wordCount, dDTabPsi, dDSigPsi, dDSigLam, dPageTable, dRamPoolD, dDenseRamOut);
        }
        std::vector<uint32_t> words(wordCount, 0u);
        CUDA_CHECK(cudaMemcpyAsync(words.data(), dDenseRamOut, wordCount * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint8_t* raw = reinterpret_cast<const uint8_t*>(words.data());
        uint32_t lead = ofs & 3u;
        return std::vector<uint8_t>(raw + lead, raw + lead + len);
    }

    void resetCold(uint32_t customEntryPc = 0u) {
        auto t0 = std::chrono::steady_clock::now();
        hostUartTxAccum.clear();
        CUDA_CHECK(cudaMemsetAsync(dUartRx, 0, RV32_UART_BUF_CAP, stream));

        bool hasKernel = (!loadedImage.empty() && !loadedDtb.empty());
        clearGpuMemoryPages();
        if (hasKernel) {
            bulkLoadImageBytesToGpu(0u, loadedImage);
            bulkLoadImageBytesToGpu(dtbPa - RV32_RAM_BASE_U, loadedDtb);
        }

        hState.reset_entry_pc = (customEntryPc != 0u) ? customEntryPc : entryPc;
        hState.reset_dtb_pa = dtbPa;
        hState.has_linux_dtb = hasKernel ? 1u : 0u;
        syncStateToDevice();

        if (codec == CodecFamily::PassH) {
            rv32_cuda_reset_cold_h<<<1, blockSize, 0, stream>>>(dHTabTh, dHTabPsi, dLatches, dCoreCoordsH, dState);
        } else {
            rv32_cuda_reset_cold_d<<<1, blockSize, 0, stream>>>(dDTabTh, dDTabPsi, dDSigPsi, dDSigLam, dLatches, dCoreCoordsD, dState);
        }
        syncStateFromDevice();
        auto t1 = std::chrono::steady_clock::now();
        timing.resetMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Stream-ordered UART RX enqueue with strict ring-capacity guard (no silent overwrite)
    void writeUart(const uint8_t* bytes, size_t len) {
        if (len == 0) return;
        const uint32_t used = hState.uart_rx_tail - hState.uart_rx_head;
        if (static_cast<size_t>(used) + len > RV32_UART_BUF_CAP) {
            throw std::runtime_error("UART RX ring buffer overflow (used=" + std::to_string(used) +
                                     ", add=" + std::to_string(len) + ")");
        }
        std::vector<uint8_t> ring(RV32_UART_BUF_CAP, 0u);
        CUDA_CHECK(cudaMemcpyAsync(ring.data(), dUartRx, RV32_UART_BUF_CAP, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < len; ++i) {
            ring[hState.uart_rx_tail % RV32_UART_BUF_CAP] = bytes[i];
            hState.uart_rx_tail += 1u;
        }
        CUDA_CHECK(cudaMemcpyAsync(dUartRx, ring.data(), RV32_UART_BUF_CAP, cudaMemcpyHostToDevice, stream));
        syncStateToDevice();
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Export codec-independent checkpoint state from GPU-private particle buffers
    std::string exportCheckpointState(
        std::vector<uint32_t>& outCoreWords,
        std::vector<uint8_t>& outUartRxRing,
        std::vector<uint32_t>& outRamWords
    ) {
        outCoreWords.resize(cfg.latch_words);
        outUartRxRing.resize(RV32_UART_BUF_CAP);
        outRamWords.resize(cfg.ram_words);

        if (codec == CodecFamily::PassH) {
            rv32_cuda_export_core_words_h<<<1, 64, 0, stream>>>(dHTabPsi, dCoreCoordsH, dCoreWordsOut);
        } else {
            rv32_cuda_export_core_words_d<<<1, 64, 0, stream>>>(dDTabPsi, dDSigPsi, dDSigLam, dCoreCoordsD, dCoreWordsOut);
        }
        uint32_t grid = (cfg.ram_words + 255u) / 256u;
        if (codec == CodecFamily::PassH) {
            rv32_cuda_export_ram_range_h<<<grid, 256, 0, stream>>>(0u, cfg.ram_words, dHTabPsi, dPageTable, dRamPoolH, dDenseRamOut);
        } else {
            rv32_cuda_export_ram_range_d<<<grid, 256, 0, stream>>>(0u, cfg.ram_words, dDTabPsi, dDSigPsi, dDSigLam, dPageTable, dRamPoolD, dDenseRamOut);
        }
        CUDA_CHECK(cudaMemcpyAsync(outCoreWords.data(), dCoreWordsOut, cfg.latch_words * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(outUartRxRing.data(), dUartRx, RV32_UART_BUF_CAP, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(outRamWords.data(), dDenseRamOut, static_cast<size_t>(cfg.ram_words) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        Rv32ArchSnapshotGpu snap = snapshot();
        return computeCanonicalStateSha256(snap, outRamWords.data(), cfg.ram_words);
    }

    // Restore codec-independent checkpoint into fresh GPU-private particle buffers & verify SHA-256
    std::string restoreCheckpointState(
        const AqCudaCheckpointHeader& hdr,
        const std::vector<uint32_t>& coreWords,
        const std::vector<uint8_t>& uartRxRing,
        const std::vector<uint32_t>& ramWords
    ) {
        if (hdr.ram_words != cfg.ram_words || coreWords.size() != cfg.latch_words || uartRxRing.size() != RV32_UART_BUF_CAP) {
            throw std::runtime_error("Checkpoint dimensions do not match initialized CUDA engine");
        }
        hostUartTxAccum.clear();
        clearGpuMemoryPages();
        hState.step_counter = (hdr.gpu_state.step_counter == 0u) ? 1u : hdr.gpu_state.step_counter;
        bulkLoadWordsToGpu(0u, ramWords.data(), cfg.ram_words);

        uint32_t allocPagesAfterLoad = hState.allocated_pages;
        uint32_t dirtyPagesAfterLoad = hState.dirty_pages;
        uint32_t stepAfterLoad = hState.step_counter;

        hState = hdr.gpu_state;
        hState.allocated_pages = allocPagesAfterLoad;
        hState.dirty_pages = dirtyPagesAfterLoad;
        hState.step_counter = stepAfterLoad;
        hState.status_code = RV32_STATUS_OK;
        hState.uart_tx_count = 0u;
        syncStateToDevice();

        uint32_t* dCoreIn = uploadDevice<uint32_t>(coreWords.data(), coreWords.size() * sizeof(uint32_t));
        if (codec == CodecFamily::PassH) {
            rv32_cuda_restore_core_words_h<<<1, 64, 0, stream>>>(dHTabTh, dCoreIn, hState.step_counter, dCoreCoordsH, dState);
        } else {
            rv32_cuda_restore_core_words_d<<<1, 64, 0, stream>>>(dDTabTh, dDSigPsi, dDSigLam, dCoreIn, hState.step_counter, dCoreCoordsD, dState);
        }
        CUDA_CHECK(cudaMemcpyAsync(dUartRx, uartRxRing.data(), RV32_UART_BUF_CAP, cudaMemcpyHostToDevice, stream));
        syncStateFromDevice();
        cudaFree(dCoreIn);

        return computeStateSha256();
    }

    struct AdvanceOut {
        uint64_t instructions = 0;
        uint64_t cycles = 0;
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

    AdvanceOut advance(uint64_t maxInstructions, uint64_t maxCycles = 0xFFFFFFFFFFFFFFFFull,
                       uint32_t batchInsns = 0u, bool stopOnSyscon = false, bool stopOnPrompt = false) {
        AdvanceOut res;
        uint64_t remInsns = maxInstructions;
        uint64_t remCycs  = maxCycles;
        uint32_t chunkSize = (batchInsns == 0u)
            ? static_cast<uint32_t>(std::min<uint64_t>(maxInstructions, 100000ull))
            : batchInsns;

        auto tWall0 = std::chrono::steady_clock::now();

        while (remInsns > 0 && remCycs > 0) {
            uint32_t thisInsns = static_cast<uint32_t>(std::min<uint64_t>(remInsns, chunkSize));
            uint32_t thisCycs  = static_cast<uint32_t>(std::min<uint64_t>(remCycs, 0xFFFFFFFFull));
            hState.max_instructions = thisInsns;
            hState.max_cycles       = thisCycs;
            hState.stop_on_syscon   = stopOnSyscon ? 1u : 0u;
            hState.stop_on_prompt   = stopOnPrompt ? 1u : 0u;
            hState.uart_tx_count    = 0u;
            syncStateToDevice();

            CUDA_CHECK(cudaEventRecord(evStart, stream));
            if (schedule == ScheduleMode::A0Lut5) {
                if (codec == CodecFamily::PassH) {
                    rv32_cuda_step_fused_a0_lut5_h<<<1, blockSize, 0, stream>>>(
                        dHTabTh, dHTabPsi, dA0Lut5Fetch, dA0Lut5Pre, dA0Lut5Post, dA0LatchRefs,
                        dCoreCoordsH, dPageTable, dDirtyPages, dRamPoolH, dUartRx, dUartTx, dState);
                } else {
                    rv32_cuda_step_fused_a0_lut5_d<<<1, blockSize, 0, stream>>>(
                        dDTabTh, dDTabPsi, dDSigPsi, dDSigLam, dA0Lut5Fetch, dA0Lut5Pre, dA0Lut5Post, dA0LatchRefs,
                        dCoreCoordsD, dPageTable, dDirtyPages, dRamPoolD, dUartRx, dUartTx, dState);
                }
            } else if (schedule == ScheduleMode::A0Lut3) {
                rv32_cuda_step_fused_a0_lut3_h<<<1, blockSize, 0, stream>>>(
                    dHTabTh, dHTabPsi, dA0Lut3Fetch, dA0Lut3Pre, dA0Lut3Post, dA0LatchRefs,
                    dCoreCoordsH, dPageTable, dDirtyPages, dRamPoolH, dUartRx, dUartTx, dState);
            } else if (schedule == ScheduleMode::A0Vec) {
#if AQ_ENABLE_A0_VEC
                rv32_cuda_step_fused_a0_vec_h<<<1, 64u, 0, stream>>>(
                    dHTabTh, dHTabPsi, dCoreCoordsH, dPageTable, dDirtyPages, dRamPoolH, dUartRx, dUartTx, dState);
#endif
            } else {
                if (codec == CodecFamily::PassH) {
                    rv32_cuda_step_fused_h<<<1, blockSize, 0, stream>>>(
                        dHTabTh, dHTabPsi, dGatesFetch, dGatesPre, dGatesPost, dLatches,
                        dCoreCoordsH, dPageTable, dDirtyPages, dRamPoolH, dUartRx, dUartTx, dState);
                } else {
                    rv32_cuda_step_fused_d<<<1, blockSize, 0, stream>>>(
                        dDTabTh, dDTabPsi, dDSigPsi, dDSigLam, dGatesFetch, dGatesPre, dGatesPost, dLatches,
                        dCoreCoordsD, dPageTable, dDirtyPages, dRamPoolD, dUartRx, dUartTx, dState);
                }
            }
            CUDA_CHECK(cudaEventRecord(evStop, stream));
            CUDA_CHECK(cudaMemcpyAsync(&hState, dState, sizeof(hState), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            float gpuMsF = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&gpuMsF, evStart, evStop));
            res.gpuMs += static_cast<double>(gpuMsF);
            res.dispatches += 1u;
            timing.kernelLaunches += 1u;

            if (hState.uart_tx_count > 0u) {
                uint32_t n = std::min(hState.uart_tx_count, RV32_UART_BUF_CAP);
                CUDA_CHECK(cudaMemcpyAsync(hUartTxScratch.data(), dUartTx, n, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                res.uartTx.insert(res.uartTx.end(), hUartTxScratch.begin(), hUartTxScratch.begin() + n);
                hostUartTxAccum.insert(hostUartTxAccum.end(), hUartTxScratch.begin(), hUartTxScratch.begin() + n);
            }

            res.instructions += hState.batch_instructions;
            res.cycles       += hState.batch_cycles;
            remInsns = (remInsns > hState.batch_instructions) ? (remInsns - hState.batch_instructions) : 0ull;
            remCycs  = (remCycs  > hState.batch_cycles)       ? (remCycs  - hState.batch_cycles)       : 0ull;
            res.statusCode = hState.status_code;

            if (stopOnPrompt && hState.prompt_detected != 0u) {
                res.promptReached = true;
                if (hState.status_code == RV32_STATUS_UART_TX_FULL) hState.status_code = RV32_STATUS_PROMPT_REACHED;
                res.statusCode = hState.status_code;
                break;
            }
            if (hState.status_code == RV32_STATUS_UART_TX_FULL) {
                hState.status_code = RV32_STATUS_OK;
                continue;
            }
            if (hState.status_code == RV32_STATUS_POOL_EXHAUSTED) {
                uint32_t nextPages = std::min(cfg.num_guest_pages, std::max(cfg.pool_capacity_pages * 2u, cfg.pool_capacity_pages + 256u));
                if (growPool(nextPages)) {
                    hState.status_code = RV32_STATUS_OK;
                    continue;
                }
                break;
            }
            if (hState.status_code == RV32_STATUS_PROMPT_REACHED) {
                res.promptReached = true;
                break;
            }
            if (hState.status_code != RV32_STATUS_OK) break;
            if (hState.batch_cycles == 0u) break;
        }

        auto tWall1 = std::chrono::steady_clock::now();
        res.wallMs = std::chrono::duration<double, std::milli>(tWall1 - tWall0).count();
        res.hostOrchMs = std::max(0.0, res.wallMs - res.gpuMs);
        res.sysconWritten = (hState.syscon_written != 0u);
        res.sysconVal = hState.syscon_val;
        if (hState.prompt_detected != 0u) res.promptReached = true;

        timing.hostWallExecMs += res.wallMs;
        timing.gpuKernelExecMs += res.gpuMs;
        timing.hostOrchestrationMs += res.hostOrchMs;
        return res;
    }

    Rv32ArchSnapshotGpu snapshot() {
        if (codec == CodecFamily::PassH) {
            rv32_cuda_export_snapshot_h<<<1, 1, 0, stream>>>(dHTabPsi, dCoreCoordsH, dState, dSnapOut);
        } else {
            rv32_cuda_export_snapshot_d<<<1, 1, 0, stream>>>(dDTabPsi, dDSigPsi, dDSigLam, dCoreCoordsD, dState, dSnapOut);
        }
        Rv32ArchSnapshotGpu snap{};
        CUDA_CHECK(cudaMemcpyAsync(&snap, dSnapOut, sizeof(snap), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return snap;
    }

    std::string computeStateSha256(Rv32ArchSnapshotGpu* outSnap = nullptr) {
        Rv32ArchSnapshotGpu snap = snapshot();
        if (outSnap) *outSnap = snap;
        uint32_t grid = (cfg.ram_words + 255u) / 256u;
        if (codec == CodecFamily::PassH) {
            rv32_cuda_export_ram_range_h<<<grid, 256, 0, stream>>>(0u, cfg.ram_words, dHTabPsi, dPageTable, dRamPoolH, dDenseRamOut);
        } else {
            rv32_cuda_export_ram_range_d<<<grid, 256, 0, stream>>>(0u, cfg.ram_words, dDTabPsi, dDSigPsi, dDSigLam, dPageTable, dRamPoolD, dDenseRamOut);
        }
        CUDA_CHECK(cudaMemcpyAsync(hDenseRamOut.data(), dDenseRamOut,
                                   static_cast<size_t>(cfg.ram_words) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return computeCanonicalStateSha256(snap, hDenseRamOut.data(), cfg.ram_words);
    }

    uint64_t residentGpuBytes() const {
        uint64_t wordBytes = (codec == CodecFamily::PassH) ? sizeof(ParticleWordH) : sizeof(ParticleWordD);
        uint64_t sharedTables = (codec == CodecFamily::PassH) ? (32768ull + 164ull) : (163840ull + 1756ull);
        uint64_t activeScheduleTableBytes = (schedule == ScheduleMode::Baseline) ? irTableBytes : a0TableBytes;
        uint64_t coreBytes = static_cast<uint64_t>(cfg.latch_words) * wordBytes;
        uint64_t committedRamParticleBytes = static_cast<uint64_t>(hState.allocated_pages) * RV32_PAGE_WORDS_U * wordBytes;
        uint64_t pageMetaBytes = static_cast<uint64_t>(cfg.num_guest_pages) * (sizeof(uint32_t) + sizeof(uint8_t));
        return sharedTables + activeScheduleTableBytes + coreBytes + committedRamParticleBytes + pageMetaBytes;
    }

    uint64_t allocatedGpuPoolBytes() const {
        uint64_t wordBytes = (codec == CodecFamily::PassH) ? sizeof(ParticleWordH) : sizeof(ParticleWordD);
        return static_cast<uint64_t>(cfg.pool_capacity_pages) * RV32_PAGE_WORDS_U * wordBytes;
    }

    std::string buildObservationJson() const {
        bool isH = (codec == CodecFamily::PassH);
        uint32_t ppw = isH ? 1u : 2u;
        uint64_t allocWords = static_cast<uint64_t>(hState.allocated_pages) * RV32_PAGE_WORDS_U;
        uint64_t totalParticleOps = hState.core_particle_encode_ops + hState.core_particle_decode_ops +
                                    hState.mem_particle_encode_ops + hState.mem_particle_decode_ops;
        const char* schedName = scheduleModeName(schedule);
        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{"
           << "\"adapter\":\"cuda-gpu-particle-rv32-" << schedName << "-" << (isH ? "pass_h" : "pass_d") << "-coordinate\","
           << "\"gpuDevice\":\"" << jsonEscape(devProp.name) << "\","
           << "\"cudaComputeCapability\":\"" << devProp.major << "." << devProp.minor << "\","
           << "\"scheduleMode\":\"" << schedName << "\","
           << "\"barriersPerCycle\":" << scheduleBarriersPerCycle(schedule) << ","
           << "\"coreCodecFamily\":\"" << (isH ? "pass_h" : "pass_d") << "\","
           << "\"memoryCodecFamily\":\"" << (isH ? "pass_h" : "pass_d") << "\","
           << "\"actualMode\":\"coordinate\","
           << "\"erasureMode\":\"" << (cfg.erasure_mode == 0u ? "discard-labeled" : "reversible-log") << "\","
           << "\"bufferOwnership\":\"cuda-gpu-private\","
           << "\"blockSize\":" << (schedule == ScheduleMode::A0Vec ? 64u : blockSize) << ","
           << "\"counts\":{"
           << "\"coreJunctions\":" << coreJunctions << ","
           << "\"ramLogicalJunctions\":" << ramLogicalJunctions << ","
           << "\"totalLogicalJunctions\":" << (static_cast<uint64_t>(coreJunctions) + ramLogicalJunctions) << ","
           << "\"instructions\":" << hState.total_instructions << ","
           << "\"cycles\":" << hState.total_cycles << ","
           << "\"coreStructuralEvals\":" << hState.total_core_structural_evals << ","
           << "\"coreRelaxEvals\":" << hState.total_core_relax_evals << ","
           << "\"coreLatchWordCount\":" << cfg.latch_words << ","
           << "\"coreAllocatedParticles\":" << (cfg.latch_words * ppw) << ","
           << "\"coreParticleEncodeOps\":" << hState.core_particle_encode_ops << ","
           << "\"coreParticleDecodeOps\":" << hState.core_particle_decode_ops << ","
           << "\"totalParticleOps\":" << totalParticleOps << ","
           << "\"coreDiscardedBits\":" << hState.core_discarded_bits << ","
           << "\"ramWordReads\":" << hState.mem_total_word_reads << ","
           << "\"ramWordWrites\":" << hState.mem_total_word_writes << ","
           << "\"ramJunctionEvals\":" << hState.mem_total_junction_evals << ","
           << "\"ramParticleEncodeOps\":" << hState.mem_particle_encode_ops << ","
           << "\"ramParticleDecodeOps\":" << hState.mem_particle_decode_ops << ","
           << "\"ramParticleRoundtripOps\":" << hState.mem_particle_roundtrip_ops << ","
           << "\"ramDiscardedBits\":" << hState.mem_discarded_bits << ","
           << "\"ramRetainedAncillaBits\":" << hState.mem_retained_ancilla_bits
           << "},"
           << "\"memory\":{"
           << "\"logicalGuestBytes\":" << cfg.ram_bytes << ","
           << "\"allocatedPages\":" << hState.allocated_pages << ","
           << "\"dirtyPages\":" << hState.dirty_pages << ","
           << "\"poolCapacityPages\":" << cfg.pool_capacity_pages << ","
           << "\"allocatedWords\":" << allocWords << ","
           << "\"allocatedParticles\":" << (allocWords * ppw) << ","
           << "\"bitsPerParticle\":" << (isH ? 56.584962500721154 : 16.0) << ","
           << "\"usableWordBits\":32,"
           << "\"particlesPerWord32\":" << ppw << ","
           << "\"measuredResidentGpuBytes\":" << residentGpuBytes() << ","
           << "\"allocatedGpuPoolBytes\":" << allocatedGpuPoolBytes()
           << "},"
           << "\"lastCoreCoords\":[";
        for (uint32_t i = 0; i < hState.last_core_coord_len; ++i) {
            if (i > 0) os << ",";
            os << hState.last_core_coords[i];
        }
        os << "],"
           << "\"time\":{"
           << "\"fetchMs\":" << timing.fetchMs << ","
           << "\"compileMs\":" << timing.compileMs << ","
           << "\"allocateMs\":" << timing.allocateMs << ","
           << "\"loadMs\":" << timing.loadMs << ","
           << "\"resetMs\":" << timing.resetMs << ","
           << "\"hostWallExecMs\":" << timing.hostWallExecMs << ","
           << "\"gpuKernelExecMs\":" << timing.gpuKernelExecMs << ","
           << "\"hostOrchestrationMs\":" << timing.hostOrchestrationMs << ","
           << "\"kernelLaunches\":" << timing.kernelLaunches
           << "}"
           << "}";
        return os.str();
    }
};

// ============================================================================
// Mode 1: Verification & Head-to-Head A0 vs Baseline Sweep (`--verify`)
// ============================================================================
static int runVerificationSuite(const std::string& runtimeDir, const std::string& a0DirOverride,
                                uint32_t extendedInsns, uint32_t blockSize, int deviceId) {
    const std::string bootDir = runtimeDir + "/fixtures/boot";
    auto image = readBinFile(bootDir + "/Image");
    auto dtb   = readBinFile(bootDir + "/aquarius_16mb.dtb");
    const std::string a0Dir = resolveA0ArtifactsDir(runtimeDir, a0DirOverride);

    const uint32_t directedProg[] = {
        0x00700293u, 0x00600313u, 0x026283b3u, 0x80001437u,
        0xdeadc4b7u, 0xeef48493u, 0x00942023u, 0x00142503u,
        0x007410a3u, 0x00042583u, 0x10000637u, 0x04100693u,
        0x00d60023u, 0x11100737u, 0x55500793u, 0x00f72023u,
    };
    const uint32_t numDirected = static_cast<uint32_t>(sizeof(directedProg) / sizeof(directedProg[0]));
    int failures = 0;

    auto runVariant = [&](ScheduleMode sched, CudaRv32Engine::CodecFamily fam, uint32_t blk,
                          uint32_t extN, double* outGpuMs2000) -> std::string {
        CudaRv32Engine eng;
        eng.init(runtimeDir, fam, blk, 1536, deviceId, sched, a0Dir);

        eng.resetCold(RV32_RAM_BASE_U);
        eng.writeMemoryBytes(RV32_RAM_BASE_U, reinterpret_cast<const uint8_t*>(directedProg), sizeof(directedProg));
        auto dRes = eng.advance(numDirected, 0xFFFFFFFFull, numDirected, false, false);
        auto dSnap = eng.snapshot();
        std::string dUart(dRes.uartTx.begin(), dRes.uartTx.end());
        bool directedOk = (dRes.instructions == numDirected && dRes.cycles > numDirected &&
                           dSnap.x[5] == 7u && dSnap.x[6] == 6u && dSnap.x[7] == 42u &&
                           dSnap.x[10] == 0x00deadbeu && dSnap.x[11] == 0xde002aefu &&
                           dUart == "A" && dRes.sysconWritten && dRes.sysconVal == 0x555u);
        if (!directedOk) ++failures;

        eng.loadKernel(image, dtb);
        eng.resetCold();
        std::string sha0 = eng.computeStateSha256();
        bool sha0Ok = (sha0 == EXPECTED_INSN0_SHA256);
        if (!sha0Ok) ++failures;

        auto b200 = eng.advance(200, 0xFFFFFFFFull, 200, false, false);
        std::string sha200 = eng.computeStateSha256();
        bool sha200Ok = (sha200 == EXPECTED_INSN200_SHA256 && b200.instructions == 200 && b200.cycles == 200);
        if (!sha200Ok) ++failures;

        std::string shaExt;
        bool shaExtOk = true;
        CudaRv32Engine::AdvanceOut bExt{};
        if (extN > 200u) {
            eng.resetCold();
            bExt = eng.advance(extN, 0xFFFFFFFFull, std::min(extN, 10000u), false, false);
            shaExt = eng.computeStateSha256();
            shaExtOk = (extN != 2000u) || (shaExt == EXPECTED_INSN2000_SHA256);
            if (!shaExtOk) ++failures;
            if (outGpuMs2000) *outGpuMs2000 = bExt.gpuMs;
        }

        double ips200 = (b200.gpuMs > 0.0) ? (200.0 * 1000.0 / b200.gpuMs) : 0.0;
        double ipsExt = (bExt.gpuMs > 0.0) ? (static_cast<double>(bExt.instructions) * 1000.0 / bExt.gpuMs) : 0.0;
        fprintf(stderr,
            "[CUDA %-8s %s blk=%3u] GPU=%s | directed=%s | sha0=%s sha200=%s (%.1f insns/s) | ext%u=%s gpu=%.3fms (%.1f insns/s)\n",
            scheduleModeName(sched), (fam == CudaRv32Engine::CodecFamily::PassH ? "pass_h" : "pass_d"),
            (sched == ScheduleMode::A0Vec ? 64u : blk), eng.devProp.name,
            directedOk ? "PASS" : "FAIL", sha0Ok ? "MATCH" : "FAIL", sha200Ok ? "MATCH" : "FAIL", ips200,
            extN, shaExtOk ? "MATCH" : "FAIL", bExt.gpuMs, ipsExt);

        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{"
           << "\"schedule\":\"" << scheduleModeName(sched) << "\","
           << "\"barriersPerCycle\":" << scheduleBarriersPerCycle(sched) << ","
           << "\"codec\":\"" << (fam == CudaRv32Engine::CodecFamily::PassH ? "pass_h" : "pass_d") << "\","
           << "\"gpuDevice\":\"" << jsonEscape(eng.devProp.name) << "\","
           << "\"directed\":{\"pass\":" << (directedOk ? "true" : "false")
           << ",\"instructions\":" << dRes.instructions << ",\"cycles\":" << dRes.cycles
           << ",\"gpuMs\":" << dRes.gpuMs << ",\"wallMs\":" << dRes.wallMs << "},"
           << "\"linux200\":{\"sha0\":\"" << sha0 << "\",\"sha0Match\":" << (sha0Ok ? "true" : "false")
           << ",\"sha200\":\"" << sha200 << "\",\"sha200Match\":" << (sha200Ok ? "true" : "false")
           << ",\"wallMs\":" << b200.wallMs << ",\"gpuMs\":" << b200.gpuMs
           << ",\"hostOrchMs\":" << b200.hostOrchMs << ",\"gpuInsnsPerSec\":" << ips200 << "},"
           << "\"linuxExtended\":{\"instructions\":" << bExt.instructions << ",\"cycles\":" << bExt.cycles
           << ",\"sha256\":\"" << shaExt << "\",\"sha2000Match\":" << (shaExtOk ? "true" : "false")
           << ",\"wallMs\":" << bExt.wallMs << ",\"gpuMs\":" << bExt.gpuMs
           << ",\"hostOrchMs\":" << bExt.hostOrchMs << ",\"gpuInsnsPerSec\":" << ipsExt << "},"
           << "\"observation\":" << eng.buildObservationJson()
           << "}";
        return os.str();
    };

    double baseGpuMs = 0.0, lut5GpuMs = 0.0, lut3GpuMs = 0.0, vecGpuMs = 0.0;
    std::string baseH = runVariant(ScheduleMode::Baseline, CudaRv32Engine::CodecFamily::PassH, blockSize, extendedInsns, &baseGpuMs);
    std::string lut5H = "null";
    std::string lut5D = "null";
    std::string lut3H = "null";
    std::string vecH  = "null";

    if (!a0Dir.empty() && fileExists(a0Dir + "/a0_lut5_schedule.bin")) {
        lut5H = runVariant(ScheduleMode::A0Lut5, CudaRv32Engine::CodecFamily::PassH, blockSize, extendedInsns, &lut5GpuMs);
        lut5D = runVariant(ScheduleMode::A0Lut5, CudaRv32Engine::CodecFamily::PassD, blockSize, 200u, nullptr);
    }
    if (!a0Dir.empty() && fileExists(a0Dir + "/a0_lut3_schedule.bin")) {
        lut3H = runVariant(ScheduleMode::A0Lut3, CudaRv32Engine::CodecFamily::PassH, blockSize, extendedInsns, &lut3GpuMs);
    }
#if AQ_ENABLE_A0_VEC
    vecH = runVariant(ScheduleMode::A0Vec, CudaRv32Engine::CodecFamily::PassH, 64u, extendedInsns, &vecGpuMs);
#endif

    double spdLut5 = (lut5GpuMs > 0.0 && baseGpuMs > 0.0) ? (baseGpuMs / lut5GpuMs) : 0.0;
    double spdLut3 = (lut3GpuMs > 0.0 && baseGpuMs > 0.0) ? (baseGpuMs / lut3GpuMs) : 0.0;
    double spdVec  = (vecGpuMs  > 0.0 && baseGpuMs > 0.0) ? (baseGpuMs / vecGpuMs)  : 0.0;

    printf("{\"schema\":\"aquarius.cuda-a0-verify-report.v2\",\"backend\":\"cuda\","
           "\"baseline_pass_h\":%s,\"a0_lut5_pass_h\":%s,\"a0_lut5_pass_d\":%s,"
           "\"a0_lut3_pass_h\":%s,\"a0_vec_pass_h\":%s,"
           "\"speedupVsBaseline\":{\"a0_lut5\":%.4f,\"a0_lut3\":%.4f,\"a0_vec\":%.4f},"
           "\"allPassed\":%s,\"failures\":%d}\n",
           baseH.c_str(), lut5H.c_str(), lut5D.c_str(), lut3H.c_str(), vecH.c_str(),
           spdLut5, spdLut3, spdVec, (failures == 0 ? "true" : "false"), failures);
    return (failures == 0) ? 0 : 1;
}

// ============================================================================
// Mode 2: Full R05 Cold Boot Harness (`--boot-linux`) with A0 + Durable S3 Resume
// ============================================================================
struct BootConfig {
    std::string runtimeDir;
    std::string a0ArtifactsDir;
    std::string imagePath;
    std::string dtbPath;
    std::string outDir;
    std::string checkpointDir;
    std::string resumePath;
    std::string profile = "reference"; // "reference" | "r05" | "custom"
    std::string afterPromptCmd;
    CudaRv32Engine::CodecFamily codec = CudaRv32Engine::CodecFamily::PassH;
    ScheduleMode schedule = ScheduleMode::A0Lut5;
    uint32_t blockSize = 256u;
    uint32_t poolPages = 4096u;
    uint32_t batchInsns = 100000u;
    uint64_t checkpointInterval = 10000000ull;
    uint64_t maxInsns = 60000000ull;
    uint64_t postPromptInsns = 9000000ull; // Covers 114-char R05 feed (4.77M) + 4.23M execution tail
    bool verifyPrefix200 = true;
    bool verifyCheckpoints = true;
    bool saveCheckpoints = true;
    bool stopAtPrompt = false;
    int deviceId = 0;
};

static int runColdBootHarness(const BootConfig& bc) {
    const bool isResume = !bc.resumePath.empty();
    const std::string imgPath = bc.imagePath.empty() ? (bc.runtimeDir + "/fixtures/boot/Image") : bc.imagePath;
    const std::string dtbPath = bc.dtbPath.empty()   ? (bc.runtimeDir + "/fixtures/boot/aquarius_16mb.dtb") : bc.dtbPath;

    std::string cmd = bc.afterPromptCmd;
    if (cmd.empty()) {
        if (bc.profile == "reference") {
            cmd = "uname -a; cat /proc/cpuinfo; free\n";
        } else if (bc.profile == "r05") {
            cmd = "pwd; uname -a; cat /proc/meminfo; free; echo aquarius_r05_ok > /tmp/r05.txt && cat /tmp/r05.txt; echo $((137 * 313))\n";
        }
    }

    const std::string ckptDir = !bc.checkpointDir.empty()
        ? bc.checkpointDir
        : (!bc.outDir.empty() ? (bc.outDir + "/checkpoints") : "");

    if (!bc.outDir.empty() && !mkdirRecursive(bc.outDir)) {
        fprintf(stderr, "ERROR: Failed to create output directory: %s\n", bc.outDir.c_str());
        return 2;
    }
    if (bc.saveCheckpoints && !ckptDir.empty() && !mkdirRecursive(ckptDir)) {
        fprintf(stderr, "ERROR: Failed to create checkpoint directory: %s\n", ckptDir.c_str());
        return 2;
    }

    // Phase 1: FETCH & verify pinned frozen Image + DTB hashes
    auto tFetch0 = std::chrono::steady_clock::now();
    auto image = readBinFile(imgPath);
    auto dtb   = readBinFile(dtbPath);
    std::string imgSha = sha256_bytes_hex(image.data(), image.size());
    std::string dtbSha = sha256_bytes_hex(dtb.data(), dtb.size());
    auto tFetch1 = std::chrono::steady_clock::now();
    double fetchMs = std::chrono::duration<double, std::milli>(tFetch1 - tFetch0).count();

    bool imageHashOk = (imgSha == EXPECTED_IMAGE_SHA256 && image.size() == 2492128u);
    bool dtbHashOk   = (dtbSha == EXPECTED_DTB_SHA256   && dtb.size() == 2048u);
    if (!imageHashOk || !dtbHashOk) {
        fprintf(stderr, "ERROR: Boot asset SHA-256 mismatch! Image=%s (%zu B) DTB=%s (%zu B)\n",
                imgSha.c_str(), image.size(), dtbSha.c_str(), dtb.size());
        return 2;
    }

    // Phase 2 & 3: COMPILE & ALLOCATE
    CudaRv32Engine eng;
    eng.init(bc.runtimeDir, bc.codec, bc.blockSize, bc.poolPages, bc.deviceId, bc.schedule, bc.a0ArtifactsDir);

    // Phase 4: LOAD
    eng.loadKernel(image, dtb, fetchMs);

    // Open trace JSONL & UART log directly on S3 (append on --resume, truncate on fresh cold boot)
    std::ofstream traceOut;
    std::ofstream uartOut;
    if (!bc.outDir.empty()) {
        std::ios::openmode traceMode = std::ios::out | (isResume ? std::ios::app : std::ios::trunc);
        std::ios::openmode uartMode  = std::ios::out | std::ios::binary | (isResume ? std::ios::app : std::ios::trunc);
        traceOut.open(bc.outDir + "/boot_trace.jsonl", traceMode);
        uartOut.open(bc.outDir + "/boot_uart.log", uartMode);
        if (!traceOut.is_open() || !uartOut.is_open()) {
            fprintf(stderr, "ERROR: Failed to open S3 trace/uart logs in %s\n", bc.outDir.c_str());
            return 2;
        }
    }

    uint64_t seq = 0;
    uint32_t savedCkptCount = 0;
    uint64_t uartBytesTotal = 0;
    std::string fullUartLog;
    int failures = 0;

    bool promptReached = false;
    bool promptTimingValid = false;
    uint64_t promptInsn = 0ull;
    uint64_t promptCycles = 0ull;
    double resetToPromptMs = 0.0;
    double promptGpuMs = 0.0;
    bool prefixTimingValid = false;
    double resetToPrefixMs = 0.0;
    size_t cmdPos = 0;
    uint64_t nextCmdCharInsn = 0ull;
    double baseWallMs = 0.0;

    struct RecordedCheckpoint {
        uint32_t index;
        std::string event;
        uint64_t instructions;
        uint64_t cycles;
        double wallMs;
        double gpuMs;
        std::string observedSha256;
        std::string expectedSha256;
        bool matched;
    };
    std::vector<RecordedCheckpoint> checkpoints;

    auto emitTrace = [&](const char* status, const char* event, const std::vector<uint8_t>& uartDelta,
                         double wallSec, const std::string& cpSha, bool pReached, uint64_t pInsn,
                         const std::string& detail) {
        if (!traceOut.is_open()) return;
        ++seq;
        double ips = (wallSec > 1e-6) ? (static_cast<double>(eng.hState.total_instructions) / wallSec) : 0.0;
        uint64_t totalEvals = eng.hState.total_core_structural_evals + eng.hState.mem_total_junction_evals;
        traceOut << "{\"seq\":" << seq
                 << ",\"ts\":" << std::fixed << std::setprecision(3) << nowWallEpochSec()
                 << ",\"status\":\"" << status << "\",\"event\":\"" << event << "\""
                 << ",\"schedule\":\"" << scheduleModeName(eng.schedule) << "\""
                 << ",\"execution_origin\":\"" << (isResume ? "checkpoint-resume" : "cold-reset") << "\""
                 << ",\"uart_b64\":\"" << base64Encode(uartDelta.data(), uartDelta.size()) << "\""
                 << ",\"uart_bytes_total\":" << uartBytesTotal
                 << ",\"instructions\":" << eng.hState.total_instructions
                 << ",\"cycles\":" << eng.hState.total_cycles
                 << ",\"core_junctions\":" << eng.coreJunctions
                 << ",\"ram_junctions\":" << eng.ramLogicalJunctions
                 << ",\"core_evals\":" << eng.hState.total_core_structural_evals
                 << ",\"ram_evals\":" << eng.hState.mem_total_junction_evals
                 << ",\"total_evals\":" << totalEvals
                 << ",\"wall_s\":" << wallSec
                 << ",\"gpu_s\":" << (eng.timing.gpuKernelExecMs / 1000.0)
                 << ",\"ips\":" << std::setprecision(1) << ips
                 << ",\"last_cp_hash\":\"" << cpSha << "\""
                 << ",\"prompt_reached\":" << (pReached ? "true" : "false")
                 << ",\"prompt_insn\":" << pInsn
                 << ",\"detail\":\"" << jsonEscape(detail) << "\"}\n";
        traceOut.flush();
    };

    auto persistDurableCheckpoint = [&](const std::string& stateSha, double wallNowMs) {
        if (!bc.saveCheckpoints || ckptDir.empty()) return;
        std::vector<uint32_t> coreWords;
        std::vector<uint8_t>  rxRing;
        std::vector<uint32_t> ramWords;
        std::string exportedSha = eng.exportCheckpointState(coreWords, rxRing, ramWords);
        if (exportedSha != stateSha) {
            fprintf(stderr, "ERROR: Checkpoint export SHA mismatch (%s != %s)\n",
                    exportedSha.c_str(), stateSha.c_str());
            ++failures;
            return;
        }
        AqCudaCheckpointHeader hdr{};
        hdr.codec_id = (eng.codec == CudaRv32Engine::CodecFamily::PassH) ? 0u : 1u;
        hdr.schedule_id = static_cast<uint32_t>(eng.schedule);
        hdr.ram_bytes = eng.cfg.ram_bytes;
        hdr.ram_words = eng.cfg.ram_words;
        hdr.total_latches = eng.cfg.total_latches;
        hdr.latch_words = eng.cfg.latch_words;
        hdr.core_junctions = eng.coreJunctions;
        hdr.uart_rx_cap = RV32_UART_BUF_CAP;
        hdr.gpu_state = eng.hState;
        hdr.seq = seq;
        hdr.checkpoint_count = ++savedCkptCount;
        hdr.prompt_reached = promptReached ? 1u : 0u;
        hdr.prompt_insn = promptInsn;
        hdr.prompt_cycles = promptCycles;
        hdr.cmd_pos = static_cast<uint64_t>(cmdPos);
        hdr.next_cmd_char_insn = nextCmdCharInsn;
        hdr.uart_bytes_total = uartBytesTotal;
        hdr.kernel_launches = eng.timing.kernelLaunches;
        hdr.elapsed_wall_ms = wallNowMs;
        hdr.elapsed_gpu_ms = eng.timing.gpuKernelExecMs;
        hdr.elapsed_host_orch_ms = eng.timing.hostOrchestrationMs;
        hdr.reset_to_prompt_ms = resetToPromptMs;
        hdr.prompt_gpu_ms = promptGpuMs;
        hdr.prompt_timing_valid = promptTimingValid ? 1u : 0u;
        std::strncpy(hdr.profile, bc.profile.c_str(), sizeof(hdr.profile) - 1);
        std::strncpy(hdr.after_prompt_cmd, cmd.c_str(), sizeof(hdr.after_prompt_cmd) - 1);
        std::strncpy(hdr.state_sha256, stateSha.c_str(), 64);

        std::string pNum = ckptDir + "/checkpoint_" + std::to_string(eng.hState.total_instructions) + ".aqcp";
        std::string pLatest = ckptDir + "/checkpoint_latest.aqcp";
        if (!saveCudaCheckpoint(pNum, hdr, coreWords.data(), rxRing.data(), ramWords.data()) ||
            !saveCudaCheckpoint(pLatest, hdr, coreWords.data(), rxRing.data(), ramWords.data())) {
            fprintf(stderr, "ERROR: Failed to save durable atomic checkpoint to %s\n", pNum.c_str());
            ++failures;
        }
    };

    auto tRunStart = std::chrono::steady_clock::now();

    if (isResume) {
        // Explicit opt-in checkpoint resume (never default!)
        AqCudaCheckpointHeader hdr{};
        std::vector<uint32_t> coreWords;
        std::vector<uint8_t>  rxRing;
        std::vector<uint32_t> ramWords;
        std::string errMsg;
        if (!loadCudaCheckpoint(bc.resumePath, hdr, coreWords, rxRing, ramWords, errMsg)) {
            fprintf(stderr, "ERROR: Failed to load checkpoint %s: %s\n", bc.resumePath.c_str(), errMsg.c_str());
            return 2;
        }
        std::string restoredSha = eng.restoreCheckpointState(hdr, coreWords, rxRing, ramWords);
        if (std::strncmp(restoredSha.c_str(), hdr.state_sha256, 64) != 0) {
            fprintf(stderr, "ERROR: Resumed GPU state SHA-256 mismatch! got=%s expected=%s\n",
                    restoredSha.c_str(), hdr.state_sha256);
            return 2;
        }
        seq = hdr.seq;
        savedCkptCount = hdr.checkpoint_count;
        promptReached = (hdr.prompt_reached != 0u);
        promptInsn = hdr.prompt_insn;
        promptCycles = hdr.prompt_cycles;
        cmdPos = static_cast<size_t>(hdr.cmd_pos);
        nextCmdCharInsn = hdr.next_cmd_char_insn;
        uartBytesTotal = hdr.uart_bytes_total;
        baseWallMs = hdr.elapsed_wall_ms;
        eng.timing.gpuKernelExecMs = hdr.elapsed_gpu_ms;
        eng.timing.hostOrchestrationMs = hdr.elapsed_host_orch_ms;
        eng.timing.kernelLaunches = hdr.kernel_launches;
        resetToPromptMs = hdr.reset_to_prompt_ms;
        promptGpuMs = hdr.prompt_gpu_ms;
        promptTimingValid = (hdr.prompt_timing_valid != 0u);

        // Reload existing UART log for post-prompt verification if resuming an R05 session
        if (!bc.outDir.empty() && fileExists(bc.outDir + "/boot_uart.log")) {
            auto prevUart = readBinFile(bc.outDir + "/boot_uart.log");
            fullUartLog.assign(prevUart.begin(), prevUart.end());
        }
        emitTrace(promptReached ? "shell" : "booting", "resume", {}, baseWallMs / 1000.0, restoredSha,
                  promptReached, promptInsn,
                  "Resumed from verified S3 checkpoint (explicit --resume; not cold reset)");
        fprintf(stderr, "[RESUME] path=%s schedule=%s insns=%llu cycles=%llu sha=%s (VERIFIED)\n",
                bc.resumePath.c_str(), scheduleModeName(eng.schedule),
                (unsigned long long)eng.hState.total_instructions,
                (unsigned long long)eng.hState.total_cycles, restoredSha.c_str());
    } else {
        // Phase 5: REAL COLD RESET (default route; starts T_reset_to_prompt clock)
        tRunStart = std::chrono::steady_clock::now();
        eng.resetCold();

        std::string sha0 = eng.computeStateSha256();
        bool sha0Ok = (sha0 == EXPECTED_INSN0_SHA256);
        if (!sha0Ok) ++failures;
        checkpoints.push_back({ 0u, "reset", 0ull, 0ull, eng.timing.resetMs, 0.0, sha0, EXPECTED_INSN0_SHA256, sha0Ok });
        emitTrace("booting", "start", {}, eng.timing.resetMs / 1000.0, sha0, false, 0ull,
                  "CUDA R05 cold reset complete (original Linux 6.5.12 Image + 16 MiB DTB)");
        fprintf(stderr, "[COLD RESET] GPU=%s schedule=%s codec=%s blk=%u reset=%.3fms sha0=%s (%s)\n",
                eng.devProp.name, scheduleModeName(eng.schedule),
                (bc.codec == CudaRv32Engine::CodecFamily::PassH ? "pass_h" : "pass_d"),
                (eng.schedule == ScheduleMode::A0Vec ? 64u : eng.blockSize),
                eng.timing.resetMs, sha0.c_str(), sha0Ok ? "MATCH" : "MISMATCH");

        // Optional early prefix check at insn=200
        if (bc.verifyPrefix200 && bc.maxInsns >= 200ull) {
            auto r200 = eng.advance(200ull, 0xFFFFFFFFull, 200u, false, true);
            for (uint8_t b : r200.uartTx) {
                if (b != 0u) {
                    fullUartLog.push_back(static_cast<char>(b));
                    ++uartBytesTotal;
                    if (uartOut.is_open()) uartOut.put(static_cast<char>(b));
                }
            }
            if (uartOut.is_open()) uartOut.flush();
            std::string sha200 = eng.computeStateSha256();
            bool ok200 = (sha200 == EXPECTED_INSN200_SHA256);
            if (!ok200) ++failures;
            double wMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tRunStart).count();
            resetToPrefixMs = wMs;
            prefixTimingValid = true;
            checkpoints.push_back({ 0u, "prefix_200", eng.hState.total_instructions, eng.hState.total_cycles,
                                    wMs, eng.timing.gpuKernelExecMs, sha200, EXPECTED_INSN200_SHA256, ok200 });
            fprintf(stderr, "[PREFIX 200] sha200=%s (%s) gpu=%.3fms\n", sha200.c_str(), ok200 ? "MATCH" : "MISMATCH", r200.gpuMs);
        }
    }

    // Phase 6: GUEST EXECUTION TO PROMPT + INTERACTIVE SHELL
    size_t nextCanonIdx = 0;
    uint64_t nextPeriodicCkpt = (bc.checkpointInterval > 0ull)
        ? (((eng.hState.total_instructions / bc.checkpointInterval) + 1ull) * bc.checkpointInterval)
        : 0xFFFFFFFFFFFFFFFFull;

    const uint64_t effectiveMaxInsns = (bc.profile == "reference")
        ? std::min(bc.maxInsns, CANONICAL_BOOT_CHECKPOINTS[6].instructions)
        : bc.maxInsns;

    // Exact minimum post-prompt budget so the 114-char R05 command always completes delivery + execution tail
    const uint64_t requiredPostPrompt = (!cmd.empty() && bc.profile != "reference")
        ? (250000ull + (static_cast<uint64_t>(cmd.size() - 1u) * 40000ull) + 3500000ull)
        : bc.postPromptInsns;

    while (eng.hState.total_instructions < effectiveMaxInsns) {
        // Exact boot_linux.c UART RX pacing after shell prompt
        if (promptReached && cmdPos < cmd.size() &&
            eng.hState.total_instructions >= nextCmdCharInsn &&
            eng.hState.uart_rx_valid == 0u) {
            uint8_t ch = static_cast<uint8_t>(cmd[cmdPos++]);
            eng.writeUart(&ch, 1);
            nextCmdCharInsn = eng.hState.total_instructions + 40000ull;
        }

        uint64_t curInsn = eng.hState.total_instructions;
        uint64_t targetInsn = effectiveMaxInsns;
        while (nextCanonIdx < 7 && CANONICAL_BOOT_CHECKPOINTS[nextCanonIdx].instructions <= curInsn) {
            ++nextCanonIdx;
        }
        if (bc.verifyCheckpoints && nextCanonIdx < 7) {
            bool checkThisCp = (bc.profile == "reference") || (nextCanonIdx <= 4);
            if (checkThisCp) {
                targetInsn = std::min(targetInsn, CANONICAL_BOOT_CHECKPOINTS[nextCanonIdx].instructions);
            }
        }
        if (bc.saveCheckpoints && nextPeriodicCkpt > curInsn) {
            targetInsn = std::min(targetInsn, nextPeriodicCkpt);
        }
        if (promptReached && cmdPos < cmd.size()) {
            if (nextCmdCharInsn > curInsn) {
                targetInsn = std::min(targetInsn, nextCmdCharInsn);
            } else if (eng.hState.uart_rx_valid != 0u) {
                // Bounded RX-drain poll window: never stall (stepBudget=0) and never jump 100k+ insns!
                targetInsn = std::min<uint64_t>(targetInsn, curInsn + uint64_t{500});
            }
        }
        if (promptReached && cmdPos >= cmd.size() && bc.profile != "reference") {
            uint64_t postStop = promptInsn + std::max<uint64_t>(bc.postPromptInsns, requiredPostPrompt);
            if (curInsn >= postStop) break;
            targetInsn = std::min(targetInsn, postStop);
        }

        uint64_t stepBudget = (targetInsn > curInsn) ? (targetInsn - curInsn) : 0ull;
        if (stepBudget == 0ull) break;
        uint32_t batch = static_cast<uint32_t>(std::min<uint64_t>(stepBudget, bc.batchInsns));
        bool stopForPrompt = !promptReached;

        auto stepRes = eng.advance(stepBudget, 0xFFFFFFFFFFFFFFFFull, batch, false, stopForPrompt);

        std::vector<uint8_t> cleanDelta;
        cleanDelta.reserve(stepRes.uartTx.size());
        for (uint8_t b : stepRes.uartTx) {
            if (b != 0u) {
                cleanDelta.push_back(b);
                fullUartLog.push_back(static_cast<char>(b));
                ++uartBytesTotal;
            }
        }
        if (!cleanDelta.empty()) {
            if (uartOut.is_open()) {
                uartOut.write(reinterpret_cast<const char*>(cleanDelta.data()), static_cast<std::streamsize>(cleanDelta.size()));
                uartOut.flush();
            }
            fwrite(cleanDelta.data(), 1, cleanDelta.size(), stdout);
            fflush(stdout);
        }

        double wallNowMs = baseWallMs +
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tRunStart).count();

        // Prompt reached -> verify CP #5 (instructions + cycles + SHA-256) & save durable checkpoint
        if (!promptReached && stepRes.promptReached) {
            promptReached = true;
            promptTimingValid = true;
            promptInsn = eng.hState.total_instructions;
            promptCycles = eng.hState.total_cycles;
            resetToPromptMs = wallNowMs;
            promptGpuMs = eng.timing.gpuKernelExecMs;
            nextCmdCharInsn = promptInsn + 250000ull;

            std::string pSha = eng.computeStateSha256();
            bool matchPrompt = (promptInsn == CANONICAL_BOOT_CHECKPOINTS[4].instructions &&
                                promptCycles == CANONICAL_BOOT_CHECKPOINTS[4].cycles &&
                                pSha == CANONICAL_BOOT_CHECKPOINTS[4].full_state_sha256);
            if (bc.verifyCheckpoints && !matchPrompt) ++failures;
            checkpoints.push_back({ 5u, "prompt", promptInsn, promptCycles, resetToPromptMs, promptGpuMs,
                                    pSha, CANONICAL_BOOT_CHECKPOINTS[4].full_state_sha256, matchPrompt });
            emitTrace("shell", "prompt", cleanDelta, wallNowMs / 1000.0, pSha, true, promptInsn,
                      "First busybox shell prompt reached on CUDA A0 particle RV32");
            persistDurableCheckpoint(pSha, wallNowMs);
            fprintf(stderr, "\n[PROMPT REACHED] insns=%llu cycles=%llu resetToPrompt=%.2fs gpu=%.2fs sha=%s (%s)\n",
                    (unsigned long long)promptInsn, (unsigned long long)promptCycles,
                    resetToPromptMs / 1000.0, promptGpuMs / 1000.0,
                    pSha.c_str(), matchPrompt ? "MATCH CP#5" : "DIFF");
            if (nextCanonIdx == 4) ++nextCanonIdx;
            if (bc.stopAtPrompt) break;
            continue;
        }

        bool savedThisStep = false;
        // Canonical checkpoints #1..#4, #6, #7
        if (bc.verifyCheckpoints && nextCanonIdx < 7 &&
            eng.hState.total_instructions == CANONICAL_BOOT_CHECKPOINTS[nextCanonIdx].instructions) {
            const auto& spec = CANONICAL_BOOT_CHECKPOINTS[nextCanonIdx];
            bool shouldRecord = (bc.profile == "reference") || (spec.index <= 4u);
            if (shouldRecord && spec.index != 5u) {
                std::string cpSha = eng.computeStateSha256();
                bool ok = (cpSha == spec.full_state_sha256 && eng.hState.total_cycles == spec.cycles);
                if (!ok) ++failures;
                checkpoints.push_back({ spec.index, spec.event, eng.hState.total_instructions,
                                        eng.hState.total_cycles, wallNowMs, eng.timing.gpuKernelExecMs,
                                        cpSha, spec.full_state_sha256, ok });
                emitTrace(promptReached ? "shell" : "booting", spec.event, cleanDelta, wallNowMs / 1000.0,
                          cpSha, promptReached, promptInsn, ok ? "Canonical checkpoint matched" : "Checkpoint mismatch");
                persistDurableCheckpoint(cpSha, wallNowMs);
                savedThisStep = true;
                fprintf(stderr, "\n[CHECKPOINT #%u] insns=%llu cycles=%llu wall=%.2fs gpu=%.2fs sha=%s (%s)\n",
                        spec.index, (unsigned long long)eng.hState.total_instructions,
                        (unsigned long long)eng.hState.total_cycles,
                        wallNowMs / 1000.0, eng.timing.gpuKernelExecMs / 1000.0,
                        cpSha.c_str(), ok ? "MATCH" : "MISMATCH");
            }
            ++nextCanonIdx;
        } else if (!cleanDelta.empty()) {
            emitTrace(promptReached ? "shell" : "booting", "delta", cleanDelta, wallNowMs / 1000.0,
                      "", promptReached, promptInsn, "");
        }

        if (bc.saveCheckpoints && eng.hState.total_instructions >= nextPeriodicCkpt) {
            if (!savedThisStep) {
                std::string pSha = eng.computeStateSha256();
                persistDurableCheckpoint(pSha, wallNowMs);
            }
            while (nextPeriodicCkpt <= eng.hState.total_instructions) {
                nextPeriodicCkpt += bc.checkpointInterval;
            }
        }

        if (stepRes.statusCode != RV32_STATUS_OK && stepRes.statusCode != RV32_STATUS_PROMPT_REACHED) {
            fprintf(stderr, "\n[HALT] GPU statusCode=%u faultAddr=0x%08x at insn=%llu\n",
                    stepRes.statusCode, eng.hState.fault_addr, (unsigned long long)eng.hState.total_instructions);
            ++failures;
            break;
        }
    }

    double totalBootRunMs = baseWallMs +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tRunStart).count();
    std::string finalSha = eng.computeStateSha256();
    R05TranscriptCheck r05Check = verifyR05PostPromptTranscript(fullUartLog);

    if (bc.profile == "r05" && promptReached && !r05Check.allPassed) {
        ++failures;
    }

    const bool hasClickToPrompt = (promptReached && promptTimingValid && !isResume);
    double clickToPromptMs = hasClickToPrompt
        ? (eng.timing.fetchMs + eng.timing.compileMs + eng.timing.allocateMs + eng.timing.loadMs + resetToPromptMs)
        : 0.0;
    double clickToPrefixMs = prefixTimingValid
        ? (eng.timing.fetchMs + eng.timing.compileMs + eng.timing.allocateMs + eng.timing.loadMs + resetToPrefixMs)
        : 0.0;

    std::ostringstream rec;
    rec << std::fixed << std::setprecision(6);
    rec << "{\n"
        << "  \"schema\": \"aquarius.r05-cold-boot-receipt.v1\",\n"
        << "  \"node\": \"R05\",\n"
        << "  \"timestamp\": \"" << isoTimestampNow() << "\",\n"
        << "  \"profile\": \"" << jsonEscape(bc.profile) << "\",\n"
        << "  \"coldBootDefault\": true,\n"
        << "  \"executionOrigin\": \"" << (isResume ? "checkpoint-resume" : "cold-reset") << "\",\n"
        << "  \"resumedFromCheckpoint\": " << (isResume ? "true" : "false") << ",\n"
        << "  \"resumeCheckpointPath\": " << (isResume ? ("\"" + jsonEscape(bc.resumePath) + "\"") : "null") << ",\n"
        << "  \"checkpointDir\": " << ((bc.saveCheckpoints && !ckptDir.empty()) ? ("\"" + jsonEscape(ckptDir) + "\"") : "null") << ",\n"
        << "  \"savedCheckpoints\": " << savedCkptCount << ",\n"
        << "  \"backend\": \"cuda\",\n"
        << "  \"scheduleMode\": \"" << scheduleModeName(eng.schedule) << "\",\n"
        << "  \"barriersPerCycle\": " << scheduleBarriersPerCycle(eng.schedule) << ",\n"
        << "  \"gpuDevice\": \"" << jsonEscape(eng.devProp.name) << "\",\n"
        << "  \"cudaComputeCapability\": \"" << eng.devProp.major << "." << eng.devProp.minor << "\",\n"
        << "  \"codecFamily\": \"" << (bc.codec == CudaRv32Engine::CodecFamily::PassH ? "pass_h" : "pass_d") << "\",\n"
        << "  \"actualMode\": \"coordinate\",\n"
        << "  \"bufferOwnership\": \"cuda-gpu-private\",\n"
        << "  \"blockSize\": " << (eng.schedule == ScheduleMode::A0Vec ? 64u : eng.blockSize) << ",\n"
        << "  \"assets\": {\n"
        << "    \"imageBytes\": " << image.size() << ",\n"
        << "    \"imageSha256\": \"" << imgSha << "\",\n"
        << "    \"imageSha256Match\": " << (imageHashOk ? "true" : "false") << ",\n"
        << "    \"dtbBytes\": " << dtb.size() << ",\n"
        << "    \"dtbSha256\": \"" << dtbSha << "\",\n"
        << "    \"dtbSha256Match\": " << (dtbHashOk ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"timings\": {\n"
        << "    \"fetchMs\": " << eng.timing.fetchMs << ",\n"
        << "    \"compileMs\": " << eng.timing.compileMs << ",\n"
        << "    \"allocateMs\": " << eng.timing.allocateMs << ",\n"
        << "    \"loadMs\": " << eng.timing.loadMs << ",\n"
        << "    \"resetMs\": " << eng.timing.resetMs << ",\n"
        << "    \"resetToPrefixMs\": " << jsonNullableDouble(prefixTimingValid, resetToPrefixMs) << ",\n"
        << "    \"clickToPrefixMs\": " << jsonNullableDouble(prefixTimingValid, clickToPrefixMs) << ",\n"
        << "    \"resetToPromptMs\": " << jsonNullableDouble(promptReached && promptTimingValid, resetToPromptMs) << ",\n"
        << "    \"promptGpuMs\": " << jsonNullableDouble(promptReached && promptTimingValid, promptGpuMs) << ",\n"
        << "    \"clickToPromptMs\": " << jsonNullableDouble(hasClickToPrompt, clickToPromptMs) << ",\n"
        << "    \"totalRunWallMs\": " << totalBootRunMs << ",\n"
        << "    \"totalGpuKernelMs\": " << eng.timing.gpuKernelExecMs << ",\n"
        << "    \"totalHostOrchestrationMs\": " << eng.timing.hostOrchestrationMs << ",\n"
        << "    \"kernelLaunches\": " << eng.timing.kernelLaunches << "\n"
        << "  },\n"
        << "  \"prompt\": {\n"
        << "    \"reached\": " << (promptReached ? "true" : "false") << ",\n"
        << "    \"instructions\": " << promptInsn << ",\n"
        << "    \"cycles\": " << promptCycles << ",\n"
        << "    \"afterPromptCommand\": \"" << jsonEscape(cmd) << "\",\n"
        << "    \"r05CommandsVerified\": " << (r05Check.allPassed ? "true" : "false") << ",\n"
        << "    \"r05Checks\": {"
        << "\"pwd\":" << (r05Check.hasPwd ? "true" : "false")
        << ",\"uname\":" << (r05Check.hasUname ? "true" : "false")
        << ",\"meminfo\":" << (r05Check.hasMeminfo ? "true" : "false")
        << ",\"free\":" << (r05Check.hasFree ? "true" : "false")
        << ",\"fileRw\":" << (r05Check.hasFileRw ? "true" : "false")
        << ",\"calc\":" << (r05Check.hasCalc ? "true" : "false")
        << "}\n"
        << "  },\n"
        << "  \"guestMeminfo\": {\n"
        << "    \"parsed\": " << (r05Check.meminfo.found ? "true" : "false") << ",\n"
        << "    \"memTotalKb\": " << r05Check.meminfo.totalKb << ",\n"
        << "    \"memFreeKb\": " << r05Check.meminfo.freeKb << ",\n"
        << "    \"memAvailableKb\": " << r05Check.meminfo.availableKb << "\n"
        << "  },\n"
        << "  \"checkpoints\": [\n";
    for (size_t i = 0; i < checkpoints.size(); ++i) {
        const auto& c = checkpoints[i];
        rec << "    {\"index\":" << c.index << ",\"event\":\"" << c.event
            << "\",\"instructions\":" << c.instructions << ",\"cycles\":" << c.cycles
            << ",\"wallMs\":" << c.wallMs << ",\"gpuMs\":" << c.gpuMs
            << ",\"observedSha256\":\"" << c.observedSha256
            << "\",\"expectedSha256\":\"" << c.expectedSha256
            << "\",\"matched\":" << (c.matched ? "true" : "false") << "}"
            << (i + 1 < checkpoints.size() ? "," : "") << "\n";
    }
    rec << "  ],\n"
        << "  \"finalStateSha256\": \"" << finalSha << "\",\n"
        << "  \"uartBytesTotal\": " << uartBytesTotal << ",\n"
        << "  \"observation\": " << eng.buildObservationJson() << ",\n"
        << "  \"failures\": " << failures << ",\n"
        << "  \"allPassed\": " << (failures == 0 ? "true" : "false") << "\n"
        << "}\n";

    std::string receiptStr = rec.str();
    if (!bc.outDir.empty()) {
        if (!atomicWriteFile(bc.outDir + "/cold-boot.json", receiptStr.data(), receiptStr.size())) {
            fprintf(stderr, "ERROR: Failed to atomically write %s/cold-boot.json\n", bc.outDir.c_str());
            ++failures;
        }
    }
    emitTrace(promptReached ? "shell" : "complete", "complete", {}, totalBootRunMs / 1000.0,
              finalSha, promptReached, promptInsn,
              (failures == 0) ? "R05 cold boot complete (0 failures)" : "R05 cold boot finished with failures");

    fprintf(stderr, "\n[R05 BOOT COMPLETE] profile=%s schedule=%s origin=%s insns=%llu cycles=%llu wall=%.2fs gpu=%.2fs prompt=%d failures=%d\n",
            bc.profile.c_str(), scheduleModeName(eng.schedule), (isResume ? "resume" : "cold"),
            (unsigned long long)eng.hState.total_instructions,
            (unsigned long long)eng.hState.total_cycles, totalBootRunMs / 1000.0,
            eng.timing.gpuKernelExecMs / 1000.0, promptReached ? 1 : 0, failures);
    if (bc.outDir.empty()) {
        printf("%s", receiptStr.c_str());
    }
    return (failures == 0) ? 0 : 1;
}

// ============================================================================
// Mode 3: Persistent NDJSON Daemon (`--serve`) for TypeScript Adapter
// ============================================================================
static int runServeMode(const std::string& runtimeDir, const std::string& a0ArtifactsDir,
                        CudaRv32Engine::CodecFamily fam, ScheduleMode schedMode,
                        uint32_t blkSize, uint32_t poolPages, int deviceId) {
    CudaRv32Engine eng;
    eng.init(runtimeDir, fam, blkSize, poolPages, deviceId, schedMode, a0ArtifactsDir);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        try {
            JsonVal req = parseJsonString(line);
            const std::string& op = req.at("op").s();
            if (op == "loadKernel") {
                auto tF0 = std::chrono::steady_clock::now();
                std::vector<uint8_t> img = req.has("imagePath")
                    ? readBinFile(req.at("imagePath").s())
                    : base64Decode(req.at("imageBase64").s());
                std::vector<uint8_t> dtb = req.has("dtbPath")
                    ? readBinFile(req.at("dtbPath").s())
                    : base64Decode(req.at("dtbBase64").s());
                auto tF1 = std::chrono::steady_clock::now();
                double fMs = std::chrono::duration<double, std::milli>(tF1 - tF0).count();
                eng.loadKernel(img, dtb, fMs);
                printf("{\"ok\":true,\"entryPc\":%u,\"dtbPa\":%u,\"fetchMs\":%.6f,\"loadMs\":%.6f}\n",
                       eng.entryPc, eng.dtbPa, eng.timing.fetchMs, eng.timing.loadMs);
            } else if (op == "writeMemory") {
                uint32_t addr = req.at("physAddr").u32();
                auto bytes = base64Decode(req.at("dataBase64").s());
                eng.writeMemoryBytes(addr, bytes.data(), bytes.size());
                printf("{\"ok\":true}\n");
            } else if (op == "readMemory") {
                uint32_t addr = req.at("physAddr").u32();
                uint32_t len  = req.at("length").u32();
                auto bytes = eng.readMemoryBytes(addr, len);
                printf("{\"ok\":true,\"dataBase64\":\"%s\"}\n", base64Encode(bytes.data(), bytes.size()).c_str());
            } else if (op == "growMemory") {
                uint32_t target = req.at("newGuestBytes").u32();
                uint32_t oldB = 0, newB = 0, bits = 0;
                eng.growMemory(target, oldB, newB, bits);
                printf("{\"ok\":true,\"oldBytes\":%u,\"newBytes\":%u,\"addrBits\":%u}\n", oldB, newB, bits);
            } else if (op == "resetCold") {
                uint32_t epc = req.has("entryPc") ? req.at("entryPc").u32() : 0u;
                eng.resetCold(epc);
                printf("{\"ok\":true,\"resetMs\":%.6f}\n", eng.timing.resetMs);
            } else if (op == "advance") {
                uint64_t maxI = req.has("maxInstructions") ? req.at("maxInstructions").u64() : 1ull;
                uint64_t maxC = req.has("maxCycles") ? req.at("maxCycles").u64() : 0xFFFFFFFFull;
                uint32_t batch = req.has("batchSize") ? req.at("batchSize").u32() : 0u;
                bool stopSys = req.has("stopOnSyscon") ? req.at("stopOnSyscon").boolean() : false;
                bool stopPrm = req.has("stopOnPrompt") ? req.at("stopOnPrompt").boolean() : false;
                auto r = eng.advance(maxI, maxC, batch, stopSys, stopPrm);
                printf("{\"ok\":true,\"instructions\":%llu,\"cycles\":%llu,\"elapsedMs\":%.6f,"
                       "\"gpuKernelMs\":%.6f,\"hostOrchestrationMs\":%.6f,\"dispatches\":%u,"
                       "\"statusCode\":%u,\"sysconWritten\":%s,\"sysconVal\":%u,\"promptReached\":%s,"
                       "\"uartTxBase64\":\"%s\"}\n",
                       (unsigned long long)r.instructions, (unsigned long long)r.cycles,
                       r.wallMs, r.gpuMs, r.hostOrchMs, r.dispatches, r.statusCode,
                       r.sysconWritten ? "true" : "false", r.sysconVal,
                       r.promptReached ? "true" : "false",
                       base64Encode(r.uartTx.data(), r.uartTx.size()).c_str());
            } else if (op == "readUart") {
                std::string b64 = base64Encode(eng.hostUartTxAccum.data(), eng.hostUartTxAccum.size());
                eng.hostUartTxAccum.clear();
                printf("{\"ok\":true,\"dataBase64\":\"%s\"}\n", b64.c_str());
            } else if (op == "writeUart") {
                auto bytes = base64Decode(req.at("dataBase64").s());
                eng.writeUart(bytes.data(), bytes.size());
                printf("{\"ok\":true}\n");
            } else if (op == "snapshot") {
                auto s = eng.snapshot();
                std::ostringstream os;
                os << "{\"ok\":true,\"snapshot\":{\"x\":[";
                for (int i = 0; i < 32; ++i) {
                    if (i > 0) os << ",";
                    os << s.x[i];
                }
                os << "],\"pc\":" << s.pc << ",\"priv\":" << s.priv << ",\"wfi\":" << s.wfi
                   << ",\"mstatus\":" << s.mstatus << ",\"mie\":" << s.mie << ",\"mtvec\":" << s.mtvec
                   << ",\"mcounteren\":" << s.mcounteren << ",\"mcountinhibit\":" << s.mcountinhibit
                   << ",\"mscratch\":" << s.mscratch << ",\"mepc\":" << s.mepc
                   << ",\"mcause\":" << s.mcause << ",\"mtval\":" << s.mtval
                   << ",\"mcycle\":\"" << s.mcycle << "\",\"minstret\":\"" << s.minstret
                   << "\",\"mtime\":\"" << s.mtime << "\",\"mtimecmp\":\"" << s.mtimecmp
                   << "\",\"msip\":" << s.msip << ",\"lr_valid\":" << s.lr_valid
                   << ",\"lr_addr\":" << s.lr_addr << ",\"ext_meip\":" << s.ext_meip
                   << ",\"uart_rx_valid\":" << s.uart_rx_valid << ",\"uart_rx_byte\":" << s.uart_rx_byte
                   << ",\"uart_tx_valid\":" << s.uart_tx_valid << ",\"uart_tx_byte\":" << s.uart_tx_byte
                   << ",\"syscon_val\":" << s.syscon_val << ",\"syscon_written\":" << s.syscon_written
                   << "}}\n";
                printf("%s", os.str().c_str());
            } else if (op == "computeStateSha256") {
                std::string sha = eng.computeStateSha256();
                printf("{\"ok\":true,\"sha256\":\"%s\"}\n", sha.c_str());
            } else if (op == "observe") {
                printf("{\"ok\":true,\"observation\":%s}\n", eng.buildObservationJson().c_str());
            } else if (op == "dispose") {
                printf("{\"ok\":true}\n");
                fflush(stdout);
                break;
            } else {
                printf("{\"ok\":false,\"error\":\"unknown_op\"}\n");
            }
        } catch (const std::exception& ex) {
            printf("{\"ok\":false,\"error\":\"%s\"}\n", jsonEscape(ex.what()).c_str());
        }
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "verify";
    BootConfig bc;
    std::string codecStr = "pass_h";
    std::string schedStr = "a0-lut5";
    uint32_t extendedInsns = 2000u;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verify") mode = "verify";
        else if (arg == "--boot-linux") mode = "boot-linux";
        else if (arg == "--serve") mode = "serve";
        else if (arg == "--runtime-dir" && i + 1 < argc) bc.runtimeDir = argv[++i];
        else if (arg == "--a0-artifacts-dir" && i + 1 < argc) bc.a0ArtifactsDir = argv[++i];
        else if (arg == "--schedule" && i + 1 < argc) schedStr = argv[++i];
        else if (arg == "--image" && i + 1 < argc) bc.imagePath = argv[++i];
        else if (arg == "--dtb" && i + 1 < argc) bc.dtbPath = argv[++i];
        else if (arg == "--out-dir" && i + 1 < argc) bc.outDir = argv[++i];
        else if (arg == "--checkpoint-dir" && i + 1 < argc) bc.checkpointDir = argv[++i];
        else if (arg == "--checkpoint-interval" && i + 1 < argc) bc.checkpointInterval = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--resume" && i + 1 < argc) bc.resumePath = argv[++i];
        else if (arg == "--profile" && i + 1 < argc) bc.profile = argv[++i];
        else if (arg == "--after-prompt-cmd" && i + 1 < argc) bc.afterPromptCmd = argv[++i];
        else if (arg == "--codec" && i + 1 < argc) codecStr = argv[++i];
        else if ((arg == "--block-size" || arg == "--tg-size") && i + 1 < argc) bc.blockSize = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--pool-pages" && i + 1 < argc) bc.poolPages = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--batch-insns" && i + 1 < argc) bc.batchInsns = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--max-insns" && i + 1 < argc) bc.maxInsns = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--post-prompt-insns" && i + 1 < argc) bc.postPromptInsns = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--extended-insns" && i + 1 < argc) extendedInsns = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--device" && i + 1 < argc) bc.deviceId = std::atoi(argv[++i]);
        else if (arg == "--stop-at-prompt") bc.stopAtPrompt = true;
        else if (arg == "--no-prefix-200") bc.verifyPrefix200 = false;
        else if (arg == "--no-checkpoints") bc.verifyCheckpoints = false;
        else if (arg == "--no-save-checkpoints") bc.saveCheckpoints = false;
    }

    if (bc.runtimeDir.empty()) {
        fprintf(stderr,
            "Usage: %s [--verify|--boot-linux|--serve] --runtime-dir <dir>\n"
            "  [--schedule a0-lut5|a0-lut3|a0-vec|baseline] [--a0-artifacts-dir <dir>]\n"
            "  [--codec pass_h|pass_d] [--block-size 256] [--pool-pages 4096] [--device 0]\n"
            "  [--extended-insns 2000] [--image Image] [--dtb aquarius_16mb.dtb]\n"
            "  [--out-dir <s3-out-dir>] [--checkpoint-dir <s3-ckpt-dir>] [--checkpoint-interval 10000000]\n"
            "  [--resume <ckpt.aqcp>] [--profile reference|r05|custom] [--after-prompt-cmd \"...\"]\n"
            "  [--max-insns 60000000] [--post-prompt-insns 9000000] [--batch-insns 100000] [--stop-at-prompt]\n",
            argv[0]);
        return 2;
    }

    try {
        bc.codec = (codecStr == "pass_d") ? CudaRv32Engine::CodecFamily::PassD : CudaRv32Engine::CodecFamily::PassH;
        bc.schedule = parseScheduleMode(schedStr);
        if (mode == "serve") {
            return runServeMode(bc.runtimeDir, bc.a0ArtifactsDir, bc.codec, bc.schedule, bc.blockSize, bc.poolPages, bc.deviceId);
        }
        if (mode == "boot-linux") {
            return runColdBootHarness(bc);
        }
        return runVerificationSuite(bc.runtimeDir, bc.a0ArtifactsDir, extendedInsns, bc.blockSize, bc.deviceId);
    } catch (const std::exception& ex) {
        fprintf(stderr, "FATAL: %s\n", ex.what());
        return 2;
    }
}
