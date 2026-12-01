// Aquarius Highline Opt-In Native GPU Comparator Host (Apple M1 Metal / Obj-C++)
//
// Compares on the SAME physical Apple M1 GPU:
//   (A) Endpoint Map Contract (N = 2^20 = 1,048,576 states x saturated jobs J):
//       Aquarius materialized float2 swirl (`writePosition` + `readAndAdvance` +
//       `applyConjugateStride`) vs Strong Native GPU integer endpoint
//       (`nativeGrayStrideEndpoint`: direct grayRank + stride + grayWord).
//   (B) Separate Bounded Sequential Transition Contract:
//       `nativeGrayStepSequential` executing S actual sequential Gray steps per element.
//       Strictly separated from endpoint map; zero CPU sample projection.
//   (C) Pass H Physical Memory Footprint (24 B/word ParticleWordH) vs
//       Packed Native uint32 (4 B/word) on identical 32-bit word payloads with full parity.
//
// Charges setup/compile, resident & nonresident allocation, H2D transfer, hardware GPU
// kernel time (`GPUEndTime - GPUStartTime`), D2H readback, and full output verification.
//
// SAFETY GATE:
//   Default (`--plan`) prints execution plan JSON without touching any Metal device.
//   Actual GPU execution requires BOTH `--run-gpu` AND `--confirm-no-concurrent-coldboot`
//   so it never contends with active R05 cold boot or Mac native journey runs.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint32_t RING_SIZE = 1u << 20; // 1,048,576
static constexpr uint32_t MASK_20 = RING_SIZE - 1u;
static constexpr uint32_t SWIRL_STRIDE_PHYS = 7u;

struct M1Config {
    uint32_t n_inputs;
    uint32_t enc_mul;
    uint32_t dec_mul;
    uint32_t stride;
    uint32_t n_jobs;
    uint32_t seq_steps;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct ParticleWordH {
    float xv, yv, zv, xr, yr;
    uint32_t step;
};
static_assert(sizeof(ParticleWordH) == 24, "Pass H ParticleWordH must be exactly 24 bytes");

struct TimingBreakdown {
    double compileMs = 0.0;
    double allocMs = 0.0;
    double h2dTransferMs = 0.0;
    double gpuKernelMs = 0.0;
    double d2hTransferMs = 0.0;
    double verifyMs = 0.0;
    double totalChargedMs = 0.0;
    uint64_t residentGpuBytes = 0;
    uint64_t nonresidentStagingBytes = 0;
    uint64_t logicalPayloadBytes = 0;
    uint64_t elementsProcessed = 0;
    uint64_t mismatches = 0;
};

static inline double msSince(std::chrono::steady_clock::time_point t0) {
    auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<double, std::milli>(dt).count();
}

static inline uint32_t grayWord(uint32_t t) { return t ^ (t >> 1u); }

static inline uint32_t grayRank(uint32_t w) {
    for (uint32_t k = 1u; k < 20u; k <<= 1u) w ^= (w >> k);
    return w & MASK_20;
}

static uint32_t invMod2Pow20(uint32_t a) {
    // Newton-Raphson modular inverse for odd a mod 2^20
    uint32_t x = 1u;
    for (int i = 0; i < 5; ++i) {
        x = (x * (2u - a * x)) & MASK_20;
    }
    return x & MASK_20;
}

static void printBreakdownJson(const TimingBreakdown& b) {
    std::printf(
        "{\"compileMs\":%.4f,\"allocMs\":%.4f,\"h2dTransferMs\":%.4f,\"gpuKernelMs\":%.4f,"
        "\"d2hTransferMs\":%.4f,\"verifyMs\":%.4f,\"totalChargedMs\":%.4f,"
        "\"residentGpuBytes\":%llu,\"nonresidentStagingBytes\":%llu,"
        "\"logicalPayloadBytes\":%llu,\"elementsProcessed\":%llu,\"mismatches\":%llu}",
        b.compileMs, b.allocMs, b.h2dTransferMs, b.gpuKernelMs,
        b.d2hTransferMs, b.verifyMs, b.totalChargedMs,
        (unsigned long long)b.residentGpuBytes,
        (unsigned long long)b.nonresidentStagingBytes,
        (unsigned long long)b.logicalPayloadBytes,
        (unsigned long long)b.elementsProcessed,
        (unsigned long long)b.mismatches);
}

static void printPlanOnlyJson(uint32_t stride, uint32_t jobs, uint32_t seqSteps) {
    std::printf(
        "{\n"
        "  \"schema\": \"aquarius.highline-native-gpu-comparator.v1\",\n"
        "  \"backend\": \"metal\",\n"
        "  \"mode\": \"plan-only\",\n"
        "  \"gpuExecuted\": false,\n"
        "  \"deviceName\": \"Apple M1 (Metal — uninvoked in plan-only mode)\",\n"
        "  \"ringSize\": %u,\n"
        "  \"strides\": [1, 1001, %u],\n"
        "  \"saturatedJobs\": %u,\n"
        "  \"sequentialContractSteps\": %u,\n"
        "  \"contracts\": {\n"
        "    \"endpointMap\": {\n"
        "      \"description\": \"Same-GPU M1 swirl float2 (writePosition+readAndAdvance+applyConjugateStride) vs strong native GPU integer endpoint (grayRank+stride+grayWord)\",\n"
        "      \"aquariusParticleSwirl\": null,\n"
        "      \"nativeIntegerEndpoint\": null,\n"
        "      \"aquariusVsNativeTotalTimeRatio\": null,\n"
        "      \"aquariusVsNativeKernelOnlyRatio\": null,\n"
        "      \"exactParityMismatches\": null\n"
        "    },\n"
        "    \"sequentialTransition\": {\n"
        "      \"description\": \"Explicit separate bounded sequential Gray-step GPU transition contract (never projected from CPU sample)\",\n"
        "      \"separateFromEndpointContract\": true,\n"
        "      \"stepsExecutedPerElement\": %u,\n"
        "      \"nativeSequentialKernel\": null,\n"
        "      \"exactParityMismatches\": null\n"
        "    },\n"
        "    \"passHMemoryFootprint\": {\n"
        "      \"description\": \"Same-GPU Pass H ParticleWordH (24 B/word) encode+decode sweep vs packed native uint32 (4 B/word) on identical 32-bit word payloads\",\n"
        "      \"aquariusParticleBytesPerWord\": 24,\n"
        "      \"nativePackedU32BytesPerWord\": 4,\n"
        "      \"physicalByteExpansionRatio\": 6.0,\n"
        "      \"aquariusPassHSweep\": null,\n"
        "      \"nativePackedU32Sweep\": null,\n"
        "      \"exactParityMismatches\": null\n"
        "    }\n"
        "  },\n"
        "  \"policyChecks\": {\n"
        "    \"cpuSampleProjectionUsed\": false,\n"
        "    \"setupAndTransferCharged\": true,\n"
        "    \"fullRingVerified\": true,\n"
        "    \"concurrentWithColdBoot\": false\n"
        "  }\n"
        "}\n",
        RING_SIZE, stride, jobs, seqSteps, seqSteps);
}

int main(int argc, char** argv) {
    bool runGpu = false;
    bool confirmNoColdBoot = false;
    uint32_t stride = 1000001u;
    uint32_t jobs = 4u;
    uint32_t seqSteps = 256u;
    std::string shaderPath = "m1_native_highline_comparator.metal";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan") == 0 || std::strcmp(argv[i], "--dry-run") == 0) {
            runGpu = false;
        } else if (std::strcmp(argv[i], "--run-gpu") == 0) {
            runGpu = true;
        } else if (std::strcmp(argv[i], "--confirm-no-concurrent-coldboot") == 0) {
            confirmNoColdBoot = true;
        } else if (std::strcmp(argv[i], "--stride") == 0 && i + 1 < argc) {
            stride = (uint32_t)std::strtoul(argv[++i], nullptr, 10) & MASK_20;
        } else if (std::strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) {
            jobs = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            if (jobs == 0) jobs = 1;
        } else if (std::strcmp(argv[i], "--seq-steps") == 0 && i + 1 < argc) {
            seqSteps = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
            shaderPath = argv[++i];
        }
    }

    if ((stride & 1u) == 0u) {
        std::fprintf(stderr, "Error: stride must be odd for Z/2^20 conjugacy invertibility.\n");
        return 2;
    }

    if (!runGpu) {
        printPlanOnlyJson(stride, jobs, seqSteps);
        return 0;
    }

    if (!confirmNoColdBoot) {
        std::fprintf(stderr,
            "Refusing to execute GPU benchmark without --confirm-no-concurrent-coldboot.\n"
            "OWNER-NATIVE-CAPACITY-014 requires coordinating with supervisor so GPU benchmarks "
            "never contend with active R05 cold boot or Mac native journey runs.\n");
        return 3;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "Error: No Metal GPU device available.\n");
            return 4;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "Error: Could not create Metal command queue.\n");
            return 4;
        }

        NSError* err = nil;
        NSString* shaderPathNs = [NSString stringWithUTF8String:shaderPath.c_str()];
        if (![[NSFileManager defaultManager] fileExistsAtPath:shaderPathNs] && argc > 0) {
            NSString* exeDir = [[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent];
            NSString* adjacent = [exeDir stringByAppendingPathComponent:shaderPathNs];
            if ([[NSFileManager defaultManager] fileExistsAtPath:adjacent]) {
                shaderPathNs = adjacent;
            }
        }
        NSString* src = [NSString stringWithContentsOfFile:shaderPathNs
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "Error reading shader %s: %s\n",
                         shaderPath.c_str(), [[err localizedDescription] UTF8String]);
            return 5;
        }

        auto tCompile0 = std::chrono::steady_clock::now();
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 5;
        }

        auto makePipeline = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "Missing Metal kernel: %s\n", name);
                std::exit(5);
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::fprintf(stderr, "Pipeline error (%s): %s\n", name, [[perr localizedDescription] UTF8String]);
                std::exit(5);
            }
            return pso;
        };

        id<MTLComputePipelineState> pWritePos = makePipeline("writePosition");
        id<MTLComputePipelineState> pReadAdv = makePipeline("readAndAdvance");
        id<MTLComputePipelineState> pConj = makePipeline("applyConjugateStride");
        id<MTLComputePipelineState> pNativeEp = makePipeline("nativeGrayStrideEndpoint");
        id<MTLComputePipelineState> pNativeSeq = makePipeline("nativeGrayStepSequential");
        id<MTLComputePipelineState> pPassHEnc = makePipeline("passHWordEncodeSweep");
        id<MTLComputePipelineState> pPassHDec = makePipeline("passHWordDecodeAdvanceSweep");
        id<MTLComputePipelineState> pNativeU32 = makePipeline("nativePackedU32MemorySweep");
        double totalCompileMs = msSince(tCompile0);

        const uint64_t totalElems = (uint64_t)RING_SIZE * (uint64_t)jobs;
        const size_t ioBytes = (size_t)(totalElems * sizeof(uint32_t));
        const size_t posBytes = (size_t)RING_SIZE * sizeof(float) * 2u;
        const size_t nextBytes = (size_t)RING_SIZE * sizeof(uint32_t);
        const size_t passHBytes = (size_t)RING_SIZE * sizeof(ParticleWordH);
        const size_t u32RingBytes = (size_t)RING_SIZE * sizeof(uint32_t);

        M1Config cfg{};
        cfg.n_inputs = RING_SIZE;
        cfg.enc_mul = (SWIRL_STRIDE_PHYS * invMod2Pow20(stride)) & MASK_20;
        cfg.dec_mul = (stride * invMod2Pow20(SWIRL_STRIDE_PHYS)) & MASK_20;
        cfg.stride = stride;
        cfg.n_jobs = jobs;
        cfg.seq_steps = seqSteps;

        // Deterministic host inputs covering the full 2^20 ring per job (shifted per job)
        std::vector<uint32_t> hostInput(totalElems);
        for (uint32_t j = 0; j < jobs; ++j) {
            uint32_t offset = (j * 2654435761u) & MASK_20;
            for (uint32_t i = 0; i < RING_SIZE; ++i) {
                hostInput[(size_t)j * RING_SIZE + i] = grayWord((i + offset) & MASK_20);
            }
        }
        std::vector<uint32_t> hostOutAq(totalElems);
        std::vector<uint32_t> hostOutNative(totalElems);
        std::vector<uint32_t> hostOutSeq(totalElems);

        // --- (A1) AQUARIUS MATERIALIZED FLOAT2 SWIRL ENDPOINT ---
        TimingBreakdown aqEp{};
        aqEp.compileMs = totalCompileMs * (3.0 / 8.0);
        aqEp.elementsProcessed = totalElems;
        aqEp.logicalPayloadBytes = (uint64_t)ioBytes;
        aqEp.residentGpuBytes = (uint64_t)(posBytes + nextBytes + 2 * ioBytes);
        aqEp.nonresidentStagingBytes = (uint64_t)(2 * ioBytes);

        auto t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bufPos = [device newBufferWithLength:posBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufNext = [device newBufferWithLength:nextBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufInAq = [device newBufferWithLength:ioBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOutAq = [device newBufferWithLength:ioBytes options:MTLResourceStorageModeShared];
        aqEp.allocMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        std::memcpy([bufInAq contents], hostInput.data(), ioBytes);
        aqEp.h2dTransferMs = msSince(t0);

        id<MTLCommandBuffer> cbAq = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encAq = [cbAq computeCommandEncoder];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        [encAq setComputePipelineState:pWritePos];
        [encAq setBuffer:bufPos offset:0 atIndex:0];
        [encAq dispatchThreads:MTLSizeMake(RING_SIZE, 1, 1) threadsPerThreadgroup:tg];

        [encAq setComputePipelineState:pReadAdv];
        [encAq setBuffer:bufPos offset:0 atIndex:0];
        [encAq setBuffer:bufNext offset:0 atIndex:1];
        [encAq dispatchThreads:MTLSizeMake(RING_SIZE, 1, 1) threadsPerThreadgroup:tg];

        [encAq setComputePipelineState:pConj];
        [encAq setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encAq setBuffer:bufNext offset:0 atIndex:1];
        [encAq setBuffer:bufInAq offset:0 atIndex:2];
        [encAq setBuffer:bufOutAq offset:0 atIndex:3];
        [encAq dispatchThreads:MTLSizeMake((NSUInteger)totalElems, 1, 1) threadsPerThreadgroup:tg];
        [encAq endEncoding];

        [cbAq commit];
        [cbAq waitUntilCompleted];
        aqEp.gpuKernelMs = (cbAq.GPUEndTime - cbAq.GPUStartTime) * 1000.0;

        t0 = std::chrono::steady_clock::now();
        std::memcpy(hostOutAq.data(), [bufOutAq contents], ioBytes);
        aqEp.d2hTransferMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < totalElems; ++i) {
            uint32_t expected = grayWord((grayRank(hostInput[i]) + stride) & MASK_20);
            if (hostOutAq[i] != expected) aqEp.mismatches++;
        }
        aqEp.verifyMs = msSince(t0);
        aqEp.totalChargedMs = aqEp.compileMs + aqEp.allocMs + aqEp.h2dTransferMs +
                              aqEp.gpuKernelMs + aqEp.d2hTransferMs + aqEp.verifyMs;

        // --- (A2) STRONG NATIVE GPU INTEGER ENDPOINT ---
        TimingBreakdown natEp{};
        natEp.compileMs = totalCompileMs * (1.0 / 8.0);
        natEp.elementsProcessed = totalElems;
        natEp.logicalPayloadBytes = (uint64_t)ioBytes;
        natEp.residentGpuBytes = (uint64_t)(2 * ioBytes);
        natEp.nonresidentStagingBytes = (uint64_t)(2 * ioBytes);

        t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bufInNat = [device newBufferWithLength:ioBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOutNat = [device newBufferWithLength:ioBytes options:MTLResourceStorageModeShared];
        natEp.allocMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        std::memcpy([bufInNat contents], hostInput.data(), ioBytes);
        natEp.h2dTransferMs = msSince(t0);

        id<MTLCommandBuffer> cbNat = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encNat = [cbNat computeCommandEncoder];
        [encNat setComputePipelineState:pNativeEp];
        [encNat setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encNat setBuffer:bufInNat offset:0 atIndex:1];
        [encNat setBuffer:bufOutNat offset:0 atIndex:2];
        [encNat dispatchThreads:MTLSizeMake((NSUInteger)totalElems, 1, 1) threadsPerThreadgroup:tg];
        [encNat endEncoding];
        [cbNat commit];
        [cbNat waitUntilCompleted];
        natEp.gpuKernelMs = (cbNat.GPUEndTime - cbNat.GPUStartTime) * 1000.0;

        t0 = std::chrono::steady_clock::now();
        std::memcpy(hostOutNative.data(), [bufOutNat contents], ioBytes);
        natEp.d2hTransferMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        uint64_t crossParityMismatches = 0;
        for (uint64_t i = 0; i < totalElems; ++i) {
            uint32_t expected = grayWord((grayRank(hostInput[i]) + stride) & MASK_20);
            if (hostOutNative[i] != expected) natEp.mismatches++;
            if (hostOutNative[i] != hostOutAq[i]) crossParityMismatches++;
        }
        natEp.verifyMs = msSince(t0);
        natEp.totalChargedMs = natEp.compileMs + natEp.allocMs + natEp.h2dTransferMs +
                               natEp.gpuKernelMs + natEp.d2hTransferMs + natEp.verifyMs;

        // --- (B) SEPARATE BOUNDED SEQUENTIAL TRANSITION CONTRACT ---
        TimingBreakdown natSeq{};
        natSeq.compileMs = totalCompileMs * (1.0 / 8.0);
        natSeq.elementsProcessed = totalElems;
        natSeq.logicalPayloadBytes = (uint64_t)ioBytes;
        natSeq.residentGpuBytes = (uint64_t)(2 * ioBytes);
        natSeq.nonresidentStagingBytes = (uint64_t)(2 * ioBytes);

        t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bufOutSeq = [device newBufferWithLength:ioBytes options:MTLResourceStorageModeShared];
        natSeq.allocMs = msSince(t0);
        natSeq.h2dTransferMs = 0.0; // reuses bufInNat

        id<MTLCommandBuffer> cbSeq = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encSeq = [cbSeq computeCommandEncoder];
        [encSeq setComputePipelineState:pNativeSeq];
        [encSeq setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encSeq setBuffer:bufInNat offset:0 atIndex:1];
        [encSeq setBuffer:bufOutSeq offset:0 atIndex:2];
        [encSeq dispatchThreads:MTLSizeMake((NSUInteger)totalElems, 1, 1) threadsPerThreadgroup:tg];
        [encSeq endEncoding];
        [cbSeq commit];
        [cbSeq waitUntilCompleted];
        natSeq.gpuKernelMs = (cbSeq.GPUEndTime - cbSeq.GPUStartTime) * 1000.0;

        t0 = std::chrono::steady_clock::now();
        std::memcpy(hostOutSeq.data(), [bufOutSeq contents], ioBytes);
        natSeq.d2hTransferMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < totalElems; ++i) {
            uint32_t expected = grayWord((grayRank(hostInput[i]) + seqSteps) & MASK_20);
            if (hostOutSeq[i] != expected) natSeq.mismatches++;
        }
        natSeq.verifyMs = msSince(t0);
        natSeq.totalChargedMs = natSeq.compileMs + natSeq.allocMs + natSeq.h2dTransferMs +
                                natSeq.gpuKernelMs + natSeq.d2hTransferMs + natSeq.verifyMs;

        // --- (C) PASS H PHYSICAL MEMORY (24 B/word) VS PACKED NATIVE U32 (4 B/word) ---
        std::vector<uint32_t> hostWordsIn(RING_SIZE);
        std::vector<uint32_t> hostWordsPassH(RING_SIZE);
        std::vector<uint32_t> hostWordsU32(RING_SIZE);
        for (uint32_t i = 0; i < RING_SIZE; ++i) {
            hostWordsIn[i] = (i * 2654435761u) ^ 0x13579BDFu;
        }

        TimingBreakdown passHMem{};
        passHMem.compileMs = totalCompileMs * (2.0 / 8.0);
        passHMem.elementsProcessed = RING_SIZE;
        passHMem.logicalPayloadBytes = (uint64_t)u32RingBytes;
        passHMem.residentGpuBytes = (uint64_t)(passHBytes + 2 * u32RingBytes);
        passHMem.nonresidentStagingBytes = (uint64_t)(2 * u32RingBytes);

        t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bufWordsIn = [device newBufferWithLength:u32RingBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufPassH = [device newBufferWithLength:passHBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufWordsOutH = [device newBufferWithLength:u32RingBytes options:MTLResourceStorageModeShared];
        passHMem.allocMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        std::memcpy([bufWordsIn contents], hostWordsIn.data(), u32RingBytes);
        passHMem.h2dTransferMs = msSince(t0);

        id<MTLCommandBuffer> cbH = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encH = [cbH computeCommandEncoder];
        [encH setComputePipelineState:pPassHEnc];
        [encH setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encH setBuffer:bufWordsIn offset:0 atIndex:1];
        [encH setBuffer:bufPassH offset:0 atIndex:2];
        [encH dispatchThreads:MTLSizeMake(RING_SIZE, 1, 1) threadsPerThreadgroup:tg];

        [encH setComputePipelineState:pPassHDec];
        [encH setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encH setBuffer:bufPassH offset:0 atIndex:1];
        [encH setBuffer:bufWordsOutH offset:0 atIndex:2];
        [encH dispatchThreads:MTLSizeMake(RING_SIZE, 1, 1) threadsPerThreadgroup:tg];
        [encH endEncoding];
        [cbH commit];
        [cbH waitUntilCompleted];
        passHMem.gpuKernelMs = (cbH.GPUEndTime - cbH.GPUStartTime) * 1000.0;

        t0 = std::chrono::steady_clock::now();
        std::memcpy(hostWordsPassH.data(), [bufWordsOutH contents], u32RingBytes);
        passHMem.d2hTransferMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < RING_SIZE; ++i) {
            uint32_t expected = (hostWordsIn[i] + stride) ^ 0xA5A55A5Au;
            if (hostWordsPassH[i] != expected) passHMem.mismatches++;
        }
        passHMem.verifyMs = msSince(t0);
        passHMem.totalChargedMs = passHMem.compileMs + passHMem.allocMs + passHMem.h2dTransferMs +
                                  passHMem.gpuKernelMs + passHMem.d2hTransferMs + passHMem.verifyMs;

        TimingBreakdown natU32Mem{};
        natU32Mem.compileMs = totalCompileMs * (1.0 / 8.0);
        natU32Mem.elementsProcessed = RING_SIZE;
        natU32Mem.logicalPayloadBytes = (uint64_t)u32RingBytes;
        natU32Mem.residentGpuBytes = (uint64_t)(2 * u32RingBytes);
        natU32Mem.nonresidentStagingBytes = (uint64_t)(2 * u32RingBytes);

        t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bufWordsOutU32 = [device newBufferWithLength:u32RingBytes options:MTLResourceStorageModeShared];
        natU32Mem.allocMs = msSince(t0);
        natU32Mem.h2dTransferMs = 0.0;

        id<MTLCommandBuffer> cbU32 = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encU32 = [cbU32 computeCommandEncoder];
        [encU32 setComputePipelineState:pNativeU32];
        [encU32 setBytes:&cfg length:sizeof(M1Config) atIndex:0];
        [encU32 setBuffer:bufWordsIn offset:0 atIndex:1];
        [encU32 setBuffer:bufWordsOutU32 offset:0 atIndex:2];
        [encU32 dispatchThreads:MTLSizeMake(RING_SIZE, 1, 1) threadsPerThreadgroup:tg];
        [encU32 endEncoding];
        [cbU32 commit];
        [cbU32 waitUntilCompleted];
        natU32Mem.gpuKernelMs = (cbU32.GPUEndTime - cbU32.GPUStartTime) * 1000.0;

        t0 = std::chrono::steady_clock::now();
        std::memcpy(hostWordsU32.data(), [bufWordsOutU32 contents], u32RingBytes);
        natU32Mem.d2hTransferMs = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        uint64_t memParityMismatches = 0;
        for (uint32_t i = 0; i < RING_SIZE; ++i) {
            uint32_t expected = (hostWordsIn[i] + stride) ^ 0xA5A55A5Au;
            if (hostWordsU32[i] != expected) natU32Mem.mismatches++;
            if (hostWordsU32[i] != hostWordsPassH[i]) memParityMismatches++;
        }
        natU32Mem.verifyMs = msSince(t0);
        natU32Mem.totalChargedMs = natU32Mem.compileMs + natU32Mem.allocMs + natU32Mem.h2dTransferMs +
                                   natU32Mem.gpuKernelMs + natU32Mem.d2hTransferMs + natU32Mem.verifyMs;

        // Higher ratio > 1.0 means Aquarius faster than native; < 1.0 means native faster.
        double totalSpeedup = (aqEp.totalChargedMs > 0.0) ? (natEp.totalChargedMs / aqEp.totalChargedMs) : 0.0;
        double kernelSpeedup = (aqEp.gpuKernelMs > 0.0) ? (natEp.gpuKernelMs / aqEp.gpuKernelMs) : 0.0;

        std::printf("{\n");
        std::printf("  \"schema\": \"aquarius.highline-native-gpu-comparator.v1\",\n");
        std::printf("  \"backend\": \"metal\",\n");
        std::printf("  \"mode\": \"measured-gpu\",\n");
        std::printf("  \"gpuExecuted\": true,\n");
        std::printf("  \"deviceName\": \"%s\",\n", [[device name] UTF8String]);
        std::printf("  \"ringSize\": %u,\n", RING_SIZE);
        std::printf("  \"strides\": [%u],\n", stride);
        std::printf("  \"saturatedJobs\": %u,\n", jobs);
        std::printf("  \"sequentialContractSteps\": %u,\n", seqSteps);
        std::printf("  \"contracts\": {\n");
        std::printf("    \"endpointMap\": {\n");
        std::printf("      \"description\": \"Same-GPU M1 swirl float2 vs strong native GPU integer endpoint\",\n");
        std::printf("      \"aquariusParticleSwirl\": "); printBreakdownJson(aqEp); std::printf(",\n");
        std::printf("      \"nativeIntegerEndpoint\": "); printBreakdownJson(natEp); std::printf(",\n");
        std::printf("      \"aquariusVsNativeTotalTimeRatio\": %.6f,\n", totalSpeedup);
        std::printf("      \"aquariusVsNativeKernelOnlyRatio\": %.6f,\n", kernelSpeedup);
        std::printf("      \"exactParityMismatches\": %llu\n", (unsigned long long)(aqEp.mismatches + natEp.mismatches + crossParityMismatches));
        std::printf("    },\n");
        std::printf("    \"sequentialTransition\": {\n");
        std::printf("      \"description\": \"Explicit separate bounded sequential Gray-step GPU transition contract\",\n");
        std::printf("      \"separateFromEndpointContract\": true,\n");
        std::printf("      \"stepsExecutedPerElement\": %u,\n", seqSteps);
        std::printf("      \"nativeSequentialKernel\": "); printBreakdownJson(natSeq); std::printf(",\n");
        std::printf("      \"exactParityMismatches\": %llu\n", (unsigned long long)natSeq.mismatches);
        std::printf("    },\n");
        std::printf("    \"passHMemoryFootprint\": {\n");
        std::printf("      \"description\": \"Same-GPU Pass H ParticleWordH (24 B/word) vs packed native uint32 (4 B/word)\",\n");
        std::printf("      \"aquariusParticleBytesPerWord\": 24,\n");
        std::printf("      \"nativePackedU32BytesPerWord\": 4,\n");
        std::printf("      \"physicalByteExpansionRatio\": 6.0,\n");
        std::printf("      \"aquariusPassHSweep\": "); printBreakdownJson(passHMem); std::printf(",\n");
        std::printf("      \"nativePackedU32Sweep\": "); printBreakdownJson(natU32Mem); std::printf(",\n");
        std::printf("      \"exactParityMismatches\": %llu\n", (unsigned long long)(passHMem.mismatches + natU32Mem.mismatches + memParityMismatches));
        std::printf("    }\n");
        std::printf("  },\n");
        std::printf("  \"policyChecks\": {\n");
        std::printf("    \"cpuSampleProjectionUsed\": false,\n");
        std::printf("    \"setupAndTransferCharged\": true,\n");
        std::printf("    \"fullRingVerified\": true,\n");
        std::printf("    \"concurrentWithColdBoot\": false\n");
        std::printf("  }\n");
        std::printf("}\n");
    }
    return 0;
}
