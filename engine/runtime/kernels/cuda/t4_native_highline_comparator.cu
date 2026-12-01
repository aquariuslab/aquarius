// Aquarius Highline Opt-In Native GPU Comparator (NVIDIA CUDA / Tesla T4 Companion)
//
// Identical contract and JSON output schema (`aquarius.highline-native-gpu-comparator.v1`)
// to `m1_native_highline_comparator.mm` (Apple M1 Metal) and `webgpuHighlineComparator.ts`:
//   (A) Endpoint Map Contract (N = 2^20 = 1,048,576 states x saturated jobs J):
//       Aquarius materialized float2 swirl (`writePosition` + `readAndAdvance` +
//       `applyConjugateStride`) vs Strong Native GPU integer endpoint
//       (`nativeGrayStrideEndpoint`).
//   (B) Separate Bounded Sequential Transition Contract (`nativeGrayStepSequential`).
//   (C) Pass H Physical Memory (24 B/word ParticleWordH) vs Packed Native uint32 (4 B/word).
//
// Build on NVIDIA Tesla T4 (sm_75):
//   nvcc -O3 -arch=sm_75 -std=c++17 t4_native_highline_comparator.cu -o t4_native_highline_comparator
//
// SAFETY GATE:
//   Default (`--plan`) prints execution plan JSON with `gpuExecuted: false`.
//   Live GPU execution requires BOTH `--run-gpu` AND `--confirm-no-concurrent-coldboot`.

#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t RING_SIZE = 1u << 20;
static constexpr uint32_t MASK_20 = RING_SIZE - 1u;
static constexpr uint32_t SWIRL_STRIDE_PHYS = 7u;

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

__host__ __device__ static inline uint32_t referencePhase(uint32_t q) {
    return q * 2654435761u + 28633115u;
}
__host__ __device__ static inline uint32_t grayWord(uint32_t t) { return t ^ (t >> 1u); }
__host__ __device__ static inline uint32_t grayRank(uint32_t w) {
    for (uint32_t k = 1u; k < 20u; k <<= 1u) w ^= (w >> k);
    return w & MASK_20;
}

__device__ static inline float2 encodePhase2D(uint32_t phase) {
    uint32_t quad = (phase + 0x20000000u) >> 30u;
    int32_t residual = (int32_t)(phase - (quad << 30u));
    float r = (float)residual * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    return make_float2(sn, cs);
}

__device__ static inline uint32_t decodePhase2D(float y, float x) {
    float ax = fabsf(x), ay = fabsf(y), invnorm = rsqrtf(fmaf(x, x, y * y));
    float mn = fminf(ax, ay) * invnorm, s = mn * mn;
    float t = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    t = fmaf(t, s, 5.347457200e+07f);
    t = fmaf(t, s, 1.081940600e+07f);
    t = fmaf(t, s, 3.187889800e+07f);
    t = fmaf(t, s, 5.117748800e+07f);
    t = fmaf(t, s, 1.139297760e+08f);
    t = fmaf(t, s, 6.835652480e+08f);
    uint32_t measured = (uint32_t)(int32_t)rintf(t * mn);
    if (ay > ax) measured = 0x40000000u - measured;
    if (x < 0.0f) measured = 0x80000000u - measured;
    if (y < 0.0f) measured = 0u - measured;
    return measured;
}

__global__ void writePositionKernel(float2* positions) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= RING_SIZE) return;
    uint32_t phase = referencePhase(q) + (q << 12u);
    float2 sc = encodePhase2D(phase);
    float radius = sqrtf(0.11f + 0.77f * (float)((q * 2891336453u) >> 9u) / 8388608.0f);
    positions[q] = make_float2(radius * sc.x, radius * sc.y);
}

__global__ void readAndAdvanceKernel(const float2* positions, uint32_t* nextQ) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= RING_SIZE) return;
    float2 p = positions[q];
    uint32_t measured = decodePhase2D(p.x, p.y);
    uint32_t recovered = ((measured - referencePhase(q) + 2048u) >> 12u) & MASK_20;
    nextQ[q] = (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

__global__ void applyConjugateStrideKernel(
    const uint32_t* nextQ, const uint32_t* inputGray, uint32_t* outputGray,
    uint64_t total, uint32_t encMul, uint32_t decMul
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t q = (grayRank(inputGray[idx]) * encMul) & MASK_20;
    outputGray[idx] = grayWord((decMul * nextQ[q]) & MASK_20);
}

__global__ void nativeGrayStrideEndpointKernel(
    const uint32_t* inputGray, uint32_t* outputGray, uint64_t total, uint32_t stride
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    outputGray[idx] = grayWord((grayRank(inputGray[idx]) + stride) & MASK_20);
}

__global__ void nativeGrayStepSequentialKernel(
    const uint32_t* inputGray, uint32_t* outputGray, uint64_t total, uint32_t seqSteps
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t w = inputGray[idx] & MASK_20;
    for (uint32_t s = 0; s < seqSteps; ++s) {
        w = grayWord((grayRank(w) + 1u) & MASK_20);
    }
    outputGray[idx] = w;
}

__global__ void passHWordEncodeKernel(const uint32_t* inWords, ParticleWordH* outP, uint32_t stride) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= RING_SIZE) return;
    uint32_t w = inWords[idx];
    float2 p0 = encodePhase2D((w & 0xFFFFu) << 16u);
    float2 p1 = encodePhase2D(((w >> 16u) & 0xFFFFu) << 16u);
    ParticleWordH pw{p0.x, p0.y, 0.25f + 0.5f * (float)((w >> 8u) & 0xFFu) / 255.0f, p1.x, p1.y, stride};
    outP[idx] = pw;
}

__global__ void passHWordDecodeAdvanceKernel(const ParticleWordH* inP, uint32_t* outWords) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= RING_SIZE) return;
    ParticleWordH pw = inP[idx];
    uint32_t lo16 = ((decodePhase2D(pw.xv, pw.yv) + 32768u) >> 16u) & 0xFFFFu;
    uint32_t hi16 = ((decodePhase2D(pw.xr, pw.yr) + 32768u) >> 16u) & 0xFFFFu;
    uint32_t w = lo16 | (hi16 << 16u);
    outWords[idx] = (w + pw.step) ^ 0xA5A55A5Au;
}

__global__ void nativePackedU32SweepKernel(const uint32_t* inWords, uint32_t* outWords, uint32_t stride) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= RING_SIZE) return;
    outWords[idx] = (inWords[idx] + stride) ^ 0xA5A55A5Au;
}

static uint32_t invMod2Pow20(uint32_t a) {
    uint32_t x = 1u;
    for (int i = 0; i < 5; ++i) x = (x * (2u - a * x)) & MASK_20;
    return x & MASK_20;
}

static inline double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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

int main(int argc, char** argv) {
    bool runGpu = false;
    bool confirmNoColdBoot = false;
    uint32_t stride = 1000001u;
    uint32_t jobs = 16u;
    uint32_t seqSteps = 256u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--run-gpu") == 0) runGpu = true;
        else if (std::strcmp(argv[i], "--confirm-no-concurrent-coldboot") == 0) confirmNoColdBoot = true;
        else if (std::strcmp(argv[i], "--stride") == 0 && i + 1 < argc) stride = (uint32_t)std::strtoul(argv[++i], nullptr, 10) & MASK_20;
        else if (std::strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) jobs = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--seq-steps") == 0 && i + 1 < argc) seqSteps = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    }

    if ((stride & 1u) == 0u) {
        std::fprintf(stderr, "Error: stride must be odd.\n");
        return 2;
    }

    if (!runGpu) {
        std::printf(
            "{\n"
            "  \"schema\": \"aquarius.highline-native-gpu-comparator.v1\",\n"
            "  \"backend\": \"cuda\",\n"
            "  \"mode\": \"plan-only\",\n"
            "  \"gpuExecuted\": false,\n"
            "  \"deviceName\": \"NVIDIA Tesla T4 (CUDA — uninvoked in plan-only mode)\",\n"
            "  \"ringSize\": %u,\n"
            "  \"strides\": [1, 1001, %u],\n"
            "  \"saturatedJobs\": %u,\n"
            "  \"sequentialContractSteps\": %u,\n"
            "  \"contracts\": {\n"
            "    \"endpointMap\": {\"description\": \"Same-GPU swirl float2 vs strong native integer endpoint\", \"aquariusParticleSwirl\": null, \"nativeIntegerEndpoint\": null, \"aquariusVsNativeTotalTimeRatio\": null, \"aquariusVsNativeKernelOnlyRatio\": null, \"exactParityMismatches\": null},\n"
            "    \"sequentialTransition\": {\"description\": \"Explicit separate bounded sequential Gray-step contract\", \"separateFromEndpointContract\": true, \"stepsExecutedPerElement\": %u, \"nativeSequentialKernel\": null, \"exactParityMismatches\": null},\n"
            "    \"passHMemoryFootprint\": {\"description\": \"Same-GPU Pass H ParticleWordH (24 B/word) vs packed uint32 (4 B/word)\", \"aquariusParticleBytesPerWord\": 24, \"nativePackedU32BytesPerWord\": 4, \"physicalByteExpansionRatio\": 6.0, \"aquariusPassHSweep\": null, \"nativePackedU32Sweep\": null, \"exactParityMismatches\": null}\n"
            "  },\n"
            "  \"policyChecks\": {\"cpuSampleProjectionUsed\": false, \"setupAndTransferCharged\": true, \"fullRingVerified\": true, \"concurrentWithColdBoot\": false}\n"
            "}\n",
            RING_SIZE, stride, jobs, seqSteps, seqSteps);
        return 0;
    }

    if (!confirmNoColdBoot) {
        std::fprintf(stderr, "Refusing GPU run without --confirm-no-concurrent-coldboot.\n");
        return 3;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "Error: no CUDA device available.\n");
        return 4;
    }

    const uint64_t totalElems = (uint64_t)RING_SIZE * (uint64_t)jobs;
    const size_t ioBytes = (size_t)(totalElems * sizeof(uint32_t));
    const size_t posBytes = (size_t)RING_SIZE * sizeof(float2);
    const size_t nextBytes = (size_t)RING_SIZE * sizeof(uint32_t);
    const size_t passHBytes = (size_t)RING_SIZE * sizeof(ParticleWordH);
    const size_t u32Bytes = (size_t)RING_SIZE * sizeof(uint32_t);
    const uint32_t encMul = (SWIRL_STRIDE_PHYS * invMod2Pow20(stride)) & MASK_20;
    const uint32_t decMul = (stride * invMod2Pow20(SWIRL_STRIDE_PHYS)) & MASK_20;

    std::vector<uint32_t> hostInput(totalElems);
    for (uint32_t j = 0; j < jobs; ++j) {
        uint32_t offset = (j * 2654435761u) & MASK_20;
        for (uint32_t i = 0; i < RING_SIZE; ++i) {
            hostInput[(size_t)j * RING_SIZE + i] = grayWord((i + offset) & MASK_20);
        }
    }
    std::vector<uint32_t> hostOutAq(totalElems), hostOutNat(totalElems), hostOutSeq(totalElems);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const uint32_t threads = 256;
    const uint32_t blocksRing = (RING_SIZE + threads - 1) / threads;
    const uint32_t blocksTotal = (uint32_t)((totalElems + threads - 1) / threads);

    // (A1) Aquarius Swirl Endpoint
    TimingBreakdown aqEp{};
    aqEp.elementsProcessed = totalElems;
    aqEp.logicalPayloadBytes = ioBytes;
    aqEp.residentGpuBytes = posBytes + nextBytes + 2 * ioBytes;
    aqEp.nonresidentStagingBytes = 2 * ioBytes;

    auto t0 = std::chrono::steady_clock::now();
    float2* dPos = nullptr; uint32_t *dNext = nullptr, *dIn = nullptr, *dOutAq = nullptr;
    cudaMalloc(&dPos, posBytes);
    cudaMalloc(&dNext, nextBytes);
    cudaMalloc(&dIn, ioBytes);
    cudaMalloc(&dOutAq, ioBytes);
    aqEp.allocMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(dIn, hostInput.data(), ioBytes, cudaMemcpyHostToDevice);
    aqEp.h2dTransferMs = msSince(t0);

    cudaEventRecord(ev0);
    writePositionKernel<<<blocksRing, threads>>>(dPos);
    readAndAdvanceKernel<<<blocksRing, threads>>>(dPos, dNext);
    applyConjugateStrideKernel<<<blocksTotal, threads>>>(dNext, dIn, dOutAq, totalElems, encMul, decMul);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float gpuMs = 0.0f;
    cudaEventElapsedTime(&gpuMs, ev0, ev1);
    aqEp.gpuKernelMs = gpuMs;

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(hostOutAq.data(), dOutAq, ioBytes, cudaMemcpyDeviceToHost);
    aqEp.d2hTransferMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < totalElems; ++i) {
        if (hostOutAq[i] != grayWord((grayRank(hostInput[i]) + stride) & MASK_20)) aqEp.mismatches++;
    }
    aqEp.verifyMs = msSince(t0);
    aqEp.totalChargedMs = aqEp.allocMs + aqEp.h2dTransferMs + aqEp.gpuKernelMs + aqEp.d2hTransferMs + aqEp.verifyMs;

    // (A2) Strong Native Endpoint
    TimingBreakdown natEp{};
    natEp.elementsProcessed = totalElems;
    natEp.logicalPayloadBytes = ioBytes;
    natEp.residentGpuBytes = 2 * ioBytes;
    natEp.nonresidentStagingBytes = 2 * ioBytes;

    t0 = std::chrono::steady_clock::now();
    uint32_t* dOutNat = nullptr;
    cudaMalloc(&dOutNat, ioBytes);
    natEp.allocMs = msSince(t0);
    natEp.h2dTransferMs = aqEp.h2dTransferMs;

    cudaEventRecord(ev0);
    nativeGrayStrideEndpointKernel<<<blocksTotal, threads>>>(dIn, dOutNat, totalElems, stride);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&gpuMs, ev0, ev1);
    natEp.gpuKernelMs = gpuMs;

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(hostOutNat.data(), dOutNat, ioBytes, cudaMemcpyDeviceToHost);
    natEp.d2hTransferMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    uint64_t crossMismatches = 0;
    for (uint64_t i = 0; i < totalElems; ++i) {
        if (hostOutNat[i] != grayWord((grayRank(hostInput[i]) + stride) & MASK_20)) natEp.mismatches++;
        if (hostOutNat[i] != hostOutAq[i]) crossMismatches++;
    }
    natEp.verifyMs = msSince(t0);
    natEp.totalChargedMs = natEp.allocMs + natEp.h2dTransferMs + natEp.gpuKernelMs + natEp.d2hTransferMs + natEp.verifyMs;

    // (B) Separate Bounded Sequential Contract
    TimingBreakdown natSeq{};
    natSeq.elementsProcessed = totalElems;
    natSeq.logicalPayloadBytes = ioBytes;
    natSeq.residentGpuBytes = 2 * ioBytes;
    natSeq.nonresidentStagingBytes = 2 * ioBytes;

    t0 = std::chrono::steady_clock::now();
    uint32_t* dOutSeq = nullptr;
    cudaMalloc(&dOutSeq, ioBytes);
    natSeq.allocMs = msSince(t0);

    cudaEventRecord(ev0);
    nativeGrayStepSequentialKernel<<<blocksTotal, threads>>>(dIn, dOutSeq, totalElems, seqSteps);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&gpuMs, ev0, ev1);
    natSeq.gpuKernelMs = gpuMs;

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(hostOutSeq.data(), dOutSeq, ioBytes, cudaMemcpyDeviceToHost);
    natSeq.d2hTransferMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < totalElems; ++i) {
        if (hostOutSeq[i] != grayWord((grayRank(hostInput[i]) + seqSteps) & MASK_20)) natSeq.mismatches++;
    }
    natSeq.verifyMs = msSince(t0);
    natSeq.totalChargedMs = natSeq.allocMs + natSeq.gpuKernelMs + natSeq.d2hTransferMs + natSeq.verifyMs;

    // (C) Pass H 24 B/word vs Packed Native u32 4 B/word
    std::vector<uint32_t> hostWIn(RING_SIZE), hostWPassH(RING_SIZE), hostWU32(RING_SIZE);
    for (uint32_t i = 0; i < RING_SIZE; ++i) hostWIn[i] = (i * 2654435761u) ^ 0x13579BDFu;

    TimingBreakdown passHMem{};
    passHMem.elementsProcessed = RING_SIZE;
    passHMem.logicalPayloadBytes = u32Bytes;
    passHMem.residentGpuBytes = passHBytes + 2 * u32Bytes;
    passHMem.nonresidentStagingBytes = 2 * u32Bytes;

    t0 = std::chrono::steady_clock::now();
    uint32_t *dWIn = nullptr, *dWOutH = nullptr, *dWOutU32 = nullptr;
    ParticleWordH* dPassH = nullptr;
    cudaMalloc(&dWIn, u32Bytes);
    cudaMalloc(&dPassH, passHBytes);
    cudaMalloc(&dWOutH, u32Bytes);
    passHMem.allocMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(dWIn, hostWIn.data(), u32Bytes, cudaMemcpyHostToDevice);
    passHMem.h2dTransferMs = msSince(t0);

    cudaEventRecord(ev0);
    passHWordEncodeKernel<<<blocksRing, threads>>>(dWIn, dPassH, stride);
    passHWordDecodeAdvanceKernel<<<blocksRing, threads>>>(dPassH, dWOutH);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&gpuMs, ev0, ev1);
    passHMem.gpuKernelMs = gpuMs;

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(hostWPassH.data(), dWOutH, u32Bytes, cudaMemcpyDeviceToHost);
    passHMem.d2hTransferMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < RING_SIZE; ++i) {
        if (hostWPassH[i] != ((hostWIn[i] + stride) ^ 0xA5A55A5Au)) passHMem.mismatches++;
    }
    passHMem.verifyMs = msSince(t0);
    passHMem.totalChargedMs = passHMem.allocMs + passHMem.h2dTransferMs + passHMem.gpuKernelMs + passHMem.d2hTransferMs + passHMem.verifyMs;

    TimingBreakdown natU32Mem{};
    natU32Mem.elementsProcessed = RING_SIZE;
    natU32Mem.logicalPayloadBytes = u32Bytes;
    natU32Mem.residentGpuBytes = 2 * u32Bytes;
    natU32Mem.nonresidentStagingBytes = 2 * u32Bytes;

    t0 = std::chrono::steady_clock::now();
    cudaMalloc(&dWOutU32, u32Bytes);
    natU32Mem.allocMs = msSince(t0);
    natU32Mem.h2dTransferMs = passHMem.h2dTransferMs;

    cudaEventRecord(ev0);
    nativePackedU32SweepKernel<<<blocksRing, threads>>>(dWIn, dWOutU32, stride);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&gpuMs, ev0, ev1);
    natU32Mem.gpuKernelMs = gpuMs;

    t0 = std::chrono::steady_clock::now();
    cudaMemcpy(hostWU32.data(), dWOutU32, u32Bytes, cudaMemcpyDeviceToHost);
    natU32Mem.d2hTransferMs = msSince(t0);

    t0 = std::chrono::steady_clock::now();
    uint64_t memCross = 0;
    for (uint32_t i = 0; i < RING_SIZE; ++i) {
        if (hostWU32[i] != ((hostWIn[i] + stride) ^ 0xA5A55A5Au)) natU32Mem.mismatches++;
        if (hostWU32[i] != hostWPassH[i]) memCross++;
    }
    natU32Mem.verifyMs = msSince(t0);
    natU32Mem.totalChargedMs = natU32Mem.allocMs + natU32Mem.h2dTransferMs + natU32Mem.gpuKernelMs + natU32Mem.d2hTransferMs + natU32Mem.verifyMs;

    double totalRatio = aqEp.totalChargedMs > 0.0 ? natEp.totalChargedMs / aqEp.totalChargedMs : 0.0;
    double kernelRatio = aqEp.gpuKernelMs > 0.0 ? natEp.gpuKernelMs / aqEp.gpuKernelMs : 0.0;

    std::printf("{\n");
    std::printf("  \"schema\": \"aquarius.highline-native-gpu-comparator.v1\",\n");
    std::printf("  \"backend\": \"cuda\",\n");
    std::printf("  \"mode\": \"measured-gpu\",\n");
    std::printf("  \"gpuExecuted\": true,\n");
    std::printf("  \"deviceName\": \"%s\",\n", prop.name);
    std::printf("  \"ringSize\": %u,\n", RING_SIZE);
    std::printf("  \"strides\": [%u],\n", stride);
    std::printf("  \"saturatedJobs\": %u,\n", jobs);
    std::printf("  \"sequentialContractSteps\": %u,\n", seqSteps);
    std::printf("  \"contracts\": {\n");
    std::printf("    \"endpointMap\": {\"description\": \"Same-GPU swirl float2 vs strong native integer endpoint\", \"aquariusParticleSwirl\": ");
    printBreakdownJson(aqEp); std::printf(", \"nativeIntegerEndpoint\": "); printBreakdownJson(natEp);
    std::printf(", \"aquariusVsNativeTotalTimeRatio\": %.6f, \"aquariusVsNativeKernelOnlyRatio\": %.6f, \"exactParityMismatches\": %llu},\n",
                totalRatio, kernelRatio, (unsigned long long)(aqEp.mismatches + natEp.mismatches + crossMismatches));
    std::printf("    \"sequentialTransition\": {\"description\": \"Explicit separate bounded sequential Gray-step contract\", \"separateFromEndpointContract\": true, \"stepsExecutedPerElement\": %u, \"nativeSequentialKernel\": ", seqSteps);
    printBreakdownJson(natSeq); std::printf(", \"exactParityMismatches\": %llu},\n", (unsigned long long)natSeq.mismatches);
    std::printf("    \"passHMemoryFootprint\": {\"description\": \"Same-GPU Pass H ParticleWordH (24 B/word) vs packed uint32 (4 B/word)\", \"aquariusParticleBytesPerWord\": 24, \"nativePackedU32BytesPerWord\": 4, \"physicalByteExpansionRatio\": 6.0, \"aquariusPassHSweep\": ");
    printBreakdownJson(passHMem); std::printf(", \"nativePackedU32Sweep\": "); printBreakdownJson(natU32Mem);
    std::printf(", \"exactParityMismatches\": %llu}\n", (unsigned long long)(passHMem.mismatches + natU32Mem.mismatches + memCross));
    std::printf("  },\n");
    std::printf("  \"policyChecks\": {\"cpuSampleProjectionUsed\": false, \"setupAndTransferCharged\": true, \"fullRingVerified\": true, \"concurrentWithColdBoot\": false}\n");
    std::printf("}\n");

    cudaFree(dPos); cudaFree(dNext); cudaFree(dIn); cudaFree(dOutAq); cudaFree(dOutNat); cudaFree(dOutSeq);
    cudaFree(dWIn); cudaFree(dPassH); cudaFree(dWOutH); cudaFree(dWOutU32);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
