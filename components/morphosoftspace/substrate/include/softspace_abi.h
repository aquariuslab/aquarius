// softspace_abi.h — Shared CPU/GPU Narrow-Waist ABI for Hybrid Softspace IPR (v3)
//
// Supports both Rank-2 (F_2) and Catalytically-Lifted Rank-3 (F_3) presentations
// inside the exact same 64-byte CPU -> GPU / 8-byte GPU -> CPU narrow waist:
//   1. Bijective 16-byte SoftspaceParticle (CRT + ARX reversible seal, inv_err == 0)
//   2. Fixed-width 64-byte CandidateFeaturePacket (len2 + z_mixed + 6-token seq)
//   3. Compact 8-byte ScoreResultPacket (value_score + macro_hint)
//   4. Reversible 16-ch 2-Layer Dilated Residual 1D-CNN + Cross-Relator Coupling
//   5. Double-buffered async ScorerBackend interface (CUDA RTX 3070 or CPU OpenMP)

#ifndef SOFTSPACE_ABI_H
#define SOFTSPACE_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Reversible Softspace Particle Substrate (matches softspace_cpu.c)
// ============================================================================
typedef struct __attribute__((aligned(16))) {
    uint32_t theta_u32;
    uint32_t swirl_u32;
    uint32_t shell_vessel;
    uint32_t crt_pack;
} SoftspaceParticle;

static const uint32_t kSoftspaceCrtModuli[12] = {
    97u, 101u, 103u, 107u, 109u, 113u,
    127u, 131u, 137u, 139u, 149u, 151u
};
static const uint32_t kSoftspaceOddHarmonics[12] = {
    1u, 3u, 5u, 7u, 9u, 11u, 13u, 11u, 9u, 7u, 5u, 3u
};

typedef struct {
    uint64_t particles_checked;
    uint32_t inv_errors;
    uint64_t xor_digest;
    double   elapsed_ms;
    double   rw_gb_s;
} SoftspaceSealReport;

// ============================================================================
// 2. Narrow-Waist CPU <-> GPU Batch Packets (64 B H2D / 8 B D2H)
// ============================================================================
#define IPR_SEQ_WINDOW   40    // Rank-2: 20+20 tokens; Rank-3: 13+13+13 tokens
#define IPR_NUM_TOKENS   7     // 0=pad, 1=x, 2=X, 3=y, 4=Y, 5=z, 6=Z
#define IPR_NUM_FEATURES 12    // O(L) bitset & structural features (Pattern 5)
#define IPR_CONV_FILTERS 16    // 16-channel 2-layer dilated residual 1D-CNN
#define IPR_RING_SLOTS   2     // Double-buffered async pipeline (Slot 0 / Slot 1)
#define IPR_MAX_BATCH    16384

// Exact 64 bytes CPU -> GPU per candidate (cache-line aligned, coalesced on GPU)
typedef struct __attribute__((aligned(64))) {
    uint16_t len0;
    uint16_t len1;
    uint8_t  gram3_div;      // Unique 3-grams via popcount (entropy proxy)
    uint8_t  gram2_div;      // Unique 2-grams via popcount
    uint8_t  max_power_run;  // Longest x^k / y^k / z^k run
    uint8_t  max_alt_run;    // Longest alternating run
    uint8_t  abel_drift;     // Sum of |exp sums| clamped to 255
    uint8_t  min_rel_len;    // Catalytic short component min(L_i)
    uint8_t  balance_diff;   // max(L_i) - min(L_i) clamped to 255
    uint8_t  cancel_pot;     // Cross-relator cancellation overlap estimate
    uint8_t  class_id;       // 0 = forward, 1 = backward prehistory
    uint8_t  depth_mod;      // Expansion depth (clamped to 255)
    uint8_t  len2;           // 0 => Rank 2; >0 => Rank 3 (3rd relator length)
    uint8_t  z_mixed;        // Pattern 6: coupled 3D z-mixing score (0..255)
    uint8_t  seq[IPR_SEQ_WINDOW]; // 0=pad, 1=x, 2=X, 3=y, 4=Y, 5=z, 6=Z
    uint32_t state_idx;      // Index into CPU frontier buffer
    uint32_t flags;          // Bit 0: catalytic lifted, Bit 1: macro-derived
} CandidateFeaturePacket;

// 8 bytes GPU -> CPU per candidate (tiny return waist)
typedef struct __attribute__((aligned(8))) {
    float    value_score;    // Higher = more likely on low-barrier bridge
    uint32_t macro_hint;     // Bitmask suggesting priority move/macro families
} ScoreResultPacket;

// ============================================================================
// 3. Reversible 2-Layer Dilated 1D-CNN + Cross-Relator Coupling Weights
//    Fits comfortably in GPU __constant__ memory (< 3 KB total!)
// ============================================================================
typedef struct {
    uint32_t version;
    float    bias;
    // Length-matched linear feature weights (Pattern 5)
    float    lin_w[IPR_NUM_FEATURES];
    // Layer 1: Width-3 motif Conv1D over 7-class one-hot tokens -> 16 channels
    float    conv1_w[IPR_CONV_FILTERS][3][IPR_NUM_TOKENS];
    float    conv1_b[IPR_CONV_FILTERS];
    // Layer 2: Depthwise dilated Conv1D (dilation=2, width=3) for 5-letter bridges
    float    conv2_dw[IPR_CONV_FILTERS][3];
    float    conv2_b[IPR_CONV_FILTERS];
    // Head projections for Layer 1+2 pooled channels and pairwise cross-coupling
    float    conv_head_w[IPR_CONV_FILTERS];
    float    cross_couple_w[IPR_CONV_FILTERS];
    float    cnn_mix;        // Blending weight for 2-layer CNN branch
    float    cross_mix;      // Blending weight for cross-relator motif coupling
    float    z_mixed_w;      // Pattern 6: gentle reward for coupled 3D manifolds
} ScorerWeights;

// ============================================================================
// 4. Double-Buffered Async Scorer Backend API
// ============================================================================
typedef struct ScorerBackend ScorerBackend;

ScorerBackend *scorer_create(uint32_t max_batch, const ScorerWeights *init_weights);
void           scorer_destroy(ScorerBackend *sb);
const char    *scorer_backend_name(const ScorerBackend *sb);

int            scorer_overlay_push(ScorerBackend *sb, const ScorerWeights *next_weights);
int            scorer_overlay_pop(ScorerBackend *sb);

CandidateFeaturePacket *scorer_acquire_in_buf(ScorerBackend *sb, int slot);
int            scorer_submit_async(ScorerBackend *sb, int slot, uint32_t count);
const ScoreResultPacket *scorer_wait_out_buf(ScorerBackend *sb, int slot, double *out_ms);

void           scorer_default_weights(ScorerWeights *w);
SoftspaceSealReport softspace_seal_and_verify(SoftspaceParticle *bag, uint64_t n, uint32_t depth_exp);

#ifdef __cplusplus
}
#endif

#endif // SOFTSPACE_ABI_H
