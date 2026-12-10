/* SPDX-License-Identifier: MIT OR GPL-2.0-only
 * softspace_universal_substrate.h — Form-Agnostic Universal Softspace Engine Primitives
 *
 * Six universal Softspace optimizations unified with zero narrow form constraints:
 *   1. Pass-H exact byte vault (7 payload bytes / 16 B Particle16) + SipHash-2-4 anti-splice sealing
 *   2. Involutory N2 bitwise XOR patches for zero-drift forward/backward macrostate flips
 *   3. Nested two-carrier N5 speculative branch mounting (parent -> mounted child -> exact unfold)
 *   4. Zero-framebuffer 512-carrier block-ring boundary observation
 *   5. Exact pairwise-odd reversible integer field lattice + 10^15 integer-partitioned O(1) probing
 *   6. Separable quadratic 8x256 LUT + nested N5 IPR scout frontier + cache-aware wave roofline
 */
#ifndef SOFTSPACE_UNIVERSAL_SUBSTRATE_H
#define SOFTSPACE_UNIVERSAL_SUBSTRATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    _Alignas(16) uint32_t w[4];
} SsParticle16;

_Static_assert(sizeof(SsParticle16) == 16, "Pass H particles occupy exactly 16 bytes");

typedef struct {
    uint64_t logical_read;
    uint64_t logical_written;
    uint64_t carrier_read;
    uint64_t carrier_written;
} SsTraffic;

/* 1. Pass-H Exact Byte Vault + SipHash-2-4 Macrostate Seal */
typedef struct {
    SsParticle16 header[3];
    SsParticle16 *particles;
    SsParticle16 *scratch;
    size_t nbytes;
    size_t count;
    uint32_t domain;
    uint32_t epoch;
    uint32_t key;
    SsTraffic traffic;
} SsPassHVault;

/* 2. Involutory N2 Bitwise XOR Patch */
typedef struct {
    SsParticle16 before[3];
    SsParticle16 after[3];
    SsParticle16 *delta;
    size_t count;
    size_t nbytes;
    uint32_t domain;
    uint32_t from;
    uint32_t to;
} SsN2Patch;

/* 3. Nested Two-Carrier N5 Speculative Branching */
typedef struct {
    SsParticle16 p[2];
    uint32_t key;
} SsN5Root;

typedef struct {
    SsParticle16 overlay[2];
    uint32_t id;
    uint32_t tag;
    int live;
} SsN5Branch;

/* 5. Exact Pairwise-Odd Reversible Integer Lattice + 10^15 Addressing */
typedef struct {
    uint32_t nx;
    uint32_t nz;
    uint32_t cells;
    uint32_t epoch;
    uint64_t population; /* arbitrary 1 .. 1,000,000,000,000,000 (10^15) */
    uint64_t seed;
    int32_t *field;      /* primary scalar potential / height (fixed-point Q22) */
    int32_t *momentum;   /* conjugate integer momentum */
} SsReversibleLattice;

typedef struct {
    double x;
    double y;
    double z;
    uint64_t id;
    uint32_t cell;
} SsEntityProbe;

/* 6. Separable Quadratic 8x256 LUT + Nested N5 IPR Scout Engine */
typedef struct {
    uint64_t lut[8][256];
} SsSeparableLut;

typedef struct {
    uint64_t scouts;
    uint64_t evaluations;
    uint64_t rollbacks;
    uint64_t rollback_failures;
    uint64_t nested_unfolds;
    uint64_t frontier_commits;
    uint64_t proposals_digest;
    uint64_t best_word;
    uint64_t base_score;
    uint64_t best_score;
    unsigned selected_wave;
    double wave_median_ms;
} SsIprReport;

/* Pass-H Vault & N2 Patch API */
int  ss_vault_init(SsPassHVault *v, const void *data, size_t n, uint32_t domain, uint32_t epoch, uint32_t key);
void ss_vault_free(SsPassHVault *v);
int  ss_vault_read(SsPassHVault *v, uint32_t expected_epoch, void *out, size_t n);
int  ss_vault_commit(SsPassHVault *v, uint32_t from, uint32_t to, const void *data, size_t n);
int  ss_patch_make(SsPassHVault *v, SsN2Patch *p, uint32_t from, uint32_t to, const void *data, size_t n);
int  ss_patch_toggle(SsPassHVault *v, const SsN2Patch *p);
void ss_patch_free(SsN2Patch *p);

/* Zero-Framebuffer Block-Ring Boundary Observation */
int  ss_observe_boundary_ring(uint8_t *buf, size_t n, uint32_t epoch, uint32_t key, SsTraffic *traffic);

/* Nested Two-Carrier N5 Branch API */
int  ss_n5_root_init(SsN5Root *root, uint64_t word, uint32_t key);
int  ss_n5_root_read(const SsN5Root *root, uint64_t *word);
int  ss_n5_open(const SsN5Root *root, uint64_t xor_delta, uint32_t id, SsN5Branch *b);
int  ss_n5_value(const SsN5Root *root, const SsN5Branch *b, uint64_t *word);
int  ss_n5_mount(const SsN5Root *root, const SsN5Branch *parent, SsN5Root *nested);
int  ss_n5_close(const SsN5Root *root, SsN5Branch *b);
int  ss_n5_commit(SsN5Root *root, SsN5Branch *b);

/* Exact Pairwise-Odd Reversible Integer Lattice & 10^15 Addressing API */
int  ss_lattice_init(SsReversibleLattice *lat, uint32_t nx, uint32_t nz, uint64_t population, uint64_t seed);
void ss_lattice_free(SsReversibleLattice *lat);
void ss_lattice_step(SsReversibleLattice *lat, int direction);
void ss_lattice_cell_range(const SsReversibleLattice *lat, uint32_t cell, uint64_t *lo, uint64_t *hi);
SsEntityProbe ss_lattice_probe(const SsReversibleLattice *lat, uint64_t id);
int64_t ss_lattice_momentum_sum(const SsReversibleLattice *lat);

/* Separable Quadratic LUT + Nested N5 IPR Scout & Roofline API */
void ss_lut_build_quadratic(SsSeparableLut *lut, const uint8_t target[8], uint64_t seed);
int  ss_ipr_search(const SsSeparableLut *lut, uint64_t base_word, unsigned wave,
                   unsigned scouts, uint64_t seed, SsIprReport *report);
unsigned ss_roofline_calibrate_wave(const SsSeparableLut *lut, uint64_t seed, double *best_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* SOFTSPACE_UNIVERSAL_SUBSTRATE_H */
