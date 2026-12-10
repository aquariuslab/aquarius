/* SPDX-License-Identifier: MIT OR GPL-2.0-only
 * softspace_substrate_audit.c — Silicon Verification of All 6 Universal Softspace Optimizations
 *
 * Compiles with: cc -O3 -std=c11 -Wall -Wextra -Werror
 *   dwelling/native/softspace_substrate_audit.c native/softspace_universal_substrate.c -lm
 */
#include "../../native/softspace_universal_substrate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    double t0 = now_ms();

    /* 1. Pass-H Exact Byte Vault, N2 Involutory Patch, and Cross-Branch Anti-Splice Control */
    uint8_t state_a[256], state_b[256], readback[256];
    for (size_t i = 0; i < sizeof(state_a); ++i) {
        state_a[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
        state_b[i] = (uint8_t)((i * 73u + 193u) & 0xffu);
    }
    SsPassHVault v1 = {0}, v2 = {0};
    SsN2Patch patch = {0};
    int vault_ok = ss_vault_init(&v1, state_a, sizeof(state_a), 0x504c4154u, 0, 0x51a70123u)
                && ss_vault_init(&v2, state_b, sizeof(state_b), 0x504c4154u, 0, 0x51a70123u)
                && ss_vault_read(&v1, 0, readback, sizeof(readback))
                && memcmp(readback, state_a, sizeof(state_a)) == 0
                && ss_patch_make(&v1, &patch, 0, 1, state_b, sizeof(state_b))
                && ss_patch_toggle(&v1, &patch)
                && ss_vault_read(&v1, 1, readback, sizeof(readback))
                && memcmp(readback, state_b, sizeof(state_b)) == 0
                && ss_patch_toggle(&v1, &patch)
                && ss_vault_read(&v1, 0, readback, sizeof(readback))
                && memcmp(readback, state_a, sizeof(state_a)) == 0;

    /* Negative control: splice one individually valid particle from branch v2 into v1 at same epoch */
    SsParticle16 saved_p = v1.particles[5];
    v1.particles[5] = v2.particles[5];
    int splice_rejected = !ss_vault_read(&v1, 0, readback, sizeof(readback));
    v1.particles[5] = saved_p;
    int restored_after_splice = ss_vault_read(&v1, 0, readback, sizeof(readback))
                             && memcmp(readback, state_a, sizeof(state_a)) == 0;
    ss_patch_free(&patch);
    ss_vault_free(&v1);
    ss_vault_free(&v2);

    /* 2. Zero-Framebuffer 512-Carrier Block-Ring Boundary Observation */
    uint8_t frame_buf[4096];
    uint8_t frame_orig[4096];
    for (size_t i = 0; i < sizeof(frame_buf); ++i) frame_buf[i] = frame_orig[i] = (uint8_t)((i * 19u) & 0xffu);
    SsTraffic ring_traffic = {0};
    int ring_ok = ss_observe_boundary_ring(frame_buf, sizeof(frame_buf), 7, 0x99887766u, &ring_traffic)
               && memcmp(frame_buf, frame_orig, sizeof(frame_buf)) == 0
               && ring_traffic.logical_read == sizeof(frame_buf)
               && ring_traffic.carrier_read >= sizeof(frame_buf);

    /* 3. Nested Two-Carrier N5 Speculative Branch Mount + Exact Unfold + Tamper Rejection */
    SsN5Root root = {0}, nested = {0};
    SsN5Branch parent = {0}, child = {0};
    uint64_t val = 0, root_after = 0;
    int nested_ok = ss_n5_root_init(&root, UINT64_C(0x0102030405060708), 0x13579bdfu)
                 && ss_n5_open(&root, UINT64_C(0x00ff00ff00ff00ff), 11, &parent)
                 && ss_n5_mount(&root, &parent, &nested)
                 && ss_n5_open(&nested, UINT64_C(0x1111000011110000), 22, &child)
                 && ss_n5_value(&nested, &child, &val)
                 && val == (UINT64_C(0x0102030405060708) ^ UINT64_C(0x00ff00ff00ff00ff) ^ UINT64_C(0x1111000011110000))
                 && ss_n5_close(&nested, &child)
                 && ss_n5_close(&root, &parent)
                 && ss_n5_root_read(&root, &root_after)
                 && root_after == UINT64_C(0x0102030405060708);

    /* 4. Exact Pairwise-Odd Reversible Integer Lattice (192x96) + 10^15 Addressing + 512-Epoch Rewind */
    const uint64_t POP_1000T = UINT64_C(1000000000000000);
    SsReversibleLattice lat = {0};
    int lat_init_ok = ss_lattice_init(&lat, 192, 96, POP_1000T, UINT64_C(0x4151554152495553));
    size_t field_bytes = (size_t)lat.cells * sizeof(int32_t);
    int32_t *init_field = (int32_t *)malloc(field_bytes);
    int32_t *init_mom = (int32_t *)malloc(field_bytes);
    memcpy(init_field, lat.field, field_bytes);
    memcpy(init_mom, lat.momentum, field_bytes);

    int64_t mom_sum_0 = ss_lattice_momentum_sum(&lat);
    for (int e = 0; e < 256; ++e) ss_lattice_step(&lat, 1);
    int64_t mom_sum_256 = ss_lattice_momentum_sum(&lat);

    /* Probe last two entities at 10^15 boundary (exact cell-base subtraction preserves neighbor separation) */
    SsEntityProbe p_last = ss_lattice_probe(&lat, POP_1000T - 1u);
    SsEntityProbe p_prev = ss_lattice_probe(&lat, POP_1000T - 2u);
    SsEntityProbe p_oob  = ss_lattice_probe(&lat, POP_1000T);
    uint64_t c0_lo = 0, c0_hi = 0, clast_lo = 0, clast_hi = 0;
    ss_lattice_cell_range(&lat, 0, &c0_lo, &c0_hi);
    ss_lattice_cell_range(&lat, lat.cells - 1u, &clast_lo, &clast_hi);
    int quad_probe_ok = (c0_lo == 0) && (clast_hi == POP_1000T)
                     && (p_last.id == POP_1000T - 1u) && (p_prev.id == POP_1000T - 2u)
                     && (p_last.cell == lat.cells - 1u)
                     && (p_last.y > p_prev.y) && (p_oob.id == UINT64_MAX);

    for (int e = 0; e < 256; ++e) ss_lattice_step(&lat, -1);
    int rewind_exact = (lat.epoch == 0)
                    && memcmp(lat.field, init_field, field_bytes) == 0
                    && memcmp(lat.momentum, init_mom, field_bytes) == 0;
    free(init_field);
    free(init_mom);
    ss_lattice_free(&lat);

    /* 5. Separable Quadratic 8x256 LUT + Nested N5 IPR Scout Frontier + Roofline Auto-Calibration */
    SsSeparableLut lut;
    const uint8_t target[8] = { 42, 187, 13, 240, 99, 155, 7, 211 };
    ss_lut_build_quadratic(&lut, target, UINT64_C(0x504c41544f));
    double roof_ms = 0.0;
    unsigned best_wave = ss_roofline_calibrate_wave(&lut, UINT64_C(0x504c41544f), &roof_ms);
    SsIprReport rep = {0};
    int ipr_ok = ss_ipr_search(&lut, UINT64_C(0x6464646464646464), best_wave, 8192, UINT64_C(0x504c41544f), &rep)
              && rep.rollback_failures == 0
              && rep.nested_unfolds > 0
              && rep.frontier_commits > 0
              && rep.best_score == 0;

    int all_pass = vault_ok && splice_rejected && restored_after_splice
                && ring_ok && nested_ok && lat_init_ok
                && (mom_sum_0 == 0) && (mom_sum_256 == 0)
                && quad_probe_ok && rewind_exact && ipr_ok;

    double elapsed_ms = now_ms() - t0;
    printf("{\n");
    printf("  \"schema\": \"aquarius.softspace.universal_substrate_audit.v1\",\n");
    printf("  \"all_passed\": %s,\n", all_pass ? "true" : "false");
    printf("  \"elapsed_ms\": %.3f,\n", elapsed_ms);
    printf("  \"pass_h_vault\": {\"roundtrip_and_n2_patch\": %d, \"anti_splice_rejected\": %d, \"restored_clean\": %d},\n",
           vault_ok, splice_rejected, restored_after_splice);
    printf("  \"boundary_ring\": {\"ok\": %d, \"logical_bytes\": %llu, \"carrier_bytes\": %llu},\n",
           ring_ok, (unsigned long long)ring_traffic.logical_read, (unsigned long long)ring_traffic.carrier_read);
    printf("  \"nested_n5_mount\": {\"ok\": %d},\n", nested_ok);
    printf("  \"quadrillion_lattice\": {\"population\": %llu, \"cells\": 18432, \"momentum_sum_0\": %lld, \"momentum_sum_256\": %lld, \"probe_1000t_ok\": %d, \"rewind_256_exact\": %d},\n",
           (unsigned long long)POP_1000T, (long long)mom_sum_0, (long long)mom_sum_256, quad_probe_ok, rewind_exact);
    printf("  \"ipr_scout_roofline\": {\"ok\": %d, \"selected_wave\": %u, \"roof_ms\": %.3f, \"scouts\": %llu, \"rollbacks\": %llu, \"nested_unfolds\": %llu, \"frontier_commits\": %llu, \"base_score\": %llu, \"best_score\": %llu}\n",
           ipr_ok, best_wave, roof_ms,
           (unsigned long long)rep.scouts, (unsigned long long)rep.rollbacks,
           (unsigned long long)rep.nested_unfolds, (unsigned long long)rep.frontier_commits,
           (unsigned long long)rep.base_score, (unsigned long long)rep.best_score);
    printf("}\n");
    return all_pass ? 0 : 1;
}
