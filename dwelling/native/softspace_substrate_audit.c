#define _POSIX_C_SOURCE 200809L
#include "../../include/softspace_universal_substrate.h"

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

    /* 1. Pass-H Exact Byte Vault, N2 Involutory Patch & SipHash-2-4 Anti-Splice */
    uint8_t msg_a[317], msg_b[317], msg_c[317], out[317];
    for (size_t i = 0; i < sizeof(msg_a); ++i) {
        msg_a[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
        msg_b[i] = (uint8_t)((i * 91u + 53u) & 0xffu);
        msg_c[i] = (uint8_t)((i * 149u + 7u) & 0xffu);
    }

    SsVault va = {0}, vc = {0};
    int vault_ok = ss_vault_init(&va, msg_a, sizeof(msg_a), 0x534f4654u, 1, 0x12345678u)
                && ss_vault_init(&vc, msg_c, sizeof(msg_c), 0x534f4654u, 1, 0x12345678u);
    vault_ok = vault_ok && ss_vault_read(&va, 1, out, sizeof(out))
            && memcmp(out, msg_a, sizeof(msg_a)) == 0;

    /* Single-bit tamper rejection */
    va.particles[3].w[1] ^= 1u;
    int bit_tamper_caught = (ss_vault_read(&va, 1, out, sizeof(out)) == 0);
    va.particles[3].w[1] ^= 1u;

    /* Cross-branch valid-carrier splice rejection (SipHash-2-4 ordered macrostate seal) */
    SsCarrier16 saved = va.particles[5];
    va.particles[5] = vc.particles[5]; /* individually valid carrier at same idx/domain/epoch/key! */
    int splice_caught = (ss_vault_read(&va, 1, out, sizeof(out)) == 0);
    va.particles[5] = saved;
    ss_vault_free(&vc);

    /* Involutory N2 XOR patch toggle (1 -> 2 -> 1) */
    SsPatch patch = {0};
    int patch_ok = ss_patch_make(&va, &patch, 1, 2, msg_b, sizeof(msg_b))
                && ss_patch_toggle(&va, &patch)
                && ss_vault_read(&va, 2, out, sizeof(out))
                && memcmp(out, msg_b, sizeof(msg_b)) == 0
                && ss_patch_toggle(&va, &patch)
                && ss_vault_read(&va, 1, out, sizeof(out))
                && memcmp(out, msg_a, sizeof(msg_a)) == 0;
    ss_patch_free(&patch);
    ss_vault_free(&va);

    /* 2. Zero-Framebuffer 512-Carrier Block-Ring Boundary Observer */
    uint8_t frame[12345], frame_ref[12345];
    for (size_t i = 0; i < sizeof(frame); ++i) {
        frame[i] = frame_ref[i] = (uint8_t)((i * 19u + 3u) & 0xffu);
    }
    SsTraffic ring_traffic = {0};
    int ring_ok = ss_observe_ring(frame, sizeof(frame), 0x52494e47u, 7, 0x99aabbccu, &ring_traffic)
               && memcmp(frame, frame_ref, sizeof(frame)) == 0
               && ring_traffic.logical_read == sizeof(frame)
               && ring_traffic.carrier_read > sizeof(frame);

    /* 3. Nested Two-Carrier N5 Speculative Branch Mounting & Zero-Residual Unfold */
    SsBranchRoot root = {0}, nested = {0};
    SsBranch parent = {0}, child = {0};
    uint64_t base_w = UINT64_C(0x1122334455667788);
    uint64_t parent_w = UINT64_C(0x8877665544332211);
    uint64_t child_w = UINT64_C(0xa5a5f0f012345678);
    uint64_t read_w = 0, root_after = 0;
    int nested_ok = ss_branch_root_init(&root, base_w, 0x42424242u)
                 && ss_branch_open(&root, parent_w ^ base_w, 7, &parent)
                 && ss_branch_mount(&root, &parent, &nested)
                 && ss_branch_open(&nested, child_w ^ parent_w, 19, &child)
                 && ss_branch_value(&nested, &child, &read_w) && (read_w == child_w)
                 && ss_branch_close(&nested, &child)
                 && ss_branch_close(&root, &parent)
                 && ss_branch_read_root(&root, &root_after) && (root_after == base_w);
    /* Commit winning branch via volatile carrier-XOR */
    nested_ok = nested_ok
             && ss_branch_open(&root, child_w ^ base_w, 99, &child)
             && ss_branch_commit(&root, &child)
             && ss_branch_read_root(&root, &root_after) && (root_after == child_w);

    /* 4. Pairwise-Odd Reversible Integer Lattice (4,096 epochs) & 10^15 Quadrillion Probes */
    SsLattice lat = {0}, ref_lat = {0};
    int lat_ok = ss_lattice_init(&lat, 192, 96, SS_QUADRILLION, UINT64_C(0x20261210))
              && ss_lattice_init(&ref_lat, 192, 96, SS_QUADRILLION, UINT64_C(0x20261210));
    int64_t p0 = ss_lattice_total_momentum(&lat);
    for (int e = 0; e < 4096; ++e) ss_lattice_step(&lat, 1);
    int64_t p_mid = ss_lattice_total_momentum(&lat);

    /* Verify contiguous 10^15 partition & last-parcel probe at epoch 4,096 */
    uint64_t total_partition = 0, prev_hi = 0;
    int partition_ok = 1;
    for (uint32_t c = 0; c < lat.cells; ++c) {
        uint64_t lo = 0, hi = 0;
        ss_lattice_cell_range(&lat, c, &lo, &hi);
        if (lo != prev_hi || hi <= lo) { partition_ok = 0; break; }
        total_partition += (hi - lo);
        prev_hi = hi;
    }
    partition_ok = partition_ok && (total_partition == SS_QUADRILLION);

    SsEntityProbe penult = ss_lattice_probe(&lat, SS_QUADRILLION - 2u);
    SsEntityProbe last_p = ss_lattice_probe(&lat, SS_QUADRILLION - 1u);
    int probe_1000t_ok = (last_p.id == SS_QUADRILLION - 1u)
                      && (last_p.cell == lat.cells - 1u)
                      && (last_p.y > penult.y) /* monotonic vertical separation at 10^15! */
                      && isfinite(last_p.x) && isfinite(last_p.z);

    /* Cross-column span probe across cell 0->1 boundary */
    uint64_t c0_lo = 0, c0_hi = 0;
    ss_lattice_cell_range(&lat, 0, &c0_lo, &c0_hi);
    SsEntityProbe span[4];
    size_t span_n = ss_lattice_probe_span(&lat, c0_hi - 2u, 4, span);
    probe_1000t_ok = probe_1000t_ok && (span_n == 4)
                  && (span[1].cell == 0u) && (span[2].cell == 1u);

    /* Rewind all 4,096 epochs bit-for-bit with 0 B external history */
    for (int e = 0; e < 4096; ++e) ss_lattice_step(&lat, -1);
    int rewind_exact = (lat.epoch == 0)
                    && (p0 == 0 && p_mid == 0)
                    && (memcmp(lat.potential, ref_lat.potential, lat.cells * sizeof(int32_t)) == 0)
                    && (memcmp(lat.momentum, ref_lat.momentum, lat.cells * sizeof(int32_t)) == 0);
    ss_lattice_free(&lat);
    ss_lattice_free(&ref_lat);

    /* 5. Separable-LUT + Nested-N5 IPR Scout Search & Cache Wave Calibration */
    SsPolicy64 winner = {{0}};
    SsIprStats ipr = {0};
    int ipr_ok = ss_ipr_search(&winner, &ipr, 64, 16384, UINT64_C(0x51a70f10))
              && (ipr.rollback_failures == 0)
              && (ipr.nested_unfolds > 0)
              && (ipr.committed == 1)
              && (ipr.winner_train < ipr.base_train)
              && (ipr.winner_validation < ipr.base_validation)
              && (ipr.winner_test < ipr.base_test);

    SsWaveRoofReport roof = {0};
    int roof_ok = ss_calibrate_wave(&roof, UINT64_C(0x51a70f10))
               && (roof.selected_wave >= 16 && roof.selected_wave <= 1024)
               && (roof.best_agents_per_sec > 10000.0);

    double elapsed_ms = now_ms() - t0;
    int all_pass = vault_ok && bit_tamper_caught && splice_caught && patch_ok
                && ring_ok && nested_ok && lat_ok && partition_ok && probe_1000t_ok
                && rewind_exact && ipr_ok && roof_ok;

    printf("{\n");
    printf("  \"schema\": \"aquarius.softspace.universal_substrate.audit.v1\",\n");
    printf("  \"all_passed\": %s,\n", all_pass ? "true" : "false");
    printf("  \"elapsed_ms\": %.3f,\n", elapsed_ms);
    printf("  \"pass_h_vault\": {\"roundtrip\": %d, \"bit_tamper_caught\": %d, \"anti_splice_caught\": %d, \"n2_patch_toggle\": %d},\n",
           vault_ok, bit_tamper_caught, splice_caught, patch_ok);
    printf("  \"ring_observer\": {\"ok\": %d, \"logical_bytes\": %llu, \"carrier_bytes\": %llu},\n",
           ring_ok, (unsigned long long)ring_traffic.logical_read, (unsigned long long)ring_traffic.carrier_read);
    printf("  \"nested_n5_branch\": {\"ok\": %d},\n", nested_ok);
    printf("  \"reversible_lattice_1000t\": {\"population\": %llu, \"partition_exact\": %d, \"probe_999999999999999_ok\": %d, \"last_y_m\": %.9f, \"momentum_drift\": %lld, \"epochs_4096_rewind_exact\": %d},\n",
           (unsigned long long)SS_QUADRILLION, partition_ok, probe_1000t_ok, last_p.y, (long long)p_mid, rewind_exact);
    printf("  \"ipr_scout_search\": {\"ok\": %d, \"scouts\": %llu, \"nested_unfolds\": %u, \"frontier_commits\": %u, \"rollback_failures\": %llu, \"base_val\": %.6f, \"winner_val\": %.6f, \"base_test\": %.6f, \"winner_test\": %.6f},\n",
           ipr_ok, (unsigned long long)ipr.scouts, ipr.nested_unfolds, ipr.frontier_commits,
           (unsigned long long)ipr.rollback_failures, ipr.base_validation, ipr.winner_validation, ipr.base_test, ipr.winner_test);
    printf("  \"wave_roofline\": {\"ok\": %d, \"selected_wave\": %u, \"agents_per_sec\": %.1f}\n",
           roof_ok, roof.selected_wave, roof.best_agents_per_sec);
    printf("}\n");

    return all_pass ? 0 : 1;
}
