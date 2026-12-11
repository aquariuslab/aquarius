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

    /* 6. 3D Lorenzo Reversible Predictor + Adaptive Sparse/Delta Field Codec */
    const uint32_t fgx = 16, fgy = 16, fgz = 8;
    const size_t fn = (size_t)fgx * fgy * fgz;
    uint8_t dense_f[16 * 16 * 8], sparse_f[16 * 16 * 8], enc_buf[16 * 16 * 8 + 64], dec_f[16 * 16 * 8];
    for (uint32_t k = 0; k < fgz; ++k) {
        for (uint32_t j = 0; j < fgy; ++j) {
            for (uint32_t i = 0; i < fgx; ++i) {
                dense_f[k * 256u + j * 16u + i] = (uint8_t)((120 + (int)(i * 3) + (int)(j * 2) - (int)(k * 4)) & 0xff);
            }
        }
    }
    memset(sparse_f, 0, fn);
    sparse_f[5] = 42; sparse_f[317] = 199; sparse_f[1024] = 7; sparse_f[2047] = 255;

    SsFieldCoding c_dense = SS_FIELD_SPARSE_VARINT, c_sparse = SS_FIELD_DELTA_LORENZO;
    size_t dense_len = ss_field_encode_adaptive(dense_f, fgx, fgy, fgz, enc_buf, sizeof(enc_buf), &c_dense);
    int lorenzo_ok = (c_dense == SS_FIELD_DELTA_LORENZO) && (dense_len == fn)
                  && ss_field_decode_adaptive(enc_buf, dense_len, c_dense, fgx, fgy, fgz, dec_f)
                  && (memcmp(dense_f, dec_f, fn) == 0);

    size_t sparse_len = ss_field_encode_adaptive(sparse_f, fgx, fgy, fgz, enc_buf, sizeof(enc_buf), &c_sparse);
    int sparse_ok = (c_sparse == SS_FIELD_SPARSE_VARINT) && (sparse_len > 0 && sparse_len < fn / 4u)
                 && ss_field_decode_adaptive(enc_buf, sparse_len, c_sparse, fgx, fgy, fgz, dec_f)
                 && (memcmp(sparse_f, dec_f, fn) == 0);

    /* Fail-closed negative controls: reject non-minimal LEB128 varint (0x81, 0x00) and zero sparse value */
    uint8_t bad_varint[4] = {0x81u, 0x00u, 0x05u, 0x2au};
    uint8_t bad_zero_val[3] = {0x01u, 0x05u, 0x00u};
    int codec_nc_ok = (ss_field_decode_adaptive(bad_varint, sizeof(bad_varint), SS_FIELD_SPARSE_VARINT, fgx, fgy, fgz, dec_f) == 0)
                   && (ss_field_decode_adaptive(bad_zero_val, sizeof(bad_zero_val), SS_FIELD_SPARSE_VARINT, fgx, fgy, fgz, dec_f) == 0);

    /* 7. 48-Bit Branch-Free Skilling 3D Hilbert Golden Vectors & Delta-Varint Cloud Codec */
    const struct { uint32_t x, y, z; uint64_t expected; } h_vecs[7] = {
        {0u, 0u, 0u, UINT64_C(0)},
        {1u, 0u, 0u, UINT64_C(7)},
        {0u, 1u, 0u, UINT64_C(3)},
        {0u, 0u, 1u, UINT64_C(1)},
        {4096u, 8192u, 1234u, UINT64_C(4092343964842)},
        {40959u, 8191u, 4071u, UINT64_C(265463338598473)},
        {65535u, 65535u, 65535u, UINT64_C(201053554793325)}
    };
    int hilbert_vectors_ok = 1;
    for (int i = 0; i < 7; ++i) {
        uint64_t k = ss_hilbert48_encode(h_vecs[i].x, h_vecs[i].y, h_vecs[i].z);
        uint32_t dx = 0, dy = 0, dz = 0;
        ss_hilbert48_decode(k, &dx, &dy, &dz);
        if (k != h_vecs[i].expected || dx != h_vecs[i].x || dy != h_vecs[i].y || dz != h_vecs[i].z) {
            hilbert_vectors_ok = 0;
        }
    }
    float cloud_in[128 * 3], cloud_out[128 * 3];
    for (size_t i = 0; i < 128; ++i) {
        cloud_in[3u * i]      = (float)(((i * 37u) % 128u) / 127.0);
        cloud_in[3u * i + 1u] = (float)(((i * 73u) % 128u) / 127.0);
        cloud_in[3u * i + 2u] = (float)(((i * 19u) % 128u) / 127.0);
    }
    uint8_t cloud_wire[128 * 8];
    size_t cloud_bytes = ss_cloud_encode_hilbert(cloud_in, 128, cloud_wire, sizeof(cloud_wire));
    int cloud_ok = hilbert_vectors_ok && (cloud_bytes > 0 && cloud_bytes < 128u * 12u)
                && ss_cloud_decode_hilbert(cloud_wire, cloud_bytes, 128, cloud_out);

    /* 8. Cubic Kernel + Exact Largest-Remainder Mass Apportionment + 99p Spike Immunity + Mass Guard */
    double dens_cells[1024];
    uint32_t app_counts[1024];
    uint8_t quant_u8[1024];
    for (size_t i = 0; i < 1024; ++i) {
        double u = ((double)(i % 32) - 15.5) / 16.0;
        dens_cells[i] = 2.0 + 3.0 * ss_cubic_kernel_weight(u);
    }
    /* Case A: localized spike within mass bound -> 99p scale preserves normal cells (scale=1) while saturating spike at 255 */
    dens_cells[512] = 520.0;
    uint64_t target_mass = 4000u;
    SsQuantizeReport qrep = {0};
    int p99_ok = ss_field_apportion_quantize(dens_cells, 1024, target_mass, app_counts, quant_u8, &qrep)
              && (qrep.apportioned_mass == target_mass)
              && (qrep.mass_rule_ok == 1)
              && (qrep.used_p99 == 1)
              && (quant_u8[512] == 255u)
              && (quant_u8[10] > 0u);
    /* Case B: extreme pile-up exceeding mass bound -> auto fallback to max-scale preserves mass rule item 3 */
    dens_cells[512] = 6000.0;
    SsQuantizeReport qrep_fb = {0};
    int fallback_ok = ss_field_apportion_quantize(dens_cells, 1024, 9500u, app_counts, quant_u8, &qrep_fb)
                   && (qrep_fb.apportioned_mass == 9500u)
                   && (qrep_fb.mass_rule_ok == 1)
                   && (qrep_fb.used_p99 == 0);
    int mass_quant_ok = p99_ok && fallback_ok;

    /* 9. Kilobyte-Scale Bidirectional Pass-H Softspace IR Container (AQSS) */
    const char *sample_code = "int step(int h, int p){ return h + p; } // reversible kernel";
    size_t code_len = strlen(sample_code);
    uint8_t ir_packed[512], ir_unpacked[128];
    size_t ir_len = ss_ir_pack((const uint8_t *)sample_code, code_len, 0x53534952u, 1, 0x51a70123u, ir_packed, sizeof(ir_packed));
    size_t ir_out_len = ss_ir_unpack(ir_packed, ir_len, ir_unpacked, sizeof(ir_unpacked));
    int ir_ok = (ir_len > 0 && ir_len < 512) && (ir_out_len == code_len) && (memcmp(ir_unpacked, sample_code, code_len) == 0);
    ir_packed[ir_len - 1u] ^= 1u;
    int ir_tamper_caught = (ss_ir_unpack(ir_packed, ir_len, ir_unpacked, sizeof(ir_unpacked)) == 0);

    /* 10. Pure Native 4K (3840x2160) Tiled Photorealistic Optical Boundary Render (< 16 KB tile RAM) */
    SsLattice opt_lat = {0};
    int opt_ok = ss_lattice_init(&opt_lat, 96, 48, SS_QUADRILLION, UINT64_C(0x4b004b00));
    for (int e = 0; e < 12; ++e) ss_lattice_step(&opt_lat, 1);
    uint8_t tile_rgba[64 * 64 * 4]; /* exact 16,384 B (16 KiB) tile buffer for 4K/8K streaming */
    SsOpticalTileSpec tspec = {3840u, 2160u, 1888u, 1048u, 64u, 64u, 1.333f, {1.15f, 0.24f, 0.14f}, 0.3f, 0.25f};
    opt_ok = opt_ok && ss_render_optical_tile_rgba(&opt_lat, &winner, &tspec, tile_rgba);
    uint64_t lit_pixels = 0;
    for (size_t i = 0; i < 64u * 64u; ++i) {
        if (tile_rgba[i * 4u] > 8u || tile_rgba[i * 4u + 1u] > 8u || tile_rgba[i * 4u + 2u] > 8u) ++lit_pixels;
    }
    opt_ok = opt_ok && (lit_pixels > 2000u);
    ss_lattice_free(&opt_lat);

    /* 11. Crystalline Time Geometrical Constant (Z_M golden generator) & Sovereign Habit Divergence */
    int crystal_inv_ok = (((uint64_t)SS_CRYSTAL_GOLDEN_STEP * (uint64_t)SS_CRYSTAL_GOLDEN_INV) % (uint64_t)SS_CRYSTAL_MODULUS) == 1u;
    uint32_t c_phase0 = 7771234u;
    uint32_t c_phase1m = ss_crystal_phase_jump(c_phase0, 1000000);
    uint32_t c_phase_back = ss_crystal_phase_jump(c_phase1m, -1000000);
    uint32_t c_idx_recovered = ss_crystal_monolayer_index(c_phase0, c_phase1m);
    int crystal_jump_ok = (c_phase_back == c_phase0) && (c_idx_recovered == 1000000u);

    float spec_demo[32];
    for (int k = 0; k < 32; ++k) spec_demo[k] = (float)(k + 1) * 0.03125f;
    SsCrystalHabit habit_a = {0}, habit_b = {0}, habit_a_twin = {0};
    ss_crystal_project_habit(UINT64_C(0x1111222233334444), 42u, spec_demo, &habit_a);
    ss_crystal_project_habit(UINT64_C(0x9999aaaabbbbcccc), 42u, spec_demo, &habit_b);
    ss_crystal_project_habit(UINT64_C(0x1111222233334444), 42u, spec_demo, &habit_a_twin);
    int crystal_sovereign_diverged = (habit_a.phase_coord != habit_b.phase_coord)
        && (habit_a.symmetry_order != habit_b.symmetry_order || habit_a.ring_count != habit_b.ring_count);
    int crystal_twin_exact = (memcmp(&habit_a, &habit_a_twin, sizeof(SsCrystalHabit)) == 0);
    int crystal_time_ok = crystal_inv_ok && crystal_jump_ok && crystal_sovereign_diverged && crystal_twin_exact;

    double elapsed_ms = now_ms() - t0;
    int all_pass = vault_ok && bit_tamper_caught && splice_caught && patch_ok
                && ring_ok && nested_ok && lat_ok && partition_ok && probe_1000t_ok
                && rewind_exact && ipr_ok && roof_ok
                && lorenzo_ok && sparse_ok && codec_nc_ok && cloud_ok && mass_quant_ok
                && ir_ok && ir_tamper_caught && opt_ok && crystal_time_ok;

    printf("{\n");
    printf("  \"schema\": \"aquarius.softspace.universal_substrate.audit.v4\",\n");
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
    printf("  \"wave_roofline\": {\"ok\": %d, \"selected_wave\": %u, \"agents_per_sec\": %.1f},\n",
           roof_ok, roof.selected_wave, roof.best_agents_per_sec);
    printf("  \"lorenzo_adaptive_codec\": {\"lorenzo_ok\": %d, \"sparse_ok\": %d, \"sparse_bytes\": %zu, \"fail_closed_nc_ok\": %d},\n",
           lorenzo_ok, sparse_ok, sparse_len, codec_nc_ok);
    printf("  \"hilbert48_cloud\": {\"golden_vectors_7_ok\": %d, \"cloud_128_ok\": %d, \"wire_bytes\": %zu},\n",
           hilbert_vectors_ok, cloud_ok, cloud_bytes);
    printf("  \"cubic_mass_quantize\": {\"ok\": %d, \"apportioned_mass\": %llu, \"p99_count\": %u, \"max_count\": %u, \"scale\": %.4f, \"used_p99\": %d},\n",
           mass_quant_ok, (unsigned long long)qrep.apportioned_mass, qrep.p99_count, qrep.max_count, qrep.scale, qrep.used_p99);
    printf("  \"aqss_ir_container\": {\"ok\": %d, \"packed_bytes\": %zu, \"tamper_caught\": %d},\n",
           ir_ok, ir_len, ir_tamper_caught);
    printf("  \"optical_4k_tile\": {\"ok\": %d, \"full_resolution\": \"3840x2160\", \"tile_bytes\": 16384, \"lit_pixels\": %llu},\n",
           opt_ok, (unsigned long long)lit_pixels);
    printf("  \"crystalline_time\": {\"ok\": %d, \"golden_inv_exact\": %d, \"monolayer_1m_jump_exact\": %d, \"sovereign_diverged\": %d, \"twin_recall_exact\": %d}\n",
           crystal_time_ok, crystal_inv_ok, crystal_jump_ok, crystal_sovereign_diverged, crystal_twin_exact);
    printf("}\n");

    return all_pass ? 0 : 1;
}
