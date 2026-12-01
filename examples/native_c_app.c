/* Standalone Native Host C Application Integrated with libaquarius (`S07`/`S15`) */
#include "../include/aquarius.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    uint32_t n = (argc > 1) ? (uint32_t)strtoul(argv[1], NULL, 0) : 65536u;
    aquarius_config_t cfg = { AQUARIUS_BACKEND_AUTO, 1, NULL, NULL };
    char err[512] = {0};

    aquarius_engine_t* eng = aquarius_engine_create(&cfg, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "aquarius_engine_create failed: %s\n", err);
        return 1;
    }

    aquarius_device_info_t info;
    aquarius_engine_info(eng, &info);

    uint32_t* payload = (uint32_t*)malloc((size_t)n * 8u * sizeof(uint32_t));
    uint32_t* out = (uint32_t*)malloc((size_t)n * 5u * sizeof(uint32_t));
    aquarius_build_seeded_payload_v2(n, 0x20261130u, 1048571u, 262139u, 1048573u, 1, payload);

    aquarius_stacked_job_v2_t job;
    aquarius_default_job_v2(&job, n);
    aquarius_exec_stats_v2_t stats_cold, stats_warm;

    if (aquarius_submit_stacked_v2(eng, &job, payload, NULL, out, NULL, &stats_cold, err, sizeof(err)) != AQUARIUS_OK) {
        fprintf(stderr, "cold submit failed: %s\n", err);
        return 1;
    }
    if (aquarius_submit_stacked_v2(eng, &job, payload, NULL, out, NULL, &stats_warm, err, sizeof(err)) != AQUARIUS_OK) {
        fprintf(stderr, "warm submit failed: %s\n", err);
        return 1;
    }

    /* Also exercise non-power-of-two caller application batch (1,000 items) */
    uint32_t app_w[1000];
    uint64_t app_d[1000], out_d[1000];
    uint16_t out_fib[1000], out_ph[1000];
    uint32_t out_g[1000];
    for (uint32_t i = 0; i < 1000u; ++i) {
        app_w[i] = (1u + (i & 255u)) | (((2u + i) & 255u) << 8u);
        app_d[i] = ((uint64_t)(i * 13u % 1048571u)) |
                   (((uint64_t)(i * 7u % 262139u)) << 20u) |
                   (((uint64_t)(i * 19u % 1048573u)) << 38u) |
                   (((uint64_t)(i % 12u)) << 58u);
    }
    aquarius_exec_stats_v2_t stats_app;
    if (aquarius_accelerate_modular_batch(
            eng, 1000u, app_w, app_d, NULL, 256u, 1000000000000000ULL, 1000001u,
            out_fib, out_d, out_g, out_ph, &stats_app, err, sizeof(err)) != AQUARIUS_OK) {
        fprintf(stderr, "accelerate_modular_batch failed: %s\n", err);
        return 1;
    }

    /* Standard host execution remains untouched alongside Aquarius */
    uint64_t host_checksum = 0;
    for (uint32_t i = 0; i < 1000u; ++i) host_checksum += out_g[i] ^ out_fib[i];

    printf("{\"ok\":true,\"app\":\"native_c_app\",\"abiVersion\":%u,\"backend\":\"%s\","
           "\"device\":\"%s\",\"gpuExecuted\":%s,\"nElements\":%u,"
           "\"digest64\":\"%016" PRIx64 "\",\"coldWallMs\":%.4f,\"warmGpuMs\":%.4f,\"warmWallMs\":%.4f,"
           "\"appBatchCount\":1000,\"hostPostChecksum\":%" PRIu64 "}\n",
           info.abi_version, stats_warm.resolved_backend, stats_warm.device_name,
           stats_warm.gpu_executed ? "true" : "false", n,
           stats_warm.output_digest64, stats_cold.wall_ms, stats_warm.stacked_gpu_ms, stats_warm.wall_ms,
           host_checksum);

    free(payload);
    free(out);
    aquarius_engine_destroy(eng);
    return 0;
}
