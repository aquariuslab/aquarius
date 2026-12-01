#ifndef AQUARIUS_NATIVE_C_SDK_H
#define AQUARIUS_NATIVE_C_SDK_H

/* ============================================================================
 * Aquarius Native Computational Expansion SDK — Stable C99/C11 ABI (`S07`/`S12`)
 * (`include/aquarius.h`)
 *
 * Exposes the Aquarius Stacked-Capacity ABI v2 engine (`STACKED_ABI_VERSION = 2`)
 * directly to C, C++, Python (`ctypes`), Rust, Julia, and native host applications
 * inside the user's existing macOS (`arm64` Apple Metal) or Linux (`NVIDIA CUDA`
 * + explicit CPU v2 reference) environment without replacing the host OS or shell.
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define AQUARIUS_API __declspec(dllexport)
#else
#define AQUARIUS_API __attribute__((visibility("default")))
#endif

#define AQUARIUS_ABI_V2                   2u
#define AQUARIUS_INPUT_WORDS_PER_ELEMENT  8u   /* 32 B/element */
#define AQUARIUS_OUTPUT_WORDS_PER_ELEMENT 5u   /* 20 B/element */
#define AQUARIUS_GEOM_FLOATS_PER_ELEMENT  6u   /* 24 B/element */

typedef enum aquarius_backend_target_e {
    AQUARIUS_BACKEND_AUTO          = 0,
    AQUARIUS_BACKEND_METAL         = 1,
    AQUARIUS_BACKEND_CUDA          = 2,
    AQUARIUS_BACKEND_CPU_REFERENCE = 3
} aquarius_backend_target_t;

typedef enum aquarius_execution_mode_e {
    AQUARIUS_MODE_FUSED_COMMON_SPINE         = 0,
    AQUARIUS_MODE_LITERAL_REVERSIBLE_NETWORK = 1
} aquarius_execution_mode_t;

typedef enum aquarius_status_e {
    AQUARIUS_OK                      = 0,
    AQUARIUS_ERR_INVALID_ARGUMENT    = 1,
    AQUARIUS_ERR_INELIGIBLE_WORKLOAD = 2,
    AQUARIUS_ERR_BACKEND_UNAVAILABLE = 3,
    AQUARIUS_ERR_EXECUTION_FAILED    = 4,
    AQUARIUS_ERR_AUDIT_FAILED        = 5
} aquarius_status_t;

typedef struct aquarius_config_s {
    int32_t backend;               /* aquarius_backend_target_t */
    int32_t allow_fallback;        /* 1 = allow fallback to CPU v2 reference when backend=AUTO; 0 = fail closed */
    const char* runtime_dir;       /* Optional explicit path to aquarius runtime directory (NULL = auto-resolve) */
    const char* service_bin_path;  /* Optional explicit native host service binary path (NULL = auto-resolve) */
} aquarius_config_t;

typedef struct aquarius_device_info_s {
    uint32_t abi_version;
    int32_t resolved_backend;      /* aquarius_backend_target_t */
    int32_t gpu_available;         /* 1 iff real Metal or CUDA hardware service active */
    uint32_t midpoint_elements;    /* Default adaptive midpoint population (524,288) */
    uint32_t plateau_elements;     /* Validated single-dispatch plateau population (1,048,576) */
    char backend_name[64];         /* e.g. "metal-resident-gpu", "cuda-resident-gpu", "cpu-v2-reference" */
    char device_name[128];         /* e.g. "Apple M1", "Tesla T4", "CPU v2 Reference" */
    char service_protocol[64];     /* "aquarius.stacked-native-service.v2" or "in-process-cpu-v2" */
} aquarius_device_info_t;

typedef struct aquarius_stacked_job_v2_s {
    uint32_t n_elements;           /* Multiple of 32 in [32, 16777216] */
    int32_t execution_mode;        /* aquarius_execution_mode_t */
    uint32_t odd_stride;           /* Odd uint32 stride (default 1000001) */
    uint32_t fib_ticks;            /* Recurrence ticks (default 256) */
    uint32_t crt_L;                /* Prime modulus m_z (default 1048571) */
    uint32_t crt_Kr;               /* Prime modulus m_rho (default 262139) */
    uint32_t crt_Kphi;             /* Prime modulus m_phi (default 1048573) */
    uint32_t raw_dz;               /* Raw axial delta (default 17) */
    uint32_t raw_drho;             /* Raw radial delta (default 29) */
    uint32_t raw_dphi;             /* Raw azimuthal delta (default 43) */
    uint64_t crt_steps;            /* 64-bit represented CRT logical depth (default 10^15) */
    uint32_t payload_seed;         /* Seed word XORed in Stage 1 (default 0x20261130) */
    uint32_t step_u;               /* Disc circulation step (default 1) */
    int32_t use_vessel;            /* 1 = enable 12-vessel channel (default 1) */
    int32_t retain_geometry;       /* 1 = materialize 5D FP32 coordinates at observation cut */
    int32_t materialize_swirl;     /* 1 = materialize 1M swirl table in literal mode */
    int32_t audit_a10;             /* 1 = run on-GPU 464-eval A10 spot audit in literal mode */
} aquarius_stacked_job_v2_t;

typedef struct aquarius_exec_stats_v2_s {
    uint64_t output_digest64;
    uint64_t resident_bytes;
    double stacked_gpu_ms;
    double rv32_stage0_ms;
    double wall_ms;
    int32_t gpu_executed;
    int32_t rv32_stage0_executed;
    uint32_t audit_errors;
    char resolved_backend[64];
    char device_name[128];
} aquarius_exec_stats_v2_t;

typedef struct aquarius_engine_s aquarius_engine_t;

AQUARIUS_API uint32_t aquarius_abi_version(void);
AQUARIUS_API const char* aquarius_version_string(void);
AQUARIUS_API void aquarius_default_job_v2(aquarius_stacked_job_v2_t* out_job, uint32_t n_elements);

AQUARIUS_API void aquarius_build_seeded_payload_v2(
    uint32_t n_elements,
    uint32_t payload_seed,
    uint32_t crt_L,
    uint32_t crt_Kr,
    uint32_t crt_Kphi,
    int32_t use_vessel,
    uint32_t* out_words_u32
);

AQUARIUS_API aquarius_engine_t* aquarius_engine_create(
    const aquarius_config_t* cfg,
    char* err_buf,
    size_t err_cap
);

AQUARIUS_API int32_t aquarius_engine_info(
    aquarius_engine_t* eng,
    aquarius_device_info_t* out_info
);

AQUARIUS_API int32_t aquarius_submit_stacked_v2(
    aquarius_engine_t* eng,
    const aquarius_stacked_job_v2_t* job,
    const uint32_t* packed_input_u32,
    const uint32_t* optional_phase_base_u32,
    uint32_t* output_u32,
    float* optional_geometry_f32,
    aquarius_exec_stats_v2_t* out_stats,
    char* err_buf,
    size_t err_cap
);

/* S03/S07 Application Adapter: Lowers arbitrary-length caller arrays (auto-padding
 * tail to multiple of 32 without altering caller buffers) through Theorem A0/A18(c)
 * eligibility check & common-spine execution, returning exact unpacked outputs. */
AQUARIUS_API int32_t aquarius_accelerate_modular_batch(
    aquarius_engine_t* eng,
    uint32_t count,
    const uint32_t* initial_words_in,
    const uint64_t* packed_disc_in,
    const uint16_t* phase_init12_in,
    uint32_t fib_ticks,
    uint64_t crt_steps,
    uint32_t odd_stride,
    uint16_t* fib_ab_out,
    uint64_t* packed_disc_out,
    uint32_t* gray20_out,
    uint16_t* phase12_out,
    aquarius_exec_stats_v2_t* out_stats,
    char* err_buf,
    size_t err_cap
);

AQUARIUS_API void aquarius_engine_destroy(aquarius_engine_t* eng);

#ifdef __cplusplus
}
#endif

#endif /* AQUARIUS_NATIVE_C_SDK_H */
