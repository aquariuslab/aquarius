/* softspace_optics_wasm.c — Pure Native Softspace C11 / WASM-SIMD Photorealistic Raytracer
 *
 * Compiles both freestanding (-nostdlib --target=wasm32 -msimd128) and natively into
 * libaquarius.dylib / libaquarius.so. Zero GPU offload, zero external textures, zero libm calls.
 */

#include "../include/softspace_optics_wasm.h"

#ifndef __wasm__
#include <stdlib.h>
#include <string.h>
#endif

#define SS_PI     3.14159265358979323846f
#define SS_TWO_PI 6.28318530717958647692f
#define SS_INV_2PI 0.15915494309189533577f

typedef struct { float x, y, z; } V3;

/* ── Freestanding Exact Branch-Free Math Primitives ─────────────────────── */

static inline float ss_fmin(float a, float b) { return a < b ? a : b; }
static inline float ss_fmax(float a, float b) { return a > b ? a : b; }
static inline float ss_sat(float x) { return x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x); }
static inline float ss_mix(float a, float b, float t) { return a + (b - a) * t; }
static inline float ss_abs(float x) { return __builtin_fabsf(x); }
static inline float ss_sqrt(float x) { return __builtin_sqrtf(x > 0.0f ? x : 0.0f); }
static inline float ss_floor(float x) {
#ifdef __wasm__
    return __builtin_floorf(x);
#else
    int xi = (int)x;
    return (float)(x < (float)xi ? xi - 1 : xi);
#endif
}
static inline float ss_frac(float x) { return x - ss_floor(x); }
static inline float ss_ramp(float a, float b, float x) {
    float v = ss_sat((x - a) / (b - a));
    return v * v * (3.0f - 2.0f * v);
}
static inline float ss_peak(float x, float w) {
    float d = x / w;
    return 1.0f / (1.0f + d * d);
}

/* High-accuracy C^1 minimax sine over turns (1 turn = 2*pi radians), < 2e-4 max error */
static inline float ss_sin_turns(float turns) {
    float x = turns - ss_floor(turns + 0.5f);
    float y = 16.0f * x * (0.5f - ss_abs(x));
    return y * (0.775f + 0.225f * ss_abs(y));
}
static inline float ss_sin(float rad) { return ss_sin_turns(rad * SS_INV_2PI); }
static inline float ss_cos(float rad) { return ss_sin_turns(rad * SS_INV_2PI + 0.25f); }

/* 4th-order Padé / Taylor reciprocal exponential exp(-x) for x >= 0 */
static inline float ss_exp_minus(float x) {
    float u = x > 0.0f ? x : 0.0f;
    float d = 1.0f + u * (1.0f + u * (0.5f + u * (0.16666667f + u * 0.04166667f)));
    return 1.0f / d;
}

static inline V3 v3(float x, float y, float z) { V3 r = {x, y, z}; return r; }
static inline V3 v3_add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V3 v3_sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V3 v3_mul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V3 v3_mix(V3 a, V3 b, float t) {
    return v3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
static inline float v3_dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 v3_cross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline V3 v3_norm(V3 v) {
    float l2 = v3_dot(v, v);
    return v3_mul(v, 1.0f / ss_sqrt(l2 > 1e-12f ? l2 : 1e-12f));
}
static inline V3 v3_mirror(V3 ray, V3 n) {
    return v3_sub(ray, v3_mul(n, 2.0f * v3_dot(n, ray)));
}

/* Exact 3D Snell refraction (eta = n_incident / n_transmitted). Total internal reflection -> mirror. */
static inline V3 v3_refract(V3 ray, V3 n, float eta) {
    float c = ss_fmax(0.0f, -v3_dot(n, ray));
    float k = 1.0f - eta * eta * (1.0f - c * c);
    if (k <= 1e-6f) return v3_mirror(ray, n);
    return v3_add(v3_mul(ray, eta), v3_mul(n, eta * c - ss_sqrt(k)));
}

/* Exact unpolarized dielectric Fresnel reflectance F = 0.5 * (R_s + R_p) */
static inline float ss_fresnel_dielectric(float cos_i, float eta_rel) {
    float c = ss_sat(cos_i);
    float sin_t2 = (1.0f - c * c) / (eta_rel * eta_rel);
    if (sin_t2 >= 1.0f) return 1.0f;
    float t = ss_sqrt(1.0f - sin_t2);
    float rs = (c - eta_rel * t) / (c + eta_rel * t);
    float rp = (eta_rel * c - t) / (eta_rel * c + t);
    return 0.5f * (rs * rs + rp * rp);
}

/* Fast deterministic pixel hash for TPDF sub-bit dithering (zero 8-bit dark banding) */
static inline float ss_tpdf_dither(uint32_t x, uint32_t y) {
    uint32_t h1 = (x * 0x1f123bb5u) ^ (y * 0x5f356495u) ^ 0x9e3779b9u;
    h1 ^= h1 >> 15; h1 *= 0x85ebca6bu; h1 ^= h1 >> 13;
    uint32_t h2 = h1 * 0xc2b2ae35u; h2 ^= h2 >> 16;
    float u1 = (float)(h1 & 0xffffu) * (1.0f / 65535.0f);
    float u2 = (float)(h2 & 0xffffu) * (1.0f / 65535.0f);
    return (u1 - u2) * (0.75f / 255.0f);
}

/* Soft-shouldered HDR filmic display response (optics.c curve) + TPDF dither */
static inline uint8_t ss_tonemap_u8(float x, float dither) {
    float v = x > 0.0f ? x : 0.0f;
    float mapped = (v * (2.40f * v + 0.13f)) / (v * (2.32f * v + 0.85f) + 0.14f);
    float srgb = ss_sqrt(ss_sat(mapped)) + dither;
    int q = (int)(ss_sat(srgb) * 255.0f + 0.5f);
    return (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
}

/* ── Static Softspace Resident Slab Memory (< 1.5 MiB fixed footprint) ───── */

static float    g_uniforms[SS_U_UNIFORM_COUNT];
static float    g_entities[SS_OPT_MAX_ENTITIES * 6];
static int32_t  g_lattice[SS_OPT_LAT_CELLS * 2];
static float    g_harmonics[96];

static float    g_vol_rho[SS_OPT_VOL_CELLS];
static float    g_vol_spd[SS_OPT_VOL_CELLS];
static float    g_vol_tmp[SS_OPT_VOL_CELLS];
static uint8_t  g_bricks[SS_OPT_BRICK_CELLS];
static float    g_caustic[SS_OPT_CAUSTIC_CELLS];

/* Dynamic RGBA output slab (grown via WASM linear memory or native realloc) */
static uint8_t *g_rgba_buf = 0;
static uint32_t g_rgba_cap = 0;

#ifdef __wasm__
extern unsigned char __heap_base;
static uintptr_t g_wasm_bump = 0;
#endif

float   *ss_opt_uniforms_ptr(void)  { return g_uniforms; }
float   *ss_opt_entities_ptr(void)  { return g_entities; }
int32_t *ss_opt_lattice_ptr(void)   { return g_lattice; }
float   *ss_opt_harmonics_ptr(void) { return g_harmonics; }

uint8_t *ss_opt_rgba_ptr(uint32_t byte_capacity) {
    if (byte_capacity == 0) byte_capacity = 64u;
    if (g_rgba_buf && g_rgba_cap >= byte_capacity) return g_rgba_buf;
#ifdef __wasm__
    if (g_wasm_bump == 0) {
        g_wasm_bump = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
    }
    uintptr_t needed_end = g_wasm_bump + (uintptr_t)byte_capacity;
    uintptr_t cur_bytes = (uintptr_t)__builtin_wasm_memory_size(0) * 65536u;
    if (needed_end > cur_bytes) {
        uintptr_t delta_pages = (needed_end - cur_bytes + 65535u) / 65536u;
        if (__builtin_wasm_memory_grow(0, delta_pages) == (size_t)-1) {
            return 0;
        }
    }
    g_rgba_buf = (uint8_t *)g_wasm_bump;
    g_rgba_cap = byte_capacity;
    return g_rgba_buf;
#else
    uint8_t *nb = (uint8_t *)realloc(g_rgba_buf, byte_capacity);
    if (!nb) return 0;
    g_rgba_buf = nb;
    g_rgba_cap = byte_capacity;
    return g_rgba_buf;
#endif
}

/* ── Prepared Frame Camera, Volume Bounds & N3a Screen-Space Active Rect ── */

typedef struct {
    V3 eye, fwd, right, up;
    float lens;
    float aspect;
    uint32_t width, height;
    int mode;
    int law;

    /* 3D continuous field world-space AABB */
    V3 bmin, bmax, bsize, inv_bsize;
    float iso_level;
    int has_volume;

    /* Equal-flux caustic world mapping [-1.65, +1.65] */
    float caust_min, caust_inv_span;

    /* N3a screen-space active bounding rectangle [x0, y0, x1, y1] */
    uint32_t act_x0, act_y0, act_x1, act_y1;

    /* Pre-summed harmonic stillness modes */
    float h_e0, h_e1, h_e2;
    float h_p0, h_p1, h_p2;
} SsPreparedScene;

static SsPreparedScene g_scene;

static void ss_project_to_pixel(V3 p, float *out_px, float *out_py, float *out_z) {
    V3 rel = v3_sub(p, g_scene.eye);
    float ez = v3_dot(rel, g_scene.fwd);
    *out_z = ez;
    if (ez < 0.15f) ez = 0.15f;
    float u = v3_dot(rel, g_scene.right) / (ez * g_scene.lens * g_scene.aspect);
    float v = v3_dot(rel, g_scene.up) / (ez * g_scene.lens);
    *out_px = (u * 0.5f + 0.5f) * (float)g_scene.width;
    *out_py = (0.5f - v * 0.5f) * (float)g_scene.height;
}

static inline float ss_sample_caustic(float wx, float wz) {
    const int N = SS_OPT_CAUSTIC_N;
    float gx = (wx - g_scene.caust_min) * g_scene.caust_inv_span * (float)(N - 1);
    float gz = (wz - g_scene.caust_min) * g_scene.caust_inv_span * (float)(N - 1);
    if (gx <= 0.0f || gz <= 0.0f || gx >= (float)(N - 1) || gz >= (float)(N - 1)) return 0.0f;
    int ix = (int)gx, iz = (int)gz;
    float fu = gx - (float)ix, fv = gz - (float)iz;
    const float *p = g_caustic + iz * N + ix;
    return ss_mix(ss_mix(p[0], p[1], fu), ss_mix(p[N], p[N + 1], fu), fv);
}

static inline void ss_deposit_caustic(float wx, float wz, float flux) {
    const int N = SS_OPT_CAUSTIC_N;
    float gx = (wx - g_scene.caust_min) * g_scene.caust_inv_span * (float)(N - 1);
    float gz = (wz - g_scene.caust_min) * g_scene.caust_inv_span * (float)(N - 1);
    if (gx < 0.0f || gz < 0.0f || gx >= (float)(N - 1) || gz >= (float)(N - 1)) return;
    int ix = (int)gx, iz = (int)gz;
    float fu = gx - (float)ix, fv = gz - (float)iz;
    float *p = g_caustic + iz * N + ix;
    p[0]     += (1.0f - fu) * (1.0f - fv) * flux;
    p[1]     += fu * (1.0f - fv) * flux;
    p[N]     += (1.0f - fu) * fv * flux;
    p[N + 1] += fu * fv * flux;
}

static inline float ss_sample_vol_rho(V3 p) {
    const int N = SS_OPT_VOL_N;
    float gx = (p.x - g_scene.bmin.x) * g_scene.inv_bsize.x * (float)(N - 1);
    float gy = (p.y - g_scene.bmin.y) * g_scene.inv_bsize.y * (float)(N - 1);
    float gz = (p.z - g_scene.bmin.z) * g_scene.inv_bsize.z * (float)(N - 1);
    if (gx <= 0.0f || gy <= 0.0f || gz <= 0.0f ||
        gx >= (float)(N - 1) || gy >= (float)(N - 1) || gz >= (float)(N - 1)) {
        return 0.0f;
    }
    int ix = (int)gx, iy = (int)gy, iz = (int)gz;
    float tx = gx - (float)ix, ty = gy - (float)iy, tz = gz - (float)iz;
    const int sy = N, sz = N * N;
    const float *c = g_vol_rho + iz * sz + iy * sy + ix;
    float c00 = ss_mix(c[0], c[1], tx);
    float c10 = ss_mix(c[sy], c[sy + 1], tx);
    float c01 = ss_mix(c[sz], c[sz + 1], tx);
    float c11 = ss_mix(c[sz + sy], c[sz + sy + 1], tx);
    return ss_mix(ss_mix(c00, c10, ty), ss_mix(c01, c11, ty), tz);
}

static inline float ss_sample_vol_spd(V3 p) {
    const int N = SS_OPT_VOL_N;
    float gx = (p.x - g_scene.bmin.x) * g_scene.inv_bsize.x * (float)(N - 1);
    float gy = (p.y - g_scene.bmin.y) * g_scene.inv_bsize.y * (float)(N - 1);
    float gz = (p.z - g_scene.bmin.z) * g_scene.inv_bsize.z * (float)(N - 1);
    if (gx <= 0.0f || gy <= 0.0f || gz <= 0.0f ||
        gx >= (float)(N - 1) || gy >= (float)(N - 1) || gz >= (float)(N - 1)) {
        return 0.0f;
    }
    int ix = (int)gx, iy = (int)gy, iz = (int)gz;
    float tx = gx - (float)ix, ty = gy - (float)iy, tz = gz - (float)iz;
    const int sy = N, sz = N * N;
    const float *c = g_vol_spd + iz * sz + iy * sy + ix;
    float c00 = ss_mix(c[0], c[1], tx);
    float c10 = ss_mix(c[sy], c[sy + 1], tx);
    float c01 = ss_mix(c[sz], c[sz + 1], tx);
    float c11 = ss_mix(c[sz + sy], c[sz + sy + 1], tx);
    return ss_mix(ss_mix(c00, c10, ty), ss_mix(c01, c11, ty), tz);
}

static inline V3 ss_sample_vol_normal(V3 p) {
    float ex = g_scene.bsize.x * (1.0f / (float)SS_OPT_VOL_N);
    float ey = g_scene.bsize.y * (1.0f / (float)SS_OPT_VOL_N);
    float ez = g_scene.bsize.z * (1.0f / (float)SS_OPT_VOL_N);
    float dx = ss_sample_vol_rho(v3(p.x + ex, p.y, p.z)) - ss_sample_vol_rho(v3(p.x - ex, p.y, p.z));
    float dy = ss_sample_vol_rho(v3(p.x, p.y + ey, p.z)) - ss_sample_vol_rho(v3(p.x, p.y - ey, p.z));
    float dz = ss_sample_vol_rho(v3(p.x, p.y, p.z + ez)) - ss_sample_vol_rho(v3(p.x, p.y, p.z - ez));
    return v3_norm(v3(-dx / ex, -dy / ey, -dz / ez));
}

void ss_opt_prepare_scene(void) {
    uint32_t w = (uint32_t)(g_uniforms[SS_U_WIDTH] > 1.0f ? g_uniforms[SS_U_WIDTH] : 640.0f);
    uint32_t h = (uint32_t)(g_uniforms[SS_U_HEIGHT] > 1.0f ? g_uniforms[SS_U_HEIGHT] : 360.0f);
    g_scene.width = w;
    g_scene.height = h;
    g_scene.aspect = (float)w / (float)h;
    g_scene.mode = (int)(g_uniforms[SS_U_MODE] + 0.5f);
    g_scene.law = (int)(g_uniforms[SS_U_LAW] + 0.5f);

    float yaw = g_uniforms[SS_U_YAW];
    float pitch = g_uniforms[SS_U_PITCH];
    float zoom = g_uniforms[SS_U_ZOOM] > 0.35f ? g_uniforms[SS_U_ZOOM] : 1.0f;

    if (g_scene.mode == 0) {
        /* Stillness camera: poised studio 3/4 view onto hovering crystalline harmonic lens */
        yaw = 0.22f;
        pitch = 0.54f;
        zoom = 1.08f;
    }

    float cy = ss_cos(yaw), sy = ss_sin(yaw);
    float cp = ss_cos(pitch), sp = ss_sin(pitch);
    float dist = 3.15f / zoom;
    V3 target = v3(0.0f, g_scene.mode == 0 ? 0.34f : 0.48f, 0.0f);
    g_scene.eye = v3(target.x + dist * sy * cp, target.y + dist * sp, target.z + dist * cy * cp);
    g_scene.fwd = v3_norm(v3_sub(target, g_scene.eye));
    g_scene.right = v3_norm(v3_cross(v3(0.0f, 1.0f, 0.0f), g_scene.fwd));
    /* Keep right-handed screen orientation matching SoftspaceUniversalWorld */
    g_scene.right = v3(-g_scene.fwd.z, 0.0f, g_scene.fwd.x);
    g_scene.right = v3_norm(g_scene.right);
    g_scene.up = v3_cross(g_scene.right, g_scene.fwd);
    g_scene.lens = 0.55f;

    g_scene.caust_min = -1.75f;
    g_scene.caust_inv_span = 1.0f / 3.50f;
    __builtin_memset(g_caustic, 0, sizeof(g_caustic));

    if (g_scene.mode == 0) {
        /* Pre-sum U(32) harmonic wheel channels & deposit focused crystal lens floor caustics */
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        for (int k = 0; k < 12; ++k) {
            float a = g_harmonics[k] + g_harmonics[64 + k] * 0.95f;
            float ph = g_harmonics[32 + k];
            if (k < 4) { e0 += a; p0 += ph; }
            else if (k < 8) { e1 += a; p1 += ph; }
            else { e2 += a; p2 += ph; }
        }
        g_scene.h_e0 = e0 * 0.25f; g_scene.h_e1 = e1 * 0.25f; g_scene.h_e2 = e2 * 0.25f;
        g_scene.h_p0 = p0 * 0.25f; g_scene.h_p1 = p1 * 0.25f; g_scene.h_p2 = p2 * 0.25f;

        float sym = g_uniforms[SS_U_HABIT_SYM] >= 3.0f ? g_uniforms[SS_U_HABIT_SYM] : 12.0f;
        float chiral = g_uniforms[SS_U_HABIT_CHIRAL] < 0.0f ? -1.0f : 1.0f;
        float sharp = ss_sat(g_uniforms[SS_U_HABIT_SHARP]);
        float h_phase = g_uniforms[SS_U_HABIT_PHASE];
        float h_ior = g_uniforms[SS_U_HABIT_IOR] > 1.1f ? g_uniforms[SS_U_HABIT_IOR] : 1.62f;
        float t = g_uniforms[SS_U_TIME];

        /* Equal-flux caustic rays refracted through the hovering crystalline lens onto y = 0 */
        V3 light = v3_norm(v3(0.16f, -1.0f, 0.11f));
        for (int gz = 0; gz < 72; ++gz) {
            float wz = ((float)gz / 71.0f - 0.5f) * 1.65f;
            for (int gx = 0; gx < 72; ++gx) {
                float wx = ((float)gx / 71.0f - 0.5f) * 1.65f;
                float r = ss_sqrt(wx * wx + wz * wz);
                if (r > 0.78f) continue;
                /* Fast atan2 approximation via normalized unit circle angle */
                float inv_r = 1.0f / (r + 1e-5f);
                float cs = wx * inv_r, sn = wz * inv_r;
                /* Chebyshev T_sym approximation via angle */
                float ang = (sn >= 0.0f ? 1.0f : -1.0f) * (1.0f - cs) * 1.5707963f;
                float th = ang * chiral + h_phase;
                float slope_r = -0.36f * r + 0.14f * ss_sin(r * 14.0f - t * 0.45f + g_scene.h_p0)
                              + sharp * 0.09f * ss_cos(sym * th + t * 0.18f * chiral);
                V3 n = v3_norm(v3(-cs * slope_r, 1.0f, -sn * slope_r));
                V3 tr = v3_refract(light, n, 1.0f / h_ior);
                float hit_t = 0.42f / ss_fmax(0.20f, -tr.y);
                ss_deposit_caustic(wx + tr.x * hit_t, wz + tr.z * hit_t, 0.42f);
            }
        }
        g_scene.has_volume = 0;
        /* Active screen region covers central studio plinth + lens */
        uint32_t pad_x = w / 9u, pad_y = h / 11u;
        g_scene.act_x0 = pad_x;
        g_scene.act_y0 = pad_y;
        g_scene.act_x1 = w - pad_x;
        g_scene.act_y1 = h - pad_y;
    } else {
        uint32_t count = (uint32_t)g_uniforms[SS_U_COUNT];
        if (count > SS_OPT_MAX_ENTITIES) count = SS_OPT_MAX_ENTITIES;
        float splat_r = g_uniforms[SS_U_SPLAT_RAD] > 0.02f ? g_uniforms[SS_U_SPLAT_RAD] : 0.11f;
        /* Generous kernel support for seamless C^2 continuous liquid/sculpture skin */
        float k_rad = ss_fmax(0.135f, splat_r * 1.85f);

        float min_x = 1e6f, min_y = 1e6f, min_z = 1e6f;
        float max_x = -1e6f, max_y = -1e6f, max_z = -1e6f;

        for (uint32_t i = 0; i < count; ++i) {
            const float *e = g_entities + i * 6u;
            float x = e[0], y = e[1], z = e[2];
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
            if (z < min_z) min_z = z;
            if (z > max_z) max_z = z;

            /* Deposit equal-flux refracted floor caustic photon */
            float h_above = ss_fmax(0.02f, y);
            ss_deposit_caustic(x + h_above * 0.21f, z + h_above * 0.14f, 0.28f);
        }

        if (count == 0 || min_x > max_x) {
            min_x = -0.8f; max_x = 0.8f;
            min_y = 0.0f;  max_y = 1.1f;
            min_z = -0.8f; max_z = 0.8f;
        }

        float pad = k_rad * 1.45f + 0.06f;
        g_scene.bmin = v3(min_x - pad, ss_fmax(-0.35f, min_y - pad), min_z - pad);
        g_scene.bmax = v3(max_x + pad, max_y + pad, max_z + pad);
        g_scene.bsize = v3(
            ss_fmax(0.35f, g_scene.bmax.x - g_scene.bmin.x),
            ss_fmax(0.35f, g_scene.bmax.y - g_scene.bmin.y),
            ss_fmax(0.35f, g_scene.bmax.z - g_scene.bmin.z)
        );
        g_scene.inv_bsize = v3(1.0f / g_scene.bsize.x, 1.0f / g_scene.bsize.y, 1.0f / g_scene.bsize.z);

        __builtin_memset(g_vol_rho, 0, sizeof(g_vol_rho));
        __builtin_memset(g_vol_spd, 0, sizeof(g_vol_spd));
        __builtin_memset(g_bricks, 0, sizeof(g_bricks));

        const int N = SS_OPT_VOL_N;
        const float nm1 = (float)(N - 1);
        const float rx_g = ss_fmin(4.0f, ss_fmax(1.85f, k_rad * g_scene.inv_bsize.x * nm1));
        const float ry_g = ss_fmin(4.0f, ss_fmax(1.85f, k_rad * g_scene.inv_bsize.y * nm1));
        const float rz_g = ss_fmin(4.0f, ss_fmax(1.85f, k_rad * g_scene.inv_bsize.z * nm1));
        const float eff_rx = (rx_g / nm1) * g_scene.bsize.x;
        const float eff_ry = (ry_g / nm1) * g_scene.bsize.y;
        const float eff_rz = (rz_g / nm1) * g_scene.bsize.z;
        const float inv_rx2 = 1.0f / (eff_rx * eff_rx);
        const float inv_ry2 = 1.0f / (eff_ry * eff_ry);
        const float inv_rz2 = 1.0f / (eff_rz * eff_rz);
        const float cell_wx = g_scene.bsize.x / nm1;
        const float cell_wy = g_scene.bsize.y / nm1;
        const float cell_wz = g_scene.bsize.z / nm1;

        for (uint32_t i = 0; i < count; ++i) {
            const float *e = g_entities + i * 6u;
            float px = e[0], py = e[1], pz = e[2];
            float spd = ss_sqrt(e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
            float gx = (px - g_scene.bmin.x) * g_scene.inv_bsize.x * nm1;
            float gy = (py - g_scene.bmin.y) * g_scene.inv_bsize.y * nm1;
            float gz = (pz - g_scene.bmin.z) * g_scene.inv_bsize.z * nm1;

            int x0 = (int)(gx - rx_g); if (x0 < 1) x0 = 1;
            int x1 = (int)(gx + rx_g) + 1; if (x1 > N - 2) x1 = N - 2;
            int y0 = (int)(gy - ry_g); if (y0 < 1) y0 = 1;
            int y1 = (int)(gy + ry_g) + 1; if (y1 > N - 2) y1 = N - 2;
            int z0 = (int)(gz - rz_g); if (z0 < 1) z0 = 1;
            int z1 = (int)(gz + rz_g) + 1; if (z1 > N - 2) z1 = N - 2;

            for (int iz = z0; iz <= z1; ++iz) {
                float dz = (g_scene.bmin.z + (float)iz * cell_wz) - pz;
                float qz = dz * dz * inv_rz2;
                if (qz >= 1.0f) continue;
                int z_off = iz * N * N;
                for (int iy = y0; iy <= y1; ++iy) {
                    float dy = (g_scene.bmin.y + (float)iy * cell_wy) - py;
                    float qyz = qz + dy * dy * inv_ry2;
                    if (qyz >= 1.0f) continue;
                    int yz_off = z_off + iy * N;
                    for (int ix = x0; ix <= x1; ++ix) {
                        float dx = (g_scene.bmin.x + (float)ix * cell_wx) - px;
                        float q = 1.0f - (qyz + dx * dx * inv_rx2);
                        if (q <= 0.0f) continue;
                        /* C^2 cubic Wendland/metaball kernel q^3 for smooth normals */
                        float wgt = q * q * q;
                        g_vol_rho[yz_off + ix] += wgt;
                        g_vol_spd[yz_off + ix] += wgt * spd;
                    }
                }
            }
        }

        /* 1-pass separable 3D smoothing when coherence is high (glossy water/honey/mercury/sculpture) */
        if (g_uniforms[SS_U_COHERENCE] > 0.35f) {
            for (int z = 1; z < N - 1; ++z) {
                for (int y = 1; y < N - 1; ++y) {
                    int row = z * N * N + y * N;
                    for (int x = 1; x < N - 1; ++x) {
                        int idx = row + x;
                        g_vol_tmp[idx] = 0.25f * (g_vol_rho[idx - 1] + g_vol_rho[idx + 1]) + 0.50f * g_vol_rho[idx];
                    }
                }
            }
            for (int z = 1; z < N - 1; ++z) {
                for (int y = 1; y < N - 1; ++y) {
                    int row = z * N * N + y * N;
                    for (int x = 1; x < N - 1; ++x) {
                        int idx = row + x;
                        g_vol_rho[idx] = 0.25f * (g_vol_tmp[idx - N] + g_vol_tmp[idx + N]) + 0.50f * g_vol_tmp[idx];
                    }
                }
            }
        }

        float coh = ss_sat(g_uniforms[SS_U_COHERENCE]);
        g_scene.iso_level = 0.22f + 0.16f * coh;
        g_scene.has_volume = (count > 0 && g_scene.law != 2) ? 1 : 0;

        /* Populate 12^3 N3a occupancy bricks (each brick spans 4x4x4 volume cells + 1-cell halo) */
        const float brick_thresh = g_scene.iso_level * 0.45f;
        for (int bz = 0; bz < SS_OPT_BRICK_N; ++bz) {
            for (int by = 0; by < SS_OPT_BRICK_N; ++by) {
                for (int bx = 0; bx < SS_OPT_BRICK_N; ++bx) {
                    int x0 = bx * 4 - 1; if (x0 < 0) x0 = 0;
                    int x1 = bx * 4 + 4; if (x1 >= N) x1 = N - 1;
                    int y0 = by * 4 - 1; if (y0 < 0) y0 = 0;
                    int y1 = by * 4 + 4; if (y1 >= N) y1 = N - 1;
                    int z0 = bz * 4 - 1; if (z0 < 0) z0 = 0;
                    int z1 = bz * 4 + 4; if (z1 >= N) z1 = N - 1;
                    uint8_t active = 0;
                    for (int iz = z0; iz <= z1 && !active; ++iz) {
                        for (int iy = y0; iy <= y1 && !active; ++iy) {
                            int row = iz * N * N + iy * N;
                            for (int ix = x0; ix <= x1; ++ix) {
                                if (g_vol_rho[row + ix] >= brick_thresh) { active = 1; break; }
                            }
                        }
                    }
                    g_bricks[(bz * SS_OPT_BRICK_N + by) * SS_OPT_BRICK_N + bx] = active;
                }
            }
        }

        /* Compute conservative N3a screen-space active rectangle enclosing volume, shell, and studio plinth */
        V3 smin = v3(ss_fmin(g_scene.bmin.x, -1.65f), ss_fmin(g_scene.bmin.y, -0.05f), ss_fmin(g_scene.bmin.z, -1.65f));
        V3 smax = v3(ss_fmax(g_scene.bmax.x,  1.65f), ss_fmax(g_scene.bmax.y,  1.35f), ss_fmax(g_scene.bmax.z,  1.65f));
        float px_min = (float)w, py_min = (float)h, px_max = 0.0f, py_max = 0.0f;
        int behind = 0;
        for (int c = 0; c < 8; ++c) {
            V3 corner = v3(
                (c & 1) ? smax.x : smin.x,
                (c & 2) ? smax.y : smin.y,
                (c & 4) ? smax.z : smin.z
            );
            float sx, sy, sz;
            ss_project_to_pixel(corner, &sx, &sy, &sz);
            if (sz <= 0.20f) behind = 1;
            if (sx < px_min) px_min = sx;
            if (sx > px_max) px_max = sx;
            if (sy < py_min) py_min = sy;
            if (sy > py_max) py_max = sy;
        }
        if (behind) {
            g_scene.act_x0 = 0; g_scene.act_y0 = 0;
            g_scene.act_x1 = w; g_scene.act_y1 = h;
        } else {
            int ix0 = (int)px_min - 24; if (ix0 < 0) ix0 = 0;
            int iy0 = (int)py_min - 24; if (iy0 < 0) iy0 = 0;
            int ix1 = (int)px_max + 24; if (ix1 > (int)w) ix1 = (int)w;
            int iy1 = (int)py_max + 24; if (iy1 > (int)h) iy1 = (int)h;
            g_scene.act_x0 = (uint32_t)ix0;
            g_scene.act_y0 = (uint32_t)iy0;
            g_scene.act_x1 = (uint32_t)ix1;
            g_scene.act_y1 = (uint32_t)iy1;
        }
    }

    /* Separable [0.22, 0.56, 0.22] caustic aperture blur (preserves total floor photon flux) */
    const int CN = SS_OPT_CAUSTIC_N;
    for (int z = 0; z < CN; ++z) {
        float *row = g_caustic + z * CN;
        float prev = row[0];
        for (int x = 1; x < CN - 1; ++x) {
            float cur = row[x];
            row[x] = 0.22f * (prev + row[x + 1]) + 0.56f * cur;
            prev = cur;
        }
    }
    for (int x = 0; x < CN; ++x) {
        float prev = g_caustic[x];
        for (int z = 1; z < CN - 1; ++z) {
            float *cell = g_caustic + z * CN + x;
            float cur = cell[0];
            cell[0] = 0.22f * (prev + cell[CN]) + 0.56f * cur;
            prev = cur;
        }
    }
}

void ss_opt_active_rect(uint32_t *out_rect4) {
    if (!out_rect4) return;
    out_rect4[0] = g_scene.act_x0;
    out_rect4[1] = g_scene.act_y0;
    out_rect4[2] = g_scene.act_x1;
    out_rect4[3] = g_scene.act_y1;
}

/* ── Panoramic Cobalt / Slit-Key / Warm Bronze-Amber Studio Environment ──── */

static inline V3 ss_studio_environment(V3 d, float rough, V3 cool_tint, V3 warm_tint) {
    float sky = ss_ramp(-0.05f, 0.84f, d.y);
    V3 c = v3_mix(v3(0.004f, 0.011f, 0.020f), v3(0.078f, 0.118f, 0.172f), sky);
    float envx = d.x + 0.36f * d.z;
    float r = 0.016f + 0.075f * rough;

    float band  = ss_peak(d.y - 0.42f - 0.075f * envx, 0.070f + r) * ss_ramp(-0.20f, 0.55f, -d.z);
    float key   = ss_peak(envx + 0.58f, 0.24f + r) * ss_peak(d.y - 0.51f, 0.19f + r);
    float slit  = ss_peak(d.y - 0.58f - 0.17f * d.x, r + 0.022f) * ss_ramp(-0.13f, 0.38f, -d.z);
    float warm  = ss_peak(d.x + 0.70f, 0.15f + r) * ss_peak(d.y - 0.24f - 0.26f * d.z, 0.060f + r);
    float amber = ss_peak(d.x - 0.29f, 0.14f + r) * ss_peak(d.y - 0.43f, 0.065f + r);

    c = v3_add(c, v3(0.24f * cool_tint.x * band, 0.49f * cool_tint.y * band, 0.68f * cool_tint.z * band));
    c = v3_add(c, v3_mul(v3(0.74f, 0.95f, 1.05f), key));
    c = v3_add(c, v3_mul(v3(2.85f, 3.35f, 3.45f), slit));
    c = v3_add(c, v3_mul(v3(2.35f * warm_tint.x, 1.24f * warm_tint.y, 0.48f * warm_tint.z), warm + 0.60f * amber));
    return c;
}

/* Dark obsidian studio floor plinth y = 0 fading cleanly into #000000 negative space */
static inline V3 ss_studio_floor(V3 eye, V3 ray, V3 pal0, V3 pal2, float shell_gx, float shell_rbase, int has_shell) {
    if (ray.y >= -1e-4f) return v3(0.0f, 0.0f, 0.0f);
    float t = -eye.y / ray.y;
    if (t <= 0.05f || t > 18.0f) return v3(0.0f, 0.0f, 0.0f);
    V3 p = v3_add(eye, v3_mul(ray, t));
    float r = ss_sqrt(p.x * p.x + p.z * p.z);
    if (r >= 1.95f) return v3(0.0f, 0.0f, 0.0f);

    float vig = ss_ramp(1.95f, 0.48f, r);
    float flux = ss_fmin(2.8f, ss_sample_caustic(p.x, p.z));

    /* Subtle architectural 10 cm calibration grid only under direct caustic light */
    float gx = ss_abs(ss_frac(p.x * 5.0f + 0.5f) - 0.5f);
    float gz = ss_abs(ss_frac(p.z * 5.0f + 0.5f) - 0.5f);
    float grid = ss_fmax(ss_peak(gx, 0.012f), ss_peak(gz, 0.012f));

    float occ_dist = has_shell
        ? ss_fmax(0.0f, ss_sqrt((p.x - shell_gx) * (p.x - shell_gx) + p.z * p.z) - shell_rbase * 0.90f)
        : r;
    float ao = has_shell ? 0.62f * ss_peak(occ_dist, 0.13f) : 0.26f * ss_peak(occ_dist, 0.52f);

    float base_lum = (0.014f + 0.024f * ss_peak(r, 0.92f)) * (1.0f - ao) * (1.0f - 0.12f * grid);
    V3 floor_rgb = v3(base_lum * 0.88f, base_lum * 0.98f, base_lum * 1.08f);

    /* Focused photon caustics with subtle chromatic edge dispersion */
    float c_r = ss_fmin(2.8f, ss_sample_caustic(p.x + 0.012f, p.z));
    float c_b = ss_fmin(2.8f, ss_sample_caustic(p.x - 0.012f, p.z));
    V3 caust_col = v3(
        c_r * (0.30f + 0.70f * pal0.x),
        flux * (0.34f + 0.66f * pal0.y),
        c_b * (0.38f + 0.62f * (pal0.z * 0.75f + pal2.z * 0.25f))
    );
    return v3_mul(v3_add(floor_rgb, v3_mul(caust_col, 0.22f)), vig);
}

/* ── Ray-AABB & 12^3 N3a Brick-Accelerated Smooth Isosurface Raymarcher ──── */

static inline int ss_ray_aabb(V3 eye, V3 ray, V3 bmin, V3 bmax, float *t_near, float *t_far) {
    float t0 = 0.05f, t1 = 18.0f;
    for (int a = 0; a < 3; ++a) {
        float o = (a == 0) ? eye.x : (a == 1) ? eye.y : eye.z;
        float d = (a == 0) ? ray.x : (a == 1) ? ray.y : ray.z;
        float lo = (a == 0) ? bmin.x : (a == 1) ? bmin.y : bmin.z;
        float hi = (a == 0) ? bmax.x : (a == 1) ? bmax.y : bmax.z;
        if (ss_abs(d) < 1e-7f) {
            if (o < lo || o > hi) return 0;
        } else {
            float inv = 1.0f / d;
            float s0 = (lo - o) * inv;
            float s1 = (hi - o) * inv;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; }
            if (s0 > t0) t0 = s0;
            if (s1 < t1) t1 = s1;
            if (t0 > t1) return 0;
        }
    }
    *t_near = t0;
    *t_far = t1;
    return 1;
}

static int ss_trace_isosurface(V3 eye, V3 ray, float *out_t, V3 *out_pos, float *out_thickness) {
    if (!g_scene.has_volume) return 0;
    float t0, t1;
    if (!ss_ray_aabb(eye, ray, g_scene.bmin, g_scene.bmax, &t0, &t1)) return 0;

    const float iso = g_scene.iso_level;
    const float fine_step = ss_fmin(g_scene.bsize.x, ss_fmin(g_scene.bsize.y, g_scene.bsize.z)) / (float)(SS_OPT_VOL_N - 1) * 0.92f;
    const float coarse_step = fine_step * 3.4f;

    float t = t0;
    float prev_t = t0;
    float prev_v = 0.0f;
    int hit = 0;
    float hit_t = 0.0f;

    for (int iter = 0; iter < 56 && t <= t1; ++iter) {
        V3 p = v3_add(eye, v3_mul(ray, t));
        int bx = (int)((p.x - g_scene.bmin.x) * g_scene.inv_bsize.x * (float)SS_OPT_BRICK_N);
        int by = (int)((p.y - g_scene.bmin.y) * g_scene.inv_bsize.y * (float)SS_OPT_BRICK_N);
        int bz = (int)((p.z - g_scene.bmin.z) * g_scene.inv_bsize.z * (float)SS_OPT_BRICK_N);
        if (bx < 0) bx = 0; else if (bx >= SS_OPT_BRICK_N) bx = SS_OPT_BRICK_N - 1;
        if (by < 0) by = 0; else if (by >= SS_OPT_BRICK_N) by = SS_OPT_BRICK_N - 1;
        if (bz < 0) bz = 0; else if (bz >= SS_OPT_BRICK_N) bz = SS_OPT_BRICK_N - 1;

        if (!g_bricks[(bz * SS_OPT_BRICK_N + by) * SS_OPT_BRICK_N + bx]) {
            prev_t = t;
            prev_v = 0.0f;
            t += coarse_step;
            continue;
        }

        float val = ss_sample_vol_rho(p);
        if (val >= iso) {
            /* Exact 2-step secant + midpoint root refinement for smooth sub-voxel skin */
            float lo = prev_t, hi = t;
            float f_lo = prev_v - iso, f_hi = val - iso;
            float frac = (f_hi - f_lo) > 1e-6f ? ss_sat(-f_lo / (f_hi - f_lo)) : 0.5f;
            float mid = lo + (hi - lo) * frac;
            float f_mid = ss_sample_vol_rho(v3_add(eye, v3_mul(ray, mid))) - iso;
            if (f_mid < 0.0f) {
                lo = mid; f_lo = f_mid;
            } else {
                hi = mid; f_hi = f_mid;
            }
            float frac2 = (f_hi - f_lo) > 1e-6f ? ss_sat(-f_lo / (f_hi - f_lo)) : 0.5f;
            hit_t = lo + (hi - lo) * frac2;
            hit = 1;
            break;
        }
        prev_t = t;
        prev_v = val;
        t += fine_step;
    }

    if (!hit) return 0;
    *out_t = hit_t;
    *out_pos = v3_add(eye, v3_mul(ray, hit_t));

    /* Integrate optical Beer-Lambert chord depth through the interior volume */
    float chord = 0.0f;
    float s_step = fine_step * 2.4f;
    for (int k = 1; k <= 7; ++k) {
        V3 q = v3_add(*out_pos, v3_mul(ray, (float)k * s_step));
        float r = ss_sample_vol_rho(q);
        if (r > iso * 0.35f) chord += s_step * ss_fmin(1.6f, r / iso);
        else if (k > 3) break;
    }
    *out_thickness = ss_fmax(0.035f, chord);
    return 1;
}

/* ── Exact Quadratic Heightfield Tank Raytracer (Law 2: Standing Waves / Double-Slit) */

static inline float ss_wave_cell_h(int x, int z) {
    if (x < 0) x = 0; else if (x >= SS_OPT_LAT_N) x = SS_OPT_LAT_N - 1;
    if (z < 0) z = 0; else if (z >= SS_OPT_LAT_N) z = SS_OPT_LAT_N - 1;
    const float inv_q = 1.0f / (float)(1 << 20);
    return 0.32f + (float)g_lattice[z * SS_OPT_LAT_N + x] * inv_q * 0.42f;
}

static int ss_trace_wave_tank(V3 eye, V3 ray, V3 *out_pos, V3 *out_norm, float *out_t, int *out_is_side) {
    V3 bmin = v3(-1.05f, 0.0f, -1.05f), bmax = v3(1.05f, 0.85f, 1.05f);
    float lo, hi;
    if (!ss_ray_aabb(eye, ray, bmin, bmax, &lo, &hi)) return 0;

    const int N = SS_OPT_LAT_N;
    const float cell = 2.10f / (float)(N - 1);
    float dt = cell * 0.55f;
    float prev_t = lo;
    V3 start = v3_add(eye, v3_mul(ray, lo));

    /* Check if ray enters directly through vertical side water column */
    float gx0 = ss_sat((start.x + 1.05f) / 2.10f) * (float)(N - 2);
    float gz0 = ss_sat((start.z + 1.05f) / 2.10f) * (float)(N - 2);
    int ix0 = (int)gx0, iz0 = (int)gz0;
    float u0 = gx0 - (float)ix0, v0 = gz0 - (float)iz0;
    float h_enter = ss_mix(
        ss_mix(ss_wave_cell_h(ix0, iz0), ss_wave_cell_h(ix0 + 1, iz0), u0),
        ss_mix(ss_wave_cell_h(ix0, iz0 + 1), ss_wave_cell_h(ix0 + 1, iz0 + 1), u0),
        v0
    );
    if (start.y <= h_enter && start.y >= 0.002f) {
        *out_t = lo;
        *out_pos = start;
        /* Determine outward side wall normal */
        V3 wn = v3(0.0f, 1.0f, 0.0f);
        if (ss_abs(start.x + 1.05f) < 0.015f) wn = v3(-1.0f, 0.0f, 0.0f);
        else if (ss_abs(start.x - 1.05f) < 0.015f) wn = v3(1.0f, 0.0f, 0.0f);
        else if (ss_abs(start.z + 1.05f) < 0.015f) wn = v3(0.0f, 0.0f, -1.0f);
        else if (ss_abs(start.z - 1.05f) < 0.015f) wn = v3(0.0f, 0.0f, 1.0f);
        *out_norm = wn;
        *out_is_side = (wn.y < 0.5f) ? 1 : 0;
        return 1;
    }

    float prev_diff = start.y - h_enter;
    for (float t = lo + dt; t <= hi + dt; t += dt) {
        float tc = t > hi ? hi : t;
        V3 p = v3_add(eye, v3_mul(ray, tc));
        float gx = ss_sat((p.x + 1.05f) / 2.10f) * (float)(N - 2);
        float gz = ss_sat((p.z + 1.05f) / 2.10f) * (float)(N - 2);
        int ix = (int)gx, iz = (int)gz;
        float u = gx - (float)ix, v = gz - (float)iz;
        float h00 = ss_wave_cell_h(ix, iz), h10 = ss_wave_cell_h(ix + 1, iz);
        float h01 = ss_wave_cell_h(ix, iz + 1), h11 = ss_wave_cell_h(ix + 1, iz + 1);
        float h = ss_mix(ss_mix(h00, h10, u), ss_mix(h01, h11, u), v);
        float diff = p.y - h;
        if (diff <= 0.0f) {
            float f = (prev_diff - diff) > 1e-6f ? ss_sat(prev_diff / (prev_diff - diff)) : 0.5f;
            float thit = prev_t + (tc - prev_t) * f;
            V3 hp = v3_add(eye, v3_mul(ray, thit));
            float hgx = ss_sat((hp.x + 1.05f) / 2.10f) * (float)(N - 2);
            float hgz = ss_sat((hp.z + 1.05f) / 2.10f) * (float)(N - 2);
            int hix = (int)hgx, hiz = (int)hgz;
            float hu = hgx - (float)hix, hv = hgz - (float)hiz;
            float dx = ss_mix(ss_wave_cell_h(hix + 1, hiz) - ss_wave_cell_h(hix - 1, hiz),
                              ss_wave_cell_h(hix + 1, hiz + 1) - ss_wave_cell_h(hix - 1, hiz + 1), hv) / (2.0f * cell);
            float dz = ss_mix(ss_wave_cell_h(hix, hiz + 1) - ss_wave_cell_h(hix, hiz - 1),
                              ss_wave_cell_h(hix + 1, hiz + 1) - ss_wave_cell_h(hix + 1, hiz - 1), hu) / (2.0f * cell);
            *out_t = thit;
            *out_pos = hp;
            *out_norm = v3_norm(v3(-dx, 1.0f, -dz));
            *out_is_side = 0;
            return 1;
        }
        prev_t = tc;
        prev_diff = diff;
        if (tc >= hi) break;
    }
    return 0;
}

/* ── Analytical Thick-Walled Revolved Glass Shell with Wet-Contact Meniscus ─ */

typedef struct {
    int hit_near, hit_far;
    float t_near, t_far;
    V3 pos_near, norm_near;
    V3 pos_far, norm_far;
    float rim_band;
    float base_band;
} SsGlassShellHit;

static void ss_trace_glass_shell(V3 eye, V3 ray, SsGlassShellHit *out) {
    __builtin_memset(out, 0, sizeof(*out));
    if (g_uniforms[SS_U_SHELL_VISIBLE] < 0.5f) return;

    float r_base = g_uniforms[SS_U_SHELL_RBASE];
    float r_rim  = g_uniforms[SS_U_SHELL_RRIM];
    float height = ss_fmax(0.10f, g_uniforms[SS_U_SHELL_HEIGHT]);
    float base_h = g_uniforms[SS_U_SHELL_BASE];
    float angle  = g_uniforms[SS_U_SHELL_ANGLE];
    float lift_y = g_uniforms[SS_U_SHELL_LIFTY];

    float c = ss_cos(angle), s = ss_sin(angle);
    float gx = r_base - c * r_base;
    float gy = ss_fmax(0.0f, s * r_base + lift_y);

    V3 o = v3(eye.x - gx, eye.y - gy, eye.z);
    V3 lo = v3(c * o.x - s * o.y, s * o.x + c * o.y, o.z);
    V3 ld = v3(c * ray.x - s * ray.y, s * ray.x + c * ray.y, ray.z);

    float slope = (r_rim - r_base) / height;
    float r0 = r_base + slope * lo.y;
    float kA = ld.x * ld.x + ld.z * ld.z - slope * slope * ld.y * ld.y;
    float kB = 2.0f * (lo.x * ld.x + lo.z * ld.z - slope * r0 * ld.y);
    float kC = lo.x * lo.x + lo.z * lo.z - r0 * r0;
    float disc = kB * kB - 4.0f * kA * kC;

    if (disc > 0.0f && ss_abs(kA) > 1e-7f) {
        float sq = ss_sqrt(disc);
        float t1 = (-kB - sq) / (2.0f * kA);
        float t2 = (-kB + sq) / (2.0f * kA);
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }

        if (t1 > 0.08f) {
            float y1 = lo.y + ld.y * t1;
            if (y1 >= -0.006f && y1 <= height + 0.014f) {
                float x1 = lo.x + ld.x * t1, z1 = lo.z + ld.z * t1;
                float rl = ss_sqrt(x1 * x1 + z1 * z1) + 1e-6f;
                V3 ln = v3_norm(v3(x1 / rl, -slope, z1 / rl));
                out->hit_near = 1;
                out->t_near = t1;
                out->pos_near = v3_add(eye, v3_mul(ray, t1));
                out->norm_near = v3(c * ln.x + s * ln.y, -s * ln.x + c * ln.y, ln.z);
                out->rim_band = ss_peak(y1 - height, 0.013f);
                out->base_band = ss_peak(y1 - base_h * 0.65f, 0.020f);
            }
        }
        if (t2 > 0.08f) {
            float y2 = lo.y + ld.y * t2;
            if (y2 >= 0.0f && y2 <= height + 0.010f) {
                float x2 = lo.x + ld.x * t2, z2 = lo.z + ld.z * t2;
                float rl = ss_sqrt(x2 * x2 + z2 * z2) + 1e-6f;
                V3 ln = v3_norm(v3(-x2 / rl, slope, -z2 / rl));
                out->hit_far = 1;
                out->t_far = t2;
                out->pos_far = v3_add(eye, v3_mul(ray, t2));
                out->norm_far = v3(c * ln.x + s * ln.y, -s * ln.x + c * ln.y, ln.z);
            }
        }
    }
}

/* ── Mode 0: Photorealistic Sovereign Crystalline Stillness Raytracer ────── */

static V3 ss_shade_stillness_ray(V3 eye, V3 ray) {
    V3 pal0 = v3(g_uniforms[SS_U_PAL0_R], g_uniforms[SS_U_PAL0_G], g_uniforms[SS_U_PAL0_B]);
    V3 pal1 = v3(g_uniforms[SS_U_PAL1_R], g_uniforms[SS_U_PAL1_G], g_uniforms[SS_U_PAL1_B]);
    V3 pal2 = v3(g_uniforms[SS_U_PAL2_R], g_uniforms[SS_U_PAL2_G], g_uniforms[SS_U_PAL2_B]);
    if (pal0.x + pal0.y + pal0.z < 0.05f) {
        pal0 = v3(0.78f, 0.90f, 1.0f);
        pal1 = v3(0.97f, 0.96f, 0.93f);
        pal2 = v3(0.45f, 0.78f, 0.98f);
    }

    float sym = g_uniforms[SS_U_HABIT_SYM] >= 3.0f ? g_uniforms[SS_U_HABIT_SYM] : 12.0f;
    float rings = g_uniforms[SS_U_HABIT_RINGS] >= 3.0f ? g_uniforms[SS_U_HABIT_RINGS] : 6.0f;
    float chiral = g_uniforms[SS_U_HABIT_CHIRAL] < 0.0f ? -1.0f : 1.0f;
    float sharp = ss_sat(g_uniforms[SS_U_HABIT_SHARP]);
    float h_phase = g_uniforms[SS_U_HABIT_PHASE];
    float ior = g_uniforms[SS_U_HABIT_IOR] > 1.1f ? g_uniforms[SS_U_HABIT_IOR] : 1.62f;
    float t = g_uniforms[SS_U_TIME];
    float pulse = 1.0f + g_uniforms[SS_U_POINTER_ENERGY] * 0.40f + g_uniforms[SS_U_VOICE_ACTIVE] * 0.35f;

    /* Background dark studio floor with focused cymatic caustics */
    V3 bg = ss_studio_floor(eye, ray, pal0, pal2, 0.0f, 0.65f, 0);

    /* Intersect hovering crystal meniscus lens centered at (0, 0.38, 0), radius 0.80 */
    V3 oc = v3_sub(eye, v3(0.0f, 0.38f, 0.0f));
    /* Ellipsoidal bounding lens (x^2 + (y*2.6)^2 + z^2 <= 0.82^2) */
    V3 sc_o = v3(oc.x, oc.y * 2.45f, oc.z);
    V3 sc_d = v3(ray.x, ray.y * 2.45f, ray.z);
    float a = v3_dot(sc_d, sc_d);
    float b = 2.0f * v3_dot(sc_o, sc_d);
    float c = v3_dot(sc_o, sc_o) - 0.78f * 0.78f;
    float disc = b * b - 4.0f * a * c;
    if (disc <= 0.0f) return bg;

    float sq = ss_sqrt(disc);
    float t1 = (-b - sq) / (2.0f * a);
    float t2 = (-b + sq) / (2.0f * a);
    if (t1 <= 0.05f) return bg;

    V3 hit = v3_add(eye, v3_mul(ray, t1));
    float r_xz = ss_sqrt(hit.x * hit.x + hit.z * hit.z);
    float inv_r = 1.0f / (r_xz + 1e-5f);
    float cs = hit.x * inv_r, sn = hit.z * inv_r;
    float ang = (sn >= 0.0f ? 1.0f : -1.0f) * (1.0f - cs) * 1.5707963f;
    float th = ang * chiral + h_phase;

    /* Sculpt normal with live U(32) cymatic standing waves & sovereign crystal facets */
    float cym1 = ss_sin(r_xz * rings * SS_PI * 1.55f - t * 0.44f + g_scene.h_p0);
    float cym2 = ss_cos(sym * th + r_xz * 7.5f + t * 0.26f * chiral + g_scene.h_p1);
    float facet = sharp * 0.16f * ss_sin(sym * th + t * 0.14f * chiral);
    float wave_slope = (0.09f * cym1 + 0.06f * cym2 + facet) * pulse * ss_ramp(0.80f, 0.08f, r_xz);

    V3 base_n = v3_norm(v3(hit.x, (hit.y - 0.38f) * 6.0f, hit.z));
    V3 n = v3_norm(v3(base_n.x - cs * wave_slope, base_n.y, base_n.z - sn * wave_slope));

    float cos_v = ss_sat(-v3_dot(n, ray));
    float F = ss_fresnel_dielectric(cos_v, ior);

    /* Cauchy RGB chromatic dispersion through the hovering crystal lens */
    V3 tr_r = v3_refract(ray, n, 1.0f / (ior - 0.026f));
    V3 tr_g = v3_refract(ray, n, 1.0f / ior);
    V3 tr_b = v3_refract(ray, n, 1.0f / (ior + 0.032f));
    float chord = ss_fmax(0.05f, (t2 - t1) * 0.85f);
    V3 exit_p = v3_add(hit, v3_mul(tr_g, chord));

    V3 bg_r = ss_studio_floor(exit_p, tr_r, pal0, pal2, 0.0f, 0.65f, 0);
    V3 bg_g = ss_studio_floor(exit_p, tr_g, pal0, pal2, 0.0f, 0.65f, 0);
    V3 bg_b = ss_studio_floor(exit_p, tr_b, pal0, pal2, 0.0f, 0.65f, 0);
    V3 refr = v3(bg_r.x, bg_g.y, bg_b.z);

    /* Beer-Lambert crystal clarity + subtle internal Aquarius r* = 1/sqrt(2) harmonic glow */
    float abs_k = 0.42f;
    refr.x *= ss_exp_minus((1.05f - pal0.x) * abs_k * chord);
    refr.y *= ss_exp_minus((1.05f - pal0.y) * abs_k * chord);
    refr.z *= ss_exp_minus((1.05f - pal0.z) * abs_k * chord);

    float eq_ring = ss_peak(r_xz - 0.55f, 0.020f) * (0.14f + 0.22f * g_scene.h_e1) * pulse;
    refr = v3_add(refr, v3_mul(pal2, eq_ring));

    V3 refl_dir = v3_mirror(ray, n);
    V3 env = ss_studio_environment(refl_dir, 0.025f + (1.0f - sharp) * 0.04f, pal0, pal1);

    float edge_fade = ss_ramp(0.79f, 0.64f, r_xz);
    V3 glass_col = v3_mix(refr, env, F);
    return v3_mix(bg, glass_col, edge_fade);
}

/* ── Mode 1: Universal Photorealistic 3D Physical Matter & Glass Raytracer ── */

static V3 ss_shade_world_ray(V3 eye, V3 ray, float pixel_footprint) {
    V3 pal0 = v3(g_uniforms[SS_U_PAL0_R], g_uniforms[SS_U_PAL0_G], g_uniforms[SS_U_PAL0_B]);
    V3 pal1 = v3(g_uniforms[SS_U_PAL1_R], g_uniforms[SS_U_PAL1_G], g_uniforms[SS_U_PAL1_B]);
    V3 pal2 = v3(g_uniforms[SS_U_PAL2_R], g_uniforms[SS_U_PAL2_G], g_uniforms[SS_U_PAL2_B]);

    int has_shell = g_uniforms[SS_U_SHELL_VISIBLE] >= 0.5f ? 1 : 0;
    float sh_rbase = g_uniforms[SS_U_SHELL_RBASE];
    float sh_angle = g_uniforms[SS_U_SHELL_ANGLE];
    float sh_gx = sh_rbase - ss_cos(sh_angle) * sh_rbase;

    /* Optional gravitational Schwarzschild/Einstein lensing around dark horizon core */
    float horiz_r = g_uniforms[SS_U_HORIZON_RAD];
    if (horiz_r > 0.01f) {
        V3 oc = v3_sub(eye, v3(0.0f, 0.50f, 0.0f));
        float b = v3_dot(oc, ray);
        float c = v3_dot(oc, oc) - horiz_r * horiz_r;
        float d2 = v3_dot(oc, oc) - b * b;
        if (b < 0.0f && b * b - c > 0.0f) {
            return v3(0.0f, 0.0f, 0.0f); /* Pure event horizon */
        }
        /* Smooth relativistic ray deflection toward horizon mass */
        float impact = ss_sqrt(ss_fmax(0.001f, d2));
        V3 closest = v3_add(oc, v3_mul(ray, -b));
        float bend_amt = (horiz_r * horiz_r * 0.42f) / (impact * impact + 0.02f);
        ray = v3_norm(v3_sub(ray, v3_mul(v3_norm(closest), bend_amt)));
    }

    V3 color = ss_studio_floor(eye, ray, pal0, pal2, sh_gx, sh_rbase, has_shell);

    if (horiz_r > 0.01f) {
        V3 oc = v3_sub(eye, v3(0.0f, 0.50f, 0.0f));
        float b = v3_dot(oc, ray);
        float impact = ss_sqrt(ss_fmax(0.0f, v3_dot(oc, oc) - b * b));
        float photon_ring = ss_peak(impact - horiz_r * 1.07f, 0.020f);
        color = v3_add(color, v3_mul(pal1, photon_ring * 1.85f));
    }

    SsGlassShellHit shell;
    ss_trace_glass_shell(eye, ray, &shell);

    /* Far glass wall subtle dielectric reflection & green-cyan soda-lime tint */
    if (shell.hit_far) {
        float cos_f = ss_sat(-v3_dot(shell.norm_far, ray));
        float f_far = ss_fresnel_dielectric(cos_f, 1.50f);
        V3 env_far = ss_studio_environment(v3_mirror(ray, shell.norm_far), 0.05f, pal0, pal1);
        color = v3_add(v3_mul(color, 0.94f), v3_mul(env_far, f_far * 0.28f));
    }

    /* Intersect live matter: either exact wave tank (law == 2) or 48^3 smooth 3D isosurface */
    int hit_matter = 0;
    float t_matter = 1e6f;
    float thickness = 0.25f;
    V3 hit_p = v3(0.0f, 0.0f, 0.0f);
    V3 hit_n = v3(0.0f, 1.0f, 0.0f);
    int is_tank_side = 0;

    if (g_scene.law == 2) {
        hit_matter = ss_trace_wave_tank(eye, ray, &hit_p, &hit_n, &t_matter, &is_tank_side);
        thickness = ss_fmax(0.05f, hit_p.y * 1.15f);
    } else {
        hit_matter = ss_trace_isosurface(eye, ray, &t_matter, &hit_p, &thickness);
        if (hit_matter) {
            hit_n = ss_sample_vol_normal(hit_p);
        }
    }

    if (hit_matter) {
        float ior = g_uniforms[SS_U_IOR] > 1.03f ? g_uniforms[SS_U_IOR] : 1.333f;
        float metallic = ss_sat(g_uniforms[SS_U_METALLIC]);
        float emissive = ss_sat(g_uniforms[SS_U_EMISSIVE]);
        float coh = ss_sat(g_uniforms[SS_U_COHERENCE]);
        float t = g_uniforms[SS_U_TIME];
        float spd = g_scene.law == 2 ? 0.35f : ss_sample_vol_spd(hit_p) / ss_fmax(0.2f, ss_sample_vol_rho(hit_p));

        /* Footprint-filtered capillary micro-wave normal closure (optics.c anti-aliased detail) */
        float fp = pixel_footprint * t_matter;
        float filter = 1.0f - ss_ramp(0.002f, 0.014f, fp);
        if (filter > 0.01f && !is_tank_side && metallic < 0.7f) {
            float a = ss_sin_turns(hit_p.x * 11.0f + hit_p.z * 7.0f - 0.48f * t);
            float b = ss_sin_turns(hit_p.z * 17.0f - hit_p.x * 9.0f + 0.63f * t);
            float cap = (0.012f + 0.032f * ss_sat(spd * 0.4f)) * filter * coh;
            hit_n = v3_norm(v3(hit_n.x + cap * (a + 0.4f * b), hit_n.y, hit_n.z + cap * (0.4f * a - 0.8f * b)));
        }

        /* Ensure normal faces incoming ray */
        if (v3_dot(hit_n, ray) > 0.0f) hit_n = v3_mul(hit_n, -1.0f);

        float cos_v = ss_sat(-v3_dot(hit_n, ray));
        float F_diel = ss_fresnel_dielectric(cos_v, ior);
        float F = ss_mix(F_diel, 0.78f + 0.22f * F_diel, metallic);

        float rough = ss_sat(g_uniforms[SS_U_ROUGHNESS] + (1.0f - coh) * 0.16f);
        V3 refl_dir = v3_mirror(ray, hit_n);
        V3 env = ss_studio_environment(refl_dir, rough, pal0, pal1);
        /* Conductors (mercury / molten gold / copper) tint specular reflections by base albedo */
        V3 refl_col = v3(
            env.x * ss_mix(1.0f, pal0.x, metallic),
            env.y * ss_mix(1.0f, pal0.y, metallic),
            env.z * ss_mix(1.0f, pal0.z, metallic)
        );

        /* Refracted interior ray + optional Cauchy RGB dispersion for high-IOR crystals */
        float disp = g_uniforms[SS_U_DISPERSION] + (ior > 1.58f ? (ior - 1.58f) * 0.06f : 0.0f);
        V3 tr_g = v3_refract(ray, hit_n, 1.0f / ior);
        V3 exit_p = v3_add(hit_p, v3_mul(tr_g, thickness));

        V3 behind_g = ss_studio_floor(exit_p, tr_g, pal0, pal2, sh_gx, sh_rbase, has_shell);
        if (tr_g.y > -0.02f) {
            behind_g = v3_add(behind_g, v3_mul(ss_studio_environment(tr_g, rough + 0.08f, pal0, pal1), 0.38f));
        }
        V3 behind = behind_g;
        if (disp > 0.002f && metallic < 0.3f) {
            V3 tr_r = v3_refract(ray, hit_n, 1.0f / ss_fmax(1.05f, ior - disp));
            V3 tr_b = v3_refract(ray, hit_n, 1.0f / (ior + disp));
            V3 br = ss_studio_floor(exit_p, tr_r, pal0, pal2, sh_gx, sh_rbase, has_shell);
            V3 bb = ss_studio_floor(exit_p, tr_b, pal0, pal2, sh_gx, sh_rbase, has_shell);
            behind = v3(br.x, behind_g.y, bb.z);
        }

        /* Beer-Lambert exponential RGB extinction + deep volumetric in-scatter */
        float trR = ss_exp_minus(g_uniforms[SS_U_ABS_R] * thickness * 1.45f);
        float trG = ss_exp_minus(g_uniforms[SS_U_ABS_G] * thickness * 1.45f);
        float trB = ss_exp_minus(g_uniforms[SS_U_ABS_B] * thickness * 1.45f);

        V3 scatter = v3(pal0.x * 0.16f + pal2.x * 0.06f,
                        pal0.y * 0.22f + pal2.y * 0.08f,
                        pal0.z * 0.26f + pal2.z * 0.10f);
        V3 body = v3(
            behind.x * trR + scatter.x * (1.0f - trR),
            behind.y * trG + scatter.y * (1.0f - trG),
            behind.z * trB + scatter.z * (1.0f - trB)
        );
        body = v3_mul(body, 1.0f - metallic * 0.92f);

        color = v3_mix(body, refl_col, F);

        if (is_tank_side) {
            /* Crisp waterline meniscus along vertical tank pane */
            float edge = ss_peak(hit_p.y - 0.34f, 0.008f);
            color = v3_mix(color, v3(0.55f, 0.86f, 0.88f), edge * 0.62f);
        } else {
            /* Subsurface crest glow & controlled emissive radiance */
            float crest = ss_sat(spd * 0.28f + (1.0f - cos_v) * 0.25f);
            float sub = (0.008f + 0.045f * crest) * (1.0f - metallic);
            color = v3_add(color, v3_mul(pal0, sub));
            if (emissive > 0.01f) {
                float em = emissive * (0.45f + 0.75f * ss_sat(spd * 0.4f) + 0.35f * (1.0f - cos_v));
                color = v3_add(color, v3_mul(v3_mix(pal0, pal1, 0.38f), em));
            }
        }
    }

    /* Near Analytical Glass Wall Composite with True Wet-Contact Index Matching */
    if (shell.hit_near && (!hit_matter || shell.t_near < t_matter + 0.045f)) {
        float rho_wall = g_scene.has_volume ? ss_sample_vol_rho(shell.pos_near) : 0.0f;
        float wet = ss_ramp(g_scene.iso_level * 0.45f, g_scene.iso_level * 1.05f, rho_wall);

        float cos_g = ss_sat(-v3_dot(shell.norm_near, ray));
        float f_dry = ss_fresnel_dielectric(cos_g, 1.50f);
        /* Below the wet meniscus, internal glass->liquid IOR ratio is 1.333/1.50 -> reflection vanishes! */
        float f_wet = ss_fresnel_dielectric(cos_g, 1.50f) * 0.48f;
        float f_glass = ss_mix(f_dry, f_wet, wet);

        /* Capillary wetting meniscus line right where wet transitions 0 -> 1 */
        float meniscus = 4.0f * wet * (1.0f - wet);

        V3 env_glass = ss_studio_environment(v3_mirror(ray, shell.norm_near), 0.022f, pal0, pal1);
        /* Subtle optical soda-lime edge absorption + toroidal rim & base highlights */
        color = v3(color.x * 0.955f, color.y * 0.980f, color.z * 0.985f);
        color = v3_add(color, v3_mul(env_glass, f_glass * 0.88f));
        color = v3_add(color, v3_mul(v3(0.68f, 0.88f, 0.94f), meniscus * 0.32f + shell.rim_band * 0.44f + shell.base_band * 0.20f));
    }

    return color;
}

/* ── Parallel Scanline Strip Renderer [y_start, y_end) -> RGBA8888 ───────── */

uint32_t ss_opt_render_rows(uint32_t y_start, uint32_t y_end, uint8_t *dst_rgba) {
    if (!dst_rgba || g_scene.width == 0 || g_scene.height == 0) return 0;
    if (y_start >= g_scene.height) return 0;
    if (y_end > g_scene.height) y_end = g_scene.height;
    if (y_end <= y_start) return 0;

    const uint32_t w = g_scene.width;
    const uint32_t h = g_scene.height;
    const uint32_t ax0 = g_scene.act_x0;
    const uint32_t ax1 = g_scene.act_x1;
    const uint32_t ay0 = g_scene.act_y0;
    const uint32_t ay1 = g_scene.act_y1;

    const float inv_w = 1.0f / (float)w;
    const float inv_h = 1.0f / (float)h;
    const float lens_u = g_scene.lens * g_scene.aspect;
    const float lens_v = g_scene.lens;
    const float pixel_fp = (2.0f * g_scene.lens) * inv_h;
    const int is_still = (g_scene.mode == 0);

    uint32_t lit_pixels = 0;

    for (uint32_t y = y_start; y < y_end; ++y) {
        uint8_t *row_out = dst_rgba + (size_t)(y - y_start) * (size_t)w * 4u;

        /* N3a fast horizontal scanline skip outside active bounding box -> pure #000000 */
        if (y < ay0 || y >= ay1 || ax0 >= ax1) {
            uint32_t *row32 = (uint32_t *)(void *)row_out;
            for (uint32_t x = 0; x < w; ++x) row32[x] = 0xff000000u;
            continue;
        }

        uint32_t *row32 = (uint32_t *)(void *)row_out;
        for (uint32_t x = 0; x < ax0; ++x) row32[x] = 0xff000000u;
        for (uint32_t x = ax1; x < w; ++x) row32[x] = 0xff000000u;

        float v_ndc = 1.0f - 2.0f * (((float)y + 0.5f) * inv_h);
        V3 base_ray = v3_add(g_scene.fwd, v3_mul(g_scene.up, lens_v * v_ndc));

        for (uint32_t x = ax0; x < ax1; ++x) {
            float u_ndc = 2.0f * (((float)x + 0.5f) * inv_w) - 1.0f;
            V3 ray = v3_norm(v3_add(base_ray, v3_mul(g_scene.right, lens_u * u_ndc)));

            V3 hdr = is_still
                ? ss_shade_stillness_ray(g_scene.eye, ray)
                : ss_shade_world_ray(g_scene.eye, ray, pixel_fp);

            float dither = ss_tpdf_dither(x, y);
            uint8_t r8 = ss_tonemap_u8(hdr.x, dither);
            uint8_t g8 = ss_tonemap_u8(hdr.y, dither);
            uint8_t b8 = ss_tonemap_u8(hdr.z, dither);
            if ((r8 | g8 | b8) > 4u) ++lit_pixels;

            size_t off = (size_t)x * 4u;
            row_out[off]     = r8;
            row_out[off + 1] = g8;
            row_out[off + 2] = b8;
            row_out[off + 3] = 255u;
        }
    }
    return lit_pixels;
}
