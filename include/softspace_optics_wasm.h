#ifndef SOFTSPACE_OPTICS_WASM_H
#define SOFTSPACE_OPTICS_WASM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pure Native Softspace C11 / WASM-SIMD Photorealistic Boundary-Observation Engine.
 * Freestanding-compatible (compiles with -nostdlib to wasm32-simd128 AND natively
 * into libaquarius.dylib / libaquarius.so). Zero GPU offload, zero external textures. */

#define SS_OPT_MAX_ENTITIES 2048
#define SS_OPT_VOL_N        36
#define SS_OPT_VOL_CELLS    (SS_OPT_VOL_N * SS_OPT_VOL_N * SS_OPT_VOL_N) /* 110,592 */
#define SS_OPT_BRICK_N      9
#define SS_OPT_BRICK_CELLS  (SS_OPT_BRICK_N * SS_OPT_BRICK_N * SS_OPT_BRICK_N) /* 1,728 */
#define SS_OPT_CAUSTIC_N    128
#define SS_OPT_CAUSTIC_CELLS (SS_OPT_CAUSTIC_N * SS_OPT_CAUSTIC_N) /* 16,384 */
#define SS_OPT_LAT_N        32
#define SS_OPT_LAT_CELLS    (SS_OPT_LAT_N * SS_OPT_LAT_N) /* 1,024 */

/* Flat 64-float uniform block passed identically from JS/TS or C11 host */
enum {
    SS_U_MODE = 0,          /* 0 = sovereign stillness crystal lens, 1 = 3D physical world */
    SS_U_WIDTH = 1,         /* full viewport pixel width */
    SS_U_HEIGHT = 2,        /* full viewport pixel height */
    SS_U_TIME = 3,          /* continuous simulation time (s) */
    SS_U_YAW = 4,
    SS_U_PITCH = 5,
    SS_U_ZOOM = 6,
    SS_U_COUNT = 7,         /* active parcel count (0 .. SS_OPT_MAX_ENTITIES) */
    SS_U_LAW = 8,           /* 0=harmonic, 1=fluid, 2=wave, 3=membrane, 4=orbital, 5=helix, 6=lattice, 7=dipole, 8=vortex, 9=flock, 10=ballistic, 11=sculpture */
    SS_U_IOR = 9,
    SS_U_METALLIC = 10,
    SS_U_EMISSIVE = 11,
    SS_U_ABS_R = 12,
    SS_U_ABS_G = 13,
    SS_U_ABS_B = 14,
    SS_U_COHERENCE = 15,    /* 0..1 surface coherence / smoothness */
    SS_U_SPLAT_RAD = 16,    /* world-space kernel radius */
    SS_U_HORIZON_RAD = 17,  /* >0 gravitational event horizon + Einstein lensing */
    SS_U_SHELL_VISIBLE = 18,
    SS_U_SHELL_KIND = 19,   /* 0=open, 1=tumbler, 2=goblet, 3=bowl, 4=flask, 5=sphere, 6=torus, 7=horizon */
    SS_U_SHELL_RBASE = 20,
    SS_U_SHELL_RRIM = 21,
    SS_U_SHELL_HEIGHT = 22,
    SS_U_SHELL_BASE = 23,
    SS_U_SHELL_WALL = 24,
    SS_U_SHELL_ANGLE = 25,
    SS_U_SHELL_LIFTY = 26,
    SS_U_PAL0_R = 27,
    SS_U_PAL0_G = 28,
    SS_U_PAL0_B = 29,
    SS_U_PAL1_R = 30,
    SS_U_PAL1_G = 31,
    SS_U_PAL1_B = 32,
    SS_U_PAL2_R = 33,
    SS_U_PAL2_G = 34,
    SS_U_PAL2_B = 35,
    SS_U_HABIT_SYM = 36,
    SS_U_HABIT_RINGS = 37,
    SS_U_HABIT_CHIRAL = 38,
    SS_U_HABIT_SHARP = 39,
    SS_U_HABIT_PHASE = 40,
    SS_U_HABIT_IOR = 41,
    SS_U_VOICE_ACTIVE = 42,
    SS_U_POINTER_ENERGY = 43,
    SS_U_DISPERSION = 44,   /* Cauchy chromatic dispersion strength */
    SS_U_ROUGHNESS = 45,    /* base micro-surface roughness */
    SS_U_UNIFORM_COUNT = 64
};

float *ss_opt_uniforms_ptr(void);
float *ss_opt_entities_ptr(void);   /* 6 * SS_OPT_MAX_ENTITIES: px, py, pz, vx, vy, vz interleaved or SoA */
int32_t *ss_opt_lattice_ptr(void);  /* 2 * SS_OPT_LAT_CELLS: field[1024], mom[1024] */
float *ss_opt_harmonics_ptr(void);  /* 96 floats: amps[32], phases[32], acoustic[32] */
uint8_t *ss_opt_rgba_ptr(uint32_t byte_capacity);

/* Builds the 48^3 C^2 continuous density field, 12^3 N3a active-brick hierarchy,
 * screen-space active bounding box, and 128^2 equal-flux refracted floor caustic map. */
void ss_opt_prepare_scene(void);

/* Queries the N3a screen-space active pixel rectangle [x0, y0, x1, y1] for the prepared frame. */
void ss_opt_active_rect(uint32_t *out_rect4);

/* Raytraces horizontal scanlines [y_start, y_end) of the prepared scene into RGBA8888
 * with TPDF-dithered soft-shouldered ACES filmic tone mapping. Returns active lit pixel count. */
uint32_t ss_opt_render_rows(uint32_t y_start, uint32_t y_end, uint8_t *dst_rgba);

#ifdef __cplusplus
}
#endif

#endif /* SOFTSPACE_OPTICS_WASM_H */
