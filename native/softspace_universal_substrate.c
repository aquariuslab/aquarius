/* SPDX-License-Identifier: MIT OR GPL-2.0-only
 * softspace_universal_substrate.c — Form-Agnostic Universal Softspace Engine Implementation
 */
#include "softspace_universal_substrate.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SS_PREFIX = 0x3f000000u, SS_MANTISSA = 0x007fffffu };

static inline uint32_t ss_ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
static inline uint64_t ss_rol64(uint64_t x, unsigned n) { return (x << n) | (x >> (64u - n)); }

static inline uint64_t ss_splitmix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline uint32_t ss_arx_mac32(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t idx, uint32_t key) {
    uint32_t a = m0 ^ (key + 0x9e3779b9u);
    uint32_t b = m1 ^ (idx * 2654435761u + 0x85ebca6bu);
    uint32_t c = m2 ^ ((key ^ idx) * 2246822519u + 0xc2b2ae35u);
    a += b; c = ss_ror32(c ^ a, 13);
    b += c; a = ss_ror32(a ^ b, 7);
    c += a; b = ss_ror32(b ^ c, 17);
    a += b; c = ss_ror32(c ^ a, 11);
    return (a ^ b ^ c) * 0x27d4eb2fu;
}

static inline SsParticle16 ss_pack56(uint64_t bits, uint32_t trit, uint32_t idx, uint32_t key) {
    uint32_t lo = (uint32_t)bits ^ (idx * 2654435761u + 0x9e3779b9u);
    uint32_t hi = ((uint32_t)(bits >> 32) ^ (idx * 2246822519u + 0x85ebca6bu)) & 0xffffffu;
    uint32_t parity = (lo ^ hi ^ (trit * 0x5a5u)) & 0x7ffu;
    uint32_t a = lo & SS_MANTISSA;
    uint32_t b = (lo >> 23) | ((hi & 0x3fffu) << 9);
    uint32_t c = (hi >> 14) | (trit << 10) | (parity << 12);
    SsParticle16 p = {{ SS_PREFIX | a, SS_PREFIX | b, SS_PREFIX | c, ss_arx_mac32(a, b, c, idx, key) }};
    return p;
}

static inline uint64_t ss_extract56(SsParticle16 p, uint32_t idx) {
    uint32_t a = p.w[0] & SS_MANTISSA;
    uint32_t b = p.w[1] & SS_MANTISSA;
    uint32_t c = p.w[2] & SS_MANTISSA;
    uint32_t lo = (a | (b << 23)) ^ (idx * 2654435761u + 0x9e3779b9u);
    uint32_t hi = ((b >> 9) | ((c & 1023u) << 14)) ^ (idx * 2246822519u + 0x85ebca6bu);
    return (uint64_t)lo | ((uint64_t)(hi & 0xffffffu) << 32);
}

static inline int ss_valid56(SsParticle16 p, uint32_t trit, uint32_t idx, uint32_t key) {
    uint32_t a = p.w[0] & SS_MANTISSA;
    uint32_t b = p.w[1] & SS_MANTISSA;
    uint32_t c = p.w[2] & SS_MANTISSA;
    uint32_t lo = a | (b << 23);
    uint32_t hi = (b >> 9) | ((c & 1023u) << 14);
    return ((p.w[0] & ~SS_MANTISSA) == SS_PREFIX)
        && ((p.w[1] & ~SS_MANTISSA) == SS_PREFIX)
        && ((p.w[2] & ~SS_MANTISSA) == SS_PREFIX)
        && (((c >> 10) & 3u) == trit)
        && ((c >> 12) == ((lo ^ hi ^ (trit * 0x5a5u)) & 0x7ffu))
        && (p.w[3] == ss_arx_mac32(a, b, c, idx, key));
}

static inline SsParticle16 ss_xor16(SsParticle16 a, SsParticle16 b) {
    SsParticle16 out;
    for (int i = 0; i < 4; ++i) out.w[i] = a.w[i] ^ b.w[i];
    return out;
}

/* Ordered SipHash-2-4 macrostate accumulator (prevents cross-branch particle splicing) */
typedef struct { uint64_t a, b, c, d, bytes; } SsSipHash;

static inline SsSipHash ss_sip_start(uint32_t key) {
    uint64_t k0 = ((uint64_t)key << 32) | (key ^ 0xa511e9b3u);
    uint64_t k1 = ((uint64_t)(key ^ 0x63d83595u) << 32) | (key * 0x9e3779b9u);
    SsSipHash h = {
        k0 ^ UINT64_C(0x736f6d6570736575),
        k1 ^ UINT64_C(0x646f72616e646f6d),
        k0 ^ UINT64_C(0x6c7967656e657261),
        k1 ^ UINT64_C(0x7465646279746573),
        0
    };
    return h;
}

static inline void ss_sip_round(SsSipHash *h) {
    h->a += h->b; h->b = ss_rol64(h->b, 13) ^ h->a; h->a = ss_rol64(h->a, 32);
    h->c += h->d; h->d = ss_rol64(h->d, 16) ^ h->c;
    h->a += h->d; h->d = ss_rol64(h->d, 21) ^ h->a;
    h->c += h->b; h->b = ss_rol64(h->b, 17) ^ h->c; h->c = ss_rol64(h->c, 32);
}

static inline void ss_sip_word(SsSipHash *h, uint64_t w) {
    h->d ^= w;
    ss_sip_round(h);
    ss_sip_round(h);
    h->a ^= w;
    h->bytes += 8;
}

static inline uint64_t ss_sip_finish(SsSipHash h) {
    ss_sip_word(&h, h.bytes << 56);
    h.c ^= 0xffu;
    for (int i = 0; i < 4; ++i) ss_sip_round(&h);
    return h.a ^ h.b ^ h.c ^ h.d;
}

static inline void ss_sip_particle(SsSipHash *h, SsParticle16 p) {
    ss_sip_word(h, (uint64_t)p.w[0] | ((uint64_t)p.w[1] << 32));
    ss_sip_word(h, (uint64_t)p.w[2] | ((uint64_t)p.w[3] << 32));
}

static inline uint32_t ss_page_key(uint32_t key, uint32_t domain, uint32_t epoch) {
    return ss_arx_mac32(domain, epoch, 0x5641554cu, 0, key);
}

static inline SsSipHash ss_page_hash(const SsPassHVault *v, uint32_t epoch) {
    SsSipHash h = ss_sip_start(v->key);
    ss_sip_word(&h, (uint64_t)v->domain | ((uint64_t)epoch << 32));
    ss_sip_word(&h, (uint64_t)v->nbytes);
    return h;
}

static void ss_make_header(const SsPassHVault *v, uint32_t epoch, uint64_t tag, SsParticle16 h[3]) {
    uint32_t key = ss_page_key(v->key, v->domain, epoch) ^ 0x438461c5u;
    h[0] = ss_pack56((uint64_t)(uint32_t)v->nbytes | ((uint64_t)(v->domain & 0xffffffu) << 32), 2, 0, key);
    h[1] = ss_pack56((uint64_t)(v->domain >> 24) | ((uint64_t)epoch << 8) | ((tag & 0xffffu) << 40), 2, 1, key);
    h[2] = ss_pack56((tag >> 16) | (UINT64_C(1) << 48), 2, 2, key);
}

static inline size_t ss_group_count(size_t n) { return (n / 7u) + ((n % 7u) != 0u); }
static inline int ss_size_valid(size_t n) { return n > 0u && n <= UINT32_MAX && ss_group_count(n) <= SIZE_MAX / 16u; }
static inline int ss_vault_shape(const SsPassHVault *v, size_t n) {
    return v && ss_size_valid(n) && n == v->nbytes && ss_group_count(n) == v->count && v->particles && v->scratch;
}

static inline size_t ss_group_len(size_t n, size_t i) {
    size_t left = n - 7u * i;
    return left < 7u ? left : 7u;
}

static inline uint64_t ss_load7(const uint8_t *p, size_t n) {
    uint64_t x = 0;
    for (size_t i = 0; i < n; ++i) x |= (uint64_t)p[i] << (i * 8u);
    return x;
}

static inline void ss_store7(uint8_t *p, size_t n, uint64_t x) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(x >> (i * 8u));
}

static void ss_materialize(SsPassHVault *v, uint32_t epoch, const uint8_t *data,
                           SsParticle16 *out, SsParticle16 header[3], int as_delta) {
    uint32_t key = ss_page_key(v->key, v->domain, epoch);
    SsSipHash h = ss_page_hash(v, epoch);
    for (size_t i = 0; i < v->count; ++i) {
        SsParticle16 p = ss_pack56(ss_load7(data + 7u * i, ss_group_len(v->nbytes, i)), 0, (uint32_t)i, key);
        ss_sip_particle(&h, p);
        out[i] = as_delta ? ss_xor16(v->particles[i], p) : p;
    }
    ss_make_header(v, epoch, ss_sip_finish(h), header);
    v->traffic.logical_written += v->nbytes;
    v->traffic.carrier_written += (v->count + 3u) * 16u;
    if (as_delta) v->traffic.carrier_read += v->count * 16u;
}

static int ss_authentic(SsPassHVault *v, uint32_t epoch, const SsParticle16 header[3],
                        const SsParticle16 *delta) {
    uint32_t key = ss_page_key(v->key, v->domain, epoch);
    SsSipHash h = ss_page_hash(v, epoch);
    for (size_t i = 0; i < v->count; ++i) {
        SsParticle16 p = delta ? ss_xor16(v->particles[i], delta[i]) : v->particles[i];
        if (!ss_valid56(p, 0, (uint32_t)i, key)) {
            v->traffic.carrier_read += (i + 1u) * 16u * (delta ? 2u : 1u);
            return 0;
        }
        ss_sip_particle(&h, p);
    }
    SsParticle16 expected[3];
    ss_make_header(v, epoch, ss_sip_finish(h), expected);
    v->traffic.carrier_read += v->count * 16u * (delta ? 2u : 1u) + sizeof(expected);
    return memcmp(header, expected, sizeof(expected)) == 0;
}

static void ss_publish_delta(SsPassHVault *v, const SsParticle16 *delta,
                             const SsParticle16 header[3], uint32_t epoch) {
    for (size_t i = 0; i < v->count; ++i) v->particles[i] = ss_xor16(v->particles[i], delta[i]);
    memcpy(v->header, header, sizeof(v->header));
    v->epoch = epoch;
    v->traffic.carrier_read += v->count * 32u + sizeof(v->header);
    v->traffic.carrier_written += v->count * 16u + sizeof(v->header);
}

int ss_vault_init(SsPassHVault *v, const void *data, size_t n, uint32_t domain, uint32_t epoch, uint32_t key) {
    if (!v || !data || !ss_size_valid(n) || v->particles || v->scratch) return 0;
    SsPassHVault next;
    memset(&next, 0, sizeof(next));
    next.count = ss_group_count(n);
    next.nbytes = n;
    next.domain = domain;
    next.epoch = epoch;
    next.key = key;
    next.particles = (SsParticle16 *)malloc(next.count * sizeof(*next.particles));
    next.scratch = (SsParticle16 *)malloc(next.count * sizeof(*next.scratch));
    if (!next.particles || !next.scratch) {
        ss_vault_free(&next);
        return 0;
    }
    ss_materialize(&next, epoch, (const uint8_t *)data, next.particles, next.header, 0);
    *v = next;
    return 1;
}

void ss_vault_free(SsPassHVault *v) {
    if (!v) return;
    free(v->scratch);
    free(v->particles);
    memset(v, 0, sizeof(*v));
}

int ss_vault_read(SsPassHVault *v, uint32_t expected_epoch, void *out, size_t n) {
    if (!out || !ss_vault_shape(v, n) || v->epoch != expected_epoch || !ss_authentic(v, expected_epoch, v->header, NULL)) {
        return 0;
    }
    uint8_t *dst = (uint8_t *)out;
    for (size_t i = 0; i < v->count; ++i) {
        ss_store7(dst + 7u * i, ss_group_len(n, i), ss_extract56(v->particles[i], (uint32_t)i));
    }
    v->traffic.logical_read += n;
    v->traffic.carrier_read += v->count * 16u;
    return 1;
}

int ss_vault_commit(SsPassHVault *v, uint32_t from, uint32_t to, const void *data, size_t n) {
    if (!data || !ss_vault_shape(v, n) || v->epoch != from || !ss_authentic(v, from, v->header, NULL)) return 0;
    SsParticle16 next_hdr[3];
    ss_materialize(v, to, (const uint8_t *)data, v->scratch, next_hdr, 1);
    ss_publish_delta(v, v->scratch, next_hdr, to);
    return 1;
}

int ss_patch_make(SsPassHVault *v, SsN2Patch *p, uint32_t from, uint32_t to, const void *data, size_t n) {
    if (!p || p->delta || !data || !ss_vault_shape(v, n) || v->epoch != from || !ss_authentic(v, from, v->header, NULL)) {
        return 0;
    }
    SsN2Patch next;
    memset(&next, 0, sizeof(next));
    next.delta = (SsParticle16 *)malloc(v->count * sizeof(*next.delta));
    if (!next.delta) return 0;
    next.nbytes = n;
    next.count = v->count;
    next.domain = v->domain;
    next.from = from;
    next.to = to;
    memcpy(next.before, v->header, sizeof(next.before));
    ss_materialize(v, to, (const uint8_t *)data, next.delta, next.after, 1);
    *p = next;
    return 1;
}

int ss_patch_toggle(SsPassHVault *v, const SsN2Patch *p) {
    if (!p || !p->delta || !ss_vault_shape(v, p->nbytes) || v->count != p->count || v->domain != p->domain) return 0;
    const SsParticle16 *target = NULL;
    uint32_t target_epoch = 0;
    if (v->epoch == p->from && memcmp(v->header, p->before, sizeof(v->header)) == 0) {
        target = p->after;
        target_epoch = p->to;
    } else if (v->epoch == p->to && memcmp(v->header, p->after, sizeof(v->header)) == 0) {
        target = p->before;
        target_epoch = p->from;
    } else {
        return 0;
    }
    if (!ss_authentic(v, v->epoch, v->header, NULL) || !ss_authentic(v, target_epoch, target, p->delta)) {
        return 0;
    }
    ss_publish_delta(v, p->delta, target, target_epoch);
    return 1;
}

void ss_patch_free(SsN2Patch *p) {
    if (!p) return;
    free(p->delta);
    memset(p, 0, sizeof(*p));
}

/* 4. Zero-Framebuffer 512-Carrier Block-Ring Boundary Observation */
static __attribute__((noinline)) int ss_observe_block(const SsParticle16 *p, uint8_t *dst, size_t n,
                                                      uint32_t first, uint32_t key) {
    size_t count = ss_group_count(n);
    for (size_t j = 0; j < count; ++j) {
        uint32_t idx = first + (uint32_t)j;
        if (!ss_valid56(p[j], 1, idx, key)) return 0;
        ss_store7(dst + 7u * j, ss_group_len(n, j), ss_extract56(p[j], idx));
    }
    return 1;
}

int ss_observe_boundary_ring(uint8_t *buf, size_t n, uint32_t epoch, uint32_t key, SsTraffic *traffic) {
    enum { BLOCK = 512 };
    if (!buf || !ss_size_valid(n)) return 0;
    SsParticle16 ring[BLOCK];
    uint32_t k = ss_page_key(key, 0x52474232u, epoch) ^ (uint32_t)n;
    size_t start = 0;
    while (start < n) {
        size_t bytes = n - start;
        if (bytes > 7u * BLOCK) bytes = 7u * BLOCK;
        size_t count = ss_group_count(bytes);
        uint32_t first = (uint32_t)(start / 7u);
        for (size_t j = 0; j < count; ++j) {
            ring[j] = ss_pack56(ss_load7(buf + start + 7u * j, ss_group_len(bytes, j)), 1, first + (uint32_t)j, k);
        }
        if (!ss_observe_block(ring, buf + start, bytes, first, k)) return 0;
        if (traffic) {
            traffic->logical_read += bytes;
            traffic->logical_written += bytes;
            traffic->carrier_read += 16u * count;
            traffic->carrier_written += 16u * count;
        }
        start += bytes;
    }
    return 1;
}

/* 3. Nested Two-Carrier N5 Speculative Branching */
int ss_n5_root_init(SsN5Root *root, uint64_t word, uint32_t key) {
    if (!root) return 0;
    root->key = key;
    root->p[0] = ss_pack56(word & UINT64_C(0x00ffffffffffffff), 2, 0, key);
    root->p[1] = ss_pack56(word >> 56, 2, 1, key);
    return 1;
}

int ss_n5_root_read(const SsN5Root *root, uint64_t *word) {
    if (!root || !word || !ss_valid56(root->p[0], 2, 0, root->key) || !ss_valid56(root->p[1], 2, 1, root->key)) {
        return 0;
    }
    uint64_t hi = ss_extract56(root->p[1], 1);
    if (hi > 255u) return 0;
    *word = ss_extract56(root->p[0], 0) | (hi << 56);
    return 1;
}

static inline uint32_t ss_n5_trial_tag(const SsN5Root *root, uint32_t id, uint64_t word) {
    return ss_arx_mac32((uint32_t)word, (uint32_t)(word >> 32), root->p[0].w[3] ^ root->p[1].w[3], id, root->key);
}

int ss_n5_open(const SsN5Root *root, uint64_t xor_delta, uint32_t id, SsN5Branch *b) {
    uint64_t base = 0;
    if (!b || !ss_n5_root_read(root, &base)) return 0;
    uint64_t word = base ^ xor_delta;
    SsN5Root proposal;
    if (!ss_n5_root_init(&proposal, word, root->key)) return 0;
    for (unsigned i = 0; i < 2; ++i) b->overlay[i] = ss_xor16(proposal.p[i], root->p[i]);
    b->id = id;
    b->tag = ss_n5_trial_tag(root, id, word);
    b->live = 1;
    return 1;
}

static int ss_n5_open_view(const SsN5Root *root, const SsN5Branch *b, SsN5Root *view, uint64_t *word) {
    uint64_t base = 0;
    if (!b || !b->live || !ss_n5_root_read(root, &base)) return 0;
    view->key = root->key;
    for (unsigned i = 0; i < 2; ++i) view->p[i] = ss_xor16(root->p[i], b->overlay[i]);
    return ss_n5_root_read(view, word) && b->tag == ss_n5_trial_tag(root, b->id, *word);
}

int ss_n5_value(const SsN5Root *root, const SsN5Branch *b, uint64_t *word) {
    SsN5Root view;
    uint64_t proposal = 0;
    if (!word || !ss_n5_open_view(root, b, &view, &proposal)) return 0;
    *word = proposal;
    return 1;
}

int ss_n5_mount(const SsN5Root *root, const SsN5Branch *parent, SsN5Root *nested) {
    uint64_t word = 0;
    if (!nested || nested == root || !ss_n5_value(root, parent, &word)) return 0;
    uint32_t nested_key = ss_arx_mac32(root->key, parent->id, parent->tag, 0x4e355049u, 0x54494445u);
    return ss_n5_root_init(nested, word, nested_key);
}

int ss_n5_close(const SsN5Root *root, SsN5Branch *b) {
    SsN5Root view;
    uint64_t word = 0;
    if (!ss_n5_open_view(root, b, &view, &word)) return 0;
    for (unsigned i = 0; i < 2; ++i) view.p[i] = ss_xor16(view.p[i], b->overlay[i]);
    if (memcmp(view.p, root->p, sizeof(view.p)) != 0) return 0;
    memset(b, 0, sizeof(*b));
    return 1;
}

int ss_n5_commit(SsN5Root *root, SsN5Branch *b) {
    uint64_t winner = 0;
    if (!b || !ss_n5_value(root, b, &winner) || !ss_n5_close(root, b)) return 0;
    SsN5Root next;
    ss_n5_root_init(&next, winner, root->key);
    volatile SsParticle16 overlay[2];
    for (int i = 0; i < 2; ++i) overlay[i] = ss_xor16(root->p[i], next.p[i]);
    for (int i = 0; i < 2; ++i) {
        SsParticle16 ov;
        for (int j = 0; j < 4; ++j) ov.w[j] = overlay[i].w[j];
        root->p[i] = ss_xor16(root->p[i], ov);
    }
    return 1;
}

/* 5. Exact Pairwise-Odd Reversible Integer Field Lattice & 10^15 Addressing */
enum { SS_Q22_SHIFT = 22, SS_SUBSTEPS = 2 };
#define SS_Q22_SCALE ((double)(UINT32_C(1) << SS_Q22_SHIFT))

static inline int32_t ss_u32_to_i32(uint32_t bits) {
    int32_t r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

static inline uint32_t ss_odd_flux(int32_t neighbor, int32_t center) {
    /* Strictly odd in (neighbor, center): flux(a,b) == -flux(b,a), conserving exact momentum sum */
    return (uint32_t)(((int64_t)neighbor - (int64_t)center) / 4);
}

int ss_lattice_init(SsReversibleLattice *lat, uint32_t nx, uint32_t nz, uint64_t population, uint64_t seed) {
    if (!lat || nx < 2 || nz < 2 || population == 0) return 0;
    memset(lat, 0, sizeof(*lat));
    uint32_t cells = nx * nz;
    lat->field = (int32_t *)calloc(cells, sizeof(int32_t));
    lat->momentum = (int32_t *)calloc(cells, sizeof(int32_t));
    if (!lat->field || !lat->momentum) {
        ss_lattice_free(lat);
        return 0;
    }
    lat->nx = nx;
    lat->nz = nz;
    lat->cells = cells;
    lat->population = population;
    lat->seed = seed;
    lat->epoch = 0;

    double phase = (double)(ss_splitmix64(seed) >> 40) * (6.283185307179586 / 16777216.0);
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t x = 0; x < nx; ++x) {
            double u = ((double)x + 0.5) / (double)nx;
            double v = ((double)z + 0.5) / (double)nz;
            double h = 0.285
                     + 0.045 * cos(6.283185307179586 * u + phase) * cos(6.283185307179586 * v)
                     + 0.018 * sin(12.566370614359172 * (u - v) - 0.5 * phase);
            lat->field[z * nx + x] = (int32_t)llround(h * SS_Q22_SCALE);
        }
    }
    /* Pairwise opposite impulses launch waves while holding total momentum == 0 exactly */
    int32_t base_q = (int32_t)(0.285 * SS_Q22_SCALE);
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t x = 0; x < nx; ++x) {
            uint32_t i = z * nx + x;
            int32_t imp = (lat->field[i] - base_q) / 3;
            if (x + 1 < nx) {
                lat->momentum[i] -= imp;
                lat->momentum[i + 1] += imp;
            }
            if (z + 1 < nz) {
                lat->momentum[i] -= imp / 5;
                lat->momentum[i + nx] += imp / 5;
            }
        }
    }
    return 1;
}

void ss_lattice_free(SsReversibleLattice *lat) {
    if (!lat) return;
    free(lat->field);
    free(lat->momentum);
    memset(lat, 0, sizeof(*lat));
}

static void ss_lattice_kick(SsReversibleLattice *lat, int forward) {
    const uint32_t nx = lat->nx, nz = lat->nz;
    const int32_t *f = lat->field;
    for (uint32_t z = 0; z < nz; ++z) {
        uint32_t row = z * nx;
        uint32_t north = z > 0 ? row - nx : row;
        uint32_t south = (z + 1 < nz) ? row + nx : row;
        for (uint32_t x = 0; x < nx; ++x) {
            uint32_t i = row + x;
            int32_t c = f[i];
            uint32_t delta = ss_odd_flux(f[row + (x > 0 ? x - 1 : x)], c)
                           + ss_odd_flux(f[row + (x + 1 < nx ? x + 1 : x)], c)
                           + ss_odd_flux(f[north + x], c)
                           + ss_odd_flux(f[south + x], c);
            uint32_t old = (uint32_t)lat->momentum[i];
            lat->momentum[i] = ss_u32_to_i32(forward ? (old + delta) : (old - delta));
        }
    }
}

static void ss_lattice_drift(SsReversibleLattice *lat, int forward) {
    for (uint32_t i = 0; i < lat->cells; ++i) {
        uint32_t f = (uint32_t)lat->field[i];
        uint32_t p = (uint32_t)lat->momentum[i];
        lat->field[i] = ss_u32_to_i32(forward ? (f + p) : (f - p));
    }
}

void ss_lattice_step(SsReversibleLattice *lat, int direction) {
    if (!lat || (direction != 1 && direction != -1)) return;
    int fwd = direction > 0;
    for (int sub = 0; sub < SS_SUBSTEPS; ++sub) {
        if (fwd) {
            ss_lattice_kick(lat, 1);
            ss_lattice_drift(lat, 1);
        } else {
            ss_lattice_drift(lat, 0);
            ss_lattice_kick(lat, 0);
        }
    }
    lat->epoch += (uint32_t)direction;
}

static inline uint64_t ss_cell_first_id(uint64_t pop, uint32_t cells, uint32_t cell) {
    uint64_t base = pop / cells;
    uint32_t rem = (uint32_t)(pop % cells);
    return (uint64_t)cell * base + (cell < rem ? cell : rem);
}

void ss_lattice_cell_range(const SsReversibleLattice *lat, uint32_t cell, uint64_t *lo, uint64_t *hi) {
    if (!lat || cell >= lat->cells) {
        if (lo) *lo = 0;
        if (hi) *hi = 0;
        return;
    }
    if (lo) *lo = ss_cell_first_id(lat->population, lat->cells, cell);
    if (hi) *hi = ss_cell_first_id(lat->population, lat->cells, cell + 1);
}

static inline uint32_t ss_id_to_cell(uint64_t pop, uint32_t cells, uint64_t id) {
    uint64_t base = pop / cells;
    uint64_t rem = pop % cells;
    uint64_t split = (base + 1u) * rem;
    return (uint32_t)(id < split ? (id / (base + 1u)) : (rem + (id - split) / base));
}

SsEntityProbe ss_lattice_probe(const SsReversibleLattice *lat, uint64_t id) {
    if (!lat || id >= lat->population) {
        return (SsEntityProbe){ 0.0, 0.0, 0.0, UINT64_MAX, 0 };
    }
    uint32_t cell = ss_id_to_cell(lat->population, lat->cells, id);
    uint64_t lo = ss_cell_first_id(lat->population, lat->cells, cell);
    uint64_t hi = ss_cell_first_id(lat->population, lat->cells, cell + 1);
    /* Subtract cell first ID in exact 64-bit integer arithmetic before double conversion */
    double level = ((double)(id - lo) + 0.5) / (double)(hi - lo);
    uint64_t bits = ss_splitmix64(id ^ lat->seed);
    double u = ((double)(bits & 0xffffffu) + 0.5) / 16777216.0;
    double v = ((double)((bits >> 24) & 0xffffffu) + 0.5) / 16777216.0;
    uint32_t cx = cell % lat->nx;
    uint32_t cz = cell / lat->nx;
    double height = (double)lat->field[cell] / SS_Q22_SCALE;
    return (SsEntityProbe){
        ((double)cx + u) / (double)lat->nx,
        height * level,
        ((double)cz + v) / (double)lat->nz,
        id,
        cell
    };
}

int64_t ss_lattice_momentum_sum(const SsReversibleLattice *lat) {
    if (!lat) return 0;
    int64_t sum = 0;
    for (uint32_t i = 0; i < lat->cells; ++i) sum += lat->momentum[i];
    return sum;
}

/* 6. Separable Quadratic 8x256 LUT + Nested N5 IPR Scout Frontier + Roofline */
void ss_lut_build_quadratic(SsSeparableLut *lut, const uint8_t target[8], uint64_t seed) {
    if (!lut) return;
    for (unsigned c = 0; c < 8; ++c) {
        uint64_t w = 1000u + (ss_splitmix64(seed + c * 97u) % 900u);
        for (unsigned v = 0; v < 256; ++v) {
            int64_t diff = (int64_t)v - (int64_t)target[c];
            lut->lut[c][v] = (uint64_t)(diff * diff) * w;
        }
    }
}

static inline uint64_t ss_lut_score(const SsSeparableLut *lut, uint64_t word) {
    uint64_t s = 0;
    for (unsigned c = 0; c < 8; ++c) {
        s += lut->lut[c][(uint8_t)word];
        word >>= 8;
    }
    return s;
}

static double ss_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct { uint32_t id; uint64_t word, score; } SsCand;
typedef struct { SsN5Branch br; uint64_t score; uint32_t id; } SsScoutSlot;

int ss_ipr_search(const SsSeparableLut *lut, uint64_t base_word, unsigned wave,
                  unsigned scouts, uint64_t seed, SsIprReport *report) {
    if (!lut || !report || wave == 0 || wave > 4096 || scouts == 0) return 0;
    memset(report, 0, sizeof(*report));
    report->selected_wave = wave;
    report->base_score = ss_lut_score(lut, base_word);

    SsN5Root root;
    if (!ss_n5_root_init(&root, base_word, (uint32_t)ss_splitmix64(seed))) return 0;

    SsScoutSlot *slots = (SsScoutSlot *)calloc(wave, sizeof(*slots));
    if (!slots) return 0;

    enum { ELITES = 16 };
    SsCand elite[ELITES];
    for (unsigned i = 0; i < ELITES; ++i) elite[i] = (SsCand){ UINT32_MAX, base_word, UINT64_MAX };

    /* Seal the elite frontier in a Pass-H vault between waves */
    SsPassHVault frontier;
    memset(&frontier, 0, sizeof(frontier));
    uint32_t f_epoch = 0;
    if (!ss_vault_init(&frontier, elite, sizeof(elite), 0x49505246u, 0, root.key)) {
        free(slots);
        return 0;
    }

    int ok = 1;
    for (unsigned first = 0; first < scouts && ok; first += wave) {
        unsigned n = (scouts - first < wave) ? (scouts - first) : wave;
        if (!ss_vault_read(&frontier, f_epoch, elite, sizeof(elite))) { ok = 0; break; }

        for (unsigned k = 0; k < n; ++k) {
            slots[k].id = first + k;
            uint64_t w = ss_splitmix64(seed + slots[k].id);
            if (!ss_n5_open(&root, w ^ base_word, slots[k].id, &slots[k].br)) { ok = 0; break; }
            uint64_t val = 0;
            if (!ss_n5_value(&root, &slots[k].br, &val)) { ok = 0; break; }
            slots[k].score = ss_lut_score(lut, val);

            /* Local one-channel reconsideration inside the wave */
            unsigned dim = slots[k].id & 7u;
            int step = (slots[k].id & 8u) ? 23 : -23;
            uint8_t prev_b = (uint8_t)(val >> (8u * dim));
            int next_b = (int)prev_b + step;
            if (next_b < 0 || next_b > 255) next_b = (int)prev_b - step;
            uint64_t alt = val ^ ((uint64_t)(prev_b ^ (uint8_t)next_b) << (8u * dim));

            if (!ss_n5_close(&root, &slots[k].br)) { ++report->rollback_failures; ok = 0; break; }
            ++report->rollbacks;
            if (!ss_n5_open(&root, alt ^ base_word, slots[k].id, &slots[k].br)) { ok = 0; break; }
            uint64_t prop = 0;
            if (!ss_n5_value(&root, &slots[k].br, &prop)) { ok = 0; break; }
            uint64_t s2 = ss_lut_score(lut, prop);
            if (s2 < slots[k].score) { slots[k].score = s2; val = prop; }
            if (!ss_n5_close(&root, &slots[k].br)) { ++report->rollback_failures; ok = 0; break; }
            ++report->rollbacks;

            report->proposals_digest ^= ss_splitmix64(val ^ slots[k].score ^ ((uint64_t)slots[k].id << 32));
            if (slots[k].score < elite[ELITES - 1].score) {
                unsigned pos = ELITES - 1;
                elite[pos] = (SsCand){ slots[k].id, val, slots[k].score };
                while (pos > 0 && elite[pos].score < elite[pos - 1].score) {
                    SsCand tmp = elite[pos - 1];
                    elite[pos - 1] = elite[pos];
                    elite[pos] = tmp;
                    --pos;
                }
            }
        }
        report->scouts += n;
        report->evaluations += 2u * n;
        if (ok && !ss_vault_commit(&frontier, f_epoch, f_epoch + 1u, elite, sizeof(elite))) { ok = 0; break; }
        memset(elite, 0, sizeof(elite));
        ++report->frontier_commits;
        ++f_epoch;
    }

    if (ok && !ss_vault_read(&frontier, f_epoch, elite, sizeof(elite))) ok = 0;
    ss_vault_free(&frontier);
    free(slots);
    if (!ok) return 0;

    /* Nested N5 parent -> child hybrid crossover & signed coordinate refinement */
    uint64_t best = elite[0].word;
    uint64_t best_score = elite[0].score;
    uint32_t ticket = 0x80000000u;

    for (unsigned i = 1; i < ELITES && elite[i].id != UINT32_MAX; ++i) {
        for (unsigned pair = 0; pair < 4; ++pair) {
            uint64_t mask = UINT64_C(0xffff) << (16u * pair);
            uint64_t child_w = (best & ~mask) | (elite[i].word & mask);
            SsN5Branch parent_b, child_b;
            SsN5Root nested;
            uint64_t prop = 0;
            if (!ss_n5_open(&root, best ^ base_word, ticket, &parent_b) ||
                !ss_n5_mount(&root, &parent_b, &nested) ||
                !ss_n5_open(&nested, child_w ^ best, ticket, &child_b) ||
                !ss_n5_value(&nested, &child_b, &prop)) return 0;
            uint64_t sc = ss_lut_score(lut, prop);
            ++report->evaluations;
            if (!ss_n5_close(&nested, &child_b) || !ss_n5_close(&root, &parent_b)) {
                ++report->rollback_failures;
                return 0;
            }
            ++report->rollbacks;
            ++report->nested_unfolds;
            if (sc < best_score) { best_score = sc; best = prop; }
            ++ticket;
        }
    }

    for (int step = 32; step > 0; step >>= 1) {
        for (unsigned j = 0; j < 8; ++j) {
            uint64_t orig = best;
            int p = (uint8_t)(orig >> (8u * j));
            for (int sign = -1; sign <= 1; sign += 2) {
                int v = p + sign * step;
                if (v < 0 || v > 255) continue;
                uint64_t child_w = orig ^ ((uint64_t)((uint8_t)p ^ (uint8_t)v) << (8u * j));
                SsN5Branch parent_b, child_b;
                SsN5Root nested;
                uint64_t prop = 0;
                if (!ss_n5_open(&root, orig ^ base_word, ticket, &parent_b) ||
                    !ss_n5_mount(&root, &parent_b, &nested) ||
                    !ss_n5_open(&nested, child_w ^ orig, ticket, &child_b) ||
                    !ss_n5_value(&nested, &child_b, &prop)) return 0;
                uint64_t sc = ss_lut_score(lut, prop);
                ++report->evaluations;
                if (!ss_n5_close(&nested, &child_b) || !ss_n5_close(&root, &parent_b)) {
                    ++report->rollback_failures;
                    return 0;
                }
                ++report->rollbacks;
                ++report->nested_unfolds;
                if (sc < best_score) { best_score = sc; best = prop; }
                ++ticket;
            }
        }
    }

    /* Commit winner cleanly onto authenticated root */
    SsN5Branch commit_b;
    uint64_t committed = 0;
    if (!ss_n5_open(&root, best ^ base_word, UINT32_MAX, &commit_b) ||
        !ss_n5_commit(&root, &commit_b) ||
        !ss_n5_root_read(&root, &committed) ||
        committed != best) return 0;

    report->best_word = best;
    report->best_score = best_score;
    return 1;
}

unsigned ss_roofline_calibrate_wave(const SsSeparableLut *lut, uint64_t seed, double *best_ms_out) {
    static const unsigned WAVES[5] = { 32, 64, 128, 256, 512 };
    unsigned best_wave = 64;
    double best_ms = 1e9;
    SsIprReport tmp;
    for (unsigned wi = 0; wi < 5; ++wi) {
        double samples[3];
        for (int r = 0; r < 3; ++r) {
            double t0 = ss_now_ms();
            (void)ss_ipr_search(lut, UINT64_C(0x6464646464646464), WAVES[wi], 2048, seed, &tmp);
            samples[r] = ss_now_ms() - t0;
        }
        /* median of 3 */
        if (samples[0] > samples[1]) { double x = samples[0]; samples[0] = samples[1]; samples[1] = x; }
        if (samples[1] > samples[2]) { double x = samples[1]; samples[1] = samples[2]; samples[2] = x; }
        if (samples[0] > samples[1]) { double x = samples[0]; samples[0] = samples[1]; samples[1] = x; }
        if (samples[1] < best_ms) {
            best_ms = samples[1];
            best_wave = WAVES[wi];
        }
    }
    if (best_ms_out) *best_ms_out = best_ms;
    return best_wave;
}
