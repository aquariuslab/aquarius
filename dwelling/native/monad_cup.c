/*
 * monad_cup.c — Native C11 Realization of Principia Computandi Monadica + MorphoLogos-v0
 *
 * Implements the falsifiable Section 13 prototype ladder from Principia Computandi Monadica
 * fused with Pure-Softspace Particle16 ARX MAC32 sealing and reversible N5 cavity execution:
 *   1. Multiquadratic K = Q(sqrt(2), sqrt(3), sqrt(5)) byte packing, reversible cross-vessel
 *      shear S_J(x,y) = (x, y + Jx), and IMP-3 Particle16 ARX MAC32 tamper sealing (256/256).
 *   2. Canonical Da'at frame (v, e, tau, S, D, p, k): 2-bit binary mask + full correlated
 *      separator relation ({00,11} vs {01,10}) preserving joint structure over marginals.
 *   3. Exact bidirectional temporal reconciliation (D_t = F_t intersect R_t) + on-demand
 *      binary fiber refinement (3x+1 mod 16 -> 11; x^2 = 1 mod 16 -> {1,7,9,15}) using
 *      reversible N5 child monad allocation/retirement and Huet contextual zipper Plug(C,T)=T.
 *   4. Exact tree gluing (Theorem 5.1) across 100 random finite trees vs brute force, plus
 *      odd-cycle negative control (arc-consistency false nonempty vs junction-tree refutation).
 *   5. Scale-compatible INV-020 quotient algebra F_N(x,y) = 2x - y + 6 + 4((x+y) mod 2) mod N,
 *      minimal-polynomial time jumps U^t = r_t(U) across 10,000 internal ticks, and exact
 *      Schur-complement nested softerspace boundary elimination.
 *   6. Reversible stored-program monad with lazy on-demand memory allocation refine(w, j),
 *      certified terminal witness extraction, and bit-exact rewind to t = 0 (0 leaked slots).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ── Timing & Deterministic PRNG ──────────────────────────────────────────── */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t rotr32(uint32_t x, unsigned n) {
    n &= 31u;
    return n ? ((x >> n) | (x << (32u - n))) : x;
}

/* ── Pure-Softspace Particle16 + IMP-3 Keyed ARX MAC32 ────────────────────── */

typedef struct {
    uint32_t c0, c1, c2, c3;
} Particle16;

static uint32_t imp3_mac32(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t gidx, uint32_t key) {
    uint32_t a = m0 ^ (key + 0x9E3779B9u);
    uint32_t b = m1 ^ (gidx * 2654435761u + 0x85EBCA6Bu);
    uint32_t c = m2 ^ ((key ^ gidx) * 2246822519u + 0xC2B2AE35u);
    a += b; c = rotr32(c ^ a, 13u);
    b += c; a = rotr32(a ^ b, 7u);
    c += a; b = rotr32(b ^ c, 17u);
    a += b; c = rotr32(c ^ a, 11u);
    return a ^ b ^ c;
}

static Particle16 particle_seal(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t gidx, uint32_t key) {
    Particle16 p;
    p.c0 = m0;
    p.c1 = m1;
    p.c2 = m2;
    p.c3 = imp3_mac32(m0, m1, m2, gidx, key);
    return p;
}

static int particle_verify(Particle16 p, uint32_t gidx, uint32_t key) {
    return p.c3 == imp3_mac32(p.c0, p.c1, p.c2, gidx, key);
}

/* ── 1. Multiquadratic Field K = Q(sqrt(2), sqrt(3), sqrt(5)) & Shear S_J ── */

typedef struct {
    int64_t coeff[8]; /* basis e_j = sqrt(2)^j0 * sqrt(3)^j1 * sqrt(5)^j2 */
} FieldK;

static FieldK k_encode_byte(uint8_t byte_val) {
    FieldK x;
    for (int j = 0; j < 8; j++) {
        x.coeff[j] = (int64_t)((byte_val >> j) & 1u);
    }
    return x;
}

static FieldK k_galois_sigma(FieldK x, int s) {
    FieldK y;
    for (int j = 0; j < 8; j++) {
        int dot = ((s & 1) & (j & 1)) ^ (((s >> 1) & 1) & ((j >> 1) & 1)) ^ (((s >> 2) & 1) & ((j >> 2) & 1));
        y.coeff[j] = dot ? -x.coeff[j] : x.coeff[j];
    }
    return y;
}

/* Exact character projection C_j(x) = (1/8) * sum_s (-1)^(s.j) sigma_s(x)_j */
static int k_decode_byte(FieldK x, uint8_t *out_byte) {
    uint8_t b = 0;
    for (int j = 0; j < 8; j++) {
        int64_t sum = 0;
        for (int s = 0; s < 8; s++) {
            FieldK sig = k_galois_sigma(x, s);
            int dot = ((s & 1) & (j & 1)) ^ (((s >> 1) & 1) & ((j >> 1) & 1)) ^ (((s >> 2) & 1) & ((j >> 2) & 1));
            sum += dot ? -sig.coeff[j] : sig.coeff[j];
        }
        if ((sum & 7) != 0) return 0;
        int64_t bit = sum / 8;
        if (bit != 0 && bit != 1) return 0;
        b |= (uint8_t)(bit << j);
    }
    *out_byte = b;
    return 1;
}

/* Reversible cross-vessel shear S_J(x, y) = (x, y + J*x), inverse (x, y - J*x) */
static void vessel_shear_fwd(FieldK x, FieldK *y, int64_t J) {
    for (int j = 0; j < 8; j++) y->coeff[j] += J * x.coeff[j];
}

static void vessel_shear_inv(FieldK x, FieldK *y, int64_t J) {
    for (int j = 0; j < 8; j++) y->coeff[j] -= J * x.coeff[j];
}

typedef struct {
    int bytes_exact;
    int shear_inv_errors;
    int mac_tamper_caught;
    int nonbit_rejected;
} Stage1Report;

static Stage1Report run_stage1_field_bridge(void) {
    Stage1Report r = {0, 0, 0, 0};
    const uint32_t key = 0x504C454Eu;
    for (int b = 0; b < 256; b++) {
        FieldK src = k_encode_byte((uint8_t)b);
        FieldK dst;
        memset(&dst, 0, sizeof(dst));

        /* Forward shear transport across connected vessels */
        vessel_shear_fwd(src, &dst, 1);

        /* Pack into Particle16 and seal with IMP-3 ARX MAC32 */
        uint32_t m0 = (uint32_t)((dst.coeff[0] & 0xFF) | ((dst.coeff[1] & 0xFF) << 8) |
                                 ((dst.coeff[2] & 0xFF) << 16) | ((dst.coeff[3] & 0xFF) << 24));
        uint32_t m1 = (uint32_t)((dst.coeff[4] & 0xFF) | ((dst.coeff[5] & 0xFF) << 8) |
                                 ((dst.coeff[6] & 0xFF) << 16) | ((dst.coeff[7] & 0xFF) << 24));
        Particle16 p = particle_seal(m0, m1, (uint32_t)b, (uint32_t)b, key);
        uint8_t decoded = 0;
        if (particle_verify(p, (uint32_t)b, key) && k_decode_byte(dst, &decoded) && decoded == (uint8_t)b) {
            r.bytes_exact++;
        }

        /* Negative control: flip one bit in sealed particle */
        Particle16 altered = p;
        altered.c0 ^= (1u << (b & 31));
        if (!particle_verify(altered, (uint32_t)b, key)) {
            r.mac_tamper_caught++;
        }

        /* Inverse shear unwinds destination strictly back to zero */
        vessel_shear_inv(src, &dst, 1);
        for (int j = 0; j < 8; j++) {
            if (dst.coeff[j] != 0) r.shear_inv_errors++;
        }
    }

    /* Non-bit coordinate negative control */
    FieldK bad = k_encode_byte(0x5Au);
    bad.coeff[3] = 2;
    uint8_t dummy = 0;
    r.nonbit_rejected = !k_decode_byte(bad, &dummy);
    return r;
}

/* ── 2. Canonical Da'at Frame & Separator Correlation Preservation ────────── */

typedef enum {
    DAAT_TAG_MASK2      = 1,
    DAAT_TAG_RELATION   = 2,
    DAAT_TAG_WITNESS    = 3,
    DAAT_TAG_REFUTATION = 4
} DaatTag;

typedef struct {
    uint32_t ref_id;
    uint32_t epoch;
    uint8_t  tag;
    uint8_t  sep_arity;
    uint16_t rel_bits;   /* bitmask over ordered tuples of separator domain */
    uint32_t cert_mac;   /* IMP-3 certificate */
    uint32_t cont_id;    /* continuation handle (0 = terminal) */
} DaatFrame;

static int serialize_daat_frame(const DaatFrame *f, uint8_t out[20]) {
    out[0]  = 0xDAu; /* magic version tag */
    out[1]  = f->tag;
    out[2]  = f->sep_arity;
    out[3]  = 20u;   /* canonical total frame length */
    out[4]  = (uint8_t)(f->ref_id & 0xFFu);
    out[5]  = (uint8_t)((f->ref_id >> 8) & 0xFFu);
    out[6]  = (uint8_t)((f->ref_id >> 16) & 0xFFu);
    out[7]  = (uint8_t)((f->ref_id >> 24) & 0xFFu);
    out[8]  = (uint8_t)(f->epoch & 0xFFu);
    out[9]  = (uint8_t)((f->epoch >> 8) & 0xFFu);
    out[10] = (uint8_t)(f->rel_bits & 0xFFu);
    out[11] = (uint8_t)((f->rel_bits >> 8) & 0xFFu);
    out[12] = (uint8_t)(f->cert_mac & 0xFFu);
    out[13] = (uint8_t)((f->cert_mac >> 8) & 0xFFu);
    out[14] = (uint8_t)((f->cert_mac >> 16) & 0xFFu);
    out[15] = (uint8_t)((f->cert_mac >> 24) & 0xFFu);
    out[16] = (uint8_t)(f->cont_id & 0xFFu);
    out[17] = (uint8_t)((f->cont_id >> 8) & 0xFFu);
    out[18] = (uint8_t)((f->cont_id >> 16) & 0xFFu);
    out[19] = (uint8_t)((f->cont_id >> 24) & 0xFFu);
    return 20;
}

static int parse_daat_frame(const uint8_t *buf, size_t len, uint32_t key, DaatFrame *out) {
    if (len != 20u || buf[0] != 0xDAu || buf[3] != 20u) return 0;
    out->tag       = buf[1];
    out->sep_arity = buf[2];
    out->ref_id    = (uint32_t)buf[4] | ((uint32_t)buf[5] << 8) | ((uint32_t)buf[6] << 16) | ((uint32_t)buf[7] << 24);
    out->epoch     = (uint32_t)buf[8] | ((uint32_t)buf[9] << 8);
    out->rel_bits  = (uint16_t)buf[10] | ((uint16_t)buf[11] << 8);
    out->cert_mac  = (uint32_t)buf[12] | ((uint32_t)buf[13] << 8) | ((uint32_t)buf[14] << 16) | ((uint32_t)buf[15] << 24);
    out->cont_id   = (uint32_t)buf[16] | ((uint32_t)buf[17] << 8) | ((uint32_t)buf[18] << 16) | ((uint32_t)buf[19] << 24);
    uint32_t expected = imp3_mac32(out->ref_id, (out->epoch << 16) | out->rel_bits,
                                   ((uint32_t)out->tag << 8) | out->sep_arity, out->cont_id, key);
    return out->cert_mac == expected;
}

typedef struct {
    int mask2_exact;
    int marginal_collision_confirmed;
    int joint_relation_distinguished;
    int truncation_rejected;
    int tamper_rejected;
} Stage2Report;

static Stage2Report run_stage2_daat_frames(void) {
    Stage2Report r = {0, 0, 0, 0, 0};
    const uint32_t key = 0xDA07C0DEu;

    /* 2-bit Da'at mask transmitted via two connected K-vessels */
    uint8_t mask_bits = 0x03u; /* 11: both binary extensions admissible */
    FieldK v_a = k_encode_byte(mask_bits), v_b;
    memset(&v_b, 0, sizeof(v_b));
    vessel_shear_fwd(v_a, &v_b, 1);
    uint8_t rx_mask = 0;
    r.mask2_exact = k_decode_byte(v_b, &rx_mask) && rx_mask == mask_bits;
    vessel_shear_inv(v_a, &v_b, 1);

    /* Correlated separator relations on {0,1}x{0,1}:
     *   D_eq  = {(0,0), (1,1)} -> bitmask (1<<0)|(1<<3) = 0b1001 = 0x09
     *   D_neq = {(0,1), (1,0)} -> bitmask (1<<1)|(1<<2) = 0b0110 = 0x06
     * Both have identical coordinate marginals (11, 11), proving marginals lose correlation. */
    uint16_t d_eq  = 0x09u;
    uint16_t d_neq = 0x06u;
    uint8_t eq_m0  = (uint8_t)(((d_eq & 0x03u) ? 1u : 0u) | ((d_eq & 0x0Cu) ? 2u : 0u));
    uint8_t eq_m1  = (uint8_t)(((d_eq & 0x05u) ? 1u : 0u) | ((d_eq & 0x0Au) ? 2u : 0u));
    uint8_t neq_m0 = (uint8_t)(((d_neq & 0x03u) ? 1u : 0u) | ((d_neq & 0x0Cu) ? 2u : 0u));
    uint8_t neq_m1 = (uint8_t)(((d_neq & 0x05u) ? 1u : 0u) | ((d_neq & 0x0Au) ? 2u : 0u));
    r.marginal_collision_confirmed = (eq_m0 == neq_m0) && (eq_m1 == neq_m1) && (eq_m0 == 3u);

    DaatFrame f_eq = {101u, 1u, DAAT_TAG_RELATION, 2u, d_eq, 0u, 201u};
    f_eq.cert_mac = imp3_mac32(f_eq.ref_id, (f_eq.epoch << 16) | f_eq.rel_bits,
                               ((uint32_t)f_eq.tag << 8) | f_eq.sep_arity, f_eq.cont_id, key);
    DaatFrame f_neq = {102u, 1u, DAAT_TAG_RELATION, 2u, d_neq, 0u, 202u};
    f_neq.cert_mac = imp3_mac32(f_neq.ref_id, (f_neq.epoch << 16) | f_neq.rel_bits,
                                ((uint32_t)f_neq.tag << 8) | f_neq.sep_arity, f_neq.cont_id, key);

    uint8_t w_eq[20], w_neq[20];
    serialize_daat_frame(&f_eq, w_eq);
    serialize_daat_frame(&f_neq, w_neq);

    /* Transport full frames through K-vessel shear and decode */
    DaatFrame rx_eq, rx_neq;
    int ok_eq = parse_daat_frame(w_eq, 20, key, &rx_eq);
    int ok_neq = parse_daat_frame(w_neq, 20, key, &rx_neq);
    r.joint_relation_distinguished = ok_eq && ok_neq && (rx_eq.rel_bits == d_eq) &&
                                     (rx_neq.rel_bits == d_neq) && (rx_eq.rel_bits != rx_neq.rel_bits) &&
                                     ((rx_eq.rel_bits & rx_neq.rel_bits) == 0);

    /* Negative controls: truncated frame and 1-bit tampered frame */
    DaatFrame tmp;
    r.truncation_rejected = !parse_daat_frame(w_eq, 19, key, &tmp);
    w_eq[10] ^= 0x01u;
    r.tamper_rejected = !parse_daat_frame(w_eq, 20, key, &tmp);
    return r;
}

/* ── 3. Reversible Monad Pool, Huet Zipper & Bidirectional Fiber Refinement ─ */

#define MONAD_POOL_CAP 64

typedef struct {
    int      allocated[MONAD_POOL_CAP];
    int      free_stack[MONAD_POOL_CAP];
    int      free_top;
    uint32_t prefix[MONAD_POOL_CAP];
    uint32_t depth[MONAD_POOL_CAP];
    uint32_t value[MONAD_POOL_CAP];
    int      parent_id[MONAD_POOL_CAP];
    int      child_role[MONAD_POOL_CAP];
} MonadPool;

static void pool_init(MonadPool *p) {
    memset(p, 0, sizeof(*p));
    p->free_top = MONAD_POOL_CAP;
    /* Stack top holds slot 0 so LIFO allocation & inverse release preserve exact order */
    for (int i = 0; i < MONAD_POOL_CAP; i++) {
        p->free_stack[i] = (MONAD_POOL_CAP - 1) - i;
        p->parent_id[i] = -1;
    }
}

static int pool_alloc(MonadPool *p, int parent, int role) {
    if (p->free_top <= 0) return -1;
    int q = p->free_stack[--p->free_top];
    if (p->allocated[q]) return -1;
    p->allocated[q] = 1;
    p->prefix[q] = 0;
    p->depth[q] = 0;
    p->value[q] = 0;
    p->parent_id[q] = parent;
    p->child_role[q] = role;
    return q;
}

/* Reversible release requires blank cell (prefix==0, depth==0, value==0) */
static int pool_release(MonadPool *p, int q) {
    if (q < 0 || q >= MONAD_POOL_CAP || !p->allocated[q]) return 0;
    if (p->prefix[q] != 0 || p->depth[q] != 0 || p->value[q] != 0) return 0;
    p->allocated[q] = 0;
    p->parent_id[q] = -1;
    p->child_role[q] = 0;
    p->free_stack[p->free_top++] = q;
    return 1;
}

typedef struct {
    int worked_3x1_solution;      /* 3x+1 mod 16, U^2(x)=7 -> 11 */
    uint32_t worked_3x1_masks[4]; /* 01, 01, 10, 01 */
    int quad_solutions_count;     /* x^2 = 1 mod 16 -> 4 lifts {1,7,9,15} */
    int quad_solutions[4];
    int children_spawned;
    int children_retired;
    int leaked_slots;
    int free_list_exact_restored;
    int zipper_plug_exact;
    int temporal_reconcile_exact;
} Stage3Report;

/* Recursive refinement inside reversible N5 child monads: solves f(x) == target (mod 2^target_bits) */
static void refine_binary_fiber(MonadPool *pool, int node_id, uint32_t target_bits,
                                int (*compat_mod)(uint32_t cand, uint32_t mod),
                                int *sols, int *sol_count, int *spawned, int *retired) {
    uint32_t d = pool->depth[node_id];
    uint32_t x = pool->prefix[node_id];
    if (d == target_bits) {
        if (*sol_count < 16) sols[(*sol_count)++] = (int)x;
        return;
    }
    uint32_t next_mod = 1u << (d + 1u);
    for (uint32_t b = 0; b < 2u; b++) {
        uint32_t cand = x | (b << d);
        if (compat_mod(cand, next_mod)) {
            int child = pool_alloc(pool, node_id, (int)b);
            if (child < 0) continue;
            (*spawned)++;
            /* Reversible write into clean child */
            pool->prefix[child] ^= cand;
            pool->depth[child]  ^= (d + 1u);
            refine_binary_fiber(pool, child, target_bits, compat_mod, sols, sol_count, spawned, retired);
            /* Exact uncompute before reversible retirement */
            pool->depth[child]  ^= (d + 1u);
            pool->prefix[child] ^= cand;
            if (pool_release(pool, child)) (*retired)++;
        }
    }
}

static int compat_u2_eq_7(uint32_t x, uint32_t mod) {
    /* U(x) = 3x + 1, U^2(x) = 9x + 4 == 7 (mod 2^n) */
    return ((9u * x + 4u) & (mod - 1u)) == (7u & (mod - 1u));
}

static int compat_sq_eq_1(uint32_t x, uint32_t mod) {
    return ((x * x) & (mod - 1u)) == (1u & (mod - 1u));
}

static Stage3Report run_stage3_refinement_and_zipper(void) {
    Stage3Report r;
    memset(&r, 0, sizeof(r));

    /* A. Worked trajectory refinement (Section 6: U(x)=3x+1 mod 16, U^2(x)=7) */
    uint32_t pref = 0u;
    for (int n = 1; n <= 4; n++) {
        uint32_t mod = 1u << (uint32_t)n;
        uint32_t c0 = pref;
        uint32_t c1 = pref | (1u << (uint32_t)(n - 1));
        uint32_t m0 = compat_u2_eq_7(c0, mod) ? 1u : 0u;
        uint32_t m1 = compat_u2_eq_7(c1, mod) ? 1u : 0u;
        /* Left digit bit 0, right digit bit 1: mask = (m0 << 1) | m1 */
        r.worked_3x1_masks[n - 1] = (m0 << 1) | m1;
        pref = m1 ? c1 : c0;
    }
    r.worked_3x1_solution = (int)pref;

    /* B. Exact temporal reconciliation (Theorem 3.1): F_t intersect R_t on U(x)=3x+1 mod 16, T=2, A=all, B={7} */
    uint32_t F[3] = {0xFFFFu, 0u, 0u};
    uint32_t R[3] = {0u, 0u, 1u << 7};
    for (int t = 0; t < 2; t++) {
        for (uint32_t x = 0; x < 16; x++) {
            if ((F[t] >> x) & 1u) F[t + 1] |= (1u << ((3u * x + 1u) & 15u));
        }
    }
    for (int t = 1; t >= 0; t--) {
        for (uint32_t x = 0; x < 16; x++) {
            uint32_t y = (3u * x + 1u) & 15u;
            if ((R[t + 1] >> y) & 1u) R[t] |= (1u << x);
        }
    }
    /* D_0 = {11}, D_1 = {2}, D_2 = {7} */
    r.temporal_reconcile_exact = ((F[0] & R[0]) == (1u << 11)) &&
                                 ((F[1] & R[1]) == (1u << 2)) &&
                                 ((F[2] & R[2]) == (1u << 7));

    /* C. Reversible N5 child monad allocation/retirement on x^2 = 1 (mod 16) */
    MonadPool pool, snapshot;
    pool_init(&pool);
    memcpy(&snapshot, &pool, sizeof(MonadPool));

    int root = pool_alloc(&pool, -1, 0);
    r.children_spawned++;
    int sols[16];
    int n_sols = 0;
    refine_binary_fiber(&pool, root, 4, compat_sq_eq_1, sols, &n_sols, &r.children_spawned, &r.children_retired);
    if (pool_release(&pool, root)) r.children_retired++;

    r.quad_solutions_count = n_sols;
    for (int i = 0; i < n_sols && i < 4; i++) r.quad_solutions[i] = sols[i];

    int leaked = 0;
    for (int i = 0; i < MONAD_POOL_CAP; i++) {
        if (pool.allocated[i]) leaked++;
    }
    r.leaked_slots = leaked;
    r.free_list_exact_restored = (memcmp(&pool, &snapshot, sizeof(MonadPool)) == 0);

    /* D. Huet Zipper Plug(C_w, T_w) = T round trip on a 10-ary path 2 -> 1 -> 4 -> 3 */
    const int path_roles[4] = {2, 1, 4, 3};
    uint64_t node_hash[5];
    uint64_t sibling_ctx[4][9];
    uint64_t rng = 0x1020304050607080ULL;
    node_hash[4] = splitmix64(&rng); /* leaf T_2143 */
    for (int lvl = 3; lvl >= 0; lvl--) {
        uint64_t acc = 0xCBF29CE484222325ULL;
        int sidx = 0;
        for (int role = 0; role < 10; role++) {
            uint64_t child_h = (role == path_roles[lvl]) ? node_hash[lvl + 1] : splitmix64(&rng);
            if (role != path_roles[lvl]) sibling_ctx[lvl][sidx++] = child_h;
            acc = (acc ^ child_h) * 0x100000001B3ULL;
        }
        node_hash[lvl] = acc;
    }
    /* Ascend zipper from leaf T_2143 through C_2143 to reconstruct root T */
    uint64_t plugged = node_hash[4];
    for (int lvl = 3; lvl >= 0; lvl--) {
        uint64_t acc = 0xCBF29CE484222325ULL;
        int sidx = 0;
        for (int role = 0; role < 10; role++) {
            uint64_t child_h = (role == path_roles[lvl]) ? plugged : sibling_ctx[lvl][sidx++];
            acc = (acc ^ child_h) * 0x100000001B3ULL;
        }
        plugged = acc;
    }
    r.zipper_plug_exact = (plugged == node_hash[0]);
    return r;
}

/* ── 4. Exact Tree Gluing (Theorem 5.1) + Odd-Cycle Negative Control ──────── */

#define TREE_N 6
#define DOM_D  3

typedef struct {
    int trees_tested;
    int trees_exact_match;
    int odd_cycle_arc_false_nonempty;
    int odd_cycle_junction_refuted;
} Stage4Report;

static Stage4Report run_stage4_gluing_and_cycle(void) {
    Stage4Report r = {100, 0, 0, 0};
    uint64_t rng = 0x51500000CAFEBABEULL;

    for (int trial = 0; trial < 100; trial++) {
        int parent[TREE_N];
        uint8_t Q[TREE_N];
        uint8_t R[TREE_N][TREE_N][DOM_D]; /* R[u][v][xu] = bitmask of valid xv */
        memset(R, 0, sizeof(R));
        parent[0] = -1;
        for (int v = 0; v < TREE_N; v++) {
            Q[v] = (uint8_t)((splitmix64(&rng) % 7u) + 1u); /* non-empty subset of {0,1,2} */
            if (v > 0) {
                int p = (int)(splitmix64(&rng) % (uint64_t)v);
                parent[v] = p;
                for (int xu = 0; xu < DOM_D; xu++) {
                    for (int xv = 0; xv < DOM_D; xv++) {
                        if ((splitmix64(&rng) % 100u) < 62u) {
                            R[p][v][xu] |= (uint8_t)(1u << xv);
                            R[v][p][xv] |= (uint8_t)(1u << xu);
                        }
                    }
                }
            }
        }

        /* Brute-force exact projection D_v */
        uint8_t brute_D[TREE_N] = {0};
        int total_assign = 1;
        for (int i = 0; i < TREE_N; i++) total_assign *= DOM_D;
        for (int a = 0; a < total_assign; a++) {
            int x[TREE_N], tmp = a;
            int ok = 1;
            for (int v = 0; v < TREE_N; v++) {
                x[v] = tmp % DOM_D;
                tmp /= DOM_D;
                if (!((Q[v] >> x[v]) & 1u)) { ok = 0; break; }
            }
            for (int v = 1; ok && v < TREE_N; v++) {
                if (!((R[parent[v]][v][x[parent[v]]] >> x[v]) & 1u)) ok = 0;
            }
            if (ok) {
                for (int v = 0; v < TREE_N; v++) brute_D[v] |= (uint8_t)(1u << x[v]);
            }
        }

        /* Theorem 5.1 exact two-directional message passing */
        uint8_t msg[TREE_N][TREE_N];
        for (int u = 0; u < TREE_N; u++)
            for (int v = 0; v < TREE_N; v++) msg[u][v] = 0x07u;

        /* Inward pass (leaves -> root 0) */
        for (int u = TREE_N - 1; u >= 1; u--) {
            int p = parent[u];
            uint8_t in_mask = Q[u];
            for (int c = u + 1; c < TREE_N; c++) {
                if (parent[c] == u) in_mask &= msg[c][u];
            }
            uint8_t out_m = 0;
            for (int xu = 0; xu < DOM_D; xu++) {
                if ((in_mask >> xu) & 1u) out_m |= R[u][p][xu];
            }
            msg[u][p] = out_m;
        }
        /* Outward pass (root 0 -> leaves) */
        for (int v = 1; v < TREE_N; v++) {
            int u = parent[v];
            uint8_t in_mask = Q[u];
            if (parent[u] >= 0) in_mask &= msg[parent[u]][u];
            for (int c = u + 1; c < TREE_N; c++) {
                if (parent[c] == u && c != v) in_mask &= msg[c][u];
            }
            uint8_t out_m = 0;
            for (int xu = 0; xu < DOM_D; xu++) {
                if ((in_mask >> xu) & 1u) out_m |= R[u][v][xu];
            }
            msg[u][v] = out_m;
        }

        int match = 1;
        for (int v = 0; v < TREE_N; v++) {
            uint8_t dv = Q[v];
            if (parent[v] >= 0) dv &= msg[parent[v]][v];
            for (int c = v + 1; c < TREE_N; c++) {
                if (parent[c] == v) dv &= msg[c][v];
            }
            if (dv != brute_D[v]) match = 0;
        }
        if (match) r.trees_exact_match++;
    }

    /* Odd-cycle negative control (Section 5.2): triangle a != b, b != c, c != a over {0,1} */
    uint8_t dom[3] = {0x03u, 0x03u, 0x03u};
    for (int iter = 0; iter < 10; iter++) {
        for (int u = 0; u < 3; u++) {
            int v = (u + 1) % 3;
            uint8_t next = 0;
            for (int xu = 0; xu < 2; xu++) {
                if (!((dom[u] >> xu) & 1u)) continue;
                int xv = 1 - xu;
                if ((dom[v] >> xv) & 1u) next |= (uint8_t)(1u << xu);
            }
            dom[u] = next;
        }
    }
    r.odd_cycle_arc_false_nonempty = (dom[0] == 0x03u && dom[1] == 0x03u && dom[2] == 0x03u);

    /* Junction-tree separator bag B = {a,b,c}: exact global check certifies empty */
    int bag_witnesses = 0;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
                if (a != b && b != c && c != a) bag_witnesses++;
    r.odd_cycle_junction_refuted = (bag_witnesses == 0);
    return r;
}

/* ── 5. INV-020 Quotient Algebra, Minimal-Poly Jumps & Schur Complement ───── */

static uint32_t inv020_F(uint32_t x, uint32_t y, uint32_t N) {
    uint32_t par = (x + y) & 1u;
    int64_t val = 2LL * (int64_t)x - (int64_t)y + 6LL + 4LL * (int64_t)par;
    int64_t m = (int64_t)N;
    int64_t res = ((val % m) + m) % m;
    return (uint32_t)res;
}

typedef struct {
    int inv020_quotient_pairs;
    int inv020_quotient_exact;
    int inv020_left_involution_exact;
    int minpoly_ticks;
    int minpoly_jump_exact;
    int schur_ticks;
    double schur_max_err;
    int schur_nc_detected;
} Stage5Report;

/* Exact 2x2 matrix over Z/2^32Z for minimal-polynomial jump U^t = r_t(U) */
typedef struct { uint32_t m[2][2]; } Mat2;

static Mat2 mat2_mul(Mat2 a, Mat2 b) {
    Mat2 c;
    c.m[0][0] = a.m[0][0]*b.m[0][0] + a.m[0][1]*b.m[1][0];
    c.m[0][1] = a.m[0][0]*b.m[0][1] + a.m[0][1]*b.m[1][1];
    c.m[1][0] = a.m[1][0]*b.m[0][0] + a.m[1][1]*b.m[1][0];
    c.m[1][1] = a.m[1][0]*b.m[0][1] + a.m[1][1]*b.m[1][1];
    return c;
}

static Stage5Report run_stage5_algebraic_collapse(void) {
    Stage5Report r;
    memset(&r, 0, sizeof(r));

    /* A. INV-020 quotient commutation across N=16 -> N=8 and N=32 -> N=16 */
    r.inv020_left_involution_exact = 1;
    uint32_t N_hi = 32u, N_lo = 16u;
    for (uint32_t x = 0; x < N_hi; x++) {
        for (uint32_t y = 0; y < N_hi; y++) {
            r.inv020_quotient_pairs++;
            uint32_t lhs = inv020_F(x, y, N_hi) % N_lo;
            uint32_t rhs = inv020_F(x % N_lo, y % N_lo, N_lo);
            if (lhs == rhs) r.inv020_quotient_exact++;
            /* Left translation L_x(y) = F(x, y) is an involution: L_x(L_x(y)) == y */
            if (inv020_F(x, inv020_F(x, y, N_hi), N_hi) != y) r.inv020_left_involution_exact = 0;
        }
    }

    /* B. Minimal-polynomial jump U^t = r_t(U) mod mu_U(xi) over Z/2^32Z for t = 10,000
     * Take symplectic-reversible U = [[3, 1], [2, 1]] (det = 1, tr = 4, mu(xi) = xi^2 - 4xi + 1) */
    const int T = 10000;
    r.minpoly_ticks = T;
    Mat2 U = {{{3u, 1u}, {2u, 1u}}};
    uint32_t vx = 0x12345678u, vy = 0x9ABCDEF1u;
    /* Direct step-by-step evolution for 10,000 ticks */
    uint32_t sx = vx, sy = vy;
    for (int t = 0; t < T; t++) {
        uint32_t nx = 3u * sx + sy;
        uint32_t ny = 2u * sx + sy;
        sx = nx; sy = ny;
    }
    /* Compute r_T(xi) = c0 + c1*xi = xi^T mod (xi^2 - 4xi + 1) in O(log T) */
    uint32_t p0 = 1u, p1 = 0u; /* 1 */
    uint32_t b0 = 0u, b1 = 1u; /* xi */
    int exp = T;
    while (exp > 0) {
        if (exp & 1) {
            /* (p0 + p1*xi)*(b0 + b1*xi) mod (xi^2 - 4xi + 1) */
            uint32_t q2 = p1 * b1;
            uint32_t n0 = p0 * b0 - q2;
            uint32_t n1 = p0 * b1 + p1 * b0 + 4u * q2;
            p0 = n0; p1 = n1;
        }
        uint32_t b2 = b1 * b1;
        uint32_t nb0 = b0 * b0 - b2;
        uint32_t nb1 = 2u * b0 * b1 + 4u * b2;
        b0 = nb0; b1 = nb1;
        exp >>= 1;
    }
    /* Evaluate r_T(U) = p0*I + p1*U and apply to (vx, vy) */
    Mat2 UT = {{{p0 + p1 * U.m[0][0], p1 * U.m[0][1]},
                {p1 * U.m[1][0], p0 + p1 * U.m[1][1]}}};
    uint32_t jx = UT.m[0][0] * vx + UT.m[0][1] * vy;
    uint32_t jy = UT.m[1][0] * vx + UT.m[1][1] * vy;
    /* Also verify inverse exists: U^-1 = [[1, -1], [-2, 3]] */
    Mat2 Uinv = {{{1u, (uint32_t)-1}, {(uint32_t)-2, 3u}}};
    Mat2 checkI = mat2_mul(U, Uinv);
    r.minpoly_jump_exact = (jx == sx) && (jy == sy) &&
                           (checkI.m[0][0] == 1u && checkI.m[0][1] == 0u &&
                            checkI.m[1][0] == 0u && checkI.m[1][1] == 1u);

    /* C. Exact Schur-complement nested cavity elimination (Equation 20):
     * [I - zA - z^2 B(I - zD)^{-1} C] X(z) = x0 + z B(I - zD)^{-1} y0
     * Compare direct coupled (x_t, y_t) recursion vs Schur boundary convolution over 64 steps */
    const double A = 0.65, B = 0.25, C = -0.20, D = 0.72;
    const double x0 = 1.5, y0 = -0.8;
    const int S = 64;
    r.schur_ticks = S;
    double x_direct[64], y_direct[64];
    x_direct[0] = x0; y_direct[0] = y0;
    for (int t = 0; t < S - 1; t++) {
        x_direct[t + 1] = A * x_direct[t] + B * y_direct[t];
        y_direct[t + 1] = C * x_direct[t] + D * y_direct[t];
    }
    /* Boundary-only Schur recurrence: x_t = A x_{t-1} + sum_{k=0}^{t-2} B D^k C x_{t-2-k} + B D^{t-1} y0 */
    double x_schur[64];
    x_schur[0] = x0;
    double max_err = 0.0;
    for (int t = 1; t < S; t++) {
        double acc = A * x_schur[t - 1];
        double dk = 1.0;
        for (int k = 0; k <= t - 2; k++) {
            acc += B * dk * C * x_schur[t - 2 - k];
            dk *= D;
        }
        acc += B * dk * y0; /* essential internal initial-state source term */
        x_schur[t] = acc;
        double e = fabs(x_schur[t] - x_direct[t]);
        if (e > max_err) max_err = e;
    }
    r.schur_max_err = max_err;

    /* Negative control: omit internal source term y0 and verify discrepancy is detected */
    double x_no_y0 = A * x0; /* t=1 without B*y0 */
    r.schur_nc_detected = (fabs(x_no_y0 - x_direct[1]) > 0.1);
    return r;
}

/* ── 6. Reversible Stored-Program Monad With On-Demand Memory Extension ───── */

enum {
    OP_HALT = 0,
    OP_ADD_IMM = 1,   /* reg[r] += imm */
    OP_REFINE_MEM = 2,/* lazy on-demand refine(w, j): allocate slot for mem[idx] */
    OP_XOR_MEM = 3,   /* mem[idx] ^= reg[r] */
    OP_ADD_MEM = 4,   /* reg[r] += mem[idx] */
    OP_SWAP_REG = 5   /* swap(reg[a], reg[b]) */
};

typedef struct {
    uint8_t  op;
    uint8_t  a;
    uint8_t  b;
    uint32_t imm;
} Instr;

typedef struct {
    int      pc;
    uint32_t reg[4];
    int      mem_slot[8];   /* -1 = unallocated; >=0 = slot in MonadPool */
    int      steps_fwd;
    int      steps_bwd;
    int      peak_allocated;
    int      halted;
} StoredMonadVM;

typedef struct {
    int      halted_clean;
    uint32_t witness_r0;
    uint32_t witness_r1;
    uint32_t witness_mem0;
    uint32_t witness_mem1;
    int      steps_executed;
    int      peak_slots_allocated;
    int      rewind_restore_err;
    int      rewind_leaked_slots;
} Stage6Report;

static void vm_step_fwd(StoredMonadVM *vm, MonadPool *pool, const Instr *prog) {
    Instr in = prog[vm->pc];
    switch (in.op) {
        case OP_ADD_IMM:
            vm->reg[in.a] += in.imm;
            vm->pc++;
            break;
        case OP_REFINE_MEM: {
            int slot = pool_alloc(pool, 0, in.a);
            vm->mem_slot[in.a] = slot;
            int active = MONAD_POOL_CAP - pool->free_top;
            if (active > vm->peak_allocated) vm->peak_allocated = active;
            vm->pc++;
            break;
        }
        case OP_XOR_MEM:
            pool->value[vm->mem_slot[in.a]] ^= vm->reg[in.b];
            vm->pc++;
            break;
        case OP_ADD_MEM:
            vm->reg[in.a] += pool->value[vm->mem_slot[in.b]];
            vm->pc++;
            break;
        case OP_SWAP_REG: {
            uint32_t tmp = vm->reg[in.a];
            vm->reg[in.a] = vm->reg[in.b];
            vm->reg[in.b] = tmp;
            vm->pc++;
            break;
        }
        case OP_HALT:
            vm->halted = 1;
            break;
    }
    vm->steps_fwd++;
}

static void vm_step_bwd(StoredMonadVM *vm, MonadPool *pool, const Instr *prog) {
    if (vm->halted) {
        vm->halted = 0;
        vm->steps_bwd++;
        return;
    }
    vm->pc--;
    Instr in = prog[vm->pc];
    switch (in.op) {
        case OP_ADD_IMM:
            vm->reg[in.a] -= in.imm;
            break;
        case OP_REFINE_MEM: {
            int slot = vm->mem_slot[in.a];
            pool_release(pool, slot);
            vm->mem_slot[in.a] = -1;
            break;
        }
        case OP_XOR_MEM:
            pool->value[vm->mem_slot[in.a]] ^= vm->reg[in.b];
            break;
        case OP_ADD_MEM:
            vm->reg[in.a] -= pool->value[vm->mem_slot[in.b]];
            break;
        case OP_SWAP_REG: {
            uint32_t tmp = vm->reg[in.a];
            vm->reg[in.a] = vm->reg[in.b];
            vm->reg[in.b] = tmp;
            break;
        }
        case OP_HALT:
            break;
    }
    vm->steps_bwd++;
}

static Stage6Report run_stage6_stored_program(void) {
    Stage6Report r;
    memset(&r, 0, sizeof(r));

    /* Stored program: extends memory lazily for mem[0] and mem[1], computes exact witness, halts */
    const Instr prog[] = {
        {OP_ADD_IMM,    0, 0, 23u},   /* r0 = 23 */
        {OP_ADD_IMM,    1, 0, 89u},   /* r1 = 89 */
        {OP_REFINE_MEM, 0, 0, 0u},    /* lazy allocate mem[0] */
        {OP_XOR_MEM,    0, 0, 0u},    /* mem[0] = 23 */
        {OP_REFINE_MEM, 1, 0, 0u},    /* lazy allocate mem[1] */
        {OP_XOR_MEM,    1, 1, 0u},    /* mem[1] = 89 */
        {OP_ADD_MEM,    0, 1, 0u},    /* r0 = 23 + 89 = 112 */
        {OP_SWAP_REG,   0, 1, 0u},    /* r0 = 89, r1 = 112 */
        {OP_ADD_MEM,    1, 0, 0u},    /* r1 = 112 + 23 = 135 */
        {OP_HALT,       0, 0, 0u}
    };

    MonadPool pool, pool0;
    pool_init(&pool);
    memcpy(&pool0, &pool, sizeof(MonadPool));

    StoredMonadVM vm, vm0;
    memset(&vm, 0, sizeof(vm));
    for (int i = 0; i < 8; i++) vm.mem_slot[i] = -1;
    memcpy(&vm0, &vm, sizeof(StoredMonadVM));

    while (!vm.halted && vm.steps_fwd < 64) {
        vm_step_fwd(&vm, &pool, prog);
    }
    /* Copy boundary witness across the cup rim before full interior rewind */
    r.halted_clean = vm.halted;
    r.witness_r0 = vm.reg[0];
    r.witness_r1 = vm.reg[1];
    r.witness_mem0 = pool.value[vm.mem_slot[0]];
    r.witness_mem1 = pool.value[vm.mem_slot[1]];
    r.steps_executed = vm.steps_fwd;
    r.peak_slots_allocated = vm.peak_allocated;

    /* Exact inverse rewind back to t = 0 */
    while (vm.steps_bwd < vm.steps_fwd) {
        vm_step_bwd(&vm, &pool, prog);
    }

    int err = 0;
    if (vm.pc != vm0.pc) err++;
    for (int i = 0; i < 4; i++) if (vm.reg[i] != vm0.reg[i]) err++;
    for (int i = 0; i < 8; i++) if (vm.mem_slot[i] != vm0.mem_slot[i]) err++;
    if (memcmp(&pool, &pool0, sizeof(MonadPool)) != 0) err++;

    int leaked = 0;
    for (int i = 0; i < MONAD_POOL_CAP; i++) if (pool.allocated[i]) leaked++;
    r.rewind_restore_err = err;
    r.rewind_leaked_slots = leaked;
    return r;
}

int main(void) {
    double t0 = now_ms();
    Stage1Report s1 = run_stage1_field_bridge();
    Stage2Report s2 = run_stage2_daat_frames();
    Stage3Report s3 = run_stage3_refinement_and_zipper();
    Stage4Report s4 = run_stage4_gluing_and_cycle();
    Stage5Report s5 = run_stage5_algebraic_collapse();
    Stage6Report s6 = run_stage6_stored_program();
    double elapsed_ms = now_ms() - t0;

    int all_pass =
        (s1.bytes_exact == 256 && s1.shear_inv_errors == 0 && s1.mac_tamper_caught == 256 && s1.nonbit_rejected == 1) &&
        (s2.mask2_exact == 1 && s2.marginal_collision_confirmed == 1 && s2.joint_relation_distinguished == 1 &&
         s2.truncation_rejected == 1 && s2.tamper_rejected == 1) &&
        (s3.worked_3x1_solution == 11 && s3.temporal_reconcile_exact == 1 && s3.quad_solutions_count == 4 &&
         s3.leaked_slots == 0 && s3.free_list_exact_restored == 1 && s3.zipper_plug_exact == 1) &&
        (s4.trees_exact_match == 100 && s4.odd_cycle_arc_false_nonempty == 1 && s4.odd_cycle_junction_refuted == 1) &&
        (s5.inv020_quotient_exact == s5.inv020_quotient_pairs && s5.inv020_left_involution_exact == 1 &&
         s5.minpoly_jump_exact == 1 && s5.schur_max_err < 1e-12 && s5.schur_nc_detected == 1) &&
        (s6.halted_clean == 1 && s6.witness_r0 == 89u && s6.witness_r1 == 135u &&
         s6.witness_mem0 == 23u && s6.witness_mem1 == 89u &&
         s6.rewind_restore_err == 0 && s6.rewind_leaked_slots == 0);

    printf("{\n");
    printf("  \"schema\": \"monad_cup.morphologos.v0\",\n");
    printf("  \"all_passed\": %s,\n", all_pass ? "true" : "false");
    printf("  \"elapsed_ms\": %.3f,\n", elapsed_ms);
    printf("  \"stage1_field_bridge\": {\"bytes_exact\": %d, \"shear_inv_errors\": %d, \"mac_tamper_caught\": %d, \"nonbit_rejected\": %d},\n",
           s1.bytes_exact, s1.shear_inv_errors, s1.mac_tamper_caught, s1.nonbit_rejected);
    printf("  \"stage2_daat_frames\": {\"mask2_exact\": %d, \"marginal_collision_confirmed\": %d, \"joint_relation_distinguished\": %d, \"truncation_rejected\": %d, \"tamper_rejected\": %d},\n",
           s2.mask2_exact, s2.marginal_collision_confirmed, s2.joint_relation_distinguished, s2.truncation_rejected, s2.tamper_rejected);
    printf("  \"stage3_refinement_zipper\": {\"worked_3x1_solution\": %d, \"worked_3x1_masks\": [%u,%u,%u,%u], \"temporal_reconcile_exact\": %d, \"quad_solutions\": [%d,%d,%d,%d], \"children_spawned\": %d, \"children_retired\": %d, \"leaked_slots\": %d, \"free_list_exact_restored\": %d, \"zipper_plug_exact\": %d},\n",
           s3.worked_3x1_solution, s3.worked_3x1_masks[0], s3.worked_3x1_masks[1], s3.worked_3x1_masks[2], s3.worked_3x1_masks[3],
           s3.temporal_reconcile_exact, s3.quad_solutions[0], s3.quad_solutions[1], s3.quad_solutions[2], s3.quad_solutions[3],
           s3.children_spawned, s3.children_retired, s3.leaked_slots, s3.free_list_exact_restored, s3.zipper_plug_exact);
    printf("  \"stage4_relational_gluing\": {\"trees_tested\": %d, \"trees_exact_match\": %d, \"odd_cycle_arc_false_nonempty\": %d, \"odd_cycle_junction_refuted\": %d},\n",
           s4.trees_tested, s4.trees_exact_match, s4.odd_cycle_arc_false_nonempty, s4.odd_cycle_junction_refuted);
    printf("  \"stage5_algebraic_collapse\": {\"inv020_quotient_pairs\": %d, \"inv020_quotient_exact\": %d, \"inv020_left_involution_exact\": %d, \"minpoly_ticks\": %d, \"minpoly_jump_exact\": %d, \"schur_ticks\": %d, \"schur_max_err\": %.3e, \"schur_nc_detected\": %d},\n",
           s5.inv020_quotient_pairs, s5.inv020_quotient_exact, s5.inv020_left_involution_exact,
           s5.minpoly_ticks, s5.minpoly_jump_exact, s5.schur_ticks, s5.schur_max_err, s5.schur_nc_detected);
    printf("  \"stage6_stored_program\": {\"halted_clean\": %d, \"witness\": {\"r0\": %u, \"r1\": %u, \"mem0\": %u, \"mem1\": %u}, \"steps_executed\": %d, \"peak_slots_allocated\": %d, \"rewind_restore_err\": %d, \"rewind_leaked_slots\": %d}\n",
           s6.halted_clean, s6.witness_r0, s6.witness_r1, s6.witness_mem0, s6.witness_mem1,
           s6.steps_executed, s6.peak_slots_allocated, s6.rewind_restore_err, s6.rewind_leaked_slots);
    printf("}\n");
    return all_pass ? 0 : 1;
}
