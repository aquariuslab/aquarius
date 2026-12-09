/* stone.h -- the stone: a boundary-locked reversible flip cavity over F_2.
 *
 * One slab of S coordinate slots, three register banks (u, v, w).  Every slot
 * is stored volume and active compute register at once.  The slab carries the
 * exact bilinear tensor
 *
 *      tau(slab) = sum_s  u_s (x) v_s (x) w_s      over F_2,
 *
 * locked to the matrix-multiplication tensor <M,K,N> for every clock t in Z.
 *
 * INTERIOR (history-free bijection).  At clock t a counter PRF draws
 * (mode p, slot i, partner j, orientation).  With q = p+1, r = p+2 (mod 3):
 *
 *      flip(i,j,p):   reg_q[i] ^= reg_q[j] ;   reg_r[j] ^= reg_r[i]
 *
 * applied when reg_p[i] == reg_p[j].  The draw reads only the clock and the
 * p-bank, which the flip leaves untouched, so every interior step T_t is an
 * involution: T_t(T_t(S)) = S.  The inverse is the same map at the same clock,
 * computed from present state alone, with 0 B of history.
 *
 * BOUNDARY (the demon).  In ST_DEMON mode a stalker watches the cut.  When a
 * group of slots sharing one register holds a linear dependency it folds the
 * dependent slot into the others with interior flips, then exports the one
 * register of that slot which the remaining slab cannot regenerate (the
 * garbage) across the cut and leaves the slot blank.  Each such event lands
 * in the album.  With the album the whole trajectory, demon included, rewinds
 * bit for bit; the album size is the metered logical cost of the descent.
 *
 * ST_PURE mode runs the interior alone: zero-register slots (ghosts) stay in
 * the slab as live registers and nothing crosses the cut.
 *
 * GHOST COPY (theorem T3(d)).  With ghost16 > 0 a tick of ST_PURE is a ghost
 * copy with probability ghost16 / 65536 and a flip otherwise.  A slot z
 * selected by its zero q register takes
 *
 *      copy(z,s,p):   reg_p[z] ^= reg_p[s]        s live, p != q.
 *
 * The draw reads the clock, the zero set of bank q and the live set.  The
 * write leaves all three as they are (z holds a zero q register before and
 * after, so it stays outside the live set), so the move is its own inverse at
 * the same clock, and tau is unchanged because the term of z is zero.  Flips
 * and ghost copies together carry reductions (a flip that leaves a ghost) and
 * plus transitions (two copies and two flips, theorem T3(c)) inside the
 * interior: the album stays empty.
 *
 * RANK CEILING.  A flip whose image holds more than `ceil` live slots is
 * replaced by the identity for that tick.  The rule reads the two states of
 * the involution symmetrically, so each tick remains an involution and the
 * walk stays inside { rank <= ceil } with a reflecting wall.
 */
#ifndef STONE_H
#define STONE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* NEON scan on arm64; -DST_PORTABLE forces the scalar scan, the path every
 * other host takes.  Both produce identical trajectories. */
#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ST_PORTABLE)
#include <arm_neon.h>
#define ST_NEON 1
#else
#define ST_NEON 0
#endif

#define ST_SMAX  128                 /* slots: schoolbook rank up to <5,5,5> = 125 */
#define ST_PAD   (ST_SMAX + 16)
#define ST_DMAX  28                  /* largest dependency folded by the demon     */
#define ST_WORK  8192                /* settle worklist capacity                   */
#define ST_HB    1024                /* occupancy filter buckets per bank          */
#define ST_GOLD  0x9e3779b97f4a7c15ull

typedef uint32_t st_reg;

enum { ST_PURE = 0, ST_DEMON = 1 };
enum { ST_EV_REDUCE = 1, ST_EV_DEAD = 2, ST_EV_PLUS = 3 };

/* One album record: everything the rewind needs for one boundary event. */
typedef struct {
    int64_t t;                 /* clock stamp of the step                      */
    int64_t prev_last_event;   /* demon control register before the event      */
    st_reg  g0, g1;            /* exported registers (garbage)                 */
    uint8_t kind;              /* ST_EV_*                                      */
    uint8_t phase;             /* 0 = before the PRF flip, 1 = after           */
    uint8_t slot;              /* eliminated slot / fresh slot of a plus       */
    uint8_t sigma;             /* shared position / plus orientation           */
    uint8_t alpha;             /* dependent position / zero position           */
    uint8_t nD;                /* size of the absorbing set                    */
    uint8_t prev_min_rank;
    uint8_t l1, l2;            /* plus: the two parent slots                   */
    uint8_t D[ST_DMAX];        /* absorbing slots                              */
    uint8_t pad_[3];
} StEvent;

_Static_assert(sizeof(StEvent) == 64, "album record is one 64-byte line");

typedef struct { uint8_t s, pi, skip; } StWork;

typedef struct {
    /* geometry */
    int M, K, N, S;
    int nbits[3];
    /* the slab */
    st_reg   reg[3][ST_PAD];
    uint8_t  occ[3][ST_HB];    /* registers per hash bucket (derived)          */
    uint64_t elig[3][2];       /* slot shares reg_p with another slot (derived)*/
    uint64_t live[2];          /* all three registers nonzero (derived)        */
    uint64_t zero[3][2];       /* reg_p is zero: ghosts and blanks (derived)   */
    uint64_t valid[2];         /* slots below S                                */
    int      nblk[2];          /* 16-slot blocks in each 64-slot half          */
    int      rank;             /* popcount(live)                               */
    /* clock and keys */
    int64_t  clock;
    int      dir;              /* +1 forward clock, -1 backward clock          */
    uint64_t key, kflip, kplus, kghost;
    /* physics */
    int      mode;             /* ST_PURE / ST_DEMON                           */
    int      zero_share;       /* PURE: zero registers pair with zero registers*/
    int      ghost16;          /* PURE: ghost-copy ticks per 65536 (0 = flips) */
    int      ceil;             /* PURE: reflecting wall on the live-slot count */
    /* demon control registers */
    int      min_rank;
    int64_t  last_event;
    int      band;             /* plus transitions allowed up to min_rank+band */
    int64_t  L_plus;           /* quiet steps before a plus transition         */
    /* album */
    StEvent *album;
    int64_t  album_cap, album_n;
    int      album_overflow;
    /* ledger counters (all return to their start values on full rewind) */
    int64_t  steps, flips, noops, events, reductions, dead, plus_moves, garbage_bits;
    /* interior ledger: ghost copies applied, live-slot gains and losses, wall reflections */
    int64_t  gcopies, ups, downs, bounces;
    /* settle worklist (scratch; empty between steps) */
    StWork   work[ST_WORK];
} StCavity;

/* ------------------------------------------------------------------ PRF */

static inline uint64_t st_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint32_t st_hb(st_reg x) { return (x * 0x9E3779B1u) >> 22; }

static inline void st_bit_set(uint64_t *b, int s) { b[s >> 6] |= 1ull << (s & 63); }
static inline void st_bit_clr(uint64_t *b, int s) { b[s >> 6] &= ~(1ull << (s & 63)); }
static inline int  st_bit_get(const uint64_t *b, int s) { return (int)((b[s >> 6] >> (s & 63)) & 1ull); }

static inline int st_pop128(const uint64_t *b) {
    return __builtin_popcountll(b[0]) + __builtin_popcountll(b[1]);
}

/* k-th set bit of a byte, filled once by st_global_init(). */
static uint8_t st_sel8[256][8];

static inline void st_global_init(void) {
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int b = 0; b < 8; ++b)
            if ((m >> b) & 1) st_sel8[m][k++] = (uint8_t)b;
        for (; k < 8; ++k) st_sel8[m][k] = 0;
    }
}

/* k-th set bit (0-based, ascending slot order); requires k < popcount. */
static inline int st_select128(const uint64_t *b, int k) {
    uint64_t m = b[0];
    int base = 0;
    int pc = __builtin_popcountll(m);
    if (k >= pc) { k -= pc; m = b[1]; base = 64; }
    int ge;
    pc = __builtin_popcountll(m & 0xFFFFFFFFull); ge = -(k >= pc); k -= pc & ge; base += 32 & ge; m >>= (32 & ge);
    pc = __builtin_popcountll(m & 0xFFFFull);     ge = -(k >= pc); k -= pc & ge; base += 16 & ge; m >>= (16 & ge);
    pc = __builtin_popcountll(m & 0xFFull);       ge = -(k >= pc); k -= pc & ge; base += 8 & ge;  m >>= (8 & ge);
    return base + st_sel8[m & 0xFFull][k];
}

static const uint8_t ST_N1[3] = {1, 2, 0};   /* p -> p+1 mod 3 */
static const uint8_t ST_N2[3] = {2, 0, 1};   /* p -> p+2 mod 3 */

static inline int st_elig_total(const StCavity *c) {
    return st_pop128(c->elig[0]) + st_pop128(c->elig[1]) + st_pop128(c->elig[2]);
}

static inline int st_elig_any(const StCavity *c) {
    return (c->elig[0][0] | c->elig[0][1] | c->elig[1][0] | c->elig[1][1] | c->elig[2][0] | c->elig[2][1]) != 0ull;
}

static inline int st_pairable(const StCavity *c, st_reg v) { return v != 0u || c->zero_share; }

/* --------------------------------------------------------------- scans */

#if ST_NEON
/* Exact match mask of up to 64 slots: bit k is set when r[k] == key.
 * Compare four registers per lane group, narrow to bytes, weight each byte by
 * its bit, and fold with pairwise adds.  Zero branches. */
static inline uint64_t st_mask64(const st_reg *r, uint32x4_t vk, int nblk) {
    static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t vb = vld1q_u8(bits);
    uint8x16_t B[4];
    B[0] = B[1] = B[2] = B[3] = vdupq_n_u8(0);
    for (int b = 0; b < nblk; ++b) {
        const st_reg *q = r + 16 * b;
        const uint16x8_t lo = vuzp1q_u16(vreinterpretq_u16_u32(vceqq_u32(vld1q_u32(q), vk)),
                                         vreinterpretq_u16_u32(vceqq_u32(vld1q_u32(q + 4), vk)));
        const uint16x8_t hi = vuzp1q_u16(vreinterpretq_u16_u32(vceqq_u32(vld1q_u32(q + 8), vk)),
                                         vreinterpretq_u16_u32(vceqq_u32(vld1q_u32(q + 12), vk)));
        B[b] = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi)), vb);
    }
    uint8x16_t Q = vpaddq_u8(vpaddq_u8(B[0], B[1]), vpaddq_u8(B[2], B[3]));
    Q = vpaddq_u8(Q, Q);
    return vgetq_lane_u64(vreinterpretq_u64_u8(Q), 0);
}
#endif

/* All slots s with reg_p[s] == key, as an exact 128-bit mask. */
static inline void st_match(const StCavity *c, int p, st_reg key, uint64_t g[2]) {
#if ST_NEON
    const uint32x4_t vk = vdupq_n_u32(key);
    g[0] = st_mask64(c->reg[p], vk, c->nblk[0]) & c->valid[0];
    g[1] = c->nblk[1] ? (st_mask64(c->reg[p] + 64, vk, c->nblk[1]) & c->valid[1]) : 0ull;
#else
    g[0] = g[1] = 0ull;
    for (int s = 0; s < c->S; ++s)
        if (c->reg[p][s] == key) g[s >> 6] |= 1ull << (s & 63);
#endif
}

static inline int st_lowest(const uint64_t *g) {
    return g[0] ? __builtin_ctzll(g[0]) : 64 + __builtin_ctzll(g[1]);
}

/* The one register write primitive: keeps occupancy, eligibility, liveness.
 * The occupancy filter proves most fresh values unique without a scan. */
static inline void st_write(StCavity *c, int s, int p, st_reg nv) {
    const st_reg ov = c->reg[p][s];
    if (ov == nv) return;
    uint64_t g[2];
    if (st_pairable(c, ov)) {
        c->occ[p][st_hb(ov)]--;
        if (st_bit_get(c->elig[p], s)) {              /* s was paired: update its old group */
            st_match(c, p, ov, g);                    /* still includes s */
            if (st_pop128(g) == 2) { st_bit_clr(g, s); st_bit_clr(c->elig[p], st_lowest(g)); }
            st_bit_clr(c->elig[p], s);
        }
    }
    c->reg[p][s] = nv;
    if ((ov == 0u) != (nv == 0u)) c->zero[p][s >> 6] ^= 1ull << (s & 63);
    if (st_pairable(c, nv)) {
        uint8_t *oc = &c->occ[p][st_hb(nv)];
        if ((*oc)++ != 0) {                           /* bucket occupied: a sharer may exist */
            st_match(c, p, nv, g);                    /* now includes s */
            const int n = st_pop128(g);
            if (n >= 2) {
                st_bit_set(c->elig[p], s);
                if (n == 2) { st_bit_clr(g, s); st_bit_set(c->elig[p], st_lowest(g)); }
            }
        }
    }
    const int was = st_bit_get(c->live, s);
    const int now = (c->reg[0][s] != 0u) & (c->reg[1][s] != 0u) & (c->reg[2][s] != 0u);
    if (was != now) {
        if (now) { st_bit_set(c->live, s); c->rank++; }
        else     { st_bit_clr(c->live, s); c->rank--; }
    }
}

/* ----------------------------------------------------- setup and audit */

static inline void st_init(StCavity *c, int M, int K, int N) {
    memset(c, 0, sizeof *c);
    c->M = M; c->K = K; c->N = N;
    c->S = M * K * N;
    c->nbits[0] = M * K; c->nbits[1] = K * N; c->nbits[2] = M * N;
    c->dir = 1;
    const int S = c->S;
    c->valid[0] = S >= 64 ? ~0ull : ((1ull << S) - 1ull);
    c->valid[1] = S <= 64 ? 0ull : (S >= 128 ? ~0ull : ((1ull << (S - 64)) - 1ull));
    c->nblk[0] = S >= 64 ? 4 : (S + 15) / 16;
    c->nblk[1] = S <= 64 ? 0 : (S - 64 + 15) / 16;
}

static inline void st_set_key(StCavity *c, uint64_t key) {
    c->key   = key;
    c->kflip = st_mix64(key ^ 0x666c69705f6b6579ull);
    c->kplus = st_mix64(key ^ 0x706c75735f6b6579ull);
    c->kghost = st_mix64(key ^ 0x67686f73745f6b79ull);
}

/* Recompute every derived bank from the registers alone. */
static inline void st_rebuild(StCavity *c) {
    uint64_t g[2];
    memset(c->occ, 0, sizeof c->occ);
    memset(c->elig, 0, sizeof c->elig);
    memset(c->live, 0, sizeof c->live);
    memset(c->zero, 0, sizeof c->zero);
    c->rank = 0;
    for (int p = 0; p < 3; ++p)
        for (int s = 0; s < c->S; ++s) {
            const st_reg v = c->reg[p][s];
            if (v == 0u) st_bit_set(c->zero[p], s);
            if (!st_pairable(c, v)) continue;
            c->occ[p][st_hb(v)]++;
            st_match(c, p, v, g);
            if (st_pop128(g) >= 2) st_bit_set(c->elig[p], s);
        }
    for (int s = 0; s < c->S; ++s)
        if (c->reg[0][s] && c->reg[1][s] && c->reg[2][s]) { st_bit_set(c->live, s); c->rank++; }
}

/* Schoolbook multiplication: the past boundary Omega. */
static inline void st_load_naive(StCavity *c) {
    memset(c->reg, 0, sizeof c->reg);
    for (int i = 0; i < c->M; ++i)
        for (int k = 0; k < c->K; ++k)
            for (int j = 0; j < c->N; ++j) {
                int s = (i * c->K + k) * c->N + j;
                c->reg[0][s] = 1u << (i * c->K + k);
                c->reg[1][s] = 1u << (k * c->N + j);
                c->reg[2][s] = 1u << (i * c->N + j);
            }
    st_rebuild(c);
}

static inline int st_load_terms(StCavity *c, int R, const st_reg *u, const st_reg *v, const st_reg *w) {
    if (R > c->S) return -1;
    memset(c->reg, 0, sizeof c->reg);
    for (int s = 0; s < R; ++s) { c->reg[0][s] = u[s]; c->reg[1][s] = v[s]; c->reg[2][s] = w[s]; }
    st_rebuild(c);
    return 0;
}

/* Derived banks agree with a from-scratch recomputation: returns mismatches. */
static inline int st_consistency_errors(const StCavity *c) {
    StCavity tmp = *c;
    st_rebuild(&tmp);
    int err = 0;
    err += memcmp(tmp.occ, c->occ, sizeof c->occ) != 0;
    err += memcmp(tmp.elig, c->elig, sizeof c->elig) != 0;
    err += memcmp(tmp.live, c->live, sizeof c->live) != 0;
    err += memcmp(tmp.zero, c->zero, sizeof c->zero) != 0;
    err += tmp.rank != c->rank;
    return err;
}

/* The future boundary Q: exact tensor identity, cell by cell.
 * Returns the number of (a,b) cells whose C-mask differs from <M,K,N>. */
static inline int st_tensor_mismatches(const StCavity *c) {
    const int nA = c->nbits[0], nB = c->nbits[1];
    int mism = 0;
    for (int a = 0; a < nA; ++a) {
        const int i = a / c->K, k1 = a % c->K;
        for (int b = 0; b < nB; ++b) {
            const int k2 = b / c->N, j = b % c->N;
            st_reg acc = 0;
            for (int s = 0; s < c->S; ++s)
                if (((c->reg[0][s] >> a) & 1u) && ((c->reg[1][s] >> b) & 1u)) acc ^= c->reg[2][s];
            const st_reg expect = (k1 == k2) ? (1u << (i * c->N + j)) : 0u;
            mism += (acc != expect);
        }
    }
    return mism;
}

/* --------------------------------------------------------------- album */

static inline StEvent *st_album_push(StCavity *c, int64_t t, int phase, int kind) {
    c->events++;
    if (!c->album) return NULL;
    if (c->album_n >= c->album_cap) { c->album_overflow = 1; return NULL; }
    StEvent *e = &c->album[c->album_n++];
    memset(e, 0, sizeof *e);
    e->t = t;
    e->phase = (uint8_t)phase;
    e->kind = (uint8_t)kind;
    e->prev_last_event = c->last_event;
    e->prev_min_rank = (uint8_t)c->min_rank;
    return e;
}

/* ------------------------------------------------------- the demon */

/* Slot s sits in the group g[0..n) sharing reg_sigma.  When reg_alpha[s] lies
 * in the span of the other members' alpha registers, fold s into that subset
 * D: each x in D absorbs reg_beta[s], slot s goes blank, reg_beta[s] is
 * exported across the cut. */
static inline int st_try(StCavity *c, int64_t t, int phase, int s, int sigma, int alpha,
                         const uint64_t *g, StWork *wl, int *tail) {
    st_reg   bv[64];
    uint64_t bc[64];
    int      bp[64];
    uint8_t  mem[64];
    int nb = 0, nm = 0;
    uint64_t gm[2] = {g[0], g[1]};
    st_bit_clr(gm, s);
    while ((gm[0] | gm[1]) && nm < 64) {
        const int x = st_lowest(gm);
        st_bit_clr(gm, x);
        const int idx = nm;
        mem[nm++] = (uint8_t)x;
        st_reg v = c->reg[alpha][x];
        uint64_t comb = 1ull << idx;
        for (int r = 0; r < nb; ++r)
            if ((v >> bp[r]) & 1u) { v ^= bv[r]; comb ^= bc[r]; }
        if (v == 0u) continue;
        bp[nb] = __builtin_ctz(v); bv[nb] = v; bc[nb] = comb; nb++;
    }
    st_reg v = c->reg[alpha][s];
    uint64_t comb = 0;
    for (int r = 0; r < nb; ++r)
        if ((v >> bp[r]) & 1u) { v ^= bv[r]; comb ^= bc[r]; }
    if (v != 0u) return 0;
    const int nD = __builtin_popcountll(comb);
    if (nD == 0 || nD > ST_DMAX) return 0;

    const int beta = 3 - sigma - alpha;
    const st_reg gbg = c->reg[beta][s];
    StEvent *e = st_album_push(c, t, phase, ST_EV_REDUCE);
    if (e) { e->slot = (uint8_t)s; e->sigma = (uint8_t)sigma; e->alpha = (uint8_t)alpha;
             e->nD = (uint8_t)nD; e->g0 = gbg; }
    int k = 0;
    for (uint64_t m = comb; m; m &= m - 1) {
        const int x = mem[__builtin_ctzll(m)];
        if (e) e->D[k] = (uint8_t)x;
        k++;
        st_write(c, x, beta, c->reg[beta][x] ^ gbg);
        if (*tail < ST_WORK) { wl[*tail].s = (uint8_t)x; wl[*tail].pi = (uint8_t)beta; wl[*tail].skip = 3; (*tail)++; }
    }
    st_write(c, s, 0, 0u); st_write(c, s, 1, 0u); st_write(c, s, 2, 0u);
    c->reductions++;
    c->garbage_bits += c->nbits[beta];
    c->last_event = t;
    return 1;
}

/* A slot holding a zero register contributes nothing to tau: blank it and
 * export its remaining registers. */
static inline void st_dead(StCavity *c, int64_t t, int phase, int s) {
    int alpha = 0;
    while (c->reg[alpha][s] != 0u) alpha++;
    const int a1 = (alpha + 1) % 3, a2 = (alpha + 2) % 3;
    StEvent *e = st_album_push(c, t, phase, ST_EV_DEAD);
    if (e) { e->slot = (uint8_t)s; e->alpha = (uint8_t)alpha; e->g0 = c->reg[a1][s]; e->g1 = c->reg[a2][s]; }
    c->garbage_bits += c->nbits[a1] + c->nbits[a2];
    st_write(c, s, a1, 0u); st_write(c, s, a2, 0u);
    c->dead++;
    c->last_event = t;
}

/* Drain the worklist: each entry is a register whose value just changed. */
static inline void st_settle(StCavity *c, int64_t t, int phase, StWork *wl, int tail) {
    int head = 0;
    while (head < tail) {
        const StWork w = wl[head++];
        const int s = w.s, pi = w.pi;
        const st_reg a = c->reg[0][s], b = c->reg[1][s], d = c->reg[2][s];
        if ((a | b | d) == 0u) continue;
        if (a == 0u || b == 0u || d == 0u) { st_dead(c, t, phase, s); continue; }
        const int a1 = ST_N1[pi], a2 = ST_N2[pi];
        uint64_t g[2];
        /* the eligibility bit says whether s has company in a bank: it gates every scan */
        if (st_bit_get(c->elig[pi], s)) {
            st_match(c, pi, c->reg[pi][s], g);
            if (st_try(c, t, phase, s, pi, a1, g, wl, &tail)) continue;
            if (st_try(c, t, phase, s, pi, a2, g, wl, &tail)) continue;
        }
        if (a1 != w.skip && st_bit_get(c->elig[a1], s)) {
            st_match(c, a1, c->reg[a1][s], g);
            if (st_try(c, t, phase, s, a1, pi, g, wl, &tail)) continue;
        }
        if (a2 != w.skip && st_bit_get(c->elig[a2], s)) {
            st_match(c, a2, c->reg[a2][s], g);
            if (st_try(c, t, phase, s, a2, pi, g, wl, &tail)) continue;
        }
    }
}

/* Fold every dependency present in the slab (used after loading terms). */
static inline void st_reduce_all(StCavity *c, int64_t t, int phase) {
    StWork *wl = c->work;
    int tail = 0;
    for (int s = 0; s < c->S; ++s)
        for (int pi = 0; pi < 3; ++pi) { wl[tail].s = (uint8_t)s; wl[tail].pi = (uint8_t)pi; wl[tail].skip = 3; tail++; }
    st_settle(c, t, phase, wl, tail);
}

/* Plus transition: two slots sharing nothing become three slots that share.
 *   (X1,Y1,W1) + (X2,Y2,W2)  =  (X1+X2,Y1,W1) + (X2,Y1,W1+W2) + (X2,Y2+Y1,W2)
 * The fresh slot holds copies and sums of present registers, so the move is a
 * reversible fan-out: nothing crosses the cut. */
static inline void st_maybe_plus(StCavity *c, int64_t t) {
    if ((t - c->last_event) * c->dir < c->L_plus && st_elig_any(c)) return;
    const int R = c->rank;
    if (R >= c->min_rank + c->band || R >= c->S || R < 2) return;
    const uint64_t r = st_mix64(c->kplus + (uint64_t)t * ST_GOLD);
    const int ia = (int)(((r & 0xFFFFull) * (uint64_t)R) >> 16);
    int ib = (int)((((r >> 16) & 0xFFFFull) * (uint64_t)(R - 1)) >> 16);
    if (ib >= ia) ib++;
    const int o = (int)((((r >> 32) & 0xFFFFull) * 3ull) >> 16);
    const int l1 = st_select128(c->live, ia), l2 = st_select128(c->live, ib);
    const int x = o, y = ST_N1[o], w = ST_N2[o];
    const st_reg X1 = c->reg[x][l1], Y1 = c->reg[y][l1], W1 = c->reg[w][l1];
    const st_reg X2 = c->reg[x][l2], Y2 = c->reg[y][l2], W2 = c->reg[w][l2];
    if (X1 == X2 || Y1 == Y2 || W1 == W2) return;
    int z = 0;
    while (st_bit_get(c->live, z)) z++;
    StEvent *e = st_album_push(c, t, 0, ST_EV_PLUS);
    if (e) { e->slot = (uint8_t)z; e->sigma = (uint8_t)o; e->l1 = (uint8_t)l1; e->l2 = (uint8_t)l2; }
    st_write(c, l1, x, X1 ^ X2);
    st_write(c, z, x, X2);
    st_write(c, z, y, Y1);
    st_write(c, z, w, W1 ^ W2);
    st_write(c, l2, y, Y2 ^ Y1);
    c->plus_moves++;
    c->last_event = t;
    StWork *wl = c->work;
    int tail = 0;
    wl[tail++] = (StWork){(uint8_t)l1, (uint8_t)x, 3};
    wl[tail++] = (StWork){(uint8_t)z,  (uint8_t)x, 3};
    wl[tail++] = (StWork){(uint8_t)z,  (uint8_t)y, 3};
    wl[tail++] = (StWork){(uint8_t)z,  (uint8_t)w, 3};
    wl[tail++] = (StWork){(uint8_t)l2, (uint8_t)y, 3};
    st_settle(c, t, 0, wl, tail);
}

/* ------------------------------------------------------- the interior */

/* PRF draw at clock t.  Reads the p-bank and the clock only. */
static inline int st_flip_choose(const StCavity *c, int64_t t, int *pi, int *pj, int *pp) {
    const uint64_t r = st_mix64(c->kflip + (uint64_t)t * ST_GOLD);
    const int p = (int)(((r & 0xFFFFull) * 3ull) >> 16);
    const int ne = st_pop128(c->elig[p]);
    if (ne == 0) return 0;
    int i = st_select128(c->elig[p], (int)((((r >> 16) & 0xFFFFull) * (uint64_t)ne) >> 16));
    uint64_t g[2];
    st_match(c, p, c->reg[p][i], g);
    st_bit_clr(g, i);                                  /* the other members, ascending */
    const int n1 = st_pop128(g);
    int j = st_select128(g, (int)((((r >> 32) & 0xFFFFull) * (uint64_t)n1) >> 16));
    if ((r >> 48) & 1ull) { int tmp = i; i = j; j = tmp; }
    *pi = i; *pj = j; *pp = p;
    return 1;
}

static inline void st_flip_apply(StCavity *c, int i, int j, int p) {
    const int q = ST_N1[p], r = ST_N2[p];
    st_write(c, i, q, c->reg[q][i] ^ c->reg[q][j]);
    st_write(c, j, r, c->reg[r][j] ^ c->reg[r][i]);
}

/* Ghost-copy draw at clock t.  Reads the zero set of bank q and the live set. */
static inline int st_ghost_choose(const StCavity *c, uint64_t rg, int *pz, int *ps, int *pp) {
    const int q = (int)((((rg >> 16) & 0xFFFFull) * 3ull) >> 16);
    const int nz = st_pop128(c->zero[q]);
    if (nz == 0 || c->rank == 0) return 0;
    *pz = st_select128(c->zero[q], (int)((((rg >> 32) & 0xFFFFull) * (uint64_t)nz) >> 16));
    *pp = ((rg >> 48) & 1ull) ? ST_N2[q] : ST_N1[q];
    *ps = st_select128(c->live, (int)((((rg >> 49) & 0x7FFFull) * (uint64_t)c->rank) >> 15));
    return 1;
}

/* One interior tick T_t of ST_PURE: a ghost copy on a ghost tick, a flip
 * otherwise, the identity at the rank ceiling.  T_t is an involution, so the
 * same call with sign = -1 is the inverse tick and unwinds the ledger. */
static inline void st_tick_pure(StCavity *c, int64_t t, int sign) {
    if (c->ghost16) {
        const uint64_t rg = st_mix64(c->kghost + (uint64_t)t * ST_GOLD);
        if ((int)(rg & 0xFFFFull) < c->ghost16) {
            int z, s, p;
            if (st_ghost_choose(c, rg, &z, &s, &p)) {
                st_write(c, z, p, c->reg[p][z] ^ c->reg[p][s]);
                c->gcopies += sign;
            } else {
                c->noops += sign;
            }
            return;
        }
    }
    int i, j, p;
    if (!st_flip_choose(c, t, &i, &j, &p)) { c->noops += sign; return; }
    const int r0 = c->rank;
    st_flip_apply(c, i, j, p);
    if (c->rank > c->ceil) { st_flip_apply(c, i, j, p); c->bounces += sign; return; }
    c->flips += sign;
    const int d = c->rank - r0;
    if (d) {
        if (sign > 0) { if (d > 0) c->ups += d; else c->downs -= d; }
        else          { if (d > 0) c->downs -= d; else c->ups += d; }
    }
}

/* One step of proper time: the clock moves by dir. */
static inline void st_step(StCavity *c) {
    const int64_t t = c->clock;
    if (c->mode == ST_PURE) {
        st_tick_pure(c, t, +1);
        c->clock += c->dir;
        c->steps++;
        return;
    }
    const int64_t ev0 = c->events;
    if (c->mode == ST_DEMON) st_maybe_plus(c, t);
    int i, j, p;
    if (st_flip_choose(c, t, &i, &j, &p)) {
        st_flip_apply(c, i, j, p);
        c->flips++;
        if (c->mode == ST_DEMON) {
            StWork *wl = c->work;
            wl[0] = (StWork){(uint8_t)i, ST_N1[p], (uint8_t)p};
            wl[1] = (StWork){(uint8_t)j, ST_N2[p], (uint8_t)p};
            st_settle(c, t, 1, wl, 2);
        }
    } else {
        c->noops++;
    }
    if (c->events != ev0 && c->rank < c->min_rank) c->min_rank = c->rank;
    c->clock += c->dir;
    c->steps++;
}

static inline void st_undo_event(StCavity *c, const StEvent *e) {
    const int s = e->slot;
    if (e->kind == ST_EV_REDUCE) {
        const int sigma = e->sigma, alpha = e->alpha, beta = 3 - sigma - alpha;
        st_reg av = 0;
        for (int k = 0; k < e->nD; ++k) av ^= c->reg[alpha][e->D[k]];
        st_write(c, s, sigma, c->reg[sigma][e->D[0]]);
        st_write(c, s, alpha, av);
        st_write(c, s, beta, e->g0);
        for (int k = 0; k < e->nD; ++k) st_write(c, e->D[k], beta, c->reg[beta][e->D[k]] ^ e->g0);
        c->reductions--;
        c->garbage_bits -= c->nbits[beta];
    } else if (e->kind == ST_EV_DEAD) {
        const int a1 = (e->alpha + 1) % 3, a2 = (e->alpha + 2) % 3;
        st_write(c, s, a1, e->g0);
        st_write(c, s, a2, e->g1);
        c->dead--;
        c->garbage_bits -= c->nbits[a1] + c->nbits[a2];
    } else {
        const int x = e->sigma, y = (x + 1) % 3;
        st_write(c, e->l1, x, c->reg[x][e->l1] ^ c->reg[x][s]);
        st_write(c, e->l2, y, c->reg[y][e->l2] ^ c->reg[y][s]);
        st_write(c, s, 0, 0u); st_write(c, s, 1, 0u); st_write(c, s, 2, 0u);
        c->plus_moves--;
    }
    c->last_event = e->prev_last_event;
    c->min_rank = e->prev_min_rank;
    c->events--;
}

/* The exact inverse of st_step.  PURE mode needs no album at all. */
static inline void st_unstep(StCavity *c) {
    const int64_t t = c->clock - c->dir;
    if (c->mode == ST_PURE) {
        st_tick_pure(c, t, -1);
        c->clock = t;
        c->steps--;
        return;
    }
    while (c->album_n > 0 && c->album[c->album_n - 1].t == t && c->album[c->album_n - 1].phase == 1)
        st_undo_event(c, &c->album[--c->album_n]);
    int i, j, p;
    if (st_flip_choose(c, t, &i, &j, &p)) { st_flip_apply(c, i, j, p); c->flips--; }
    else c->noops--;
    while (c->album_n > 0 && c->album[c->album_n - 1].t == t && c->album[c->album_n - 1].phase == 0)
        st_undo_event(c, &c->album[--c->album_n]);
    c->clock = t;
    c->steps--;
}

/* Open a run on the present slab. */
static inline void st_begin(StCavity *c, uint64_t key, int64_t clock0, int dir, int mode,
                            int zero_share, int band, int64_t L_plus) {
    st_set_key(c, key);
    c->clock = clock0;
    c->dir = dir;
    c->mode = mode;
    if (c->zero_share != zero_share) { c->zero_share = zero_share; st_rebuild(c); }
    c->band = band;
    c->L_plus = L_plus;
    c->min_rank = c->rank;
    c->last_event = clock0;
    c->steps = c->flips = c->noops = c->events = c->reductions = c->dead = c->plus_moves = c->garbage_bits = 0;
    c->gcopies = c->ups = c->downs = c->bounces = 0;
    c->ghost16 = 0;
    c->ceil = ST_SMAX;
    c->album_n = 0;
    c->album_overflow = 0;
}

/* Interior parameters of a ST_PURE run: ghost-copy rate and rank ceiling
 * (ceil <= 0 selects no wall).  Call after st_begin. */
static inline void st_interior(StCavity *c, int ghost16, int ceil) {
    c->ghost16 = ghost16;
    c->ceil = ceil > 0 ? ceil : ST_SMAX;
}

/* Phase-space volume of one ghost slot: the triples with at least one zero
 * register,  2^(a+b+c) - (2^a - 1)(2^b - 1)(2^c - 1). */
static inline uint64_t st_ghost_volume(const StCavity *c) {
    const int a = c->nbits[0], b = c->nbits[1], d = c->nbits[2];
    return (1ull << (a + b)) + (1ull << (a + d)) + (1ull << (b + d)) - (1ull << a) - (1ull << b) - (1ull << d) + 1ull;
}

/* A cavity is frozen when no flip and no plus transition is available. */
static inline int st_frozen(const StCavity *c) {
    if (st_elig_any(c)) return 0;
    if (c->mode != ST_DEMON)
        return c->ghost16 == 0 || c->rank == 0 ||
               (c->zero[0][0] | c->zero[0][1] | c->zero[1][0] | c->zero[1][1] | c->zero[2][0] | c->zero[2][1]) == 0ull;
    return (c->rank >= c->min_rank + c->band || c->rank >= c->S || c->rank < 2);
}

/* ------------------------------------------------------------ SHA-256 */

typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } StSha;

static inline uint32_t st_rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }

static inline void st_sha_block(StSha *s, const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) | ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = st_rotr(w[i-15], 7) ^ st_rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = st_rotr(w[i-2], 17) ^ st_rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = st_rotr(e, 6) ^ st_rotr(e, 11) ^ st_rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = st_rotr(a, 2) ^ st_rotr(a, 13) ^ st_rotr(a, 22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static inline void st_sha_init(StSha *s) {
    static const uint32_t H0[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    memcpy(s->h, H0, sizeof H0);
    s->len = 0; s->n = 0;
}

static inline void st_sha_update(StSha *s, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    s->len += len;
    while (len) {
        size_t take = 64 - s->n;
        if (take > len) take = len;
        memcpy(s->buf + s->n, p, take);
        s->n += take; p += take; len -= take;
        if (s->n == 64) { st_sha_block(s, s->buf); s->n = 0; }
    }
}

static inline void st_sha_final(StSha *s, uint8_t out[32]) {
    uint64_t bits = s->len * 8u;
    uint8_t pad = 0x80;
    st_sha_update(s, &pad, 1);
    pad = 0;
    while (s->n != 56) st_sha_update(s, &pad, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
    st_sha_update(s, lb, 8);
    for (int i = 0; i < 8; ++i) {
        out[4*i] = (uint8_t)(s->h[i] >> 24); out[4*i+1] = (uint8_t)(s->h[i] >> 16);
        out[4*i+2] = (uint8_t)(s->h[i] >> 8); out[4*i+3] = (uint8_t)s->h[i];
    }
}

static inline void st_hex(const uint8_t *d, size_t n, char *out) {
    static const char *hx = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) { out[2*i] = hx[d[i] >> 4]; out[2*i+1] = hx[d[i] & 15]; }
    out[2*n] = 0;
}

/* Digest of the complete interior state: three register banks in slot order,
 * little-endian, followed by the clock.  Two machines agree on this digest
 * exactly when they hold the same slab at the same clock. */
static inline void st_state_digest(const StCavity *c, char hex[65]) {
    StSha sh;
    st_sha_init(&sh);
    for (int p = 0; p < 3; ++p)
        for (int s = 0; s < c->S; ++s) {
            const st_reg v = c->reg[p][s];
            const uint8_t le[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
            st_sha_update(&sh, le, 4);
        }
    const uint64_t ck = (uint64_t)c->clock;
    uint8_t le8[8];
    for (int i = 0; i < 8; ++i) le8[i] = (uint8_t)(ck >> (8 * i));
    st_sha_update(&sh, le8, 8);
    uint8_t d[32];
    st_sha_final(&sh, d);
    st_hex(d, 32, hex);
}

/* ----------------------------------------------- Pass H 16-byte carrier */

/* v1 portable 56-bit codec, bit-compatible with the on-disk reference
 * (ipr_softspace_hybrid/src/pure_softspace_core.c, enc_v1_56b / dec_v1_56b):
 * 56 payload bits and one trit in four IEEE-754 normal-shell lanes. */
typedef struct { uint32_t c0, c1, c2, c3; } StParticle;

static inline StParticle st_ph_enc(uint64_t bits56, uint32_t trit, uint32_t gidx) {
    const uint32_t lo32 = (uint32_t)(bits56 & 0xFFFFFFFFull) ^ (gidx * 2654435761u + 0x9E3779B9u);
    const uint32_t hi24 = (uint32_t)((bits56 >> 32) & 0xFFFFFFull) ^ ((gidx * 2246822519u + 0x85EBCA6Bu) & 0xFFFFFFu);
    const uint32_t sec  = (uint32_t)(((bits56 >> 54) & 0x3ull) | ((trit % 3u) << 2));
    StParticle p;
    p.c0 = 0x3F000000u | (lo32 & 0x007FFFFFu);
    p.c1 = 0x3F000000u | (((lo32 >> 23) | ((hi24 & 0x3FFFu) << 9)) & 0x007FFFFFu);
    p.c2 = 0x3F000000u | (((hi24 >> 14) | (sec << 10)) & 0x007FFFFFu);
    p.c3 = ((lo32 >> 16) ^ (hi24 << 8) ^ gidx);
    return p;
}

static inline uint64_t st_ph_dec(StParticle p, uint32_t gidx, uint32_t *trit, uint32_t *ok) {
    const uint32_t m0 = p.c0 & 0x007FFFFFu, m1 = p.c1 & 0x007FFFFFu, m2 = p.c2 & 0x007FFFFFu;
    const uint32_t lo32_e = m0 | ((m1 & 0x1FFu) << 23);
    const uint32_t hi24_e = ((m1 >> 9) & 0x3FFFu) | ((m2 & 0x3FFu) << 14);
    const uint32_t sec = (m2 >> 10) & 0xFu;
    const uint32_t lo32 = lo32_e ^ (gidx * 2654435761u + 0x9E3779B9u);
    const uint32_t hi24 = (hi24_e ^ ((gidx * 2246822519u + 0x85EBCA6Bu) & 0xFFFFFFu)) & 0xFFFFFFu;
    if (trit) *trit = (sec >> 2) % 3u;
    if (ok) *ok = (p.c3 == ((lo32_e >> 16) ^ (hi24_e << 8) ^ gidx)) &&
                  ((p.c0 >> 23) == 0x7Eu) && ((p.c1 >> 23) == 0x7Eu) && ((p.c2 >> 23) == 0x7Eu);
    return ((uint64_t)lo32) | (((uint64_t)hi24) << 32);
}

#endif /* STONE_H */
