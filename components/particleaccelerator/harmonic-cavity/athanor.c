/* athanor.c -- the furnace that works the stone (stone.h).
 *
 *   athanor trace      M K N mode zshare dir key steps every band L
 *   athanor selftest
 *   athanor crystal    M K N key steps back band L
 *   athanor thermal    M K N key steps burn zshare
 *   athanor hunt       M K N [options]          (--export-candidates: JSONL on stdout)
 *   athanor farm       M K N [options]          lineage farm with isolated-vertex retirement
 *   athanor interior   M K N [options]          one dual-clock orbit of the zero-album interior
 *   athanor border     IN.json M K N OUT.json   border a scheme with schoolbook terms
 *   athanor vectors    FILE                     sealed digests of the independent model
 *   athanor recipes    FILE KEY [--audit-all]   re-run sealed hunts, compare champions
 *   athanor verify     [--negative-control] CERT...   tensor gate + canonical SHA-256
 *   athanor sha256     FILE...
 *   athanor seal-check MANIFEST
 *
 * Strict ISO C11 + pthreads, zero external dependencies.
 */
#define _DARWIN_C_SOURCE
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "stone.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#endif

/* ------------------------------------------------------------ utilities */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Bytes this process has written to disk, from the operating system's own
 * counter (macOS rusage ri_diskio_byteswritten, Linux /proc/self/io). */
static uint64_t disk_bytes_written(void) {
#ifdef __APPLE__
    struct rusage_info_v2 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *)&ri) == 0) return ri.ri_diskio_byteswritten;
    return UINT64_MAX;
#else
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return UINT64_MAX;
    char line[128];
    uint64_t wb = UINT64_MAX;
    while (fgets(line, sizeof line, f)) {
        unsigned long long x;
        if (sscanf(line, "write_bytes: %llu", &x) == 1) wb = (uint64_t)x;
    }
    fclose(f);
    return wb;
#endif
}

typedef struct { st_reg u, v, w; } Term;

static int cmp_term(const void *pa, const void *pb) {
    const Term *a = (const Term *)pa, *b = (const Term *)pb;
    if (a->u != b->u) return a->u < b->u ? -1 : 1;
    if (a->v != b->v) return a->v < b->v ? -1 : 1;
    if (a->w != b->w) return a->w < b->w ? -1 : 1;
    return 0;
}

/* Live terms of a register image, in canonical sorted order. */
static int sorted_terms(int S, const st_reg reg[3][ST_SMAX], Term *out) {
    int n = 0;
    for (int s = 0; s < S; ++s)
        if (reg[0][s] && reg[1][s] && reg[2][s]) { out[n].u = reg[0][s]; out[n].v = reg[1][s]; out[n].w = reg[2][s]; n++; }
    qsort(out, (size_t)n, sizeof(Term), cmp_term);
    return n;
}

static uint64_t terms_hash(const Term *t, int n) {
    uint64_t h = 0x243f6a8885a308d3ull ^ (uint64_t)n;
    for (int i = 0; i < n; ++i) {
        h = st_mix64(h ^ t[i].u);
        h = st_mix64(h ^ ((uint64_t)t[i].v << 1));
        h = st_mix64(h ^ ((uint64_t)t[i].w << 2));
    }
    return h;
}

static void load_into(StCavity *c, int M, int K, int N, const Term *t, int n) {
    st_reg u[ST_SMAX], v[ST_SMAX], w[ST_SMAX];
    for (int i = 0; i < n; ++i) { u[i] = t[i].u; v[i] = t[i].v; w[i] = t[i].w; }
    st_init(c, M, K, N);
    st_load_terms(c, n, u, v, w);
}

/* SHA-256 of the canonical payload, byte-identical to the on-disk oracle
 * fmm_verify.py: json.dumps({M,K,N,rank,u,v,w}, separators=(",",":")). */
static void payload_sha(int M, int K, int N, const Term *t, int R, char hex[65]) {
    size_t cap = 128 + (size_t)R * 3 * 12;
    char *buf = (char *)malloc(cap);
    int n = snprintf(buf, cap, "{\"M\":%d,\"K\":%d,\"N\":%d,\"rank\":%d,\"u\":[", M, K, N, R);
    for (int i = 0; i < R; ++i) n += snprintf(buf + n, cap - (size_t)n, i ? ",%u" : "%u", t[i].u);
    n += snprintf(buf + n, cap - (size_t)n, "],\"v\":[");
    for (int i = 0; i < R; ++i) n += snprintf(buf + n, cap - (size_t)n, i ? ",%u" : "%u", t[i].v);
    n += snprintf(buf + n, cap - (size_t)n, "],\"w\":[");
    for (int i = 0; i < R; ++i) n += snprintf(buf + n, cap - (size_t)n, i ? ",%u" : "%u", t[i].w);
    n += snprintf(buf + n, cap - (size_t)n, "]}");
    StSha sh;
    uint8_t d[32];
    st_sha_init(&sh);
    st_sha_update(&sh, buf, (size_t)n);
    st_sha_final(&sh, d);
    st_hex(d, 32, hex);
    free(buf);
}

static int total_nnz(const Term *t, int R) {
    int z = 0;
    for (int i = 0; i < R; ++i)
        z += __builtin_popcount(t[i].u) + __builtin_popcount(t[i].v) + __builtin_popcount(t[i].w);
    return z;
}

/* Minimal reader for the on-disk certificate schema. */
static long json_int(const char *buf, const char *key) {
    char pat[32];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p = strchr(p, ':');
    return p ? strtol(p + 1, NULL, 10) : -1;
}

static int json_array(const char *buf, const char *key, st_reg *out, int cap) {
    char pat[32];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++;
    int n = 0;
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == ']' || *p == 0) break;
        char *end;
        unsigned long x = strtoul(p, &end, 10);
        if (end == p) return -1;
        if (n < cap) out[n] = (st_reg)x;
        n++;
        p = end;
    }
    return n;
}

static int json_str(const char *buf, const char *key, char *out, size_t cap) {
    char pat[48];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), '"');
    if (!p) return -1;
    const char *e = strchr(p + 1, '"');
    if (!e || (size_t)(e - p - 1) >= cap) return -1;
    memcpy(out, p + 1, (size_t)(e - p - 1));
    out[e - p - 1] = 0;
    return 0;
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    return buf;
}

static int load_cert(const char *path, int *M, int *K, int *N, Term *t) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    st_reg u[ST_SMAX], v[ST_SMAX], w[ST_SMAX];
    *M = (int)json_int(buf, "M"); *K = (int)json_int(buf, "K"); *N = (int)json_int(buf, "N");
    int nu = json_array(buf, "u", u, ST_SMAX), nv = json_array(buf, "v", v, ST_SMAX), nw = json_array(buf, "w", w, ST_SMAX);
    free(buf);
    if (nu <= 0 || nu != nv || nu != nw || nu > ST_SMAX) return -1;
    for (int i = 0; i < nu; ++i) { t[i].u = u[i]; t[i].v = v[i]; t[i].w = w[i]; }
    return nu;
}

/* Bits of the slab (three banks plus the clock) that differ from a saved
 * origin: after a full rewind this is the measured interior_bits_erased. */
static int64_t slab_distance(const StCavity *c, const st_reg origin[3][ST_PAD], int64_t clock0) {
    int64_t bits = __builtin_popcountll((uint64_t)c->clock ^ (uint64_t)clock0);
    for (int p = 0; p < 3; ++p)
        for (int s = 0; s < ST_SMAX; ++s) bits += __builtin_popcount(c->reg[p][s] ^ origin[p][s]);
    return bits;
}

/* Snapshot of a slab at a step boundary. */
typedef struct {
    int     rank;
    int64_t steps, clock, events;
    st_reg  reg[3][ST_SMAX];
} Snap;

static void snap_take(Snap *sn, const StCavity *c) {
    sn->rank = c->rank; sn->steps = c->steps; sn->clock = c->clock; sn->events = c->events;
    for (int p = 0; p < 3; ++p) memcpy(sn->reg[p], c->reg[p], sizeof(st_reg) * ST_SMAX);
}

static void snap_digest(const Snap *sn, int M, int K, int N, char hex[65]) {
    StCavity c;
    st_init(&c, M, K, N);
    for (int p = 0; p < 3; ++p) memcpy(c.reg[p], sn->reg[p], sizeof(st_reg) * ST_SMAX);
    c.clock = sn->clock;
    st_state_digest(&c, hex);
}

/* Pass H vault audit: every slot of a slab image goes through the 16-byte
 * carrier and back.  trit: 0 live, 1 ghost, 2 blank. */
static int vault_roundtrip_errors(int S, const int nbits[3], const st_reg reg[3][ST_SMAX], StParticle *vault, int *nparticles) {
    int errs = 0, np = 0;
    const int wide = (nbits[0] + nbits[1] + nbits[2]) > 56;
    for (int s = 0; s < S; ++s) {
        const st_reg u = reg[0][s], v = reg[1][s], w = reg[2][s];
        const uint32_t trit = (u && v && w) ? 0u : ((u | v | w) ? 1u : 2u);
        uint32_t tr, ok;
        if (!wide) {
            const uint64_t pay = (uint64_t)u | ((uint64_t)v << nbits[0]) | ((uint64_t)w << (nbits[0] + nbits[1]));
            StParticle p = st_ph_enc(pay, trit, (uint32_t)s);
            if (vault) vault[np] = p;
            np++;
            const uint64_t back = st_ph_dec(p, (uint32_t)s, &tr, &ok);
            errs += (back != pay) || (tr != trit) || !ok;
        } else {
            const uint64_t pay0 = (uint64_t)u | ((uint64_t)v << nbits[0]);
            StParticle p0 = st_ph_enc(pay0, trit, (uint32_t)(2 * s));
            StParticle p1 = st_ph_enc((uint64_t)w, trit, (uint32_t)(2 * s + 1));
            if (vault) { vault[np] = p0; vault[np + 1] = p1; }
            np += 2;
            errs += (st_ph_dec(p0, (uint32_t)(2 * s), &tr, &ok) != pay0) || (tr != trit) || !ok;
            errs += (st_ph_dec(p1, (uint32_t)(2 * s + 1), &tr, &ok) != (uint64_t)w) || (tr != trit) || !ok;
        }
    }
    if (nparticles) *nparticles = np;
    return errs;
}

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

/* ---------------------------------------------------------------- trace */

/* Open a cavity on the schoolbook slab, or on the terms of a certificate
 * followed by blank slots.  Returns 0 on success. */
static int origin_cavity(StCavity *c, int M, int K, int N, const char *origin) {
    if (M < 1 || K < 1 || N < 1 || M * K * N > ST_SMAX || M * K > 32 || K * N > 32 || M * N > 32) return -1;
    if (!origin || !*origin || !strcmp(origin, "schoolbook")) {
        st_init(c, M, K, N);
        st_load_naive(c);
        return 0;
    }
    Term t[ST_SMAX];
    int cm, ck, cn;
    const int n = load_cert(origin, &cm, &ck, &cn, t);
    if (n < 0 || cm != M || ck != K || cn != N || n > M * K * N) return -1;
    load_into(c, M, K, N, t, n);
    return 0;
}

static int cmd_trace(int argc, char **argv) {
    if (argc < 11) { fprintf(stderr, "trace M K N mode zshare dir key steps every band L [ghost16 ceil [origin.json]]\n"); return 2; }
    const int M = atoi(argv[0]), K = atoi(argv[1]), N = atoi(argv[2]);
    const int mode = atoi(argv[3]), zshare = atoi(argv[4]), dir = atoi(argv[5]);
    const uint64_t key = strtoull(argv[6], NULL, 0);
    const int64_t steps = atoll(argv[7]), every = atoll(argv[8]);
    const int band = atoi(argv[9]);
    const int64_t L = atoll(argv[10]);
    const int ghost16 = argc > 11 ? atoi(argv[11]) : 0, ceil = argc > 12 ? atoi(argv[12]) : 0;
    const char *origin = argc > 13 ? argv[13] : NULL;
    const int interior = ghost16 || ceil || origin;
    static StCavity c;
    if (origin_cavity(&c, M, K, N, origin) != 0) { fprintf(stderr, "trace: origin unreadable for <%d,%d,%d>\n", M, K, N); return 2; }
    st_begin(&c, key, dir > 0 ? 0 : -1, dir, mode, zshare, band, L);
    st_interior(&c, ghost16, ceil);
    char hex[65];
    for (int64_t n = 0; n <= steps; ++n) {
        if (n % every == 0 || n == steps) {
            st_state_digest(&c, hex);
            printf("n=%" PRId64 " t=%" PRId64 " rank=%d flips=%" PRId64 " red=%" PRId64 " dead=%" PRId64 " plus=%" PRId64 " gbits=%" PRId64,
                   n, c.clock, c.rank, c.flips, c.reductions, c.dead, c.plus_moves, c.garbage_bits);
            if (interior)
                printf(" gc=%" PRId64 " up=%" PRId64 " down=%" PRId64 " bounce=%" PRId64, c.gcopies, c.ups, c.downs, c.bounces);
            printf(" %s\n", hex);
        }
        if (n < steps) st_step(&c);
    }
    return 0;
}

/* -------------------------------------------------------------- crystal */

typedef struct {
    int M, K, N;
    uint64_t key;
    int64_t steps, back;
    int band;
    int64_t L;
    /* results */
    int rank0, rank_n, rank_pre, ghosts_pre;
    int tensor_n, tensor_pre, tensor_0;
    int inv_err_demon, inv_err_pre, replay_err, consistency_err, ledger_residue;
    int64_t events, reductions, dead, plus_moves, garbage_bits, flips, noops, album_bytes;
    int overflow;
    double wall_s;
    char d0[65], dn[65], dpre[65], dback[65], d0b[65], dn2[65];
    int64_t erased;            /* slab bits the rewinds fail to restore (measured) */
} Crystal;

/* The full arc on one slab:
 *   t = 0 --demon, album--> t = n  --rewind--> t = 0  --pure interior--> t = -k
 *   --> t = 0 --demon replay--> t = n.                                        */
static void run_crystal(Crystal *x) {
    const double w0 = now_s();
    StCavity c;
    st_init(&c, x->M, x->K, x->N);
    st_load_naive(&c);
    int64_t cap = x->steps / 2 + 4096;
    if (cap > (1 << 22)) cap = 1 << 22;
    StEvent *album = (StEvent *)malloc((size_t)cap * sizeof(StEvent));
    st_begin(&c, x->key, 0, +1, ST_DEMON, 0, x->band, x->L);
    c.album = album; c.album_cap = cap;
    x->rank0 = c.rank;
    st_state_digest(&c, x->d0);
    st_reg origin[3][ST_PAD];
    memcpy(origin, c.reg, sizeof origin);

    for (int64_t n = 0; n < x->steps; ++n) st_step(&c);
    st_state_digest(&c, x->dn);
    x->rank_n = c.rank;
    x->tensor_n = st_tensor_mismatches(&c);
    x->consistency_err = st_consistency_errors(&c);
    x->events = c.events; x->reductions = c.reductions; x->dead = c.dead; x->plus_moves = c.plus_moves;
    x->garbage_bits = c.garbage_bits; x->flips = c.flips; x->noops = c.noops;
    x->album_bytes = c.album_n * (int64_t)sizeof(StEvent);
    x->overflow = c.album_overflow;

    for (int64_t n = 0; n < x->steps; ++n) st_unstep(&c);
    st_state_digest(&c, x->dback);
    x->erased = slab_distance(&c, (const st_reg (*)[ST_PAD])origin, 0);
    x->inv_err_demon = (strcmp(x->d0, x->dback) != 0) || x->erased != 0;
    x->ledger_residue = (c.events != 0) + (c.reductions != 0) + (c.dead != 0) + (c.plus_moves != 0) +
                        (c.garbage_bits != 0) + (c.flips != 0) + (c.noops != 0) + (c.album_n != 0) + (c.steps != 0);
    x->tensor_0 = st_tensor_mismatches(&c);
    x->consistency_err += st_consistency_errors(&c);

    /* prehistory: the interior alone, past t = 0 */
    c.mode = ST_PURE;
    for (int64_t n = 0; n < x->back; ++n) st_unstep(&c);
    st_state_digest(&c, x->dpre);
    x->rank_pre = c.rank;
    x->tensor_pre = st_tensor_mismatches(&c);
    int ghosts = 0;
    for (int s = 0; s < c.S; ++s) {
        const st_reg any = c.reg[0][s] | c.reg[1][s] | c.reg[2][s];
        if (any && !st_bit_get(c.live, s)) ghosts++;
    }
    x->ghosts_pre = ghosts;
    for (int64_t n = 0; n < x->back; ++n) st_step(&c);
    st_state_digest(&c, x->d0b);
    const int64_t erased_pre = slab_distance(&c, (const st_reg (*)[ST_PAD])origin, 0);
    x->erased += erased_pre;
    x->inv_err_pre = (strcmp(x->d0, x->d0b) != 0) || erased_pre != 0;
    x->consistency_err += st_consistency_errors(&c);

    /* replay the demon arc from the recovered origin */
    st_begin(&c, x->key, 0, +1, ST_DEMON, 0, x->band, x->L);
    c.album = NULL;
    for (int64_t n = 0; n < x->steps; ++n) st_step(&c);
    st_state_digest(&c, x->dn2);
    x->replay_err = strcmp(x->dn, x->dn2) != 0;
    free(album);
    x->wall_s = now_s() - w0;
}

static void print_crystal(const Crystal *x, FILE *f) {
    fprintf(f,
        "{\n  \"experiment\": \"prehistory_crystal\",\n  \"tensor\": [%d,%d,%d],\n  \"key\": \"0x%016" PRIx64 "\",\n"
        "  \"arc\": \"t=0 -> +%" PRId64 " (demon, album) -> 0 (rewind) -> -%" PRId64 " (pure interior) -> 0 -> +%" PRId64 " (demon replay)\",\n"
        "  \"band\": %d,\n  \"L_plus\": %" PRId64 ",\n"
        "  \"rank_at_t0\": %d,\n  \"rank_at_tn\": %d,\n  \"rank_at_prehistory\": %d,\n  \"ghosts_at_prehistory\": %d,\n"
        "  \"tensor_mismatches\": {\"t_n\": %d, \"t_0_after_rewind\": %d, \"t_prehistory\": %d},\n"
        "  \"inv_err_demon_rewind\": %d,\n  \"inv_err_prehistory_roundtrip\": %d,\n  \"replay_err\": %d,\n"
        "  \"interior_bits_erased\": %" PRId64 ",\n"
        "  \"derived_bank_consistency_errors\": %d,\n  \"ledger_counters_nonzero_after_rewind\": %d,\n"
        "  \"interior_flips\": %" PRId64 ",\n  \"idle_ticks\": %" PRId64 ",\n"
        "  \"boundary_events\": %" PRId64 ",\n  \"reductions\": %" PRId64 ",\n  \"dead_terms\": %" PRId64 ",\n  \"plus_transitions\": %" PRId64 ",\n"
        "  \"garbage_bits_exported\": %" PRId64 ",\n  \"album_bytes\": %" PRId64 ",\n  \"album_overflow\": %d,\n"
        "  \"digest_t0\": \"%s\",\n  \"digest_tn\": \"%s\",\n  \"digest_prehistory\": \"%s\",\n"
        "  \"digest_t0_after_rewind\": \"%s\",\n  \"digest_t0_after_prehistory\": \"%s\",\n  \"digest_tn_replay\": \"%s\",\n"
        "  \"wall_s\": %.4f\n}\n",
        x->M, x->K, x->N, x->key, x->steps, x->back, x->steps, x->band, x->L,
        x->rank0, x->rank_n, x->rank_pre, x->ghosts_pre,
        x->tensor_n, x->tensor_0, x->tensor_pre,
        x->inv_err_demon, x->inv_err_pre, x->replay_err, x->erased, x->consistency_err, x->ledger_residue,
        x->flips, x->noops, x->events, x->reductions, x->dead, x->plus_moves,
        x->garbage_bits, x->album_bytes, x->overflow,
        x->d0, x->dn, x->dpre, x->dback, x->d0b, x->dn2, x->wall_s);
}

static int cmd_crystal(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "crystal M K N key steps back band L\n"); return 2; }
    Crystal x;
    memset(&x, 0, sizeof x);
    x.M = atoi(argv[0]); x.K = atoi(argv[1]); x.N = atoi(argv[2]);
    x.key = strtoull(argv[3], NULL, 0);
    x.steps = atoll(argv[4]); x.back = atoll(argv[5]);
    x.band = atoi(argv[6]); x.L = atoll(argv[7]);
    const uint64_t d0 = disk_bytes_written();
    run_crystal(&x);
    const uint64_t d1 = disk_bytes_written();
    print_crystal(&x, stdout);
    fprintf(stderr, "external_disk_bytes=%" PRIu64 "\n", d1 - d0);
    return (x.inv_err_demon | x.inv_err_pre | x.replay_err | x.tensor_n | x.tensor_0 | x.tensor_pre |
            x.consistency_err | x.ledger_residue | x.overflow) ? 1 : 0;
}

/* ------------------------------------------------------------- selftest */

static int selftest_phase2(void);

static int cmd_selftest(void) {
    static const int fmt[][3] = {{2,2,2},{2,2,3},{2,3,3},{3,3,3},{3,3,4},{4,4,4},{3,4,5},{4,4,5},{5,5,5}};
    int fails = 0;
    const uint64_t d0 = disk_bytes_written();
    for (size_t f = 0; f < sizeof fmt / sizeof fmt[0]; ++f) {
        Crystal x;
        memset(&x, 0, sizeof x);
        x.M = fmt[f][0]; x.K = fmt[f][1]; x.N = fmt[f][2];
        x.key = 0xA1C4E3110000ull + f;
        x.back = 50000; x.band = 2; x.L = 300;
        /* lengthen the demon arc until the album carries real boundary events */
        for (x.steps = 200000;; x.steps *= 4) {
            run_crystal(&x);
            if (x.events >= 64 || x.steps >= 3200000) break;
        }
        const int bad = x.inv_err_demon | x.inv_err_pre | x.replay_err | x.tensor_n | x.tensor_0 | x.tensor_pre |
                        x.consistency_err | x.ledger_residue | x.overflow | (x.erased != 0);
        fails += bad != 0;
        printf("[%s] <%d,%d,%d> %" PRId64 " steps, rank %d -> %d | prehistory t=-%" PRId64 " rank %d (%d ghosts) | inv_err=%d/%d "
               "interior_bits_erased=%" PRId64 " replay_err=%d tensor=%d/%d/%d bank=%d ledger=%d | events=%" PRId64
               " gbits=%" PRId64 " album=%" PRId64 " B | %.2fs\n",
               bad ? "FAIL" : "PASS", x.M, x.K, x.N, x.steps, x.rank0, x.rank_n, x.back, x.rank_pre, x.ghosts_pre,
               x.inv_err_demon, x.inv_err_pre, x.erased, x.replay_err, x.tensor_n, x.tensor_0, x.tensor_pre,
               x.consistency_err, x.ledger_residue, x.events, x.garbage_bits, x.album_bytes, x.wall_s);
    }
    /* negative_control: alter one exported bit inside the album, then rewind.
     * The erasure meter must report unrecovered slab bits. */
    {
        static StCavity c;
        st_init(&c, 3, 3, 3);
        st_load_naive(&c);
        const int64_t cap = 1 << 16, n_steps = 200000;
        StEvent *album = (StEvent *)malloc((size_t)cap * sizeof(StEvent));
        st_begin(&c, 0xC0117801ull, 0, +1, ST_DEMON, 0, 1, 100);
        c.album = album; c.album_cap = cap;
        st_reg origin[3][ST_PAD];
        memcpy(origin, c.reg, sizeof origin);
        for (int64_t n = 0; n < n_steps; ++n) st_step(&c);
        const int64_t n_events = c.album_n;
        int64_t hit = -1;
        for (int64_t e = c.album_n - 1; e >= 0 && hit < 0; --e)
            if (album[e].kind == ST_EV_REDUCE) hit = e;
        if (hit >= 0) album[hit].g0 ^= 1u;
        for (int64_t n = 0; n < n_steps; ++n) st_unstep(&c);
        const int64_t unrecovered = slab_distance(&c, (const st_reg (*)[ST_PAD])origin, 0);
        const int ok = hit >= 0 && unrecovered > 0 && !c.album_overflow;
        printf("[%s] negative_control: 1 altered album bit (event %" PRId64 " of %" PRId64 ") -> %" PRId64 " slab bits unrecovered after rewind\n",
               ok ? "PASS" : "FAIL", hit, n_events, unrecovered);
        fails += !ok;
        free(album);
    }
    /* Pass H carrier: random payloads and every slab image of one run. */
    int ph_err = 0;
    uint64_t z = 0x5EEDull;
    for (uint32_t i = 0; i < 200000; ++i) {
        z = st_mix64(z + ST_GOLD);
        const uint64_t pay = z & 0xFFFFFFFFFFFFFFull;
        const uint32_t trit = (uint32_t)(z >> 60) % 3u;
        uint32_t tr, ok;
        const uint64_t back = st_ph_dec(st_ph_enc(pay, trit, i), i, &tr, &ok);
        ph_err += (back != pay) || (tr != trit) || !ok;
    }
    printf("[%s] pass_h 16-byte carrier: 200000 random particles, pass_h_decode_errors=%d\n", ph_err ? "FAIL" : "PASS", ph_err);
    fails += ph_err != 0;
    fails += selftest_phase2();
    const uint64_t d1 = disk_bytes_written();
    printf("external_disk_bytes=%" PRIu64 "\n", d1 - d0);
    printf("%s\n", fails ? "SELFTEST FAIL" : "SELFTEST PASS");
    return fails ? 1 : 0;
}

/* -------------------------------------------------------------- thermal */

/* The interior alone, no stalker: where does an erasure-free walk sit?
 *
 * With --ghost g the walk also draws ghost copies (theorem T3(d)); every
 * tick stays an involution, so the uniform law on the component is stationary
 * (theorem T6) and the ghost sector is free: each non-live slot ranges over
 * all G triples with a zero register (theorem T9).  The long-run weight of the
 * states with r live slots is then  N_r * G^(S-r) / (S-r)!  with N_r the
 * number of r-term schemes of the component.
 *
 * --sample e --walks W adds the collision census: W independent keys sample
 * the multiset of slots every e steps; two independent stationary samples of
 * a uniform law on N states coincide with probability 1/N, so
 * N = (pairs of samples from different walks) / (coincidences among them). */
typedef struct {
    /* in */
    int M, K, N, zshare, ghost16, ceil, id, live_only;
    const char *origin;
    uint64_t key;
    int64_t steps, burn, every;
    /* out */
    int64_t hist[ST_SMAX + 1];
    int64_t flips, noops, gcopies, ups, downs, bounces;
    int S, minr, rank0, rank_end, tens, bank, inv_err, bad;
    uint64_t ghost_volume;
    uint64_t *samp;
    int64_t nsamp, cap;
    double wall;
} Walk;

static inline uint64_t slot_hash(st_reg u, st_reg v, st_reg w) {
    return st_mix64(st_mix64(((uint64_t)u << 32) | v) ^ ((uint64_t)w * ST_GOLD + 0x632be59bd9b4e019ull));
}

static void *walk_run(void *arg) {
    Walk *x = (Walk *)arg;
    static _Thread_local StCavity c;
    x->bad = origin_cavity(&c, x->M, x->K, x->N, x->origin) != 0;
    if (x->bad) return NULL;
    st_begin(&c, x->key, 0, +1, ST_PURE, x->zshare, 0, 0);
    st_interior(&c, x->ghost16, x->ceil);
    x->S = c.S;
    x->ghost_volume = st_ghost_volume(&c);
    x->rank0 = x->minr = c.rank;
    memset(x->hist, 0, sizeof x->hist);
    char d0[65], d1[65];
    st_state_digest(&c, d0);
    const double w0 = now_s();
    for (int64_t n = 0; n < x->steps; ++n) {
        st_step(&c);
        if (c.rank < x->minr) x->minr = c.rank;
        if (n < x->burn) continue;
        x->hist[c.rank]++;
        if (x->every > 0 && (n - x->burn) % x->every == 0 && x->nsamp < x->cap) {
            uint64_t h = 0;
            for (int s = 0; s < c.S; ++s) {
                if (x->live_only && !st_bit_get(c.live, s)) continue;
                h += slot_hash(c.reg[0][s], c.reg[1][s], c.reg[2][s]);
            }
            x->samp[x->nsamp++] = ((uint64_t)c.rank << 56) | ((h & 0xFFFFFFFFFFFFFull) << 4) | (uint64_t)x->id;
        }
    }
    x->wall = now_s() - w0;
    x->tens = st_tensor_mismatches(&c);
    x->bank = st_consistency_errors(&c);
    x->rank_end = c.rank;
    x->flips = c.flips; x->noops = c.noops; x->gcopies = c.gcopies; x->ups = c.ups; x->downs = c.downs; x->bounces = c.bounces;
    for (int64_t n = 0; n < x->steps; ++n) st_unstep(&c);
    st_state_digest(&c, d1);
    x->inv_err = (strcmp(d0, d1) != 0) || c.flips || c.noops || c.gcopies || c.ups || c.downs || c.bounces || c.steps;
    return NULL;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : (x > y);
}

static int cmd_thermal(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "thermal M K N key steps burn zshare [--ghost g16] [--ceil r] [--from cert.json] [--sample every] [--walks W]\n");
        return 2;
    }
    enum { WMAX = 16 };
    static Walk W[WMAX];
    memset(W, 0, sizeof W);
    const int M = atoi(argv[0]), K = atoi(argv[1]), N = atoi(argv[2]);
    const uint64_t key = strtoull(argv[3], NULL, 0);
    const int64_t steps = atoll(argv[4]), burn = atoll(argv[5]);
    const int zshare = atoi(argv[6]);
    int ghost16 = 0, ceil = 0, walks = 1;
    int64_t every = 0;
    const char *origin = NULL;
    for (int i = 7; i < argc; ++i) {
        if (!strcmp(argv[i], "--ghost") && i + 1 < argc) ghost16 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ceil") && i + 1 < argc) ceil = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--from") && i + 1 < argc) origin = argv[++i];
        else if (!strcmp(argv[i], "--sample") && i + 1 < argc) every = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--walks") && i + 1 < argc) walks = atoi(argv[++i]);
        else { fprintf(stderr, "thermal: unknown option %s\n", argv[i]); return 2; }
    }
    if (walks < 1 || walks > WMAX || steps < 1 || burn < 0 || burn >= steps) { fprintf(stderr, "thermal: walks 1..%d, burn < steps\n", WMAX); return 2; }
    setpriority(PRIO_PROCESS, 0, 5);
    const int64_t per = every > 0 ? (steps - burn + every - 1) / every : 0;
    if (per * walks > (1ll << 25)) { fprintf(stderr, "thermal: %lld samples exceed the 2^25 budget; raise --sample\n", (long long)(per * walks)); return 2; }
    const uint64_t disk0 = disk_bytes_written();
    pthread_t th[WMAX];
    for (int w = 0; w < walks; ++w) {
        Walk *x = &W[w];
        x->M = M; x->K = K; x->N = N; x->zshare = zshare; x->ghost16 = ghost16; x->ceil = ceil; x->id = w;
        x->live_only = ghost16 > 0;
        x->origin = origin; x->key = key + (uint64_t)w; x->steps = steps; x->burn = burn; x->every = every;
        x->cap = per;
        x->samp = per ? (uint64_t *)malloc((size_t)per * sizeof(uint64_t)) : NULL;
        if (per && !x->samp) { fprintf(stderr, "thermal: sample allocation\n"); return 4; }
        if (walks > 1) pthread_create(&th[w], NULL, walk_run, x);
        else walk_run(x);
    }
    if (walks > 1)
        for (int w = 0; w < walks; ++w) pthread_join(th[w], NULL);
    const uint64_t disk1 = disk_bytes_written();

    static int64_t hist[ST_SMAX + 1];
    memset(hist, 0, sizeof hist);
    int bad = 0, minr = ST_SMAX + 1, tens = 0, bank = 0, inv_err = 0;
    int64_t flips = 0, noops = 0, gcopies = 0, ups = 0, downs = 0, bounces = 0, nsamp = 0;
    double rate = 0.0;
    for (int w = 0; w < walks; ++w) {
        const Walk *x = &W[w];
        if (x->bad) { fprintf(stderr, "thermal: origin unreadable\n"); return 2; }
        for (int r = 0; r <= ST_SMAX; ++r) hist[r] += x->hist[r];
        if (x->minr < minr) minr = x->minr;
        tens += x->tens; bank += x->bank; inv_err += x->inv_err;
        flips += x->flips; noops += x->noops; gcopies += x->gcopies; ups += x->ups; downs += x->downs; bounces += x->bounces;
        nsamp += x->nsamp;
        rate += (double)x->steps / (x->wall > 1e-9 ? x->wall : 1e-9);
    }
    bad = tens | bank | inv_err;
    const int S = W[0].S;
    const uint64_t G = W[0].ghost_volume;
    double mean = 0.0;
    int64_t tot = 0;
    for (int r = 0; r <= S; ++r) { mean += (double)r * (double)hist[r]; tot += hist[r]; }
    mean /= (double)(tot ? tot : 1);

    printf("{\n  \"experiment\": \"erasure_free_interior\",\n  \"tensor\": [%d,%d,%d],\n  \"origin\": \"%s\",\n  \"zero_share\": %d,\n"
           "  \"ghost16\": %d,\n  \"rank_ceiling\": %d,\n  \"walks\": %d,\n  \"key\": \"0x%016" PRIx64 "\",\n  \"steps\": %" PRId64 ",\n  \"burn_in\": %" PRId64 ",\n"
           "  \"interior_flips\": %" PRId64 ",\n  \"idle_ticks\": %" PRId64 ",\n  \"ghost_copies\": %" PRId64 ",\n"
           "  \"interior_plus_transitions\": %" PRId64 ",\n  \"interior_reductions\": %" PRId64 ",\n  \"wall_reflections\": %" PRId64 ",\n"
           "  \"slots\": %d,\n  \"origin_rank\": %d,\n  \"min_rank_visited\": %d,\n  \"rank_at_end\": %d,\n  \"mean_rank\": %.6f,\n"
           "  \"ghost_phase_space\": %" PRIu64 ",\n  \"entropy_per_ghost_bits\": %.6f,\n"
           "  \"tensor_mismatches\": %d,\n  \"derived_bank_consistency_errors\": %d,\n  \"inv_err\": %d,\n"
           "  \"boundary_bits_exported\": 0,\n  \"album_bytes\": 0,\n  \"external_disk_bytes\": %" PRIu64 ",\n  \"steps_per_s\": %.0f,\n  \"rank_histogram\": {",
           M, K, N, origin ? origin : "schoolbook", zshare, ghost16, ceil, walks, key, steps, burn, flips, noops, gcopies, ups, downs, bounces,
           S, W[0].rank0, minr, W[0].rank_end, mean, G, log2((double)G), tens, bank, inv_err, disk1 - disk0, rate);
    int first = 1;
    for (int r = 0; r <= S; ++r)
        if (hist[r]) { printf("%s\"%d\": %" PRId64, first ? "" : ", ", r, hist[r]); first = 0; }
    printf("},\n  \"time_fraction\": {");
    first = 1;
    for (int r = 0; r <= S; ++r)
        if (hist[r]) { printf("%s\"%d\": %.8f", first ? "" : ", ", r, (double)hist[r] / (double)tot); first = 0; }
    printf("}");
    if (walks > 1) {
        printf(",\n  \"time_fraction_per_walk\": [");
        for (int w = 0; w < walks; ++w) {
            int64_t t = 0;
            for (int r = 0; r <= S; ++r) t += W[w].hist[r];
            printf("%s{", w ? ", " : "");
            first = 1;
            for (int r = 0; r <= S; ++r)
                if (hist[r]) { printf("%s\"%d\": %.8f", first ? "" : ", ", r, (double)W[w].hist[r] / (double)(t ? t : 1)); first = 0; }
            printf("}");
        }
        printf("]");
    }

    if (nsamp > 0) {
        uint64_t *all = (uint64_t *)malloc((size_t)nsamp * sizeof(uint64_t));
        if (!all) { fprintf(stderr, "thermal: merge allocation\n"); return 4; }
        int64_t at = 0;
        static int64_t per_rank[ST_SMAX + 1][WMAX];
        memset(per_rank, 0, sizeof per_rank);
        for (int w = 0; w < walks; ++w) {
            memcpy(all + at, W[w].samp, (size_t)W[w].nsamp * sizeof(uint64_t));
            for (int64_t i = 0; i < W[w].nsamp; ++i) per_rank[W[w].samp[i] >> 56][w]++;
            at += W[w].nsamp;
        }
        qsort(all, (size_t)nsamp, sizeof(uint64_t), cmp_u64);
        static double cross[ST_SMAX + 1], same[ST_SMAX + 1];
        static int64_t distinct[ST_SMAX + 1];
        memset(cross, 0, sizeof cross); memset(same, 0, sizeof same); memset(distinct, 0, sizeof distinct);
        for (int64_t i = 0; i < nsamp;) {
            int64_t j = i, m[WMAX] = {0};
            while (j < nsamp && (all[j] >> 4) == (all[i] >> 4)) { m[all[j] & 15]++; j++; }
            const int r = (int)(all[i] >> 56);
            double tot_m = 0.0, sq = 0.0, sm = 0.0;
            for (int w = 0; w < walks; ++w) { tot_m += (double)m[w]; sq += (double)m[w] * (double)m[w]; sm += (double)m[w] * (double)(m[w] - 1) / 2.0; }
            cross[r] += (tot_m * tot_m - sq) / 2.0;
            same[r] += sm;
            distinct[r]++;
            i = j;
        }
        printf(",\n  \"collision_census\": {\n    \"sampled\": \"%s\",\n    \"sample_every\": %" PRId64 ",\n    \"samples\": %" PRId64 ",\n    \"per_rank\": [\n",
               ghost16 > 0 ? "multiset of live slots" : "multiset of all slots", every, nsamp);
        static double est[ST_SMAX + 1];
        memset(est, 0, sizeof est);
        first = 1;
        for (int r = 0; r <= S; ++r) {
            double n_r = 0.0, sq = 0.0, sp = 0.0;
            for (int w = 0; w < walks; ++w) { const double n = (double)per_rank[r][w]; n_r += n; sq += n * n; sp += n * (n - 1.0) / 2.0; }
            if (n_r == 0.0) continue;
            const double pc = (n_r * n_r - sq) / 2.0;
            est[r] = cross[r] > 0.0 ? pc / cross[r] : 0.0;
            printf("%s      {\"rank\": %d, \"samples\": %.0f, \"distinct\": %" PRId64 ", \"cross_walk_pairs\": %.0f, \"cross_walk_coincidences\": %.0f, "
                   "\"states_estimate\": %.1f, \"relative_sigma\": %.4f, \"same_walk_pairs\": %.0f, \"same_walk_coincidences\": %.0f, \"same_walk_estimate\": %.1f}",
                   first ? "" : ",\n", r, n_r, distinct[r], pc, cross[r], est[r], cross[r] > 0.0 ? 1.0 / sqrt(cross[r]) : 0.0,
                   sp, same[r], same[r] > 0.0 ? sp / same[r] : 0.0);
            first = 0;
        }
        printf("\n    ]");
        if (ghost16 > 0) {
            /* counting law of the free ghost sector: p(r) / p(r+1) = N_r * G / (N_(r+1) * (S - r)) */
            printf(",\n    \"counting_law\": [");
            first = 1;
            for (int r = 0; r < S; ++r) {
                if (!hist[r] || !hist[r + 1]) continue;
                const double measured = (double)hist[r] / (double)hist[r + 1];
                printf("%s\n      {\"ranks\": [%d, %d], \"time_ratio_measured\": %.6f, \"schemes_ratio_from_time\": %.6g",
                       first ? "" : ",", r, r + 1, measured, (double)G / ((double)(S - r) * measured));
                if (est[r] > 0.0 && est[r + 1] > 0.0)
                    printf(", \"time_ratio_from_collision_census\": %.6f", est[r] * (double)G / (est[r + 1] * (double)(S - r)));
                printf("}");
                first = 0;
            }
            printf("\n    ]");
        }
        printf("\n  }");
        free(all);
    }
    printf("\n}\n");
    for (int w = 0; w < walks; ++w) free(W[w].samp);
    return bad ? 1 : 0;
}

/* ----------------------------------------------------------------- hunt */

#define POOL_MAX 64
#define SELF_MAX 16
#define LINEAGE_MAX 256

/* A self is the law of one Depth-1 sub-cavity.
 *   f:band:L , b:band:L    the stalker on the t >= 0 / t <= -1 half-orbit (album-backed)
 *   F:band:g , B:band:g    the zero-album interior on the same half-orbits: flips and ghost
 *                          copies at rate g/65536 under the wall anchor_rank + band        */
enum { SELF_STALKER = 0, SELF_INTERIOR = 1 };
typedef struct { int dir, band, kind, ghost16; int64_t L; } SelfSpec;

static int parse_selves(const char *selves, SelfSpec *spec, char tok_out[][48]) {
    char buf[1024], *save = NULL;
    int n = 0;
    snprintf(buf, sizeof buf, "%s", selves);
    for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        char d;
        int band;
        long long x;
        if (n >= SELF_MAX || sscanf(tok, "%c:%d:%lld", &d, &band, &x) != 3 || !strchr("fbFB", d) || band < 0 || x < 0) return -1;
        spec[n].dir = (d == 'b' || d == 'B') ? -1 : +1;
        spec[n].kind = (d == 'F' || d == 'B') ? SELF_INTERIOR : SELF_STALKER;
        spec[n].band = band;
        spec[n].L = spec[n].kind == SELF_STALKER ? (int64_t)x : 0;
        spec[n].ghost16 = spec[n].kind == SELF_INTERIOR ? (int)(x > 65535 ? 65535 : x) : 0;
        if (tok_out) snprintf(tok_out[n], 48, "%s", tok);
        n++;
    }
    return n;
}

typedef struct {
    int round, self, dir, band, kind, ghost16, anchor_rank, new_rank;
    int64_t L, steps_to_best, events, album_bytes, garbage_bits, reductions, plus_moves;
    int64_t gcopies, ups, downs, bounces;
    uint64_t key;
    int replay_err, inv_err, tensor_mism, ledger_residue;
    int64_t bits_unrecovered;
    char anchor_sha[65], new_sha[65];
    int parent;    /* admission that produced the anchor; -1 = the origin slab */
    int audited;   /* 1 when this burst was replayed and rewound */
} Link;

typedef struct {
    /* in */
    int M, K, N, nterms, target, id;
    int anchor_link;   /* admission that produced the anchor; -1 = the origin slab */
    Term anchor[ST_SMAX];
    uint64_t key;
    SelfSpec spec;
    int64_t steps;
    int64_t iso_grace; /* >= 0: retire a stalker burst whose best-rank scheme holds zero eligible flips for this many steps */
    /* out */
    Snap best;
    int64_t steps_done, flips, noops, events, reductions, dead, plus_moves, garbage_bits;
    int64_t gcopies, ups, downs, bounces;
    int frozen, isolated;
    double wall_s;
    /* --audit-all: the sub-cavity replays and rewinds its own candidate */
    int audit_all, self_audited;
    Link self_link;
} Job;

static void job_begin(StCavity *c, const Job *j) {
    const int64_t clock0 = j->spec.dir > 0 ? 0 : -1;
    if (j->spec.kind == SELF_INTERIOR) {
        st_begin(c, j->key, clock0, j->spec.dir, ST_PURE, 0, 0, 0);
        st_interior(c, j->spec.ghost16, j->nterms + j->spec.band);
    } else {
        st_begin(c, j->key, clock0, j->spec.dir, ST_DEMON, 0, j->spec.band, j->spec.L);
    }
}

/* Replay the burst that produced an admission, then rewind it to its anchor:
 * replay parity and inverse parity, bit for bit.  A stalker burst carries its
 * album; an interior burst rewinds from present state alone. */
static void audit_link(const Job *j, Link *lk) {
    StCavity c;
    load_into(&c, j->M, j->K, j->N, j->anchor, j->nterms);
    job_begin(&c, j);
    StEvent *album = NULL;
    if (j->spec.kind == SELF_STALKER) {
        const int64_t cap = j->best.events + 64;
        album = (StEvent *)malloc((size_t)cap * sizeof(StEvent));
        c.album = album; c.album_cap = cap;
    }
    char d0[65], dn[65], dexp[65], dback[65];
    st_state_digest(&c, d0);
    st_reg origin[3][ST_PAD];
    memcpy(origin, c.reg, sizeof origin);
    const int64_t clock0 = c.clock;
    for (int64_t n = 0; n < j->best.steps; ++n) st_step(&c);
    st_state_digest(&c, dn);
    snap_digest(&j->best, j->M, j->K, j->N, dexp);
    lk->replay_err = (strcmp(dn, dexp) != 0) || c.album_overflow;
    lk->tensor_mism = st_tensor_mismatches(&c);
    lk->events = c.events; lk->album_bytes = c.album_n * (int64_t)sizeof(StEvent);
    lk->garbage_bits = c.garbage_bits; lk->reductions = c.reductions; lk->plus_moves = c.plus_moves;
    lk->gcopies = c.gcopies; lk->ups = c.ups; lk->downs = c.downs; lk->bounces = c.bounces;
    for (int64_t n = 0; n < j->best.steps; ++n) st_unstep(&c);
    st_state_digest(&c, dback);
    lk->bits_unrecovered = slab_distance(&c, (const st_reg (*)[ST_PAD])origin, clock0);
    lk->inv_err = (strcmp(d0, dback) != 0) || lk->bits_unrecovered != 0;
    lk->ledger_residue = (c.events != 0) + (c.reductions != 0) + (c.dead != 0) + (c.plus_moves != 0) +
                         (c.garbage_bits != 0) + (c.flips != 0) + (c.noops != 0) + (c.album_n != 0) + (c.steps != 0) +
                         (c.gcopies != 0) + (c.ups != 0) + (c.downs != 0) + (c.bounces != 0);
    free(album);
}

static void *job_run(void *arg) {
    Job *j = (Job *)arg;
    const double w0 = now_s();
    StCavity c;
    load_into(&c, j->M, j->K, j->N, j->anchor, j->nterms);
    job_begin(&c, j);
    snap_take(&j->best, &c);
    j->frozen = 0;
    j->isolated = 0;
    const int watch_iso = j->iso_grace >= 0 && j->spec.kind == SELF_STALKER;
    int64_t iso_since = -1;
    Snap iso;
    for (int64_t n = 0; n < j->steps; ++n) {
        st_step(&c);
        if (c.rank < j->best.rank) { snap_take(&j->best, &c); iso_since = -1; }
        else if (c.rank == j->best.rank && (c.steps & 0x3FFF) == 0) snap_take(&j->best, &c);
        if (j->best.rank <= j->target) break;
        if (watch_iso) {
            /* an isolated vertex: the best-rank scheme holds zero eligible flips (theorem T8(a)) */
            if (iso_since < 0 && c.rank == j->best.rank && !st_elig_any(&c)) { iso_since = n; snap_take(&iso, &c); }
            if (iso_since >= 0 && n - iso_since >= j->iso_grace) { j->best = iso; j->isolated = 1; break; }
        }
        if ((n & 1023) == 0) {
            if (g_stop) break;
            if (st_frozen(&c)) { j->frozen = 1; break; }
        }
    }
    j->steps_done = c.steps; j->flips = c.flips; j->noops = c.noops; j->events = c.events;
    j->reductions = c.reductions; j->dead = c.dead; j->plus_moves = c.plus_moves; j->garbage_bits = c.garbage_bits;
    j->gcopies = c.gcopies; j->ups = c.ups; j->downs = c.downs; j->bounces = c.bounces;
    j->self_audited = 0;
    if (j->audit_all && j->best.steps > 0) {
        memset(&j->self_link, 0, sizeof j->self_link);
        audit_link(j, &j->self_link);
        j->self_audited = 1;
    }
    j->wall_s = now_s() - w0;
    return NULL;
}

typedef struct {
    int rank, n;
    Term t[POOL_MAX][ST_SMAX];
    uint64_t hash[POOL_MAX];
    int link[POOL_MAX];   /* admission that produced each member; -1 = the origin slab */
} Pool;

/* champion of the most recent hunt in this process (read by cmd_recipes) */
static char g_last_sha[65];
static int  g_last_rank;
static uint64_t g_last_disk;
static int64_t  g_last_erased;
/* ancestry of that champion: its own path of admissions back to the origin slab */
static int      g_last_anc_links, g_last_anc_audited, g_last_chain_breaks;
static int64_t  g_last_anc_gbits;

/* Coordinates of one Depth-0 admission. */
static void link_fill(Link *a, const Job *j, int round, int k, const Term *t, int n) {
    a->round = round; a->self = k; a->dir = j->spec.dir; a->band = j->spec.band; a->L = j->spec.L;
    a->kind = j->spec.kind; a->ghost16 = j->spec.ghost16;
    a->key = j->key; a->anchor_rank = j->nterms; a->new_rank = n; a->steps_to_best = j->best.steps;
    a->parent = j->anchor_link;
    payload_sha(j->M, j->K, j->N, j->anchor, j->nterms, a->anchor_sha);
    payload_sha(j->M, j->K, j->N, t, n, a->new_sha);
}

/* Every Depth-0 admission of a hunt, in order of admission. */
typedef struct { Link *v; int n, cap; } LinkLog;

static int linklog_push(LinkLog *g, const Link *a) {
    if (g->n == g->cap) {
        g->cap = g->cap ? 2 * g->cap : 256;
        Link *grown = (Link *)realloc(g->v, (size_t)g->cap * sizeof(Link));
        if (!grown) { fprintf(stderr, "admission log allocation\n"); exit(4); }
        g->v = grown;
    }
    g->v[g->n] = *a;
    return g->n++;
}

static void link_json(FILE *f, const Link *lk, const char *tail) {
    fprintf(f, "    {\"round\": %d, \"self\": %d, \"law\": \"%s\", \"clock\": \"%s\", \"band\": %d, \"L_plus\": %" PRId64 ", \"ghost16\": %d, "
               "\"key\": \"0x%016" PRIx64 "\", \"rank\": [%d, %d], \"steps_to_seal\": %" PRId64 ", \"replayed_and_rewound\": %d, "
               "\"boundary_events\": %" PRId64 ", \"album_bytes\": %" PRId64 ", \"garbage_bits\": %" PRId64 ", "
               "\"ghost_copies\": %" PRId64 ", \"interior_plus\": %" PRId64 ", \"interior_reductions\": %" PRId64 ", \"wall_reflections\": %" PRId64 ", "
               "\"replay_err\": %d, \"inv_err\": %d, \"anchor_sha256\": \"%s\", \"sealed_sha256\": \"%s\"}%s\n",
            lk->round, lk->self, lk->kind == SELF_INTERIOR ? "interior" : "stalker", lk->dir > 0 ? "t>0" : "t<0", lk->band, lk->L,
            lk->ghost16, lk->key, lk->anchor_rank, lk->new_rank, lk->steps_to_best, lk->audited, lk->events, lk->album_bytes,
            lk->garbage_bits, lk->gcopies, lk->ups, lk->downs, lk->bounces, lk->replay_err, lk->inv_err, lk->anchor_sha, lk->new_sha, tail);
}

static void usage_hunt(void) {
    fprintf(stderr,
        "hunt M K N [--from cert.json] [--selves f:1:300,b:1:3000,...] [--rounds R] [--steps N]\n"
        "           [--seconds T] [--target r] [--seed X] [--nice n] [--out cert.json] [--receipt r.json]\n"
        "           [--retire-iso G] [--stall-rounds k] [--export-candidates] [--audit-all] [--quiet]\n"
        "   selves: f:band:L b:band:L = stalker on t>=0 / t<=-1;  F:band:g B:band:g = zero-album interior,\n"
        "           ghost copies at rate g/65536 under the wall anchor_rank + band\n");
}

/* One JSON line across the cut: a sealed candidate and the audit that sealed it. */
static int64_t emit_candidate(FILE *f, int M, int K, int N, const Term *t, int R, const Link *lk) {
    int64_t n = 0;
    n += fprintf(f, "{\"type\":\"candidate\",\"tensor\":[%d,%d,%d],\"field\":\"F_2\",\"rank\":%d,\"sha256\":\"%s\","
                    "\"round\":%d,\"self\":%d,\"clock\":\"%s\",\"band\":%d,\"L_plus\":%" PRId64 ",\"key\":\"0x%016" PRIx64 "\","
                    "\"anchor_rank\":%d,\"anchor_sha256\":\"%s\",\"steps_to_seal\":%" PRId64 ","
                    "\"tensor_mismatches\":%d,\"replay_err\":%d,\"inv_err\":%d,\"u\":[",
                 M, K, N, R, lk->new_sha, lk->round, lk->self, lk->dir > 0 ? "t>0" : "t<0", lk->band, lk->L, lk->key,
                 lk->anchor_rank, lk->anchor_sha, lk->steps_to_best, lk->tensor_mism, lk->replay_err, lk->inv_err);
    for (int i = 0; i < R; ++i) n += fprintf(f, i ? ",%u" : "%u", t[i].u);
    n += fprintf(f, "],\"v\":[");
    for (int i = 0; i < R; ++i) n += fprintf(f, i ? ",%u" : "%u", t[i].v);
    n += fprintf(f, "],\"w\":[");
    for (int i = 0; i < R; ++i) n += fprintf(f, i ? ",%u" : "%u", t[i].w);
    n += fprintf(f, "]}\n");
    fflush(f);
    return n;
}

/* A certificate in the corpus schema plus a reproduce line. */
static int write_cert(const char *path, int M, int K, int N, const Term *t, int R, const char *origin, int origin_rank,
                      const char *sha, double wall, int64_t flips, int64_t steps, uint64_t disk, int inv_errors, const char *repro) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return -1; }
    fprintf(f, "{\n  \"M\": %d,\n  \"K\": %d,\n  \"N\": %d,\n  \"field\": \"F_2\",\n  \"rank\": %d,\n  \"naive_rank\": %d,\n"
               "  \"discovered_from\": \"%s\",\n  \"origin_rank\": %d,\n  \"nnz\": %d,\n  \"sha256\": \"%s\",\n"
               "  \"wall_s\": %.4f,\n  \"total_flips\": %" PRId64 ",\n  \"total_steps\": %" PRId64 ",\n"
               "  \"disk_bytes_during_search\": %" PRIu64 ",\n  \"inv_errors\": %d,\n  \"engine\": \"fable-alchemical-quest/crucible/athanor\",\n"
               "  \"reproduce\": \"%s\",\n",
            M, K, N, R, M * K * N, origin, origin_rank, total_nnz(t, R), sha, wall, flips, steps, disk, inv_errors, repro);
    fprintf(f, "  \"u\": [");
    for (int i = 0; i < R; ++i) fprintf(f, i ? ", %u" : "%u", t[i].u);
    fprintf(f, "],\n  \"v\": [");
    for (int i = 0; i < R; ++i) fprintf(f, i ? ", %u" : "%u", t[i].v);
    fprintf(f, "],\n  \"w\": [");
    for (int i = 0; i < R; ++i) fprintf(f, i ? ", %u" : "%u", t[i].w);
    fprintf(f, "]\n}\n");
    fclose(f);
    return 0;
}

typedef struct {
    int M, K, N;
    const char *from, *out, *receipt, *selves;
    int rounds, target, export_jsonl, audit_all, audit_promotions, quiet, stall_rounds;
    int64_t steps, iso_grace;
    double seconds;
    uint64_t seed;
} HuntArgs;

static void hunt_defaults(HuntArgs *a) {
    memset(a, 0, sizeof *a);
    a->selves = "f:1:300,b:1:3000,f:3:300,b:3:3000";
    a->rounds = 1000000;
    a->steps = 4000000;
    a->seconds = 60.0;
    a->seed = 0x0FAB1E5EEDull;
    a->audit_promotions = 1;
    a->iso_grace = -1;
}

enum { END_ROUNDS = 0, END_TARGET, END_ISOLATED, END_STALLED, END_TIME, END_SIGNAL };
static const char *const END_NAME[] = {"rounds", "target", "isolated_vertex", "stalled", "time", "signal"};

typedef struct {
    int rc, rank, origin_rank, rounds_done, champ_round, end, champ_flip_slots;
    int final_mism, inv_total, replay_total, chain_breaks, fail_closed;
    int anc_links, anc_audited;
    int64_t anc_gbits, anc_steps, anc_events, anc_album;
    int64_t steps, flips, events, gbits, erased, promotions, pool_adds;
    uint64_t disk;
    double wall;
    char sha[65], repro[768];
    Term champ[ST_SMAX];
} HuntResult;

typedef struct {
    Pool pool;
    Job jobs[SELF_MAX];
    Link lineage[LINEAGE_MAX];
    StParticle vault[2 * ST_SMAX];
    StCavity cav;
} HuntCtx;

/* The reentrant hunt: Depth 0 pool, Depth 1 selves, promotion gates, ancestry.
 * Every piece of state lives in a private context, so several hunts can run
 * side by side as the lineages of a farm. */
static int hunt_run(const HuntArgs *a, HuntResult *res) {
    const int M = a->M, K = a->K, N = a->N;
    memset(res, 0, sizeof *res);
    res->rc = 2;
    if (M < 1 || K < 1 || N < 1 || M * K * N > ST_SMAX || M * K > 32 || K * N > 32 || M * N > 32) {
        if (!a->quiet) fprintf(stderr, "format exceeds the slab\n");
        return 2;
    }
    SelfSpec spec[SELF_MAX];
    const int nself = parse_selves(a->selves, spec, NULL);
    if (nself <= 0) { if (!a->quiet) usage_hunt(); return 2; }

    HuntCtx *x = (HuntCtx *)calloc(1, sizeof(HuntCtx));
    if (!x) { fprintf(stderr, "hunt context allocation\n"); return 4; }
    Pool *pool = &x->pool;
    Job *jobs = x->jobs;
    Link *lineage = x->lineage;
    Term *champ = res->champ;
    int nlinks = 0;
    LinkLog adm = {NULL, 0, 0};
    int champ_link = -1;
    char origin[256], origin_sha[65];

    /* Depth 0 starts from the past boundary or from a verified anchor. */
    {
        StCavity *c = &x->cav;
        if (a->from) {
            Term t[ST_SMAX];
            int cm, ck, cn;
            int n = load_cert(a->from, &cm, &ck, &cn, t);
            if (n < 0 || cm != M || ck != K || cn != N) {
                if (!a->quiet) fprintf(stderr, "cannot load %s for <%d,%d,%d>\n", a->from, M, K, N);
                free(x);
                return 2;
            }
            load_into(c, M, K, N, t, n);
            st_begin(c, 0, 0, +1, ST_DEMON, 0, 0, 0);
            st_reduce_all(c, -1, 1);
            snprintf(origin, sizeof origin, "%s", a->from);
        } else {
            st_init(c, M, K, N);
            st_load_naive(c);
            snprintf(origin, sizeof origin, "schoolbook");
        }
        if (st_tensor_mismatches(c) != 0) {
            if (!a->quiet) fprintf(stderr, "origin fails the tensor oracle\n");
            free(x);
            return 3;
        }
        st_reg img[3][ST_SMAX];
        for (int p = 0; p < 3; ++p) memcpy(img[p], c->reg[p], sizeof img[p]);
        pool->rank = sorted_terms(c->S, (const st_reg (*)[ST_SMAX])img, pool->t[0]);
        pool->hash[0] = terms_hash(pool->t[0], pool->rank);
        pool->link[0] = -1;
        pool->n = 1;
        payload_sha(M, K, N, pool->t[0], pool->rank, origin_sha);
    }
    const int origin_rank = pool->rank;
    const int S = M * K * N;
    const int slab_bits = S * (M * K + K * N + M * N);
    /* The champion is always the latest sealed promotion (or the origin). */
    int champ_rank = pool->rank, champ_round = -1;
    memcpy(champ, pool->t[0], sizeof(Term) * (size_t)pool->rank);

    int64_t tot_steps = 0, tot_flips = 0, tot_noops = 0, tot_events = 0, tot_red = 0, tot_dead = 0, tot_plus = 0, tot_gbits = 0;
    int64_t tot_gc = 0, tot_ups = 0, tot_downs = 0, tot_bounces = 0;
    int64_t unfolds = 0, promotions = 0, pool_adds = 0, audited_adds = 0, audit_steps = 0, export_bytes = 0;
    int fail_closed = 0, rounds_done = 0, end = END_ROUNDS;
    uint64_t vault_hash0 = 0;
    int cross_talk = 0;
    const uint64_t disk0 = disk_bytes_written();
    const double w0 = now_s();

    for (int round = 0; round < a->rounds; ++round) {
        if (g_stop) { end = END_SIGNAL; break; }
        if (now_s() - w0 >= a->seconds) { end = END_TIME; break; }
        if (a->target > 0 && pool->rank <= a->target) { end = END_TARGET; break; }
        if (a->stall_rounds > 0 && round - (champ_round + 1) >= a->stall_rounds) { end = END_STALLED; break; }
        /* the vault is immutable while sub-cavities run */
        vault_hash0 = 0;
        for (int i = 0; i < pool->n; ++i) vault_hash0 ^= st_mix64(terms_hash(pool->t[i], pool->rank) + (uint64_t)i);
        pthread_t th[SELF_MAX];
        for (int k = 0; k < nself; ++k) {
            Job *j = &jobs[k];
            const int pair = k / 2;
            const uint64_t pk = st_mix64(st_mix64(a->seed ^ ((uint64_t)round * ST_GOLD)) + (uint64_t)pair);
            const int idx = (int)(pk % (uint64_t)pool->n);
            j->M = M; j->K = K; j->N = N; j->id = k;
            j->nterms = pool->rank;
            j->anchor_link = pool->link[idx];
            memcpy(j->anchor, pool->t[idx], sizeof(Term) * (size_t)pool->rank);
            j->key = st_mix64(pk ^ 0xD1CEull);
            j->spec = spec[k];
            j->steps = a->steps;
            j->target = a->target;
            j->audit_all = a->audit_all;
            j->iso_grace = a->iso_grace;
            if (nself > 1) pthread_create(&th[k], NULL, job_run, j);
            else job_run(j);
        }
        if (nself > 1)
            for (int k = 0; k < nself; ++k) pthread_join(th[k], NULL);
        uint64_t vault_hash1 = 0;
        for (int i = 0; i < pool->n; ++i) vault_hash1 ^= st_mix64(terms_hash(pool->t[i], pool->rank) + (uint64_t)i);
        cross_talk += (vault_hash0 != vault_hash1);

        double round_rate = 0.0;
        for (int k = 0; k < nself; ++k) {
            Job *j = &jobs[k];
            tot_steps += j->steps_done; tot_flips += j->flips; tot_noops += j->noops; tot_events += j->events;
            tot_red += j->reductions; tot_dead += j->dead; tot_plus += j->plus_moves; tot_gbits += j->garbage_bits;
            tot_gc += j->gcopies; tot_ups += j->ups; tot_downs += j->downs; tot_bounces += j->bounces;
            if (j->self_audited) audit_steps += 2 * j->best.steps;
            round_rate += (double)j->steps_done / (j->wall_s > 1e-9 ? j->wall_s : 1e-9);
            /* stalker gate: exact tensor oracle on the candidate */
            StCavity *c = &x->cav;
            st_init(c, M, K, N);
            for (int p = 0; p < 3; ++p) memcpy(c->reg[p], j->best.reg[p], sizeof(st_reg) * ST_SMAX);
            st_rebuild(c);
            if (st_tensor_mismatches(c) != 0 || c->rank != j->best.rank) { fail_closed++; unfolds++; continue; }
            Term t[ST_SMAX];
            const int n = sorted_terms(S, (const st_reg (*)[ST_SMAX])j->best.reg, t);
            const uint64_t h = terms_hash(t, n);
            if (n < pool->rank) {
                Link lk;
                if (j->self_audited) lk = j->self_link;
                else {
                    memset(&lk, 0, sizeof lk);
                    if (a->audit_promotions) { audit_link(j, &lk); audit_steps += 2 * j->best.steps; }
                }
                link_fill(&lk, j, round, k, t, n);
                lk.audited = j->self_audited || a->audit_promotions;
                if (lk.replay_err || lk.inv_err || lk.tensor_mism || lk.ledger_residue) { fail_closed++; unfolds++; continue; }
                lineage[nlinks < LINEAGE_MAX ? nlinks : LINEAGE_MAX - 1] = lk;
                if (nlinks < LINEAGE_MAX) nlinks++;
                champ_link = linklog_push(&adm, &lk);
                pool->rank = n; pool->n = 1;
                memcpy(pool->t[0], t, sizeof(Term) * (size_t)n);
                pool->hash[0] = h;
                pool->link[0] = champ_link;
                memcpy(champ, t, sizeof(Term) * (size_t)n);
                champ_rank = n; champ_round = round;
                promotions++;
                if (!a->quiet) fprintf(stderr, "  [seal] round %d self %d (%s %s band %d %s %" PRId64 "): rank %d -> %d at step %" PRId64
                                " | replay_err=0 inv_err=0 | album %" PRId64 " B, %" PRId64 " garbage bits | %.1fs\n",
                        round, k, j->spec.kind == SELF_INTERIOR ? "interior" : "stalker", j->spec.dir > 0 ? "t>0" : "t<0", j->spec.band,
                        j->spec.kind == SELF_INTERIOR ? "ghost16" : "L", j->spec.kind == SELF_INTERIOR ? (int64_t)j->spec.ghost16 : j->spec.L,
                        lk.anchor_rank, n, j->best.steps, lk.album_bytes, lk.garbage_bits, now_s() - w0);
                if (a->export_jsonl) export_bytes += emit_candidate(stdout, M, K, N, t, n, &lk);
            } else if (n == pool->rank) {
                int dup = 0;
                for (int i = 0; i < pool->n; ++i) dup |= (pool->hash[i] == h);
                if (!dup) {
                    if (a->audit_all && j->best.steps > 0) {
                        const Link *lk = &j->self_link;
                        if (!j->self_audited || lk->replay_err || lk->inv_err || lk->tensor_mism || lk->ledger_residue) { fail_closed++; unfolds++; continue; }
                        audited_adds++;
                    }
                    /* a burst that moved the slab is one more link of the ancestry */
                    int li = j->anchor_link;
                    if (j->best.steps > 0) {
                        Link lk;
                        if (j->self_audited) lk = j->self_link;
                        else memset(&lk, 0, sizeof lk);
                        link_fill(&lk, j, round, k, t, n);
                        lk.audited = j->self_audited;
                        li = linklog_push(&adm, &lk);
                    }
                    const int at = pool->n < POOL_MAX ? pool->n++ : (int)(st_mix64(a->seed ^ h) % POOL_MAX);
                    memcpy(pool->t[at], t, sizeof(Term) * (size_t)n);
                    pool->hash[at] = h;
                    pool->link[at] = li;
                    pool_adds++;
                } else {
                    unfolds++;
                }
            } else {
                unfolds++;
            }
        }
        rounds_done = round + 1;
        if (!a->quiet && ((round & 15) == 0 || round < 4))
            fprintf(stderr, "round %d | depth-0 rank %d (pool %d) | %.1f M steps/s | %.1fs\n",
                    round, pool->rank, pool->n, round_rate / 1e6, now_s() - w0);
        /* a lineage frozen at an isolated vertex of its best rank is retired */
        int iso_retire = 0;
        for (int k = 0; k < nself; ++k) iso_retire |= jobs[k].isolated && jobs[k].best.rank == pool->rank;
        if (iso_retire) { end = END_ISOLATED; break; }
    }
    if (end == END_ROUNDS && a->target > 0 && pool->rank <= a->target) end = END_TARGET;
    const double wall = now_s() - w0;
    const uint64_t disk1 = disk_bytes_written();

    const int R = champ_rank;
    char sha[65];
    payload_sha(M, K, N, champ, R, sha);
    StCavity *cc = &x->cav;
    load_into(cc, M, K, N, champ, R);
    const int final_mism = st_tensor_mismatches(cc);
    const int champ_flip_slots = st_elig_total(cc);
    st_reg img[3][ST_SMAX];
    for (int p = 0; p < 3; ++p) memcpy(img[p], cc->reg[p], sizeof img[p]);
    StParticle *vault = x->vault;
    int npart = 0;
    const int ph_err = vault_roundtrip_errors(S, cc->nbits, (const st_reg (*)[ST_SMAX])img, vault, &npart);
    int inv_total = 0, replay_total = 0;
    int64_t album_total = 0, link_gbits = 0, erased = 0;
    for (int i = 0; i < nlinks; ++i) { album_total += lineage[i].album_bytes; link_gbits += lineage[i].garbage_bits; }
    /* every replayed-and-rewound admission counts toward the measured invariants */
    for (int i = 0; i < adm.n; ++i) {
        if (!adm.v[i].audited) continue;
        inv_total += adm.v[i].inv_err; replay_total += adm.v[i].replay_err; erased += adm.v[i].bits_unrecovered;
    }
    /* ancestry: the champion's own path of admissions back to the origin slab */
    int anc_n = 0, anc_aud = 0, chain_breaks = 0;
    int64_t anc_steps = 0, anc_events = 0, anc_album = 0, anc_gbits = 0, anc_gc = 0, anc_ups = 0, anc_downs = 0;
    for (int at = champ_link; at >= 0; at = adm.v[at].parent) anc_n++;
    int *chain = (int *)malloc(sizeof(int) * (size_t)(anc_n > 0 ? anc_n : 1));
    if (!chain) { fprintf(stderr, "ancestry allocation\n"); free(adm.v); free(x); return 4; }
    {
        int pos = anc_n;
        for (int at = champ_link; at >= 0; at = adm.v[at].parent) chain[--pos] = at;
    }
    for (int i = 0; i < anc_n; ++i) {
        const Link *lk = &adm.v[chain[i]];
        chain_breaks += strcmp(lk->anchor_sha, i ? adm.v[chain[i - 1]].new_sha : origin_sha) != 0;
        anc_aud += lk->audited; anc_steps += lk->steps_to_best;
        anc_events += lk->events; anc_album += lk->album_bytes; anc_gbits += lk->garbage_bits;
        anc_gc += lk->gcopies; anc_ups += lk->ups; anc_downs += lk->downs;
    }
    if (anc_n > 0) chain_breaks += strcmp(adm.v[chain[anc_n - 1]].new_sha, sha) != 0;

    if (!a->quiet)
    fprintf(stderr, "hunt <%d,%d,%d>: rank %d -> %d | %" PRId64 " steps, %" PRId64 " flips in %.1fs (%.2f M steps/s) | "
                    "tensor_mismatches=%d inv_err=%d replay_err=%d interior_bits_erased=%" PRId64 " fail_closed=%d external_disk_bytes=%" PRIu64
                    " | ancestry %d links, %d replayed and rewound, %" PRId64 " garbage bits across the cut | ended by %s\n",
            M, K, N, origin_rank, R, tot_steps, tot_flips, wall, (double)tot_steps / wall / 1e6,
            final_mism, inv_total, replay_total, erased, fail_closed, disk1 - disk0, anc_n, anc_aud, anc_gbits, END_NAME[end]);

    char *repro = res->repro;
    {
        const size_t cap = sizeof res->repro;
        int n = snprintf(repro, cap, "athanor hunt %d %d %d --seed 0x%016" PRIx64 " --selves %s --steps %" PRId64
                                     " --rounds %d --seconds 1000000000", M, K, N, a->seed, a->selves, a->steps, champ_round + 1);
        if (a->from && n < (int)cap) n += snprintf(repro + n, cap - (size_t)n, " --from %s", a->from);
        if (a->target > 0 && n < (int)cap) n += snprintf(repro + n, cap - (size_t)n, " --target %d", a->target);
        if (a->iso_grace >= 0 && n < (int)cap) n += snprintf(repro + n, cap - (size_t)n, " --retire-iso %" PRId64, a->iso_grace);
        if (a->stall_rounds > 0 && n < (int)cap) n += snprintf(repro + n, cap - (size_t)n, " --stall-rounds %d", a->stall_rounds);
        if (a->audit_all && n < (int)cap) n += snprintf(repro + n, cap - (size_t)n, " --audit-all");
    }

    if (a->export_jsonl) {
        export_bytes += printf("{\"type\":\"summary\",\"tensor\":[%d,%d,%d],\"field\":\"F_2\",\"origin_rank\":%d,\"rank\":%d,\"sha256\":\"%s\","
                               "\"candidates\":%" PRId64 ",\"steps\":%" PRId64 ",\"wall_s\":%.4f,\"tensor_mismatches\":%d,\"inv_err\":%d,"
                               "\"replay_err\":%d,\"interior_bits_erased\":%" PRId64 ",\"external_disk_bytes\":%" PRIu64 ","
                               "\"ancestry_links\":%d,\"ancestry_links_replayed_and_rewound\":%d,\"reproduce\":\"%s\"}\n",
                               M, K, N, origin_rank, R, sha, promotions, tot_steps, wall, final_mism, inv_total, replay_total,
                               erased, disk1 - disk0, anc_n, anc_aud, repro);
        fflush(stdout);
    } else if (!a->quiet) {
        printf("%d\n", R);
    }

    int io_err = 0;
    if (a->out && final_mism == 0)
        io_err |= write_cert(a->out, M, K, N, champ, R, origin, origin_rank, sha, wall, tot_flips, tot_steps, disk1 - disk0, inv_total, repro) != 0;
    if (a->receipt) {
        FILE *f = fopen(a->receipt, "w");
        if (!f) { perror(a->receipt); io_err = 1; }
        else {
        fprintf(f, "{\n  \"experiment\": \"hunt\",\n  \"tensor\": [%d,%d,%d],\n  \"field\": \"F_2\",\n  \"origin\": \"%s\",\n"
                   "  \"seed\": \"0x%016" PRIx64 "\",\n  \"selves\": \"%s\",\n  \"steps_per_burst\": %" PRId64 ",\n  \"rounds\": %d,\n"
                   "  \"rounds_to_champion\": %d,\n  \"ended_by\": \"%s\",\n  \"retire_iso_grace\": %" PRId64 ",\n  \"stall_rounds\": %d,\n"
                   "  \"target\": %d,\n  \"audit_all\": %d,\n"
                   "  \"champion_sha256\": \"%s\",\n  \"champion_eligible_flip_slots\": %d,\n  \"reproduce\": \"%s\",\n",
                M, K, N, origin, a->seed, a->selves, a->steps, rounds_done, champ_round + 1, END_NAME[end], a->iso_grace, a->stall_rounds,
                a->target, a->audit_all, sha, champ_flip_slots, repro);
        fprintf(f, "  \"ledger\": {\n"
                   "    \"algebraic_contraction\": {\"schoolbook_rank\": %d, \"origin_rank\": %d, \"rank\": %d, \"multiplications_saved_vs_schoolbook\": %d},\n"
                   "    \"logical_erasure\": {\"interior_bits_erased\": %" PRId64 ", \"boundary_events\": %" PRId64 ", \"reductions\": %" PRId64
                   ", \"dead_terms\": %" PRId64 ", \"plus_transitions\": %" PRId64 ", \"garbage_bits_exported_at_cut\": %" PRId64
                   ", \"subcavity_unfolds\": %" PRId64 ", \"slab_bits_released_per_unfold\": %d},\n"
                   "    \"zero_album_interior\": {\"ghost_copies\": %" PRId64 ", \"interior_plus_transitions\": %" PRId64
                   ", \"interior_reductions\": %" PRId64 ", \"wall_reflections\": %" PRId64 "},\n"
                   "    \"boundary_cut_fanout\": {\"observers\": 1, \"depth0_promotions\": %" PRId64 ", \"pool_admissions\": %" PRId64
                   ", \"pool_admissions_replayed_and_rewound\": %" PRId64 ", \"candidate_export_bytes\": %" PRId64 ", \"milestone_exports\": %d},\n"
                   "    \"physical_throughput\": {\"wall_s\": %.4f, \"threads\": %d, \"steps\": %" PRId64 ", \"interior_flips\": %" PRId64
                   ", \"idle_ticks\": %" PRId64 ", \"audit_steps\": %" PRId64 ", \"steps_per_s\": %.0f, \"flips_per_s\": %.0f, \"wall_plug_watts\": null}\n  },\n",
                S, origin_rank, R, S - R, erased, tot_events, tot_red, tot_dead, tot_plus, tot_gbits, unfolds, slab_bits,
                tot_gc, tot_ups, tot_downs, tot_bounces,
                promotions, pool_adds, audited_adds, export_bytes, (a->out ? 1 : 0) + 1, wall, nself, tot_steps, tot_flips, tot_noops,
                audit_steps, (double)tot_steps / wall, (double)tot_flips / wall);
        fprintf(f, "  \"invariants\": {\"tensor_mismatches\": %d, \"inv_err\": %d, \"replay_err\": %d, \"interior_bits_erased\": %" PRId64 ", "
                   "\"external_disk_bytes\": %" PRIu64 ", \"pass_h_decode_errors\": %d, \"pass_h_particles\": %d, "
                   "\"outer_cross_talk_errors\": %d, \"fail_closed_rejections\": %d},\n",
                final_mism, inv_total, replay_total, erased, disk1 - disk0, ph_err, npart, cross_talk, fail_closed);
        fprintf(f, "  \"ancestry\": {\"links\": %d, \"links_replayed_and_rewound\": %d, \"chain_breaks\": %d, \"steps\": %" PRId64
                   ", \"boundary_events\": %" PRId64 ", \"album_bytes\": %" PRId64 ", \"garbage_bits\": %" PRId64
                   ", \"ghost_copies\": %" PRId64 ", \"interior_plus_transitions\": %" PRId64 ", \"interior_reductions\": %" PRId64 "},\n"
                   "  \"ancestry_chain\": [\n",
                anc_n, anc_aud, chain_breaks, anc_steps, anc_events, anc_album, anc_gbits, anc_gc, anc_ups, anc_downs);
        for (int i = 0; i < anc_n; ++i) link_json(f, &adm.v[chain[i]], i + 1 < anc_n ? "," : "");
        fprintf(f, "  ],\n  \"lineage_album_bytes\": %" PRId64 ",\n  \"lineage_garbage_bits\": %" PRId64 ",\n  \"lineage\": [\n", album_total, link_gbits);
        for (int i = 0; i < nlinks; ++i) link_json(f, &lineage[i], i + 1 < nlinks ? "," : "");
        fprintf(f, "  ],\n  \"pass_h_vault\": [");
        for (int i = 0; i < npart; ++i)
            fprintf(f, "%s\"%08x%08x%08x%08x\"", i ? ", " : "", vault[i].c0, vault[i].c1, vault[i].c2, vault[i].c3);
        fprintf(f, "]\n}\n");
        fclose(f);
        }
    }
    res->rank = R; res->origin_rank = origin_rank; res->rounds_done = rounds_done; res->champ_round = champ_round; res->end = end;
    res->champ_flip_slots = champ_flip_slots;
    res->final_mism = final_mism; res->inv_total = inv_total; res->replay_total = replay_total; res->chain_breaks = chain_breaks;
    res->fail_closed = fail_closed; res->anc_links = anc_n; res->anc_audited = anc_aud; res->anc_gbits = anc_gbits;
    res->anc_steps = anc_steps; res->anc_events = anc_events; res->anc_album = anc_album;
    res->steps = tot_steps; res->flips = tot_flips; res->events = tot_events; res->gbits = tot_gbits; res->erased = erased;
    res->promotions = promotions; res->pool_adds = pool_adds; res->disk = disk1 - disk0; res->wall = wall;
    snprintf(res->sha, sizeof res->sha, "%s", sha);
    free(chain);
    free(adm.v);
    free(x);
    res->rc = io_err ? 4 : ((final_mism || inv_total || replay_total || chain_breaks) ? 1 : 0);
    return res->rc;
}

static void hunt_publish(const HuntResult *r) {
    snprintf(g_last_sha, sizeof g_last_sha, "%s", r->sha);
    g_last_rank = r->rank;
    g_last_disk = r->disk;
    g_last_erased = r->erased;
    g_last_anc_links = r->anc_links; g_last_anc_audited = r->anc_audited; g_last_chain_breaks = r->chain_breaks;
    g_last_anc_gbits = r->anc_gbits;
}

static int cmd_hunt(int argc, char **argv) {
    if (argc < 3) { usage_hunt(); return 2; }
    HuntArgs a;
    hunt_defaults(&a);
    a.M = atoi(argv[0]); a.K = atoi(argv[1]); a.N = atoi(argv[2]);
    int nicev = 5;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--from") && i + 1 < argc) a.from = argv[++i];
        else if (!strcmp(argv[i], "--selves") && i + 1 < argc) a.selves = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) a.rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) a.steps = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) a.seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) a.target = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) a.seed = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--nice") && i + 1 < argc) nicev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) a.out = argv[++i];
        else if (!strcmp(argv[i], "--receipt") && i + 1 < argc) a.receipt = argv[++i];
        else if (!strcmp(argv[i], "--retire-iso") && i + 1 < argc) a.iso_grace = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--stall-rounds") && i + 1 < argc) a.stall_rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--export-candidates")) a.export_jsonl = 1;
        else if (!strcmp(argv[i], "--audit-all")) a.audit_all = 1;
        else if (!strcmp(argv[i], "--quiet")) a.quiet = 1;
        else { usage_hunt(); return 2; }
    }
    setpriority(PRIO_PROCESS, 0, nicev);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    HuntResult *res = (HuntResult *)malloc(sizeof(HuntResult));
    if (!res) return 4;
    const int rc = hunt_run(&a, res);
    if (rc != 2 && rc != 3) hunt_publish(res);
    free(res);
    return rc;
}

/* ----------------------------------------------------------------- farm */

/* Lineage farming.  A lineage is one hunt with its own seed coordinate and one
 * self; it runs until its trajectory freezes at an isolated vertex (zero
 * eligible flips at its best rank), stalls, reaches the target or spends its
 * budget.  The scheduler then retires it and seeds the next lineage on the
 * same worker at once.  By theorem T7 every coordinate chart walks the same
 * graph, so a fresh chart is a fresh key coordinate.
 *
 * Lineage l is exactly
 *     athanor hunt M K N --seed (seed + l / nself) --selves self[l % nself] --rounds R --steps N --retire-iso G
 * so two neighbouring lineages are the t >= 0 and t <= -1 half-orbits of one
 * key, and every farm champion carries its own hunt recipe. */
typedef struct {
    int rank, end, flip_slots, rounds, links;
    int64_t steps, steps_to_best;
    double wall;
    char sha[65];
    Term *terms;       /* kept for the lineages at or below the keep rank */
} FarmRow;

typedef struct {
    HuntArgs base;
    int nself, nlineages, threads, keep_rank, quiet;
    int whole;         /* 1: every lineage carries the whole self list (one seed per lineage) */
    char tok[SELF_MAX][48];
    double w0;
    atomic_int next;
    pthread_mutex_t mu;
    FarmRow *row;
    int best_rank, best_idx, done, fails;
    int64_t steps;
} Farm;

static void *farm_worker(void *arg) {
    Farm *F = (Farm *)arg;
    HuntResult *res = (HuntResult *)malloc(sizeof(HuntResult));
    if (!res) return NULL;
    for (;;) {
        const int l = atomic_fetch_add(&F->next, 1);
        if (l >= F->nlineages || g_stop || now_s() - F->w0 >= F->base.seconds) break;
        if (F->base.target > 0) {
            pthread_mutex_lock(&F->mu);
            const int hit = F->best_rank <= F->base.target;
            pthread_mutex_unlock(&F->mu);
            if (hit) break;
        }
        HuntArgs a = F->base;
        a.seed = F->whole ? F->base.seed + (uint64_t)l : F->base.seed + (uint64_t)(l / F->nself);
        a.selves = F->whole ? F->base.selves : F->tok[l % F->nself];
        a.seconds = 1e18;
        a.quiet = 1; a.out = NULL; a.receipt = NULL; a.export_jsonl = 0; a.audit_all = 0; a.audit_promotions = 0;
        const int rc = hunt_run(&a, res);
        FarmRow *r = &F->row[l];
        r->rank = res->rank; r->end = res->end; r->flip_slots = res->champ_flip_slots; r->rounds = res->rounds_done;
        r->steps = res->steps; r->wall = res->wall; r->steps_to_best = res->anc_steps; r->links = res->anc_links;
        snprintf(r->sha, sizeof r->sha, "%s", res->sha);
        pthread_mutex_lock(&F->mu);
        F->done++;
        F->steps += res->steps;
        F->fails += (rc != 0) || res->final_mism != 0 || res->fail_closed != 0;
        const int better = rc == 0 && (res->rank < F->best_rank || (res->rank == F->best_rank && l < F->best_idx));
        const int improved = rc == 0 && res->rank < F->best_rank;
        if (better) { F->best_rank = res->rank; F->best_idx = l; }
        const int keep = rc == 0 && (res->rank <= F->best_rank || res->rank <= F->keep_rank);
        if (keep) {
            r->terms = (Term *)malloc(sizeof(Term) * (size_t)res->rank);
            if (r->terms) memcpy(r->terms, res->champ, sizeof(Term) * (size_t)res->rank);
        }
        if (!F->quiet && (improved || (F->done & 31) == 0))
            fprintf(stderr, "farm: %d lineages retired | best rank %d (lineage %d) | %.2f G steps | %.1fs%s\n",
                    F->done, F->best_rank, F->best_idx, (double)F->steps / 1e9, now_s() - F->w0, improved ? "  [new best]" : "");
        pthread_mutex_unlock(&F->mu);
    }
    free(res);
    return NULL;
}

static void usage_farm(void) {
    fprintf(stderr,
        "farm M K N [--from cert.json] [--selves f:1:300,b:1:3000] [--lineages n] [--steps N] [--rounds R]\n"
        "           [--seed X] [--seconds T] [--target r] [--retire-iso G] [--stall-rounds k] [--threads W]\n"
        "           [--nice n] [--out cert.json] [--receipt r.json] [--lineage-receipt r.json]\n"
        "           [--certs DIR] [--certs-max-rank r] [--whole] [--quiet]\n"
        "   lineage l = hunt --seed (seed + l / nself) --selves self[l %% nself]; with --whole every lineage carries the\n"
        "   whole self list: lineage l = hunt --seed (seed + l) --selves <list>  (pair it with --threads 1)\n");
}

static int cmd_farm(int argc, char **argv) {
    if (argc < 3) { usage_farm(); return 2; }
    static Farm F;
    memset(&F, 0, sizeof F);
    hunt_defaults(&F.base);
    F.base.M = atoi(argv[0]); F.base.K = atoi(argv[1]); F.base.N = atoi(argv[2]);
    F.base.selves = "f:1:300,b:1:3000";
    F.base.rounds = 1;
    F.base.steps = 8000000;
    F.base.seconds = 1e18;
    F.base.seed = 1;
    F.base.iso_grace = 0;
    F.nlineages = 256;
    F.threads = 4;
    const char *out = NULL, *receipt = NULL, *lineage_receipt = NULL, *certs = NULL;
    int nicev = 5, certs_max = 0;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--from") && i + 1 < argc) F.base.from = argv[++i];
        else if (!strcmp(argv[i], "--selves") && i + 1 < argc) F.base.selves = argv[++i];
        else if (!strcmp(argv[i], "--lineages") && i + 1 < argc) F.nlineages = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) F.base.steps = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) F.base.rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) F.base.seed = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) F.base.seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) F.base.target = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--retire-iso") && i + 1 < argc) F.base.iso_grace = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--stall-rounds") && i + 1 < argc) F.base.stall_rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) F.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nice") && i + 1 < argc) nicev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--receipt") && i + 1 < argc) receipt = argv[++i];
        else if (!strcmp(argv[i], "--lineage-receipt") && i + 1 < argc) lineage_receipt = argv[++i];
        else if (!strcmp(argv[i], "--certs") && i + 1 < argc) certs = argv[++i];
        else if (!strcmp(argv[i], "--certs-max-rank") && i + 1 < argc) certs_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--whole")) F.whole = 1;
        else if (!strcmp(argv[i], "--quiet")) F.quiet = 1;
        else { usage_farm(); return 2; }
    }
    const int M = F.base.M, K = F.base.K, N = F.base.N;
    SelfSpec spec[SELF_MAX];
    F.nself = parse_selves(F.base.selves, spec, F.tok);
    if (F.nself <= 0 || F.nlineages < 1 || F.threads < 1 || F.threads > 64 ||
        M < 1 || K < 1 || N < 1 || M * K * N > ST_SMAX || M * K > 32 || K * N > 32 || M * N > 32) { usage_farm(); return 2; }
    setpriority(PRIO_PROCESS, 0, nicev);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    F.row = (FarmRow *)calloc((size_t)F.nlineages, sizeof(FarmRow));
    if (!F.row) return 4;
    for (int l = 0; l < F.nlineages; ++l) F.row[l].rank = -1;
    F.keep_rank = certs_max;
    F.best_rank = ST_SMAX + 1;
    F.best_idx = -1;
    pthread_mutex_init(&F.mu, NULL);
    atomic_store(&F.next, 0);
    const uint64_t disk0 = disk_bytes_written();
    F.w0 = now_s();
    pthread_t th[64];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4u << 20);
    for (int w = 0; w < F.threads; ++w) pthread_create(&th[w], &attr, farm_worker, &F);
    for (int w = 0; w < F.threads; ++w) pthread_join(th[w], NULL);
    pthread_attr_destroy(&attr);
    const double wall = now_s() - F.w0;
    const uint64_t disk1 = disk_bytes_written();

    /* census of the retired lineages */
    static int hist[ST_SMAX + 2], hist_iso[ST_SMAX + 2], ends[6];
    memset(hist, 0, sizeof hist); memset(hist_iso, 0, sizeof hist_iso); memset(ends, 0, sizeof ends);
    int done = 0, best = ST_SMAX + 1, best_idx = -1, at_best = 0, origin_rank = 0;
    for (int l = 0; l < F.nlineages; ++l) {
        const FarmRow *r = &F.row[l];
        if (r->rank < 0) continue;
        done++;
        hist[r->rank]++;
        hist_iso[r->rank] += r->flip_slots == 0;
        ends[r->end]++;
        if (r->rank < best) { best = r->rank; best_idx = l; }
    }
    int distinct_best = 0;
    for (int l = 0; l < F.nlineages; ++l) {
        if (F.row[l].rank != best) continue;
        at_best++;
        int seen = 0;
        for (int m = 0; m < l && !seen; ++m) seen = F.row[m].rank == best && !strcmp(F.row[m].sha, F.row[l].sha);
        distinct_best += !seen;
    }
    if (done == 0 || best_idx < 0) { fprintf(stderr, "farm: zero lineages retired\n"); return 1; }

    /* the champion lineage, re-run alone with every admission replayed and rewound */
    HuntArgs a = F.base;
    char seedless[1024];
    snprintf(seedless, sizeof seedless, "%s", F.whole ? F.base.selves : F.tok[best_idx % F.nself]);
    a.seed = F.whole ? F.base.seed + (uint64_t)best_idx : F.base.seed + (uint64_t)(best_idx / F.nself);
    a.selves = seedless;
    a.seconds = 1e18;
    a.quiet = 1; a.audit_all = 1; a.audit_promotions = 1; a.export_jsonl = 0;
    a.out = out; a.receipt = lineage_receipt;
    HuntResult *res = (HuntResult *)malloc(sizeof(HuntResult));
    if (!res) return 4;
    const int rc = hunt_run(&a, res);
    const uint64_t audit_disk = res->disk;       /* read before the certificate and receipt files are written */
    origin_rank = res->origin_rank;
    const int parity_err = (res->rank != best) || strcmp(res->sha, F.row[best_idx].sha) != 0;
    hunt_publish(res);

    int certs_written = 0;
    if (certs) {
        for (int l = 0; l < F.nlineages; ++l) {
            const FarmRow *r = &F.row[l];
            if (r->rank < 0 || !r->terms || (r->rank > certs_max && r->rank != best)) continue;
            char path[512], repro[1536];
            snprintf(path, sizeof path, "%s/lineage_%05d_R%d.json", certs, l, r->rank);
            int n = snprintf(repro, sizeof repro, "athanor hunt %d %d %d --seed 0x%016" PRIx64 " --selves %s --steps %" PRId64 " --rounds %d --seconds 1000000000",
                             M, K, N, F.whole ? F.base.seed + (uint64_t)l : F.base.seed + (uint64_t)(l / F.nself),
                             F.whole ? F.base.selves : F.tok[l % F.nself], F.base.steps, r->rounds);
            if (F.base.stall_rounds > 0 && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --stall-rounds %d", F.base.stall_rounds);
            if (F.base.from && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --from %s", F.base.from);
            if (F.base.target > 0 && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --target %d", F.base.target);
            if (F.base.iso_grace >= 0 && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --retire-iso %" PRId64, F.base.iso_grace);
            certs_written += write_cert(path, M, K, N, r->terms, r->rank, F.base.from ? F.base.from : "schoolbook", origin_rank,
                                        r->sha, r->wall, 0, r->steps, 0, 0, repro) == 0;
        }
    }

    if (!F.quiet) {
        fprintf(stderr, "farm <%d,%d,%d>: %d lineages retired in %.1fs, %.2f G steps (%.2f M steps/s on %d threads) | best rank %d on %d lineages "
                        "(%d distinct certificates), first at lineage %d\n",
                M, K, N, done, wall, (double)F.steps / 1e9, (double)F.steps / wall / 1e6, F.threads, best, at_best, distinct_best, best_idx);
        fprintf(stderr, "  rank : lineages (of which resting on an isolated vertex)\n");
        for (int r = 0; r <= ST_SMAX; ++r)
            if (hist[r]) fprintf(stderr, "  %4d : %d (%d)\n", r, hist[r], hist_iso[r]);
        fprintf(stderr, "  retired by:");
        for (int e = 0; e < 6; ++e) if (ends[e]) fprintf(stderr, " %s %d", END_NAME[e], ends[e]);
        fprintf(stderr, "\n  champion lineage %d re-run with full audit: rank %d %s | sha256_parity_err=%d inv_err=%d replay_err=%d "
                        "interior_bits_erased=%" PRId64 " ancestry %d links, %d replayed and rewound | external_disk_bytes=%" PRIu64 "\n",
                best_idx, res->rank, res->sha, parity_err, res->inv_total, res->replay_total, res->erased, res->anc_links, res->anc_audited,
                disk1 - disk0);
    }
    printf("%d\n", best);

    if (receipt) {
        FILE *f = fopen(receipt, "w");
        if (!f) { perror(receipt); return 4; }
        fprintf(f, "{\n  \"experiment\": \"lineage_farm\",\n  \"tensor\": [%d,%d,%d],\n  \"field\": \"F_2\",\n  \"origin\": \"%s\",\n  \"origin_rank\": %d,\n"
                   "  \"seed\": \"0x%016" PRIx64 "\",\n  \"selves\": \"%s\",\n  \"lineage_law\": \"%s\",\n"
                   "  \"steps_per_burst\": %" PRId64 ",\n  \"rounds_per_lineage\": %d,\n  \"retire_iso_grace\": %" PRId64 ",\n  \"stall_rounds\": %d,\n  \"target\": %d,\n"
                   "  \"lineages_requested\": %d,\n  \"lineages_retired\": %d,\n  \"threads\": %d,\n  \"wall_s\": %.4f,\n  \"steps\": %" PRId64 ",\n"
                   "  \"steps_per_s\": %.0f,\n  \"external_disk_bytes_during_farm\": %" PRIu64 ",\n  \"lineage_gate_failures\": %d,\n",
                M, K, N, F.base.from ? F.base.from : "schoolbook", origin_rank, F.base.seed, F.base.selves,
                F.whole ? "lineage l = hunt --seed (seed + l) --selves <the whole list>" : "lineage l = hunt --seed (seed + l / nself) --selves self[l % nself]",
                F.base.steps, F.base.rounds,
                F.base.iso_grace, F.base.stall_rounds, F.base.target, F.nlineages, done, F.threads, wall, F.steps, (double)F.steps / wall,
                disk1 - disk0, F.fails);
        fprintf(f, "  \"best_rank\": %d,\n  \"lineages_at_best_rank\": %d,\n  \"distinct_certificates_at_best_rank\": %d,\n"
                   "  \"wall_s_per_best_rank_lineage\": %.4f,\n  \"steps_per_best_rank_lineage\": %.0f,\n",
                best, at_best, distinct_best, wall / at_best, (double)F.steps / at_best);
        fprintf(f, "  \"retired_by\": {");
        for (int e = 0, first = 1; e < 6; ++e) if (ends[e]) { fprintf(f, "%s\"%s\": %d", first ? "" : ", ", END_NAME[e], ends[e]); first = 0; }
        fprintf(f, "},\n  \"final_rank_histogram\": {");
        for (int r = 0, first = 1; r <= ST_SMAX; ++r) if (hist[r]) { fprintf(f, "%s\"%d\": %d", first ? "" : ", ", r, hist[r]); first = 0; }
        fprintf(f, "},\n  \"isolated_vertex_histogram\": {");
        for (int r = 0, first = 1; r <= ST_SMAX; ++r) if (hist[r]) { fprintf(f, "%s\"%d\": %d", first ? "" : ", ", r, hist_iso[r]); first = 0; }
        fprintf(f, "},\n  \"champion\": {\"lineage\": %d, \"seed\": \"0x%016" PRIx64 "\", \"self\": \"%s\", \"rank\": %d, \"sha256\": \"%s\", "
                   "\"eligible_flip_slots\": %d, \"ended_by\": \"%s\",\n    \"audit_rerun\": {\"sha256_parity_err\": %d, \"tensor_mismatches\": %d, "
                   "\"inv_err\": %d, \"replay_err\": %d, \"interior_bits_erased\": %" PRId64 ", \"chain_breaks\": %d, \"ancestry_links\": %d, "
                   "\"ancestry_links_replayed_and_rewound\": %d, \"ancestry_garbage_bits\": %" PRId64 ", \"ancestry_steps\": %" PRId64
                   ", \"external_disk_bytes\": %" PRIu64 "},\n    \"reproduce\": \"%s\"},\n",
                best_idx, a.seed, seedless, res->rank, res->sha, res->champ_flip_slots, END_NAME[res->end], parity_err, res->final_mism,
                res->inv_total, res->replay_total, res->erased, res->chain_breaks, res->anc_links, res->anc_audited, res->anc_gbits,
                res->anc_steps, audit_disk, res->repro);
        fprintf(f, "  \"lineages\": [\n");
        for (int l = 0, first = 1; l < F.nlineages; ++l) {
            const FarmRow *r = &F.row[l];
            if (r->rank < 0) continue;
            fprintf(f, "%s    {\"lineage\": %d, \"seed\": \"0x%" PRIx64 "\", \"self\": \"%s\", \"rank\": %d, \"steps\": %" PRId64
                       ", \"ancestry_steps\": %" PRId64 ", \"ancestry_links\": %d, \"rounds\": %d, \"ended_by\": \"%s\", "
                       "\"eligible_flip_slots\": %d, \"sha256\": \"%.16s\"}",
                    first ? "" : ",\n", l, F.whole ? F.base.seed + (uint64_t)l : F.base.seed + (uint64_t)(l / F.nself),
                    F.whole ? F.base.selves : F.tok[l % F.nself], r->rank, r->steps, r->steps_to_best, r->links, r->rounds,
                    END_NAME[r->end], r->flip_slots, r->sha);
            first = 0;
        }
        fprintf(f, "\n  ]\n}\n");
        fclose(f);
    }
    const int bad = rc != 0 || parity_err || F.fails != 0;
    for (int l = 0; l < F.nlineages; ++l) free(F.row[l].terms);
    free(F.row);
    free(res);
    (void)certs_written;
    return bad ? 1 : 0;
}

/* --------------------------------------------------------------- border */

/* Border a verified scheme for <m,k,n> with schoolbook terms into a scheme
 * for <M,K,N>, M >= m, K >= k, N >= n: the block keeps its terms and every
 * product a_ik b_kj c_ij outside the block is one schoolbook term.  The wide
 * slab then starts with shared registers already in place.  With --check the
 * regenerated payload is compared with a sealed border certificate. */
static int cmd_border(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "border IN.json M K N OUT.json [--check SEALED.json]\n"); return 2; }
    const char *check = (argc >= 7 && !strcmp(argv[5], "--check")) ? argv[6] : NULL;
    Term t[ST_SMAX];
    int m, k, n;
    const int r = load_cert(argv[0], &m, &k, &n, t);
    const int M = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]);
    if (r < 0 || M < m || K < k || N < n || M * K > 32 || K * N > 32 || M * N > 32 || M * K * N > ST_SMAX) {
        fprintf(stderr, "border: unreadable certificate or format outside the slab\n");
        return 2;
    }
    const int R = r + M * K * N - m * k * n;
    if (R > ST_SMAX) { fprintf(stderr, "border: %d terms exceed the slab\n", R); return 2; }
    char sha_in[65];
    payload_sha(m, k, n, t, r, sha_in);
    Term b[ST_SMAX];
    for (int s = 0; s < r; ++s) {
        st_reg u = 0, v = 0, w = 0;
        for (int i = 0; i < m; ++i)
            for (int kk = 0; kk < k; ++kk)
                if ((t[s].u >> (i * k + kk)) & 1u) u |= 1u << (i * K + kk);
        for (int kk = 0; kk < k; ++kk)
            for (int j = 0; j < n; ++j)
                if ((t[s].v >> (kk * n + j)) & 1u) v |= 1u << (kk * N + j);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                if ((t[s].w >> (i * n + j)) & 1u) w |= 1u << (i * N + j);
        b[s].u = u; b[s].v = v; b[s].w = w;
    }
    int at = r;
    for (int i = 0; i < M; ++i)
        for (int kk = 0; kk < K; ++kk)
            for (int j = 0; j < N; ++j) {
                if (i < m && kk < k && j < n) continue;
                b[at].u = 1u << (i * K + kk); b[at].v = 1u << (kk * N + j); b[at].w = 1u << (i * N + j);
                at++;
            }
    qsort(b, (size_t)R, sizeof(Term), cmp_term);
    static StCavity c;
    load_into(&c, M, K, N, b, R);
    const int mism = st_tensor_mismatches(&c);
    char sha[65], from[160], repro[256];
    payload_sha(M, K, N, b, R, sha);
    snprintf(from, sizeof from, "border of <%d,%d,%d> rank %d sha256 %.16s with %d schoolbook terms", m, k, n, r, sha_in, R - r);
    snprintf(repro, sizeof repro, "athanor border %s %d %d %d %s", argv[0], M, K, N, argv[4]);
    printf("[%s] border <%d,%d,%d> rank %d -> <%d,%d,%d> rank %d (schoolbook %d) | tensor_mismatches=%d | %s\n",
           mism ? "FAIL" : "PASS", m, k, n, r, M, K, N, R, M * K * N, mism, sha);
    if (mism) return 1;
    if (check) {
        /* the regenerated slab against a sealed border certificate, payload for payload */
        Term sealed[ST_SMAX];
        int cm, ck, cn;
        const int cr = load_cert(check, &cm, &ck, &cn, sealed);
        char csha[65] = "";
        if (cr > 0) payload_sha(cm, ck, cn, sealed, cr, csha);
        const int differ = cr != R || cm != M || ck != K || cn != N || strcmp(csha, sha) != 0;
        printf("[%s] border check against %s: sha256_parity_err=%d\n", differ ? "FAIL" : "PASS", check, differ);
        if (differ) return 1;
    }
    return write_cert(argv[4], M, K, N, b, R, from, R, sha, 0.0, 0, 0, 0, 0, repro) == 0 ? 0 : 4;
}

/* ------------------------------------------------------------- interior */

/* One bi-infinite orbit of the zero-album interior through an origin slab.
 *
 *   t = 0 --(n ticks)--> +n          the t >= 0 half-orbit, observed
 *         <--(rewind)--  0
 *   t = 0 --(k inverse ticks)--> -k  the t <= -1 half-orbit, observed
 *   t = -k --(k + n ticks)--> +n     one unbroken walk through the origin slab
 *         <--(rewind)--  0
 *
 * Observation reads the live slots at the clock of the lowest rank and copies
 * them across the cut as a certificate.  Nothing else leaves the slab: the
 * album stays empty and every rewind runs from present state alone. */
typedef struct {
    Snap bestF, bestB;
    const Snap *best;
    int rank0, recordsF, recordsB, rank_plus, rank_minus, max_rank;
    int tens, bank, inv_err, residue, lock_origin_err, lock_plus_err, observe_err;
    int64_t erased, album_events, ticks;
    /* per half-orbit, in the walker's own proper time (away from the origin slab) */
    int64_t flipsF, gcF, redF, plusF, bounceF, idleF;
    int64_t flipsB, gcB, redB, plusB, bounceB, idleB;
    int64_t histF[ST_SMAX + 1], histB[ST_SMAX + 1];
    char d0[65], dplus[65], dminus[65], dbest[65];
    double wall;
} Orbit;

static int orbit_residue(const StCavity *c) {
    return (c->flips != 0) + (c->noops != 0) + (c->gcopies != 0) + (c->ups != 0) + (c->downs != 0) + (c->bounces != 0) +
           (c->steps != 0) + (c->events != 0) + (c->album_n != 0) + (c->garbage_bits != 0) + (c->reductions != 0) +
           (c->dead != 0) + (c->plus_moves != 0);
}

/* c: an origin slab opened with st_begin(key, 0, +1, ST_PURE, ...) and st_interior(...). */
static void orbit_run(StCavity *c, int M, int K, int N, int64_t steps, int64_t back, Orbit *o) {
    memset(o, 0, sizeof *o);
    const double w0 = now_s();
    char dx[65];
    st_reg origin[3][ST_PAD];
    memcpy(origin, c->reg, sizeof origin);
    st_state_digest(c, o->d0);
    o->rank0 = o->max_rank = c->rank;
    snap_take(&o->bestF, c);
    snap_take(&o->bestB, c);

    /* the t >= 0 half-orbit */
    for (int64_t n = 0; n < steps; ++n) {
        st_step(c);
        o->histF[c->rank]++;
        if (c->rank < o->bestF.rank) { snap_take(&o->bestF, c); o->recordsF++; }
        if (c->rank > o->max_rank) o->max_rank = c->rank;
    }
    st_state_digest(c, o->dplus);
    o->rank_plus = c->rank;
    o->tens = st_tensor_mismatches(c);
    o->bank = st_consistency_errors(c);
    o->flipsF = c->flips; o->gcF = c->gcopies; o->plusF = c->ups; o->redF = c->downs; o->bounceF = c->bounces; o->idleF = c->noops;
    for (int64_t n = 0; n < steps; ++n) st_unstep(c);
    st_state_digest(c, dx);
    o->erased = slab_distance(c, (const st_reg (*)[ST_PAD])origin, 0);
    o->inv_err = (strcmp(o->d0, dx) != 0) || o->erased != 0;
    o->residue = orbit_residue(c);

    /* the t <= -1 half-orbit: the same involutions at negative clocks.  A tick walked
     * toward the past unwinds the forward ledger, so in the walker's proper time a
     * rank decrease is the negative of the forward-sense plus count. */
    for (int64_t n = 0; n < back; ++n) {
        st_unstep(c);
        o->histB[c->rank]++;
        if (c->rank < o->bestB.rank) { snap_take(&o->bestB, c); o->recordsB++; }
        if (c->rank > o->max_rank) o->max_rank = c->rank;
    }
    st_state_digest(c, o->dminus);
    o->rank_minus = c->rank;
    o->tens += st_tensor_mismatches(c);
    o->bank += st_consistency_errors(c);
    o->flipsB = -c->flips; o->gcB = -c->gcopies; o->redB = -c->ups; o->plusB = -c->downs; o->bounceB = -c->bounces; o->idleB = -c->noops;

    /* the observation: the lowest rank of the orbit and the clock it sits at */
    o->best = o->bestB.rank < o->bestF.rank ? &o->bestB : &o->bestF;
    const int64_t t_best = o->best->clock;
    snap_digest(o->best, M, K, N, o->dbest);

    /* one unbroken walk -k -> 0 -> +n: both half-orbits are one orbit */
    o->observe_err = 1;
    if (c->clock == t_best) { st_state_digest(c, dx); o->observe_err = strcmp(dx, o->dbest) != 0; }
    for (int64_t n = 0; n < back; ++n) {
        st_step(c);
        if (c->clock == t_best) { st_state_digest(c, dx); o->observe_err = strcmp(dx, o->dbest) != 0; }
    }
    st_state_digest(c, dx);
    const int64_t erased_mid = slab_distance(c, (const st_reg (*)[ST_PAD])origin, 0);
    o->lock_origin_err = (strcmp(o->d0, dx) != 0) || erased_mid != 0;
    o->erased += erased_mid;
    o->residue += orbit_residue(c);
    for (int64_t n = 0; n < steps; ++n) {
        st_step(c);
        if (c->clock == t_best) { st_state_digest(c, dx); o->observe_err = strcmp(dx, o->dbest) != 0; }
    }
    st_state_digest(c, dx);
    o->lock_plus_err = strcmp(o->dplus, dx) != 0;
    for (int64_t n = 0; n < steps; ++n) st_unstep(c);
    st_state_digest(c, dx);
    const int64_t erased_end = slab_distance(c, (const st_reg (*)[ST_PAD])origin, 0);
    o->erased += erased_end;
    o->inv_err |= (strcmp(o->d0, dx) != 0) || erased_end != 0;
    o->residue += orbit_residue(c);
    o->tens += st_tensor_mismatches(c);
    o->bank += st_consistency_errors(c);
    o->album_events = c->events + c->album_n;
    o->ticks = 4 * steps + 2 * back;
    o->wall = now_s() - w0;
}

static int orbit_bad(const Orbit *o) {
    return o->inv_err | o->residue | o->lock_origin_err | o->lock_plus_err | o->observe_err | o->tens | o->bank |
           (o->album_events != 0) | (o->erased != 0);
}

static int cmd_interior(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "interior M K N [--from cert.json] [--key X] [--steps n] [--back k] [--ghost g16] [--band b]\n"
                        "               [--out cert.json] [--receipt r.json]\n");
        return 2;
    }
    const int M = atoi(argv[0]), K = atoi(argv[1]), N = atoi(argv[2]);
    const char *from = NULL, *out = NULL, *receipt = NULL;
    uint64_t key = 0x1A7E2102ull;
    int64_t steps = 4000000, back = 4000000;
    int ghost16 = 4096, band = -1;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--from") && i + 1 < argc) from = argv[++i];
        else if (!strcmp(argv[i], "--key") && i + 1 < argc) key = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--back") && i + 1 < argc) back = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--ghost") && i + 1 < argc) ghost16 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--band") && i + 1 < argc) band = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--receipt") && i + 1 < argc) receipt = argv[++i];
        else { fprintf(stderr, "interior: unknown option %s\n", argv[i]); return 2; }
    }
    setpriority(PRIO_PROCESS, 0, 5);
    static StCavity c;
    if (steps < 0 || back < 0 || origin_cavity(&c, M, K, N, from) != 0) { fprintf(stderr, "interior: origin unreadable for <%d,%d,%d>\n", M, K, N); return 2; }
    if (st_tensor_mismatches(&c) != 0) { fprintf(stderr, "interior: origin fails the tensor oracle\n"); return 3; }
    const int R0 = c.rank, S = c.S;
    const int ceil = band >= 0 ? R0 + band : 0;
    st_begin(&c, key, 0, +1, ST_PURE, 0, 0, 0);
    st_interior(&c, ghost16, ceil);
    const uint64_t disk0 = disk_bytes_written();
    static Orbit o;
    orbit_run(&c, M, K, N, steps, back, &o);
    const uint64_t disk1 = disk_bytes_written();

    /* the observation: live slots at the observed clock, copied across the cut */
    Term t[ST_SMAX];
    const int R = sorted_terms(S, (const st_reg (*)[ST_SMAX])o.best->reg, t);
    static StCavity g;
    load_into(&g, M, K, N, t, R);
    const int cert_mism = st_tensor_mismatches(&g) + (g.rank != R) + (R != o.best->rank);
    char sha[65];
    payload_sha(M, K, N, t, R, sha);
    const int slot_bits = M * K + K * N + M * N;
    const uint64_t G = st_ghost_volume(&c);

    char repro[512];
    {
        int n = snprintf(repro, sizeof repro, "athanor interior %d %d %d --key 0x%016" PRIx64 " --steps %" PRId64 " --back %" PRId64 " --ghost %d",
                         M, K, N, key, steps, back, ghost16);
        if (band >= 0 && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --band %d", band);
        if (from && n < (int)sizeof repro) n += snprintf(repro + n, sizeof repro - (size_t)n, " --from %s", from);
    }
    const int bad = orbit_bad(&o) | cert_mism;
    fprintf(stderr, "[%s] interior <%d,%d,%d> key 0x%" PRIx64 ": rank %d -> %d at t=%" PRId64 " (t>=0 half-orbit %d, t<=-1 half-orbit %d) | "
                    "ghost copies %" PRId64 ", interior reductions %" PRId64 ", interior plus %" PRId64 ", wall reflections %" PRId64
                    " | album_bytes=0 inv_err=%d interior_bits_erased=%" PRId64 " orbit_lock_err=%d/%d observe_err=%d tensor_mismatches=%d"
                    " | %.2f M ticks/s | external_disk_bytes=%" PRIu64 "\n",
            bad ? "FAIL" : "PASS", M, K, N, key, R0, R, o.best->clock, o.bestF.rank, o.bestB.rank, o.gcF + o.gcB, o.redF + o.redB,
            o.plusF + o.plusB, o.bounceF + o.bounceB, o.inv_err, o.erased, o.lock_origin_err, o.lock_plus_err, o.observe_err,
            o.tens + cert_mism, (double)o.ticks / o.wall / 1e6, disk1 - disk0);
    printf("%d\n", R);

    int io_err = 0;
    if (out && cert_mism == 0)
        io_err |= write_cert(out, M, K, N, t, R, from ? from : "schoolbook", R0, sha, o.wall, o.flipsF + o.flipsB, steps + back,
                             disk1 - disk0, o.inv_err, repro) != 0;
    if (receipt) {
        FILE *f = fopen(receipt, "w");
        if (!f) { perror(receipt); io_err = 1; }
        else {
            fprintf(f, "{\n  \"experiment\": \"zero_album_interior_orbit\",\n  \"tensor\": [%d,%d,%d],\n  \"field\": \"F_2\",\n  \"origin\": \"%s\",\n"
                       "  \"key\": \"0x%016" PRIx64 "\",\n  \"ghost16\": %d,\n  \"rank_ceiling\": %d,\n"
                       "  \"arc\": \"t=0 -> +%" PRId64 " -> 0 -> -%" PRId64 " -> (one unbroken walk through the origin) -> +%" PRId64 " -> 0\",\n"
                       "  \"origin_rank\": %d,\n  \"rank_observed\": %d,\n  \"observed_at_clock\": %" PRId64 ",\n  \"highest_rank_visited\": %d,\n"
                       "  \"champion_sha256\": \"%s\",\n  \"reproduce\": \"%s\",\n",
                    M, K, N, from ? from : "schoolbook", key, ghost16, ceil, steps, back, steps, R0, R, o.best->clock, o.max_rank, sha, repro);
            fprintf(f, "  \"half_orbits\": {\n"
                       "    \"t_ge_0\": {\"ticks\": %" PRId64 ", \"lowest_rank\": %d, \"at_clock\": %" PRId64 ", \"rank_records\": %d, \"rank_at_end\": %d, "
                       "\"flips\": %" PRId64 ", \"ghost_copies\": %" PRId64 ", \"interior_reductions\": %" PRId64 ", \"interior_plus_transitions\": %" PRId64
                       ", \"wall_reflections\": %" PRId64 ", \"idle_ticks\": %" PRId64 "},\n"
                       "    \"t_le_minus_1\": {\"ticks\": %" PRId64 ", \"lowest_rank\": %d, \"at_clock\": %" PRId64 ", \"rank_records\": %d, \"rank_at_end\": %d, "
                       "\"flips\": %" PRId64 ", \"ghost_copies\": %" PRId64 ", \"interior_reductions\": %" PRId64 ", \"interior_plus_transitions\": %" PRId64
                       ", \"wall_reflections\": %" PRId64 ", \"idle_ticks\": %" PRId64 "}\n  },\n",
                    steps, o.bestF.rank, o.bestF.clock, o.recordsF, o.rank_plus, o.flipsF, o.gcF, o.redF, o.plusF, o.bounceF, o.idleF,
                    back, o.bestB.rank, o.bestB.clock, o.recordsB, o.rank_minus, o.flipsB, o.gcB, o.redB, o.plusB, o.bounceB, o.idleB);
            fprintf(f, "  \"ledger\": {\n"
                       "    \"algebraic_contraction\": {\"schoolbook_rank\": %d, \"origin_rank\": %d, \"rank\": %d},\n"
                       "    \"logical_erasure\": {\"interior_bits_erased\": %" PRId64 ", \"boundary_events\": %" PRId64 ", \"album_bytes\": 0, \"garbage_bits_exported_at_cut\": 0},\n"
                       "    \"boundary_cut_fanout\": {\"observers\": 1, \"rank_records_observed\": %d, \"certificate_bits_copied\": %d, \"ghost_phase_space\": %" PRIu64
                       ", \"entropy_per_ghost_bits\": %.6f, \"ghost_slots_at_observation\": %d},\n"
                       "    \"physical_throughput\": {\"wall_s\": %.4f, \"threads\": 1, \"ticks\": %" PRId64 ", \"ticks_per_s\": %.0f, \"wall_plug_watts\": null}\n  },\n",
                    S, R0, R, o.erased, o.album_events, o.recordsF + o.recordsB, R * slot_bits, G, log2((double)G), S - R, o.wall, o.ticks,
                    (double)o.ticks / o.wall);
            fprintf(f, "  \"invariants\": {\"tensor_mismatches\": %d, \"inv_err\": %d, \"interior_bits_erased\": %" PRId64 ", \"orbit_lock_err_at_origin\": %d, "
                       "\"orbit_lock_err_at_plus_n\": %d, \"observation_replay_err\": %d, \"derived_bank_consistency_errors\": %d, "
                       "\"ledger_counters_nonzero_after_rewind\": %d, \"external_disk_bytes\": %" PRIu64 "},\n",
                    o.tens + cert_mism, o.inv_err, o.erased, o.lock_origin_err, o.lock_plus_err, o.observe_err, o.bank, o.residue, disk1 - disk0);
            fprintf(f, "  \"digest_t0\": \"%s\",\n  \"digest_plus_n\": \"%s\",\n  \"digest_minus_k\": \"%s\",\n  \"digest_at_observation\": \"%s\",\n",
                    o.d0, o.dplus, o.dminus, o.dbest);
            fprintf(f, "  \"rank_histogram_t_ge_0\": {");
            int first = 1;
            for (int r = 0; r <= S; ++r) if (o.histF[r]) { fprintf(f, "%s\"%d\": %" PRId64, first ? "" : ", ", r, o.histF[r]); first = 0; }
            fprintf(f, "},\n  \"rank_histogram_t_le_minus_1\": {");
            first = 1;
            for (int r = 0; r <= S; ++r) if (o.histB[r]) { fprintf(f, "%s\"%d\": %" PRId64, first ? "" : ", ", r, o.histB[r]); first = 0; }
            fprintf(f, "}\n}\n");
            fclose(f);
        }
    }
    return io_err ? 4 : (bad ? 1 : 0);
}

/* ---------------------------------------------------- phase II self-test */

typedef struct { HuntArgs a; HuntResult *r; int rc; } SoloRun;
static void *solo_run(void *arg) { SoloRun *s = (SoloRun *)arg; s->rc = hunt_run(&s->a, s->r); return NULL; }

static int selftest_phase2(void) {
    int fails = 0;
    static StCavity c;
    static Orbit o;
    /* zero-album interior (theorem T3(d)): one key, both half-orbits, ghost copies,
     * interior reductions and plus transitions, every rewind from present state alone */
    static const struct { int M, K, N, ghost16; int64_t n; int need; } arc[] = {
        {2,2,2, 16384, 200000, 1}, {2,2,3, 16384, 200000, 1}, {2,3,3, 8192, 200000, 1}, {3,3,3, 8192, 400000, 1},
        {3,3,4, 8192, 400000, 0}, {4,4,4, 8192, 400000, 0}, {3,4,5, 8192, 400000, 0}, {5,5,5, 8192, 400000, 0},
    };
    for (size_t f = 0; f < sizeof arc / sizeof arc[0]; ++f) {
        const int M = arc[f].M, K = arc[f].K, N = arc[f].N;
        origin_cavity(&c, M, K, N, NULL);
        st_begin(&c, 0x1A7E0000ull + f, 0, +1, ST_PURE, 0, 0, 0);
        st_interior(&c, arc[f].ghost16, 0);
        orbit_run(&c, M, K, N, arc[f].n, arc[f].n, &o);
        const int64_t gc = o.gcF + o.gcB, red = o.redF + o.redB, plus = o.plusF + o.plusB;
        const int bad = orbit_bad(&o) || (arc[f].need && (gc == 0 || red == 0 || plus == 0));
        fails += bad != 0;
        printf("[%s] interior <%d,%d,%d> t=0 -> +%" PRId64 " -> 0 -> -%" PRId64 " -> +%" PRId64 " -> 0 | rank %d, half-orbit minima %d / %d | "
               "ghost copies %" PRId64 ", interior reductions %" PRId64 ", interior plus %" PRId64 " | album_bytes=0 inv_err=%d "
               "interior_bits_erased=%" PRId64 " orbit_lock_err=%d/%d observe_err=%d tensor=%d bank=%d ledger=%d | %.2fs\n",
               bad ? "FAIL" : "PASS", M, K, N, arc[f].n, arc[f].n, arc[f].n, o.rank0, o.bestF.rank, o.bestB.rank, gc, red, plus,
               o.inv_err, o.erased, o.lock_origin_err, o.lock_plus_err, o.observe_err, o.tens, o.bank, o.residue, o.wall);
    }
    HuntResult *res = (HuntResult *)malloc(4 * sizeof(HuntResult));
    if (!res) return 1;
    /* the reflecting wall: a hunted rank-23 anchor of <3,3,3> under the ceiling 24 */
    {
        HuntArgs a;
        hunt_defaults(&a);
        a.M = 3; a.K = 3; a.N = 3; a.steps = 500000; a.rounds = 1; a.seconds = 1e9; a.quiet = 1;
        const int rc = hunt_run(&a, &res[0]);
        load_into(&c, 3, 3, 3, res[0].champ, res[0].rank);
        const int R0 = c.rank;
        st_begin(&c, 0x1A7EC311ull, 0, +1, ST_PURE, 0, 0, 0);
        st_interior(&c, 8192, R0 + 1);
        orbit_run(&c, 3, 3, 3, 200000, 200000, &o);
        const int64_t bounce = o.bounceF + o.bounceB, red = o.redF + o.redB, plus = o.plusF + o.plusB;
        const int bad = rc != 0 || orbit_bad(&o) || o.max_rank > R0 + 1 || bounce == 0 || red == 0 || plus == 0;
        fails += bad != 0;
        printf("[%s] interior wall <3,3,3> from a hunted rank-%d anchor, ceiling %d: highest rank visited %d | wall reflections %" PRId64
               ", interior plus %" PRId64 ", interior reductions %" PRId64 " | album_bytes=0 inv_err=%d interior_bits_erased=%" PRId64
               " orbit_lock_err=%d/%d\n",
               bad ? "FAIL" : "PASS", R0, R0 + 1, o.max_rank, bounce, plus, red, o.inv_err, o.erased, o.lock_origin_err, o.lock_plus_err);
    }
    /* negative_control: alter one interior bit at t = +n, then rewind.  The step law
     * is a bijection, so the altered slab lands away from the origin slab. */
    {
        origin_cavity(&c, 3, 3, 3, NULL);
        st_begin(&c, 0x1A7EC0117ull, 0, +1, ST_PURE, 0, 0, 0);
        st_interior(&c, 8192, 0);
        st_reg origin[3][ST_PAD];
        memcpy(origin, c.reg, sizeof origin);
        const int64_t n_steps = 100000;
        for (int64_t n = 0; n < n_steps; ++n) st_step(&c);
        const int s = st_select128(c.live, 0);
        st_write(&c, s, 1, c.reg[1][s] ^ 1u);
        for (int64_t n = 0; n < n_steps; ++n) st_unstep(&c);
        const int64_t unrecovered = slab_distance(&c, (const st_reg (*)[ST_PAD])origin, 0);
        const int ok = unrecovered > 0;
        printf("[%s] negative_control: 1 altered interior bit at t=+%" PRId64 " (slot %d) -> %" PRId64 " slab bits away from the origin after rewind\n",
               ok ? "PASS" : "FAIL", n_steps, s, unrecovered);
        fails += !ok;
    }
    /* zero-album hunt: interior selves promote a rank by observation alone */
    {
        HuntArgs a;
        hunt_defaults(&a);
        a.M = 2; a.K = 2; a.N = 2; a.selves = "F:0:16384,B:0:16384"; a.steps = 200000; a.rounds = 4; a.seconds = 1e9; a.quiet = 1;
        a.audit_all = 1; a.target = 7;
        const int rc = hunt_run(&a, &res[0]);
        const int ok = rc == 0 && res[0].rank == 7 && res[0].anc_album == 0 && res[0].anc_gbits == 0 && res[0].events == 0 &&
                       res[0].anc_links >= 1 && res[0].anc_audited == res[0].anc_links && res[0].erased == 0;
        printf("[%s] zero-album hunt <2,2,2> selves F:0:16384,B:0:16384: rank %d -> %d | ancestry %d links, %d replayed and rewound, "
               "album_bytes=%" PRId64 " garbage_bits=%" PRId64 " boundary_events=%" PRId64 " | inv_err=%d interior_bits_erased=%" PRId64 "\n",
               ok ? "PASS" : "FAIL", res[0].origin_rank, res[0].rank, res[0].anc_links, res[0].anc_audited, res[0].anc_album,
               res[0].anc_gbits, res[0].events, res[0].inv_total, res[0].erased);
        fails += !ok;
    }
    /* isolated-vertex retirement (theorem T8(a)): a lineage resting on a scheme with zero eligible flips is retired */
    {
        HuntArgs a;
        hunt_defaults(&a);
        a.M = 2; a.K = 2; a.N = 2; a.selves = "f:1:50"; a.steps = 200000; a.rounds = 64; a.seconds = 1e9; a.quiet = 1; a.iso_grace = 0;
        const int rc = hunt_run(&a, &res[0]);
        const int ok = rc == 0 && res[0].end == END_ISOLATED && res[0].champ_flip_slots == 0 && res[0].rank == 7 && res[0].steps < a.steps;
        printf("[%s] retirement <2,2,2>: lineage retired by %s at rank %d with %d eligible flip slots after %" PRId64 " steps\n",
               ok ? "PASS" : "FAIL", END_NAME[res[0].end], res[0].rank, res[0].champ_flip_slots, res[0].steps);
        fails += !ok;
    }
    /* reentrant hunt: four lineages side by side reproduce their solo certificates */
    {
        static const char *const self[2] = {"f:1:300", "b:1:3000"};
        SoloRun run[4];
        char solo[4][65];
        int rc = 0;
        for (int l = 0; l < 4; ++l) {
            hunt_defaults(&run[l].a);
            run[l].a.M = 3; run[l].a.K = 3; run[l].a.N = 3; run[l].a.seed = 7 + (uint64_t)(l / 2); run[l].a.selves = self[l % 2];
            run[l].a.steps = 300000; run[l].a.rounds = 1; run[l].a.seconds = 1e9; run[l].a.quiet = 1; run[l].a.iso_grace = 0;
            run[l].r = &res[l];
            rc |= hunt_run(&run[l].a, run[l].r);
            snprintf(solo[l], sizeof solo[l], "%s", res[l].sha);
        }
        pthread_t th[4];
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 4u << 20);
        for (int l = 0; l < 4; ++l) pthread_create(&th[l], &attr, solo_run, &run[l]);
        int mism = 0;
        for (int l = 0; l < 4; ++l) { pthread_join(th[l], NULL); rc |= run[l].rc; mism += strcmp(solo[l], res[l].sha) != 0; }
        pthread_attr_destroy(&attr);
        const int ok = rc == 0 && mism == 0;
        printf("[%s] reentrant hunt <3,3,3>: 4 lineages side by side, sha256_parity_err=%d against their solo runs (ranks %d %d %d %d)\n",
               ok ? "PASS" : "FAIL", mism, res[0].rank, res[1].rank, res[2].rank, res[3].rank);
        fails += !ok;
    }
    free(res);
    return fails;
}

/* -------------------------------------------------------------- vectors */

/* One sealed vector "M K N mode zshare dir key steps band L sha256": walk
 * from the schoolbook slab, compare the state digest with the digest the
 * independent model sealed, then rewind to the origin. */
static int run_vector(const char *line, int idx) {
    int M, K, N, mode, zshare, dir, band, ghost16 = 0, ceil = 0;
    long long steps, L;
    char keys[40], want[80], origin[200] = "";
    /* optional fields 12..14: ghost-copy rate, rank ceiling, origin certificate */
    const int nf = sscanf(line, "%d %d %d %d %d %d %39s %lld %d %lld %79s %d %d %199s", &M, &K, &N, &mode, &zshare, &dir, keys,
                          &steps, &band, &L, want, &ghost16, &ceil, origin);
    if (nf != 11 && nf != 13 && nf != 14) return 1;
    if (steps < 0) return 1;
    const uint64_t key = strtoull(keys, NULL, 0);
    static StCavity c;
    if (origin_cavity(&c, M, K, N, origin) != 0) return 1;
    const int64_t cap = 1 << 16;
    StEvent *album = (StEvent *)malloc((size_t)cap * sizeof(StEvent));
    st_begin(&c, key, dir > 0 ? 0 : -1, dir, mode, zshare, band, (int64_t)L);
    st_interior(&c, ghost16, ceil);
    c.album = album; c.album_cap = cap;
    char d0[65], dn[65], db[65];
    st_state_digest(&c, d0);
    static st_reg origin_reg[3][ST_PAD];
    memcpy(origin_reg, c.reg, sizeof origin_reg);
    const int64_t clock0 = c.clock;
    for (long long n = 0; n < steps; ++n) st_step(&c);
    st_state_digest(&c, dn);
    const int rank = c.rank, mism = st_tensor_mismatches(&c), over = c.album_overflow;
    const int64_t ev = c.events, album_bytes = c.album_n * (int64_t)sizeof(StEvent);
    const int64_t gc = c.gcopies, ups = c.ups, downs = c.downs, bounces = c.bounces;
    for (long long n = 0; n < steps; ++n) st_unstep(&c);
    st_state_digest(&c, db);
    const int64_t erased = slab_distance(&c, (const st_reg (*)[ST_PAD])origin_reg, clock0);
    const int residue = (c.gcopies != 0) + (c.ups != 0) + (c.downs != 0) + (c.bounces != 0) + (c.flips != 0) + (c.noops != 0) + (c.steps != 0);
    free(album);
    const int parity_err = strcmp(dn, want) != 0;
    const int inv_err = (strcmp(d0, db) != 0) || over || erased != 0 || residue != 0;
    char tag[160] = "";
    if (nf > 11)
        snprintf(tag, sizeof tag, " ghost16=%d ceil=%d origin=%s copies=%" PRId64 " up=%" PRId64 " down=%" PRId64 " bounce=%" PRId64,
                 ghost16, ceil, origin[0] ? origin : "schoolbook", gc, ups, downs, bounces);
    printf("[%s] vector %2d <%d,%d,%d> %s zshare=%d clock=%s band=%d L=%lld steps=%lld rank=%d events=%" PRId64 " album=%" PRId64 "B%s"
           " | sha256_parity_err=%d inv_err=%d interior_bits_erased=%" PRId64 " tensor_mismatches=%d\n",
           (parity_err || inv_err || mism) ? "FAIL" : "PASS", idx, M, K, N, mode == ST_DEMON ? "DEMON" : "PURE", zshare,
           dir > 0 ? "t>0" : "t<0", band, L, steps, rank, ev, album_bytes, tag, parity_err, inv_err, erased, mism);
    return parity_err || inv_err || mism;
}

/* Apply fn to every string of the JSON array stored under key. */
static int each_string(const char *buf, const char *key, int (*fn)(const char *, int), int *count) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(buf, pat);
    int n = 0, fails = 0;
    p = p ? strchr(p, '[') : NULL;
    const char *end = p ? strchr(p, ']') : NULL;
    while (p && end) {
        const char *q = strchr(p + 1, '"');
        if (!q || q > end) break;
        const char *e = strchr(q + 1, '"');
        if (!e || e > end) break;
        char line[512];
        const size_t len = (size_t)(e - q - 1);
        if (len < sizeof line) { memcpy(line, q + 1, len); line[len] = 0; fails += fn(line, n) != 0; }
        else fails++;
        n++;
        p = e;
    }
    *count = n;
    return fails;
}

static int cmd_vectors(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "vectors FILE   (harmonic_calibration.json or plain lines)\n"); return 2; }
    char *buf = slurp(argv[0]);
    if (!buf) { perror(argv[0]); return 2; }
    int n = 0, fails = 0;
    if (strstr(buf, "\"verification_vectors\"")) {
        fails = each_string(buf, "verification_vectors", run_vector, &n);
    } else {
        for (char *line = strtok(buf, "\n"); line; line = strtok(NULL, "\n")) {
            while (*line == ' ' || *line == '\t') line++;
            if (*line == 0 || *line == '#') continue;
            fails += run_vector(line, n) != 0;
            n++;
        }
    }
    free(buf);
    printf("vectors: %d checked, %d failed -> %s\n", n, fails, (n > 0 && fails == 0) ? "VECTORS PASS" : "VECTORS FAIL");
    return (n > 0 && fails == 0) ? 0 : 1;
}

/* -------------------------------------------------------------- recipes */

/* One sealed recipe "M K N seed selves steps rounds rank sha256": re-run the
 * deterministic hunt from the schoolbook slab and compare its champion with
 * the sealed one, bit for bit. */
static int g_recipe_audit_all;

static int run_recipe(const char *line, int idx) {
    char Ms[8], Ks[8], Ns[8], seed[40], selves[256], steps[24], rounds[16], sha[80];
    char opt[4][240] = {"", "", "", ""};
    int rank, want_links = -1;
    long long want_gbits = -1;
    /* fields 10 and 11: ancestry links and garbage bits across the cut; then optional
     * tokens from=CERT iso=G target=R stall=K for staged and farmed champions */
    const int nf = sscanf(line, "%7s %7s %7s %39s %255s %23s %15s %d %79s %d %lld %239s %239s %239s %239s", Ms, Ks, Ns, seed, selves,
                          steps, rounds, &rank, sha, &want_links, &want_gbits, opt[0], opt[1], opt[2], opt[3]);
    if (nf != 9 && nf < 11) return 1;
    HuntArgs a;
    hunt_defaults(&a);
    a.M = atoi(Ms); a.K = atoi(Ks); a.N = atoi(Ns);
    a.seed = strtoull(seed, NULL, 0);
    a.selves = selves;
    a.steps = atoll(steps);
    a.rounds = atoi(rounds);
    a.seconds = 1e9;
    a.quiet = 1;
    a.audit_all = g_recipe_audit_all;
    char tags[320] = "";
    for (int k = 0; k < nf - 11 && k < 4; ++k) {
        if (!strncmp(opt[k], "from=", 5)) a.from = opt[k] + 5;
        else if (!strncmp(opt[k], "iso=", 4)) a.iso_grace = atoll(opt[k] + 4);
        else if (!strncmp(opt[k], "target=", 7)) a.target = atoi(opt[k] + 7);
        else if (!strncmp(opt[k], "stall=", 6)) a.stall_rounds = atoi(opt[k] + 6);
        else return 1;
        const size_t used = strlen(tags);
        snprintf(tags + used, sizeof tags - used, " %s", opt[k]);
    }
    const double w0 = now_s();
    HuntResult *res = (HuntResult *)malloc(sizeof(HuntResult));
    if (!res) return 1;
    const int rc = hunt_run(&a, res);
    hunt_publish(res);
    free(res);
    const int parity_err = (g_last_rank != rank) || (strcmp(g_last_sha, sha) != 0);
    int ancestry_err = g_last_chain_breaks != 0;
    char anc[200];
    if (g_recipe_audit_all) {
        ancestry_err |= g_last_anc_audited != g_last_anc_links;
        if (nf >= 11) ancestry_err |= (g_last_anc_links != want_links) || (g_last_anc_gbits != (int64_t)want_gbits);
        snprintf(anc, sizeof anc, "ancestry %d links, %d replayed and rewound, %" PRId64 " garbage bits across the cut, ancestry_err=%d",
                 g_last_anc_links, g_last_anc_audited, g_last_anc_gbits, ancestry_err);
    } else {
        snprintf(anc, sizeof anc, "ancestry %d links, %d replayed and rewound", g_last_anc_links, g_last_anc_audited);
    }
    const int bad = rc || parity_err || ancestry_err || g_last_erased != 0 || g_last_disk != 0;
    printf("[%s] recipe %d <%s,%s,%s> seed %s selves %s steps %s rounds %s%s -> rank %d %s | sha256_parity_err=%d inv_err=%d "
           "interior_bits_erased=%" PRId64 " external_disk_bytes=%" PRIu64 " | %s | %.1fs\n",
           bad ? "FAIL" : "PASS", idx, Ms, Ks, Ns, seed, selves, steps, rounds, tags, g_last_rank, g_last_sha,
           parity_err, rc != 0, g_last_erased, g_last_disk, anc, now_s() - w0);
    fflush(stdout);
    return bad;
}

static int cmd_recipes(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "recipes FILE KEY [--audit-all]   (e.g. harmonic_calibration.json recipes_quick)\n"); return 2; }
    g_recipe_audit_all = (argc >= 3 && !strcmp(argv[2], "--audit-all"));
    setpriority(PRIO_PROCESS, 0, 5);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    char *buf = slurp(argv[0]);
    if (!buf) { perror(argv[0]); return 2; }
    int n = 0;
    const int fails = each_string(buf, argv[1], run_recipe, &n);
    free(buf);
    printf("recipes[%s]%s: %d replayed, %d failed -> %s\n", argv[1], g_recipe_audit_all ? " with full-ancestry audit" : "",
           n, fails, (n > 0 && fails == 0) ? "RECIPES PASS" : "RECIPES FAIL");
    return (n > 0 && fails == 0) ? 0 : 1;
}

/* --------------------------------------------------------------- verify */

/* Certificate gate inside the engine: exact tensor identity plus the
 * canonical payload SHA-256 against the sealed field. */
static int cmd_verify(int argc, char **argv) {
    int negative = 0;
    if (argc >= 1 && !strcmp(argv[0], "--negative-control")) { negative = 1; argc--; argv++; }
    if (argc < 1) { fprintf(stderr, "verify [--negative-control] CERT...\n"); return 2; }
    int fails = 0;
    for (int a = 0; a < argc; ++a) {
        Term t[ST_SMAX];
        int M, K, N;
        const int n = load_cert(argv[a], &M, &K, &N, t);
        if (n < 0 || M < 1 || K < 1 || N < 1 || M * K * N > ST_SMAX || M * K > 32 || K * N > 32 || M * N > 32) {
            printf("[FAIL] %s: unreadable certificate\n", argv[a]);
            fails++;
            continue;
        }
        /* negative control: one altered register bit, which the gate must report */
        if (negative && n > 0) t[0].w ^= 1u;
        static StCavity c;
        load_into(&c, M, K, N, t, n);
        const int mism = st_tensor_mismatches(&c);
        char sha[65], sealed[80] = "";
        payload_sha(M, K, N, t, n, sha);
        char *buf = slurp(argv[a]);
        const int has = buf && json_str(buf, "sha256", sealed, sizeof sealed) == 0;
        free(buf);
        const int sha_err = has ? (strcmp(sha, sealed) != 0) : 0;
        const int bad = (mism != 0) || sha_err || (c.rank != n);
        if (negative) {
            const int reported = (mism != 0) && (!has || sha_err);
            printf("[%s] negative_control %s: 1 altered register bit -> tensor_mismatches=%d sha256_err=%d\n",
                   reported ? "PASS" : "FAIL", argv[a], mism, sha_err);
            fails += !reported;
            continue;
        }
        printf("[%s] %s: <%d,%d,%d> rank %d over F_2 | tensor_mismatches=%d sha256_err=%d | %s\n",
               bad ? "FAIL" : "PASS", argv[a], M, K, N, n, mism, sha_err, sha);
        fails += bad;
    }
    return fails ? 1 : 0;
}

/* ----------------------------------------------------------------- seal */

static int file_sha(const char *path, char hex[65]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    static uint8_t buf[1 << 16];
    StSha sh;
    st_sha_init(&sh);
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) st_sha_update(&sh, buf, got);
    fclose(f);
    uint8_t d[32];
    st_sha_final(&sh, d);
    st_hex(d, 32, hex);
    return 0;
}

static int cmd_sha256(int argc, char **argv) {
    int fails = 0;
    for (int a = 0; a < argc; ++a) {
        char hex[65];
        if (file_sha(argv[a], hex) != 0) { fprintf(stderr, "%s: unreadable\n", argv[a]); fails++; continue; }
        printf("%s  %s\n", hex, argv[a]);
    }
    return fails ? 1 : 0;
}

/* Manifest lines are "<sha256>  <path>", the format shasum -a 256 prints. */
static int cmd_seal_check(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "seal-check MANIFEST\n"); return 2; }
    char *buf = slurp(argv[0]);
    if (!buf) { perror(argv[0]); return 2; }
    int n = 0, fails = 0;
    for (char *line = strtok(buf, "\n"); line; line = strtok(NULL, "\n")) {
        if (strlen(line) < 67 || line[64] != ' ') continue;
        line[64] = 0;
        const char *path = line + 65;
        while (*path == ' ' || *path == '*') path++;
        char hex[65];
        const int bad = file_sha(path, hex) != 0 || strcmp(hex, line) != 0;
        printf("%s: %s\n", path, bad ? "ALTERED" : "OK");
        fails += bad;
        n++;
    }
    free(buf);
    printf("seal: %d files, %d altered -> %s\n", n, fails, (n > 0 && fails == 0) ? "SEAL PASS" : "SEAL FAIL");
    return (n > 0 && fails == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    st_global_init();
    if (argc < 2) {
        fprintf(stderr, "athanor trace|selftest|crystal|thermal|interior|hunt|farm|border|vectors|recipes|verify|sha256|seal-check ...\n");
        return 2;
    }
    if (!strcmp(argv[1], "trace"))    return cmd_trace(argc - 2, argv + 2);
    if (!strcmp(argv[1], "selftest")) return cmd_selftest();
    if (!strcmp(argv[1], "crystal"))  return cmd_crystal(argc - 2, argv + 2);
    if (!strcmp(argv[1], "thermal"))  return cmd_thermal(argc - 2, argv + 2);
    if (!strcmp(argv[1], "hunt"))     return cmd_hunt(argc - 2, argv + 2);
    if (!strcmp(argv[1], "farm"))     return cmd_farm(argc - 2, argv + 2);
    if (!strcmp(argv[1], "interior")) return cmd_interior(argc - 2, argv + 2);
    if (!strcmp(argv[1], "border"))   return cmd_border(argc - 2, argv + 2);
    if (!strcmp(argv[1], "vectors"))  return cmd_vectors(argc - 2, argv + 2);
    if (!strcmp(argv[1], "recipes"))  return cmd_recipes(argc - 2, argv + 2);
    if (!strcmp(argv[1], "verify"))   return cmd_verify(argc - 2, argv + 2);
    if (!strcmp(argv[1], "sha256"))   return cmd_sha256(argc - 2, argv + 2);
    if (!strcmp(argv[1], "seal-check")) return cmd_seal_check(argc - 2, argv + 2);
    fprintf(stderr, "unknown command %s\n", argv[1]);
    return 2;
}
