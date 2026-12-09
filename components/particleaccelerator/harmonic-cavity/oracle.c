/* oracle.c -- independent boundary oracle for F_2 matrix-multiplication
 * certificates.  Self-contained ISO C11: its own JSON scan, its own SHA-256,
 * explicit matrix arithmetic.  It shares no code with stone.h or athanor.c.
 *
 * A certificate holds a rank-R bilinear scheme for <M,K,N>: for A (M x K) and
 * B (K x N) over F_2,
 *
 *      m_r    = <u_r, vec(A)> * <v_r, vec(B)>          r = 0 .. R-1
 *      vec(C) = sum_r m_r * w_r
 *
 * with bit i*K+k of u addressing A[i][k], bit k*N+j of v addressing B[k][j]
 * and bit i*N+j of w addressing C[i][j].
 *
 * Checks:
 *   1. every pair of basis matrices (E_ik, E_k'j): scheme product equals the
 *      schoolbook product (bilinearity extends this to every input);
 *   2. 64 seeded dense random pairs: scheme product equals schoolbook product;
 *   3. SHA-256 of the canonical payload {"M":..,"K":..,"N":..,"rank":..,
 *      "u":[..],"v":[..],"w":[..]} equals the sealed "sha256" field.
 *
 *      oracle CERT.json ...                      exit status 0 when every certificate passes
 *      oracle --negative-control CERT.json ...   alters one register bit of each certificate in
 *                                                memory; exit status 0 when every alteration is reported
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OR_MAXR 512
#define OR_MAXD 8
#define OR_DENSE 64

/* ---------------------------------------------------------------- SHA-256 */

static const uint32_t OR_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static uint32_t or_ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

/* One-shot digest of a complete message. */
static void or_sha256(const uint8_t *msg, size_t len, char hex[65]) {
    uint32_t H[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const size_t total = ((len + 9 + 63) / 64) * 64;
    uint8_t *m = (uint8_t *)calloc(total, 1);
    memcpy(m, msg, len);
    m[len] = 0x80;
    const uint64_t bits = (uint64_t)len * 8u;
    for (int i = 0; i < 8; ++i) m[total - 1 - (size_t)i] = (uint8_t)(bits >> (8 * i));
    for (size_t off = 0; off < total; off += 64) {
        uint32_t W[64];
        for (int t = 0; t < 16; ++t)
            W[t] = ((uint32_t)m[off + 4 * (size_t)t] << 24) | ((uint32_t)m[off + 4 * (size_t)t + 1] << 16) |
                   ((uint32_t)m[off + 4 * (size_t)t + 2] << 8) | (uint32_t)m[off + 4 * (size_t)t + 3];
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = or_ror(W[t - 15], 7) ^ or_ror(W[t - 15], 18) ^ (W[t - 15] >> 3);
            const uint32_t s1 = or_ror(W[t - 2], 17) ^ or_ror(W[t - 2], 19) ^ (W[t - 2] >> 10);
            W[t] = W[t - 16] + s0 + W[t - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = or_ror(e, 6) ^ or_ror(e, 11) ^ or_ror(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + OR_K[t] + W[t];
            const uint32_t S0 = or_ror(a, 2) ^ or_ror(a, 13) ^ or_ror(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    free(m);
    for (int i = 0; i < 8; ++i) snprintf(hex + 8 * i, 9, "%08x", H[i]);
}

/* ------------------------------------------------------------ certificate */

typedef struct {
    int M, K, N, R, rank_field, has_seal;
    uint64_t u[OR_MAXR], v[OR_MAXR], w[OR_MAXR];
    char sealed[80];
} OrCert;

/* Position just after the colon of a top-level style  "key" :  occurrence. */
static const char *or_key(const char *buf, const char *key) {
    char pat[40];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const size_t n = strlen(pat);
    for (const char *p = strstr(buf, pat); p; p = strstr(p + 1, pat)) {
        const char *q = p + n;
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        if (*q == ':') return q + 1;
    }
    return NULL;
}

static int or_int(const char *buf, const char *key, int *out) {
    const char *p = or_key(buf, key);
    if (!p) return -1;
    *out = (int)strtol(p, NULL, 10);
    return 0;
}

static int or_list(const char *buf, const char *key, uint64_t *out) {
    const char *p = or_key(buf, key);
    if (!p) return -1;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '[') return -1;
    p++;
    int n = 0;
    for (;;) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;
        if (*p == ']') return n;
        if (*p < '0' || *p > '9' || n >= OR_MAXR) return -1;
        char *end;
        out[n++] = strtoull(p, &end, 10);
        p = end;
    }
}

static int or_load(const char *path, OrCert *c) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    const size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    memset(c, 0, sizeof *c);
    int bad = or_int(buf, "M", &c->M) | or_int(buf, "K", &c->K) | or_int(buf, "N", &c->N);
    const int nu = or_list(buf, "u", c->u), nv = or_list(buf, "v", c->v), nw = or_list(buf, "w", c->w);
    bad |= (nu <= 0 || nu != nv || nu != nw);
    c->R = nu;
    c->rank_field = nu;
    (void)or_int(buf, "rank", &c->rank_field);
    const char *s = or_key(buf, "sha256");
    if (s) {
        const char *q = strchr(s, '"');
        const char *e = q ? strchr(q + 1, '"') : NULL;
        if (q && e && (size_t)(e - q - 1) < sizeof c->sealed) {
            memcpy(c->sealed, q + 1, (size_t)(e - q - 1));
            c->has_seal = 1;
        }
    }
    free(buf);
    return bad ? -1 : 0;
}

/* -------------------------------------------------------- matrix arithmetic */

typedef struct { int a[OR_MAXD][OR_MAXD]; } OrMat;

static void or_schoolbook(const OrMat *A, const OrMat *B, OrMat *C, int M, int K, int N) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            int acc = 0;
            for (int k = 0; k < K; ++k) acc ^= A->a[i][k] & B->a[k][j];
            C->a[i][j] = acc;
        }
}

static uint64_t or_vec(const OrMat *X, int rows, int cols) {
    uint64_t x = 0;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            if (X->a[i][j]) x |= 1ull << (i * cols + j);
    return x;
}

static int or_parity(uint64_t x) {
    int p = 0;
    while (x) { p ^= 1; x &= x - 1; }
    return p;
}

static uint64_t or_scheme(const OrCert *c, uint64_t a, uint64_t b) {
    uint64_t out = 0;
    for (int r = 0; r < c->R; ++r)
        if (or_parity(c->u[r] & a) && or_parity(c->v[r] & b)) out ^= c->w[r];
    return out;
}

static uint64_t or_rng(uint64_t *s) {
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return *s * 0x2545F4914F6CDD1Dull;
}

static int or_check(const char *path, int negative) {
    static OrCert c;
    if (or_load(path, &c) != 0) { printf("[FAIL] %s: unreadable certificate\n", path); return 0; }
    const int M = c.M, K = c.K, N = c.N, R = c.R;
    if (M < 1 || K < 1 || N < 1 || M > OR_MAXD || K > OR_MAXD || N > OR_MAXD) {
        printf("[FAIL] %s: format <%d,%d,%d> lies outside 1..%d\n", path, M, K, N, OR_MAXD);
        return 0;
    }
    /* negative control: one altered register bit, which the checks below must report */
    if (negative && R > 0) c.w[0] ^= 1;
    int shape_bad = (c.rank_field != R);
    for (int r = 0; r < R; ++r) {
        shape_bad |= (c.u[r] == 0) || (M * K < 64 && (c.u[r] >> (M * K)) != 0);
        shape_bad |= (c.v[r] == 0) || (K * N < 64 && (c.v[r] >> (K * N)) != 0);
        shape_bad |= (c.w[r] == 0) || (M * N < 64 && (c.w[r] >> (M * N)) != 0);
    }

    /* 1. all basis pairs */
    int basis_bad = 0, basis_n = 0;
    OrMat A, B, C;
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            for (int k2 = 0; k2 < K; ++k2)
                for (int j = 0; j < N; ++j) {
                    memset(&A, 0, sizeof A);
                    memset(&B, 0, sizeof B);
                    A.a[i][k] = 1;
                    B.a[k2][j] = 1;
                    or_schoolbook(&A, &B, &C, M, K, N);
                    basis_bad += or_scheme(&c, or_vec(&A, M, K), or_vec(&B, K, N)) != or_vec(&C, M, N);
                    basis_n++;
                }
    /* 2. dense trials */
    int dense_bad = 0;
    uint64_t seed = 0x5EA1ED0C0FFEE123ull;
    for (int t = 0; t < OR_DENSE; ++t) {
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < K; ++k) A.a[i][k] = (int)(or_rng(&seed) >> 63);
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j) B.a[k][j] = (int)(or_rng(&seed) >> 63);
        or_schoolbook(&A, &B, &C, M, K, N);
        dense_bad += or_scheme(&c, or_vec(&A, M, K), or_vec(&B, K, N)) != or_vec(&C, M, N);
    }
    /* 3. canonical digest */
    const size_t cap = 128 + (size_t)R * 3 * 22;
    char *pay = (char *)malloc(cap);
    size_t n = (size_t)snprintf(pay, cap, "{\"M\":%d,\"K\":%d,\"N\":%d,\"rank\":%d,\"u\":[", M, K, N, R);
    for (int r = 0; r < R; ++r) n += (size_t)snprintf(pay + n, cap - n, r ? ",%" PRIu64 : "%" PRIu64, c.u[r]);
    n += (size_t)snprintf(pay + n, cap - n, "],\"v\":[");
    for (int r = 0; r < R; ++r) n += (size_t)snprintf(pay + n, cap - n, r ? ",%" PRIu64 : "%" PRIu64, c.v[r]);
    n += (size_t)snprintf(pay + n, cap - n, "],\"w\":[");
    for (int r = 0; r < R; ++r) n += (size_t)snprintf(pay + n, cap - n, r ? ",%" PRIu64 : "%" PRIu64, c.w[r]);
    n += (size_t)snprintf(pay + n, cap - n, "]}");
    char hex[65];
    or_sha256((const uint8_t *)pay, n, hex);
    free(pay);
    const int sha_err = c.has_seal ? (strcmp(hex, c.sealed) != 0) : 0;

    const int ok = !shape_bad && basis_bad == 0 && dense_bad == 0 && sha_err == 0;
    if (negative) {
        const int reported = basis_bad > 0 && (!c.has_seal || sha_err);
        printf("[%s] negative_control %s: 1 altered register bit -> basis pairs %d/%d | dense trials %d/%d | sha256_err=%d\n",
               reported ? "PASS" : "FAIL", path, basis_n - basis_bad, basis_n, OR_DENSE - dense_bad, OR_DENSE, sha_err);
        return reported;
    }
    printf("[%s] %s: <%d,%d,%d> rank %d over F_2 (schoolbook %d) | basis pairs %d/%d | dense trials %d/%d | sha256_err=%d | %s%s\n",
           ok ? "PASS" : "FAIL", path, M, K, N, R, M * K * N, basis_n - basis_bad, basis_n, OR_DENSE - dense_bad, OR_DENSE,
           sha_err, hex, shape_bad ? " | register shape nonconforming" : "");
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        /* self-test of the digest on the standard vector "abc" */
        char hex[65];
        or_sha256((const uint8_t *)"abc", 3, hex);
        const int ok = strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0;
        printf("oracle sha256(\"abc\") %s\nusage: oracle [--negative-control] CERT.json ...\n", ok ? "conforms" : "nonconforming");
        return ok ? 2 : 3;
    }
    const int negative = strcmp(argv[1], "--negative-control") == 0;
    const int first = negative ? 2 : 1, total = argc - first;
    int pass = 0;
    for (int a = first; a < argc; ++a) pass += or_check(argv[a], negative);
    const int all = total > 0 && pass == total;
    if (negative)
        printf("oracle negative control: %d altered certificates, %d reported -> %s\n", total, pass,
               all ? "ORACLE CONTROL PASS" : "ORACLE CONTROL FAIL");
    else
        printf("oracle: %d certificates, %d pass -> %s\n", total, pass, all ? "ORACLE PASS" : "ORACLE FAIL");
    return all ? 0 : 1;
}
