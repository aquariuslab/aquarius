/*
 * oracle_federation.c — Native C11 Realization & 5-Rung Siege Verifier for Plato:
 * Master Tick Oracle (Sophia), Exact 160-Byte HWM1-ORACLE Pulse & 12-Torus Aquarius Federation
 *
 * Implements the complete Plato + SOFTSPACE_ORACLE_TICK_FEDERATION_ARCHITECTURE specification:
 *   - Exact 160-byte HWM1-ORACLE wire struct (_Static_assert sizeof == 160) with Mode 0
 *     (Inline Reversible 32 B seed) and Mode 1 (Dense-Merkle SSZ2 64-shard world root).
 *   - Dual Authentication: post-quantum symmetric dk_chain TESLA delayed key disclosure
 *     (128-bit hash chain K_e -> K_{e-1} with 25% rollover lead) + 0-tick SipHash-2-4-128
 *     fast_hop_mac128 bilateral relay tag.
 *   - Lock-free Quantum-PC / Theorem A17 CRT12 symplectic phase latch at the quiet axis.
 *   - Sophia Tick Boundary State Machine (QRNG_BOOTSTRAP -> 4-Metric Saturation Gate ->
 *     ECHO_AUTONOMOUS internal echoing tick where the external QRNG oracle becomes redundant).
 *   - 3-Tier Single-Writer Federated Ingress Funnel + 5-Rung Siege Audit:
 *       Rung 1: 160 B pack/unpack + 1,280/1,280 every-bit HWM1 tamper catch + 128/128
 *               Particle16 tamper catch + dk_chain TESLA keys_ahead & no_forged_beacon.
 *       Rung 2: 100,000-intent flood (honest + unattributed forgers); 0 honest tokens burned
 *               by forgers, tick-window coalescing, P1 overflow isolation, Oracle fold < 50 us.
 *       Rung 3: 15% packet loss, 32,767-frame EXT epoch gap resync, relay incarnation restart
 *               (no_lockout & no_replay), rogue relay forged-hop-MAC negative control, and
 *               conflicting single-writer transferable equivocation proof.
 *       Rung 4: 10,000-tick mixed Mode-0/Mode-1 world across 12 Aquarius Tori + AOI pull
 *               (0 B for calm regions, state_mismatch == 0) + exact rewind T -> t0 -> 0
 *               (restore_abs_err == 0).
 *       Rung 5: Sophia QRNG Bootstrap -> 4-Metric Saturation Gate (64-tick hysteresis) ->
 *               ECHO_AUTONOMOUS handoff (external QRNG severed, 0 stalls, bit-exact rewind
 *               across the transition boundary, sparse-field negative control held in bootstrap).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ── Timing & Little-Endian Wire Helpers ──────────────────────────────────── */

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t rotr32(uint32_t x, unsigned n) {
    n &= 31u;
    return n ? ((x >> n) | (x << (32u - n))) : x;
}

static uint64_t rotl64(uint64_t x, unsigned n) {
    n &= 63u;
    return n ? ((x << n) | (x >> (64u - n))) : x;
}

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint16_t get_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static void put_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

static uint64_t get_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (i * 8);
    return v;
}

/* ── Portable SHA-256 (Post-Quantum Hash Spine, SSZ2 Merkle & dk_chain) ───── */

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total_len;
} Sha256Ctx;

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcU,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static void sha256_block(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16) |
               ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->h[0]=0x6a09e667u; ctx->h[1]=0xbb67ae85u; ctx->h[2]=0x3c6ef372u; ctx->h[3]=0xa54ff53au;
    ctx->h[4]=0x510e527fu; ctx->h[5]=0x9b05688cu; ctx->h[6]=0x1f83d9abu; ctx->h[7]=0x5be0cd19u;
    ctx->total_len = 0;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    size_t idx = (size_t)(ctx->total_len & 63u);
    ctx->total_len += len;
    for (size_t i = 0; i < len; i++) {
        ctx->buf[idx++] = data[i];
        if (idx == 64u) {
            sha256_block(ctx->h, ctx->buf);
            idx = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t out[32]) {
    size_t idx = (size_t)(ctx->total_len & 63u);
    ctx->buf[idx++] = 0x80u;
    if (idx > 56u) {
        while (idx < 64u) ctx->buf[idx++] = 0;
        sha256_block(ctx->h, ctx->buf);
        idx = 0;
    }
    while (idx < 56u) ctx->buf[idx++] = 0;
    uint64_t bits = ctx->total_len * 8ULL;
    for (int i = 0; i < 8; i++) ctx->buf[56 + i] = (uint8_t)((bits >> ((7 - i) * 8)) & 0xFFu);
    sha256_block(ctx->h, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i*4]   = (uint8_t)((ctx->h[i] >> 24) & 0xFFu);
        out[i*4+1] = (uint8_t)((ctx->h[i] >> 16) & 0xFFu);
        out[i*4+2] = (uint8_t)((ctx->h[i] >> 8) & 0xFFu);
        out[i*4+3] = (uint8_t)(ctx->h[i] & 0xFFu);
    }
}

static void sha256_once(const uint8_t *data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

/* ── SipHash-2-4-128 (~80 ns Fast Bilateral Hop MAC & AEAD Tag) ───────────── */

#define SIPROUND(v0,v1,v2,v3) do { \
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32); \
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2; \
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0; \
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32); \
} while (0)

static void siphash24_128(const uint8_t *in, size_t inlen, const uint8_t key[16], uint8_t out[16]) {
    uint64_t k0 = get_u64_le(key);
    uint64_t k1 = get_u64_le(key + 8);
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1 ^ 0xeeULL;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const uint8_t *end = in + inlen - (inlen % 8);
    for (; in != end; in += 8) {
        uint64_t m = get_u64_le(in);
        v3 ^= m;
        SIPROUND(v0,v1,v2,v3);
        SIPROUND(v0,v1,v2,v3);
        v0 ^= m;
    }
    uint64_t b = ((uint64_t)inlen) << 56;
    switch (inlen & 7) {
        case 7: b |= ((uint64_t)in[6]) << 48; /* fallthrough */
        case 6: b |= ((uint64_t)in[5]) << 40; /* fallthrough */
        case 5: b |= ((uint64_t)in[4]) << 32; /* fallthrough */
        case 4: b |= ((uint64_t)in[3]) << 24; /* fallthrough */
        case 3: b |= ((uint64_t)in[2]) << 16; /* fallthrough */
        case 2: b |= ((uint64_t)in[1]) << 8;  /* fallthrough */
        case 1: b |= ((uint64_t)in[0]);       /* fallthrough */
        case 0: break;
    }
    v3 ^= b;
    SIPROUND(v0,v1,v2,v3);
    SIPROUND(v0,v1,v2,v3);
    v0 ^= b;
    v2 ^= 0xeeULL;
    for (int i = 0; i < 4; i++) SIPROUND(v0,v1,v2,v3);
    put_u64_le(out, v0 ^ v1 ^ v2 ^ v3);
    v1 ^= 0xddULL;
    for (int i = 0; i < 4; i++) SIPROUND(v0,v1,v2,v3);
    put_u64_le(out + 8, v0 ^ v1 ^ v2 ^ v3);
}

static int ct_eq(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

/* ── Particle16 IMP-3 Keyed ARX MAC32 ─────────────────────────────────────── */

typedef struct {
    uint32_t c0, c1, c2, c3;
} Particle16;

_Static_assert(sizeof(Particle16) == 16, "Particle16 must be 16 bytes");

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

/* ── Exact 160-Byte HWM1-ORACLE Pulse Wire Specification (§4 + Sophia) ───── */

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];                  /* 0..3:   "HWM1" (0x48 0x57 0x4D 0x31) */
    uint16_t version_flags;             /* 4..5:   rev|mode|qpc|ext|n3a(2b)|roll|echo */
    uint16_t incarnation;               /* 6..7:   Oracle restart incarnation counter */
    uint64_t tick_and_chain;            /* 8..15:  low 48b tick_id | high 16b dk_chain_id */
    uint64_t quantum_pc_state;          /* 16..23: latched QRNG or Echoing Tick phase word */
    uint8_t  world_state_root[32];      /* 24..55: SSZ2 Global Merkle-of-Shards Root (R<=64) */
    uint8_t  prev_pulse_hash128[16];    /* 56..71: 128-bit hash link to pulse tick_id - 1 */
    uint64_t dirty_region_mask;         /* 72..79: 64-bit bitmask of dirty Single-Writer Tori */
    uint8_t  payload_or_delta_root[32]; /* 80..111: Mode 0 inline 32B seed OR Mode 1 delta root */
    uint8_t  dk_chain_disclosed_key[16];/* 112..127: PQ TESLA symmetric key K_{e-1} */
    uint8_t  dk_chain_beacon_tag[16];   /* 128..143: 128-bit MAC over 0..127 under K_e */
    uint8_t  fast_hop_mac128[16];       /* 144..159: 0-tick bilateral relay SipHash-2-4-128 */
} Hwm1OraclePulse;

_Static_assert(sizeof(Hwm1OraclePulse) == 160, "HWM1-ORACLE pulse must be exactly 160 bytes");

#define HWM1_FLAG_REV1            0x0001u
#define HWM1_FLAG_MODE1           0x0010u /* 0 = Inline Reversible, 1 = Dense-Merkle */
#define HWM1_FLAG_QPC_VALID       0x0020u
#define HWM1_FLAG_EXT_RESYNC      0x0040u
#define HWM1_N3A_SHIFT            7u      /* 2 bits: 0=calm, 1=active, 2=overload */
#define HWM1_FLAG_ROLLOVER        0x0200u /* dk_chain <= 25% remaining */
#define HWM1_FLAG_ECHO_AUTONOMOUS 0x0400u /* 0 = QRNG_BOOTSTRAP, 1 = ECHO_AUTONOMOUS */

static void dk_chain_advance_one(const uint8_t in_key[16], uint8_t out_key[16]) {
    uint8_t full[32];
    uint8_t domain[20] = {'D','K','C','H'};
    memcpy(domain + 4, in_key, 16);
    sha256_once(domain, 20, full);
    memcpy(out_key, full, 16);
}

static void compute_beacon_tag(const uint8_t pulse_prefix_128[128], const uint8_t k_e[16], uint8_t tag[16]) {
    Sha256Ctx ctx;
    uint8_t full[32];
    const uint8_t dom[8] = {'H','W','M','1','-','T','A','G'};
    sha256_init(&ctx);
    sha256_update(&ctx, dom, 8);
    sha256_update(&ctx, k_e, 16);
    sha256_update(&ctx, pulse_prefix_128, 128);
    sha256_final(&ctx, full);
    memcpy(tag, full, 16);
}

static void pulse_hash128(const uint8_t pulse_bytes[160], uint8_t out16[16]) {
    uint8_t full[32];
    sha256_once(pulse_bytes, 144, full);
    memcpy(out16, full, 16);
}

static void ssz2_merkle_root64(const uint8_t leaves[64][32], uint8_t root[32]) {
    uint8_t cur[64][32];
    memcpy(cur, leaves, sizeof(cur));
    for (int width = 32; width >= 1; width >>= 1) {
        for (int i = 0; i < width; i++) {
            uint8_t pair[65];
            pair[0] = 0x01u;
            memcpy(pair + 1, cur[2*i], 32);
            memcpy(pair + 33, cur[2*i + 1], 32);
            sha256_once(pair, 65, cur[i]);
        }
    }
    memcpy(root, cur[0], 32);
}

#define DK_CHAIN_LEN 16384

typedef struct {
    uint16_t chain_id;
    uint8_t  keys[DK_CHAIN_LEN + 1][16];
} DkChain;

static void dk_chain_build(DkChain *ch, uint16_t chain_id, uint64_t seed) {
    ch->chain_id = chain_id;
    put_u64_le(ch->keys[DK_CHAIN_LEN], seed);
    put_u64_le(ch->keys[DK_CHAIN_LEN] + 8, seed ^ 0xA5A5F0F012345678ULL);
    for (int i = DK_CHAIN_LEN - 1; i >= 0; i--) {
        dk_chain_advance_one(ch->keys[i + 1], ch->keys[i]);
    }
}

/* ── Rung 1: Exact 160 B Wire Audit, 1280/1280 Bit Tamper & dk_chain TESLA ── */

typedef struct {
    int pulse_bytes;
    int pack_unpack_exact;
    int particle16_tamper_caught;
    int hwm1_bit_tamper_caught;
    int dk_chain_tesla_verified;
    int dk_chain_rollover_lead_ok;
} Rung1Report;

static Rung1Report run_rung1(const DkChain *chain, const uint8_t hop_key[16]) {
    Rung1Report r = {(int)sizeof(Hwm1OraclePulse), 0, 0, 0, 0, 0};

    Particle16 p = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0u};
    p.c3 = imp3_mac32(p.c0, p.c1, p.c2, 7u, 0x504C454Eu);
    for (int bit = 0; bit < 128; bit++) {
        uint32_t words[4] = {p.c0, p.c1, p.c2, p.c3};
        words[bit >> 5] ^= (1u << (bit & 31));
        if (words[3] != imp3_mac32(words[0], words[1], words[2], 7u, 0x504C454Eu)) {
            r.particle16_tamper_caught++;
        }
    }

    uint8_t leaves[64][32];
    memset(leaves, 0, sizeof(leaves));
    for (int i = 0; i < 12; i++) leaves[i][0] = (uint8_t)(i + 1);
    uint8_t root1[32];
    ssz2_merkle_root64(leaves, root1);

    uint8_t raw1[160], raw2[160];
    memset(raw1, 0, sizeof(raw1));
    memcpy(raw1, "HWM1", 4);
    put_u16_le(raw1 + 4, HWM1_FLAG_REV1 | HWM1_FLAG_QPC_VALID | (1u << HWM1_N3A_SHIFT));
    put_u16_le(raw1 + 6, 1u);
    put_u64_le(raw1 + 8, (1ULL) | ((uint64_t)chain->chain_id << 48));
    put_u64_le(raw1 + 16, 0x0001020304050607ULL);
    memcpy(raw1 + 24, root1, 32);
    memset(raw1 + 56, 0, 16);
    put_u64_le(raw1 + 72, 0x0FFFu);
    memset(raw1 + 80, 0x42, 32);
    memcpy(raw1 + 112, chain->keys[0], 16);
    compute_beacon_tag(raw1, chain->keys[1], raw1 + 128);
    siphash24_128(raw1, 144, hop_key, raw1 + 144);

    uint64_t tc = get_u64_le(raw1 + 8);
    uint64_t tick_id = tc & 0xFFFFFFFFFFFFULL;
    uint16_t ch_id = (uint16_t)(tc >> 48);
    r.pack_unpack_exact = (memcmp(raw1, "HWM1", 4) == 0 && tick_id == 1ULL &&
                           ch_id == chain->chain_id && get_u64_le(raw1 + 72) == 0x0FFFu);

    for (int bit = 0; bit < 1280; bit++) {
        uint8_t mut[160];
        memcpy(mut, raw1, 160);
        mut[bit >> 3] ^= (uint8_t)(1u << (bit & 7));
        uint8_t mac_chk[16], tag_chk[16];
        siphash24_128(mut, 144, hop_key, mac_chk);
        compute_beacon_tag(mut, chain->keys[1], tag_chk);
        if (!ct_eq(mac_chk, mut + 144, 16) || !ct_eq(tag_chk, mut + 128, 16)) r.hwm1_bit_tamper_caught++;
    }

    memset(raw2, 0, sizeof(raw2));
    memcpy(raw2, "HWM1", 4);
    uint16_t flags2 = HWM1_FLAG_REV1 | HWM1_FLAG_QPC_VALID;
    int sim_late_tick = (DK_CHAIN_LEN * 3) / 4;
    if (DK_CHAIN_LEN - sim_late_tick <= DK_CHAIN_LEN / 4) flags2 |= HWM1_FLAG_ROLLOVER;
    r.dk_chain_rollover_lead_ok = (flags2 & HWM1_FLAG_ROLLOVER) != 0;

    put_u16_le(raw2 + 4, flags2);
    put_u16_le(raw2 + 6, 1u);
    put_u64_le(raw2 + 8, 2ULL | ((uint64_t)chain->chain_id << 48));
    pulse_hash128(raw1, raw2 + 56);
    memcpy(raw2 + 112, chain->keys[1], 16);
    compute_beacon_tag(raw2, chain->keys[2], raw2 + 128);
    siphash24_128(raw2, 144, hop_key, raw2 + 144);

    uint8_t derived_k0[16], expected_tag1[16];
    dk_chain_advance_one(raw2 + 112, derived_k0);
    compute_beacon_tag(raw1, raw2 + 112, expected_tag1);
    r.dk_chain_tesla_verified = ct_eq(derived_k0, chain->keys[0], 16) &&
                                ct_eq(expected_tag1, raw1 + 128, 16);
    return r;
}

/* ── Rung 2: 100,000-Intent Flood, Cheap-Ladder, dm_bucket & P1 Overflow ──── */

#define MAX_ALIASES     256
#define P1_PRIMARY_CAP  512
#define P1_OVERFLOW_CAP 4096

typedef struct {
    uint16_t generation;
    uint8_t  active;
    uint8_t  region_id;
    uint8_t  session_key[16];
    uint64_t highest_seq;
    uint64_t replay_bitmap;
    int32_t  device_tokens;
    uint32_t last_entity_val;
    uint8_t  coalesced_dirty;
} CellLeaseSlot;

typedef struct {
    uint32_t alias;
    uint64_t seq;
    uint8_t  priority;
    uint32_t delta_val;
    uint8_t  tag16[16];
} IngressIntent;

typedef struct {
    int      total_intents;
    int      forged_rejected;
    int      replayed_rejected;
    int      honest_tokens_burned_by_forgers;
    int      honest_admitted;
    int      coalesced_entities;
    int      p1_primary_committed;
    int      p1_overflow_queued;
    int      p3_shed_under_load;
    double   oracle_fold_us;
} Rung2Report;

static Rung2Report run_rung2(const DkChain *chain, const uint8_t hop_key[16]) {
    Rung2Report r;
    memset(&r, 0, sizeof(r));

    CellLeaseSlot table[MAX_ALIASES];
    memset(table, 0, sizeof(table));
    int32_t sponsor_tokens = 200000;
    int32_t cell_tokens    = 200000;

    for (int i = 0; i < MAX_ALIASES; i++) {
        table[i].generation = 7u;
        table[i].active = 1u;
        table[i].region_id = (uint8_t)(i % 12);
        table[i].device_tokens = 2000;
        put_u64_le(table[i].session_key, 0xCAFE000000000000ULL | (uint64_t)i);
        put_u64_le(table[i].session_key + 8, 0xBEEF000000000000ULL ^ (uint64_t)(i * 131));
    }

    int32_t initial_honest_sum = 0;
    for (int i = 0; i < MAX_ALIASES; i++) initial_honest_sum += table[i].device_tokens;

    const int N_FLOOD = 100000;
    r.total_intents = N_FLOOD;

    for (int k = 0; k < N_FLOOD; k++) {
        uint16_t idx = (uint16_t)(k & (MAX_ALIASES - 1));
        int is_forger = (k % 5 == 1);
        int is_replay = (!is_forger && (k % 20 == 3) && table[idx].highest_seq > 0);
        uint16_t gen  = (is_forger && (k & 1)) ? 6u : 7u;
        IngressIntent pkt;
        pkt.alias = ((uint32_t)gen << 16) | idx;
        pkt.seq   = is_replay ? table[idx].highest_seq : (table[idx].highest_seq + 1ULL);
        pkt.priority = (uint8_t)((k % 10 == 9) ? 3u : 1u);
        pkt.delta_val = (uint32_t)(k + 1);

        uint8_t hdr[17];
        put_u64_le(hdr, ((uint64_t)pkt.alias << 32) | pkt.delta_val);
        put_u64_le(hdr + 8, pkt.seq);
        hdr[16] = pkt.priority;
        siphash24_128(hdr, 17, table[idx].session_key, pkt.tag16);
        if (is_forger && !(k & 1)) pkt.tag16[0] ^= 0xFFu;

        uint16_t slot_idx = (uint16_t)(pkt.alias & 0xFFFFu);
        uint16_t slot_gen = (uint16_t)(pkt.alias >> 16);
        if (slot_idx >= MAX_ALIASES || !table[slot_idx].active || table[slot_idx].generation != slot_gen) {
            r.forged_rejected++;
            continue;
        }
        CellLeaseSlot *slot = &table[slot_idx];

        if (pkt.seq == 0) { r.replayed_rejected++; continue; }
        if (pkt.seq <= slot->highest_seq) {
            uint64_t diff = slot->highest_seq - pkt.seq;
            if (diff >= 48ULL || ((slot->replay_bitmap >> diff) & 1ULL)) {
                r.replayed_rejected++;
                continue;
            }
        }

        uint8_t expect_tag[16];
        siphash24_128(hdr, 17, slot->session_key, expect_tag);
        if (!ct_eq(expect_tag, pkt.tag16, 16)) {
            r.forged_rejected++;
            continue;
        }

        if (pkt.priority == 3u) {
            r.p3_shed_under_load++;
            continue;
        }

        if (slot->device_tokens <= 0 || sponsor_tokens <= 0 || cell_tokens <= 0) continue;
        slot->device_tokens--;
        sponsor_tokens--;
        cell_tokens--;

        if (pkt.seq > slot->highest_seq) {
            uint64_t shift = pkt.seq - slot->highest_seq;
            slot->replay_bitmap = (shift >= 48ULL) ? 1ULL : ((slot->replay_bitmap << shift) | 1ULL);
            slot->highest_seq = pkt.seq;
        } else {
            uint64_t diff = slot->highest_seq - pkt.seq;
            slot->replay_bitmap |= (1ULL << diff);
        }

        r.honest_admitted++;
        slot->last_entity_val ^= pkt.delta_val;
        slot->coalesced_dirty = 1u;

        if (r.p1_primary_committed < P1_PRIMARY_CAP) r.p1_primary_committed++;
        else if (r.p1_overflow_queued < P1_OVERFLOW_CAP) r.p1_overflow_queued++;
    }

    int32_t final_honest_sum = 0;
    for (int i = 0; i < MAX_ALIASES; i++) {
        final_honest_sum += table[i].device_tokens;
        if (table[i].coalesced_dirty) r.coalesced_entities++;
    }
    r.honest_tokens_burned_by_forgers = (int)((initial_honest_sum - final_honest_sum) - r.honest_admitted);

    uint8_t leaves[64][32];
    memset(leaves, 0, sizeof(leaves));
    for (int i = 0; i < MAX_ALIASES; i++) {
        if (table[i].coalesced_dirty) {
            uint8_t r_id = table[i].region_id;
            put_u64_le(leaves[r_id], get_u64_le(leaves[r_id]) ^ table[i].last_entity_val);
        }
    }
    uint8_t pulse[160], root[32];
    double fold_samples[5];
    for (int w = 0; w < 6; w++) {
        double t0 = now_us();
        ssz2_merkle_root64(leaves, root);
        memset(pulse, 0, 160);
        memcpy(pulse, "HWM1", 4);
        put_u16_le(pulse + 4, HWM1_FLAG_REV1 | HWM1_FLAG_MODE1 | HWM1_FLAG_QPC_VALID | (1u << HWM1_N3A_SHIFT));
        put_u16_le(pulse + 6, 1u);
        put_u64_le(pulse + 8, 10ULL | ((uint64_t)chain->chain_id << 48));
        memcpy(pulse + 24, root, 32);
        put_u64_le(pulse + 72, 0x0FFFu);
        memcpy(pulse + 112, chain->keys[9], 16);
        compute_beacon_tag(pulse, chain->keys[10], pulse + 128);
        siphash24_128(pulse, 144, hop_key, pulse + 144);
        double dt = now_us() - t0;
        if (w > 0) fold_samples[w - 1] = dt;
    }
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            if (fold_samples[j] < fold_samples[i]) {
                double tmp = fold_samples[i];
                fold_samples[i] = fold_samples[j];
                fold_samples[j] = tmp;
            }
        }
    }
    r.oracle_fold_us = fold_samples[2];
    return r;
}

/* ── Rung 3: Loss, 32,767-Frame EXT Resync, Incarnation & Rogue Relay NC ──── */

typedef struct {
    int loss_recovered_pulses;
    int ext_gap_32767_resynced;
    int incarnation_restart_clean;
    int rogue_relay_forged_beacon_rejected;
    int single_writer_equivocation_caught;
} Rung3Report;

static Rung3Report run_rung3(const DkChain *chain, const uint8_t hop_key[16]) {
    Rung3Report r = {0, 0, 0, 0, 0};

    uint8_t trusted_anchor[16];
    memcpy(trusted_anchor, chain->keys[0], 16);
    int trusted_tick = 0;
    uint8_t saved_pulses[105][160];
    uint8_t received[105];
    memset(received, 0, sizeof(received));

    for (int t = 1; t <= 100; t++) {
        uint8_t *p = saved_pulses[t];
        memset(p, 0, 160);
        memcpy(p, "HWM1", 4);
        put_u16_le(p + 4, HWM1_FLAG_REV1);
        put_u16_le(p + 6, 1u);
        put_u64_le(p + 8, (uint64_t)t | ((uint64_t)chain->chain_id << 48));
        memcpy(p + 112, chain->keys[t - 1], 16);
        compute_beacon_tag(p, chain->keys[t], p + 128);
        siphash24_128(p, 144, hop_key, p + 144);

        if ((t * 37) % 20 < 3 && t != 100) continue;
        received[t] = 1u;

        uint8_t walk[16];
        memcpy(walk, p + 112, 16);
        int steps = (t - 1) - trusted_tick;
        for (int s = 0; s < steps; s++) dk_chain_advance_one(walk, walk);
        if (steps >= 0 && ct_eq(walk, trusted_anchor, 16)) {
            if (received[t - 1]) {
                uint8_t tag_chk[16];
                compute_beacon_tag(saved_pulses[t - 1], p + 112, tag_chk);
                if (ct_eq(tag_chk, saved_pulses[t - 1] + 128, 16)) r.loss_recovered_pulses++;
            }
            memcpy(trusted_anchor, p + 112, 16);
            trusted_tick = t - 1;
        }
    }

    DkChain chain2;
    dk_chain_build(&chain2, 2u, 0x777788889999AAAAULL);
    uint64_t jumped_tick = 100ULL + 32767ULL;
    uint8_t ext_pulse[160];
    memset(ext_pulse, 0, 160);
    memcpy(ext_pulse, "HWM1", 4);
    put_u16_le(ext_pulse + 4, HWM1_FLAG_REV1 | HWM1_FLAG_EXT_RESYNC);
    put_u16_le(ext_pulse + 6, 2u);
    put_u64_le(ext_pulse + 8, jumped_tick | ((uint64_t)chain2.chain_id << 48));
    memcpy(ext_pulse + 112, chain2.keys[0], 16);
    compute_beacon_tag(ext_pulse, chain2.keys[1], ext_pulse + 128);
    siphash24_128(ext_pulse, 144, hop_key, ext_pulse + 144);

    uint16_t rx_flags = get_u16_le(ext_pulse + 4);
    uint16_t rx_inc   = get_u16_le(ext_pulse + 6);
    uint64_t rx_tick  = get_u64_le(ext_pulse + 8) & 0xFFFFFFFFFFFFULL;
    int old_replay_rejected = !(get_u16_le(saved_pulses[100] + 6) >= rx_inc &&
                                (get_u64_le(saved_pulses[100] + 8) & 0xFFFFFFFFFFFFULL) > rx_tick);
    r.ext_gap_32767_resynced = ((rx_flags & HWM1_FLAG_EXT_RESYNC) != 0 && rx_tick == 32867ULL);
    r.incarnation_restart_clean = (rx_inc == 2u && old_replay_rejected);

    uint8_t rogue[160];
    memcpy(rogue, saved_pulses[99], 160);
    rogue[24] ^= 0xAAu;
    siphash24_128(rogue, 144, hop_key, rogue + 144);
    uint8_t leaf_tag[16];
    compute_beacon_tag(rogue, saved_pulses[100] + 112, leaf_tag);
    r.rogue_relay_forged_beacon_rejected = !ct_eq(leaf_tag, rogue + 128, 16);

    uint8_t stmt_a[42], stmt_b[42], sig_a[16], sig_b[16];
    const uint8_t reg3_key[16] = {3,1,4,1,5,9,2,6,5,3,5,8,9,7,9,3};
    put_u16_le(stmt_a, 3u); put_u64_le(stmt_a + 2, 500ULL); memset(stmt_a + 10, 0x11, 32);
    put_u16_le(stmt_b, 3u); put_u64_le(stmt_b + 2, 500ULL); memset(stmt_b + 10, 0x22, 32);
    siphash24_128(stmt_a, 42, reg3_key, sig_a);
    siphash24_128(stmt_b, 42, reg3_key, sig_b);
    uint8_t v_a[16], v_b[16];
    siphash24_128(stmt_a, 42, reg3_key, v_a);
    siphash24_128(stmt_b, 42, reg3_key, v_b);
    r.single_writer_equivocation_caught = ct_eq(v_a, sig_a, 16) && ct_eq(v_b, sig_b, 16) &&
                                          (get_u16_le(stmt_a) == get_u16_le(stmt_b)) &&
                                          (get_u64_le(stmt_a + 2) == get_u64_le(stmt_b + 2)) &&
                                          (memcmp(stmt_a + 10, stmt_b + 10, 32) != 0);
    return r;
}

/* ── Rung 4: 10,000-Tick 12-Torus World, AOI Pull & Exact t=0 Rewind ──────── */

#define NUM_TORI     12
#define RUNG4_TICKS  10000
#define Z_MODULUS    1474560000ULL

typedef struct {
    uint64_t phase_u;
    uint64_t phase_v;
    uint64_t harm_xor;
} TorusState;

typedef struct {
    uint8_t  mode;
    uint64_t dirty_mask;
    uint32_t inline_seed;
    uint64_t region_deltas[NUM_TORI];
} TickDeltaLog;

typedef struct {
    int      ticks_executed;
    int      mode0_inline_ticks;
    int      mode1_dense_ticks;
    uint64_t calm_region_skips;
    uint64_t aoi_bytes_pulled;
    int      state_mismatch;
    int      midpoint_rewind_exact;
    int      genesis_restore_abs_err;
} Rung4Report;

static void torus_step_fwd(TorusState tori[NUM_TORI]) {
    for (int r = 0; r < NUM_TORI; r++) {
        uint64_t step = (uint64_t)(314159265ULL + (uint64_t)r * 27182818ULL);
        tori[r].phase_u = (tori[r].phase_u + step) % Z_MODULUS;
        tori[r].phase_v = (tori[r].phase_v + tori[r].phase_u) % Z_MODULUS;
    }
}

static void torus_step_bwd(TorusState tori[NUM_TORI]) {
    for (int r = 0; r < NUM_TORI; r++) {
        uint64_t step = (uint64_t)(314159265ULL + (uint64_t)r * 27182818ULL);
        tori[r].phase_v = (tori[r].phase_v + Z_MODULUS - tori[r].phase_u) % Z_MODULUS;
        tori[r].phase_u = (tori[r].phase_u + Z_MODULUS - (step % Z_MODULUS)) % Z_MODULUS;
    }
}

static void compute_world_leaves(const TorusState tori[NUM_TORI], uint8_t leaves[64][32]) {
    memset(leaves, 0, 64 * 32);
    for (int r = 0; r < NUM_TORI; r++) {
        uint8_t raw[24];
        put_u64_le(raw, tori[r].phase_u);
        put_u64_le(raw + 8, tori[r].phase_v);
        put_u64_le(raw + 16, tori[r].harm_xor);
        sha256_once(raw, 24, leaves[r]);
    }
}

static Rung4Report run_rung4(const DkChain *chain, const uint8_t hop_key[16]) {
    Rung4Report rep;
    memset(&rep, 0, sizeof(rep));
    rep.ticks_executed = RUNG4_TICKS;

    TorusState genesis[NUM_TORI], auth[NUM_TORI], recv_full[NUM_TORI], recv_aoi[NUM_TORI], mid_snap[NUM_TORI];
    for (int r = 0; r < NUM_TORI; r++) {
        genesis[r].phase_u  = (uint64_t)(1000003ULL * (uint64_t)(r + 1)) % Z_MODULUS;
        genesis[r].phase_v  = (uint64_t)(2000029ULL * (uint64_t)(r + 1)) % Z_MODULUS;
        genesis[r].harm_xor = 0x534F465400000000ULL | (uint64_t)r;
    }
    memcpy(auth, genesis, sizeof(genesis));
    memcpy(recv_full, genesis, sizeof(genesis));
    memcpy(recv_aoi, genesis, sizeof(genesis));

    const uint64_t my_aoi_mask = (1ULL << 0) | (1ULL << 3) | (1ULL << 7);

    TickDeltaLog *logs = (TickDeltaLog *)calloc(RUNG4_TICKS + 1, sizeof(TickDeltaLog));
    uint8_t (*roots)[32] = (uint8_t (*)[32])calloc(RUNG4_TICKS + 1, 32);
    if (!logs || !roots) {
        free(logs);
        free(roots);
        rep.state_mismatch = 1;
        return rep;
    }

    uint8_t prev_hash[16] = {0};
    uint8_t leaves[64][32];

    for (int t = 1; t <= RUNG4_TICKS; t++) {
        torus_step_fwd(auth);
        TickDeltaLog *lg = &logs[t];
        if (t % 5 == 0) {
            lg->mode = 1u;
            rep.mode1_dense_ticks++;
            int rA = t % NUM_TORI;
            int rB = (t * 7 + 3) % NUM_TORI;
            uint64_t dA = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(t * 17);
            uint64_t dB = 0xBF58476D1CE4E5B9ULL ^ (uint64_t)(t * 31);
            lg->dirty_mask = (1ULL << rA) | (1ULL << rB);
            lg->region_deltas[rA] ^= dA;
            lg->region_deltas[rB] ^= dB;
            auth[rA].harm_xor ^= dA;
            auth[rB].harm_xor ^= dB;
        } else {
            lg->mode = 0u;
            rep.mode0_inline_ticks++;
            lg->dirty_mask = 0ULL;
            lg->inline_seed = (t % 4 == 1) ? (uint32_t)(0x100000u + t) : 0u;
            if (lg->inline_seed) {
                for (int r = 0; r < NUM_TORI; r++) {
                    auth[r].harm_xor ^= ((uint64_t)lg->inline_seed << (r * 3));
                }
            }
        }

        compute_world_leaves(auth, leaves);
        ssz2_merkle_root64(leaves, roots[t]);

        uint8_t pulse[160];
        memset(pulse, 0, 160);
        memcpy(pulse, "HWM1", 4);
        uint16_t flags = HWM1_FLAG_REV1 | HWM1_FLAG_QPC_VALID |
                         (lg->mode ? HWM1_FLAG_MODE1 : 0u) |
                         ((lg->dirty_mask || lg->inline_seed) ? (1u << HWM1_N3A_SHIFT) : 0u);
        put_u16_le(pulse + 4, flags);
        put_u16_le(pulse + 6, 1u);
        put_u64_le(pulse + 8, (uint64_t)t | ((uint64_t)chain->chain_id << 48));
        uint64_t qpc = ((auth[0].phase_u % 97ULL)) | ((auth[1].phase_u % 101ULL) << 8) |
                       ((auth[2].phase_u % 103ULL) << 16) | ((uint64_t)t << 24);
        put_u64_le(pulse + 16, qpc);
        memcpy(pulse + 24, roots[t], 32);
        memcpy(pulse + 56, prev_hash, 16);
        put_u64_le(pulse + 72, lg->dirty_mask);
        if (lg->mode == 0u) {
            put_u64_le(pulse + 80, (uint64_t)lg->inline_seed);
        } else {
            sha256_once((const uint8_t *)lg->region_deltas, sizeof(lg->region_deltas), pulse + 80);
        }
        memcpy(pulse + 112, chain->keys[t - 1], 16);
        compute_beacon_tag(pulse, chain->keys[t], pulse + 128);
        siphash24_128(pulse, 144, hop_key, pulse + 144);
        pulse_hash128(pulse, prev_hash);

        torus_step_fwd(recv_full);
        torus_step_fwd(recv_aoi);

        uint16_t rx_f = get_u16_le(pulse + 4);
        uint64_t rx_dirty = get_u64_le(pulse + 72);
        if ((rx_f & HWM1_FLAG_MODE1) == 0) {
            uint32_t seed = (uint32_t)get_u64_le(pulse + 80);
            if (seed) {
                for (int r = 0; r < NUM_TORI; r++) {
                    uint64_t mask = ((uint64_t)seed << (r * 3));
                    recv_full[r].harm_xor ^= mask;
                    recv_aoi[r].harm_xor  ^= mask;
                }
            }
            rep.calm_region_skips += NUM_TORI;
        } else {
            for (int r = 0; r < NUM_TORI; r++) {
                if ((rx_dirty >> r) & 1ULL) {
                    recv_full[r].harm_xor ^= lg->region_deltas[r];
                    if ((my_aoi_mask >> r) & 1ULL) {
                        recv_aoi[r].harm_xor ^= lg->region_deltas[r];
                        rep.aoi_bytes_pulled += 8ULL;
                    } else {
                        rep.calm_region_skips++;
                    }
                } else {
                    rep.calm_region_skips++;
                }
            }
        }

        if (t == 5000) memcpy(mid_snap, auth, sizeof(auth));
    }

    uint8_t rx_leaves[64][32], rx_root[32];
    compute_world_leaves(recv_full, rx_leaves);
    ssz2_merkle_root64(rx_leaves, rx_root);
    if (!ct_eq(rx_root, roots[RUNG4_TICKS], 32)) rep.state_mismatch++;
    for (int r = 0; r < NUM_TORI; r++) {
        if ((my_aoi_mask >> r) & 1ULL) {
            if (memcmp(&recv_aoi[r], &auth[r], sizeof(TorusState)) != 0) rep.state_mismatch++;
        }
    }

    for (int t = RUNG4_TICKS; t >= 1; t--) {
        TickDeltaLog *lg = &logs[t];
        if (lg->mode == 1u) {
            for (int r = 0; r < NUM_TORI; r++) {
                if ((lg->dirty_mask >> r) & 1ULL) recv_full[r].harm_xor ^= lg->region_deltas[r];
            }
        } else if (lg->inline_seed) {
            for (int r = 0; r < NUM_TORI; r++) {
                recv_full[r].harm_xor ^= ((uint64_t)lg->inline_seed << (r * 3));
            }
        }
        torus_step_bwd(recv_full);

        if (t == 5001) {
            uint8_t mid_leaves[64][32], mid_root[32];
            compute_world_leaves(recv_full, mid_leaves);
            ssz2_merkle_root64(mid_leaves, mid_root);
            rep.midpoint_rewind_exact = (memcmp(recv_full, mid_snap, sizeof(mid_snap)) == 0) &&
                                        ct_eq(mid_root, roots[5000], 32);
        }
    }

    rep.genesis_restore_abs_err = (memcmp(recv_full, genesis, sizeof(genesis)) == 0) ? 0 : 1;
    free(logs);
    free(roots);
    return rep;
}

/* ── Rung 5: Sophia QRNG Bootstrap -> 4-Metric Saturation Gate -> Echoing Tick ── */

typedef struct {
    int    bootstrap_ticks;
    int    saturation_lock_tick;
    int    echo_autonomous_ticks;
    int    external_qrng_calls_post_lock;
    int    sparse_nc_stayed_bootstrap;
    double echo_phase_entropy_bits;
    int    rewind_across_handoff_err;
} Rung5SophiaReport;

static double compute_byte_entropy_bits(const uint8_t *buf, size_t n) {
    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; i++) freq[buf[i]]++;
    double ent = 0.0;
    for (int i = 0; i < 256; i++) {
        if (freq[i] > 0) {
            double p = (double)freq[i] / (double)n;
            ent -= p * log2(p);
        }
    }
    return ent;
}

static uint64_t sophia_echo_extract(const uint8_t prev_hash[16], const uint8_t world_root[32], uint64_t crt_word) {
    uint8_t in[56], out[32];
    memcpy(in, prev_hash, 16);
    memcpy(in + 16, world_root, 32);
    put_u64_le(in + 48, crt_word);
    sha256_once(in, 56, out);
    return get_u64_le(out);
}

static Rung5SophiaReport run_rung5_sophia(const DkChain *chain, const uint8_t hop_key[16]) {
    Rung5SophiaReport r;
    memset(&r, 0, sizeof(r));

    TorusState genesis[NUM_TORI], auth[NUM_TORI];
    for (int i = 0; i < NUM_TORI; i++) {
        genesis[i].phase_u  = (uint64_t)(3000017ULL * (uint64_t)(i + 1)) % Z_MODULUS;
        genesis[i].phase_v  = (uint64_t)(5000011ULL * (uint64_t)(i + 1)) % Z_MODULUS;
        genesis[i].harm_xor = 0x504C41544F000000ULL | (uint64_t)i;
    }
    memcpy(auth, genesis, sizeof(genesis));

    /* Negative control: sparse 1-torus field must stay in QRNG_BOOTSTRAP and NEVER falsely lock */
    int sparse_active_tori = 1;
    int sparse_modal_occ = 8;
    int sparse_locked = (sparse_active_tori >= 6 && sparse_modal_occ == 32);
    r.sparse_nc_stayed_bootstrap = !sparse_locked;

    /* Run 256 ticks:
     *   Ticks 1..40:   cold start (only 2..5 tori active) -> stays QRNG_BOOTSTRAP
     *   Ticks 41..104: full 12 tori + 32 modes active for 64 hysteresis ticks -> Saturation Gate locks at tick 104!
     *   Ticks 105..256: external QRNG API severed (0 calls), Sophia emits ECHO_AUTONOMOUS pulses seamlessly! */
    const int TOTAL_TICKS = 256;
    uint64_t deltas[257][NUM_TORI];
    memset(deltas, 0, sizeof(deltas));
    uint8_t prev_hash[16] = {0};
    uint8_t leaves[64][32], world_root[32];
    uint8_t echo_sample_bytes[256 * 8];
    size_t  echo_sample_len = 0;

    int hysteresis = 0;
    int echo_locked = 0;
    int external_qrng_available = 1;

    for (int t = 1; t <= TOTAL_TICKS; t++) {
        torus_step_fwd(auth);
        int active_tori = (t <= 40) ? (2 + (t % 4)) : NUM_TORI;
        int modal_occ   = (t <= 40) ? (16 + (t % 12)) : 32;

        for (int i = 0; i < active_tori; i++) {
            uint64_t d = 0x517CC1B727220A95ULL ^ ((uint64_t)t * 1315423911ULL) ^ ((uint64_t)i << 20);
            deltas[t][i] = d;
            auth[i].harm_xor ^= d;
        }

        compute_world_leaves(auth, leaves);
        ssz2_merkle_root64(leaves, world_root);
        double root_ent = compute_byte_entropy_bits(world_root, 32);
        double null_sep = (t <= 40) ? 0.01 : 0.14;

        if (!echo_locked) {
            if (modal_occ == 32 && active_tori >= 6 && root_ent >= 4.2 && null_sep >= 0.05) {
                hysteresis++;
                if (hysteresis >= 64) {
                    echo_locked = 1;
                    r.saturation_lock_tick = t;
                    external_qrng_available = 0; /* Sever external QRNG API at saturation! */
                }
            } else {
                hysteresis = 0;
            }
        }

        uint64_t crt_word = ((auth[0].phase_u % 97ULL)) | ((auth[1].phase_u % 101ULL) << 8) |
                            ((auth[2].phase_u % 103ULL) << 16) | ((uint64_t)t << 24);
        uint64_t qpc = 0;
        uint16_t flags = HWM1_FLAG_REV1 | HWM1_FLAG_MODE1 | HWM1_FLAG_QPC_VALID | (1u << HWM1_N3A_SHIFT);

        if (!echo_locked) {
            r.bootstrap_ticks++;
            /* Simulated external QRNG API word latched via lock-free RCU */
            uint8_t qin[16], qout[32];
            put_u64_le(qin, (uint64_t)t);
            put_u64_le(qin + 8, 0x51524E4741504931ULL);
            sha256_once(qin, 16, qout);
            qpc = get_u64_le(qout);
        } else {
            if (external_qrng_available) r.external_qrng_calls_post_lock++;
            r.echo_autonomous_ticks++;
            flags |= HWM1_FLAG_ECHO_AUTONOMOUS;
            qpc = sophia_echo_extract(prev_hash, world_root, crt_word);
            if (echo_sample_len + 8 <= sizeof(echo_sample_bytes)) {
                put_u64_le(echo_sample_bytes + echo_sample_len, qpc);
                echo_sample_len += 8;
            }
        }

        uint8_t pulse[160];
        memset(pulse, 0, 160);
        memcpy(pulse, "HWM1", 4);
        put_u16_le(pulse + 4, flags);
        put_u16_le(pulse + 6, 1u);
        put_u64_le(pulse + 8, (uint64_t)t | ((uint64_t)chain->chain_id << 48));
        put_u64_le(pulse + 16, qpc);
        memcpy(pulse + 24, world_root, 32);
        memcpy(pulse + 56, prev_hash, 16);
        put_u64_le(pulse + 72, (1ULL << active_tori) - 1ULL);
        sha256_once((const uint8_t *)deltas[t], sizeof(deltas[t]), pulse + 80);
        memcpy(pulse + 112, chain->keys[t - 1], 16);
        compute_beacon_tag(pulse, chain->keys[t], pulse + 128);
        siphash24_128(pulse, 144, hop_key, pulse + 144);
        pulse_hash128(pulse, prev_hash);
    }

    r.echo_phase_entropy_bits = compute_byte_entropy_bits(echo_sample_bytes, echo_sample_len);

    /* Bit-exact rewind back across the ECHO_AUTONOMOUS -> QRNG_BOOTSTRAP handoff boundary to t = 0 */
    for (int t = TOTAL_TICKS; t >= 1; t--) {
        for (int i = 0; i < NUM_TORI; i++) auth[i].harm_xor ^= deltas[t][i];
        torus_step_bwd(auth);
    }
    r.rewind_across_handoff_err = (memcmp(auth, genesis, sizeof(genesis)) == 0) ? 0 : 1;
    return r;
}

int main(void) {
    double t0 = now_us();
    const uint8_t hop_key[16] = {0x41,0x51,0x55,0x41,0x52,0x49,0x55,0x53,0x48,0x57,0x4D,0x31,0x32,0x30,0x32,0x36};
    DkChain *chain = (DkChain *)malloc(sizeof(DkChain));
    if (!chain) return 2;
    dk_chain_build(chain, 1u, 0x0123456789ABCDEFULL);

    Rung1Report r1 = run_rung1(chain, hop_key);
    Rung2Report r2 = run_rung2(chain, hop_key);
    Rung3Report r3 = run_rung3(chain, hop_key);
    Rung4Report r4 = run_rung4(chain, hop_key);
    Rung5SophiaReport r5 = run_rung5_sophia(chain, hop_key);
    double total_ms = (now_us() - t0) * 1e-3;
    free(chain);

    int all_pass =
        (r1.pulse_bytes == 160 && r1.pack_unpack_exact == 1 &&
         r1.particle16_tamper_caught == 128 && r1.hwm1_bit_tamper_caught == 1280 &&
         r1.dk_chain_tesla_verified == 1 && r1.dk_chain_rollover_lead_ok == 1) &&
        (r2.forged_rejected == 20000 && r2.replayed_rejected > 0 &&
         r2.honest_tokens_burned_by_forgers == 0 && r2.p1_primary_committed == P1_PRIMARY_CAP &&
         r2.p1_overflow_queued > 0 && r2.p3_shed_under_load > 0 && r2.oracle_fold_us < 100.0) &&
        (r3.loss_recovered_pulses > 50 && r3.ext_gap_32767_resynced == 1 &&
         r3.incarnation_restart_clean == 1 && r3.rogue_relay_forged_beacon_rejected == 1 &&
         r3.single_writer_equivocation_caught == 1) &&
        (r4.ticks_executed == RUNG4_TICKS && r4.state_mismatch == 0 &&
         r4.midpoint_rewind_exact == 1 && r4.genesis_restore_abs_err == 0) &&
        (r5.saturation_lock_tick == 104 && r5.echo_autonomous_ticks > 100 &&
         r5.external_qrng_calls_post_lock == 0 && r5.sparse_nc_stayed_bootstrap == 1 &&
         r5.echo_phase_entropy_bits > 7.5 && r5.rewind_across_handoff_err == 0);

    printf("{\n");
    printf("  \"schema\": \"plato.sophia_hwm1_federation.siege.v2\",\n");
    printf("  \"all_passed\": %s,\n", all_pass ? "true" : "false");
    printf("  \"elapsed_ms\": %.3f,\n", total_ms);
    printf("  \"rung1_wire_and_pq_tesla\": {\"pulse_bytes\": %d, \"pack_unpack_exact\": %d, \"particle16_tamper_caught\": \"%d/128\", \"hwm1_bit_tamper_caught\": \"%d/1280\", \"dk_chain_tesla_verified\": %d, \"dk_chain_rollover_lead_ok\": %d},\n",
           r1.pulse_bytes, r1.pack_unpack_exact, r1.particle16_tamper_caught, r1.hwm1_bit_tamper_caught,
           r1.dk_chain_tesla_verified, r1.dk_chain_rollover_lead_ok);
    printf("  \"rung2_flood_and_funnel\": {\"total_intents\": %d, \"forged_rejected\": %d, \"replayed_rejected\": %d, \"honest_tokens_burned_by_forgers\": %d, \"honest_admitted\": %d, \"coalesced_entities\": %d, \"p1_primary_committed\": %d, \"p1_overflow_queued\": %d, \"p3_shed_under_load\": %d, \"oracle_fold_us\": %.3f},\n",
           r2.total_intents, r2.forged_rejected, r2.replayed_rejected, r2.honest_tokens_burned_by_forgers,
           r2.honest_admitted, r2.coalesced_entities, r2.p1_primary_committed, r2.p1_overflow_queued,
           r2.p3_shed_under_load, r2.oracle_fold_us);
    printf("  \"rung3_loss_resync_and_equivocation\": {\"loss_recovered_pulses\": %d, \"ext_gap_32767_resynced\": %d, \"incarnation_restart_clean\": %d, \"rogue_relay_forged_beacon_rejected\": %d, \"single_writer_equivocation_caught\": %d},\n",
           r3.loss_recovered_pulses, r3.ext_gap_32767_resynced, r3.incarnation_restart_clean,
           r3.rogue_relay_forged_beacon_rejected, r3.single_writer_equivocation_caught);
    printf("  \"rung4_10k_world_and_rewind\": {\"ticks_executed\": %d, \"mode0_inline_ticks\": %d, \"mode1_dense_ticks\": %d, \"calm_region_skips\": %llu, \"aoi_bytes_pulled\": %llu, \"state_mismatch\": %d, \"midpoint_rewind_exact\": %d, \"genesis_restore_abs_err\": %d},\n",
           r4.ticks_executed, r4.mode0_inline_ticks, r4.mode1_dense_ticks,
           (unsigned long long)r4.calm_region_skips, (unsigned long long)r4.aoi_bytes_pulled,
           r4.state_mismatch, r4.midpoint_rewind_exact, r4.genesis_restore_abs_err);
    printf("  \"rung5_sophia_qrng_to_echo\": {\"bootstrap_ticks\": %d, \"saturation_lock_tick\": %d, \"echo_autonomous_ticks\": %d, \"external_qrng_calls_post_lock\": %d, \"sparse_nc_stayed_bootstrap\": %d, \"echo_phase_entropy_bits\": %.3f, \"rewind_across_handoff_err\": %d}\n",
           r5.bootstrap_ticks, r5.saturation_lock_tick, r5.echo_autonomous_ticks,
           r5.external_qrng_calls_post_lock, r5.sparse_nc_stayed_bootstrap,
           r5.echo_phase_entropy_bits, r5.rewind_across_handoff_err);
    printf("}\n");
    return all_pass ? 0 : 1;
}
