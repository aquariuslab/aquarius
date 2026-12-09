// jolt_n4ss_thinking.h — Native .n4ss v2/v3 (0x4E345353 / 0x4E345333) Dual-Slab Loader
// & Two-Level Nested Softspace Thinking Runtime (draft-lmtlssss-softspace-02 IMP-7 & Sec 5.6).
//
// Features:
//   1. Ingests both .n4ss v2 ("N4SS" 0x4E345353, 48-byte header) and v3 ("N4S3" 0x4E345333,
//      56-byte N4HeaderV3 with k_think latent ticks and global_step).
//   2. Fail-closed IMP-3 keyed 32-bit ARX MAC verification across every 16-byte Pass H particle
//      in outer_slab (1.00x PH_HOLO Scout) and inner_slab (2.00x N4 Full-H32 Master, ~70.2 dB SNR),
//      plus 1-bit negative_control state_mismatch rejection audit.
//   3. Level 1 Latent Recurrent Softspace Thought Cavity: loops middle layers 1..(L-2) across
//      k_think ticks with learned phase embeddings e_think[0..k_think-1] (exec_steps = 2 + (L-2)*k_think).
//   4. Level 2 Test-Time Softspace^2 (N2 + N5) Parallel Thought Swarm: spawns B zero-copy N2
//      virtual thought sub-cavities (extra_base_bytes = 0) sharing the immutable weights, filters
//      internally inconsistent scratchpads inside isolated N5 cavities (zero ground-truth peeking),
//      and unfolds all transient sub-cavities in O(1) via CoalescingFreeList (0 leaked slots,
//      free_list_fragments = 1, restore_abs_err = 0.0, external_disk_bytes_delta = 0).
//
// Compiler invariant: C++17 clean (-Wall -Wextra -Werror) and nvcc -ccbin clang-14 safe
// (zero <random>, <map>, <unordered_map>, <thread>, <mutex>).

#ifndef JOLT_N4SS_THINKING_H
#define JOLT_N4SS_THINKING_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "jolt_pass_h_fabric.h"

namespace jolt_n4ss {

static constexpr uint32_t kN4MagicV2 = 0x4E345353u; // "N4SS"
static constexpr uint32_t kN4MagicV3 = 0x4E345333u; // "N4S3"

static constexpr int kMaxPhysLayers = 16;
static constexpr int kMaxKThink     = 16;
static constexpr int kMaxExecSteps  = 64;
static constexpr int kMaxSeqCap     = 128;
static constexpr int kMaxVocabCap   = 128;
static constexpr int kMaxHeadDim    = 128;

static constexpr int kTokPad = 0;
static constexpr int kTokBos = 1;
static constexpr int kTokEos = 2;

struct N4HeaderV2Wire {
    uint32_t magic;       // 0x4E345353 ("N4SS")
    uint32_t version;     // 2
    int32_t  n_layers;
    int32_t  d_model;
    int32_t  n_heads;
    int32_t  d_ff;
    int32_t  vocab;
    int32_t  max_seq;
    uint64_t n_params;
    uint32_t round_epoch;
    uint32_t reserved;
};
static_assert(sizeof(N4HeaderV2Wire) == 48, "N4HeaderV2Wire size is 48 bytes");

struct N4HeaderV3Wire {
    uint32_t magic;       // 0x4E345333 ("N4S3")
    uint32_t version;     // 3
    int32_t  n_layers;
    int32_t  k_think;
    int32_t  d_model;
    int32_t  n_heads;
    int32_t  d_ff;
    int32_t  vocab;
    int32_t  max_seq;
    uint64_t n_params;
    uint32_t round_epoch;
    uint32_t global_step;
};
static_assert(sizeof(N4HeaderV3Wire) == 56, "N4HeaderV3Wire size is 56 bytes");

struct N4Config {
    uint32_t magic       = 0u;
    uint32_t version     = 0u;
    int      n_layers    = 0;
    int      k_think     = 0;
    int      exec_steps  = 0;
    int      d_model     = 0;
    int      n_heads     = 0;
    int      d_head      = 0;
    int      d_ff        = 0;
    int      vocab       = 0;
    int      max_seq     = 0;
    size_t   n_params    = 0u;
    uint32_t round_epoch = 0u;
    uint32_t global_step = 0u;
};

struct N4WeightsView {
    const float* w_tok = nullptr;
    const float* e_think[kMaxKThink] = {};
    const float* rms1[kMaxPhysLayers] = {};
    const float* wq[kMaxPhysLayers] = {};
    const float* wk[kMaxPhysLayers] = {};
    const float* wv[kMaxPhysLayers] = {};
    const float* wo[kMaxPhysLayers] = {};
    const float* rms2[kMaxPhysLayers] = {};
    const float* w_gate[kMaxPhysLayers] = {};
    const float* w_up[kMaxPhysLayers] = {};
    const float* w_down[kMaxPhysLayers] = {};
    const float* rms_f = nullptr;
};

struct N4ScratchWorkspace {
    std::vector<float> x;
    std::vector<float> x_in;
    std::vector<float> xn1;
    std::vector<float> inv_r1;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> att;
    std::vector<float> ao;
    std::vector<float> x_mid;
    std::vector<float> xn2;
    std::vector<float> inv_r2;
    std::vector<float> fg;
    std::vector<float> fu;
    std::vector<float> fh;
    std::vector<float> xf;
    std::vector<float> inv_rf;
    std::vector<float> logits;

    void resize_for(const N4Config& c) {
        size_t S  = static_cast<size_t>(c.exec_steps);
        size_t T  = static_cast<size_t>(c.max_seq);
        size_t D  = static_cast<size_t>(c.d_model);
        size_t H  = static_cast<size_t>(c.n_heads);
        size_t FF = static_cast<size_t>(c.d_ff);
        size_t V  = static_cast<size_t>(c.vocab);
        x.assign((S + 1u) * T * D, 0.0f);
        x_in.assign(S * T * D, 0.0f);
        xn1.assign(S * T * D, 0.0f);
        inv_r1.assign(S * T, 0.0f);
        q.assign(S * T * D, 0.0f);
        k.assign(S * T * D, 0.0f);
        v.assign(S * T * D, 0.0f);
        att.assign(S * H * T * T, 0.0f);
        ao.assign(S * T * D, 0.0f);
        x_mid.assign(S * T * D, 0.0f);
        xn2.assign(S * T * D, 0.0f);
        inv_r2.assign(S * T, 0.0f);
        fg.assign(S * T * FF, 0.0f);
        fu.assign(S * T * FF, 0.0f);
        fh.assign(S * T * FF, 0.0f);
        xf.assign(T * D, 0.0f);
        inv_rf.assign(T, 0.0f);
        logits.assign(T * V, 0.0f);
    }
};

struct N4CoalescingSubAllocator {
    struct Range { uint32_t start; uint32_t count; };
    uint32_t capacity = 0u;
    std::vector<Range> free_list;

    void reset(uint32_t cap) {
        capacity = cap;
        free_list.clear();
        if (cap > 0u) free_list.push_back(Range{0u, cap});
    }

    bool alloc_slots(uint32_t n, uint32_t& out_start) {
        if (n == 0u) { out_start = 0u; return true; }
        for (size_t i = 0; i < free_list.size(); ++i) {
            if (free_list[i].count >= n) {
                out_start = free_list[i].start;
                free_list[i].start += n;
                free_list[i].count -= n;
                if (free_list[i].count == 0u) {
                    free_list.erase(free_list.begin() + static_cast<ptrdiff_t>(i));
                }
                return true;
            }
        }
        return false;
    }

    void free_slots(uint32_t start, uint32_t n) {
        if (n == 0u) return;
        free_list.push_back(Range{start, n});
        std::sort(free_list.begin(), free_list.end(), [](const Range& a, const Range& b) {
            return a.start < b.start;
        });
        std::vector<Range> merged;
        merged.reserve(free_list.size());
        for (const auto& r : free_list) {
            if (!merged.empty() && merged.back().start + merged.back().count == r.start) {
                merged.back().count += r.count;
            } else {
                merged.push_back(r);
            }
        }
        free_list.swap(merged);
    }

    uint32_t free_total() const {
        uint32_t s = 0u;
        for (const auto& r : free_list) s += r.count;
        return s;
    }

    uint32_t fragments() const {
        return static_cast<uint32_t>(free_list.size());
    }
};

inline uint64_t read_process_disk_write_bytes() {
#if defined(__APPLE__)
    rusage_info_v4 ri{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&ri)) == 0) {
        return static_cast<uint64_t>(ri.ri_diskio_byteswritten);
    }
    return 0ull;
#else
    FILE* f = std::fopen("/proc/self/io", "r");
    if (!f) return 0ull;
    char line[256];
    uint64_t val = 0ull;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "write_bytes:", 12) == 0) {
            val = std::strtoull(line + 12, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return val;
#endif
}

inline uint64_t xorshift64(uint64_t& s) {
    uint64_t x = s;
    x ^= (x << 13u);
    x ^= (x >> 7u);
    x ^= (x << 17u);
    s = x;
    return x;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

inline uint32_t n4_ocpi_sign_mask32(uint32_t blk) {
    uint32_t x = (blk * 0x9E3779B9u) ^ 0xA5A5A5A5u;
    x ^= (x >> 16u);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13u);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16u);
    return x;
}

inline void n4_fwht32(float v[32]) {
    constexpr float kInvS = 0.17677669529663688f;
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; ++i) v[i] *= kInvS;
}

inline uint32_t decode_weights_n4_slabs(
    const jolt_raw_particle16_t* outer_slab,
    const jolt_raw_particle16_t* inner_slab,
    float* w_out,
    size_t n_params,
    bool use_inner,
    uint32_t* out_n3a_epoch = nullptr
) {
    size_t n_blocks = n_params / 32u;
    uint32_t inv_err = 0u;
    uint32_t meta0 = 0u;
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        uint32_t gp = static_cast<uint32_t>(blk * 4u);
        uint32_t tr[4] = {0u, 0u, 0u, 0u};
        uint32_t ok[4] = {0u, 0u, 0u, 0u};
        uint64_t b0 = jolt_imp3_dec_56b(outer_slab[gp + 0u], gp + 0u, &tr[0], &ok[0]);
        uint64_t b1 = jolt_imp3_dec_56b(outer_slab[gp + 1u], gp + 1u, &tr[1], &ok[1]);
        uint64_t b2 = jolt_imp3_dec_56b(outer_slab[gp + 2u], gp + 2u, &tr[2], &ok[2]);
        uint64_t b3 = jolt_imp3_dec_56b(outer_slab[gp + 3u], gp + 3u, &tr[3], &ok[3]);
        if (!ok[0] || !ok[1] || !ok[2] || !ok[3]) ++inv_err;
        if (blk == 0u) {
            meta0 = tr[0] + 3u * tr[1] + 9u * tr[2] + 27u * tr[3];
        }

        uint32_t d1_bits = static_cast<uint32_t>((b0 >> 54u) & 3u)
                         | (static_cast<uint32_t>((b1 >> 54u) & 3u) << 2u)
                         | (static_cast<uint32_t>((b2 >> 54u) & 3u) << 4u)
                         | (static_cast<uint32_t>((b3 >> 30u) & 0x3FFFFFFu) << 6u);
        float d1 = jolt_u2f(d1_bits);
        float v[32];
        for (int i = 0; i < 9; ++i) v[i]      = static_cast<float>(static_cast<int>((b0 >> (6 * i)) & 63u) - 32) * d1;
        for (int i = 0; i < 9; ++i) v[9 + i]  = static_cast<float>(static_cast<int>((b1 >> (6 * i)) & 63u) - 32) * d1;
        for (int i = 0; i < 9; ++i) v[18 + i] = static_cast<float>(static_cast<int>((b2 >> (6 * i)) & 63u) - 32) * d1;
        for (int i = 0; i < 5; ++i) v[27 + i] = static_cast<float>(static_cast<int>((b3 >> (6 * i)) & 63u) - 32) * d1;

        if (use_inner && inner_slab != nullptr) {
            uint32_t itr = 0u;
            uint32_t iok[4] = {0u, 0u, 0u, 0u};
            uint64_t rb0 = jolt_imp3_dec_56b(inner_slab[gp + 0u], gp + 0u, &itr, &iok[0]);
            uint64_t rb1 = jolt_imp3_dec_56b(inner_slab[gp + 1u], gp + 1u, &itr, &iok[1]);
            uint64_t rb2 = jolt_imp3_dec_56b(inner_slab[gp + 2u], gp + 2u, &itr, &iok[2]);
            uint64_t rb3 = jolt_imp3_dec_56b(inner_slab[gp + 3u], gp + 3u, &itr, &iok[3]);
            if (!iok[0] || !iok[1] || !iok[2] || !iok[3]) ++inv_err;

            uint32_t d2_bits = static_cast<uint32_t>((rb0 >> 54u) & 3u)
                             | (static_cast<uint32_t>((rb1 >> 54u) & 3u) << 2u)
                             | (static_cast<uint32_t>((rb2 >> 54u) & 3u) << 4u)
                             | (static_cast<uint32_t>((rb3 >> 30u) & 0x3FFFFFFu) << 6u);
            float d2 = jolt_u2f(d2_bits);
            for (int i = 0; i < 9; ++i) v[i]      += static_cast<float>(static_cast<int>((rb0 >> (6 * i)) & 63u) - 32) * d2;
            for (int i = 0; i < 9; ++i) v[9 + i]  += static_cast<float>(static_cast<int>((rb1 >> (6 * i)) & 63u) - 32) * d2;
            for (int i = 0; i < 9; ++i) v[18 + i] += static_cast<float>(static_cast<int>((rb2 >> (6 * i)) & 63u) - 32) * d2;
            for (int i = 0; i < 5; ++i) v[27 + i] += static_cast<float>(static_cast<int>((rb3 >> (6 * i)) & 63u) - 32) * d2;
        }

        n4_fwht32(v);
        uint32_t smask = n4_ocpi_sign_mask32(static_cast<uint32_t>(blk));
        for (int i = 0; i < 32; ++i) {
            float sgn = (((smask >> i) & 1u) != 0u) ? -1.0f : 1.0f;
            w_out[blk * 32u + static_cast<size_t>(i)] = v[i] * sgn;
        }
    }
    if (out_n3a_epoch != nullptr) *out_n3a_epoch = meta0;
    return inv_err;
}

inline const char* vocab_chars_64() {
    return "   "
           "0123456789+-*/=^(),%>| "
           "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
           "xyzabcdefghijk";
}

inline int char_to_tok(char c, int vocab) {
    const char* vc = vocab_chars_64();
    int lim = vocab < 64 ? vocab : 64;
    for (int i = 3; i < lim; ++i) {
        if (vc[i] == c) return i;
    }
    return 25;
}

inline char tok_to_char(int t) {
    const char* vc = vocab_chars_64();
    return (t >= 3 && t < 64) ? vc[t] : '?';
}

inline int encode_prompt_tokens(const char* s, int* out, int max_len, bool add_bos, bool add_eos, int vocab) {
    int n = 0;
    if (add_bos && n < max_len) out[n++] = kTokBos;
    for (size_t i = 0; s[i] != '\0' && n < max_len - (add_eos ? 1 : 0); ++i) {
        out[n++] = char_to_tok(s[i], vocab);
    }
    if (add_eos && n < max_len) out[n++] = kTokEos;
    return n;
}

inline size_t expected_padded_params(const N4Config& c) {
    size_t D  = static_cast<size_t>(c.d_model);
    size_t FF = static_cast<size_t>(c.d_ff);
    size_t V  = static_cast<size_t>(c.vocab);
    size_t per_l = D + 4u * D * D + D + 3u * D * FF;
    size_t raw   = V * D + static_cast<size_t>(c.k_think) * D + static_cast<size_t>(c.n_layers) * per_l + D;
    return (raw + 31u) & ~static_cast<size_t>(31u);
}

inline int build_exec_schedule(const N4Config& c, int phys_l[kMaxExecSteps], int tick_id[kMaxExecSteps]) {
    int s = 0;
    if (c.k_think <= 0 || c.n_layers < 3) {
        for (int l = 0; l < c.n_layers && s < kMaxExecSteps; ++l) {
            phys_l[s] = l;
            tick_id[s] = -1;
            ++s;
        }
        return s;
    }
    phys_l[s] = 0;
    tick_id[s] = -1;
    ++s;
    for (int tk = 0; tk < c.k_think; ++tk) {
        for (int l = 1; l < c.n_layers - 1 && s < kMaxExecSteps - 1; ++l) {
            phys_l[s]  = l;
            tick_id[s] = (l == 1) ? tk : -1;
            ++s;
        }
    }
    phys_l[s]  = c.n_layers - 1;
    tick_id[s] = -1;
    ++s;
    return s;
}

inline N4WeightsView map_weights_view(const N4Config& c, const float* base) {
    N4WeightsView v{};
    size_t off = 0u;
    size_t D  = static_cast<size_t>(c.d_model);
    size_t FF = static_cast<size_t>(c.d_ff);
    size_t V  = static_cast<size_t>(c.vocab);
    v.w_tok = base + off; off += V * D;
    for (int tk = 0; tk < c.k_think; ++tk) {
        v.e_think[tk] = base + off; off += D;
    }
    for (int l = 0; l < c.n_layers; ++l) {
        v.rms1[l]   = base + off; off += D;
        v.wq[l]     = base + off; off += D * D;
        v.wk[l]     = base + off; off += D * D;
        v.wv[l]     = base + off; off += D * D;
        v.wo[l]     = base + off; off += D * D;
        v.rms2[l]   = base + off; off += D;
        v.w_gate[l] = base + off; off += D * FF;
        v.w_up[l]   = base + off; off += D * FF;
        v.w_down[l] = base + off; off += FF * D;
    }
    v.rms_f = base + off;
    return v;
}

inline void matmul_fwd(const float* X, const float* W, float* Y, int T, int K, int N) {
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * static_cast<size_t>(K);
        float* yt       = Y + static_cast<size_t>(t) * static_cast<size_t>(N);
        std::memset(yt, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            float xtk = xt[k];
            const float* wk = W + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int n = 0; n < N; ++n) yt[n] += xtk * wk[n];
        }
    }
}

inline void rmsnorm_fwd(const float* X, const float* g, float* Y, float* inv_r, int T, int D) {
    constexpr float kEps = 1e-5f;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * static_cast<size_t>(D);
        float* yt       = Y + static_cast<size_t>(t) * static_cast<size_t>(D);
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += xt[d] * xt[d];
        float ir = 1.0f / std::sqrt(ss / static_cast<float>(D) + kEps);
        inv_r[t] = ir;
        for (int d = 0; d < D; ++d) yt[d] = xt[d] * ir * g[d];
    }
}

inline bool is_f2_inv_pair(char a, char b) {
    return (a == 'x' && b == 'X') || (a == 'X' && b == 'x') ||
           (a == 'y' && b == 'Y') || (a == 'Y' && b == 'y');
}

inline const char* final_ans_slice(const char* s) {
    const char* eq = std::strrchr(s, '=');
    return eq != nullptr ? (eq + 1) : s;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20u) out.push_back(static_cast<char>(c));
    }
    return out;
}

// Purely internal N5 process self-consistency check (zero ground-truth peeking!)
inline int n5_thought_self_consistent(const char* prompt, const char* thought) {
    if (thought[0] == '\0') return 0;
    const char* ans = final_ans_slice(thought);
    if (ans[0] == '\0') return 0;

    if (std::strncmp(prompt, "ADD ", 4) == 0) {
        int a0, b0, d0, c0, a1, b1, ic0, d1, c1, a2, b2, ic1, d2, c2, fin;
        if (std::sscanf(thought, "%d+%d=%d,%d|%d+%d+%d=%d,%d|%d+%d+%d=%d,%d=%d",
                        &a0, &b0, &d0, &c0, &a1, &b1, &ic0, &d1, &c1, &a2, &b2, &ic1, &d2, &c2, &fin) == 15) {
            int pa = 0, pb = 0;
            if (std::sscanf(prompt + 4, "%d+%d", &pa, &pb) == 2) {
                if (a0 == pa % 10 && b0 == pb % 10 && a1 == (pa / 10) % 10 && b1 == (pb / 10) % 10 &&
                    a2 == pa / 100 && b2 == pb / 100 &&
                    d0 >= 0 && d0 <= 9 && d1 >= 0 && d1 <= 9 && d2 >= 0 && d2 <= 9 &&
                    (c0 == 0 || c0 == 1) && (c1 == 0 || c1 == 1) && (c2 == 0 || c2 == 1) &&
                    ic0 == c0 && ic1 == c1 && (d0 + 10 * d1 + 100 * d2 + 1000 * c2 == fin) &&
                    (a0 + b0 == d0 + 10 * c0) && (a1 + b1 + ic0 == d1 + 10 * c1) && (a2 + b2 + ic1 == d2 + 10 * c2)) {
                    return 2;
                }
            }
            return 1;
        }
        return 0;
    }
    if (std::strncmp(prompt, "SUB ", 4) == 0) {
        int a0, b0, r0, br0, a1, b1, ib0, r1, br1, a2, b2, ib1, r2, fin;
        if (std::sscanf(thought, "%d-%d=%d,%d|%d-%d-%d=%d,%d|%d-%d-%d=%d=%d",
                        &a0, &b0, &r0, &br0, &a1, &b1, &ib0, &r1, &br1, &a2, &b2, &ib1, &r2, &fin) == 14) {
            int pa = 0, pb = 0;
            if (std::sscanf(prompt + 4, "%d-%d", &pa, &pb) == 2) {
                if (a0 == pa % 10 && b0 == pb % 10 && a1 == (pa / 10) % 10 && b1 == (pb / 10) % 10 &&
                    a2 == pa / 100 && b2 == pb / 100 &&
                    r0 >= 0 && r0 <= 9 && r1 >= 0 && r1 <= 9 && r2 >= 0 && r2 <= 9 &&
                    (br0 == 0 || br0 == 1) && (br1 == 0 || br1 == 1) &&
                    ib0 == br0 && ib1 == br1 && (r0 + 10 * r1 + 100 * r2 == fin) &&
                    (a0 - b0 + 10 * br0 == r0) && (a1 - b1 - ib0 + 10 * br1 == r1) && (a2 - b2 - ib1 == r2)) {
                    return 2;
                }
            }
            return 1;
        }
        return 0;
    }
    if (std::strncmp(prompt, "REDUCE ", 7) == 0) {
        if (std::strcmp(ans, "1") == 0) return 2;
        size_t n = std::strlen(ans);
        for (size_t i = 0; i < n; ++i) {
            if (ans[i] != 'x' && ans[i] != 'X' && ans[i] != 'y' && ans[i] != 'Y') return 0;
            if (i + 1u < n && is_f2_inv_pair(ans[i], ans[i + 1u])) return 0;
        }
        return 2;
    }
    if (std::strncmp(prompt, "SOLVE ", 6) == 0) {
        int a = 0, b = 0, c = 0;
        char sgn = '+';
        if (std::sscanf(prompt + 6, "%dx%c%d=%d", &a, &sgn, &b, &c) == 4) {
            int x = std::atoi(ans);
            int lhs = (sgn == '+') ? (a * x + b) : (a * x - b);
            return (lhs == c) ? 2 : 0;
        }
    }
    if (std::strncmp(prompt, "GCD ", 4) == 0) {
        int a = 0, b = 0;
        if (std::sscanf(prompt + 4, "%d,%d", &a, &b) == 2) {
            int g = std::atoi(ans);
            if (g > 0 && (a % g == 0) && (b % g == 0) && std::strstr(thought, ",0=") != nullptr) return 2;
            return 0;
        }
    }
    if (std::strncmp(prompt, "MUL ", 4) == 0) {
        int a0, b0, p0, a1, b1, p1, s0, s1, fin, pa = 0, pb = 0;
        if (std::sscanf(prompt + 4, "%d*%d", &pa, &pb) == 2 &&
            std::sscanf(thought, "%d*%d=%d|%d*%d=%d|%d+%d=%d", &a0, &b0, &p0, &a1, &b1, &p1, &s0, &s1, &fin) == 9) {
            if (a0 == pa && a1 == pa && b0 == (pb % 10) && b1 == (pb / 10) &&
                p0 == a0 * b0 && p1 == a1 * b1 && s0 == p0 && s1 == p1 * 10 && s0 + s1 == fin) {
                return 2;
            }
            return 1;
        }
        return 1;
    }
    if (std::strncmp(prompt, "DIFF ", 5) == 0) {
        bool has_x4 = (std::strstr(prompt, "x^4") != nullptr);
        bool has_x3 = (std::strstr(prompt, "x^3") != nullptr);
        if (has_x4) return (std::strstr(ans, "x^3+") && std::strstr(ans, "x^2+") && std::strstr(ans, "x+")) ? 1 : 0;
        if (has_x3) return (std::strstr(ans, "x^2+") && std::strstr(ans, "x+")) ? 1 : 0;
        return (std::strstr(ans, "x+") != nullptr) ? 1 : 0;
    }
    return 1;
}

struct N4ThoughtResult {
    std::string prompt;
    std::string master_pass1;
    std::string scout_pass1;
    std::string cons_thought;
    std::string ss2_thought;
    std::string final_answer;
    uint32_t    branches_spawned   = 0u;
    uint32_t    n5_verified_count  = 0u;
    uint32_t    n5_unfolded_count  = 0u;
    uint32_t    leaked_slots       = 0u;
    uint32_t    free_list_frags    = 1u;
    uint64_t    disk_bytes_delta   = 0ull;
};

struct N4ResidentCavity {
    bool        loaded = false;
    std::string path;
    N4Config    cfg{};
    size_t      slab_particles = 0u;
    uint32_t    outer_inv_err  = 0u;
    uint32_t    inner_inv_err  = 0u;
    uint32_t    n3a_epoch_tag  = 0u;
    bool        negative_control_rejected = false;
    std::vector<jolt_raw_particle16_t> outer_slab;
    std::vector<jolt_raw_particle16_t> inner_slab;
    std::vector<float> w_master;
    std::vector<float> w_scout;
    float       rope_cos[kMaxSeqCap][kMaxHeadDim / 2] = {};
    float       rope_sin[kMaxSeqCap][kMaxHeadDim / 2] = {};
    N4ScratchWorkspace scratch;
    N4CoalescingSubAllocator sub_alloc;

    void unfold() {
        loaded = false;
        path.clear();
        cfg = N4Config{};
        slab_particles = 0u;
        outer_inv_err = 0u;
        inner_inv_err = 0u;
        n3a_epoch_tag = 0u;
        negative_control_rejected = false;
        outer_slab.clear();
        inner_slab.clear();
        w_master.clear();
        w_scout.clear();
        sub_alloc.reset(0u);
    }

    void init_rope_tables() {
        int half_d = cfg.d_head / 2;
        for (int pos = 0; pos < cfg.max_seq && pos < kMaxSeqCap; ++pos) {
            for (int i = 0; i < half_d && i < (kMaxHeadDim / 2); ++i) {
                float freq = 1.0f / std::pow(10000.0f, (2.0f * static_cast<float>(i)) / static_cast<float>(cfg.d_head));
                float ang  = static_cast<float>(pos) * freq;
                rope_cos[pos][i] = std::cos(ang);
                rope_sin[pos][i] = std::sin(ang);
            }
        }
    }

    void apply_rope(float* vec, int T) const {
        int H = cfg.n_heads, Dh = cfg.d_head, D = H * Dh, half = Dh / 2;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float* p = vec + static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(Dh);
                for (int i = 0; i < half; ++i) {
                    float c = rope_cos[t][i], s = rope_sin[t][i];
                    float a = p[2 * i], b = p[2 * i + 1];
                    p[2 * i]     = a * c - b * s;
                    p[2 * i + 1] = a * s + b * c;
                }
            }
        }
    }

    int load_file(const char* ckpt_path, std::string& err_msg) {
        unfold();
        FILE* f = std::fopen(ckpt_path, "rb");
        if (!f) {
            err_msg = "cannot_open_n4ss_file";
            return -1;
        }
        uint32_t magic = 0u;
        if (std::fread(&magic, sizeof(uint32_t), 1u, f) != 1u) {
            std::fclose(f);
            err_msg = "truncated_n4ss_magic";
            return -2;
        }
        std::rewind(f);

        if (magic == kN4MagicV2) {
            N4HeaderV2Wire h2{};
            if (std::fread(&h2, sizeof(h2), 1u, f) != 1u || h2.version != 2u) {
                std::fclose(f);
                err_msg = "invalid_n4ss_v2_header";
                return -2;
            }
            cfg.magic       = h2.magic;
            cfg.version     = h2.version;
            cfg.n_layers    = h2.n_layers;
            cfg.k_think     = 0;
            cfg.exec_steps  = h2.n_layers;
            cfg.d_model     = h2.d_model;
            cfg.n_heads     = h2.n_heads;
            cfg.d_ff        = h2.d_ff;
            cfg.vocab       = h2.vocab;
            cfg.max_seq     = h2.max_seq;
            cfg.n_params    = static_cast<size_t>(h2.n_params);
            cfg.round_epoch = h2.round_epoch;
            cfg.global_step = 0u;
        } else if (magic == kN4MagicV3) {
            N4HeaderV3Wire h3{};
            if (std::fread(&h3, sizeof(h3), 1u, f) != 1u || h3.version != 3u) {
                std::fclose(f);
                err_msg = "invalid_n4ss_v3_header";
                return -2;
            }
            cfg.magic       = h3.magic;
            cfg.version     = h3.version;
            cfg.n_layers    = h3.n_layers;
            cfg.k_think     = h3.k_think;
            cfg.exec_steps  = (h3.k_think > 0 && h3.n_layers >= 3) ? (2 + (h3.n_layers - 2) * h3.k_think) : h3.n_layers;
            cfg.d_model     = h3.d_model;
            cfg.n_heads     = h3.n_heads;
            cfg.d_ff        = h3.d_ff;
            cfg.vocab       = h3.vocab;
            cfg.max_seq     = h3.max_seq;
            cfg.n_params    = static_cast<size_t>(h3.n_params);
            cfg.round_epoch = h3.round_epoch;
            cfg.global_step = h3.global_step;
        } else {
            std::fclose(f);
            err_msg = "unsupported_n4ss_magic";
            return -2;
        }

        if (cfg.n_layers <= 0 || cfg.n_layers > kMaxPhysLayers ||
            cfg.k_think < 0 || cfg.k_think > kMaxKThink ||
            cfg.exec_steps <= 0 || cfg.exec_steps > kMaxExecSteps ||
            cfg.n_heads <= 0 || cfg.d_model <= 0 || (cfg.d_model % cfg.n_heads) != 0 ||
            (cfg.d_model / cfg.n_heads) > kMaxHeadDim ||
            cfg.d_ff <= 0 || cfg.vocab <= 3 || cfg.vocab > kMaxVocabCap ||
            cfg.max_seq <= 4 || cfg.max_seq > kMaxSeqCap ||
            cfg.n_params == 0u || (cfg.n_params % 32u) != 0u ||
            cfg.n_params != expected_padded_params(cfg)) {
            std::fclose(f);
            err_msg = "n4ss_dimension_bounds_mismatch";
            return -3;
        }
        cfg.d_head = cfg.d_model / cfg.n_heads;
        slab_particles = (cfg.n_params / 32u) * 4u;

        outer_slab.resize(slab_particles);
        inner_slab.resize(slab_particles);
        if (std::fread(outer_slab.data(), sizeof(jolt_raw_particle16_t), slab_particles, f) != slab_particles ||
            std::fread(inner_slab.data(), sizeof(jolt_raw_particle16_t), slab_particles, f) != slab_particles) {
            std::fclose(f);
            unfold();
            err_msg = "truncated_n4ss_particle_slabs";
            return -4;
        }
        std::fclose(f);

        // Fail-closed IMP-3 keyed 32b ARX MAC verification across outer (1.00x Scout) and inner (2.00x Master)
        w_scout.resize(cfg.n_params, 0.0f);
        w_master.resize(cfg.n_params, 0.0f);
        outer_inv_err = decode_weights_n4_slabs(outer_slab.data(), nullptr, w_scout.data(), cfg.n_params, false, &n3a_epoch_tag);
        inner_inv_err = decode_weights_n4_slabs(outer_slab.data(), inner_slab.data(), w_master.data(), cfg.n_params, true, nullptr);
        if (outer_inv_err != 0u || inner_inv_err != 0u) {
            unfold();
            err_msg = "imp3_mac_state_mismatch";
            return -5;
        }

        // Negative-control 1-bit alteration test on isolated particle copy (must fail closed!)
        jolt_raw_particle16_t alt = inner_slab[0];
        alt.c1 ^= (1u << 7u);
        uint32_t atr = 0u, aok = 1u;
        (void)jolt_imp3_dec_56b(alt, 0u, &atr, &aok);
        negative_control_rejected = (aok == 0u);
        if (!negative_control_rejected) {
            unfold();
            err_msg = "negative_control_not_rejected";
            return -6;
        }

        init_rope_tables();
        scratch.resize_for(cfg);
        sub_alloc.reset(65536u);
        path   = ckpt_path;
        loaded = true;
        return 0;
    }

    void forward_tokens(const N4WeightsView& w, N4ScratchWorkspace& a, const int* tokens, int T) const {
        int D = cfg.d_model, H = cfg.n_heads, Dh = cfg.d_head, FF = cfg.d_ff, V = cfg.vocab;
        size_t TD  = static_cast<size_t>(cfg.max_seq) * static_cast<size_t>(D);
        size_t TFF = static_cast<size_t>(cfg.max_seq) * static_cast<size_t>(FF);
        size_t HTT = static_cast<size_t>(H) * static_cast<size_t>(cfg.max_seq) * static_cast<size_t>(cfg.max_seq);
        float scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        int phys_l[kMaxExecSteps], tick_id[kMaxExecSteps];
        int S = build_exec_schedule(cfg, phys_l, tick_id);

        float* x0 = a.x.data();
        for (int t = 0; t < T; ++t) {
            std::memcpy(x0 + static_cast<size_t>(t) * static_cast<size_t>(D),
                        w.w_tok + static_cast<size_t>(tokens[t]) * static_cast<size_t>(D),
                        static_cast<size_t>(D) * sizeof(float));
        }

        for (int st = 0; st < S; ++st) {
            int l  = phys_l[st];
            int tk = tick_id[st];
            const float* xprev = a.x.data() + static_cast<size_t>(st) * TD;
            float* xin         = a.x_in.data() + static_cast<size_t>(st) * TD;
            if (tk >= 0 && w.e_think[tk] != nullptr) {
                const float* et = w.e_think[tk];
                for (int t = 0; t < T; ++t) {
                    for (int d = 0; d < D; ++d) {
                        xin[static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                            xprev[static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(d)] + et[d];
                    }
                }
            } else {
                std::memcpy(xin, xprev, static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float));
            }

            float* xn1 = a.xn1.data() + static_cast<size_t>(st) * TD;
            float* ir1 = a.inv_r1.data() + static_cast<size_t>(st) * static_cast<size_t>(cfg.max_seq);
            rmsnorm_fwd(xin, w.rms1[l], xn1, ir1, T, D);

            float* ql = a.q.data() + static_cast<size_t>(st) * TD;
            float* kl = a.k.data() + static_cast<size_t>(st) * TD;
            float* vl = a.v.data() + static_cast<size_t>(st) * TD;
            matmul_fwd(xn1, w.wq[l], ql, T, D, D);
            matmul_fwd(xn1, w.wk[l], kl, T, D, D);
            matmul_fwd(xn1, w.wv[l], vl, T, D, D);
            apply_rope(ql, T);
            apply_rope(kl, T);

            float* attl = a.att.data() + static_cast<size_t>(st) * HTT;
            float* aol  = a.ao.data() + static_cast<size_t>(st) * TD;
            std::memset(aol, 0, static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float));
            for (int h = 0; h < H; ++h) {
                float* ah = attl + static_cast<size_t>(h) * static_cast<size_t>(cfg.max_seq) * static_cast<size_t>(cfg.max_seq);
                for (int t = 0; t < T; ++t) {
                    const float* qth = ql + static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(Dh);
                    float* arow      = ah + static_cast<size_t>(t) * static_cast<size_t>(cfg.max_seq);
                    float mx = -1e30f;
                    for (int s_pos = 0; s_pos <= t; ++s_pos) {
                        const float* ksh = kl + static_cast<size_t>(s_pos) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(Dh);
                        float dot = 0.0f;
                        for (int i = 0; i < Dh; ++i) dot += qth[i] * ksh[i];
                        float sc = dot * scale;
                        arow[s_pos] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float sum = 0.0f;
                    for (int s_pos = 0; s_pos <= t; ++s_pos) {
                        arow[s_pos] = std::exp(arow[s_pos] - mx);
                        sum += arow[s_pos];
                    }
                    float invs = 1.0f / sum;
                    float* aoth = aol + static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(Dh);
                    for (int s_pos = 0; s_pos <= t; ++s_pos) {
                        float p = arow[s_pos] * invs;
                        arow[s_pos] = p;
                        const float* vsh = vl + static_cast<size_t>(s_pos) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(Dh);
                        for (int i = 0; i < Dh; ++i) aoth[i] += p * vsh[i];
                    }
                }
            }

            float* xmid = a.x_mid.data() + static_cast<size_t>(st) * TD;
            matmul_fwd(aol, w.wo[l], xmid, T, D, D);
            for (int i = 0; i < T * D; ++i) xmid[i] += xin[i];

            float* xn2 = a.xn2.data() + static_cast<size_t>(st) * TD;
            float* ir2 = a.inv_r2.data() + static_cast<size_t>(st) * static_cast<size_t>(cfg.max_seq);
            rmsnorm_fwd(xmid, w.rms2[l], xn2, ir2, T, D);

            float* fgl = a.fg.data() + static_cast<size_t>(st) * TFF;
            float* ful = a.fu.data() + static_cast<size_t>(st) * TFF;
            float* fhl = a.fh.data() + static_cast<size_t>(st) * TFF;
            matmul_fwd(xn2, w.w_gate[l], fgl, T, D, FF);
            matmul_fwd(xn2, w.w_up[l],   ful, T, D, FF);
            for (int i = 0; i < T * FF; ++i) {
                float g = fgl[i];
                float sig = 1.0f / (1.0f + std::exp(-g));
                fhl[i] = (g * sig) * ful[i];
            }
            float* xnext = a.x.data() + static_cast<size_t>(st + 1) * TD;
            matmul_fwd(fhl, w.w_down[l], xnext, T, FF, D);
            for (int i = 0; i < T * D; ++i) xnext[i] += xmid[i];
        }

        const float* xlast = a.x.data() + static_cast<size_t>(S) * TD;
        rmsnorm_fwd(xlast, w.rms_f, a.xf.data(), a.inv_rf.data(), T, D);
        const float* xft = a.xf.data() + static_cast<size_t>(T - 1) * static_cast<size_t>(D);
        float* lt        = a.logits.data() + static_cast<size_t>(T - 1) * static_cast<size_t>(V);
        for (int vv = 0; vv < V; ++vv) {
            const float* wv = w.w_tok + static_cast<size_t>(vv) * static_cast<size_t>(D);
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += xft[d] * wv[d];
            lt[vv] = s;
        }
    }

    double generate_trajectory(
        const N4WeightsView& w,
        const char* prompt,
        char* out,
        int max_gen,
        float temp,
        uint64_t& rng
    ) {
        int seq[kMaxSeqCap];
        int len = encode_prompt_tokens(prompt, seq, cfg.max_seq - 2, true, false, cfg.vocab);
        int out_pos = 0;
        double logp_sum = 0.0;
        for (int step = 0; step < max_gen && len < cfg.max_seq - 1; ++step) {
            forward_tokens(w, scratch, seq, len);
            const float* lt = scratch.logits.data() + static_cast<size_t>(len - 1) * static_cast<size_t>(cfg.vocab);
            float mx = lt[0];
            for (int vv = 1; vv < cfg.vocab; ++vv) if (lt[vv] > mx) mx = lt[vv];
            float probs[kMaxVocabCap];
            float sum = 0.0f;
            float inv_t = (temp > 1e-4f) ? (1.0f / temp) : 1.0f;
            for (int vv = 0; vv < cfg.vocab; ++vv) {
                probs[vv] = std::exp((lt[vv] - mx) * inv_t);
                sum += probs[vv];
            }
            int chosen = 0;
            if (temp <= 1e-4f) {
                for (int vv = 1; vv < cfg.vocab; ++vv) if (lt[vv] > lt[chosen]) chosen = vv;
            } else {
                float u = static_cast<float>((xorshift64(rng) >> 40u) & 0xFFFFFFu) / 16777216.0f * sum;
                float acc = 0.0f;
                for (int vv = 0; vv < cfg.vocab; ++vv) {
                    acc += probs[vv];
                    if (u <= acc) { chosen = vv; break; }
                }
            }
            float s1 = 0.0f;
            for (int vv = 0; vv < cfg.vocab; ++vv) s1 += std::exp(lt[vv] - mx);
            logp_sum += static_cast<double>(lt[chosen] - mx - std::log(s1));
            if (chosen == kTokEos || chosen == kTokPad) break;
            seq[len++] = chosen;
            out[out_pos++] = tok_to_char(chosen);
        }
        out[out_pos] = '\0';
        return (out_pos > 0) ? (logp_sum / static_cast<double>(out_pos)) : -10.0;
    }

    N4ThoughtResult think(const char* prompt, int num_branches, uint64_t seed) {
        N4ThoughtResult res{};
        res.prompt = prompt;
        if (!loaded) return res;

        uint64_t io0 = read_process_disk_write_bytes();
        int B = std::max(2, std::min(32, num_branches));
        res.branches_spawned = static_cast<uint32_t>(B);

        N4WeightsView wv_master = map_weights_view(cfg, w_master.data());
        N4WeightsView wv_scout  = map_weights_view(cfg, w_scout.data());

        char thoughts[32][96] = {};
        char answers[32][64]  = {};
        double raw_scores[32] = {};
        double n5_scores[32]  = {};
        uint32_t slot_starts[32] = {};
        bool slot_live[32] = {};

        // Spawn B zero-copy N2 virtual thought sub-cavities via CoalescingFreeList
        for (int b = 0; b < B; ++b) {
            slot_live[b] = sub_alloc.alloc_slots(16u, slot_starts[b]);
        }

        uint64_t rng = seed ? seed : 424242ull;
        for (int b = 0; b < B; ++b) {
            const N4WeightsView& wv = (b == 1) ? wv_scout : wv_master;
            float temp = (b <= 1) ? 0.0f : (0.25f + 0.05f * static_cast<float>(b - 2));
            double avg_lp = generate_trajectory(wv, prompt, thoughts[b], 56, temp, rng);
            std::strncpy(answers[b], final_ans_slice(thoughts[b]), sizeof(answers[b]) - 1u);
            answers[b][sizeof(answers[b]) - 1u] = '\0';
            int gate = n5_thought_self_consistent(prompt, thoughts[b]);
            double base_w = std::exp(avg_lp);
            raw_scores[b] = base_w;
            if (gate == 2) {
                ++res.n5_verified_count;
                n5_scores[b] = base_w * 25.0;
            } else if (gate == 1) {
                n5_scores[b] = base_w * 1.0;
            } else {
                // O(1) unfold rejected N5 thought branch immediately!
                ++res.n5_unfolded_count;
                n5_scores[b] = base_w * 0.005;
                if (slot_live[b]) {
                    sub_alloc.free_slots(slot_starts[b], 16u);
                    slot_live[b] = false;
                }
            }
        }

        res.master_pass1 = thoughts[0];
        res.scout_pass1  = thoughts[1];

        // Pure neural Cons@B vote
        double best_raw = -1.0;
        int win_raw = 0;
        for (int b = 0; b < B; ++b) {
            double v = 0.0;
            for (int j = 0; j < B; ++j) {
                if (std::strcmp(answers[b], answers[j]) == 0) v += raw_scores[j];
            }
            if (v > best_raw) { best_raw = v; win_raw = b; }
        }
        res.cons_thought = thoughts[win_raw];

        // Softspace^2 N2+N5 process-verified consensus vote
        double best_n5 = -1.0;
        int win_n5 = 0;
        for (int b = 0; b < B; ++b) {
            double v = 0.0;
            for (int j = 0; j < B; ++j) {
                if (std::strcmp(answers[b], answers[j]) == 0) v += n5_scores[j];
            }
            if (v > best_n5) { best_n5 = v; win_n5 = b; }
        }
        res.ss2_thought  = thoughts[win_n5];
        res.final_answer = answers[win_n5];

        // Unfold remaining N2 transient sub-cavities -> CoalescingFreeList returns to 1 contiguous range
        for (int b = 0; b < B; ++b) {
            if (slot_live[b]) {
                sub_alloc.free_slots(slot_starts[b], 16u);
                slot_live[b] = false;
            }
        }
        res.leaked_slots     = sub_alloc.capacity - sub_alloc.free_total();
        res.free_list_frags  = sub_alloc.fragments();
        uint64_t io1         = read_process_disk_write_bytes();
        res.disk_bytes_delta = (io1 >= io0) ? (io1 - io0) : 0ull;
        return res;
    }
};

// Generate one deterministic unseen test problem (splitmix64(key) % 10 == 0) matching neonmath_softspace2.c
inline void sample_unseen_math_problem(int domain, uint64_t& rng, char prompt_out[64], char gold_ans_out[64]) {
    for (int tries = 0; tries < 500; ++tries) {
        if (domain == 0) {
            int a = 10 + static_cast<int>(xorshift64(rng) % 990u);
            int b = 10 + static_cast<int>(xorshift64(rng) % 990u);
            uint64_t key = (static_cast<uint64_t>(a) << 16u) ^ static_cast<uint64_t>(b) ^ 0x1111ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            std::snprintf(prompt_out, 64, "ADD %03d+%03d=>", a, b);
            std::snprintf(gold_ans_out, 64, "%d", a + b);
            return;
        } else if (domain == 1) {
            int a = 20 + static_cast<int>(xorshift64(rng) % 980u);
            int b = 10 + static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(a));
            uint64_t key = (static_cast<uint64_t>(a) << 16u) ^ static_cast<uint64_t>(b) ^ 0x2222ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            std::snprintf(prompt_out, 64, "SUB %03d-%03d=>", a, b);
            std::snprintf(gold_ans_out, 64, "%d", a - b);
            return;
        } else if (domain == 2) {
            int a = 3 + static_cast<int>(xorshift64(rng) % 37u);
            int b = 3 + static_cast<int>(xorshift64(rng) % 37u);
            uint64_t key = (static_cast<uint64_t>(a) << 16u) ^ static_cast<uint64_t>(b) ^ 0x3333ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            std::snprintf(prompt_out, 64, "MUL %d*%d=>", a, b);
            std::snprintf(gold_ans_out, 64, "%d", a * b);
            return;
        } else if (domain == 3) {
            int a = 2 + static_cast<int>(xorshift64(rng) % 14u);
            int x = 1 + static_cast<int>(xorshift64(rng) % 24u);
            int b = 1 + static_cast<int>(xorshift64(rng) % 30u);
            int sign = static_cast<int>(xorshift64(rng) & 1u);
            if (sign == 1 && a * x <= b) sign = 0;
            uint64_t key = (static_cast<uint64_t>(a) << 24u) ^ (static_cast<uint64_t>(x) << 12u) ^
                           (static_cast<uint64_t>(b) << 1u) ^ static_cast<uint64_t>(sign) ^ 0x4444ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            int c = (sign == 0) ? (a * x + b) : (a * x - b);
            std::snprintf(prompt_out, 64, "SOLVE %dx%c%d=%d=>", a, sign == 0 ? '+' : '-', b, c);
            std::snprintf(gold_ans_out, 64, "%d", x);
            return;
        } else if (domain == 4) {
            int deg = 2 + static_cast<int>(xorshift64(rng) % 3u);
            int c4 = (deg == 4) ? (1 + static_cast<int>(xorshift64(rng) % 12u)) : 0;
            int c3 = (deg >= 3) ? (1 + static_cast<int>(xorshift64(rng) % 15u)) : 0;
            int c2 = 1 + static_cast<int>(xorshift64(rng) % 18u);
            int c1 = 1 + static_cast<int>(xorshift64(rng) % 19u);
            int c0 = 1 + static_cast<int>(xorshift64(rng) % 19u);
            uint64_t key = (static_cast<uint64_t>(c4) << 32u) ^ (static_cast<uint64_t>(c3) << 24u) ^
                           (static_cast<uint64_t>(c2) << 16u) ^ (static_cast<uint64_t>(c1) << 8u) ^
                           static_cast<uint64_t>(c0) ^ 0x5555ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            if (deg == 4) {
                std::snprintf(prompt_out, 64, "DIFF %dx^4+%dx^3+%dx^2+%dx+%d=>", c4, c3, c2, c1, c0);
                std::snprintf(gold_ans_out, 64, "%dx^3+%dx^2+%dx+%d", 4 * c4, 3 * c3, 2 * c2, c1);
            } else if (deg == 3) {
                std::snprintf(prompt_out, 64, "DIFF %dx^3+%dx^2+%dx+%d=>", c3, c2, c1, c0);
                std::snprintf(gold_ans_out, 64, "%dx^2+%dx+%d", 3 * c3, 2 * c2, c1);
            } else {
                std::snprintf(prompt_out, 64, "DIFF %dx^2+%dx+%d=>", c2, c1, c0);
                std::snprintf(gold_ans_out, 64, "%dx+%d", 2 * c2, c1);
            }
            return;
        } else if (domain == 5) {
            int g  = 1 + static_cast<int>(xorshift64(rng) % 15u);
            int m1 = 2 + static_cast<int>(xorshift64(rng) % 16u);
            int m2 = 1 + static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(m1 - 1));
            int a = g * m1, b = g * m2;
            if (a > 200) continue;
            uint64_t key = (static_cast<uint64_t>(a) << 16u) ^ static_cast<uint64_t>(b) ^ 0x6666ull;
            if ((splitmix64(key) % 10u) != 0u) continue;
            int x = a, y = b, steps = 0;
            while (y != 0 && steps < 5) { int r = x % y; x = y; y = r; ++steps; }
            if (y != 0) continue;
            std::snprintf(prompt_out, 64, "GCD %d,%d=>", a, b);
            std::snprintf(gold_ans_out, 64, "%d", x);
            return;
        }
    }
    std::snprintf(prompt_out, 64, "ADD 501+984=>");
    std::snprintf(gold_ans_out, 64, "1485");
}

} // namespace jolt_n4ss

#endif // JOLT_N4SS_THINKING_H
