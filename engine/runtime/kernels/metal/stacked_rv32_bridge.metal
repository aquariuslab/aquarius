// ============================================================================
// Aquarius Wave 021 — On-GPU RV32 Particle RAM -> Stacked Descriptor Bridge
// (`stacked_rv32_bridge.metal`)
//
// Compiled into Library 1 right after:
//   pass_d.metal + pass_gh.metal + rv32_particle_metal.metal + rv32_particle_metal_a0.metal
//
// Decodes the 8 parameter words committed by the RV32IMA+M binary at guest RAM
// `0x80001000 .. 0x8000101C` STRICTLY from GPU-private Pass H particle coordinates
// (`ram_pool`), validates commutation eligibility (`odd_stride` odd, CRT moduli
// pairwise coprime), computes Newton-Raphson `enc_mul` / `dec_mul` + inverse
// multipliers + composed CRT shifts + algebraic 2x2 Fib matrix mod 256 ON GPU,
// and writes `StackedRuntimeDesc` in GPU-private memory — ZERO host roundtrip!
// ============================================================================

struct StackedBridgeDescGpu {
    uint n_elements;
    uint word_groups_32;
    uint odd_stride;
    uint fib_ticks;

    uint enc_mul;
    uint dec_mul;
    uint inv_enc_mul;
    uint inv_dec_mul;

    uint crt_L;
    uint crt_Kr;
    uint crt_Kphi;
    uint crt_steps;

    uint eff_dz;
    uint eff_drho;
    uint eff_dphi;
    uint eff_dsec;

    uint payload_seed;
    uint step_u;
    uint flags;
    uint eligibility_ok;

    float cos_phi_ac;
    float eps_radial_mag;
    float alpha_z_curv;
    float eps_axial_shift;

    uint fib_m00;
    uint fib_m01;
    uint fib_m10;
    uint fib_m11;

    uint raw_dz;
    uint raw_drho;
    uint raw_dphi;
    uint rv32_sentinel;
    uint crt_steps_hi,reserved0,reserved1,reserved2;
};

inline uint stacked_gpu_gcd(uint a, uint b) {
    while (b != 0u) {
        uint t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint stacked_gpu_modinv_20(uint odd_a) {
    uint inv = 1u;
    for (uint i = 0u; i < 5u; ++i) {
        inv = (inv * (2u - odd_a * inv)) & 0xFFFFFu;
    }
    return inv;
}

inline uint stacked_gpu_mulmod_u32(uint a, uint b, uint m) {
    if (m == 0u) return 0u;
    ulong prod = ulong(a) * ulong(b);
    return uint(prod % ulong(m));
}

kernel void stacked_bridge_rv32_params_h(
    constant PassHParams& hp             [[buffer(0)]],
    device const ChebEntryH* tab_psi     [[buffer(1)]],
    device const uint* page_table        [[buffer(2)]],
    device const ParticleWordH* ram_pool [[buffer(3)]],
    device StackedBridgeDescGpu* desc    [[buffer(4)]],
    constant uint& param_word_base       [[buffer(5)]],
    uint tid                             [[thread_position_in_grid]]
) {
    if (tid != 0u) return;

    uint p_words[9];
    for (uint k = 0u; k < 9u; ++k) {
        uint w_idx = param_word_base + k;
        uint pg = w_idx >> RV32_PAGE_SHIFT_U;
        uint ofs = w_idx & RV32_PAGE_MASK_U;
        uint slot = page_table[pg];
        if (slot == RV32_UNALLOC_PAGE_U) {
            p_words[k] = 0u;
        } else {
            ParticleWordH pw = ram_pool[slot * RV32_PAGE_WORDS_U + ofs];
            p_words[k] = rv32_decode_word_h(pw, w_idx, hp, tab_psi);
        }
    }

    uint odd_stride   = p_words[0];
    uint fib_ticks    = (p_words[1] == 0u) ? 1u : p_words[1];
    uint raw_dz       = p_words[2];
    uint raw_drho     = p_words[3];
    uint raw_dphi     = p_words[4];
    uint crt_steps = p_words[5];
    uint crt_steps_hi=p_words[8];
    ulong full_steps=(ulong(crt_steps_hi)<<32u)|ulong(crt_steps);
    uint payload_seed = p_words[6];
    uint sentinel     = p_words[7];

    uint L    = desc->crt_L;
    uint Kr   = desc->crt_Kr;
    uint Kphi = desc->crt_Kphi;

    bool coprime = (L >= 2u) && (Kr >= 2u) && (Kphi >= 2u) &&
                   (stacked_gpu_gcd(L, Kr) == 1u) &&
                   (stacked_gpu_gcd(L, Kphi) == 1u) &&
                   (stacked_gpu_gcd(Kr, Kphi) == 1u);
    bool stride_ok = (odd_stride >= 1u) && ((odd_stride & 1u) == 1u);

    desc->odd_stride    = odd_stride;
    desc->fib_ticks     = fib_ticks;
    desc->raw_dz        = raw_dz;
    desc->raw_drho      = raw_drho;
    desc->raw_dphi      = raw_dphi;
    desc->crt_steps     = crt_steps;
    desc->crt_steps_hi=crt_steps_hi;
    desc->payload_seed  = payload_seed;
    desc->rv32_sentinel = sentinel;
    desc->eligibility_ok = (coprime && stride_ok) ? 1u : 0u;

    if (stride_ok) {
        uint s_mod = odd_stride & 0xFFFFFu;
        uint inv7 = stacked_gpu_modinv_20(7u);
        desc->enc_mul = (7u * stacked_gpu_modinv_20(s_mod)) & 0xFFFFFu;
        desc->dec_mul = (s_mod * inv7) & 0xFFFFFu;
        uint neg_s = (0u - s_mod) & 0xFFFFFu;
        desc->inv_enc_mul = (7u * stacked_gpu_modinv_20(neg_s)) & 0xFFFFFu;
        desc->inv_dec_mul = (neg_s * inv7) & 0xFFFFFu;
    }

    if (coprime) {
        desc->eff_dz   = stacked_gpu_mulmod_u32(uint(full_steps%ulong(L)), raw_dz % L, L);
        desc->eff_drho = stacked_gpu_mulmod_u32(uint(full_steps%ulong(Kr)), raw_drho % Kr, Kr);
        desc->eff_dphi = stacked_gpu_mulmod_u32(uint(full_steps%ulong(Kphi)), raw_dphi % Kphi, Kphi);
        desc->eff_dsec = ((desc->flags & 4u) != 0u) ? stacked_gpu_mulmod_u32(uint(full_steps%12ul), 5u, 12u) : 0u;
    }

    // Precompute exact 2x2 Fib matrix mod 256 (Pisano period 384) on GPU
    uint e = fib_ticks % 384u;
    uint r00 = 1u, r01 = 0u, r10 = 0u, r11 = 1u;
    uint b00 = 0u, b01 = 1u, b10 = 1u, b11 = 1u;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            uint n00 = (r00 * b00 + r01 * b10) & 0xFFu;
            uint n01 = (r00 * b01 + r01 * b11) & 0xFFu;
            uint n10 = (r10 * b00 + r11 * b10) & 0xFFu;
            uint n11 = (r10 * b01 + r11 * b11) & 0xFFu;
            r00 = n00; r01 = n01; r10 = n10; r11 = n11;
        }
        uint s00 = (b00 * b00 + b01 * b10) & 0xFFu;
        uint s01 = (b00 * b01 + b01 * b11) & 0xFFu;
        uint s10 = (b10 * b00 + b11 * b10) & 0xFFu;
        uint s11 = (b10 * b01 + b11 * b11) & 0xFFu;
        b00 = s00; b01 = s01; b10 = s10; b11 = s11;
        e >>= 1u;
    }
    desc->fib_m00 = r00;
    desc->fib_m01 = r01;
    desc->fib_m10 = r10;
    desc->fib_m11 = r11;
}
