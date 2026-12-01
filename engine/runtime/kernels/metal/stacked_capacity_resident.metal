// ============================================================================
// Aquarius Wave 021 — Resident GPU Stacked-Capacity Executor & Native Counterparts
// (`stacked_capacity_resident.metal`)
//
// Compiled into Library 2 directly after the unmodified read-only staged shaders:
//   1. runtime/kernels/metal/disc_layer_codec.metal  (encode_disc_layer, decode_disc_layer, DiscLayerParams)
//   2. runtime/kernels/metal/fib200_a10.metal.inc    (eval_fib200_a10_464)
//   3. runtime/kernels/metal/m1_swirl.metal          (referencePhase, grayWord, grayRank, writePosition, readAndAdvance)
//   4. THIS SHADER: stacked_capacity_resident.metal
//
// Executes Stages 1 -> 2 -> 3 -> 4 STRICTLY RESIDENT ON GPU with zero host
// transfers between stages, consuming the GPU-private `StackedRuntimeDesc`
// populated by Stage 0 (`rv32_gpu_step_fused_a0_lut5_h` -> `stacked_bridge_rv32_params_h`):
//   - Stage 1: Recovered 16-op LUT-3 Fib200 bit-sliced recurrence (32 lanes/thread)
//              + optional on-GPU literal 464-eval Theorem A10 spot-audit!
//   - Stage 2: Prime-grouped disc-layer FP32 geometry encode -> commuting CRT
//              modular composition -> exact EFT decode (both register-fused
//              and 28 B/p materialized-geometry modes!).
//   - Stage 3: M1 Z/2^20 odd-stride Gray conjugacy (both register-fused swirl
//              and 1M materialized `next_q` swirl channel modes!).
//   - Stage 4: Bennett reversible compute-copy-uncompute + exact inverse M1
//              Gray-stride & inverse CRT verification (0 discarded bits!).
//
// Also includes BOTH strongest native GPU counterparts producing the EXACT SAME
// 16-byte/element `StackedElementOutput` contract:
//   - `stacked_native_algebraic_kernel`: O(log ticks) 2x2 Fib matrix mod 256 +
//     native uint32 CRT + O(1) native Gray endpoint + Bennett uncompute.
//   - `stacked_native_bitsliced_kernel`: Recovered 8-bit bit-sliced ripple adder
//     + native uint32 CRT + O(1) native Gray endpoint + Bennett uncompute.
// ============================================================================

struct StackedRuntimeDesc {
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

struct StackedElementOutput {
    uint gray_and_fib;
    uint reversible_mix;
    uint disc_z_sec_fib;
    uint disc_rho_phi;
    uint disc_phi_hi_phase;
};

struct StackedAuditCounters {
    atomic_uint disc_roundtrip_errors;
    atomic_uint m1_inverse_errors;
    atomic_uint crt_inverse_errors;
    atomic_uint bennett_uncompute_errors;
    atomic_uint a10_464_audit_errors;
    atomic_uint a10_464_audits_run;
    atomic_uint discarded_bits;
    atomic_uint retained_ancilla_bits;
};


inline uint st_phase_get(device const uint* v,uint field){
    uint bit=12u*field,w=bit>>5u,off=bit&31u;
    uint x=v[w]>>off;
    if(off>20u)x|=v[w+1u]<<(32u-off);
    return x&0xfffu;
}
inline void st_phase_swap(thread uint& x,thread uint& y,uint control){
    uint delta=(x^y)&control&0xfffu;x^=delta;y^=delta;
}
inline uint st_phase_ccu(device const uint* v,uint gray,uint z,uint rho,device StackedAuditCounters* audit){
    uint p[8]; for(uint i=0;i<8;i++)p[i]=st_phase_get(v,i);
    uint b0=st_phase_get(v,8)^(gray&0xfffu),b1=st_phase_get(v,9)^(z&0xfffu),b2=st_phase_get(v,10)^(rho&0xfffu);
    st_phase_swap(p[0],p[1],b0);st_phase_swap(p[2],p[3],b0);
    st_phase_swap(p[4],p[5],b0);st_phase_swap(p[6],p[7],b0);
    st_phase_swap(p[0],p[2],b1);st_phase_swap(p[4],p[6],b1);
    st_phase_swap(p[0],p[4],b2);
    uint target=st_phase_get(v,11)^p[0];
    st_phase_swap(p[0],p[4],b2);
    st_phase_swap(p[0],p[2],b1);st_phase_swap(p[4],p[6],b1);
    st_phase_swap(p[0],p[1],b0);st_phase_swap(p[2],p[3],b0);
    st_phase_swap(p[4],p[5],b0);st_phase_swap(p[6],p[7],b0);
    for(uint i=0;i<8;i++)if(p[i]!=st_phase_get(v,i))atomic_fetch_add_explicit(&audit->bennett_uncompute_errors,1u,memory_order_relaxed);
    return target;
}
inline uint st_phase_native(device const uint* v,uint gray,uint z,uint rho){
    uint b0=st_phase_get(v,8)^(gray&0xfffu),b1=st_phase_get(v,9)^(z&0xfffu),b2=st_phase_get(v,10)^(rho&0xfffu);
    uint a=(st_phase_get(v,0)&~b0)|(st_phase_get(v,1)&b0);
    uint b=(st_phase_get(v,2)&~b0)|(st_phase_get(v,3)&b0);
    uint c=(st_phase_get(v,4)&~b0)|(st_phase_get(v,5)&b0);
    uint d=(st_phase_get(v,6)&~b0)|(st_phase_get(v,7)&b0);
    uint e=(a&~b1)|(b&b1),f=(c&~b1)|(d&b1);
    return st_phase_get(v,11)^((e&~b2)|(f&b2));
}
inline DiscState st_input_disc(device const uint* v,uint fab,uint L,uint Kr,uint Kphi,uint vessel){
    ulong code=ulong(v[0])|(ulong(v[1])<<32u);
    DiscState out;
    out.layer=(uint(code&0xffffful)+fab)%L;
    out.ring=(uint((code>>20u)&0x3fffful)+fab)%Kr;
    out.phi=(uint((code>>38u)&0xffffful)+fab)%Kphi;
    out.sec=vessel?uint((code>>58u)&15ul)%12u:0u;
    return out;
}

constant uint ST_FLAG_RETAIN_GEOMETRY   = 1u;
constant uint ST_FLAG_MATERIALIZE_SWIRL = 2u;
constant uint ST_FLAG_USE_VESSEL        = 4u;
constant uint ST_FLAG_AUDIT_A10_464     = 8u;

inline uint st_rotl32(uint x, uint r) { return (x << r) | (x >> (32u - r)); }
inline uint st_rotr32(uint x, uint r) { return (x >> r) | (x << (32u - r)); }

// Exact register-fused M1 Pass H swirl encode -> observe -> decode (identical math to swirl_capacity.mm)
inline uint m1_swirl_advance_fused(uint q) {
    uint phase = referencePhase(q) + (q << 12u);
    uint quad = (phase + 0x20000000u) >> 30u;
    int residual = as_type<int>(phase - (quad << 30u));
    float r = float(residual) * 1.4629180792671596e-9f;
    float r2 = r * r;
    float s0 = fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fma(s0, r2, -1.666665069e-01f);
    s0 = fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fma(c0, r2, 4.166661575e-02f);
    c0 = fma(c0, r2, -5.000000000e-01f);
    c0 = fma(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    float radius = sqrt(0.11f + 0.77f * float((q * 2891336453u) >> 9u) / 8388608.0f);
    float2 p = radius * float2(sn, cs);

    // Decode strictly from FP32 2D coordinate p
    float x = p.y, y = p.x;
    float ax = abs(x), ay = abs(y);
    float invnorm = rsqrt(fma(x, x, y * y));
    float mn = min(ax, ay) * invnorm;
    float s = mn * mn;
    float t = fma(7.653258400e+07f, s, -6.428676800e+07f);
    t = fma(t, s, 5.347457200e+07f);
    t = fma(t, s, 1.081940600e+07f);
    t = fma(t, s, 3.187889800e+07f);
    t = fma(t, s, 5.117748800e+07f);
    t = fma(t, s, 1.139297760e+08f);
    t = fma(t, s, 6.835652480e+08f);
    uint measured = uint(int(rint(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (x < 0.0f) measured = 0x80000000u - measured;
    if (y < 0.0f) measured = 0u - measured;
    uint recovered = ((measured - referencePhase(q) + 2048u) >> 12u) & MASK_20;
    return (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

// Helper: initialize 200-junction Theorem A10 Fib200 state from (a_val, b_val) and run `ticks`
// literal 464-eval FP32 Theorem A10 ticks via `eval_fib200_a10_464` (from fib200_a10.metal.inc!)
inline uint audit_fib200_literal_a10(uint a_init, uint b_init, uint ticks) {
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        uint ab = (a_init >> i) & 1u;
        uint bb = (b_init >> i) & 1u;
        uint lane_a = 0x33u | (ab ? 0x44u : 0x88u); // m0=1,m1=1,qm=ab,qmb=!ab,s0=1,s1=1,q=ab,qb=!ab
        uint lane_b = 0x33u | (bb ? 0x44u : 0x88u);
        uint sh = (i & 3u) * 8u;
        if (i < 4u) {
            w0 |= (lane_a << sh);
            w2 |= (lane_b << sh);
        } else {
            w1 |= (lane_a << sh);
            w3 |= (lane_b << sh);
        }
    }
    for (uint t = 0u; t < ticks; ++t) {
        eval_fib200_a10_464(w0, w1, w2, w3, w4, w5, w6);
    }
    uint a_out = ((w0 >>  6u) & 1u)        | (((w0 >> 14u) & 1u) << 1u) |
                 (((w0 >> 22u) & 1u) << 2u) | (((w0 >> 30u) & 1u) << 3u) |
                 (((w1 >>  6u) & 1u) << 4u) | (((w1 >> 14u) & 1u) << 5u) |
                 (((w1 >> 22u) & 1u) << 6u) | (((w1 >> 30u) & 1u) << 7u);
    uint b_out = ((w2 >>  6u) & 1u)        | (((w2 >> 14u) & 1u) << 1u) |
                 (((w2 >> 22u) & 1u) << 2u) | (((w2 >> 30u) & 1u) << 3u) |
                 (((w3 >>  6u) & 1u) << 4u) | (((w3 >> 14u) & 1u) << 5u) |
                 (((w3 >> 22u) & 1u) << 6u) | (((w3 >> 30u) & 1u) << 7u);
    return a_out | (b_out << 8u);
}

// ============================================================================
// STAGE 1: Recovered 16-op LUT-3 Bit-Sliced Fib200 Producer (32 lanes / thread)
// Consumes caller payload + RV32 seed -> writes compact GPU-resident fib_ab[N]
// (Zero DRAM writes during hot tick loop; optional on-GPU A10 464 literal audit!)
// ============================================================================
kernel void stacked_stage1_fib200_lut3(
    device const StackedRuntimeDesc* desc [[buffer(0)]],
    device const uint* user_payload       [[buffer(1)]],
    device uint* fib_ab_out               [[buffer(2)]],
    device StackedAuditCounters* audit    [[buffer(3)]],
    uint w                                [[thread_position_in_grid]]
) {
    if (w >= desc->word_groups_32 || desc->eligibility_ok == 0u) return;
    uint seed = desc->payload_seed;
    uint base = w * 32u;

    // Transpose 32 elements' (a_init, b_init) into 16 bit-planes in registers
    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
    uint lane0_a_init = 0u, lane0_b_init = 0u;
    for (uint lane = 0u; lane < 32u; ++lane) {
        uint p = user_payload[base + lane] ^ seed;
        uint av = p & 0xFFu;
        uint bv = (p >> 8u) & 0xFFu;
        if (lane == 0u) { lane0_a_init = av; lane0_b_init = bv; }
        uint bit = 1u << lane;
        if (av & 0x01u) a0 |= bit;
        if (av & 0x02u) a1 |= bit;
        if (av & 0x04u) a2 |= bit;
        if (av & 0x08u) a3 |= bit;
        if (av & 0x10u) a4 |= bit;
        if (av & 0x20u) a5 |= bit;
        if (av & 0x40u) a6 |= bit;
        if (av & 0x80u) a7 |= bit;
        if (bv & 0x01u) b0 |= bit;
        if (bv & 0x02u) b1 |= bit;
        if (bv & 0x04u) b2 |= bit;
        if (bv & 0x08u) b3 |= bit;
        if (bv & 0x10u) b4 |= bit;
        if (bv & 0x20u) b5 |= bit;
        if (bv & 0x40u) b6 |= bit;
        if (bv & 0x80u) b7 |= bit;
    }

    // Exact recovered 16-op LUT-3 Fib200 loop (compile_fib.py / fib_bitsliced.cu)
    uint ticks = desc->fib_ticks;
    for (uint t = 0u; t < ticks; ++t) {
        uint sum0 = a0 ^ b0;
        uint c0   = a1 ^ b1;
        uint sum1 = (a0 & b0) ^ c0;
        uint c1   = a0 & b0;
        uint c2   = (a1 & b1) | (c1 & (a1 | b1));
        uint sum2 = a2 ^ b2 ^ c2;
        uint c3   = (a2 & b2) | (c2 & (a2 | b2));
        uint sum3 = a3 ^ b3 ^ c3;
        uint c4   = (a3 & b3) | (c3 & (a3 | b3));
        uint sum4 = a4 ^ b4 ^ c4;
        uint c5   = (a4 & b4) | (c4 & (a4 | b4));
        uint sum5 = a5 ^ b5 ^ c5;
        uint c6   = (a5 & b5) | (c5 & (a5 | b5));
        uint sum6 = a6 ^ b6 ^ c6;
        uint c7   = (a6 & b6) | (c6 & (a6 | b6));
        uint sum7 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = sum0;
        a1 = b1; b1 = sum1;
        a2 = b2; b2 = sum2;
        a3 = b3; b3 = sum3;
        a4 = b4; b4 = sum4;
        a5 = b5; b5 = sum5;
        a6 = b6; b6 = sum6;
        a7 = b7; b7 = sum7;
    }

    // Unpack 32 lanes to GPU-private boundary buffer `fib_ab_out`
    uint lane0_got = 0u;
    for (uint lane = 0u; lane < 32u; ++lane) {
        uint av = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                  (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                  (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                  (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        uint bv = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                  (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                  (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                  (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        uint packed = av | (bv << 8u);
        fib_ab_out[base + lane] = packed;
        if (lane == 0u) lane0_got = packed;
    }

    // On-GPU literal 464-eval Theorem A10 spot-audit on every 256th word group
    if (((desc->flags & ST_FLAG_AUDIT_A10_464) != 0u) && ((w & 255u) == 0u)) {
        uint expected_a10 = audit_fib200_literal_a10(lane0_a_init, lane0_b_init, ticks);
        atomic_fetch_add_explicit(&audit->a10_464_audits_run, 1u, memory_order_relaxed);
        if (expected_a10 != lane0_got) {
            atomic_fetch_add_explicit(&audit->a10_464_audit_errors, 1u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// STAGES 2 + 3 + 4 FUSED ON-GPU RESIDENT PIPELINE:
//   Prime-Grouped Disc Geometry (verbatim `encode_disc_layer`/`decode_disc_layer`)
//   -> Commuting CRT Modular Composition -> M1 Z/2^20 Gray-Stride Conjugacy
//   -> Bennett Reversible Compute-Copy-Uncompute + Exact Inverse Audits!
//
// Zero intermediate host transfers; materializes 28 B/p FP32 disc coordinates
// ONLY when `ST_FLAG_RETAIN_GEOMETRY` is requested for state observation!
// ============================================================================
kernel void stacked_stage234_aquarius_resident(
    device const StackedRuntimeDesc* desc [[buffer(0)]],
    constant DiscLayerParams& disc_p      [[buffer(1)]],
    device const uint* user_payload       [[buffer(2)]],
    device const uint* fib_ab_in          [[buffer(3)]],
    device const uint* pb_u_in            [[buffer(4)]],
    device const uint* m1_next_q          [[buffer(5)]],
    device float4* coords_xyz_out         [[buffer(6)]],
    device float2* coords_ring_out        [[buffer(7)]],
    device StackedElementOutput* out_buf  [[buffer(8)]],
    device StackedAuditCounters* audit    [[buffer(9)]],
    uint idx                              [[thread_position_in_grid]]
) {
    if (idx >= desc->n_elements || desc->eligibility_ok == 0u) return;

    uint fib_ab = fib_ab_in[idx];
    uint use_vessel = (desc->flags & ST_FLAG_USE_VESSEL) != 0u ? 1u : 0u;
    uint retain_geom = (desc->flags & ST_FLAG_RETAIN_GEOMETRY) != 0u ? 1u : 0u;
    uint mat_swirl = (desc->flags & ST_FLAG_MATERIALIZE_SWIRL) != 0u ? 1u : 0u;

    uint L    = desc->crt_L;
    uint Kr   = desc->crt_Kr;
    uint Kphi = desc->crt_Kphi;

    // ------------------------------------------------------------------------
    // Stage 2: Prime-grouped disc-layer FP32 geometry encode -> CRT shift -> decode
    // ------------------------------------------------------------------------
    device const uint* state_input=user_payload+desc->n_elements+idx*7u;
    DiscState st0=st_input_disc(state_input,fib_ab,L,Kr,Kphi,use_vessel);

    uint pb_u = pb_u_in[idx];
    DiscObs5D obs0 = encode_disc_layer(st0, pb_u, desc->step_u, disc_p);
    DiscState dec0 = decode_disc_layer(obs0, pb_u, desc->step_u, disc_p);

    uint disc_err = 0u;
    if (dec0.layer != st0.layer || dec0.ring != st0.ring ||
        dec0.phi != st0.phi || dec0.sec != st0.sec) {
        disc_err += 1u;
    }

    // Commuting CRT modular composition across K_crt steps in one exact modular shift
    DiscState st1;
    st1.layer = (dec0.layer + desc->eff_dz) % L;
    st1.ring  = (dec0.ring  + desc->eff_drho) % Kr;
    st1.phi   = (dec0.phi   + desc->eff_dphi) % Kphi;
    st1.sec   = use_vessel ? ((dec0.sec + desc->eff_dsec) % 12u) : 0u;

    DiscObs5D obs1 = encode_disc_layer(st1, pb_u, desc->step_u + 1u, disc_p);
    if (retain_geom != 0u) {
        // Materialize exact 5D FP32 observation coordinates when observation requires geometry
        coords_xyz_out[idx]  = float4(obs1.x_obs, obs1.y_obs, obs1.z_obs, 0.0f);
        coords_ring_out[idx] = float2(obs1.xr, obs1.yr);
    }
    DiscState dec1 = decode_disc_layer(obs1, pb_u, desc->step_u + 1u, disc_p);
    if (dec1.layer != st1.layer || dec1.ring != st1.ring ||
        dec1.phi != st1.phi || dec1.sec != st1.sec) {
        disc_err += 1u;
    }
    if (disc_err != 0u) {
        atomic_fetch_add_explicit(&audit->disc_roundtrip_errors, disc_err, memory_order_relaxed);
    }

    // ------------------------------------------------------------------------
    // Stage 3: M1 Z/2^20 Reversible Gray-Stride Conjugacy on Stage 2 decoded output
    // ------------------------------------------------------------------------
    uint g_in = (dec1.phi ^ (dec1.ring << 5u) ^ (dec1.layer << 10u) ^ fib_ab) & MASK_20;
    uint q = (grayRank(g_in) * desc->enc_mul) & MASK_20;
    uint q_next = (mat_swirl != 0u) ? m1_next_q[q] : m1_swirl_advance_fused(q);
    uint g_out = grayWord((desc->dec_mul * q_next) & MASK_20);

    // ------------------------------------------------------------------------
    // Stage 4: Bennett Reversible Compute-Copy-Uncompute + Exact Inverse Checks
    // ------------------------------------------------------------------------
    uint s_init = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    // Compute (reversible bijection F)
    uint s_comp = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    // Copy (clean output contract)
    StackedElementOutput res;
    res.gray_and_fib   = g_out | ((fib_ab & 0xFFFu) << 20u);
    res.reversible_mix = s_comp;
    res.disc_z_sec_fib = (dec1.layer & 0xFFFFFu) | ((dec1.sec & 0xFu) << 20u) | (((fib_ab >> 12u) & 0xFu) << 24u);
    res.disc_rho_phi = dec1.ring | ((dec1.phi & 0x3fffu)<<18u);
    res.disc_phi_hi_phase = (dec1.phi>>14u)|(st_phase_ccu(state_input+2u,g_out,dec1.layer,dec1.ring,audit)<<6u);
    out_buf[idx] = res;

    // Uncompute F^-1: restore s_init with 0 discarded bits & 0 retained ancilla
    uint s_restored = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) {
        atomic_fetch_add_explicit(&audit->bennett_uncompute_errors, 1u, memory_order_relaxed);
    }

    // Exact inverse M1 Gray-stride check (conjugate by -odd_stride mod 2^20)
    uint q_inv = (grayRank(g_out) * desc->inv_enc_mul) & MASK_20;
    uint q_inv_next = (mat_swirl != 0u) ? m1_next_q[q_inv] : m1_swirl_advance_fused(q_inv);
    uint g_back = grayWord((desc->inv_dec_mul * q_inv_next) & MASK_20);
    if (g_back != g_in) {
        atomic_fetch_add_explicit(&audit->m1_inverse_errors, 1u, memory_order_relaxed);
    }

    // Exact inverse CRT check
    uint z_back   = (dec1.layer + (L - desc->eff_dz)) % L;
    uint rho_back = (dec1.ring  + (Kr - desc->eff_drho)) % Kr;
    uint phi_back = (dec1.phi   + (Kphi - desc->eff_dphi)) % Kphi;
    uint sec_back = use_vessel ? ((dec1.sec + (12u - desc->eff_dsec)) % 12u) : 0u;
    if (z_back != st0.layer || rho_back != st0.ring || phi_back != st0.phi || sec_back != st0.sec) {
        atomic_fetch_add_explicit(&audit->crt_inverse_errors, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// STRONGEST NATIVE GPU COUNTERPART A: Algebraic Composed Native (Single-Pass)
// Uses O(log ticks) 2x2 Fib matrix mod 256, native uint32 CRT modular arithmetic,
// O(1) native algebraic Gray-stride endpoint, and exact Bennett copy-uncompute.
// Produces BIT-FOR-BIT IDENTICAL `StackedElementOutput` with ZERO particle/trig cost!
// ============================================================================

kernel void stacked_aquarius_fused_highline(
    device const StackedRuntimeDesc* desc [[buffer(0)]],
    constant DiscLayerParams& disc_p [[buffer(1)]],
    device const uint* user_payload [[buffer(2)]],
    device const uint* pb_u_in [[buffer(4)]],
    device float4* coords_xyz_out [[buffer(6)]],
    device float2* coords_ring_out [[buffer(7)]],
    device StackedElementOutput* out_buf [[buffer(8)]],
    device StackedAuditCounters* audit [[buffer(9)]],
    uint idx [[thread_position_in_grid]]
) {
    if(idx>=desc->n_elements || desc->eligibility_ok==0u)return;
    uint p=user_payload[idx]^desc->payload_seed, a=p&255u,b=(p>>8u)&255u;
    uint fab=((desc->fib_m00*a+desc->fib_m01*b)&255u)|(((desc->fib_m10*a+desc->fib_m11*b)&255u)<<8u);
    uint L=desc->crt_L,Kr=desc->crt_Kr,Kphi=desc->crt_Kphi;
    uint vessel=(desc->flags&ST_FLAG_USE_VESSEL)!=0u?1u:0u;
    device const uint* in=user_payload+desc->n_elements+idx*7u;
    DiscState st0=st_input_disc(in,fab,L,Kr,Kphi,vessel);
    DiscState st1;
    st1.layer=(st0.layer+desc->eff_dz)%L;
    st1.ring=(st0.ring+desc->eff_drho)%Kr;
    st1.phi=(st0.phi+desc->eff_dphi)%Kphi;
    st1.sec=vessel?((st0.sec+desc->eff_dsec)%12u):0u;
    // Exact common-spine projection. Geometry is materialized only when observed.
    if((desc->flags&ST_FLAG_RETAIN_GEOMETRY)!=0u){
        uint pb=pb_u_in[idx];
        DiscObs5D obs=encode_disc_layer(st1,pb,desc->step_u+1u,disc_p);
        coords_xyz_out[idx]=float4(obs.x_obs,obs.y_obs,obs.z_obs,0.0f);
        coords_ring_out[idx]=float2(obs.xr,obs.yr);
        DiscState recovered=decode_disc_layer(obs,pb,desc->step_u+1u,disc_p);
        if(recovered.layer!=st1.layer||recovered.ring!=st1.ring||recovered.phi!=st1.phi||recovered.sec!=st1.sec)
            atomic_fetch_add_explicit(&audit->disc_roundtrip_errors,1u,memory_order_relaxed);
    }
    uint g_in=(st1.phi^(st1.ring<<5u)^(st1.layer<<10u)^fab)&MASK_20;
    uint rank=grayRank(g_in),g_out=grayWord((rank+(desc->odd_stride&MASK_20))&MASK_20);
    uint s_init=(st0.layer^(st0.ring<<8u)^(st0.phi<<16u)^(fab<<4u))^(idx*0x9e3779b9u);
    uint s_comp=st_rotl32(s_init^g_out,7u)^0xA5A55A5Au;
    // A17 seven-stage network contracts to the exact retained target map, inputs untouched.
    uint phase=st_phase_native(in+2u,g_out,st1.layer,st1.ring);
    StackedElementOutput out;
    out.gray_and_fib=g_out|((fab&0xfffu)<<20u);out.reversible_mix=s_comp;
    out.disc_z_sec_fib=st1.layer|(st1.sec<<20u)|(((fab>>12u)&15u)<<24u);
    out.disc_rho_phi=st1.ring|((st1.phi&0x3fffu)<<18u);
    out.disc_phi_hi_phase=(st1.phi>>14u)|(phase<<6u);out_buf[idx]=out;
    // Logical inverse verification, no artificial per-tick work.
    if(grayWord((grayRank(g_out)-(desc->odd_stride&MASK_20))&MASK_20)!=g_in)
        atomic_fetch_add_explicit(&audit->m1_inverse_errors,1u,memory_order_relaxed);
    if((st1.layer+L-desc->eff_dz)%L!=st0.layer||(st1.ring+Kr-desc->eff_drho)%Kr!=st0.ring||
       (st1.phi+Kphi-desc->eff_dphi)%Kphi!=st0.phi||
       (vessel&&((st1.sec+12u-desc->eff_dsec)%12u!=st0.sec)))
        atomic_fetch_add_explicit(&audit->crt_inverse_errors,1u,memory_order_relaxed);
    if((st_rotr32(s_comp^0xA5A55A5Au,7u)^g_out)!=s_init)
        atomic_fetch_add_explicit(&audit->bennett_uncompute_errors,1u,memory_order_relaxed);
}

kernel void stacked_native_algebraic_kernel(
    device const StackedRuntimeDesc* desc [[buffer(0)]],
    device const uint* user_payload       [[buffer(1)]],
    device StackedElementOutput* out_buf  [[buffer(2)]],
    device StackedAuditCounters* audit    [[buffer(3)]],
    uint idx                              [[thread_position_in_grid]]
) {
    if (idx >= desc->n_elements || desc->eligibility_ok == 0u) return;

    uint p = user_payload[idx] ^ desc->payload_seed;
    uint a_init = p & 0xFFu;
    uint b_init = (p >> 8u) & 0xFFu;
    uint use_vessel = (desc->flags & ST_FLAG_USE_VESSEL) != 0u ? 1u : 0u;

    // Native Stage 1: O(1) algebraic 2x2 matrix mod 256
    uint a_fin = (desc->fib_m00 * a_init + desc->fib_m01 * b_init) & 0xFFu;
    uint b_fin = (desc->fib_m10 * a_init + desc->fib_m11 * b_init) & 0xFFu;
    uint fib_ab = a_fin | (b_fin << 8u);

    // Native Stage 2: direct uint32 prime-CRT modular addition
    uint L    = desc->crt_L;
    uint Kr   = desc->crt_Kr;
    uint Kphi = desc->crt_Kphi;
    device const uint* state_input=user_payload+desc->n_elements+idx*7u;
    DiscState st0=st_input_disc(state_input,fib_ab,L,Kr,Kphi,use_vessel);
    uint z0=st0.layer,rho0=st0.ring,phi0=st0.phi,sec0=st0.sec;

    uint z1   = (z0 + desc->eff_dz) % L;
    uint rho1 = (rho0 + desc->eff_drho) % Kr;
    uint phi1 = (phi0 + desc->eff_dphi) % Kphi;
    uint sec1 = use_vessel ? ((sec0 + desc->eff_dsec) % 12u) : 0u;

    // Native Stage 3: O(1) algebraic Gray-stride endpoint
    uint g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
    uint r_in = grayRank(g_in);
    uint g_out = grayWord((r_in + (desc->odd_stride & MASK_20)) & MASK_20);

    // Native Stage 4: exact Bennett compute-copy-uncompute + inverse verification
    uint s_init = (z0 ^ (rho0 << 8u) ^ (phi0 << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    uint s_comp = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;

    StackedElementOutput res;
    res.gray_and_fib   = g_out | ((fib_ab & 0xFFFu) << 20u);
    res.reversible_mix = s_comp;
    res.disc_z_sec_fib = (z1 & 0xFFFFFu) | ((sec1 & 0xFu) << 20u) | (((fib_ab >> 12u) & 0xFu) << 24u);
    res.disc_rho_phi = rho1 | ((phi1 & 0x3fffu)<<18u);
        res.disc_phi_hi_phase = (phi1>>14u)|(st_phase_native(state_input+2u,g_out,z1,rho1)<<6u);
    out_buf[idx] = res;

    uint s_restored = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) {
        atomic_fetch_add_explicit(&audit->bennett_uncompute_errors, 1u, memory_order_relaxed);
    }
    uint g_back = grayWord((grayRank(g_out) - (desc->odd_stride & MASK_20)) & MASK_20);
    if (g_back != g_in) {
        atomic_fetch_add_explicit(&audit->m1_inverse_errors, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// STRONGEST NATIVE GPU COUNTERPART B: Matched Step-by-Step Bit-Sliced Native
// Reuses recovered `fib_native_bs32` 8-bit ripple adder + native uint32 CRT +
// O(1) algebraic Gray-stride endpoint + Bennett copy-uncompute (same contract!).
// ============================================================================
kernel void stacked_native_bitsliced_kernel(
    device const StackedRuntimeDesc* desc [[buffer(0)]],
    device const uint* user_payload       [[buffer(1)]],
    device StackedElementOutput* out_buf  [[buffer(2)]],
    device StackedAuditCounters* audit    [[buffer(3)]],
    uint w                                [[thread_position_in_grid]]
) {
    if (w >= desc->word_groups_32 || desc->eligibility_ok == 0u) return;
    uint seed = desc->payload_seed;
    uint base = w * 32u;
    uint use_vessel = (desc->flags & ST_FLAG_USE_VESSEL) != 0u ? 1u : 0u;

    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
    for (uint lane = 0u; lane < 32u; ++lane) {
        uint p = user_payload[base + lane] ^ seed;
        uint av = p & 0xFFu;
        uint bv = (p >> 8u) & 0xFFu;
        uint bit = 1u << lane;
        if (av & 0x01u) a0 |= bit;
        if (av & 0x02u) a1 |= bit;
        if (av & 0x04u) a2 |= bit;
        if (av & 0x08u) a3 |= bit;
        if (av & 0x10u) a4 |= bit;
        if (av & 0x20u) a5 |= bit;
        if (av & 0x40u) a6 |= bit;
        if (av & 0x80u) a7 |= bit;
        if (bv & 0x01u) b0 |= bit;
        if (bv & 0x02u) b1 |= bit;
        if (bv & 0x04u) b2 |= bit;
        if (bv & 0x08u) b3 |= bit;
        if (bv & 0x10u) b4 |= bit;
        if (bv & 0x20u) b5 |= bit;
        if (bv & 0x40u) b6 |= bit;
        if (bv & 0x80u) b7 |= bit;
    }

    uint ticks = desc->fib_ticks;
    for (uint t = 0u; t < ticks; ++t) {
        uint s0 = a0 ^ b0; uint c1 = a0 & b0;
        uint x1 = a1 ^ b1; uint s1 = x1 ^ c1; uint c2 = (a1 & b1) | (c1 & x1);
        uint x2 = a2 ^ b2; uint s2 = x2 ^ c2; uint c3 = (a2 & b2) | (c2 & x2);
        uint x3 = a3 ^ b3; uint s3 = x3 ^ c3; uint c4 = (a3 & b3) | (c3 & x3);
        uint x4 = a4 ^ b4; uint s4 = x4 ^ c4; uint c5 = (a4 & b4) | (c4 & x4);
        uint x5 = a5 ^ b5; uint s5 = x5 ^ c5; uint c6 = (a5 & b5) | (c5 & x5);
        uint x6 = a6 ^ b6; uint s6 = x6 ^ c6; uint c7 = (a6 & b6) | (c6 & x6);
        uint s7 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = s0;
        a1 = b1; b1 = s1;
        a2 = b2; b2 = s2;
        a3 = b3; b3 = s3;
        a4 = b4; b4 = s4;
        a5 = b5; b5 = s5;
        a6 = b6; b6 = s6;
        a7 = b7; b7 = s7;
    }

    uint L = desc->crt_L, Kr = desc->crt_Kr, Kphi = desc->crt_Kphi;
    uint stride_mod = desc->odd_stride & MASK_20;
    for (uint lane = 0u; lane < 32u; ++lane) {
        uint idx = base + lane;
        uint av = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                  (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                  (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                  (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        uint bv = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                  (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                  (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                  (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        uint fib_ab = av | (bv << 8u);
        device const uint* state_input=user_payload+desc->n_elements+idx*7u;
        DiscState st0=st_input_disc(state_input,fib_ab,L,Kr,Kphi,use_vessel);
        uint z0=st0.layer,rho0=st0.ring,phi0=st0.phi,sec0=st0.sec;

        uint z1   = (z0 + desc->eff_dz) % L;
        uint rho1 = (rho0 + desc->eff_drho) % Kr;
        uint phi1 = (phi0 + desc->eff_dphi) % Kphi;
        uint sec1 = use_vessel ? ((sec0 + desc->eff_dsec) % 12u) : 0u;

        uint g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
        uint g_out = grayWord((grayRank(g_in) + stride_mod) & MASK_20);

        uint s_init = (z0 ^ (rho0 << 8u) ^ (phi0 << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
        uint s_comp = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;

        StackedElementOutput res;
        res.gray_and_fib   = g_out | ((fib_ab & 0xFFFu) << 20u);
        res.reversible_mix = s_comp;
        res.disc_z_sec_fib = (z1 & 0xFFFFFu) | ((sec1 & 0xFu) << 20u) | (((fib_ab >> 12u) & 0xFu) << 24u);
        res.disc_rho_phi = rho1 | ((phi1 & 0x3fffu)<<18u);
        res.disc_phi_hi_phase = (phi1>>14u)|(st_phase_native(state_input+2u,g_out,z1,rho1)<<6u);
        out_buf[idx] = res;

        uint s_restored = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
        if (s_restored != s_init) {
            atomic_fetch_add_explicit(&audit->bennett_uncompute_errors, 1u, memory_order_relaxed);
        }
    }
}
