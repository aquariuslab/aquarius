const _=`// ============================================================================
// Aquarius Wave 007 — WebGPU WGSL RV32IMA GPU-Private Particle Compute Kernels
// Codec Family: Pass H (v2 EFT 57.585 b/p, 5D local+ring, 1 particle/32-bit word)
//
// Standard WebGPU 1.0 WGSL (zero extensions required; <= 8 storage buffers;
// 4,004 B workgroup shared SRAM <= 16,384 B minimum; Tint uniformity compliant).
//
// Reuses exact math & architecture from:
//   - runtime/kernels/wgsl/pass_h.wgsl (ChebEntryH, EFT TwoProd+FastTwoSum, Z/12)
//   - runtime/kernels/metal/rv32_particle_metal.metal & cuda/rv32_particle_cuda.cuh
//   - runtime/fixtures/rv32-ir (aquarius.rv32ima-ir.v1: 41,667 core junctions,
//     28,699 combinational NAND gates across 148+271+84 levels, 1,621 AQ-8R latches)
//   - Theorem A13 bitsliced 32 x U_n addressed-path MUX tree over GPU-private pages
// ============================================================================

const WG_SIZE: u32 = 256u;
const RV32_RAM_BASE_U: u32 = 0x80000000u;
const RV32_UART_BASE_U: u32 = 0x10000000u;
const RV32_PAGE_WORDS_U: u32 = 1024u;
const RV32_PAGE_SHIFT_U: u32 = 10u;
const RV32_PAGE_MASK_U: u32 = 1023u;
const RV32_UNALLOC_PAGE_U: u32 = 0xFFFFFFFFu;
const RV32_CORE_SLOT_BASE: u32 = 0x70000000u;
const RV32_UART_BUF_CAP: u32 = 4096u;
const RV32_LATCH_WORDS_U: u32 = 51u;
const RV32_TG_SIG_WORDS: u32 = 1001u; // 32,032 bits >= 32,010 compacted wires (4,004 B SRAM)

const RV32_STATUS_OK: u32 = 0u;
const RV32_STATUS_POOL_EXHAUSTED: u32 = 1u;
const RV32_STATUS_RAM_OOB: u32 = 2u;
const RV32_STATUS_UART_TX_FULL: u32 = 3u;
const RV32_STATUS_SYSCON_STOP: u32 = 4u;
const RV32_STATUS_PROMPT_REACHED: u32 = 5u;

// BusyBox root shell prompt 4-byte signatures: "~ # " and "/ # "
const PROMPT_TILDE_HASH: u32 = 0x7e202320u;
const PROMPT_SLASH_HASH: u32 = 0x2f202320u;

// Pass H constants (exact match to pass_h.wgsl & particles_pass_h.cu)
const A_MIN: f32 = 0.12;
const A_MAX: f32 = 0.40;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const W_HALF: u32 = 1024u;
const SWIRL_U32_DT: u32 = 28633115u;
const TAB_PSI_U32_OFF: u32 = 4096u; // 1024 entries * 4 u32

struct Rv32GpuConfig {
    dims0: vec4<u32>,   // x=total_signals, y=total_latches, z=latch_words, w=erasure_mode
    dims1: vec4<u32>,   // x=num_levels_fetch, y=num_levels_pre, z=num_levels_post, w=pad
    mem0: vec4<u32>,    // x=ram_addr_bits, y=ram_words, z=ram_bytes, w=num_guest_pages
    mem1: vec4<u32>,    // x=pool_capacity_pages, y=core_struct_evals, z=core_relax_evals, w=evals_per_word_read
    ir_off0: vec4<u32>, // x=gates_fetch_off, y=levels_fetch_off, z=gates_pre_off, w=levels_pre_off
    ir_off1: vec4<u32>, // x=gates_post_off, y=levels_post_off, z=latches_off, w=pad
    ext0: vec4<u32>,    // x=const0, y=const1, z=phi1, w=phi2
    ext1: vec4<u32>,    // x=instr_base, y=mem_in_base, z=meip, w=pad
    bus0: vec4<u32>,    // x=need_fetch, y=mem_read_ram, z=mem_read_uart, w=mem_write_ram
    bus1: vec4<u32>,    // x=mem_write_uart, y=mem_write_syscon, z=mem_size0, w=mem_size1
    bus2: vec4<u32>,    // x=m_active, y=pc_latch_offset, z=regs_latch_offset, w=priv_latch_offset
    arch0: vec4<u32>,   // x=wfi_off, y=mstatus_mie, z=mstatus_mpie, w=mstatus_mpp
    arch1: vec4<u32>,   // x=mie_msie, y=mie_mtie, z=mie_meie, w=mtvec_base_off
    arch2: vec4<u32>,   // x=mtvec_base_width, y=mtvec_mode_off, z=mcounteren_off, w=mcounteren_width
    arch3: vec4<u32>,   // x=mcountinhibit_cy, y=mcountinhibit_ir, z=mscratch_off, w=mepc_off
    arch4: vec4<u32>,   // x=mepc_width, y=mcause_off, z=mtval_off, w=mcycle_off
    arch5: vec4<u32>,   // x=minstret_off, y=mtime_off, z=mtimecmp_off, w=msip_off
    arch6: vec4<u32>,   // x=lr_valid_off, y=lr_addr_off, z=lr_addr_width, w=pad
    bus_mem_addr: array<vec4<u32>, 8>,
    bus_mem_wdata: array<vec4<u32>, 8>,
}

struct PassHUniforms {
    poly_om_0_3: vec4<f32>,
    poly_om_4_r: vec4<f32>,      // x=poly_om[4], y=r_mid, z=inv_r_half, w=0
    scales_th_0_3: vec4<f32>,    // th {s2, s3, s5, s6}
    scales_th4_psi02: vec4<f32>, // x=th_sd0, y=psi_s2, z=psi_s3, w=psi_s5
    scales_psi34: vec4<f32>,     // x=psi_s6, y=psi_sd0, z=0, w=0
    v_xring: array<vec4<f32>, 3>,
    v_yring: array<vec4<f32>, 3>,
    params: vec4<u32>,           // x=Bp, y=Bl, z=Ks, w=use_vessel
    op_params: vec4<u32>,        // per-dispatch operation parameters
}

struct ParticleWordH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
    step: u32,
}

struct LocalParticleStateH {
    kp: u32,
    kl: u32,
    sh: u32,
    sec: u32,
}

struct LocalCoords5DH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
}

struct Rv32GpuState {
    max_instructions: u32,
    max_cycles: u32,
    stop_on_syscon: u32,
    stop_on_prompt: u32,
    reset_entry_pc: u32,
    reset_dtb_pa: u32,
    has_linux_dtb: u32,
    batch_instructions: u32,
    batch_cycles: u32,
    status_code: u32,
    fault_addr: u32,
    step_counter: u32,
    allocated_pages: u32,
    dirty_pages: u32,
    ext_meip: u32,
    uart_rx_valid: u32,
    uart_rx_byte: u32,
    uart_rx_head: u32,
    uart_rx_tail: u32,
    uart_tx_valid: u32,
    uart_tx_byte: u32,
    uart_tx_count: u32,
    syscon_written: u32,
    syscon_val: u32,
    insn_cyc_carry: u32,
    uart_tail4: u32,
    uart_nl_hist: u32,
    uart_prev_nl: u32,
    prompt_detected: u32,
    state_mutation_seq: u32,

    total_cycles_lo: u32,
    total_cycles_hi: u32,
    total_instructions_lo: u32,
    total_instructions_hi: u32,
    total_core_structural_evals_lo: u32,
    total_core_structural_evals_hi: u32,
    total_core_relax_evals_lo: u32,
    total_core_relax_evals_hi: u32,
    core_particle_encode_ops_lo: u32,
    core_particle_encode_ops_hi: u32,
    core_particle_decode_ops_lo: u32,
    core_particle_decode_ops_hi: u32,
    core_discarded_bits_lo: u32,
    core_discarded_bits_hi: u32,
    mem_total_word_reads_lo: u32,
    mem_total_word_reads_hi: u32,
    mem_total_word_writes_lo: u32,
    mem_total_word_writes_hi: u32,
    mem_total_junction_evals_lo: u32,
    mem_total_junction_evals_hi: u32,
    mem_particle_encode_ops_lo: u32,
    mem_particle_encode_ops_hi: u32,
    mem_particle_decode_ops_lo: u32,
    mem_particle_decode_ops_hi: u32,
    mem_particle_roundtrip_ops_lo: u32,
    mem_particle_roundtrip_ops_hi: u32,
    mem_discarded_bits_lo: u32,
    mem_discarded_bits_hi: u32,
    mem_retained_ancilla_bits_lo: u32,
    mem_retained_ancilla_bits_hi: u32,

    last_core_coords_0: f32,
    last_core_coords_1: f32,
    last_core_coords_2: f32,
    last_core_coords_3: f32,
    last_core_coords_4: f32,
    last_core_coords_5: f32,
    last_core_coord_len: u32,
    pad_tail: u32,
}

// Group 0: Core machine bindings (2 uniform + 7 storage = 7 storage <= 8 limit)
@group(0) @binding(0) var<uniform> cfg: Rv32GpuConfig;
@group(0) @binding(1) var<uniform> hp: PassHUniforms;
@group(0) @binding(2) var<storage, read> ir_tables: array<u32>;
@group(0) @binding(3) var<storage, read> geom_tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> core_coords: array<ParticleWordH>;
@group(0) @binding(5) var<storage, read_write> page_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> ram_pool: array<ParticleWordH>;
@group(0) @binding(7) var<storage, read_write> uart_io: array<u32>;
@group(0) @binding(8) var<storage, read_write> st: Rv32GpuState;

// Group 1: Host transfer staging buffer (total storage <= 8 limit)
@group(1) @binding(0) var<storage, read_write> transfer_buf: array<u32>;

// On-chip bit-packed signal SRAM (4,004 B) + uniform control scalars
var<workgroup> tg_sig: array<atomic<u32>, 1001>;
var<workgroup> tg_bus_addr: u32;
var<workgroup> tg_bus_size: u32;
var<workgroup> tg_done: u32;
var<workgroup> tg_abort_cycle: u32;
var<workgroup> tg_base_step: u32;

// ============================================================================
// 64-bit Counter Helpers (Exact Lo/Hi u32 Arithmetic)
// ============================================================================
fn add_u64_pair(lo: u32, hi: u32, delta: u32) -> vec2<u32> {
    let next_lo: u32 = lo + delta;
    let carry: u32 = select(0u, 1u, next_lo < lo);
    return vec2<u32>(next_lo, hi + carry);
}

fn inc_total_cycles(delta: u32) {
    let v = add_u64_pair(st.total_cycles_lo, st.total_cycles_hi, delta);
    st.total_cycles_lo = v.x; st.total_cycles_hi = v.y;
}
fn inc_total_instructions(delta: u32) {
    let v = add_u64_pair(st.total_instructions_lo, st.total_instructions_hi, delta);
    st.total_instructions_lo = v.x; st.total_instructions_hi = v.y;
}
fn inc_core_structural_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_structural_evals_lo, st.total_core_structural_evals_hi, delta);
    st.total_core_structural_evals_lo = v.x; st.total_core_structural_evals_hi = v.y;
}
fn inc_core_relax_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_relax_evals_lo, st.total_core_relax_evals_hi, delta);
    st.total_core_relax_evals_lo = v.x; st.total_core_relax_evals_hi = v.y;
}
fn inc_core_encode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_encode_ops_lo, st.core_particle_encode_ops_hi, delta);
    st.core_particle_encode_ops_lo = v.x; st.core_particle_encode_ops_hi = v.y;
}
fn inc_core_decode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_decode_ops_lo, st.core_particle_decode_ops_hi, delta);
    st.core_particle_decode_ops_lo = v.x; st.core_particle_decode_ops_hi = v.y;
}
fn inc_core_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.core_discarded_bits_lo, st.core_discarded_bits_hi, delta);
    st.core_discarded_bits_lo = v.x; st.core_discarded_bits_hi = v.y;
}
fn inc_mem_word_reads(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_reads_lo, st.mem_total_word_reads_hi, delta);
    st.mem_total_word_reads_lo = v.x; st.mem_total_word_reads_hi = v.y;
}
fn inc_mem_word_writes(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_writes_lo, st.mem_total_word_writes_hi, delta);
    st.mem_total_word_writes_lo = v.x; st.mem_total_word_writes_hi = v.y;
}
fn inc_mem_junction_evals(delta: u32) {
    let v = add_u64_pair(st.mem_total_junction_evals_lo, st.mem_total_junction_evals_hi, delta);
    st.mem_total_junction_evals_lo = v.x; st.mem_total_junction_evals_hi = v.y;
}
fn inc_mem_encode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_encode_ops_lo, st.mem_particle_encode_ops_hi, delta);
    st.mem_particle_encode_ops_lo = v.x; st.mem_particle_encode_ops_hi = v.y;
}
fn inc_mem_decode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_decode_ops_lo, st.mem_particle_decode_ops_hi, delta);
    st.mem_particle_decode_ops_lo = v.x; st.mem_particle_decode_ops_hi = v.y;
}
fn inc_mem_roundtrip_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_roundtrip_ops_lo, st.mem_particle_roundtrip_ops_hi, delta);
    st.mem_particle_roundtrip_ops_lo = v.x; st.mem_particle_roundtrip_ops_hi = v.y;
}
fn inc_mem_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.mem_discarded_bits_lo, st.mem_discarded_bits_hi, delta);
    st.mem_discarded_bits_lo = v.x; st.mem_discarded_bits_hi = v.y;
}
fn inc_mem_retained_bits(delta: u32) {
    let v = add_u64_pair(st.mem_retained_ancilla_bits_lo, st.mem_retained_ancilla_bits_hi, delta);
    st.mem_retained_ancilla_bits_lo = v.x; st.mem_retained_ancilla_bits_hi = v.y;
}

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
fn a13_mux4_bitsliced(s_mask: u32, x0: u32, x1: u32) -> u32 {
    let not_s: u32 = ~(s_mask & s_mask);
    let g0: u32 = ~(x0 & not_s);
    let g1: u32 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

fn a13_addressed_mux_tree(word_idx: u32, addr_bits: u32, sel_leaf: u32, sib_leaf: u32) -> u32 {
    let s0: bool = (word_idx & 1u) != 0u;
    let s0_mask: u32 = select(0u, 0xFFFFFFFFu, s0);
    var cur: u32 = select(
        a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf),
        a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf),
        s0
    );
    for (var lvl: u32 = 1u; lvl < addr_bits; lvl = lvl + 1u) {
        let s: bool = ((word_idx >> lvl) & 1u) != 0u;
        let s_mask: u32 = select(0u, 0xFFFFFFFFu, s);
        cur = select(
            a13_mux4_bitsliced(s_mask, cur, 0u),
            a13_mux4_bitsliced(s_mask, 0u, cur),
            s
        );
    }
    return cur;
}

// ============================================================================
// Pass H Exact EFT Codec (reused verbatim from runtime/kernels/wgsl/pass_h.wgsl)
// ============================================================================
fn rsqrt_nr(x: f32) -> f32 {
    let y: f32 = inverseSqrt(x);
    return fma(y, fma(-0.5 * x, y * y, 0.5), y);
}

fn sincos_u32_exact(t_u: u32) -> vec2<f32> {
    let q: u32 = (t_u + 0x20000000u) >> 30u;
    let oct_i: i32 = bitcast<i32>(t_u - (q << 30u));
    let r: f32 = f32(oct_i) * TAU_OVER_2_32_F;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var s_out: f32 = select(s0, c0, (q & 1u) != 0u);
    var c_out: f32 = select(c0, -s0, (q & 1u) != 0u);
    if ((q & 2u) != 0u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    return vec2<f32>(s_out, c_out);
}

fn atan2_u32_from_invnorm(y: f32, x: f32, inv_norm: f32) -> u32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mn: f32 = min(ax, ay) * inv_norm;
    let s: f32 = mn * mn;
    var r: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    r = fma(r, s, 5.347457200e+07);
    r = fma(r, s, 1.081940600e+07);
    r = fma(r, s, 3.187889800e+07);
    r = fma(r, s, 5.117748800e+07);
    r = fma(r, s, 1.139297760e+08);
    r = fma(r, s, 6.835652480e+08);
    var r_u: u32 = bitcast<u32>(i32(round(r * mn)));
    if (ay > ax) { r_u = 0x40000000u - r_u; }
    if (x < 0.0) { r_u = 0x80000000u - r_u; }
    if (y < 0.0) { r_u = 0u - r_u; }
    return r_u;
}

fn decode_vessel_sec(xr: f32, yr: f32) -> u32 {
    let ax: f32 = abs(xr);
    let ay: f32 = abs(yr);
    let q: i32 = select(0, 1, ay >= TAN15_F * ax) + select(0, 1, ay >= ax) + select(0, 1, ay >= TAN75_F * ax);
    if (xr >= 0.0) {
        if (yr >= 0.0) { return u32(q); }
        return select(u32(12 - q), 0u, q == 0);
    } else {
        return select(u32(6 + q), u32(6 - q), yr >= 0.0);
    }
}

fn eval_om_u32(z: f32) -> u32 {
    var p: f32 = hp.poly_om_0_3.x;
    p = fma(p, z, hp.poly_om_0_3.y);
    p = fma(p, z, hp.poly_om_0_3.z);
    p = fma(p, z, hp.poly_om_0_3.w);
    p = fma(p, z, hp.poly_om_4_r.x);
    return bitcast<u32>(i32(round(p)));
}

fn unpack_i16_lo(v: u32) -> f32 { return f32((bitcast<i32>(v) << 16u) >> 16u); }
fn unpack_i16_hi(v: u32) -> f32 { return f32(bitcast<i32>(v) >> 16u); }
fn unpack_i8_b2(v: u32) -> f32  { return f32((bitcast<i32>(v) << 8u) >> 24u); }
fn unpack_i8_b3(v: u32) -> f32  { return f32(bitcast<i32>(v) >> 24u); }

fn eval_cheb6_h(t_u: u32, z: f32, a_over_r: f32, is_psi: bool) -> i32 {
    let neg: bool = (t_u >> 31u) != 0u;
    let tf_u: u32 = t_u ^ bitcast<u32>(bitcast<i32>(t_u) >> 31u);
    let i0: u32 = tf_u >> 21u;
    let i1: u32 = (i0 + 1u) & (W_HALF - 1u);
    let fr: f32 = f32(tf_u & 0x1FFFFFu) * (1.0 / 2097152.0);
    let is_odd: bool = (i0 & 1u) != 0u;

    let tab_base: u32 = select(0u, TAB_PSI_U32_OFF, is_psi);
    let o0: u32 = tab_base + (i0 << 2u);
    let o1: u32 = tab_base + (i1 << 2u);
    let e0_b0: f32 = bitcast<f32>(geom_tables[o0 + 0u]);
    let e0_b1: f32 = bitcast<f32>(geom_tables[o0 + 1u]);
    let e0_q23: u32 = geom_tables[o0 + 2u];
    let e0_h4_aux: u32 = geom_tables[o0 + 3u];
    let e1_b0: f32 = bitcast<f32>(geom_tables[o1 + 0u]);
    let e1_b1: f32 = bitcast<f32>(geom_tables[o1 + 1u]);
    let e1_q23: u32 = geom_tables[o1 + 2u];
    let e1_h4_aux: u32 = geom_tables[o1 + 3u];

    let s2: f32  = select(hp.scales_th_0_3.x, hp.scales_th4_psi02.y, is_psi);
    let s3: f32  = select(hp.scales_th_0_3.y, hp.scales_th4_psi02.z, is_psi);
    let s5: f32  = select(hp.scales_th_0_3.z, hp.scales_th4_psi02.w, is_psi);
    let s6: f32  = select(hp.scales_th_0_3.w, hp.scales_psi34.x,     is_psi);
    let sd0: f32 = select(hp.scales_th4_psi02.x, hp.scales_psi34.y,  is_psi);

    let b5: f32  = unpack_i8_b2(select(e0_h4_aux, e1_h4_aux, is_odd)) * s5;
    let b6: f32  = unpack_i8_b3(select(e0_h4_aux, e1_h4_aux, is_odd)) * s6;
    let d20: f32 = unpack_i8_b2(select(e1_h4_aux, e0_h4_aux, is_odd)) * sd0;

    let q2_0: f32 = unpack_i16_lo(e0_q23);
    let q2_1: f32 = unpack_i16_lo(e1_q23);
    let q3_0: f32 = unpack_i16_hi(e0_q23);
    let q3_1: f32 = unpack_i16_hi(e1_q23);
    let h4_0: f32 = unpack2x16float(e0_h4_aux).x;
    let h4_1: f32 = unpack2x16float(e1_h4_aux).x;

    let c0: f32 = fma(fr * (fr - 1.0), d20, fma(fr, e1_b0 - e0_b0, e0_b0));
    let c1: f32 = fma(fr, e1_b1 - e0_b1, e0_b1);
    let c2: f32 = fma(fr, q2_1 - q2_0, q2_0) * s2;
    let c3: f32 = fma(fr, q3_1 - q3_0, q3_0) * s3;
    let c4: f32 = fma(fr, h4_1 - h4_0, h4_0) * 65536.0;

    let two_z: f32 = 2.0 * z;
    let r5: f32 = fma(two_z, b6, b5);
    let r4: f32 = fma(two_z, r5, c4 - b6);
    let r3: f32 = fma(two_z, r4, c3 - r5);
    let r2: f32 = fma(two_z, r3, c2 - r4);
    let r1: f32 = fma(two_z, r2, c1 - r3);
    let val: f32 = fma(z, r1, c0 - r2) * a_over_r;
    return i32(round(select(val, -val, neg)));
}

fn encode_pass_h(ps: LocalParticleStateH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalCoords5DH {
    let bp: u32 = hp.params.x;
    let bl: u32 = hp.params.y;
    let ks: u32 = hp.params.z;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);

    let a_val: f32 = fma(f32(ps.sh), da, A_MIN);
    let oma: f32 = 0.5 - a_val;
    let inv_r_w: f32 = inverseSqrt(oma);
    let z_w: f32 = (oma * inv_r_w - hp.poly_om_4_r.y) * hp.poly_om_4_r.z;
    let om_u: u32 = eval_om_u32(z_w);

    let psi_u: u32 = pb_u + step_u * om_u + (ps.kp << (32u - bp));
    let lam_u: u32 = lb_u + step_u * SWIRL_U32_DT + (ps.kl << (32u - bl));
    let th_u: u32 = psi_u + bitcast<u32>(eval_cheb6_h(psi_u, z_w, a_val * inv_r_w, false));

    let sc_th: vec2<f32> = sincos_u32_exact(th_u);
    let sc_lm: vec2<f32> = sincos_u32_exact(lam_u);

    let p_hi: f32 = -a_val * sc_th.y;
    let p_lo: f32 = fma(-a_val, sc_th.y, -p_hi);
    let u_hi: f32 = 0.5 + p_hi;
    let u_lo: f32 = ((0.5 - u_hi) + p_hi) + p_lo;

    let rsu: f32 = rsqrt_nr(u_hi);
    let su_hi: f32 = u_hi * rsu;
    let su_lo: f32 = 0.5 * rsu * (fma(-su_hi, su_hi, u_hi) + u_lo);

    let xv: f32 = fma(su_hi, sc_lm.x, su_lo * sc_lm.x);
    let yv: f32 = fma(su_hi, sc_lm.y, su_lo * sc_lm.y);
    let zv: f32 = (a_val * sc_th.x) * rsu;

    var xr: f32 = 0.0;
    var yr: f32 = 0.0;
    if (hp.params.w != 0u) {
        xr = hp.v_xring[ps.sec >> 2u][ps.sec & 3u];
        yr = hp.v_yring[ps.sec >> 2u][ps.sec & 3u];
    }
    return LocalCoords5DH(xv, yv, zv, xr, yr);
}

fn decode_pass_h(c: LocalCoords5DH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalParticleStateH {
    let bp: u32 = hp.params.x;
    let bl: u32 = hp.params.y;
    let ks: u32 = hp.params.z;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);
    let inv_da: f32 = f32(ks - 1u) / (A_MAX - A_MIN);
    let neg_amin_inv_da: f32 = -A_MIN * inv_da;
    let p_shift: u32 = 32u - bp;
    let l_shift: u32 = 32u - bl;
    let p_half: u32 = 1u << (31u - bp);
    let l_half: u32 = 1u << (31u - bl);

    let px_hi: f32 = c.xv * c.xv;
    let px_lo: f32 = fma(c.xv, c.xv, -px_hi);
    let py_hi: f32 = c.yv * c.yv;
    let py_lo: f32 = fma(c.yv, c.yv, -py_hi);
    let mx_p: f32 = max(px_hi, py_hi);
    let mn_p: f32 = min(px_hi, py_hi);
    let s_u: f32 = mx_p + mn_p;
    let u_lo_r: f32 = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    let du_hi: f32 = 0.5 - s_u;
    let du_lo: f32 = ((0.5 - du_hi) - s_u) - u_lo_r;
    let d_hi: f32 = du_hi + du_lo;
    let d_lo: f32 = du_lo - (d_hi - du_hi);

    let u_r: f32 = s_u + u_lo_r;
    let zv2: f32 = c.zv * c.zv;
    let a2: f32 = fma(d_hi, d_hi, fma(2.0 * d_hi, d_lo, fma(u_lo_r, zv2, s_u * zv2)));

    let inv_r: f32 = rsqrt_nr(u_r);
    let inv_a: f32 = rsqrt_nr(a2);

    let y_th: f32 = c.zv * (u_r * inv_r);
    let a_m0: f32 = a2 * inv_a;
    let a_meas: f32 = fma(0.5 * inv_a, fma(-a_m0, a_m0, a2), a_m0);

    let sh_i: i32 = clamp(i32(round(fma(a_meas, inv_da, neg_amin_inv_da))), 0, i32(ks) - 1);
    let sh_rec: u32 = u32(sh_i);

    let lam_m_u: u32 = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    let kl_rec: u32 = ((lam_m_u - (lb_u + step_u * SWIRL_U32_DT) + l_half) >> l_shift) & ((1u << bl) - 1u);

    let th_m_u: u32 = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    let a_rec: f32 = fma(f32(sh_rec), da, A_MIN);
    let oma_r: f32 = 0.5 - a_rec;
    let inv_r_r: f32 = inverseSqrt(oma_r);
    let z_r: f32 = (oma_r * inv_r_r - hp.poly_om_4_r.y) * hp.poly_om_4_r.z;
    let psi_m_u: u32 = th_m_u + bitcast<u32>(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true));
    let om_u_r: u32 = eval_om_u32(z_r);
    let kp_rec: u32 = ((psi_m_u - (pb_u + step_u * om_u_r) + p_half) >> p_shift) & ((1u << bp) - 1u);

    let sec_rec: u32 = select(0u, decode_vessel_sec(c.xr, c.yr), hp.params.w != 0u);
    return LocalParticleStateH(kp_rec, kl_rec, sh_rec, sec_rec);
}

fn rv32_encode_word_h(word32: u32, slot_index: u32, step: u32) -> ParticleWordH {
    let s1: u32 = slot_index + 1u;
    let pb_u: u32 = s1 * 2654435761u;
    let lb_u: u32 = s1 * 2246822519u;
    let ps = LocalParticleStateH(word32 & 0xFFFFu, (word32 >> 16u) & 0xFFFFu, 0u, 0u);
    let c = encode_pass_h(ps, pb_u, lb_u, (step % 900u) + 1u);
    return ParticleWordH(c.xv, c.yv, c.zv, c.xr, c.yr, step);
}

fn rv32_decode_word_h(pw: ParticleWordH, slot_index: u32) -> u32 {
    let s1: u32 = slot_index + 1u;
    let pb_u: u32 = s1 * 2654435761u;
    let lb_u: u32 = s1 * 2246822519u;
    let c = LocalCoords5DH(pw.xv, pw.yv, pw.zv, pw.xr, pw.yr);
    let rec = decode_pass_h(c, pb_u, lb_u, (pw.step % 900u) + 1u);
    return (rec.kp & 0xFFFFu) | ((rec.kl & 0xFFFFu) << 16u);
}

// ============================================================================
// Bit-Packed On-Chip Signal SRAM Helpers
// ============================================================================
fn tg_get(w: u32) -> u32 {
    return (atomicLoad(&tg_sig[w >> 5u]) >> (w & 31u)) & 1u;
}

fn tg_set(w: u32, v: u32) {
    let mask: u32 = 1u << (w & 31u);
    if (v != 0u) {
        atomicOr(&tg_sig[w >> 5u], mask);
    } else {
        atomicAnd(&tg_sig[w >> 5u], ~mask);
    }
}

fn read_bus_addr_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let wire: u32 = cfg.bus_mem_addr[i >> 2u][i & 3u];
        v = v | (tg_get(wire) << i);
    }
    return v;
}

fn read_bus_wdata_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let wire: u32 = cfg.bus_mem_wdata[i >> 2u][i & 3u];
        v = v | (tg_get(wire) << i);
    }
    return v;
}

fn read_latch_bits_u32_tg(offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    let latches_off: u32 = cfg.ir_off1.z;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let q_wire: u32 = ir_tables[latches_off + (offset + i) * 2u] & 0xFFFFu;
        v = v | (tg_get(q_wire) << i);
    }
    return v;
}

fn write_ext_u32_tg(base_wire: u32, val: u32) {
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        tg_set(base_wire + i, (val >> i) & 1u);
    }
}

fn eval_levelized_phase_tg(gates_off: u32, levels_off: u32, num_levels: u32, tid: u32) {
    for (var lv: u32 = 0u; lv < num_levels; lv = lv + 1u) {
        let lidx: u32 = levels_off + lv * 2u;
        let base: u32 = ir_tables[lidx];
        let cnt: u32  = ir_tables[lidx + 1u];
        for (var k: u32 = tid; k < cnt; k = k + WG_SIZE) {
            let gidx: u32 = gates_off + (base + k) * 2u;
            let w0: u32 = ir_tables[gidx];
            let dst: u32 = w0 & 0xFFFFu;
            let a: u32   = w0 >> 16u;
            let b: u32   = ir_tables[gidx + 1u] & 0xFFFFu;
            let val: u32 = (tg_get(a) & tg_get(b)) ^ 1u;
            tg_set(dst, val);
        }
        workgroupBarrier();
    }
}

// Exact 4-phase x 3-pass AQ-8R master-slave latch relaxation (all 1,621 latches in parallel)
fn settle_all_latches_4phase_tg(tid: u32) {
    let total_latches: u32 = cfg.dims0.y;
    let latches_off: u32 = cfg.ir_off1.z;

    // Snapshot d_in, q, qb before any writeback so latch-to-latch wiring can never alias
    var d_arr: array<u32, 7>;
    var q_arr: array<u32, 7>;
    var qb_arr: array<u32, 7>;
    var qw_arr: array<u32, 7>;
    var qbw_arr: array<u32, 7>;
    var count_local: u32 = 0u;

    for (var li: u32 = tid; li < total_latches; li = li + WG_SIZE) {
        let lidx: u32 = latches_off + li * 2u;
        let w0: u32 = ir_tables[lidx];
        let w1: u32 = ir_tables[lidx + 1u];
        let q_wire: u32  = w0 & 0xFFFFu;
        let qb_wire: u32 = w0 >> 16u;
        let din_wire: u32 = w1 & 0xFFFFu;
        d_arr[count_local]   = tg_get(din_wire);
        q_arr[count_local]   = tg_get(q_wire);
        qb_arr[count_local]  = tg_get(qb_wire);
        qw_arr[count_local]  = q_wire;
        qbw_arr[count_local] = qb_wire;
        count_local = count_local + 1u;
    }
    workgroupBarrier();

    for (var idx: u32 = 0u; idx < count_local; idx = idx + 1u) {
        let d_in: u32 = d_arr[idx];
        var q: u32    = q_arr[idx];
        var qb: u32   = qb_arr[idx];
        var sm: u32   = 1u;
        var rm: u32   = 1u;
        var qm: u32   = q;
        var qmb: u32  = qb;
        var ss: u32   = 1u;
        var rs: u32   = 1u;

        // Phase 1: (phi1=1, phi2=0) x 3 passes
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm  = (d_in & 1u) ^ 1u;
            rm  = (sm   & 1u) ^ 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 2: (phi1=0, phi2=0) x 3 passes
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 3: (phi1=0, phi2=1) x 3 passes
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = (qm   & 1u)  ^ 1u;
            rs  = (ss   & 1u)  ^ 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }
        // Phase 4: (phi1=0, phi2=0) x 3 passes
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }

        tg_set(qw_arr[idx], q);
        tg_set(qbw_arr[idx], qb);
    }
    if (tid == 0u) {
        tg_set(cfg.ext0.z, 0u);
        tg_set(cfg.ext0.w, 0u);
    }
    workgroupBarrier();
}

// ============================================================================
// GPU-Private Particle Memory Read / Write Primitives (Pass H)
// ============================================================================
fn gpu_read_leaf_h(widx: u32) -> u32 {
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        let pw = rv32_encode_word_h(0u, widx, step);
        let dec: u32 = rv32_decode_word_h(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        inc_mem_roundtrip_ops(1u);
        return dec;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    var pw: ParticleWordH = ram_pool[pool_idx];
    if (pw.step == 0u) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        pw = rv32_encode_word_h(0u, widx, step);
        ram_pool[pool_idx] = pw;
        let dec: u32 = rv32_decode_word_h(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        return dec;
    }
    let dec: u32 = rv32_decode_word_h(pw, widx);
    inc_mem_decode_ops(1u);
    return dec;
}

fn gpu_a13_read_word_h(word_idx: u32) -> u32 {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    let sel_leaf: u32 = gpu_read_leaf_h(w);
    let sib_leaf: u32 = gpu_read_leaf_h(w ^ 1u);
    let out: u32 = a13_addressed_mux_tree(w, cfg.mem0.x, sel_leaf, sib_leaf);
    inc_mem_word_reads(1u);
    inc_mem_junction_evals(cfg.mem1.w);
    return out;
}

fn gpu_load_bytes_h(ofs: u32, size: u32) -> u32 {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let w0: u32 = gpu_a13_read_word_h(widx);
    var val: u32 = 0u;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        let w1: u32 = gpu_a13_read_word_h(widx + 1u);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) { return val & 0xFFu; }
    if (size == 2u) { return val & 0xFFFFu; }
    return val;
}

fn gpu_write_word_masked_h(word_idx: u32, val: u32, byte_mask: u32) -> bool {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    var bit_mask: u32 = 0u;
    var bits_written: u32 = 0u;
    if ((byte_mask & 1u) != 0u) { bit_mask = bit_mask | 0x000000FFu; bits_written = bits_written + 8u; }
    if ((byte_mask & 2u) != 0u) { bit_mask = bit_mask | 0x0000FF00u; bits_written = bits_written + 8u; }
    if ((byte_mask & 4u) != 0u) { bit_mask = bit_mask | 0x00FF0000u; bits_written = bits_written + 8u; }
    if ((byte_mask & 8u) != 0u) { bit_mask = bit_mask | 0xFF000000u; bits_written = bits_written + 8u; }
    if (bit_mask == 0u) { return true; }

    let pidx: u32 = w >> RV32_PAGE_SHIFT_U;
    var phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U && st.allocated_pages >= cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + (w << 2u);
        return false;
    }

    var prev_word: u32 = 0u;
    if (bit_mask != 0xFFFFFFFFu || cfg.dims0.w != 0u) {
        prev_word = gpu_read_leaf_h(w);
    }

    if (phys_page == RV32_UNALLOC_PAGE_U) {
        phys_page = st.allocated_pages;
        st.allocated_pages = phys_page + 1u;
        page_meta[pidx] = phys_page;
        let pbase: u32 = phys_page << RV32_PAGE_SHIFT_U;
        for (var k: u32 = 0u; k < RV32_PAGE_WORDS_U; k = k + 1u) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    let next_word: u32 = (prev_word & ~bit_mask) | (val & bit_mask);
    let step: u32 = st.step_counter;
    st.step_counter = step + 1u;
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_h(next_word, w, step);
    inc_mem_encode_ops(1u);

    let dirty_idx: u32 = cfg.mem0.w + pidx;
    if (page_meta[dirty_idx] == 0u) {
        page_meta[dirty_idx] = 1u;
        st.dirty_pages = st.dirty_pages + 1u;
    }
    if (cfg.dims0.w == 0u) {
        inc_mem_discarded_bits(bits_written);
    } else {
        inc_mem_retained_bits(bits_written);
    }
    inc_mem_word_writes(1u);
    inc_mem_junction_evals(bits_written);
    return true;
}

// Transactional store: pre-checks pool page capacity for misaligned 2-word stores
fn gpu_store_bytes_h(ofs: u32, size: u32, val: u32) -> bool {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let raw_mask: u32 = select(select(0xFu, 0x3u, size == 2u), 0x1u, size == 1u);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_h(widx, val << (lane * 8u), raw_mask << lane);
    }
    // Pre-check capacity for both pages before mutating either word
    let p0: u32 = (widx & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    let p1: u32 = ((widx + 1u) & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    var needed: u32 = 0u;
    if (page_meta[p0] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (p1 != p0 && page_meta[p1] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (st.allocated_pages + needed > cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let mask0: u32 = (raw_mask << lane) & 0xFu;
    let mask1: u32 = (raw_mask >> (4u - lane)) & 0xFu;
    if (!gpu_write_word_masked_h(widx, val << (lane * 8u), mask0)) { return false; }
    return gpu_write_word_masked_h(widx + 1u, val >> ((4u - lane) * 8u), mask1);
}

// ============================================================================
// GPU-Private Page Table, Pool Clear, Bulk Load, Byte Read/Write Kernels
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_init_page_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let num_pages: u32 = cfg.mem0.w;
    if (idx < num_pages) {
        page_meta[idx] = RV32_UNALLOC_PAGE_U;
        page_meta[num_pages + idx] = 0u;
    }
}

// hp.op_params.x = start_word, hp.op_params.y = word_count
@compute @workgroup_size(256)
fn rv32_wgsl_clear_pool_steps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx < hp.op_params.y) {
        ram_pool[hp.op_params.x + idx].step = 0u;
    }
}

// hp.op_params.x = page_count, hp.op_params.y = mark_dirty; transfer_buf[0..count-1] = guest_page_list
@compute @workgroup_size(1)
fn rv32_wgsl_alloc_pages() {
    let count: u32 = hp.op_params.x;
    let mark_dirty: u32 = hp.op_params.y;
    let num_pages: u32 = cfg.mem0.w;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pidx: u32 = transfer_buf[i];
        if (pidx >= num_pages) { continue; }
        if (page_meta[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st.allocated_pages >= cfg.mem1.x) {
                st.status_code = RV32_STATUS_POOL_EXHAUSTED;
                return;
            }
            page_meta[pidx] = st.allocated_pages;
            st.allocated_pages = st.allocated_pages + 1u;
        }
        if (mark_dirty != 0u && page_meta[num_pages + pidx] == 0u) {
            page_meta[num_pages + pidx] = 1u;
            st.dirty_pages = st.dirty_pages + 1u;
        }
    }
}

// hp.op_params = (base_word_idx, num_words, base_step, 0); transfer_buf = src_words
@compute @workgroup_size(256)
fn rv32_wgsl_bulk_encode_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= hp.op_params.y) { return; }
    let w: u32 = transfer_buf[idx];
    let widx: u32 = hp.op_params.x + idx;
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) { return; }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        let step: u32 = hp.op_params.z + idx;
        ram_pool[pool_idx] = rv32_encode_word_h(w, widx, step);
    }
}

// hp.op_params = (base_ofs, byte_len, 0, 0); transfer_buf = packed little-endian bytes (u32[])
@compute @workgroup_size(1)
fn rv32_wgsl_write_bytes() {
    let base_ofs: u32 = hp.op_params.x;
    let byte_len: u32 = hp.op_params.y;
    st.status_code = RV32_STATUS_OK;
    var i: u32 = 0u;
    while (i < byte_len && ((base_ofs + i) & 3u) != 0u) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_h(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
    while (i + 4u <= byte_len) {
        let b0: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        let i1: u32 = i + 1u;
        let b1: u32 = (transfer_buf[i1 >> 2u] >> ((i1 & 3u) * 8u)) & 0xFFu;
        let i2: u32 = i + 2u;
        let b2: u32 = (transfer_buf[i2 >> 2u] >> ((i2 & 3u) * 8u)) & 0xFFu;
        let i3: u32 = i + 3u;
        let b3: u32 = (transfer_buf[i3 >> 2u] >> ((i3 & 3u) * 8u)) & 0xFFu;
        let w: u32 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        if (!gpu_store_bytes_h(base_ofs + i, 4u, w)) { return; }
        i = i + 4u;
    }
    while (i < byte_len) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_h(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
}

// Non-mutating read of arbitrary word range [base_word, base_word + num_words) into transfer_buf
// hp.op_params = (base_word, num_words, 0, 0)
@compute @workgroup_size(256)
fn rv32_wgsl_read_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= hp.op_params.y) { return; }
    let widx: u32 = hp.op_params.x + idx;
    if (widx >= cfg.mem0.y) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordH = ram_pool[pool_idx];
    transfer_buf[idx] = select(rv32_decode_word_h(pw, widx), 0u, pw.step == 0u);
}

// ============================================================================
// GPU Cold Reset Kernel (Pass H)
// ============================================================================
fn build_reset_latch_word(w: u32) -> u32 {
    var bits: u32 = 0u;
    let base_li: u32 = w * 32u;
    let count: u32 = min(32u, cfg.dims0.y - base_li);
    let latches_off: u32 = cfg.ir_off1.z;
    let pc_off: u32 = cfg.bus2.y;
    let a0_off: u32 = cfg.bus2.z + 10u * 32u;
    let a1_off: u32 = cfg.bus2.z + 11u * 32u;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let li: u32 = base_li + k;
        let init_val: u32 = (ir_tables[latches_off + li * 2u + 1u] >> 16u) & 1u;
        var b: u32 = init_val;
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st.reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st.has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st.reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) { bits = bits | (1u << k); }
    }
    return bits;
}

@compute @workgroup_size(256)
fn rv32_wgsl_reset_cold(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    if (tid == 0u) {
        st.ext_meip = 0u;
        st.uart_rx_valid = 0u;
        st.uart_rx_byte = 0u;
        st.uart_rx_head = 0u;
        st.uart_rx_tail = 0u;
        st.uart_tx_valid = 0u;
        st.uart_tx_byte = 0u;
        st.uart_tx_count = 0u;
        st.syscon_written = 0u;
        st.syscon_val = 0u;
        st.insn_cyc_carry = 0u;
        st.uart_tail4 = 0u;
        st.uart_nl_hist = 0u;
        st.uart_prev_nl = 1u;
        st.prompt_detected = 0u;
        st.state_mutation_seq = st.state_mutation_seq + 1u;

        st.total_cycles_lo = 0u; st.total_cycles_hi = 0u;
        st.total_instructions_lo = 0u; st.total_instructions_hi = 0u;
        st.total_core_structural_evals_lo = 0u; st.total_core_structural_evals_hi = 0u;
        st.total_core_relax_evals_lo = 0u; st.total_core_relax_evals_hi = 0u;
        st.core_particle_encode_ops_lo = 0u; st.core_particle_encode_ops_hi = 0u;
        st.core_particle_decode_ops_lo = 0u; st.core_particle_decode_ops_hi = 0u;
        st.core_discarded_bits_lo = 0u; st.core_discarded_bits_hi = 0u;
        st.mem_total_word_reads_lo = 0u; st.mem_total_word_reads_hi = 0u;
        st.mem_total_word_writes_lo = 0u; st.mem_total_word_writes_hi = 0u;
        st.mem_total_junction_evals_lo = 0u; st.mem_total_junction_evals_hi = 0u;
        st.mem_particle_encode_ops_lo = 0u; st.mem_particle_encode_ops_hi = 0u;
        st.mem_particle_decode_ops_lo = 0u; st.mem_particle_decode_ops_hi = 0u;
        st.mem_particle_roundtrip_ops_lo = 0u; st.mem_particle_roundtrip_ops_hi = 0u;
        st.mem_discarded_bits_lo = 0u; st.mem_discarded_bits_hi = 0u;
        st.mem_retained_ancilla_bits_lo = 0u; st.mem_retained_ancilla_bits_hi = 0u;
        st.status_code = RV32_STATUS_OK;
        if (st.step_counter == 0u) { st.step_counter = 1u; }
        tg_base_step = st.step_counter;
    }
    workgroupBarrier();

    let base_step: u32 = tg_base_step;
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let bits: u32 = build_reset_latch_word(w);
        let pw = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        core_coords[w] = pw;
        let _ver: u32 = rv32_decode_word_h(pw, RV32_CORE_SLOT_BASE + w);
    }
    storageBarrier();
    workgroupBarrier();

    if (tid == 0u) {
        st.step_counter = base_step + latch_words;
        inc_core_encode_ops(latch_words);
        inc_core_decode_ops(latch_words);
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.xv;
        st.last_core_coords_1 = s0.yv;
        st.last_core_coords_2 = s0.zv;
        st.last_core_coords_3 = s0.xr;
        st.last_core_coords_4 = s0.yr;
        st.last_core_coords_5 = 0.0;
        st.last_core_coord_len = 5u;
    }
}

// ============================================================================
// FUSED SINGLE-WORKGROUP MULTI-INSTRUCTION WEBGPU EXECUTION KERNEL (PASS H)
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_step_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;

    for (var i: u32 = tid; i < RV32_TG_SIG_WORDS; i = i + WG_SIZE) {
        atomicStore(&tg_sig[i], 0u);
    }
    if (tid == 0u) {
        st.batch_instructions = 0u;
        st.batch_cycles = 0u;
        st.status_code = RV32_STATUS_OK;
        tg_done = 0u;
        tg_abort_cycle = 0u;
    }
    workgroupBarrier();

    let max_insns: u32 = st.max_instructions;
    let max_cycs: u32 = st.max_cycles;
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;
    let latches_off: u32 = cfg.ir_off1.z;

    loop {
        if (tid == 0u) {
            if (st.batch_instructions >= max_insns || st.batch_cycles >= max_cycs || st.status_code != RV32_STATUS_OK) {
                tg_done = 1u;
            } else {
                if (st.insn_cyc_carry == 0u) {
                    st.uart_tx_valid = 0u;
                    st.syscon_written = 0u;
                }
                if (st.uart_rx_valid == 0u && st.uart_rx_head != st.uart_rx_tail) {
                    st.uart_rx_byte = uart_io[st.uart_rx_head % RV32_UART_BUF_CAP] & 0xFFu;
                    st.uart_rx_head = st.uart_rx_head + 1u;
                    st.uart_rx_valid = 1u;
                }
                tg_set(cfg.ext0.x, 0u);
                tg_set(cfg.ext0.y, 1u);
                tg_set(cfg.ext0.z, 0u);
                tg_set(cfg.ext0.w, 0u);
                tg_set(cfg.ext1.z, st.ext_meip & 1u);
                tg_abort_cycle = 0u;
            }
        }
        if (workgroupUniformLoad(&tg_done) != 0u) { break; }

        // 1. Parallel decode of 51 authoritative GPU-private core latch particles -> tg_sig
        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            let bits: u32 = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w);
            let base_li: u32 = w * 32u;
            let count: u32 = min(32u, total_latches - base_li);
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let q: u32 = (bits >> k) & 1u;
                let w0: u32 = ir_tables[latches_off + (base_li + k) * 2u];
                tg_set(w0 & 0xFFFFu, q);
                tg_set(w0 >> 16u, 1u - q);
            }
        }
        if (tid == 0u) {
            inc_core_decode_ops(latch_words);
        }
        workgroupBarrier();

        // 2. Phase 1: levelized comb_fetch (148 levels in on-chip SRAM)
        eval_levelized_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.dims1.x, tid);

        if (tid == 0u) {
            if (tg_get(cfg.bus0.x) != 0u) {
                let pc: u32 = read_latch_bits_u32_tg(cfg.bus2.y, 32u);
                let ir_word: u32 = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u);
                write_ext_u32_tg(cfg.ext1.x, ir_word);
            }
        }
        workgroupBarrier();

        // 3. Phase 2: levelized comb_pre (271 levels in on-chip SRAM)
        eval_levelized_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.dims1.y, tid);

        if (tid == 0u) {
            let addr: u32 = read_bus_addr_tg();
            let sz_code: u32 = tg_get(cfg.bus1.z) | (tg_get(cfg.bus1.w) << 1u);
            let size: u32 = select(select(4u, 2u, sz_code == 1u), 1u, sz_code == 0u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            var mem_val: u32 = 0u;
            if (tg_get(cfg.bus0.y) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size);
            } else if (tg_get(cfg.bus0.z) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st.uart_rx_valid != 0u) {
                        mem_val = st.uart_rx_byte;
                        st.uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | select(0u, 1u, st.uart_rx_valid != 0u);
                }
            }
            write_ext_u32_tg(cfg.ext1.y, mem_val);
        }
        workgroupBarrier();

        // 4. Phase 3: levelized comb_post (84 levels in on-chip SRAM)
        eval_levelized_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.dims1.z, tid);

        if (tid == 0u) {
            if (tg_get(cfg.bus0.w) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                let ok: bool = gpu_store_bytes_h(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata);
                if (!ok && st.status_code == RV32_STATUS_POOL_EXHAUSTED) {
                    // Transactional abort BEFORE latch commit so host can grow pool & retry instruction cleanly
                    tg_abort_cycle = 1u;
                }
            } else if (tg_get(cfg.bus1.x) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                let ch: u32 = wdata & 0xFFu;
                st.uart_tx_valid = 1u;
                st.uart_tx_byte = ch;
                if (st.uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_io[RV32_UART_BUF_CAP + st.uart_tx_count] = ch;
                    st.uart_tx_count = st.uart_tx_count + 1u;
                    if (ch != 0u) {
                        let nl_hist: u32 = ((st.uart_nl_hist << 1u) | st.uart_prev_nl) & 0xFu;
                        let t4: u32 = (st.uart_tail4 << 8u) | ch;
                        st.uart_nl_hist = nl_hist;
                        st.uart_prev_nl = select(0u, 1u, ch == 10u || ch == 13u);
                        st.uart_tail4 = t4;
                        if (st.prompt_detected == 0u &&
                            ((nl_hist >> 3u) & 1u) != 0u &&
                            (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st.prompt_detected = 1u;
                        }
                    }
                } else {
                    st.status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (tg_get(cfg.bus1.y) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                st.syscon_written = 1u;
                st.syscon_val = wdata;
            }
            tg_base_step = st.step_counter;
        }
        if (workgroupUniformLoad(&tg_abort_cycle) != 0u) { break; }

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation
        settle_all_latches_4phase_tg(tid);

        // 6. Parallel re-encode of settled latch Q bits -> 51 GPU-private Pass H coordinates
        let base_step: u32 = tg_base_step;
        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            var bits: u32 = 0u;
            let base_li: u32 = w * 32u;
            let count: u32 = min(32u, total_latches - base_li);
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let q_wire: u32 = ir_tables[latches_off + (base_li + k) * 2u] & 0xFFFFu;
                if (tg_get(q_wire) != 0u) {
                    bits = bits | (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        }
        storageBarrier();
        workgroupBarrier();

        // 7. Update exact 64-bit counters & prompt/syscon stop triggers
        if (tid == 0u) {
            st.step_counter = base_step + latch_words;
            inc_core_encode_ops(latch_words);
            inc_core_discarded_bits(total_latches);
            inc_total_cycles(1u);
            st.batch_cycles = st.batch_cycles + 1u;
            inc_core_structural_evals(cfg.mem1.y);
            inc_core_relax_evals(cfg.mem1.z);
            st.state_mutation_seq = st.state_mutation_seq + 1u;

            st.insn_cyc_carry = st.insn_cyc_carry + 1u;
            let retired: bool = (tg_get(cfg.bus2.x) == 0u) || (st.insn_cyc_carry >= 64u);
            if (retired) {
                st.insn_cyc_carry = 0u;
                inc_total_instructions(1u);
                st.batch_instructions = st.batch_instructions + 1u;
                if (st.status_code == RV32_STATUS_OK) {
                    if (st.stop_on_syscon != 0u && st.syscon_written != 0u) {
                        st.status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st.stop_on_prompt != 0u && st.prompt_detected != 0u) {
                        st.status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.xv;
        st.last_core_coords_1 = s0.yv;
        st.last_core_coords_2 = s0.zv;
        st.last_core_coords_3 = s0.xr;
        st.last_core_coords_4 = s0.yr;
        st.last_core_coords_5 = 0.0;
        st.last_core_coord_len = 5u;
    }
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS (PASS H)
// ============================================================================
var<private> priv_words: array<u32, 51>;

fn extract_bits_priv(bit_offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        if (((priv_words[li >> 5u] >> (li & 31u)) & 1u) != 0u) {
            v = v | (1u << i);
        }
    }
    return v;
}

@compute @workgroup_size(1)
fn rv32_wgsl_export_snapshot() {
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = 0u; w < latch_words; w = w + 1u) {
        let dec: u32 = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w);
        priv_words[w] = dec;
        transfer_buf[62u + w] = dec;
    }
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        transfer_buf[r] = extract_bits_priv(cfg.bus2.z + r * 32u, 32u);
    }
    transfer_buf[32u] = extract_bits_priv(cfg.bus2.y, 32u);
    transfer_buf[33u] = extract_bits_priv(cfg.bus2.w, 1u);
    transfer_buf[34u] = extract_bits_priv(cfg.arch0.x, 1u);
    transfer_buf[35u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch0.y, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch0.z, 1u) != 0u) |
        select(0u, 3u << 11u, extract_bits_priv(cfg.arch0.w, 1u) != 0u);
    transfer_buf[36u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch1.x, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch1.y, 1u) != 0u) |
        select(0u, 1u << 11u, extract_bits_priv(cfg.arch1.z, 1u) != 0u);
    transfer_buf[37u] =
        (extract_bits_priv(cfg.arch1.w, cfg.arch2.x) << 2u) |
        extract_bits_priv(cfg.arch2.y, 1u);
    transfer_buf[38u] = extract_bits_priv(cfg.arch2.z, cfg.arch2.w);
    transfer_buf[39u] =
        select(0u, 1u, extract_bits_priv(cfg.arch3.x, 1u) != 0u) |
        select(0u, 4u, extract_bits_priv(cfg.arch3.y, 1u) != 0u);
    transfer_buf[40u] = extract_bits_priv(cfg.arch3.z, 32u);
    transfer_buf[41u] = extract_bits_priv(cfg.arch3.w, cfg.arch4.x) << 2u;
    transfer_buf[42u] = extract_bits_priv(cfg.arch4.y, 32u);
    transfer_buf[43u] = extract_bits_priv(cfg.arch4.z, 32u);
    transfer_buf[44u] = extract_bits_priv(cfg.arch4.w, 32u);
    transfer_buf[45u] = extract_bits_priv(cfg.arch4.w + 32u, 32u);
    transfer_buf[46u] = extract_bits_priv(cfg.arch5.x, 32u);
    transfer_buf[47u] = extract_bits_priv(cfg.arch5.x + 32u, 32u);
    transfer_buf[48u] = extract_bits_priv(cfg.arch5.y, 32u);
    transfer_buf[49u] = extract_bits_priv(cfg.arch5.y + 32u, 32u);
    transfer_buf[50u] = extract_bits_priv(cfg.arch5.z, 32u);
    transfer_buf[51u] = extract_bits_priv(cfg.arch5.z + 32u, 32u);
    transfer_buf[52u] = extract_bits_priv(cfg.arch5.w, 1u);
    transfer_buf[53u] = extract_bits_priv(cfg.arch6.x, 1u);
    transfer_buf[54u] = extract_bits_priv(cfg.arch6.y, cfg.arch6.z) << 2u;
    transfer_buf[55u] = st.ext_meip;
    transfer_buf[56u] = st.uart_rx_valid;
    transfer_buf[57u] = st.uart_rx_byte;
    transfer_buf[58u] = st.uart_tx_valid;
    transfer_buf[59u] = st.uart_tx_byte;
    transfer_buf[60u] = st.syscon_val;
    transfer_buf[61u] = st.syscon_written;
}

@compute @workgroup_size(256)
fn rv32_wgsl_export_ram(@builtin(global_invocation_id) gid: vec3<u32>) {
    let widx: u32 = gid.x;
    if (widx >= cfg.mem0.y) { return; }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[widx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordH = ram_pool[pool_idx];
    transfer_buf[widx] = select(rv32_decode_word_h(pw, widx), 0u, pw.step == 0u);
}
`,e=`// ============================================================================
// Aquarius Wave 007 — WebGPU WGSL RV32IMA GPU-Private Particle Compute Kernels
// Codec Family: Pass D (16 b/p, 2 x 3D world-frame particles/32-bit word, 28 B/word)
//
// Standard WebGPU 1.0 WGSL (zero extensions required; <= 8 storage buffers;
// 4,004 B workgroup shared SRAM <= 16,384 B minimum; Tint uniformity compliant).
//
// Reuses exact math & architecture from:
//   - runtime/kernels/metal/pass_d.metal & cuda/particles_compute_fused.cu
//   - runtime/kernels/metal/rv32_particle_metal.metal & cuda/rv32_particle_cuda.cuh
//   - runtime/fixtures/rv32-ir (aquarius.rv32ima-ir.v1)
// ============================================================================

const WG_SIZE: u32 = 256u;
const RV32_RAM_BASE_U: u32 = 0x80000000u;
const RV32_UART_BASE_U: u32 = 0x10000000u;
const RV32_PAGE_WORDS_U: u32 = 1024u;
const RV32_PAGE_SHIFT_U: u32 = 10u;
const RV32_PAGE_MASK_U: u32 = 1023u;
const RV32_UNALLOC_PAGE_U: u32 = 0xFFFFFFFFu;
const RV32_CORE_SLOT_BASE: u32 = 0x70000000u;
const RV32_UART_BUF_CAP: u32 = 4096u;
const RV32_LATCH_WORDS_U: u32 = 51u;
const RV32_TG_SIG_WORDS: u32 = 1001u;

const RV32_STATUS_OK: u32 = 0u;
const RV32_STATUS_POOL_EXHAUSTED: u32 = 1u;
const RV32_STATUS_RAM_OOB: u32 = 2u;
const RV32_STATUS_UART_TX_FULL: u32 = 3u;
const RV32_STATUS_SYSCON_STOP: u32 = 4u;
const RV32_STATUS_PROMPT_REACHED: u32 = 5u;

const PROMPT_TILDE_HASH: u32 = 0x7e202320u;
const PROMPT_SLASH_HASH: u32 = 0x2f202320u;

// Pass D exact geometric constants (matching pass_d.metal & browserGeometryCodec.ts)
const TAU_F: f32 = 6.28318530717958647692;
const PI_F: f32 = 3.14159265358979323846;
const HALF_PI_F: f32 = 1.57079632679489661923;
const INV_TAU_F: f32 = 0.15915494309189533577;
const R_VESSEL_F: f32 = 1.60;
const INV_R_VESSEL2_F: f32 = 0.390625; // 1.0 / (1.6 * 1.6)
const H_VESSEL_F: f32 = 0.96;
const SWIRL_TURN_DT_F: f32 = 0.006666666666666667; // ((PI/6) * ((1/30)*2.4)) / (2*PI) = 1/150
const TABLE_W: u32 = 2048u;
const INV_TAU_TAB_F: f32 = 325.94932345220167; // INV_TAU_F * 2048.0

struct Rv32GpuConfig {
    dims0: vec4<u32>,
    dims1: vec4<u32>,
    mem0: vec4<u32>,
    mem1: vec4<u32>,
    ir_off0: vec4<u32>,
    ir_off1: vec4<u32>,
    ext0: vec4<u32>,
    ext1: vec4<u32>,
    bus0: vec4<u32>,
    bus1: vec4<u32>,
    bus2: vec4<u32>,
    arch0: vec4<u32>,
    arch1: vec4<u32>,
    arch2: vec4<u32>,
    arch3: vec4<u32>,
    arch4: vec4<u32>,
    arch5: vec4<u32>,
    arch6: vec4<u32>,
    bus_mem_addr: array<vec4<u32>, 8>,
    bus_mem_wdata: array<vec4<u32>, 8>,
}

struct PassDUniforms {
    shell0: vec4<f32>,    // x=aVal, y=invA, z=half_invA, w=invH_invA
    vessel0: vec4<f32>,   // x=om_tdt, y=cn, z=snp, w=x_ring
    vessel1: vec4<f32>,   // x=y_ring, y=0, z=0, w=0
    table_offs: vec4<u32>,// x=tab_th_off, y=tab_psi_off, z=sig_psi_off, w=sig_lam_off
    op_params: vec4<u32>, // per-dispatch operation parameters
}

struct ParticleWordD {
    x0: f32,
    y0: f32,
    z0: f32,
    x1: f32,
    y1: f32,
    z1: f32,
    step: u32,
}

struct Rv32GpuState {
    max_instructions: u32,
    max_cycles: u32,
    stop_on_syscon: u32,
    stop_on_prompt: u32,
    reset_entry_pc: u32,
    reset_dtb_pa: u32,
    has_linux_dtb: u32,
    batch_instructions: u32,
    batch_cycles: u32,
    status_code: u32,
    fault_addr: u32,
    step_counter: u32,
    allocated_pages: u32,
    dirty_pages: u32,
    ext_meip: u32,
    uart_rx_valid: u32,
    uart_rx_byte: u32,
    uart_rx_head: u32,
    uart_rx_tail: u32,
    uart_tx_valid: u32,
    uart_tx_byte: u32,
    uart_tx_count: u32,
    syscon_written: u32,
    syscon_val: u32,
    insn_cyc_carry: u32,
    uart_tail4: u32,
    uart_nl_hist: u32,
    uart_prev_nl: u32,
    prompt_detected: u32,
    state_mutation_seq: u32,

    total_cycles_lo: u32,
    total_cycles_hi: u32,
    total_instructions_lo: u32,
    total_instructions_hi: u32,
    total_core_structural_evals_lo: u32,
    total_core_structural_evals_hi: u32,
    total_core_relax_evals_lo: u32,
    total_core_relax_evals_hi: u32,
    core_particle_encode_ops_lo: u32,
    core_particle_encode_ops_hi: u32,
    core_particle_decode_ops_lo: u32,
    core_particle_decode_ops_hi: u32,
    core_discarded_bits_lo: u32,
    core_discarded_bits_hi: u32,
    mem_total_word_reads_lo: u32,
    mem_total_word_reads_hi: u32,
    mem_total_word_writes_lo: u32,
    mem_total_word_writes_hi: u32,
    mem_total_junction_evals_lo: u32,
    mem_total_junction_evals_hi: u32,
    mem_particle_encode_ops_lo: u32,
    mem_particle_encode_ops_hi: u32,
    mem_particle_decode_ops_lo: u32,
    mem_particle_decode_ops_hi: u32,
    mem_particle_roundtrip_ops_lo: u32,
    mem_particle_roundtrip_ops_hi: u32,
    mem_discarded_bits_lo: u32,
    mem_discarded_bits_hi: u32,
    mem_retained_ancilla_bits_lo: u32,
    mem_retained_ancilla_bits_hi: u32,

    last_core_coords_0: f32,
    last_core_coords_1: f32,
    last_core_coords_2: f32,
    last_core_coords_3: f32,
    last_core_coords_4: f32,
    last_core_coords_5: f32,
    last_core_coord_len: u32,
    pad_tail: u32,
}

@group(0) @binding(0) var<uniform> cfg: Rv32GpuConfig;
@group(0) @binding(1) var<uniform> dc: PassDUniforms;
@group(0) @binding(2) var<storage, read> ir_tables: array<u32>;
@group(0) @binding(3) var<storage, read> geom_tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> core_coords: array<ParticleWordD>;
@group(0) @binding(5) var<storage, read_write> page_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> ram_pool: array<ParticleWordD>;
@group(0) @binding(7) var<storage, read_write> uart_io: array<u32>;
@group(0) @binding(8) var<storage, read_write> st: Rv32GpuState;

@group(1) @binding(0) var<storage, read_write> transfer_buf: array<u32>;

var<workgroup> tg_sig: array<atomic<u32>, 1001>;
var<workgroup> tg_bus_addr: u32;
var<workgroup> tg_bus_size: u32;
var<workgroup> tg_done: u32;
var<workgroup> tg_abort_cycle: u32;
var<workgroup> tg_base_step: u32;

// ============================================================================
// 64-bit Counter Helpers
// ============================================================================
fn add_u64_pair(lo: u32, hi: u32, delta: u32) -> vec2<u32> {
    let next_lo: u32 = lo + delta;
    let carry: u32 = select(0u, 1u, next_lo < lo);
    return vec2<u32>(next_lo, hi + carry);
}

fn inc_total_cycles(delta: u32) {
    let v = add_u64_pair(st.total_cycles_lo, st.total_cycles_hi, delta);
    st.total_cycles_lo = v.x; st.total_cycles_hi = v.y;
}
fn inc_total_instructions(delta: u32) {
    let v = add_u64_pair(st.total_instructions_lo, st.total_instructions_hi, delta);
    st.total_instructions_lo = v.x; st.total_instructions_hi = v.y;
}
fn inc_core_structural_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_structural_evals_lo, st.total_core_structural_evals_hi, delta);
    st.total_core_structural_evals_lo = v.x; st.total_core_structural_evals_hi = v.y;
}
fn inc_core_relax_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_relax_evals_lo, st.total_core_relax_evals_hi, delta);
    st.total_core_relax_evals_lo = v.x; st.total_core_relax_evals_hi = v.y;
}
fn inc_core_encode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_encode_ops_lo, st.core_particle_encode_ops_hi, delta);
    st.core_particle_encode_ops_lo = v.x; st.core_particle_encode_ops_hi = v.y;
}
fn inc_core_decode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_decode_ops_lo, st.core_particle_decode_ops_hi, delta);
    st.core_particle_decode_ops_lo = v.x; st.core_particle_decode_ops_hi = v.y;
}
fn inc_core_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.core_discarded_bits_lo, st.core_discarded_bits_hi, delta);
    st.core_discarded_bits_lo = v.x; st.core_discarded_bits_hi = v.y;
}
fn inc_mem_word_reads(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_reads_lo, st.mem_total_word_reads_hi, delta);
    st.mem_total_word_reads_lo = v.x; st.mem_total_word_reads_hi = v.y;
}
fn inc_mem_word_writes(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_writes_lo, st.mem_total_word_writes_hi, delta);
    st.mem_total_word_writes_lo = v.x; st.mem_total_word_writes_hi = v.y;
}
fn inc_mem_junction_evals(delta: u32) {
    let v = add_u64_pair(st.mem_total_junction_evals_lo, st.mem_total_junction_evals_hi, delta);
    st.mem_total_junction_evals_lo = v.x; st.mem_total_junction_evals_hi = v.y;
}
fn inc_mem_encode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_encode_ops_lo, st.mem_particle_encode_ops_hi, delta);
    st.mem_particle_encode_ops_lo = v.x; st.mem_particle_encode_ops_hi = v.y;
}
fn inc_mem_decode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_decode_ops_lo, st.mem_particle_decode_ops_hi, delta);
    st.mem_particle_decode_ops_lo = v.x; st.mem_particle_decode_ops_hi = v.y;
}
fn inc_mem_roundtrip_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_roundtrip_ops_lo, st.mem_particle_roundtrip_ops_hi, delta);
    st.mem_particle_roundtrip_ops_lo = v.x; st.mem_particle_roundtrip_ops_hi = v.y;
}
fn inc_mem_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.mem_discarded_bits_lo, st.mem_discarded_bits_hi, delta);
    st.mem_discarded_bits_lo = v.x; st.mem_discarded_bits_hi = v.y;
}
fn inc_mem_retained_bits(delta: u32) {
    let v = add_u64_pair(st.mem_retained_ancilla_bits_lo, st.mem_retained_ancilla_bits_hi, delta);
    st.mem_retained_ancilla_bits_lo = v.x; st.mem_retained_ancilla_bits_hi = v.y;
}

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
fn a13_mux4_bitsliced(s_mask: u32, x0: u32, x1: u32) -> u32 {
    let not_s: u32 = ~(s_mask & s_mask);
    let g0: u32 = ~(x0 & not_s);
    let g1: u32 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

fn a13_addressed_mux_tree(word_idx: u32, addr_bits: u32, sel_leaf: u32, sib_leaf: u32) -> u32 {
    let s0: bool = (word_idx & 1u) != 0u;
    let s0_mask: u32 = select(0u, 0xFFFFFFFFu, s0);
    var cur: u32 = select(
        a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf),
        a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf),
        s0
    );
    for (var lvl: u32 = 1u; lvl < addr_bits; lvl = lvl + 1u) {
        let s: bool = ((word_idx >> lvl) & 1u) != 0u;
        let s_mask: u32 = select(0u, 0xFFFFFFFFu, s);
        cur = select(
            a13_mux4_bitsliced(s_mask, cur, 0u),
            a13_mux4_bitsliced(s_mask, 0u, cur),
            s
        );
    }
    return cur;
}

// ============================================================================
// Pass D Exact 16 b/p Codec (reused verbatim from pass_d.metal & browserGeometryCodec.ts)
// ============================================================================
fn lookup_f2_turns(tab_off: u32, turns: f32) -> f32 {
    let u: f32 = turns * f32(TABLE_W);
    let fl: f32 = floor(u);
    let i0: u32 = bitcast<u32>(i32(fl)) & (TABLE_W - 1u);
    let frac: f32 = u - fl;
    let idx: u32 = tab_off + (i0 << 1u);
    let px: f32 = bitcast<f32>(geom_tables[idx]);
    let py: f32 = bitcast<f32>(geom_tables[idx + 1u]);
    return fma(frac, py, px);
}

fn atan2_fast_pos(y: f32, x: f32) -> f32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mx: f32 = max(ax, ay);
    let mn: f32 = min(ax, ay);
    let a: f32 = mn / mx;
    let s: f32 = a * a;
    var r: f32 = fma(0.0208351, s, -0.0851330);
    r = fma(r, s, 0.1801410);
    r = fma(r, s, -0.3302995);
    r = fma(r, s, 0.9998660);
    r = r * a;
    if (ay > ax) { r = HALF_PI_F - r; }
    if (x < 0.0) { r = PI_F - r; }
    if (y < 0.0) { r = TAU_F - r; }
    return r;
}

fn encode_pass_d_16(word_in: u32, pb_t: f32, lb_t: f32, om_t: f32, sw_t: f32) -> vec3<f32> {
    let kp: u32 = word_in & 255u;
    let kl: u32 = (word_in >> 8u) & 255u;
    let psi_t: f32 = fma(f32(kp), 1.0 / 256.0, pb_t) + om_t;
    let theta: f32 = lookup_f2_turns(dc.table_offs.x, psi_t);
    let sn: f32 = sin(theta);
    let cs: f32 = cos(theta);
    let u: f32 = max(fma(-dc.shell0.x, cs, 0.5), 1e-6);
    let rsu: f32 = inverseSqrt(u);
    let su: f32 = u * rsu;
    let w: f32 = (dc.shell0.x * sn) * rsu;

    var lam_t: f32 = fma(f32(kl), 1.0 / 256.0, lb_t) + sw_t;
    lam_t = lam_t - floor(lam_t);
    let lam_rad: f32 = lam_t * TAU_F;
    let snl: f32 = sin(lam_rad);
    let csl: f32 = cos(lam_rad);

    let suR: f32 = su * R_VESSEL_F;
    let xl: f32 = suR * snl;
    let yl: f32 = suR * csl;
    let zl: f32 = w * H_VESSEL_F;
    let xw: f32 = fma(xl, dc.vessel0.y, fma(-yl, dc.vessel0.z, dc.vessel0.w));
    let yw: f32 = fma(xl, dc.vessel0.z, fma(yl, dc.vessel0.y, dc.vessel1.x));
    return vec3<f32>(xw, yw, zl);
}

fn decode_pass_d_16(pos: vec3<f32>, pb_t: f32, lb_t: f32, om_t: f32, sw_t: f32) -> u32 {
    let dx: f32 = pos.x - dc.vessel0.w;
    let dy: f32 = pos.y - dc.vessel1.x;
    let xl_r: f32 = fma(dx, dc.vessel0.y, dy * dc.vessel0.z);
    let yl_r: f32 = fma(-dx, dc.vessel0.z, dy * dc.vessel0.y);

    let lam_m_t: f32 = atan2_fast_pos(xl_r, yl_r) * INV_TAU_F;
    let tl: f32 = lam_m_t - (lb_t + sw_t);
    let frac_l: f32 = tl - floor(tl);
    var kl_rec: i32 = i32(round(frac_l * 256.0));
    if (kl_rec >= 256) { kl_rec = 0; }

    let u_r: f32 = fma(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    let u_rc: f32 = max(u_r, 1e-6);
    let su_r: f32 = u_rc * inverseSqrt(u_rc);
    let cos_th: f32 = fma(-u_r, dc.shell0.y, dc.shell0.z);
    let sin_th: f32 = (pos.z * su_r) * dc.shell0.w;
    let th_meas: f32 = atan2_fast_pos(sin_th, cos_th);

    let u_p: f32 = th_meas * INV_TAU_TAB_F;
    let fl_p: f32 = floor(u_p);
    let j0: u32 = bitcast<u32>(i32(fl_p)) & (TABLE_W - 1u);
    let p_idx: u32 = dc.table_offs.y + (j0 << 1u);
    let ppx: f32 = bitcast<f32>(geom_tables[p_idx]);
    let ppy: f32 = bitcast<f32>(geom_tables[p_idx + 1u]);
    let psi_m_t: f32 = fma(u_p - fl_p, ppy, ppx);

    let tp: f32 = psi_m_t - (pb_t + om_t);
    let frac_p: f32 = tp - floor(tp);
    var kp_rec: i32 = i32(round(frac_p * 256.0));
    if (kp_rec >= 256) { kp_rec = 0; }

    return u32(kp_rec) | (u32(kl_rec) << 8u);
}

fn rv32_encode_word_d(word32: u32, slot_index: u32, step: u32) -> ParticleWordD {
    let sf: f32 = f32((step % 900u) + 1u);
    var om_t: f32 = sf * dc.vessel0.x; om_t = om_t - floor(om_t);
    var sw_t: f32 = sf * SWIRL_TURN_DT_F; sw_t = sw_t - floor(sw_t);
    let s0: u32 = (slot_index * 2u) % 200u;
    let s1: u32 = (slot_index * 2u + 1u) % 200u;
    let pb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s0]);
    let lb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s0]);
    let pb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s1]);
    let lb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s1]);
    let p0 = encode_pass_d_16(word32 & 0xFFFFu, pb0, lb0, om_t, sw_t);
    let p1 = encode_pass_d_16(word32 >> 16u, pb1, lb1, om_t, sw_t);
    return ParticleWordD(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, step);
}

fn rv32_decode_word_d(pw: ParticleWordD, slot_index: u32) -> u32 {
    let sf: f32 = f32((pw.step % 900u) + 1u);
    var om_t: f32 = sf * dc.vessel0.x; om_t = om_t - floor(om_t);
    var sw_t: f32 = sf * SWIRL_TURN_DT_F; sw_t = sw_t - floor(sw_t);
    let s0: u32 = (slot_index * 2u) % 200u;
    let s1: u32 = (slot_index * 2u + 1u) % 200u;
    let pb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s0]);
    let lb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s0]);
    let pb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s1]);
    let lb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s1]);
    let lo: u32 = decode_pass_d_16(vec3<f32>(pw.x0, pw.y0, pw.z0), pb0, lb0, om_t, sw_t);
    let hi: u32 = decode_pass_d_16(vec3<f32>(pw.x1, pw.y1, pw.z1), pb1, lb1, om_t, sw_t);
    return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u);
}

// ============================================================================
// Bit-Packed On-Chip Signal SRAM Helpers
// ============================================================================
fn tg_get(w: u32) -> u32 {
    return (atomicLoad(&tg_sig[w >> 5u]) >> (w & 31u)) & 1u;
}

fn tg_set(w: u32, v: u32) {
    let mask: u32 = 1u << (w & 31u);
    if (v != 0u) {
        atomicOr(&tg_sig[w >> 5u], mask);
    } else {
        atomicAnd(&tg_sig[w >> 5u], ~mask);
    }
}

fn read_bus_addr_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let wire: u32 = cfg.bus_mem_addr[i >> 2u][i & 3u];
        v = v | (tg_get(wire) << i);
    }
    return v;
}

fn read_bus_wdata_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let wire: u32 = cfg.bus_mem_wdata[i >> 2u][i & 3u];
        v = v | (tg_get(wire) << i);
    }
    return v;
}

fn read_latch_bits_u32_tg(offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    let latches_off: u32 = cfg.ir_off1.z;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let q_wire: u32 = ir_tables[latches_off + (offset + i) * 2u] & 0xFFFFu;
        v = v | (tg_get(q_wire) << i);
    }
    return v;
}

fn write_ext_u32_tg(base_wire: u32, val: u32) {
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        tg_set(base_wire + i, (val >> i) & 1u);
    }
}

fn eval_levelized_phase_tg(gates_off: u32, levels_off: u32, num_levels: u32, tid: u32) {
    for (var lv: u32 = 0u; lv < num_levels; lv = lv + 1u) {
        let lidx: u32 = levels_off + lv * 2u;
        let base: u32 = ir_tables[lidx];
        let cnt: u32  = ir_tables[lidx + 1u];
        for (var k: u32 = tid; k < cnt; k = k + WG_SIZE) {
            let gidx: u32 = gates_off + (base + k) * 2u;
            let w0: u32 = ir_tables[gidx];
            let dst: u32 = w0 & 0xFFFFu;
            let a: u32   = w0 >> 16u;
            let b: u32   = ir_tables[gidx + 1u] & 0xFFFFu;
            let val: u32 = (tg_get(a) & tg_get(b)) ^ 1u;
            tg_set(dst, val);
        }
        workgroupBarrier();
    }
}

fn settle_all_latches_4phase_tg(tid: u32) {
    let total_latches: u32 = cfg.dims0.y;
    let latches_off: u32 = cfg.ir_off1.z;

    var d_arr: array<u32, 7>;
    var q_arr: array<u32, 7>;
    var qb_arr: array<u32, 7>;
    var qw_arr: array<u32, 7>;
    var qbw_arr: array<u32, 7>;
    var count_local: u32 = 0u;

    for (var li: u32 = tid; li < total_latches; li = li + WG_SIZE) {
        let lidx: u32 = latches_off + li * 2u;
        let w0: u32 = ir_tables[lidx];
        let w1: u32 = ir_tables[lidx + 1u];
        let q_wire: u32  = w0 & 0xFFFFu;
        let qb_wire: u32 = w0 >> 16u;
        let din_wire: u32 = w1 & 0xFFFFu;
        d_arr[count_local]   = tg_get(din_wire);
        q_arr[count_local]   = tg_get(q_wire);
        qb_arr[count_local]  = tg_get(qb_wire);
        qw_arr[count_local]  = q_wire;
        qbw_arr[count_local] = qb_wire;
        count_local = count_local + 1u;
    }
    workgroupBarrier();

    for (var idx: u32 = 0u; idx < count_local; idx = idx + 1u) {
        let d_in: u32 = d_arr[idx];
        var q: u32    = q_arr[idx];
        var qb: u32   = qb_arr[idx];
        var sm: u32   = 1u;
        var rm: u32   = 1u;
        var qm: u32   = q;
        var qmb: u32  = qb;
        var ss: u32   = 1u;
        var rs: u32   = 1u;

        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm = (d_in & 1u) ^ 1u; rm = (sm & 1u) ^ 1u;
            qm = (sm & qmb) ^ 1u;  qmb = (rm & qm) ^ 1u;
            ss = 1u; rs = 1u;
            q = (ss & qb) ^ 1u; qb = (rs & q) ^ 1u;
        }
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm = 1u; rm = 1u;
            qm = (sm & qmb) ^ 1u;  qmb = (rm & qm) ^ 1u;
            ss = 1u; rs = 1u;
            q = (ss & qb) ^ 1u; qb = (rs & q) ^ 1u;
        }
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm = 1u; rm = 1u;
            qm = (sm & qmb) ^ 1u;  qmb = (rm & qm) ^ 1u;
            ss = (qm & 1u) ^ 1u; rs = (ss & 1u) ^ 1u;
            q = (ss & qb) ^ 1u; qb = (rs & q) ^ 1u;
        }
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            sm = 1u; rm = 1u;
            qm = (sm & qmb) ^ 1u;  qmb = (rm & qm) ^ 1u;
            ss = 1u; rs = 1u;
            q = (ss & qb) ^ 1u; qb = (rs & q) ^ 1u;
        }

        tg_set(qw_arr[idx], q);
        tg_set(qbw_arr[idx], qb);
    }
    if (tid == 0u) {
        tg_set(cfg.ext0.z, 0u);
        tg_set(cfg.ext0.w, 0u);
    }
    workgroupBarrier();
}

// ============================================================================
// GPU-Private Particle Memory Read / Write Primitives (Pass D)
// ============================================================================
fn gpu_read_leaf_d(widx: u32) -> u32 {
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        let pw = rv32_encode_word_d(0u, widx, step);
        let dec: u32 = rv32_decode_word_d(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        inc_mem_roundtrip_ops(1u);
        return dec;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    var pw: ParticleWordD = ram_pool[pool_idx];
    if (pw.step == 0u) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        pw = rv32_encode_word_d(0u, widx, step);
        ram_pool[pool_idx] = pw;
        let dec: u32 = rv32_decode_word_d(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        return dec;
    }
    let dec: u32 = rv32_decode_word_d(pw, widx);
    inc_mem_decode_ops(1u);
    return dec;
}

fn gpu_a13_read_word_d(word_idx: u32) -> u32 {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    let sel_leaf: u32 = gpu_read_leaf_d(w);
    let sib_leaf: u32 = gpu_read_leaf_d(w ^ 1u);
    let out: u32 = a13_addressed_mux_tree(w, cfg.mem0.x, sel_leaf, sib_leaf);
    inc_mem_word_reads(1u);
    inc_mem_junction_evals(cfg.mem1.w);
    return out;
}

fn gpu_load_bytes_d(ofs: u32, size: u32) -> u32 {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let w0: u32 = gpu_a13_read_word_d(widx);
    var val: u32 = 0u;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        let w1: u32 = gpu_a13_read_word_d(widx + 1u);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) { return val & 0xFFu; }
    if (size == 2u) { return val & 0xFFFFu; }
    return val;
}

fn gpu_write_word_masked_d(word_idx: u32, val: u32, byte_mask: u32) -> bool {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    var bit_mask: u32 = 0u;
    var bits_written: u32 = 0u;
    if ((byte_mask & 1u) != 0u) { bit_mask = bit_mask | 0x000000FFu; bits_written = bits_written + 8u; }
    if ((byte_mask & 2u) != 0u) { bit_mask = bit_mask | 0x0000FF00u; bits_written = bits_written + 8u; }
    if ((byte_mask & 4u) != 0u) { bit_mask = bit_mask | 0x00FF0000u; bits_written = bits_written + 8u; }
    if ((byte_mask & 8u) != 0u) { bit_mask = bit_mask | 0xFF000000u; bits_written = bits_written + 8u; }
    if (bit_mask == 0u) { return true; }

    let pidx: u32 = w >> RV32_PAGE_SHIFT_U;
    var phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U && st.allocated_pages >= cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + (w << 2u);
        return false;
    }

    var prev_word: u32 = 0u;
    if (bit_mask != 0xFFFFFFFFu || cfg.dims0.w != 0u) {
        prev_word = gpu_read_leaf_d(w);
    }

    if (phys_page == RV32_UNALLOC_PAGE_U) {
        phys_page = st.allocated_pages;
        st.allocated_pages = phys_page + 1u;
        page_meta[pidx] = phys_page;
        let pbase: u32 = phys_page << RV32_PAGE_SHIFT_U;
        for (var k: u32 = 0u; k < RV32_PAGE_WORDS_U; k = k + 1u) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    let next_word: u32 = (prev_word & ~bit_mask) | (val & bit_mask);
    let step: u32 = st.step_counter;
    st.step_counter = step + 1u;
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_d(next_word, w, step);
    inc_mem_encode_ops(1u);

    let dirty_idx: u32 = cfg.mem0.w + pidx;
    if (page_meta[dirty_idx] == 0u) {
        page_meta[dirty_idx] = 1u;
        st.dirty_pages = st.dirty_pages + 1u;
    }
    if (cfg.dims0.w == 0u) {
        inc_mem_discarded_bits(bits_written);
    } else {
        inc_mem_retained_bits(bits_written);
    }
    inc_mem_word_writes(1u);
    inc_mem_junction_evals(bits_written);
    return true;
}

fn gpu_store_bytes_d(ofs: u32, size: u32, val: u32) -> bool {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let raw_mask: u32 = select(select(0xFu, 0x3u, size == 2u), 0x1u, size == 1u);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_d(widx, val << (lane * 8u), raw_mask << lane);
    }
    let p0: u32 = (widx & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    let p1: u32 = ((widx + 1u) & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    var needed: u32 = 0u;
    if (page_meta[p0] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (p1 != p0 && page_meta[p1] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (st.allocated_pages + needed > cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let mask0: u32 = (raw_mask << lane) & 0xFu;
    let mask1: u32 = (raw_mask >> (4u - lane)) & 0xFu;
    if (!gpu_write_word_masked_d(widx, val << (lane * 8u), mask0)) { return false; }
    return gpu_write_word_masked_d(widx + 1u, val >> ((4u - lane) * 8u), mask1);
}

// ============================================================================
// Auxiliary & Reset Kernels (Pass D)
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_init_page_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let num_pages: u32 = cfg.mem0.w;
    if (idx < num_pages) {
        page_meta[idx] = RV32_UNALLOC_PAGE_U;
        page_meta[num_pages + idx] = 0u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_clear_pool_steps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx < dc.op_params.y) {
        ram_pool[dc.op_params.x + idx].step = 0u;
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_alloc_pages() {
    let count: u32 = dc.op_params.x;
    let mark_dirty: u32 = dc.op_params.y;
    let num_pages: u32 = cfg.mem0.w;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pidx: u32 = transfer_buf[i];
        if (pidx >= num_pages) { continue; }
        if (page_meta[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st.allocated_pages >= cfg.mem1.x) {
                st.status_code = RV32_STATUS_POOL_EXHAUSTED;
                return;
            }
            page_meta[pidx] = st.allocated_pages;
            st.allocated_pages = st.allocated_pages + 1u;
        }
        if (mark_dirty != 0u && page_meta[num_pages + pidx] == 0u) {
            page_meta[num_pages + pidx] = 1u;
            st.dirty_pages = st.dirty_pages + 1u;
        }
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_bulk_encode_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= dc.op_params.y) { return; }
    let w: u32 = transfer_buf[idx];
    let widx: u32 = dc.op_params.x + idx;
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) { return; }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        let step: u32 = dc.op_params.z + idx;
        ram_pool[pool_idx] = rv32_encode_word_d(w, widx, step);
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_write_bytes() {
    let base_ofs: u32 = dc.op_params.x;
    let byte_len: u32 = dc.op_params.y;
    st.status_code = RV32_STATUS_OK;
    var i: u32 = 0u;
    while (i < byte_len && ((base_ofs + i) & 3u) != 0u) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_d(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
    while (i + 4u <= byte_len) {
        let b0: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        let i1: u32 = i + 1u;
        let b1: u32 = (transfer_buf[i1 >> 2u] >> ((i1 & 3u) * 8u)) & 0xFFu;
        let i2: u32 = i + 2u;
        let b2: u32 = (transfer_buf[i2 >> 2u] >> ((i2 & 3u) * 8u)) & 0xFFu;
        let i3: u32 = i + 3u;
        let b3: u32 = (transfer_buf[i3 >> 2u] >> ((i3 & 3u) * 8u)) & 0xFFu;
        let w: u32 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        if (!gpu_store_bytes_d(base_ofs + i, 4u, w)) { return; }
        i = i + 4u;
    }
    while (i < byte_len) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_d(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_read_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= dc.op_params.y) { return; }
    let widx: u32 = dc.op_params.x + idx;
    if (widx >= cfg.mem0.y) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordD = ram_pool[pool_idx];
    transfer_buf[idx] = select(rv32_decode_word_d(pw, widx), 0u, pw.step == 0u);
}

fn build_reset_latch_word(w: u32) -> u32 {
    var bits: u32 = 0u;
    let base_li: u32 = w * 32u;
    let count: u32 = min(32u, cfg.dims0.y - base_li);
    let latches_off: u32 = cfg.ir_off1.z;
    let pc_off: u32 = cfg.bus2.y;
    let a0_off: u32 = cfg.bus2.z + 10u * 32u;
    let a1_off: u32 = cfg.bus2.z + 11u * 32u;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let li: u32 = base_li + k;
        let init_val: u32 = (ir_tables[latches_off + li * 2u + 1u] >> 16u) & 1u;
        var b: u32 = init_val;
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st.reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st.has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st.reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) { bits = bits | (1u << k); }
    }
    return bits;
}

@compute @workgroup_size(256)
fn rv32_wgsl_reset_cold(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    if (tid == 0u) {
        st.ext_meip = 0u;
        st.uart_rx_valid = 0u;
        st.uart_rx_byte = 0u;
        st.uart_rx_head = 0u;
        st.uart_rx_tail = 0u;
        st.uart_tx_valid = 0u;
        st.uart_tx_byte = 0u;
        st.uart_tx_count = 0u;
        st.syscon_written = 0u;
        st.syscon_val = 0u;
        st.insn_cyc_carry = 0u;
        st.uart_tail4 = 0u;
        st.uart_nl_hist = 0u;
        st.uart_prev_nl = 1u;
        st.prompt_detected = 0u;
        st.state_mutation_seq = st.state_mutation_seq + 1u;

        st.total_cycles_lo = 0u; st.total_cycles_hi = 0u;
        st.total_instructions_lo = 0u; st.total_instructions_hi = 0u;
        st.total_core_structural_evals_lo = 0u; st.total_core_structural_evals_hi = 0u;
        st.total_core_relax_evals_lo = 0u; st.total_core_relax_evals_hi = 0u;
        st.core_particle_encode_ops_lo = 0u; st.core_particle_encode_ops_hi = 0u;
        st.core_particle_decode_ops_lo = 0u; st.core_particle_decode_ops_hi = 0u;
        st.core_discarded_bits_lo = 0u; st.core_discarded_bits_hi = 0u;
        st.mem_total_word_reads_lo = 0u; st.mem_total_word_reads_hi = 0u;
        st.mem_total_word_writes_lo = 0u; st.mem_total_word_writes_hi = 0u;
        st.mem_total_junction_evals_lo = 0u; st.mem_total_junction_evals_hi = 0u;
        st.mem_particle_encode_ops_lo = 0u; st.mem_particle_encode_ops_hi = 0u;
        st.mem_particle_decode_ops_lo = 0u; st.mem_particle_decode_ops_hi = 0u;
        st.mem_particle_roundtrip_ops_lo = 0u; st.mem_particle_roundtrip_ops_hi = 0u;
        st.mem_discarded_bits_lo = 0u; st.mem_discarded_bits_hi = 0u;
        st.mem_retained_ancilla_bits_lo = 0u; st.mem_retained_ancilla_bits_hi = 0u;
        st.status_code = RV32_STATUS_OK;
        if (st.step_counter == 0u) { st.step_counter = 1u; }
        tg_base_step = st.step_counter;
    }
    workgroupBarrier();

    let base_step: u32 = tg_base_step;
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let bits: u32 = build_reset_latch_word(w);
        let pw = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        core_coords[w] = pw;
        let _ver: u32 = rv32_decode_word_d(pw, RV32_CORE_SLOT_BASE + w);
    }
    storageBarrier();
    workgroupBarrier();

    if (tid == 0u) {
        st.step_counter = base_step + latch_words;
        inc_core_encode_ops(latch_words);
        inc_core_decode_ops(latch_words);
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.x0;
        st.last_core_coords_1 = s0.y0;
        st.last_core_coords_2 = s0.z0;
        st.last_core_coords_3 = s0.x1;
        st.last_core_coords_4 = s0.y1;
        st.last_core_coords_5 = s0.z1;
        st.last_core_coord_len = 6u;
    }
}

// ============================================================================
// FUSED SINGLE-WORKGROUP MULTI-INSTRUCTION WEBGPU EXECUTION KERNEL (PASS D)
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_step_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;

    for (var i: u32 = tid; i < RV32_TG_SIG_WORDS; i = i + WG_SIZE) {
        atomicStore(&tg_sig[i], 0u);
    }
    if (tid == 0u) {
        st.batch_instructions = 0u;
        st.batch_cycles = 0u;
        st.status_code = RV32_STATUS_OK;
        tg_done = 0u;
        tg_abort_cycle = 0u;
    }
    workgroupBarrier();

    let max_insns: u32 = st.max_instructions;
    let max_cycs: u32 = st.max_cycles;
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;
    let latches_off: u32 = cfg.ir_off1.z;

    loop {
        if (tid == 0u) {
            if (st.batch_instructions >= max_insns || st.batch_cycles >= max_cycs || st.status_code != RV32_STATUS_OK) {
                tg_done = 1u;
            } else {
                if (st.insn_cyc_carry == 0u) {
                    st.uart_tx_valid = 0u;
                    st.syscon_written = 0u;
                }
                if (st.uart_rx_valid == 0u && st.uart_rx_head != st.uart_rx_tail) {
                    st.uart_rx_byte = uart_io[st.uart_rx_head % RV32_UART_BUF_CAP] & 0xFFu;
                    st.uart_rx_head = st.uart_rx_head + 1u;
                    st.uart_rx_valid = 1u;
                }
                tg_set(cfg.ext0.x, 0u);
                tg_set(cfg.ext0.y, 1u);
                tg_set(cfg.ext0.z, 0u);
                tg_set(cfg.ext0.w, 0u);
                tg_set(cfg.ext1.z, st.ext_meip & 1u);
                tg_abort_cycle = 0u;
            }
        }
        if (workgroupUniformLoad(&tg_done) != 0u) { break; }

        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            let bits: u32 = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w);
            let base_li: u32 = w * 32u;
            let count: u32 = min(32u, total_latches - base_li);
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let q: u32 = (bits >> k) & 1u;
                let w0: u32 = ir_tables[latches_off + (base_li + k) * 2u];
                tg_set(w0 & 0xFFFFu, q);
                tg_set(w0 >> 16u, 1u - q);
            }
        }
        if (tid == 0u) {
            inc_core_decode_ops(latch_words);
        }
        workgroupBarrier();

        eval_levelized_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.dims1.x, tid);

        if (tid == 0u) {
            if (tg_get(cfg.bus0.x) != 0u) {
                let pc: u32 = read_latch_bits_u32_tg(cfg.bus2.y, 32u);
                let ir_word: u32 = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u);
                write_ext_u32_tg(cfg.ext1.x, ir_word);
            }
        }
        workgroupBarrier();

        eval_levelized_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.dims1.y, tid);

        if (tid == 0u) {
            let addr: u32 = read_bus_addr_tg();
            let sz_code: u32 = tg_get(cfg.bus1.z) | (tg_get(cfg.bus1.w) << 1u);
            let size: u32 = select(select(4u, 2u, sz_code == 1u), 1u, sz_code == 0u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            var mem_val: u32 = 0u;
            if (tg_get(cfg.bus0.y) != 0u) {
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size);
            } else if (tg_get(cfg.bus0.z) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st.uart_rx_valid != 0u) {
                        mem_val = st.uart_rx_byte;
                        st.uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | select(0u, 1u, st.uart_rx_valid != 0u);
                }
            }
            write_ext_u32_tg(cfg.ext1.y, mem_val);
        }
        workgroupBarrier();

        eval_levelized_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.dims1.z, tid);

        if (tid == 0u) {
            if (tg_get(cfg.bus0.w) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                let ok: bool = gpu_store_bytes_d(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata);
                if (!ok && st.status_code == RV32_STATUS_POOL_EXHAUSTED) {
                    tg_abort_cycle = 1u;
                }
            } else if (tg_get(cfg.bus1.x) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                let ch: u32 = wdata & 0xFFu;
                st.uart_tx_valid = 1u;
                st.uart_tx_byte = ch;
                if (st.uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_io[RV32_UART_BUF_CAP + st.uart_tx_count] = ch;
                    st.uart_tx_count = st.uart_tx_count + 1u;
                    if (ch != 0u) {
                        let nl_hist: u32 = ((st.uart_nl_hist << 1u) | st.uart_prev_nl) & 0xFu;
                        let t4: u32 = (st.uart_tail4 << 8u) | ch;
                        st.uart_nl_hist = nl_hist;
                        st.uart_prev_nl = select(0u, 1u, ch == 10u || ch == 13u);
                        st.uart_tail4 = t4;
                        if (st.prompt_detected == 0u &&
                            ((nl_hist >> 3u) & 1u) != 0u &&
                            (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st.prompt_detected = 1u;
                        }
                    }
                } else {
                    st.status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (tg_get(cfg.bus1.y) != 0u) {
                let wdata: u32 = read_bus_wdata_tg();
                st.syscon_written = 1u;
                st.syscon_val = wdata;
            }
            tg_base_step = st.step_counter;
        }
        if (workgroupUniformLoad(&tg_abort_cycle) != 0u) { break; }

        settle_all_latches_4phase_tg(tid);

        let base_step: u32 = tg_base_step;
        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            var bits: u32 = 0u;
            let base_li: u32 = w * 32u;
            let count: u32 = min(32u, total_latches - base_li);
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let q_wire: u32 = ir_tables[latches_off + (base_li + k) * 2u] & 0xFFFFu;
                if (tg_get(q_wire) != 0u) {
                    bits = bits | (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        }
        storageBarrier();
        workgroupBarrier();

        if (tid == 0u) {
            st.step_counter = base_step + latch_words;
            inc_core_encode_ops(latch_words);
            inc_core_discarded_bits(total_latches);
            inc_total_cycles(1u);
            st.batch_cycles = st.batch_cycles + 1u;
            inc_core_structural_evals(cfg.mem1.y);
            inc_core_relax_evals(cfg.mem1.z);
            st.state_mutation_seq = st.state_mutation_seq + 1u;

            st.insn_cyc_carry = st.insn_cyc_carry + 1u;
            let retired: bool = (tg_get(cfg.bus2.x) == 0u) || (st.insn_cyc_carry >= 64u);
            if (retired) {
                st.insn_cyc_carry = 0u;
                inc_total_instructions(1u);
                st.batch_instructions = st.batch_instructions + 1u;
                if (st.status_code == RV32_STATUS_OK) {
                    if (st.stop_on_syscon != 0u && st.syscon_written != 0u) {
                        st.status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st.stop_on_prompt != 0u && st.prompt_detected != 0u) {
                        st.status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.x0;
        st.last_core_coords_1 = s0.y0;
        st.last_core_coords_2 = s0.z0;
        st.last_core_coords_3 = s0.x1;
        st.last_core_coords_4 = s0.y1;
        st.last_core_coords_5 = s0.z1;
        st.last_core_coord_len = 6u;
    }
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS (PASS D)
// ============================================================================
var<private> priv_words: array<u32, 51>;

fn extract_bits_priv(bit_offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        if (((priv_words[li >> 5u] >> (li & 31u)) & 1u) != 0u) {
            v = v | (1u << i);
        }
    }
    return v;
}

@compute @workgroup_size(1)
fn rv32_wgsl_export_snapshot() {
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = 0u; w < latch_words; w = w + 1u) {
        let dec: u32 = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w);
        priv_words[w] = dec;
        transfer_buf[62u + w] = dec;
    }
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        transfer_buf[r] = extract_bits_priv(cfg.bus2.z + r * 32u, 32u);
    }
    transfer_buf[32u] = extract_bits_priv(cfg.bus2.y, 32u);
    transfer_buf[33u] = extract_bits_priv(cfg.bus2.w, 1u);
    transfer_buf[34u] = extract_bits_priv(cfg.arch0.x, 1u);
    transfer_buf[35u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch0.y, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch0.z, 1u) != 0u) |
        select(0u, 3u << 11u, extract_bits_priv(cfg.arch0.w, 1u) != 0u);
    transfer_buf[36u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch1.x, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch1.y, 1u) != 0u) |
        select(0u, 1u << 11u, extract_bits_priv(cfg.arch1.z, 1u) != 0u);
    transfer_buf[37u] =
        (extract_bits_priv(cfg.arch1.w, cfg.arch2.x) << 2u) |
        extract_bits_priv(cfg.arch2.y, 1u);
    transfer_buf[38u] = extract_bits_priv(cfg.arch2.z, cfg.arch2.w);
    transfer_buf[39u] =
        select(0u, 1u, extract_bits_priv(cfg.arch3.x, 1u) != 0u) |
        select(0u, 4u, extract_bits_priv(cfg.arch3.y, 1u) != 0u);
    transfer_buf[40u] = extract_bits_priv(cfg.arch3.z, 32u);
    transfer_buf[41u] = extract_bits_priv(cfg.arch3.w, cfg.arch4.x) << 2u;
    transfer_buf[42u] = extract_bits_priv(cfg.arch4.y, 32u);
    transfer_buf[43u] = extract_bits_priv(cfg.arch4.z, 32u);
    transfer_buf[44u] = extract_bits_priv(cfg.arch4.w, 32u);
    transfer_buf[45u] = extract_bits_priv(cfg.arch4.w + 32u, 32u);
    transfer_buf[46u] = extract_bits_priv(cfg.arch5.x, 32u);
    transfer_buf[47u] = extract_bits_priv(cfg.arch5.x + 32u, 32u);
    transfer_buf[48u] = extract_bits_priv(cfg.arch5.y, 32u);
    transfer_buf[49u] = extract_bits_priv(cfg.arch5.y + 32u, 32u);
    transfer_buf[50u] = extract_bits_priv(cfg.arch5.z, 32u);
    transfer_buf[51u] = extract_bits_priv(cfg.arch5.z + 32u, 32u);
    transfer_buf[52u] = extract_bits_priv(cfg.arch5.w, 1u);
    transfer_buf[53u] = extract_bits_priv(cfg.arch6.x, 1u);
    transfer_buf[54u] = extract_bits_priv(cfg.arch6.y, cfg.arch6.z) << 2u;
    transfer_buf[55u] = st.ext_meip;
    transfer_buf[56u] = st.uart_rx_valid;
    transfer_buf[57u] = st.uart_rx_byte;
    transfer_buf[58u] = st.uart_tx_valid;
    transfer_buf[59u] = st.uart_tx_byte;
    transfer_buf[60u] = st.syscon_val;
    transfer_buf[61u] = st.syscon_written;
}

@compute @workgroup_size(256)
fn rv32_wgsl_export_ram(@builtin(global_invocation_id) gid: vec3<u32>) {
    let widx: u32 = gid.x;
    if (widx >= cfg.mem0.y) { return; }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[widx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordD = ram_pool[pool_idx];
    transfer_buf[widx] = select(rv32_decode_word_d(pw, widx), 0u, pw.step == 0u);
}
`,t=`// ============================================================================
// Aquarius Wave 008 — A0 Contracted LUT5 & LUT3 WebGPU WGSL RV32IMA Kernels
// Codec Family: Pass H (v2 EFT 57.585 b/p alphabet, 32-bit guest payload, 24 B/word)
//
// Executes \`lanes/gpu-optimization\` compiled A0 schedules directly in GPU-private
// WebGPU storage buffers (\`bufferOwnership: 'gpu-device-buffer'\`):
//   - A0 LUT5 Wavefront: 7,243 LUT5 ops (3.96x vs 28,699 NANDs), 100 levels,
//     35 workgroupBarrier() stages/cycle (14.37x reduction vs 503 raw stages).
//   - A0 LUT3 Wavefront: 10,085 LUT3 ops (2.85x vs 28,699 NANDs), 194 levels,
//     50 workgroupBarrier() stages/cycle (10.06x reduction vs 503 raw stages).
//
// Key WGSL Engineering Guarantees (Standard WebGPU 1.0, ZERO extensions):
//   1. Zero-atomic word-aligned on-chip SRAM: \`var<workgroup> tg_sig: array<u32, 448>\`
//      (1,792 B SRAM <= 16,384 B WebGPU 1.0 minimum -> 18+ workgroups per 32 KiB CU).
//      Wide epochs own disjoint 32-bit words (1 pure store per 32 ops, 0 atomics,
//      mathematically data-race free); narrow WARP_CHAIN epochs execute sequentially
//      on tid==0 with zero interior barriers and 1 uniform exit workgroupBarrier().
//   2. Zero-indirection core latch decode (1 u32 store per latch word) + 32-lane
//      word-parallel AQ-8R 4-phase x 3-pass latch relaxation fused with Pass H
//      particle re-encoding (51 parallel words, 0 scalar bit loops).
//   3. Adaptive workgroup occupancy via WGSL pipeline-overridable \`override WG_SIZE\`
//      (32 / 64 / 128 / 256; default 64 completes all 51 latch words & all 43 widest
//      level words in a single wave with minimal barrier fan-in).
//   4. Transactional \`pool_exhausted\` abort before latch commit, exact in-kernel
//      BusyBox prompt detection (\`~ # \` / \`/ # \`), and Theorem A13 32 x U_n RAM.
// ============================================================================

override WG_SIZE: u32 = 64u;

const RV32_RAM_BASE_U: u32 = 0x80000000u;
const RV32_UART_BASE_U: u32 = 0x10000000u;
const RV32_PAGE_WORDS_U: u32 = 1024u;
const RV32_PAGE_SHIFT_U: u32 = 10u;
const RV32_PAGE_MASK_U: u32 = 1023u;
const RV32_UNALLOC_PAGE_U: u32 = 0xFFFFFFFFu;
const RV32_CORE_SLOT_BASE: u32 = 0x70000000u;
const RV32_UART_BUF_CAP: u32 = 4096u;
const RV32_LATCH_WORDS_U: u32 = 51u;
const A0_TG_SIG_WORDS: u32 = 448u; // 14,336 bits >= LUT5 (~10k) & LUT3 (~13.4k); 1,792 B SRAM

const RV32_STATUS_OK: u32 = 0u;
const RV32_STATUS_POOL_EXHAUSTED: u32 = 1u;
const RV32_STATUS_RAM_OOB: u32 = 2u;
const RV32_STATUS_UART_TX_FULL: u32 = 3u;
const RV32_STATUS_SYSCON_STOP: u32 = 4u;
const RV32_STATUS_PROMPT_REACHED: u32 = 5u;

// BusyBox root shell prompt 4-byte signatures: "~ # " and "/ # "
const PROMPT_TILDE_HASH: u32 = 0x7e202320u;
const PROMPT_SLASH_HASH: u32 = 0x2f202320u;

// Pass H constants (exact match to pass_h.wgsl & particles_pass_h.cu)
const A_MIN: f32 = 0.12;
const A_MAX: f32 = 0.40;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const W_HALF: u32 = 1024u;
const SWIRL_U32_DT: u32 = 28633115u;
const TAB_PSI_U32_OFF: u32 = 4096u; // 1024 entries * 4 u32

struct Rv32GpuConfig {
    dims0: vec4<u32>,   // x=total_remapped_wires, y=total_latches, z=latch_words, w=erasure_mode
    dims1: vec4<u32>,   // x=n_epochs_fetch, y=n_epochs_pre, z=n_epochs_post, w=is_lut5
    mem0: vec4<u32>,    // x=ram_addr_bits, y=ram_words, z=ram_bytes, w=num_guest_pages
    mem1: vec4<u32>,    // x=pool_capacity_pages, y=core_struct_evals, z=core_relax_evals, w=evals_per_word_read
    ir_off0: vec4<u32>, // x=luts_fetch_off, y=levels_fetch_off, z=luts_pre_off, w=levels_pre_off
    ir_off1: vec4<u32>, // x=luts_post_off, y=levels_post_off, z=latch_din_off, w=latch_init_off
    ext0: vec4<u32>,    // x=epochs_fetch_off, y=epochs_pre_off, z=epochs_post_off, w=pad
    ext1: vec4<u32>,    // x=instr_word(1), y=mem_in_word(2), z=meip_bit(2), w=latch_q_word_base(3)
    bus0: vec4<u32>,    // x=ref_need_fetch, y=ref_mem_read_ram, z=ref_mem_read_uart, w=ref_mem_write_ram
    bus1: vec4<u32>,    // x=ref_mem_write_uart, y=ref_mem_write_syscon, z=ref_mem_size0, w=ref_mem_size1
    bus2: vec4<u32>,    // x=ref_m_active, y=pc_latch_offset, z=regs_latch_offset, w=priv_latch_offset
    arch0: vec4<u32>,   // x=wfi_off, y=mstatus_mie, z=mstatus_mpie, w=mstatus_mpp
    arch1: vec4<u32>,   // x=mie_msie, y=mie_mtie, z=mie_meie, w=mtvec_base_off
    arch2: vec4<u32>,   // x=mtvec_base_width, y=mtvec_mode_off, z=mcounteren_off, w=mcounteren_width
    arch3: vec4<u32>,   // x=mcountinhibit_cy, y=mcountinhibit_ir, z=mscratch_off, w=mepc_off
    arch4: vec4<u32>,   // x=mepc_width, y=mcause_off, z=mtval_off, w=mcycle_off
    arch5: vec4<u32>,   // x=minstret_off, y=mtime_off, z=mtimecmp_off, w=msip_off
    arch6: vec4<u32>,   // x=lr_valid_off, y=lr_addr_off, z=lr_addr_width, w=pad
    bus_mem_addr: array<vec4<u32>, 8>,  // 32 ref_mem_addr (bit 15 = invert)
    bus_mem_wdata: array<vec4<u32>, 8>, // 32 ref_mem_wdata (bit 15 = invert)
}

struct PassHUniforms {
    poly_om_0_3: vec4<f32>,
    poly_om_4_r: vec4<f32>,
    scales_th_0_3: vec4<f32>,
    scales_th4_psi02: vec4<f32>,
    scales_psi34: vec4<f32>,
    v_xring: array<vec4<f32>, 3>,
    v_yring: array<vec4<f32>, 3>,
    params: vec4<u32>,
    op_params: vec4<u32>,
}

struct ParticleWordH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
    step: u32,
}

struct LocalParticleStateH {
    kp: u32,
    kl: u32,
    sh: u32,
    sec: u32,
}

struct LocalCoords5DH {
    xv: f32,
    yv: f32,
    zv: f32,
    xr: f32,
    yr: f32,
}

struct Rv32GpuState {
    max_instructions: u32,
    max_cycles: u32,
    stop_on_syscon: u32,
    stop_on_prompt: u32,
    reset_entry_pc: u32,
    reset_dtb_pa: u32,
    has_linux_dtb: u32,
    batch_instructions: u32,
    batch_cycles: u32,
    status_code: u32,
    fault_addr: u32,
    step_counter: u32,
    allocated_pages: u32,
    dirty_pages: u32,
    ext_meip: u32,
    uart_rx_valid: u32,
    uart_rx_byte: u32,
    uart_rx_head: u32,
    uart_rx_tail: u32,
    uart_tx_valid: u32,
    uart_tx_byte: u32,
    uart_tx_count: u32,
    syscon_written: u32,
    syscon_val: u32,
    insn_cyc_carry: u32,
    uart_tail4: u32,
    uart_nl_hist: u32,
    uart_prev_nl: u32,
    prompt_detected: u32,
    state_mutation_seq: u32,

    total_cycles_lo: u32,
    total_cycles_hi: u32,
    total_instructions_lo: u32,
    total_instructions_hi: u32,
    total_core_structural_evals_lo: u32,
    total_core_structural_evals_hi: u32,
    total_core_relax_evals_lo: u32,
    total_core_relax_evals_hi: u32,
    core_particle_encode_ops_lo: u32,
    core_particle_encode_ops_hi: u32,
    core_particle_decode_ops_lo: u32,
    core_particle_decode_ops_hi: u32,
    core_discarded_bits_lo: u32,
    core_discarded_bits_hi: u32,
    mem_total_word_reads_lo: u32,
    mem_total_word_reads_hi: u32,
    mem_total_word_writes_lo: u32,
    mem_total_word_writes_hi: u32,
    mem_total_junction_evals_lo: u32,
    mem_total_junction_evals_hi: u32,
    mem_particle_encode_ops_lo: u32,
    mem_particle_encode_ops_hi: u32,
    mem_particle_decode_ops_lo: u32,
    mem_particle_decode_ops_hi: u32,
    mem_particle_roundtrip_ops_lo: u32,
    mem_particle_roundtrip_ops_hi: u32,
    mem_discarded_bits_lo: u32,
    mem_discarded_bits_hi: u32,
    mem_retained_ancilla_bits_lo: u32,
    mem_retained_ancilla_bits_hi: u32,

    last_core_coords_0: f32,
    last_core_coords_1: f32,
    last_core_coords_2: f32,
    last_core_coords_3: f32,
    last_core_coords_4: f32,
    last_core_coords_5: f32,
    last_core_coord_len: u32,
    pad_tail: u32,
}

// Group 0: Core machine bindings (2 uniform + 7 storage = 7 storage <= 8 limit)
@group(0) @binding(0) var<uniform> cfg: Rv32GpuConfig;
@group(0) @binding(1) var<uniform> hp: PassHUniforms;
@group(0) @binding(2) var<storage, read> ir_tables: array<u32>;
@group(0) @binding(3) var<storage, read> geom_tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> core_coords: array<ParticleWordH>;
@group(0) @binding(5) var<storage, read_write> page_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> ram_pool: array<ParticleWordH>;
@group(0) @binding(7) var<storage, read_write> uart_io: array<u32>;
@group(0) @binding(8) var<storage, read_write> st: Rv32GpuState;

// Group 1: Host transfer staging buffer (total storage <= 8 limit)
@group(1) @binding(0) var<storage, read_write> transfer_buf: array<u32>;

// Zero-atomic word-aligned on-chip signal SRAM (1,792 B) + 5 uniform scalars (20 B) = 1,812 B
var<workgroup> tg_sig: array<u32, 448>;
var<workgroup> tg_bus_addr: u32;
var<workgroup> tg_bus_size: u32;
var<workgroup> tg_done: u32;
var<workgroup> tg_abort_cycle: u32;
var<workgroup> tg_base_step: u32;

// ============================================================================
// 64-bit Counter Helpers (Exact Lo/Hi u32 Arithmetic)
// ============================================================================
fn add_u64_pair(lo: u32, hi: u32, delta: u32) -> vec2<u32> {
    let next_lo: u32 = lo + delta;
    let carry: u32 = select(0u, 1u, next_lo < lo);
    return vec2<u32>(next_lo, hi + carry);
}

fn inc_total_cycles(delta: u32) {
    let v = add_u64_pair(st.total_cycles_lo, st.total_cycles_hi, delta);
    st.total_cycles_lo = v.x; st.total_cycles_hi = v.y;
}
fn inc_total_instructions(delta: u32) {
    let v = add_u64_pair(st.total_instructions_lo, st.total_instructions_hi, delta);
    st.total_instructions_lo = v.x; st.total_instructions_hi = v.y;
}
fn inc_core_structural_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_structural_evals_lo, st.total_core_structural_evals_hi, delta);
    st.total_core_structural_evals_lo = v.x; st.total_core_structural_evals_hi = v.y;
}
fn inc_core_relax_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_relax_evals_lo, st.total_core_relax_evals_hi, delta);
    st.total_core_relax_evals_lo = v.x; st.total_core_relax_evals_hi = v.y;
}
fn inc_core_encode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_encode_ops_lo, st.core_particle_encode_ops_hi, delta);
    st.core_particle_encode_ops_lo = v.x; st.core_particle_encode_ops_hi = v.y;
}
fn inc_core_decode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_decode_ops_lo, st.core_particle_decode_ops_hi, delta);
    st.core_particle_decode_ops_lo = v.x; st.core_particle_decode_ops_hi = v.y;
}
fn inc_core_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.core_discarded_bits_lo, st.core_discarded_bits_hi, delta);
    st.core_discarded_bits_lo = v.x; st.core_discarded_bits_hi = v.y;
}
fn inc_mem_word_reads(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_reads_lo, st.mem_total_word_reads_hi, delta);
    st.mem_total_word_reads_lo = v.x; st.mem_total_word_reads_hi = v.y;
}
fn inc_mem_word_writes(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_writes_lo, st.mem_total_word_writes_hi, delta);
    st.mem_total_word_writes_lo = v.x; st.mem_total_word_writes_hi = v.y;
}
fn inc_mem_junction_evals(delta: u32) {
    let v = add_u64_pair(st.mem_total_junction_evals_lo, st.mem_total_junction_evals_hi, delta);
    st.mem_total_junction_evals_lo = v.x; st.mem_total_junction_evals_hi = v.y;
}
fn inc_mem_encode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_encode_ops_lo, st.mem_particle_encode_ops_hi, delta);
    st.mem_particle_encode_ops_lo = v.x; st.mem_particle_encode_ops_hi = v.y;
}
fn inc_mem_decode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_decode_ops_lo, st.mem_particle_decode_ops_hi, delta);
    st.mem_particle_decode_ops_lo = v.x; st.mem_particle_decode_ops_hi = v.y;
}
fn inc_mem_roundtrip_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_roundtrip_ops_lo, st.mem_particle_roundtrip_ops_hi, delta);
    st.mem_particle_roundtrip_ops_lo = v.x; st.mem_particle_roundtrip_ops_hi = v.y;
}
fn inc_mem_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.mem_discarded_bits_lo, st.mem_discarded_bits_hi, delta);
    st.mem_discarded_bits_lo = v.x; st.mem_discarded_bits_hi = v.y;
}
fn inc_mem_retained_bits(delta: u32) {
    let v = add_u64_pair(st.mem_retained_ancilla_bits_lo, st.mem_retained_ancilla_bits_hi, delta);
    st.mem_retained_ancilla_bits_lo = v.x; st.mem_retained_ancilla_bits_hi = v.y;
}

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
fn a13_mux4_bitsliced(s_mask: u32, x0: u32, x1: u32) -> u32 {
    let not_s: u32 = ~(s_mask & s_mask);
    let g0: u32 = ~(x0 & not_s);
    let g1: u32 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

fn a13_addressed_mux_tree(word_idx: u32, addr_bits: u32, sel_leaf: u32, sib_leaf: u32) -> u32 {
    let s0: bool = (word_idx & 1u) != 0u;
    let s0_mask: u32 = select(0u, 0xFFFFFFFFu, s0);
    var cur: u32 = select(
        a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf),
        a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf),
        s0
    );
    for (var lvl: u32 = 1u; lvl < addr_bits; lvl = lvl + 1u) {
        let s: bool = ((word_idx >> lvl) & 1u) != 0u;
        let s_mask: u32 = select(0u, 0xFFFFFFFFu, s);
        cur = select(
            a13_mux4_bitsliced(s_mask, cur, 0u),
            a13_mux4_bitsliced(s_mask, 0u, cur),
            s
        );
    }
    return cur;
}

// ============================================================================
// Pass H Exact EFT Codec (reused verbatim from runtime/kernels/wgsl/pass_h.wgsl)
// ============================================================================
fn rsqrt_nr(x: f32) -> f32 {
    let y: f32 = inverseSqrt(x);
    return fma(y, fma(-0.5 * x, y * y, 0.5), y);
}

fn sincos_u32_exact(t_u: u32) -> vec2<f32> {
    let q: u32 = (t_u + 0x20000000u) >> 30u;
    let oct_i: i32 = bitcast<i32>(t_u - (q << 30u));
    let r: f32 = f32(oct_i) * TAU_OVER_2_32_F;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var s_out: f32 = select(s0, c0, (q & 1u) != 0u);
    var c_out: f32 = select(c0, -s0, (q & 1u) != 0u);
    if ((q & 2u) != 0u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    return vec2<f32>(s_out, c_out);
}

fn atan2_u32_from_invnorm(y: f32, x: f32, inv_norm: f32) -> u32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mn: f32 = min(ax, ay) * inv_norm;
    let s: f32 = mn * mn;
    var r: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    r = fma(r, s, 5.347457200e+07);
    r = fma(r, s, 1.081940600e+07);
    r = fma(r, s, 3.187889800e+07);
    r = fma(r, s, 5.117748800e+07);
    r = fma(r, s, 1.139297760e+08);
    r = fma(r, s, 6.835652480e+08);
    var r_u: u32 = bitcast<u32>(i32(round(r * mn)));
    if (ay > ax) { r_u = 0x40000000u - r_u; }
    if (x < 0.0) { r_u = 0x80000000u - r_u; }
    if (y < 0.0) { r_u = 0u - r_u; }
    return r_u;
}

fn decode_vessel_sec(xr: f32, yr: f32) -> u32 {
    let ax: f32 = abs(xr);
    let ay: f32 = abs(yr);
    let q: i32 = select(0, 1, ay >= TAN15_F * ax) + select(0, 1, ay >= ax) + select(0, 1, ay >= TAN75_F * ax);
    if (xr >= 0.0) {
        if (yr >= 0.0) { return u32(q); }
        return select(u32(12 - q), 0u, q == 0);
    } else {
        return select(u32(6 + q), u32(6 - q), yr >= 0.0);
    }
}

fn eval_om_u32(z: f32) -> u32 {
    var p: f32 = hp.poly_om_0_3.x;
    p = fma(p, z, hp.poly_om_0_3.y);
    p = fma(p, z, hp.poly_om_0_3.z);
    p = fma(p, z, hp.poly_om_0_3.w);
    p = fma(p, z, hp.poly_om_4_r.x);
    return bitcast<u32>(i32(round(p)));
}

fn unpack_i16_lo(v: u32) -> f32 { return f32((bitcast<i32>(v) << 16u) >> 16u); }
fn unpack_i16_hi(v: u32) -> f32 { return f32(bitcast<i32>(v) >> 16u); }
fn unpack_i8_b2(v: u32) -> f32  { return f32((bitcast<i32>(v) << 8u) >> 24u); }
fn unpack_i8_b3(v: u32) -> f32  { return f32(bitcast<i32>(v) >> 24u); }

fn eval_cheb6_h(t_u: u32, z: f32, a_over_r: f32, is_psi: bool) -> i32 {
    let neg: bool = (t_u >> 31u) != 0u;
    let tf_u: u32 = t_u ^ bitcast<u32>(bitcast<i32>(t_u) >> 31u);
    let i0: u32 = tf_u >> 21u;
    let i1: u32 = (i0 + 1u) & (W_HALF - 1u);
    let fr: f32 = f32(tf_u & 0x1FFFFFu) * (1.0 / 2097152.0);
    let is_odd: bool = (i0 & 1u) != 0u;

    let tab_base: u32 = select(0u, TAB_PSI_U32_OFF, is_psi);
    let o0: u32 = tab_base + (i0 << 2u);
    let o1: u32 = tab_base + (i1 << 2u);
    let e0_b0: f32 = bitcast<f32>(geom_tables[o0 + 0u]);
    let e0_b1: f32 = bitcast<f32>(geom_tables[o0 + 1u]);
    let e0_q23: u32 = geom_tables[o0 + 2u];
    let e0_h4_aux: u32 = geom_tables[o0 + 3u];
    let e1_b0: f32 = bitcast<f32>(geom_tables[o1 + 0u]);
    let e1_b1: f32 = bitcast<f32>(geom_tables[o1 + 1u]);
    let e1_q23: u32 = geom_tables[o1 + 2u];
    let e1_h4_aux: u32 = geom_tables[o1 + 3u];

    let s2: f32  = select(hp.scales_th_0_3.x, hp.scales_th4_psi02.y, is_psi);
    let s3: f32  = select(hp.scales_th_0_3.y, hp.scales_th4_psi02.z, is_psi);
    let s5: f32  = select(hp.scales_th_0_3.z, hp.scales_th4_psi02.w, is_psi);
    let s6: f32  = select(hp.scales_th_0_3.w, hp.scales_psi34.x,     is_psi);
    let sd0: f32 = select(hp.scales_th4_psi02.x, hp.scales_psi34.y,  is_psi);

    let b5: f32  = unpack_i8_b2(select(e0_h4_aux, e1_h4_aux, is_odd)) * s5;
    let b6: f32  = unpack_i8_b3(select(e0_h4_aux, e1_h4_aux, is_odd)) * s6;
    let d20: f32 = unpack_i8_b2(select(e1_h4_aux, e0_h4_aux, is_odd)) * sd0;

    let q2_0: f32 = unpack_i16_lo(e0_q23);
    let q2_1: f32 = unpack_i16_lo(e1_q23);
    let q3_0: f32 = unpack_i16_hi(e0_q23);
    let q3_1: f32 = unpack_i16_hi(e1_q23);
    let h4_0: f32 = unpack2x16float(e0_h4_aux).x;
    let h4_1: f32 = unpack2x16float(e1_h4_aux).x;

    let c0: f32 = fma(fr * (fr - 1.0), d20, fma(fr, e1_b0 - e0_b0, e0_b0));
    let c1: f32 = fma(fr, e1_b1 - e0_b1, e0_b1);
    let c2: f32 = fma(fr, q2_1 - q2_0, q2_0) * s2;
    let c3: f32 = fma(fr, q3_1 - q3_0, q3_0) * s3;
    let c4: f32 = fma(fr, h4_1 - h4_0, h4_0) * 65536.0;

    let two_z: f32 = 2.0 * z;
    let r5: f32 = fma(two_z, b6, b5);
    let r4: f32 = fma(two_z, r5, c4 - b6);
    let r3: f32 = fma(two_z, r4, c3 - r5);
    let r2: f32 = fma(two_z, r3, c2 - r4);
    let r1: f32 = fma(two_z, r2, c1 - r3);
    let val: f32 = fma(z, r1, c0 - r2) * a_over_r;
    return i32(round(select(val, -val, neg)));
}

fn encode_pass_h(ps: LocalParticleStateH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalCoords5DH {
    let bp: u32 = hp.params.x;
    let bl: u32 = hp.params.y;
    let ks: u32 = hp.params.z;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);

    let a_val: f32 = fma(f32(ps.sh), da, A_MIN);
    let oma: f32 = 0.5 - a_val;
    let inv_r_w: f32 = inverseSqrt(oma);
    let z_w: f32 = (oma * inv_r_w - hp.poly_om_4_r.y) * hp.poly_om_4_r.z;
    let om_u: u32 = eval_om_u32(z_w);

    let psi_u: u32 = pb_u + step_u * om_u + (ps.kp << (32u - bp));
    let lam_u: u32 = lb_u + step_u * SWIRL_U32_DT + (ps.kl << (32u - bl));
    let th_u: u32 = psi_u + bitcast<u32>(eval_cheb6_h(psi_u, z_w, a_val * inv_r_w, false));

    let sc_th: vec2<f32> = sincos_u32_exact(th_u);
    let sc_lm: vec2<f32> = sincos_u32_exact(lam_u);

    let p_hi: f32 = -a_val * sc_th.y;
    let p_lo: f32 = fma(-a_val, sc_th.y, -p_hi);
    let u_hi: f32 = 0.5 + p_hi;
    let u_lo: f32 = ((0.5 - u_hi) + p_hi) + p_lo;

    let rsu: f32 = rsqrt_nr(u_hi);
    let su_hi: f32 = u_hi * rsu;
    let su_lo: f32 = 0.5 * rsu * (fma(-su_hi, su_hi, u_hi) + u_lo);

    let xv: f32 = fma(su_hi, sc_lm.x, su_lo * sc_lm.x);
    let yv: f32 = fma(su_hi, sc_lm.y, su_lo * sc_lm.y);
    let zv: f32 = (a_val * sc_th.x) * rsu;

    var xr: f32 = 0.0;
    var yr: f32 = 0.0;
    if (hp.params.w != 0u) {
        xr = hp.v_xring[ps.sec >> 2u][ps.sec & 3u];
        yr = hp.v_yring[ps.sec >> 2u][ps.sec & 3u];
    }
    return LocalCoords5DH(xv, yv, zv, xr, yr);
}

fn decode_pass_h(c: LocalCoords5DH, pb_u: u32, lb_u: u32, step_u: u32) -> LocalParticleStateH {
    let bp: u32 = hp.params.x;
    let bl: u32 = hp.params.y;
    let ks: u32 = hp.params.z;
    let da: f32 = (A_MAX - A_MIN) / f32(ks - 1u);
    let inv_da: f32 = f32(ks - 1u) / (A_MAX - A_MIN);
    let neg_amin_inv_da: f32 = -A_MIN * inv_da;
    let p_shift: u32 = 32u - bp;
    let l_shift: u32 = 32u - bl;
    let p_half: u32 = 1u << (31u - bp);
    let l_half: u32 = 1u << (31u - bl);

    let px_hi: f32 = c.xv * c.xv;
    let px_lo: f32 = fma(c.xv, c.xv, -px_hi);
    let py_hi: f32 = c.yv * c.yv;
    let py_lo: f32 = fma(c.yv, c.yv, -py_hi);
    let mx_p: f32 = max(px_hi, py_hi);
    let mn_p: f32 = min(px_hi, py_hi);
    let s_u: f32 = mx_p + mn_p;
    let u_lo_r: f32 = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    let du_hi: f32 = 0.5 - s_u;
    let du_lo: f32 = ((0.5 - du_hi) - s_u) - u_lo_r;
    let d_hi: f32 = du_hi + du_lo;
    let d_lo: f32 = du_lo - (d_hi - du_hi);

    let u_r: f32 = s_u + u_lo_r;
    let zv2: f32 = c.zv * c.zv;
    let a2: f32 = fma(d_hi, d_hi, fma(2.0 * d_hi, d_lo, fma(u_lo_r, zv2, s_u * zv2)));

    let inv_r: f32 = rsqrt_nr(u_r);
    let inv_a: f32 = rsqrt_nr(a2);

    let y_th: f32 = c.zv * (u_r * inv_r);
    let a_m0: f32 = a2 * inv_a;
    let a_meas: f32 = fma(0.5 * inv_a, fma(-a_m0, a_m0, a2), a_m0);

    let sh_i: i32 = clamp(i32(round(fma(a_meas, inv_da, neg_amin_inv_da))), 0, i32(ks) - 1);
    let sh_rec: u32 = u32(sh_i);

    let lam_m_u: u32 = atan2_u32_from_invnorm(c.xv, c.yv, inv_r);
    let kl_rec: u32 = ((lam_m_u - (lb_u + step_u * SWIRL_U32_DT) + l_half) >> l_shift) & ((1u << bl) - 1u);

    let th_m_u: u32 = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    let a_rec: f32 = fma(f32(sh_rec), da, A_MIN);
    let oma_r: f32 = 0.5 - a_rec;
    let inv_r_r: f32 = inverseSqrt(oma_r);
    let z_r: f32 = (oma_r * inv_r_r - hp.poly_om_4_r.y) * hp.poly_om_4_r.z;
    let psi_m_u: u32 = th_m_u + bitcast<u32>(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true));
    let om_u_r: u32 = eval_om_u32(z_r);
    let kp_rec: u32 = ((psi_m_u - (pb_u + step_u * om_u_r) + p_half) >> p_shift) & ((1u << bp) - 1u);

    let sec_rec: u32 = select(0u, decode_vessel_sec(c.xr, c.yr), hp.params.w != 0u);
    return LocalParticleStateH(kp_rec, kl_rec, sh_rec, sec_rec);
}

fn rv32_encode_word_h(word32: u32, slot_index: u32, step: u32) -> ParticleWordH {
    let s1: u32 = slot_index + 1u;
    let pb_u: u32 = s1 * 2654435761u;
    let lb_u: u32 = s1 * 2246822519u;
    let ps = LocalParticleStateH(word32 & 0xFFFFu, (word32 >> 16u) & 0xFFFFu, 0u, 0u);
    let c = encode_pass_h(ps, pb_u, lb_u, (step % 900u) + 1u);
    return ParticleWordH(c.xv, c.yv, c.zv, c.xr, c.yr, step);
}

fn rv32_decode_word_h(pw: ParticleWordH, slot_index: u32) -> u32 {
    let s1: u32 = slot_index + 1u;
    let pb_u: u32 = s1 * 2654435761u;
    let lb_u: u32 = s1 * 2246822519u;
    let c = LocalCoords5DH(pw.xv, pw.yv, pw.zv, pw.xr, pw.yr);
    let rec = decode_pass_h(c, pb_u, lb_u, (pw.step % 900u) + 1u);
    return (rec.kp & 0xFFFFu) | ((rec.kl & 0xFFFFu) << 16u);
}

// ============================================================================
// Zero-Atomic Word-Aligned On-Chip SRAM & A0 LUT5 / LUT3 Wavefront Evaluators
// ============================================================================
fn a0_get_bit(w: u32) -> u32 {
    return (tg_sig[w >> 5u] >> (w & 31u)) & 1u;
}

fn a0_read_ref(r: u32) -> u32 {
    return a0_get_bit(r & 0x7FFFu) ^ ((r >> 15u) & 1u);
}

fn a0_read_bus_addr_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let r: u32 = cfg.bus_mem_addr[i >> 2u][i & 3u];
        v = v | (a0_read_ref(r) << i);
    }
    return v;
}

fn a0_read_bus_wdata_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let r: u32 = cfg.bus_mem_wdata[i >> 2u][i & 3u];
        v = v | (a0_read_ref(r) << i);
    }
    return v;
}

fn a0_read_pc_tg() -> u32 {
    let pc_off: u32 = cfg.bus2.y;
    let w0: u32 = 3u + (pc_off >> 5u);
    let sh: u32 = pc_off & 31u;
    if (sh == 0u) {
        return tg_sig[w0];
    }
    return (tg_sig[w0] >> sh) | (tg_sig[w0 + 1u] << (32u - sh));
}

fn eval_lut5_bit(luts_off: u32, lut_idx: u32) -> u32 {
    let p: u32 = luts_off + (lut_idx << 2u);
    let w0: u32 = ir_tables[p];
    let w1: u32 = ir_tables[p + 1u];
    let w2: u32 = ir_tables[p + 2u];
    let tt: u32 = ir_tables[p + 3u];
    let idx: u32 = a0_get_bit(w0 >> 16u)
                 | (a0_get_bit(w1 & 0xFFFFu) << 1u)
                 | (a0_get_bit(w1 >> 16u) << 2u)
                 | (a0_get_bit(w2 & 0xFFFFu) << 3u)
                 | (a0_get_bit(w2 >> 16u) << 4u);
    return (tt >> idx) & 1u;
}

fn eval_lut3_bit(luts_off: u32, lut_idx: u32) -> u32 {
    let p: u32 = luts_off + (lut_idx << 1u);
    let w0: u32 = ir_tables[p];
    let w1: u32 = ir_tables[p + 1u];
    let d_p: u32 = w0 & 0xFFFFu;
    let a_p: u32 = w0 >> 16u;
    let b_p: u32 = w1 & 0xFFFFu;
    let c_p: u32 = w1 >> 16u;
    let a: u32 = a0_get_bit(a_p & 0x3FFFu);
    let b: u32 = a0_get_bit(b_p & 0x3FFFu);
    let c: u32 = a0_get_bit(c_p & 0x3FFFu);
    let imm: u32 = (d_p >> 14u)
                 | ((a_p >> 14u) << 2u)
                 | ((b_p >> 14u) << 4u)
                 | ((c_p >> 14u) << 6u);
    let idx: u32 = (a << 2u) | (b << 1u) | c;
    return (imm >> idx) & 1u;
}

// A0 LUT5 wavefront evaluator: 35 workgroupBarrier() stages across fetch+pre+post (vs 503!)
fn a0_eval_lut5_phase_tg(
    luts_off: u32,
    levels_off: u32,
    epochs_off: u32,
    num_epochs: u32,
    tid: u32
) {
    for (var ep: u32 = 0u; ep < num_epochs; ep = ep + 1u) {
        let eidx: u32 = epochs_off + (ep << 2u);
        let kind: u32 = ir_tables[eidx];
        let first_lvl: u32 = ir_tables[eidx + 1u];
        let num_lvls: u32 = ir_tables[eidx + 2u];
        if (kind == 0u) {
            let lidx: u32 = levels_off + (first_lvl << 2u);
            let base: u32 = ir_tables[lidx];
            let cnt: u32 = ir_tables[lidx + 1u];
            let first_word: u32 = ir_tables[lidx + 3u];
            let num_words: u32 = (cnt + 31u) >> 5u;
            for (var wi: u32 = tid; wi < num_words; wi = wi + WG_SIZE) {
                let k0: u32 = wi << 5u;
                let k_end: u32 = min(k0 + 32u, cnt);
                var acc: u32 = 0u;
                for (var k: u32 = k0; k < k_end; k = k + 1u) {
                    acc = acc | (eval_lut5_bit(luts_off, base + k) << (k - k0));
                }
                tg_sig[first_word + wi] = acc;
            }
        } else {
            if (tid == 0u) {
                for (var lv: u32 = 0u; lv < num_lvls; lv = lv + 1u) {
                    let lidx: u32 = levels_off + ((first_lvl + lv) << 2u);
                    let base: u32 = ir_tables[lidx];
                    let cnt: u32 = ir_tables[lidx + 1u];
                    let first_dst: u32 = ir_tables[lidx + 2u];
                    if (cnt > 0u) {
                        var cur_w: u32 = first_dst >> 5u;
                        var acc: u32 = tg_sig[cur_w];
                        for (var k: u32 = 0u; k < cnt; k = k + 1u) {
                            let dst: u32 = first_dst + k;
                            let widx: u32 = dst >> 5u;
                            if (widx != cur_w) {
                                tg_sig[cur_w] = acc;
                                cur_w = widx;
                                acc = tg_sig[cur_w];
                            }
                            let bit: u32 = eval_lut5_bit(luts_off, base + k);
                            let bpos: u32 = dst & 31u;
                            acc = (acc & ~(1u << bpos)) | (bit << bpos);
                        }
                        tg_sig[cur_w] = acc;
                    }
                }
            }
        }
        workgroupBarrier();
    }
}

// A0 LUT3 wavefront evaluator: 50 workgroupBarrier() stages across fetch+pre+post (vs 503!)
fn a0_eval_lut3_phase_tg(
    luts_off: u32,
    levels_off: u32,
    epochs_off: u32,
    num_epochs: u32,
    tid: u32
) {
    for (var ep: u32 = 0u; ep < num_epochs; ep = ep + 1u) {
        let eidx: u32 = epochs_off + (ep << 2u);
        let kind: u32 = ir_tables[eidx];
        let first_lvl: u32 = ir_tables[eidx + 1u];
        let num_lvls: u32 = ir_tables[eidx + 2u];
        if (kind == 0u) {
            let lidx: u32 = levels_off + (first_lvl << 2u);
            let base: u32 = ir_tables[lidx];
            let cnt: u32 = ir_tables[lidx + 1u];
            let first_word: u32 = ir_tables[lidx + 3u];
            let num_words: u32 = (cnt + 31u) >> 5u;
            for (var wi: u32 = tid; wi < num_words; wi = wi + WG_SIZE) {
                let k0: u32 = wi << 5u;
                let k_end: u32 = min(k0 + 32u, cnt);
                var acc: u32 = 0u;
                for (var k: u32 = k0; k < k_end; k = k + 1u) {
                    acc = acc | (eval_lut3_bit(luts_off, base + k) << (k - k0));
                }
                tg_sig[first_word + wi] = acc;
            }
        } else {
            if (tid == 0u) {
                for (var lv: u32 = 0u; lv < num_lvls; lv = lv + 1u) {
                    let lidx: u32 = levels_off + ((first_lvl + lv) << 2u);
                    let base: u32 = ir_tables[lidx];
                    let cnt: u32 = ir_tables[lidx + 1u];
                    let first_dst: u32 = ir_tables[lidx + 2u];
                    if (cnt > 0u) {
                        var cur_w: u32 = first_dst >> 5u;
                        var acc: u32 = tg_sig[cur_w];
                        for (var k: u32 = 0u; k < cnt; k = k + 1u) {
                            let dst: u32 = first_dst + k;
                            let widx: u32 = dst >> 5u;
                            if (widx != cur_w) {
                                tg_sig[cur_w] = acc;
                                cur_w = widx;
                                acc = tg_sig[cur_w];
                            }
                            let bit: u32 = eval_lut3_bit(luts_off, base + k);
                            let bpos: u32 = dst & 31u;
                            acc = (acc & ~(1u << bpos)) | (bit << bpos);
                        }
                        tg_sig[cur_w] = acc;
                    }
                }
            }
        }
        workgroupBarrier();
    }
}

// 32-lane word-parallel AQ-8R 4-phase x 3-pass master-slave latch relaxation
fn aq8r_relax_word32(d_word: u32, q_in: u32) -> u32 {
    var q: u32 = q_in;
    var qb: u32 = ~q_in;
    var qm: u32 = q;
    var qmb: u32 = qb;

    // Phase 1: (phi1=1, phi2=0) x 3 passes
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        let sm: u32 = ~d_word;
        let rm: u32 = ~sm;
        qm = ~(sm & qmb);
        qmb = ~(rm & qm);
        q = ~qb;
        qb = ~q;
    }
    // Phase 2: (phi1=0, phi2=0) x 3 passes
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        q = ~qb;
        qb = ~q;
    }
    // Phase 3: (phi1=0, phi2=1) x 3 passes
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        let ss: u32 = ~qm;
        let rs: u32 = ~ss;
        q = ~(ss & qb);
        qb = ~(rs & q);
    }
    // Phase 4: (phi1=0, phi2=0) x 3 passes
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        q = ~qb;
        qb = ~q;
    }
    return q;
}

// Fused Phase 4 (32-lane AQ-8R relax) + Phase 5 (Pass H core particle re-encode)
// Reads unmodified tg_sig (zero aliasing!) and writes core_coords[w] directly.
fn a0_settle_and_encode_core_h(tid: u32, base_step: u32) {
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;
    let din_off: u32 = cfg.ir_off1.z;

    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let base_li: u32 = w * 32u;
        let count: u32 = min(32u, total_latches - base_li);
        var d_word: u32 = 0u;
        for (var k: u32 = 0u; k < count; k = k + 1u) {
            let li: u32 = base_li + k;
            let packed: u32 = ir_tables[din_off + (li >> 1u)];
            let ref_u16: u32 = select(packed & 0xFFFFu, packed >> 16u, (li & 1u) != 0u);
            d_word = d_word | (a0_read_ref(ref_u16) << k);
        }
        let q_prev: u32 = tg_sig[3u + w];
        var q_next: u32 = aq8r_relax_word32(d_word, q_prev);
        if (count < 32u) {
            q_next = q_next & ((1u << count) - 1u);
        }
        core_coords[w] = rv32_encode_word_h(q_next, RV32_CORE_SLOT_BASE + w, base_step + w);
    }
    storageBarrier();
    workgroupBarrier();
}

// ============================================================================
// GPU-Private Particle Memory Read / Write Primitives (Pass H)
// ============================================================================
fn gpu_read_leaf_h(widx: u32) -> u32 {
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        let pw = rv32_encode_word_h(0u, widx, step);
        let dec: u32 = rv32_decode_word_h(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        inc_mem_roundtrip_ops(1u);
        return dec;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    var pw: ParticleWordH = ram_pool[pool_idx];
    if (pw.step == 0u) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        pw = rv32_encode_word_h(0u, widx, step);
        ram_pool[pool_idx] = pw;
        let dec: u32 = rv32_decode_word_h(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        return dec;
    }
    let dec: u32 = rv32_decode_word_h(pw, widx);
    inc_mem_decode_ops(1u);
    return dec;
}

fn gpu_a13_read_word_h(word_idx: u32) -> u32 {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    let sel_leaf: u32 = gpu_read_leaf_h(w);
    let sib_leaf: u32 = gpu_read_leaf_h(w ^ 1u);
    let out: u32 = a13_addressed_mux_tree(w, cfg.mem0.x, sel_leaf, sib_leaf);
    inc_mem_word_reads(1u);
    inc_mem_junction_evals(cfg.mem1.w);
    return out;
}

fn gpu_load_bytes_h(ofs: u32, size: u32) -> u32 {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let w0: u32 = gpu_a13_read_word_h(widx);
    var val: u32 = 0u;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        let w1: u32 = gpu_a13_read_word_h(widx + 1u);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) { return val & 0xFFu; }
    if (size == 2u) { return val & 0xFFFFu; }
    return val;
}

fn gpu_write_word_masked_h(word_idx: u32, val: u32, byte_mask: u32) -> bool {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    var bit_mask: u32 = 0u;
    var bits_written: u32 = 0u;
    if ((byte_mask & 1u) != 0u) { bit_mask = bit_mask | 0x000000FFu; bits_written = bits_written + 8u; }
    if ((byte_mask & 2u) != 0u) { bit_mask = bit_mask | 0x0000FF00u; bits_written = bits_written + 8u; }
    if ((byte_mask & 4u) != 0u) { bit_mask = bit_mask | 0x00FF0000u; bits_written = bits_written + 8u; }
    if ((byte_mask & 8u) != 0u) { bit_mask = bit_mask | 0xFF000000u; bits_written = bits_written + 8u; }
    if (bit_mask == 0u) { return true; }

    let pidx: u32 = w >> RV32_PAGE_SHIFT_U;
    var phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U && st.allocated_pages >= cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + (w << 2u);
        return false;
    }

    var prev_word: u32 = 0u;
    if (bit_mask != 0xFFFFFFFFu || cfg.dims0.w != 0u) {
        prev_word = gpu_read_leaf_h(w);
    }

    if (phys_page == RV32_UNALLOC_PAGE_U) {
        phys_page = st.allocated_pages;
        st.allocated_pages = phys_page + 1u;
        page_meta[pidx] = phys_page;
        let pbase: u32 = phys_page << RV32_PAGE_SHIFT_U;
        for (var k: u32 = 0u; k < RV32_PAGE_WORDS_U; k = k + 1u) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    let next_word: u32 = (prev_word & ~bit_mask) | (val & bit_mask);
    let step: u32 = st.step_counter;
    st.step_counter = step + 1u;
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_h(next_word, w, step);
    inc_mem_encode_ops(1u);

    let dirty_idx: u32 = cfg.mem0.w + pidx;
    if (page_meta[dirty_idx] == 0u) {
        page_meta[dirty_idx] = 1u;
        st.dirty_pages = st.dirty_pages + 1u;
    }
    if (cfg.dims0.w == 0u) {
        inc_mem_discarded_bits(bits_written);
    } else {
        inc_mem_retained_bits(bits_written);
    }
    inc_mem_word_writes(1u);
    inc_mem_junction_evals(bits_written);
    return true;
}

fn gpu_store_bytes_h(ofs: u32, size: u32, val: u32) -> bool {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let raw_mask: u32 = select(select(0xFu, 0x3u, size == 2u), 0x1u, size == 1u);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_h(widx, val << (lane * 8u), raw_mask << lane);
    }
    let p0: u32 = (widx & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    let p1: u32 = ((widx + 1u) & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    var needed: u32 = 0u;
    if (page_meta[p0] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (p1 != p0 && page_meta[p1] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (st.allocated_pages + needed > cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let mask0: u32 = (raw_mask << lane) & 0xFu;
    let mask1: u32 = (raw_mask >> (4u - lane)) & 0xFu;
    if (!gpu_write_word_masked_h(widx, val << (lane * 8u), mask0)) { return false; }
    return gpu_write_word_masked_h(widx + 1u, val >> ((4u - lane) * 8u), mask1);
}

// ============================================================================
// GPU-Private Page Table, Pool Clear, Bulk Load, Byte Read/Write Kernels
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_init_page_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let num_pages: u32 = cfg.mem0.w;
    if (idx < num_pages) {
        page_meta[idx] = RV32_UNALLOC_PAGE_U;
        page_meta[num_pages + idx] = 0u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_clear_pool_steps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx < hp.op_params.y) {
        ram_pool[hp.op_params.x + idx].step = 0u;
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_alloc_pages() {
    let count: u32 = hp.op_params.x;
    let mark_dirty: u32 = hp.op_params.y;
    let num_pages: u32 = cfg.mem0.w;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pidx: u32 = transfer_buf[i];
        if (pidx >= num_pages) { continue; }
        if (page_meta[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st.allocated_pages >= cfg.mem1.x) {
                st.status_code = RV32_STATUS_POOL_EXHAUSTED;
                return;
            }
            page_meta[pidx] = st.allocated_pages;
            st.allocated_pages = st.allocated_pages + 1u;
        }
        if (mark_dirty != 0u && page_meta[num_pages + pidx] == 0u) {
            page_meta[num_pages + pidx] = 1u;
            st.dirty_pages = st.dirty_pages + 1u;
        }
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_bulk_encode_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= hp.op_params.y) { return; }
    let w: u32 = transfer_buf[idx];
    let widx: u32 = hp.op_params.x + idx;
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) { return; }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        let step: u32 = hp.op_params.z + idx;
        ram_pool[pool_idx] = rv32_encode_word_h(w, widx, step);
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_write_bytes() {
    let base_ofs: u32 = hp.op_params.x;
    let byte_len: u32 = hp.op_params.y;
    st.status_code = RV32_STATUS_OK;
    var i: u32 = 0u;
    while (i < byte_len && ((base_ofs + i) & 3u) != 0u) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_h(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
    while (i + 4u <= byte_len) {
        let b0: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        let i1: u32 = i + 1u;
        let b1: u32 = (transfer_buf[i1 >> 2u] >> ((i1 & 3u) * 8u)) & 0xFFu;
        let i2: u32 = i + 2u;
        let b2: u32 = (transfer_buf[i2 >> 2u] >> ((i2 & 3u) * 8u)) & 0xFFu;
        let i3: u32 = i + 3u;
        let b3: u32 = (transfer_buf[i3 >> 2u] >> ((i3 & 3u) * 8u)) & 0xFFu;
        let w: u32 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        if (!gpu_store_bytes_h(base_ofs + i, 4u, w)) { return; }
        i = i + 4u;
    }
    while (i < byte_len) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_h(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_read_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= hp.op_params.y) { return; }
    let widx: u32 = hp.op_params.x + idx;
    if (widx >= cfg.mem0.y) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordH = ram_pool[pool_idx];
    transfer_buf[idx] = select(rv32_decode_word_h(pw, widx), 0u, pw.step == 0u);
}

// ============================================================================
// GPU Cold Reset Kernel (A0 Bit-Packed Latch Init, Pass H)
// ============================================================================
fn build_a0_reset_latch_word(w: u32) -> u32 {
    let base_li: u32 = w * 32u;
    let count: u32 = min(32u, cfg.dims0.y - base_li);
    let init_word: u32 = ir_tables[cfg.ir_off1.w + w];
    var bits: u32 = 0u;
    let pc_off: u32 = cfg.bus2.y;
    let a0_off: u32 = cfg.bus2.z + 10u * 32u;
    let a1_off: u32 = cfg.bus2.z + 11u * 32u;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let li: u32 = base_li + k;
        var b: u32 = (init_word >> k) & 1u;
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st.reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st.has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st.reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) { bits = bits | (1u << k); }
    }
    return bits;
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_reset_cold(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    if (tid == 0u) {
        st.ext_meip = 0u;
        st.uart_rx_valid = 0u;
        st.uart_rx_byte = 0u;
        st.uart_rx_head = 0u;
        st.uart_rx_tail = 0u;
        st.uart_tx_valid = 0u;
        st.uart_tx_byte = 0u;
        st.uart_tx_count = 0u;
        st.syscon_written = 0u;
        st.syscon_val = 0u;
        st.insn_cyc_carry = 0u;
        st.uart_tail4 = 0u;
        st.uart_nl_hist = 0u;
        st.uart_prev_nl = 1u;
        st.prompt_detected = 0u;
        st.state_mutation_seq = st.state_mutation_seq + 1u;

        st.total_cycles_lo = 0u; st.total_cycles_hi = 0u;
        st.total_instructions_lo = 0u; st.total_instructions_hi = 0u;
        st.total_core_structural_evals_lo = 0u; st.total_core_structural_evals_hi = 0u;
        st.total_core_relax_evals_lo = 0u; st.total_core_relax_evals_hi = 0u;
        st.core_particle_encode_ops_lo = 0u; st.core_particle_encode_ops_hi = 0u;
        st.core_particle_decode_ops_lo = 0u; st.core_particle_decode_ops_hi = 0u;
        st.core_discarded_bits_lo = 0u; st.core_discarded_bits_hi = 0u;
        st.mem_total_word_reads_lo = 0u; st.mem_total_word_reads_hi = 0u;
        st.mem_total_word_writes_lo = 0u; st.mem_total_word_writes_hi = 0u;
        st.mem_total_junction_evals_lo = 0u; st.mem_total_junction_evals_hi = 0u;
        st.mem_particle_encode_ops_lo = 0u; st.mem_particle_encode_ops_hi = 0u;
        st.mem_particle_decode_ops_lo = 0u; st.mem_particle_decode_ops_hi = 0u;
        st.mem_particle_roundtrip_ops_lo = 0u; st.mem_particle_roundtrip_ops_hi = 0u;
        st.mem_discarded_bits_lo = 0u; st.mem_discarded_bits_hi = 0u;
        st.mem_retained_ancilla_bits_lo = 0u; st.mem_retained_ancilla_bits_hi = 0u;
        st.status_code = RV32_STATUS_OK;
        if (st.step_counter == 0u) { st.step_counter = 1u; }
        tg_base_step = st.step_counter;
    }
    workgroupBarrier();

    let base_step: u32 = tg_base_step;
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let bits: u32 = build_a0_reset_latch_word(w);
        let pw = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        core_coords[w] = pw;
        let _ver: u32 = rv32_decode_word_h(pw, RV32_CORE_SLOT_BASE + w);
    }
    storageBarrier();
    workgroupBarrier();

    if (tid == 0u) {
        st.step_counter = base_step + latch_words;
        inc_core_encode_ops(latch_words);
        inc_core_decode_ops(latch_words);
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.xv;
        st.last_core_coords_1 = s0.yv;
        st.last_core_coords_2 = s0.zv;
        st.last_core_coords_3 = s0.xr;
        st.last_core_coords_4 = s0.yr;
        st.last_core_coords_5 = 0.0;
        st.last_core_coord_len = 5u;
    }
}

// ============================================================================
// Shared A0 Fused Multi-Instruction Execution Body (Pass H)
// ============================================================================
fn run_a0_fused_step_h(tid: u32, is_lut5: bool) {
    for (var i: u32 = tid; i < A0_TG_SIG_WORDS; i = i + WG_SIZE) {
        tg_sig[i] = 0u;
    }
    if (tid == 0u) {
        st.batch_instructions = 0u;
        st.batch_cycles = 0u;
        st.status_code = RV32_STATUS_OK;
        tg_done = 0u;
        tg_abort_cycle = 0u;
    }
    workgroupBarrier();

    let max_insns: u32 = st.max_instructions;
    let max_cycs: u32 = st.max_cycles;
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;

    loop {
        if (tid == 0u) {
            if (st.batch_instructions >= max_insns || st.batch_cycles >= max_cycs || st.status_code != RV32_STATUS_OK) {
                tg_done = 1u;
            } else {
                if (st.insn_cyc_carry == 0u) {
                    st.uart_tx_valid = 0u;
                    st.syscon_written = 0u;
                }
                if (st.uart_rx_valid == 0u && st.uart_rx_head != st.uart_rx_tail) {
                    st.uart_rx_byte = uart_io[st.uart_rx_head % RV32_UART_BUF_CAP] & 0xFFu;
                    st.uart_rx_head = st.uart_rx_head + 1u;
                    st.uart_rx_valid = 1u;
                }
                // Word 0: bit 0 = CONST0(0), bit 1 = CONST1(1), bit 2 = MEIP
                tg_sig[0u] = 2u | ((st.ext_meip & 1u) << 2u);
                tg_abort_cycle = 0u;
            }
        }
        if (workgroupUniformLoad(&tg_done) != 0u) { break; }

        // 1. Zero-indirection parallel decode of 51 Pass H core latch particles -> tg_sig[3..53]
        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            tg_sig[3u + w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w);
        }
        if (tid == 0u) {
            inc_core_decode_ops(latch_words);
        }
        workgroupBarrier();

        // 2. Phase 1: A0 contracted comb_fetch (3 barriers LUT5 / 2 barriers LUT3 vs 148!)
        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.ext0.x, cfg.dims1.x, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.ext0.x, cfg.dims1.x, tid);
        }

        if (tid == 0u) {
            if (a0_read_ref(cfg.bus0.x) != 0u) {
                let pc: u32 = a0_read_pc_tg();
                let ir_word: u32 = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u);
                tg_sig[1u] = ir_word;
            }
        }
        workgroupBarrier();

        // 3. Phase 2: A0 contracted comb_pre (24 barriers LUT5 / 36 barriers LUT3 vs 271!)
        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.ext0.y, cfg.dims1.y, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.ext0.y, cfg.dims1.y, tid);
        }

        if (tid == 0u) {
            let addr: u32 = a0_read_bus_addr_tg();
            let sz_code: u32 = a0_read_ref(cfg.bus1.z) | (a0_read_ref(cfg.bus1.w) << 1u);
            let size: u32 = select(select(4u, 2u, sz_code == 1u), 1u, sz_code == 0u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            var mem_val: u32 = 0u;
            if (a0_read_ref(cfg.bus0.y) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size);
            } else if (a0_read_ref(cfg.bus0.z) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st.uart_rx_valid != 0u) {
                        mem_val = st.uart_rx_byte;
                        st.uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | select(0u, 1u, st.uart_rx_valid != 0u);
                }
            }
            tg_sig[2u] = mem_val;
        }
        workgroupBarrier();

        // 4. Phase 3: A0 contracted comb_post (8 barriers LUT5 / 12 barriers LUT3 vs 84!)
        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.ext0.z, cfg.dims1.z, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.ext0.z, cfg.dims1.z, tid);
        }

        if (tid == 0u) {
            if (a0_read_ref(cfg.bus0.w) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                let ok: bool = gpu_store_bytes_h(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata);
                if (!ok && st.status_code == RV32_STATUS_POOL_EXHAUSTED) {
                    tg_abort_cycle = 1u;
                }
            } else if (a0_read_ref(cfg.bus1.x) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                let ch: u32 = wdata & 0xFFu;
                st.uart_tx_valid = 1u;
                st.uart_tx_byte = ch;
                if (st.uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_io[RV32_UART_BUF_CAP + st.uart_tx_count] = ch;
                    st.uart_tx_count = st.uart_tx_count + 1u;
                    if (ch != 0u) {
                        let nl_hist: u32 = ((st.uart_nl_hist << 1u) | st.uart_prev_nl) & 0xFu;
                        let t4: u32 = (st.uart_tail4 << 8u) | ch;
                        st.uart_nl_hist = nl_hist;
                        st.uart_prev_nl = select(0u, 1u, ch == 10u || ch == 13u);
                        st.uart_tail4 = t4;
                        if (st.prompt_detected == 0u &&
                            ((nl_hist >> 3u) & 1u) != 0u &&
                            (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st.prompt_detected = 1u;
                        }
                    }
                } else {
                    st.status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (a0_read_ref(cfg.bus1.y) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                st.syscon_written = 1u;
                st.syscon_val = wdata;
            }
            tg_base_step = st.step_counter;
        }
        if (workgroupUniformLoad(&tg_abort_cycle) != 0u) { break; }

        // 5+6. Fused 32-lane AQ-8R latch relaxation + parallel Pass H core particle re-encode
        a0_settle_and_encode_core_h(tid, tg_base_step);

        // 7. Update exact 64-bit counters & prompt/syscon stop triggers
        if (tid == 0u) {
            st.step_counter = tg_base_step + latch_words;
            inc_core_encode_ops(latch_words);
            inc_core_discarded_bits(total_latches);
            inc_total_cycles(1u);
            st.batch_cycles = st.batch_cycles + 1u;
            inc_core_structural_evals(cfg.mem1.y);
            inc_core_relax_evals(cfg.mem1.z);
            st.state_mutation_seq = st.state_mutation_seq + 1u;

            st.insn_cyc_carry = st.insn_cyc_carry + 1u;
            let retired: bool = (a0_read_ref(cfg.bus2.x) == 0u) || (st.insn_cyc_carry >= 64u);
            if (retired) {
                st.insn_cyc_carry = 0u;
                inc_total_instructions(1u);
                st.batch_instructions = st.batch_instructions + 1u;
                if (st.status_code == RV32_STATUS_OK) {
                    if (st.stop_on_syscon != 0u && st.syscon_written != 0u) {
                        st.status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st.stop_on_prompt != 0u && st.prompt_detected != 0u) {
                        st.status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.xv;
        st.last_core_coords_1 = s0.yv;
        st.last_core_coords_2 = s0.zv;
        st.last_core_coords_3 = s0.xr;
        st.last_core_coords_4 = s0.yr;
        st.last_core_coords_5 = 0.0;
        st.last_core_coord_len = 5u;
    }
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_step_fused_a0_lut5(@builtin(local_invocation_id) lid: vec3<u32>) {
    run_a0_fused_step_h(lid.x, true);
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_step_fused_a0_lut3(@builtin(local_invocation_id) lid: vec3<u32>) {
    run_a0_fused_step_h(lid.x, false);
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS (PASS H)
// ============================================================================
var<private> priv_words: array<u32, 51>;

fn extract_bits_priv(bit_offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        if (((priv_words[li >> 5u] >> (li & 31u)) & 1u) != 0u) {
            v = v | (1u << i);
        }
    }
    return v;
}

@compute @workgroup_size(1)
fn rv32_wgsl_export_snapshot() {
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = 0u; w < latch_words; w = w + 1u) {
        let dec: u32 = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w);
        priv_words[w] = dec;
        transfer_buf[62u + w] = dec;
    }
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        transfer_buf[r] = extract_bits_priv(cfg.bus2.z + r * 32u, 32u);
    }
    transfer_buf[32u] = extract_bits_priv(cfg.bus2.y, 32u);
    transfer_buf[33u] = extract_bits_priv(cfg.bus2.w, 1u);
    transfer_buf[34u] = extract_bits_priv(cfg.arch0.x, 1u);
    transfer_buf[35u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch0.y, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch0.z, 1u) != 0u) |
        select(0u, 3u << 11u, extract_bits_priv(cfg.arch0.w, 1u) != 0u);
    transfer_buf[36u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch1.x, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch1.y, 1u) != 0u) |
        select(0u, 1u << 11u, extract_bits_priv(cfg.arch1.z, 1u) != 0u);
    transfer_buf[37u] =
        (extract_bits_priv(cfg.arch1.w, cfg.arch2.x) << 2u) |
        extract_bits_priv(cfg.arch2.y, 1u);
    transfer_buf[38u] = extract_bits_priv(cfg.arch2.z, cfg.arch2.w);
    transfer_buf[39u] =
        select(0u, 1u, extract_bits_priv(cfg.arch3.x, 1u) != 0u) |
        select(0u, 4u, extract_bits_priv(cfg.arch3.y, 1u) != 0u);
    transfer_buf[40u] = extract_bits_priv(cfg.arch3.z, 32u);
    transfer_buf[41u] = extract_bits_priv(cfg.arch3.w, cfg.arch4.x) << 2u;
    transfer_buf[42u] = extract_bits_priv(cfg.arch4.y, 32u);
    transfer_buf[43u] = extract_bits_priv(cfg.arch4.z, 32u);
    transfer_buf[44u] = extract_bits_priv(cfg.arch4.w, 32u);
    transfer_buf[45u] = extract_bits_priv(cfg.arch4.w + 32u, 32u);
    transfer_buf[46u] = extract_bits_priv(cfg.arch5.x, 32u);
    transfer_buf[47u] = extract_bits_priv(cfg.arch5.x + 32u, 32u);
    transfer_buf[48u] = extract_bits_priv(cfg.arch5.y, 32u);
    transfer_buf[49u] = extract_bits_priv(cfg.arch5.y + 32u, 32u);
    transfer_buf[50u] = extract_bits_priv(cfg.arch5.z, 32u);
    transfer_buf[51u] = extract_bits_priv(cfg.arch5.z + 32u, 32u);
    transfer_buf[52u] = extract_bits_priv(cfg.arch5.w, 1u);
    transfer_buf[53u] = extract_bits_priv(cfg.arch6.x, 1u);
    transfer_buf[54u] = extract_bits_priv(cfg.arch6.y, cfg.arch6.z) << 2u;
    transfer_buf[55u] = st.ext_meip;
    transfer_buf[56u] = st.uart_rx_valid;
    transfer_buf[57u] = st.uart_rx_byte;
    transfer_buf[58u] = st.uart_tx_valid;
    transfer_buf[59u] = st.uart_tx_byte;
    transfer_buf[60u] = st.syscon_val;
    transfer_buf[61u] = st.syscon_written;
}

@compute @workgroup_size(256)
fn rv32_wgsl_export_ram(@builtin(global_invocation_id) gid: vec3<u32>) {
    let widx: u32 = gid.x;
    if (widx >= cfg.mem0.y) { return; }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[widx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordH = ram_pool[pool_idx];
    transfer_buf[widx] = select(rv32_decode_word_h(pw, widx), 0u, pw.step == 0u);
}
`,n=`// ============================================================================
// Aquarius Wave 008 — A0 Contracted LUT5 & LUT3 WebGPU WGSL RV32IMA Kernels
// Codec Family: Pass D (16 b/p alphabet, 2 x 3D particles/word, 28 B/word)
//
// Standard WebGPU 1.0 WGSL (zero extensions; <= 8 storage buffers;
// 1,812 B zero-atomic word-aligned workgroup SRAM <= 16,384 B minimum;
// pipeline-overridable \`override WG_SIZE\` adaptive occupancy).
// ============================================================================

override WG_SIZE: u32 = 64u;

const RV32_RAM_BASE_U: u32 = 0x80000000u;
const RV32_UART_BASE_U: u32 = 0x10000000u;
const RV32_PAGE_WORDS_U: u32 = 1024u;
const RV32_PAGE_SHIFT_U: u32 = 10u;
const RV32_PAGE_MASK_U: u32 = 1023u;
const RV32_UNALLOC_PAGE_U: u32 = 0xFFFFFFFFu;
const RV32_CORE_SLOT_BASE: u32 = 0x70000000u;
const RV32_UART_BUF_CAP: u32 = 4096u;
const RV32_LATCH_WORDS_U: u32 = 51u;
const A0_TG_SIG_WORDS: u32 = 448u;

const RV32_STATUS_OK: u32 = 0u;
const RV32_STATUS_POOL_EXHAUSTED: u32 = 1u;
const RV32_STATUS_RAM_OOB: u32 = 2u;
const RV32_STATUS_UART_TX_FULL: u32 = 3u;
const RV32_STATUS_SYSCON_STOP: u32 = 4u;
const RV32_STATUS_PROMPT_REACHED: u32 = 5u;

const PROMPT_TILDE_HASH: u32 = 0x7e202320u;
const PROMPT_SLASH_HASH: u32 = 0x2f202320u;

// Pass D exact geometric constants (matching pass_d.metal & browserGeometryCodec.ts)
const TAU_F: f32 = 6.28318530717958647692;
const PI_F: f32 = 3.14159265358979323846;
const HALF_PI_F: f32 = 1.57079632679489661923;
const INV_TAU_F: f32 = 0.15915494309189533577;
const R_VESSEL_F: f32 = 1.60;
const INV_R_VESSEL2_F: f32 = 0.390625;
const H_VESSEL_F: f32 = 0.96;
const SWIRL_TURN_DT_F: f32 = 0.006666666666666667;
const TABLE_W: u32 = 2048u;
const INV_TAU_TAB_F: f32 = 325.94932345220167;

struct Rv32GpuConfig {
    dims0: vec4<u32>,
    dims1: vec4<u32>,
    mem0: vec4<u32>,
    mem1: vec4<u32>,
    ir_off0: vec4<u32>,
    ir_off1: vec4<u32>,
    ext0: vec4<u32>,
    ext1: vec4<u32>,
    bus0: vec4<u32>,
    bus1: vec4<u32>,
    bus2: vec4<u32>,
    arch0: vec4<u32>,
    arch1: vec4<u32>,
    arch2: vec4<u32>,
    arch3: vec4<u32>,
    arch4: vec4<u32>,
    arch5: vec4<u32>,
    arch6: vec4<u32>,
    bus_mem_addr: array<vec4<u32>, 8>,
    bus_mem_wdata: array<vec4<u32>, 8>,
}

struct PassDUniforms {
    shell0: vec4<f32>,
    vessel0: vec4<f32>,
    vessel1: vec4<f32>,
    table_offs: vec4<u32>,
    op_params: vec4<u32>,
}

struct ParticleWordD {
    x0: f32,
    y0: f32,
    z0: f32,
    x1: f32,
    y1: f32,
    z1: f32,
    step: u32,
}

struct Rv32GpuState {
    max_instructions: u32,
    max_cycles: u32,
    stop_on_syscon: u32,
    stop_on_prompt: u32,
    reset_entry_pc: u32,
    reset_dtb_pa: u32,
    has_linux_dtb: u32,
    batch_instructions: u32,
    batch_cycles: u32,
    status_code: u32,
    fault_addr: u32,
    step_counter: u32,
    allocated_pages: u32,
    dirty_pages: u32,
    ext_meip: u32,
    uart_rx_valid: u32,
    uart_rx_byte: u32,
    uart_rx_head: u32,
    uart_rx_tail: u32,
    uart_tx_valid: u32,
    uart_tx_byte: u32,
    uart_tx_count: u32,
    syscon_written: u32,
    syscon_val: u32,
    insn_cyc_carry: u32,
    uart_tail4: u32,
    uart_nl_hist: u32,
    uart_prev_nl: u32,
    prompt_detected: u32,
    state_mutation_seq: u32,

    total_cycles_lo: u32,
    total_cycles_hi: u32,
    total_instructions_lo: u32,
    total_instructions_hi: u32,
    total_core_structural_evals_lo: u32,
    total_core_structural_evals_hi: u32,
    total_core_relax_evals_lo: u32,
    total_core_relax_evals_hi: u32,
    core_particle_encode_ops_lo: u32,
    core_particle_encode_ops_hi: u32,
    core_particle_decode_ops_lo: u32,
    core_particle_decode_ops_hi: u32,
    core_discarded_bits_lo: u32,
    core_discarded_bits_hi: u32,
    mem_total_word_reads_lo: u32,
    mem_total_word_reads_hi: u32,
    mem_total_word_writes_lo: u32,
    mem_total_word_writes_hi: u32,
    mem_total_junction_evals_lo: u32,
    mem_total_junction_evals_hi: u32,
    mem_particle_encode_ops_lo: u32,
    mem_particle_encode_ops_hi: u32,
    mem_particle_decode_ops_lo: u32,
    mem_particle_decode_ops_hi: u32,
    mem_particle_roundtrip_ops_lo: u32,
    mem_particle_roundtrip_ops_hi: u32,
    mem_discarded_bits_lo: u32,
    mem_discarded_bits_hi: u32,
    mem_retained_ancilla_bits_lo: u32,
    mem_retained_ancilla_bits_hi: u32,

    last_core_coords_0: f32,
    last_core_coords_1: f32,
    last_core_coords_2: f32,
    last_core_coords_3: f32,
    last_core_coords_4: f32,
    last_core_coords_5: f32,
    last_core_coord_len: u32,
    pad_tail: u32,
}

@group(0) @binding(0) var<uniform> cfg: Rv32GpuConfig;
@group(0) @binding(1) var<uniform> dc: PassDUniforms;
@group(0) @binding(2) var<storage, read> ir_tables: array<u32>;
@group(0) @binding(3) var<storage, read> geom_tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> core_coords: array<ParticleWordD>;
@group(0) @binding(5) var<storage, read_write> page_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> ram_pool: array<ParticleWordD>;
@group(0) @binding(7) var<storage, read_write> uart_io: array<u32>;
@group(0) @binding(8) var<storage, read_write> st: Rv32GpuState;

@group(1) @binding(0) var<storage, read_write> transfer_buf: array<u32>;

// Zero-atomic word-aligned on-chip signal SRAM (1,792 B) + 5 uniform scalars (20 B) = 1,812 B
var<workgroup> tg_sig: array<u32, 448>;
var<workgroup> tg_bus_addr: u32;
var<workgroup> tg_bus_size: u32;
var<workgroup> tg_done: u32;
var<workgroup> tg_abort_cycle: u32;
var<workgroup> tg_base_step: u32;

// ============================================================================
// 64-bit Counter Helpers
// ============================================================================
fn add_u64_pair(lo: u32, hi: u32, delta: u32) -> vec2<u32> {
    let next_lo: u32 = lo + delta;
    let carry: u32 = select(0u, 1u, next_lo < lo);
    return vec2<u32>(next_lo, hi + carry);
}

fn inc_total_cycles(delta: u32) {
    let v = add_u64_pair(st.total_cycles_lo, st.total_cycles_hi, delta);
    st.total_cycles_lo = v.x; st.total_cycles_hi = v.y;
}
fn inc_total_instructions(delta: u32) {
    let v = add_u64_pair(st.total_instructions_lo, st.total_instructions_hi, delta);
    st.total_instructions_lo = v.x; st.total_instructions_hi = v.y;
}
fn inc_core_structural_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_structural_evals_lo, st.total_core_structural_evals_hi, delta);
    st.total_core_structural_evals_lo = v.x; st.total_core_structural_evals_hi = v.y;
}
fn inc_core_relax_evals(delta: u32) {
    let v = add_u64_pair(st.total_core_relax_evals_lo, st.total_core_relax_evals_hi, delta);
    st.total_core_relax_evals_lo = v.x; st.total_core_relax_evals_hi = v.y;
}
fn inc_core_encode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_encode_ops_lo, st.core_particle_encode_ops_hi, delta);
    st.core_particle_encode_ops_lo = v.x; st.core_particle_encode_ops_hi = v.y;
}
fn inc_core_decode_ops(delta: u32) {
    let v = add_u64_pair(st.core_particle_decode_ops_lo, st.core_particle_decode_ops_hi, delta);
    st.core_particle_decode_ops_lo = v.x; st.core_particle_decode_ops_hi = v.y;
}
fn inc_core_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.core_discarded_bits_lo, st.core_discarded_bits_hi, delta);
    st.core_discarded_bits_lo = v.x; st.core_discarded_bits_hi = v.y;
}
fn inc_mem_word_reads(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_reads_lo, st.mem_total_word_reads_hi, delta);
    st.mem_total_word_reads_lo = v.x; st.mem_total_word_reads_hi = v.y;
}
fn inc_mem_word_writes(delta: u32) {
    let v = add_u64_pair(st.mem_total_word_writes_lo, st.mem_total_word_writes_hi, delta);
    st.mem_total_word_writes_lo = v.x; st.mem_total_word_writes_hi = v.y;
}
fn inc_mem_junction_evals(delta: u32) {
    let v = add_u64_pair(st.mem_total_junction_evals_lo, st.mem_total_junction_evals_hi, delta);
    st.mem_total_junction_evals_lo = v.x; st.mem_total_junction_evals_hi = v.y;
}
fn inc_mem_encode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_encode_ops_lo, st.mem_particle_encode_ops_hi, delta);
    st.mem_particle_encode_ops_lo = v.x; st.mem_particle_encode_ops_hi = v.y;
}
fn inc_mem_decode_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_decode_ops_lo, st.mem_particle_decode_ops_hi, delta);
    st.mem_particle_decode_ops_lo = v.x; st.mem_particle_decode_ops_hi = v.y;
}
fn inc_mem_roundtrip_ops(delta: u32) {
    let v = add_u64_pair(st.mem_particle_roundtrip_ops_lo, st.mem_particle_roundtrip_ops_hi, delta);
    st.mem_particle_roundtrip_ops_lo = v.x; st.mem_particle_roundtrip_ops_hi = v.y;
}
fn inc_mem_discarded_bits(delta: u32) {
    let v = add_u64_pair(st.mem_discarded_bits_lo, st.mem_discarded_bits_hi, delta);
    st.mem_discarded_bits_lo = v.x; st.mem_discarded_bits_hi = v.y;
}
fn inc_mem_retained_bits(delta: u32) {
    let v = add_u64_pair(st.mem_retained_ancilla_bits_lo, st.mem_retained_ancilla_bits_hi, delta);
    st.mem_retained_ancilla_bits_lo = v.x; st.mem_retained_ancilla_bits_hi = v.y;
}

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
fn a13_mux4_bitsliced(s_mask: u32, x0: u32, x1: u32) -> u32 {
    let not_s: u32 = ~(s_mask & s_mask);
    let g0: u32 = ~(x0 & not_s);
    let g1: u32 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

fn a13_addressed_mux_tree(word_idx: u32, addr_bits: u32, sel_leaf: u32, sib_leaf: u32) -> u32 {
    let s0: bool = (word_idx & 1u) != 0u;
    let s0_mask: u32 = select(0u, 0xFFFFFFFFu, s0);
    var cur: u32 = select(
        a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf),
        a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf),
        s0
    );
    for (var lvl: u32 = 1u; lvl < addr_bits; lvl = lvl + 1u) {
        let s: bool = ((word_idx >> lvl) & 1u) != 0u;
        let s_mask: u32 = select(0u, 0xFFFFFFFFu, s);
        cur = select(
            a13_mux4_bitsliced(s_mask, cur, 0u),
            a13_mux4_bitsliced(s_mask, 0u, cur),
            s
        );
    }
    return cur;
}

// ============================================================================
// Pass D Exact 16 b/p Codec (reused verbatim from pass_d.metal & browserGeometryCodec.ts)
// ============================================================================
fn lookup_f2_turns(tab_off: u32, turns: f32) -> f32 {
    let u: f32 = turns * f32(TABLE_W);
    let fl: f32 = floor(u);
    let i0: u32 = bitcast<u32>(i32(fl)) & (TABLE_W - 1u);
    let frac: f32 = u - fl;
    let idx: u32 = tab_off + (i0 << 1u);
    let px: f32 = bitcast<f32>(geom_tables[idx]);
    let py: f32 = bitcast<f32>(geom_tables[idx + 1u]);
    return fma(frac, py, px);
}

fn atan2_fast_pos(y: f32, x: f32) -> f32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mx: f32 = max(ax, ay);
    let mn: f32 = min(ax, ay);
    let a: f32 = mn / mx;
    let s: f32 = a * a;
    var r: f32 = fma(0.0208351, s, -0.0851330);
    r = fma(r, s, 0.1801410);
    r = fma(r, s, -0.3302995);
    r = fma(r, s, 0.9998660);
    r = r * a;
    if (ay > ax) { r = HALF_PI_F - r; }
    if (x < 0.0) { r = PI_F - r; }
    if (y < 0.0) { r = TAU_F - r; }
    return r;
}

fn encode_pass_d_16(word_in: u32, pb_t: f32, lb_t: f32, om_t: f32, sw_t: f32) -> vec3<f32> {
    let kp: u32 = word_in & 255u;
    let kl: u32 = (word_in >> 8u) & 255u;
    let psi_t: f32 = fma(f32(kp), 1.0 / 256.0, pb_t) + om_t;
    let theta: f32 = lookup_f2_turns(dc.table_offs.x, psi_t);
    let sn: f32 = sin(theta);
    let cs: f32 = cos(theta);
    let u: f32 = max(fma(-dc.shell0.x, cs, 0.5), 1e-6);
    let rsu: f32 = inverseSqrt(u);
    let su: f32 = u * rsu;
    let w: f32 = (dc.shell0.x * sn) * rsu;

    var lam_t: f32 = fma(f32(kl), 1.0 / 256.0, lb_t) + sw_t;
    lam_t = lam_t - floor(lam_t);
    let lam_rad: f32 = lam_t * TAU_F;
    let snl: f32 = sin(lam_rad);
    let csl: f32 = cos(lam_rad);

    let suR: f32 = su * R_VESSEL_F;
    let xl: f32 = suR * snl;
    let yl: f32 = suR * csl;
    let zl: f32 = w * H_VESSEL_F;
    let xw: f32 = fma(xl, dc.vessel0.y, fma(-yl, dc.vessel0.z, dc.vessel0.w));
    let yw: f32 = fma(xl, dc.vessel0.z, fma(yl, dc.vessel0.y, dc.vessel1.x));
    return vec3<f32>(xw, yw, zl);
}

fn decode_pass_d_16(pos: vec3<f32>, pb_t: f32, lb_t: f32, om_t: f32, sw_t: f32) -> u32 {
    let dx: f32 = pos.x - dc.vessel0.w;
    let dy: f32 = pos.y - dc.vessel1.x;
    let xl_r: f32 = fma(dx, dc.vessel0.y, dy * dc.vessel0.z);
    let yl_r: f32 = fma(-dx, dc.vessel0.z, dy * dc.vessel0.y);

    let lam_m_t: f32 = atan2_fast_pos(xl_r, yl_r) * INV_TAU_F;
    let tl: f32 = lam_m_t - (lb_t + sw_t);
    let frac_l: f32 = tl - floor(tl);
    var kl_rec: i32 = i32(round(frac_l * 256.0));
    if (kl_rec >= 256) { kl_rec = 0; }

    let u_r: f32 = fma(xl_r, xl_r, yl_r * yl_r) * INV_R_VESSEL2_F;
    let u_rc: f32 = max(u_r, 1e-6);
    let su_r: f32 = u_rc * inverseSqrt(u_rc);
    let cos_th: f32 = fma(-u_r, dc.shell0.y, dc.shell0.z);
    let sin_th: f32 = (pos.z * su_r) * dc.shell0.w;
    let th_meas: f32 = atan2_fast_pos(sin_th, cos_th);

    let u_p: f32 = th_meas * INV_TAU_TAB_F;
    let fl_p: f32 = floor(u_p);
    let j0: u32 = bitcast<u32>(i32(fl_p)) & (TABLE_W - 1u);
    let p_idx: u32 = dc.table_offs.y + (j0 << 1u);
    let ppx: f32 = bitcast<f32>(geom_tables[p_idx]);
    let ppy: f32 = bitcast<f32>(geom_tables[p_idx + 1u]);
    let psi_m_t: f32 = fma(u_p - fl_p, ppy, ppx);

    let tp: f32 = psi_m_t - (pb_t + om_t);
    let frac_p: f32 = tp - floor(tp);
    var kp_rec: i32 = i32(round(frac_p * 256.0));
    if (kp_rec >= 256) { kp_rec = 0; }

    return u32(kp_rec) | (u32(kl_rec) << 8u);
}

fn rv32_encode_word_d(word32: u32, slot_index: u32, step: u32) -> ParticleWordD {
    let sf: f32 = f32((step % 900u) + 1u);
    var om_t: f32 = sf * dc.vessel0.x; om_t = om_t - floor(om_t);
    var sw_t: f32 = sf * SWIRL_TURN_DT_F; sw_t = sw_t - floor(sw_t);
    let s0: u32 = (slot_index * 2u) % 200u;
    let s1: u32 = (slot_index * 2u + 1u) % 200u;
    let pb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s0]);
    let lb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s0]);
    let pb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s1]);
    let lb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s1]);
    let p0 = encode_pass_d_16(word32 & 0xFFFFu, pb0, lb0, om_t, sw_t);
    let p1 = encode_pass_d_16(word32 >> 16u, pb1, lb1, om_t, sw_t);
    return ParticleWordD(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, step);
}

fn rv32_decode_word_d(pw: ParticleWordD, slot_index: u32) -> u32 {
    let sf: f32 = f32((pw.step % 900u) + 1u);
    var om_t: f32 = sf * dc.vessel0.x; om_t = om_t - floor(om_t);
    var sw_t: f32 = sf * SWIRL_TURN_DT_F; sw_t = sw_t - floor(sw_t);
    let s0: u32 = (slot_index * 2u) % 200u;
    let s1: u32 = (slot_index * 2u + 1u) % 200u;
    let pb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s0]);
    let lb0: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s0]);
    let pb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.z + s1]);
    let lb1: f32 = bitcast<f32>(geom_tables[dc.table_offs.w + s1]);
    let lo: u32 = decode_pass_d_16(vec3<f32>(pw.x0, pw.y0, pw.z0), pb0, lb0, om_t, sw_t);
    let hi: u32 = decode_pass_d_16(vec3<f32>(pw.x1, pw.y1, pw.z1), pb1, lb1, om_t, sw_t);
    return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u);
}

// ============================================================================
// Zero-Atomic Word-Aligned On-Chip SRAM & A0 LUT5 / LUT3 Wavefront Evaluators
// ============================================================================
fn a0_get_bit(w: u32) -> u32 {
    return (tg_sig[w >> 5u] >> (w & 31u)) & 1u;
}

fn a0_read_ref(r: u32) -> u32 {
    return a0_get_bit(r & 0x7FFFu) ^ ((r >> 15u) & 1u);
}

fn a0_read_bus_addr_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let r: u32 = cfg.bus_mem_addr[i >> 2u][i & 3u];
        v = v | (a0_read_ref(r) << i);
    }
    return v;
}

fn a0_read_bus_wdata_tg() -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let r: u32 = cfg.bus_mem_wdata[i >> 2u][i & 3u];
        v = v | (a0_read_ref(r) << i);
    }
    return v;
}

fn a0_read_pc_tg() -> u32 {
    let pc_off: u32 = cfg.bus2.y;
    let w0: u32 = 3u + (pc_off >> 5u);
    let sh: u32 = pc_off & 31u;
    if (sh == 0u) {
        return tg_sig[w0];
    }
    return (tg_sig[w0] >> sh) | (tg_sig[w0 + 1u] << (32u - sh));
}

fn eval_lut5_bit(luts_off: u32, lut_idx: u32) -> u32 {
    let p: u32 = luts_off + (lut_idx << 2u);
    let w0: u32 = ir_tables[p];
    let w1: u32 = ir_tables[p + 1u];
    let w2: u32 = ir_tables[p + 2u];
    let tt: u32 = ir_tables[p + 3u];
    let idx: u32 = a0_get_bit(w0 >> 16u)
                 | (a0_get_bit(w1 & 0xFFFFu) << 1u)
                 | (a0_get_bit(w1 >> 16u) << 2u)
                 | (a0_get_bit(w2 & 0xFFFFu) << 3u)
                 | (a0_get_bit(w2 >> 16u) << 4u);
    return (tt >> idx) & 1u;
}

fn eval_lut3_bit(luts_off: u32, lut_idx: u32) -> u32 {
    let p: u32 = luts_off + (lut_idx << 1u);
    let w0: u32 = ir_tables[p];
    let w1: u32 = ir_tables[p + 1u];
    let d_p: u32 = w0 & 0xFFFFu;
    let a_p: u32 = w0 >> 16u;
    let b_p: u32 = w1 & 0xFFFFu;
    let c_p: u32 = w1 >> 16u;
    let a: u32 = a0_get_bit(a_p & 0x3FFFu);
    let b: u32 = a0_get_bit(b_p & 0x3FFFu);
    let c: u32 = a0_get_bit(c_p & 0x3FFFu);
    let imm: u32 = (d_p >> 14u)
                 | ((a_p >> 14u) << 2u)
                 | ((b_p >> 14u) << 4u)
                 | ((c_p >> 14u) << 6u);
    let idx: u32 = (a << 2u) | (b << 1u) | c;
    return (imm >> idx) & 1u;
}

fn a0_eval_lut5_phase_tg(
    luts_off: u32,
    levels_off: u32,
    epochs_off: u32,
    num_epochs: u32,
    tid: u32
) {
    for (var ep: u32 = 0u; ep < num_epochs; ep = ep + 1u) {
        let eidx: u32 = epochs_off + (ep << 2u);
        let kind: u32 = ir_tables[eidx];
        let first_lvl: u32 = ir_tables[eidx + 1u];
        let num_lvls: u32 = ir_tables[eidx + 2u];
        if (kind == 0u) {
            let lidx: u32 = levels_off + (first_lvl << 2u);
            let base: u32 = ir_tables[lidx];
            let cnt: u32 = ir_tables[lidx + 1u];
            let first_word: u32 = ir_tables[lidx + 3u];
            let num_words: u32 = (cnt + 31u) >> 5u;
            for (var wi: u32 = tid; wi < num_words; wi = wi + WG_SIZE) {
                let k0: u32 = wi << 5u;
                let k_end: u32 = min(k0 + 32u, cnt);
                var acc: u32 = 0u;
                for (var k: u32 = k0; k < k_end; k = k + 1u) {
                    acc = acc | (eval_lut5_bit(luts_off, base + k) << (k - k0));
                }
                tg_sig[first_word + wi] = acc;
            }
        } else {
            if (tid == 0u) {
                for (var lv: u32 = 0u; lv < num_lvls; lv = lv + 1u) {
                    let lidx: u32 = levels_off + ((first_lvl + lv) << 2u);
                    let base: u32 = ir_tables[lidx];
                    let cnt: u32 = ir_tables[lidx + 1u];
                    let first_dst: u32 = ir_tables[lidx + 2u];
                    if (cnt > 0u) {
                        var cur_w: u32 = first_dst >> 5u;
                        var acc: u32 = tg_sig[cur_w];
                        for (var k: u32 = 0u; k < cnt; k = k + 1u) {
                            let dst: u32 = first_dst + k;
                            let widx: u32 = dst >> 5u;
                            if (widx != cur_w) {
                                tg_sig[cur_w] = acc;
                                cur_w = widx;
                                acc = tg_sig[cur_w];
                            }
                            let bit: u32 = eval_lut5_bit(luts_off, base + k);
                            let bpos: u32 = dst & 31u;
                            acc = (acc & ~(1u << bpos)) | (bit << bpos);
                        }
                        tg_sig[cur_w] = acc;
                    }
                }
            }
        }
        workgroupBarrier();
    }
}

fn a0_eval_lut3_phase_tg(
    luts_off: u32,
    levels_off: u32,
    epochs_off: u32,
    num_epochs: u32,
    tid: u32
) {
    for (var ep: u32 = 0u; ep < num_epochs; ep = ep + 1u) {
        let eidx: u32 = epochs_off + (ep << 2u);
        let kind: u32 = ir_tables[eidx];
        let first_lvl: u32 = ir_tables[eidx + 1u];
        let num_lvls: u32 = ir_tables[eidx + 2u];
        if (kind == 0u) {
            let lidx: u32 = levels_off + (first_lvl << 2u);
            let base: u32 = ir_tables[lidx];
            let cnt: u32 = ir_tables[lidx + 1u];
            let first_word: u32 = ir_tables[lidx + 3u];
            let num_words: u32 = (cnt + 31u) >> 5u;
            for (var wi: u32 = tid; wi < num_words; wi = wi + WG_SIZE) {
                let k0: u32 = wi << 5u;
                let k_end: u32 = min(k0 + 32u, cnt);
                var acc: u32 = 0u;
                for (var k: u32 = k0; k < k_end; k = k + 1u) {
                    acc = acc | (eval_lut3_bit(luts_off, base + k) << (k - k0));
                }
                tg_sig[first_word + wi] = acc;
            }
        } else {
            if (tid == 0u) {
                for (var lv: u32 = 0u; lv < num_lvls; lv = lv + 1u) {
                    let lidx: u32 = levels_off + ((first_lvl + lv) << 2u);
                    let base: u32 = ir_tables[lidx];
                    let cnt: u32 = ir_tables[lidx + 1u];
                    let first_dst: u32 = ir_tables[lidx + 2u];
                    if (cnt > 0u) {
                        var cur_w: u32 = first_dst >> 5u;
                        var acc: u32 = tg_sig[cur_w];
                        for (var k: u32 = 0u; k < cnt; k = k + 1u) {
                            let dst: u32 = first_dst + k;
                            let widx: u32 = dst >> 5u;
                            if (widx != cur_w) {
                                tg_sig[cur_w] = acc;
                                cur_w = widx;
                                acc = tg_sig[cur_w];
                            }
                            let bit: u32 = eval_lut3_bit(luts_off, base + k);
                            let bpos: u32 = dst & 31u;
                            acc = (acc & ~(1u << bpos)) | (bit << bpos);
                        }
                        tg_sig[cur_w] = acc;
                    }
                }
            }
        }
        workgroupBarrier();
    }
}

fn aq8r_relax_word32(d_word: u32, q_in: u32) -> u32 {
    var q: u32 = q_in;
    var qb: u32 = ~q_in;
    var qm: u32 = q;
    var qmb: u32 = qb;

    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        let sm: u32 = ~d_word;
        let rm: u32 = ~sm;
        qm = ~(sm & qmb);
        qmb = ~(rm & qm);
        q = ~qb;
        qb = ~q;
    }
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        q = ~qb;
        qb = ~q;
    }
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        let ss: u32 = ~qm;
        let rs: u32 = ~ss;
        q = ~(ss & qb);
        qb = ~(rs & q);
    }
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        qm = ~qmb;
        qmb = ~qm;
        q = ~qb;
        qb = ~q;
    }
    return q;
}

fn a0_settle_and_encode_core_d(tid: u32, base_step: u32) {
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;
    let din_off: u32 = cfg.ir_off1.z;

    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let base_li: u32 = w * 32u;
        let count: u32 = min(32u, total_latches - base_li);
        var d_word: u32 = 0u;
        for (var k: u32 = 0u; k < count; k = k + 1u) {
            let li: u32 = base_li + k;
            let packed: u32 = ir_tables[din_off + (li >> 1u)];
            let ref_u16: u32 = select(packed & 0xFFFFu, packed >> 16u, (li & 1u) != 0u);
            d_word = d_word | (a0_read_ref(ref_u16) << k);
        }
        let q_prev: u32 = tg_sig[3u + w];
        var q_next: u32 = aq8r_relax_word32(d_word, q_prev);
        if (count < 32u) {
            q_next = q_next & ((1u << count) - 1u);
        }
        core_coords[w] = rv32_encode_word_d(q_next, RV32_CORE_SLOT_BASE + w, base_step + w);
    }
    storageBarrier();
    workgroupBarrier();
}

// ============================================================================
// GPU-Private Particle Memory Read / Write Primitives (Pass D)
// ============================================================================
fn gpu_read_leaf_d(widx: u32) -> u32 {
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        let pw = rv32_encode_word_d(0u, widx, step);
        let dec: u32 = rv32_decode_word_d(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        inc_mem_roundtrip_ops(1u);
        return dec;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    var pw: ParticleWordD = ram_pool[pool_idx];
    if (pw.step == 0u) {
        let step: u32 = st.step_counter;
        st.step_counter = step + 1u;
        pw = rv32_encode_word_d(0u, widx, step);
        ram_pool[pool_idx] = pw;
        let dec: u32 = rv32_decode_word_d(pw, widx);
        inc_mem_encode_ops(1u);
        inc_mem_decode_ops(1u);
        return dec;
    }
    let dec: u32 = rv32_decode_word_d(pw, widx);
    inc_mem_decode_ops(1u);
    return dec;
}

fn gpu_a13_read_word_d(word_idx: u32) -> u32 {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    let sel_leaf: u32 = gpu_read_leaf_d(w);
    let sib_leaf: u32 = gpu_read_leaf_d(w ^ 1u);
    let out: u32 = a13_addressed_mux_tree(w, cfg.mem0.x, sel_leaf, sib_leaf);
    inc_mem_word_reads(1u);
    inc_mem_junction_evals(cfg.mem1.w);
    return out;
}

fn gpu_load_bytes_d(ofs: u32, size: u32) -> u32 {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let w0: u32 = gpu_a13_read_word_d(widx);
    var val: u32 = 0u;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        let w1: u32 = gpu_a13_read_word_d(widx + 1u);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) { return val & 0xFFu; }
    if (size == 2u) { return val & 0xFFFFu; }
    return val;
}

fn gpu_write_word_masked_d(word_idx: u32, val: u32, byte_mask: u32) -> bool {
    let w: u32 = word_idx & (cfg.mem0.y - 1u);
    var bit_mask: u32 = 0u;
    var bits_written: u32 = 0u;
    if ((byte_mask & 1u) != 0u) { bit_mask = bit_mask | 0x000000FFu; bits_written = bits_written + 8u; }
    if ((byte_mask & 2u) != 0u) { bit_mask = bit_mask | 0x0000FF00u; bits_written = bits_written + 8u; }
    if ((byte_mask & 4u) != 0u) { bit_mask = bit_mask | 0x00FF0000u; bits_written = bits_written + 8u; }
    if ((byte_mask & 8u) != 0u) { bit_mask = bit_mask | 0xFF000000u; bits_written = bits_written + 8u; }
    if (bit_mask == 0u) { return true; }

    let pidx: u32 = w >> RV32_PAGE_SHIFT_U;
    var phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U && st.allocated_pages >= cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + (w << 2u);
        return false;
    }

    var prev_word: u32 = 0u;
    if (bit_mask != 0xFFFFFFFFu || cfg.dims0.w != 0u) {
        prev_word = gpu_read_leaf_d(w);
    }

    if (phys_page == RV32_UNALLOC_PAGE_U) {
        phys_page = st.allocated_pages;
        st.allocated_pages = phys_page + 1u;
        page_meta[pidx] = phys_page;
        let pbase: u32 = phys_page << RV32_PAGE_SHIFT_U;
        for (var k: u32 = 0u; k < RV32_PAGE_WORDS_U; k = k + 1u) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    let next_word: u32 = (prev_word & ~bit_mask) | (val & bit_mask);
    let step: u32 = st.step_counter;
    st.step_counter = step + 1u;
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_d(next_word, w, step);
    inc_mem_encode_ops(1u);

    let dirty_idx: u32 = cfg.mem0.w + pidx;
    if (page_meta[dirty_idx] == 0u) {
        page_meta[dirty_idx] = 1u;
        st.dirty_pages = st.dirty_pages + 1u;
    }
    if (cfg.dims0.w == 0u) {
        inc_mem_discarded_bits(bits_written);
    } else {
        inc_mem_retained_bits(bits_written);
    }
    inc_mem_word_writes(1u);
    inc_mem_junction_evals(bits_written);
    return true;
}

fn gpu_store_bytes_d(ofs: u32, size: u32, val: u32) -> bool {
    if (ofs + size > cfg.mem0.z) {
        st.status_code = RV32_STATUS_RAM_OOB;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let widx: u32 = ofs >> 2u;
    let lane: u32 = ofs & 3u;
    let raw_mask: u32 = select(select(0xFu, 0x3u, size == 2u), 0x1u, size == 1u);
    if (lane + size <= 4u) {
        return gpu_write_word_masked_d(widx, val << (lane * 8u), raw_mask << lane);
    }
    let p0: u32 = (widx & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    let p1: u32 = ((widx + 1u) & (cfg.mem0.y - 1u)) >> RV32_PAGE_SHIFT_U;
    var needed: u32 = 0u;
    if (page_meta[p0] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (p1 != p0 && page_meta[p1] == RV32_UNALLOC_PAGE_U) { needed = needed + 1u; }
    if (st.allocated_pages + needed > cfg.mem1.x) {
        st.status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + ofs;
        return false;
    }
    let mask0: u32 = (raw_mask << lane) & 0xFu;
    let mask1: u32 = (raw_mask >> (4u - lane)) & 0xFu;
    if (!gpu_write_word_masked_d(widx, val << (lane * 8u), mask0)) { return false; }
    return gpu_write_word_masked_d(widx + 1u, val >> ((4u - lane) * 8u), mask1);
}

// ============================================================================
// GPU-Private Page Table, Pool Clear, Bulk Load, Byte Read/Write Kernels
// ============================================================================
@compute @workgroup_size(256)
fn rv32_wgsl_init_page_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let num_pages: u32 = cfg.mem0.w;
    if (idx < num_pages) {
        page_meta[idx] = RV32_UNALLOC_PAGE_U;
        page_meta[num_pages + idx] = 0u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_clear_pool_steps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx < dc.op_params.y) {
        ram_pool[dc.op_params.x + idx].step = 0u;
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_alloc_pages() {
    let count: u32 = dc.op_params.x;
    let mark_dirty: u32 = dc.op_params.y;
    let num_pages: u32 = cfg.mem0.w;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let pidx: u32 = transfer_buf[i];
        if (pidx >= num_pages) { continue; }
        if (page_meta[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st.allocated_pages >= cfg.mem1.x) {
                st.status_code = RV32_STATUS_POOL_EXHAUSTED;
                return;
            }
            page_meta[pidx] = st.allocated_pages;
            st.allocated_pages = st.allocated_pages + 1u;
        }
        if (mark_dirty != 0u && page_meta[num_pages + pidx] == 0u) {
            page_meta[num_pages + pidx] = 1u;
            st.dirty_pages = st.dirty_pages + 1u;
        }
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_bulk_encode_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= dc.op_params.y) { return; }
    let w: u32 = transfer_buf[idx];
    let widx: u32 = dc.op_params.x + idx;
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) { return; }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        let step: u32 = dc.op_params.z + idx;
        ram_pool[pool_idx] = rv32_encode_word_d(w, widx, step);
    }
}

@compute @workgroup_size(1)
fn rv32_wgsl_write_bytes() {
    let base_ofs: u32 = dc.op_params.x;
    let byte_len: u32 = dc.op_params.y;
    st.status_code = RV32_STATUS_OK;
    var i: u32 = 0u;
    while (i < byte_len && ((base_ofs + i) & 3u) != 0u) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_d(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
    while (i + 4u <= byte_len) {
        let b0: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        let i1: u32 = i + 1u;
        let b1: u32 = (transfer_buf[i1 >> 2u] >> ((i1 & 3u) * 8u)) & 0xFFu;
        let i2: u32 = i + 2u;
        let b2: u32 = (transfer_buf[i2 >> 2u] >> ((i2 & 3u) * 8u)) & 0xFFu;
        let i3: u32 = i + 3u;
        let b3: u32 = (transfer_buf[i3 >> 2u] >> ((i3 & 3u) * 8u)) & 0xFFu;
        let w: u32 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        if (!gpu_store_bytes_d(base_ofs + i, 4u, w)) { return; }
        i = i + 4u;
    }
    while (i < byte_len) {
        let b: u32 = (transfer_buf[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
        if (!gpu_store_bytes_d(base_ofs + i, 1u, b)) { return; }
        i = i + 1u;
    }
}

@compute @workgroup_size(256)
fn rv32_wgsl_read_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= dc.op_params.y) { return; }
    let widx: u32 = dc.op_params.x + idx;
    if (widx >= cfg.mem0.y) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[idx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordD = ram_pool[pool_idx];
    transfer_buf[idx] = select(rv32_decode_word_d(pw, widx), 0u, pw.step == 0u);
}

// ============================================================================
// GPU Cold Reset Kernel (A0 Bit-Packed Latch Init, Pass D)
// ============================================================================
fn build_a0_reset_latch_word(w: u32) -> u32 {
    let base_li: u32 = w * 32u;
    let count: u32 = min(32u, cfg.dims0.y - base_li);
    let init_word: u32 = ir_tables[cfg.ir_off1.w + w];
    var bits: u32 = 0u;
    let pc_off: u32 = cfg.bus2.y;
    let a0_off: u32 = cfg.bus2.z + 10u * 32u;
    let a1_off: u32 = cfg.bus2.z + 11u * 32u;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let li: u32 = base_li + k;
        var b: u32 = (init_word >> k) & 1u;
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st.reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st.has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st.reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) { bits = bits | (1u << k); }
    }
    return bits;
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_reset_cold(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    if (tid == 0u) {
        st.ext_meip = 0u;
        st.uart_rx_valid = 0u;
        st.uart_rx_byte = 0u;
        st.uart_rx_head = 0u;
        st.uart_rx_tail = 0u;
        st.uart_tx_valid = 0u;
        st.uart_tx_byte = 0u;
        st.uart_tx_count = 0u;
        st.syscon_written = 0u;
        st.syscon_val = 0u;
        st.insn_cyc_carry = 0u;
        st.uart_tail4 = 0u;
        st.uart_nl_hist = 0u;
        st.uart_prev_nl = 1u;
        st.prompt_detected = 0u;
        st.state_mutation_seq = st.state_mutation_seq + 1u;

        st.total_cycles_lo = 0u; st.total_cycles_hi = 0u;
        st.total_instructions_lo = 0u; st.total_instructions_hi = 0u;
        st.total_core_structural_evals_lo = 0u; st.total_core_structural_evals_hi = 0u;
        st.total_core_relax_evals_lo = 0u; st.total_core_relax_evals_hi = 0u;
        st.core_particle_encode_ops_lo = 0u; st.core_particle_encode_ops_hi = 0u;
        st.core_particle_decode_ops_lo = 0u; st.core_particle_decode_ops_hi = 0u;
        st.core_discarded_bits_lo = 0u; st.core_discarded_bits_hi = 0u;
        st.mem_total_word_reads_lo = 0u; st.mem_total_word_reads_hi = 0u;
        st.mem_total_word_writes_lo = 0u; st.mem_total_word_writes_hi = 0u;
        st.mem_total_junction_evals_lo = 0u; st.mem_total_junction_evals_hi = 0u;
        st.mem_particle_encode_ops_lo = 0u; st.mem_particle_encode_ops_hi = 0u;
        st.mem_particle_decode_ops_lo = 0u; st.mem_particle_decode_ops_hi = 0u;
        st.mem_particle_roundtrip_ops_lo = 0u; st.mem_particle_roundtrip_ops_hi = 0u;
        st.mem_discarded_bits_lo = 0u; st.mem_discarded_bits_hi = 0u;
        st.mem_retained_ancilla_bits_lo = 0u; st.mem_retained_ancilla_bits_hi = 0u;
        st.status_code = RV32_STATUS_OK;
        if (st.step_counter == 0u) { st.step_counter = 1u; }
        tg_base_step = st.step_counter;
    }
    workgroupBarrier();

    let base_step: u32 = tg_base_step;
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
        let bits: u32 = build_a0_reset_latch_word(w);
        let pw = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w);
        core_coords[w] = pw;
        let _ver: u32 = rv32_decode_word_d(pw, RV32_CORE_SLOT_BASE + w);
    }
    storageBarrier();
    workgroupBarrier();

    if (tid == 0u) {
        st.step_counter = base_step + latch_words;
        inc_core_encode_ops(latch_words);
        inc_core_decode_ops(latch_words);
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.x0;
        st.last_core_coords_1 = s0.y0;
        st.last_core_coords_2 = s0.z0;
        st.last_core_coords_3 = s0.x1;
        st.last_core_coords_4 = s0.y1;
        st.last_core_coords_5 = s0.z1;
        st.last_core_coord_len = 6u;
    }
}

// ============================================================================
// Shared A0 Fused Multi-Instruction Execution Body (Pass D)
// ============================================================================
fn run_a0_fused_step_d(tid: u32, is_lut5: bool) {
    for (var i: u32 = tid; i < A0_TG_SIG_WORDS; i = i + WG_SIZE) {
        tg_sig[i] = 0u;
    }
    if (tid == 0u) {
        st.batch_instructions = 0u;
        st.batch_cycles = 0u;
        st.status_code = RV32_STATUS_OK;
        tg_done = 0u;
        tg_abort_cycle = 0u;
    }
    workgroupBarrier();

    let max_insns: u32 = st.max_instructions;
    let max_cycs: u32 = st.max_cycles;
    let latch_words: u32 = cfg.dims0.z;
    let total_latches: u32 = cfg.dims0.y;

    loop {
        if (tid == 0u) {
            if (st.batch_instructions >= max_insns || st.batch_cycles >= max_cycs || st.status_code != RV32_STATUS_OK) {
                tg_done = 1u;
            } else {
                if (st.insn_cyc_carry == 0u) {
                    st.uart_tx_valid = 0u;
                    st.syscon_written = 0u;
                }
                if (st.uart_rx_valid == 0u && st.uart_rx_head != st.uart_rx_tail) {
                    st.uart_rx_byte = uart_io[st.uart_rx_head % RV32_UART_BUF_CAP] & 0xFFu;
                    st.uart_rx_head = st.uart_rx_head + 1u;
                    st.uart_rx_valid = 1u;
                }
                tg_sig[0u] = 2u | ((st.ext_meip & 1u) << 2u);
                tg_abort_cycle = 0u;
            }
        }
        if (workgroupUniformLoad(&tg_done) != 0u) { break; }

        for (var w: u32 = tid; w < latch_words; w = w + WG_SIZE) {
            tg_sig[3u + w] = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w);
        }
        if (tid == 0u) {
            inc_core_decode_ops(latch_words);
        }
        workgroupBarrier();

        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.ext0.x, cfg.dims1.x, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off0.x, cfg.ir_off0.y, cfg.ext0.x, cfg.dims1.x, tid);
        }

        if (tid == 0u) {
            if (a0_read_ref(cfg.bus0.x) != 0u) {
                let pc: u32 = a0_read_pc_tg();
                let ir_word: u32 = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u);
                tg_sig[1u] = ir_word;
            }
        }
        workgroupBarrier();

        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.ext0.y, cfg.dims1.y, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off0.z, cfg.ir_off0.w, cfg.ext0.y, cfg.dims1.y, tid);
        }

        if (tid == 0u) {
            let addr: u32 = a0_read_bus_addr_tg();
            let sz_code: u32 = a0_read_ref(cfg.bus1.z) | (a0_read_ref(cfg.bus1.w) << 1u);
            let size: u32 = select(select(4u, 2u, sz_code == 1u), 1u, sz_code == 0u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            var mem_val: u32 = 0u;
            if (a0_read_ref(cfg.bus0.y) != 0u) {
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size);
            } else if (a0_read_ref(cfg.bus0.z) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st.uart_rx_valid != 0u) {
                        mem_val = st.uart_rx_byte;
                        st.uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | select(0u, 1u, st.uart_rx_valid != 0u);
                }
            }
            tg_sig[2u] = mem_val;
        }
        workgroupBarrier();

        if (is_lut5) {
            a0_eval_lut5_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.ext0.z, cfg.dims1.z, tid);
        } else {
            a0_eval_lut3_phase_tg(cfg.ir_off1.x, cfg.ir_off1.y, cfg.ext0.z, cfg.dims1.z, tid);
        }

        if (tid == 0u) {
            if (a0_read_ref(cfg.bus0.w) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                let ok: bool = gpu_store_bytes_d(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata);
                if (!ok && st.status_code == RV32_STATUS_POOL_EXHAUSTED) {
                    tg_abort_cycle = 1u;
                }
            } else if (a0_read_ref(cfg.bus1.x) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                let ch: u32 = wdata & 0xFFu;
                st.uart_tx_valid = 1u;
                st.uart_tx_byte = ch;
                if (st.uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_io[RV32_UART_BUF_CAP + st.uart_tx_count] = ch;
                    st.uart_tx_count = st.uart_tx_count + 1u;
                    if (ch != 0u) {
                        let nl_hist: u32 = ((st.uart_nl_hist << 1u) | st.uart_prev_nl) & 0xFu;
                        let t4: u32 = (st.uart_tail4 << 8u) | ch;
                        st.uart_nl_hist = nl_hist;
                        st.uart_prev_nl = select(0u, 1u, ch == 10u || ch == 13u);
                        st.uart_tail4 = t4;
                        if (st.prompt_detected == 0u &&
                            ((nl_hist >> 3u) & 1u) != 0u &&
                            (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st.prompt_detected = 1u;
                        }
                    }
                } else {
                    st.status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (a0_read_ref(cfg.bus1.y) != 0u) {
                let wdata: u32 = a0_read_bus_wdata_tg();
                st.syscon_written = 1u;
                st.syscon_val = wdata;
            }
            tg_base_step = st.step_counter;
        }
        if (workgroupUniformLoad(&tg_abort_cycle) != 0u) { break; }

        a0_settle_and_encode_core_d(tid, tg_base_step);

        if (tid == 0u) {
            st.step_counter = tg_base_step + latch_words;
            inc_core_encode_ops(latch_words);
            inc_core_discarded_bits(total_latches);
            inc_total_cycles(1u);
            st.batch_cycles = st.batch_cycles + 1u;
            inc_core_structural_evals(cfg.mem1.y);
            inc_core_relax_evals(cfg.mem1.z);
            st.state_mutation_seq = st.state_mutation_seq + 1u;

            st.insn_cyc_carry = st.insn_cyc_carry + 1u;
            let retired: bool = (a0_read_ref(cfg.bus2.x) == 0u) || (st.insn_cyc_carry >= 64u);
            if (retired) {
                st.insn_cyc_carry = 0u;
                inc_total_instructions(1u);
                st.batch_instructions = st.batch_instructions + 1u;
                if (st.status_code == RV32_STATUS_OK) {
                    if (st.stop_on_syscon != 0u && st.syscon_written != 0u) {
                        st.status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st.stop_on_prompt != 0u && st.prompt_detected != 0u) {
                        st.status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.x0;
        st.last_core_coords_1 = s0.y0;
        st.last_core_coords_2 = s0.z0;
        st.last_core_coords_3 = s0.x1;
        st.last_core_coords_4 = s0.y1;
        st.last_core_coords_5 = s0.z1;
        st.last_core_coord_len = 6u;
    }
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_step_fused_a0_lut5(@builtin(local_invocation_id) lid: vec3<u32>) {
    run_a0_fused_step_d(lid.x, true);
}

@compute @workgroup_size(WG_SIZE)
fn rv32_wgsl_step_fused_a0_lut3(@builtin(local_invocation_id) lid: vec3<u32>) {
    run_a0_fused_step_d(lid.x, false);
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS (PASS D)
// ============================================================================
var<private> priv_words: array<u32, 51>;

fn extract_bits_priv(bit_offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        if (((priv_words[li >> 5u] >> (li & 31u)) & 1u) != 0u) {
            v = v | (1u << i);
        }
    }
    return v;
}

@compute @workgroup_size(1)
fn rv32_wgsl_export_snapshot() {
    let latch_words: u32 = cfg.dims0.z;
    for (var w: u32 = 0u; w < latch_words; w = w + 1u) {
        let dec: u32 = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w);
        priv_words[w] = dec;
        transfer_buf[62u + w] = dec;
    }
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        transfer_buf[r] = extract_bits_priv(cfg.bus2.z + r * 32u, 32u);
    }
    transfer_buf[32u] = extract_bits_priv(cfg.bus2.y, 32u);
    transfer_buf[33u] = extract_bits_priv(cfg.bus2.w, 1u);
    transfer_buf[34u] = extract_bits_priv(cfg.arch0.x, 1u);
    transfer_buf[35u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch0.y, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch0.z, 1u) != 0u) |
        select(0u, 3u << 11u, extract_bits_priv(cfg.arch0.w, 1u) != 0u);
    transfer_buf[36u] =
        select(0u, 1u << 3u, extract_bits_priv(cfg.arch1.x, 1u) != 0u) |
        select(0u, 1u << 7u, extract_bits_priv(cfg.arch1.y, 1u) != 0u) |
        select(0u, 1u << 11u, extract_bits_priv(cfg.arch1.z, 1u) != 0u);
    transfer_buf[37u] =
        (extract_bits_priv(cfg.arch1.w, cfg.arch2.x) << 2u) |
        extract_bits_priv(cfg.arch2.y, 1u);
    transfer_buf[38u] = extract_bits_priv(cfg.arch2.z, cfg.arch2.w);
    transfer_buf[39u] =
        select(0u, 1u, extract_bits_priv(cfg.arch3.x, 1u) != 0u) |
        select(0u, 4u, extract_bits_priv(cfg.arch3.y, 1u) != 0u);
    transfer_buf[40u] = extract_bits_priv(cfg.arch3.z, 32u);
    transfer_buf[41u] = extract_bits_priv(cfg.arch3.w, cfg.arch4.x) << 2u;
    transfer_buf[42u] = extract_bits_priv(cfg.arch4.y, 32u);
    transfer_buf[43u] = extract_bits_priv(cfg.arch4.z, 32u);
    transfer_buf[44u] = extract_bits_priv(cfg.arch4.w, 32u);
    transfer_buf[45u] = extract_bits_priv(cfg.arch4.w + 32u, 32u);
    transfer_buf[46u] = extract_bits_priv(cfg.arch5.x, 32u);
    transfer_buf[47u] = extract_bits_priv(cfg.arch5.x + 32u, 32u);
    transfer_buf[48u] = extract_bits_priv(cfg.arch5.y, 32u);
    transfer_buf[49u] = extract_bits_priv(cfg.arch5.y + 32u, 32u);
    transfer_buf[50u] = extract_bits_priv(cfg.arch5.z, 32u);
    transfer_buf[51u] = extract_bits_priv(cfg.arch5.z + 32u, 32u);
    transfer_buf[52u] = extract_bits_priv(cfg.arch5.w, 1u);
    transfer_buf[53u] = extract_bits_priv(cfg.arch6.x, 1u);
    transfer_buf[54u] = extract_bits_priv(cfg.arch6.y, cfg.arch6.z) << 2u;
    transfer_buf[55u] = st.ext_meip;
    transfer_buf[56u] = st.uart_rx_valid;
    transfer_buf[57u] = st.uart_rx_byte;
    transfer_buf[58u] = st.uart_tx_valid;
    transfer_buf[59u] = st.uart_tx_byte;
    transfer_buf[60u] = st.syscon_val;
    transfer_buf[61u] = st.syscon_written;
}

@compute @workgroup_size(256)
fn rv32_wgsl_export_ram(@builtin(global_invocation_id) gid: vec3<u32>) {
    let widx: u32 = gid.x;
    if (widx >= cfg.mem0.y) { return; }
    let pidx: u32 = widx >> RV32_PAGE_SHIFT_U;
    let phys_page: u32 = page_meta[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        transfer_buf[widx] = 0u;
        return;
    }
    let pool_idx: u32 = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    let pw: ParticleWordD = ram_pool[pool_idx];
    transfer_buf[widx] = select(rv32_decode_word_d(pw, widx), 0u, pw.step == 0u);
}
`,u=`// M1 Composable Reversible Depth Swirl Kernel (WGSL)
// Reused verbatim from staged runtime/kernels/wgsl/m1_swirl.wgsl
// Implements one-sweep materialized float2 swirl channel + Theorem A0/A18(c) Gray-stride conjugacy.

const MASK_20: u32 = 0xFFFFFu;
const SWIRL_STRIDE_PHYS: u32 = 7u;

struct M1Config {
    n_inputs: u32,
    enc_mul: u32,  // (7 * stride^-1) mod 2^20
    dec_mul: u32,  // (stride * 7^-1) mod 2^20
    _pad: u32,
}

@group(0) @binding(0) var<uniform> m1_cfg: M1Config;
@group(0) @binding(1) var<storage, read_write> positions: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> next_q: array<u32>;
@group(0) @binding(3) var<storage, read> input_gray: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_gray: array<u32>;

fn reference_phase(q: u32) -> u32 {
    return q * 2654435761u + 28633115u;
}

fn gray_word(t: u32) -> u32 {
    return t ^ (t >> 1u);
}

fn gray_rank(w_in: u32) -> u32 {
    var w: u32 = w_in;
    w = w ^ (w >> 1u);
    w = w ^ (w >> 2u);
    w = w ^ (w >> 4u);
    w = w ^ (w >> 8u);
    w = w ^ (w >> 16u);
    return w & MASK_20;
}

fn encode_gray_to_q(w: u32, enc_mul: u32) -> u32 {
    return (gray_rank(w) * enc_mul) & MASK_20;
}

fn decode_q_to_gray(q: u32, dec_mul: u32) -> u32 {
    return gray_word((dec_mul * q) & MASK_20);
}

@compute @workgroup_size(256)
fn write_position(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
    let phase: u32 = reference_phase(q) + (q << 12u);
    let quad: u32 = (phase + 0x20000000u) >> 30u;
    let residual: i32 = bitcast<i32>(phase - (quad << 30u));
    let r: f32 = f32(residual) * 1.4629180792671596e-9;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var sn: f32 = select(s0, c0, (quad & 1u) != 0u);
    var cs: f32 = select(c0, -s0, (quad & 1u) != 0u);
    if ((quad & 2u) != 0u) { sn = -sn; cs = -cs; }
    let radius: f32 = sqrt(0.11 + 0.77 * f32((q * 2891336453u) >> 9u) / 8388608.0);
    positions[q] = radius * vec2<f32>(sn, cs);
}

@compute @workgroup_size(256)
fn read_and_advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q: u32 = gid.x;
    if (q >= m1_cfg.n_inputs) { return; }
    let p: vec2<f32> = positions[q];
    let x: f32 = p.y;
    let y: f32 = p.x;
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let invnorm: f32 = inverseSqrt(fma(x, x, y * y));
    let mn: f32 = min(ax, ay) * invnorm;
    let s: f32 = mn * mn;
    var t: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    t = fma(t, s, 5.347457200e+07);
    t = fma(t, s, 1.081940600e+07);
    t = fma(t, s, 3.187889800e+07);
    t = fma(t, s, 5.117748800e+07);
    t = fma(t, s, 1.139297760e+08);
    t = fma(t, s, 6.835652480e+08);
    var measured: u32 = bitcast<u32>(i32(round(t * mn)));
    if (ay > ax) { measured = 0x40000000u - measured; }
    if (x < 0.0) { measured = 0x80000000u - measured; }
    if (y < 0.0) { measured = 0u - measured; }
    let recovered: u32 = ((measured - reference_phase(q) + 2048u) >> 12u) & MASK_20;
    next_q[q] = (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

@compute @workgroup_size(256)
fn apply_conjugate_stride(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= m1_cfg.n_inputs) { return; }
    let q: u32 = encode_gray_to_q(input_gray[idx], m1_cfg.enc_mul);
    output_gray[idx] = decode_q_to_gray(next_q[q], m1_cfg.dec_mul);
}
`,s=`// ============================================================================
// Aquarius Wave 022 — Resident WebGPU WGSL Composed-Capacity Kernels (ABI v2)
// (\`stacked_capacity_resident.wgsl\`)
//
// Strictly portable WebGPU 1.0 (zero shader extensions, @workgroup_size(256),
// 1 uniform + <= 7 storage buffers per stage).
//
// Exact ABI v2 match with supervisor-verified \`stacked_capacity_abi.h\` and
// \`stacked_capacity_resident.metal\`:
//   - 144-byte \`StackedDescUniform\` (9 x vec4, exact byte offsets including crt_steps_hi)
//   - 32-byte/element \`user_payload\` (N prefix words + N * 7 state words:
//     64-bit initial (z20, rho18, phi20, sec4) + 5 words = 144 independent phase bits)
//   - 20-byte/element \`StackedElementOutput\` (lossless full 20/18/20+4 + 16b fib
//     + 20b Gray + 32b Bennett mix + 12 independent A17 phase target bits)
//   - Default highline: \`stacked_aquarius_fused_highline_main\` (common-spine
//     composed recurrence + contracted 12-ch A17 root map; materializes & verifies
//     5D EFT disc-layer geometry ONLY when \`ST_FLAG_RETAIN_GEOMETRY\` is set)
//   - Literal reference: \`stacked_stage1_fib200_lut3_main\` -> \`stacked_stage234_aquarius_main\`
//     (16-op LUT-3 Fib200 + full 5D EFT encode/decode + M1 swirl + 7-stage bit-parallel
//     A17/A16 S3 compute-copy-uncompute restoring all 8 program wires)
//   - Matched native GPU counterparts: \`stacked_native_algebraic_main\` and
//     \`stacked_native_bitsliced_main\` on the exact same 20 B/element output contract.
// ============================================================================

const Z_MAX_NORM: f32 = 0.85;
const RHO_MIN_FRAC: f32 = 0.20;
const RHO_MAX_FRAC: f32 = 0.94;
const OM_BASE_U32: u32 = 6287551u;
const OM_SHEAR_F: f32 = 528000.75;
const TAU_OVER_2_32_F: f32 = 1.46291811997656396e-09;
const TAN15_F: f32 = 0.26794919243112270647;
const TAN75_F: f32 = 3.73205080756887729353;
const INV_TWO32_F: f32 = 2.3283064365386963e-10;
const MASK_20: u32 = 0xFFFFFu;
const PHASE_MASK_12: u32 = 0xFFFu;
const SWIRL_STRIDE_PHYS: u32 = 7u;

const ST_FLAG_RETAIN_GEOMETRY: u32 = 1u;
const ST_FLAG_MATERIALIZE_SWIRL: u32 = 2u;
const ST_FLAG_USE_VESSEL: u32 = 4u;
const ST_FLAG_AUDIT_A10_464: u32 = 8u;

// Exact 144-byte ABI v2 uniform layout (9 x vec4, 100% identical byte offsets to C++/Metal/CUDA)
struct StackedDescUniform {
    w0: vec4<u32>,       // [0..15]   n_elements, word_groups_32, odd_stride, fib_ticks
    w1: vec4<u32>,       // [16..31]  enc_mul, dec_mul, inv_enc_mul, inv_dec_mul
    w2: vec4<u32>,       // [32..47]  crt_L, crt_Kr, crt_Kphi, crt_steps (lo32)
    w3: vec4<u32>,       // [48..63]  eff_dz, eff_drho, eff_dphi, eff_dsec
    w4: vec4<u32>,       // [64..79]  payload_seed, step_u, flags, eligibility_ok
    lens: vec4<f32>,     // [80..95]  cos_phi_ac, eps_radial_mag, alpha_z_curv, eps_axial_shift
    fib_mat: vec4<u32>,  // [96..111] fib_m00, fib_m01, fib_m10, fib_m11
    raw_meta: vec4<u32>, // [112..127] raw_dz, raw_drho, raw_dphi, rv32_sentinel
    v2_ext: vec4<u32>,   // [128..143] crt_steps_hi, reserved0, reserved1, reserved2
}

// Exact 20-byte ABI v2 lossless per-element output contract
struct StackedElementOutput {
    gray_and_fib: u32,      // [0..19] g_out, [20..31] fib_ab[0..11]
    reversible_mix: u32,    // [0..31] s_comp
    disc_z_sec_fib: u32,    // [0..19] z20, [20..23] vessel4, [24..27] fib_ab[12..15]
    disc_rho_phi: u32,      // [0..17] rho18, [18..31] phi[0..13]
    disc_phi_hi_phase: u32, // [0..5]  phi[14..19], [6..17] A17 phase target12
}

struct DiscState {
    layer: u32,
    ring: u32,
    phi: u32,
    sec: u32,
}

struct DiscObs5D {
    x_obs: f32,
    y_obs: f32,
    z_obs: f32,
    xr: f32,
    yr: f32,
}

// Exactly 1 uniform + 7 storage buffers (<= 8 WebGPU 1.0 portable limit!)
@group(0) @binding(0) var<uniform> u_desc: StackedDescUniform;
@group(0) @binding(1) var<storage, read> user_payload: array<u32>; // 8 * N u32 words (32 B/element)
@group(0) @binding(2) var<storage, read_write> fib_ab_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pb_and_vring: array<u32>; // [0..23] = 12 x vec2<f32> bitcast u32, [24..] = pb_u[N]
@group(0) @binding(4) var<storage, read> m1_next_q: array<u32>;
@group(0) @binding(5) var<storage, read_write> coords_obs6: array<f32>; // 6 floats/particle when RETAIN_GEOMETRY
@group(0) @binding(6) var<storage, read_write> out_buf: array<StackedElementOutput>;
@group(0) @binding(7) var<storage, read_write> audit: array<atomic<u32>, 8>;

fn st_rotl32(x: u32, r: u32) -> u32 { return (x << r) | (x >> (32u - r)); }
fn st_rotr32(x: u32, r: u32) -> u32 { return (x >> r) | (x << (32u - r)); }

fn reference_phase(q: u32) -> u32 { return q * 2654435761u + 28633115u; }
fn gray_word(t: u32) -> u32 { return (t ^ (t >> 1u)) & MASK_20; }
fn gray_rank(w_in: u32) -> u32 {
    var w: u32 = w_in & MASK_20;
    w = w ^ (w >> 1u);
    w = w ^ (w >> 2u);
    w = w ^ (w >> 4u);
    w = w ^ (w >> 8u);
    w = w ^ (w >> 16u);
    return w & MASK_20;
}

// ============================================================================
// ABI v2 32-bit Input State & 12-Channel A17/A16 Common-Spine S3 Helpers
// ============================================================================
fn st_input_disc(state_base: u32, fab: u32, L: u32, Kr: u32, Kphi: u32, use_vessel: bool) -> DiscState {
    let v0: u32 = user_payload[state_base];
    let v1: u32 = user_payload[state_base + 1u];
    let z_raw: u32   = v0 & 0xFFFFFu;
    let rho_raw: u32 = ((v0 >> 20u) | ((v1 & 0x3Fu) << 12u)) & 0x3FFFFu;
    let phi_raw: u32 = (v1 >> 6u) & 0xFFFFFu;
    let sec_raw: u32 = (v1 >> 26u) & 0xFu;
    return DiscState(
        (z_raw + fab) % L,
        (rho_raw + fab) % Kr,
        (phi_raw + fab) % Kphi,
        select(0u, sec_raw % 12u, use_vessel)
    );
}

fn st_phase_get(phase_base: u32, field: u32) -> u32 {
    let bit: u32 = 12u * field;
    let w: u32 = bit >> 5u;
    let off: u32 = bit & 31u;
    var x: u32 = user_payload[phase_base + w] >> off;
    if (off > 20u) {
        x = x | (user_payload[phase_base + w + 1u] << (32u - off));
    }
    return x & PHASE_MASK_12;
}

// Literal 7-stage bit-parallel 12-channel A17/A16 S3 compute-copy-uncompute
fn st_phase_ccu(phase_base: u32, gray: u32, z: u32, rho: u32) -> u32 {
    var p0: u32 = st_phase_get(phase_base, 0u);
    var p1: u32 = st_phase_get(phase_base, 1u);
    var p2: u32 = st_phase_get(phase_base, 2u);
    var p3: u32 = st_phase_get(phase_base, 3u);
    var p4: u32 = st_phase_get(phase_base, 4u);
    var p5: u32 = st_phase_get(phase_base, 5u);
    var p6: u32 = st_phase_get(phase_base, 6u);
    var p7: u32 = st_phase_get(phase_base, 7u);
    let orig0: u32 = p0; let orig1: u32 = p1; let orig2: u32 = p2; let orig3: u32 = p3;
    let orig4: u32 = p4; let orig5: u32 = p5; let orig6: u32 = p6; let orig7: u32 = p7;

    let b0: u32 = (st_phase_get(phase_base, 8u)  ^ (gray & PHASE_MASK_12)) & PHASE_MASK_12;
    let b1: u32 = (st_phase_get(phase_base, 9u)  ^ (z    & PHASE_MASK_12)) & PHASE_MASK_12;
    let b2: u32 = (st_phase_get(phase_base, 10u) ^ (rho  & PHASE_MASK_12)) & PHASE_MASK_12;

    // Forward L1 (control b0)
    var d: u32 = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
    d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
    d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
    d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;
    // Forward L2 (control b1)
    d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
    d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;
    // Forward L3 (control b2)
    d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;

    // Root XOR copy into retained target
    let target: u32 = (st_phase_get(phase_base, 11u) ^ p0) & PHASE_MASK_12;

    // Reverse L3, L2, L1 (exact uncompute restoring all 8 program wires)
    d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;
    d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
    d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;
    d = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
    d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
    d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
    d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;

    if (p0 != orig0 || p1 != orig1 || p2 != orig2 || p3 != orig3 ||
        p4 != orig4 || p5 != orig5 || p6 != orig6 || p7 != orig7) {
        atomicAdd(&audit[3], 1u);
    }
    return target;
}

// Contracted A17 root map (all 8 program wires untouched; exact algebraic equivalent of st_phase_ccu)
fn st_phase_native(phase_base: u32, gray: u32, z: u32, rho: u32) -> u32 {
    let b0: u32 = (st_phase_get(phase_base, 8u)  ^ (gray & PHASE_MASK_12)) & PHASE_MASK_12;
    let b1: u32 = (st_phase_get(phase_base, 9u)  ^ (z    & PHASE_MASK_12)) & PHASE_MASK_12;
    let b2: u32 = (st_phase_get(phase_base, 10u) ^ (rho  & PHASE_MASK_12)) & PHASE_MASK_12;
    let a: u32 = (st_phase_get(phase_base, 0u) & ~b0) | (st_phase_get(phase_base, 1u) & b0);
    let b: u32 = (st_phase_get(phase_base, 2u) & ~b0) | (st_phase_get(phase_base, 3u) & b0);
    let c: u32 = (st_phase_get(phase_base, 4u) & ~b0) | (st_phase_get(phase_base, 5u) & b0);
    let d: u32 = (st_phase_get(phase_base, 6u) & ~b0) | (st_phase_get(phase_base, 7u) & b0);
    let e: u32 = (a & ~b1) | (b & b1);
    let f: u32 = (c & ~b1) | (d & b1);
    return (st_phase_get(phase_base, 11u) ^ ((e & ~b2) | (f & b2))) & PHASE_MASK_12;
}

fn pack_output_v2(
    g_out: u32, fab: u32, s_comp: u32, z1: u32, sec1: u32, rho1: u32, phi1: u32, phase12: u32
) -> StackedElementOutput {
    return StackedElementOutput(
        (g_out & MASK_20) | ((fab & 0xFFFu) << 20u),
        s_comp,
        (z1 & MASK_20) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u),
        (rho1 & 0x3FFFFu) | ((phi1 & 0x3FFFu) << 18u),
        ((phi1 >> 14u) & 0x3Fu) | ((phase12 & PHASE_MASK_12) << 6u)
    );
}

// ============================================================================
// Verbatim EFT 5D Disc-Layer & M1 Swirl Geometry Math
// ============================================================================
fn rsqrt_nr(x: f32) -> f32 {
    let y: f32 = inverseSqrt(x);
    return fma(y, fma(-0.5 * x, y * y, 0.5), y);
}

fn sincos_u32_exact(t_u: u32) -> vec2<f32> {
    let q: u32 = (t_u + 0x20000000u) >> 30u;
    let oct_i: i32 = bitcast<i32>(t_u - (q << 30u));
    let r: f32 = f32(oct_i) * TAU_OVER_2_32_F;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var sn: f32 = select(s0, c0, (q & 1u) != 0u);
    var cs: f32 = select(c0, -s0, (q & 1u) != 0u);
    if ((q & 2u) != 0u) {
        sn = -sn;
        cs = -cs;
    }
    return vec2<f32>(sn, cs);
}

fn atan2_u32_from_invnorm(y: f32, x: f32, inv_norm: f32) -> u32 {
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let mn: f32 = min(ax, ay) * inv_norm;
    let s: f32 = mn * mn;
    var r: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    r = fma(r, s, 5.347457200e+07);
    r = fma(r, s, 1.081940600e+07);
    r = fma(r, s, 3.187889800e+07);
    r = fma(r, s, 5.117748800e+07);
    r = fma(r, s, 1.139297760e+08);
    r = fma(r, s, 6.835652480e+08);
    var r_u: u32 = bitcast<u32>(i32(round(r * mn)));
    if (ay > ax) { r_u = 0x40000000u - r_u; }
    if (x < 0.0) { r_u = 0x80000000u - r_u; }
    if (y < 0.0) { r_u = 0u - r_u; }
    return r_u;
}

fn decode_vessel_sec(xr: f32, yr: f32) -> u32 {
    let ax: f32 = abs(xr);
    let ay: f32 = abs(yr);
    let q: i32 = select(0, 1, ay >= TAN15_F * ax) + select(0, 1, ay >= ax) + select(0, 1, ay >= TAN75_F * ax);
    if (xr >= 0.0) {
        if (yr >= 0.0) { return u32(q); }
        return u32(select(12 - q, 0, q == 0));
    }
    return u32(select(6 + q, 6 - q, yr >= 0.0));
}

fn eft_sphere_rmax(z: f32) -> vec2<f32> {
    let z2_hi: f32 = z * z;
    let z2_lo: f32 = fma(z, z, -z2_hi);
    let s_hi: f32 = 1.0 - z2_hi;
    let s_lo: f32 = ((1.0 - s_hi) - z2_hi) - z2_lo;
    let rinv: f32 = rsqrt_nr(s_hi);
    let hi: f32 = s_hi * rinv;
    let lo: f32 = 0.5 * rinv * (fma(-hi, hi, s_hi) + s_lo);
    return vec2<f32>(hi, lo);
}

fn phi_to_u32_offset(phi: u32, kphi: u32) -> u32 {
    let q_hi: u32 = (phi << 12u) / kphi;
    let r_hi: u32 = (phi << 12u) - q_hi * kphi;
    let num_mid: u32 = r_hi << 10u;
    let q_mid: u32 = num_mid / kphi;
    let r_mid: u32 = num_mid - q_mid * kphi;
    let num_lo: u32 = (r_mid << 10u) + (kphi >> 1u);
    let q_lo: u32 = num_lo / kphi;
    return (q_hi << 20u) + (q_mid << 10u) + q_lo;
}

fn u32_diff_to_phi(diff_u: u32, kphi: u32) -> u32 {
    let f_val: f32 = f32(diff_u) * INV_TWO32_F * f32(kphi);
    let idx: u32 = u32(i32(round(f_val)));
    return select(idx, 0u, idx >= kphi);
}

fn encode_disc_layer(st: DiscState, pb_u: u32, step_u: u32) -> DiscObs5D {
    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let z_layer: f32 = fma(f32(st.layer), dz_step, -Z_MAX_NORM);
    let drho_step: f32 = (RHO_MAX_FRAC - RHO_MIN_FRAC) / f32(Kr - 1u);
    let rho_frac: f32 = fma(f32(st.ring), drho_step, RHO_MIN_FRAC);
    let rm: vec2<f32> = eft_sphere_rmax(z_layer);
    let rho_hi: f32 = rm.x * rho_frac;
    let rho_lo: f32 = fma(rm.x, rho_frac, -rho_hi) + (rm.y * rho_frac);

    let om_u: u32 = OM_BASE_U32 + bitcast<u32>(i32(round(z_layer * OM_SHEAR_F)));
    let phi_u: u32 = pb_u + step_u * om_u + phi_to_u32_offset(st.phi, Kphi);
    let sc: vec2<f32> = sincos_u32_exact(phi_u);

    let curv: f32 = fma(-u_desc.lens.z, z_layer * z_layer, 1.0);
    let mag: f32 = fma(u_desc.lens.y * u_desc.lens.x, curv, 1.0);
    let dz_lens: f32 = u_desc.lens.w * u_desc.lens.x;

    let m_hi: f32 = rho_hi * mag;
    let m_lo: f32 = fma(rho_hi, mag, -m_hi) + (rho_lo * mag);
    let x_obs: f32 = fma(m_hi, sc.x, m_lo * sc.x);
    let y_obs: f32 = fma(m_hi, sc.y, m_lo * sc.y);
    let z_obs: f32 = z_layer + dz_lens;

    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;
    var xr: f32 = 0.0;
    var yr: f32 = 0.0;
    if (use_vessel) {
        let vs: u32 = st.sec % 12u;
        xr = bitcast<f32>(pb_and_vring[vs * 2u]);
        yr = bitcast<f32>(pb_and_vring[vs * 2u + 1u]);
    }
    return DiscObs5D(x_obs, y_obs, z_obs, xr, yr);
}

fn decode_disc_layer(obs: DiscObs5D, pb_u: u32, step_u: u32) -> DiscState {
    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let dz_step: f32 = (2.0 * Z_MAX_NORM) / f32(L - 1u);
    let inv_dz_step: f32 = f32(L - 1u) / (2.0 * Z_MAX_NORM);
    let z_meas: f32 = obs.z_obs - u_desc.lens.w * u_desc.lens.x;
    var li: i32 = i32(round((z_meas + Z_MAX_NORM) * inv_dz_step));
    li = clamp(li, 0, i32(L) - 1);
    let layer_rec: u32 = u32(li);

    let z_rec: f32 = fma(f32(layer_rec), dz_step, -Z_MAX_NORM);
    let curv: f32 = fma(-u_desc.lens.z, z_rec * z_rec, 1.0);
    let mag: f32 = fma(u_desc.lens.y * u_desc.lens.x, curv, 1.0);
    let rm: vec2<f32> = eft_sphere_rmax(z_rec);

    let px_hi: f32 = obs.x_obs * obs.x_obs;
    let px_lo: f32 = fma(obs.x_obs, obs.x_obs, -px_hi);
    let py_hi: f32 = obs.y_obs * obs.y_obs;
    let py_lo: f32 = fma(obs.y_obs, obs.y_obs, -py_hi);
    let mx_p: f32 = max(px_hi, py_hi);
    let mn_p: f32 = min(px_hi, py_hi);
    let s_r2: f32 = mx_p + mn_p;
    let r2_lo: f32 = (mn_p - (s_r2 - mx_p)) + (px_lo + py_lo);
    let r2_tot: f32 = max(s_r2 + r2_lo, 1e-12);
    let inv_r: f32 = rsqrt_nr(r2_tot);
    let r0: f32 = r2_tot * inv_r;
    let r_obs: f32 = fma(0.5 * inv_r, fma(-r0, r0, s_r2) + r2_lo, r0);

    let denom: f32 = fma(rm.x, mag, rm.y * mag);
    let rho_meas: f32 = r_obs / denom;
    let inv_drho: f32 = f32(Kr - 1u) / (RHO_MAX_FRAC - RHO_MIN_FRAC);
    var ri: i32 = i32(round((rho_meas - RHO_MIN_FRAC) * inv_drho));
    ri = clamp(ri, 0, i32(Kr) - 1);
    let ring_rec: u32 = u32(ri);

    let phi_m_u: u32 = atan2_u32_from_invnorm(obs.x_obs, obs.y_obs, inv_r);
    let om_u: u32 = OM_BASE_U32 + bitcast<u32>(i32(round(z_rec * OM_SHEAR_F)));
    let phi_rec: u32 = u32_diff_to_phi(phi_m_u - (pb_u + step_u * om_u), Kphi);

    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;
    let sec_rec: u32 = select(0u, decode_vessel_sec(obs.xr, obs.yr), use_vessel);
    return DiscState(layer_rec, ring_rec, phi_rec, sec_rec);
}

fn m1_swirl_advance_fused(q: u32) -> u32 {
    let phase: u32 = reference_phase(q) + (q << 12u);
    let quad: u32 = (phase + 0x20000000u) >> 30u;
    let residual: i32 = bitcast<i32>(phase - (quad << 30u));
    let r: f32 = f32(residual) * 1.4629180792671596e-9;
    let r2: f32 = r * r;
    var s0: f32 = fma(-1.950396313e-04, r2, 8.332036330e-03);
    s0 = fma(s0, r2, -1.666665069e-01);
    s0 = fma(s0, r2, 9.999999969e-01) * r;
    var c0: f32 = fma(2.437988041e-05, r2, -1.388661913e-03);
    c0 = fma(c0, r2, 4.166661575e-02);
    c0 = fma(c0, r2, -5.000000000e-01);
    c0 = fma(c0, r2, 1.000000000e+00);
    var sn: f32 = select(s0, c0, (quad & 1u) != 0u);
    var cs: f32 = select(c0, -s0, (quad & 1u) != 0u);
    if ((quad & 2u) != 0u) { sn = -sn; cs = -cs; }
    let radius: f32 = sqrt(0.11 + 0.77 * f32((q * 2891336453u) >> 9u) / 8388608.0);
    let p: vec2<f32> = radius * vec2<f32>(sn, cs);

    let x: f32 = p.y;
    let y: f32 = p.x;
    let ax: f32 = abs(x);
    let ay: f32 = abs(y);
    let invnorm: f32 = inverseSqrt(fma(x, x, y * y));
    let mn: f32 = min(ax, ay) * invnorm;
    let s: f32 = mn * mn;
    var t: f32 = fma(7.653258400e+07, s, -6.428676800e+07);
    t = fma(t, s, 5.347457200e+07);
    t = fma(t, s, 1.081940600e+07);
    t = fma(t, s, 3.187889800e+07);
    t = fma(t, s, 5.117748800e+07);
    t = fma(t, s, 1.139297760e+08);
    t = fma(t, s, 6.835652480e+08);
    var measured: u32 = bitcast<u32>(i32(round(t * mn)));
    if (ay > ax) { measured = 0x40000000u - measured; }
    if (x < 0.0) { measured = 0x80000000u - measured; }
    if (y < 0.0) { measured = 0u - measured; }
    let recovered: u32 = ((measured - reference_phase(q) + 2048u) >> 12u) & MASK_20;
    return (recovered + SWIRL_STRIDE_PHYS) & MASK_20;
}

// ============================================================================
// DEFAULT HIGHLINE: Fused Common-Spine Projection (\`fused-common-spine\`)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 3 (pb_and_vring),
// 5 (coords_obs6), 6 (out_buf), 7 (audit).
// Geometry is materialized & verified ONLY when \`ST_FLAG_RETAIN_GEOMETRY\` is set.
// ============================================================================
@compute @workgroup_size(256)
fn stacked_aquarius_fused_highline_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let p: u32 = user_payload[idx] ^ u_desc.w4.x;
    let a: u32 = p & 0xFFu;
    let b: u32 = (p >> 8u) & 0xFFu;
    let fab: u32 = ((u_desc.fib_mat.x * a + u_desc.fib_mat.y * b) & 0xFFu) |
                   (((u_desc.fib_mat.z * a + u_desc.fib_mat.w * b) & 0xFFu) << 8u);

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let flags: u32 = u_desc.w4.z;
    let use_vessel: bool = (flags & ST_FLAG_USE_VESSEL) != 0u;
    let retain_geom: bool = (flags & ST_FLAG_RETAIN_GEOMETRY) != 0u;

    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fab, L, Kr, Kphi, use_vessel);
    let st1: DiscState = DiscState(
        (st0.layer + u_desc.w3.x) % L,
        (st0.ring  + u_desc.w3.y) % Kr,
        (st0.phi   + u_desc.w3.z) % Kphi,
        select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel)
    );

    if (retain_geom) {
        let pb_u: u32 = pb_and_vring[24u + idx];
        let obs: DiscObs5D = encode_disc_layer(st1, pb_u, u_desc.w4.y + 1u);
        let cbase: u32 = idx * 6u;
        coords_obs6[cbase + 0u] = obs.x_obs;
        coords_obs6[cbase + 1u] = obs.y_obs;
        coords_obs6[cbase + 2u] = obs.z_obs;
        coords_obs6[cbase + 3u] = 0.0;
        coords_obs6[cbase + 4u] = obs.xr;
        coords_obs6[cbase + 5u] = obs.yr;
        let rec: DiscState = decode_disc_layer(obs, pb_u, u_desc.w4.y + 1u);
        if (rec.layer != st1.layer || rec.ring != st1.ring || rec.phi != st1.phi || rec.sec != st1.sec) {
            atomicAdd(&audit[0], 1u);
        }
    }

    let stride_mod: u32 = u_desc.w0.z & MASK_20;
    let g_in: u32 = (st1.phi ^ (st1.ring << 5u) ^ (st1.layer << 10u) ^ fab) & MASK_20;
    let g_out: u32 = gray_word((gray_rank(g_in) + stride_mod) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_native(state_base + 2u, g_out, st1.layer, st1.ring);

    out_buf[idx] = pack_output_v2(g_out, fab, s_comp, st1.layer, st1.sec, st1.ring, st1.phi, phase12);

    if (gray_word((gray_rank(g_out) - stride_mod) & MASK_20) != g_in) {
        atomicAdd(&audit[1], 1u);
    }
    if ((st1.layer + L - u_desc.w3.x) % L != st0.layer ||
        (st1.ring  + Kr - u_desc.w3.y) % Kr != st0.ring ||
        (st1.phi   + Kphi - u_desc.w3.z) % Kphi != st0.phi ||
        (use_vessel && ((st1.sec + 12u - u_desc.w3.w) % 12u != st0.sec))) {
        atomicAdd(&audit[2], 1u);
    }
    if ((st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out) != s_init) {
        atomicAdd(&audit[3], 1u);
    }
}

// ============================================================================
// LITERAL STAGE 1: Recovered 16-op LUT-3 Bit-Sliced Fib200 Producer (32 lanes/thread)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 2 (fib_ab_buf).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_stage1_fib200_lut3_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w: u32 = gid.x;
    if (w >= u_desc.w0.y || u_desc.w4.w == 0u) { return; }
    let seed: u32 = u_desc.w4.x;
    let base: u32 = w * 32u;

    var a0: u32 = 0u; var a1: u32 = 0u; var a2: u32 = 0u; var a3: u32 = 0u;
    var a4: u32 = 0u; var a5: u32 = 0u; var a6: u32 = 0u; var a7: u32 = 0u;
    var b0: u32 = 0u; var b1: u32 = 0u; var b2: u32 = 0u; var b3: u32 = 0u;
    var b4: u32 = 0u; var b5: u32 = 0u; var b6: u32 = 0u; var b7: u32 = 0u;

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let p: u32 = user_payload[base + lane] ^ seed;
        let av: u32 = p & 0xFFu;
        let bv: u32 = (p >> 8u) & 0xFFu;
        let bit: u32 = 1u << lane;
        if ((av & 0x01u) != 0u) { a0 |= bit; }
        if ((av & 0x02u) != 0u) { a1 |= bit; }
        if ((av & 0x04u) != 0u) { a2 |= bit; }
        if ((av & 0x08u) != 0u) { a3 |= bit; }
        if ((av & 0x10u) != 0u) { a4 |= bit; }
        if ((av & 0x20u) != 0u) { a5 |= bit; }
        if ((av & 0x40u) != 0u) { a6 |= bit; }
        if ((av & 0x80u) != 0u) { a7 |= bit; }
        if ((bv & 0x01u) != 0u) { b0 |= bit; }
        if ((bv & 0x02u) != 0u) { b1 |= bit; }
        if ((bv & 0x04u) != 0u) { b2 |= bit; }
        if ((bv & 0x08u) != 0u) { b3 |= bit; }
        if ((bv & 0x10u) != 0u) { b4 |= bit; }
        if ((bv & 0x20u) != 0u) { b5 |= bit; }
        if ((bv & 0x40u) != 0u) { b6 |= bit; }
        if ((bv & 0x80u) != 0u) { b7 |= bit; }
    }

    let ticks: u32 = u_desc.w0.w;
    for (var t: u32 = 0u; t < ticks; t = t + 1u) {
        let sum0: u32 = a0 ^ b0;
        let c0: u32   = a1 ^ b1;
        let sum1: u32 = (a0 & b0) ^ c0;
        let c1: u32   = a0 & b0;
        let c2: u32   = (a1 & b1) | (c1 & (a1 | b1));
        let sum2: u32 = a2 ^ b2 ^ c2;
        let c3: u32   = (a2 & b2) | (c2 & (a2 | b2));
        let sum3: u32 = a3 ^ b3 ^ c3;
        let c4: u32   = (a3 & b3) | (c3 & (a3 | b3));
        let sum4: u32 = a4 ^ b4 ^ c4;
        let c5: u32   = (a4 & b4) | (c4 & (a4 | b4));
        let sum5: u32 = a5 ^ b5 ^ c5;
        let c6: u32   = (a5 & b5) | (c5 & (a5 | b5));
        let sum6: u32 = a6 ^ b6 ^ c6;
        let c7: u32   = (a6 & b6) | (c6 & (a6 | b6));
        let sum7: u32 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = sum0;
        a1 = b1; b1 = sum1;
        a2 = b2; b2 = sum2;
        a3 = b3; b3 = sum3;
        a4 = b4; b4 = sum4;
        a5 = b5; b5 = sum5;
        a6 = b6; b6 = sum6;
        a7 = b7; b7 = sum7;
    }

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let av: u32 = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                      (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                      (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        let bv: u32 = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                      (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                      (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        fib_ab_buf[base + lane] = av | (bv << 8u);
    }
}

// ============================================================================
// LITERAL STAGES 2 + 3 + 4 RESIDENT WEBGPU PIPELINE
// Bindings statically used: 0..7 (all 8 bindings: 1 uniform + 7 storage).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_stage234_aquarius_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let fib_ab: u32 = fib_ab_buf[idx];
    let flags: u32 = u_desc.w4.z;
    let use_vessel: bool = (flags & ST_FLAG_USE_VESSEL) != 0u;
    let retain_geom: bool = (flags & ST_FLAG_RETAIN_GEOMETRY) != 0u;
    let mat_swirl: bool = (flags & ST_FLAG_MATERIALIZE_SWIRL) != 0u;

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);

    let pb_u: u32 = pb_and_vring[24u + idx];
    let obs0: DiscObs5D = encode_disc_layer(st0, pb_u, u_desc.w4.y);
    let dec0: DiscState = decode_disc_layer(obs0, pb_u, u_desc.w4.y);

    var disc_err: u32 = 0u;
    if (dec0.layer != st0.layer || dec0.ring != st0.ring || dec0.phi != st0.phi || dec0.sec != st0.sec) {
        disc_err = disc_err + 1u;
    }

    let st1: DiscState = DiscState(
        (dec0.layer + u_desc.w3.x) % L,
        (dec0.ring  + u_desc.w3.y) % Kr,
        (dec0.phi   + u_desc.w3.z) % Kphi,
        select(0u, (dec0.sec + u_desc.w3.w) % 12u, use_vessel)
    );
    let obs1: DiscObs5D = encode_disc_layer(st1, pb_u, u_desc.w4.y + 1u);
    if (retain_geom) {
        let cbase: u32 = idx * 6u;
        coords_obs6[cbase + 0u] = obs1.x_obs;
        coords_obs6[cbase + 1u] = obs1.y_obs;
        coords_obs6[cbase + 2u] = obs1.z_obs;
        coords_obs6[cbase + 3u] = 0.0;
        coords_obs6[cbase + 4u] = obs1.xr;
        coords_obs6[cbase + 5u] = obs1.yr;
    }
    let dec1: DiscState = decode_disc_layer(obs1, pb_u, u_desc.w4.y + 1u);
    if (dec1.layer != st1.layer || dec1.ring != st1.ring || dec1.phi != st1.phi || dec1.sec != st1.sec) {
        disc_err = disc_err + 1u;
    }
    if (disc_err != 0u) {
        atomicAdd(&audit[0], disc_err);
    }

    let g_in: u32 = (dec1.phi ^ (dec1.ring << 5u) ^ (dec1.layer << 10u) ^ fib_ab) & MASK_20;
    let q: u32 = (gray_rank(g_in) * u_desc.w1.x) & MASK_20;
    var q_next: u32 = 0u;
    if (mat_swirl) { q_next = m1_next_q[q]; } else { q_next = m1_swirl_advance_fused(q); }
    let g_out: u32 = gray_word((u_desc.w1.y * q_next) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_ccu(state_base + 2u, g_out, dec1.layer, dec1.ring);

    out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, dec1.layer, dec1.sec, dec1.ring, dec1.phi, phase12);

    let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }

    let q_inv: u32 = (gray_rank(g_out) * u_desc.w1.z) & MASK_20;
    var q_inv_next: u32 = 0u;
    if (mat_swirl) { q_inv_next = m1_next_q[q_inv]; } else { q_inv_next = m1_swirl_advance_fused(q_inv); }
    let g_back: u32 = gray_word((u_desc.w1.w * q_inv_next) & MASK_20);
    if (g_back != g_in) { atomicAdd(&audit[1], 1u); }

    let z_back: u32   = (dec1.layer + (L - u_desc.w3.x)) % L;
    let rho_back: u32 = (dec1.ring  + (Kr - u_desc.w3.y)) % Kr;
    let phi_back: u32 = (dec1.phi   + (Kphi - u_desc.w3.z)) % Kphi;
    let sec_back: u32 = select(0u, (dec1.sec + (12u - u_desc.w3.w)) % 12u, use_vessel);
    if (z_back != st0.layer || rho_back != st0.ring || phi_back != st0.phi || sec_back != st0.sec) {
        atomicAdd(&audit[2], 1u);
    }
}

// ============================================================================
// STRONGEST NATIVE WEBGPU COUNTERPART A: Algebraic Composed Native (ABI v2)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 6 (out_buf), 7 (audit).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_native_algebraic_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let N: u32 = u_desc.w0.x;
    if (idx >= N || u_desc.w4.w == 0u) { return; }

    let p: u32 = user_payload[idx] ^ u_desc.w4.x;
    let a_init: u32 = p & 0xFFu;
    let b_init: u32 = (p >> 8u) & 0xFFu;
    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;

    let a_fin: u32 = (u_desc.fib_mat.x * a_init + u_desc.fib_mat.y * b_init) & 0xFFu;
    let b_fin: u32 = (u_desc.fib_mat.z * a_init + u_desc.fib_mat.w * b_init) & 0xFFu;
    let fib_ab: u32 = a_fin | (b_fin << 8u);

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let state_base: u32 = N + idx * 7u;
    let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);

    let z1: u32   = (st0.layer + u_desc.w3.x) % L;
    let rho1: u32 = (st0.ring  + u_desc.w3.y) % Kr;
    let phi1: u32 = (st0.phi   + u_desc.w3.z) % Kphi;
    let sec1: u32 = select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel);

    let g_in: u32 = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
    let g_out: u32 = gray_word((gray_rank(g_in) + (u_desc.w0.z & MASK_20)) & MASK_20);

    let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
    let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
    let phase12: u32 = st_phase_native(state_base + 2u, g_out, z1, rho1);

    out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);

    let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
    if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }
}

// ============================================================================
// STRONGEST NATIVE WEBGPU COUNTERPART B: Matched Bit-Sliced Native (ABI v2)
// Bindings statically used: 0 (u_desc), 1 (user_payload), 6 (out_buf), 7 (audit).
// ============================================================================
@compute @workgroup_size(256)
fn stacked_native_bitsliced_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w: u32 = gid.x;
    if (w >= u_desc.w0.y || u_desc.w4.w == 0u) { return; }
    let N: u32 = u_desc.w0.x;
    let seed: u32 = u_desc.w4.x;
    let base: u32 = w * 32u;
    let use_vessel: bool = (u_desc.w4.z & ST_FLAG_USE_VESSEL) != 0u;

    var a0: u32 = 0u; var a1: u32 = 0u; var a2: u32 = 0u; var a3: u32 = 0u;
    var a4: u32 = 0u; var a5: u32 = 0u; var a6: u32 = 0u; var a7: u32 = 0u;
    var b0: u32 = 0u; var b1: u32 = 0u; var b2: u32 = 0u; var b3: u32 = 0u;
    var b4: u32 = 0u; var b5: u32 = 0u; var b6: u32 = 0u; var b7: u32 = 0u;

    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let p: u32 = user_payload[base + lane] ^ seed;
        let av: u32 = p & 0xFFu;
        let bv: u32 = (p >> 8u) & 0xFFu;
        let bit: u32 = 1u << lane;
        if ((av & 0x01u) != 0u) { a0 |= bit; }
        if ((av & 0x02u) != 0u) { a1 |= bit; }
        if ((av & 0x04u) != 0u) { a2 |= bit; }
        if ((av & 0x08u) != 0u) { a3 |= bit; }
        if ((av & 0x10u) != 0u) { a4 |= bit; }
        if ((av & 0x20u) != 0u) { a5 |= bit; }
        if ((av & 0x40u) != 0u) { a6 |= bit; }
        if ((av & 0x80u) != 0u) { a7 |= bit; }
        if ((bv & 0x01u) != 0u) { b0 |= bit; }
        if ((bv & 0x02u) != 0u) { b1 |= bit; }
        if ((bv & 0x04u) != 0u) { b2 |= bit; }
        if ((bv & 0x08u) != 0u) { b3 |= bit; }
        if ((bv & 0x10u) != 0u) { b4 |= bit; }
        if ((bv & 0x20u) != 0u) { b5 |= bit; }
        if ((bv & 0x40u) != 0u) { b6 |= bit; }
        if ((bv & 0x80u) != 0u) { b7 |= bit; }
    }

    let ticks: u32 = u_desc.w0.w;
    for (var t: u32 = 0u; t < ticks; t = t + 1u) {
        let s0: u32 = a0 ^ b0; let c1: u32 = a0 & b0;
        let x1: u32 = a1 ^ b1; let s1: u32 = x1 ^ c1; let c2: u32 = (a1 & b1) | (c1 & x1);
        let x2: u32 = a2 ^ b2; let s2: u32 = x2 ^ c2; let c3: u32 = (a2 & b2) | (c2 & x2);
        let x3: u32 = a3 ^ b3; let s3: u32 = x3 ^ c3; let c4: u32 = (a3 & b3) | (c3 & x3);
        let x4: u32 = a4 ^ b4; let s4: u32 = x4 ^ c4; let c5: u32 = (a4 & b4) | (c4 & x4);
        let x5: u32 = a5 ^ b5; let s5: u32 = x5 ^ c5; let c6: u32 = (a5 & b5) | (c5 & x5);
        let x6: u32 = a6 ^ b6; let s6: u32 = x6 ^ c6; let c7: u32 = (a6 & b6) | (c6 & x6);
        let s7: u32 = a7 ^ b7 ^ c7;
        a0 = b0; b0 = s0; a1 = b1; b1 = s1; a2 = b2; b2 = s2; a3 = b3; b3 = s3;
        a4 = b4; b4 = s4; a5 = b5; b5 = s5; a6 = b6; b6 = s6; a7 = b7; b7 = s7;
    }

    let L: u32 = u_desc.w2.x;
    let Kr: u32 = u_desc.w2.y;
    let Kphi: u32 = u_desc.w2.z;
    let stride_mod: u32 = u_desc.w0.z & MASK_20;
    for (var lane: u32 = 0u; lane < 32u; lane = lane + 1u) {
        let idx: u32 = base + lane;
        let av: u32 = ((a0 >> lane) & 1u)        | (((a1 >> lane) & 1u) << 1u) |
                      (((a2 >> lane) & 1u) << 2u) | (((a3 >> lane) & 1u) << 3u) |
                      (((a4 >> lane) & 1u) << 4u) | (((a5 >> lane) & 1u) << 5u) |
                      (((a6 >> lane) & 1u) << 6u) | (((a7 >> lane) & 1u) << 7u);
        let bv: u32 = ((b0 >> lane) & 1u)        | (((b1 >> lane) & 1u) << 1u) |
                      (((b2 >> lane) & 1u) << 2u) | (((b3 >> lane) & 1u) << 3u) |
                      (((b4 >> lane) & 1u) << 4u) | (((b5 >> lane) & 1u) << 5u) |
                      (((b6 >> lane) & 1u) << 6u) | (((b7 >> lane) & 1u) << 7u);
        let fib_ab: u32 = av | (bv << 8u);
        let state_base: u32 = N + idx * 7u;
        let st0: DiscState = st_input_disc(state_base, fib_ab, L, Kr, Kphi, use_vessel);
        let z1: u32   = (st0.layer + u_desc.w3.x) % L;
        let rho1: u32 = (st0.ring  + u_desc.w3.y) % Kr;
        let phi1: u32 = (st0.phi   + u_desc.w3.z) % Kphi;
        let sec1: u32 = select(0u, (st0.sec + u_desc.w3.w) % 12u, use_vessel);
        let g_in: u32 = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fib_ab) & MASK_20;
        let g_out: u32 = gray_word((gray_rank(g_in) + stride_mod) & MASK_20);
        let s_init: u32 = (st0.layer ^ (st0.ring << 8u) ^ (st0.phi << 16u) ^ (fib_ab << 4u)) ^ (idx * 0x9e3779b9u);
        let s_comp: u32 = st_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
        let phase12: u32 = st_phase_native(state_base + 2u, g_out, z1, rho1);
        out_buf[idx] = pack_output_v2(g_out, fib_ab, s_comp, z1, sec1, rho1, phi1, phase12);
        let s_restored: u32 = st_rotr32(s_comp ^ 0xA5A55A5Au, 7u) ^ g_out;
        if (s_restored != s_init) { atomicAdd(&audit[3], 1u); }
    }
}
`;export{u as M,_ as R,s as S,e as a,t as b,n as c};
