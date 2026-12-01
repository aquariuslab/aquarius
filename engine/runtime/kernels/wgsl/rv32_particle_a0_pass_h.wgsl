// ============================================================================
// Aquarius Wave 008 — A0 Contracted LUT5 & LUT3 WebGPU WGSL RV32IMA Kernels
// Codec Family: Pass H (v2 EFT 57.585 b/p alphabet, 32-bit guest payload, 24 B/word)
//
// Executes `lanes/gpu-optimization` compiled A0 schedules directly in GPU-private
// WebGPU storage buffers (`bufferOwnership: 'gpu-device-buffer'`):
//   - A0 LUT5 Wavefront: 7,243 LUT5 ops (3.96x vs 28,699 NANDs), 100 levels,
//     35 workgroupBarrier() stages/cycle (14.37x reduction vs 503 raw stages).
//   - A0 LUT3 Wavefront: 10,085 LUT3 ops (2.85x vs 28,699 NANDs), 194 levels,
//     50 workgroupBarrier() stages/cycle (10.06x reduction vs 503 raw stages).
//
// Key WGSL Engineering Guarantees (Standard WebGPU 1.0, ZERO extensions):
//   1. Zero-atomic word-aligned on-chip SRAM: `var<workgroup> tg_sig: array<u32, 448>`
//      (1,792 B SRAM <= 16,384 B WebGPU 1.0 minimum -> 18+ workgroups per 32 KiB CU).
//      Wide epochs own disjoint 32-bit words (1 pure store per 32 ops, 0 atomics,
//      mathematically data-race free); narrow WARP_CHAIN epochs execute sequentially
//      on tid==0 with zero interior barriers and 1 uniform exit workgroupBarrier().
//   2. Zero-indirection core latch decode (1 u32 store per latch word) + 32-lane
//      word-parallel AQ-8R 4-phase x 3-pass latch relaxation fused with Pass H
//      particle re-encoding (51 parallel words, 0 scalar bit loops).
//   3. Adaptive workgroup occupancy via WGSL pipeline-overridable `override WG_SIZE`
//      (32 / 64 / 128 / 256; default 64 completes all 51 latch words & all 43 widest
//      level words in a single wave with minimal barrier fan-in).
//   4. Transactional `pool_exhausted` abort before latch commit, exact in-kernel
//      BusyBox prompt detection (`~ # ` / `/ # `), and Theorem A13 32 x U_n RAM.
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
