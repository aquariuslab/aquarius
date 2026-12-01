// ============================================================================
// Aquarius Wave 008 — A0 Contracted LUT5 & LUT3 WebGPU WGSL RV32IMA Kernels
// Codec Family: Pass D (16 b/p alphabet, 2 x 3D particles/word, 28 B/word)
//
// Standard WebGPU 1.0 WGSL (zero extensions; <= 8 storage buffers;
// 1,812 B zero-atomic word-aligned workgroup SRAM <= 16,384 B minimum;
// pipeline-overridable `override WG_SIZE` adaptive occupancy).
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
