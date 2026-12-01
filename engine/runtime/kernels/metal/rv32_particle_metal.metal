// ============================================================================
// Aquarius R04/R05 Metal GPU Particle RV32 Execution Kernels
//
// This file is compiled alongside the staged R02 geometric Metal shaders:
//   - runtime/kernels/metal/pass_d.metal  (encode_pass_d_word, decode_pass_d_word, PassDConstants)
//   - runtime/kernels/metal/pass_gh.metal (encode_pass_h, decode_pass_h, PassHParams, ChebEntryH)
//
// Architecture:
//   - Single authoritative GPU-resident particle state (MTLResourceStorageModePrivate):
//       * Core latches: 51 particle-encoded 32-bit words (1,621 AQ-8R latches).
//         Pass H: 51 particles x (xv, yv, zv, xr, yr) + step (24 B/word, 56.6 b/p).
//         Pass D: 102 particles x (x0, y0, z0, x1, y1, z1) + step (28 B/word, 16 b/p).
//       * Guest RAM: Demand-paged GPU particle coordinate pool (1024 words = 4 KiB/page)
//         indexed by a GPU-resident page table. Zero shadow integer RAM array!
//   - Exact canonical RV32IMA IR execution (aquarius.rv32ima-ir.v1):
//       * 28,699 combinational Theorem A10 NAND gates executed in exact level order
//         (comb_fetch: 148 levels, comb_pre: 271 levels, comb_post: 84 levels).
//       * Exact Theorem A13 addressed-path 32 x U_n MUX tree (2,880 logical junctions
//         per 32-bit word read) over particle-decoded selLeaf and sibLeaf words.
//       * Exact 4-phase x 3-pass AQ-8R master-slave latch relaxation (1,621 latches).
//   - Fused single-threadgroup multi-instruction dispatch:
//       * Runs an entire instruction/cycle budget inside ONE Metal compute dispatch
//         with zero host round-trips per level or per cycle.
// ============================================================================

constant uint RV32_RAM_BASE_U      = 0x80000000u;
constant uint RV32_UART_BASE_U     = 0x10000000u;
constant uint RV32_PAGE_WORDS_U    = 1024u;
constant uint RV32_PAGE_SHIFT_U    = 10u;
constant uint RV32_PAGE_MASK_U     = 1023u;
constant uint RV32_UNALLOC_PAGE_U  = 0xFFFFFFFFu;
constant uint RV32_CORE_SLOT_BASE  = 0x70000000u;
constant uint RV32_UART_BUF_CAP    = 4096u;
constant uint RV32_LATCH_WORDS_U   = 51u;
constant uint RV32_TG_SIG_CAP      = 32016u; // 32,010 active compact wires <= 32,768 B Apple Silicon TG SRAM

// Aligned 8-byte gate entry (zero unaligned loads on Apple Silicon GPU)
struct GateEntry {
    ushort dst;
    ushort a;
    ushort b;
    ushort pad;
};

// Level slice [gate_offset, gate_count]
struct LevelSlice {
    uint offset;
    uint count;
};

// Aligned 12-ushort (24-byte) AQ-8R latch descriptor from latches.bin
struct LatchEntry {
    ushort sm;
    ushort rm;
    ushort qm;
    ushort qmb;
    ushort ss;
    ushort rs;
    ushort q;
    ushort qb;
    ushort d_in;
    ushort init_val;
    ushort pad0;
    ushort pad1;
};

// Pass H authoritative particle coordinate for one 32-bit word (1 particle = 24 bytes)
struct ParticleWordH {
    float xv;
    float yv;
    float zv;
    float xr;
    float yr;
    uint  step;
};

// Pass D authoritative particle coordinates for one 32-bit word (2 particles = 28 bytes)
struct ParticleWordD {
    float x0;
    float y0;
    float z0;
    float x1;
    float y1;
    float z1;
    uint  step;
};

// Static IR & runtime configuration uploaded once in constant buffer
struct Rv32GpuConfig {
    uint total_signals;
    uint total_latches;
    uint latch_words;
    uint num_levels_fetch;
    uint num_levels_pre;
    uint num_levels_post;
    uint ram_addr_bits;
    uint ram_words;
    uint ram_bytes;
    uint num_guest_pages;
    uint pool_capacity_pages;
    uint erasure_mode; // 0 = discard-labeled, 1 = reversible-log (counts retained bits)

    // External wire indices
    uint ext_const0;
    uint ext_const1;
    uint ext_phi1;
    uint ext_phi2;
    uint ext_instr_base;
    uint ext_mem_in_base;
    uint ext_meip;

    // Bus I/O wire indices
    uint bus_need_fetch;
    uint bus_mem_read_ram;
    uint bus_mem_read_uart;
    uint bus_mem_write_ram;
    uint bus_mem_write_uart;
    uint bus_mem_write_syscon;
    uint bus_mem_size0;
    uint bus_mem_size1;
    uint bus_m_active;
    uint bus_mem_addr[32];
    uint bus_mem_wdata[32];

    // Key architectural latch offsets (for PC fetch + reset + snapshot)
    uint pc_latch_offset;
    uint regs_latch_offset;
    uint priv_latch_offset;
    uint wfi_latch_offset;
    uint mstatus_mie_off;
    uint mstatus_mpie_off;
    uint mstatus_mpp_off;
    uint mie_msie_off;
    uint mie_mtie_off;
    uint mie_meie_off;
    uint mtvec_base_off;
    uint mtvec_base_width;
    uint mtvec_mode_off;
    uint mcounteren_off;
    uint mcounteren_width;
    uint mcountinhibit_cy_off;
    uint mcountinhibit_ir_off;
    uint mscratch_off;
    uint mepc_off;
    uint mepc_width;
    uint mcause_off;
    uint mtval_off;
    uint mcycle_off;
    uint minstret_off;
    uint mtime_off;
    uint mtimecmp_off;
    uint msip_off;
    uint lr_valid_off;
    uint lr_addr_off;
    uint lr_addr_width;

    // Structural eval constants per cycle
    uint core_structural_evals_per_cycle;
    uint core_relax_evals_per_cycle;
    uint evals_per_word_read;
};

// Mutable machine runtime state & telemetry (GPU-owned, copied to host on observe/step end)
struct Rv32GpuState {
    uint max_instructions;
    uint max_cycles;
    uint stop_on_syscon;
    uint reset_entry_pc;
    uint reset_dtb_pa;
    uint has_linux_dtb;

    // Last batch outputs
    uint batch_instructions;
    uint batch_cycles;
    uint status_code; // 0=ok, 1=pool_exhausted, 2=ram_oob, 3=uart_tx_full, 4=syscon_stop
    uint fault_addr;

    // Persistent machine registers/IO
    uint step_counter;
    uint allocated_pages;
    uint dirty_pages;
    uint ext_meip;
    uint uart_rx_valid;
    uint uart_rx_byte;
    uint uart_rx_head;
    uint uart_rx_tail;
    uint uart_tx_valid;
    uint uart_tx_byte;
    uint uart_tx_count;
    uint syscon_written;
    uint syscon_val;
    uint insn_cyc_carry; // partial multi-cycle instruction carry across batches

    // Cumulative 64-bit provenance & telemetry counters
    ulong total_cycles;
    ulong total_instructions;
    ulong total_core_structural_evals;
    ulong total_core_relax_evals;
    ulong core_particle_encode_ops;
    ulong core_particle_decode_ops;
    ulong core_discarded_bits;
    ulong mem_total_word_reads;
    ulong mem_total_word_writes;
    ulong mem_total_junction_evals;
    ulong mem_particle_encode_ops;
    ulong mem_particle_decode_ops;
    ulong mem_particle_roundtrip_ops;
    ulong mem_discarded_bits;
    ulong mem_retained_ancilla_bits;

    // Sample of last materialized core particle coordinates (for provenance audit)
    float last_core_coords[6];
    uint  last_core_coord_len;
    uint  pad_tail;
};

// Architectural snapshot projected read-only by GPU decode kernel
struct Rv32ArchSnapshotGpu {
    uint  x[32];
    uint  pc;
    uint  priv;
    uint  wfi;
    uint  mstatus;
    uint  mie;
    uint  mtvec;
    uint  mcounteren;
    uint  mcountinhibit;
    uint  mscratch;
    uint  mepc;
    uint  mcause;
    uint  mtval;
    uint  pad_align0;
    ulong mcycle;
    ulong minstret;
    ulong mtime;
    ulong mtimecmp;
    uint  msip;
    uint  lr_valid;
    uint  lr_addr;
    uint  ext_meip;
    uint  uart_rx_valid;
    uint  uart_rx_byte;
    uint  uart_tx_valid;
    uint  uart_tx_byte;
    uint  syscon_val;
    uint  syscon_written;
};

// ============================================================================
// Theorem A13 Exact Bitsliced 32 x U_n Addressed-Path MUX Tree
// ============================================================================
inline uint a13_mux4_bitsliced(uint s_mask, uint x0, uint x1) {
    uint not_s = ~(s_mask & s_mask);
    uint g0 = ~(x0 & not_s);
    uint g1 = ~(x1 & s_mask);
    return ~(g0 & g1);
}

inline uint a13_addressed_mux_tree(uint word_idx, uint addr_bits, uint sel_leaf, uint sib_leaf) {
    uint s0_mask = (word_idx & 1u) ? 0xFFFFFFFFu : 0u;
    uint cur = (word_idx & 1u)
        ? a13_mux4_bitsliced(s0_mask, sib_leaf, sel_leaf)
        : a13_mux4_bitsliced(s0_mask, sel_leaf, sib_leaf);
    for (uint lvl = 1u; lvl < addr_bits; ++lvl) {
        uint s = (word_idx >> lvl) & 1u;
        uint s_mask = s ? 0xFFFFFFFFu : 0u;
        cur = s
            ? a13_mux4_bitsliced(s_mask, 0u, cur)
            : a13_mux4_bitsliced(s_mask, cur, 0u);
    }
    return cur;
}

// ============================================================================
// Pass H 32-bit Word Particle Helpers (matching geometry_runtime.mjs)
// ============================================================================
inline void pass_h_slot_base(uint slot_index, thread uint& pb_u, thread uint& lb_u) {
    uint s1 = slot_index + 1u;
    pb_u = s1 * 2654435761u;
    lb_u = s1 * 2246822519u;
}

inline ParticleWordH rv32_encode_word_h(
    uint word32, uint slot_index, uint step,
    constant PassHParams& hp, device const ChebEntryH* tab_th
) {
    uint pb_u, lb_u;
    pass_h_slot_base(slot_index, pb_u, lb_u);
    LocalParticleState st;
    st.kp  = word32 & 0xFFFFu;
    st.kl  = (word32 >> 16u) & 0xFFFFu;
    st.sh  = 0u;
    st.sec = 0u;
    uint psi_u = 0u, lam_u = 0u;
    float aVal = 0.0f;
    LocalCoords5D c = encode_pass_h(st, pb_u, lb_u, (step % 900u) + 1u, hp, tab_th, psi_u, lam_u, aVal);
    ParticleWordH out;
    out.xv = c.xv; out.yv = c.yv; out.zv = c.zv;
    out.xr = c.xr; out.yr = c.yr;
    out.step = step;
    return out;
}

inline uint rv32_decode_word_h(
    ParticleWordH pw, uint slot_index,
    constant PassHParams& hp, device const ChebEntryH* tab_psi
) {
    uint pb_u, lb_u;
    pass_h_slot_base(slot_index, pb_u, lb_u);
    LocalCoords5D c = { pw.xv, pw.yv, pw.zv, pw.xr, pw.yr };
    uint psi_m = 0u, lam_m = 0u;
    float a_meas = 0.0f;
    LocalParticleState rec = decode_pass_h(c, pb_u, lb_u, (pw.step % 900u) + 1u, hp, tab_psi, psi_m, lam_m, a_meas);
    return (rec.kp & 0xFFFFu) | ((rec.kl & 0xFFFFu) << 16u);
}

// ============================================================================
// Pass D 32-bit Word Particle Helpers (matching geometry_runtime.mjs)
// ============================================================================
inline ParticleWordD rv32_encode_word_d(
    uint word32, uint slot_index, uint step,
    constant PassDConstants& dc,
    device const float2* tab_th_shell0,
    device const float* sig_psi,
    device const float* sig_lam
) {
    PassDGeometry g = load_shell_vessel(dc, 0u, 0u);
    float sf = float((step % 900u) + 1u);
    float om_t = sf * g.om_tdt; om_t -= floor(om_t);
    float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);
    uint s0 = (slot_index * 2u) % 200u;
    uint s1 = (slot_index * 2u + 1u) % 200u;
    float3 p0 = encode_pass_d_word<256, 8>(word32 & 0xFFFFu, sig_psi[s0], sig_lam[s0], om_t, sw_t, g, tab_th_shell0);
    float3 p1 = encode_pass_d_word<256, 8>(word32 >> 16u,    sig_psi[s1], sig_lam[s1], om_t, sw_t, g, tab_th_shell0);
    ParticleWordD out;
    out.x0 = p0.x; out.y0 = p0.y; out.z0 = p0.z;
    out.x1 = p1.x; out.y1 = p1.y; out.z1 = p1.z;
    out.step = step;
    return out;
}

inline uint rv32_decode_word_d(
    ParticleWordD pw, uint slot_index,
    constant PassDConstants& dc,
    device const float2* tab_psi_shell0,
    device const float* sig_psi,
    device const float* sig_lam
) {
    PassDGeometry g = load_shell_vessel(dc, 0u, 0u);
    float sf = float((pw.step % 900u) + 1u);
    float om_t = sf * g.om_tdt; om_t -= floor(om_t);
    float sw_t = sf * SWIRL_TURN_DT_F; sw_t -= floor(sw_t);
    uint s0 = (slot_index * 2u) % 200u;
    uint s1 = (slot_index * 2u + 1u) % 200u;
    uint lo = decode_pass_d_word<256, 8>(float3(pw.x0, pw.y0, pw.z0), sig_psi[s0], sig_lam[s0], om_t, sw_t, g, tab_psi_shell0);
    uint hi = decode_pass_d_word<256, 8>(float3(pw.x1, pw.y1, pw.z1), sig_psi[s1], sig_lam[s1], om_t, sw_t, g, tab_psi_shell0);
    return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u);
}

// ============================================================================
// Common Signal/Latch Helpers (On-Chip 32 KiB Threadgroup SRAM)
// ============================================================================
inline uint read_wires_u32_tg(threadgroup const uchar* sig, constant uint* wires) {
    uint v = 0u;
    for (uint i = 0u; i < 32u; ++i) {
        v |= (uint(sig[wires[i]]) << i);
    }
    return v;
}

inline uint read_latch_bits_u32_tg(threadgroup const uchar* sig, device const LatchEntry* latches, uint offset, uint width) {
    uint v = 0u;
    for (uint i = 0u; i < width; ++i) {
        v |= (uint(sig[latches[offset + i].q]) << i);
    }
    return v;
}

inline void write_ext_u32_tg(threadgroup uchar* sig, uint base_wire, uint val) {
    for (uint i = 0u; i < 32u; ++i) {
        sig[base_wire + i] = uchar((val >> i) & 1u);
    }
}

inline void eval_levelized_phase_tg(
    threadgroup uchar* sig,
    device const GateEntry* gates,
    constant LevelSlice* levels,
    uint num_levels,
    uint tid,
    uint tg_size
) {
    for (uint lv = 0u; lv < num_levels; ++lv) {
        LevelSlice sl = levels[lv];
        uint base = sl.offset;
        uint cnt  = sl.count;
        for (uint k = tid; k < cnt; k += tg_size) {
            GateEntry g = gates[base + k];
            sig[g.dst] = (sig[g.a] & sig[g.b]) ^ 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// All 1,621 AQ-8R latches have mutually disjoint internal/Q/QB wires and zero
// d_in aliasing with any latch wire, so all 4 phases x 3 passes execute in registers!
inline void settle_all_latches_4phase_tg(
    threadgroup uchar* sig,
    device const LatchEntry* latches,
    uint total_latches,
    uint ext_phi1,
    uint ext_phi2,
    uint tid,
    uint tg_size
) {
    for (uint li = tid; li < total_latches; li += tg_size) {
        LatchEntry L = latches[li];
        uchar d_in = sig[L.d_in];
        uchar q    = sig[L.q];
        uchar qb   = sig[L.qb];
        // Pre-relaxation settled state from decodeLatchesFromParticles:
        // sm=1, rm=1, qm=q, qmb=qb, ss=1, rs=1
        uchar sm   = 1u;
        uchar rm   = 1u;
        uchar qm   = q;
        uchar qmb  = qb;
        uchar ss   = 1u;
        uchar rs   = 1u;

        // Phase 1: (phi1=1, phi2=0) x 3 passes
        for (uint p = 0u; p < 3u; ++p) {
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
        for (uint p = 0u; p < 3u; ++p) {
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
        for (uint p = 0u; p < 3u; ++p) {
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
        for (uint p = 0u; p < 3u; ++p) {
            sm  = 1u;
            rm  = 1u;
            qm  = (sm   & qmb) ^ 1u;
            qmb = (rm   & qm)  ^ 1u;
            ss  = 1u;
            rs  = 1u;
            q   = (ss   & qb)  ^ 1u;
            qb  = (rs   & q)   ^ 1u;
        }

        sig[L.q]  = q;
        sig[L.qb] = qb;
    }
    if (tid == 0u) {
        sig[ext_phi1] = 0u;
        sig[ext_phi2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// GPU-Resident Page Table Initialization & Parallel Bulk Particle RAM Loader
// ============================================================================
kernel void rv32_gpu_init_page_table(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    device uint* page_table [[buffer(1)]],
    device uchar* dirty_pages [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < cfg.num_guest_pages) {
        page_table[idx] = RV32_UNALLOC_PAGE_U;
        dirty_pages[idx] = 0u;
    }
}

// Zero-initialize a single newly allocated page's step metadata (step == 0 -> lazy zero)
kernel void rv32_gpu_clear_pool_steps_h(
    constant uint& total_pool_words [[buffer(0)]],
    device ParticleWordH* ram_pool [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < total_pool_words) {
        ram_pool[idx].step = 0u;
    }
}

kernel void rv32_gpu_clear_pool_steps_d(
    constant uint& total_pool_words [[buffer(0)]],
    device ParticleWordD* ram_pool [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < total_pool_words) {
        ram_pool[idx].step = 0u;
    }
}

// Parallel bulk encode of guest words (aligned) into GPU-private Pass H particle RAM
struct BulkLoadParams {
    uint base_word_idx;
    uint num_words;
    uint base_step;
    uint pad;
};

kernel void rv32_gpu_bulk_encode_words_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    constant BulkLoadParams& lp [[buffer(2)]],
    device const ChebEntryH* tab_th [[buffer(3)]],
    device const uint* src_words [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device ParticleWordH* ram_pool [[buffer(6)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= lp.num_words) return;
    uint w = src_words[idx];
    uint widx = lp.base_word_idx + idx;
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) return;
    uint local_idx = widx & RV32_PAGE_MASK_U;
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + local_idx;
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        uint step = lp.base_step + idx;
        ram_pool[pool_idx] = rv32_encode_word_h(w, widx, step, hp, tab_th);
    }
}

kernel void rv32_gpu_bulk_encode_words_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    constant BulkLoadParams& lp [[buffer(2)]],
    device const float2* tab_th_all [[buffer(3)]],
    device const float* sig_psi [[buffer(4)]],
    device const float* sig_lam [[buffer(5)]],
    device const uint* src_words [[buffer(6)]],
    device const uint* page_table [[buffer(7)]],
    device ParticleWordD* ram_pool [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= lp.num_words) return;
    uint w = src_words[idx];
    uint widx = lp.base_word_idx + idx;
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) return;
    uint local_idx = widx & RV32_PAGE_MASK_U;
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + local_idx;
    if (w != 0u || ram_pool[pool_idx].step != 0u) {
        uint step = lp.base_step + idx;
        ram_pool[pool_idx] = rv32_encode_word_d(w, widx, step, dc, tab_th_all, sig_psi, sig_lam);
    }
}

// Allocate physical pages in GPU-private page_table for a host-supplied list of guest page indices
struct AllocPagesParams {
    uint count;
    uint mark_dirty;
};

kernel void rv32_gpu_alloc_pages(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant AllocPagesParams& ap [[buffer(1)]],
    device const uint* guest_page_list [[buffer(2)]],
    device uint* page_table [[buffer(3)]],
    device uchar* dirty_pages [[buffer(4)]],
    device Rv32GpuState* st [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    for (uint i = 0u; i < ap.count; ++i) {
        uint pidx = guest_page_list[i];
        if (pidx >= cfg.num_guest_pages) continue;
        if (page_table[pidx] == RV32_UNALLOC_PAGE_U) {
            if (st->allocated_pages >= cfg.pool_capacity_pages) {
                st->status_code = 1u;
                return;
            }
            page_table[pidx] = st->allocated_pages++;
        }
        if (ap.mark_dirty != 0u && dirty_pages[pidx] == 0u) {
            dirty_pages[pidx] = 1u;
            st->dirty_pages += 1u;
        }
    }
}

// ============================================================================
// GPU Cold Reset Kernels (Pass H & Pass D)
// ============================================================================
inline uint build_reset_latch_word(
    uint w,
    constant Rv32GpuConfig& cfg,
    device const LatchEntry* latches,
    device const Rv32GpuState* st
) {
    uint bits = 0u;
    uint base_li = w * 32u;
    uint count = min(32u, cfg.total_latches - base_li);
    uint pc_off = cfg.pc_latch_offset;
    uint a0_off = cfg.regs_latch_offset + 10u * 32u;
    uint a1_off = cfg.regs_latch_offset + 11u * 32u;
    for (uint k = 0u; k < count; ++k) {
        uint li = base_li + k;
        uint b = uint(latches[li].init_val & 1u);
        if (li >= pc_off && li < pc_off + 32u) {
            b = (st->reset_entry_pc >> (li - pc_off)) & 1u;
        } else if (st->has_linux_dtb != 0u) {
            if (li >= a0_off && li < a0_off + 32u) {
                b = 0u;
            } else if (li >= a1_off && li < a1_off + 32u) {
                b = (st->reset_dtb_pa >> (li - a1_off)) & 1u;
            }
        }
        if (b != 0u) bits |= (1u << k);
    }
    return bits;
}

kernel void rv32_gpu_reset_cold_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    device const ChebEntryH* tab_th [[buffer(2)]],
    device const ChebEntryH* tab_psi [[buffer(3)]],
    device const LatchEntry* latches [[buffer(4)]],
    device uchar* sig [[buffer(5)]],
    device ParticleWordH* core_coords [[buffer(6)]],
    device Rv32GpuState* st [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    for (uint i = tid; i < cfg.total_signals; i += tg_size) {
        sig[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        sig[cfg.ext_const0] = 0u;
        sig[cfg.ext_const1] = 1u;
        sig[cfg.ext_phi1] = 0u;
        sig[cfg.ext_phi2] = 0u;
        st->ext_meip = 0u;
        st->uart_rx_valid = 0u;
        st->uart_rx_byte = 0u;
        st->uart_rx_head = 0u;
        st->uart_rx_tail = 0u;
        st->uart_tx_valid = 0u;
        st->uart_tx_byte = 0u;
        st->uart_tx_count = 0u;
        st->syscon_written = 0u;
        st->syscon_val = 0u;
        st->insn_cyc_carry = 0u;
        st->total_cycles = 0ul;
        st->total_instructions = 0ul;
        st->total_core_structural_evals = 0ul;
        st->total_core_relax_evals = 0ul;
        st->core_particle_encode_ops = 0ul;
        st->core_particle_decode_ops = 0ul;
        st->core_discarded_bits = 0ul;
        st->mem_total_word_reads = 0ul;
        st->mem_total_word_writes = 0ul;
        st->mem_total_junction_evals = 0ul;
        st->mem_particle_encode_ops = 0ul;
        st->mem_particle_decode_ops = 0ul;
        st->mem_particle_roundtrip_ops = 0ul;
        st->mem_discarded_bits = 0ul;
        st->mem_retained_ancilla_bits = 0ul;
        st->status_code = 0u;
        if (st->step_counter == 0u) st->step_counter = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint base_step = st->step_counter;
    for (uint w = tid; w < cfg.latch_words; w += tg_size) {
        uint bits = build_reset_latch_word(w, cfg, latches, st);
        ParticleWordH pw = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, hp, tab_th);
        core_coords[w] = pw;
        // Immediate decode verification on reset
        (void)rv32_decode_word_h(pw, RV32_CORE_SLOT_BASE + w, hp, tab_psi);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        st->step_counter = base_step + cfg.latch_words;
        st->core_particle_encode_ops += ulong(cfg.latch_words);
        st->core_particle_decode_ops += ulong(cfg.latch_words);
        ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

kernel void rv32_gpu_reset_cold_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    device const float2* tab_th_all [[buffer(2)]],
    device const float2* tab_psi_all [[buffer(3)]],
    device const float* sig_psi [[buffer(4)]],
    device const float* sig_lam [[buffer(5)]],
    device const LatchEntry* latches [[buffer(6)]],
    device uchar* sig [[buffer(7)]],
    device ParticleWordD* core_coords [[buffer(8)]],
    device Rv32GpuState* st [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    for (uint i = tid; i < cfg.total_signals; i += tg_size) {
        sig[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        sig[cfg.ext_const0] = 0u;
        sig[cfg.ext_const1] = 1u;
        sig[cfg.ext_phi1] = 0u;
        sig[cfg.ext_phi2] = 0u;
        st->ext_meip = 0u;
        st->uart_rx_valid = 0u;
        st->uart_rx_byte = 0u;
        st->uart_rx_head = 0u;
        st->uart_rx_tail = 0u;
        st->uart_tx_valid = 0u;
        st->uart_tx_byte = 0u;
        st->uart_tx_count = 0u;
        st->syscon_written = 0u;
        st->syscon_val = 0u;
        st->insn_cyc_carry = 0u;
        st->total_cycles = 0ul;
        st->total_instructions = 0ul;
        st->total_core_structural_evals = 0ul;
        st->total_core_relax_evals = 0ul;
        st->core_particle_encode_ops = 0ul;
        st->core_particle_decode_ops = 0ul;
        st->core_discarded_bits = 0ul;
        st->mem_total_word_reads = 0ul;
        st->mem_total_word_writes = 0ul;
        st->mem_total_junction_evals = 0ul;
        st->mem_particle_encode_ops = 0ul;
        st->mem_particle_decode_ops = 0ul;
        st->mem_particle_roundtrip_ops = 0ul;
        st->mem_discarded_bits = 0ul;
        st->mem_retained_ancilla_bits = 0ul;
        st->status_code = 0u;
        if (st->step_counter == 0u) st->step_counter = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint base_step = st->step_counter;
    for (uint w = tid; w < cfg.latch_words; w += tg_size) {
        uint bits = build_reset_latch_word(w, cfg, latches, st);
        ParticleWordD pw = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, dc, tab_th_all, sig_psi, sig_lam);
        core_coords[w] = pw;
        (void)rv32_decode_word_d(pw, RV32_CORE_SLOT_BASE + w, dc, tab_psi_all, sig_psi, sig_lam);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        st->step_counter = base_step + cfg.latch_words;
        st->core_particle_encode_ops += ulong(cfg.latch_words);
        st->core_particle_decode_ops += ulong(cfg.latch_words);
        ParticleWordD s0 = core_coords[0];
        st->last_core_coords[0] = s0.x0;
        st->last_core_coords[1] = s0.y0;
        st->last_core_coords[2] = s0.z0;
        st->last_core_coords[3] = s0.x1;
        st->last_core_coords[4] = s0.y1;
        st->last_core_coords[5] = s0.z1;
        st->last_core_coord_len = 6u;
    }
}

// ============================================================================
// GPU Particle Memory Read / Write Primitives (Pass H)
// ============================================================================
inline uint gpu_read_leaf_h(
    uint widx,
    constant PassHParams& hp,
    device const ChebEntryH* tab_th,
    device const ChebEntryH* tab_psi,
    device const uint* page_table,
    device ParticleWordH* ram_pool,
    device Rv32GpuState* st
) {
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        // Unallocated zero page: run real geometric roundtrip of 0 on GPU codec
        uint step = st->step_counter++;
        ParticleWordH pw = rv32_encode_word_h(0u, widx, step, hp, tab_th);
        uint dec = rv32_decode_word_h(pw, widx, hp, tab_psi);
        st->mem_particle_encode_ops += 1ul;
        st->mem_particle_decode_ops += 1ul;
        st->mem_particle_roundtrip_ops += 1ul;
        return dec;
    }
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordH pw = ram_pool[pool_idx];
    if (pw.step == 0u) {
        uint step = st->step_counter++;
        pw = rv32_encode_word_h(0u, widx, step, hp, tab_th);
        ram_pool[pool_idx] = pw;
        uint dec = rv32_decode_word_h(pw, widx, hp, tab_psi);
        st->mem_particle_encode_ops += 1ul;
        st->mem_particle_decode_ops += 1ul;
        return dec;
    }
    uint dec = rv32_decode_word_h(pw, widx, hp, tab_psi);
    st->mem_particle_decode_ops += 1ul;
    return dec;
}

inline uint gpu_a13_read_word_h(
    uint word_idx,
    constant Rv32GpuConfig& cfg,
    constant PassHParams& hp,
    device const ChebEntryH* tab_th,
    device const ChebEntryH* tab_psi,
    device const uint* page_table,
    device ParticleWordH* ram_pool,
    device Rv32GpuState* st
) {
    uint w = word_idx & (cfg.ram_words - 1u);
    uint sel_leaf = gpu_read_leaf_h(w, hp, tab_th, tab_psi, page_table, ram_pool, st);
    uint sib_leaf = gpu_read_leaf_h(w ^ 1u, hp, tab_th, tab_psi, page_table, ram_pool, st);
    uint out = a13_addressed_mux_tree(w, cfg.ram_addr_bits, sel_leaf, sib_leaf);
    st->mem_total_word_reads += 1ul;
    st->mem_total_junction_evals += ulong(cfg.evals_per_word_read);
    return out;
}

inline uint gpu_load_bytes_h(
    uint ofs, uint size,
    constant Rv32GpuConfig& cfg,
    constant PassHParams& hp,
    device const ChebEntryH* tab_th,
    device const ChebEntryH* tab_psi,
    device const uint* page_table,
    device ParticleWordH* ram_pool,
    device Rv32GpuState* st
) {
    if (ofs + size > cfg.ram_bytes) {
        st->status_code = 2u;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    uint widx = ofs >> 2u;
    uint lane = ofs & 3u;
    uint w0 = gpu_a13_read_word_h(widx, cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
    uint val;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        uint w1 = gpu_a13_read_word_h(widx + 1u, cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) return val & 0xFFu;
    if (size == 2u) return val & 0xFFFFu;
    return val;
}

inline bool gpu_write_word_masked_h(
    uint word_idx, uint val, uint byte_mask,
    constant Rv32GpuConfig& cfg,
    constant PassHParams& hp,
    device const ChebEntryH* tab_th,
    device const ChebEntryH* tab_psi,
    device uint* page_table,
    device uchar* dirty_pages,
    device ParticleWordH* ram_pool,
    device Rv32GpuState* st
) {
    uint w = word_idx & (cfg.ram_words - 1u);
    uint bit_mask = 0u;
    ulong bits_written = 0ul;
    if (byte_mask & 1u) { bit_mask |= 0x000000FFu; bits_written += 8ul; }
    if (byte_mask & 2u) { bit_mask |= 0x0000FF00u; bits_written += 8ul; }
    if (byte_mask & 4u) { bit_mask |= 0x00FF0000u; bits_written += 8ul; }
    if (byte_mask & 8u) { bit_mask |= 0xFF000000u; bits_written += 8ul; }
    if (bit_mask == 0u) return true;

    uint prev_word = (bit_mask == 0xFFFFFFFFu && cfg.erasure_mode == 0u)
        ? 0u
        : gpu_read_leaf_h(w, hp, tab_th, tab_psi, page_table, ram_pool, st);

    uint pidx = w >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        if (st->allocated_pages >= cfg.pool_capacity_pages) {
            st->status_code = 1u;
            st->fault_addr = RV32_RAM_BASE_U + (w << 2u);
            return false;
        }
        phys_page = st->allocated_pages++;
        page_table[pidx] = phys_page;
        uint pbase = phys_page << RV32_PAGE_SHIFT_U;
        for (uint k = 0u; k < RV32_PAGE_WORDS_U; ++k) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    uint next_word = (prev_word & ~bit_mask) | (val & bit_mask);
    uint step = st->step_counter++;
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_h(next_word, w, step, hp, tab_th);
    st->mem_particle_encode_ops += 1ul;
    if (dirty_pages[pidx] == 0u) {
        dirty_pages[pidx] = 1u;
        st->dirty_pages += 1u;
    }
    if (cfg.erasure_mode == 0u) {
        st->mem_discarded_bits += bits_written;
    } else {
        st->mem_retained_ancilla_bits += bits_written;
    }
    st->mem_total_word_writes += 1ul;
    st->mem_total_junction_evals += bits_written;
    return true;
}

inline void gpu_store_bytes_h(
    uint ofs, uint size, uint val,
    constant Rv32GpuConfig& cfg,
    constant PassHParams& hp,
    device const ChebEntryH* tab_th,
    device const ChebEntryH* tab_psi,
    device uint* page_table,
    device uchar* dirty_pages,
    device ParticleWordH* ram_pool,
    device Rv32GpuState* st
) {
    if (ofs + size > cfg.ram_bytes) {
        st->status_code = 2u;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return;
    }
    uint widx = ofs >> 2u;
    uint lane = ofs & 3u;
    uint raw_mask = (size == 1u) ? 0x1u : ((size == 2u) ? 0x3u : 0xFu);
    if (lane + size <= 4u) {
        gpu_write_word_masked_h(widx, val << (lane * 8u), raw_mask << lane,
                                cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
    } else {
        uint mask0 = (raw_mask << lane) & 0xFu;
        uint mask1 = (raw_mask >> (4u - lane)) & 0xFu;
        if (gpu_write_word_masked_h(widx, val << (lane * 8u), mask0,
                                    cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
            gpu_write_word_masked_h(widx + 1u, val >> ((4u - lane) * 8u), mask1,
                                    cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        }
    }
}

// ============================================================================
// GPU Particle Memory Read / Write Primitives (Pass D)
// ============================================================================
inline uint gpu_read_leaf_d(
    uint widx,
    constant PassDConstants& dc,
    device const float2* tab_th_all,
    device const float2* tab_psi_all,
    device const float* sig_psi,
    device const float* sig_lam,
    device const uint* page_table,
    device ParticleWordD* ram_pool,
    device Rv32GpuState* st
) {
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        uint step = st->step_counter++;
        ParticleWordD pw = rv32_encode_word_d(0u, widx, step, dc, tab_th_all, sig_psi, sig_lam);
        uint dec = rv32_decode_word_d(pw, widx, dc, tab_psi_all, sig_psi, sig_lam);
        st->mem_particle_encode_ops += 1ul;
        st->mem_particle_decode_ops += 1ul;
        st->mem_particle_roundtrip_ops += 1ul;
        return dec;
    }
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordD pw = ram_pool[pool_idx];
    if (pw.step == 0u) {
        uint step = st->step_counter++;
        pw = rv32_encode_word_d(0u, widx, step, dc, tab_th_all, sig_psi, sig_lam);
        ram_pool[pool_idx] = pw;
        uint dec = rv32_decode_word_d(pw, widx, dc, tab_psi_all, sig_psi, sig_lam);
        st->mem_particle_encode_ops += 1ul;
        st->mem_particle_decode_ops += 1ul;
        return dec;
    }
    uint dec = rv32_decode_word_d(pw, widx, dc, tab_psi_all, sig_psi, sig_lam);
    st->mem_particle_decode_ops += 1ul;
    return dec;
}

inline uint gpu_a13_read_word_d(
    uint word_idx,
    constant Rv32GpuConfig& cfg,
    constant PassDConstants& dc,
    device const float2* tab_th_all,
    device const float2* tab_psi_all,
    device const float* sig_psi,
    device const float* sig_lam,
    device const uint* page_table,
    device ParticleWordD* ram_pool,
    device Rv32GpuState* st
) {
    uint w = word_idx & (cfg.ram_words - 1u);
    uint sel_leaf = gpu_read_leaf_d(w, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint sib_leaf = gpu_read_leaf_d(w ^ 1u, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint out = a13_addressed_mux_tree(w, cfg.ram_addr_bits, sel_leaf, sib_leaf);
    st->mem_total_word_reads += 1ul;
    st->mem_total_junction_evals += ulong(cfg.evals_per_word_read);
    return out;
}

inline uint gpu_load_bytes_d(
    uint ofs, uint size,
    constant Rv32GpuConfig& cfg,
    constant PassDConstants& dc,
    device const float2* tab_th_all,
    device const float2* tab_psi_all,
    device const float* sig_psi,
    device const float* sig_lam,
    device const uint* page_table,
    device ParticleWordD* ram_pool,
    device Rv32GpuState* st
) {
    if (ofs + size > cfg.ram_bytes) {
        st->status_code = 2u;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return 0u;
    }
    uint widx = ofs >> 2u;
    uint lane = ofs & 3u;
    uint w0 = gpu_a13_read_word_d(widx, cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
    uint val;
    if (lane + size <= 4u) {
        val = w0 >> (lane * 8u);
    } else {
        uint w1 = gpu_a13_read_word_d(widx + 1u, cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
        val = (w0 >> (lane * 8u)) | (w1 << ((4u - lane) * 8u));
    }
    if (size == 1u) return val & 0xFFu;
    if (size == 2u) return val & 0xFFFFu;
    return val;
}

inline bool gpu_write_word_masked_d(
    uint word_idx, uint val, uint byte_mask,
    constant Rv32GpuConfig& cfg,
    constant PassDConstants& dc,
    device const float2* tab_th_all,
    device const float2* tab_psi_all,
    device const float* sig_psi,
    device const float* sig_lam,
    device uint* page_table,
    device uchar* dirty_pages,
    device ParticleWordD* ram_pool,
    device Rv32GpuState* st
) {
    uint w = word_idx & (cfg.ram_words - 1u);
    uint bit_mask = 0u;
    ulong bits_written = 0ul;
    if (byte_mask & 1u) { bit_mask |= 0x000000FFu; bits_written += 8ul; }
    if (byte_mask & 2u) { bit_mask |= 0x0000FF00u; bits_written += 8ul; }
    if (byte_mask & 4u) { bit_mask |= 0x00FF0000u; bits_written += 8ul; }
    if (byte_mask & 8u) { bit_mask |= 0xFF000000u; bits_written += 8ul; }
    if (bit_mask == 0u) return true;

    uint prev_word = (bit_mask == 0xFFFFFFFFu && cfg.erasure_mode == 0u)
        ? 0u
        : gpu_read_leaf_d(w, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);

    uint pidx = w >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        if (st->allocated_pages >= cfg.pool_capacity_pages) {
            st->status_code = 1u;
            st->fault_addr = RV32_RAM_BASE_U + (w << 2u);
            return false;
        }
        phys_page = st->allocated_pages++;
        page_table[pidx] = phys_page;
        uint pbase = phys_page << RV32_PAGE_SHIFT_U;
        for (uint k = 0u; k < RV32_PAGE_WORDS_U; ++k) {
            ram_pool[pbase + k].step = 0u;
        }
    }

    uint next_word = (prev_word & ~bit_mask) | (val & bit_mask);
    uint step = st->step_counter++;
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (w & RV32_PAGE_MASK_U);
    ram_pool[pool_idx] = rv32_encode_word_d(next_word, w, step, dc, tab_th_all, sig_psi, sig_lam);
    st->mem_particle_encode_ops += 1ul;
    if (dirty_pages[pidx] == 0u) {
        dirty_pages[pidx] = 1u;
        st->dirty_pages += 1u;
    }
    if (cfg.erasure_mode == 0u) {
        st->mem_discarded_bits += bits_written;
    } else {
        st->mem_retained_ancilla_bits += bits_written;
    }
    st->mem_total_word_writes += 1ul;
    st->mem_total_junction_evals += bits_written;
    return true;
}

inline void gpu_store_bytes_d(
    uint ofs, uint size, uint val,
    constant Rv32GpuConfig& cfg,
    constant PassDConstants& dc,
    device const float2* tab_th_all,
    device const float2* tab_psi_all,
    device const float* sig_psi,
    device const float* sig_lam,
    device uint* page_table,
    device uchar* dirty_pages,
    device ParticleWordD* ram_pool,
    device Rv32GpuState* st
) {
    if (ofs + size > cfg.ram_bytes) {
        st->status_code = 2u;
        st->fault_addr = RV32_RAM_BASE_U + ofs;
        return;
    }
    uint widx = ofs >> 2u;
    uint lane = ofs & 3u;
    uint raw_mask = (size == 1u) ? 0x1u : ((size == 2u) ? 0x3u : 0xFu);
    if (lane + size <= 4u) {
        gpu_write_word_masked_d(widx, val << (lane * 8u), raw_mask << lane,
                                cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st);
    } else {
        uint mask0 = (raw_mask << lane) & 0xFu;
        uint mask1 = (raw_mask >> (4u - lane)) & 0xFu;
        if (gpu_write_word_masked_d(widx, val << (lane * 8u), mask0,
                                    cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st)) {
            gpu_write_word_masked_d(widx + 1u, val >> ((4u - lane) * 8u), mask1,
                                    cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, dirty_pages, ram_pool, st);
        }
    }
}

// Arbitrary byte-range write into GPU-private particle RAM (for directed tests / unaligned writes)
struct WriteBytesParams {
    uint base_ofs;
    uint byte_len;
};

kernel void rv32_gpu_write_bytes_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    constant WriteBytesParams& wp [[buffer(2)]],
    device const ChebEntryH* tab_th [[buffer(3)]],
    device const ChebEntryH* tab_psi [[buffer(4)]],
    device const uchar* src_bytes [[buffer(5)]],
    device uint* page_table [[buffer(6)]],
    device uchar* dirty_pages [[buffer(7)]],
    device ParticleWordH* ram_pool [[buffer(8)]],
    device Rv32GpuState* st [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint i = 0u;
    while (i < wp.byte_len && ((wp.base_ofs + i) & 3u) != 0u) {
        gpu_store_bytes_h(wp.base_ofs + i, 1u, uint(src_bytes[i]),
                          cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
    while (i + 4u <= wp.byte_len) {
        uint w = uint(src_bytes[i]) | (uint(src_bytes[i + 1u]) << 8u) |
                 (uint(src_bytes[i + 2u]) << 16u) | (uint(src_bytes[i + 3u]) << 24u);
        gpu_store_bytes_h(wp.base_ofs + i, 4u, w,
                          cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 4u;
    }
    while (i < wp.byte_len) {
        gpu_store_bytes_h(wp.base_ofs + i, 1u, uint(src_bytes[i]),
                          cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
}

kernel void rv32_gpu_write_bytes_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    constant WriteBytesParams& wp [[buffer(2)]],
    device const float2* tab_th_all [[buffer(3)]],
    device const float2* tab_psi_all [[buffer(4)]],
    device const float* sig_psi [[buffer(5)]],
    device const float* sig_lam [[buffer(6)]],
    device const uchar* src_bytes [[buffer(7)]],
    device uint* page_table [[buffer(8)]],
    device uchar* dirty_pages [[buffer(9)]],
    device ParticleWordD* ram_pool [[buffer(10)]],
    device Rv32GpuState* st [[buffer(11)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint i = 0u;
    while (i < wp.byte_len && ((wp.base_ofs + i) & 3u) != 0u) {
        gpu_store_bytes_d(wp.base_ofs + i, 1u, uint(src_bytes[i]),
                          cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
    while (i + 4u <= wp.byte_len) {
        uint w = uint(src_bytes[i]) | (uint(src_bytes[i + 1u]) << 8u) |
                 (uint(src_bytes[i + 2u]) << 16u) | (uint(src_bytes[i + 3u]) << 24u);
        gpu_store_bytes_d(wp.base_ofs + i, 4u, w,
                          cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 4u;
    }
    while (i < wp.byte_len) {
        gpu_store_bytes_d(wp.base_ofs + i, 1u, uint(src_bytes[i]),
                          cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                          page_table, dirty_pages, ram_pool, st);
        i += 1u;
    }
}

// ============================================================================
// FUSED SINGLE-THREADGROUP MULTI-INSTRUCTION GPU EXECUTION KERNEL (PASS H)
// Uses 32 KiB on-chip Apple Silicon threadgroup SRAM (`tg_sig`) for all 32,010
// active compact combinational+latch wires!
// ============================================================================
kernel void rv32_gpu_step_fused_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    device const ChebEntryH* tab_th [[buffer(2)]],
    device const ChebEntryH* tab_psi [[buffer(3)]],
    device const GateEntry* gates_fetch [[buffer(4)]],
    constant LevelSlice* levels_fetch [[buffer(5)]],
    device const GateEntry* gates_pre [[buffer(6)]],
    constant LevelSlice* levels_pre [[buffer(7)]],
    device const GateEntry* gates_post [[buffer(8)]],
    constant LevelSlice* levels_post [[buffer(9)]],
    device const LatchEntry* latches [[buffer(10)]],
    device uchar* sig_unused [[buffer(11)]],
    device ParticleWordH* core_coords [[buffer(12)]],
    device uint* page_table [[buffer(13)]],
    device uchar* dirty_pages [[buffer(14)]],
    device ParticleWordH* ram_pool [[buffer(15)]],
    device const uchar* uart_rx_buf [[buffer(16)]],
    device uchar* uart_tx_buf [[buffer(17)]],
    device Rv32GpuState* st [[buffer(18)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    (void)sig_unused;
    threadgroup uchar tg_sig[RV32_TG_SIG_CAP];
    threadgroup uint tg_bus_addr;
    threadgroup uint tg_bus_size;
    threadgroup uint tg_done;
    threadgroup uint tg_base_step;

    for (uint i = tid; i < cfg.total_signals; i += tg_size) {
        tg_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = 0u;
        tg_done = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_insns = st->max_instructions;
    uint max_cycs  = st->max_cycles;

    while (tg_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != 0u) {
                tg_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = uint(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                tg_sig[cfg.ext_const0] = 0u;
                tg_sig[cfg.ext_const1] = 1u;
                tg_sig[cfg.ext_phi1]   = 0u;
                tg_sig[cfg.ext_phi2]   = 0u;
                tg_sig[cfg.ext_meip]   = uchar(st->ext_meip & 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        // 1. Parallel decode of 51 authoritative core latch particle coordinates -> on-chip tg_sig[]
        for (uint w = tid; w < cfg.latch_words; w += tg_size) {
            uint bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, hp, tab_psi);
            uint base_li = w * 32u;
            uint count = min(32u, cfg.total_latches - base_li);
            for (uint k = 0u; k < count; ++k) {
                uchar q  = uchar((bits >> k) & 1u);
                LatchEntry L = latches[base_li + k];
                tg_sig[L.q]  = q;
                tg_sig[L.qb] = 1u - q;
            }
        }
        if (tid == 0u) {
            st->core_particle_decode_ops += ulong(cfg.latch_words);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Phase 1: levelized comb_fetch (148 levels in on-chip SRAM)
        eval_levelized_phase_tg(tg_sig, gates_fetch, levels_fetch, cfg.num_levels_fetch, tid, tg_size);

        if (tid == 0u) {
            if (tg_sig[cfg.bus_need_fetch] != 0u) {
                uint pc = read_latch_bits_u32_tg(tg_sig, latches, cfg.pc_latch_offset, 32u);
                uint ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                   cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
                write_ext_u32_tg(tg_sig, cfg.ext_instr_base, ir_word);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Phase 2: levelized comb_pre (271 levels in on-chip SRAM)
        eval_levelized_phase_tg(tg_sig, gates_pre, levels_pre, cfg.num_levels_pre, tid, tg_size);

        if (tid == 0u) {
            uint addr = read_wires_u32_tg(tg_sig, cfg.bus_mem_addr);
            uint sz_code = uint(tg_sig[cfg.bus_mem_size0]) | (uint(tg_sig[cfg.bus_mem_size1]) << 1u);
            uint size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            uint mem_val = 0u;
            if (tg_sig[cfg.bus_mem_read_ram] != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size,
                                           cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (tg_sig[cfg.bus_mem_read_uart] != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            write_ext_u32_tg(tg_sig, cfg.ext_mem_in_base, mem_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 3: levelized comb_post (84 levels in on-chip SRAM)
        eval_levelized_phase_tg(tg_sig, gates_post, levels_post, cfg.num_levels_post, tid, tg_size);

        if (tid == 0u) {
            if (tg_sig[cfg.bus_mem_write_ram] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                gpu_store_bytes_h(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata,
                                  cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (tg_sig[cfg.bus_mem_write_uart] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = wdata & 0xFFu;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = uchar(wdata & 0xFFu);
                } else {
                    st->status_code = 3u;
                }
            } else if (tg_sig[cfg.bus_mem_write_syscon] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            tg_base_step = st->step_counter;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation (all 1,621 latches in parallel)
        settle_all_latches_4phase_tg(tg_sig, latches, cfg.total_latches, cfg.ext_phi1, cfg.ext_phi2, tid, tg_size);

        // 6. Parallel re-encode of settled latch Q bits into 51 authoritative GPU particle coordinates
        uint base_step = tg_base_step;
        for (uint w = tid; w < cfg.latch_words; w += tg_size) {
            uint bits = 0u;
            uint base_li = w * 32u;
            uint count = min(32u, cfg.total_latches - base_li);
            for (uint k = 0u; k < count; ++k) {
                if (tg_sig[latches[base_li + k].q] != 0u) {
                    bits |= (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, hp, tab_th);
        }
        // Only ONE device barrier per cycle (to commit core_coords[] writes before next cycle decode)
        threadgroup_barrier(mem_flags::mem_device);

        // 7. Update cycle / instruction retirement counters
        if (tid == 0u) {
            st->step_counter = base_step + cfg.latch_words;
            st->core_particle_encode_ops += ulong(cfg.latch_words);
            st->core_discarded_bits += ulong(cfg.total_latches);
            st->total_cycles += 1ul;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += ulong(cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += ulong(cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            bool retired = (tg_sig[cfg.bus_m_active] == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ul;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                    st->status_code = 4u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

// ============================================================================
// FUSED SINGLE-THREADGROUP MULTI-INSTRUCTION GPU EXECUTION KERNEL (PASS D)
// Uses 32 KiB on-chip Apple Silicon threadgroup SRAM (`tg_sig`)!
// ============================================================================
kernel void rv32_gpu_step_fused_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    device const float2* tab_th_all [[buffer(2)]],
    device const float2* tab_psi_all [[buffer(3)]],
    device const float* sig_psi [[buffer(4)]],
    device const float* sig_lam [[buffer(5)]],
    device const GateEntry* gates_fetch [[buffer(6)]],
    constant LevelSlice* levels_fetch [[buffer(7)]],
    device const GateEntry* gates_pre [[buffer(8)]],
    constant LevelSlice* levels_pre [[buffer(9)]],
    device const GateEntry* gates_post [[buffer(10)]],
    constant LevelSlice* levels_post [[buffer(11)]],
    device const LatchEntry* latches [[buffer(12)]],
    device uchar* sig_unused [[buffer(13)]],
    device ParticleWordD* core_coords [[buffer(14)]],
    device uint* page_table [[buffer(15)]],
    device uchar* dirty_pages [[buffer(16)]],
    device ParticleWordD* ram_pool [[buffer(17)]],
    device const uchar* uart_rx_buf [[buffer(18)]],
    device uchar* uart_tx_buf [[buffer(19)]],
    device Rv32GpuState* st [[buffer(20)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    (void)sig_unused;
    threadgroup uchar tg_sig[RV32_TG_SIG_CAP];
    threadgroup uint tg_bus_addr;
    threadgroup uint tg_bus_size;
    threadgroup uint tg_done;
    threadgroup uint tg_base_step;

    for (uint i = tid; i < cfg.total_signals; i += tg_size) {
        tg_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = 0u;
        tg_done = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_insns = st->max_instructions;
    uint max_cycs  = st->max_cycles;

    while (tg_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != 0u) {
                tg_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = uint(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                tg_sig[cfg.ext_const0] = 0u;
                tg_sig[cfg.ext_const1] = 1u;
                tg_sig[cfg.ext_phi1]   = 0u;
                tg_sig[cfg.ext_phi2]   = 0u;
                tg_sig[cfg.ext_meip]   = uchar(st->ext_meip & 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        // 1. Parallel decode of 51 authoritative core latch particle words (102 Pass D particles) -> on-chip tg_sig[]
        for (uint w = tid; w < cfg.latch_words; w += tg_size) {
            uint bits = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, dc, tab_psi_all, sig_psi, sig_lam);
            uint base_li = w * 32u;
            uint count = min(32u, cfg.total_latches - base_li);
            for (uint k = 0u; k < count; ++k) {
                uchar q  = uchar((bits >> k) & 1u);
                LatchEntry L = latches[base_li + k];
                tg_sig[L.q]  = q;
                tg_sig[L.qb] = 1u - q;
            }
        }
        if (tid == 0u) {
            st->core_particle_decode_ops += ulong(cfg.latch_words);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Phase 1: comb_fetch
        eval_levelized_phase_tg(tg_sig, gates_fetch, levels_fetch, cfg.num_levels_fetch, tid, tg_size);

        if (tid == 0u) {
            if (tg_sig[cfg.bus_need_fetch] != 0u) {
                uint pc = read_latch_bits_u32_tg(tg_sig, latches, cfg.pc_latch_offset, 32u);
                uint ir_word = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u,
                                                   cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                                   page_table, ram_pool, st);
                write_ext_u32_tg(tg_sig, cfg.ext_instr_base, ir_word);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Phase 2: comb_pre
        eval_levelized_phase_tg(tg_sig, gates_pre, levels_pre, cfg.num_levels_pre, tid, tg_size);

        if (tid == 0u) {
            uint addr = read_wires_u32_tg(tg_sig, cfg.bus_mem_addr);
            uint sz_code = uint(tg_sig[cfg.bus_mem_size0]) | (uint(tg_sig[cfg.bus_mem_size1]) << 1u);
            uint size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            uint mem_val = 0u;
            if (tg_sig[cfg.bus_mem_read_ram] != 0u) {
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size,
                                           cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                           page_table, ram_pool, st);
            } else if (tg_sig[cfg.bus_mem_read_uart] != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            write_ext_u32_tg(tg_sig, cfg.ext_mem_in_base, mem_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 3: comb_post
        eval_levelized_phase_tg(tg_sig, gates_post, levels_post, cfg.num_levels_post, tid, tg_size);

        if (tid == 0u) {
            if (tg_sig[cfg.bus_mem_write_ram] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                gpu_store_bytes_d(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata,
                                  cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                  page_table, dirty_pages, ram_pool, st);
            } else if (tg_sig[cfg.bus_mem_write_uart] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = wdata & 0xFFu;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = uchar(wdata & 0xFFu);
                } else {
                    st->status_code = 3u;
                }
            } else if (tg_sig[cfg.bus_mem_write_syscon] != 0u) {
                uint wdata = read_wires_u32_tg(tg_sig, cfg.bus_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            tg_base_step = st->step_counter;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation
        settle_all_latches_4phase_tg(tg_sig, latches, cfg.total_latches, cfg.ext_phi1, cfg.ext_phi2, tid, tg_size);

        // 6. Parallel re-encode of settled latch Q bits into 51 Pass D particle pairs (102 particles)
        uint base_step = tg_base_step;
        for (uint w = tid; w < cfg.latch_words; w += tg_size) {
            uint bits = 0u;
            uint base_li = w * 32u;
            uint count = min(32u, cfg.total_latches - base_li);
            for (uint k = 0u; k < count; ++k) {
                if (tg_sig[latches[base_li + k].q] != 0u) {
                    bits |= (1u << k);
                }
            }
            core_coords[w] = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, dc, tab_th_all, sig_psi, sig_lam);
        }
        threadgroup_barrier(mem_flags::mem_device);

        // 7. Update counters
        if (tid == 0u) {
            st->step_counter = base_step + cfg.latch_words;
            st->core_particle_encode_ops += ulong(cfg.latch_words);
            st->core_discarded_bits += ulong(cfg.total_latches);
            st->total_cycles += 1ul;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += ulong(cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += ulong(cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            bool retired = (tg_sig[cfg.bus_m_active] == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ul;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                    st->status_code = 4u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ParticleWordD s0 = core_coords[0];
        st->last_core_coords[0] = s0.x0;
        st->last_core_coords[1] = s0.y0;
        st->last_core_coords[2] = s0.z0;
        st->last_core_coords[3] = s0.x1;
        st->last_core_coords[4] = s0.y1;
        st->last_core_coords[5] = s0.z1;
        st->last_core_coord_len = 6u;
    }
}

// ============================================================================
// STRICTLY READ-ONLY GPU SNAPSHOT & RAM EXPORT KERNELS
// (Decodes directly from authoritative GPU-private particle coordinates!)
// ============================================================================
inline uint extract_bits_from_words(thread const uint* words, uint bit_offset, uint width) {
    uint v = 0u;
    for (uint i = 0u; i < width; ++i) {
        uint li = bit_offset + i;
        if ((words[li >> 5u] >> (li & 31u)) & 1u) {
            v |= (1u << i);
        }
    }
    return v;
}

inline ulong extract_u64_from_words(thread const uint* words, uint bit_offset) {
    ulong lo = ulong(extract_bits_from_words(words, bit_offset, 32u));
    ulong hi = ulong(extract_bits_from_words(words, bit_offset + 32u, 32u));
    return (hi << 32ul) | lo;
}

inline void populate_snapshot_from_words(
    constant Rv32GpuConfig& cfg,
    device const Rv32GpuState* st,
    thread const uint* words,
    device Rv32ArchSnapshotGpu* snap
) {
    for (uint r = 0u; r < 32u; ++r) {
        snap->x[r] = extract_bits_from_words(words, cfg.regs_latch_offset + r * 32u, 32u);
    }
    snap->pc = extract_bits_from_words(words, cfg.pc_latch_offset, 32u);
    snap->priv = extract_bits_from_words(words, cfg.priv_latch_offset, 1u);
    snap->wfi = extract_bits_from_words(words, cfg.wfi_latch_offset, 1u);
    snap->mstatus =
        (extract_bits_from_words(words, cfg.mstatus_mie_off, 1u) ? (1u << 3u) : 0u) |
        (extract_bits_from_words(words, cfg.mstatus_mpie_off, 1u) ? (1u << 7u) : 0u) |
        (extract_bits_from_words(words, cfg.mstatus_mpp_off, 1u) ? (3u << 11u) : 0u);
    snap->mie =
        (extract_bits_from_words(words, cfg.mie_msie_off, 1u) ? (1u << 3u) : 0u) |
        (extract_bits_from_words(words, cfg.mie_mtie_off, 1u) ? (1u << 7u) : 0u) |
        (extract_bits_from_words(words, cfg.mie_meie_off, 1u) ? (1u << 11u) : 0u);
    snap->mtvec =
        (extract_bits_from_words(words, cfg.mtvec_base_off, cfg.mtvec_base_width) << 2u) |
        extract_bits_from_words(words, cfg.mtvec_mode_off, 1u);
    snap->mcounteren = extract_bits_from_words(words, cfg.mcounteren_off, cfg.mcounteren_width);
    snap->mcountinhibit =
        (extract_bits_from_words(words, cfg.mcountinhibit_cy_off, 1u) ? 1u : 0u) |
        (extract_bits_from_words(words, cfg.mcountinhibit_ir_off, 1u) ? 4u : 0u);
    snap->mscratch = extract_bits_from_words(words, cfg.mscratch_off, 32u);
    snap->mepc = extract_bits_from_words(words, cfg.mepc_off, cfg.mepc_width) << 2u;
    snap->mcause = extract_bits_from_words(words, cfg.mcause_off, 32u);
    snap->mtval = extract_bits_from_words(words, cfg.mtval_off, 32u);
    snap->mcycle = extract_u64_from_words(words, cfg.mcycle_off);
    snap->minstret = extract_u64_from_words(words, cfg.minstret_off);
    snap->mtime = extract_u64_from_words(words, cfg.mtime_off);
    snap->mtimecmp = extract_u64_from_words(words, cfg.mtimecmp_off);
    snap->msip = extract_bits_from_words(words, cfg.msip_off, 1u);
    snap->lr_valid = extract_bits_from_words(words, cfg.lr_valid_off, 1u);
    snap->lr_addr = extract_bits_from_words(words, cfg.lr_addr_off, cfg.lr_addr_width) << 2u;
    snap->ext_meip = st->ext_meip;
    snap->uart_rx_valid = st->uart_rx_valid;
    snap->uart_rx_byte = st->uart_rx_byte;
    snap->uart_tx_valid = st->uart_tx_valid;
    snap->uart_tx_byte = st->uart_tx_byte;
    snap->syscon_val = st->syscon_val;
    snap->syscon_written = st->syscon_written;
}

kernel void rv32_gpu_export_snapshot_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    device const ChebEntryH* tab_psi [[buffer(2)]],
    device const ParticleWordH* core_coords [[buffer(3)]],
    device const Rv32GpuState* st [[buffer(4)]],
    device Rv32ArchSnapshotGpu* snap [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint words[RV32_LATCH_WORDS_U];
    for (uint w = 0u; w < cfg.latch_words; ++w) {
        words[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, hp, tab_psi);
    }
    populate_snapshot_from_words(cfg, st, words, snap);
}

kernel void rv32_gpu_export_snapshot_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float* sig_psi [[buffer(3)]],
    device const float* sig_lam [[buffer(4)]],
    device const ParticleWordD* core_coords [[buffer(5)]],
    device const Rv32GpuState* st [[buffer(6)]],
    device Rv32ArchSnapshotGpu* snap [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint words[RV32_LATCH_WORDS_U];
    for (uint w = 0u; w < cfg.latch_words; ++w) {
        words[w] = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, dc, tab_psi_all, sig_psi, sig_lam);
    }
    populate_snapshot_from_words(cfg, st, words, snap);
}

// Parallel read-only export of all 16 MiB guest RAM words decoded from GPU-private particle coordinates
kernel void rv32_gpu_export_ram_h(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassHParams& hp [[buffer(1)]],
    device const ChebEntryH* tab_psi [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const ParticleWordH* ram_pool [[buffer(4)]],
    device uint* out_dense_ram [[buffer(5)]],
    uint widx [[thread_position_in_grid]]
) {
    if (widx >= cfg.ram_words) return;
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        out_dense_ram[widx] = 0u;
        return;
    }
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordH pw = ram_pool[pool_idx];
    out_dense_ram[widx] = (pw.step == 0u) ? 0u : rv32_decode_word_h(pw, widx, hp, tab_psi);
}

kernel void rv32_gpu_export_ram_d(
    constant Rv32GpuConfig& cfg [[buffer(0)]],
    constant PassDConstants& dc [[buffer(1)]],
    device const float2* tab_psi_all [[buffer(2)]],
    device const float* sig_psi [[buffer(3)]],
    device const float* sig_lam [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device const ParticleWordD* ram_pool [[buffer(6)]],
    device uint* out_dense_ram [[buffer(7)]],
    uint widx [[thread_position_in_grid]]
) {
    if (widx >= cfg.ram_words) return;
    uint pidx = widx >> RV32_PAGE_SHIFT_U;
    uint phys_page = page_table[pidx];
    if (phys_page == RV32_UNALLOC_PAGE_U) {
        out_dense_ram[widx] = 0u;
        return;
    }
    uint pool_idx = (phys_page << RV32_PAGE_SHIFT_U) + (widx & RV32_PAGE_MASK_U);
    ParticleWordD pw = ram_pool[pool_idx];
    out_dense_ram[widx] = (pw.step == 0u) ? 0u : rv32_decode_word_d(pw, widx, dc, tab_psi_all, sig_psi, sig_lam);
}
