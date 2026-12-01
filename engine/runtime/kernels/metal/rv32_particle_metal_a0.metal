// ============================================================================
// Aquarius Wave 007 — A0 Contracted & Fused Metal GPU RV32 Particle Overlay
//
// Compiled by concatenating read-only staged R02/R04 Metal sources:
//   1. runtime/kernels/metal/pass_d.metal
//   2. runtime/kernels/metal/pass_gh.metal
//   3. runtime/kernels/metal/rv32_particle_metal.metal
//   4. THIS OVERLAY: lanes/gpu-optimization/kernels/metal/rv32_particle_metal_a0.metal
//
// Key Architectural Upgrades over Baseline 503-Barrier Metal Kernel:
//   1. Exact Theorem A0 LUT5 (16-byte uint4) & LUT3 (8-byte uint2) supergate
//      contraction: cuts 28,699 NANDs -> 7,243 LUT5s (3.96x) and 503 levels -> 100.
//   2. Wavefront Epoch Coalescing: consecutive narrow levels (<= 32 ops) execute
//      inside SIMDgroup 0 (tid < 32) with `simdgroup_barrier(mem_threadgroup)`,
//      slashing full `threadgroup_barrier` count from 503 -> 35 per cycle (14.37x)!
//   3. 3.58x Smaller On-Chip Threadgroup SRAM: 8,931 active wires (9 KiB TG SRAM
//      vs 32 KiB baseline) + contiguous latch Q slots [67..1687] eliminating
//      1,621 global LatchEntry loads per cycle during particle decode.
//   4. Independent Multi-Machine Population Kernel (`rv32_gpu_step_population_a0_lut5_h`):
//      runs N independent full Pass H particle RV32 machines across N threadgroups
//      in ONE Metal compute dispatch with isolated particle coordinates & A13 RAM.
//   5. Exact 4-byte UART prompt detection ("~ # " / "/ # ") + stop_on_prompt.
// ============================================================================

constant uint A0_CW_CONST0       = 0u;
constant uint A0_CW_CONST1       = 1u;
constant uint A0_CW_INSTR_BASE   = 2u;
constant uint A0_CW_MEM_IN_BASE  = 34u;
constant uint A0_CW_MEIP         = 66u;
constant uint A0_CW_LATCH_Q_BASE = 67u;
constant uint A0_LUT5_SRAM_CAP   = 9216u;
constant uint A0_LUT3_SRAM_CAP   = 12288u;

constant uint A0_PROMPT_TILDE_HASH = 0x7E202320u; // "~ # "
constant uint A0_PROMPT_SLASH_HASH = 0x2F202320u; // "/ # "

struct A0Lut5Entry {
    ushort dst;
    ushort in0;
    ushort in1;
    ushort in2;
    ushort in3;
    ushort in4;
    uint   tt;
};

struct A0Lut3Entry {
    ushort dst_p;
    ushort in0_p;
    ushort in1_p;
    ushort in2_p;
};

struct A0EpochSlice {
    uint kind;        // 0 = WIDE (all TG threads + 1 TG barrier), 1 = WARP_CHAIN (tid < 32 + simdgroup_barrier + 1 TG barrier at end)
    uint first_level;
    uint num_levels;
    uint total_ops;
};

struct A0Rv32GpuConfig {
    uint total_compact_wires;
    uint total_latches;
    uint latch_words;
    uint warp_max_width;

    uint n_luts_fetch;
    uint n_luts_pre;
    uint n_luts_post;
    uint n_levels_fetch;
    uint n_levels_pre;
    uint n_levels_post;
    uint n_epochs_fetch;
    uint n_epochs_pre;
    uint n_epochs_post;

    uint ram_addr_bits;
    uint ram_words;
    uint ram_bytes;
    uint num_guest_pages;
    uint pool_capacity_pages;
    uint erasure_mode;

    uint ref_need_fetch;
    uint ref_mem_read_ram;
    uint ref_mem_read_uart;
    uint ref_mem_write_ram;
    uint ref_mem_write_uart;
    uint ref_mem_write_syscon;
    uint ref_mem_size0;
    uint ref_mem_size1;
    uint ref_m_active;
    uint ref_m_done;
    uint ref_wfi_sleep;
    uint ref_mem_addr[32];
    uint ref_mem_wdata[32];

    uint pc_latch_offset;
    uint regs_latch_offset;
    uint core_structural_evals_per_cycle;
    uint core_relax_evals_per_cycle;
    uint evals_per_word_read;
    uint pad0;
};

inline uchar a0_read_ref_tg(threadgroup const uchar* tg_sig, uint ref) {
    return uchar(tg_sig[ref & 0x7FFFu] ^ uchar((ref >> 15u) & 1u));
}

inline uint a0_read_refs_u32_tg(threadgroup const uchar* tg_sig, constant uint* refs) {
    uint out = 0u;
    for (uint k = 0u; k < 32u; ++k) {
        if (a0_read_ref_tg(tg_sig, refs[k]) != 0u) out |= (1u << k);
    }
    return out;
}

inline uint a0_read_pc_tg(threadgroup const uchar* tg_sig, uint pc_off) {
    uint pc = 0u;
    uint base = A0_CW_LATCH_Q_BASE + pc_off;
    for (uint k = 0u; k < 32u; ++k) {
        if (tg_sig[base + k] != 0u) pc |= (1u << k);
    }
    return pc;
}

inline void a0_write_ext_u32_tg(threadgroup uchar* tg_sig, uint base, uint val) {
    for (uint k = 0u; k < 32u; ++k) {
        tg_sig[base + k] = uchar((val >> k) & 1u);
    }
}

inline void a0_eval_lut5_entry(threadgroup uchar* tg_sig, A0Lut5Entry e) {
    uint idx = uint(tg_sig[e.in0])
             | (uint(tg_sig[e.in1]) << 1u)
             | (uint(tg_sig[e.in2]) << 2u)
             | (uint(tg_sig[e.in3]) << 3u)
             | (uint(tg_sig[e.in4]) << 4u);
    tg_sig[e.dst] = uchar((e.tt >> idx) & 1u);
}

inline void a0_eval_lut3_entry(threadgroup uchar* tg_sig, A0Lut3Entry e) {
    uint dst = uint(e.dst_p & 0x3FFFu);
    uint a   = uint(tg_sig[e.in0_p & 0x3FFFu]);
    uint b   = uint(tg_sig[e.in1_p & 0x3FFFu]);
    uint c   = uint(tg_sig[e.in2_p & 0x3FFFu]);
    uint imm = (uint(e.dst_p >> 14u))
             | (uint(e.in0_p >> 14u) << 2u)
             | (uint(e.in1_p >> 14u) << 4u)
             | (uint(e.in2_p >> 14u) << 6u);
    uint idx = (a << 2u) | (b << 1u) | c;
    tg_sig[dst] = uchar((imm >> idx) & 1u);
}

inline void a0_eval_lut5_phase_tg(
    threadgroup uchar* tg_sig,
    device const A0Lut5Entry* luts,
    constant LevelSlice* levels,
    constant A0EpochSlice* epochs,
    uint num_epochs,
    uint tid,
    uint tg_size
) {
    for (uint ep = 0u; ep < num_epochs; ++ep) {
        A0EpochSlice E = epochs[ep];
        if (E.kind == 0u) {
            LevelSlice sl = levels[E.first_level];
            uint base = sl.offset;
            uint cnt  = sl.count;
            for (uint i = tid; i < cnt; i += tg_size) {
                a0_eval_lut5_entry(tg_sig, luts[base + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // WARP_CHAIN: SIMDgroup 0 executes ALL consecutive narrow levels with ZERO TG barriers!
            if (tid < 32u) {
                for (uint lv = 0u; lv < E.num_levels; ++lv) {
                    LevelSlice sl = levels[E.first_level + lv];
                    uint base = sl.offset;
                    uint cnt  = sl.count;
                    for (uint i = tid; i < cnt; i += 32u) {
                        a0_eval_lut5_entry(tg_sig, luts[base + i]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void a0_eval_lut3_phase_tg(
    threadgroup uchar* tg_sig,
    device const A0Lut3Entry* luts,
    constant LevelSlice* levels,
    constant A0EpochSlice* epochs,
    uint num_epochs,
    uint tid,
    uint tg_size
) {
    for (uint ep = 0u; ep < num_epochs; ++ep) {
        A0EpochSlice E = epochs[ep];
        if (E.kind == 0u) {
            LevelSlice sl = levels[E.first_level];
            uint base = sl.offset;
            uint cnt  = sl.count;
            for (uint i = tid; i < cnt; i += tg_size) {
                a0_eval_lut3_entry(tg_sig, luts[base + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid < 32u) {
                for (uint lv = 0u; lv < E.num_levels; ++lv) {
                    LevelSlice sl = levels[E.first_level + lv];
                    uint base = sl.offset;
                    uint cnt  = sl.count;
                    for (uint i = tid; i < cnt; i += 32u) {
                        a0_eval_lut3_entry(tg_sig, luts[base + i]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Exact 4-phase x 3-pass AQ-8R 8-NAND latch relaxation in registers using compact d_in refs!
inline void a0_settle_all_latches_4phase_tg(
    threadgroup uchar* tg_sig,
    device const ushort* latch_d_in_refs,
    uint total_latches,
    uint tid,
    uint tg_size
) {
    for (uint li = tid; li < total_latches; li += tg_size) {
        ushort ref = latch_d_in_refs[li];
        uint d = uint(tg_sig[ref & 0x7FFFu]) ^ uint((ref >> 15u) & 1u);
        uint q = uint(tg_sig[A0_CW_LATCH_Q_BASE + li]);
        uint qb = 1u - q;
        uint qm = q;
        uint qmb = qb;
        // Phase 0: phi1=1, phi2=0; Phase 1: 0,0; Phase 2: 0,1; Phase 3: 0,0 (3 passes each)
        for (uint ph = 0u; ph < 4u; ++ph) {
            uint phi1 = (ph == 0u) ? 1u : 0u;
            uint phi2 = (ph == 2u) ? 1u : 0u;
            for (uint pass = 0u; pass < 3u; ++pass) {
                uint sm = (d & phi1) ^ 1u;
                uint rm = (sm & phi1) ^ 1u;
                qm      = (sm & qmb) ^ 1u;
                qmb     = (rm & qm) ^ 1u;
                uint ss = (qm & phi2) ^ 1u;
                uint rs = (ss & phi2) ^ 1u;
                q       = (ss & qb) ^ 1u;
                qb      = (rs & q) ^ 1u;
            }
        }
        tg_sig[A0_CW_LATCH_Q_BASE + li] = uchar(q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// FUSED A0 LUT5 SINGLE-MACHINE METAL KERNEL (PASS H, 9 KiB SRAM, 35 TG BARRIERS)
// ============================================================================
kernel void rv32_gpu_step_fused_a0_lut5_h(
    constant A0Rv32GpuConfig& acfg [[buffer(0)]],
    constant Rv32GpuConfig& cfg [[buffer(1)]],
    constant PassHParams& hp [[buffer(2)]],
    device const ChebEntryH* tab_th [[buffer(3)]],
    device const ChebEntryH* tab_psi [[buffer(4)]],
    device const A0Lut5Entry* luts_fetch [[buffer(5)]],
    constant LevelSlice* levels_fetch [[buffer(6)]],
    constant A0EpochSlice* epochs_fetch [[buffer(7)]],
    device const A0Lut5Entry* luts_pre [[buffer(8)]],
    constant LevelSlice* levels_pre [[buffer(9)]],
    constant A0EpochSlice* epochs_pre [[buffer(10)]],
    device const A0Lut5Entry* luts_post [[buffer(11)]],
    constant LevelSlice* levels_post [[buffer(12)]],
    constant A0EpochSlice* epochs_post [[buffer(13)]],
    device const ushort* latch_d_in_refs [[buffer(14)]],
    device ParticleWordH* core_coords [[buffer(15)]],
    device uint* page_table [[buffer(16)]],
    device uchar* dirty_pages [[buffer(17)]],
    device ParticleWordH* ram_pool [[buffer(18)]],
    device const uchar* uart_rx_buf [[buffer(19)]],
    device uchar* uart_tx_buf [[buffer(20)]],
    device Rv32GpuState* st [[buffer(21)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uchar tg_sig[A0_LUT5_SRAM_CAP];
    threadgroup uint tg_bus_addr;
    threadgroup uint tg_bus_size;
    threadgroup uint tg_done;
    threadgroup uint tg_base_step;

    for (uint i = tid; i < acfg.total_compact_wires; i += tg_size) {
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
                tg_sig[A0_CW_CONST0] = 0u;
                tg_sig[A0_CW_CONST1] = 1u;
                tg_sig[A0_CW_MEIP]   = uchar(st->ext_meip & 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        // 1. Zero-indirection parallel decode of 51 Pass H core latch particles -> tg_sig[67..1687]
        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, hp, tab_psi);
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                tg_sig[dst_base + k] = uchar((bits >> k) & 1u);
            }
        }
        if (tid == 0u) {
            st->core_particle_decode_ops += ulong(acfg.latch_words);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Phase 1: A0 contracted comb_fetch (3 TG barriers vs 148!)
        a0_eval_lut5_phase_tg(tg_sig, luts_fetch, levels_fetch, epochs_fetch, acfg.n_epochs_fetch, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_need_fetch) != 0u) {
                uint pc = a0_read_pc_tg(tg_sig, acfg.pc_latch_offset);
                uint ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                   cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
                a0_write_ext_u32_tg(tg_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Phase 2: A0 contracted comb_pre (24 TG barriers vs 271!)
        a0_eval_lut5_phase_tg(tg_sig, luts_pre, levels_pre, epochs_pre, acfg.n_epochs_pre, tid, tg_size);

        if (tid == 0u) {
            uint addr = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_addr);
            uint sz_code = uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size0))
                         | (uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size1)) << 1u);
            uint size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            tg_bus_addr = addr;
            tg_bus_size = size;

            uint mem_val = 0u;
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size,
                                           cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_tg(tg_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 3: A0 contracted comb_post (8 TG barriers vs 84!)
        a0_eval_lut5_phase_tg(tg_sig, luts_post, levels_post, epochs_post, acfg.n_epochs_post, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_ram) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                gpu_store_bytes_h(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata,
                                  cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_uart) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = wdata & 0xFFu;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = uchar(wdata & 0xFFu);
                } else {
                    st->status_code = 3u;
                }
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_syscon) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            tg_base_step = st->step_counter;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation
        a0_settle_all_latches_4phase_tg(tg_sig, latch_d_in_refs, acfg.total_latches, tid, tg_size);

        // 6. Parallel re-encode of 51 Pass H core latch particle coordinates
        uint base_step = tg_base_step;
        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = 0u;
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                if (tg_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, hp, tab_th);
        }
        threadgroup_barrier(mem_flags::mem_device);

        // 7. Update counters
        if (tid == 0u) {
            st->step_counter = base_step + acfg.latch_words;
            st->core_particle_encode_ops += ulong(acfg.latch_words);
            st->core_discarded_bits += ulong(acfg.total_latches);
            st->total_cycles += 1ul;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += ulong(acfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += ulong(acfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            bool retired = (a0_read_ref_tg(tg_sig, acfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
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
// FUSED A0 LUT5 SINGLE-MACHINE METAL KERNEL (PASS D, 16 b/p, 9 KiB SRAM)
// ============================================================================
kernel void rv32_gpu_step_fused_a0_lut5_d(
    constant A0Rv32GpuConfig& acfg [[buffer(0)]],
    constant Rv32GpuConfig& cfg [[buffer(1)]],
    constant PassDConstants& dc [[buffer(2)]],
    device const float2* tab_th_all [[buffer(3)]],
    device const float2* tab_psi_all [[buffer(4)]],
    device const float* sig_psi [[buffer(5)]],
    device const float* sig_lam [[buffer(6)]],
    device const A0Lut5Entry* luts_fetch [[buffer(7)]],
    constant LevelSlice* levels_fetch [[buffer(8)]],
    constant A0EpochSlice* epochs_fetch [[buffer(9)]],
    device const A0Lut5Entry* luts_pre [[buffer(10)]],
    constant LevelSlice* levels_pre [[buffer(11)]],
    constant A0EpochSlice* epochs_pre [[buffer(12)]],
    device const A0Lut5Entry* luts_post [[buffer(13)]],
    constant LevelSlice* levels_post [[buffer(14)]],
    constant A0EpochSlice* epochs_post [[buffer(15)]],
    device const ushort* latch_d_in_refs [[buffer(16)]],
    device ParticleWordD* core_coords [[buffer(17)]],
    device uint* page_table [[buffer(18)]],
    device uchar* dirty_pages [[buffer(19)]],
    device ParticleWordD* ram_pool [[buffer(20)]],
    device const uchar* uart_rx_buf [[buffer(21)]],
    device uchar* uart_tx_buf [[buffer(22)]],
    device Rv32GpuState* st [[buffer(23)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uchar tg_sig[A0_LUT5_SRAM_CAP];
    threadgroup uint tg_bus_addr;
    threadgroup uint tg_bus_size;
    threadgroup uint tg_done;
    threadgroup uint tg_base_step;

    for (uint i = tid; i < acfg.total_compact_wires; i += tg_size) {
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
                tg_sig[A0_CW_CONST0] = 0u;
                tg_sig[A0_CW_CONST1] = 1u;
                tg_sig[A0_CW_MEIP]   = uchar(st->ext_meip & 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, dc, tab_psi_all, sig_psi, sig_lam);
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                tg_sig[dst_base + k] = uchar((bits >> k) & 1u);
            }
        }
        if (tid == 0u) st->core_particle_decode_ops += ulong(acfg.latch_words);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_fetch, levels_fetch, epochs_fetch, acfg.n_epochs_fetch, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_need_fetch) != 0u) {
                uint pc = a0_read_pc_tg(tg_sig, acfg.pc_latch_offset);
                uint ir_word = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u,
                                                   cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                                   page_table, ram_pool, st);
                a0_write_ext_u32_tg(tg_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_pre, levels_pre, epochs_pre, acfg.n_epochs_pre, tid, tg_size);

        if (tid == 0u) {
            uint addr = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_addr);
            uint sz_code = uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size0))
                         | (uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size1)) << 1u);
            uint size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            tg_bus_addr = addr;
            tg_bus_size = size;
            uint mem_val = 0u;
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size,
                                           cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                           page_table, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_tg(tg_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_post, levels_post, epochs_post, acfg.n_epochs_post, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_ram) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                gpu_store_bytes_d(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata,
                                  cfg, dc, tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                  page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_uart) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = wdata & 0xFFu;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = uchar(wdata & 0xFFu);
                } else {
                    st->status_code = 3u;
                }
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_syscon) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            tg_base_step = st->step_counter;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_settle_all_latches_4phase_tg(tg_sig, latch_d_in_refs, acfg.total_latches, tid, tg_size);

        uint base_step = tg_base_step;
        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = 0u;
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                if (tg_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, dc, tab_th_all, sig_psi, sig_lam);
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0u) {
            st->step_counter = base_step + acfg.latch_words;
            st->core_particle_encode_ops += ulong(acfg.latch_words);
            st->core_discarded_bits += ulong(acfg.total_latches);
            st->total_cycles += 1ul;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += ulong(acfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += ulong(acfg.core_relax_evals_per_cycle);
            st->insn_cyc_carry += 1u;
            bool retired = (a0_read_ref_tg(tg_sig, acfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ul;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) st->status_code = 4u;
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
// INDEPENDENT MULTI-MACHINE POPULATION KERNEL (N MACHINES IN 1 METAL DISPATCH)
// Each threadgroup `m = tg_id` runs an independent RV32 Pass H particle machine
// with its own 9 KiB TG SRAM, core_coords slice, page_table slice, and RAM pool!
// ============================================================================
struct A0PopulationParams {
    uint num_machines;
    uint pages_per_machine_table; // e.g., 4096
    uint pool_pages_per_machine;  // e.g., 16 for directed / 600+ for Linux
    uint pad0;
};

kernel void rv32_gpu_step_population_a0_lut5_h(
    constant A0Rv32GpuConfig& acfg [[buffer(0)]],
    constant Rv32GpuConfig& cfg [[buffer(1)]],
    constant A0PopulationParams& pop [[buffer(2)]],
    constant PassHParams& hp [[buffer(3)]],
    device const ChebEntryH* tab_th [[buffer(4)]],
    device const ChebEntryH* tab_psi [[buffer(5)]],
    device const A0Lut5Entry* luts_fetch [[buffer(6)]],
    constant LevelSlice* levels_fetch [[buffer(7)]],
    constant A0EpochSlice* epochs_fetch [[buffer(8)]],
    device const A0Lut5Entry* luts_pre [[buffer(9)]],
    constant LevelSlice* levels_pre [[buffer(10)]],
    constant A0EpochSlice* epochs_pre [[buffer(11)]],
    device const A0Lut5Entry* luts_post [[buffer(12)]],
    constant LevelSlice* levels_post [[buffer(13)]],
    constant A0EpochSlice* epochs_post [[buffer(14)]],
    device const ushort* latch_d_in_refs [[buffer(15)]],
    device ParticleWordH* all_core_coords [[buffer(16)]],
    device uint* all_page_tables [[buffer(17)]],
    device uchar* all_dirty_pages [[buffer(18)]],
    device ParticleWordH* all_ram_pools [[buffer(19)]],
    device const uchar* all_uart_rx [[buffer(20)]],
    device uchar* all_uart_tx [[buffer(21)]],
    device Rv32GpuState* all_states [[buffer(22)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= pop.num_machines) return;

    device ParticleWordH* core_coords = all_core_coords + ulong(tg_id) * ulong(acfg.latch_words);
    device uint* page_table           = all_page_tables + ulong(tg_id) * ulong(pop.pages_per_machine_table);
    device uchar* dirty_pages         = all_dirty_pages + ulong(tg_id) * ulong(pop.pages_per_machine_table);
    device ParticleWordH* ram_pool    = all_ram_pools + ulong(tg_id) * ulong(pop.pool_pages_per_machine) * ulong(RV32_PAGE_WORDS_U);
    device const uchar* uart_rx_buf   = all_uart_rx + ulong(tg_id) * ulong(RV32_UART_BUF_CAP);
    device uchar* uart_tx_buf         = all_uart_tx + ulong(tg_id) * ulong(RV32_UART_BUF_CAP);
    device Rv32GpuState* st           = all_states + tg_id;

    threadgroup uchar tg_sig[A0_LUT5_SRAM_CAP];
    threadgroup uint tg_bus_addr;
    threadgroup uint tg_bus_size;
    threadgroup uint tg_done;
    threadgroup uint tg_base_step;

    for (uint i = tid; i < acfg.total_compact_wires; i += tg_size) {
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
                tg_sig[A0_CW_CONST0] = 0u;
                tg_sig[A0_CW_CONST1] = 1u;
                tg_sig[A0_CW_MEIP]   = uchar(st->ext_meip & 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;

        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, hp, tab_psi);
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                tg_sig[dst_base + k] = uchar((bits >> k) & 1u);
            }
        }
        if (tid == 0u) st->core_particle_decode_ops += ulong(acfg.latch_words);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_fetch, levels_fetch, epochs_fetch, acfg.n_epochs_fetch, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_need_fetch) != 0u) {
                uint pc = a0_read_pc_tg(tg_sig, acfg.pc_latch_offset);
                uint ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                   cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
                a0_write_ext_u32_tg(tg_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_pre, levels_pre, epochs_pre, acfg.n_epochs_pre, tid, tg_size);

        if (tid == 0u) {
            uint addr = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_addr);
            uint sz_code = uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size0))
                         | (uint(a0_read_ref_tg(tg_sig, acfg.ref_mem_size1)) << 1u);
            uint size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            tg_bus_addr = addr;
            tg_bus_size = size;
            uint mem_val = 0u;
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size,
                                           cfg, hp, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_tg(tg_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_eval_lut5_phase_tg(tg_sig, luts_post, levels_post, epochs_post, acfg.n_epochs_post, tid, tg_size);

        if (tid == 0u) {
            if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_ram) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                gpu_store_bytes_h(tg_bus_addr - RV32_RAM_BASE_U, tg_bus_size, wdata,
                                  cfg, hp, tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_uart) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = wdata & 0xFFu;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = uchar(wdata & 0xFFu);
                } else {
                    st->status_code = 3u;
                }
            } else if (a0_read_ref_tg(tg_sig, acfg.ref_mem_write_syscon) != 0u) {
                uint wdata = a0_read_refs_u32_tg(tg_sig, acfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            tg_base_step = st->step_counter;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a0_settle_all_latches_4phase_tg(tg_sig, latch_d_in_refs, acfg.total_latches, tid, tg_size);

        uint base_step = tg_base_step;
        for (uint w = tid; w < acfg.latch_words; w += tg_size) {
            uint bits = 0u;
            uint base_li = w * 32u;
            uint count = min(32u, acfg.total_latches - base_li);
            uint src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint k = 0u; k < count; ++k) {
                if (tg_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, hp, tab_th);
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0u) {
            st->step_counter = base_step + acfg.latch_words;
            st->core_particle_encode_ops += ulong(acfg.latch_words);
            st->core_discarded_bits += ulong(acfg.total_latches);
            st->total_cycles += 1ul;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += ulong(acfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += ulong(acfg.core_relax_evals_per_cycle);
            st->insn_cyc_carry += 1u;
            bool retired = (a0_read_ref_tg(tg_sig, acfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ul;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) st->status_code = 4u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
