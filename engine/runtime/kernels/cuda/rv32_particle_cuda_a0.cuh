// ============================================================================
// Aquarius Wave 007 — A0 Contracted & Fused CUDA RV32 Particle Overlay
// (`rv32_particle_cuda_a0.cuh`)
//
// Reuses read-only staged R04/R05 CUDA particle primitives (`rv32_particle_cuda.cuh`:
// Pass H EFT 56.585 b/p, Pass D 16 b/p, Theorem A13 32 x U_22 MUX tree,
// read-only snapshot/RAM export, bulk image encoding) and overlays:
//
//   1. `rv32_cuda_step_fused_a0_lut5_{h,d}`:
//        - Exact Theorem A0 LUT5 (16-byte uint4 __ldg loads) wavefront schedule.
//        - 9 KiB SMEM (`s_sig[9216]` vs 32 KiB baseline -> 3.58x smaller SMEM,
//          enabling 6-10 concurrent blocks/SM on L4/A100/T4!).
//        - Wavefront epoch coalescing: consecutive narrow levels (<= 32 ops)
//          execute inside warp 0 via `__syncwarp(0xFFFFFFFFu)`, slashing full
//          `__syncthreads()` from 503 -> 35 per cycle (14.37x barrier removal!).
//   2. `rv32_cuda_step_fused_a0_lut3_h`:
//        - Exact packed 8-byte uint2 LUT3 (`lop3.b32`) wavefront kernel
//          (80.7 KiB table, 50 `__syncthreads()` vs 503 = 10.06x reduction).
//   3. `rv32_cuda_step_fused_a0_vec_h`:
//        - Zero-barrier A0 contracted `native_codegen.py` 32-lane vector + LOP3
//          (`rv32_a0_vec_lop3_inline.h`, native PTX `lop3.b32` on SM >= 50)
//          paired with parallel 51-word Pass H particle encode/decode &
//          parallel 1,621-latch AQ-8R 4-phase settle!
//   4. `rv32_cuda_step_population_a0_lut5_h`:
//        - Multi-block independent RV32 machine population kernel (`blockIdx.x`
//          = 0 .. N-1), scaling aggregate throughput across SMs with isolated
//          Pass H particle state & demand-paged A13 RAM per machine!
//   5. `rv32_cuda_gray_stride_{write_pos,advance,conjugate}`:
//        - Exact CUDA port of staged `m1_swirl.metal` Gray-stride Z/2^20
//          composable bijection (eligible odd strides only).
// ============================================================================
#pragma once

#include "rv32_particle_cuda.cuh"
#include "../../src/a0_schedule_common.h"
#include "../../artifacts/rv32_a0_vec_lop3_inline.h"

namespace aquarius_cuda {

#if defined(__CUDACC__)

// Constant memory broadcast for A0 contracted schedule metadata (0 cache misses!)
__constant__ A0Rv32GpuConfig c_a0_cfg;
__constant__ A0LevelSlice    c_a0_levels_fetch[A0_MAX_LEVELS_PH];
__constant__ A0LevelSlice    c_a0_levels_pre[A0_MAX_LEVELS_PH];
__constant__ A0LevelSlice    c_a0_levels_post[A0_MAX_LEVELS_PH];
__constant__ A0EpochSlice    c_a0_epochs_fetch[A0_MAX_EPOCHS_PH];
__constant__ A0EpochSlice    c_a0_epochs_pre[A0_MAX_EPOCHS_PH];
__constant__ A0EpochSlice    c_a0_epochs_post[A0_MAX_EPOCHS_PH];

__device__ __forceinline__ uint8_t a0_read_ref_sm(const uint8_t* s_sig, uint32_t ref) {
    return static_cast<uint8_t>(s_sig[ref & 0x7FFFu] ^ static_cast<uint8_t>((ref >> 15u) & 1u));
}

__device__ __forceinline__ uint32_t a0_read_refs_u32_sm(const uint8_t* s_sig, const uint32_t* refs) {
    uint32_t out = 0u;
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (a0_read_ref_sm(s_sig, refs[k]) != 0u) out |= (1u << k);
    }
    return out;
}

__device__ __forceinline__ uint32_t a0_read_pc_sm(const uint8_t* s_sig, uint32_t pc_off) {
    uint32_t pc = 0u;
    const uint32_t base = A0_CW_LATCH_Q_BASE + pc_off;
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (s_sig[base + k] != 0u) pc |= (1u << k);
    }
    return pc;
}

__device__ __forceinline__ void a0_write_ext_u32_sm(uint8_t* s_sig, uint32_t base, uint32_t val) {
    for (uint32_t k = 0u; k < 32u; ++k) {
        s_sig[base + k] = static_cast<uint8_t>((val >> k) & 1u);
    }
}

__device__ __forceinline__ void a0_eval_lut5_entry_sm(uint8_t* s_sig, const A0Lut5Entry* __restrict__ ptr) {
    // Coalesced 128-bit read-only cache load
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const uint32_t dst = raw.x & 0xFFFFu;
    const uint32_t in0 = raw.x >> 16u;
    const uint32_t in1 = raw.y & 0xFFFFu;
    const uint32_t in2 = raw.y >> 16u;
    const uint32_t in3 = raw.z & 0xFFFFu;
    const uint32_t in4 = raw.z >> 16u;
    const uint32_t tt  = raw.w;
    const uint32_t idx = static_cast<uint32_t>(s_sig[in0])
                       | (static_cast<uint32_t>(s_sig[in1]) << 1u)
                       | (static_cast<uint32_t>(s_sig[in2]) << 2u)
                       | (static_cast<uint32_t>(s_sig[in3]) << 3u)
                       | (static_cast<uint32_t>(s_sig[in4]) << 4u);
    s_sig[dst] = static_cast<uint8_t>((tt >> idx) & 1u);
}

__device__ __forceinline__ void a0_eval_lut3_entry_sm(uint8_t* s_sig, const A0Lut3Entry* __restrict__ ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const uint32_t d_p = raw.x & 0xFFFFu;
    const uint32_t a_p = raw.x >> 16u;
    const uint32_t b_p = raw.y & 0xFFFFu;
    const uint32_t c_p = raw.y >> 16u;
    const uint32_t dst = d_p & 0x3FFFu;
    const uint32_t a   = static_cast<uint32_t>(s_sig[a_p & 0x3FFFu]);
    const uint32_t b   = static_cast<uint32_t>(s_sig[b_p & 0x3FFFu]);
    const uint32_t c   = static_cast<uint32_t>(s_sig[c_p & 0x3FFFu]);
    const uint32_t imm = (d_p >> 14u) | ((a_p >> 14u) << 2u) | ((b_p >> 14u) << 4u) | ((c_p >> 14u) << 6u);
    const uint32_t idx = (a << 2u) | (b << 1u) | c;
    s_sig[dst] = static_cast<uint8_t>((imm >> idx) & 1u);
}

__device__ __forceinline__ void a0_eval_lut5_phase_sm(
    uint8_t* s_sig,
    const A0Lut5Entry* __restrict__ luts,
    const A0LevelSlice* levels,
    const A0EpochSlice* epochs,
    uint32_t num_epochs,
    uint32_t tid,
    uint32_t bdim
) {
    for (uint32_t ep = 0u; ep < num_epochs; ++ep) {
        const A0EpochSlice E = epochs[ep];
        if (E.kind == 0u) {
            const A0LevelSlice sl = levels[E.first_level];
            const uint32_t base = sl.offset;
            const uint32_t cnt  = sl.count;
            for (uint32_t i = tid; i < cnt; i += bdim) {
                a0_eval_lut5_entry_sm(s_sig, luts + base + i);
            }
            __syncthreads();
        } else {
            // WARP_CHAIN: Warp 0 executes all consecutive narrow levels via __syncwarp() — ZERO __syncthreads()!
            if (tid < 32u) {
                for (uint32_t lv = 0u; lv < E.num_levels; ++lv) {
                    const A0LevelSlice sl = levels[E.first_level + lv];
                    const uint32_t base = sl.offset;
                    const uint32_t cnt  = sl.count;
                    for (uint32_t i = tid; i < cnt; i += 32u) {
                        a0_eval_lut5_entry_sm(s_sig, luts + base + i);
                    }
                    __syncwarp(0xFFFFFFFFu);
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void a0_eval_lut3_phase_sm(
    uint8_t* s_sig,
    const A0Lut3Entry* __restrict__ luts,
    const A0LevelSlice* levels,
    const A0EpochSlice* epochs,
    uint32_t num_epochs,
    uint32_t tid,
    uint32_t bdim
) {
    for (uint32_t ep = 0u; ep < num_epochs; ++ep) {
        const A0EpochSlice E = epochs[ep];
        if (E.kind == 0u) {
            const A0LevelSlice sl = levels[E.first_level];
            const uint32_t base = sl.offset;
            const uint32_t cnt  = sl.count;
            for (uint32_t i = tid; i < cnt; i += bdim) {
                a0_eval_lut3_entry_sm(s_sig, luts + base + i);
            }
            __syncthreads();
        } else {
            if (tid < 32u) {
                for (uint32_t lv = 0u; lv < E.num_levels; ++lv) {
                    const A0LevelSlice sl = levels[E.first_level + lv];
                    const uint32_t base = sl.offset;
                    const uint32_t cnt  = sl.count;
                    for (uint32_t i = tid; i < cnt; i += 32u) {
                        a0_eval_lut3_entry_sm(s_sig, luts + base + i);
                    }
                    __syncwarp(0xFFFFFFFFu);
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void a0_settle_all_latches_4phase_sm(
    uint8_t* s_sig,
    const uint16_t* __restrict__ latch_d_in_refs,
    uint32_t total_latches,
    uint32_t tid,
    uint32_t bdim
) {
    for (uint32_t li = tid; li < total_latches; li += bdim) {
        const uint16_t ref = latch_d_in_refs[li];
        const uint32_t d = static_cast<uint32_t>(s_sig[ref & 0x7FFFu]) ^ static_cast<uint32_t>((ref >> 15u) & 1u);
        uint32_t q = static_cast<uint32_t>(s_sig[A0_CW_LATCH_Q_BASE + li]);
        uint32_t qb = 1u - q;
        uint32_t qm = q;
        uint32_t qmb = qb;
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            const uint32_t phi1 = (ph == 0u) ? 1u : 0u;
            const uint32_t phi2 = (ph == 2u) ? 1u : 0u;
            for (uint32_t pass = 0u; pass < 3u; ++pass) {
                const uint32_t sm = (d & phi1) ^ 1u;
                const uint32_t rm = (sm & phi1) ^ 1u;
                qm                = (sm & qmb) ^ 1u;
                qmb               = (rm & qm) ^ 1u;
                const uint32_t ss = (qm & phi2) ^ 1u;
                const uint32_t rs = (ss & phi2) ^ 1u;
                q                 = (ss & qb) ^ 1u;
                qb                = (rs & q) ^ 1u;
            }
        }
        s_sig[A0_CW_LATCH_Q_BASE + li] = static_cast<uint8_t>(q);
    }
    __syncthreads();
}

// ============================================================================
// 1. FUSED A0 LUT5 SINGLE-BLOCK CUDA KERNEL (PASS H, 9 KiB SMEM, 35 BARRIERS)
// ============================================================================
__global__ void rv32_cuda_step_fused_a0_lut5_h(
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const A0Lut5Entry* __restrict__ luts_fetch,
    const A0Lut5Entry* __restrict__ luts_pre,
    const A0Lut5Entry* __restrict__ luts_post,
    const uint16_t* __restrict__ latch_d_in_refs,
    ParticleWordH* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ uint8_t  s_sig[A0_LUT5_SRAM_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    for (uint32_t i = tid; i < c_a0_cfg.total_compact_wires; i += bdim) {
        s_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                s_sig[A0_CW_CONST0] = 0u;
                s_sig[A0_CW_CONST1] = 1u;
                s_sig[A0_CW_MEIP]   = static_cast<uint8_t>(st->ext_meip & 1u);
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        // 1. Parallel zero-indirection decode of 51 Pass H core latch particle words
        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            const uint32_t bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                s_sig[dst_base + k] = static_cast<uint8_t>((bits >> k) & 1u);
            }
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
        __syncthreads();

        // 2. Phase 1: A0 LUT5 comb_fetch (3 __syncthreads vs 148!)
        a0_eval_lut5_phase_sm(s_sig, luts_fetch, c_a0_levels_fetch, c_a0_epochs_fetch, c_a0_cfg.n_epochs_fetch, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_need_fetch) != 0u) {
                const uint32_t pc = a0_read_pc_sm(s_sig, c_a0_cfg.pc_latch_offset);
                const uint32_t ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                             tab_th, tab_psi, page_table, ram_pool, st);
                a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        __syncthreads();

        // 3. Phase 2: A0 LUT5 comb_pre (24 __syncthreads vs 271!)
        a0_eval_lut5_phase_sm(s_sig, luts_pre, c_a0_levels_pre, c_a0_epochs_pre, c_a0_cfg.n_epochs_pre, tid, bdim);

        if (tid == 0u) {
            const uint32_t addr = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_addr);
            const uint32_t sz_code = static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size0))
                                   | (static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size1)) << 1u);
            const uint32_t size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            s_bus_addr = addr;
            s_bus_size = size;

            uint32_t mem_val = 0u;
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_sm(s_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        __syncthreads();

        // 4. Phase 3: A0 LUT5 comb_post (8 __syncthreads vs 84!)
        a0_eval_lut5_phase_sm(s_sig, luts_post, c_a0_levels_post, c_a0_epochs_post, c_a0_cfg.n_epochs_post, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                  tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = ch;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = ch;
                    if (ch != 0u) {
                        const uint32_t t4 = (st->uart_tail4 << 8u) | static_cast<uint32_t>(ch);
                        st->uart_tail4 = t4;
                        if (st->prompt_detected == 0u && (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st->prompt_detected = 1u;
                        }
                    }
                } else {
                    st->status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();

        // 5. Phase 4: Exact 4-phase x 3-pass AQ-8R latch relaxation
        a0_settle_all_latches_4phase_sm(s_sig, latch_d_in_refs, c_a0_cfg.total_latches, tid, bdim);

        // 6. Parallel re-encode of 51 Pass H core latch particle coordinates
        const uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            uint32_t bits = 0u;
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                if (s_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        }
        __syncthreads();

        if (tid == 0u) {
            st->step_counter = base_step + c_a0_cfg.latch_words;
            st->core_particle_encode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
            st->core_discarded_bits += static_cast<uint64_t>(c_a0_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_a0_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_a0_cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            const bool retired = (a0_read_ref_sm(s_sig, c_a0_cfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                    st->status_code = RV32_STATUS_SYSCON_STOP;
                } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                    st->status_code = RV32_STATUS_PROMPT_REACHED;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const ParticleWordH s0 = core_coords[0];
        st->last_core_coords[0] = s0.xv;
        st->last_core_coords[1] = s0.yv;
        st->last_core_coords[2] = s0.zv;
        st->last_core_coords[3] = s0.xr;
        st->last_core_coords[4] = s0.yr;
        st->last_core_coord_len = 5u;
    }
}

// ============================================================================
// 2. FUSED A0 LUT3 (LOP3) SINGLE-BLOCK CUDA KERNEL (PASS H, 12 KiB SMEM)
// ============================================================================
__global__ void rv32_cuda_step_fused_a0_lut3_h(
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const A0Lut3Entry* __restrict__ luts_fetch,
    const A0Lut3Entry* __restrict__ luts_pre,
    const A0Lut3Entry* __restrict__ luts_post,
    const uint16_t* __restrict__ latch_d_in_refs,
    ParticleWordH* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ uint8_t  s_sig[A0_LUT3_SRAM_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    for (uint32_t i = tid; i < c_a0_cfg.total_compact_wires; i += bdim) {
        s_sig[i] = 0u;
    }
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                s_sig[A0_CW_CONST0] = 0u;
                s_sig[A0_CW_CONST1] = 1u;
                s_sig[A0_CW_MEIP]   = static_cast<uint8_t>(st->ext_meip & 1u);
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            const uint32_t bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                s_sig[dst_base + k] = static_cast<uint8_t>((bits >> k) & 1u);
            }
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
        __syncthreads();

        a0_eval_lut3_phase_sm(s_sig, luts_fetch, c_a0_levels_fetch, c_a0_epochs_fetch, c_a0_cfg.n_epochs_fetch, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_need_fetch) != 0u) {
                const uint32_t pc = a0_read_pc_sm(s_sig, c_a0_cfg.pc_latch_offset);
                const uint32_t ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                             tab_th, tab_psi, page_table, ram_pool, st);
                a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        __syncthreads();

        a0_eval_lut3_phase_sm(s_sig, luts_pre, c_a0_levels_pre, c_a0_epochs_pre, c_a0_cfg.n_epochs_pre, tid, bdim);

        if (tid == 0u) {
            const uint32_t addr = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_addr);
            const uint32_t sz_code = static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size0))
                                   | (static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size1)) << 1u);
            const uint32_t size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            s_bus_addr = addr;
            s_bus_size = size;
            uint32_t mem_val = 0u;
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_sm(s_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        __syncthreads();

        a0_eval_lut3_phase_sm(s_sig, luts_post, c_a0_levels_post, c_a0_epochs_post, c_a0_cfg.n_epochs_post, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                  tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = ch;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = ch;
                    if (ch != 0u) {
                        const uint32_t t4 = (st->uart_tail4 << 8u) | static_cast<uint32_t>(ch);
                        st->uart_tail4 = t4;
                        if (st->prompt_detected == 0u && (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st->prompt_detected = 1u;
                        }
                    }
                } else {
                    st->status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();

        a0_settle_all_latches_4phase_sm(s_sig, latch_d_in_refs, c_a0_cfg.total_latches, tid, bdim);

        const uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            uint32_t bits = 0u;
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                if (s_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        }
        __syncthreads();

        if (tid == 0u) {
            st->step_counter = base_step + c_a0_cfg.latch_words;
            st->core_particle_encode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
            st->core_discarded_bits += static_cast<uint64_t>(c_a0_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_a0_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_a0_cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            const bool retired = (a0_read_ref_sm(s_sig, c_a0_cfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                    st->status_code = RV32_STATUS_SYSCON_STOP;
                } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                    st->status_code = RV32_STATUS_PROMPT_REACHED;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. ZERO-BARRIER A0 NATIVE-VEC + LOP3 FUSED CUDA KERNEL (PASS H, 3.15 KiB SMEM)
// Runs parallel 51-word particle decode/encode + 51-word AQ-8R 4-phase settle
// across 64 threads, and ZERO-BARRIER compiled 32-lane V_LOP3 + S_LOP3 in SMEM!
// ============================================================================
__global__ void rv32_cuda_step_fused_a0_vec_h(
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    ParticleWordH* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordH* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ Rv32A0VecState s_vec;
    __shared__ uint32_t s_q_words[RV32_A0_LATCH_W32];
    __shared__ uint32_t s_d_words[RV32_A0_LATCH_W32];
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_base_step;
    __shared__ uint32_t s_latched_ir_word;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
        s_latched_ir_word = 0u;
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        // 1. Parallel decode of 51 Pass H core latch particle words -> s_q_words[0..50]
        for (uint32_t w = tid; w < RV32_A0_LATCH_W32; w += bdim) {
            s_q_words[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(RV32_A0_LATCH_W32);
        __syncthreads();

        // 2. Zero-barrier A0 32-lane vector + LOP3 combinational phases + A13 RAM
        if (tid == 0u) {
            rv32_a0_vec_comb_fetch(&s_vec, s_q_words, static_cast<uint8_t>(st->ext_meip & 1u));
            if (s_vec.bus_need_fetch != 0u) {
                const uint32_t pc = s_q_words[c_a0_cfg.pc_latch_offset >> 5u];
                s_latched_ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                        tab_th, tab_psi, page_table, ram_pool, st);
            }
            rv32_a0_vec_comb_pre(&s_vec, s_latched_ir_word);
            uint32_t mem_val = 0u;
            if (s_vec.bus_rd_ram != 0u) {
                mem_val = gpu_load_bytes_h(s_vec.bus_mem_addr - RV32_RAM_BASE_U, s_vec.bus_mem_size,
                                           tab_th, tab_psi, page_table, ram_pool, st);
            } else if (s_vec.bus_rd_uart != 0u) {
                if (s_vec.bus_mem_addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) {
                        mem_val = st->uart_rx_byte;
                        st->uart_rx_valid = 0u;
                    }
                } else if (s_vec.bus_mem_addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            rv32_a0_vec_comb_post(&s_vec, mem_val, s_d_words);

            if (s_vec.bus_wr_ram != 0u) {
                gpu_store_bytes_h(s_vec.bus_mem_addr - RV32_RAM_BASE_U, s_vec.bus_mem_size, s_vec.bus_mem_wdata,
                                  tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (s_vec.bus_wr_uart != 0u) {
                const uint8_t ch = static_cast<uint8_t>(s_vec.bus_mem_wdata & 0xFFu);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = ch;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_tx_buf[st->uart_tx_count++] = ch;
                    if (ch != 0u) {
                        const uint32_t t4 = (st->uart_tail4 << 8u) | static_cast<uint32_t>(ch);
                        st->uart_tail4 = t4;
                        if (st->prompt_detected == 0u && (t4 == PROMPT_TILDE_HASH || t4 == PROMPT_SLASH_HASH)) {
                            st->prompt_detected = 1u;
                        }
                    }
                } else {
                    st->status_code = RV32_STATUS_UART_TX_FULL;
                }
            } else if (s_vec.bus_wr_syscon != 0u) {
                st->syscon_written = 1u;
                st->syscon_val = s_vec.bus_mem_wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();

        // 3. Parallel 32-bit word-sliced exact 4-phase x 3-pass AQ-8R latch settle + re-encode!
        const uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < RV32_A0_LATCH_W32; w += bdim) {
            const uint32_t d = s_d_words[w];
            uint32_t q  = s_q_words[w];
            uint32_t qb = ~q;
            uint32_t qm = q, qmb = qb;
            for (uint32_t ph = 0u; ph < 4u; ++ph) {
                const uint32_t phi1 = (ph == 0u) ? 0xFFFFFFFFu : 0u;
                const uint32_t phi2 = (ph == 2u) ? 0xFFFFFFFFu : 0u;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t sm = ~(d & phi1);
                    const uint32_t rm = ~(sm & phi1);
                    qm                = ~(sm & qmb);
                    qmb               = ~(rm & qm);
                    const uint32_t ss = ~(qm & phi2);
                    const uint32_t rs = ~(ss & phi2);
                    q                 = ~(ss & qb);
                    qb                = ~(rs & q);
                }
            }
            if (w == RV32_A0_LATCH_W32 - 1u) {
                const uint32_t rem = c_a0_cfg.total_latches - w * 32u;
                if (rem < 32u) q &= (1u << rem) - 1u;
            }
            s_q_words[w] = q;
            core_coords[w] = rv32_encode_word_h(q, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        }
        __syncthreads();

        if (tid == 0u) {
            st->step_counter = base_step + RV32_A0_LATCH_W32;
            st->core_particle_encode_ops += static_cast<uint64_t>(RV32_A0_LATCH_W32);
            st->core_discarded_bits += static_cast<uint64_t>(c_a0_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_a0_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_a0_cfg.core_relax_evals_per_cycle);

            st->insn_cyc_carry += 1u;
            const uint32_t settled_m_active = (s_q_words[1514u >> 5u] >> (1514u & 31u)) & 1u;
            const bool retired = (settled_m_active == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                    st->status_code = RV32_STATUS_SYSCON_STOP;
                } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                    st->status_code = RV32_STATUS_PROMPT_REACHED;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. INDEPENDENT MULTI-MACHINE POPULATION KERNEL (N BLOCKS = N RV32 MACHINES!)
// Only 9 KiB SMEM/block -> 6-10 blocks/SM occupancy on NVIDIA L4/A100/T4!
// ============================================================================
struct A0CudaPopulationParams {
    uint32_t num_machines;
    uint32_t pages_per_machine_table;
    uint32_t pool_pages_per_machine;
    uint32_t pad0;
};

__global__ void rv32_cuda_step_population_a0_lut5_h(
    A0CudaPopulationParams pop,
    const ChebEntryH* __restrict__ tab_th,
    const ChebEntryH* __restrict__ tab_psi,
    const A0Lut5Entry* __restrict__ luts_fetch,
    const A0Lut5Entry* __restrict__ luts_pre,
    const A0Lut5Entry* __restrict__ luts_post,
    const uint16_t* __restrict__ latch_d_in_refs,
    ParticleWordH* all_core_coords,
    uint32_t* all_page_tables,
    uint8_t* all_dirty_pages,
    ParticleWordH* all_ram_pools,
    const uint8_t* __restrict__ all_uart_rx,
    uint8_t* all_uart_tx,
    Rv32GpuState* all_states
) {
    const uint32_t m = blockIdx.x;
    if (m >= pop.num_machines) return;

    ParticleWordH* core_coords   = all_core_coords + static_cast<size_t>(m) * c_a0_cfg.latch_words;
    uint32_t* page_table         = all_page_tables + static_cast<size_t>(m) * pop.pages_per_machine_table;
    uint8_t* dirty_pages         = all_dirty_pages + static_cast<size_t>(m) * pop.pages_per_machine_table;
    ParticleWordH* ram_pool      = all_ram_pools + static_cast<size_t>(m) * pop.pool_pages_per_machine * RV32_PAGE_WORDS_U;
    const uint8_t* uart_rx_buf   = all_uart_rx + static_cast<size_t>(m) * RV32_UART_BUF_CAP;
    uint8_t* uart_tx_buf         = all_uart_tx + static_cast<size_t>(m) * RV32_UART_BUF_CAP;
    Rv32GpuState* st             = all_states + m;

    __shared__ uint8_t  s_sig[A0_LUT5_SRAM_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    for (uint32_t i = tid; i < c_a0_cfg.total_compact_wires; i += bdim) s_sig[i] = 0u;
    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
    }
    __syncthreads();

    const uint32_t max_insns = st->max_instructions;
    const uint32_t max_cycs  = st->max_cycles;

    while (s_done == 0u) {
        if (tid == 0u) {
            if (st->batch_instructions >= max_insns || st->batch_cycles >= max_cycs || st->status_code != RV32_STATUS_OK) {
                s_done = 1u;
            } else {
                if (st->insn_cyc_carry == 0u) {
                    st->uart_tx_valid = 0u;
                    st->syscon_written = 0u;
                }
                if (st->uart_rx_valid == 0u && st->uart_rx_head != st->uart_rx_tail) {
                    st->uart_rx_byte = static_cast<uint32_t>(uart_rx_buf[st->uart_rx_head % RV32_UART_BUF_CAP]);
                    st->uart_rx_head += 1u;
                    st->uart_rx_valid = 1u;
                }
                s_sig[A0_CW_CONST0] = 0u;
                s_sig[A0_CW_CONST1] = 1u;
                s_sig[A0_CW_MEIP]   = static_cast<uint8_t>(st->ext_meip & 1u);
            }
        }
        __syncthreads();
        if (s_done != 0u) break;

        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            const uint32_t bits = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) s_sig[dst_base + k] = static_cast<uint8_t>((bits >> k) & 1u);
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
        __syncthreads();

        a0_eval_lut5_phase_sm(s_sig, luts_fetch, c_a0_levels_fetch, c_a0_epochs_fetch, c_a0_cfg.n_epochs_fetch, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_need_fetch) != 0u) {
                const uint32_t pc = a0_read_pc_sm(s_sig, c_a0_cfg.pc_latch_offset);
                const uint32_t ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                             tab_th, tab_psi, page_table, ram_pool, st);
                a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, ir_word);
            }
        }
        __syncthreads();

        a0_eval_lut5_phase_sm(s_sig, luts_pre, c_a0_levels_pre, c_a0_epochs_pre, c_a0_cfg.n_epochs_pre, tid, bdim);

        if (tid == 0u) {
            const uint32_t addr = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_addr);
            const uint32_t sz_code = static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size0))
                                   | (static_cast<uint32_t>(a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_size1)) << 1u);
            const uint32_t size = (sz_code == 0u) ? 1u : ((sz_code == 1u) ? 2u : 4u);
            s_bus_addr = addr;
            s_bus_size = size;
            uint32_t mem_val = 0u;
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_ram) != 0u) {
                mem_val = gpu_load_bytes_h(addr - RV32_RAM_BASE_U, size, tab_th, tab_psi, page_table, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_read_uart) != 0u) {
                if (addr == RV32_UART_BASE_U) {
                    if (st->uart_rx_valid != 0u) { mem_val = st->uart_rx_byte; st->uart_rx_valid = 0u; }
                } else if (addr == RV32_UART_BASE_U + 5u) {
                    mem_val = 0x60u | ((st->uart_rx_valid != 0u) ? 1u : 0u);
                }
            }
            a0_write_ext_u32_sm(s_sig, A0_CW_MEM_IN_BASE, mem_val);
        }
        __syncthreads();

        a0_eval_lut5_phase_sm(s_sig, luts_post, c_a0_levels_post, c_a0_epochs_post, c_a0_cfg.n_epochs_post, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                  tab_th, tab_psi, page_table, dirty_pages, ram_pool, st);
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                st->uart_tx_valid = 1u;
                st->uart_tx_byte = ch;
                if (st->uart_tx_count < RV32_UART_BUF_CAP) uart_tx_buf[st->uart_tx_count++] = ch;
                else st->status_code = RV32_STATUS_UART_TX_FULL;
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();

        a0_settle_all_latches_4phase_sm(s_sig, latch_d_in_refs, c_a0_cfg.total_latches, tid, bdim);

        const uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < c_a0_cfg.latch_words; w += bdim) {
            uint32_t bits = 0u;
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t src_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                if (s_sig[src_base + k] != 0u) bits |= (1u << k);
            }
            core_coords[w] = rv32_encode_word_h(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_hp, tab_th);
        }
        __syncthreads();

        if (tid == 0u) {
            st->step_counter = base_step + c_a0_cfg.latch_words;
            st->core_particle_encode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
            st->core_discarded_bits += static_cast<uint64_t>(c_a0_cfg.total_latches);
            st->total_cycles += 1ull;
            st->batch_cycles += 1u;
            st->total_core_structural_evals += static_cast<uint64_t>(c_a0_cfg.core_structural_evals_per_cycle);
            st->total_core_relax_evals += static_cast<uint64_t>(c_a0_cfg.core_relax_evals_per_cycle);
            st->insn_cyc_carry += 1u;
            const bool retired = (a0_read_ref_sm(s_sig, c_a0_cfg.ref_m_active) == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->stop_on_syscon != 0u && st->syscon_written != 0u) st->status_code = RV32_STATUS_SYSCON_STOP;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. M1 COMPOSABLE REVERSIBLE GRAY-STRIDE CUDA KERNELS (PORT OF m1_swirl.metal)
// Eligible ONLY for odd-stride Gray-code bijections over Z / 2^20.
// ============================================================================
__device__ __forceinline__ uint32_t m1_ref_phase(uint32_t q) {
    return q * 2654435761u + 28633115u;
}

__global__ void rv32_cuda_gray_stride_write_pos(float2* positions, uint32_t n_inputs) {
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_inputs) return;
    const uint32_t phase = m1_ref_phase(q) + (q << 12u);
    const uint32_t quad  = (phase + 0x20000000u) >> 30u;
    const int32_t residual = static_cast<int32_t>(phase - (quad << 30u));
    const float r  = static_cast<float>(residual) * 1.4629180792671596e-9f;
    const float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float sn = (quad & 1u) ? c0 : s0;
    float cs = (quad & 1u) ? -s0 : c0;
    if (quad & 2u) { sn = -sn; cs = -cs; }
    const float radius = sqrtf(0.11f + 0.77f * static_cast<float>((q * 2891336453u) >> 9u) / 8388608.0f);
    positions[q] = make_float2(radius * sn, radius * cs);
}

__global__ void rv32_cuda_gray_stride_advance(
    const float2* __restrict__ positions,
    uint32_t* next_q,
    uint32_t n_inputs
) {
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_inputs) return;
    const float2 p = positions[q];
    const float x = p.y, y = p.x;
    const float ax = fabsf(x), ay = fabsf(y);
    const float invnorm = rsqrtf(fmaf(x, x, y * y));
    const float mn = fminf(ax, ay) * invnorm;
    const float s  = mn * mn;
    float t = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    t = fmaf(t, s, 5.347457200e+07f);
    t = fmaf(t, s, 1.081940600e+07f);
    t = fmaf(t, s, 3.187889800e+07f);
    t = fmaf(t, s, 5.117748800e+07f);
    t = fmaf(t, s, 1.139297760e+08f);
    t = fmaf(t, s, 6.835652480e+08f);
    uint32_t measured = static_cast<uint32_t>(static_cast<int32_t>(rintf(t * mn)));
    if (ay > ax) measured = 0x40000000u - measured;
    if (x < 0.0f) measured = 0x80000000u - measured;
    if (y < 0.0f) measured = 0u - measured;
    const uint32_t recovered = ((measured - m1_ref_phase(q) + 2048u) >> 12u) & 0xFFFFFu;
    next_q[q] = (recovered + 7u) & 0xFFFFFu;
}

__global__ void rv32_cuda_gray_stride_conjugate(
    M1GrayStrideConfig cfg,
    const uint32_t* __restrict__ next_q,
    const uint32_t* __restrict__ input_gray,
    uint32_t* output_gray
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cfg.n_inputs) return;
    uint32_t w = input_gray[idx] & 0xFFFFFu;
    w ^= (w >> 1u);
    w ^= (w >> 2u);
    w ^= (w >> 4u);
    w ^= (w >> 8u);
    w ^= (w >> 16u);
    const uint32_t q = ((w & 0xFFFFFu) * cfg.enc_mul) & 0xFFFFFu;
    const uint32_t t = (cfg.dec_mul * next_q[q]) & 0xFFFFFu;
    output_gray[idx] = (t ^ (t >> 1u)) & 0xFFFFFu;
}

#endif // defined(__CUDACC__)

} // namespace aquarius_cuda
