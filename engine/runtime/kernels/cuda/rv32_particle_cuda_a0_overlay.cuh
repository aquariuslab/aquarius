// ============================================================================
// Aquarius Wave 009 — Lane-Local A0 Contracted CUDA RV32 Particle Overlay
// (`lanes/gpu/cuda/rv32_particle_cuda_a0_overlay.cuh`)
//
// Integrates verified Theorem A0 contracted RV32 schedules into `lanes/gpu/`
// for R05 full cold boot with all Wave 009 dispatch correctness fixes:
//   - Atomic pre-settle abort on `RV32_STATUS_POOL_EXHAUSTED` / `RAM_OOB`
//   - Atomic 2-word misaligned store preflight (`rv32_store_preflight`)
//   - Non-dropping proactive `rv32_uart_emit_tx_byte` + guarded `status_code`
//   - `st->latched_ir_word` persisted across multi-cycle M-ext batch splits
//   - `alignas(16)` `A0Lut5Entry` (`uint4`) & `alignas(8)` `A0Lut3Entry` (`uint2`)
//   - `c_a0_cfg.m_active_latch_offset` (no hardcoded magic latch index)
//   - `st->last_core_coords` writeback on every exit path of every kernel
//
// Kernels:
//   1. `rv32_cuda_step_fused_a0_lut5_h` : 9 KiB SMEM, 35 TG barriers (Pass H)
//   2. `rv32_cuda_step_fused_a0_lut5_d` : 9 KiB SMEM, 35 TG barriers (Pass D)
//   3. `rv32_cuda_step_fused_a0_lut3_h` : 12 KiB SMEM, 50 TG barriers (Pass H)
//   4. `rv32_cuda_step_fused_a0_vec_h`  : 3.15 KiB SMEM, 0 comb barriers,
//      PTX `lop3.b32` (requires `rv32_a0_vec_lop3_inline.h`, Pass H)
// ============================================================================
#pragma once

#include "rv32_particle_cuda.cuh"

#ifndef AQ_ENABLE_A0_VEC
#define AQ_ENABLE_A0_VEC 1
#endif

#if AQ_ENABLE_A0_VEC
#include "rv32_a0_vec_lop3_inline.h"
#endif

namespace aquarius_cuda {

#if defined(__CUDACC__)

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
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (a0_read_ref_sm(s_sig, refs[k]) != 0u) out |= (1u << k);
    }
    return out;
}

__device__ __forceinline__ uint32_t a0_read_pc_sm(const uint8_t* s_sig, uint32_t pc_off) {
    uint32_t pc = 0u;
    const uint32_t base = A0_CW_LATCH_Q_BASE + pc_off;
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (s_sig[base + k] != 0u) pc |= (1u << k);
    }
    return pc;
}

__device__ __forceinline__ void a0_write_ext_u32_sm(uint8_t* s_sig, uint32_t base, uint32_t val) {
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
        s_sig[base + k] = static_cast<uint8_t>((val >> k) & 1u);
    }
}

__device__ __forceinline__ void a0_eval_lut5_entry_sm(uint8_t* s_sig, const A0Lut5Entry* __restrict__ ptr) {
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
        #pragma unroll
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            const uint32_t phi1 = (ph == 0u) ? 1u : 0u;
            const uint32_t phi2 = (ph == 2u) ? 1u : 0u;
            #pragma unroll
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

__device__ __forceinline__ void a0_write_last_coords_h(const ParticleWordH* core_coords, Rv32GpuState* st) {
    const ParticleWordH s0 = core_coords[0];
    st->last_core_coords[0] = s0.xv;
    st->last_core_coords[1] = s0.yv;
    st->last_core_coords[2] = s0.zv;
    st->last_core_coords[3] = s0.xr;
    st->last_core_coords[4] = s0.yr;
    st->last_core_coord_len = 5u;
}

__device__ __forceinline__ void a0_write_last_coords_d(const ParticleWordD* core_coords, Rv32GpuState* st) {
    const ParticleWordD s0 = core_coords[0];
    st->last_core_coords[0] = s0.x0;
    st->last_core_coords[1] = s0.y0;
    st->last_core_coords[2] = s0.z0;
    st->last_core_coords[3] = s0.x1;
    st->last_core_coords[4] = s0.y1;
    st->last_core_coords[5] = s0.z1;
    st->last_core_coord_len = 6u;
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
    __shared__ uint32_t s_abort_cycle;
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
        s_abort_cycle = 0u;
        if (st->insn_cyc_carry != 0u) {
            a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, st->latched_ir_word);
        }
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

        a0_eval_lut5_phase_sm(s_sig, luts_fetch, c_a0_levels_fetch, c_a0_epochs_fetch, c_a0_cfg.n_epochs_fetch, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_need_fetch) != 0u) {
                const uint32_t pc = a0_read_pc_sm(s_sig, c_a0_cfg.pc_latch_offset);
                const uint32_t ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                             tab_th, tab_psi, page_table, ram_pool, st);
                st->latched_ir_word = ir_word;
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

        a0_eval_lut5_phase_sm(s_sig, luts_post, c_a0_levels_post, c_a0_epochs_post, c_a0_cfg.n_epochs_post, tid, bdim);

        if (tid == 0u) {
            s_abort_cycle = 0u;
            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                if (!gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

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
        __threadfence_block();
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
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) a0_write_last_coords_h(core_coords, st);
}

// ============================================================================
// 2. FUSED A0 LUT5 SINGLE-BLOCK CUDA KERNEL (PASS D, 9 KiB SMEM, 35 BARRIERS)
// ============================================================================
__global__ void rv32_cuda_step_fused_a0_lut5_d(
    const PassDFloat2* __restrict__ tab_th_all,
    const PassDFloat2* __restrict__ tab_psi_all,
    const float* __restrict__ sig_psi,
    const float* __restrict__ sig_lam,
    const A0Lut5Entry* __restrict__ luts_fetch,
    const A0Lut5Entry* __restrict__ luts_pre,
    const A0Lut5Entry* __restrict__ luts_post,
    const uint16_t* __restrict__ latch_d_in_refs,
    ParticleWordD* core_coords,
    uint32_t* page_table,
    uint8_t* dirty_pages,
    ParticleWordD* ram_pool,
    const uint8_t* __restrict__ uart_rx_buf,
    uint8_t* uart_tx_buf,
    Rv32GpuState* st
) {
    __shared__ uint8_t  s_sig[A0_LUT5_SRAM_CAP];
    __shared__ uint32_t s_bus_addr;
    __shared__ uint32_t s_bus_size;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_abort_cycle;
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
        s_abort_cycle = 0u;
        if (st->insn_cyc_carry != 0u) {
            a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, st->latched_ir_word);
        }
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
            const uint32_t bits = rv32_decode_word_d(core_coords[w], RV32_CORE_SLOT_BASE + w, c_dc, tab_psi_all, sig_psi, sig_lam);
            const uint32_t base_li = w * 32u;
            const uint32_t count = (c_a0_cfg.total_latches - base_li < 32u) ? (c_a0_cfg.total_latches - base_li) : 32u;
            const uint32_t dst_base = A0_CW_LATCH_Q_BASE + base_li;
            for (uint32_t k = 0u; k < count; ++k) {
                s_sig[dst_base + k] = static_cast<uint8_t>((bits >> k) & 1u);
            }
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(c_a0_cfg.latch_words);
        __syncthreads();

        a0_eval_lut5_phase_sm(s_sig, luts_fetch, c_a0_levels_fetch, c_a0_epochs_fetch, c_a0_cfg.n_epochs_fetch, tid, bdim);

        if (tid == 0u) {
            if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_need_fetch) != 0u) {
                const uint32_t pc = a0_read_pc_sm(s_sig, c_a0_cfg.pc_latch_offset);
                const uint32_t ir_word = gpu_a13_read_word_d((pc - RV32_RAM_BASE_U) >> 2u,
                                                             tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                                             page_table, ram_pool, st);
                st->latched_ir_word = ir_word;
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
                mem_val = gpu_load_bytes_d(addr - RV32_RAM_BASE_U, size,
                                           tab_th_all, tab_psi_all, sig_psi, sig_lam, page_table, ram_pool, st);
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

        a0_eval_lut5_phase_sm(s_sig, luts_post, c_a0_levels_post, c_a0_epochs_post, c_a0_cfg.n_epochs_post, tid, bdim);

        if (tid == 0u) {
            s_abort_cycle = 0u;
            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                if (!gpu_store_bytes_d(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                       tab_th_all, tab_psi_all, sig_psi, sig_lam,
                                       page_table, dirty_pages, ram_pool, st)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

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
            core_coords[w] = rv32_encode_word_d(bits, RV32_CORE_SLOT_BASE + w, base_step + w, c_dc, tab_th_all, sig_psi, sig_lam);
        }
        __threadfence_block();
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
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) a0_write_last_coords_d(core_coords, st);
}

// ============================================================================
// 3. FUSED A0 LUT3 (LOP3) SINGLE-BLOCK CUDA KERNEL (PASS H, 12 KiB SMEM)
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
    __shared__ uint32_t s_abort_cycle;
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
        s_abort_cycle = 0u;
        if (st->insn_cyc_carry != 0u) {
            a0_write_ext_u32_sm(s_sig, A0_CW_INSTR_BASE, st->latched_ir_word);
        }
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
                st->latched_ir_word = ir_word;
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
            s_abort_cycle = 0u;
            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_ram) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                if (!gpu_store_bytes_h(s_bus_addr - RV32_RAM_BASE_U, s_bus_size, wdata,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_uart) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                const uint8_t ch = static_cast<uint8_t>(wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (a0_read_ref_sm(s_sig, c_a0_cfg.ref_mem_write_syscon) != 0u) {
                const uint32_t wdata = a0_read_refs_u32_sm(s_sig, c_a0_cfg.ref_mem_wdata);
                st->syscon_written = 1u;
                st->syscon_val = wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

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
        __threadfence_block();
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
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) a0_write_last_coords_h(core_coords, st);
}

#if AQ_ENABLE_A0_VEC
// ============================================================================
// 4. ZERO-BARRIER A0 NATIVE-VEC + LOP3 FUSED CUDA KERNEL (PASS H, 3.15 KiB SMEM)
// Fixes all Wave 007 boundary hazards: persists `st->latched_ir_word`, uses
// `c_a0_cfg.m_active_latch_offset`, atomic pre-settle abort on POOL_EXHAUSTED,
// non-dropping UART TX flush, guarded status, and `last_core_coords` writeback.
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
    __shared__ uint32_t s_abort_cycle;
    __shared__ uint32_t s_base_step;

    const uint32_t tid  = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    if (tid == 0u) {
        st->batch_instructions = 0u;
        st->batch_cycles = 0u;
        st->status_code = RV32_STATUS_OK;
        s_done = 0u;
        s_abort_cycle = 0u;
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

        for (uint32_t w = tid; w < RV32_A0_LATCH_W32; w += bdim) {
            s_q_words[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w, c_hp, tab_psi);
        }
        if (tid == 0u) st->core_particle_decode_ops += static_cast<uint64_t>(RV32_A0_LATCH_W32);
        __syncthreads();

        if (tid == 0u) {
            s_abort_cycle = 0u;
            rv32_a0_vec_comb_fetch(&s_vec, s_q_words, static_cast<uint8_t>(st->ext_meip & 1u));
            if (s_vec.bus_need_fetch != 0u) {
                const uint32_t pc = a0_extract_latch_bits(s_q_words, c_a0_cfg.pc_latch_offset, 32u);
                st->latched_ir_word = gpu_a13_read_word_h((pc - RV32_RAM_BASE_U) >> 2u,
                                                          tab_th, tab_psi, page_table, ram_pool, st);
            }
            rv32_a0_vec_comb_pre(&s_vec, st->latched_ir_word);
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

            if (st->status_code == RV32_STATUS_RAM_OOB) {
                s_abort_cycle = 1u;
                s_done = 1u;
            } else if (s_vec.bus_wr_ram != 0u) {
                if (!gpu_store_bytes_h(s_vec.bus_mem_addr - RV32_RAM_BASE_U, s_vec.bus_mem_size, s_vec.bus_mem_wdata,
                                       tab_th, tab_psi, page_table, dirty_pages, ram_pool, st)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_vec.bus_wr_uart != 0u) {
                const uint8_t ch = static_cast<uint8_t>(s_vec.bus_mem_wdata & 0xFFu);
                if (!rv32_uart_emit_tx_byte(st, uart_tx_buf, ch)) {
                    s_abort_cycle = 1u;
                    s_done = 1u;
                }
            } else if (s_vec.bus_wr_syscon != 0u) {
                st->syscon_written = 1u;
                st->syscon_val = s_vec.bus_mem_wdata;
            }
            s_base_step = st->step_counter;
        }
        __syncthreads();
        if (s_abort_cycle != 0u) break;

        const uint32_t base_step = s_base_step;
        for (uint32_t w = tid; w < RV32_A0_LATCH_W32; w += bdim) {
            const uint32_t d = s_d_words[w];
            uint32_t q  = s_q_words[w];
            uint32_t qb = ~q;
            uint32_t qm = q, qmb = qb;
            #pragma unroll
            for (uint32_t ph = 0u; ph < 4u; ++ph) {
                const uint32_t phi1 = (ph == 0u) ? 0xFFFFFFFFu : 0u;
                const uint32_t phi2 = (ph == 2u) ? 0xFFFFFFFFu : 0u;
                #pragma unroll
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
        __threadfence_block();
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
            const uint32_t m_off = c_a0_cfg.m_active_latch_offset;
            const uint32_t settled_m_active = (s_q_words[m_off >> 5u] >> (m_off & 31u)) & 1u;
            const bool retired = (settled_m_active == 0u) || (st->insn_cyc_carry >= 64u);
            if (retired) {
                st->insn_cyc_carry = 0u;
                st->total_instructions += 1ull;
                st->batch_instructions += 1u;
                if (st->status_code == RV32_STATUS_OK) {
                    if (st->stop_on_syscon != 0u && st->syscon_written != 0u) {
                        st->status_code = RV32_STATUS_SYSCON_STOP;
                    } else if (st->stop_on_prompt != 0u && st->prompt_detected != 0u) {
                        st->status_code = RV32_STATUS_PROMPT_REACHED;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) a0_write_last_coords_h(core_coords, st);
}
#endif // AQ_ENABLE_A0_VEC

#endif // __CUDACC__

} // namespace aquarius_cuda
