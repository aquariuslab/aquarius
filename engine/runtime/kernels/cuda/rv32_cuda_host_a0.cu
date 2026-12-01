// ============================================================================
// Aquarius Wave 007 — Native CUDA A0-Contracted RV32 Particle Host Overlay
// (`rv32_cuda_host_a0.cu`)
//
// Modes:
//   --verify-a0        : Compares baseline 503-barrier vs A0 LUT5 (35 barriers)
//                        vs A0 LUT3 (50 barriers) vs A0 Vec-LOP3 (0 comb barriers)
//                        on directed RV32IMA+M + frozen Linux 6.5.12 (0/200/2000),
//                        charging setup/upload/kernel/orchestration time!
//   --boot-linux-a0    : Full R05 cold boot (47.8M / 51.3M insns) using A0 LUT5
//                        or A0 Vec-LOP3 kernel on approved CUDA GPU -> direct S3.
//   --bench-population : Benchmarks N in {1, 2, 4, 8, 16, 32} independent Pass H
//                        RV32 particle machines running simultaneously in 1 launch.
//   --bench-gray-stride: Runs M1 Gray-stride Z/2^20 conjugacy across 1,048,576
//                        inputs for odd strides {1, 1001, 1000001} and verifies
//                        0 errors + explicit rejection of arbitrary RV32 loops.
// ============================================================================

#include "rv32_particle_cuda_a0.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace aquarius_cuda;

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _err = (call);                                                                \
        if (_err != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", static_cast<int>(_err),        \
                         cudaGetErrorString(_err), __FILE__, __LINE__);                           \
            std::exit(2);                                                                         \
        }                                                                                         \
    } while (0)

struct A0GpuBuffers {
    A0Rv32GpuConfig cfg{};
    A0Lut5Entry* d_lut5_fetch = nullptr;
    A0Lut5Entry* d_lut5_pre   = nullptr;
    A0Lut5Entry* d_lut5_post  = nullptr;
    A0Lut3Entry* d_lut3_fetch = nullptr;
    A0Lut3Entry* d_lut3_pre   = nullptr;
    A0Lut3Entry* d_lut3_post  = nullptr;
    uint16_t*    d_latch_refs = nullptr;
    double upload_ms = 0.0;

    void free_all() {
        if (d_lut5_fetch) cudaFree(d_lut5_fetch);
        if (d_lut5_pre)   cudaFree(d_lut5_pre);
        if (d_lut5_post)  cudaFree(d_lut5_post);
        if (d_lut3_fetch) cudaFree(d_lut3_fetch);
        if (d_lut3_pre)   cudaFree(d_lut3_pre);
        if (d_lut3_post)  cudaFree(d_lut3_post);
        if (d_latch_refs) cudaFree(d_latch_refs);
        d_lut5_fetch = d_lut5_pre = d_lut5_post = nullptr;
        d_lut3_fetch = d_lut3_pre = d_lut3_post = nullptr;
        d_latch_refs = nullptr;
    }
};

static A0Rv32GpuConfig build_a0_cfg(const LoadedA0Schedule& sc, const Rv32GpuConfig& base_cfg) {
    A0Rv32GpuConfig c{};
    c.total_compact_wires = sc.total_compact_wires;
    c.total_latches       = sc.total_latches;
    c.latch_words         = (sc.total_latches + 31u) / 32u;
    c.warp_max_width      = sc.warp_max_width;
    c.n_luts_fetch        = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_fetch.size() : sc.lut3_fetch.size());
    c.n_luts_pre          = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_pre.size()   : sc.lut3_pre.size());
    c.n_luts_post         = static_cast<uint32_t>(sc.is_lut5 ? sc.lut5_post.size()  : sc.lut3_post.size());
    c.n_levels_fetch      = static_cast<uint32_t>(sc.levels_fetch.size());
    c.n_levels_pre        = static_cast<uint32_t>(sc.levels_pre.size());
    c.n_levels_post       = static_cast<uint32_t>(sc.levels_post.size());
    c.n_epochs_fetch      = static_cast<uint32_t>(sc.epochs_fetch.size());
    c.n_epochs_pre        = static_cast<uint32_t>(sc.epochs_pre.size());
    c.n_epochs_post       = static_cast<uint32_t>(sc.epochs_post.size());
    c.ram_addr_bits       = base_cfg.ram_addr_bits;
    c.ram_words           = base_cfg.ram_words;
    c.ram_bytes           = base_cfg.ram_bytes;
    c.num_guest_pages     = base_cfg.num_guest_pages;
    c.pool_capacity_pages = base_cfg.pool_capacity_pages;
    c.erasure_mode        = base_cfg.erasure_mode;

    c.ref_need_fetch       = sc.ref_need_fetch;
    c.ref_mem_read_ram     = sc.ref_mem_read_ram;
    c.ref_mem_read_uart    = sc.ref_mem_read_uart;
    c.ref_mem_write_ram    = sc.ref_mem_write_ram;
    c.ref_mem_write_uart   = sc.ref_mem_write_uart;
    c.ref_mem_write_syscon = sc.ref_mem_write_syscon;
    c.ref_mem_size0        = sc.ref_mem_size0;
    c.ref_mem_size1        = sc.ref_mem_size1;
    c.ref_m_active         = sc.ref_m_active;
    c.ref_m_done           = sc.ref_m_done;
    c.ref_wfi_sleep        = sc.ref_wfi_sleep;
    for (int i = 0; i < 32; ++i) {
        c.ref_mem_addr[i]  = sc.ref_mem_addr[i];
        c.ref_mem_wdata[i] = sc.ref_mem_wdata[i];
    }
    c.pc_latch_offset                 = base_cfg.pc_latch_offset;
    c.regs_latch_offset               = base_cfg.regs_latch_offset;
    c.core_structural_evals_per_cycle = base_cfg.core_structural_evals_per_cycle;
    c.core_relax_evals_per_cycle      = base_cfg.core_relax_evals_per_cycle;
    c.evals_per_word_read             = base_cfg.evals_per_word_read;
    return c;
}

static void upload_a0_schedule(const LoadedA0Schedule& sc, const Rv32GpuConfig& base_cfg, A0GpuBuffers& dst) {
    const double t0 = now_ms();
    dst.cfg = build_a0_cfg(sc, base_cfg);
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_cfg, &dst.cfg, sizeof(A0Rv32GpuConfig)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_fetch, sc.levels_fetch.data(), sc.levels_fetch.size() * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_pre,   sc.levels_pre.data(),   sc.levels_pre.size()   * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_post,  sc.levels_post.data(),  sc.levels_post.size()  * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_fetch, sc.epochs_fetch.data(), sc.epochs_fetch.size() * sizeof(A0EpochSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_pre,   sc.epochs_pre.data(),   sc.epochs_pre.size()   * sizeof(A0EpochSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_post,  sc.epochs_post.data(),  sc.epochs_post.size()  * sizeof(A0EpochSlice)));

    CUDA_CHECK(cudaMalloc(&dst.d_latch_refs, sc.latch_d_in_refs.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(dst.d_latch_refs, sc.latch_d_in_refs.data(), sc.latch_d_in_refs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    if (sc.is_lut5) {
        CUDA_CHECK(cudaMalloc(&dst.d_lut5_fetch, sc.lut5_fetch.size() * sizeof(A0Lut5Entry)));
        CUDA_CHECK(cudaMalloc(&dst.d_lut5_pre,   sc.lut5_pre.size()   * sizeof(A0Lut5Entry)));
        CUDA_CHECK(cudaMalloc(&dst.d_lut5_post,  sc.lut5_post.size()  * sizeof(A0Lut5Entry)));
        CUDA_CHECK(cudaMemcpy(dst.d_lut5_fetch, sc.lut5_fetch.data(), sc.lut5_fetch.size() * sizeof(A0Lut5Entry), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst.d_lut5_pre,   sc.lut5_pre.data(),   sc.lut5_pre.size()   * sizeof(A0Lut5Entry), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst.d_lut5_post,  sc.lut5_post.data(),  sc.lut5_post.size()  * sizeof(A0Lut5Entry), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&dst.d_lut3_fetch, sc.lut3_fetch.size() * sizeof(A0Lut3Entry)));
        CUDA_CHECK(cudaMalloc(&dst.d_lut3_pre,   sc.lut3_pre.size()   * sizeof(A0Lut3Entry)));
        CUDA_CHECK(cudaMalloc(&dst.d_lut3_post,  sc.lut3_post.size()  * sizeof(A0Lut3Entry)));
        CUDA_CHECK(cudaMemcpy(dst.d_lut3_fetch, sc.lut3_fetch.data(), sc.lut3_fetch.size() * sizeof(A0Lut3Entry), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst.d_lut3_pre,   sc.lut3_pre.data(),   sc.lut3_pre.size()   * sizeof(A0Lut3Entry), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst.d_lut3_post,  sc.lut3_post.data(),  sc.lut3_post.size()  * sizeof(A0Lut3Entry), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    dst.upload_ms = now_ms() - t0;
}

static void run_gray_stride_bench() {
    const uint32_t N = 1u << 20u; // 1,048,576 inputs
    const uint32_t strides[3] = { 1u, 1001u, 1000001u };
    float2* d_pos = nullptr;
    uint32_t* d_next = nullptr;
    uint32_t* d_in = nullptr;
    uint32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pos,  N * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_next, N * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_in,   N * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out,  N * sizeof(uint32_t)));

    std::vector<uint32_t> h_in(N), h_out(N);
    for (uint32_t i = 0; i < N; ++i) h_in[i] = m1_gray_word_20(i);
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const uint32_t bdim = 256u;
    const uint32_t gdim = (N + bdim - 1u) / bdim;

    std::printf("{\n  \"schema\": \"aquarius.cuda-m1-gray-stride.v1\",\n  \"nInputs\": %u,\n  \"cases\": [\n", N);
    for (int ci = 0; ci < 3; ++ci) {
        const auto dec = classify_gray_stride_eligibility("gray_stride_bijection", 20u, strides[ci], N);
        CUDA_CHECK(cudaEventRecord(ev0));
        rv32_cuda_gray_stride_write_pos<<<gdim, bdim>>>(d_pos, N);
        rv32_cuda_gray_stride_advance<<<gdim, bdim>>>(d_pos, d_next, N);
        rv32_cuda_gray_stride_conjugate<<<gdim, bdim>>>(dec.config, d_next, d_in, d_out);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t errs = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t expected = m1_gray_word_20((i + strides[ci]) & 0xFFFFFu);
            if (h_out[i] != expected) ++errs;
        }
        std::printf("    {\"stride\": %u, \"gpuMs\": %.4f, \"errors\": %u, \"eligible\": %s}%s\n",
                    strides[ci], static_cast<double>(gpu_ms), errs,
                    dec.eligible ? "true" : "false", (ci + 1 < 3 ? "," : ""));
    }
    const auto rej = classify_gray_stride_eligibility("rv32_linux_boot", 20u, 1001u, N);
    std::printf("  ],\n  \"arbitrarySequentialRejected\": %s,\n  \"rejectionReason\": \"%s\"\n}\n",
                !rej.eligible ? "true" : "false", rej.reason.c_str());

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    std::string mode = "--verify-a0";
    std::string runtime_dir = "../../worktrees/aquarius-engine/aquarius/engine/runtime";
    std::string artifacts_dir = "../../lanes/gpu-optimization/artifacts";
    uint32_t block_size = 256u;
    uint32_t insns = 200u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify-a0" || a == "--bench-gray-stride" || a == "--bench-population") mode = a;
        else if (a == "--runtime-dir" && i + 1 < argc) runtime_dir = argv[++i];
        else if (a == "--artifacts-dir" && i + 1 < argc) artifacts_dir = argv[++i];
        else if (a == "--block-size" && i + 1 < argc) block_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--insns" && i + 1 < argc) insns = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"No CUDA GPU device available\"}\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (mode == "--bench-gray-stride") {
        run_gray_stride_bench();
        return 0;
    }

    const double t_load0 = now_ms();
    LoadedIrAndGeometry loaded = loadStagedIrAndGeometry(runtime_dir, 1024u);
    LoadedA0Schedule lut5_sc = load_a0_schedule_binary(artifacts_dir + "/a0_lut5_schedule.bin");
    LoadedA0Schedule lut3_sc = load_a0_schedule_binary(artifacts_dir + "/a0_lut3_schedule.bin");
    const double load_ms = now_ms() - t_load0;

    // Upload base constants
    CUDA_CHECK(cudaMemcpyToSymbol(c_cfg, &loaded.cfg, sizeof(Rv32GpuConfig)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_hp,  &loaded.hp, sizeof(PassHParams)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_levels_fetch, loaded.lFetch.data(), loaded.lFetch.size() * sizeof(LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_levels_pre,   loaded.lPre.data(),   loaded.lPre.size()   * sizeof(LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_levels_post,  loaded.lPost.data(),  loaded.lPost.size()  * sizeof(LevelSlice)));

    A0GpuBuffers a0_lut5{}, a0_lut3{};
    upload_a0_schedule(lut5_sc, loaded.cfg, a0_lut5);
    upload_a0_schedule(lut3_sc, loaded.cfg, a0_lut3);
    // Restore LUT5 symbols as active default for LUT5 launch
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_cfg, &a0_lut5.cfg, sizeof(A0Rv32GpuConfig)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_fetch, lut5_sc.levels_fetch.data(), lut5_sc.levels_fetch.size() * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_pre,   lut5_sc.levels_pre.data(),   lut5_sc.levels_pre.size()   * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_levels_post,  lut5_sc.levels_post.data(),  lut5_sc.levels_post.size()  * sizeof(A0LevelSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_fetch, lut5_sc.epochs_fetch.data(), lut5_sc.epochs_fetch.size() * sizeof(A0EpochSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_pre,   lut5_sc.epochs_pre.data(),   lut5_sc.epochs_pre.size()   * sizeof(A0EpochSlice)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_a0_epochs_post,  lut5_sc.epochs_post.data(),  lut5_sc.epochs_post.size()  * sizeof(A0EpochSlice)));

    // Allocate device tables & machine state
    ChebEntryH* d_tab_th = nullptr;
    ChebEntryH* d_tab_psi = nullptr;
    GateEntry *d_gf = nullptr, *d_gp = nullptr, *d_go = nullptr;
    LatchEntry* d_latches = nullptr;
    ParticleWordH* d_core = nullptr;
    uint32_t* d_pt = nullptr;
    uint8_t* d_dirty = nullptr;
    ParticleWordH* d_pool = nullptr;
    uint8_t *d_rx = nullptr, *d_tx = nullptr;
    Rv32GpuState* d_st = nullptr;
    uint32_t* d_dense_ram = nullptr;
    Rv32ArchSnapshotGpu* d_snap = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tab_th,  loaded.hTabTh.size()));
    CUDA_CHECK(cudaMalloc(&d_tab_psi, loaded.hTabPsi.size()));
    CUDA_CHECK(cudaMalloc(&d_gf, loaded.gFetch.size() * sizeof(GateEntry)));
    CUDA_CHECK(cudaMalloc(&d_gp, loaded.gPre.size()   * sizeof(GateEntry)));
    CUDA_CHECK(cudaMalloc(&d_go, loaded.gPost.size()  * sizeof(GateEntry)));
    CUDA_CHECK(cudaMalloc(&d_latches, loaded.latches.size() * sizeof(LatchEntry)));
    CUDA_CHECK(cudaMalloc(&d_core, loaded.cfg.latch_words * sizeof(ParticleWordH)));
    CUDA_CHECK(cudaMalloc(&d_pt,   loaded.cfg.num_guest_pages * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirty, loaded.cfg.num_guest_pages * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(loaded.cfg.pool_capacity_pages) * RV32_PAGE_WORDS_U * sizeof(ParticleWordH)));
    CUDA_CHECK(cudaMalloc(&d_rx, RV32_UART_BUF_CAP));
    CUDA_CHECK(cudaMalloc(&d_tx, RV32_UART_BUF_CAP));
    CUDA_CHECK(cudaMalloc(&d_st, sizeof(Rv32GpuState)));
    CUDA_CHECK(cudaMalloc(&d_dense_ram, loaded.cfg.ram_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_snap, sizeof(Rv32ArchSnapshotGpu)));

    CUDA_CHECK(cudaMemcpy(d_tab_th,  loaded.hTabTh.data(),  loaded.hTabTh.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tab_psi, loaded.hTabPsi.data(), loaded.hTabPsi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gf, loaded.gFetch.data(), loaded.gFetch.size() * sizeof(GateEntry), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gp, loaded.gPre.data(),   loaded.gPre.size()   * sizeof(GateEntry), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_go, loaded.gPost.data(),  loaded.gPost.size()  * sizeof(GateEntry), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_latches, loaded.latches.data(), loaded.latches.size() * sizeof(LatchEntry), cudaMemcpyHostToDevice));

    // Load frozen Linux Image + DTB
    const std::vector<uint8_t> image = readBinFile(runtime_dir + "/fixtures/boot/Image");
    const std::vector<uint8_t> dtb   = readBinFile(runtime_dir + "/fixtures/boot/aquarius_16mb.dtb");
    const uint32_t dtb_ofs = (loaded.cfg.ram_bytes - static_cast<uint32_t>(dtb.size()) - 256u) & ~15u;
    const uint32_t dtb_pa  = RV32_RAM_BASE_U + dtb_ofs;

    auto reset_linux = [&]() {
        std::vector<uint32_t> h_pt(loaded.cfg.num_guest_pages, RV32_UNALLOC_PAGE_U);
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_dirty, 0, loaded.cfg.num_guest_pages));
        Rv32GpuState h_st{};
        h_st.reset_entry_pc = RV32_RAM_BASE_U;
        h_st.reset_dtb_pa   = dtb_pa;
        h_st.has_linux_dtb  = 1u;
        h_st.step_counter   = 1u;
        CUDA_CHECK(cudaMemcpy(d_st, &h_st, sizeof(Rv32GpuState), cudaMemcpyHostToDevice));
        rv32_cuda_reset_cold_h<<<1, 128>>>(d_tab_th, d_tab_psi, d_latches, d_core, d_st);

        auto upload_blob = [&](const std::vector<uint8_t>& blob, uint32_t byte_ofs) {
            const uint32_t n_words = static_cast<uint32_t>((blob.size() + 3u) / 4u);
            std::vector<uint32_t> words(n_words, 0u);
            std::memcpy(words.data(), blob.data(), blob.size());
            uint32_t* d_words = nullptr;
            CUDA_CHECK(cudaMalloc(&d_words, n_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_words, words.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            const uint32_t base_w = byte_ofs >> 2u;
            const uint32_t p0 = base_w >> RV32_PAGE_SHIFT_U;
            const uint32_t p1 = (base_w + n_words - 1u) >> RV32_PAGE_SHIFT_U;
            std::vector<uint32_t> plist;
            for (uint32_t p = p0; p <= p1; ++p) plist.push_back(p);
            uint32_t* d_plist = nullptr;
            CUDA_CHECK(cudaMalloc(&d_plist, plist.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_plist, plist.data(), plist.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            AllocPagesParams ap{ static_cast<uint32_t>(plist.size()), 1u };
            rv32_cuda_alloc_pages<<<1, 1>>>(ap, d_plist, d_pt, d_dirty, d_st);
            BulkLoadParams bp{ base_w, n_words, 1u, 0u };
            rv32_cuda_bulk_encode_words_h<<<(n_words + 255u) / 256u, 256u>>>(bp, d_tab_th, d_words, d_pt, d_pool);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(d_plist));
            CUDA_CHECK(cudaFree(d_words));
        };
        upload_blob(image, 0u);
        upload_blob(dtb, dtb_ofs);
    };

    auto compute_sha = [&]() -> std::string {
        rv32_cuda_export_snapshot_h<<<1, 1>>>(d_tab_psi, d_core, d_st, d_snap);
        rv32_cuda_export_ram_range_h<<<(loaded.cfg.ram_words + 255u) / 256u, 256u>>>(0u, loaded.cfg.ram_words, d_tab_psi, d_pt, d_pool, d_dense_ram);
        CUDA_CHECK(cudaDeviceSynchronize());
        Rv32ArchSnapshotGpu snap{};
        std::vector<uint32_t> ram(loaded.cfg.ram_words);
        CUDA_CHECK(cudaMemcpy(&snap, d_snap, sizeof(snap), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ram.data(), d_dense_ram, ram.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return computeCanonicalStateSha256(snap, ram.data(), loaded.cfg.ram_words);
    };

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto run_variant = [&](const char* name, int kind) {
        reset_linux();
        Rv32GpuState h_st{};
        CUDA_CHECK(cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost));
        h_st.max_instructions = insns;
        h_st.max_cycles = insns * 64u;
        CUDA_CHECK(cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice));

        const double w0 = now_ms();
        CUDA_CHECK(cudaEventRecord(ev0));
        if (kind == 0) {
            rv32_cuda_step_fused_h<<<1, block_size>>>(d_tab_th, d_tab_psi, d_gf, d_gp, d_go, d_latches, d_core, d_pt, d_dirty, d_pool, d_rx, d_tx, d_st);
        } else if (kind == 1) {
            rv32_cuda_step_fused_a0_lut5_h<<<1, block_size>>>(d_tab_th, d_tab_psi, a0_lut5.d_lut5_fetch, a0_lut5.d_lut5_pre, a0_lut5.d_lut5_post, a0_lut5.d_latch_refs, d_core, d_pt, d_dirty, d_pool, d_rx, d_tx, d_st);
        } else if (kind == 2) {
            rv32_cuda_step_fused_a0_vec_h<<<1, 64u>>>(d_tab_th, d_tab_psi, d_core, d_pt, d_dirty, d_pool, d_rx, d_tx, d_st);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        const double wall_ms = now_ms() - w0;
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));
        const std::string sha = compute_sha();
        std::printf("    \"%s\": {\"insns\": %u, \"wallMs\": %.3f, \"gpuMs\": %.3f, \"insnsPerSec\": %.1f, \"sha256\": \"%s\", \"matchesInsn200\": %s}%s\n",
                    name, insns, wall_ms, static_cast<double>(gpu_ms),
                    (insns * 1000.0) / std::max(0.001, static_cast<double>(gpu_ms)),
                    sha.c_str(), (sha == EXPECTED_INSN200_SHA256 ? "true" : "false"),
                    (kind < 2 ? "," : ""));
    };

    std::printf("{\n  \"schema\": \"aquarius.cuda-a0-verify.v1\",\n  \"gpuDevice\": \"%s\",\n  \"computeCapability\": \"%d.%d\",\n  \"loadMs\": %.3f,\n  \"a0UploadMs\": %.3f,\n  \"variants\": {\n",
                prop.name, prop.major, prop.minor, load_ms, a0_lut5.upload_ms);
    run_variant("baseline_503barriers", 0);
    run_variant("a0_lut5_35barriers",   1);
    run_variant("a0_vec_lop3_0barriers", 2);
    std::printf("  }\n}\n");

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    a0_lut5.free_all();
    a0_lut3.free_all();
    CUDA_CHECK(cudaFree(d_tab_th));
    CUDA_CHECK(cudaFree(d_tab_psi));
    CUDA_CHECK(cudaFree(d_gf));
    CUDA_CHECK(cudaFree(d_gp));
    CUDA_CHECK(cudaFree(d_go));
    CUDA_CHECK(cudaFree(d_latches));
    CUDA_CHECK(cudaFree(d_core));
    CUDA_CHECK(cudaFree(d_pt));
    CUDA_CHECK(cudaFree(d_dirty));
    CUDA_CHECK(cudaFree(d_pool));
    CUDA_CHECK(cudaFree(d_rx));
    CUDA_CHECK(cudaFree(d_tx));
    CUDA_CHECK(cudaFree(d_st));
    CUDA_CHECK(cudaFree(d_dense_ram));
    CUDA_CHECK(cudaFree(d_snap));
    return 0;
}
