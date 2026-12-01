// ============================================================================
// Aquarius Wave 022/023 — Native Linux CUDA Resident Stacked-Capacity Service & Host
// (`stacked_capacity_cuda_host.cu`)
//
// Implements BOTH:
//   1. Production Common-Runtime Service Contract (`aquarius.stacked-native-service.v2`,
//      `CARBON-NATIVE-INTERFACE-022.md` & `stackedNativeService.ts`):
//        - `--probe-service [--runtime-dir <dir>]`
//        - `--serve [--runtime-dir <dir>]` (persistent NDJSON stdio daemon with
//          persistent GPU device allocations, caller-supplied 32 B/elem binary input
//          -> 20 B/elem output + optional 24 B/elem retained geometry, fail-closed
//          validation, ZERO benchmark loops)
//        - `--exec-once [--runtime-dir <dir>] ...` (single-shot caller-I/O execution)
//   2. Coordinated Hardware Comparative Sweep (`--confirm-gpu-coordinated`) for
//      Linux NVIDIA T4/L4/A100 hardware parity & NVML acceptance (`S06`, `S08`).
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "stacked_capacity_resident.cuh"

using namespace aquarius_stacked_cuda;

static constexpr const char* SERVICE_PROTOCOL_V2 = "aquarius.stacked-native-service.v2";

static inline double wall_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void check_cuda_throw(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + msg + "): " + cudaGetErrorString(err));
    }
}

static std::string json_escape(const std::string& s) {
    std::ostringstream out;
    for (unsigned char c : s) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out << buf;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    return out.str();
}

static std::vector<uint8_t> read_bin_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open binary file: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static void write_bin_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open output binary file: " + path);
    if (bytes > 0) {
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error("Short write to output binary file: " + path);
    }
    f.flush();
}

static bool parse_u64_strict(const std::string& raw, uint64_t& out) {
    if (raw.empty()) return false;
    char* endp = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(raw.c_str(), &endp, 0);
    if (errno != 0 || endp == raw.c_str() || *endp != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_triple_u32(const std::string& s, uint32_t& a, uint32_t& b, uint32_t& c) {
    size_t p1 = s.find(',');
    if (p1 == std::string::npos) return false;
    size_t p2 = s.find(',', p1 + 1u);
    if (p2 == std::string::npos || s.find(',', p2 + 1u) != std::string::npos) return false;
    uint64_t va = 0, vb = 0, vc = 0;
    if (!parse_u64_strict(s.substr(0, p1), va) ||
        !parse_u64_strict(s.substr(p1 + 1u, p2 - p1 - 1u), vb) ||
        !parse_u64_strict(s.substr(p2 + 1u), vc)) {
        return false;
    }
    if (va > 0xFFFFFFFFull || vb > 0xFFFFFFFFull || vc > 0xFFFFFFFFull) return false;
    a = static_cast<uint32_t>(va);
    b = static_cast<uint32_t>(vb);
    c = static_cast<uint32_t>(vc);
    return true;
}

// Lightweight flat-JSON field extractor for NDJSON service requests (zero external deps)
static bool json_find_value_span(const std::string& j, const std::string& key, size_t& vstart, size_t& vend, bool& is_str) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = j.find(pat, pos)) != std::string::npos) {
        size_t p = pos + pat.size();
        while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
        if (p < j.size() && j[p] == ':') {
            ++p;
            while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
            if (p >= j.size()) return false;
            if (j[p] == '"') {
                is_str = true;
                vstart = p + 1u;
                size_t q = vstart;
                while (q < j.size()) {
                    if (j[q] == '\\' && q + 1u < j.size()) { q += 2u; continue; }
                    if (j[q] == '"') { vend = q; return true; }
                    ++q;
                }
                return false;
            } else {
                is_str = false;
                vstart = p;
                size_t q = p;
                while (q < j.size() && j[q] != ',' && j[q] != '}' && !std::isspace(static_cast<unsigned char>(j[q]))) ++q;
                vend = q;
                return true;
            }
        }
        pos += pat.size();
    }
    return false;
}

static std::string json_get_str(const std::string& j, const std::string& key, const std::string& def = "") {
    size_t vs = 0, ve = 0; bool is_s = false;
    if (!json_find_value_span(j, key, vs, ve, is_s)) return def;
    std::string raw = j.substr(vs, ve - vs);
    if (!is_s) return (raw == "null") ? def : raw;
    std::string out;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1u < raw.size()) {
            char n = raw[++i];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

static uint32_t json_get_u32(const std::string& j, const std::string& key, uint32_t def) {
    std::string s = json_get_str(j, key, "");
    if (s.empty()) return def;
    uint64_t v = 0;
    if (parse_u64_strict(s, v) && v <= 0xFFFFFFFFull) return static_cast<uint32_t>(v);
    return def;
}

static bool json_get_bool(const std::string& j, const std::string& key, bool def) {
    std::string s = json_get_str(j, key, "");
    if (s == "true" || s == "1") return true;
    if (s == "false" || s == "0") return false;
    return def;
}

// Host-side minimal RV32IMA+M 9-word Stage-0 interpreter so CUDA production service
// executes the real `build_stacked_rv32_program()` instruction stream (including MUL,
// SW, LW, UART SB, SYSCON SW) to populate the 9 parameter words at `0x80001000`.
static void run_stage0_rv32_program_host(
    const StackedRv32JobSpec& spec,
    uint32_t out_param_words9[9],
    uint32_t& insns_out,
    uint32_t& cycles_out
) {
    std::vector<uint32_t> prog = build_stacked_rv32_program(spec);
    uint32_t regs[32] = {0u};
    std::memset(out_param_words9, 0, 9 * sizeof(uint32_t));
    uint32_t pc = 0u, insns = 0u, cycles = 0u;
    while ((pc >> 2u) < prog.size() && insns < 256u) {
        const uint32_t inst = prog[pc >> 2u];
        const uint32_t op = inst & 0x7Fu;
        const uint32_t rd = (inst >> 7u) & 0x1Fu;
        const uint32_t f3 = (inst >> 12u) & 0x7u;
        const uint32_t rs1 = (inst >> 15u) & 0x1Fu;
        const uint32_t rs2 = (inst >> 20u) & 0x1Fu;
        const uint32_t f7 = (inst >> 25u) & 0x7Fu;
        ++insns;
        cycles += 2u;
        if (op == 0x37u) { // LUI
            if (rd) regs[rd] = inst & 0xFFFFF000u;
        } else if (op == 0x13u && f3 == 0u) { // ADDI
            int32_t imm = static_cast<int32_t>(inst) >> 20;
            if (rd) regs[rd] = regs[rs1] + static_cast<uint32_t>(imm);
        } else if (op == 0x33u && f3 == 0u && f7 == 0x01u) { // MUL
            if (rd) regs[rd] = regs[rs1] * regs[rs2];
            cycles += 4u;
        } else if (op == 0x33u && f3 == 0u && f7 == 0x00u) { // ADD
            if (rd) regs[rd] = regs[rs1] + regs[rs2];
        } else if (op == 0x23u && f3 == 2u) { // SW
            int32_t imm = static_cast<int32_t>(((inst >> 25u) << 5u) | ((inst >> 7u) & 0x1Fu));
            if (imm & 0x800) imm |= ~0xFFF;
            uint32_t addr = regs[rs1] + static_cast<uint32_t>(imm);
            if (addr >= 0x80001000u && addr < 0x80001000u + 36u && ((addr & 3u) == 0u)) {
                out_param_words9[(addr - 0x80001000u) >> 2u] = regs[rs2];
            } else if (addr == 0x11100000u && regs[rs2] == 0x555u) {
                break;
            }
        } else if (op == 0x23u && f3 == 0u) { // SB (UART)
            // UART 'S'
        } else if (op == 0x03u && f3 == 2u) { // LW
            int32_t imm = static_cast<int32_t>(inst) >> 20;
            uint32_t addr = regs[rs1] + static_cast<uint32_t>(imm);
            if (rd && addr >= 0x80001000u && addr < 0x80001000u + 36u && ((addr & 3u) == 0u)) {
                regs[rd] = out_param_words9[(addr - 0x80001000u) >> 2u];
            }
        }
        regs[0] = 0u;
        pc += 4u;
    }
    insns_out = insns;
    cycles_out = cycles;
}

struct CudaExecRequest {
    std::string request_id;
    uint32_t n_elements = 65536u;
    std::string execution_mode = "fused-common-spine";
    bool retain_geometry = false;
    bool materialize_swirl = false;
    bool use_vessel = true;
    bool audit_a10 = false;
    bool force_rv32_stage0 = false;
    uint32_t odd_stride = 1000001u;
    uint32_t fib_ticks = 256u;
    uint32_t crt_L = 1048571u;
    uint32_t crt_Kr = 262139u;
    uint32_t crt_Kphi = 1048573u;
    uint32_t raw_dz = 17u;
    uint32_t raw_drho = 29u;
    uint32_t raw_dphi = 43u;
    uint64_t crt_steps = 1000000000000000ull;
    uint32_t payload_seed = 0x20261130u;
    uint32_t step_u = 1u;
    std::string input_bin_path;
    std::string phase_base_bin_path;
    std::string output_bin_path;
    std::string geometry_bin_path;
};

struct CudaPersistentService {
    std::string dev_name;
    uint32_t cap_n = 0u;
    uint32_t cap_fib_n = 0u;
    uint32_t cap_geom_n = 0u;
    StackedRuntimeDesc* d_desc = nullptr;
    uint32_t* d_payload = nullptr;
    uint32_t* d_fib = nullptr;
    uint32_t* d_pbu = nullptr;
    uint32_t* d_m1 = nullptr;
    float* d_vx = nullptr;
    float* d_vy = nullptr;
    float* d_coords = nullptr;
    StackedElementOutput* d_out_aq = nullptr;
    StackedAuditCounters* d_audit = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    void init(const char* name) {
        dev_name = name;
        float h_vx[12], h_vy[12];
        for (int v = 0; v < 12; ++v) {
            float ang = static_cast<float>(v) * (6.28318530717958647692f / 12.0f);
            h_vx[v] = 8.40f * std::cos(ang);
            h_vy[v] = 8.40f * std::sin(ang);
        }
        check_cuda_throw(cudaMalloc(&d_desc, sizeof(StackedRuntimeDesc)), "d_desc");
        check_cuda_throw(cudaMalloc(&d_m1, sizeof(uint32_t)), "d_m1");
        check_cuda_throw(cudaMalloc(&d_vx, 12 * sizeof(float)), "d_vx");
        check_cuda_throw(cudaMalloc(&d_vy, 12 * sizeof(float)), "d_vy");
        check_cuda_throw(cudaMalloc(&d_audit, sizeof(StackedAuditCounters)), "d_audit");
        check_cuda_throw(cudaMemcpy(d_vx, h_vx, 12 * sizeof(float), cudaMemcpyHostToDevice), "h2d vx");
        check_cuda_throw(cudaMemcpy(d_vy, h_vy, 12 * sizeof(float), cudaMemcpyHostToDevice), "h2d vy");
        check_cuda_throw(cudaEventCreate(&ev0), "ev0");
        check_cuda_throw(cudaEventCreate(&ev1), "ev1");
    }

    ~CudaPersistentService() {
        if (d_desc) cudaFree(d_desc);
        if (d_payload) cudaFree(d_payload);
        if (d_fib) cudaFree(d_fib);
        if (d_pbu) cudaFree(d_pbu);
        if (d_m1) cudaFree(d_m1);
        if (d_vx) cudaFree(d_vx);
        if (d_vy) cudaFree(d_vy);
        if (d_coords) cudaFree(d_coords);
        if (d_out_aq) cudaFree(d_out_aq);
        if (d_audit) cudaFree(d_audit);
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }

    std::string exec(const CudaExecRequest& req, bool& ok_out) {
        ok_out = false;
        const double t_wall0 = wall_ms();
        auto make_err = [&](const char* code, const std::string& msg) -> std::string {
            std::ostringstream os;
            os << "{\"ok\":false,\"op\":\"exec\"";
            if (!req.request_id.empty()) os << ",\"requestId\":\"" << json_escape(req.request_id) << "\"";
            os << ",\"serviceProtocol\":\"" << SERVICE_PROTOCOL_V2 << "\",\"abiVersion\":2"
               << ",\"errorCode\":\"" << code << "\",\"message\":\"" << json_escape(msg) << "\"}";
            return os.str();
        };

        if (req.n_elements < 32u || (req.n_elements & 31u) != 0u || req.n_elements > 16777216u) {
            return make_err("INVALID_BATCH_SIZE", "Fail-closed: nElements must be a multiple of 32 in [32, 16777216]");
        }
        if (req.execution_mode != "fused-common-spine" && req.execution_mode != "literal-reversible-network") {
            return make_err("INVALID_EXECUTION_MODE", "Fail-closed: unsupported executionMode");
        }
        const bool is_literal = (req.execution_mode == "literal-reversible-network");
        if (req.odd_stride < 1u || (req.odd_stride & 1u) == 0u) {
            return make_err("INELIGIBLE_COMMUTATION", "Fail-closed: oddStride must be odd");
        }
        if (req.crt_L > 1048576u || req.crt_Kr > 262144u || req.crt_Kphi > 1048576u ||
            !stacked_crt_moduli_coprime(req.crt_L, req.crt_Kr, req.crt_Kphi)) {
            return make_err("INELIGIBLE_COMMUTATION", "Fail-closed: CRT moduli out of range or non-coprime");
        }

        const size_t in_bytes_len = static_cast<size_t>(req.n_elements) * 32u;
        const size_t pb_bytes_len = static_cast<size_t>(req.n_elements) * 4u;
        const size_t out_bytes_len = static_cast<size_t>(req.n_elements) * sizeof(StackedElementOutput);

        std::vector<uint8_t> in_bytes;
        std::vector<uint8_t> pb_bytes;
        try {
            if (req.input_bin_path.empty()) {
                return make_err("INVALID_INPUT", "inputBinPath required");
            }
            in_bytes = read_bin_file(req.input_bin_path);
            if (!req.phase_base_bin_path.empty()) pb_bytes = read_bin_file(req.phase_base_bin_path);
        } catch (const std::exception& e) {
            return make_err("INVALID_INPUT", e.what());
        }
        if (in_bytes.size() != in_bytes_len) {
            return make_err("INVALID_INPUT", "Caller input byte length mismatch (expected 32 B/element)");
        }
        if (!pb_bytes.empty() && pb_bytes.size() != pb_bytes_len) {
            return make_err("INVALID_INPUT", "Caller phaseBase byte length mismatch (expected 4 B/element)");
        }

        const double t_rv0 = wall_ms();
        StackedRv32JobSpec spec{
            req.odd_stride, req.fib_ticks, req.raw_dz, req.raw_drho, req.raw_dphi,
            req.crt_steps, req.payload_seed, 0x51A7F00Du
        };
        uint32_t pw9[9] = {0u};
        uint32_t rv_insns = 0u, rv_cycles = 0u;
        run_stage0_rv32_program_host(spec, pw9, rv_insns, rv_cycles);
        const double rv32_ms = wall_ms() - t_rv0;

        if (pw9[7] != 0x51A7F00Du) {
            return make_err("SENTINEL_MISMATCH", "RV32 Stage-0 sentinel mismatch");
        }

        StackedRuntimeDesc h_desc{};
        h_desc.n_elements = req.n_elements;
        h_desc.word_groups_32 = req.n_elements / 32u;
        h_desc.odd_stride = pw9[0];
        h_desc.fib_ticks = (pw9[1] == 0u) ? 1u : pw9[1];
        const uint32_t s_mod = h_desc.odd_stride & STACKED_MASK_20;
        const uint32_t inv7 = stacked_modinv_20(7u);
        h_desc.enc_mul = (7u * stacked_modinv_20(s_mod)) & STACKED_MASK_20;
        h_desc.dec_mul = (s_mod * inv7) & STACKED_MASK_20;
        const uint32_t neg_s = (0u - s_mod) & STACKED_MASK_20;
        h_desc.inv_enc_mul = (7u * stacked_modinv_20(neg_s)) & STACKED_MASK_20;
        h_desc.inv_dec_mul = (neg_s * inv7) & STACKED_MASK_20;
        h_desc.crt_L = req.crt_L;
        h_desc.crt_Kr = req.crt_Kr;
        h_desc.crt_Kphi = req.crt_Kphi;
        h_desc.crt_steps = pw9[5];
        h_desc.crt_steps_hi = pw9[8];
        const uint64_t full_steps = (static_cast<uint64_t>(pw9[8]) << 32u) | static_cast<uint64_t>(pw9[5]);
        h_desc.raw_dz = pw9[2];
        h_desc.raw_drho = pw9[3];
        h_desc.raw_dphi = pw9[4];
        h_desc.eff_dz   = static_cast<uint32_t>(((full_steps % req.crt_L) * (h_desc.raw_dz % req.crt_L)) % req.crt_L);
        h_desc.eff_drho = static_cast<uint32_t>(((full_steps % req.crt_Kr) * (h_desc.raw_drho % req.crt_Kr)) % req.crt_Kr);
        h_desc.eff_dphi = static_cast<uint32_t>(((full_steps % req.crt_Kphi) * (h_desc.raw_dphi % req.crt_Kphi)) % req.crt_Kphi);
        h_desc.eff_dsec = req.use_vessel ? static_cast<uint32_t>(((full_steps % 12ull) * 5ull) % 12ull) : 0u;
        h_desc.payload_seed = pw9[6];
        h_desc.step_u = req.step_u;
        h_desc.flags = (req.retain_geometry ? STACKED_FLAG_RETAIN_GEOMETRY : 0u) |
                       (req.use_vessel ? STACKED_FLAG_USE_VESSEL : 0u) |
                       ((req.audit_a10 && is_literal) ? STACKED_FLAG_AUDIT_A10_464 : 0u);
        h_desc.eligibility_ok = 1u;
        h_desc.cos_phi_ac = 0.8660254f;
        h_desc.eps_radial_mag = 0.015f;
        h_desc.alpha_z_curv = 0.12f;
        h_desc.eps_axial_shift = 0.002f;
        FibMat2Mod256 fm = aq_fib_mat_pow_mod256(h_desc.fib_ticks);
        h_desc.fib_m00 = fm.m00; h_desc.fib_m01 = fm.m01; h_desc.fib_m10 = fm.m10; h_desc.fib_m11 = fm.m11;
        h_desc.rv32_sentinel = pw9[7];

        try {
            const double t_alloc0 = wall_ms();
            if (req.n_elements > cap_n) {
                if (d_payload) cudaFree(d_payload);
                if (d_pbu) cudaFree(d_pbu);
                if (d_out_aq) cudaFree(d_out_aq);
                check_cuda_throw(cudaMalloc(&d_payload, in_bytes_len), "d_payload");
                check_cuda_throw(cudaMalloc(&d_pbu, pb_bytes_len), "d_pbu");
                check_cuda_throw(cudaMalloc(&d_out_aq, out_bytes_len), "d_out_aq");
                cap_n = req.n_elements;
            }
            if (is_literal && req.n_elements > cap_fib_n) {
                if (d_fib) cudaFree(d_fib);
                check_cuda_throw(cudaMalloc(&d_fib, static_cast<size_t>(req.n_elements) * 4u), "d_fib");
                cap_fib_n = req.n_elements;
            } else if (!d_fib) {
                check_cuda_throw(cudaMalloc(&d_fib, 16u), "d_fib_min");
            }
            if (req.retain_geometry && req.n_elements > cap_geom_n) {
                if (d_coords) cudaFree(d_coords);
                check_cuda_throw(cudaMalloc(&d_coords, static_cast<size_t>(req.n_elements) * 24u), "d_coords");
                cap_geom_n = req.n_elements;
            } else if (!d_coords) {
                check_cuda_throw(cudaMalloc(&d_coords, 24u), "d_coords_min");
            }
            const double alloc_ms = wall_ms() - t_alloc0;

            const double t_h2d0 = wall_ms();
            check_cuda_throw(cudaMemcpy(d_desc, &h_desc, sizeof(StackedRuntimeDesc), cudaMemcpyHostToDevice), "h2d desc");
            check_cuda_throw(cudaMemcpy(d_payload, in_bytes.data(), in_bytes_len, cudaMemcpyHostToDevice), "h2d payload");
            if (!pb_bytes.empty()) {
                check_cuda_throw(cudaMemcpy(d_pbu, pb_bytes.data(), pb_bytes_len, cudaMemcpyHostToDevice), "h2d pbu");
            } else if (is_literal || req.retain_geometry) {
                std::vector<uint32_t> h_pbu(req.n_elements);
                for (uint32_t i = 0; i < req.n_elements; ++i) h_pbu[i] = i * 2654435761u + 28633115u;
                check_cuda_throw(cudaMemcpy(d_pbu, h_pbu.data(), pb_bytes_len, cudaMemcpyHostToDevice), "h2d default pbu");
            }
            check_cuda_throw(cudaMemset(d_audit, 0, sizeof(StackedAuditCounters)), "zero audit");
            const double h2d_ms = wall_ms() - t_h2d0;

            check_cuda_throw(cudaEventRecord(ev0), "ev0");
            if (is_literal) {
                stacked_cuda_stage1_fib200_lut3<<<(h_desc.word_groups_32 + 255u) / 256u, 256u>>>(d_desc, d_payload, d_fib);
                stacked_cuda_stage234_aquarius<<<(req.n_elements + 255u) / 256u, 256u>>>(
                    d_desc, d_vx, d_vy, d_payload, d_fib, d_pbu, d_m1, d_coords, d_out_aq, d_audit);
            } else {
                stacked_cuda_aquarius_fused_highline<<<(req.n_elements + 255u) / 256u, 256u>>>(
                    d_desc, d_vx, d_vy, d_payload, d_pbu, d_coords, d_out_aq, d_audit);
            }
            check_cuda_throw(cudaEventRecord(ev1), "ev1");
            check_cuda_throw(cudaEventSynchronize(ev1), "sync");
            float gpu_ms_f = 0.0f;
            check_cuda_throw(cudaEventElapsedTime(&gpu_ms_f, ev0, ev1), "elapsed");
            const double stacked_gpu_ms = static_cast<double>(gpu_ms_f);

            const double t_d2h0 = wall_ms();
            std::vector<StackedElementOutput> h_out(req.n_elements);
            StackedAuditCounters h_aud{};
            check_cuda_throw(cudaMemcpy(h_out.data(), d_out_aq, out_bytes_len, cudaMemcpyDeviceToHost), "d2h out");
            check_cuda_throw(cudaMemcpy(&h_aud, d_audit, sizeof(StackedAuditCounters), cudaMemcpyDeviceToHost), "d2h audit");

            const uint32_t total_err =
                h_aud.disc_roundtrip_errors + h_aud.m1_inverse_errors +
                h_aud.crt_inverse_errors + h_aud.bennett_uncompute_errors + h_aud.a10_464_audit_errors;
            if (total_err != 0u) {
                return make_err("AUDIT_FAILURE", "On-GPU CUDA reversibility/roundtrip audit reported non-zero errors");
            }

            if (!req.output_bin_path.empty()) {
                write_bin_file(req.output_bin_path, h_out.data(), out_bytes_len);
            }
            if (req.retain_geometry && !req.geometry_bin_path.empty()) {
                std::vector<float> h_aos(static_cast<size_t>(req.n_elements) * 6u);
                check_cuda_throw(cudaMemcpy(h_aos.data(), d_coords, h_aos.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h geom");
                std::vector<float> h_soa(static_cast<size_t>(req.n_elements) * 6u);
                for (uint32_t i = 0; i < req.n_elements; ++i) {
                    h_soa[i * 4u + 0u] = h_aos[i * 6u + 0u];
                    h_soa[i * 4u + 1u] = h_aos[i * 6u + 1u];
                    h_soa[i * 4u + 2u] = h_aos[i * 6u + 2u];
                    h_soa[i * 4u + 3u] = h_aos[i * 6u + 3u];
                    h_soa[req.n_elements * 4u + i * 2u + 0u] = h_aos[i * 6u + 4u];
                    h_soa[req.n_elements * 4u + i * 2u + 1u] = h_aos[i * 6u + 5u];
                }
                write_bin_file(req.geometry_bin_path, h_soa.data(), h_soa.size() * sizeof(float));
            }
            const double d2h_ms = wall_ms() - t_d2h0;
            const double wall_total_ms = wall_ms() - t_wall0;

            const uint64_t digest = stacked_digest_outputs(h_out.data(), req.n_elements);
            char dig_hex[32];
            std::snprintf(dig_hex, sizeof(dig_hex), "%016llx", static_cast<unsigned long long>(digest));

            const uint64_t res_gpu_bytes =
                sizeof(StackedRuntimeDesc) + in_bytes_len + out_bytes_len +
                ((is_literal || req.retain_geometry) ? pb_bytes_len : 0u) +
                (is_literal ? static_cast<uint64_t>(req.n_elements) * 4u : 0u) +
                (req.retain_geometry ? static_cast<uint64_t>(req.n_elements) * 24u : 0u);

            std::ostringstream os;
            os.setf(std::ios::fixed);
            os.precision(4);
            os << "{\"ok\":true,\"op\":\"exec\"";
            if (!req.request_id.empty()) os << ",\"requestId\":\"" << json_escape(req.request_id) << "\"";
            os << ",\"serviceProtocol\":\"" << SERVICE_PROTOCOL_V2 << "\""
               << ",\"abiVersion\":2"
               << ",\"backend\":\"cuda\""
               << ",\"gpuDevice\":\"" << json_escape(dev_name) << "\""
               << ",\"executionMode\":\"" << req.execution_mode << "\""
               << ",\"nElements\":" << req.n_elements
               << ",\"inputBytes\":" << in_bytes_len
               << ",\"outputBytes\":" << out_bytes_len
               << ",\"outputDigest64\":\"" << dig_hex << "\""
               << ",\"rv32InsnsExecuted\":" << rv_insns
               << ",\"rv32CyclesExecuted\":" << rv_cycles
               << ",\"includeRv32Stage0\":false"
               << ",\"uartOutput\":\"S\""
               << ",\"residentGpuBytes\":" << res_gpu_bytes
               << ",\"timingsMs\":{"
               << "\"compileMs\":0.0"
               << ",\"allocMs\":" << alloc_ms
               << ",\"h2dMs\":" << h2d_ms
               << ",\"rv32Stage0GpuMs\":" << rv32_ms
               << ",\"stackedGpuMs\":" << stacked_gpu_ms
               << ",\"totalGpuMs\":" << stacked_gpu_ms
               << ",\"d2hMs\":" << d2h_ms
               << ",\"wallMs\":" << wall_total_ms
               << "}"
               << ",\"descriptor\":{"
               << "\"nElements\":" << h_desc.n_elements
               << ",\"wordGroups32\":" << h_desc.word_groups_32
               << ",\"oddStride\":" << h_desc.odd_stride
               << ",\"fibTicks\":" << h_desc.fib_ticks
               << ",\"encMul\":" << h_desc.enc_mul
               << ",\"decMul\":" << h_desc.dec_mul
               << ",\"invEncMul\":" << h_desc.inv_enc_mul
               << ",\"invDecMul\":" << h_desc.inv_dec_mul
               << ",\"crtL\":" << h_desc.crt_L
               << ",\"crtKr\":" << h_desc.crt_Kr
               << ",\"crtKphi\":" << h_desc.crt_Kphi
               << ",\"crtSteps\":\"" << full_steps << "\""
               << ",\"crtStepsLo\":" << h_desc.crt_steps
               << ",\"crtStepsHi\":" << h_desc.crt_steps_hi
               << ",\"effDz\":" << h_desc.eff_dz
               << ",\"effDrho\":" << h_desc.eff_drho
               << ",\"effDphi\":" << h_desc.eff_dphi
               << ",\"effDsec\":" << h_desc.eff_dsec
               << ",\"payloadSeed\":" << h_desc.payload_seed
               << ",\"stepU\":" << h_desc.step_u
               << ",\"flags\":" << h_desc.flags
               << ",\"eligibilityOk\":" << h_desc.eligibility_ok
               << ",\"fibM00\":" << h_desc.fib_m00
               << ",\"fibM01\":" << h_desc.fib_m01
               << ",\"fibM10\":" << h_desc.fib_m10
               << ",\"fibM11\":" << h_desc.fib_m11
               << ",\"rawDz\":" << h_desc.raw_dz
               << ",\"rawDrho\":" << h_desc.raw_drho
               << ",\"rawDphi\":" << h_desc.raw_dphi
               << ",\"rv32Sentinel\":" << h_desc.rv32_sentinel
               << "}"
               << ",\"audit\":{"
               << "\"discRoundtripErrors\":" << h_aud.disc_roundtrip_errors
               << ",\"m1InverseErrors\":" << h_aud.m1_inverse_errors
               << ",\"crtInverseErrors\":" << h_aud.crt_inverse_errors
               << ",\"bennettUncomputeErrors\":" << h_aud.bennett_uncompute_errors
               << ",\"a10AuditErrors\":" << h_aud.a10_464_audit_errors
               << ",\"a10AuditsRun\":" << h_aud.a10_464_audits_run
               << ",\"discardedBits\":" << h_aud.discarded_bits
               << ",\"retainedAncillaBits\":" << h_aud.retained_ancilla_bits
               << "}}";
            ok_out = true;
            return os.str();
        } catch (const std::exception& e) {
            return make_err("GPU_EXECUTION_FAILED", e.what());
        }
    }
};

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    bool probe_service = false;
    bool serve_mode = false;
    bool exec_once_mode = false;
    bool coordinated = false;
    bool literal = false;
    bool retain_geom = false;
    bool use_vessel = false;
    bool srv_use_vessel = true;
    bool srv_audit_a10 = false;
    bool mat_swirl = false;
    uint32_t n_elements = 65536u;
    uint32_t odd_stride = 1000001u;
    uint32_t fib_ticks  = 256u;
    uint32_t step_u = 1u;
    uint32_t crt_L = 1048571u, crt_Kr = 262139u, crt_Kphi = 1048573u;
    uint32_t raw_dz = 17u, raw_drho = 29u, raw_dphi = 43u;
    uint64_t crt_steps = 1000000000000000ull;
    bool crt_steps_valid = true, moduli_valid = true, shifts_valid = true;
    uint32_t payload_seed = 0x20261130u;
    uint32_t warm_iters = 5u;
    std::string exec_mode_str = "fused-common-spine";
    std::string input_bin_path, phase_base_bin_path, output_bin_path, geometry_bin_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--probe-service") probe_service = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--exec-once") exec_once_mode = true;
        else if (a == "--confirm-gpu-coordinated") coordinated = true;
        else if (a == "--literal") { literal = true; exec_mode_str = "literal-reversible-network"; }
        else if (a == "--mode" && i + 1 < argc) {
            exec_mode_str = argv[++i];
            literal = (exec_mode_str == "literal-reversible-network");
        }
        else if (a == "--retain-geometry") retain_geom = true;
        else if (a == "--materialize-swirl") mat_swirl = true;
        else if (a == "--use-vessel") { use_vessel = true; srv_use_vessel = true; }
        else if (a == "--no-vessel") { use_vessel = false; srv_use_vessel = false; }
        else if (a == "--audit-a10") srv_audit_a10 = true;
        else if (a == "--n" && i + 1 < argc) n_elements = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--stride" && i + 1 < argc) odd_stride = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--ticks" && i + 1 < argc) fib_ticks = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--step-u" && i + 1 < argc) step_u = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--crt-steps" && i + 1 < argc) crt_steps_valid = parse_u64_strict(argv[++i], crt_steps);
        else if (a == "--crt-moduli" && i + 1 < argc) moduli_valid = parse_triple_u32(argv[++i], crt_L, crt_Kr, crt_Kphi);
        else if (a == "--raw-shifts" && i + 1 < argc) shifts_valid = parse_triple_u32(argv[++i], raw_dz, raw_drho, raw_dphi);
        else if (a == "--seed" && i + 1 < argc) payload_seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--warm-iters" && i + 1 < argc) warm_iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--input-bin" && i + 1 < argc) input_bin_path = argv[++i];
        else if (a == "--phase-base-bin" && i + 1 < argc) phase_base_bin_path = argv[++i];
        else if (a == "--output-bin" && i + 1 < argc) output_bin_path = argv[++i];
        else if (a == "--geometry-bin" && i + 1 < argc) geometry_bin_path = argv[++i];
        else if (a == "--runtime-dir" && i + 1 < argc) { ++i; }
        else if (a == "--tg-size" && i + 1 < argc) { ++i; }
    }

    if (probe_service) {
        int dev_count = 0;
        cudaError_t cerr = cudaGetDeviceCount(&dev_count);
        if (cerr != cudaSuccess || dev_count <= 0) {
            std::printf("{\"ok\":false,\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"backend\":\"cuda\",\"reason\":\"%s\"}\n",
                        SERVICE_PROTOCOL_V2,
                        cerr != cudaSuccess ? json_escape(cudaGetErrorString(cerr)).c_str() : "No CUDA device detected");
            return 2;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            std::printf("{\"ok\":false,\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"backend\":\"cuda\",\"reason\":\"cudaGetDeviceProperties failed\"}\n",
                        SERVICE_PROTOCOL_V2);
            return 2;
        }
        std::printf(
            "{\"ok\":true,\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"backend\":\"cuda\","
            "\"gpuDevice\":\"%s\",\"inputBytesPerElement\":32,\"outputBytesPerElement\":20,"
            "\"descriptorBytes\":144,\"modes\":[\"serve\",\"exec-once\"],"
            "\"executionModes\":[\"fused-common-spine\",\"literal-reversible-network\"]}\n",
            SERVICE_PROTOCOL_V2, json_escape(prop.name).c_str());
        return 0;
    }

    if (serve_mode || exec_once_mode) {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            std::printf("{\"ok\":false,\"op\":\"exec\",\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"errorCode\":\"NO_CUDA_DEVICE\",\"message\":\"No CUDA device detected\"}\n",
                        SERVICE_PROTOCOL_V2);
            return 2;
        }
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        CudaPersistentService svc;
        svc.init(prop.name);

        if (exec_once_mode) {
            if (!crt_steps_valid || !moduli_valid || !shifts_valid) {
                std::printf("{\"ok\":false,\"op\":\"exec\",\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"errorCode\":\"INVALID_INPUT\",\"message\":\"Invalid --crt-steps, --crt-moduli, or --raw-shifts\"}\n",
                            SERVICE_PROTOCOL_V2);
                return 1;
            }
            CudaExecRequest req;
            req.n_elements = n_elements;
            req.execution_mode = exec_mode_str;
            req.retain_geometry = retain_geom;
            req.materialize_swirl = mat_swirl;
            req.use_vessel = srv_use_vessel;
            req.audit_a10 = srv_audit_a10;
            req.odd_stride = odd_stride;
            req.fib_ticks = fib_ticks;
            req.crt_L = crt_L;
            req.crt_Kr = crt_Kr;
            req.crt_Kphi = crt_Kphi;
            req.raw_dz = raw_dz;
            req.raw_drho = raw_drho;
            req.raw_dphi = raw_dphi;
            req.crt_steps = crt_steps;
            req.payload_seed = payload_seed;
            req.step_u = step_u;
            req.input_bin_path = input_bin_path;
            req.phase_base_bin_path = phase_base_bin_path;
            req.output_bin_path = output_bin_path;
            req.geometry_bin_path = geometry_bin_path;
            bool ok = false;
            std::string resp = svc.exec(req, ok);
            std::printf("%s\n", resp.c_str());
            return ok ? 0 : 1;
        }

        std::printf(
            "{\"status\":\"ready\",\"serviceProtocol\":\"%s\",\"abiVersion\":2,"
            "\"backend\":\"cuda\",\"gpuDevice\":\"%s\",\"compileMs\":0.0}\n",
            SERVICE_PROTOCOL_V2, json_escape(prop.name).c_str());
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::string op = json_get_str(line, "op", "exec");
            if (op == "ping") {
                std::printf("{\"ok\":true,\"op\":\"ping\",\"serviceProtocol\":\"%s\",\"abiVersion\":2,\"gpuDevice\":\"%s\"}\n",
                            SERVICE_PROTOCOL_V2, json_escape(prop.name).c_str());
                continue;
            }
            if (op == "dispose") {
                std::printf("{\"ok\":true,\"op\":\"dispose\"}\n");
                return 0;
            }
            CudaExecRequest req;
            req.request_id = json_get_str(line, "requestId", "");
            req.n_elements = json_get_u32(line, "nElements", 0u);
            req.execution_mode = json_get_str(line, "executionMode", "fused-common-spine");
            req.retain_geometry = json_get_bool(line, "retainGeometry", false);
            req.materialize_swirl = json_get_bool(line, "materializeSwirl", false);
            req.use_vessel = json_get_bool(line, "useVessel", true);
            req.audit_a10 = json_get_bool(line, "auditA10", false);
            req.odd_stride = json_get_u32(line, "oddStride", 1000001u);
            req.fib_ticks = json_get_u32(line, "fibTicks", 256u);
            req.crt_L = json_get_u32(line, "crtL", 1048571u);
            req.crt_Kr = json_get_u32(line, "crtKr", 262139u);
            req.crt_Kphi = json_get_u32(line, "crtKphi", 1048573u);
            req.raw_dz = json_get_u32(line, "rawDz", 17u);
            req.raw_drho = json_get_u32(line, "rawDrho", 29u);
            req.raw_dphi = json_get_u32(line, "rawDphi", 43u);
            std::string steps_str = json_get_str(line, "crtSteps", "1000000000000000");
            if (!parse_u64_strict(steps_str, req.crt_steps)) {
                std::printf("{\"ok\":false,\"op\":\"exec\",\"requestId\":\"%s\",\"errorCode\":\"INVALID_CRT_STEPS\",\"message\":\"Invalid uint64 crtSteps\"}\n",
                            json_escape(req.request_id).c_str());
                continue;
            }
            req.payload_seed = json_get_u32(line, "payloadSeed", 0x20261130u);
            req.step_u = json_get_u32(line, "stepU", 1u);
            req.input_bin_path = json_get_str(line, "inputBinPath", "");
            req.phase_base_bin_path = json_get_str(line, "phaseBaseBinPath", "");
            req.output_bin_path = json_get_str(line, "outputBinPath", "");
            req.geometry_bin_path = json_get_str(line, "geometryBinPath", "");
            bool ok = false;
            std::string resp = svc.exec(req, ok);
            std::printf("%s\n", resp.c_str());
        }
        return 0;
    }

    if (!coordinated) {
        std::printf("{\"ok\":false,\"gpuExecuted\":false,\"reason\":\"Pass --confirm-gpu-coordinated after supervisor coordinates GPU availability\"}\n");
        return 0;
    }

    n_elements = (n_elements + 31u) & ~31u;
    if ((odd_stride & 1u) == 0u || !stacked_crt_moduli_coprime(crt_L, crt_Kr, crt_Kphi)) {
        std::fprintf(stderr, "Fail-closed commutation rejection: stride=%u moduli=(%u,%u,%u)\n",
                     odd_stride, crt_L, crt_Kr, crt_Kphi);
        return 1;
    }

    int dev_count = 0;
    check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count <= 0) {
        std::printf("{\"ok\":false,\"gpuExecuted\":false,\"reason\":\"No CUDA device detected\"}\n");
        return 2;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");

    StackedRuntimeDesc h_desc{};
    h_desc.n_elements = n_elements;
    h_desc.word_groups_32 = n_elements / 32u;
    h_desc.odd_stride = odd_stride;
    h_desc.fib_ticks = fib_ticks;
    const uint32_t s_mod = odd_stride & STACKED_MASK_20;
    const uint32_t inv7 = stacked_modinv_20(7u);
    h_desc.enc_mul = (7u * stacked_modinv_20(s_mod)) & STACKED_MASK_20;
    h_desc.dec_mul = (s_mod * inv7) & STACKED_MASK_20;
    const uint32_t neg_s = (0u - s_mod) & STACKED_MASK_20;
    h_desc.inv_enc_mul = (7u * stacked_modinv_20(neg_s)) & STACKED_MASK_20;
    h_desc.inv_dec_mul = (neg_s * inv7) & STACKED_MASK_20;
    h_desc.crt_L = crt_L;
    h_desc.crt_Kr = crt_Kr;
    h_desc.crt_Kphi = crt_Kphi;
    h_desc.crt_steps = static_cast<uint32_t>(crt_steps & 0xFFFFFFFFull);
    h_desc.crt_steps_hi = static_cast<uint32_t>(crt_steps >> 32u);
    h_desc.raw_dz = raw_dz; h_desc.raw_drho = raw_drho; h_desc.raw_dphi = raw_dphi;
    h_desc.eff_dz   = static_cast<uint32_t>(((crt_steps % crt_L) * (h_desc.raw_dz % crt_L)) % crt_L);
    h_desc.eff_drho = static_cast<uint32_t>(((crt_steps % crt_Kr) * (h_desc.raw_drho % crt_Kr)) % crt_Kr);
    h_desc.eff_dphi = static_cast<uint32_t>(((crt_steps % crt_Kphi) * (h_desc.raw_dphi % crt_Kphi)) % crt_Kphi);
    h_desc.eff_dsec = use_vessel ? static_cast<uint32_t>(((crt_steps % 12ull) * 5ull) % 12ull) : 0u;
    h_desc.payload_seed = payload_seed;
    h_desc.step_u = step_u;
    h_desc.flags = (retain_geom ? STACKED_FLAG_RETAIN_GEOMETRY : 0u) |
                   (use_vessel ? STACKED_FLAG_USE_VESSEL : 0u);
    h_desc.eligibility_ok = 1u;
    h_desc.cos_phi_ac = 0.8660254f;
    h_desc.eps_radial_mag = 0.015f;
    h_desc.alpha_z_curv = 0.12f;
    h_desc.eps_axial_shift = 0.002f;
    FibMat2Mod256 fm = aq_fib_mat_pow_mod256(fib_ticks);
    h_desc.fib_m00 = fm.m00; h_desc.fib_m01 = fm.m01; h_desc.fib_m10 = fm.m10; h_desc.fib_m11 = fm.m11;
    h_desc.rv32_sentinel = 0x51A7F00Du;

    std::vector<uint32_t> h_payload = stacked_full_payload(
        n_elements, payload_seed, crt_L, crt_Kr, crt_Kphi, use_vessel
    );
    std::vector<uint32_t> h_pbu(n_elements);
    for (uint32_t i = 0; i < n_elements; ++i) {
        h_pbu[i] = i * 2654435761u + 28633115u;
    }
    float h_vx[12], h_vy[12];
    for (int v = 0; v < 12; ++v) {
        float ang = static_cast<float>(v) * (6.28318530717958647692f / 12.0f);
        h_vx[v] = 8.40f * std::cos(ang);
        h_vy[v] = 8.40f * std::sin(ang);
    }

    auto t_alloc0 = std::chrono::steady_clock::now();
    StackedRuntimeDesc* d_desc = nullptr;
    uint32_t *d_payload = nullptr, *d_fib = nullptr, *d_pbu = nullptr, *d_m1 = nullptr;
    float *d_vx = nullptr, *d_vy = nullptr, *d_coords = nullptr;
    StackedElementOutput *d_out_aq = nullptr, *d_out_nat_alg = nullptr, *d_out_nat_bs = nullptr;
    StackedAuditCounters *d_audit_aq = nullptr, *d_audit_nat = nullptr;

    const size_t payload_bytes = h_payload.size() * sizeof(uint32_t);
    const size_t fib_bytes = literal ? static_cast<size_t>(n_elements) * sizeof(uint32_t) : sizeof(uint32_t);
    const size_t coords_bytes = retain_geom ? static_cast<size_t>(n_elements) * 6u * sizeof(float) : 6u * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(n_elements) * sizeof(StackedElementOutput);

    check_cuda(cudaMalloc(&d_desc, sizeof(StackedRuntimeDesc)), "d_desc");
    check_cuda(cudaMalloc(&d_payload, payload_bytes), "d_payload");
    check_cuda(cudaMalloc(&d_fib, fib_bytes), "d_fib");
    check_cuda(cudaMalloc(&d_pbu, n_elements * sizeof(uint32_t)), "d_pbu");
    check_cuda(cudaMalloc(&d_m1, sizeof(uint32_t)), "d_m1");
    check_cuda(cudaMalloc(&d_vx, 12 * sizeof(float)), "d_vx");
    check_cuda(cudaMalloc(&d_vy, 12 * sizeof(float)), "d_vy");
    check_cuda(cudaMalloc(&d_coords, coords_bytes), "d_coords");
    check_cuda(cudaMalloc(&d_out_aq, out_bytes), "d_out_aq");
    check_cuda(cudaMalloc(&d_out_nat_alg, out_bytes), "d_out_nat_alg");
    check_cuda(cudaMalloc(&d_out_nat_bs, out_bytes), "d_out_nat_bs");
    check_cuda(cudaMalloc(&d_audit_aq, sizeof(StackedAuditCounters)), "d_audit_aq");
    check_cuda(cudaMalloc(&d_audit_nat, sizeof(StackedAuditCounters)), "d_audit_nat");
    double alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_alloc0).count();

    auto t_h2d0 = std::chrono::steady_clock::now();
    check_cuda(cudaMemcpy(d_desc, &h_desc, sizeof(StackedRuntimeDesc), cudaMemcpyHostToDevice), "h2d desc");
    check_cuda(cudaMemcpy(d_payload, h_payload.data(), payload_bytes, cudaMemcpyHostToDevice), "h2d payload");
    check_cuda(cudaMemcpy(d_pbu, h_pbu.data(), n_elements * sizeof(uint32_t), cudaMemcpyHostToDevice), "h2d pbu");
    check_cuda(cudaMemcpy(d_vx, h_vx, 12 * sizeof(float), cudaMemcpyHostToDevice), "h2d vx");
    check_cuda(cudaMemcpy(d_vy, h_vy, 12 * sizeof(float), cudaMemcpyHostToDevice), "h2d vy");
    check_cuda(cudaMemset(d_audit_aq, 0, sizeof(StackedAuditCounters)), "zero audit aq");
    check_cuda(cudaMemset(d_audit_nat, 0, sizeof(StackedAuditCounters)), "zero audit nat");
    double h2d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    auto time_aquarius = [&]() -> float {
        check_cuda(cudaMemset(d_audit_aq, 0, sizeof(StackedAuditCounters)), "reset audit");
        check_cuda(cudaEventRecord(ev0), "rec0");
        if (literal) {
            stacked_cuda_stage1_fib200_lut3<<<(h_desc.word_groups_32 + 255u) / 256u, 256u>>>(d_desc, d_payload, d_fib);
            stacked_cuda_stage234_aquarius<<<(n_elements + 255u) / 256u, 256u>>>(
                d_desc, d_vx, d_vy, d_payload, d_fib, d_pbu, d_m1, d_coords, d_out_aq, d_audit_aq);
        } else {
            stacked_cuda_aquarius_fused_highline<<<(n_elements + 255u) / 256u, 256u>>>(
                d_desc, d_vx, d_vy, d_payload, d_pbu, d_coords, d_out_aq, d_audit_aq);
        }
        check_cuda(cudaEventRecord(ev1), "rec1");
        check_cuda(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return ms;
    };
    auto time_nat_alg = [&]() -> float {
        check_cuda(cudaEventRecord(ev0), "rec0");
        stacked_cuda_native_algebraic<<<(n_elements + 255u) / 256u, 256u>>>(d_desc, d_payload, d_out_nat_alg, d_audit_nat);
        check_cuda(cudaEventRecord(ev1), "rec1");
        check_cuda(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return ms;
    };
    auto time_nat_bs = [&]() -> float {
        check_cuda(cudaEventRecord(ev0), "rec0");
        stacked_cuda_native_bitsliced<<<(h_desc.word_groups_32 + 255u) / 256u, 256u>>>(d_desc, d_payload, d_out_nat_bs);
        check_cuda(cudaEventRecord(ev1), "rec1");
        check_cuda(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return ms;
    };

    float aq_cold_ms = time_aquarius();
    float nat_alg_cold_ms = time_nat_alg();
    float nat_bs_cold_ms = time_nat_bs();
    (void)nat_alg_cold_ms;
    (void)nat_bs_cold_ms;
    float aq_warm_sum = 0.0f, nat_alg_warm_sum = 0.0f, nat_bs_warm_sum = 0.0f;
    for (uint32_t it = 0; it < warm_iters; ++it) {
        aq_warm_sum += time_aquarius();
        nat_alg_warm_sum += time_nat_alg();
        nat_bs_warm_sum += time_nat_bs();
    }

    std::vector<StackedElementOutput> h_aq(n_elements), h_alg(n_elements), h_bs(n_elements);
    StackedAuditCounters h_audit{};
    auto t_d2h0 = std::chrono::steady_clock::now();
    check_cuda(cudaMemcpy(h_aq.data(), d_out_aq, out_bytes, cudaMemcpyDeviceToHost), "d2h aq");
    check_cuda(cudaMemcpy(h_alg.data(), d_out_nat_alg, out_bytes, cudaMemcpyDeviceToHost), "d2h alg");
    check_cuda(cudaMemcpy(h_bs.data(), d_out_nat_bs, out_bytes, cudaMemcpyDeviceToHost), "d2h bs");
    check_cuda(cudaMemcpy(&h_audit, d_audit_aq, sizeof(StackedAuditCounters), cudaMemcpyDeviceToHost), "d2h audit");
    double d2h_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d2h0).count();

    uint32_t mismatches_alg = 0u, mismatches_bs = 0u, independent_oracle_errors = 0u;
    uint32_t o_a0 = 1u, o_b0 = 0u, o_a1 = 0u, o_b1 = 1u;
    for (uint32_t j = 0; j < (fib_ticks % 384u); ++j) {
        uint32_t t0 = (o_a0 + o_b0) & 255u; o_a0 = o_b0; o_b0 = t0;
        uint32_t t1 = (o_a1 + o_b1) & 255u; o_a1 = o_b1; o_b1 = t1;
    }
    for (uint32_t i = 0; i < n_elements; ++i) {
        if (std::memcmp(&h_aq[i], &h_alg[i], sizeof(StackedElementOutput)) != 0) ++mismatches_alg;
        if (std::memcmp(&h_aq[i], &h_bs[i], sizeof(StackedElementOutput)) != 0) ++mismatches_bs;
        const uint32_t* in = &h_payload[n_elements + static_cast<size_t>(i) * 7u];
        uint64_t packed = static_cast<uint64_t>(in[0]) | (static_cast<uint64_t>(in[1]) << 32u);
        uint32_t init_w = h_payload[i] ^ payload_seed;
        uint32_t aa = init_w & 255u, bb = (init_w >> 8u) & 255u;
        uint32_t fab = ((o_a0 * aa + o_a1 * bb) & 255u) | (((o_b0 * aa + o_b1 * bb) & 255u) << 8u);
        uint32_t z = (static_cast<uint32_t>(packed & 0xFFFFFull) + fab + h_desc.eff_dz) % crt_L;
        uint32_t rho = (static_cast<uint32_t>((packed >> 20u) & 0x3FFFFull) + fab + h_desc.eff_drho) % crt_Kr;
        uint32_t phi = (static_cast<uint32_t>((packed >> 38u) & 0xFFFFFull) + fab + h_desc.eff_dphi) % crt_Kphi;
        uint32_t sec = use_vessel ? ((static_cast<uint32_t>((packed >> 58u) & 15u) + h_desc.eff_dsec) % 12u) : 0u;
        uint32_t g = (phi ^ (rho << 5u) ^ (z << 10u) ^ fab) & STACKED_MASK_20;
        uint32_t g_out = stacked_gray_word_20((stacked_gray_rank_20(g) + odd_stride) & STACKED_MASK_20);
        uint32_t got_z = h_aq[i].disc_z_sec_fib & 0xFFFFFu;
        uint32_t got_sec = (h_aq[i].disc_z_sec_fib >> 20u) & 15u;
        uint32_t got_rho = h_aq[i].disc_rho_phi & 0x3FFFFu;
        uint32_t got_phi = (h_aq[i].disc_rho_phi >> 18u) | ((h_aq[i].disc_phi_hi_phase & 63u) << 14u);
        uint32_t got_phase = (h_aq[i].disc_phi_hi_phase >> 6u) & 0xFFFu;
        uint32_t got_fib = (h_aq[i].gray_and_fib >> 20u) | (((h_aq[i].disc_z_sec_fib >> 24u) & 15u) << 12u);
        if (got_z != z || got_rho != rho || got_phi != phi || got_sec != sec || got_fib != fab ||
            (h_aq[i].gray_and_fib & STACKED_MASK_20) != g_out ||
            got_phase != stacked_phase_reference(in + 2u, g_out, z, rho)) {
            ++independent_oracle_errors;
        }
    }
    uint64_t digest = stacked_digest_outputs(h_aq.data(), n_elements);
    const bool all_ok =
        mismatches_alg == 0u && mismatches_bs == 0u && independent_oracle_errors == 0u &&
        h_audit.disc_roundtrip_errors == 0u && h_audit.m1_inverse_errors == 0u &&
        h_audit.crt_inverse_errors == 0u && h_audit.bennett_uncompute_errors == 0u;

    std::printf(
        "{\"schema\":\"aquarius.stacked-capacity-022.cuda-hardware.v2\",\"abiVersion\":2,"
        "\"descriptorBytes\":%zu,\"inputBytesPerElement\":32,\"outputBytesPerElement\":%zu,"
        "\"independentPhaseChannels\":12,\"crtDepth\":%llu,"
        "\"executionMode\":\"%s\",\"guestExecutionSource\":\"host-encoded-descriptor\","
        "\"rv32GuestExecutedOnGpu\":false,\"gpuExecuted\":true,\"allPassed\":%s,\"device\":\"%s\","
        "\"nElements\":%u,\"oddStride\":%u,\"fibTicks\":%u,\"retainGeometry\":%s,\"useVessel\":%s,"
        "\"allocMs\":%.4f,\"h2dMs\":%.4f,\"d2hMs\":%.4f,"
        "\"aquariusColdKernelMs\":%.4f,\"aquariusWarmKernelMs\":%.4f,"
        "\"nativeAlgebraicWarmKernelMs\":%.4f,\"nativeBitslicedWarmKernelMs\":%.4f,"
        "\"mismatchesVsNativeAlgebraic\":%u,\"mismatchesVsNativeBitsliced\":%u,"
        "\"independentFullStateErrors\":%u,\"discRoundtripErrors\":%u,\"m1InverseErrors\":%u,"
        "\"crtInverseErrors\":%u,\"bennettUncomputeErrors\":%u,"
        "\"outputDigest64\":\"%016llx\",\"energyJoules\":null,\"unrelatedRatiosMultiplied\":false}\n",
        sizeof(StackedRuntimeDesc), sizeof(StackedElementOutput),
        static_cast<unsigned long long>(crt_steps),
        literal ? "literal-reversible-network" : "fused-common-spine",
        all_ok ? "true" : "false", prop.name,
        n_elements, odd_stride, fib_ticks,
        retain_geom ? "true" : "false", use_vessel ? "true" : "false",
        alloc_ms, h2d_ms, d2h_ms,
        aq_cold_ms, aq_warm_sum / static_cast<float>(warm_iters),
        nat_alg_warm_sum / static_cast<float>(warm_iters),
        nat_bs_warm_sum / static_cast<float>(warm_iters),
        mismatches_alg, mismatches_bs, independent_oracle_errors,
        h_audit.disc_roundtrip_errors, h_audit.m1_inverse_errors,
        h_audit.crt_inverse_errors, h_audit.bennett_uncompute_errors,
        static_cast<unsigned long long>(digest));

    cudaFree(d_desc); cudaFree(d_payload); cudaFree(d_fib); cudaFree(d_pbu); cudaFree(d_m1);
    cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_coords);
    cudaFree(d_out_aq); cudaFree(d_out_nat_alg); cudaFree(d_out_nat_bs);
    cudaFree(d_audit_aq); cudaFree(d_audit_nat);
    return all_ok ? 0 : 1;
}
