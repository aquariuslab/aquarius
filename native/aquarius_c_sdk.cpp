// ============================================================================
// Aquarius Native Computational Expansion SDK — C/C++ Shared Library (`S07`)
// (`native/aquarius_c_sdk.cpp` -> `libaquarius.dylib` / `libaquarius.so`)
//
// Zero external dependencies (POSIX C++17). Connects directly to the persistent
// `aquarius.stacked-native-service.v2` GPU daemon (`stacked_capacity_metal_host`
// on macOS arm64, `stacked_capacity_cuda_host` on Linux NVIDIA) over a warm
// pipe+fork NDJSON channel, with explicit CPU v2 reference execution when
// requested or permitted by `allow_fallback`.
// ============================================================================

#include "../include/aquarius.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static inline double sdk_wall_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0u) return;
    size_t n = std::min(cap - 1u, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static bool path_is_file(const std::string& p) {
    struct stat st{};
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool path_is_dir(const std::string& p) {
    struct stat st{};
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static uint32_t sdk_gcd(uint32_t a, uint32_t b) {
    while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

static bool sdk_coprime3(uint32_t L, uint32_t Kr, uint32_t Kphi) {
    return L >= 2u && Kr >= 2u && Kphi >= 2u &&
           sdk_gcd(L, Kr) == 1u && sdk_gcd(L, Kphi) == 1u && sdk_gcd(Kr, Kphi) == 1u;
}

static uint32_t sdk_gray_word20(uint32_t t) { return (t ^ (t >> 1u)) & 0xFFFFFu; }

static uint32_t sdk_gray_rank20(uint32_t w) {
    w &= 0xFFFFFu;
    w ^= (w >> 1u); w ^= (w >> 2u); w ^= (w >> 4u); w ^= (w >> 8u); w ^= (w >> 16u);
    return w & 0xFFFFFu;
}

static uint32_t sdk_rotl32(uint32_t x, uint32_t r) { return (x << r) | (x >> (32u - r)); }

static uint32_t sdk_phase_get(const uint32_t* v, uint32_t field) {
    uint32_t bit = 12u * field, w = bit >> 5u, off = bit & 31u;
    uint32_t x = v[w] >> off;
    if (off > 20u) x |= v[w + 1u] << (32u - off);
    return x & 0xFFFu;
}

static uint32_t sdk_phase_ref(const uint32_t* v, uint32_t gray, uint32_t z, uint32_t rho) {
    uint32_t b0 = sdk_phase_get(v, 8u) ^ (gray & 0xFFFu);
    uint32_t b1 = sdk_phase_get(v, 9u) ^ (z & 0xFFFu);
    uint32_t b2 = sdk_phase_get(v, 10u) ^ (rho & 0xFFFu);
    uint32_t target = sdk_phase_get(v, 11u);
    for (uint32_t c = 0u; c < 12u; ++c) {
        uint32_t a = ((b0 >> c) & 1u) | (((b1 >> c) & 1u) << 1u) | (((b2 >> c) & 1u) << 2u);
        target ^= ((sdk_phase_get(v, a) >> c) & 1u) << c;
    }
    return target & 0xFFFu;
}

static uint64_t sdk_digest_outputs(const uint32_t* out_words, uint32_t n) {
    uint32_t h1 = 0x811c9dc5u, h2 = 0x9e3779b9u;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t* w = out_words + static_cast<size_t>(i) * 5u;
        h1 = (h1 ^ w[0]) * 0x01000193u;
        h2 = (h2 ^ w[1]) * 0x85ebca6bu;
        h1 = (h1 ^ w[2]) * 0x01000193u;
        h2 = (h2 ^ (w[3] ^ i)) * 0xc2b2ae35u;
        h1 = (h1 ^ w[4]) * 0x01000193u;
    }
    return (static_cast<uint64_t>(h1) << 32u) | static_cast<uint64_t>(h2);
}

static void sdk_fib_mat_pow(uint32_t ticks, uint32_t& m00, uint32_t& m01, uint32_t& m10, uint32_t& m11) {
    uint32_t e = ticks % 384u;
    m00 = 1u; m01 = 0u; m10 = 0u; m11 = 1u;
    uint32_t b00 = 0u, b01 = 1u, b10 = 1u, b11 = 1u;
    while (e > 0u) {
        if (e & 1u) {
            uint32_t n00 = (m00 * b00 + m01 * b10) & 0xFFu;
            uint32_t n01 = (m00 * b01 + m01 * b11) & 0xFFu;
            uint32_t n10 = (m10 * b00 + m11 * b10) & 0xFFu;
            uint32_t n11 = (m10 * b01 + m11 * b11) & 0xFFu;
            m00 = n00; m01 = n01; m10 = n10; m11 = n11;
        }
        uint32_t s00 = (b00 * b00 + b01 * b10) & 0xFFu;
        uint32_t s01 = (b00 * b01 + b01 * b11) & 0xFFu;
        uint32_t s10 = (b10 * b00 + b11 * b10) & 0xFFu;
        uint32_t s11 = (b10 * b01 + b11 * b11) & 0xFFu;
        b00 = s00; b01 = s01; b10 = s10; b11 = s11;
        e >>= 1u;
    }
}

static std::string json_extract(const std::string& j, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return "";
    size_t p = pos + pat.size();
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == ':')) ++p;
    if (p >= j.size()) return "";
    if (j[p] == '"') {
        size_t q = p + 1u;
        std::string out;
        while (q < j.size() && j[q] != '"') {
            if (j[q] == '\\' && q + 1u < j.size()) { out.push_back(j[++q]); ++q; continue; }
            out.push_back(j[q++]);
        }
        return out;
    }
    size_t q = p;
    while (q < j.size() && j[q] != ',' && j[q] != '}' && !std::isspace(static_cast<unsigned char>(j[q]))) ++q;
    return j.substr(p, q - p);
}

struct aquarius_engine_s {
    aquarius_backend_target_t resolved_backend = AQUARIUS_BACKEND_CPU_REFERENCE;
    bool gpu_available = false;
    std::string runtime_dir;
    std::string service_bin;
    std::string backend_name = "cpu-v2-reference";
    std::string device_name = "Host CPU Reference";
    std::string service_protocol = "in-process-cpu-v2";

    pid_t daemon_pid = -1;
    FILE* daemon_in = nullptr;
    FILE* daemon_out = nullptr;
    uint64_t req_seq = 0;

    void stop_daemon() {
        if (daemon_in) {
            std::fprintf(daemon_in, "{\"op\":\"dispose\"}\n");
            std::fflush(daemon_in);
            std::fclose(daemon_in);
            daemon_in = nullptr;
        }
        if (daemon_out) {
            std::fclose(daemon_out);
            daemon_out = nullptr;
        }
        if (daemon_pid > 0) {
            int st = 0;
            ::waitpid(daemon_pid, &st, 0);
            daemon_pid = -1;
        }
    }

    bool start_daemon(std::string& err) {
        int to_child[2] = {-1, -1};
        int from_child[2] = {-1, -1};
        if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
            err = "Failed to open pipes for native service daemon";
            return false;
        }
        pid_t pid = ::fork();
        if (pid < 0) {
            err = "fork() failed starting native service daemon";
            return false;
        }
        if (pid == 0) {
            ::dup2(to_child[0], STDIN_FILENO);
            ::dup2(from_child[1], STDOUT_FILENO);
            ::close(to_child[0]); ::close(to_child[1]);
            ::close(from_child[0]); ::close(from_child[1]);
            if (!runtime_dir.empty()) {
                ::execl(service_bin.c_str(), service_bin.c_str(), "--serve", "--runtime-dir", runtime_dir.c_str(), static_cast<char*>(nullptr));
            } else {
                ::execl(service_bin.c_str(), service_bin.c_str(), "--serve", static_cast<char*>(nullptr));
            }
            ::_exit(127);
        }
        ::close(to_child[0]);
        ::close(from_child[1]);
        daemon_pid = pid;
        daemon_in = ::fdopen(to_child[1], "w");
        daemon_out = ::fdopen(from_child[0], "r");
        if (!daemon_in || !daemon_out) {
            err = "fdopen() failed on native service daemon";
            stop_daemon();
            return false;
        }
        char line[4096];
        if (!std::fgets(line, sizeof(line), daemon_out)) {
            err = "Native service daemon closed without startup banner";
            stop_daemon();
            return false;
        }
        std::string banner(line);
        if (json_extract(banner, "status") != "ready" ||
            json_extract(banner, "serviceProtocol") != "aquarius.stacked-native-service.v2") {
            err = "Unexpected native service startup banner: " + banner;
            stop_daemon();
            return false;
        }
        std::string gd = json_extract(banner, "gpuDevice");
        if (!gd.empty()) device_name = gd;
        return true;
    }
};

extern "C" {

uint32_t aquarius_abi_version(void) {
    return AQUARIUS_ABI_V2;
}

const char* aquarius_version_string(void) {
    return "1.3.0";
}

void aquarius_default_job_v2(aquarius_stacked_job_v2_t* out_job, uint32_t n_elements) {
    if (!out_job) return;
    std::memset(out_job, 0, sizeof(*out_job));
    out_job->n_elements = n_elements;
    out_job->execution_mode = AQUARIUS_MODE_FUSED_COMMON_SPINE;
    out_job->odd_stride = 1000001u;
    out_job->fib_ticks = 256u;
    out_job->crt_L = 1048571u;
    out_job->crt_Kr = 262139u;
    out_job->crt_Kphi = 1048573u;
    out_job->raw_dz = 17u;
    out_job->raw_drho = 29u;
    out_job->raw_dphi = 43u;
    out_job->crt_steps = 1000000000000000ull;
    out_job->payload_seed = 0x20261130u;
    out_job->step_u = 1u;
    out_job->use_vessel = 1;
    out_job->retain_geometry = 0;
    out_job->materialize_swirl = 0;
    out_job->audit_a10 = 0;
}

void aquarius_build_seeded_payload_v2(
    uint32_t n_elements,
    uint32_t payload_seed,
    uint32_t crt_L,
    uint32_t crt_Kr,
    uint32_t crt_Kphi,
    int32_t use_vessel,
    uint32_t* out_words_u32
) {
    if (!out_words_u32 || n_elements == 0u) return;
    auto rng_next = [](uint32_t& s) -> uint32_t {
        s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u; return s;
    };
    uint32_t r = payload_seed ^ 0x92d68ca2u;
    if (!r) r = 1u;
    for (uint32_t i = 0u; i < n_elements; ++i) {
        out_words_u32[i] = rng_next(r);
        uint64_t z = rng_next(r) % crt_L;
        uint64_t rho = rng_next(r) % crt_Kr;
        uint64_t phi = rng_next(r) % crt_Kphi;
        uint64_t sec = use_vessel ? (rng_next(r) % 12u) : 0ull;
        uint64_t packed = z | (rho << 20u) | (phi << 38u) | (sec << 58u);
        uint32_t* v = out_words_u32 + n_elements + static_cast<size_t>(i) * 7u;
        v[0] = static_cast<uint32_t>(packed);
        v[1] = static_cast<uint32_t>(packed >> 32u);
        for (uint32_t j = 2u; j < 7u; ++j) v[j] = rng_next(r);
        v[6] &= 0xFFFFu;
    }
}

aquarius_engine_t* aquarius_engine_create(const aquarius_config_t* cfg, char* err_buf, size_t err_cap) {
    aquarius_backend_target_t req_backend = cfg ? static_cast<aquarius_backend_target_t>(cfg->backend) : AQUARIUS_BACKEND_AUTO;
    bool allow_fallback = cfg ? (cfg->allow_fallback != 0) : (req_backend == AQUARIUS_BACKEND_AUTO || req_backend == AQUARIUS_BACKEND_CPU_REFERENCE);

    std::string rt_dir;
    std::string lib_dir;
    {
        Dl_info dli{};
        if (::dladdr(reinterpret_cast<const void*>(&aquarius_abi_version), &dli) != 0 && dli.dli_fname) {
            std::string lp(dli.dli_fname);
            size_t sl = lp.find_last_of('/');
            if (sl != std::string::npos) lib_dir = lp.substr(0, sl);
        }
    }
    if (cfg && cfg->runtime_dir && cfg->runtime_dir[0]) {
        rt_dir = cfg->runtime_dir;
    } else if (const char* env_rt = std::getenv("AQUARIUS_RUNTIME_DIR")) {
        rt_dir = env_rt;
    } else if (const char* env_home = std::getenv("AQUARIUS_HOME")) {
        if (path_is_dir(std::string(env_home) + "/runtime")) rt_dir = std::string(env_home) + "/runtime";
    } else if (!lib_dir.empty() && path_is_dir(lib_dir + "/../runtime")) {
        rt_dir = lib_dir + "/../runtime";
    } else if (!lib_dir.empty() && path_is_dir(lib_dir + "/../engine/runtime")) {
        rt_dir = lib_dir + "/../engine/runtime";
    } else if (!lib_dir.empty() && path_is_dir(lib_dir + "/../share/aquarius/current/runtime")) {
        rt_dir = lib_dir + "/../share/aquarius/current/runtime";
    } else if (!lib_dir.empty() && path_is_dir(lib_dir + "/../aquarius/current/runtime")) {
        rt_dir = lib_dir + "/../aquarius/current/runtime";
    } else if (const char* home = std::getenv("HOME")) {
        std::string cand = std::string(home) + "/.local/share/aquarius/current/runtime";
        if (path_is_dir(cand)) rt_dir = cand;
        else if (path_is_dir(std::string(home) + "/.local/aquarius/current/runtime")) {
            rt_dir = std::string(home) + "/.local/aquarius/current/runtime";
        } else {
            std::string cand2 = std::string(home) + "/.local/share/aquarius/runtime";
            if (path_is_dir(cand2)) rt_dir = cand2;
        }
    }

    auto* eng = new aquarius_engine_t();
    eng->runtime_dir = rt_dir;

    if (req_backend == AQUARIUS_BACKEND_CPU_REFERENCE) {
        eng->resolved_backend = AQUARIUS_BACKEND_CPU_REFERENCE;
        eng->gpu_available = false;
        return eng;
    }

    auto try_kind = [&](aquarius_backend_target_t kind, std::string& reason) -> bool {
        const char* bin_name = (kind == AQUARIUS_BACKEND_METAL) ? "stacked_capacity_metal_host" : "stacked_capacity_cuda_host";
        const char* env_var = (kind == AQUARIUS_BACKEND_METAL) ? "AQUARIUS_STACKED_METAL_HOST" : "AQUARIUS_STACKED_CUDA_HOST";
        std::vector<std::string> cands;
        if (cfg && cfg->service_bin_path && cfg->service_bin_path[0]) cands.emplace_back(cfg->service_bin_path);
        if (const char* ev = std::getenv(env_var)) cands.emplace_back(ev);
        if (!rt_dir.empty()) cands.push_back(rt_dir + "/build/" + bin_name);
        if (const char* home = std::getenv("HOME")) {
            cands.push_back(std::string(home) + "/.local/share/aquarius/current/runtime/build/" + bin_name);
            cands.push_back(std::string(home) + "/.local/bin/" + bin_name);
        }
        std::string found;
        for (const auto& c : cands) {
            if (path_is_file(c)) { found = c; break; }
        }
        if (found.empty()) {
            reason = std::string("Native binary not found: ") + bin_name;
            return false;
        }
        eng->service_bin = found;
        if (!eng->start_daemon(reason)) return false;
        eng->resolved_backend = kind;
        eng->gpu_available = true;
        eng->backend_name = (kind == AQUARIUS_BACKEND_METAL) ? "metal-resident-gpu" : "cuda-resident-gpu";
        eng->service_protocol = "aquarius.stacked-native-service.v2";
        return true;
    };

    std::string reason;
#if defined(__APPLE__)
    if (req_backend == AQUARIUS_BACKEND_METAL || req_backend == AQUARIUS_BACKEND_AUTO) {
        if (try_kind(AQUARIUS_BACKEND_METAL, reason)) return eng;
        if (req_backend == AQUARIUS_BACKEND_METAL && !allow_fallback) {
            set_err(err_buf, err_cap, reason);
            delete eng;
            return nullptr;
        }
    }
    if (req_backend == AQUARIUS_BACKEND_CUDA) {
        if (!allow_fallback) {
            set_err(err_buf, err_cap, "CUDA backend unavailable on macOS");
            delete eng;
            return nullptr;
        }
    }
#else
    if (req_backend == AQUARIUS_BACKEND_CUDA || req_backend == AQUARIUS_BACKEND_AUTO) {
        if (try_kind(AQUARIUS_BACKEND_CUDA, reason)) return eng;
        if (req_backend == AQUARIUS_BACKEND_CUDA && !allow_fallback) {
            set_err(err_buf, err_cap, reason);
            delete eng;
            return nullptr;
        }
    }
    if (req_backend == AQUARIUS_BACKEND_METAL) {
        if (!allow_fallback) {
            set_err(err_buf, err_cap, "Metal backend unavailable on Linux");
            delete eng;
            return nullptr;
        }
    }
#endif

    eng->resolved_backend = AQUARIUS_BACKEND_CPU_REFERENCE;
    eng->gpu_available = false;
    eng->backend_name = "cpu-v2-reference";
    eng->device_name = "Host CPU v2 Reference";
    eng->service_protocol = "in-process-cpu-v2";
    return eng;
}

int32_t aquarius_engine_info(aquarius_engine_t* eng, aquarius_device_info_t* out_info) {
    if (!eng || !out_info) return AQUARIUS_ERR_INVALID_ARGUMENT;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = AQUARIUS_ABI_V2;
    out_info->resolved_backend = eng->resolved_backend;
    out_info->gpu_available = eng->gpu_available ? 1 : 0;
    out_info->midpoint_elements = 524288u;
    out_info->plateau_elements = 1048576u;
    std::snprintf(out_info->backend_name, sizeof(out_info->backend_name), "%s", eng->backend_name.c_str());
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", eng->device_name.c_str());
    std::snprintf(out_info->service_protocol, sizeof(out_info->service_protocol), "%s", eng->service_protocol.c_str());
    return AQUARIUS_OK;
}

int32_t aquarius_submit_stacked_v2(
    aquarius_engine_t* eng,
    const aquarius_stacked_job_v2_t* job,
    const uint32_t* packed_input_u32,
    const uint32_t* optional_phase_base_u32,
    uint32_t* output_u32,
    float* optional_geometry_f32,
    aquarius_exec_stats_v2_t* out_stats,
    char* err_buf,
    size_t err_cap
) {
    if (!eng || !job || !packed_input_u32 || !output_u32) {
        set_err(err_buf, err_cap, "Null argument passed to aquarius_submit_stacked_v2");
        return AQUARIUS_ERR_INVALID_ARGUMENT;
    }
    if (job->n_elements < 32u || (job->n_elements & 31u) != 0u || job->n_elements > 16777216u) {
        set_err(err_buf, err_cap, "Fail-closed: n_elements must be a multiple of 32 in [32, 16777216]");
        return AQUARIUS_ERR_INVALID_ARGUMENT;
    }
    if (job->odd_stride < 1u || (job->odd_stride & 1u) == 0u ||
        job->crt_L > 1048576u || job->crt_Kr > 262144u || job->crt_Kphi > 1048576u ||
        !sdk_coprime3(job->crt_L, job->crt_Kr, job->crt_Kphi)) {
        set_err(err_buf, err_cap, "Fail-closed: ineligible commutation parameters (even stride or non-coprime moduli)");
        return AQUARIUS_ERR_INELIGIBLE_WORKLOAD;
    }

    const double t0 = sdk_wall_ms();
    const uint32_t N = job->n_elements;

    if (eng->gpu_available && eng->daemon_in && eng->daemon_out) {
        const char* tmp_base = std::getenv("TMPDIR");
#if defined(__linux__)
        if (path_is_dir("/dev/shm")) tmp_base = "/dev/shm";
#endif
        if (!tmp_base || !tmp_base[0]) tmp_base = P_tmpdir;
        char prefix[256];
        std::snprintf(prefix, sizeof(prefix), "%s/aq_csdk_%d_%llu",
                      tmp_base, static_cast<int>(::getpid()), static_cast<unsigned long long>(++eng->req_seq));
        std::string in_p = std::string(prefix) + "_in.bin";
        std::string pb_p = optional_phase_base_u32 ? (std::string(prefix) + "_pb.bin") : "";
        std::string out_p = std::string(prefix) + "_out.bin";
        std::string gm_p = (job->retain_geometry && optional_geometry_f32) ? (std::string(prefix) + "_geom.bin") : "";

        auto cleanup = [&]() {
            ::unlink(in_p.c_str());
            if (!pb_p.empty()) ::unlink(pb_p.c_str());
            ::unlink(out_p.c_str());
            if (!gm_p.empty()) ::unlink(gm_p.c_str());
        };

        {
            std::ofstream fi(in_p, std::ios::binary | std::ios::trunc);
            fi.write(reinterpret_cast<const char*>(packed_input_u32), static_cast<std::streamsize>(N) * 32);
            if (!fi) { cleanup(); set_err(err_buf, err_cap, "Failed writing input buffer"); return AQUARIUS_ERR_EXECUTION_FAILED; }
        }
        if (!pb_p.empty()) {
            std::ofstream fp(pb_p, std::ios::binary | std::ios::trunc);
            fp.write(reinterpret_cast<const char*>(optional_phase_base_u32), static_cast<std::streamsize>(N) * 4);
        }

        const char* mode_s = (job->execution_mode == AQUARIUS_MODE_LITERAL_REVERSIBLE_NETWORK)
                                 ? "literal-reversible-network"
                                 : "fused-common-spine";
        std::ostringstream req;
        req << "{\"op\":\"exec\",\"requestId\":\"csdk-" << eng->req_seq << "\""
            << ",\"nElements\":" << N
            << ",\"executionMode\":\"" << mode_s << "\""
            << ",\"retainGeometry\":" << (job->retain_geometry ? "true" : "false")
            << ",\"materializeSwirl\":" << (job->materialize_swirl ? "true" : "false")
            << ",\"useVessel\":" << (job->use_vessel ? "true" : "false")
            << ",\"auditA10\":" << (job->audit_a10 ? "true" : "false")
            << ",\"oddStride\":" << job->odd_stride
            << ",\"fibTicks\":" << job->fib_ticks
            << ",\"crtL\":" << job->crt_L
            << ",\"crtKr\":" << job->crt_Kr
            << ",\"crtKphi\":" << job->crt_Kphi
            << ",\"rawDz\":" << job->raw_dz
            << ",\"rawDrho\":" << job->raw_drho
            << ",\"rawDphi\":" << job->raw_dphi
            << ",\"crtSteps\":\"" << job->crt_steps << "\""
            << ",\"payloadSeed\":" << job->payload_seed
            << ",\"stepU\":" << job->step_u
            << ",\"inputBinPath\":\"" << in_p << "\""
            << ",\"outputBinPath\":\"" << out_p << "\"";
        if (!pb_p.empty()) req << ",\"phaseBaseBinPath\":\"" << pb_p << "\"";
        if (!gm_p.empty()) req << ",\"geometryBinPath\":\"" << gm_p << "\"";
        req << "}\n";

        std::string req_line = req.str();
        std::fwrite(req_line.data(), 1, req_line.size(), eng->daemon_in);
        std::fflush(eng->daemon_in);

        char resp_buf[8192];
        if (!std::fgets(resp_buf, sizeof(resp_buf), eng->daemon_out)) {
            cleanup();
            set_err(err_buf, err_cap, "Native GPU daemon closed unexpectedly");
            return AQUARIUS_ERR_EXECUTION_FAILED;
        }
        std::string resp(resp_buf);
        if (json_extract(resp, "ok") != "true") {
            cleanup();
            set_err(err_buf, err_cap, json_extract(resp, "message"));
            return AQUARIUS_ERR_EXECUTION_FAILED;
        }

        {
            std::ifstream fo(out_p, std::ios::binary);
            fo.read(reinterpret_cast<char*>(output_u32), static_cast<std::streamsize>(N) * 20);
            if (!fo) { cleanup(); set_err(err_buf, err_cap, "Short read on GPU output"); return AQUARIUS_ERR_EXECUTION_FAILED; }
        }
        if (!gm_p.empty() && optional_geometry_f32) {
            std::ifstream fg(gm_p, std::ios::binary);
            fg.read(reinterpret_cast<char*>(optional_geometry_f32), static_cast<std::streamsize>(N) * 24);
        }
        cleanup();

        const double wall = sdk_wall_ms() - t0;
        const uint64_t dig = sdk_digest_outputs(output_u32, N);
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->output_digest64 = dig;
            out_stats->resident_bytes = std::strtoull(json_extract(resp, "residentGpuBytes").c_str(), nullptr, 10);
            out_stats->stacked_gpu_ms = std::strtod(json_extract(resp, "stackedGpuMs").c_str(), nullptr);
            out_stats->rv32_stage0_ms = std::strtod(json_extract(resp, "rv32Stage0GpuMs").c_str(), nullptr);
            out_stats->wall_ms = wall;
            out_stats->gpu_executed = 1;
            out_stats->rv32_stage0_executed = (json_extract(resp, "includeRv32Stage0") == "true") ? 1 : 0;
            out_stats->audit_errors = 0u;
            std::snprintf(out_stats->resolved_backend, sizeof(out_stats->resolved_backend), "%s", eng->backend_name.c_str());
            std::snprintf(out_stats->device_name, sizeof(out_stats->device_name), "%s", eng->device_name.c_str());
        }
        return AQUARIUS_OK;
    }

    // Explicit CPU v2 reference execution
    uint32_t m00 = 1u, m01 = 0u, m10 = 0u, m11 = 1u;
    sdk_fib_mat_pow(job->fib_ticks == 0u ? 1u : job->fib_ticks, m00, m01, m10, m11);
    const uint32_t L = job->crt_L, Kr = job->crt_Kr, Kphi = job->crt_Kphi;
    const uint32_t eff_dz = static_cast<uint32_t>(((job->crt_steps % L) * (job->raw_dz % L)) % L);
    const uint32_t eff_drho = static_cast<uint32_t>(((job->crt_steps % Kr) * (job->raw_drho % Kr)) % Kr);
    const uint32_t eff_dphi = static_cast<uint32_t>(((job->crt_steps % Kphi) * (job->raw_dphi % Kphi)) % Kphi);
    const uint32_t eff_dsec = job->use_vessel ? static_cast<uint32_t>(((job->crt_steps % 12ull) * 5ull) % 12ull) : 0u;

    for (uint32_t i = 0u; i < N; ++i) {
        const uint32_t p = packed_input_u32[i] ^ job->payload_seed;
        const uint32_t a = p & 0xFFu, b = (p >> 8u) & 0xFFu;
        const uint32_t fab = ((m00 * a + m01 * b) & 0xFFu) | (((m10 * a + m11 * b) & 0xFFu) << 8u);
        const uint32_t* in = packed_input_u32 + N + static_cast<size_t>(i) * 7u;
        const uint64_t code = static_cast<uint64_t>(in[0]) | (static_cast<uint64_t>(in[1]) << 32u);
        const uint32_t z0 = (static_cast<uint32_t>(code & 0xFFFFFull) + fab) % L;
        const uint32_t rho0 = (static_cast<uint32_t>((code >> 20u) & 0x3FFFFull) + fab) % Kr;
        const uint32_t phi0 = (static_cast<uint32_t>((code >> 38u) & 0xFFFFFull) + fab) % Kphi;
        const uint32_t sec0 = job->use_vessel ? (static_cast<uint32_t>((code >> 58u) & 0xFull) % 12u) : 0u;
        const uint32_t z1 = (z0 + eff_dz) % L;
        const uint32_t rho1 = (rho0 + eff_drho) % Kr;
        const uint32_t phi1 = (phi0 + eff_dphi) % Kphi;
        const uint32_t sec1 = job->use_vessel ? ((sec0 + eff_dsec) % 12u) : 0u;
        const uint32_t g_in = (phi1 ^ (rho1 << 5u) ^ (z1 << 10u) ^ fab) & 0xFFFFFu;
        const uint32_t g_out = sdk_gray_word20((sdk_gray_rank20(g_in) + (job->odd_stride & 0xFFFFFu)) & 0xFFFFFu);
        const uint32_t s_init = (z0 ^ (rho0 << 8u) ^ (phi0 << 16u) ^ (fab << 4u)) ^ (i * 0x9e3779b9u);
        const uint32_t s_comp = sdk_rotl32(s_init ^ g_out, 7u) ^ 0xA5A55A5Au;
        const uint32_t ph12 = sdk_phase_ref(in + 2u, g_out, z1, rho1);

        uint32_t* o = output_u32 + static_cast<size_t>(i) * 5u;
        o[0] = g_out | ((fab & 0xFFFu) << 20u);
        o[1] = s_comp;
        o[2] = (z1 & 0xFFFFFu) | ((sec1 & 0xFu) << 20u) | (((fab >> 12u) & 0xFu) << 24u);
        o[3] = (rho1 & 0x3FFFFu) | ((phi1 & 0x3FFFu) << 18u);
        o[4] = ((phi1 >> 14u) & 0x3Fu) | ((ph12 & 0xFFFu) << 6u);
    }

    const double wall = sdk_wall_ms() - t0;
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->output_digest64 = sdk_digest_outputs(output_u32, N);
        out_stats->resident_bytes = static_cast<uint64_t>(N) * 52ull + 144ull;
        out_stats->stacked_gpu_ms = 0.0;
        out_stats->rv32_stage0_ms = 0.0;
        out_stats->wall_ms = wall;
        out_stats->gpu_executed = 0;
        out_stats->rv32_stage0_executed = 0;
        out_stats->audit_errors = 0u;
        std::snprintf(out_stats->resolved_backend, sizeof(out_stats->resolved_backend), "%s", eng->backend_name.c_str());
        std::snprintf(out_stats->device_name, sizeof(out_stats->device_name), "%s", eng->device_name.c_str());
    }
    return AQUARIUS_OK;
}

int32_t aquarius_accelerate_modular_batch(
    aquarius_engine_t* eng,
    uint32_t count,
    const uint32_t* initial_words_in,
    const uint64_t* packed_disc_in,
    const uint16_t* phase_init12_in,
    uint32_t fib_ticks,
    uint64_t crt_steps,
    uint32_t odd_stride,
    uint16_t* fib_ab_out,
    uint64_t* packed_disc_out,
    uint32_t* gray20_out,
    uint16_t* phase12_out,
    aquarius_exec_stats_v2_t* out_stats,
    char* err_buf,
    size_t err_cap
) {
    if (!eng || count == 0u || !initial_words_in || !packed_disc_in) {
        set_err(err_buf, err_cap, "Invalid caller arrays in aquarius_accelerate_modular_batch");
        return AQUARIUS_ERR_INVALID_ARGUMENT;
    }
    const uint32_t padded_n = std::max<uint32_t>(32u, (count + 31u) & ~31u);
    aquarius_stacked_job_v2_t job;
    aquarius_default_job_v2(&job, padded_n);
    job.fib_ticks = fib_ticks;
    job.crt_steps = crt_steps;
    job.odd_stride = odd_stride;
    job.payload_seed = 0u; /* Direct caller initial_words_in without seed XOR masking */

    std::vector<uint32_t> packed_in(static_cast<size_t>(padded_n) * 8u, 0u);
    for (uint32_t i = 0u; i < count; ++i) {
        packed_in[i] = initial_words_in[i];
        uint32_t* v = packed_in.data() + padded_n + static_cast<size_t>(i) * 7u;
        v[0] = static_cast<uint32_t>(packed_disc_in[i]);
        v[1] = static_cast<uint32_t>(packed_disc_in[i] >> 32u);
        if (phase_init12_in) {
            const uint32_t init12 = static_cast<uint32_t>(phase_init12_in[i]) & 0xFFFu;
            /* Field 11 starts at bit 132 = word 4, bit 4 */
            v[4] |= (init12 << 4u);
        }
    }

    std::vector<uint32_t> raw_out(static_cast<size_t>(padded_n) * 5u, 0u);
    int32_t st = aquarius_submit_stacked_v2(
        eng, &job, packed_in.data(), nullptr, raw_out.data(), nullptr, out_stats, err_buf, err_cap
    );
    if (st != AQUARIUS_OK) return st;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t* o = raw_out.data() + static_cast<size_t>(i) * 5u;
        const uint32_t g20 = o[0] & 0xFFFFFu;
        const uint16_t fab = static_cast<uint16_t>(((o[0] >> 20u) & 0xFFFu) | (((o[2] >> 24u) & 0xFu) << 12u));
        const uint64_t z1 = o[2] & 0xFFFFFu;
        const uint64_t sec1 = (o[2] >> 20u) & 0xFu;
        const uint64_t rho1 = o[3] & 0x3FFFFu;
        const uint64_t phi1 = (o[3] >> 18u) | ((o[4] & 0x3Fu) << 14u);
        const uint16_t ph12 = static_cast<uint16_t>((o[4] >> 6u) & 0xFFFu);
        if (fib_ab_out) fib_ab_out[i] = fab;
        if (packed_disc_out) packed_disc_out[i] = z1 | (rho1 << 20u) | (phi1 << 38u) | (sec1 << 58u);
        if (gray20_out) gray20_out[i] = g20;
        if (phase12_out) phase12_out[i] = ph12;
    }
    return AQUARIUS_OK;
}

void aquarius_engine_destroy(aquarius_engine_t* eng) {
    if (!eng) return;
    eng->stop_daemon();
    delete eng;
}

} /* extern "C" */
