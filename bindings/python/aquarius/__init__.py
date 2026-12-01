"""Aquarius Native Computational Expansion Python SDK (`S07` / `S12`).

Binds directly to `libaquarius.dylib` (macOS arm64 Metal) or `libaquarius.so`
(Linux NVIDIA CUDA + explicit CPU v2 reference) via Python's built-in `ctypes`,
requiring zero third-party packages while supporting NumPy buffers automatically
when NumPy is present.
"""

from __future__ import annotations

import ctypes
import os
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

BACKEND_AUTO = 0
BACKEND_METAL = 1
BACKEND_CUDA = 2
BACKEND_CPU_REFERENCE = 3

MODE_FUSED_COMMON_SPINE = 0
MODE_LITERAL_REVERSIBLE_NETWORK = 1


class _ConfigC(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int32),
        ("allow_fallback", ctypes.c_int32),
        ("runtime_dir", ctypes.c_char_p),
        ("service_bin_path", ctypes.c_char_p),
    ]


class _DeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("resolved_backend", ctypes.c_int32),
        ("gpu_available", ctypes.c_int32),
        ("midpoint_elements", ctypes.c_uint32),
        ("plateau_elements", ctypes.c_uint32),
        ("backend_name", ctypes.c_char * 64),
        ("device_name", ctypes.c_char * 128),
        ("service_protocol", ctypes.c_char * 64),
    ]


class _StackedJobV2C(ctypes.Structure):
    _fields_ = [
        ("n_elements", ctypes.c_uint32),
        ("execution_mode", ctypes.c_int32),
        ("odd_stride", ctypes.c_uint32),
        ("fib_ticks", ctypes.c_uint32),
        ("crt_L", ctypes.c_uint32),
        ("crt_Kr", ctypes.c_uint32),
        ("crt_Kphi", ctypes.c_uint32),
        ("raw_dz", ctypes.c_uint32),
        ("raw_drho", ctypes.c_uint32),
        ("raw_dphi", ctypes.c_uint32),
        ("crt_steps", ctypes.c_uint64),
        ("payload_seed", ctypes.c_uint32),
        ("step_u", ctypes.c_uint32),
        ("use_vessel", ctypes.c_int32),
        ("retain_geometry", ctypes.c_int32),
        ("materialize_swirl", ctypes.c_int32),
        ("audit_a10", ctypes.c_int32),
    ]


class _ExecStatsV2C(ctypes.Structure):
    _fields_ = [
        ("output_digest64", ctypes.c_uint64),
        ("resident_bytes", ctypes.c_uint64),
        ("stacked_gpu_ms", ctypes.c_double),
        ("rv32_stage0_ms", ctypes.c_double),
        ("wall_ms", ctypes.c_double),
        ("gpu_executed", ctypes.c_int32),
        ("rv32_stage0_executed", ctypes.c_int32),
        ("audit_errors", ctypes.c_uint32),
        ("resolved_backend", ctypes.c_char * 64),
        ("device_name", ctypes.c_char * 128),
    ]


@dataclass(frozen=True)
class AquariusExecutionStats:
    output_digest64: str
    resident_bytes: int
    stacked_gpu_ms: float
    rv32_stage0_ms: float
    wall_ms: float
    gpu_executed: bool
    rv32_stage0_executed: bool
    audit_errors: int
    resolved_backend: str
    device_name: str


def _find_shared_library(explicit_path: Optional[str] = None) -> str:
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_name = f"libaquarius.{ext}"
    cands = []
    if explicit_path:
        cands.append(Path(explicit_path))
    if os.environ.get("AQUARIUS_LIB_PATH"):
        cands.append(Path(os.environ["AQUARIUS_LIB_PATH"]))
    here = Path(__file__).resolve().parent
    cands.extend([
        here / lib_name,
        here.parent.parent / "lib" / lib_name,
        here.parent.parent.parent / "lib" / lib_name,
        Path.home() / ".local/lib" / lib_name,
        Path.home() / ".local/share/aquarius/current/lib" / lib_name,
        Path.home() / ".local/aquarius/current/lib" / lib_name,
    ])
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(f"Could not locate {lib_name}; checked {[str(c) for c in cands]}")


def _load_lib(explicit_path: Optional[str] = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_shared_library(explicit_path))
    lib.aquarius_abi_version.restype = ctypes.c_uint32
    lib.aquarius_version_string.restype = ctypes.c_char_p
    lib.aquarius_default_job_v2.argtypes = [ctypes.POINTER(_StackedJobV2C), ctypes.c_uint32]
    lib.aquarius_build_seeded_payload_v2.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.aquarius_engine_create.argtypes = [ctypes.POINTER(_ConfigC), ctypes.c_char_p, ctypes.c_size_t]
    lib.aquarius_engine_create.restype = ctypes.c_void_p
    lib.aquarius_engine_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DeviceInfoC)]
    lib.aquarius_engine_info.restype = ctypes.c_int32
    lib.aquarius_submit_stacked_v2.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_StackedJobV2C),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_ExecStatsV2C), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.aquarius_submit_stacked_v2.restype = ctypes.c_int32
    lib.aquarius_accelerate_modular_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(_ExecStatsV2C), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.aquarius_accelerate_modular_batch.restype = ctypes.c_int32
    lib.aquarius_engine_destroy.argtypes = [ctypes.c_void_p]
    return lib


class AquariusEngine:
    """Native host-integrated Aquarius execution client (`S07`)."""

    def __init__(
        self,
        backend: str = "auto",
        allow_fallback: Optional[bool] = None,
        runtime_dir: Optional[str] = None,
        service_bin_path: Optional[str] = None,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        bmap = {
            "auto": BACKEND_AUTO,
            "metal": BACKEND_METAL,
            "cuda": BACKEND_CUDA,
            "cpu-reference": BACKEND_CPU_REFERENCE,
            "cpu": BACKEND_CPU_REFERENCE,
        }
        if backend not in bmap:
            raise ValueError(f"Unsupported backend {backend!r}")
        bcode = bmap[backend]
        fb = (backend in ("auto", "cpu-reference", "cpu")) if allow_fallback is None else bool(allow_fallback)
        self._rt_bytes = runtime_dir.encode("utf-8") if runtime_dir else None
        self._bin_bytes = service_bin_path.encode("utf-8") if service_bin_path else None
        cfg = _ConfigC(
            backend=bcode,
            allow_fallback=1 if fb else 0,
            runtime_dir=self._rt_bytes,
            service_bin_path=self._bin_bytes,
        )
        err = ctypes.create_string_buffer(512)
        self._handle = self._lib.aquarius_engine_create(ctypes.byref(cfg), err, len(err))
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or "aquarius_engine_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.aquarius_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "AquariusEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def info(self) -> dict:
        inf = _DeviceInfoC()
        rc = self._lib.aquarius_engine_info(self._handle, ctypes.byref(inf))
        if rc != 0:
            raise RuntimeError(f"aquarius_engine_info failed ({rc})")
        return {
            "abiVersion": int(inf.abi_version),
            "gpuAvailable": bool(inf.gpu_available),
            "midpointElements": int(inf.midpoint_elements),
            "plateauElements": int(inf.plateau_elements),
            "backendName": inf.backend_name.decode("utf-8"),
            "deviceName": inf.device_name.decode("utf-8"),
            "serviceProtocol": inf.service_protocol.decode("utf-8"),
        }

    def build_seeded_payload(
        self,
        n_elements: int,
        payload_seed: int = 0x20261130,
        crt_moduli: Tuple[int, int, int] = (1048571, 262139, 1048573),
        use_vessel: bool = True,
    ) -> array:
        buf = (ctypes.c_uint32 * (n_elements * 8))()
        self._lib.aquarius_build_seeded_payload_v2(
            n_elements, payload_seed, crt_moduli[0], crt_moduli[1], crt_moduli[2],
            1 if use_vessel else 0, buf,
        )
        out = array("I")
        out.frombytes(bytes(buf))
        return out

    def submit_stacked_v2(
        self,
        n_elements: int,
        packed_input_u32: Sequence[int] | bytes | bytearray | memoryview,
        *,
        execution_mode: str = "fused-common-spine",
        odd_stride: int = 1000001,
        fib_ticks: int = 256,
        crt_moduli: Tuple[int, int, int] = (1048571, 262139, 1048573),
        raw_shifts: Tuple[int, int, int] = (17, 29, 43),
        crt_steps: int = 1_000_000_000_000_000,
        payload_seed: int = 0x20261130,
        step_u: int = 1,
        use_vessel: bool = True,
    ) -> Tuple[array, AquariusExecutionStats]:
        job = _StackedJobV2C()
        self._lib.aquarius_default_job_v2(ctypes.byref(job), n_elements)
        job.execution_mode = (
            MODE_LITERAL_REVERSIBLE_NETWORK if execution_mode == "literal-reversible-network" else MODE_FUSED_COMMON_SPINE
        )
        job.odd_stride = odd_stride
        job.fib_ticks = fib_ticks
        job.crt_L, job.crt_Kr, job.crt_Kphi = crt_moduli
        job.raw_dz, job.raw_drho, job.raw_dphi = raw_shifts
        job.crt_steps = crt_steps
        job.payload_seed = payload_seed
        job.step_u = step_u
        job.use_vessel = 1 if use_vessel else 0

        in_arr = (ctypes.c_uint32 * (n_elements * 8))()
        mv = memoryview(packed_input_u32) if isinstance(packed_input_u32, (bytes, bytearray, memoryview, array)) else None
        if mv is not None:
            raw = mv.tobytes()
            if len(raw) != n_elements * 32:
                raise ValueError(f"Expected {n_elements * 32} input bytes, got {len(raw)}")
            ctypes.memmove(in_arr, raw, len(raw))
        else:
            if len(packed_input_u32) != n_elements * 8:
                raise ValueError(f"Expected {n_elements * 8} uint32 words")
            for idx, val in enumerate(packed_input_u32):
                in_arr[idx] = val & 0xFFFFFFFF

        out_arr = (ctypes.c_uint32 * (n_elements * 5))()
        stats = _ExecStatsV2C()
        err = ctypes.create_string_buffer(512)
        rc = self._lib.aquarius_submit_stacked_v2(
            self._handle, ctypes.byref(job), in_arr, None, out_arr, None, ctypes.byref(stats), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"submit failed ({rc})")

        out_py = array("I")
        out_py.frombytes(bytes(out_arr))
        return out_py, self._wrap_stats(stats)

    def accelerate_modular_batch(
        self,
        initial_words: Sequence[int],
        packed_disc_states: Sequence[int],
        *,
        fib_ticks: int = 256,
        crt_steps: int = 1_000_000_000_000_000,
        odd_stride: int = 1000001,
    ) -> dict:
        count = len(initial_words)
        if len(packed_disc_states) != count:
            raise ValueError("initial_words and packed_disc_states must have identical length")
        in_w = (ctypes.c_uint32 * count)(*(w & 0xFFFFFFFF for w in initial_words))
        in_d = (ctypes.c_uint64 * count)(*(d & 0xFFFFFFFFFFFFFFFF for d in packed_disc_states))
        out_fib = (ctypes.c_uint16 * count)()
        out_disc = (ctypes.c_uint64 * count)()
        out_gray = (ctypes.c_uint32 * count)()
        out_ph = (ctypes.c_uint16 * count)()
        stats = _ExecStatsV2C()
        err = ctypes.create_string_buffer(512)
        rc = self._lib.aquarius_accelerate_modular_batch(
            self._handle, count, in_w, in_d, None,
            fib_ticks, crt_steps, odd_stride,
            out_fib, out_disc, out_gray, out_ph,
            ctypes.byref(stats), err, len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or f"accelerate_modular_batch failed ({rc})")
        return {
            "count": count,
            "fib_ab": list(out_fib),
            "packed_disc": list(out_disc),
            "gray20": list(out_gray),
            "phase12": list(out_ph),
            "stats": self._wrap_stats(stats),
        }

    @staticmethod
    def _wrap_stats(s: _ExecStatsV2C) -> AquariusExecutionStats:
        return AquariusExecutionStats(
            output_digest64=f"{int(s.output_digest64):016x}",
            resident_bytes=int(s.resident_bytes),
            stacked_gpu_ms=float(s.stacked_gpu_ms),
            rv32_stage0_ms=float(s.rv32_stage0_ms),
            wall_ms=float(s.wall_ms),
            gpu_executed=bool(s.gpu_executed),
            rv32_stage0_executed=bool(s.rv32_stage0_executed),
            audit_errors=int(s.audit_errors),
            resolved_backend=s.resolved_backend.decode("utf-8"),
            device_name=s.device_name.decode("utf-8"),
        )
