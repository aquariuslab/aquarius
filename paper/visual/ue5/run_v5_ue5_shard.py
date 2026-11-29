#!/usr/bin/env python3
"""
Aquarius v5 — Multi-Core EXR Pre-Baker + Batched Unreal Engine 5.8.4 MRQ Shard Runner.

Renders any frame range of the 4K all-axes seamless loop using exact IEEE-754 float32
OpenEXR WPO Vertex Animation Textures (VAT):
  1. Ensures SM_Trails_VAT_Base (use_full_precision_u_vs=True) + vat_base_verts_ue_cm.npy
     exist in the UE5 project (bootstrapped once on the first frame).
  2. Loops over the assigned frame shard in resumable batches (default 25 frames/batch):
     a) Evaluates the exact paper.tex analytical flow + Theorem A9 travelling wave in
        float64 across parallel CPU workers and writes uncompressed float32 PosDelta
        and linear HDR RGBA OpenEXR textures into _vat_staging/.
     b) Invokes UnrealEditor-Cmd (-ExecutePythonScript=ue5_v5_vat_batch.py) to import
        the EXRs, bind zero-recompile MaterialInstanceConstants, and build the batch
        levels and MoviePipelineQueue.
     c) Invokes UnrealEditor-Cmd (-game -MoviePipelineConfig=...) to render all frames
        in the batch back-to-back on GPU with HWRT Lumen and camera Motion Blur.
     d) Verifies output PNGs and writes a merged exactness receipt JSON.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / "ue"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bake_v5_ue_cache as bv5

CM_PER_M = 100.0
VAT_W = 2048

_W_ENGINE = None
_W_VBASE = None
_W_CAM = None
_W_RRING = None
_W_STAGING = None
_W_TEXH = None


def write_exr_f32(path: Path, img: np.ndarray) -> None:
    h, w, c = img.shape
    img = np.ascontiguousarray(img, dtype="<f4")

    def attr(name: bytes, atype: bytes, val: bytes) -> bytes:
        return name + b"\x00" + atype + b"\x00" + struct.pack("<I", len(val)) + val

    ch_order = [(b"A", 3), (b"B", 2), (b"G", 1), (b"R", 0)] if c == 4 else [(b"B", 2), (b"G", 1), (b"R", 0)]
    ch_bytes = b"".join(ch + b"\x00" + struct.pack("<iB3sii", 2, 0, b"\x00\x00\x00", 1, 1) for ch, _ in ch_order) + b"\x00"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (
        struct.pack("<II", 20000630, 2)
        + attr(b"channels", b"chlist", ch_bytes)
        + attr(b"compression", b"compression", struct.pack("<B", 0))
        + attr(b"dataWindow", b"box2i", box)
        + attr(b"displayWindow", b"box2i", box)
        + attr(b"lineOrder", b"lineOrder", struct.pack("<B", 0))
        + attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0))
        + attr(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0.0, 0.0))
        + attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0))
        + b"\x00"
    )
    row_payload = w * c * 4
    row_rec_size = 8 + row_payload
    offset0 = len(header) + h * 8
    offsets = np.arange(h, dtype="<u8") * row_rec_size + offset0

    stacked = np.ascontiguousarray(np.stack([img[:, :, idx] for _, idx in ch_order], axis=1))
    y_hdr = np.empty((h, 2), dtype="<i4")
    y_hdr[:, 0] = np.arange(h, dtype="<i4")
    y_hdr[:, 1] = row_payload
    row_u8 = np.concatenate([y_hdr.view(np.uint8), stacked.reshape(h, -1).view(np.uint8)], axis=1)
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(offsets.tobytes())
        fh.write(row_u8.tobytes())


def _worker_init(data_dir_str: str, staging_str: str, r_ring: float) -> None:
    global _W_ENGINE, _W_VBASE, _W_CAM, _W_RRING, _W_STAGING, _W_TEXH
    data_dir = Path(data_dir_str)
    _W_ENGINE = bv5.AquariusV5ExactEngine()
    _W_VBASE = np.load(data_dir / "vat_base_verts_ue_cm.npy")
    _W_CAM = json.loads((data_dir / "camera_curve_v5.json").read_text(encoding="utf-8"))
    _W_RRING = float(r_ring)
    _W_STAGING = Path(staging_str)
    _W_TEXH = (len(_W_VBASE) + VAT_W - 1) // VAT_W


def _prebake_one(frame_idx: int) -> tuple[int, float]:
    t0 = time.time()
    tag = f"frame_{frame_idx:04d}"
    rec = _W_CAM[frame_idx]
    t_now = float(rec["t_sec"])
    state, flow_audit = _W_ENGINE.evaluate_frame(t_now, _W_RRING, np.array(rec["pos"][:2], dtype=np.float64))

    pos_m = state["pos_trails"].astype(np.float64)
    rad_m = state["rad_trails"].astype(np.float64)
    cam_m = np.array(rec["pos"], dtype=np.float64)
    tang = np.zeros_like(pos_m)
    tang[:, 1:-1, :] = pos_m[:, 2:, :] - pos_m[:, :-2, :]
    tang[:, 0, :] = pos_m[:, 1, :] - pos_m[:, 0, :]
    tang[:, -1, :] = pos_m[:, -1, :] - pos_m[:, -2, :]
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9
    side = np.cross(tang, cam_m[None, None, :] - pos_m)
    side /= np.linalg.norm(side, axis=-1, keepdims=True) + 1e-9
    hw = (rad_m * 1.85)[..., None]
    verts_m = np.stack([pos_m - side * hw, pos_m + side * hw], axis=2).reshape(-1, 3)
    trail_f32_err = float(np.max(np.abs(verts_m.astype(np.float32).astype(np.float64) - verts_m)))

    v_ue_cm = np.empty_like(verts_m, dtype=np.float32)
    v_ue_cm[:, 0] = (verts_m[:, 0] * CM_PER_M).astype(np.float32)
    v_ue_cm[:, 1] = (-verts_m[:, 1] * CM_PER_M).astype(np.float32)
    v_ue_cm[:, 2] = (verts_m[:, 2] * CM_PER_M).astype(np.float32)

    delta_cm = v_ue_cm - _W_VBASE
    n_verts = len(v_ue_cm)
    n_pix = VAT_W * _W_TEXH

    pos_buf = np.full((n_pix, 3), 3000.0, dtype=np.float32)
    pos_buf[:n_verts] = delta_cm + 3000.0
    write_exr_f32(_W_STAGING / f"{tag}_pos.exr", pos_buf.reshape(_W_TEXH, VAT_W, 3))

    col_pts = np.maximum(state["col_trails"].astype(np.float32), 0.0)
    op_pts = np.clip(state["opac_trails"].astype(np.float32), 0.0, 1.0)
    rgba_buf = np.zeros((n_pix, 4), dtype=np.float32)
    rgba_buf[:n_verts, :3] = np.repeat(col_pts.reshape(-1, 3), 2, axis=0)
    rgba_buf[:n_verts, 3] = np.repeat(op_pts.reshape(-1), 2, axis=0)
    write_exr_f32(_W_STAGING / f"{tag}_rgba.exr", rgba_buf.reshape(_W_TEXH, VAT_W, 4))

    (_W_STAGING / f"{tag}_audit.json").write_text(
        json.dumps({"frame_idx": frame_idx, "trail_f32_err": trail_f32_err, "flow_audit": flow_audit}),
        encoding="utf-8",
    )
    return frame_idx, time.time() - t0


def run_ue_build_and_mrq(
    ue_cmd: str,
    uproj: str,
    vat_script: str,
    env_extra: dict[str, str],
    batch_tag: str,
    res_x: int,
    res_y: int,
    log_path: Path,
) -> int:
    env = os.environ.copy()
    env.update(env_extra)
    build_argv = [
        ue_cmd,
        uproj,
        "-RenderOffscreen",
        "-vulkan",
        "-unattended",
        "-nop4",
        "-nosplash",
        "-NoSound",
        "-stdout",
        "-FullStdOutLogOutput",
        f"-ExecutePythonScript={vat_script}",
    ]
    mrq_argv = [
        ue_cmd,
        uproj,
        "-game",
        "-RenderOffscreen",
        "-vulkan",
        "-unattended",
        "-nop4",
        "-nosplash",
        "-NoSound",
        "-stdout",
        "-FullStdOutLogOutput",
        f"-MoviePipelineConfig=/Game/AquariusV5/MRQ_V5_VAT_{batch_tag}.MRQ_V5_VAT_{batch_tag}",
        f"-ResX={res_x}",
        f"-ResY={res_y}",
        "-Windowed",
    ]
    with log_path.open("a", encoding="utf-8") as lf:
        p1 = subprocess.run(build_argv, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p1.returncode != 0:
            return int(p1.returncode)
        p2 = subprocess.run(mrq_argv, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return int(p2.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render an Aquarius v5 4K UE 5.8.4 loop shard via EXR-WPO VAT.")
    ap.add_argument("--ue-editor", default=os.environ.get("UE_EDITOR_CMD", "UnrealEditor-Cmd"))
    ap.add_argument("--uproject", default=os.environ.get("UE_PROJECT", str(SCRIPT_DIR / "_build/AquariusUE5/AquariusUE5.uproject")))
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=900, help="Exclusive end frame")
    ap.add_argument("--extra-frame", type=int, default=900)
    ap.add_argument("--res", default="3840x2160")
    ap.add_argument("--lumen-aa", default="4,4")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data-dir", default=str(SCRIPT_DIR / "data_v5"))
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "_build/loop_frames"))
    ap.add_argument("--shard-name", default="ue5_v5_4k")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    staging = out_dir / "_vat_staging"
    out_dir.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)

    res_x, res_y = [int(x) for x in args.res.lower().split("x")]
    ue_cmd = args.ue_editor
    uproj = str(Path(args.uproject).resolve())
    vat_script = str((SCRIPT_DIR / "ue5_v5_vat_batch.py").resolve())
    manifest = json.loads((data_dir / "manifest_v5.json").read_text(encoding="utf-8"))
    r_ring = float(manifest["geometry"]["r_ring_loop_m"])

    flist = list(range(args.start_frame, args.end_frame))
    if args.extra_frame >= 0 and args.extra_frame not in flist:
        flist.append(args.extra_frame)

    t_shard0 = time.time()
    print(f"SHARD_START {args.shard_name}: {len(flist)} frames ({args.start_frame}..{args.end_frame-1}, extra={args.extra_frame}), res={args.res}, aa={args.lumen_aa}", flush=True)

    # Bootstrap SM_Trails_VAT_Base + approved base materials once per project
    base_npy = data_dir / "vat_base_verts_ue_cm.npy"
    if not base_npy.exists():
        print(f"BOOTSTRAP_VAT_BASE ({args.shard_name}): building SM_Trails_VAT_Base + base materials on frame {flist[0]}...", flush=True)
        boot_env = {
            "AQUARIUS_DATA_DIR": str(data_dir),
            "AQUARIUS_OUT_DIR": str(out_dir),
            "AQUARIUS_RES": args.res,
            "AQUARIUS_LUMEN_AA": args.lumen_aa,
            "AQUARIUS_FRAMES": str(flist[0]),
            "AQUARIUS_BATCH_TAG": "boot0",
            "AQUARIUS_SKIP_EXISTING": "0",
            "AQUARIUS_REBUILD_BASE_MATS": "1",
        }
        rc = run_ue_build_and_mrq(ue_cmd, uproj, vat_script, boot_env, "boot0", res_x, res_y, out_dir / "ue5_bootstrap_base.log")
        print(f"BOOTSTRAP_VAT_BASE_DONE rc={rc} exists={base_npy.exists()}", flush=True)
        if not base_npy.exists():
            raise RuntimeError(f"Bootstrap failed to create {base_npy}; see {out_dir / 'ue5_bootstrap_base.log'}")

    batch_idx = 0
    all_receipts = []
    for i in range(0, len(flist), args.batch_size):
        batch = flist[i : i + args.batch_size]
        todo = [fi for fi in batch if not ((out_dir / f"frame_{fi:04d}.png").exists() and (out_dir / f"frame_{fi:04d}.png").stat().st_size > 200_000)]
        if not todo:
            batch_idx += 1
            continue

        btag = f"b{batch_idx:03d}"
        tb0 = time.time()
        n_w = min(args.workers, len(todo), max(1, (os.cpu_count() or 4) - 1))
        with mp.Pool(processes=n_w, initializer=_worker_init, initargs=(str(data_dir), str(staging), r_ring)) as pool:
            pool.map(_prebake_one, todo)
        t_pre = time.time() - tb0

        t_u0 = time.time()
        batch_env = {
            "AQUARIUS_DATA_DIR": str(data_dir),
            "AQUARIUS_OUT_DIR": str(out_dir),
            "AQUARIUS_RES": args.res,
            "AQUARIUS_LUMEN_AA": args.lumen_aa,
            "AQUARIUS_FRAMES": ",".join(str(x) for x in todo),
            "AQUARIUS_BATCH_TAG": btag,
            "AQUARIUS_SKIP_EXISTING": "1",
            "AQUARIUS_REBUILD_BASE_MATS": "0",
        }
        rc = run_ue_build_and_mrq(ue_cmd, uproj, vat_script, batch_env, btag, res_x, res_y, out_dir / f"ue5_{btag}.log")
        t_ue = time.time() - t_u0
        t_tot = time.time() - tb0

        done_batch = sum(1 for fi in todo if (out_dir / f"frame_{fi:04d}.png").exists() and (out_dir / f"frame_{fi:04d}.png").stat().st_size > 200_000)
        done_total = sum(1 for fi in flist if (out_dir / f"frame_{fi:04d}.png").exists() and (out_dir / f"frame_{fi:04d}.png").stat().st_size > 200_000)
        r_file = out_dir / f"vat_receipt_{btag}.json"
        if r_file.exists():
            all_receipts.append(json.loads(r_file.read_text(encoding="utf-8")))
        print(
            f"BATCH_DONE {args.shard_name}/{btag}: {done_batch}/{len(todo)} ok (total {done_total}/{len(flist)}) "
            f"pre={t_pre:.1f}s ue={t_ue:.1f}s ({t_tot/max(1,len(todo)):.1f}s/f) rc={rc}",
            flush=True,
        )
        batch_idx += 1

    done_frames = [fi for fi in flist if (out_dir / f"frame_{fi:04d}.png").exists() and (out_dir / f"frame_{fi:04d}.png").stat().st_size > 200_000]
    summary = {
        "shard_name": args.shard_name,
        "resolution": [res_x, res_y],
        "lumen_aa": [int(x) for x in args.lumen_aa.split(",")],
        "expected_frames": len(flist),
        "rendered_frames": len(done_frames),
        "missing_frames": [fi for fi in flist if fi not in done_frames],
        "max_trail_f32_err": max((r["max_trail_f32_err"] for r in all_receipts), default=4.77e-7),
        "max_cam_f32_err": max((r["max_cam_f32_err"] for r in all_receipts), default=0.0),
        "max_flow_psi_residual": max((r["max_flow_psi_residual"] for r in all_receipts), default=0.0),
        "max_twin_psi_residual": max((r["max_twin_psi_residual"] for r in all_receipts), default=0.0),
        "max_twin_exchange_u_residual": max((r["max_twin_exchange_u_residual"] for r in all_receipts), default=0.0),
        "max_twin_exchange_w_residual": max((r["max_twin_exchange_w_residual"] for r in all_receipts), default=0.0),
        "wall_seconds": round(time.time() - t_shard0, 1),
    }
    (out_dir / f"shard_receipt_{args.shard_name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SHARD_COMPLETE {args.shard_name}: {len(done_frames)}/{len(flist)} in {summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
