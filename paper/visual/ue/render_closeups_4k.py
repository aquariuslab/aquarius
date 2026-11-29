#!/usr/bin/env python3
"""Aquarius 4K Close-Up Triplet Renderer — Cycles OptiX v3 (3840 x 2705).

Renders three museum-grade 4K close-up plates of hero Aquarius in the exact
approved Cycles v3 equator-slab look (`blender_lookdev.py`):
  1. `equator` (`04-aquarius-equator.png`, MAIN PLATE, 256 samples):
     100% identical scene, lighting, glass, obsidian floor, neighboring vessels
     at the frame edges, and exact `camera_curve.json` frame 525 pose
     (`t = 17.5 s`, `101.67 mm`, `f/2.03`, `slab_weight = 1.0`) as the
     Cycles v3 equator slab reference still (`lookdev_equator_slab_1080p.png`).
  2. `pole` (`05-aquarius-pole.png`, 192 samples):
     Straight down the polar symmetry z-axis from above (`85 mm`), full circular
     `r_* = R/sqrt(2)` core ring, amber upwelling center, cobalt outer wall
     descent, crisp swirl spirals, legible glass rim and obsidian reflection.
  3. `oblique` (`06-aquarius-oblique.png`, 192 samples):
     Three-quarter view at 35.0 deg elevation (`88 mm`), nested tori reading
     in 3D depth with luminous reciprocal twin pairs crossing.

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import blender_lookdev as bl
import generate_exact_data as ged


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Render Aquarius 4K close-ups (equator, pole, oblique).")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--shots", type=str, default="equator,pole,oblique")
    ap.add_argument("--res", type=str, default="3840x2705")
    ap.add_argument("--samples-equator", type=int, default=256)
    ap.add_argument("--samples-other", type=int, default=192)
    ap.add_argument("--device", type=str, default="OPTIX", choices=["OPTIX", "CUDA", "METAL", "CPU"])
    return ap.parse_args(argv)


def set_camera_lookat(
    cam_o: bpy.types.Object,
    pos: np.ndarray,
    tgt: np.ndarray,
    lens_mm: float,
    fstop: float,
    up_ref: np.ndarray | None = None,
) -> tuple[float, float]:
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    if up_ref is None:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(fwd[2])) > 0.98:
            up_ref = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    back = -fwd

    cam_o.matrix_world = Matrix((
        (float(right[0]), float(up[0]), float(back[0]), float(pos[0])),
        (float(right[1]), float(up[1]), float(back[1]), float(pos[1])),
        (float(right[2]), float(up[2]), float(back[2]), float(pos[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_o.data.lens = float(lens_mm)
    aq_c = np.array([ged.R_RING, 0.0, 0.0], dtype=np.float64)
    focus_dist = float(np.linalg.norm(pos - aq_c))
    cam_o.data.dof.use_dof = True
    cam_o.data.dof.focus_distance = focus_dist
    cam_o.data.dof.aperture_fstop = float(fstop)
    cam_o.data.dof.aperture_blades = 9
    bpy.context.view_layer.update()

    cam_err = float(np.max(np.abs(np.array(cam_o.matrix_world.translation[:], dtype=np.float64) - pos)))
    assert cam_err < 5e-6
    return cam_err, focus_dist


def load_trails_from_state(trails_obj: bpy.types.Object, state: dict[str, np.ndarray], tag: str) -> tuple[int, int, float]:
    pos = state["pos_trails"].astype(np.float32)
    col = state["col_trails"].astype(np.float32)
    rad = state["rad_trails"].astype(np.float32)
    n_p, k_pts = pos.shape[0], pos.shape[1]

    old_hc = trails_obj.data
    old_mat = old_hc.materials[0]
    hc = bpy.data.hair_curves.new(f"Trails_{tag}")
    hc.add_curves([k_pts] * n_p)
    hc.points.foreach_set("position", pos.ravel())
    hc.points.foreach_set("radius", rad.ravel())
    rgba = np.ones((n_p * k_pts, 4), dtype=np.float32)
    rgba[:, :3] = col.reshape(-1, 3)
    col_attr = hc.attributes.new(name="col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())
    hc.materials.append(old_mat)
    trails_obj.data = hc
    bpy.data.hair_curves.remove(old_hc)

    chk = np.zeros(n_p * k_pts * 3, dtype=np.float32)
    hc.points.foreach_get("position", chk)
    pt_err = float(np.max(np.abs(chk.reshape(n_p, k_pts, 3) - pos)))
    assert pt_err < 1e-6
    return n_p, k_pts, pt_err


def build_shot_state(
    engine: ged.AquariusExactLoopEngine,
    shot_name: str,
    cam_pos: np.ndarray,
    t_sec: float,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    aq_c = np.array([ged.R_RING, 0.0, 0.0], dtype=np.float64)
    if shot_name == "equator":
        # 100% EXACT reference v3 equator slab state (t=17.5s, slab_weight=1.0)
        return engine.evaluate_trails_at_time(t_sec, slab_weight=1.0)

    state, audit = engine.evaluate_trails_at_time(t_sec, slab_weight=0.0)
    pos_t = state["pos_trails"]
    col_t = state["col_trails"]
    rad_t = state["rad_trails"]

    hero_flow = np.zeros(pos_t.shape[0], dtype=bool)
    hero_flow[: engine.n_flow] = engine.f_vessel == ged.AQUARIUS_INDEX
    hero_twins = np.zeros(pos_t.shape[0], dtype=bool)
    hero_twins[engine.n_flow :] = engine.t_vessel == ged.AQUARIUS_INDEX
    hero_all = hero_flow | hero_twins

    if shot_name == "pole":
        # Polar symmetry axis view: crisp 360-deg spiral arms, amber upwelling center,
        # deep cobalt outer descent, circular r_* core ring.
        rel_xy = pos_t[hero_all, :, :2] - aq_c[None, None, :2]
        r_norm = np.sqrt(rel_xy[..., 0] ** 2 + rel_xy[..., 1] ** 2) / ged.R_VESSEL
        z_norm = np.abs(pos_t[hero_all, :, 2]) / ged.H_VESSEL
        equator_clarity = 0.55 + 0.75 * np.exp(-((z_norm / 0.55) ** 2))
        col_t[hero_all] *= (0.78 * equator_clarity[..., None])
        outer_boost = 1.0 + 0.35 * np.clip((r_norm - 0.70) / 0.25, 0.0, 1.0)
        col_t[hero_all] *= outer_boost[..., None]
        col_t[hero_twins] *= 1.35

    elif shot_name == "oblique":
        # 35.0 deg three-quarter view: nested tori in 3D depth with reciprocal twin pairs crossing!
        view_xy = cam_pos[:2] - aq_c[:2]
        view_xy /= np.linalg.norm(view_xy) + 1e-12
        rel_xy = pos_t[hero_all, :, :2] - aq_c[None, None, :2]
        d_plane = np.abs(rel_xy[..., 0] * view_xy[0] + rel_xy[..., 1] * view_xy[1]) / ged.R_VESSEL
        in_slab = np.exp(-((d_plane / 0.22) ** 2))
        slab_mult = 0.52 + 0.48 * (0.28 + 1.85 * in_slab)
        col_t[hero_all] *= (slab_mult[..., None] * 1.05)
        # Luminous reciprocal twin pairs crossing cleanly in 3D depth
        col_t[hero_twins] *= 2.25
        rad_t[hero_twins] *= 1.35

    return state, audit


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_x, res_y = (int(x) for x in args.res.lower().split("x"))

    t_all = time.time()
    engine = ged.AquariusExactLoopEngine()
    built = bl.build_base_scene(data_dir)

    sc = bpy.context.scene
    device_name = bl.configure_cycles_device(sc, args.device, args.samples_equator)
    sc.cycles.adaptive_threshold = 0.010
    sc.cycles.transparent_max_bounces = 48
    sc.cycles.seed = 20261128 % 100000

    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = res_x, res_y, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15

    cam_o = built["cam_obj"]
    cam_curve = built["cam_curve"]
    trails_obj = built["trails_obj"]
    manifest = built["manifest"]
    aq_c = np.array([ged.R_RING, 0.0, 0.0], dtype=np.float64)

    # Save exact original KeyHighBack / light states from blender_lookdev.py so equator stays 100% untouched!
    key_obj = bpy.data.objects.get("KeyHighBack")
    spot_obj = bpy.data.objects.get("AquariusCausticKey")
    rim_n_obj = bpy.data.objects.get("CoolRimNorth")
    rim_w_obj = bpy.data.objects.get("CoolRimWest")
    orig_key_loc = key_obj.location.copy() if key_obj else None
    orig_key_rot = key_obj.rotation_euler.copy() if key_obj else None
    orig_key_eng = float(key_obj.data.energy) if key_obj else 6800.0
    orig_key_shape = key_obj.data.shape if key_obj else "DISK"
    orig_key_size = float(key_obj.data.size) if key_obj else 2.4

    # Light-linking collection of vessels only (excludes ObsidianGround) for `oblique` so
    # direct studio lights never blow out the obsidian floor behind the clear glass vessel!
    vessels_col = bpy.data.collections.new("ObliqueVesselsOnly")
    for obj in bpy.data.objects:
        if obj.name.startswith(("VesselGlass_", "VesselWater_", "StreamTorus_")):
            vessels_col.objects.link(obj)

    rec_525 = cam_curve[525]  # exact t=17.5s, 101.67mm, f/2.03, slab_weight=1.0!
    shot_specs = {
        "equator": {
            "png_name": "04-aquarius-equator.png",
            "receipt_name": "aquarius_equator_receipt.json",
            "use_curve_rec": rec_525,
            "samples": args.samples_equator,
            "t_sec": float(rec_525["t_sec"]),
            "axis_desc": "Equatorial side-on axis — exact Cycles v3 equator slab reference (t=17.5s, 101.67mm, f/2.03, slab_weight=1.0)",
        },
        "pole": {
            "png_name": "05-aquarius-pole.png",
            "receipt_name": "aquarius_pole_receipt.json",
            "pos": np.array([ged.R_RING, 0.0, 14.2], dtype=np.float64),
            "tgt": np.array([ged.R_RING, 0.0, 0.0], dtype=np.float64),
            "lens_mm": 85.0,
            "fstop": 4.0,
            "samples": args.samples_other,
            "t_sec": 17.5,
            "up_ref": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            "axis_desc": "Polar symmetry axis straight down from above (z-axis, 85mm)",
        },
        "oblique": {
            "png_name": "06-aquarius-oblique.png",
            "receipt_name": "aquarius_oblique_receipt.json",
            "pos": np.array([
                ged.R_RING + 12.6 * math.cos(math.radians(35.0)) * math.cos(math.radians(-24.0)),
                12.6 * math.cos(math.radians(35.0)) * math.sin(math.radians(-24.0)),
                12.6 * math.sin(math.radians(35.0)),
            ], dtype=np.float64),
            "tgt": np.array([ged.R_RING, 0.0, -0.08], dtype=np.float64),
            "lens_mm": 88.0,
            "fstop": 3.2,
            "samples": args.samples_other,
            "t_sec": 17.5,
            "up_ref": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "axis_desc": "Three-quarter oblique axis at 35.0 deg elevation (88mm, nested tori + reciprocal twins)",
        },
    }

    for shot in [s.strip() for s in args.shots.split(",") if s.strip()]:
        spec = shot_specs[shot]
        sc.cycles.samples = int(spec["samples"])
        t0 = time.time()

        # Shot-specific studio lighting:
        # - `equator`: 100% untouched original blender_lookdev.py v3 lights (exact reference match!)
        # - `pole`: sleek rectangular rim strips matching the approved preview_pole.png!
        # - `oblique`: same clear-glass studio strips light-linked to vessels only so the obsidian
        #   floor stays deep velvet dark behind the glass (zero white floor washout through glass!)
        all_lights = [o for o in (key_obj, spot_obj, rim_n_obj, rim_w_obj) if o is not None]
        if shot == "equator":
            if key_obj and orig_key_loc is not None:
                key_obj.location = orig_key_loc
                key_obj.rotation_euler = orig_key_rot
                key_obj.data.shape = orig_key_shape
                key_obj.data.size = orig_key_size
                key_obj.data.energy = orig_key_eng
            for lo in all_lights:
                lo.visible_transmission = True
                if hasattr(lo, "light_linking"):
                    lo.light_linking.receiver_collection = None
        elif shot == "pole":
            if key_obj:
                key_obj.location = (ged.R_RING - 10.0, 10.0, 9.5)
                key_obj.rotation_euler = (Vector((ged.R_RING, 0.0, -0.5)) - Vector(key_obj.location)).to_track_quat("-Z", "Y").to_euler()
                key_obj.data.shape = "RECTANGLE"
                key_obj.data.size = 14.0
                key_obj.data.size_y = 1.8
                key_obj.data.energy = 8500.0
            for lo in all_lights:
                lo.visible_transmission = False
                if hasattr(lo, "light_linking"):
                    lo.light_linking.receiver_collection = None
        elif shot == "oblique":
            if key_obj:
                key_obj.location = (-8.0, 14.0, 14.5)
                key_obj.rotation_euler = (Vector((ged.R_RING, 0.0, 0.0)) - Vector(key_obj.location)).to_track_quat("-Z", "Y").to_euler()
                key_obj.data.shape = "RECTANGLE"
                key_obj.data.size = 14.0
                key_obj.data.size_y = 1.8
                key_obj.data.energy = 6200.0
            for lo in all_lights:
                lo.visible_transmission = False
                if hasattr(lo, "light_linking"):
                    lo.light_linking.receiver_collection = vessels_col

        if "use_curve_rec" in spec:
            rec = spec["use_curve_rec"]
            cam_pos = np.array(rec["pos"], dtype=np.float64)
            cam_tgt = np.array(rec["target"], dtype=np.float64)
            lens_mm = float(rec["lens_mm"])
            fstop = float(rec["fstop"])
            focus_dist = float(rec["focus_dist"])
            slab_w = float(rec["slab_weight"])
            cam_err = bl.apply_camera_record(cam_o, rec)
        else:
            cam_pos = spec["pos"]
            cam_tgt = spec["tgt"]
            lens_mm = float(spec["lens_mm"])
            fstop = float(spec["fstop"])
            slab_w = 0.0 if shot == "pole" else 0.48
            cam_err, focus_dist = set_camera_lookat(cam_o, cam_pos, cam_tgt, lens_mm, fstop, spec["up_ref"])

        state, audit = build_shot_state(engine, shot, cam_pos, spec["t_sec"])
        n_p, k_pts, pt_err = load_trails_from_state(trails_obj, state, shot)

        out_png = out_dir / spec["png_name"]
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        bl.add_subtle_film_grain_png(out_png, strength=0.009)
        elapsed = time.time() - t0

        rel = aq_c - cam_pos
        el_deg = math.degrees(math.atan2(-rel[2], math.hypot(rel[0], rel[1])))
        receipt = {
            "artifact": out_png.stem,
            "axis": spec["axis_desc"],
            "engine": f"Blender {bpy.app.version_string} Cycles ({device_name}) + OpenImageDenoise",
            "resolution": [res_x, res_y],
            "samples": int(spec["samples"]),
            "adaptive_threshold": 0.010,
            "camera": {
                "pos_m": [round(float(v), 4) for v in cam_pos],
                "target_m": [round(float(v), 4) for v in cam_tgt],
                "lens_mm": round(lens_mm, 3),
                "fstop": round(fstop, 3),
                "focus_dist_m": round(focus_dist, 4),
                "elevation_deg": round(el_deg, 2),
                "t_sec": spec["t_sec"],
                "slab_weight": round(slab_w, 4),
            },
            "exactness": {
                "paper_tex_sha256": manifest.get("paper_tex_sha256", ""),
                "wall_f32_readback_err": built["wall_f32_err"],
                "camera_f32_readback_err": cam_err,
                "curve_points_f32_readback_err": pt_err,
                "trails_count": n_p,
                "points_per_trail": k_pts,
                "max_rectified_psi_inversion_residual": audit["max_rectified_psi_inversion_residual"],
                "max_flow_particle_psi_residual": audit["max_flow_particle_psi_residual"],
                "max_twin_arc_inversion_residual": audit["max_twin_arc_inversion_residual"],
                "max_twin_psi_residual": audit["max_twin_psi_residual"],
                "max_twin_exchange_u_residual": audit["max_twin_exchange_u_residual"],
                "max_twin_exchange_w_residual": audit["max_twin_exchange_w_residual"],
            },
            "render_seconds": round(elapsed, 2),
            "output_png": f"aquarius/figures/{spec['png_name']}",
            "output_png_sha256": hashlib.sha256(out_png.read_bytes()).hexdigest(),
            "output_png_bytes": out_png.stat().st_size,
        }
        rcp_path = out_dir / spec["receipt_name"]
        rcp_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"CLOSEUP_DONE {shot} {elapsed:.2f}s -> {out_png}", flush=True)

    print(f"ALL_CLOSEUPS_DONE total={time.time() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
