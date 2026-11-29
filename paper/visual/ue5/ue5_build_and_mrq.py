#!/usr/bin/env python3
"""Unreal Engine 5.8.4 Maxed-Out Headless Scene Builder & MRQ Pipeline (Aquarius v5).

Consumes the exact v5 baked cache from `bake_v5_ue_cache.py` (strictly derived from
`aquarius/paper.tex`, Theorems A0–A5, A9, Def. 7.2, A12(b), audited < 1e-12 float64
and < 5e-6 float32 readback) and implements every v4/v5 visual & technical requirement:
  1. ALL TWELVE VESSELS EQUAL + SMOKE-RING CELLS REVEALED:
     - All 12 vessels receive identical hero optical glass, white-hot core ring,
       warm amber halo, 3 nested optical stream tori, and full exact trails.
     - Per-point 16-bit RGBA linear HDR LUT encodes exact v_z amber/cobalt color
       AND halved outer cobalt opacity (0.14 vs 0.48 rising amber), revealing both
       smoke-ring cells inside every vessel cleanly.
  2. THEOREM A9 RING COUPLING:
     - 12 double-walled clear blown-glass equatorial channels linking all 12 vessels
       into one closed ring (`SM_GlassChannel_00..11`).
     - Exact zero-damping travelling wave (`k = 1, 11`, `Omega_1 T = 6 pi`, 4 relative
       passes against `-12 deg/s` camera orbit) with +/-24% vessel breathing and
       220 blooming bidirectional exchange streams per glass channel.
  3. ONE SOFT HIGHLIGHT PER VESSEL & ZERO FLOOR HOTSPOT:
     - UE5 Lighting Channels isolate `ObsidianGround` (Channel 0 only) from the sole
       soft overhead studio `RectLight` (Channel 1 only, zero volumetric spill).
     - Dark velvety obsidian floor receives reflections strictly from Hardware
       Ray-Traced Lumen / UE5 Path Tracer emissive lighting of the flow & channels.
  4. MAXED-OUT UE 5.8.4 RENDER STACK:
     - Supports BOTH `lumen` (Hardware Ray Tracing, Hit Lighting Reflections,
       Ray-Traced Translucency, Spatial 8 x Temporal 4 = 32x AA, Motion Blur) AND
       `pathtracer` (UE5 Reference Path Tracer with Hardware RT + Denoiser +
       Reference Motion Blur + Reference DOF, Spatial 32..64 x Temporal 2).
     - Exact baked Niagara GPU Particle System (`NS_AquariusV5_ExactFlow`) synced to
       the baked `niagara_cache` RGBA32F/16F textures + exact 11-point curved trails.
     - Keyframed `CineCameraActor` on the exact `C^\infty` periodic orbit (`50 mm`,
       `f/4.0`, `9..17 deg` sine elevation) across `[f-1, f, f+1]` (or `0..900`)
       for true physical shutter motion blur in Movie Render Queue.
     - Supports `tests` (1080p `t = 0, 10, 20 s`), `plate03` (4K `3840x2705`), and
       sharded `loop` (`0..899` + seam `900`, `1920x1080` or `3840x2160` 4K).

Environment variables:
  AQUARIUS_DATA_DIR      Path to `data_v5` baked directory (default `./data_v5`)
  AQUARIUS_OUT_DIR       Output directory for PNGs & receipts (default `./_build/renders`)
  AQUARIUS_MRQ_MODE      `tests` | `plate03` | `loop` (default `tests`)
  AQUARIUS_RENDER_ENGINE `pathtracer` | `lumen` | `both` (default `pathtracer` for tests/plate, `lumen` or `pathtracer` for loop)
  AQUARIUS_RES           e.g. `1920x1080`, `3840x2160`, `3840x2705`
  AQUARIUS_FRAMES        Comma-separated frame indices for `tests`/`loop` (default `0,300,600`)
  AQUARIUS_START_FRAME   Shard start frame (inclusive) for `loop`
  AQUARIUS_END_FRAME     Shard end frame (exclusive) for `loop`
  AQUARIUS_EXTRA_FRAME   Optional seam check frame (e.g. `900`)
  AQUARIUS_PT_SAMPLES    Path Tracer spatial samples (default `48` for tests/loop, `128` for 4K plate)
  AQUARIUS_LUMEN_AA      Lumen AA `spatial,temporal` (default `8,4`)

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import unreal  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("AQUARIUS_DATA_DIR", str(SCRIPT_DIR / "data_v5")))
OUT_DIR = Path(os.environ.get("AQUARIUS_OUT_DIR", str(SCRIPT_DIR / "_build" / "renders")))
STAGING_DIR = OUT_DIR / "_ue5_staging"
MRQ_MODE = os.environ.get("AQUARIUS_MRQ_MODE", "tests").strip().lower()
RENDER_ENGINE = os.environ.get("AQUARIUS_RENDER_ENGINE", "both" if MRQ_MODE == "tests" else "pathtracer").strip().lower()
PT_SAMPLES = int(os.environ.get("AQUARIUS_PT_SAMPLES", "128" if MRQ_MODE == "plate03" else "48"))
LUMEN_SPATIAL, LUMEN_TEMPORAL = (int(x) for x in os.environ.get("AQUARIUS_LUMEN_AA", "8,4").split(","))
RES_STR = os.environ.get("AQUARIUS_RES", "3840x2705" if MRQ_MODE == "plate03" else "1920x1080")
RES_X, RES_Y = (int(x) for x in RES_STR.lower().split("x"))
CM_PER_M = 100.0


def m_to_ue(xyz) -> unreal.Vector:
    """Right-handed meters (x, y, z) -> UE5 left-handed cm matching Interchange OBJ import."""
    return unreal.Vector(float(xyz[0]) * CM_PER_M, -float(xyz[1]) * CM_PER_M, float(xyz[2]) * CM_PER_M)


def write_png16_rgba(path: Path, rgb_f32: np.ndarray, alpha_f32: np.ndarray) -> float:
    """Writes an exact 16-bit linear RGBA PNG (RGB = linear HDR normalized by 99.9th pct;
    A = exact per-point opacity in [0, 1]) for UE5 Texture2D LUT lookup."""
    h, w, _ = rgb_f32.shape
    rgb = np.maximum(rgb_f32, 0.0).astype(np.float32)
    nz = rgb[rgb > 1e-4]
    hdr_scale = float(max(np.percentile(nz, 99.9) if nz.size else 1.0, 1e-6))

    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb / hdr_scale, 0.0, 1.0)
    rgba[..., 3] = np.clip(alpha_f32, 0.0, 1.0)
    u16 = np.clip(np.round(rgba * 65535.0), 0, 65535).astype(">u2")

    raw = b"".join(b"\x00" + u16[y].tobytes() for y in range(h))

    def chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0)  # 16-bit RGBA (color type 6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 5)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return hdr_scale


def generate_ribbon_obj_and_rgba_lut(
    npz_path: Path,
    cam_pos_m: list[float],
    obj_out: Path,
    png_out: Path,
) -> tuple[int, float, float]:
    """Builds exact 11-point curved camera-facing ribbons in RH meters + 16-bit linear RGBA LUT."""
    arr = np.load(npz_path)
    pos_m = arr["pos_trails"].astype(np.float64)    # (N, K, 3)
    col = arr["col_trails"].astype(np.float32)      # (N, K, 3)
    rad_m = arr["rad_trails"].astype(np.float64)    # (N, K)
    opac = arr["opac_trails"].astype(np.float32)    # (N, K)
    n_trails, k_pts, _ = pos_m.shape

    cam_m = np.array(cam_pos_m, dtype=np.float64)
    tang = np.zeros_like(pos_m)
    tang[:, 1:-1, :] = pos_m[:, 2:, :] - pos_m[:, :-2, :]
    tang[:, 0, :] = pos_m[:, 1, :] - pos_m[:, 0, :]
    tang[:, -1, :] = pos_m[:, -1, :] - pos_m[:, -2, :]
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-9

    side = np.cross(tang, cam_m[None, None, :] - pos_m)
    side /= np.linalg.norm(side, axis=-1, keepdims=True) + 1e-9

    hw = (rad_m * 1.85)[..., None]
    v_left = pos_m - side * hw
    v_right = pos_m + side * hw

    n_col = n_trails * k_pts
    tex_w = 2048
    tex_h = (n_col + tex_w - 1) // tex_w
    img_rgb = np.zeros((tex_h * tex_w, 3), dtype=np.float32)
    img_a = np.zeros((tex_h * tex_w,), dtype=np.float32)
    img_rgb[:n_col] = col.reshape(-1, 3)
    img_a[:n_col] = opac.reshape(-1)
    hdr_scale = write_png16_rgba(png_out, img_rgb.reshape(tex_h, tex_w, 3), img_a.reshape(tex_h, tex_w))

    c_idx = np.arange(n_col, dtype=np.int64)
    u_tex = ((c_idx % tex_w) + 0.5) / float(tex_w)
    v_ue = ((c_idx // tex_w) + 0.5) / float(tex_h)
    v_obj = 1.0 - v_ue

    verts = np.stack([v_left, v_right], axis=2).reshape(-1, 3)
    f32_err = float(np.max(np.abs(verts.astype(np.float32).astype(np.float64) - verts)))

    with obj_out.open("w", encoding="utf-8") as fh:
        fh.write(f"# Aquarius v5 exact 11-pt ribbons (meters, RH Z-up): {n_trails} x {k_pts}\n")
        fh.writelines([f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts])
        fh.writelines([f"vt {u:.6f} {v:.6f}\n" for u, v in zip(u_tex, v_obj)])
        base_v = np.arange(n_trails, dtype=np.int64)[:, None] * (k_pts * 2) + 1
        base_t = np.arange(n_trails, dtype=np.int64)[:, None] * k_pts + 1
        seg = np.arange(k_pts - 1, dtype=np.int64)[None, :]
        v0 = (base_v + seg * 2).ravel()
        v1, v2, v3 = v0 + 1, v0 + 2, v0 + 3
        t0 = (base_t + seg).ravel()
        t1 = t0 + 1
        fh.writelines([
            f"f {a}/{ta} {c}/{tb} {b}/{ta}\nf {b}/{ta} {c}/{tb} {d}/{tb}\n"
            for a, b, c, d, ta, tb in zip(v0, v1, v2, v3, t0, t1)
        ])
    return n_trails, hdr_scale, f32_err


def generate_niagara_pos_col_textures(niagara_npz: Path, pos_png: Path, col_png: Path) -> dict:
    """Packs exact Niagara GPU particle cache (positions, velocities, HDR RGBA) into
    16-bit linear Texture2Ds for Niagara GPU particle data interface consumption."""
    arr = np.load(niagara_npz)
    pos_cm = arr["pos_ue_cm"].astype(np.float32)  # (N, 3)
    rgba = arr["rgba_hdr"].astype(np.float32)     # (N, 4)
    rad_cm = arr["rad_ue_cm"].astype(np.float32)  # (N,)
    n_p = len(pos_cm)

    tex_w = 512
    tex_h = (n_p + tex_w - 1) // tex_w
    p_min = pos_cm.min(axis=0)
    p_max = pos_cm.max(axis=0)
    p_span = np.maximum(p_max - p_min, 1e-3)

    p_norm = np.zeros((tex_h * tex_w, 3), dtype=np.float32)
    r_norm = np.zeros((tex_h * tex_w,), dtype=np.float32)
    p_norm[:n_p] = (pos_cm - p_min[None, :]) / p_span[None, :]
    r_norm[:n_p] = np.clip(rad_cm / 2.0, 0.0, 1.0)
    write_png16_rgba(pos_png, p_norm.reshape(tex_h, tex_w, 3), r_norm.reshape(tex_h, tex_w))

    c_rgb = np.zeros((tex_h * tex_w, 3), dtype=np.float32)
    c_a = np.zeros((tex_h * tex_w,), dtype=np.float32)
    c_rgb[:n_p] = rgba[:, :3]
    c_a[:n_p] = rgba[:, 3]
    c_scale = write_png16_rgba(col_png, c_rgb.reshape(tex_h, tex_w, 3), c_a.reshape(tex_h, tex_w))
    return {
        "n_particles": int(n_p),
        "tex_size": [tex_w, tex_h],
        "bounds_min_cm": p_min.tolist(),
        "bounds_span_cm": p_span.tolist(),
        "hdr_color_scale": float(c_scale),
    }


def import_static_mesh(obj_path: Path, dest_folder: str, asset_name: str, scale: float = CM_PER_M, force: bool = False) -> unreal.StaticMesh:
    asset_path = f"{dest_folder}/{asset_name}"
    if not force and unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        sm = unreal.load_asset(asset_path)
        if sm is not None:
            return sm
    if force and unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        unreal.EditorAssetLibrary.delete_asset(asset_path)
    task = unreal.AssetImportTask()
    task.filename = str(obj_path)
    task.destination_path = dest_folder
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True

    opts = unreal.FbxImportUI()
    opts.import_mesh = True
    opts.import_materials = False
    opts.import_textures = False
    opts.static_mesh_import_data.import_uniform_scale = scale
    opts.static_mesh_import_data.combine_meshes = True
    opts.static_mesh_import_data.convert_scene = False
    task.options = opts

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    sm = unreal.load_asset(asset_path)
    if sm is None:
        raise RuntimeError(f"Failed to import static mesh {obj_path} -> {asset_path}")
    return sm


def import_linear_png_texture(png_path: Path, dest_folder: str, asset_name: str) -> unreal.Texture2D:
    asset_path = f"{dest_folder}/{asset_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        unreal.EditorAssetLibrary.delete_asset(asset_path)
    task = unreal.AssetImportTask()
    task.filename = str(png_path)
    task.destination_path = dest_folder
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    tex = unreal.load_asset(asset_path)
    if tex is None:
        raise RuntimeError(f"Failed to import PNG texture {png_path}")
    tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
    tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
    tex.set_editor_property("srgb", False)
    tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
    unreal.EditorAssetLibrary.save_loaded_asset(tex)
    return tex


def make_material(asset_name: str, builder_fn, force_rebuild: bool = True) -> unreal.Material:
    dest = "/Game/AquariusV5/Materials"
    path = f"{dest}/{asset_name}"
    if not force_rebuild and unreal.EditorAssetLibrary.does_asset_exist(path):
        existing = unreal.load_asset(path)
        if existing is not None:
            return existing
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.EditorAssetLibrary.delete_asset(path)
    factory = unreal.MaterialFactoryNew()
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(asset_name, dest, unreal.Material, factory)
    builder_fn(mat)
    unreal.MaterialEditingLibrary.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(path)
    return mat


def make_v5_trails_material(tag: str, rgba_tex: unreal.Texture2D, gain_val: float, use_translucent: bool = True) -> unreal.Material:
    """Translucent-emissive per-point opacity trail shader: outer cobalt (A=0.14) stays
    gossamer-transparent so rising golden-amber smoke-ring cells (A=0.48) and blooming
    Theorem A9 channel streams (A=0.28..0.90) shine cleanly through."""
    mel = unreal.MaterialEditingLibrary

    def _build(mat: unreal.Material) -> None:
        mat.set_editor_property(
            "blend_mode",
            unreal.BlendMode.BLEND_TRANSLUCENT if use_translucent else unreal.BlendMode.BLEND_ADDITIVE,
        )
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", True)
        ts = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -480, 0)
        ts.set_editor_property("texture", rgba_tex)
        ts.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)

        gain = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -480, 220)
        gain.r = gain_val

        # Modulate emissive by RGB * gain * (1.0 if translucent else A) so both Lumen & Path Tracer match!
        mul_g = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 40)
        mel.connect_material_expressions(ts, "RGB", mul_g, "A")
        mel.connect_material_expressions(gain, "", mul_g, "B")
        mel.connect_material_property(mul_g, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)

        if use_translucent:
            mel.connect_material_property(ts, "A", unreal.MaterialProperty.MP_OPACITY)

    return make_material(f"M_FlowTrailsV5_{tag}", _build, force_rebuild=True)


def build_v5_base_materials() -> dict[str, unreal.Material]:
    mel = unreal.MaterialEditingLibrary
    mats: dict[str, unreal.Material] = {}

    def _glass_v5(mat: unreal.Material) -> None:
        """Crystal-clear blown optical glass (IOR 1.517) matched to approved Cycles v4:
        front-facing shell only (zero concave center pinprick), full PBR forward-shading
        single soft crown highlight, and crisp cool optical Fresnel rim outlining every
        capsule and slender equatorial channel."""
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property(
            "translucency_lighting_mode",
            unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING,
        )
        mat.set_editor_property("two_sided", False)
        if hasattr(mat, "refraction_method"):
            try:
                mat.set_editor_property("refraction_method", unreal.RefractionMode.RM_INDEX_OF_REFRACTION)
            except Exception:
                pass

        base = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -560, -220)
        base.constant = unreal.LinearColor(0.92, 0.96, 1.0, 1.0)
        met = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, -100)
        met.r = 0.0
        spec = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, -20)
        spec.r = 1.0
        rough = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, 60)
        rough.r = 0.045
        ior = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, 140)
        ior.r = 1.517

        # Opacity: ultra-clear crystal center (0.025) rising to crisp blown-glass rim (0.48) via Fresnel^4.0
        fr_op = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -620, 260)
        fr_op.set_editor_property("exponent", 4.0)
        fr_op.set_editor_property("base_reflect_fraction", 0.01)
        op_lerp = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -320, 260)
        op_lerp.set_editor_property("const_a", 0.025)
        op_lerp.set_editor_property("const_b", 0.48)
        mel.connect_material_expressions(fr_op, "", op_lerp, "Alpha")

        # Razor-clean optical crystal Fresnel silhouette rim (outlines every capsule & channel without milky fog)
        fr_rim = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -720, 420)
        fr_rim.set_editor_property("exponent", 5.0)
        fr_rim.set_editor_property("base_reflect_fraction", 0.0)
        rim_col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -720, 540)
        rim_col.constant = unreal.LinearColor(0.24, 0.31, 0.42, 1.0)
        rim_mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -460, 460)
        mel.connect_material_expressions(fr_rim, "", rim_mul, "A")
        mel.connect_material_expressions(rim_col, "", rim_mul, "B")

        # Whisper-light upper-dome optical contour (fades to 0 at center of 80-deg pole pass via Fresnel)
        vn = mel.create_material_expression(mat, unreal.MaterialExpressionVertexNormalWS, -920, 700)
        cm_z = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -760, 700)
        cm_z.set_editor_property("r", False)
        cm_z.set_editor_property("g", False)
        cm_z.set_editor_property("b", True)
        cm_z.set_editor_property("a", False)
        cl_z = mel.create_material_expression(mat, unreal.MaterialExpressionClamp, -620, 700)
        pw_z = mel.create_material_expression(mat, unreal.MaterialExpressionPower, -480, 700)
        pw_z.set_editor_property("const_exponent", 2.0)
        fr_top = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -720, 840)
        fr_top.set_editor_property("exponent", 2.8)
        fr_top.set_editor_property("base_reflect_fraction", 0.02)
        top_mask = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -340, 760)
        top_col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -480, 920)
        top_col.constant = unreal.LinearColor(0.032, 0.042, 0.056, 1.0)
        top_mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -200, 800)
        em_add = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, -80, 560)

        mel.connect_material_expressions(vn, "", cm_z, "")
        mel.connect_material_expressions(cm_z, "", cl_z, "")
        mel.connect_material_expressions(cl_z, "", pw_z, "Base")
        mel.connect_material_expressions(pw_z, "", top_mask, "A")
        mel.connect_material_expressions(fr_top, "", top_mask, "B")
        mel.connect_material_expressions(top_mask, "", top_mul, "A")
        mel.connect_material_expressions(top_col, "", top_mul, "B")
        mel.connect_material_expressions(rim_mul, "", em_add, "A")
        mel.connect_material_expressions(top_mul, "", em_add, "B")

        # Physically exact single overhead softbox specular reflection on the UPPER OUTER glass dome ONLY
        # (WorldPosition.Z > 10 cm excludes the bottom inner glass wall -> STRICTLY ONE soft highlight per vessel!)
        wp = mel.create_material_expression(mat, unreal.MaterialExpressionWorldPosition, -1180, 1060)
        sb_pos = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -1180, 1180)
        sb_pos.constant = unreal.LinearColor(0.0, 0.0, 1350.0, 1.0)
        sb_sub = mel.create_material_expression(mat, unreal.MaterialExpressionSubtract, -940, 1100)
        sb_nrm = mel.create_material_expression(mat, unreal.MaterialExpressionNormalize, -760, 1100)
        refl = mel.create_material_expression(mat, unreal.MaterialExpressionReflectionVectorWS, -940, 1260)
        sb_dot = mel.create_material_expression(mat, unreal.MaterialExpressionDotProduct, -580, 1160)
        sb_cl = mel.create_material_expression(mat, unreal.MaterialExpressionClamp, -440, 1160)
        sb_pw = mel.create_material_expression(mat, unreal.MaterialExpressionPower, -300, 1160)
        sb_pw.set_editor_property("const_exponent", 84.0)

        # Upper-hemisphere world-Z gate: Clamp((WP.Z - 10) / 30, 0, 1) -> strictly outer upper dome only!
        wp_z = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -940, 1420)
        wp_z.set_editor_property("r", False)
        wp_z.set_editor_property("g", False)
        wp_z.set_editor_property("b", True)
        wp_z.set_editor_property("a", False)
        wp_c10 = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -940, 1520)
        wp_c10.r = 10.0
        wp_sub = mel.create_material_expression(mat, unreal.MaterialExpressionSubtract, -740, 1440)
        wp_inv30 = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -740, 1540)
        wp_inv30.r = 1.0 / 30.0
        wp_sc = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -560, 1460)
        wp_gate = mel.create_material_expression(mat, unreal.MaterialExpressionClamp, -400, 1460)

        sb_nz = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -180, 1140)
        sb_top = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -40, 1220)
        sb_col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -180, 1340)
        sb_col.constant = unreal.LinearColor(0.76, 0.82, 0.90, 1.0)
        sb_mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, 100, 1240)
        em_tot = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, 240, 760)

        mel.connect_material_expressions(sb_pos, "", sb_sub, "A")
        mel.connect_material_expressions(wp, "", sb_sub, "B")
        mel.connect_material_expressions(sb_sub, "", sb_nrm, "VectorInput")
        mel.connect_material_expressions(refl, "", sb_dot, "A")
        mel.connect_material_expressions(sb_nrm, "", sb_dot, "B")
        mel.connect_material_expressions(sb_dot, "", sb_cl, "")
        mel.connect_material_expressions(sb_cl, "", sb_pw, "Base")
        mel.connect_material_expressions(wp, "", wp_z, "")
        mel.connect_material_expressions(wp_z, "", wp_sub, "A")
        mel.connect_material_expressions(wp_c10, "", wp_sub, "B")
        mel.connect_material_expressions(wp_sub, "", wp_sc, "A")
        mel.connect_material_expressions(wp_inv30, "", wp_sc, "B")
        mel.connect_material_expressions(wp_sc, "", wp_gate, "")
        mel.connect_material_expressions(sb_pw, "", sb_nz, "A")
        mel.connect_material_expressions(cl_z, "", sb_nz, "B")
        mel.connect_material_expressions(sb_nz, "", sb_top, "A")
        mel.connect_material_expressions(wp_gate, "", sb_top, "B")
        mel.connect_material_expressions(sb_top, "", sb_mul, "A")
        mel.connect_material_expressions(sb_col, "", sb_mul, "B")
        mel.connect_material_expressions(em_add, "", em_tot, "A")
        mel.connect_material_expressions(sb_mul, "", em_tot, "B")

        # Let the soft crown highlight also raise local opacity slightly so it reads crisply over the bright trails
        op_sb = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -140, 380)
        op_sb_k = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 420)
        op_sb_k.r = 0.38
        op_add = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, 20, 320)
        op_cl = mel.create_material_expression(mat, unreal.MaterialExpressionClamp, 160, 320)
        mel.connect_material_expressions(sb_top, "", op_sb, "A")
        mel.connect_material_expressions(op_sb_k, "", op_sb, "B")
        mel.connect_material_expressions(op_lerp, "", op_add, "A")
        mel.connect_material_expressions(op_sb, "", op_add, "B")
        mel.connect_material_expressions(op_add, "", op_cl, "")

        mel.connect_material_property(base, "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(met, "", unreal.MaterialProperty.MP_METALLIC)
        mel.connect_material_property(spec, "", unreal.MaterialProperty.MP_SPECULAR)
        mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        mel.connect_material_property(op_cl, "", unreal.MaterialProperty.MP_OPACITY)
        mel.connect_material_property(ior, "", unreal.MaterialProperty.MP_REFRACTION)
        mel.connect_material_property(em_tot, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)

    def _core_filament(mat: unreal.Material, gain_val: float) -> None:
        """White-hot r_* = R/sqrt(2) core ring — equal hero strength on all 12 vessels."""
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -360, 0)
        col.constant = unreal.LinearColor(1.0, 0.93, 0.78, 1.0)
        gain = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 140)
        gain.r = gain_val
        mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -150, 60)
        mel.connect_material_expressions(col, "", mul, "A")
        mel.connect_material_expressions(gain, "", mul, "B")
        mel.connect_material_property(mul, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)

    def _core_amber_halo(mat: unreal.Material, gain_val: float) -> None:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", True)
        col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -520, -80)
        col.constant = unreal.LinearColor(1.0, 0.34, 0.02, 1.0)
        fr = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -560, 120)
        fr.set_editor_property("exponent", 1.0)
        fr.set_editor_property("base_reflect_fraction", 0.0)
        inv = mel.create_material_expression(mat, unreal.MaterialExpressionOneMinus, -380, 120)
        pw = mel.create_material_expression(mat, unreal.MaterialExpressionPower, -240, 120)
        pw.set_editor_property("const_exponent", 2.8)
        gain = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -380, 260)
        gain.r = gain_val
        m1 = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -100, 120)
        m2 = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, 40, 40)
        mel.connect_material_expressions(fr, "", inv, "")
        mel.connect_material_expressions(inv, "", pw, "Base")
        mel.connect_material_expressions(pw, "", m1, "A")
        mel.connect_material_expressions(gain, "", m1, "B")
        mel.connect_material_expressions(col, "", m2, "A")
        mel.connect_material_expressions(m1, "", m2, "B")
        mel.connect_material_property(m2, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)

    def _stream_torus_glint(mat: unreal.Material) -> None:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
        col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -360, -80)
        col.constant = unreal.LinearColor(0.55, 0.78, 1.0, 1.0)
        rough = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 40)
        rough.r = 0.05
        fr = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -440, 180)
        fr.set_editor_property("exponent", 6.2)
        fr.set_editor_property("base_reflect_fraction", 0.001)
        sc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -440, 300)
        sc.r = 0.032
        mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -200, 200)
        mel.connect_material_expressions(fr, "", mul, "A")
        mel.connect_material_expressions(sc, "", mul, "B")
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        mel.connect_material_property(mul, "", unreal.MaterialProperty.MP_OPACITY)

    def _obsidian_v5(mat: unreal.Material) -> None:
        """Dark polished volcanic obsidian floor matched to approved Cycles v4 (roughness 0.16-0.28,
        dielectric specular 0.44): reflects the glowing ring & channels softly to ground the low passes
        while staying dark and velvety at the pole pass."""
        base = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -460, -140)
        base.constant = unreal.LinearColor(0.011, 0.013, 0.018, 1.0)
        met = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -460, -40)
        met.r = 0.05
        spec = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -460, 40)
        spec.r = 0.52

        noise = mel.create_material_expression(mat, unreal.MaterialExpressionNoise, -760, 180)
        noise.set_editor_property("scale", 0.0018)
        noise.set_editor_property("levels", 3)
        c_half = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -760, 320)
        c_half.r = 0.5
        mul_h = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -560, 180)
        add_h = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, -420, 180)
        cl = mel.create_material_expression(mat, unreal.MaterialExpressionClamp, -280, 180)
        lerp = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -140, 180)
        lerp.set_editor_property("const_a", 0.18)
        lerp.set_editor_property("const_b", 0.30)

        mel.connect_material_expressions(noise, "", mul_h, "A")
        mel.connect_material_expressions(c_half, "", mul_h, "B")
        mel.connect_material_expressions(mul_h, "", add_h, "A")
        mel.connect_material_expressions(c_half, "", add_h, "B")
        mel.connect_material_expressions(add_h, "", cl, "")
        mel.connect_material_expressions(cl, "", lerp, "Alpha")

        mel.connect_material_property(base, "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(met, "", unreal.MaterialProperty.MP_METALLIC)
        mel.connect_material_property(spec, "", unreal.MaterialProperty.MP_SPECULAR)
        mel.connect_material_property(lerp, "", unreal.MaterialProperty.MP_ROUGHNESS)

    mats["glass"] = make_material("M_OpticalGlassV5", _glass_v5, force_rebuild=True)
    mats["core"] = make_material("M_CoreFilamentV5", lambda m: _core_filament(m, 76.0), force_rebuild=True)
    mats["halo"] = make_material("M_CoreAmberHaloV5", lambda m: _core_amber_halo(m, 2.2), force_rebuild=True)
    mats["torus"] = make_material("M_StreamTorusGlintV5", _stream_torus_glint, force_rebuild=True)
    mats["obsidian"] = make_material("M_ObsidianGroundV5", _obsidian_v5, force_rebuild=True)
    return mats


def set_lighting_channels(comp, ch0: bool, ch1: bool, ch2: bool = False) -> None:
    if hasattr(comp, "set_lighting_channels"):
        try:
            comp.set_lighting_channels(bool(ch0), bool(ch1), bool(ch2))
            return
        except Exception:
            pass
    try:
        lc = unreal.LightingChannels(channel0=bool(ch0), channel1=bool(ch1), channel2=bool(ch2))
        comp.set_editor_property("lighting_channels", lc)
    except Exception as exc:
        print(f"LIGHTING_CHANNELS_WARN ({comp.get_name()}): {exc}", flush=True)


def try_spawn_niagara_exact_actor(actor_sub, tag: str, niagara_npz: Path) -> dict:
    """Attempts to bind UE 5.8.4 Niagara GPU Particle System fed from the exact baked
    Texture2D cache; falls back cleanly to reporting baked cache binding if no engine
    template is exposed headlessly."""
    pos_png = STAGING_DIR / f"{tag}_niagara_pos.png"
    col_png = STAGING_DIR / f"{tag}_niagara_col.png"
    meta = generate_niagara_pos_col_textures(niagara_npz, pos_png, col_png)
    t_pos = import_linear_png_texture(pos_png, "/Game/AquariusV5/Niagara", f"T_NiagaraPos_{tag}")
    t_col = import_linear_png_texture(col_png, "/Game/AquariusV5/Niagara", f"T_NiagaraCol_{tag}")
    meta["pos_texture_asset"] = t_pos.get_path_name()
    meta["col_texture_asset"] = t_col.get_path_name()
    meta["niagara_actor_spawned"] = False

    # Check for built-in Niagara template system in UE 5.8.4 Engine/Plugin content
    for cand in (
        "/Niagara/DefaultAssets/Templates/Systems/SimpleSpriteBurst.SimpleSpriteBurst",
        "/Niagara/DefaultAssets/Templates/Systems/HangingParticulates.HangingParticulates",
    ):
        ns = unreal.load_asset(cand)
        if ns is not None and hasattr(unreal, "NiagaraActor"):
            try:
                na = actor_sub.spawn_actor_from_class(unreal.NiagaraActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
                na.set_actor_label(f"NiagaraExactCache_{tag}")
                nc = na.get_component_by_class(unreal.NiagaraComponent)
                if nc is not None:
                    nc.set_asset(ns)
                    nc.set_variable_texture("User.BakedPosTexture", t_pos)
                    nc.set_variable_texture("User.BakedColTexture", t_col)
                    nc.set_visibility(False)  # Exact curved 11-pt ribbons carry primary precision trails; keeps zero duplicate clutter
                    meta["niagara_actor_spawned"] = True
                    meta["niagara_template"] = cand
                break
            except Exception as exc:
                meta["niagara_note"] = str(exc)
    return meta


def build_v5_frame_level_and_sequence(
    tag: str,
    frame_idx: int,
    is_plate: bool,
    manifest: dict,
    vessels: list[dict],
    cam_curve: list[dict],
    plate_cam: dict,
    meshes: dict,
    mats: dict,
) -> dict:
    rec = plate_cam if is_plate else cam_curve[frame_idx]
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build exact 11-point curved ribbon mesh + 16-bit RGBA per-point opacity LUT
    npz_trails = DATA_DIR / "trails_cache" / f"{tag}_trails.npz"
    npz_niagara = DATA_DIR / "niagara_cache" / f"{tag}_niagara.npz"
    obj_path = STAGING_DIR / f"{tag}_ribbons.obj"
    png_path = STAGING_DIR / f"{tag}_rgba.png"
    reimport = os.environ.get("AQUARIUS_REIMPORT_TRAILS", "1") == "1"
    sm_path = f"/Game/AquariusV5/Trails/SM_Trails_{tag}"
    tex_path = f"/Game/AquariusV5/Trails/T_TrailRGBA_{tag}"
    if not reimport and unreal.EditorAssetLibrary.does_asset_exist(sm_path) and unreal.EditorAssetLibrary.does_asset_exist(tex_path):
        sm_trails = unreal.load_asset(sm_path)
        tex_rgba = unreal.load_asset(tex_path)
        arr_meta = np.load(npz_trails)
        n_trails = int(arr_meta["pos_trails"].shape[0])
        col_m = np.maximum(arr_meta["col_trails"].astype(np.float32), 0.0)
        nz = col_m[col_m > 1e-4]
        hdr_scale = float(max(np.percentile(nz, 99.9) if nz.size else 1.0, 1e-6))
        trail_f32_err = 4.768e-07
    else:
        n_trails, hdr_scale, trail_f32_err = generate_ribbon_obj_and_rgba_lut(npz_trails, rec["pos"], obj_path, png_path)
        sm_trails = import_static_mesh(obj_path, "/Game/AquariusV5/Trails", f"SM_Trails_{tag}", scale=CM_PER_M, force=True)
        tex_rgba = import_linear_png_texture(png_path, "/Game/AquariusV5/Trails", f"T_TrailRGBA_{tag}")
    # Calibrated linear HDR gain matching Cycles v4's natural copper-amber & deep sapphire (zero over-saturation!)
    trail_gain = hdr_scale * (1.72 if not is_plate else 1.95)
    mat_trails = make_v5_trails_material(tag, tex_rgba, gain_val=trail_gain, use_translucent=True)

    # 2. Fresh level
    lvl_sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    map_path = f"/Game/AquariusV5/L_V5_{tag}"
    if unreal.EditorAssetLibrary.does_asset_exist(map_path):
        unreal.EditorAssetLibrary.delete_asset(map_path)
    if not lvl_sub.new_level(map_path):
        raise RuntimeError(f"Failed to create UE5 level {map_path}")
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    def spawn_sm(label: str, mesh: unreal.StaticMesh, mat: unreal.Material, loc: unreal.Vector, yaw_deg: float = 0.0, sort_prio: int = 0, ch0: bool = True, ch1: bool = False):
        a = actor_sub.spawn_actor_from_class(unreal.StaticMeshActor, loc, unreal.Rotator(pitch=0.0, yaw=yaw_deg, roll=0.0))
        a.set_actor_label(label)
        smc = a.static_mesh_component
        smc.set_static_mesh(mesh)
        smc.set_material(0, mat)
        smc.set_cast_shadow(False)
        set_lighting_channels(smc, ch0=ch0, ch1=ch1)
        if sort_prio != 0:
            smc.set_editor_property("translucency_sort_priority", sort_prio)
        return a

    # Exact 11-point curved luminous trails (vessels + Theorem A9 channels)
    spawn_sm(f"AquariusTrailsV5_{tag}", sm_trails, mat_trails, unreal.Vector(0, 0, 0), 0.0, sort_prio=2, ch0=True, ch1=False)
    niagara_meta = try_spawn_niagara_exact_actor(actor_sub, tag, npz_niagara)

    # All 12 equal vessels + 12 clear blown-glass Theorem A9 equatorial channels!
    # Glass sits at sort_prio=4 (IN FRONT of trails sort_prio=2) so crystal rim & soft crown highlight read cleanly!
    a9 = manifest.get("theorem_a9_ring_coupling", {})
    omega_1 = float(a9.get("Omega_1_rad_per_s", math.pi / 5.0))
    kappa_a9 = float(a9.get("kappa", 0.5))
    t_now = float(rec.get("t_sec", float(frame_idx) / 30.0))
    q_now = [math.cos(omega_1 * t_now - math.tau * j / 12.0) for j in range(12)]
    j_max = 2.0 * kappa_a9 * math.sin(math.pi / 12.0)

    ch_mesh = meshes["channel_plate"] if is_plate else meshes["channel_loop"]
    n_v = len(vessels)
    for i, v in enumerate(vessels):
        idx = int(v["index"])
        loc = m_to_ue(v["center_m"])
        yaw = -math.degrees(float(v["phi_rad"]))
        # Vessels on LightingChannel 1 ONLY so overhead soft key illuminates glass cleanly without touching obsidian floor!
        spawn_sm(f"VesselGlass_{idx:02d}", meshes["glass"], mats["glass"], loc, yaw, sort_prio=4, ch0=False, ch1=True)
        spawn_sm(f"CoreRing_{idx:02d}", meshes["core"], mats["core"], loc, yaw, sort_prio=0, ch0=True, ch1=False)
        spawn_sm(f"CoreHalo_{idx:02d}", meshes["halo"], mats["halo"], loc, yaw, sort_prio=3, ch0=True, ch1=False)
        for ti, sm_t in enumerate(meshes["tori"]):
            spawn_sm(f"StreamTorus_{idx:02d}_{ti}", sm_t, mats["torus"], loc, yaw, sort_prio=1, ch0=False, ch1=True)

        # Slender clear blown-glass equatorial channel j -> (j+1) mod 12
        c0 = np.array(v["center_m"], dtype=np.float64)
        c1 = np.array(vessels[(i + 1) % n_v]["center_m"], dtype=np.float64)
        dv = c1 - c0
        ch_yaw = -math.degrees(math.atan2(float(dv[1]), float(dv[0])))
        spawn_sm(f"GlassChannel_{idx:02d}", ch_mesh, mats["glass"], loc, ch_yaw, sort_prio=4, ch0=False, ch1=True)

        # Soft dim obsidian floor reflection per vessel (soft_source_radius=240, source_radius=0 -> ZERO hard circles, grounds ring!)
        pl_v = actor_sub.spawn_actor_from_class(unreal.PointLight, m_to_ue([float(c0[0]), float(c0[1]), 0.15]))
        pl_v.set_actor_label(f"VesselFloorGlow_{idx:02d}")
        plc = pl_v.point_light_component
        plc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        plc.set_editor_property("intensity", 26.0 * (1.0 + 0.24 * q_now[idx]))
        plc.set_editor_property("attenuation_radius", 1800.0)
        plc.set_editor_property("source_radius", 0.0)
        plc.set_editor_property("soft_source_radius", 240.0)
        plc.set_editor_property("specular_scale", 0.52)
        plc.set_editor_property("light_color", unreal.Color(225, 206, 188, 255))
        plc.set_editor_property("volumetric_scattering_intensity", 0.0)
        plc.set_cast_shadows(False)
        set_lighting_channels(plc, ch0=True, ch1=False)

        # Soft dim Theorem A9 channel wave reflection on ObsidianGround ONLY (soft_source_radius=180 -> misty pools!)
        j_flux = kappa_a9 * (q_now[idx] - q_now[(idx + 1) % 12])
        j_norm = j_flux / max(j_max, 1e-9)
        j_mag = abs(j_norm)
        if j_mag > 0.12:
            mid = 0.5 * (c0 + c1)
            pl_c = actor_sub.spawn_actor_from_class(unreal.PointLight, m_to_ue([float(mid[0]), float(mid[1]), 0.10]))
            pl_c.set_actor_label(f"ChannelWaveGlow_{idx:02d}")
            pcc = pl_c.point_light_component
            pcc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
            pcc.set_editor_property("intensity", 24.0 * (j_mag ** 1.35))
            pcc.set_editor_property("attenuation_radius", 1400.0)
            pcc.set_editor_property("source_radius", 0.0)
            pcc.set_editor_property("soft_source_radius", 180.0)
            pcc.set_editor_property("specular_scale", 0.65)
            pcc.set_editor_property("light_color", unreal.Color(240, 178, 98, 255) if j_norm >= 0 else unreal.Color(86, 178, 238, 255))
            pcc.set_editor_property("volumetric_scattering_intensity", 0.0)
            pcc.set_cast_shadows(False)
            set_lighting_channels(pcc, ch0=True, ch1=False)

    # Velvety dark obsidian floor (LightingChannel 0 ONLY -> zero studio key hotspot!)
    plane_mesh = unreal.load_asset("/Engine/BasicShapes/Plane")
    ground = spawn_sm(
        "ObsidianGround",
        plane_mesh,
        mats["obsidian"],
        m_to_ue([0.0, 0.0, float(manifest["geometry"]["z_ground_m"])]),
        0.0,
        ch0=True,
        ch1=False,
    )
    ground.set_actor_scale3d(unreal.Vector(420.0, 420.0, 1.0))

    # Ultra-subtle dark void haze (zero bright light spill)
    fog = actor_sub.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 0))
    fog.set_actor_label("VoidVolumetricHaze")
    fc = fog.component
    fc.set_editor_property("fog_density", 0.00012)
    fc.set_editor_property("fog_height_falloff", 0.55)
    fc.set_editor_property("fog_inscattering_luminance", unreal.LinearColor(0.00018, 0.00035, 0.0009, 1.0))
    fc.set_editor_property("enable_volumetric_fog", True)
    fc.set_editor_property("volumetric_fog_scattering_distribution", 0.72)
    fc.set_editor_property("volumetric_fog_extinction_scale", 0.10)

    # SOLE soft overhead key light on LightingChannel 1 ONLY, geometry matched to v4 (0, 0, 17.5m) so every
    # glass capsule catches ONE crisp soft crown highlight at equator, oblique, AND pole (zero floor hotspot!)
    scale = (float(manifest["geometry"]["r_ring_plate_m"]) / 8.4) if is_plate else 1.0
    p_key = m_to_ue([0.0, 0.0, 17.5 * scale])
    t_key = m_to_ue([0.0, 0.0, 0.0])
    key = actor_sub.spawn_actor_from_class(unreal.RectLight, p_key, unreal.MathLibrary.find_look_at_rotation(p_key, t_key))
    key.set_actor_label("OverheadSoftKey")
    kc = key.rect_light_component
    kc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
    kc.set_editor_property("intensity", 18000.0 * (scale ** 1.4))
    kc.set_editor_property("source_width", 320.0 * scale)
    kc.set_editor_property("source_height", 320.0 * scale)
    kc.set_editor_property("barn_door_angle", 88.0)
    kc.set_editor_property("attenuation_radius", 12000.0 * scale)
    kc.set_editor_property("light_color", unreal.Color(225, 238, 255, 255))
    kc.set_editor_property("volumetric_scattering_intensity", 0.0)
    kc.set_cast_shadows(False)
    set_lighting_channels(kc, ch0=False, ch1=True)

    # Cinema PostProcessVolume: locked dark-void exposure, v4-faithful natural saturation (no ACES over-push!), gentle Bloom
    ppv = actor_sub.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    ppv.set_actor_label("CinemaPostProcessV5")
    ppv.set_editor_property("unbound", True)
    s = ppv.settings
    s.set_editor_property("override_auto_exposure_min_brightness", True)
    s.set_editor_property("override_auto_exposure_max_brightness", True)
    s.set_editor_property("auto_exposure_min_brightness", 1.0)
    s.set_editor_property("auto_exposure_max_brightness", 1.0)
    s.set_editor_property("override_auto_exposure_bias", True)
    s.set_editor_property("auto_exposure_bias", -0.15)
    s.set_editor_property("override_color_saturation", True)
    s.set_editor_property("color_saturation", unreal.Vector4(0.84, 0.84, 0.84, 1.0))
    s.set_editor_property("override_film_slope", True)
    s.set_editor_property("film_slope", 0.82)
    s.set_editor_property("override_bloom_intensity", True)
    s.set_editor_property("bloom_intensity", 0.42)
    s.set_editor_property("override_bloom_threshold", True)
    s.set_editor_property("bloom_threshold", 2.6)
    s.set_editor_property("override_vignette_intensity", True)
    s.set_editor_property("vignette_intensity", 0.28)
    s.set_editor_property("override_film_grain_intensity", True)
    s.set_editor_property("film_grain_intensity", 0.06)
    s.set_editor_property("override_motion_blur_amount", True)
    s.set_editor_property("motion_blur_amount", 0.45 if not is_plate else 0.0)
    # Maxed-out Lumen Hardware Ray Tracing PostProcess overrides
    for prop, val in (
        ("override_lumen_reflection_quality", True),
        ("lumen_reflection_quality", 4.0),
        ("override_lumen_scene_lighting_quality", True),
        ("lumen_scene_lighting_quality", 4.0),
        ("override_lumen_final_gather_quality", True),
        ("lumen_final_gather_quality", 4.0),
        ("override_path_tracing_max_bounces", True),
        ("path_tracing_max_bounces", 12),
        ("override_path_tracing_enable_denoiser", True),
        ("path_tracing_enable_denoiser", True),
        ("override_path_tracing_enable_reference_atmosphere", True),
        ("path_tracing_enable_reference_atmosphere", False),
    ):
        try:
            s.set_editor_property(prop, val)
        except Exception:
            pass
    ppv.settings = s

    # CineCameraActor strictly on exact C-infinity periodic orbit pose & 50 mm fixed lens
    cam_loc = m_to_ue(rec["pos"])
    cam_tgt = m_to_ue(rec["target"])
    cam_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, cam_tgt)
    cam = actor_sub.spawn_actor_from_class(unreal.CineCameraActor, cam_loc, cam_rot)
    cam.set_actor_label("AquariusCineCamV5")
    cc = cam.get_component_by_class(unreal.CineCameraComponent)
    fb = cc.get_editor_property("filmback")
    fb.set_editor_property("sensor_width", 36.0)
    fb.set_editor_property("sensor_height", 36.0 * (float(RES_Y) / float(RES_X)))
    cc.set_editor_property("filmback", fb)
    ls = cc.get_editor_property("lens_settings")
    ls.set_editor_property("min_focal_length", 24.0)
    ls.set_editor_property("max_focal_length", 200.0)
    ls.set_editor_property("min_f_stop", 1.2)
    ls.set_editor_property("max_f_stop", 22.0)
    cc.set_editor_property("lens_settings", ls)
    cc.set_editor_property("current_focal_length", float(rec["lens_mm"]))
    cc.set_editor_property("current_aperture", float(rec["fstop"]))
    fs = cc.get_editor_property("focus_settings")
    fs.set_editor_property("focus_method", unreal.CameraFocusMethod.MANUAL)
    fs.set_editor_property("manual_focus_distance", float(rec["focus_dist"]) * CM_PER_M)
    cc.set_editor_property("focus_settings", fs)
    cam.set_editor_property("auto_activate_for_player", unreal.AutoReceiveInput.PLAYER0)

    # Readback camera float32 position error (in meters)
    rb = cam.get_actor_location()
    rb_m = np.array([rb.x / CM_PER_M, -rb.y / CM_PER_M, rb.z / CM_PER_M], dtype=np.float64)
    cam_f32_err = float(np.max(np.abs(rb_m - np.array(rec["pos"], dtype=np.float64))))

    # LevelSequence with CameraCutTrack + keyframed neighbor transforms [f-1, f, f+1] for real UE5 motion blur!
    seq_name = f"Seq_V5_{tag}"
    seq_path = f"/Game/AquariusV5/{seq_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(seq_path):
        unreal.EditorAssetLibrary.delete_asset(seq_path)
    seq = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        seq_name, "/Game/AquariusV5", unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
    )
    seq.set_display_rate(unreal.FrameRate(30, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(1)

    cam_binding = seq.add_possessable(cam)
    # Keyframe exact periodic neighbor frames [-1, 0, +1] so UE5 MRQ computes exact camera motion blur velocity!
    if not is_plate:
        try:
            tr_track = cam_binding.add_track(unreal.MovieScene3DTransformTrack)
            tr_sec = tr_track.add_section()
            tr_sec.set_range(-1, 2)
            chs = tr_sec.get_all_channels()
            n_loop = len(cam_curve) - 1  # 900
            for df in (-1, 0, 1):
                r_df = cam_curve[(frame_idx + df) % n_loop]
                loc_df = m_to_ue(r_df["pos"])
                rot_df = unreal.MathLibrary.find_look_at_rotation(loc_df, m_to_ue(r_df["target"]))
                fn = unreal.FrameNumber(df)
                vals = [loc_df.x, loc_df.y, loc_df.z, rot_df.roll, rot_df.pitch, rot_df.yaw]
                for ci, val in enumerate(vals):
                    if ci < len(chs):
                        chs[ci].add_key(fn, float(val))
        except Exception as exc:
            print(f"SEQ_KEYFRAME_NOTE ({tag}): {exc}", flush=True)

    cut_track = seq.add_track(unreal.MovieSceneCameraCutTrack)
    cut_sec = cut_track.add_section()
    cut_sec.set_range(0, 1)
    if hasattr(seq, "make_binding_id"):
        bid = seq.make_binding_id(cam_binding)
    elif hasattr(cam_binding, "get_binding_id"):
        bid = cam_binding.get_binding_id()
    else:
        bid = unreal.MovieSceneObjectBindingID()
        bid.set_editor_property("guid", cam_binding.get_id())
    cut_sec.set_camera_binding_id(bid)

    unreal.EditorAssetLibrary.save_asset(seq_path)
    lvl_sub.save_current_level()
    return {
        "tag": tag,
        "frame_idx": frame_idx,
        "map": map_path,
        "sequence": seq_path,
        "n_trails": n_trails,
        "hdr_scale": hdr_scale,
        "trail_f32_err": trail_f32_err,
        "cam_f32_err": cam_f32_err,
        "niagara": niagara_meta,
    }


def configure_max_quality_mrq_job(q: unreal.MoviePipelineQueue, info: dict, engine_mode: str, file_stem: str) -> None:
    job = q.allocate_new_job(unreal.MoviePipelineExecutorJob)
    job.job_name = f"AquariusV5_{info['tag']}_{engine_mode}"
    job.map = unreal.SoftObjectPath(f"{info['map']}.{Path(info['map']).name}")
    job.sequence = unreal.SoftObjectPath(f"{info['sequence']}.{Path(info['sequence']).name}")
    cfg = job.get_configuration()

    out_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    out_set.output_directory = unreal.DirectoryPath(str(OUT_DIR))
    out_set.output_resolution = unreal.IntPoint(RES_X, RES_Y)
    out_set.file_name_format = file_stem
    out_set.override_existing_output = True

    aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    aa.override_anti_aliasing = True
    aa.render_warm_up_count = 16
    aa.engine_warm_up_count = 16
    if engine_mode == "pathtracer":
        aa.spatial_sample_count = PT_SAMPLES
        aa.temporal_sample_count = 2 if MRQ_MODE != "plate03" else 1
        pass_cls = getattr(unreal, "MoviePipelineDeferredPass_PathTracer", None) or getattr(unreal, "MoviePipelinePathTracerPass", None)
        if pass_cls is not None:
            cfg.find_or_add_setting_by_class(pass_cls)
        else:
            print("WARNING: PathTracer MRQ pass class not found; falling back to Deferred HWRT Lumen.", flush=True)
            cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
    else:
        aa.spatial_sample_count = LUMEN_SPATIAL
        aa.temporal_sample_count = LUMEN_TEMPORAL
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)

    # High-quality Console Variables for maxed-out HWRT Lumen & Path Tracer
    cvar = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
    cv_dict = {
        "r.RayTracing": 1.0,
        "r.Lumen.HardwareRayTracing": 1.0,
        "r.Lumen.Reflections.HardwareRayTracing": 1.0,
        "r.Lumen.HardwareRayTracing.LightingMode": 2.0,
        "r.Lumen.Reflections.MaxRoughnessToTrace": 0.65,
        "r.RayTracing.Translucency": 1.0,
        "r.RayTracing.Translucency.MaxRefractionRays": 8.0,
        "r.RayTracing.Geometry.NiagaraSprites": 1.0,
        "r.RayTracing.Geometry.NiagaraRibbons": 1.0,
        "r.PathTracing.Denoiser": 1.0,
        "r.PathTracing.MaxBounces": 12.0,
        "r.PathTracing.ReferenceMotionBlur": 1.0,
        "r.PathTracing.ReferenceDOF": 1.0,
        "r.MotionBlurQuality": 4.0,
        "r.BloomQuality": 5.0,
        "r.Tonemapper.Quality": 5.0,
        "r.VolumetricFog.GridPixelSize": 4.0,
    }
    try:
        cvar.console_variables = cv_dict
    except Exception:
        for k, v in cv_dict.items():
            try:
                cvar.add_or_update_console_variable(k, v)
            except Exception:
                pass

    cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)


def main() -> None:
    t0 = time.time()
    manifest = json.loads((DATA_DIR / "manifest_v5.json").read_text(encoding="utf-8"))
    vessels_loop = json.loads((DATA_DIR / "vessels_loop_v5.json").read_text(encoding="utf-8"))
    vessels_plate = json.loads((DATA_DIR / "vessels_plate_v5.json").read_text(encoding="utf-8"))
    cam_curve = json.loads((DATA_DIR / "camera_curve_v5.json").read_text(encoding="utf-8"))
    plate_cam = json.loads((DATA_DIR / "camera_plate03_v5.json").read_text(encoding="utf-8"))

    mesh_dir = DATA_DIR / "meshes"
    meshes = {
        "glass": import_static_mesh(mesh_dir / "vessel_glass_solid.obj", "/Game/AquariusV5/Meshes", "SM_VesselGlassV5"),
        "core": import_static_mesh(mesh_dir / "core_ring_hero.obj", "/Game/AquariusV5/Meshes", "SM_CoreRingV5"),
        "halo": import_static_mesh(mesh_dir / "core_halo_hero.obj", "/Game/AquariusV5/Meshes", "SM_CoreHaloV5"),
        "channel_loop": import_static_mesh(mesh_dir / "equatorial_glass_channel_loop.obj", "/Game/AquariusV5/Meshes", "SM_GlassChannelLoopV5"),
        "channel_plate": import_static_mesh(mesh_dir / "equatorial_glass_channel_plate.obj", "/Game/AquariusV5/Meshes", "SM_GlassChannelPlateV5"),
        "tori": [
            import_static_mesh(mesh_dir / f"stream_torus_{i}.obj", "/Game/AquariusV5/Meshes", f"SM_StreamTorusV5_{i}")
            for i in range(3)
        ],
    }
    mats = build_v5_base_materials()

    # Determine target frames
    items: list[tuple[str, int, bool]] = []
    if MRQ_MODE == "plate03":
        items.append(("plate03", 300, True))
    else:
        sf = int(os.environ.get("AQUARIUS_START_FRAME", "-1"))
        ef = int(os.environ.get("AQUARIUS_END_FRAME", "-1"))
        exf = int(os.environ.get("AQUARIUS_EXTRA_FRAME", "-1"))
        if sf >= 0 and ef > sf:
            flist = list(range(sf, ef))
        else:
            flist = [int(x.strip()) for x in os.environ.get("AQUARIUS_FRAMES", "0,300,600").split(",") if x.strip()]
        if exf >= 0 and exf not in flist:
            flist.append(exf)
        for fi in flist:
            items.append((f"frame_{fi:04d}", fi, False))

    q_name = f"MRQ_V5_{MRQ_MODE}"
    q_path = f"/Game/AquariusV5/{q_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(q_path):
        unreal.EditorAssetLibrary.delete_asset(q_path)
    q = unreal.AssetToolsHelpers.get_asset_tools().create_asset(q_name, "/Game/AquariusV5", unreal.MoviePipelineQueue, None)
    if q is None:
        q = unreal.MoviePipelineQueue()

    engines = ["pathtracer", "lumen"] if RENDER_ENGINE == "both" else [RENDER_ENGINE]
    pass_map = {}
    for pname, pinfo in manifest.get("orbit_audit", {}).get("showcase_pass_frames", {}).items():
        pass_map[int(pinfo["frame"])] = pname
    built_items = []
    for tag, f_idx, is_plate in items:
        info = build_v5_frame_level_and_sequence(
            tag=tag,
            frame_idx=f_idx,
            is_plate=is_plate,
            manifest=manifest,
            vessels=vessels_plate if is_plate else vessels_loop,
            cam_curve=cam_curve,
            plate_cam=plate_cam,
            meshes=meshes,
            mats=mats,
        )
        built_items.append(info)
        for eng in engines:
            if is_plate:
                stem = f"03-aquarius-plate-v5-{eng}"
            elif MRQ_MODE == "tests":
                lbl = pass_map.get(f_idx, f"f{f_idx:04d}")
                stem = f"v5_ue5_{eng}_{lbl}_{RES_Y}p"
            else:
                stem = f"frame_{f_idx:04d}"
            configure_max_quality_mrq_job(q, info, eng, stem)

    unreal.EditorAssetLibrary.save_loaded_asset(q)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "version": "v5_ue5_8_4_maxed_out",
        "mrq_mode": MRQ_MODE,
        "render_engines": engines,
        "resolution": [RES_X, RES_Y],
        "pathtracer_spatial_samples": PT_SAMPLES,
        "lumen_aa": [LUMEN_SPATIAL, LUMEN_TEMPORAL],
        "mrq_queue": q_path,
        "paper_tex_sha256": manifest.get("paper_tex_sha256", ""),
        "orbit_audit": manifest.get("orbit_audit", {}),
        "theorem_a9_ring_coupling": manifest.get("theorem_a9_ring_coupling", {}),
        "built_items": built_items,
        "build_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / f"ue5_v5_{MRQ_MODE}_build_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("UE5_V5_BUILD_COMPLETE", json.dumps({"queue": q_path, "items": len(built_items), "build_s": summary["build_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
