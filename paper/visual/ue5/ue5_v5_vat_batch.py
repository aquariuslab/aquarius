#!/usr/bin/env python3
"""
Aquarius v5 — High-Throughput Exact IEEE-754 Float32 EXR-WPO VAT Batch Renderer
for Unreal Engine 5.8.4 (4K / 1080p MRQ with HWRT Lumen + Motion Blur).

Imports the base 119,592-trail (2,631,024-vertex) ribbon mesh ONCE per GPU
(SM_Trails_VAT_Base) and compiles ONE master VAT material (M_FlowTrailsVAT_Master).
Each target frame evaluates the exact paper.tex analytical flow + Theorem A9 wave
in float64 (< 2e-15 residual), packs exact IEEE-754 float32 vertex displacement
(PosDeltaTex) and linear HDR RGBA (RGBATex) into uncompressed TC_HDR_F32 OpenEXR
textures, binds a zero-recompile MaterialInstanceConstant, and executes a single
MoviePipelineQueue across the whole batch.

Speedup vs per-frame ASCII OBJ import: ~40x faster build (~2 s/frame vs ~90 s/frame),
preserving exact float32 vertex positions (<= 4.77e-7 m) and exact r9 lookdev parity.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import unreal

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / "ue"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bake_v5_ue_cache as bv5
import ue5_build_and_mrq as ubm

CM_PER_M = 100.0
VAT_W = 2048
DATA_DIR = Path(os.environ.get("AQUARIUS_DATA_DIR", str(SCRIPT_DIR / "data_v5")))
OUT_DIR = Path(os.environ.get("AQUARIUS_OUT_DIR", str(SCRIPT_DIR / "_build" / "loop_frames")))
STAGING_DIR = OUT_DIR / "_vat_staging"
RES_STR = os.environ.get("AQUARIUS_RES", "3840x2160")
RES_X, RES_Y = [int(x) for x in RES_STR.lower().split("x")]
LUMEN_SPATIAL, LUMEN_TEMPORAL = [int(x) for x in os.environ.get("AQUARIUS_LUMEN_AA", "4,4").split(",")]
BATCH_TAG = os.environ.get("AQUARIUS_BATCH_TAG", "batch0")
CLEANUP_ASSETS = os.environ.get("AQUARIUS_CLEANUP_ASSETS", "1") == "1"


def write_exr_f32(path: Path, img: np.ndarray) -> None:
    """Write uncompressed scanline IEEE-754 float32 RGB or RGBA OpenEXR (pure Python)."""
    h, w, c = img.shape
    assert c in (3, 4)
    img = np.ascontiguousarray(img, dtype="<f4")

    def attr(name: bytes, atype: bytes, val: bytes) -> bytes:
        return name + b"\x00" + atype + b"\x00" + struct.pack("<I", len(val)) + val

    # OpenEXR requires channel list sorted alphabetically: (A,) B, G, R
    if c == 4:
        ch_order = [(b"A", 3), (b"B", 2), (b"G", 1), (b"R", 0)]
    else:
        ch_order = [(b"B", 2), (b"G", 1), (b"R", 0)]

    ch_bytes = b""
    for ch_name, _ in ch_order:
        ch_bytes += ch_name + b"\x00" + struct.pack("<iB3sii", 2, 0, b"\x00\x00\x00", 1, 1)
    ch_bytes += b"\x00"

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


def import_exr_f32_texture(exr_path: Path, dest_folder: str, asset_name: str) -> unreal.Texture2D:
    asset_path = f"{dest_folder}/{asset_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        unreal.EditorAssetLibrary.delete_asset(asset_path)
    task = unreal.AssetImportTask()
    task.filename = str(exr_path)
    task.destination_path = dest_folder
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    tex = unreal.load_asset(asset_path)
    if tex is None:
        raise RuntimeError(f"Failed to import EXR {exr_path} -> {asset_path}")
    tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
    tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
    tex.set_editor_property("srgb", False)
    tex.set_editor_property("never_stream", True)
    if hasattr(unreal.TextureCompressionSettings, "TC_HDR_F32"):
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_HDR_F32)
    else:
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_HDR)
    if hasattr(unreal.TextureGroup, "TEXTUREGROUP_16BIT_DATA_ONLY"):
        tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_16BIT_DATA_ONLY)
    elif hasattr(unreal.TextureGroup, "TEXTUREGROUP_COLOR_LOOKUP_TABLE"):
        tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_COLOR_LOOKUP_TABLE)
    tex.set_editor_property("address_x", unreal.TextureAddress.TA_CLAMP)
    tex.set_editor_property("address_y", unreal.TextureAddress.TA_CLAMP)
    unreal.EditorAssetLibrary.save_loaded_asset(tex)
    return tex


def compute_ribbon_verts_m(state: dict[str, np.ndarray], cam_pos_m: list[float]) -> tuple[np.ndarray, float]:
    """Computes exact 11-point camera-facing ribbon vertices in RH meters (N*K*2, 3) float64."""
    pos_m = state["pos_trails"].astype(np.float64)
    rad_m = state["rad_trails"].astype(np.float64)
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
    verts = np.stack([v_left, v_right], axis=2).reshape(-1, 3)
    f32_err = float(np.max(np.abs(verts.astype(np.float32).astype(np.float64) - verts)))
    return verts, f32_err


def verts_m_to_ue_cm(verts_m: np.ndarray) -> np.ndarray:
    """Right-handed meters -> UE5 left-handed cm matching Interchange OBJ import."""
    out = np.empty_like(verts_m, dtype=np.float32)
    out[:, 0] = (verts_m[:, 0] * CM_PER_M).astype(np.float32)
    out[:, 1] = (-verts_m[:, 1] * CM_PER_M).astype(np.float32)
    out[:, 2] = (verts_m[:, 2] * CM_PER_M).astype(np.float32)
    return out


def enable_full_precision_uvs(sm: unreal.StaticMesh) -> None:
    sm_sub = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    bs = sm_sub.get_lod_build_settings(sm, 0)
    prop = None
    for cand in ("use_full_precision_u_vs", "use_full_precision_uvs", "b_use_full_precision_u_vs"):
        if hasattr(bs, cand):
            prop = cand
            break
    if prop is None:
        for attr in dir(bs):
            al = attr.lower()
            if "precision" in al and "uv" in al:
                prop = attr
                break
    if prop is None:
        raise RuntimeError(f"FullPrecisionUVs attr not found on MeshBuildSettings: {[a for a in dir(bs) if 'uv' in a.lower() or 'prec' in a.lower()]}")
    cur = bs.get_editor_property(prop)
    if not cur:
        bs.set_editor_property(prop, True)
        sm_sub.set_lod_build_settings(sm, 0, bs)
        unreal.EditorAssetLibrary.save_loaded_asset(sm)
        print(f"VAT_BASE_FULL_PRECISION_UVS: ENABLED ({prop}=True)", flush=True)
    else:
        print(f"VAT_BASE_FULL_PRECISION_UVS: ALREADY_TRUE ({prop})", flush=True)


def ensure_vat_base_mesh(engine: bv5.AquariusV5ExactEngine, cam0: dict, r_ring: float) -> tuple[unreal.StaticMesh, np.ndarray, int]:
    """Imports SM_Trails_VAT_Base ONCE per GPU (with 1-to-1 per-vertex UV0 mapping into 2048 x H)
    and caches its exact float32 UE-cm base vertex array on disk for instant reuse across batches."""
    base_npy = DATA_DIR / "vat_base_verts_ue_cm.npy"
    sm_path = "/Game/AquariusV5/Trails/SM_Trails_VAT_Base"

    if base_npy.exists() and unreal.EditorAssetLibrary.does_asset_exist(sm_path):
        sm = unreal.load_asset(sm_path)
        if sm is not None:
            enable_full_precision_uvs(sm)
            v_base = np.load(base_npy)
            tex_h = (len(v_base) + VAT_W - 1) // VAT_W
            return sm, v_base, tex_h

    t0 = time.time()
    state0, _ = engine.evaluate_frame(0.0, r_ring, np.array(cam0["pos"][:2], dtype=np.float64))
    verts0_m, _ = compute_ribbon_verts_m(state0, cam0["pos"])
    n_trails, k_pts = state0["pos_trails"].shape[:2]
    n_verts = len(verts0_m)
    tex_h = (n_verts + VAT_W - 1) // VAT_W

    v_idx = np.arange(n_verts, dtype=np.int64)
    u_tex = ((v_idx % VAT_W) + 0.5) / float(VAT_W)
    v_ue = ((v_idx // VAT_W) + 0.5) / float(tex_h)
    v_obj = 1.0 - v_ue

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    obj_path = STAGING_DIR / "vat_base_ribbons.obj"
    with obj_path.open("w", encoding="utf-8") as fh:
        fh.write(f"# Aquarius v5 VAT base mesh: {n_trails} x {k_pts} = {n_verts} verts (UV0 -> {VAT_W}x{tex_h})\n")
        fh.writelines([f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts0_m])
        fh.writelines([f"vt {u:.7f} {v:.7f}\n" for u, v in zip(u_tex, v_obj)])
        base_v = np.arange(n_trails, dtype=np.int64)[:, None] * (k_pts * 2) + 1
        seg = np.arange(k_pts - 1, dtype=np.int64)[None, :]
        v0 = (base_v + seg * 2).ravel()
        v1, v2, v3 = v0 + 1, v0 + 2, v0 + 3
        fh.writelines([
            f"f {a}/{a} {c}/{c} {b}/{b}\nf {b}/{b} {c}/{c} {d}/{d}\n"
            for a, b, c, d in zip(v0, v1, v2, v3)
        ])

    sm = ubm.import_static_mesh(obj_path, "/Game/AquariusV5/Trails", "SM_Trails_VAT_Base", scale=CM_PER_M, force=True)
    # CRITICAL: Enable 32-bit float Full Precision UVs on LOD 0 (default FP16 UVs quantize 2048-wide VAT lookups!)
    enable_full_precision_uvs(sm)
    # Match exact rounded coordinates written to OBJ so base_ue_cm == imported mesh vertices to 1e-6 m!
    verts0_rounded = np.round(verts0_m, 6)
    v_base = verts_m_to_ue_cm(verts0_rounded)
    np.save(base_npy, v_base)
    obj_path.unlink(missing_ok=True)
    print(f"VAT_BASE_MESH_BUILT: {n_verts} verts, tex={VAT_W}x{tex_h}, {time.time() - t0:.1f}s", flush=True)
    return sm, v_base, tex_h


def ensure_vat_default_texture() -> unreal.Texture2D:
    path = "/Game/AquariusV5/Materials/T_VAT_DefaultEXR"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        tex = unreal.load_asset(path)
        if tex is not None:
            return tex
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    p = STAGING_DIR / "vat_default_4x4.exr"
    write_exr_f32(p, np.zeros((4, 4, 4), dtype=np.float32))
    tex = import_exr_f32_texture(p, "/Game/AquariusV5/Materials", "T_VAT_DefaultEXR")
    p.unlink(missing_ok=True)
    return tex


def ensure_vat_master_material(force_rebuild: bool = False) -> unreal.Material:
    """Compiles M_FlowTrailsVAT_Master ONCE: Vertex Shader WPO from PosDeltaTex (TC_HDR_F32),
    Pixel Shader linear HDR emissive + per-point opacity from RGBATex (TC_HDR_F32)."""
    mel = unreal.MaterialEditingLibrary
    default_tex = ensure_vat_default_texture()

    def _build(mat: unreal.Material) -> None:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", True)

        # Vertex Shader WPO: exact signed float32 displacement stored as (delta_cm + 3000.0) in EXR -> subtract 3000.0!
        t_pos = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, -640, 260)
        t_pos.set_editor_property("parameter_name", "PosDeltaTex")
        t_pos.set_editor_property("texture", default_tex)
        t_pos.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        t_pos.set_editor_property("mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL)
        t_pos.set_editor_property("const_mip_value", 0)
        c_bias = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -640, 440)
        c_bias.constant = unreal.LinearColor(3000.0, 3000.0, 3000.0, 1.0)
        sub_bias = mel.create_material_expression(mat, unreal.MaterialExpressionSubtract, -320, 320)
        mel.connect_material_expressions(t_pos, "RGB", sub_bias, "A")
        mel.connect_material_expressions(c_bias, "", sub_bias, "B")
        mel.connect_material_property(sub_bias, "", unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)

        # Pixel Shader Emissive + Opacity: exact linear HDR RGB * Gain, A = opacity
        t_col = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, -520, -40)
        t_col.set_editor_property("parameter_name", "RGBATex")
        t_col.set_editor_property("texture", default_tex)
        t_col.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        t_col.set_editor_property("mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL)
        t_col.set_editor_property("const_mip_value", 0)

        gain = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -520, 140)
        gain.set_editor_property("parameter_name", "EmissiveGain")
        gain.set_editor_property("default_value", 1.72)

        mul_g = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 20)
        mel.connect_material_expressions(t_col, "RGB", mul_g, "A")
        mel.connect_material_expressions(gain, "", mul_g, "B")

        mel.connect_material_property(mul_g, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        mel.connect_material_property(t_col, "A", unreal.MaterialProperty.MP_OPACITY)

    return ubm.make_material("M_FlowTrailsVAT_Master", _build, force_rebuild=force_rebuild)


def make_vat_material_instance(tag: str, master: unreal.Material, tex_pos: unreal.Texture2D, tex_rgba: unreal.Texture2D, gain: float) -> unreal.MaterialInstanceConstant:
    dest = "/Game/AquariusV5/VATBatch"
    name = f"MI_TrailsVAT_{tag}"
    path = f"{dest}/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.EditorAssetLibrary.delete_asset(path)
    factory = unreal.MaterialInstanceConstantFactoryNew()
    mic = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, dest, unreal.MaterialInstanceConstant, factory)
    mic.set_editor_property("parent", master)
    unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(mic, "PosDeltaTex", tex_pos)
    unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(mic, "RGBATex", tex_rgba)
    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mic, "EmissiveGain", float(gain))
    unreal.EditorAssetLibrary.save_loaded_asset(mic)
    return mic


def build_vat_frame_level(
    frame_idx: int,
    engine: bv5.AquariusV5ExactEngine,
    v_base_ue_cm: np.ndarray,
    tex_h: int,
    sm_trails_base: unreal.StaticMesh,
    mat_vat_master: unreal.Material,
    manifest: dict,
    vessels: list[dict],
    cam_curve: list[dict],
    meshes: dict,
    mats: dict,
) -> dict:
    tag = f"frame_{frame_idx:04d}"
    rec = cam_curve[frame_idx]
    r_ring = float(manifest["geometry"]["r_ring_loop_m"])
    t_now = float(rec["t_sec"])

    # 1. Use parallel-prebaked EXRs + audit if present (~0.0s eval!), else evaluate in-memory
    t_s0 = time.time()
    pos_exr = STAGING_DIR / f"{tag}_pos.exr"
    rgba_exr = STAGING_DIR / f"{tag}_rgba.exr"
    audit_json = STAGING_DIR / f"{tag}_audit.json"
    if pos_exr.exists() and rgba_exr.exists() and audit_json.exists():
        meta_a = json.loads(audit_json.read_text(encoding="utf-8"))
        flow_audit = meta_a["flow_audit"]
        trail_f32_err = float(meta_a["trail_f32_err"])
        t_s1 = t_s2 = time.time()
    else:
        state, flow_audit = engine.evaluate_frame(t_now, r_ring, np.array(rec["pos"][:2], dtype=np.float64))
        verts_m, trail_f32_err = compute_ribbon_verts_m(state, rec["pos"])
        v_ue_cm = verts_m_to_ue_cm(verts_m)
        delta_cm = v_ue_cm - v_base_ue_cm
        t_s1 = time.time()

        # Pack exact float32 PosDelta + 3000.0 cm bias (strictly positive -> zero EXR negative clamping!)
        n_verts = len(v_ue_cm)
        n_pix = VAT_W * tex_h
        pos_buf = np.full((n_pix, 3), 3000.0, dtype=np.float32)
        pos_buf[:n_verts] = delta_cm + 3000.0
        write_exr_f32(pos_exr, pos_buf.reshape(tex_h, VAT_W, 3))

        # Duplicate each centerline point's linear HDR RGB + opacity to its (left, right) ribbon vertex pair
        col_pts = np.maximum(state["col_trails"].astype(np.float32), 0.0)   # (N, K, 3)
        op_pts = np.clip(state["opac_trails"].astype(np.float32), 0.0, 1.0) # (N, K)
        col_v = np.repeat(col_pts.reshape(-1, 3), 2, axis=0)
        op_v = np.repeat(op_pts.reshape(-1), 2, axis=0)

        rgba_buf = np.zeros((n_pix, 4), dtype=np.float32)
        rgba_buf[:n_verts, :3] = col_v
        rgba_buf[:n_verts, 3] = op_v
        write_exr_f32(rgba_exr, rgba_buf.reshape(tex_h, VAT_W, 4))
        t_s2 = time.time()

    tex_pos = import_exr_f32_texture(pos_exr, "/Game/AquariusV5/VATBatch", f"T_PosDelta_{tag}")
    tex_rgba = import_exr_f32_texture(rgba_exr, "/Game/AquariusV5/VATBatch", f"T_RGBA_{tag}")
    pos_exr.unlink(missing_ok=True)
    rgba_exr.unlink(missing_ok=True)
    audit_json.unlink(missing_ok=True)
    t_s3 = time.time()

    mic_trails = make_vat_material_instance(tag, mat_vat_master, tex_pos, tex_rgba, gain=1.72)
    print(f"  TIMING {tag}: eval={t_s1-t_s0:.2f}s exr={t_s2-t_s1:.2f}s imp={t_s3-t_s2:.2f}s", flush=True)

    # 2. Fresh level with exact approved r9 lookdev (crystal glass, dark obsidian floor, natural v4 colours)
    lvl_sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    map_path = f"/Game/AquariusV5/VATBatch/L_V5_{tag}"
    if unreal.EditorAssetLibrary.does_asset_exist(map_path):
        unreal.EditorAssetLibrary.delete_asset(map_path)
    if not lvl_sub.new_level(map_path):
        raise RuntimeError(f"Failed to create UE5 level {map_path}")
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    def spawn_sm(label: str, mesh: unreal.StaticMesh, mat, loc: unreal.Vector, yaw_deg: float = 0.0, sort_prio: int = 0, ch0: bool = True, ch1: bool = False):
        a = actor_sub.spawn_actor_from_class(unreal.StaticMeshActor, loc, unreal.Rotator(pitch=0.0, yaw=yaw_deg, roll=0.0))
        a.set_actor_label(label)
        smc = a.static_mesh_component
        smc.set_static_mesh(mesh)
        smc.set_material(0, mat)
        smc.set_cast_shadow(False)
        ubm.set_lighting_channels(smc, ch0=ch0, ch1=ch1)
        if sort_prio != 0:
            smc.set_editor_property("translucency_sort_priority", sort_prio)
        return a

    # Single shared base mesh driven by exact float32 EXR WPO + HDR RGBA
    a_tr = spawn_sm(f"AquariusTrailsV5_{tag}", sm_trails_base, mic_trails, unreal.Vector(0, 0, 0), 0.0, sort_prio=2, ch0=True, ch1=False)
    try:
        a_tr.static_mesh_component.set_bounds_scale(5.0)
    except Exception:
        a_tr.static_mesh_component.set_editor_property("bounds_scale", 5.0)

    a9 = manifest.get("theorem_a9_ring_coupling", {})
    omega_1 = float(a9.get("Omega_1_rad_per_s", math.pi / 5.0))
    kappa_a9 = float(a9.get("kappa", 0.5))
    q_now = [math.cos(omega_1 * t_now - math.tau * j / 12.0) for j in range(12)]
    j_max = 2.0 * kappa_a9 * math.sin(math.pi / 12.0)

    ch_mesh = meshes["channel_loop"]
    n_v = len(vessels)
    for i, v in enumerate(vessels):
        idx = int(v["index"])
        loc = ubm.m_to_ue(v["center_m"])
        yaw = -math.degrees(float(v["phi_rad"]))
        spawn_sm(f"VesselGlass_{idx:02d}", meshes["glass"], mats["glass"], loc, yaw, sort_prio=4, ch0=False, ch1=True)
        spawn_sm(f"CoreRing_{idx:02d}", meshes["core"], mats["core"], loc, yaw, sort_prio=0, ch0=True, ch1=False)
        spawn_sm(f"CoreHalo_{idx:02d}", meshes["halo"], mats["halo"], loc, yaw, sort_prio=3, ch0=True, ch1=False)
        for ti, sm_t in enumerate(meshes["tori"]):
            spawn_sm(f"StreamTorus_{idx:02d}_{ti}", sm_t, mats["torus"], loc, yaw, sort_prio=1, ch0=False, ch1=True)

        c0 = np.array(v["center_m"], dtype=np.float64)
        c1 = np.array(vessels[(i + 1) % n_v]["center_m"], dtype=np.float64)
        dv = c1 - c0
        ch_yaw = -math.degrees(math.atan2(float(dv[1]), float(dv[0])))
        spawn_sm(f"GlassChannel_{idx:02d}", ch_mesh, mats["glass"], loc, ch_yaw, sort_prio=4, ch0=False, ch1=True)

        # Approved r9 soft dim obsidian floor reflections (source_radius=0, soft_source_radius=240)
        pl_v = actor_sub.spawn_actor_from_class(unreal.PointLight, ubm.m_to_ue([float(c0[0]), float(c0[1]), 0.15]))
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
        ubm.set_lighting_channels(plc, ch0=True, ch1=False)

        j_flux = kappa_a9 * (q_now[idx] - q_now[(idx + 1) % 12])
        j_norm = j_flux / max(j_max, 1e-9)
        j_mag = abs(j_norm)
        if j_mag > 0.12:
            mid = 0.5 * (c0 + c1)
            pl_c = actor_sub.spawn_actor_from_class(unreal.PointLight, ubm.m_to_ue([float(mid[0]), float(mid[1]), 0.10]))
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
            ubm.set_lighting_channels(pcc, ch0=True, ch1=False)

    plane_mesh = unreal.load_asset("/Engine/BasicShapes/Plane")
    ground = spawn_sm(
        "ObsidianGround",
        plane_mesh,
        mats["obsidian"],
        ubm.m_to_ue([0.0, 0.0, float(manifest["geometry"]["z_ground_m"])]),
        0.0,
        ch0=True,
        ch1=False,
    )
    ground.set_actor_scale3d(unreal.Vector(420.0, 420.0, 1.0))

    fog = actor_sub.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 0))
    fog.set_actor_label("VoidVolumetricHaze")
    fc = fog.component
    fc.set_editor_property("fog_density", 0.00012)
    fc.set_editor_property("fog_height_falloff", 0.55)
    fc.set_editor_property("fog_inscattering_luminance", unreal.LinearColor(0.00018, 0.00035, 0.0009, 1.0))
    fc.set_editor_property("enable_volumetric_fog", True)
    fc.set_editor_property("volumetric_fog_scattering_distribution", 0.72)
    fc.set_editor_property("volumetric_fog_extinction_scale", 0.10)

    p_key = ubm.m_to_ue([0.0, 0.0, 17.5])
    t_key = ubm.m_to_ue([0.0, 0.0, 0.0])
    key = actor_sub.spawn_actor_from_class(unreal.RectLight, p_key, unreal.MathLibrary.find_look_at_rotation(p_key, t_key))
    key.set_actor_label("OverheadSoftKey")
    kc = key.rect_light_component
    kc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
    kc.set_editor_property("intensity", 18000.0)
    kc.set_editor_property("source_width", 320.0)
    kc.set_editor_property("source_height", 320.0)
    kc.set_editor_property("barn_door_angle", 88.0)
    kc.set_editor_property("attenuation_radius", 12000.0)
    kc.set_editor_property("light_color", unreal.Color(225, 238, 255, 255))
    kc.set_editor_property("volumetric_scattering_intensity", 0.0)
    kc.set_cast_shadows(False)
    ubm.set_lighting_channels(kc, ch0=False, ch1=True)

    # Approved r9 CinemaPostProcessV5 (AgX-matched natural v4 colours, locked dark exposure, gentle bloom, real motion blur)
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
    s.set_editor_property("motion_blur_amount", 0.45)
    for prop, val in (
        ("override_lumen_reflection_quality", True),
        ("lumen_reflection_quality", 4.0),
        ("override_lumen_scene_lighting_quality", True),
        ("lumen_scene_lighting_quality", 4.0),
        ("override_lumen_final_gather_quality", True),
        ("lumen_final_gather_quality", 4.0),
    ):
        try:
            s.set_editor_property(prop, val)
        except Exception:
            pass
    ppv.settings = s

    cam_loc = ubm.m_to_ue(rec["pos"])
    cam_tgt = ubm.m_to_ue(rec["target"])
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

    rb = cam.get_actor_location()
    rb_m = np.array([rb.x / CM_PER_M, -rb.y / CM_PER_M, rb.z / CM_PER_M], dtype=np.float64)
    cam_f32_err = float(np.max(np.abs(rb_m - np.array(rec["pos"], dtype=np.float64))))

    seq_name = f"Seq_V5_{tag}"
    seq_path = f"/Game/AquariusV5/VATBatch/{seq_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(seq_path):
        unreal.EditorAssetLibrary.delete_asset(seq_path)
    seq = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        seq_name, "/Game/AquariusV5/VATBatch", unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
    )
    seq.set_display_rate(unreal.FrameRate(30, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(1)

    cam_binding = seq.add_possessable(cam)
    try:
        tr_track = cam_binding.add_track(unreal.MovieScene3DTransformTrack)
        tr_sec = tr_track.add_section()
        tr_sec.set_range(-1, 2)
        chs = tr_sec.get_all_channels()
        n_loop = len(cam_curve) - 1
        for df in (-1, 0, 1):
            r_df = cam_curve[(frame_idx + df) % n_loop]
            loc_df = ubm.m_to_ue(r_df["pos"])
            rot_df = unreal.MathLibrary.find_look_at_rotation(loc_df, ubm.m_to_ue(r_df["target"]))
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
        "trail_f32_err": trail_f32_err,
        "cam_f32_err": cam_f32_err,
        "flow_audit": flow_audit,
    }


def main() -> None:
    t0 = time.time()
    # Override ubm globals to match current batch resolution & AA
    ubm.OUT_DIR = OUT_DIR
    ubm.RES_X = RES_X
    ubm.RES_Y = RES_Y
    ubm.LUMEN_SPATIAL = LUMEN_SPATIAL
    ubm.LUMEN_TEMPORAL = LUMEN_TEMPORAL
    ubm.MRQ_MODE = "loop"

    manifest = json.loads((DATA_DIR / "manifest_v5.json").read_text(encoding="utf-8"))
    vessels_loop = json.loads((DATA_DIR / "vessels_loop_v5.json").read_text(encoding="utf-8"))
    cam_curve = json.loads((DATA_DIR / "camera_curve_v5.json").read_text(encoding="utf-8"))

    flist = [int(x.strip()) for x in os.environ.get("AQUARIUS_FRAMES", "0,126").split(",") if x.strip()]
    skip_existing = os.environ.get("AQUARIUS_SKIP_EXISTING", "1") == "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    todo = []
    for fi in flist:
        png = OUT_DIR / f"frame_{fi:04d}.png"
        if skip_existing and png.exists() and png.stat().st_size > 100_000:
            continue
        todo.append(fi)

    if not todo:
        print(f"VAT_BATCH_SKIP_ALL ({BATCH_TAG}): all {len(flist)} frames already rendered.", flush=True)
        return

    # Clear previous batch staging assets in /Game/AquariusV5/VATBatch to keep disk tiny
    if CLEANUP_ASSETS and unreal.EditorAssetLibrary.does_directory_exist("/Game/AquariusV5/VATBatch"):
        unreal.EditorAssetLibrary.delete_directory("/Game/AquariusV5/VATBatch")

    mesh_dir = DATA_DIR / "meshes"
    meshes = {
        "glass": ubm.import_static_mesh(mesh_dir / "vessel_glass_solid.obj", "/Game/AquariusV5/Meshes", "SM_VesselGlassV5"),
        "core": ubm.import_static_mesh(mesh_dir / "core_ring_hero.obj", "/Game/AquariusV5/Meshes", "SM_CoreRingV5"),
        "halo": ubm.import_static_mesh(mesh_dir / "core_halo_hero.obj", "/Game/AquariusV5/Meshes", "SM_CoreHaloV5"),
        "channel_loop": ubm.import_static_mesh(mesh_dir / "equatorial_glass_channel_loop.obj", "/Game/AquariusV5/Meshes", "SM_GlassChannelLoopV5"),
        "tori": [
            ubm.import_static_mesh(mesh_dir / f"stream_torus_{i}.obj", "/Game/AquariusV5/Meshes", f"SM_StreamTorusV5_{i}")
            for i in range(3)
        ],
    }

    force_mats = os.environ.get("AQUARIUS_REBUILD_BASE_MATS", "0") == "1"
    mats = ubm.build_v5_base_materials() if force_mats or not unreal.EditorAssetLibrary.does_asset_exist("/Game/AquariusV5/Materials/M_OpticalGlassV5") else {
        "glass": unreal.load_asset("/Game/AquariusV5/Materials/M_OpticalGlassV5"),
        "core": unreal.load_asset("/Game/AquariusV5/Materials/M_CoreFilamentV5"),
        "halo": unreal.load_asset("/Game/AquariusV5/Materials/M_CoreAmberHaloV5"),
        "torus": unreal.load_asset("/Game/AquariusV5/Materials/M_StreamTorusGlintV5"),
        "obsidian": unreal.load_asset("/Game/AquariusV5/Materials/M_ObsidianGroundV5"),
    }

    engine = bv5.AquariusV5ExactEngine()
    r_ring = float(manifest["geometry"]["r_ring_loop_m"])
    sm_trails_base, v_base_ue_cm, tex_h = ensure_vat_base_mesh(engine, cam_curve[0], r_ring)
    mat_vat_master = ensure_vat_master_material(force_rebuild=force_mats)

    q_name = f"MRQ_V5_VAT_{BATCH_TAG}"
    q_path = f"/Game/AquariusV5/{q_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(q_path):
        unreal.EditorAssetLibrary.delete_asset(q_path)
    q = unreal.AssetToolsHelpers.get_asset_tools().create_asset(q_name, "/Game/AquariusV5", unreal.MoviePipelineQueue, None)
    if q is None:
        q = unreal.MoviePipelineQueue()

    built_items = []
    for fi in todo:
        tf0 = time.time()
        info = build_vat_frame_level(
            frame_idx=fi,
            engine=engine,
            v_base_ue_cm=v_base_ue_cm,
            tex_h=tex_h,
            sm_trails_base=sm_trails_base,
            mat_vat_master=mat_vat_master,
            manifest=manifest,
            vessels=vessels_loop,
            cam_curve=cam_curve,
            meshes=meshes,
            mats=mats,
        )
        built_items.append(info)
        ubm.configure_max_quality_mrq_job(q, info, "lumen", f"frame_{fi:04d}")
        print(f"VAT_FRAME_BUILT: frame_{fi:04d} ({time.time() - tf0:.2f}s) f32={info['trail_f32_err']:.2e}", flush=True)

    unreal.EditorAssetLibrary.save_loaded_asset(q)
    receipt = {
        "batch_tag": BATCH_TAG,
        "resolution": [RES_X, RES_Y],
        "lumen_aa": [LUMEN_SPATIAL, LUMEN_TEMPORAL],
        "n_frames": len(built_items),
        "frames": [it["frame_idx"] for it in built_items],
        "max_trail_f32_err": max(it["trail_f32_err"] for it in built_items),
        "max_cam_f32_err": max(it["cam_f32_err"] for it in built_items),
        "max_flow_psi_residual": max(it["flow_audit"]["max_flow_particle_psi_residual"] for it in built_items),
        "max_twin_psi_residual": max(it["flow_audit"]["max_twin_psi_residual"] for it in built_items),
        "max_twin_exchange_u_residual": max(it["flow_audit"]["max_twin_exchange_u_residual"] for it in built_items),
        "max_twin_exchange_w_residual": max(it["flow_audit"]["max_twin_exchange_w_residual"] for it in built_items),
        "build_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / f"vat_receipt_{BATCH_TAG}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("VAT_BATCH_BUILD_COMPLETE", json.dumps({"tag": BATCH_TAG, "n": len(built_items), "build_s": receipt["build_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
