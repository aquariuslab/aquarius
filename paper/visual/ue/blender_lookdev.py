#!/usr/bin/env python3
"""Aquarius Cinema Lookdev & Renderer — v3 (Blender 5.2.5 Cycles OptiX).

Implements every v3 note from Fable using the exact engine-neutral data in `data/`:
  1. 12,180 coherent trails in hero Aquarius + 1,520 in each receding vessel (28,900 total),
     each tracing its exact 0.40 s curved path (11 exact points on Psi(u,w) = c_a, < 1e-12),
     ultra-thin with soft additive/translucent emission so overlaps accumulate smoothly
     into silky streamlines without clipping to white.
  2. Saturated v_z color law: deep incandescent amber rising, deep saturated cobalt falling,
     pale only right near v_z = 0, brightness growing with speed; receding vessels dimmed.
  3. Core ring r_* = R/sqrt(2) is unmistakably the hottest thing in frame: razor-thin
     white-hot filament + soft translucent warm amber halo (4x brighter than any trail)
     with Fog Glow bloom and subtle warm halation.
  4. Legible diagonal wheel wide composition (all 12 vessels separated, Aquarius close in
     lower-right third, dark breathing upper half).
  5. Slightly rougher polished obsidian floor (roughness 0.09–0.24) softening reflections.

Author: 🜘lmtlssss🜐
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Render Aquarius v3 Cycles OptiX lookdev stills.")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--stills", type=str, default="wide,equator_slab,close")
    ap.add_argument("--samples", type=int, default=144)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--device", type=str, default="OPTIX", choices=["OPTIX", "CUDA", "METAL", "CPU"])
    return ap.parse_args(argv)


def parse_obj_mesh(obj_path: Path, name: str) -> bpy.types.Mesh:
    verts, faces = [], []
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                faces.append(tuple(int(tok.split("/")[0]) - 1 for tok in line.split()[1:]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def make_optical_glass_material(name: str, is_hero: bool = True) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.985, 0.995, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.006 if is_hero else 0.012
    bsdf.inputs["IOR"].default_value = 1.517
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.58
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.30 if is_hero else 0.16
        bsdf.inputs["Coat Roughness"].default_value = 0.005
        bsdf.inputs["Coat IOR"].default_value = 1.54

    lp = nt.nodes.new("ShaderNodeLightPath")
    tr_shad = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_shad.inputs["Color"].default_value = (0.88, 0.94, 0.99, 1.0)
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    mul_s = nt.nodes.new("ShaderNodeMath")
    mul_s.operation = "MULTIPLY"
    mul_s.inputs[1].default_value = 0.62
    nt.links.new(lp.outputs["Is Shadow Ray"], mul_s.inputs[0])
    nt.links.new(mul_s.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(tr_shad.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])
    return mat


def make_water_volume_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    abs_n = nt.nodes.new("ShaderNodeVolumeAbsorption")
    abs_n.inputs["Color"].default_value = (0.36, 0.78, 0.92, 1.0)
    abs_n.inputs["Density"].default_value = 0.08
    scat_n = nt.nodes.new("ShaderNodeVolumeScatter")
    scat_n.inputs["Color"].default_value = (0.18, 0.54, 0.88, 1.0)
    scat_n.inputs["Density"].default_value = 0.0028
    scat_n.inputs["Anisotropy"].default_value = 0.74
    add_v = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(abs_n.outputs["Volume"], add_v.inputs[0])
    nt.links.new(scat_n.outputs["Volume"], add_v.inputs[1])
    nt.links.new(add_v.outputs["Shader"], out_n.inputs["Volume"])
    return mat


def make_stream_torus_glint_material(name: str, glint_strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    tr_n = nt.nodes.new("ShaderNodeBsdfTransparent")
    gl_n = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_n.inputs["Color"].default_value = (0.80, 0.92, 1.0, 1.0)
    gl_n.inputs["Roughness"].default_value = 0.03
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 5.4
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = glint_strength
    mix_n = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], mix_n.inputs["Fac"])
    nt.links.new(tr_n.outputs["BSDF"], mix_n.inputs[1])
    nt.links.new(gl_n.outputs["BSDF"], mix_n.inputs[2])
    nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])
    return mat


def make_core_filament_material(name: str, strength: float) -> bpy.types.Material:
    """White-hot core filament — 3 to 5x hotter than any trail."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.00, 0.94, 0.80, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def make_core_amber_halo_material(name: str, strength: float) -> bpy.types.Material:
    """Soft translucent warm amber heat halo sheathing the white-hot core filament."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.00, 0.36, 0.03, 1.0)
    em.inputs["Strength"].default_value = strength
    # Center-weighted soft radial falloff across tube cross-section: (1 - Facing)^2.4
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.50
    sub = nt.nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[0].default_value = 1.0
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.6
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.48
    add_s = nt.nodes.new("ShaderNodeAddShader")
    mix_e = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], sub.inputs[1])
    nt.links.new(sub.outputs["Value"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], mix_e.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix_e.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_e.inputs[2])
    nt.links.new(mix_e.outputs["Shader"], add_s.inputs[0])
    nt.links.new(tr.outputs["BSDF"], add_s.inputs[1])
    # Pure additive glow (Transparent + soft Emission) so core filament shines cleanly through!
    mix_out = nt.nodes.new("ShaderNodeMixShader")
    mix_out.inputs["Fac"].default_value = 0.5
    nt.links.new(tr.outputs["BSDF"], mix_out.inputs[1])
    nt.links.new(mix_e.outputs["Shader"], mix_out.inputs[2])
    nt.links.new(mix_out.outputs["Shader"], out_n.inputs["Surface"])
    return mat


def make_additive_trail_material(name: str, strength: float = 2.1, alpha_opacity: float = 0.38) -> bpy.types.Material:
    """Low-intensity translucent-additive glowing ribbon shader: overlapping trails sum
    smoothly into rich saturated amber & cobalt streamlines without clipping to white!"""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    at_n = nt.nodes.new("ShaderNodeAttribute")
    at_n.attribute_name = "col"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    # Mix Transparent (1 - alpha_opacity) with Emission (alpha_opacity) so rays pass through
    # overlapping ribbons and accumulate organically like volumetric luminous silk!
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    mix_s.inputs["Fac"].default_value = alpha_opacity
    nt.links.new(at_n.outputs["Color"], em.inputs["Color"])
    nt.links.new(tr.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])
    return mat


def make_obsidian_ground_material(name: str) -> bpy.types.Material:
    """Slightly rougher polished obsidian (roughness 0.09-0.24) so reflections soften
    elegantly and never double the visual clutter."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.0022, 0.0026, 0.0038, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.06
    bsdf.inputs["IOR"].default_value = 1.54
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.62
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.28
        bsdf.inputs["Coat Roughness"].default_value = 0.13

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.25
    n_macro.inputs["Detail"].default_value = 6.0
    n_macro.inputs["Roughness"].default_value = 0.60

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 5.0
    n_micro.inputs["Detail"].default_value = 8.0
    n_micro.inputs["Roughness"].default_value = 0.68

    mix_r = nt.nodes.new("ShaderNodeMix")
    mix_r.data_type = "FLOAT"
    mix_r.inputs["Factor"].default_value = 0.40

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = 0.78
    mr.inputs["To Min"].default_value = 0.095
    mr.inputs["To Max"].default_value = 0.245
    mr.clamp = True

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.030
    bump.inputs["Distance"].default_value = 0.0025

    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n_micro.inputs["Vector"])
    nt.links.new(n_macro.outputs["Fac"], mix_r.inputs["A"])
    nt.links.new(n_micro.outputs["Fac"], mix_r.inputs["B"])
    nt.links.new(mix_r.outputs["Result"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(n_micro.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    return mat


def make_volumetric_haze_material(name: str, z_ground: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sub_z = nt.nodes.new("ShaderNodeMath")
    sub_z.operation = "SUBTRACT"
    sub_z.inputs[1].default_value = z_ground
    max_z = nt.nodes.new("ShaderNodeMath")
    max_z.operation = "MAXIMUM"
    max_z.inputs[1].default_value = 0.0
    div_h = nt.nodes.new("ShaderNodeMath")
    div_h.operation = "DIVIDE"
    div_h.inputs[1].default_value = -4.0
    exp_h = nt.nodes.new("ShaderNodeMath")
    exp_h.operation = "EXPONENT"
    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.operation = "MULTIPLY"
    mul_d.inputs[1].default_value = 0.00032
    scat = nt.nodes.new("ShaderNodeVolumeScatter")
    scat.inputs["Color"].default_value = (0.38, 0.58, 0.92, 1.0)
    scat.inputs["Anisotropy"].default_value = 0.78
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], sub_z.inputs[0])
    nt.links.new(sub_z.outputs["Value"], max_z.inputs[0])
    nt.links.new(max_z.outputs["Value"], div_h.inputs[0])
    nt.links.new(div_h.outputs["Value"], exp_h.inputs[0])
    nt.links.new(exp_h.outputs["Value"], mul_d.inputs[0])
    nt.links.new(mul_d.outputs["Value"], scat.inputs["Density"])
    nt.links.new(scat.outputs["Volume"], out_n.inputs["Volume"])
    return mat


def setup_cinema_compositor(sc: bpy.types.Scene) -> None:
    """Warm halation Fog Glow + subtle glare streaks on the white-hot core ring."""
    sc.render.use_compositing = True
    ng = bpy.data.node_groups.new("AquariusCinemaCompV3", "CompositorNodeTree")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")

    # 1. Warm amber-gold Fog Glow halation around the blazing core ring (threshold high so only core blooms!)
    fog = ng.nodes.new("CompositorNodeGlare")
    fog.inputs["Type"].default_value = "Fog Glow"
    fog.inputs["Threshold"].default_value = 3.2
    if "Strength" in fog.inputs:
        fog.inputs["Strength"].default_value = 0.34
    if "Size" in fog.inputs:
        try:
            fog.inputs["Size"].default_value = 0.82
        except Exception:
            pass
    if "Tint" in fog.inputs:
        try:
            fog.inputs["Tint"].default_value = (1.00, 0.72, 0.36, 1.0)
        except Exception:
            pass

    # 2. Whisper-faint anamorphic-like glare on only the very hottest core highlights
    gl2 = ng.nodes.new("CompositorNodeGlare")
    gl2.inputs["Type"].default_value = "Bloom"
    gl2.inputs["Threshold"].default_value = 8.0
    if "Strength" in gl2.inputs:
        gl2.inputs["Strength"].default_value = 0.14

    out_n = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], fog.inputs["Image"])
    ng.links.new(fog.outputs["Image"], gl2.inputs["Image"])
    ng.links.new(gl2.outputs["Image"], out_n.inputs["Image"])
    sc.compositing_node_group = ng


def configure_cycles_device(sc: bpy.types.Scene, device_pref: str, samples: int) -> str:
    sc.render.engine = "CYCLES"
    sc.cycles_curves.shape = "ROUNDED" if hasattr(sc.cycles_curves, "shape") and "ROUNDED" in [i.identifier for i in sc.cycles_curves.bl_rna.properties["shape"].enum_items] else "THICK"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(sc.cycles, "denoising_input_passes"):
        sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    sc.cycles.max_bounces = 12
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 6
    sc.cycles.transmission_bounces = 12
    sc.cycles.transparent_max_bounces = 48  # crucial so overlapping translucent glowing trails never turn dark!
    sc.cycles.volume_bounces = 2
    sc.cycles.volume_step_rate = 1.5
    sc.cycles.volume_max_steps = 256
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = True
    sc.cycles.sample_clamp_indirect = 12.0
    sc.render.use_motion_blur = False  # 0.40 s curved trails already encode exact curved motion!

    chosen_name = "CPU"
    if device_pref != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for try_type in ([device_pref, "CUDA"] if device_pref == "OPTIX" else [device_pref]):
            try:
                prefs.compute_device_type = try_type
                prefs.refresh_devices()
                devs = [d for d in prefs.devices if d.type == try_type]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == try_type
                    sc.cycles.device = "GPU"
                    chosen_name = f"{try_type}: " + ", ".join(d.name for d in devs)
                    break
            except Exception as exc:
                print(f"Device init {try_type} skipped: {exc}", flush=True)
    if chosen_name == "CPU":
        sc.cycles.device = "CPU"
    return chosen_name


def build_base_scene(data_dir: Path) -> dict:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    vessels = json.loads((data_dir / "vessels.json").read_text(encoding="utf-8"))
    cam_curve = json.loads((data_dir / "camera_curve.json").read_text(encoding="utf-8"))
    mesh_dir = data_dir / "meshes"

    sc = bpy.context.scene
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Punchy"
    sc.view_settings.exposure = 0.05

    if sc.world is None:
        sc.world = bpy.data.worlds.new("AquariusVoid")
    bg = sc.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.00015, 0.00030, 0.00075, 1.0)
        bg.inputs[1].default_value = 1.0

    col = bpy.data.collections.new("AquariusCinemaV3")
    sc.collection.children.link(col)

    m_glass = parse_obj_mesh(mesh_dir / "vessel_glass_solid.obj", "VesselGlassMesh")
    m_water = parse_obj_mesh(mesh_dir / "vessel_water.obj", "VesselWaterMesh")
    m_core_h = parse_obj_mesh(mesh_dir / "core_ring_hero.obj", "CoreRingHeroMesh")
    m_halo_h = parse_obj_mesh(mesh_dir / "core_halo_hero.obj", "CoreHaloHeroMesh")
    m_core_b = parse_obj_mesh(mesh_dir / "core_ring_bg.obj", "CoreRingBgMesh")
    m_halo_b = parse_obj_mesh(mesh_dir / "core_halo_bg.obj", "CoreHaloBgMesh")
    m_tori = [parse_obj_mesh(mesh_dir / f"stream_torus_{i}.obj", f"StreamTorusMesh_{i}") for i in range(3)]

    mat_glass_h = make_optical_glass_material("OpticalGlassHero", True)
    mat_glass_b = make_optical_glass_material("OpticalGlassBg", False)
    mat_water = make_water_volume_material("WaterParticipatingMedium")
    # Core ring is 3-5x hotter than any trail: blazing white-hot filament + warm amber halo!
    mat_core_h = make_core_filament_material("CoreFilamentHero", strength=420.0)
    mat_halo_h = make_core_amber_halo_material("CoreAmberHaloHero", strength=18.0)
    mat_core_b = make_core_filament_material("CoreFilamentBg", strength=115.0)
    mat_halo_b = make_core_amber_halo_material("CoreAmberHaloBg", strength=5.5)
    mat_tori = [
        make_stream_torus_glint_material("StreamTorusGlint_0", 0.055),
        make_stream_torus_glint_material("StreamTorusGlint_1", 0.042),
        make_stream_torus_glint_material("StreamTorusGlint_2", 0.032),
    ]

    m_glass_h = m_glass.copy(); m_glass_h.materials.append(mat_glass_h)
    m_glass_b = m_glass.copy(); m_glass_b.materials.append(mat_glass_b)
    m_water.materials.append(mat_water)
    m_core_h.materials.append(mat_core_h)
    m_halo_h.materials.append(mat_halo_h)
    m_core_b.materials.append(mat_core_b)
    m_halo_b.materials.append(mat_halo_b)
    for mt, mat_t in zip(m_tori, mat_tori):
        mt.materials.append(mat_t)

    aq_glass_obj = None
    for v in vessels:
        idx = v["index"]
        is_aq = v["is_aquarius"]
        loc = tuple(v["center_m"])
        rot = (0.0, 0.0, float(v["phi_rad"]))

        vg = bpy.data.objects.new(f"VesselGlass_{idx:02d}", m_glass_h if is_aq else m_glass_b)
        vg.location, vg.rotation_euler = loc, rot
        vg.cycles.is_caustics_caster = True
        col.objects.link(vg)
        if is_aq:
            aq_glass_obj = vg

        vw = bpy.data.objects.new(f"VesselWater_{idx:02d}", m_water)
        vw.location, vw.rotation_euler = loc, rot
        vw.visible_shadow = False
        col.objects.link(vw)

        vc = bpy.data.objects.new(f"CoreRing_{idx:02d}", m_core_h if is_aq else m_core_b)
        vc.location, vc.rotation_euler = loc, rot
        col.objects.link(vc)

        vh = bpy.data.objects.new(f"CoreHalo_{idx:02d}", m_halo_h if is_aq else m_halo_b)
        vh.location, vh.rotation_euler = loc, rot
        vh.visible_shadow = False
        col.objects.link(vh)

        if is_aq or idx in (9, 11):
            for ti, mt in enumerate(m_tori):
                vt = bpy.data.objects.new(f"StreamTorus_{idx:02d}_{ti}", mt)
                vt.location, vt.rotation_euler = loc, rot
                vt.visible_shadow = False
                col.objects.link(vt)

    z_ground = float(manifest["geometry"]["z_ground_m"])
    bpy.ops.mesh.primitive_plane_add(size=240.0, location=(0.0, 0.0, z_ground))
    ground = bpy.context.active_object
    ground.name = "ObsidianGround"
    for c in list(ground.users_collection):
        c.objects.unlink(ground)
    col.objects.link(ground)
    ground.data.materials.append(make_obsidian_ground_material("PolishedObsidianV3"))
    ground.cycles.is_caustics_receiver = True

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z_ground + 8.0))
    haze = bpy.context.active_object
    haze.name = "VolumetricVoidHaze"
    haze.scale = (76.0, 76.0, 16.0)
    for c in list(haze.users_collection):
        c.objects.unlink(haze)
    col.objects.link(haze)
    haze.data.materials.append(make_volumetric_haze_material("VoidHazeVolume", z_ground))
    haze.visible_shadow = False

    def add_area(name: str, loc, target, energy: float, size: float, rgb, spread_deg: float = 90.0, caustic: bool = False) -> None:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.shape = "DISK"
        ld.energy = energy
        ld.size = size
        ld.color = rgb
        ld.spread = math.radians(spread_deg)
        if hasattr(ld, "cycles") and hasattr(ld.cycles, "is_caustics_light"):
            ld.cycles.is_caustics_light = caustic
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        col.objects.link(lo)

    add_area("KeyHighBack", (-11.0, 16.0, 15.5), (5.5, -1.0, -0.4), 6800.0, 2.4, (0.94, 0.96, 1.0), 34.0, True)
    sp_d = bpy.data.lights.new(name="AquariusCausticKey", type="SPOT")
    sp_d.energy = 6400.0
    sp_d.shadow_soft_size = 0.25
    sp_d.spot_size = math.radians(30.0)
    sp_d.spot_blend = 0.55
    sp_d.color = (0.95, 0.97, 1.0)
    if hasattr(sp_d, "cycles") and hasattr(sp_d.cycles, "is_caustics_light"):
        sp_d.cycles.is_caustics_light = True
    sp_o = bpy.data.objects.new("AquariusCausticKey", sp_d)
    sp_o.location = (3.5, 9.5, 11.5)
    sp_o.rotation_euler = (Vector((8.4, 0.0, -0.4)) - Vector(sp_o.location)).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(sp_o)

    # Restrained grazing cool rims (no circular disk glare in close-up)
    add_area("CoolRimNorth", (14.0, 18.0, 7.5), (4.5, 0.0, 0.0), 1200.0, 6.5, (0.42, 0.70, 1.0), 50.0)
    add_area("CoolRimWest", (-20.0, -11.0, 7.0), (-2.0, 0.0, 0.0), 1400.0, 8.0, (0.36, 0.64, 1.0), 55.0)

    cam_d = bpy.data.cameras.new("AquariusCinemaCam")
    cam_d.type = "PERSP"
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.1
    cam_d.clip_end = 300.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_blades = 9
    cam_o = bpy.data.objects.new("AquariusCinemaCam", cam_d)
    col.objects.link(cam_o)
    sc.camera = cam_o

    # Translucent-additive glowing curved trail object
    hc = bpy.data.hair_curves.new("AquariusFlowTrails")
    mat_trails = make_additive_trail_material("FlowTrailsAdditiveEmit", strength=2.2, alpha_opacity=0.38)
    hc.materials.append(mat_trails)
    trails_obj = bpy.data.objects.new("AquariusFlowTrails", hc)
    trails_obj.visible_shadow = False
    col.objects.link(trails_obj)

    setup_cinema_compositor(sc)

    n_out = len(aq_glass_obj.data.vertices) // 2
    v_buf = np.zeros(len(aq_glass_obj.data.vertices) * 3, dtype=np.float32)
    aq_glass_obj.data.vertices.foreach_get("co", v_buf)
    v_out = v_buf.reshape(-1, 3)[:n_out].astype(np.float64)
    r_v, h_v = float(manifest["geometry"]["vessel_radius_m"]), float(manifest["geometry"]["vessel_semi_height_m"])
    wall_f32_err = float(np.max(np.abs((v_out[:, 0] / r_v) ** 2 + (v_out[:, 1] / r_v) ** 2 + (v_out[:, 2] / h_v) ** 2 - 1.0)))
    assert wall_f32_err < 5e-6

    return {"manifest": manifest, "cam_curve": cam_curve, "cam_obj": cam_o, "trails_obj": trails_obj, "wall_f32_err": wall_f32_err}


def load_still_trails(trails_obj: bpy.types.Object, npz_path: Path) -> tuple[int, float]:
    arr = np.load(npz_path)
    pos = arr["pos_trails"].astype(np.float32)  # (N, K, 3)
    col = arr["col_trails"].astype(np.float32)  # (N, K, 3)
    rad = arr["rad_trails"].astype(np.float32)  # (N, K)
    n_p, k_pts = pos.shape[0], pos.shape[1]

    old_mat = trails_obj.data.materials[0]
    hc = bpy.data.hair_curves.new(f"Trails_{npz_path.stem}")
    hc.add_curves([k_pts] * n_p)
    hc.points.foreach_set("position", pos.ravel())
    hc.points.foreach_set("radius", rad.ravel())

    rgba = np.ones((n_p * k_pts, 4), dtype=np.float32)
    rgba[:, :3] = col.reshape(-1, 3)
    col_attr = hc.attributes.new(name="col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())
    hc.materials.append(old_mat)

    old_hc = trails_obj.data
    trails_obj.data = hc
    bpy.data.hair_curves.remove(old_hc)

    chk = np.zeros(n_p * k_pts * 3, dtype=np.float32)
    hc.points.foreach_get("position", chk)
    max_diff = float(np.max(np.abs(chk.reshape(n_p, k_pts, 3) - pos)))
    assert max_diff < 1e-6
    return n_p, max_diff


def apply_camera_record(cam_o: bpy.types.Object, rec: dict) -> float:
    pos = np.array(rec["pos"], dtype=np.float64)
    right = np.array(rec["right"], dtype=np.float64)
    up = np.array(rec["up"], dtype=np.float64)
    back = -np.array(rec["forward"], dtype=np.float64)
    cam_o.matrix_world = Matrix((
        (float(right[0]), float(up[0]), float(back[0]), float(pos[0])),
        (float(right[1]), float(up[1]), float(back[1]), float(pos[1])),
        (float(right[2]), float(up[2]), float(back[2]), float(pos[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_o.data.lens = float(rec["lens_mm"])
    cam_o.data.dof.focus_distance = float(rec["focus_dist"])
    cam_o.data.dof.aperture_fstop = float(rec["fstop"])
    bpy.context.view_layer.update()
    err = float(np.max(np.abs(np.array(cam_o.matrix_world.translation[:], dtype=np.float64) - pos)))
    assert err < 5e-6
    return err


def add_subtle_film_grain_png(png_path: Path, strength: float = 0.010, vignette: float = 0.22) -> None:
    img = bpy.data.images.load(str(png_path))
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape(h, w, 4)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx / (w - 1) - 0.5) * 2.0, (yy / (h - 1) - 0.5) * 2.0
    vig = np.clip(1.0 - vignette * ((nx * nx * 0.85 + ny * ny * 1.05) ** 1.35), 0.58, 1.0)
    arr[..., :3] *= vig[..., None]

    rng = np.random.default_rng(abs(hash(png_path.name)) % (2**32))
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    weight = np.clip(0.32 + 1.4 * lum * (1.0 - lum), 0.14, 1.0)
    grain = rng.normal(0.0, strength, size=(h, w)).astype(np.float32) * weight
    arr[..., :3] = np.clip(arr[..., :3] + grain[..., None], 0.0, 1.0)
    img.pixels.foreach_set(arr.ravel())
    img.save()
    bpy.data.images.remove(img)


def main() -> None:
    args = parse_args()
    data_dir, out_dir = Path(args.data_dir).resolve(), Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_x, res_y = (int(x) for x in args.res.lower().split("x"))

    t_start = time.time()
    built = build_base_scene(data_dir)
    sc = bpy.context.scene
    device_name = configure_cycles_device(sc, args.device, args.samples)
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = res_x, res_y, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"

    manifest, cam_curve, cam_o, trails_obj = built["manifest"], built["cam_curve"], built["cam_obj"], built["trails_obj"]
    results = {
        "device": device_name, "blender_version": bpy.app.version_string,
        "resolution": [res_x, res_y], "samples": args.samples,
        "wall_f32_err": built["wall_f32_err"], "stills": {},
    }

    for name in [s.strip() for s in args.stills.split(",") if s.strip()]:
        st_meta = manifest["lookdev_stills"][name]
        f_idx = int(st_meta["frame"])
        rec = cam_curve[f_idx]
        t0 = time.time()
        n_p, pt_err = load_still_trails(trails_obj, data_dir / "particles_stills" / f"still_{name}.npz")
        cam_err = apply_camera_record(cam_o, rec)
        out_png = out_dir / f"lookdev_{name}_1080p.png"
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        add_subtle_film_grain_png(out_png, strength=0.009)
        elapsed = time.time() - t0
        results["stills"][name] = {
            "path": str(out_png), "frame": f_idx, "t_sec": rec["t_sec"],
            "lens_mm": round(rec["lens_mm"], 2), "fstop": round(rec["fstop"], 2),
            "focus_dist_m": round(rec["focus_dist"], 3), "slab_weight": round(rec["slab_weight"], 4),
            "trails_loaded": n_p, "cam_f32_err": cam_err, "point_readback_err": pt_err,
            "render_seconds": round(elapsed, 2),
        }
        print(f"STILL_DONE {name} {elapsed:.2f}s -> {out_png}", flush=True)

    results["total_seconds"] = round(time.time() - t_start, 2)
    (out_dir / "lookdev_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("LOOKDEV_V3_COMPLETE", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
