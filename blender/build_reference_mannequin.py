"""
Parametric Blender 5.3.1 + MPFB2 (CC0) humanoid reference mannequin builder (`build-ref`).

Supports:
  - `--gender male|female`
  - `--race asian|caucasian|african|balanced`
  - `--height <meters>` (default 1.82m male / 1.68m female)
  - `--muscle <0..1>`, `--weight <0..1>`, `--age <0..1>`, `--cupsize <0..1>`
  - `--with-eyes`: builds procedural dual-layer realistic eyeballs (inner sclera+iris+pupil sphere
    with packed procedural iris texture + outer glossy cornea `roughness=0.02`) seated cleanly in
    MPFB2 eye sockets and weighted to `LeftEye` / `RightEye` bones parented under `head`.
  - Dynamic bone-weight & neck-landmark head splitting (no hardcoded Z thresholds).
  - Optional 3 pre-rigged UV armor templates (`armor_light/medium/heavy_template.glb`) and `--save-blend`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter

RACE_WEIGHTS: dict[str, dict[str, float]] = {
    "asian": {"asian": 1.0, "caucasian": 0.0, "african": 0.0},
    "caucasian": {"asian": 0.0, "caucasian": 1.0, "african": 0.0},
    "african": {"asian": 0.0, "caucasian": 0.0, "african": 1.0},
    "balanced": {"asian": 0.33, "caucasian": 0.33, "african": 0.33},
}


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(
    name: str,
    color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.65,
    subsurface_weight: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    if not out.inputs["Surface"].is_linked:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if subsurface_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.008
    return mat


def _extract_eye_socket_bounds(
    human: bpy.types.Object,
    world_transform: Matrix,
) -> dict[str, tuple[Vector, float]]:
    """
    Measure exact Left and Right eyeball world centers and radii from MPFB2's `helper-l-eye` /
    `helper-r-eye` vertex groups BEFORE the `Hide helpers` MASK modifier removes helper geometry.
    """
    result: dict[str, tuple[Vector, float]] = {}
    for side_key, vg_name in (("left", "helper-l-eye"), ("right", "helper-r-eye")):
        vg = human.vertex_groups.get(vg_name)
        if vg is None:
            continue
        idx = vg.index
        pts = [
            world_transform @ v.co
            for v in human.data.vertices
            if any(g.group == idx and g.weight > 0.1 for g in v.groups)
        ]
        if len(pts) < 8:
            continue
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
        radius = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) * 0.5
        result[side_key] = (center, float(radius))
    return result


def create_mpfb_human(
    gender: str = "male",
    race: str = "balanced",
    height_m: float = 1.82,
    muscle: float | None = None,
    weight: float | None = None,
    age: float | None = None,
    cupsize: float | None = None,
) -> tuple[bpy.types.Object, bpy.types.Object, dict[str, tuple[Vector, float]]]:
    """Create a parametric MPFB2 (CC0) humanoid with 53-bone GameEngine rig."""
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    is_female = gender.lower() == "female"
    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = 0.0 if is_female else 1.0
    macro["muscle"] = float(muscle) if muscle is not None else (0.34 if is_female else 0.72)
    macro["weight"] = float(weight) if weight is not None else (0.40 if is_female else 0.48)
    macro["age"] = float(age) if age is not None else (0.40 if is_female else 0.52)
    macro["proportions"] = 0.58 if is_female else 0.55
    macro["height"] = 0.50 if is_female else 0.54
    if cupsize is not None:
        macro["cupsize"] = float(cupsize)
    elif is_female:
        macro["cupsize"] = 0.52
    macro["race"] = dict(RACE_WEIGHTS[race.lower()])

    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=False,
        scale=0.1,
        macro_detail_dict=macro,
    )
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)

    # Bake shape keys FIRST so helper eye coordinates reflect the exact sculpted gender/race face
    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    if human.data.shape_keys:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)

    # Measure real visible body Z range (using non-helper vertices) before removing helpers,
    # OR apply MASK on a quick temp measurement? Simpler: grab helper eye coords in local space,
    # apply MASK modifier cleanly, compute mat_norm from final visible body, then transform eye coords!
    raw_eye_pts: dict[str, list[Vector]] = {}
    for side_key, vg_name in (("left", "helper-l-eye"), ("right", "helper-r-eye")):
        vg = human.vertex_groups.get(vg_name)
        if vg is not None:
            idx = vg.index
            raw_eye_pts[side_key] = [
                v.co.copy()
                for v in human.data.vertices
                if any(g.group == idx and g.weight > 0.1 for g in v.groups)
            ]

    for mod in list(human.modifiers):
        if mod.type == "MASK":
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # Normalize exact height to `height_m` with soles grounded at Z=0
    bpy.context.view_layer.update()
    w_coords = [human.matrix_world @ v.co for v in human.data.vertices]
    z_min = min(p.z for p in w_coords)
    z_max = max(p.z for p in w_coords)
    cur_h = max(z_max - z_min, 1e-4)
    scale_f = float(height_m) / cur_h
    mat_norm = Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0)) @ Matrix.Translation(Vector((0.0, 0.0, -z_min)))

    human_world = mat_norm @ human.matrix_world

    # Transform recorded MPFB2 eye sockets into normalized world space!
    eye_sockets: dict[str, tuple[Vector, float]] = {}
    for side_key, pts_local in raw_eye_pts.items():
        if len(pts_local) < 8:
            continue
        pts_w = [human_world @ p for p in pts_local]
        xs = [p.x for p in pts_w]
        ys = [p.y for p in pts_w]
        zs = [p.z for p in pts_w]
        center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
        radius = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) * 0.5
        eye_sockets[side_key] = (center, float(radius))

    # 1. Transform human mesh into normalized world space & zero object transform
    human.parent = None
    human.matrix_world = Matrix.Identity(4)
    human.data.transform(human_world)
    human.data.update()

    # 2. Transform armature edit bones identically & zero rig object transform
    rig_world = mat_norm @ rig.matrix_world
    rig.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in rig.data.edit_bones:
        eb.head = rig_world @ eb.head
        eb.tail = rig_world @ eb.tail
    bpy.ops.object.mode_set(mode="OBJECT")

    # 3. Re-parent cleanly
    human.parent = rig
    human.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.view_layer.update()

    human.data.polygons.foreach_set("use_smooth", [True] * len(human.data.polygons))
    return rig, human, eye_sockets


def _generate_procedural_iris_texture(race: str, res: int = 512) -> bpy.types.Image:
    """
    Generate a packed 512x512 procedural sclera + limbal ring + radial-fiber iris + pupil PNG
    mapped to UV-sphere polar coordinates (V=1.0 is front +Z pole rotated toward -Y forward).
    """
    u = np.linspace(0.0, 1.0, res, dtype=np.float32)
    v = np.linspace(0.0, 1.0, res, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Angular distance from front center (v=1.0 is front pole; polar angle theta = (1 - v) * pi)
    theta = (1.0 - vv) * math.pi  # 0 at pupil center, pi at back of eyeball
    phi = uu * 2.0 * math.pi

    # Anatomical human eyeball ratios (natural ~11.8mm iris on a slightly fuller sclera sphere that seals both canthi)
    pupil_r = 0.180  # rad (~10.3 deg)
    iris_r = 0.420   # rad (~24.1 deg)
    limbus_r = 0.468 # rad (~26.8 deg)

    # Base sclera (warm natural off-white, slightly pinkish toward posterior)
    r_ch = np.full((res, res), 0.80, dtype=np.float32)
    g_ch = np.full((res, res), 0.77, dtype=np.float32)
    b_ch = np.full((res, res), 0.74, dtype=np.float32)

    # Subtle sclera peripheral warmth/veining tint away from iris
    sclera_grad = np.clip((theta - limbus_r) / 1.2, 0.0, 1.0)
    r_ch -= sclera_grad * 0.04
    g_ch -= sclera_grad * 0.11
    b_ch -= sclera_grad * 0.13

    # Iris palette adapted to ethnicity (rich deep linear tones so irises pop vividly through clear cornea)
    palettes = {
        "asian": ((0.065, 0.032, 0.018), (0.19, 0.10, 0.052), (0.02, 0.012, 0.008)),
        "african": ((0.050, 0.025, 0.014), (0.14, 0.075, 0.04), (0.015, 0.01, 0.006)),
        "caucasian": ((0.10, 0.19, 0.25), (0.28, 0.37, 0.35), (0.04, 0.07, 0.10)),
        "balanced": ((0.11, 0.065, 0.035), (0.26, 0.16, 0.085), (0.03, 0.02, 0.014)),
    }
    iris_outer, iris_inner, limbal_col = palettes.get(race.lower(), palettes["balanced"])

    # Multi-frequency radial iris fibers
    fibers = (
        0.5
        + 0.24 * np.sin(phi * 29.0 + np.sin(phi * 7.0) * 1.4)
        + 0.16 * np.sin(phi * 61.0 + theta * 18.0)
        + 0.10 * np.cos(phi * 113.0)
    )
    fibers = np.clip(fibers, 0.0, 1.0)

    t_iris = np.clip((theta - pupil_r) / max(iris_r - pupil_r, 1e-4), 0.0, 1.0)
    collarette = np.exp(-((t_iris - 0.32) / 0.16) ** 2) * 0.35

    ir_r = iris_inner[0] * (1.0 - t_iris) + iris_outer[0] * t_iris + collarette * 0.14 * fibers
    ir_g = iris_inner[1] * (1.0 - t_iris) + iris_outer[1] * t_iris + collarette * 0.09 * fibers
    ir_b = iris_inner[2] * (1.0 - t_iris) + iris_outer[2] * t_iris + collarette * 0.04 * fibers
    fiber_mod = 0.78 + 0.42 * fibers
    ir_r = np.clip(ir_r * fiber_mod, 0.0, 1.0)
    ir_g = np.clip(ir_g * fiber_mod, 0.0, 1.0)
    ir_b = np.clip(ir_b * fiber_mod, 0.0, 1.0)

    # Smooth blend masks
    def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Limbal ring (dark ring between iris and sclera)
    limbus_mask = 1.0 - _smoothstep(limbus_r - 0.03, limbus_r + 0.03, theta)
    r_ch = r_ch * (1.0 - limbus_mask) + limbal_col[0] * limbus_mask
    g_ch = g_ch * (1.0 - limbus_mask) + limbal_col[1] * limbus_mask
    b_ch = b_ch * (1.0 - limbus_mask) + limbal_col[2] * limbus_mask

    # Iris body
    iris_mask = 1.0 - _smoothstep(iris_r - 0.04, iris_r + 0.02, theta)
    r_ch = r_ch * (1.0 - iris_mask) + ir_r * iris_mask
    g_ch = g_ch * (1.0 - iris_mask) + ir_g * iris_mask
    b_ch = b_ch * (1.0 - iris_mask) + ir_b * iris_mask

    # Deep black pupil
    pupil_mask = 1.0 - _smoothstep(pupil_r - 0.015, pupil_r + 0.012, theta)
    r_ch = r_ch * (1.0 - pupil_mask) + 0.012 * pupil_mask
    g_ch = g_ch * (1.0 - pupil_mask) + 0.012 * pupil_mask
    b_ch = b_ch * (1.0 - pupil_mask) + 0.014 * pupil_mask

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, 0] = r_ch
    rgba[:, :, 1] = g_ch
    rgba[:, :, 2] = b_ch

    img = bpy.data.images.new(f"ProceduralEyeIris_{race}", width=res, height=res, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def build_dual_layer_eyes(
    rig: bpy.types.Object,
    eye_sockets: dict[str, tuple[Vector, float]],
    race: str,
    height_m: float,
) -> bpy.types.Object:
    """
    Create realistic dual-layer eyeballs (inner textured sclera+iris+pupil sphere + outer glossy
    transparent cornea `roughness=0.02` with subtle anterior dome) positioned cleanly inside
    the MPFB2 eye sockets and weighted to `LeftEye` / `RightEye` bones added under `head`.
    """
    head_bone_name = rig_adapter.resolve_bone(rig, "Head") or "head"

    # Fallback socket estimate if MPFB2 helpers weren't found
    if "left" not in eye_sockets or "right" not in eye_sockets:
        hb = rig.data.bones[head_bone_name]
        h_pos = rig.matrix_world @ hb.head_local
        s = height_m / 1.75
        eye_sockets = {
            "left": (h_pos + Vector((0.031 * s, -0.075 * s, 0.068 * s)), 0.012 * s),
            "right": (h_pos + Vector((-0.031 * s, -0.075 * s, 0.068 * s)), 0.012 * s),
        }

    # 1. Add LeftEye and RightEye bones under Head (Godot SkeletonProfileHumanoid compatible!)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb_head = rig.data.edit_bones[head_bone_name]
    for bone_name, side_key in (("LeftEye", "left"), ("RightEye", "right")):
        center, radius = eye_sockets[side_key]
        eb = rig.data.edit_bones.get(bone_name)
        if eb is None:
            eb = rig.data.edit_bones.new(bone_name)
        eb.head = center.copy()
        eb.tail = center + Vector((0.0, -max(radius * 2.0, 0.02), 0.0))
        eb.parent = eb_head
        eb.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")

    # 2. Build inner sclera+iris material (packed procedural texture) & outer glossy cornea material
    iris_img = _generate_procedural_iris_texture(race, res=512)
    mat_iris = bpy.data.materials.new("Eye_Iris_Sclera")
    mat_iris.use_nodes = True
    nt = mat_iris.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = iris_img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.24
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45

    mat_cornea = bpy.data.materials.new("Eye_Cornea")
    mat_cornea.use_nodes = True
    nt_c = mat_cornea.node_tree
    bsdf_c = next(n for n in nt_c.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    # Dark clear Base Color + very low Alpha prevents milky diffuse veil while preserving sharp Fresnel catch-lights!
    bsdf_c.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf_c.inputs["Roughness"].default_value = 0.02
    bsdf_c.inputs["Metallic"].default_value = 0.0
    if "IOR" in bsdf_c.inputs:
        bsdf_c.inputs["IOR"].default_value = 1.376
    if "Specular IOR Level" in bsdf_c.inputs:
        bsdf_c.inputs["Specular IOR Level"].default_value = 1.0
    if "Coat Weight" in bsdf_c.inputs:
        bsdf_c.inputs["Coat Weight"].default_value = 1.0
    if "Coat Roughness" in bsdf_c.inputs:
        bsdf_c.inputs["Coat Roughness"].default_value = 0.012
    if "Alpha" in bsdf_c.inputs:
        bsdf_c.inputs["Alpha"].default_value = 0.035
    if hasattr(mat_cornea, "surface_render_method"):
        mat_cornea.surface_render_method = "BLENDED"

    # 3. Create inner & outer spheres for each eye, then join cleanly into `Eyes`
    # Realistic anatomical sclera radius (~13.6mm at 1.75m height; fills MPFB2 medial/lateral canthi cleanly without socket voids)
    max_eye_r = 0.0138 * (height_m / 1.75)
    eye_parts: list[bpy.types.Object] = []
    for bone_name, side_key in (("LeftEye", "left"), ("RightEye", "right")):
        center, raw_radius = eye_sockets[side_key]
        radius = min(float(raw_radius), max_eye_r)
        r_inner = radius * 0.965
        r_outer = radius * 1.010

        # Inner sphere (pole +Z rotated +90deg X -> faces -Y forward!)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=r_inner, location=(0.0, 0.0, 0.0))
        inner = bpy.context.active_object
        inner.data.transform(Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4())
        inner.data.transform(Matrix.Translation(center))
        inner.data.polygons.foreach_set("use_smooth", [True] * len(inner.data.polygons))
        inner.data.materials.append(mat_iris)
        vg_i = inner.vertex_groups.new(name=bone_name)
        vg_i.add([v.index for v in inner.data.vertices], 1.0, "REPLACE")
        eye_parts.append(inner)

        # Outer cornea shell with subtle anterior corneal bulge
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=r_outer, location=(0.0, 0.0, 0.0))
        outer = bpy.context.active_object
        outer.data.transform(Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4())
        for v in outer.data.vertices:
            # Front vertices have negative Y; bulge gently along -Y over the iris cone
            ny = -v.co.y / max(r_outer, 1e-5)
            if ny > 0.82:
                bulge = ((ny - 0.82) / 0.18) ** 2 * (radius * 0.10)
                v.co.y -= bulge
        outer.data.transform(Matrix.Translation(center))
        outer.data.polygons.foreach_set("use_smooth", [True] * len(outer.data.polygons))
        outer.data.materials.append(mat_cornea)
        vg_o = outer.vertex_groups.new(name=bone_name)
        vg_o.add([v.index for v in outer.data.vertices], 1.0, "REPLACE")
        eye_parts.append(outer)

    bpy.ops.object.select_all(action="DESELECT")
    for ep in eye_parts:
        ep.select_set(True)
    bpy.context.view_layer.objects.active = eye_parts[0]
    bpy.ops.object.join()
    eyes_obj = bpy.context.view_layer.objects.active
    eyes_obj.name = "Eyes"
    eyes_obj.parent = rig
    eyes_obj.matrix_parent_inverse = Matrix.Identity(4)
    arm_mod = eyes_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    return eyes_obj


def assign_mannequin_materials(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    material_mode: str = "studio_clay",
    race: str = "balanced",
) -> None:
    """Assign studio clay or natural skin finish using dynamic bone-weight/neck head detection."""
    if material_mode == "natural_skin":
        # Physically calibrated Linear RGB skin tones so facial planes sculpt cleanly without blowing out
        skin_palettes = {
            "asian": (0.37, 0.22, 0.155, 1.0),
            "caucasian": (0.40, 0.24, 0.18, 1.0),
            "african": (0.095, 0.052, 0.035, 1.0),
            "balanced": (0.32, 0.20, 0.145, 1.0),
        }
        col = skin_palettes.get(race.lower(), skin_palettes["balanced"])
        m_body = make_pbr_mat("HumanSkin_Body", col, metallic=0.0, roughness=0.58, subsurface_weight=0.05)
        m_head = make_pbr_mat("HumanSkin_Head", col, metallic=0.0, roughness=0.54, subsurface_weight=0.06)
    else:
        m_body = make_pbr_mat("StudioMannequin_Body", (0.022, 0.024, 0.028, 1.0), metallic=0.05, roughness=0.68)
        m_head = make_pbr_mat("StudioMannequin_Head", (0.036, 0.038, 0.044, 1.0), metallic=0.04, roughness=0.70)

    human.data.materials.clear()
    human.data.materials.append(m_body)
    human.data.materials.append(m_head)

    head_mask = _compute_head_polygon_mask(rig, human)
    for poly, is_head in zip(human.data.polygons, head_mask):
        poly.material_index = 1 if is_head else 0


def _compute_head_polygon_mask(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    include_neck: bool = False,
) -> list[bool]:
    """
    Dynamic bone-weight & neck-landmark head classifier (works for any height/gender/race,
    zero hardcoded Z thresholds!).

    When `include_neck=True` (used by `character-wrap`), cuts cleanly along a smooth collar ring
    at the base of the neck (`neck_01` head) and keeps a single connected upper component so the
    entire face, chin, jawline, and neck live seamlessly on the dedicated 4K `Head` submesh.
    """
    head_bone = rig_adapter.resolve_bone(rig, "Head")
    neck_bone = rig_adapter.resolve_bone(rig, "Neck")
    head_pos = rig_adapter.get_bone_world_pos(rig, "Head")
    neck_pos = rig_adapter.get_bone_world_pos(rig, "Neck")

    if include_neck and neck_pos is not None:
        # Clean PURE horizontal cut along the cylindrical lower-mid neck (above diagonal clavicle quads -> ZERO zigzag sawtooth!)
        base_z = float(neck_pos.z) + 0.026
        raw_mask = [bool(poly.center.z >= base_z) for poly in human.data.polygons]
        # Enforce clean smooth single ring & single connected Head component (eliminates zigzag teeth & isolated islands!)
        import bmesh
        from collections import deque
        bm = bmesh.new()
        bm.from_mesh(human.data)
        bm.faces.ensure_lookup_table()
        # Smooth any single-triangle sawtooth teeth along the neck collar cut via 3-pass edge majority vote
        for _ in range(3):
            nxt = list(raw_mask)
            for f in bm.faces:
                nbrs = [nf.index for e in f.edges for nf in e.link_faces if nf.index != f.index]
                if len(nbrs) >= 3:
                    h_votes = sum(1 for ni in nbrs if raw_mask[ni])
                    if h_votes >= len(nbrs) - 1:
                        nxt[f.index] = True
                    elif h_votes <= 1:
                        nxt[f.index] = False
            raw_mask = nxt
        # Seed from highest-Z vertex (crown)
        crown_fi = max(range(len(bm.faces)), key=lambda i: bm.faces[i].calc_center_median().z)
        keep_head: set[int] = set()
        q = deque([crown_fi])
        keep_head.add(crown_fi)
        while q:
            fi = q.popleft()
            for e in bm.faces[fi].edges:
                for nf in e.link_faces:
                    ni = nf.index
                    if ni not in keep_head and raw_mask[ni]:
                        keep_head.add(ni)
                        q.append(ni)
        # Also absorb any tiny non-head holes completely enclosed inside keep_head
        body_seed = min(range(len(bm.faces)), key=lambda i: bm.faces[i].calc_center_median().z)
        keep_body: set[int] = set()
        qb = deque([body_seed])
        keep_body.add(body_seed)
        while qb:
            fi = qb.popleft()
            for e in bm.faces[fi].edges:
                for nf in e.link_faces:
                    ni = nf.index
                    if ni not in keep_body and ni not in keep_head:
                        keep_body.add(ni)
                        qb.append(ni)
        final_mask = [i not in keep_body for i in range(len(bm.faces))]
        bm.free()
        return final_mask

    if head_pos is not None and neck_pos is not None:
        neck_mid_z = (neck_pos.z + head_pos.z) * 0.5
        head_cut_z = head_pos.z + (head_pos.z - neck_pos.z) * 0.15
    elif head_pos is not None:
        neck_mid_z = head_pos.z - 0.05
        head_cut_z = head_pos.z
    else:
        zs = [v.co.z for v in human.data.vertices]
        h = max(zs) - min(zs)
        neck_mid_z = min(zs) + h * 0.84
        head_cut_z = min(zs) + h * 0.87

    vg_idx = {vg.name: vg.index for vg in human.vertex_groups}
    head_idx = vg_idx.get(head_bone) if head_bone else None
    neck_idx = vg_idx.get(neck_bone) if neck_bone else None
    verts = human.data.vertices

    mask: list[bool] = []
    for poly in human.data.polygons:
        cz = poly.center.z
        if head_idx is not None:
            n_v = max(len(poly.vertices), 1)
            hw = sum(
                next((g.weight for g in verts[vi].groups if g.group == head_idx), 0.0)
                for vi in poly.vertices
            ) / n_v
            nw = (
                sum(
                    next((g.weight for g in verts[vi].groups if g.group == neck_idx), 0.0)
                    for vi in poly.vertices
                ) / n_v
                if neck_idx is not None
                else 0.0
            )
            is_head = (hw > 0.55 and cz > neck_mid_z) or (hw > nw and cz > head_cut_z) or (cz > head_cut_z + 0.04)
        else:
            is_head = cz > head_cut_z
        mask.append(bool(is_head))
    return mask


def split_head_submesh(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    include_neck: bool = False,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Separate the Head region into its own rigged submesh (`Head`) dynamically via bone weights & neck landmark."""
    human.name = "Body"
    head_mask = _compute_head_polygon_mask(rig, human, include_neck=include_neck)

    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")

    for poly, is_head in zip(human.data.polygons, head_mask):
        poly.select = is_head

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.separate(type="SELECTED")
    bpy.ops.object.mode_set(mode="OBJECT")

    head_obj = next(o for o in bpy.context.selected_objects if o != human)
    head_obj.name = "Head"
    return human, head_obj


def build_molded_armor_template(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    profile: str,
) -> bpy.types.Object:
    """Create a pre-rigged UV-unwrapped wearable armor shell using dynamic bone landmarks."""
    landmarks = rig_adapter.estimate_body_landmarks(rig, [human])
    body_h = float(landmarks["height_m"])
    sole_z = float(landmarks["sole_z"])
    neck_z = float(landmarks["neck"].z)
    hips_z = float(landmarks["hips"].z)
    sh_half = float(landmarks["shoulder_width"]) * 0.5

    armor = human.copy()
    armor.data = human.data.copy()
    armor.name = f"Armor_{profile.capitalize()}_Shell"
    bpy.context.collection.objects.link(armor)

    bpy.ops.object.select_all(action="DESELECT")
    armor.select_set(True)
    bpy.context.view_layer.objects.active = armor
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(armor.data)
    bm.faces.ensure_lookup_table()
    to_del = [f for f in bm.faces if f.calc_center_median().z > neck_z]
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    bmesh.update_edit_mesh(armor.data)
    bpy.ops.object.mode_set(mode="OBJECT")

    inflate_base = {"light": 0.006, "medium": 0.013, "heavy": 0.022}[profile] * (body_h / 1.80)
    mesh = armor.data
    mesh.update()
    for v in mesh.vertices:
        zn = (v.co.z - sole_z) / max(body_h, 1e-4)
        ax = abs(v.co.x)
        mult = 1.0
        if profile == "heavy":
            if 0.64 < zn < 0.83 and ax < sh_half * 1.15:
                mult = 1.45
            elif 0.43 < zn < 0.59:
                mult = 1.35
            elif zn < 0.25:
                mult = 1.25
            elif ax > sh_half * 1.75:
                mult = 0.65
        elif profile == "medium":
            if 0.45 < zn < 0.83 and ax < sh_half * 1.15:
                mult = 1.20
            elif ax > sh_half * 1.85:
                mult = 0.55
        else:
            if ax > sh_half * 1.85:
                mult = 0.45
        v.co = v.co + v.normal * (inflate_base * mult)
    mesh.update()

    mat = make_pbr_mat(f"Armor_{profile}_Template", (1.0, 1.0, 1.0, 1.0), metallic=1.0, roughness=1.0)
    armor.data.materials.clear()
    armor.data.materials.append(mat)
    armor.data.polygons.foreach_set("use_smooth", [True] * len(armor.data.polygons))

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")
    return armor


def build_game_engine_poses() -> dict[str, Any]:
    return {
        "mode": "world_dir_v2",
        "Idle": {
            "aim_dirs": {
                "upperarm_r": [-0.28, -0.14, -0.95],
                "lowerarm_r": [-0.48, -0.72, -0.50],
                "upperarm_l": [0.30, 0.12, -0.95],
                "lowerarm_l": [0.22, -0.62, -0.75],
                "thigh_l": [0.16, -0.18, -0.97],
                "calf_l": [0.06, 0.12, -0.99],
                "thigh_r": [-0.16, 0.14, -0.98],
                "calf_r": [-0.06, 0.20, -0.98],
            },
            "forearm_roll_r_deg": -25.0,
            "curl_right_fist": True,
            "curl_left_relaxed": True,
        },
        "Attack_Swing": {
            "aim_dirs": {
                "spine_02": [0.06, -0.06, 0.99],
                "spine_03": [0.08, -0.08, 0.99],
                "upperarm_r": [-0.62, -0.45, 0.64],
                "lowerarm_r": [-0.28, -0.52, 0.81],
                "upperarm_l": [0.46, 0.18, -0.87],
                "lowerarm_l": [0.34, -0.55, -0.76],
                "thigh_l": [0.18, -0.32, -0.93],
                "calf_l": [0.08, 0.16, -0.98],
                "thigh_r": [-0.18, 0.24, -0.95],
                "calf_r": [-0.08, 0.30, -0.95],
            },
            "forearm_roll_r_deg": 155.0,
            "curl_right_fist": True,
            "curl_left_relaxed": True,
        },
    }


def export_selected_glb(objs: list[bpy.types.Object], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=str(filepath),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_skins=True,
        export_animations=False,
    )


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Parametric MPFB2 humanoid reference mannequin builder")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-name", default="standard_humanoid_ref.glb", help="Output GLB filename inside --out-dir")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="balanced")
    parser.add_argument("--height", type=float, help="Target height in meters (default 1.82 male / 1.68 female)")
    parser.add_argument("--muscle", type=float, help="MPFB2 muscle factor 0..1")
    parser.add_argument("--weight", type=float, help="MPFB2 weight factor 0..1")
    parser.add_argument("--age", type=float, help="MPFB2 age factor 0..1")
    parser.add_argument("--cupsize", type=float, help="MPFB2 cupsize factor 0..1 (female)")
    parser.add_argument("--with-eyes", action="store_true", help="Add dual-layer realistic eyeballs rigged to LeftEye/RightEye")
    parser.add_argument("--material-mode", choices=["auto", "studio_clay", "natural_skin"], default="auto")
    parser.add_argument("--no-templates", action="store_true", help="Skip generating armor_light/medium/heavy_template.glb")
    parser.add_argument("--save-blend", help="Optional .blend output path")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_height = float(args.height) if args.height is not None else (1.68 if args.gender == "female" else 1.82)
    mat_mode = ("natural_skin" if args.with_eyes else "studio_clay") if args.material_mode == "auto" else args.material_mode

    clear_scene()
    rig, human, eye_sockets = create_mpfb_human(
        gender=args.gender,
        race=args.race,
        height_m=target_height,
        muscle=args.muscle,
        weight=args.weight,
        age=args.age,
        cupsize=args.cupsize,
    )
    assign_mannequin_materials(rig, human, material_mode=mat_mode, race=args.race)
    body_obj, head_obj = split_head_submesh(rig, human)

    export_objs: list[bpy.types.Object] = [rig, body_obj, head_obj]
    eyes_obj = None
    if args.with_eyes:
        eyes_obj = build_dual_layer_eyes(rig, eye_sockets, race=args.race, height_m=target_height)
        export_objs.append(eyes_obj)

    ref_path = out_dir / args.out_name
    export_selected_glb(export_objs, ref_path)

    if args.save_blend:
        bp = Path(args.save_blend).resolve()
        bp.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(bp))

    mesh_objs = [o for o in export_objs if o.type == "MESH"]
    body_verts = sum(len(o.data.vertices) for o in mesh_objs)
    body_tris = sum(max(len(p.vertices) - 2, 1) for o in mesh_objs for p in o.data.polygons)
    bone_count = len(rig.data.bones)

    spec_name = "mannequin_spec.json" if args.out_name == "standard_humanoid_ref.glb" else f"{Path(args.out_name).stem}_spec.json"
    spec = {
        "mannequin": args.out_name,
        "source": f"MPFB2 (CC0) {target_height:.2f}m {args.race} {args.gender} + {bone_count}-bone GameEngine Rig",
        "gender": args.gender,
        "race": args.race,
        "height_m": round(target_height, 4),
        "with_eyes": bool(args.with_eyes),
        "skeleton_profile": "mpfb_game_engine",
        "submeshes": [o.name for o in mesh_objs],
        "verts": body_verts,
        "tris": body_tris,
        "poses_euler_deg": build_game_engine_poses(),
        "sockets": {
            "weapon_1h": {"bone": "hand_r", "hide_submeshes": []},
            "weapon_2h": {"bone": "hand_r", "hide_submeshes": []},
            "staff": {"bone": "hand_r", "hide_submeshes": []},
            "shield": {"bone": "lowerarm_l", "hide_submeshes": []},
            "helmet_closed": {"bone": "head", "hide_submeshes": ["Head"]},
            "helmet_open": {"bone": "head", "hide_submeshes": []},
            "pauldron_l": {"bone": "upperarm_l", "hide_submeshes": []},
            "pauldron_r": {"bone": "upperarm_r", "hide_submeshes": []},
            "back_prop": {"bone": "spine_03", "hide_submeshes": []},
        },
    }
    spec_path = out_dir / spec_name
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    built_templates: list[str] = []
    if not args.no_templates:
        for prof in ("light", "medium", "heavy"):
            clear_scene()
            rig_t, human_t, _ = create_mpfb_human(
                gender=args.gender,
                race=args.race,
                height_m=target_height,
                muscle=args.muscle,
                weight=args.weight,
                age=args.age,
                cupsize=args.cupsize,
            )
            armor_obj = build_molded_armor_template(rig_t, human_t, prof)
            tpath = out_dir / f"armor_{prof}_template.glb"
            export_selected_glb([rig_t, armor_obj], tpath)
            built_templates.append(str(tpath))

    print("BUILD_REF_JSON:" + json.dumps({
        "ok": True,
        "source": f"MPFB2_CC0_{args.race}_{args.gender}",
        "gender": args.gender,
        "race": args.race,
        "height_m": round(target_height, 4),
        "with_eyes": bool(args.with_eyes),
        "bone_count": bone_count,
        "submeshes": [o.name for o in mesh_objs],
        "mannequin": str(ref_path),
        "verts": body_verts,
        "tris": body_tris,
        "spec": str(spec_path),
        "armor_templates": built_templates,
        "blend_path": str(Path(args.save_blend).resolve()) if args.save_blend else None,
    }))


if __name__ == "__main__":
    main()
