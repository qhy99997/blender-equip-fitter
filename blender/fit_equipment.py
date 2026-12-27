"""
Blender 5.3.1 headless equipment standardization, PBR calibration, cross-rig armor fitting/splitting,
and multi-pose character wear-test engine.

Uses `rig_adapter.py` (cross-skeleton bone resolution, bone-derived landmarks, rig-agnostic palm frame
& finger curl, cross-rig armor part classification) and `render_qa.py` (studio lighting & grid stitching).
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
from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import render_qa
import rig_adapter

TIER_TRIS_TABLE: dict[str, dict[str, int]] = {
    "common": {
        "weapon_1h": 2500,
        "weapon_2h": 3000,
        "staff": 2800,
        "shield": 2200,
        "helmet_closed": 2500,
        "helmet_open": 2500,
        "pauldron_l": 1800,
        "pauldron_pair": 1800,
        "back_prop": 2200,
        "prop": 3000,
        "monster": 6000,
        "armor_suit": 8000,
    },
    "standard": {
        "weapon_1h": 5000,
        "weapon_2h": 6000,
        "staff": 5500,
        "shield": 4500,
        "helmet_closed": 5000,
        "helmet_open": 5000,
        "pauldron_l": 3500,
        "pauldron_pair": 3500,
        "back_prop": 4500,
        "prop": 5500,
        "monster": 10000,
        "armor_suit": 14000,
    },
    "hero": {
        "weapon_1h": 9000,
        "weapon_2h": 11000,
        "staff": 10000,
        "shield": 8500,
        "helmet_closed": 10000,
        "helmet_open": 10000,
        "pauldron_l": 6500,
        "pauldron_pair": 6500,
        "back_prop": 8500,
        "prop": 12000,
        "monster": 18000,
        "armor_suit": 22000,
    },
}

SLOT_DEFAULTS: dict[str, dict[str, Any]] = {
    "weapon_1h": {
        "bone": "RightHand",
        "target_length_m": 1.05,
        "target_tris": 5000,
        "align_edge_forward": True,
        "pivot_mode": "grip_auto",
        "default_grip_ratio": 0.17,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 90.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "socket",
    },
    "weapon_2h": {
        "bone": "RightHand",
        "target_length_m": 1.55,
        "target_tris": 6000,
        "align_edge_forward": True,
        "pivot_mode": "grip_auto",
        "default_grip_ratio": 0.19,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 90.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "socket",
    },
    "staff": {
        "bone": "RightHand",
        "target_length_m": 1.85,
        "target_tris": 5500,
        "align_edge_forward": False,
        "pivot_mode": "ratio",
        "default_grip_ratio": 0.50,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 90.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "socket",
    },
    "shield": {
        "bone": "LeftLowerArm",
        "target_length_m": 0.72,
        "target_tris": 4500,
        "align_edge_forward": False,
        "pivot_mode": "rear_center",
        "default_grip_ratio": 0.50,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.04, -0.16, -0.04],
        "closeup_target": "socket",
    },
    "helmet_closed": {
        "bone": "Head",
        "target_length_m": 0.30,
        "target_tris": 5000,
        "align_edge_forward": False,
        "pivot_mode": "head_socket",
        "default_grip_ratio": 0.44,
        "hide_submeshes": ["Head", "Hair"],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "head",
    },
    "helmet_open": {
        "bone": "Head",
        "target_length_m": 0.27,
        "target_tris": 5000,
        "align_edge_forward": False,
        "pivot_mode": "head_socket",
        "default_grip_ratio": 0.40,
        "hide_submeshes": ["Hair"],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "head",
    },
    "pauldron_l": {
        "bone": "LeftUpperArm",
        "target_length_m": 0.24,
        "target_tris": 3500,
        "align_edge_forward": False,
        "pivot_mode": "inner_center",
        "default_grip_ratio": 0.50,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, -12.0, 0.0],
        "socket_offset": [0.03, 0.0, 0.04],
        "closeup_target": "upper_body",
    },
    "pauldron_pair": {
        "bone": "LeftUpperArm",
        "mirror_bone": "RightUpperArm",
        "target_length_m": 0.24,
        "target_tris": 3500,
        "align_edge_forward": False,
        "pivot_mode": "inner_center",
        "default_grip_ratio": 0.50,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, -12.0, 0.0],
        "socket_offset": [0.03, 0.0, 0.04],
        "closeup_target": "upper_body",
    },
    "back_prop": {
        "bone": "UpperChest",
        "target_length_m": 0.65,
        "target_tris": 4500,
        "align_edge_forward": False,
        "pivot_mode": "front_center",
        "default_grip_ratio": 0.50,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.14, 0.0],
        "closeup_target": "upper_body",
    },
    "prop": {
        "bone": "",
        "target_length_m": 1.00,
        "target_tris": 5500,
        "align_edge_forward": False,
        "pivot_mode": "bottom_center",
        "default_grip_ratio": 0.0,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "prop",
    },
    "monster": {
        "bone": "",
        "target_length_m": 2.00,
        "target_tris": 10000,
        "align_edge_forward": False,
        "pivot_mode": "bottom_center",
        "default_grip_ratio": 0.0,
        "hide_submeshes": [],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "prop",
    },
    "armor_suit": {
        "bone": "",
        "target_length_m": 1.60,
        "target_tris": 14000,
        "align_edge_forward": False,
        "pivot_mode": "bottom_center",
        "default_grip_ratio": 0.0,
        "hide_submeshes": ["Body"],
        "socket_rot_deg": [0.0, 0.0, 0.0],
        "socket_offset": [0.0, 0.0, 0.0],
        "closeup_target": "full_body",
    },
}

# Backwards-compatible exports delegated to rig_adapter
BONE_ALIASES = rig_adapter.CANONICAL_BONE_ALIASES
find_bone_name = rig_adapter.resolve_bone
apply_pose = rig_adapter.apply_pose


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def parse_vec3(s: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Vector:
    if not s:
        return Vector(default)
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats, got '{s}'")
    return Vector(parts)


def import_equipment_meshes(filepath: Path, join_meshes: bool = True) -> list[bpy.types.Object]:
    """
    Import mesh(es) from .glb/.gltf/.obj/.fbx.
    When `join_meshes=True` (default), joins primitives into one clean `EquipmentMesh`.
    When `join_meshes=False` (`--no-join-meshes`), preserves separate submeshes (e.g. Head/Eyes/Hair/Body).
    """
    before = set(bpy.data.objects)
    ext = filepath.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported input format: {ext}")

    added = [o for o in bpy.data.objects if o not in before]
    shapes = rig_adapter.get_bone_custom_shapes()
    meshes = [o for o in added if rig_adapter.is_scene_mesh(o, shapes)]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {filepath}")

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if join_meshes:
        if len(meshes) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        obj.name = "EquipmentMesh"
        result_meshes = [obj]
    else:
        result_meshes = list(meshes)

    keep_set = set(result_meshes)
    for o in added:
        if o not in keep_set and o.name in bpy.data.objects and (o.type != "MESH" or o in shapes):
            bpy.data.objects.remove(o, do_unlink=True)
    return result_meshes


def import_equipment_mesh(filepath: Path, join_meshes: bool = True) -> bpy.types.Object:
    return import_equipment_meshes(filepath, join_meshes=join_meshes)[0]


def get_mesh_coords_np(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    coords = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    return coords.reshape((n, 3))


def get_meshes_world_coords_np(objs: list[bpy.types.Object]) -> np.ndarray:
    chunks = []
    for o in objs:
        c = get_mesh_coords_np(o)
        if len(c) == 0:
            continue
        mw = np.array(o.matrix_world, dtype=np.float32)
        chunks.append(c @ mw[:3, :3].T + mw[:3, 3])
    if not chunks:
        return np.zeros((1, 3), dtype=np.float32)
    return np.vstack(chunks)


def detect_weapon_grip(coords: np.ndarray, default_ratio: float) -> tuple[float, float, float]:
    """
    Detect grip Z-position (normalized 0..1 from bottom to top) and cross-section width/depth (m)
    by locating the widest crossguard slice in [0.16..0.45] and finding the narrowest handle
    segment below it.
    """
    z_min, z_max = float(coords[:, 2].min()), float(coords[:, 2].max())
    height = max(z_max - z_min, 1e-5)
    z_norm = (coords[:, 2] - z_min) / height

    bins = 48
    spans_xy = np.zeros(bins, dtype=np.float32)
    widths_x = np.zeros(bins, dtype=np.float32)
    depths_y = np.zeros(bins, dtype=np.float32)
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (z_norm >= lo) & (z_norm < hi)
        if np.count_nonzero(mask) < 4:
            continue
        pts = coords[mask]
        wx = float(pts[:, 0].max() - pts[:, 0].min())
        wy = float(pts[:, 1].max() - pts[:, 1].min())
        widths_x[i] = wx
        depths_y[i] = wy
        spans_xy[i] = max(wx, wy)

    g_lo, g_hi = int(0.16 * bins), int(0.45 * bins)
    guard_idx = g_lo + int(np.argmax(spans_xy[g_lo:g_hi]))
    guard_span = float(spans_xy[guard_idx])

    h_lo = max(int(0.08 * bins), 2)
    h_hi = max(guard_idx - 2, h_lo + 2)
    valid_slices = [i for i in range(h_lo, h_hi) if spans_xy[i] > 1e-4]

    if valid_slices and guard_span > 1.35 * float(np.median([spans_xy[i] for i in valid_slices])):
        min_span = min(spans_xy[i] for i in valid_slices)
        handle_slices = [i for i in valid_slices if spans_xy[i] <= min_span * 1.28]
        chosen_idx = handle_slices[int(len(handle_slices) * 0.6)]
        grip_ratio = (chosen_idx + 0.5) / bins
    else:
        grip_ratio = default_ratio
        chosen_idx = min(bins - 1, max(0, int(grip_ratio * bins)))

    grip_z = z_min + grip_ratio * height
    w_band = [widths_x[i] for i in range(max(0, chosen_idx - 1), min(bins, chosen_idx + 2)) if widths_x[i] > 0]
    d_band = [depths_y[i] for i in range(max(0, chosen_idx - 1), min(bins, chosen_idx + 2)) if depths_y[i] > 0]
    gw = float(np.median(w_band)) if w_band else 0.0
    gd = float(np.median(d_band)) if d_band else 0.0
    return grip_z, gw, gd


def decimate_mesh_obj(
    obj: bpy.types.Object,
    ratio: float,
    preserve_seams: bool = False,
    keep_quads: bool = False,
) -> None:
    dec = obj.modifiers.new(name="GameDecimate", type="DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = max(0.01, min(1.0, float(ratio)))
    dec.use_collapse_triangulate = not keep_quads
    if preserve_seams:
        dec.delimit = {"UV", "SEAM"}
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=dec.name)


def adjust_image_channels(
    img: bpy.types.Image,
    channel_mults: tuple[float, float, float],
    metallic_channel: int | None = None,
    metallic_threshold: float = 0.35,
) -> None:
    """
    Scale RGB image channels in place and pack.
    For `metallic_channel` when mult > 1.0, ONLY pixels above `metallic_threshold` (0.35) are
    amplified so dielectric skin/cloth/leather pixels (<= 0.35) never turn metallic.
    """
    w, h = img.size
    if w == 0 or h == 0:
        return
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape((h, w, 4))
    for c, mult in enumerate(channel_mults):
        if abs(mult - 1.0) <= 1e-3:
            continue
        if metallic_channel is not None and c == metallic_channel and mult > 1.0:
            ch = arr[:, :, c]
            mask = ch > metallic_threshold
            arr[:, :, c] = np.where(mask, np.clip(ch * mult, 0.0, 1.0), ch)
        else:
            arr[:, :, c] = np.clip(arr[:, :, c] * mult, 0.0, 1.0)
    img.pixels.foreach_set(arr.ravel())
    img.pack()


def apply_pbr_pixel_adjustments(obj: bpy.types.Object, val_mult: float, rough_mult: float, met_mult: float) -> None:
    visited_imgs: set[str] = set()
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            continue

        # Base Color
        bc = bsdf.inputs.get("Base Color")
        if bc and bc.is_linked and abs(val_mult - 1.0) > 1e-3:
            src = bc.links[0].from_node
            if src.bl_idname == "ShaderNodeTexImage" and src.image and src.image.name not in visited_imgs:
                adjust_image_channels(src.image, (val_mult, val_mult, val_mult))
                visited_imgs.add(src.image.name)

        # glTF ORM packed texture (R=AO, G=Roughness, B=Metallic) or standalone Roughness/Metallic textures
        orm_img = None
        for inp_name in ("Roughness", "Metallic"):
            inp = bsdf.inputs.get(inp_name)
            if inp and inp.is_linked:
                src = inp.links[0].from_node
                if src.bl_idname == "ShaderNodeSeparateColor" and src.inputs[0].is_linked:
                    tex = src.inputs[0].links[0].from_node
                    if tex.bl_idname == "ShaderNodeTexImage" and tex.image:
                        orm_img = tex.image
                elif src.bl_idname == "ShaderNodeTexImage" and src.image and src.image.name not in visited_imgs:
                    if inp_name == "Metallic":
                        # Protect non-metallic pixels (<= 0.35) on standalone grayscale metallic texture
                        w, h = src.image.size
                        if w > 0 and h > 0:
                            px = np.empty(w * h * 4, dtype=np.float32)
                            src.image.pixels.foreach_get(px)
                            arr = px.reshape((h, w, 4))
                            for ch_i in (0, 1, 2):
                                ch = arr[:, :, ch_i]
                                if met_mult > 1.0:
                                    arr[:, :, ch_i] = np.where(ch > 0.35, np.clip(ch * met_mult, 0.0, 1.0), ch)
                                else:
                                    arr[:, :, ch_i] = np.clip(ch * met_mult, 0.0, 1.0)
                            src.image.pixels.foreach_set(arr.ravel())
                            src.image.pack()
                    else:
                        adjust_image_channels(src.image, (rough_mult, rough_mult, rough_mult))
                    visited_imgs.add(src.image.name)
            elif inp and not inp.is_linked:
                if inp_name == "Metallic":
                    cur = float(inp.default_value)
                    if met_mult > 1.0 and cur <= 0.35:
                        continue
                    inp.default_value = float(max(0.0, min(1.0, cur * met_mult)))
                else:
                    inp.default_value = float(max(0.0, min(1.0, float(inp.default_value) * rough_mult)))

        if orm_img and orm_img.name not in visited_imgs:
            # G = Roughness (index 1), B = Metallic (index 2, threshold-protected!)
            adjust_image_channels(orm_img, (1.0, rough_mult, met_mult), metallic_channel=2, metallic_threshold=0.35)
            visited_imgs.add(orm_img.name)


def calibrate_equipment(
    objs: list[bpy.types.Object],
    slot: str,
    target_length: float,
    scale_mult: float,
    grip_ratio_override: float | None,
    pivot_offset: Vector,
    rot_deg: Vector,
    target_tris: int,
    pbr_mode: str,
    roughness_mult: float,
    metallic_mult: float,
    albedo_val_mult: float,
    preserve_seams: bool = False,
    keep_quads: bool = False,
) -> dict[str, Any]:
    spec = SLOT_DEFAULTS[slot]

    # 1. Optional user orientation correction + weapon edge-forward alignment
    coords0 = get_meshes_world_coords_np(objs)
    ext0 = coords0.max(axis=0) - coords0.min(axis=0)
    auto_edge_rot_z = 0.0
    if spec["align_edge_forward"] and ext0[0] > ext0[1] * 1.35:
        auto_edge_rot_z = 90.0

    total_rot = Euler(
        (
            math.radians(rot_deg.x),
            math.radians(rot_deg.y),
            math.radians(rot_deg.z + auto_edge_rot_z),
        ),
        "XYZ",
    )
    if any(abs(a) > 1e-5 for a in total_rot):
        rot_m = total_rot.to_matrix().to_4x4()
        for o in objs:
            o.data.transform(rot_m)
            o.data.update()

    # 2. Scale uniformly across all kept submeshes
    coords = get_meshes_world_coords_np(objs)
    ext = coords.max(axis=0) - coords.min(axis=0)
    primary_dim = (
        float(ext[2])
        if slot in ("weapon_1h", "weapon_2h", "staff", "shield", "helmet_closed", "helmet_open", "back_prop")
        else float(max(ext))
    )
    scale_factor = (target_length * scale_mult) / max(primary_dim, 1e-5)
    scale_m = Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0))
    for o in objs:
        o.data.transform(scale_m)
        o.data.update()

    # 3. Compute shared socket pivot and shift vertices so origin = (0, 0, 0) at socket contact
    coords = get_meshes_world_coords_np(objs)
    c_min, c_max = coords.min(axis=0), coords.max(axis=0)
    c_mid = (c_min + c_max) * 0.5
    ext_final = c_max - c_min

    grip_diameter_cm = None
    pivot_mode = spec["pivot_mode"]
    if grip_ratio_override is not None:
        pz = float(c_min[2] + grip_ratio_override * ext_final[2])
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), pz))
        if pivot_mode == "grip_auto":
            _, gw, gd = detect_weapon_grip(coords, grip_ratio_override)
            grip_diameter_cm = round(((gw + gd) * 0.5) * 100.0, 2)
    elif pivot_mode == "grip_auto":
        pz, gw, gd = detect_weapon_grip(coords, spec["default_grip_ratio"])
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), pz))
        grip_diameter_cm = round(((gw + gd) * 0.5) * 100.0, 2)
    elif pivot_mode == "ratio":
        pz = float(c_min[2] + spec["default_grip_ratio"] * ext_final[2])
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), pz))
    elif pivot_mode == "rear_center":
        pivot = Vector((float(c_mid[0]), float(c_max[1]), float(c_mid[2])))
    elif pivot_mode == "front_center":
        pivot = Vector((float(c_mid[0]), float(c_min[1]), float(c_mid[2])))
    elif pivot_mode == "head_socket":
        ratio = float(spec.get("default_grip_ratio", 0.44))
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), float(c_min[2] + ratio * ext_final[2])))
    elif pivot_mode == "inner_center":
        pivot = Vector((float(c_min[0] + 0.25 * ext_final[0]), float(c_mid[1]), float(c_mid[2])))
    else:
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), float(c_min[2])))

    pivot = pivot - pivot_offset
    shift_mat = Matrix.Translation(-pivot)
    for o in objs:
        o.data.transform(shift_mat)
        o.data.update()

    # 4. Smart UV-preserving Decimation across submeshes
    raw_tris = sum(max(len(p.vertices) - 2, 1) for o in objs for p in o.data.polygons)
    if target_tris > 0 and raw_tris > target_tris:
        ratio = max(0.01, min(1.0, target_tris / float(raw_tris)))
        for o in objs:
            decimate_mesh_obj(o, ratio, preserve_seams=preserve_seams, keep_quads=keep_quads)

    final_tris = sum(max(len(p.vertices) - 2, 1) for o in objs for p in o.data.polygons)

    # 5. Pixel-level PBR calibration (with non-metallic pixel protection!)
    r_mult = roughness_mult
    m_mult = metallic_mult
    v_mult = albedo_val_mult
    if pbr_mode == "dark_fantasy":
        v_mult *= 0.90
        r_mult *= 0.88
        m_mult *= 1.12

    if abs(r_mult - 1.0) > 1e-3 or abs(m_mult - 1.0) > 1e-3 or abs(v_mult - 1.0) > 1e-3:
        for o in objs:
            apply_pbr_pixel_adjustments(o, v_mult, r_mult, m_mult)

    coords_out = get_meshes_world_coords_np(objs)
    bmin = coords_out.min(axis=0)
    bmax = coords_out.max(axis=0)
    ext_b = bmax - bmin
    ext_gltf = [round(float(ext_b[0]), 4), round(float(ext_b[2]), 4), round(float(ext_b[1]), 4)]

    warnings: list[str] = []
    if grip_diameter_cm is not None:
        if grip_diameter_cm < 2.6:
            warnings.append(f"Grip diameter ({grip_diameter_cm} cm) is thinner than 2.8 cm human-hand target.")
        elif grip_diameter_cm > 4.4:
            warnings.append(f"Grip diameter ({grip_diameter_cm} cm) is thicker than 4.2 cm human-hand target.")

    return {
        "slot": slot,
        "bone": spec["bone"],
        "hide_submeshes": spec["hide_submeshes"],
        "socket_rot_deg": spec["socket_rot_deg"],
        "socket_offset": spec["socket_offset"],
        "auto_edge_rot_z_deg": auto_edge_rot_z,
        "scale_applied": round(scale_factor, 4),
        "raw_tris": raw_tris,
        "final_tris": final_tris,
        "submesh_names": [o.name for o in objs],
        "extents_gltf_xyz_m": ext_gltf,
        "grip_diameter_cm": grip_diameter_cm,
        "pbr_mode": pbr_mode,
        "preserve_seams": preserve_seams,
        "keep_quads": keep_quads,
        "warnings": warnings,
    }


def export_selected_glb(objs: list[bpy.types.Object], filepath: Path, export_skins: bool = False) -> None:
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
        export_skins=export_skins,
        export_materials="EXPORT",
        export_animations=False,
    )


def attach_to_bone(
    equip_objs: list[bpy.types.Object],
    arm_obj: bpy.types.Object,
    bone_name: str,
    local_offset: list[float],
    local_rot_deg: list[float],
    slot: str = "",
) -> None:
    """
    Attach equip_objs rigidly to bone_name in rest pose across ANY skeleton profile.
    For handheld weapons, uses `rig_adapter.compute_palm_frame()` for palm-crease seating.
    """
    actual_bone = rig_adapter.resolve_bone(arm_obj, bone_name)
    if not actual_bone:
        raise RuntimeError(f"Bone '{bone_name}' not found on mannequin armature {arm_obj.name}")

    bones = arm_obj.data.bones
    bone = bones[actual_bone]
    head_w = arm_obj.matrix_world @ bone.head_local
    tail_w = arm_obj.matrix_world @ bone.tail_local

    canon = rig_adapter.canonicalize_role_name(actual_bone)
    palm_frame = None
    if slot in ("weapon_1h", "weapon_2h", "staff") and canon in ("RightHand", "LeftHand"):
        palm_frame = rig_adapter.compute_palm_frame(arm_obj, "r" if canon == "RightHand" else "l")

    for equip_obj in equip_objs:
        equip_obj.parent = None
        if palm_frame is not None:
            palm_center, _palm_in, y_eq, z_eq = palm_frame
            x_eq = y_eq.cross(z_eq).normalized()
            y_eq = z_eq.cross(x_eq).normalized()
            rot_mat = Matrix((
                (x_eq.x, y_eq.x, z_eq.x, 0.0),
                (x_eq.y, y_eq.y, z_eq.y, 0.0),
                (x_eq.z, y_eq.z, z_eq.z, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ))
            if local_rot_deg and local_rot_deg != SLOT_DEFAULTS[slot]["socket_rot_deg"]:
                delta = Euler([math.radians(a) for a in local_rot_deg], "XYZ").to_matrix().to_4x4()
                rot_mat = rot_mat @ delta
            equip_obj.matrix_world = Matrix.Translation(palm_center + Vector(local_offset)) @ rot_mat
        else:
            anchor_w = head_w if slot in ("helmet_closed", "helmet_open") else head_w.lerp(tail_w, 0.5)
            equip_obj.location = anchor_w + Vector(local_offset)
            equip_obj.rotation_mode = "XYZ"
            equip_obj.rotation_euler = Euler([math.radians(a) for a in local_rot_deg], "XYZ")

    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    for equip_obj in equip_objs:
        equip_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    arm_obj.data.bones.active = bone
    bpy.ops.object.parent_set(type="BONE", keep_transform=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def run_wear_test(
    fitted_glb: Path,
    mirror_glb: Path | None,
    slot: str,
    meta: dict[str, Any],
    mannequin_path: Path,
    spec_path: Path,
    out_png: Path,
    save_blend: Path | None = None,
) -> str:
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(mannequin_path))
    arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm_obj is None:
        raise RuntimeError(f"No armature found in mannequin {mannequin_path}")

    landmarks = rig_adapter.estimate_body_landmarks(arm_obj)
    body_h = float(landmarks["height_m"])
    sole_z = float(landmarks["sole_z"])
    scale_h = body_h / 1.80

    render_qa.setup_studio_render_scene(
        panel_res_x=512,
        panel_res_y=512,
        engine="eevee",
        floor_z=sole_z,
        floor_radius=max(1.8, body_h * 1.25),
        light_scale=scale_h,
    )

    hide_names = set(meta.get("hide_submeshes", []))
    for o in bpy.data.objects:
        if o.type == "MESH" and any(
            o.name == h or o.name.startswith(h + ".") or o.name.lower().endswith("_" + h.lower())
            for h in hide_names
        ):
            o.hide_render = True
            o.hide_viewport = True

    poses_data = json.loads(spec_path.read_text(encoding="utf-8")).get("poses_euler_deg", {}) if spec_path.exists() else {}
    idle_pose = poses_data.get("Idle", {})
    attack_pose = poses_data.get("Attack_Swing", {})

    equip_objs = import_equipment_meshes(fitted_glb, join_meshes=False)
    if meta["bone"]:
        attach_to_bone(equip_objs, arm_obj, meta["bone"], meta["socket_offset"], meta["socket_rot_deg"], slot=slot)

    if mirror_glb and mirror_glb.exists() and SLOT_DEFAULTS[slot].get("mirror_bone"):
        mirror_objs = import_equipment_meshes(mirror_glb, join_meshes=False)
        off = list(meta["socket_offset"])
        off[0] = -off[0]
        rot = list(meta["socket_rot_deg"])
        rot[1] = -rot[1]
        attach_to_bone(mirror_objs, arm_obj, SLOT_DEFAULTS[slot]["mirror_bone"], off, rot, slot=slot)

    cam_data = bpy.data.cameras.new("WearCam")
    cam_obj = bpy.data.objects.new("WearCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    tmp_dir = out_png.parent / f"_wear_panels_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    panels = [tmp_dir / f"p{i}.png" for i in range(4)]

    # Panel 0: Top-Down 48deg Gameplay View (Idle)
    rig_adapter.apply_pose(arm_obj, idle_pose)
    render_qa.point_camera(
        cam_obj,
        Vector((-1.75 * scale_h, -2.65 * scale_h, sole_z + 3.30 * scale_h)),
        Vector((-0.12 * scale_h, -0.05 * scale_h, sole_z + 0.53 * body_h)),
        lens=50.0,
    )
    bpy.context.scene.render.filepath = str(panels[0])
    bpy.ops.render.render(write_still=True)

    # Panel 1: Top-Down 48deg Gameplay View (Attack Swing)
    rig_adapter.apply_pose(arm_obj, attack_pose)
    render_qa.point_camera(
        cam_obj,
        Vector((1.45 * scale_h, -2.95 * scale_h, sole_z + 3.55 * scale_h)),
        Vector((-0.05 * scale_h, -0.05 * scale_h, sole_z + 0.62 * body_h)),
        lens=46.0,
    )
    bpy.context.scene.render.filepath = str(panels[1])
    bpy.ops.render.render(write_still=True)

    # Switch back to Idle for socket close-ups
    rig_adapter.apply_pose(arm_obj, idle_pose)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    w_pts = []
    for eq in equip_objs:
        eval_eq = eq.evaluated_get(deps)
        w_pts.extend(eval_eq.matrix_world @ Vector(c) for c in eval_eq.bound_box)
    eq_center = sum(w_pts, Vector((0.0, 0.0, 0.0))) / max(len(w_pts), 1)
    eq_extent = max(
        max(p.x for p in w_pts) - min(p.x for p in w_pts),
        max(p.y for p in w_pts) - min(p.y for p in w_pts),
        max(p.z for p in w_pts) - min(p.z for p in w_pts),
        0.45 * scale_h,
    )
    if slot in ("helmet_closed", "helmet_open"):
        focus = eq_center + Vector((0.0, 0.0, -0.02 * scale_h))
        dist = max(0.88 * scale_h, eq_extent * 2.55)
    else:
        focus = eq_center.lerp(Vector((0.0, 0.0, sole_z + 0.58 * body_h)), 0.25)
        dist = max(1.35 * scale_h, eq_extent * 1.95)

    # Panel 2: Front Close-Up
    render_qa.point_camera(cam_obj, focus + Vector((0.10 * scale_h, -dist, 0.15 * scale_h)), focus, lens=62.0)
    bpy.context.scene.render.filepath = str(panels[2])
    bpy.ops.render.render(write_still=True)

    # Panel 3: Side Close-Up
    side_sign = -1.0 if meta["bone"] in ("RightHand", "RightLowerArm", "RightUpperArm") else 1.0
    render_qa.point_camera(cam_obj, focus + Vector((side_sign * dist, -0.35 * scale_h, 0.12 * scale_h)), focus, lens=62.0)
    bpy.context.scene.render.filepath = str(panels[3])
    bpy.ops.render.render(write_still=True)

    render_qa.stitch_2x2_png(panels, out_png)
    for p in panels:
        if p.exists():
            p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    return str(out_png)


_SLOT_SEMANTIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "armor_suit": rig_adapter.SEMANTIC_BODY_NON_HEAD,
    "chest": ("Body_Torso", "Body_UpperArms", "Body_Forearms"),
    "gloves": ("Body_Hands", "Body_Forearms"),
    "legs": ("Body_Thighs", "Body_Calves"),
    "boots": ("Body_Feet", "Body_Calves"),
    "helmet_closed": ("Head", "Hair"),
    "helmet_open": ("Hair",),
}

_SLOT_SEMANTIC_PRIMARY: dict[str, tuple[str, ...]] = {
    "chest": ("Body_Torso",),
    "gloves": ("Body_Hands",),
    "legs": ("Body_Thighs",),
    "boots": ("Body_Feet",),
}


def compute_part_hide_submeshes(
    equip_obj: bpy.types.Object,
    body_meshes: list[bpy.types.Object],
    slot_name: str,
    body_h: float = 1.80,
    coverage_threshold: float = 0.25,
) -> list[str]:
    """
    Compute runtime `hide_submeshes` for an armor suit or split armor part.
    - When target mannequin uses Morphology A 8-region semantic submeshes (`Head`, `Body_Torso`, ...),
      computes exact per-region geometric proximity + Z-band overlap so only covered body regions are hidden.
    - When target mannequin uses a legacy monolithic `Body` mesh, returns `[m.name for m in body_meshes]`
      (preserving `["Body"]` 100% backward compatibility).
    """
    mesh_names = [m.name for m in body_meshes]
    if not rig_adapter.is_semantic_body_partition(mesh_names):
        return mesh_names

    candidates = set(_SLOT_SEMANTIC_CANDIDATES.get(slot_name, rig_adapter.SEMANTIC_BODY_NON_HEAD))
    eq_pts = get_meshes_world_coords_np([equip_obj])
    if len(eq_pts) == 0:
        return []

    eq_z_min = float(eq_pts[:, 2].min())
    eq_z_max = float(eq_pts[:, 2].max())
    kd = KDTree(len(eq_pts))
    for i, pt in enumerate(eq_pts):
        kd.insert(Vector((float(pt[0]), float(pt[1]), float(pt[2]))), i)
    kd.balance()

    shell_dist = max(0.065, 0.055 * float(body_h))
    by_name = {m.name: m for m in body_meshes}
    covered: list[str] = []

    for reg_name in rig_adapter.SEMANTIC_BODY_SUBMESHES:
        if reg_name not in candidates or reg_name not in by_name:
            continue
        m = by_name[reg_name]
        m_pts = get_meshes_world_coords_np([m])
        if len(m_pts) == 0:
            continue
        mz_min = float(m_pts[:, 2].min())
        mz_max = float(m_pts[:, 2].max())
        mz_span = max(mz_max - mz_min, 1e-4)
        z_overlap = max(0.0, min(eq_z_max, mz_max) - max(eq_z_min, mz_min))
        if z_overlap < 0.12 * mz_span:
            continue

        # Stride-sample dense submeshes so coverage check stays <10ms
        step = max(1, len(m_pts) // 800)
        sample_pts = m_pts[::step]
        hits = 0
        for sp in sample_pts:
            _co, _idx, dist = kd.find(Vector((float(sp[0]), float(sp[1]), float(sp[2]))))
            if dist <= shell_dist:
                hits += 1
        cov_ratio = hits / float(len(sample_pts))
        if cov_ratio >= coverage_threshold:
            covered.append(reg_name)

    if not covered:
        for prim in _SLOT_SEMANTIC_PRIMARY.get(slot_name, ()):
            if prim in by_name:
                covered.append(prim)
    return covered


def split_and_export_armor_parts(
    arm_obj: bpy.types.Object,
    armor_obj: bpy.types.Object,
    out_glb: Path,
    body_meshes: list[bpy.types.Object] | None = None,
    body_h: float = 1.80,
) -> dict[str, dict[str, Any]]:
    """
    Split a rigged full-body armor_suit mesh cleanly along anatomical bone-group boundaries into
    4 independent mix-and-match slots (`chest`, `gloves`, `legs`, `boots`) using `rig_adapter`
    (works across Godot/Quaternius, MPFB2, UE Mannequin, CC4/CC5, Mixamo, VRoid, and Rigify rigs!).
    """
    vg_slot: dict[int, str] = {}
    for vg in armor_obj.vertex_groups:
        s = rig_adapter.classify_bone_to_armor_slot(vg.name)
        if s:
            vg_slot[vg.index] = s

    verts = armor_obj.data.vertices
    poly_slots: list[str] = []
    for poly in armor_obj.data.polygons:
        totals = {"chest": 0.0, "gloves": 0.0, "legs": 0.0, "boots": 0.0}
        for vi in poly.vertices:
            for g in verts[vi].groups:
                s = vg_slot.get(g.group)
                if s:
                    totals[s] += g.weight
        best = max(totals.items(), key=lambda kv: kv[1])
        poly_slots.append(best[0] if best[1] > 1e-4 else "chest")

    ref_body_meshes = list(body_meshes) if body_meshes else []
    parts_meta: dict[str, dict[str, Any]] = {}
    for slot_name in ("chest", "gloves", "legs", "boots"):
        keep_indices = {i for i, s in enumerate(poly_slots) if s == slot_name}
        if not keep_indices:
            continue
        part = armor_obj.copy()
        part.data = armor_obj.data.copy()
        part.name = f"Armor_{slot_name.capitalize()}"
        bpy.context.collection.objects.link(part)

        bpy.ops.object.select_all(action="DESELECT")
        part.select_set(True)
        bpy.context.view_layer.objects.active = part
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(part.data)
        bm.faces.ensure_lookup_table()
        del_faces = [f for idx, f in enumerate(bm.faces) if idx not in keep_indices]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        bmesh.update_edit_mesh(part.data)
        bpy.ops.object.mode_set(mode="OBJECT")

        part_tris = sum(max(len(p.vertices) - 2, 1) for p in part.data.polygons)
        part_hide = (
            compute_part_hide_submeshes(part, ref_body_meshes, slot_name, body_h=body_h)
            if ref_body_meshes
            else ["Body"]
        )
        part_glb = out_glb.with_name(f"{out_glb.stem}_{slot_name}.glb")
        export_selected_glb([arm_obj, part], part_glb, export_skins=True)
        parts_meta[slot_name] = {
            "glb": str(part_glb),
            "tris": part_tris,
            "size_kb": round(part_glb.stat().st_size / 1024.0, 1),
            "hide_submeshes": part_hide,
        }
        bpy.data.objects.remove(part, do_unlink=True)
    return parts_meta


def fit_and_rig_armor_suit(
    raw_glb: Path,
    out_glb: Path,
    mannequin_path: Path,
    spec_path: Path,
    target_length: float | None,
    scale_mult: float,
    pivot_offset: Vector,
    rot_deg: Vector,
    target_tris: int,
    pbr_mode: str,
    roughness_mult: float,
    metallic_mult: float,
    albedo_val_mult: float,
    tier: str,
    wear_test: bool,
    split_parts: bool = False,
    body_mesh_name: str | None = None,
    neck_liner: bool = False,
    collapse_fingers: bool = False,
    preserve_seams: bool = False,
    keep_quads: bool = False,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    """
    Auto-fit and rig a 3D A-pose headless full-body armor GLB onto ANY supported humanoid rig
    (Godot/Quaternius, MPFB2, CC4/CC5, UE Mannequin, Mixamo, Rigify) using dynamic bone-derived
    landmarks, pose-matched DATA_TRANSFER, and volume-preserving bind-pose retargeting.
    """
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(mannequin_path))
    arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm_obj is None:
        raise RuntimeError(f"Mannequin {mannequin_path} must contain an ARMATURE.")

    body_meshes = rig_adapter.find_body_meshes(arm_obj, explicit_name=body_mesh_name, include_head=False)
    if not body_meshes:
        raise RuntimeError(f"Mannequin {mannequin_path} contains no usable body mesh.")

    all_rigged_meshes = rig_adapter.find_rigged_meshes(arm_obj)
    landmarks = rig_adapter.estimate_body_landmarks(arm_obj, all_rigged_meshes or body_meshes)
    body_h = float(landmarks["height_m"])
    sole_z = float(landmarks["sole_z"])
    torso_y = float(landmarks["torso_y"])
    center_x = float(landmarks["center_x"])
    sh_half = float(landmarks["shoulder_width"]) * 0.5
    hip_half = float(landmarks["hip_width"]) * 0.5
    neck_z = float(landmarks["neck"].z)
    hips_z = float(landmarks["hips"].z)

    # Derive proportional default armor height from skeleton landmarks unless explicitly overridden
    eff_target_length = float(target_length) if target_length is not None else max(0.5, (neck_z - sole_z) * 1.04)

    # Record untouched rest-pose limb directions for bind-pose retargeting
    retarget_roles = [
        "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftUpperLeg", "LeftLowerLeg",
        "RightUpperLeg", "RightLowerLeg",
    ]
    mw = arm_obj.matrix_world
    rest_dirs: dict[str, Vector] = {}
    for role in retarget_roles:
        actual = rig_adapter.resolve_bone(arm_obj, role)
        if actual and actual in arm_obj.data.bones:
            b = arm_obj.data.bones[actual]
            d = (mw @ b.tail_local) - (mw @ b.head_local)
            if d.length > 1e-5:
                rest_dirs[role] = d.normalized()

    # Import raw armor mesh
    armor_obj = import_equipment_mesh(raw_glb, join_meshes=True)
    armor_obj.name = "ArmorSuit"

    if any(abs(a) > 1e-5 for a in rot_deg):
        armor_obj.rotation_mode = "XYZ"
        armor_obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        bpy.ops.object.select_all(action="DESELECT")
        armor_obj.select_set(True)
        bpy.context.view_layer.objects.active = armor_obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    # Scale armor proportionally to target skeleton landmarks
    coords = get_mesh_coords_np(armor_obj)
    bmin, bmax = coords.min(axis=0), coords.max(axis=0)
    raw_h = max(float(bmax[2] - bmin[2]), 1e-5)
    scale_factor = (eff_target_length * scale_mult) / raw_h
    armor_obj.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.select_all(action="DESELECT")
    armor_obj.select_set(True)
    bpy.context.view_layer.objects.active = armor_obj
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Align X to skeleton center_x, Y to landmark torso_y, Z bottom to sole_z
    coords = get_mesh_coords_np(armor_obj)
    bmin, bmax = coords.min(axis=0), coords.max(axis=0)
    torso_z_lo = sole_z + (hips_z - sole_z) * 0.78
    torso_z_hi = sole_z + (neck_z - sole_z) * 0.90
    torso_mask = (
        (np.abs(coords[:, 0] - float((bmin[0] + bmax[0]) * 0.5)) < max(sh_half * 0.95, 0.14 * body_h))
        & ((coords[:, 2] - float(bmin[2]) + sole_z) > torso_z_lo)
        & ((coords[:, 2] - float(bmin[2]) + sole_z) < torso_z_hi)
    )
    armor_torso_y = float(np.median(coords[torso_mask, 1])) if np.any(torso_mask) else float((bmin[1] + bmax[1]) * 0.5)

    shift = Vector((
        center_x - float((bmin[0] + bmax[0]) * 0.5) + pivot_offset.x,
        (torso_y - armor_torso_y) + pivot_offset.y,
        (sole_z - float(bmin[2])) + pivot_offset.z,
    ))
    armor_obj.data.transform(Matrix.Translation(shift))
    armor_obj.data.update()

    # Decimate before weight transfer so skinning matches final topology
    raw_tris = sum(max(len(p.vertices) - 2, 1) for p in armor_obj.data.polygons)
    if target_tris > 0 and raw_tris > target_tris:
        ratio = max(0.01, min(1.0, target_tris / float(raw_tris)))
        decimate_mesh_obj(armor_obj, ratio, preserve_seams=preserve_seams, keep_quads=keep_quads)
    final_tris = sum(max(len(p.vertices) - 2, 1) for p in armor_obj.data.polygons)

    # Pixel-level PBR calibration (non-metallic pixels protected)
    r_mult, m_mult, v_mult = roughness_mult, metallic_mult, albedo_val_mult
    if pbr_mode == "dark_fantasy":
        v_mult *= 0.90
        r_mult *= 0.88
        m_mult *= 1.12
    if abs(r_mult - 1.0) > 1e-3 or abs(m_mult - 1.0) > 1e-3 or abs(v_mult - 1.0) > 1e-3:
        apply_pbr_pixel_adjustments(armor_obj, v_mult, r_mult, m_mult)

    # Estimate planar A-pose arm & leg directions dynamically using bone landmarks!
    coords = get_mesh_coords_np(armor_obj)
    sh_l_pos = landmarks["shoulder_l"]
    wr_l_pos = landmarks["wrist_l"]
    hip_l_pos = landmarks["hip_l"]
    ank_l_pos = landmarks["ankle_l"]
    side_sign_l = 1.0 if (sh_l_pos.x - center_x) >= 0.0 else -1.0

    # Sample armor shoulder & wrist regions proportionally to skeleton landmarks
    dx_l = (coords[:, 0] - center_x) * side_sign_l
    sh_band_lo = max(abs(sh_l_pos.x - center_x) * 0.95, 0.11 * body_h)
    sh_band_hi = sh_band_lo + 0.09 * body_h
    wr_band_lo = sh_band_hi + 0.06 * body_h

    sh_l = coords[
        (dx_l > sh_band_lo) & (dx_l < sh_band_hi)
        & (coords[:, 2] > sh_l_pos.z - 0.15 * body_h)
        & (coords[:, 2] < sh_l_pos.z + 0.06 * body_h)
    ]
    wr_l = coords[
        (dx_l > wr_band_lo)
        & (coords[:, 2] > sole_z + 0.36 * body_h)
        & (coords[:, 2] < sh_l_pos.z - 0.05 * body_h)
    ]
    if len(sh_l) > 8 and len(wr_l) > 8:
        p_sh = Vector(np.median(sh_l, axis=0).tolist())
        p_wr = Vector(np.median(wr_l, axis=0).tolist())
        arm_dir_l = p_wr - p_sh
        arm_dir_l.y = 0.0
        arm_dir_l = arm_dir_l.normalized() if arm_dir_l.length > 1e-4 else Vector((side_sign_l * 0.68, 0.0, -0.73)).normalized()
    else:
        fallback_arm = (wr_l_pos - sh_l_pos)
        fallback_arm.y = 0.0
        arm_dir_l = fallback_arm.normalized() if fallback_arm.length > 1e-4 else Vector((side_sign_l * 0.68, 0.0, -0.73)).normalized()
    arm_dir_r = Vector((-arm_dir_l.x, arm_dir_l.y, arm_dir_l.z))

    hip_pts = coords[
        (dx_l > 0.02 * body_h) & (dx_l < max(hip_half * 2.4, 0.16 * body_h))
        & (coords[:, 2] > hip_l_pos.z - 0.12 * body_h)
        & (coords[:, 2] < hip_l_pos.z + 0.04 * body_h)
    ]
    ank_pts = coords[
        (dx_l > 0.02 * body_h) & (dx_l < max(hip_half * 3.0, 0.20 * body_h))
        & (coords[:, 2] > sole_z + 0.03 * body_h)
        & (coords[:, 2] < max(ank_l_pos.z + 0.12 * body_h, sole_z + 0.16 * body_h))
    ]
    if len(hip_pts) > 8 and len(ank_pts) > 8:
        leg_dir_l = Vector(np.median(ank_pts, axis=0).tolist()) - Vector(np.median(hip_pts, axis=0).tolist())
        leg_dir_l.y = 0.0
        leg_dir_l = leg_dir_l.normalized() if leg_dir_l.length > 1e-4 else Vector((side_sign_l * 0.08, 0.0, -0.996)).normalized()
    else:
        fallback_leg = ank_l_pos - hip_l_pos
        fallback_leg.y = 0.0
        leg_dir_l = fallback_leg.normalized() if fallback_leg.length > 1e-4 else Vector((side_sign_l * 0.08, 0.0, -0.996)).normalized()
    leg_dir_r = Vector((-leg_dir_l.x, leg_dir_l.y, leg_dir_l.z))

    apose_spec = {
        "aim_dirs": {
            "LeftUpperArm": list(arm_dir_l),
            "LeftLowerArm": list(arm_dir_l),
            "LeftHand": list(arm_dir_l),
            "RightUpperArm": list(arm_dir_r),
            "RightLowerArm": list(arm_dir_r),
            "RightHand": list(arm_dir_r),
            "LeftUpperLeg": list(leg_dir_l),
            "LeftLowerLeg": list(leg_dir_l),
            "RightUpperLeg": list(leg_dir_r),
            "RightLowerLeg": list(leg_dir_r),
        }
    }
    rig_adapter.apply_pose(arm_obj, apose_spec)

    # Bake pose-matched Body donor from ALL discovered body meshes (handles multi-part rigs like HeroMale.glb!)
    donor_parts: list[bpy.types.Object] = []
    for idx, bm_obj in enumerate(body_meshes):
        dup = bm_obj.copy()
        dup.data = bm_obj.data.copy()
        dup.name = f"Body_APose_Donor_{idx}"
        bpy.context.collection.objects.link(dup)
        bpy.ops.object.select_all(action="DESELECT")
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        for mod in list(dup.modifiers):
            if mod.type == "ARMATURE":
                bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        donor_parts.append(dup)

    if len(donor_parts) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for dp in donor_parts:
            dp.select_set(True)
        bpy.context.view_layer.objects.active = donor_parts[0]
        bpy.ops.object.join()
    body_apose = donor_parts[0]
    body_apose.name = "Body_APose_Donor"

    # Transfer skin weights from Body_APose_Donor -> armor_obj
    bpy.ops.object.select_all(action="DESELECT")
    armor_obj.select_set(True)
    bpy.context.view_layer.objects.active = armor_obj
    dt = armor_obj.modifiers.new(name="TransferRig", type="DATA_TRANSFER")
    dt.object = body_apose
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)

    # Optional explicit finger-weight collapse into LeftHand/RightHand (rig-agnostic!)
    if collapse_fingers:
        for side_char, hand_role in (("l", "LeftHand"), ("r", "RightHand")):
            hand_bone = rig_adapter.resolve_bone(arm_obj, hand_role)
            if not hand_bone:
                continue
            hand_vg = armor_obj.vertex_groups.get(hand_bone) or armor_obj.vertex_groups.new(name=hand_bone)
            finger_names = set(rig_adapter.get_finger_bone_groups(arm_obj, side_char))
            f_vgs = [vg for vg in list(armor_obj.vertex_groups) if vg.name in finger_names]
            if f_vgs:
                f_indices = {vg.index for vg in f_vgs}
                for v in armor_obj.data.vertices:
                    add_w = sum(g.weight for g in v.groups if g.group in f_indices)
                    if add_w > 1e-5:
                        hand_vg.add([v.index], add_w, "ADD")
                for vg in f_vgs:
                    armor_obj.vertex_groups.remove(vg)

    # Smooth & normalize weights (max 4 bone influences per vertex for glTF 2.0 / Godot)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.45, repeat=3)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Dual-pose bind-pose retargeting back to untouched target skeleton Rest Pose
    arm_apose = arm_obj.copy()
    arm_apose.data = arm_obj.data.copy()
    arm_apose.name = "Armature_APose_Temp"
    bpy.context.collection.objects.link(arm_apose)
    bpy.ops.object.select_all(action="DESELECT")
    arm_apose.select_set(True)
    bpy.context.view_layer.objects.active = arm_apose
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    rig_adapter.apply_pose(arm_apose, {"aim_dirs": {k: list(v) for k, v in rest_dirs.items()}})

    bpy.ops.object.select_all(action="DESELECT")
    armor_obj.select_set(True)
    bpy.context.view_layer.objects.active = armor_obj
    rebind_mod = armor_obj.modifiers.new(name="RetargetToRest", type="ARMATURE")
    rebind_mod.object = arm_apose
    rebind_mod.use_deform_preserve_volume = True
    bpy.ops.object.modifier_apply(modifier=rebind_mod.name)

    bpy.data.objects.remove(body_apose, do_unlink=True)
    bpy.data.objects.remove(arm_apose, do_unlink=True)
    rig_adapter.apply_pose(arm_obj, {})

    # Optional inner neck liner (OFF by default; enable explicitly via --neck-liner for enclosed gorgets)
    if neck_liner:
        neck_bone = rig_adapter.resolve_bone(arm_obj, "Neck")
        head_bone = rig_adapter.resolve_bone(arm_obj, "Head")
        if neck_bone and head_bone:
            scale_h = body_h / 1.80
            nb = arm_obj.data.bones[neck_bone]
            hb = arm_obj.data.bones[head_bone]
            p_bot = (mw @ nb.head_local) + Vector((0.0, 0.0, -0.06 * scale_h))
            p_top = (mw @ hb.head_local) + Vector((0.0, 0.0, 0.02 * scale_h))
            mid = (p_bot + p_top) * 0.5
            h_len = max((p_top - p_bot).length, 0.12 * scale_h)
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.064 * scale_h, depth=h_len, location=mid)
            liner = bpy.context.active_object
            liner.name = "NeckLiner"
            liner.data.polygons.foreach_set("use_smooth", [True] * len(liner.data.polygons))
            for v in liner.data.vertices:
                t = (v.co.z + h_len * 0.5) / h_len
                rad_scale = 1.12 * (1.0 - t) + 0.88 * t
                v.co.x *= rad_scale
                v.co.y *= rad_scale * 1.05
            lmat = bpy.data.materials.new("DarkMailNeckLiner")
            lmat.use_nodes = True
            lbsdf = next(n for n in lmat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
            lbsdf.inputs["Base Color"].default_value = (0.04, 0.042, 0.048, 1.0)
            lbsdf.inputs["Metallic"].default_value = 0.55
            lbsdf.inputs["Roughness"].default_value = 0.62
            liner.data.materials.append(lmat)
            vg_n = liner.vertex_groups.new(name=neck_bone)
            vg_h = liner.vertex_groups.new(name=head_bone)
            for v in liner.data.vertices:
                t = max(0.0, min(1.0, (v.co.z + h_len * 0.5) / h_len))
                vg_n.add([v.index], 1.0 - t * 0.65, "REPLACE")
                vg_h.add([v.index], t * 0.65, "REPLACE")
            bpy.ops.object.select_all(action="DESELECT")
            liner.select_set(True)
            armor_obj.select_set(True)
            bpy.context.view_layer.objects.active = armor_obj
            bpy.ops.object.join()

    # Parent armor_obj cleanly to untouched target armature
    armor_obj.parent = arm_obj
    arm_mod = armor_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True

    export_selected_glb([arm_obj, armor_obj], out_glb, export_skins=True)

    armor_hide = compute_part_hide_submeshes(armor_obj, body_meshes, "armor_suit", body_h=body_h)
    split_meta = (
        split_and_export_armor_parts(arm_obj, armor_obj, out_glb, body_meshes=body_meshes, body_h=body_h)
        if split_parts
        else {}
    )

    coords_out = get_mesh_coords_np(armor_obj)
    ext_b = coords_out.max(axis=0) - coords_out.min(axis=0)
    ext_gltf = [round(float(ext_b[0]), 4), round(float(ext_b[2]), 4), round(float(ext_b[1]), 4)]
    final_tris_exported = sum(max(len(p.vertices) - 2, 1) for p in armor_obj.data.polygons)

    meta: dict[str, Any] = {
        "slot": "armor_suit",
        "tier": tier,
        "rig_profile": landmarks["rig_profile"],
        "mannequin_height_m": body_h,
        "body_meshes_used": [m.name for m in body_meshes],
        "semantic_body_partition": rig_adapter.is_semantic_body_partition([m.name for m in body_meshes]),
        "bone": "SKELETON_SKINNED",
        "bones_bound": len(armor_obj.vertex_groups),
        "hide_submeshes": armor_hide,
        "scale_applied": round(scale_factor, 4),
        "raw_tris": raw_tris,
        "final_tris": final_tris_exported,
        "neck_liner_added": neck_liner,
        "fingers_collapsed": collapse_fingers,
        "preserve_seams": preserve_seams,
        "keep_quads": keep_quads,
        "extents_gltf_xyz_m": ext_gltf,
        "pbr_mode": pbr_mode,
        "fitted_glb": str(out_glb),
        "size_kb": round(out_glb.stat().st_size / 1024.0, 1),
        "split_parts": split_meta,
        "warnings": [],
    }

    if wear_test:
        scale_h = body_h / 1.80
        render_qa.setup_studio_render_scene(
            panel_res_x=512,
            panel_res_y=512,
            engine="eevee",
            floor_z=sole_z,
            floor_radius=max(1.8, body_h * 1.25),
            light_scale=scale_h,
        )
        for bm_obj in body_meshes:
            bm_obj.hide_render = True
            bm_obj.hide_viewport = True

        poses_data = json.loads(spec_path.read_text(encoding="utf-8")).get("poses_euler_deg", {}) if spec_path.exists() else {}
        idle_pose = poses_data.get("Idle", {})
        attack_pose = poses_data.get("Attack_Swing", {})

        cam_data = bpy.data.cameras.new("ArmorCam")
        cam_obj = bpy.data.objects.new("ArmorCam", cam_data)
        bpy.context.collection.objects.link(cam_obj)
        bpy.context.scene.camera = cam_obj

        wear_png = out_glb.with_name(out_glb.stem + "_wear_test.png")
        tmp_dir = wear_png.parent / f"_wear_panels_{out_glb.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        panels = [tmp_dir / f"p{i}.png" for i in range(4)]

        mid_z = sole_z + 0.51 * body_h
        rig_adapter.apply_pose(arm_obj, idle_pose)
        render_qa.point_camera(cam_obj, Vector((-1.75 * scale_h, -2.65 * scale_h, sole_z + 3.30 * scale_h)), Vector((center_x, torso_y, mid_z)), lens=50.0)
        bpy.context.scene.render.filepath = str(panels[0])
        bpy.ops.render.render(write_still=True)

        rig_adapter.apply_pose(arm_obj, attack_pose)
        render_qa.point_camera(cam_obj, Vector((1.45 * scale_h, -2.95 * scale_h, sole_z + 3.55 * scale_h)), Vector((center_x, torso_y, sole_z + 0.58 * body_h)), lens=46.0)
        bpy.context.scene.render.filepath = str(panels[1])
        bpy.ops.render.render(write_still=True)

        rig_adapter.apply_pose(arm_obj, idle_pose)
        render_qa.point_camera(cam_obj, Vector((center_x + 0.12 * scale_h, torso_y - 3.25 * scale_h, sole_z + 0.53 * body_h)), Vector((center_x, torso_y, mid_z)), lens=52.0)
        bpy.context.scene.render.filepath = str(panels[2])
        bpy.ops.render.render(write_still=True)

        render_qa.point_camera(cam_obj, Vector((center_x - 1.75 * scale_h, torso_y + 2.65 * scale_h, sole_z + 0.61 * body_h)), Vector((center_x, torso_y, mid_z)), lens=52.0)
        bpy.context.scene.render.filepath = str(panels[3])
        bpy.ops.render.render(write_still=True)

        render_qa.stitch_2x2_png(panels, wear_png)
        for p in panels:
            if p.exists():
                p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
        meta["wear_test_png"] = str(wear_png)

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))
        meta["blend_path"] = str(save_blend)

    socket_json = out_glb.with_name(out_glb.stem + "_socket.json")
    socket_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["socket_json"] = str(socket_json)
    meta["ok"] = True
    return meta


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3.1 equipment fitter & wear-test renderer")
    parser.add_argument("--input", required=True)
    parser.add_argument("--slot", required=True, choices=sorted(SLOT_DEFAULTS.keys()))
    parser.add_argument("--tier", choices=["common", "standard", "hero"], default="standard", help="Asset quality tier controlling default triangle budget")
    parser.add_argument("--output", required=True, help="Output fitted .glb path")
    parser.add_argument("--length", type=float, help="Override target physical length/height in meters")
    parser.add_argument("--scale-mult", type=float, default=1.0)
    parser.add_argument("--grip-ratio", type=float, help="Override normalized 0..1 grip/pivot height ratio")
    parser.add_argument("--pivot-offset", help="Fine pivot offset x,y,z in meters")
    parser.add_argument("--rot-deg", help="Additional orientation rotation rx,ry,rz in degrees")
    parser.add_argument("--socket-rot-deg", help="Override bone attachment rotation rx,ry,rz in degrees")
    parser.add_argument("--socket-offset", help="Override bone attachment offset x,y,z in meters")
    parser.add_argument("--target-tris", type=int, help="Target triangle budget (0 disables decimation)")
    parser.add_argument("--pbr-mode", choices=["keep", "dark_fantasy"], default="keep")
    parser.add_argument("--roughness-mult", type=float, default=1.0)
    parser.add_argument("--metallic-mult", type=float, default=1.0)
    parser.add_argument("--albedo-val-mult", type=float, default=1.0)
    parser.add_argument("--wear-test", action="store_true", help="Render 4-panel multi-pose character wear-test sheet")
    parser.add_argument("--split-parts", action="store_true", help="For armor_suit: export 4 mix-and-match skinned sub-part GLBs (chest, gloves, legs, boots)")
    parser.add_argument("--mannequin", help="Path to rigged reference mannequin .glb")
    parser.add_argument("--mannequin-spec", help="Path to mannequin_spec.json")
    parser.add_argument("--body-mesh", help="Explicit body mesh name on custom mannequin (auto-detected if omitted)")
    parser.add_argument("--no-join-meshes", action="store_true", help="Preserve separate submeshes (Head/Eyes/Hair/Body) instead of joining")
    parser.add_argument("--neck-liner", action="store_true", help="For armor_suit: inject an inner mail neck liner (OFF by default)")
    parser.add_argument("--collapse-fingers", action="store_true", help="For armor_suit: collapse finger bone weights into LeftHand/RightHand")
    parser.add_argument("--preserve-seams", action="store_true", help="Protect UV & seam boundaries during decimation")
    parser.add_argument("--keep-quads", action="store_true", help="Do not force triangulation during decimation")
    parser.add_argument("--save-blend", help="Optional .blend output path for manual GUI editing")
    args = parser.parse_args(argv)

    spec = SLOT_DEFAULTS[args.slot]
    tier_default_tris = TIER_TRIS_TABLE[args.tier].get(args.slot, spec["target_tris"])
    target_tris = args.target_tris if args.target_tris is not None else tier_default_tris
    save_blend_p = Path(args.save_blend).resolve() if args.save_blend else None

    if args.slot == "armor_suit":
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        mannequin_p = Path(args.mannequin) if args.mannequin else (assets_dir / "standard_humanoid_ref.glb")
        spec_p = Path(args.mannequin_spec) if args.mannequin_spec else (assets_dir / "mannequin_spec.json")
        meta = fit_and_rig_armor_suit(
            raw_glb=Path(args.input),
            out_glb=Path(args.output),
            mannequin_path=mannequin_p,
            spec_path=spec_p,
            target_length=args.length,  # None -> dynamically derived from mannequin landmarks!
            scale_mult=args.scale_mult,
            pivot_offset=parse_vec3(args.pivot_offset),
            rot_deg=parse_vec3(args.rot_deg),
            target_tris=target_tris,
            pbr_mode=args.pbr_mode,
            roughness_mult=args.roughness_mult,
            metallic_mult=args.metallic_mult,
            albedo_val_mult=args.albedo_val_mult,
            tier=args.tier,
            wear_test=args.wear_test,
            split_parts=args.split_parts,
            body_mesh_name=args.body_mesh,
            neck_liner=args.neck_liner,
            collapse_fingers=args.collapse_fingers,
            preserve_seams=args.preserve_seams,
            keep_quads=args.keep_quads,
            save_blend=save_blend_p,
        )
        print("FIT_RESULT_JSON:" + json.dumps(meta))
        return

    target_length = args.length if args.length is not None else spec["target_length_m"]

    clear_scene()
    objs = import_equipment_meshes(Path(args.input), join_meshes=not args.no_join_meshes)
    meta = calibrate_equipment(
        objs=objs,
        slot=args.slot,
        target_length=target_length,
        scale_mult=args.scale_mult,
        grip_ratio_override=args.grip_ratio,
        pivot_offset=parse_vec3(args.pivot_offset),
        rot_deg=parse_vec3(args.rot_deg),
        target_tris=target_tris,
        pbr_mode=args.pbr_mode,
        roughness_mult=args.roughness_mult,
        metallic_mult=args.metallic_mult,
        albedo_val_mult=args.albedo_val_mult,
        preserve_seams=args.preserve_seams,
        keep_quads=args.keep_quads,
    )

    meta["tier"] = args.tier
    if args.socket_rot_deg:
        v = parse_vec3(args.socket_rot_deg)
        meta["socket_rot_deg"] = [v.x, v.y, v.z]
    if args.socket_offset:
        v = parse_vec3(args.socket_offset)
        meta["socket_offset"] = [v.x, v.y, v.z]

    out_glb = Path(args.output)
    export_selected_glb(objs, out_glb)
    meta["fitted_glb"] = str(out_glb)
    meta["size_kb"] = round(out_glb.stat().st_size / 1024.0, 1)

    # Resolve helmet hide_submeshes against target mannequin submeshes when provided
    if args.slot in ("helmet_closed", "helmet_open") and args.mannequin:
        mp = Path(args.mannequin)
        if mp.exists():
            clear_scene()
            bpy.ops.import_scene.gltf(filepath=str(mp))
            shapes = rig_adapter.get_bone_custom_shapes()
            m_names = [o.name for o in bpy.data.objects if rig_adapter.is_scene_mesh(o, shapes)]
            is_sem = rig_adapter.is_semantic_body_partition(m_names)
            meta["semantic_body_partition"] = is_sem
            if args.slot == "helmet_closed":
                head_meshes = [n for n in m_names if n == "Head" or n.lower().endswith("_head")]
                hair_meshes = [n for n in m_names if n == "Hair" or "hair" in n.lower()]
                hides = list(dict.fromkeys((head_meshes or ["Head"]) + (hair_meshes or ["Hair"])))
                meta["hide_submeshes"] = hides
            elif args.slot == "helmet_open":
                hair_meshes = [n for n in m_names if n == "Hair" or "hair" in n.lower()]
                meta["hide_submeshes"] = list(dict.fromkeys(hair_meshes or ["Hair"]))
            # Reload fitted objects cleanly if save_blend is requested without wear_test
            if save_blend_p is not None and not args.wear_test:
                clear_scene()
                objs = import_equipment_meshes(out_glb, join_meshes=False)

    if save_blend_p is not None and not args.wear_test:
        save_blend_p.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_p))
        meta["blend_path"] = str(save_blend_p)

    # Mirror export for symmetric pauldron pairs
    mirror_glb: Path | None = None
    if args.slot == "pauldron_pair":
        mirror_glb = out_glb.with_name(out_glb.stem + "_right.glb")
        for o in objs:
            o.scale = (-1.0, 1.0, 1.0)
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.normals_make_consistent(inside=False)
            bpy.ops.object.mode_set(mode="OBJECT")
        export_selected_glb(objs, mirror_glb)
        meta["mirror_glb"] = str(mirror_glb)
        meta["mirror_bone"] = spec["mirror_bone"]

    # Optional multi-pose character wear-test render
    if args.wear_test and args.slot not in ("prop", "monster"):
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        mannequin_p = Path(args.mannequin) if args.mannequin else (assets_dir / "standard_humanoid_ref.glb")
        spec_p = Path(args.mannequin_spec) if args.mannequin_spec else (assets_dir / "mannequin_spec.json")
        wear_png = out_glb.with_name(out_glb.stem + "_wear_test.png")
        meta["wear_test_png"] = run_wear_test(
            out_glb, mirror_glb, args.slot, meta, mannequin_p, spec_p, wear_png, save_blend=save_blend_p
        )
        if save_blend_p is not None:
            meta["blend_path"] = str(save_blend_p)

    socket_json = out_glb.with_name(out_glb.stem + "_socket.json")
    socket_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["socket_json"] = str(socket_json)
    meta["ok"] = True

    print("FIT_RESULT_JSON:" + json.dumps(meta))


if __name__ == "__main__":
    main()
