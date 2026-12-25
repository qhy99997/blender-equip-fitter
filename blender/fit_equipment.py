"""
Blender 5.3 headless equipment standardization, PBR calibration, and multi-pose character wear-test engine.

Features:
  - Locale-safe node lookup via bl_idname (works on Chinese/English Blender 5.3 UIs).
  - Smart slot defaults for weapon_1h, weapon_2h, staff, shield, helmet_closed, helmet_open,
    pauldron_l, pauldron_pair, back_prop, and prop, with full optional tuning overrides.
  - Automatic sword/weapon grip detection (finds narrowest handle slice below crossguard) +
    real grip diameter measurement in cm.
  - Pixel-level numpy PBR tuning so roughness/metallic/albedo adjustments export natively in glTF 2.0.
  - Multi-pose character wear-test rendering (EEVEE with 3-point studio lighting + environment reflections):
    Top-Down 48deg Idle, Top-Down 48deg Attack, Front Close-Up, Side Close-Up stitched into 1024x1024 PNG.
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
from mathutils import Euler, Matrix, Quaternion, Vector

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

# Bone alias map supporting Godot SkeletonProfileHumanoid, Quaternius UAL1_Standard, and Mixamo rigs
BONE_ALIASES: dict[str, list[str]] = {
    "RightHand": ["RightHand", "hand_r", "mixamorig:RightHand", "Hand_R", "DEF-hand.R"],
    "LeftHand": ["LeftHand", "hand_l", "mixamorig:LeftHand", "Hand_L", "DEF-hand.L"],
    "LeftLowerArm": ["LeftLowerArm", "lowerarm_l", "mixamorig:LeftForeArm", "Forearm_L", "DEF-forearm.L"],
    "RightLowerArm": ["RightLowerArm", "lowerarm_r", "mixamorig:RightForeArm", "Forearm_R", "DEF-forearm.R"],
    "LeftUpperArm": ["LeftUpperArm", "upperarm_l", "mixamorig:LeftArm", "UpperArm_L", "DEF-upper_arm.L"],
    "RightUpperArm": ["RightUpperArm", "upperarm_r", "mixamorig:RightArm", "UpperArm_R", "DEF-upper_arm.R"],
    "Head": ["Head", "head", "mixamorig:Head", "DEF-head"],
    "UpperChest": ["UpperChest", "spine_03", "chest", "Chest", "mixamorig:Spine2", "DEF-spine.003"],
}


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def parse_vec3(s: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Vector:
    if not s:
        return Vector(default)
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats, got '{s}'")
    return Vector(parts)


def import_equipment_mesh(filepath: Path) -> bpy.types.Object:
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
    meshes = [o for o in added if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {filepath}")

    # Apply all transforms and join multiple mesh primitives cleanly into one equipment object
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = "EquipmentMesh"
    # Clean leftover empty parent nodes from import
    for o in added:
        if o != obj and o.name in bpy.data.objects and o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    return obj


def get_mesh_coords_np(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    n = len(mesh.vertices)
    coords = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    return coords.reshape((n, 3))


def detect_weapon_grip(coords: np.ndarray, default_ratio: float) -> tuple[float, float, float]:
    """
    Detect grip Z-position (normalized 0..1 from bottom to top) and cross-section width/depth (m)
    by locating the widest crossguard slice in [0.14..0.44] and finding the narrowest handle
    segment below it in [0.07..crossguard_z - 0.02].
    Returns (grip_z_world, grip_width_m, grip_depth_m).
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

    # Locate crossguard peak in lower half (0.16 .. 0.45)
    g_lo, g_hi = int(0.16 * bins), int(0.45 * bins)
    guard_idx = g_lo + int(np.argmax(spans_xy[g_lo:g_hi]))
    guard_span = float(spans_xy[guard_idx])

    # Search for narrow handle below guard
    h_lo = max(int(0.08 * bins), 2)
    h_hi = max(guard_idx - 2, h_lo + 2)
    valid_slices = [i for i in range(h_lo, h_hi) if spans_xy[i] > 1e-4]

    if valid_slices and guard_span > 1.35 * float(np.median([spans_xy[i] for i in valid_slices])):
        # Find narrowest half of handle slices and take their center-high point (just under crossguard)
        min_span = min(spans_xy[i] for i in valid_slices)
        handle_slices = [i for i in valid_slices if spans_xy[i] <= min_span * 1.28]
        # Palm sits comfortably in upper-middle of grip (60% up the grip band)
        chosen_idx = handle_slices[int(len(handle_slices) * 0.6)]
        grip_ratio = (chosen_idx + 0.5) / bins
    else:
        grip_ratio = default_ratio
        chosen_idx = min(bins - 1, max(0, int(grip_ratio * bins)))

    grip_z = z_min + grip_ratio * height
    # Measure exact grip thickness around chosen_idx +/- 1 bin
    w_band = [widths_x[i] for i in range(max(0, chosen_idx - 1), min(bins, chosen_idx + 2)) if widths_x[i] > 0]
    d_band = [depths_y[i] for i in range(max(0, chosen_idx - 1), min(bins, chosen_idx + 2)) if depths_y[i] > 0]
    gw = float(np.median(w_band)) if w_band else 0.0
    gd = float(np.median(d_band)) if d_band else 0.0
    return grip_z, gw, gd


def calibrate_equipment(
    obj: bpy.types.Object,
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
) -> dict[str, Any]:
    spec = SLOT_DEFAULTS[slot]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # 1. Optional user orientation correction + weapon edge-forward alignment
    # Raw TRELLIS.2/UltraTex vertical sword has blade width along X and thickness along Y (Blender Z-up).
    # Rotate +90 deg around Z so cutting edge faces -Y (Godot +Z forward) and blade flat faces +/-X!
    coords0 = get_mesh_coords_np(obj)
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
        # glTF importer sets rotation_mode='QUATERNION'; switch to 'XYZ' so rotation_euler takes effect!
        obj.rotation_mode = "XYZ"
        obj.rotation_euler = total_rot
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    # 2. Scale uniformly so primary dimension matches target_length * scale_mult
    coords = get_mesh_coords_np(obj)
    ext = coords.max(axis=0) - coords.min(axis=0)
    primary_dim = float(ext[2]) if slot in ("weapon_1h", "weapon_2h", "staff", "shield", "helmet_closed", "helmet_open", "back_prop") else float(max(ext))
    scale_factor = (target_length * scale_mult) / max(primary_dim, 1e-5)
    obj.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # 3. Compute exact socket pivot and shift vertices so origin = (0, 0, 0) at socket contact
    coords = get_mesh_coords_np(obj)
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
        # Shield rear contact face (+Y in Blender since front faces -Y)
        pivot = Vector((float(c_mid[0]), float(c_max[1]), float(c_mid[2])))
    elif pivot_mode == "front_center":
        pivot = Vector((float(c_mid[0]), float(c_min[1]), float(c_mid[2])))
    elif pivot_mode == "head_socket":
        ratio = float(spec.get("default_grip_ratio", 0.44))
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), float(c_min[2] + ratio * ext_final[2])))
    elif pivot_mode == "inner_center":
        pivot = Vector((float(c_min[0] + 0.25 * ext_final[0]), float(c_mid[1]), float(c_mid[2])))
    else:  # bottom_center
        pivot = Vector((float(c_mid[0]), float(c_mid[1]), float(c_min[2])))

    pivot = pivot - pivot_offset
    shift_mat = Matrix.Translation(-pivot)
    obj.data.transform(shift_mat)
    obj.data.update()

    # 4. Smart UV-preserving Decimation to game triangle budget
    raw_tris = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)
    if target_tris > 0 and raw_tris > target_tris:
        ratio = max(0.01, min(1.0, target_tris / float(raw_tris)))
        dec = obj.modifiers.new(name="GameDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)

    final_tris = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)

    # 5. Pixel-level PBR calibration (glTF 2.0 native-safe!)
    r_mult = roughness_mult
    m_mult = metallic_mult
    v_mult = albedo_val_mult
    if pbr_mode == "dark_fantasy":
        # Slightly deepen albedo and boost metal/roughness contrast for top-down ARPG readability
        v_mult *= 0.90
        r_mult *= 0.88
        m_mult *= 1.12

    if abs(r_mult - 1.0) > 1e-3 or abs(m_mult - 1.0) > 1e-3 or abs(v_mult - 1.0) > 1e-3:
        apply_pbr_pixel_adjustments(obj, v_mult, r_mult, m_mult)

    # Recompute final bounds in glTF Y-up convention for manifest reporting
    coords_out = get_mesh_coords_np(obj)
    bmin = coords_out.min(axis=0)
    bmax = coords_out.max(axis=0)
    ext_b = bmax - bmin
    # Blender (X, Y, Z) -> glTF (X, Z, -Y)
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
        "extents_gltf_xyz_m": ext_gltf,
        "grip_diameter_cm": grip_diameter_cm,
        "pbr_mode": pbr_mode,
        "warnings": warnings,
    }


def adjust_image_channels(img: bpy.types.Image, channel_mults: tuple[float, float, float]) -> None:
    w, h = img.size
    if w == 0 or h == 0:
        return
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape((h, w, 4))
    for c, mult in enumerate(channel_mults):
        if abs(mult - 1.0) > 1e-3:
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

        # glTF ORM packed texture (R=AO, G=Roughness, B=Metallic) via SeparateColor or direct links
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
                    mult = rough_mult if inp_name == "Roughness" else met_mult
                    adjust_image_channels(src.image, (mult, mult, mult))
                    visited_imgs.add(src.image.name)
            elif inp and not inp.is_linked:
                mult = rough_mult if inp_name == "Roughness" else met_mult
                inp.default_value = float(max(0.0, min(1.0, inp.default_value * mult)))

        if orm_img and orm_img.name not in visited_imgs:
            # G = Roughness, B = Metallic
            adjust_image_channels(orm_img, (1.0, rough_mult, met_mult))
            visited_imgs.add(orm_img.name)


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


def find_bone_name(arm_obj: bpy.types.Object, canonical_bone: str) -> str | None:
    bones = arm_obj.data.bones
    if canonical_bone in bones:
        return canonical_bone
    for alias in BONE_ALIASES.get(canonical_bone, []):
        if alias in bones:
            return alias
    low_map = {b.name.lower(): b.name for b in bones}
    for alias in BONE_ALIASES.get(canonical_bone, [canonical_bone]):
        if alias.lower() in low_map:
            return low_map[alias.lower()]
    return None


def setup_studio_render_scene() -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
    scene.view_settings.exposure = 0.0

    # Balanced studio gradient world so metallic steel catches clear specular highlights without blowing out mannequin
    world = bpy.data.worlds.new("WearTestWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.95
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.12, 0.13, 0.16, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.44, 0.48, 0.56, 1.0)
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Balanced 3-point studio lighting (zero blown-out highlights!)
    lights = [
        ("KeyLight", "AREA", (2.2, -2.8, 3.0), (52, 0, 36), 175.0, (1.0, 0.97, 0.92), 2.4),
        ("FillLight", "AREA", (-2.6, -1.8, 2.2), (65, 0, -52), 95.0, (0.80, 0.88, 1.0), 2.8),
        ("RimLight", "AREA", (0.2, 2.8, 2.6), (125, 0, 180), 155.0, (0.92, 0.95, 1.0), 2.0),
    ]
    for name, ltype, loc, rot_d, energy, col, size in lights:
        ldata = bpy.data.lights.new(name, type=ltype)
        ldata.energy = energy
        ldata.color = col
        ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = Euler([math.radians(a) for a in rot_d], "XYZ")
        bpy.context.collection.objects.link(lobj)

    # Dark matte floor disc at Z = 0 for strong silhouette contrast against metallic steel weapons
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=2.2, depth=0.02, location=(0.0, 0.0, -0.01))
    floor = bpy.context.active_object
    floor.name = "WearTestFloor"
    fmat = bpy.data.materials.new("FloorMat")
    bsdf = next(n for n in fmat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.056, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    floor.data.materials.append(fmat)


def point_camera(cam_obj: bpy.types.Object, eye: Vector, target: Vector, lens: float = 50.0) -> None:
    cam_obj.data.lens = lens
    cam_obj.location = eye
    direction = target - eye
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def compute_right_palm_frame(arm_obj: bpy.types.Object) -> tuple[Vector, Vector, Vector, Vector] | None:
    """
    Compute exact orthonormal right-hand palm basis in rest world space:
      (palm_center, x_palm_in, y_back_of_blade, z_blade_up)
    Uses bone positions of hand_r, index_01_r, middle_01_r, pinky_01_r, and thumb_01_r so the palm
    inward normal ALWAYS points toward the true thumb/palm side (verified by dot product with thumb!).
    """
    bones = arm_obj.data.bones
    need = ("hand_r", "index_01_r", "middle_01_r", "pinky_01_r", "thumb_01_r")
    if not all(n in bones for n in need):
        return None
    mw = arm_obj.matrix_world
    wrist = mw @ bones["hand_r"].head_local
    idx_h = mw @ bones["index_01_r"].head_local
    mid_h = mw @ bones["middle_01_r"].head_local
    pnk_h = mw @ bones["pinky_01_r"].head_local
    thb_t = mw @ bones["thumb_01_r"].tail_local

    knuckles_mid = (idx_h + pnk_h) * 0.5
    # +Z_eq: pinky -> index (blade tip exits past index/thumb side of closed fist)
    z_eq = (idx_h - pnk_h).normalized()
    # Palm forward: wrist -> knuckles (orthogonalized against z_eq)
    fwd = knuckles_mid - wrist
    fwd = (fwd - fwd.dot(z_eq) * z_eq).normalized()
    # Cutting edge (-Y_eq) points straight out through knuckles -> +Y_eq = -fwd
    y_eq = -fwd
    x_eq = y_eq.cross(z_eq).normalized()
    y_eq = z_eq.cross(x_eq).normalized()

    # Verify which direction (+/- x_eq) points INTO the palm (toward thumb tip side of the hand plane!)
    thumb_offset = thb_t - wrist.lerp(mid_h, 0.5)
    palm_in = x_eq if thumb_offset.dot(x_eq) > 0 else -x_eq

    # Seat handle snugly right inside the 0.9mm-accurate palm crease, slightly toward pinky so index clears crossguard
    palm_center = wrist.lerp(mid_h, 0.76) + palm_in * 0.018 - z_eq * 0.012
    return palm_center, palm_in, y_eq, z_eq


def aim_bone_world_dir(arm_obj: bpy.types.Object, bone_name: str, target_dir_world: Vector) -> None:
    """Rotate a pose bone cleanly so its world-space head->tail vector aligns with target_dir_world."""
    actual = find_bone_name(arm_obj, bone_name)
    if not actual or actual not in arm_obj.pose.bones:
        return
    pb = arm_obj.pose.bones[actual]
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    # Current bone world direction (head -> tail)
    cur_head = arm_obj.matrix_world @ pb.head
    cur_tail = arm_obj.matrix_world @ pb.tail
    cur_dir = (cur_tail - cur_head).normalized()
    tgt = target_dir_world.normalized()
    if cur_dir.length < 1e-5 or tgt.length < 1e-5:
        return
    delta_w = cur_dir.rotation_difference(tgt)
    # Apply world-space delta rotation on top of current pose matrix
    bone_rot_w = (arm_obj.matrix_world.to_3x3() @ pb.matrix.to_3x3()).to_quaternion()
    new_rot_w = delta_w @ bone_rot_w
    # Convert back to local pose-bone rotation_quaternion
    parent_rot_w = (arm_obj.matrix_world.to_3x3() @ pb.parent.matrix.to_3x3()).to_quaternion() if pb.parent else arm_obj.matrix_world.to_3x3().to_quaternion()
    rest_local_rot = (pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()).to_quaternion() if pb.parent else pb.bone.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
    bpy.context.view_layer.update()


def curl_hand_fingers(arm_obj: bpy.types.Object, side: str, tight_grip: bool) -> None:
    """
    Curl all 4 fingers inward around the true anatomical pinky->index axis toward the palm normal
    (verified by positive dot product with palm_in so fingers NEVER bend backward or splay!),
    plus oppose thumb across the opposite side of the grip.
    """
    bones = arm_obj.data.bones
    s = "_r" if side == "r" else "_l"
    req = (f"hand{s}", f"index_01{s}", f"middle_01{s}", f"pinky_01{s}", f"thumb_01{s}")
    if not all(n in bones for n in req):
        return

    bpy.context.view_layer.update()
    pb_hand = arm_obj.pose.bones[f"hand{s}"]
    mw = arm_obj.matrix_world
    wrist = mw @ pb_hand.head
    idx_h = mw @ arm_obj.pose.bones[f"index_01{s}"].head
    mid_h = mw @ arm_obj.pose.bones[f"middle_01{s}"].head
    pnk_h = mw @ arm_obj.pose.bones[f"pinky_01{s}"].head
    thb_t = mw @ arm_obj.pose.bones[f"thumb_01{s}"].tail

    curl_axis = (idx_h - pnk_h).normalized()
    fwd = ((idx_h + pnk_h) * 0.5 - wrist).normalized()
    n_cand = fwd.cross(curl_axis).normalized()
    palm_in = n_cand if (thb_t - wrist.lerp(mid_h, 0.5)).dot(n_cand) > 0 else -n_cand

    # Determine sign of rotation around curl_axis that moves fwd -> palm_in
    test_plus = Quaternion(curl_axis, math.radians(30.0)) @ fwd
    sign = 1.0 if test_plus.dot(palm_in) > 0 else -1.0

    angles = [74.0, 84.0, 62.0] if tight_grip else [24.0, 28.0, 18.0]
    for finger in ("index", "middle", "ring", "pinky"):
        for seg_idx, deg in enumerate(angles, start=1):
            bname = f"{finger}_0{seg_idx}{s}"
            if bname not in arm_obj.pose.bones:
                continue
            pb = arm_obj.pose.bones[bname]
            pb.rotation_mode = "QUATERNION"
            bpy.context.view_layer.update()
            # Re-fetch live curl axis from posed hand so downstream segments follow cleanly
            ih = mw @ arm_obj.pose.bones[f"index_01{s}"].head
            ph = mw @ arm_obj.pose.bones[f"pinky_01{s}"].head
            axis_live = (ih - ph).normalized()
            if axis_live.dot(curl_axis) < 0:
                axis_live = -axis_live
            delta_w = Quaternion(axis_live, sign * math.radians(deg))
            bone_rot_w = (mw.to_3x3() @ pb.matrix.to_3x3()).to_quaternion()
            new_rot_w = delta_w @ bone_rot_w
            parent_rot_w = (mw.to_3x3() @ pb.parent.matrix.to_3x3()).to_quaternion()
            rest_local_rot = (pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()).to_quaternion()
            pb.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
            bpy.context.view_layer.update()

    # Oppose thumb across the front of the curled fingers (for tight grip)
    if tight_grip:
        # Aim thumb_01 toward middle knuckle + palm_in, then curl thumb_02/03 inward
        th1 = mw @ arm_obj.pose.bones[f"thumb_01{s}"].head
        target_th1 = (mid_h + palm_in * 0.04 - th1).normalized()
        aim_bone_world_dir(arm_obj, f"thumb_01{s}", target_th1)
        th2 = mw @ arm_obj.pose.bones[f"thumb_02{s}"].head
        target_th2 = (pnk_h + palm_in * 0.03 - th2).normalized()
        aim_bone_world_dir(arm_obj, f"thumb_02{s}", target_th2)


def apply_pose(arm_obj: bpy.types.Object, pose_spec: dict[str, Any]) -> None:
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()

    if "aim_dirs" in pose_spec:
        # World-space directional solver (parent-to-child order so chains compose accurately!)
        order = [
            "spine_01", "spine_02", "spine_03", "neck_01", "head",
            "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
            "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
            "thigh_l", "calf_l", "foot_l",
            "thigh_r", "calf_r", "foot_r",
        ]
        aims = pose_spec["aim_dirs"]
        for bname in order:
            if bname in aims:
                aim_bone_world_dir(arm_obj, bname, Vector(aims[bname]))
        # Optional forearm/wrist pronation-supination roll distributed anatomically (70% forearm, 30% hand)
        # so the wrist joint never twists 155deg alone and causes candy-wrapper pinching!
        roll_deg = float(pose_spec.get("forearm_roll_r_deg", 0.0))
        if abs(roll_deg) > 1e-3:
            b_fore = find_bone_name(arm_obj, "lowerarm_r")
            b_hand = find_bone_name(arm_obj, "hand_r")
            if b_fore and b_hand and b_fore in arm_obj.pose.bones and b_hand in arm_obj.pose.bones:
                mw = arm_obj.matrix_world
                for b_target, frac in ((b_fore, 0.70), (b_hand, 0.30)):
                    bpy.context.view_layer.update()
                    pbf = arm_obj.pose.bones[b_fore]
                    pbt = arm_obj.pose.bones[b_target]
                    fore_axis = ((mw @ pbf.tail) - (mw @ pbf.head)).normalized()
                    delta_w = Quaternion(fore_axis, math.radians(roll_deg * frac))
                    bone_rot_w = (mw.to_3x3() @ pbt.matrix.to_3x3()).to_quaternion()
                    new_rot_w = delta_w @ bone_rot_w
                    parent_rot_w = (mw.to_3x3() @ pbt.parent.matrix.to_3x3()).to_quaternion()
                    rest_local_rot = (pbt.parent.bone.matrix_local.to_3x3().inverted() @ pbt.bone.matrix_local.to_3x3()).to_quaternion()
                    pbt.rotation_mode = "QUATERNION"
                    pbt.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
                bpy.context.view_layer.update()
        if pose_spec.get("curl_right_fist"):
            curl_hand_fingers(arm_obj, "r", tight_grip=True)
        if pose_spec.get("curl_left_relaxed"):
            curl_hand_fingers(arm_obj, "l", tight_grip=False)
    else:
        for bname, deg in pose_spec.items():
            actual = find_bone_name(arm_obj, bname)
            if actual and actual in arm_obj.pose.bones:
                pb = arm_obj.pose.bones[actual]
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = Euler([math.radians(a) for a in deg], "XYZ")

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def attach_to_bone(
    equip_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    bone_name: str,
    local_offset: list[float],
    local_rot_deg: list[float],
    slot: str = "",
) -> None:
    """
    Attach equip_obj rigidly to bone_name in rest pose.
    For handheld weapons on articulated 5-finger rigs (MPFB2 / Quaternius / Mixamo), uses
    compute_right_palm_frame() so the grip sits flush inside the palm crease with blade tip
    exiting past thumb/index and cutting edge facing straight forward out through the knuckles.
    """
    actual_bone = find_bone_name(arm_obj, bone_name)
    if not actual_bone:
        raise RuntimeError(f"Bone '{bone_name}' not found on mannequin armature {arm_obj.name}")

    bones = arm_obj.data.bones
    bone = bones[actual_bone]
    head_w = arm_obj.matrix_world @ bone.head_local
    tail_w = arm_obj.matrix_world @ bone.tail_local

    palm_frame = (
        compute_right_palm_frame(arm_obj)
        if slot in ("weapon_1h", "weapon_2h", "staff") and actual_bone in ("hand_r", "RightHand", "mixamorig:RightHand")
        else None
    )

    equip_obj.parent = None
    if palm_frame is not None:
        palm_center, palm_in, y_eq, z_eq = palm_frame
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
    equip_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    arm_obj.data.bones.active = bone
    bpy.ops.object.parent_set(type="BONE", keep_transform=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def stitch_2x2_png(panel_paths: list[Path], out_path: Path) -> None:
    """Stitch four 512x512 RGBA PNGs into a 1024x1024 PNG using Blender's built-in numpy + bpy.data.images."""
    canvas = np.zeros((1024, 1024, 4), dtype=np.float32)
    # Blender image origin is bottom-left: top-left = row [512:1024], col [0:512]
    slots = [
        (512, 1024, 0, 512),     # Panel 0: Top-Left  (Top-Down 48deg Idle)
        (512, 1024, 512, 1024),  # Panel 1: Top-Right (Top-Down 48deg Attack)
        (0, 512, 0, 512),        # Panel 2: Bottom-Left (Front Close-Up)
        (0, 512, 512, 1024),     # Panel 3: Bottom-Right (Side Close-Up)
    ]
    for path, (y0, y1, x0, x1) in zip(panel_paths, slots):
        im = bpy.data.images.load(str(path))
        w, h = im.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        canvas[y0:y1, x0:x1, :] = buf.reshape((h, w, 4))
        bpy.data.images.remove(im)

    # Crisp 2px dark divider cross between panels
    canvas[511:513, :, :3] = 0.05
    canvas[:, 511:513, :3] = 0.05

    out_im = bpy.data.images.new("WearTestSheet", width=1024, height=1024, alpha=True)
    out_im.pixels.foreach_set(canvas.ravel())
    out_im.filepath_raw = str(out_path)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)


def run_wear_test(
    fitted_glb: Path,
    mirror_glb: Path | None,
    slot: str,
    meta: dict[str, Any],
    mannequin_path: Path,
    spec_path: Path,
    out_png: Path,
) -> str:
    clear_scene()
    setup_studio_render_scene()

    # Load mannequin
    bpy.ops.import_scene.gltf(filepath=str(mannequin_path))
    arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm_obj is None:
        raise RuntimeError(f"No armature found in mannequin {mannequin_path}")

    # Apply hide_submeshes (e.g. hide Head & Hair for closed helmet)
    hide_names = set(meta.get("hide_submeshes", []))
    for o in bpy.data.objects:
        if o.type == "MESH" and any(o.name == h or o.name.startswith(h + ".") for h in hide_names):
            o.hide_render = True
            o.hide_viewport = True

    # Load pose definitions
    poses_data = json.loads(spec_path.read_text(encoding="utf-8")).get("poses_euler_deg", {}) if spec_path.exists() else {}
    idle_pose = poses_data.get("Idle", {})
    attack_pose = poses_data.get("Attack_Swing", {})

    # Import fitted equipment (in rest pose, then attach to bone!)
    equip_obj = import_equipment_mesh(fitted_glb)
    if meta["bone"]:
        attach_to_bone(equip_obj, arm_obj, meta["bone"], meta["socket_offset"], meta["socket_rot_deg"], slot=slot)

    if mirror_glb and mirror_glb.exists() and SLOT_DEFAULTS[slot].get("mirror_bone"):
        mirror_obj = import_equipment_mesh(mirror_glb)
        off = list(meta["socket_offset"])
        off[0] = -off[0]
        rot = list(meta["socket_rot_deg"])
        rot[1] = -rot[1]
        attach_to_bone(mirror_obj, arm_obj, SLOT_DEFAULTS[slot]["mirror_bone"], off, rot, slot=slot)

    cam_data = bpy.data.cameras.new("WearCam")
    cam_obj = bpy.data.objects.new("WearCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    tmp_dir = out_png.parent / "_wear_panels"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    panels = [tmp_dir / f"p{i}.png" for i in range(4)]

    # Panel 0: Top-Down 48deg Weapon-Side 3/4 Gameplay Camera (Idle pose — perpendicular to blade axis, zero foreshortening!)
    apply_pose(arm_obj, idle_pose)
    point_camera(cam_obj, Vector((-1.75, -2.65, 3.30)), Vector((-0.12, -0.05, 0.96)), lens=50.0)
    bpy.context.scene.render.filepath = str(panels[0])
    bpy.ops.render.render(write_still=True)

    # Panel 1: Top-Down 48deg 3/4 Gameplay Camera (Attack_Swing raised overhead pose)
    apply_pose(arm_obj, attack_pose)
    point_camera(cam_obj, Vector((1.45, -2.95, 3.55)), Vector((-0.05, -0.05, 1.12)), lens=46.0)
    bpy.context.scene.render.filepath = str(panels[1])
    bpy.ops.render.render(write_still=True)

    # Switch back to Idle for close-up inspection of socket alignment & grip
    apply_pose(arm_obj, idle_pose)
    bpy.context.view_layer.update()
    # Compute evaluated world center of equipment for tight close-ups
    deps = bpy.context.evaluated_depsgraph_get()
    eval_eq = equip_obj.evaluated_get(deps)
    w_pts = [eval_eq.matrix_world @ Vector(c) for c in eval_eq.bound_box]
    eq_center = sum(w_pts, Vector((0.0, 0.0, 0.0))) / 8.0
    eq_extent = max(
        max(p.x for p in w_pts) - min(p.x for p in w_pts),
        max(p.y for p in w_pts) - min(p.y for p in w_pts),
        max(p.z for p in w_pts) - min(p.z for p in w_pts),
        0.45,
    )
    if slot in ("helmet_closed", "helmet_open"):
        focus = eq_center + Vector((0.0, 0.0, -0.02))
        dist = max(0.88, eq_extent * 2.55)
    else:
        focus = eq_center.lerp(Vector((0.0, 0.0, 1.05)), 0.25)
        dist = max(1.35, eq_extent * 1.95)

    # Panel 2: Front Close-Up
    point_camera(cam_obj, focus + Vector((0.10, -dist, 0.15)), focus, lens=62.0)
    bpy.context.scene.render.filepath = str(panels[2])
    bpy.ops.render.render(write_still=True)

    # Panel 3: Side Close-Up (from weapon/right side so grip & blade thinness are unobstructed)
    side_sign = -1.0 if meta["bone"] in ("RightHand", "RightLowerArm", "RightUpperArm") else 1.0
    point_camera(cam_obj, focus + Vector((side_sign * dist, -0.35, 0.12)), focus, lens=62.0)
    bpy.context.scene.render.filepath = str(panels[3])
    bpy.ops.render.render(write_still=True)

    stitch_2x2_png(panels, out_png)
    for p in panels:
        if p.exists():
            p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return str(out_png)


def split_and_export_armor_parts(
    arm_obj: bpy.types.Object,
    armor_obj: bpy.types.Object,
    out_glb: Path,
) -> dict[str, dict[str, Any]]:
    """
    Split a rigged full-body armor_suit mesh cleanly along anatomical bone-group boundaries into
    4 independent mix-and-match ARPG slots (`chest`, `gloves`, `legs`, `boots`), each exported as
    a standalone 53-bone-compatible skinned `.glb` ready to swap individually in Godot 4.8.
    """
    slot_bone_map = {
        "chest": {"spine_01", "spine_02", "spine_03", "neck_01", "head", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r"},
        "gloves": {"lowerarm_l", "lowerarm_r", "hand_l", "hand_r"},
        "legs": {"pelvis", "thigh_l", "thigh_r"},
        "boots": {"calf_l", "calf_r", "foot_l", "foot_r", "ball_l", "ball_r"},
    }
    vg_slot: dict[int, str] = {}
    for vg in armor_obj.vertex_groups:
        low = vg.name.lower()
        for slot_name, bset in slot_bone_map.items():
            if low in bset:
                vg_slot[vg.index] = slot_name
                break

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
        part_glb = out_glb.with_name(f"{out_glb.stem}_{slot_name}.glb")
        export_selected_glb([arm_obj, part], part_glb, export_skins=True)
        parts_meta[slot_name] = {
            "glb": str(part_glb),
            "tris": part_tris,
            "size_kb": round(part_glb.stat().st_size / 1024.0, 1),
        }
        bpy.data.objects.remove(part, do_unlink=True)
    return parts_meta


def fit_and_rig_armor_suit(
    raw_glb: Path,
    out_glb: Path,
    mannequin_path: Path,
    spec_path: Path,
    target_length: float,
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
) -> dict[str, Any]:
    """
    Auto-fit and rig a real 3D A-pose headless full-body armor GLB onto the canonical 53-bone
    humanoid skeleton via pose-matched DATA_TRANSFER + dual-pose bind-pose retargeting,
    preserving 100% compatibility with the untouched game skeleton and rendering a 4-panel
    multi-pose deformation wear-test.
    """
    clear_scene()
    setup_studio_render_scene()

    bpy.ops.import_scene.gltf(filepath=str(mannequin_path))
    arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    body_obj = next((o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Body")), None)
    if arm_obj is None or body_obj is None:
        raise RuntimeError(f"Mannequin {mannequin_path} must contain an ARMATURE and Body mesh.")

    # Record untouched MPFB2 rest-pose limb directions for exact bind-pose retargeting later
    retarget_bones = [
        "upperarm_l", "lowerarm_l", "hand_l",
        "upperarm_r", "lowerarm_r", "hand_r",
        "thigh_l", "calf_l", "thigh_r", "calf_r",
    ]
    mw = arm_obj.matrix_world
    rest_dirs: dict[str, Vector] = {}
    for bname in retarget_bones:
        actual = find_bone_name(arm_obj, bname)
        if actual and actual in arm_obj.data.bones:
            b = arm_obj.data.bones[actual]
            rest_dirs[actual] = ((mw @ b.tail_local) - (mw @ b.head_local)).normalized()

    # Import raw 3D A-pose armor mesh
    armor_obj = import_equipment_mesh(raw_glb)
    armor_obj.name = "ArmorSuit"

    # Optional user rotation
    if any(abs(a) > 1e-5 for a in rot_deg):
        armor_obj.rotation_mode = "XYZ"
        armor_obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        bpy.ops.object.select_all(action="DESELECT")
        armor_obj.select_set(True)
        bpy.context.view_layer.objects.active = armor_obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    # Scale armor to feet-to-gorget target height (default 1.56 m), align X=0, ground Z=0, align torso Y
    coords = get_mesh_coords_np(armor_obj)
    bmin, bmax = coords.min(axis=0), coords.max(axis=0)
    raw_h = max(float(bmax[2] - bmin[2]), 1e-5)
    scale_factor = (target_length * scale_mult) / raw_h
    armor_obj.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.select_all(action="DESELECT")
    armor_obj.select_set(True)
    bpy.context.view_layer.objects.active = armor_obj
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    coords = get_mesh_coords_np(armor_obj)
    bmin, bmax = coords.min(axis=0), coords.max(axis=0)
    torso_mask = (np.abs(coords[:, 0]) < 0.22) & (coords[:, 2] > 0.70) & (coords[:, 2] < 1.35)
    armor_torso_y = float(np.median(coords[torso_mask, 1])) if np.any(torso_mask) else float((bmin[1] + bmax[1]) * 0.5)
    # Match Body torso median Y (-0.015 m) and ground Z=0
    body_coords = get_mesh_coords_np(body_obj)
    bt_mask = (np.abs(body_coords[:, 0]) < 0.20) & (body_coords[:, 2] > 0.70) & (body_coords[:, 2] < 1.35)
    body_torso_y = float(np.median(body_coords[bt_mask, 1])) if np.any(bt_mask) else -0.015
    shift = Vector((
        -float((bmin[0] + bmax[0]) * 0.5) + pivot_offset.x,
        (body_torso_y - armor_torso_y) + pivot_offset.y,
        -float(bmin[2]) + pivot_offset.z,
    ))
    armor_obj.data.transform(Matrix.Translation(shift))
    armor_obj.data.update()

    # Decimate to game triangle budget (before weight transfer so weights match final topology cleanly)
    raw_tris = sum(max(len(p.vertices) - 2, 1) for p in armor_obj.data.polygons)
    if target_tris > 0 and raw_tris > target_tris:
        ratio = max(0.01, min(1.0, target_tris / float(raw_tris)))
        dec = armor_obj.modifiers.new(name="GameDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        dec.use_collapse_triangulate = True
        bpy.ops.object.select_all(action="DESELECT")
        armor_obj.select_set(True)
        bpy.context.view_layer.objects.active = armor_obj
        bpy.ops.object.modifier_apply(modifier=dec.name)
    final_tris = sum(max(len(p.vertices) - 2, 1) for p in armor_obj.data.polygons)

    # Pixel-level PBR calibration
    r_mult, m_mult, v_mult = roughness_mult, metallic_mult, albedo_val_mult
    if pbr_mode == "dark_fantasy":
        v_mult *= 0.90
        r_mult *= 0.88
        m_mult *= 1.12
    if abs(r_mult - 1.0) > 1e-3 or abs(m_mult - 1.0) > 1e-3 or abs(v_mult - 1.0) > 1e-3:
        apply_pbr_pixel_adjustments(armor_obj, v_mult, r_mult, m_mult)

    # Estimate planar A-pose arm & leg directions directly from armor mesh geometry
    coords = get_mesh_coords_np(armor_obj)
    sh_l = coords[(coords[:, 0] > 0.22) & (coords[:, 0] < 0.34) & (coords[:, 2] > 1.15) & (coords[:, 2] < 1.46)]
    wr_l = coords[(coords[:, 0] > 0.44) & (coords[:, 2] > 0.72) & (coords[:, 2] < 1.25)]
    if len(sh_l) > 8 and len(wr_l) > 8:
        p_sh = Vector(np.median(sh_l, axis=0).tolist())
        p_wr = Vector(np.median(wr_l, axis=0).tolist())
        arm_dir_l = (p_wr - p_sh).normalized()
        arm_dir_l.y = 0.0
        arm_dir_l.normalize()
    else:
        arm_dir_l = Vector((0.68, 0.0, -0.73)).normalized()
    arm_dir_r = Vector((-arm_dir_l.x, arm_dir_l.y, arm_dir_l.z))

    hip_l = coords[(coords[:, 0] > 0.04) & (coords[:, 0] < 0.24) & (coords[:, 2] > 0.70) & (coords[:, 2] < 0.92)]
    ank_l = coords[(coords[:, 0] > 0.04) & (coords[:, 0] < 0.30) & (coords[:, 2] > 0.08) & (coords[:, 2] < 0.28)]
    if len(hip_l) > 8 and len(ank_l) > 8:
        leg_dir_l = (Vector(np.median(ank_l, axis=0).tolist()) - Vector(np.median(hip_l, axis=0).tolist())).normalized()
        leg_dir_l.y = 0.0
        leg_dir_l.normalize()
    else:
        leg_dir_l = Vector((0.08, 0.0, -0.996)).normalized()
    leg_dir_r = Vector((-leg_dir_l.x, leg_dir_l.y, leg_dir_l.z))

    apose_spec = {
        "aim_dirs": {
            "upperarm_l": list(arm_dir_l),
            "lowerarm_l": list(arm_dir_l),
            "hand_l": list(arm_dir_l),
            "upperarm_r": list(arm_dir_r),
            "lowerarm_r": list(arm_dir_r),
            "hand_r": list(arm_dir_r),
            "thigh_l": list(leg_dir_l),
            "calf_l": list(leg_dir_l),
            "thigh_r": list(leg_dir_r),
            "calf_r": list(leg_dir_r),
        }
    }
    apply_pose(arm_obj, apose_spec)

    # Bake pose-matched Body donor mesh in that exact planar A-pose
    body_apose = body_obj.copy()
    body_apose.data = body_obj.data.copy()
    body_apose.name = "Body_APose_Donor"
    bpy.context.collection.objects.link(body_apose)
    bpy.ops.object.select_all(action="DESELECT")
    body_apose.select_set(True)
    bpy.context.view_layer.objects.active = body_apose
    for mod in list(body_apose.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # Transfer 53-bone skin weights from Body_APose_Donor -> armor_obj via DATA_TRANSFER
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

    # Collapse fine finger vertex groups (index/middle/ring/pinky/thumb) into hand_l / hand_r on
    # single-mesh AI gauntlets so finger curl poses never create spiky webbed-finger tearing!
    finger_prefixes = ("index_", "middle_", "ring_", "pinky_", "thumb_")
    for side in ("_l", "_r"):
        hand_vg = armor_obj.vertex_groups.get(f"hand{side}")
        if hand_vg is None:
            hand_vg = armor_obj.vertex_groups.new(name=f"hand{side}")
        f_vgs = [vg for vg in list(armor_obj.vertex_groups) if vg.name.endswith(side) and vg.name.startswith(finger_prefixes)]
        if f_vgs:
            f_indices = {vg.index for vg in f_vgs}
            for v in armor_obj.data.vertices:
                add_w = 0.0
                for g in v.groups:
                    if g.group in f_indices:
                        add_w += g.weight
                if add_w > 1e-5:
                    hand_vg.add([v.index], add_w, "ADD")
            for vg in f_vgs:
                armor_obj.vertex_groups.remove(vg)

    # Smooth & normalize weights (max 4 bone influences per vertex for clean glTF 2.0 / Godot skinning)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.45, repeat=3)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Dual-pose bind-pose retargeting: conform armor from planar A-pose back to untouched MPFB2 Rest Pose
    # (Use volume-preserving Dual Quaternion skinning so cylindrical vambraces/wrists NEVER kink or pinch!)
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

    # Pose arm_apose back into untouched MPFB2 Rest Pose directions
    apply_pose(arm_apose, {"aim_dirs": {k: list(v) for k, v in rest_dirs.items()}})

    # Deform armor_obj into MPFB2 Rest Pose and bake with volume preservation
    bpy.ops.object.select_all(action="DESELECT")
    armor_obj.select_set(True)
    bpy.context.view_layer.objects.active = armor_obj
    rebind_mod = armor_obj.modifiers.new(name="RetargetToRest", type="ARMATURE")
    rebind_mod.object = arm_apose
    rebind_mod.use_deform_preserve_volume = True
    bpy.ops.object.modifier_apply(modifier=rebind_mod.name)

    # Clean up temporary donor & temp armature, reset original arm_obj to Rest Pose
    bpy.data.objects.remove(body_apose, do_unlink=True)
    bpy.data.objects.remove(arm_apose, do_unlink=True)
    apply_pose(arm_obj, {})

    # Add an integrated dark mail/padded inner neck liner spanning gorget interior (Z=1.47m) up into
    # skull base (Z=1.64m) weighted to neck_01/head so hiding Body NEVER leaves a floating-head gap!
    neck_bone = find_bone_name(arm_obj, "neck_01")
    head_bone = find_bone_name(arm_obj, "head")
    if neck_bone and head_bone:
        nb = arm_obj.data.bones[neck_bone]
        hb = arm_obj.data.bones[head_bone]
        p_bot = (mw @ nb.head_local) + Vector((0.0, 0.0, -0.06))
        p_top = (mw @ hb.head_local) + Vector((0.0, 0.0, 0.02))
        mid = (p_bot + p_top) * 0.5
        h_len = max((p_top - p_bot).length, 0.14)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.066, depth=h_len, location=mid)
        liner = bpy.context.active_object
        liner.name = "NeckLiner"
        liner.data.polygons.foreach_set("use_smooth", [True] * len(liner.data.polygons))
        # Taper slightly from gorget base to jaw/neck
        for v in liner.data.vertices:
            t = (v.co.z + h_len * 0.5) / h_len
            rad_scale = 1.12 * (1.0 - t) + 0.88 * t
            v.co.x *= rad_scale
            v.co.y *= rad_scale * 1.05
        lmat = bpy.data.materials.new("DarkMailNeckLiner")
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

    # Parent armor_obj directly to the untouched canonical 53-bone arm_obj (Dual Quaternion volume preserve!)
    armor_obj.parent = arm_obj
    arm_mod = armor_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True

    # Export genuinely rigged 53-bone skinned armor GLB!
    export_selected_glb([arm_obj, armor_obj], out_glb, export_skins=True)

    split_meta = split_and_export_armor_parts(arm_obj, armor_obj, out_glb) if split_parts else {}

    coords_out = get_mesh_coords_np(armor_obj)
    ext_b = coords_out.max(axis=0) - coords_out.min(axis=0)
    ext_gltf = [round(float(ext_b[0]), 4), round(float(ext_b[2]), 4), round(float(ext_b[1]), 4)]

    meta: dict[str, Any] = {
        "slot": "armor_suit",
        "tier": tier,
        "bone": "SKELETON_SKINNED",
        "bones_bound": len(armor_obj.vertex_groups),
        "hide_submeshes": ["Body"],
        "scale_applied": round(scale_factor, 4),
        "raw_tris": raw_tris,
        "final_tris": final_tris,
        "extents_gltf_xyz_m": ext_gltf,
        "pbr_mode": pbr_mode,
        "fitted_glb": str(out_glb),
        "size_kb": round(out_glb.stat().st_size / 1024.0, 1),
        "split_parts": split_meta,
        "warnings": [],
    }

    # Optional 4-panel multi-pose deformation wear-test (hide base Body, keep Head!)
    if wear_test:
        body_obj.hide_render = True
        body_obj.hide_viewport = True
        poses_data = json.loads(spec_path.read_text(encoding="utf-8")).get("poses_euler_deg", {}) if spec_path.exists() else {}
        idle_pose = poses_data.get("Idle", {})
        attack_pose = poses_data.get("Attack_Swing", {})

        cam_data = bpy.data.cameras.new("ArmorCam")
        cam_obj = bpy.data.objects.new("ArmorCam", cam_data)
        bpy.context.collection.objects.link(cam_obj)
        bpy.context.scene.camera = cam_obj

        wear_png = out_glb.with_name(out_glb.stem + "_wear_test.png")
        tmp_dir = wear_png.parent / "_wear_panels"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        panels = [tmp_dir / f"p{i}.png" for i in range(4)]

        # Panel 0: Top-Down 48deg Idle
        apply_pose(arm_obj, idle_pose)
        point_camera(cam_obj, Vector((-1.75, -2.65, 3.30)), Vector((0.0, 0.0, 0.92)), lens=50.0)
        bpy.context.scene.render.filepath = str(panels[0])
        bpy.ops.render.render(write_still=True)

        # Panel 1: Top-Down 48deg Attack Swing (stress-tests raised arm / pauldron / tasset deformation)
        apply_pose(arm_obj, attack_pose)
        point_camera(cam_obj, Vector((1.45, -2.95, 3.55)), Vector((0.0, 0.0, 1.05)), lens=46.0)
        bpy.context.scene.render.filepath = str(panels[1])
        bpy.ops.render.render(write_still=True)

        # Panel 2: Front Full-Body Idle Close-Up (full head-to-sabatons framing with clean margins!)
        apply_pose(arm_obj, idle_pose)
        point_camera(cam_obj, Vector((0.12, -3.25, 0.96)), Vector((0.0, 0.0, 0.92)), lens=52.0)
        bpy.context.scene.render.filepath = str(panels[2])
        bpy.ops.render.render(write_still=True)

        # Panel 3: Rear-3/4 Full-Body Idle Close-Up (inspect backplate, shoulder seams, rear tassets)
        point_camera(cam_obj, Vector((-1.75, 2.65, 1.10)), Vector((0.0, 0.0, 0.92)), lens=52.0)
        bpy.context.scene.render.filepath = str(panels[3])
        bpy.ops.render.render(write_still=True)

        stitch_2x2_png(panels, wear_png)
        for p in panels:
            if p.exists():
                p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
        meta["wear_test_png"] = str(wear_png)

    socket_json = out_glb.with_name(out_glb.stem + "_socket.json")
    socket_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["socket_json"] = str(socket_json)
    meta["ok"] = True
    return meta


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3 equipment fitter & wear-test renderer")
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
    parser.add_argument("--split-parts", action="store_true", help="For armor_suit: also export 4 mix-and-match skinned sub-part GLBs (chest, gloves, legs, boots)")
    parser.add_argument("--mannequin", help="Path to rigged reference mannequin .glb")
    parser.add_argument("--mannequin-spec", help="Path to mannequin_spec.json")
    args = parser.parse_args(argv)

    spec = SLOT_DEFAULTS[args.slot]
    target_length = args.length if args.length is not None else spec["target_length_m"]
    tier_default_tris = TIER_TRIS_TABLE[args.tier].get(args.slot, spec["target_tris"])
    target_tris = args.target_tris if args.target_tris is not None else tier_default_tris

    if args.slot == "armor_suit":
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        mannequin_p = Path(args.mannequin) if args.mannequin else (assets_dir / "standard_humanoid_ref.glb")
        spec_p = Path(args.mannequin_spec) if args.mannequin_spec else (assets_dir / "mannequin_spec.json")
        meta = fit_and_rig_armor_suit(
            raw_glb=Path(args.input),
            out_glb=Path(args.output),
            mannequin_path=mannequin_p,
            spec_path=spec_p,
            target_length=target_length,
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
        )
        print("FIT_RESULT_JSON:" + json.dumps(meta))
        return

    clear_scene()
    obj = import_equipment_mesh(Path(args.input))
    meta = calibrate_equipment(
        obj=obj,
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
    )

    meta["tier"] = args.tier
    if args.socket_rot_deg:
        v = parse_vec3(args.socket_rot_deg)
        meta["socket_rot_deg"] = [v.x, v.y, v.z]
    if args.socket_offset:
        v = parse_vec3(args.socket_offset)
        meta["socket_offset"] = [v.x, v.y, v.z]

    out_glb = Path(args.output)
    export_selected_glb([obj], out_glb)
    meta["fitted_glb"] = str(out_glb)
    meta["size_kb"] = round(out_glb.stat().st_size / 1024.0, 1)

    # Mirror export for symmetric pauldron pairs
    mirror_glb: Path | None = None
    if args.slot == "pauldron_pair":
        mirror_glb = out_glb.with_name(out_glb.stem + "_right.glb")
        obj.scale = (-1.0, 1.0, 1.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        export_selected_glb([obj], mirror_glb)
        meta["mirror_glb"] = str(mirror_glb)
        meta["mirror_bone"] = spec["mirror_bone"]

    # Optional multi-pose character wear-test render
    if args.wear_test and args.slot not in ("prop", "monster"):
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        mannequin_p = Path(args.mannequin) if args.mannequin else (assets_dir / "standard_humanoid_ref.glb")
        spec_p = Path(args.mannequin_spec) if args.mannequin_spec else (assets_dir / "mannequin_spec.json")
        wear_png = out_glb.with_name(out_glb.stem + "_wear_test.png")
        meta["wear_test_png"] = run_wear_test(out_glb, mirror_glb, args.slot, meta, mannequin_p, spec_p, wear_png)

    # Write Godot-ready socket metadata JSON alongside output GLB
    socket_json = out_glb.with_name(out_glb.stem + "_socket.json")
    socket_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["socket_json"] = str(socket_json)
    meta["ok"] = True

    print("FIT_RESULT_JSON:" + json.dumps(meta))


if __name__ == "__main__":
    main()
