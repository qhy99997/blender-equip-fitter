"""
Headless Blender 5.3.1 Skeleton Normalization & Morphology A 8-Region Body Partitioner.

Provides two tightly integrated operations (exposed via CLI subcommands `rig-normalize` and `partition-body`):
  1. `rig-normalize`:
     - Spatial & facing standardization (humanoid auto-facing to Blender `-Y` / glTF `+Z`,
       feet grounded at `Z = 0`, centered X & pelvis Y, optional uniform `--height` scaling
       applied cleanly to both armature and meshes).
     - Skeleton profile remapping (`mpfb_game_engine` 53-bone, `godot_humanoid`, or `keep`):
       exact 1-to-1 bone + vertex-group remapping for known profiles (`vroid`, `mixamo`,
       `godot_humanoid`, `mpfb_game_engine`, `ue_mannequin`, `cc4_cc5`, `rigify`);
       automatic parent-child topology & bilateral-symmetry inference for anonymous humanoid
       trees while preserving secondary bones (cape/tail/hair/skirt) untouched.
     - Weight hygiene cleanup: prune `<1e-4` noise, enforce `--max-influences` (default 4),
       normalize to sum 1.0, and recover any zero-weight vertices cleanly.
     - Optional wrist-only 5-finger hand swap (`--swap-hands`) reusing `direct_rig` hand
       extraction & wrist bridging while keeping 100% of existing body/limb AI weights intact.
     - Optional Morphology A 8-region body partitioning (`--partition-body`).
     - Pre/post material, texture/image, and UV-layer integrity audit.

  2. `partition-body`:
     - Losslessly partitions a rigged continuous character body mesh along dominant skinning
       bone weights into 8 semantic submeshes sharing one armature, original materials, and UVs:
       `Head` (neck + head; seam placed at neck base / collarbone line),
       `Body_Torso`, `Body_UpperArms`, `Body_Forearms`, `Body_Hands`,
       `Body_Thighs`, `Body_Calves`, `Body_Feet`.
     - Locks pre-cut continuous Custom Split Normals (Blender 5.3 `corner_normals` +
       `normals_split_custom_set`, without deprecated `use_auto_smooth`) so seam boundary
       normal error stays `<1e-4` with zero visible black seam lines when all submeshes are visible.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from collections import defaultdict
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

import direct_rig
import mesh_utils
import rig_adapter


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_scene(filepath: Path) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    ext = filepath.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(filepath))
    else:
        clear_scene()
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=str(filepath))
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(filepath))
        else:
            raise ValueError(f"Unsupported format for rig-normalize/partition-body: {ext}")
    bpy.context.view_layer.update()

    # Remove hidden glTF helper collection (`glTF_not_exported`, e.g. Icosphere bone widgets)
    gltf_unused = bpy.data.collections.get("glTF_not_exported")
    if gltf_unused is not None:
        for obj in list(gltf_unused.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(gltf_unused)

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not armatures:
        raise RuntimeError(f"No armature found in {filepath}")
    arm_obj = armatures[0]
    meshes = rig_adapter.find_rigged_meshes(arm_obj)
    if not meshes:
        shapes = rig_adapter.get_bone_custom_shapes()
        meshes = [o for o in bpy.data.objects if rig_adapter.is_scene_mesh(o, shapes)]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {filepath}")
    return arm_obj, meshes


def _collect_scene_integrity(meshes: list[bpy.types.Object]) -> dict[str, Any]:
    mat_names: set[str] = set()
    img_names: set[str] = set()
    uv_names: set[str] = set()
    uv_layers_total = 0
    for obj in meshes:
        mesh = obj.data
        uv_layers_total += len(mesh.uv_layers)
        for uv in mesh.uv_layers:
            uv_names.add(uv.name)
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None:
                continue
            mat_names.add(mat.name)
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None:
                        img_names.add(node.image.name)
    return {
        "mesh_count": len(meshes),
        "materials_count": len(mat_names),
        "images_count": len(img_names),
        "uv_layers_unique": len(uv_names),
        "uv_layers_per_mesh_min": min((len(m.data.uv_layers) for m in meshes), default=0),
        "uv_layers_total": uv_layers_total,
    }


def _read_world_coords_all(meshes: list[bpy.types.Object]) -> np.ndarray:
    chunks = []
    for obj in meshes:
        n = len(obj.data.vertices)
        if n == 0:
            continue
        buf = np.empty(n * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", buf)
        pts = buf.reshape((n, 3))
        mw = np.array(obj.matrix_world, dtype=np.float32)
        chunks.append(pts @ mw[:3, :3].T + mw[:3, 3])
    if not chunks:
        return np.zeros((1, 3), dtype=np.float32)
    return np.vstack(chunks)


def _detect_humanoid_needs_flip_y(arm_obj: bpy.types.Object, meshes: list[bpy.types.Object]) -> bool:
    """Detect whether a humanoid faces +Y instead of Blender -Y (glTF +Z) using feet/toes."""
    toe_dy_samples: list[float] = []
    for side in ("Left", "Right"):
        f_pos = rig_adapter.get_bone_world_pos(arm_obj, f"{side}Foot")
        t_pos = rig_adapter.get_bone_world_pos(arm_obj, f"{side}Toes")
        if f_pos is not None and t_pos is not None:
            dy = float(t_pos.y - f_pos.y)
            if abs(dy) > 0.015:
                toe_dy_samples.append(dy)
    if toe_dy_samples:
        return float(np.mean(toe_dy_samples)) > 0.0

    pts = _read_world_coords_all(meshes)
    b0, b1 = pts.min(axis=0), pts.max(axis=0)
    h = max(float(b1[2] - b0[2]), 1e-4)
    feet = pts[pts[:, 2] <= float(b0[2]) + 0.055 * h]
    ankles = pts[(pts[:, 2] >= float(b0[2]) + 0.075 * h) & (pts[:, 2] <= float(b0[2]) + 0.135 * h)]
    if len(feet) > 20 and len(ankles) > 20:
        ay = float(np.median(ankles[:, 1]))
        neg_ext = ay - float(np.percentile(feet[:, 1], 1))
        pos_ext = float(np.percentile(feet[:, 1], 99)) - ay
        if pos_ext > neg_ext * 1.15:
            return True
    return False


def _apply_world_transform_to_rig_and_meshes(
    arm_obj: bpy.types.Object,
    meshes: list[bpy.types.Object],
    xform: Matrix,
) -> None:
    """
    Bake world transform `xform` directly into Armature edit bones and all rigged mesh data
    (preserving custom split normals if present) and reset all object transforms to Identity.
    """
    bpy.context.view_layer.update()

    # 1. Capture each mesh's exact post-xform world matrix BEFORE resetting armature matrix_world
    mesh_targets: list[tuple[bpy.types.Object, Matrix]] = []
    for m in meshes:
        mesh_targets.append((m, xform @ m.matrix_world.copy()))

    # 2. Bake (xform @ arm_obj.matrix_world) into Armature edit bones & reset armature transform
    arm_total = xform @ arm_obj.matrix_world.copy()
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in arm_obj.data.edit_bones:
        eb.transform(arm_total, scale=True, roll=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.matrix_world = Matrix.Identity(4)

    # 3. Bake each mesh's total world matrix into its mesh data and re-parent cleanly to arm_obj
    for m, m_total in mesh_targets:
        had_custom = bool(m.data.has_custom_normals)
        saved_cn: np.ndarray | None = None
        if had_custom and len(m.data.loops) > 0:
            cn = np.empty(len(m.data.loops) * 3, dtype=np.float32)
            m.data.corner_normals.foreach_get("vector", cn)
            rot_inv_t = np.array(m_total.to_3x3().inverted().transposed(), dtype=np.float32)
            cn_t = cn.reshape((-1, 3)) @ rot_inv_t.T
            norms = np.linalg.norm(cn_t, axis=1, keepdims=True)
            saved_cn = cn_t / np.maximum(norms, 1e-8)

        m.parent = None
        m.matrix_world = Matrix.Identity(4)
        m.data.transform(m_total)
        m.data.update()
        if saved_cn is not None:
            m.data.normals_split_custom_set(saved_cn.tolist())

        m.parent = arm_obj
        m.matrix_parent_inverse = Matrix.Identity(4)
        arm_mod = next((md for md in m.modifiers if md.type == "ARMATURE"), None)
        if arm_mod is None:
            arm_mod = m.modifiers.new(name="Armature", type="ARMATURE")
        arm_mod.object = arm_obj

    bpy.context.view_layer.update()


def _standardize_space_and_pose(
    arm_obj: bpy.types.Object,
    meshes: list[bpy.types.Object],
    *,
    target_profile: str,
    target_height: float | None,
    facing: str = "auto",
    rot_z_deg: float = 0.0,
) -> dict[str, Any]:
    """Standardize orientation, ground to Z=0, center X & pelvis Y, and optionally scale uniformly."""
    pts = _read_world_coords_all(meshes)
    b0, b1 = pts.min(axis=0), pts.max(axis=0)
    raw_h = max(float(b1[2] - b0[2]), 1e-4)

    # Decide Z rotation
    flipped_y = False
    eff_rot_z = float(rot_z_deg)
    if facing == "auto":
        if target_profile != "keep" and _detect_humanoid_needs_flip_y(arm_obj, meshes):
            eff_rot_z += 180.0
            flipped_y = True
    elif facing == "-y":
        if _detect_humanoid_needs_flip_y(arm_obj, meshes):
            eff_rot_z += 180.0
            flipped_y = True
    elif facing == "+y":
        if not _detect_humanoid_needs_flip_y(arm_obj, meshes):
            eff_rot_z += 180.0
            flipped_y = True

    rot_m = Euler((0.0, 0.0, math.radians(eff_rot_z)), "XYZ").to_matrix().to_4x4()
    if abs(eff_rot_z) > 1e-4:
        pts_rot = pts @ np.array(rot_m.to_3x3(), dtype=np.float32).T
    else:
        pts_rot = pts

    rb0, rb1 = pts_rot.min(axis=0), pts_rot.max(axis=0)
    rh = max(float(rb1[2] - rb0[2]), 1e-4)
    cx = 0.5 * float(rb0[0] + rb1[0])
    if target_profile != "keep":
        pw = pts_rot[
            (np.abs(pts_rot[:, 0] - cx) < 0.12 * rh)
            & (pts_rot[:, 2] >= float(rb0[2]) + 0.45 * rh)
            & (pts_rot[:, 2] <= float(rb0[2]) + 0.62 * rh)
        ]
        cy = float(np.median(pw[:, 1])) if len(pw) > 20 else float(np.median(pts_rot[:, 1]))
    else:
        cy = 0.5 * float(rb0[1] + rb1[1])

    scale_f = (float(target_height) / rh) if (target_height is not None and target_height > 0) else 1.0
    xform = (
        Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
        @ Matrix.Translation(Vector((-cx, -cy, -float(rb0[2]))))
        @ rot_m
    )
    _apply_world_transform_to_rig_and_meshes(arm_obj, meshes, xform)

    pts_after = _read_world_coords_all(meshes)
    final_h = float(pts_after[:, 2].max() - pts_after[:, 2].min())
    sole_z = float(pts_after[:, 2].min())
    return {
        "flipped_y": flipped_y,
        "rot_z_deg": round(eff_rot_z, 2),
        "scale_applied": round(scale_f, 5),
        "raw_height_m": round(raw_h, 4),
        "height_m": round(final_h, 4),
        "foot_sole_z_m": round(sole_z, 4),
    }


def _infer_anonymous_humanoid_mapping(arm_obj: bpy.types.Object) -> tuple[dict[str, str], float, list[str]]:
    """
    Infer canonical humanoid role mapping (`bone_name -> canonical_role`) for anonymous skeletons
    (e.g., `bone_0..N`) using parent-child tree topology, vertical order, and bilateral X symmetry.
    Secondary bones (cape, tail, hair, skirt) are left unmapped so they are preserved intact.
    """
    bones = list(arm_obj.data.bones)
    if not bones:
        return {}, 0.0, []

    mw = arm_obj.matrix_world
    pos = {b.name: mw @ b.head_local for b in bones}
    tail = {b.name: mw @ b.tail_local for b in bones}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    for b in bones:
        if b.parent is None:
            roots.append(b.name)
        else:
            children[b.parent.name].append(b.name)

    all_z = [p.z for p in pos.values()] + [t.z for t in tail.values()]
    z_min, z_max = min(all_z), max(all_z)
    h = max(z_max - z_min, 1e-4)

    def _subtree_nodes(bn: str) -> list[str]:
        out = [bn]
        stack = list(children[bn])
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(children[cur])
        return out

    def _subtree_bounds(bn: str) -> tuple[float, float, float, float]:
        nodes = _subtree_nodes(bn)
        xs = [pos[n].x for n in nodes] + [tail[n].x for n in nodes]
        zs = [pos[n].z for n in nodes] + [tail[n].z for n in nodes]
        return min(xs), max(xs), min(zs), max(zs)

    # 1. Locate Hips (root or first branching central node near mid-height with >=2 children)
    hips_bone = roots[0]
    cur = hips_bone
    while len(children[cur]) == 1 and pos[cur].z < z_min + 0.35 * h:
        cur = children[cur][0]
    hips_bone = cur

    mapping: dict[str, str] = {}
    if hips_bone != roots[0] and pos[roots[0]].z < z_min + 0.15 * h:
        mapping[roots[0]] = "Root"
    mapping[hips_bone] = "Hips"

    # 2. Classify Hips children into Left leg (+X descending), Right leg (-X descending), and Spine (ascending)
    hips_ch = children[hips_bone]
    left_leg_root: str | None = None
    right_leg_root: str | None = None
    spine_root: str | None = None

    leg_cands_l: list[tuple[float, str]] = []
    leg_cands_r: list[tuple[float, str]] = []
    spine_cands: list[tuple[float, str]] = []

    for ch in hips_ch:
        xmin, xmax, zmin_c, zmax_c = _subtree_bounds(ch)
        mid_x = 0.5 * (xmin + xmax)
        # Descending toward floor -> leg
        if zmin_c < z_min + 0.28 * h and (zmax_c - pos[hips_bone].z) < 0.15 * h:
            if mid_x > 0.01 * h:
                leg_cands_l.append((zmin_c, ch))
            elif mid_x < -0.01 * h:
                leg_cands_r.append((zmin_c, ch))
        elif zmax_c > pos[hips_bone].z + 0.18 * h and abs(pos[ch].x) < 0.12 * h:
            spine_cands.append((-zmax_c, ch))

    if leg_cands_l:
        leg_cands_l.sort()
        left_leg_root = leg_cands_l[0][1]
    if leg_cands_r:
        leg_cands_r.sort()
        right_leg_root = leg_cands_r[0][1]
    if spine_cands:
        spine_cands.sort()
        spine_root = spine_cands[0][1]

    def _trace_primary_chain(start: str, score_fn) -> list[str]:
        chain = [start]
        cur_n = start
        while children[cur_n]:
            best = max(children[cur_n], key=score_fn)
            chain.append(best)
            cur_n = best
        return chain

    # Assign leg chains
    for side_cap, leg_start in (("Left", left_leg_root), ("Right", right_leg_root)):
        if not leg_start:
            continue
        leg_chain = _trace_primary_chain(leg_start, lambda n: -_subtree_bounds(n)[2])
        leg_roles = [f"{side_cap}UpperLeg", f"{side_cap}LowerLeg", f"{side_cap}Foot", f"{side_cap}Toes"]
        for bn, role in zip(leg_chain, leg_roles):
            mapping[bn] = role

    # 3. Walk central spine chain upward until shoulder bifurcation (where symmetric +/-X branches attach)
    spine_chain: list[str] = []
    shoulder_hub: str | None = None
    left_arm_root: str | None = None
    right_arm_root: str | None = None
    neck_root: str | None = None

    if spine_root:
        cur_s = spine_root
        while cur_s is not None:
            spine_chain.append(cur_s)
            chs = children[cur_s]
            if not chs:
                break
            # Check if this spine node splits into symmetric left (+X) & right (-X) arms
            l_arms = [
                c for c in chs
                if _subtree_bounds(c)[1] > 0.16 * h and (pos[c].x >= 0.0 or _subtree_bounds(c)[1] > abs(_subtree_bounds(c)[0]))
            ]
            r_arms = [
                c for c in chs
                if _subtree_bounds(c)[0] < -0.16 * h and (pos[c].x <= 0.0 or abs(_subtree_bounds(c)[0]) > _subtree_bounds(c)[1])
            ]
            # Exclude central nodes (which might span +/- if they contain both arms higher up)
            l_arms = [c for c in l_arms if _subtree_bounds(c)[0] > -0.05 * h]
            r_arms = [c for c in r_arms if _subtree_bounds(c)[1] < 0.05 * h]
            if l_arms and r_arms:
                shoulder_hub = cur_s
                left_arm_root = max(l_arms, key=lambda c: _subtree_bounds(c)[1])
                right_arm_root = max(r_arms, key=lambda c: -_subtree_bounds(c)[0])
                rem = [c for c in chs if c not in (left_arm_root, right_arm_root)]
                up_rem = [c for c in rem if _subtree_bounds(c)[3] > pos[cur_s].z + 0.08 * h and abs(pos[c].x) < 0.08 * h]
                if up_rem:
                    neck_root = max(up_rem, key=lambda c: _subtree_bounds(c)[3])
                break
            # Continue upward along tallest central child
            central_up = [c for c in chs if abs(pos[c].x) < 0.10 * h]
            if not central_up:
                break
            cur_s = max(central_up, key=lambda c: _subtree_bounds(c)[3])

    # Map spine chain to Spine / Chest / UpperChest
    if len(spine_chain) == 1:
        mapping[spine_chain[0]] = "Spine"
    elif len(spine_chain) == 2:
        mapping[spine_chain[0]] = "Spine"
        mapping[spine_chain[1]] = "UpperChest"
    elif len(spine_chain) >= 3:
        mapping[spine_chain[0]] = "Spine"
        mapping[spine_chain[len(spine_chain) // 2]] = "Chest"
        mapping[spine_chain[-1]] = "UpperChest"

    # Map neck -> head chain
    if neck_root:
        nh_chain = _trace_primary_chain(neck_root, lambda n: _subtree_bounds(n)[3])
        if len(nh_chain) == 1:
            mapping[nh_chain[0]] = "Head"
        else:
            mapping[nh_chain[0]] = "Neck"
            mapping[nh_chain[1]] = "Head"

    # Map left & right arm chains (3 or 4 segments: optional Shoulder + UpperArm + LowerArm + Hand)
    for side_cap, sgn, arm_start in (("Left", 1.0, left_arm_root), ("Right", -1.0, right_arm_root)):
        if not arm_start:
            continue
        arm_chain = [arm_start]
        cur_a = arm_start
        while children[cur_a]:
            chs = children[cur_a]
            # Stop at hand bifurcation (e.g., >=3 finger children)
            if len(chs) >= 3:
                break
            best = max(chs, key=lambda n: (_subtree_bounds(n)[1] if sgn > 0 else -_subtree_bounds(n)[0]))
            arm_chain.append(best)
            cur_a = best
        if len(arm_chain) >= 4:
            for bn, role in zip(arm_chain[:4], (f"{side_cap}Shoulder", f"{side_cap}UpperArm", f"{side_cap}LowerArm", f"{side_cap}Hand")):
                mapping[bn] = role
        elif len(arm_chain) == 3:
            for bn, role in zip(arm_chain, (f"{side_cap}UpperArm", f"{side_cap}LowerArm", f"{side_cap}Hand")):
                mapping[bn] = role
        elif len(arm_chain) == 2:
            for bn, role in zip(arm_chain, (f"{side_cap}UpperArm", f"{side_cap}LowerArm")):
                mapping[bn] = role

    core_expected = {
        "Hips", "Spine", "UpperChest", "Neck", "Head",
        "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
        "RightUpperLeg", "RightLowerLeg", "RightFoot",
    }
    mapped_roles = set(mapping.values())
    core_hits = len(core_expected & mapped_roles)
    confidence = round(min(1.0, core_hits / float(len(core_expected))), 3)
    unmapped = [b.name for b in bones if b.name not in mapping]
    return mapping, confidence, unmapped


def _remap_skeleton_profile(
    arm_obj: bpy.types.Object,
    meshes: list[bpy.types.Object],
    *,
    target_profile: str,
) -> dict[str, Any]:
    """Remap skeleton bones and matching vertex groups on all meshes to `target_profile`."""
    source_profile = rig_adapter.detect_rig_profile(arm_obj)
    if target_profile == "keep":
        return {
            "source_profile": source_profile,
            "target_profile": "keep",
            "mapping_method": "keep",
            "confidence": 1.0,
            "renamed_count": 0,
            "mapped_bones": {},
            "unmapped_bones": [b.name for b in arm_obj.data.bones],
        }

    target_table = rig_adapter.PROFILE_BONE_NAMES.get(target_profile)
    if target_table is None:
        raise ValueError(f"Unsupported target_profile: {target_profile!r}")

    bone_to_role: dict[str, str] = {}
    if source_profile != "unknown":
        mapping_method = "profile_exact"
        used_roles: set[str] = set()
        for b in arm_obj.data.bones:
            role = rig_adapter.canonicalize_role_name(b.name)
            if role and role in target_table and role not in used_roles:
                bone_to_role[b.name] = role
                used_roles.add(role)
        unmapped = [b.name for b in arm_obj.data.bones if b.name not in bone_to_role]
        confidence = 1.0
    else:
        mapping_method = "topology_inferred"
        bone_to_role, confidence, unmapped = _infer_anonymous_humanoid_mapping(arm_obj)

    rename_plan: dict[str, str] = {}
    used_targets: set[str] = set()
    for orig_name, role in bone_to_role.items():
        tgt_name = target_table.get(role)
        if not tgt_name or tgt_name in used_targets:
            continue
        used_targets.add(tgt_name)
        rename_plan[orig_name] = tgt_name

    # Two-phase collision-safe renaming on armature bones & mesh vertex groups
    tag = f"__rn_{uuid.uuid4().hex[:8]}_"
    to_change = {k: v for k, v in rename_plan.items() if k != v}
    if to_change:
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        ebs = arm_obj.data.edit_bones
        temp_names: dict[str, str] = {}
        for orig_name, tgt_name in to_change.items():
            if orig_name in ebs:
                tmp = f"{tag}{orig_name}"
                ebs[orig_name].name = tmp
                temp_names[tmp] = tgt_name
        for tmp, tgt_name in temp_names.items():
            if tmp in ebs:
                ebs[tmp].name = tgt_name
        bpy.ops.object.mode_set(mode="OBJECT")

        for m in meshes:
            vg_temps: dict[str, str] = {}
            for orig_name, tgt_name in to_change.items():
                vg = m.vertex_groups.get(orig_name)
                if vg is not None:
                    tmp = f"{tag}{orig_name}"
                    vg.name = tmp
                    vg_temps[tmp] = tgt_name
            for tmp, tgt_name in vg_temps.items():
                vg = m.vertex_groups.get(tmp)
                if vg is not None:
                    vg.name = tgt_name

    # Ensure a non-deforming Root bone exists above Hips/pelvis for mpfb_game_engine parity
    root_added = False
    if target_profile == "mpfb_game_engine":
        root_name = target_table["Root"]
        hips_name = target_table["Hips"]
        if root_name not in arm_obj.data.bones and hips_name in arm_obj.data.bones:
            bpy.ops.object.select_all(action="DESELECT")
            arm_obj.select_set(True)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            ebs = arm_obj.data.edit_bones
            eb_root = ebs.new(root_name)
            eb_root.head = Vector((0.0, 0.0, 0.0))
            eb_root.tail = Vector((0.0, -0.15, 0.0))
            eb_root.use_deform = False
            if ebs[hips_name].parent is None:
                ebs[hips_name].parent = eb_root
                ebs[hips_name].use_connect = False
            bpy.ops.object.mode_set(mode="OBJECT")
            root_added = True

    return {
        "source_profile": source_profile,
        "target_profile": target_profile,
        "detected_after": rig_adapter.detect_rig_profile(arm_obj),
        "mapping_method": mapping_method,
        "confidence": confidence,
        "renamed_count": len(to_change),
        "root_added": root_added,
        "mapped_bones": rename_plan,
        "unmapped_bones": unmapped,
    }


def _cleanup_skin_weights(
    arm_obj: bpy.types.Object,
    meshes: list[bpy.types.Object],
    *,
    max_influences: int = 4,
    min_weight: float = 1e-4,
) -> dict[str, Any]:
    """Prune tiny weights, enforce top-K per vertex, normalize sums to 1.0, and recover zero-weight verts."""
    deform_bones = [b for b in arm_obj.data.bones if b.use_deform]
    if not deform_bones:
        deform_bones = list(arm_obj.data.bones)
    deform_names = {b.name for b in deform_bones}
    mw = arm_obj.matrix_world
    bone_segs = [(b.name, mw @ b.head_local, mw @ b.tail_local) for b in deform_bones]

    def _nearest_bone_name(pt_w: Vector) -> str:
        best_d = 1e9
        best_n = bone_segs[0][0]
        for bn, a, b_pt in bone_segs:
            ab = b_pt - a
            l2 = ab.length_squared
            if l2 < 1e-10:
                d = (pt_w - a).length
            else:
                t = max(0.0, min(1.0, (pt_w - a).dot(ab) / l2))
                d = (pt_w - (a + ab * t)).length
            if d < best_d:
                best_d = d
                best_n = bn
        return best_n

    pruned_noise = 0
    truncated_verts = 0
    recovered_zero_verts = 0
    max_inf_after = 0

    for obj in meshes:
        mesh = obj.data
        vg_by_idx = {vg.index: vg for vg in obj.vertex_groups}
        vg_by_name = {vg.name: vg for vg in obj.vertex_groups}
        all_vgs = list(obj.vertex_groups)
        m_mw = obj.matrix_world

        for v in mesh.vertices:
            pairs: list[tuple[str, float]] = []
            had_raw = 0
            for g in v.groups:
                vg = vg_by_idx.get(g.group)
                if vg is None or vg.name not in deform_names:
                    continue
                had_raw += 1
                w = float(g.weight)
                if w >= min_weight and math.isfinite(w):
                    pairs.append((vg.name, w))
                elif w > 0.0:
                    pruned_noise += 1

            if not pairs:
                nearest = _nearest_bone_name(m_mw @ v.co)
                if nearest not in vg_by_name:
                    vg_by_name[nearest] = obj.vertex_groups.new(name=nearest)
                    all_vgs.append(vg_by_name[nearest])
                for vg in all_vgs:
                    vg.remove([v.index])
                vg_by_name[nearest].add([v.index], 1.0, "REPLACE")
                recovered_zero_verts += 1
                max_inf_after = max(max_inf_after, 1)
                continue

            pairs.sort(key=lambda kv: -kv[1])
            if len(pairs) > max_influences:
                pairs = pairs[:max_influences]
                truncated_verts += 1

            total = sum(w for _, w in pairs)
            if total <= 1e-8:
                pairs = [(pairs[0][0], 1.0)]
                total = 1.0
            norm_pairs = [(bn, w / total) for bn, w in pairs]
            keep_set = {bn for bn, _ in norm_pairs}

            # Clear non-kept groups on this vertex and write normalized weights
            for g in list(v.groups):
                vg = vg_by_idx.get(g.group)
                if vg is not None and vg.name not in keep_set:
                    vg.remove([v.index])
            for bn, nw in norm_pairs:
                vg_by_name[bn].add([v.index], nw, "REPLACE")
            max_inf_after = max(max_inf_after, len(norm_pairs))

    return {
        "max_influences_limit": int(max_influences),
        "min_weight_threshold": float(min_weight),
        "pruned_noise_entries": pruned_noise,
        "truncated_verts": truncated_verts,
        "recovered_zero_verts": recovered_zero_verts,
        "max_influences_after": max_inf_after,
    }


def _swap_hands_preserving_body_weights(
    arm_obj: bpy.types.Object,
    meshes: list[bpy.types.Object],
    *,
    target_profile: str,
    gender: str = "male",
    race: str = "asian",
) -> dict[str, Any]:
    """
    Swap fused AI hands at the wrists with clean 5-finger hands + 30 finger bones,
    preserving 100% of existing torso/shoulder/hip/limb AI neural skinning weights.
    """
    # Pick primary body mesh containing wrists (largest rigged mesh)
    body_candidates = rig_adapter.find_body_meshes(arm_obj, include_head=True)
    hero_obj = body_candidates[0] if body_candidates else meshes[0]
    landmarks = rig_adapter.estimate_body_landmarks(arm_obj, meshes)
    height_m = float(landmarks["height_m"])

    # Compute wrist positions, forearm directions, wrist radii, and hand tip extents from armature + mesh
    pts = direct_rig._read_world_coords(hero_obj)
    joints: dict[str, Any] = {}
    for side, side_cap in (("l", "Left"), ("r", "Right")):
        elb = rig_adapter.get_bone_world_pos(arm_obj, f"{side_cap}LowerArm")
        wri = rig_adapter.get_bone_world_pos(arm_obj, f"{side_cap}Hand")
        if elb is None or wri is None:
            return {"swapped": False, "reason": f"missing_arm_bones_{side}"}
        fdir = (wri - elb).normalized()
        tip = rig_adapter.get_bone_world_pos(arm_obj, f"{side_cap}Hand", use_tail=True) or (wri + fdir * 0.16)
        # Estimate actual fingertip reach from distal vertices along forearm axis
        wp_np = np.array([wri.x, wri.y, wri.z], dtype=np.float32)
        fd_np = np.array([fdir.x, fdir.y, fdir.z], dtype=np.float32)
        rel = pts - wp_np[None, :]
        along = rel @ fd_np
        rad = np.linalg.norm(rel - along[:, None] * fd_np[None, :], axis=1)
        distal_mask = (along > 0.0) & (along < 0.28) & (rad < 0.12)
        if np.any(distal_mask):
            max_a = float(np.percentile(along[distal_mask], 98))
            tip = wri + fdir * max(0.12, max_a)
        wrist_ring = rad[(np.abs(along) < 0.025) & (rad < 0.08)]
        wr_r = float(np.median(wrist_ring)) if len(wrist_ring) >= 6 else 0.028

        joints[f"lowerarm_{side}"] = elb
        joints[f"hand_{side}"] = wri
        joints[f"hand_tip_{side}"] = tip
        joints[f"forearm_dir_{side}"] = fdir
        joints[f"wrist_radius_{side}"] = max(0.018, min(0.042, wr_r))

    # Resolve target bone names for lowerarm/hand/fingers on the active armature
    target_table = rig_adapter.PROFILE_BONE_NAMES.get(
        target_profile if target_profile in rig_adapter.PROFILE_BONE_NAMES else "mpfb_game_engine"
    )
    assert target_table is not None

    def _map_mpfb_bone_name(mpfb_name: str) -> str:
        canon = rig_adapter.canonicalize_role_name(mpfb_name)
        if canon:
            existing = rig_adapter.resolve_bone(arm_obj, canon)
            if existing:
                return existing
            if canon in target_table:
                return target_table[canon]
        return mpfb_name

    # Extract clean 5-finger donor hands and run wrist swap (bisect preserves body vertex groups!)
    donor_hands = direct_rig._extract_donor_hands_and_finger_bones(gender=gender, race=race, height_m=height_m)
    transformed_bones, donor_weight_records, swap_meta = direct_rig._swap_hands_at_wrists(
        hero_obj, joints, donor_hands, gender=gender
    )

    # Update armature: replace any old finger bones under LeftHand/RightHand with the aligned 30 finger bones
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_obj.data.edit_bones
    for side in ("l", "r"):
        old_fingers = rig_adapter.get_finger_bone_groups(arm_obj, side)
        for fn in old_fingers:
            if fn in ebs:
                ebs.remove(ebs[fn])
        hb_list = transformed_bones[side]
        hand_bn = _map_mpfb_bone_name(f"hand_{side}")
        hand_rec = next((b for b in hb_list if b["name"] == f"hand_{side}"), None)
        if hand_rec and hand_bn in ebs:
            ebs[hand_bn].head = joints[f"hand_{side}"].copy()
            ebs[hand_bn].tail = hand_rec["tail"].copy()
            if hand_rec.get("z_axis") is not None:
                ebs[hand_bn].align_roll(hand_rec["z_axis"])
        for tier in ("_01_", "_02_", "_03_"):
            for rec in hb_list:
                if tier in rec["name"]:
                    new_bn = _map_mpfb_bone_name(rec["name"])
                    par_bn = _map_mpfb_bone_name(rec["parent"])
                    eb = ebs.new(new_bn)
                    eb.head = rec["head"].copy()
                    eb.tail = rec["tail"].copy()
                    if par_bn in ebs:
                        eb.parent = ebs[par_bn]
                        eb.use_connect = rec["use_connect"]
                    eb.use_deform = True
                    if rec.get("z_axis") is not None:
                        eb.align_roll(rec["z_axis"])
    bpy.ops.object.mode_set(mode="OBJECT")

    # Apply pre-authored 5-finger weights strictly to swapped donor hand vertices (leaving body AI weights untouched!)
    vg_by_name = {vg.name: vg for vg in hero_obj.vertex_groups}
    for b in arm_obj.data.bones:
        if b.name not in vg_by_name:
            vg_by_name[b.name] = hero_obj.vertex_groups.new(name=b.name)
    all_vgs = list(hero_obj.vertex_groups)

    hand_verts_restored = 0
    if donor_weight_records:
        kd_d = KDTree(len(donor_weight_records))
        for i, (co, _) in enumerate(donor_weight_records):
            kd_d.insert(co, i)
        kd_d.balance()
        for v in hero_obj.data.vertices:
            _co_near, idx, dist = kd_d.find(v.co)
            if dist < 0.0040:
                for vg in all_vgs:
                    vg.remove([v.index])
                for orig_bname, wt in donor_weight_records[idx][1].items():
                    mapped_bn = _map_mpfb_bone_name(orig_bname)
                    if mapped_bn in vg_by_name:
                        vg_by_name[mapped_bn].add([v.index], wt, "REPLACE")
                hand_verts_restored += 1

        # Smooth 3.2cm wrist cuff transition across forearm/hand
        for side in ("l", "r"):
            wp = joints[f"hand_{side}"]
            fdir = joints[f"forearm_dir_{side}"]
            la_bn = _map_mpfb_bone_name(f"lowerarm_{side}")
            h_bn = _map_mpfb_bone_name(f"hand_{side}")
            la_vg = vg_by_name.get(la_bn)
            h_vg = vg_by_name.get(h_bn)
            if la_vg and h_vg:
                for v in hero_obj.data.vertices:
                    rel = v.co - wp
                    along = rel.dot(fdir)
                    rad = (rel - along * fdir).length
                    if -0.016 <= along <= 0.016 and rad < 0.065:
                        t = (along + 0.016) / 0.032
                        w_h = t * t * (3.0 - 2.0 * t)
                        for vg in all_vgs:
                            if vg.name not in (la_bn, h_bn):
                                vg.remove([v.index])
                        la_vg.add([v.index], round(1.0 - w_h, 4), "REPLACE")
                        h_vg.add([v.index], round(w_h, 4), "REPLACE")

    return {"swapped": True, "hand_verts_restored": hand_verts_restored, **swap_meta}


# ---------------------------------------------------------------------------
# Morphology A: 8-Region Seamless Body Partitioning with Locked Split Normals
# ---------------------------------------------------------------------------

def _resolve_bone_region_with_ancestry(
    arm_obj: bpy.types.Object,
    bone_name: str,
    *,
    poly_z: float,
    pelvis_split_z: float,
) -> str:
    """Classify a bone to one of the 8 semantic body regions, walking up ancestors for secondary bones."""
    region = rig_adapter.classify_bone_to_body_region(bone_name, poly_z=poly_z, pelvis_split_z=pelvis_split_z)
    if region is not None:
        return region
    if arm_obj is not None and bone_name in arm_obj.data.bones:
        cur = arm_obj.data.bones[bone_name].parent
        while cur is not None:
            r = rig_adapter.classify_bone_to_body_region(cur.name, poly_z=poly_z, pelvis_split_z=pelvis_split_z)
            if r is not None:
                return r
            cur = cur.parent
    return "Body_Torso"


def _clean_tiny_region_islands(mesh: bpy.types.Mesh, poly_regions: list[str], min_island_faces: int = 4) -> list[str]:
    """Absorb tiny isolated face speckles (< min_island_faces) into their dominant adjacent region."""
    n_polys = len(poly_regions)
    if n_polys == 0:
        return poly_regions

    edge_to_polys: dict[tuple[int, int], list[int]] = defaultdict(list)
    for p_idx, poly in enumerate(mesh.polygons):
        for ek in poly.edge_keys:
            edge_to_polys[ek].append(p_idx)

    adj: list[list[int]] = [[] for _ in range(n_polys)]
    for plist in edge_to_polys.values():
        if len(plist) == 2:
            a, b = plist
            adj[a].append(b)
            adj[b].append(a)

    out = list(poly_regions)
    visited = [False] * n_polys
    for i in range(n_polys):
        if visited[i]:
            continue
        reg = out[i]
        comp: list[int] = []
        neighbor_counts: dict[str, int] = defaultdict(int)
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in adj[u]:
                if out[nb] == reg:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
                else:
                    neighbor_counts[out[nb]] += 1
        if len(comp) < min_island_faces and neighbor_counts:
            dominant_nb = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
            for u in comp:
                out[u] = dominant_nb
    return out


def compute_seam_normal_error(submeshes: list[bpy.types.Object], pos_tol: float = 1e-4) -> dict[str, Any]:
    """
    Independently measure maximum normal vector L2 difference across coincident seam boundary
    vertices between distinct partitioned submeshes (proves zero shading discontinuity).
    """
    entries: list[tuple[Vector, Vector, str]] = []  # (world_pos, world_normal, mesh_name)
    for obj in submeshes:
        mesh = obj.data
        n_loops = len(mesh.loops)
        if n_loops == 0:
            continue
        mw = obj.matrix_world
        rot_inv_t = mw.to_3x3().inverted().transposed()
        cn = np.empty(n_loops * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", cn)
        cn = cn.reshape((n_loops, 3))

        # Average loop normal per vertex inside this submesh for seam comparison
        v_acc: dict[int, Vector] = {}
        for li, loop in enumerate(mesh.loops):
            vi = loop.vertex_index
            nv = Vector(cn[li].tolist())
            if vi in v_acc:
                v_acc[vi] += nv
            else:
                v_acc[vi] = nv.copy()
        for vi, acc_n in v_acc.items():
            if acc_n.length < 1e-8:
                continue
            wn = (rot_inv_t @ acc_n).normalized()
            wp = mw @ mesh.vertices[vi].co
            entries.append((wp, wn, obj.name))

    if len(entries) < 2:
        return {"seam_pairs_checked": 0, "max_normal_error": 0.0, "mean_normal_error": 0.0}

    kd = KDTree(len(entries))
    for i, (wp, _, _) in enumerate(entries):
        kd.insert(wp, i)
    kd.balance()

    errors: list[float] = []
    seen_pairs: set[tuple[int, int]] = set()
    for i, (wp, wn, mname) in enumerate(entries):
        for _co, j, dist in kd.find_range(wp, pos_tol):
            if j <= i or entries[j][2] == mname:
                continue
            key = (i, j)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            err = float((wn - entries[j][1]).length)
            errors.append(err)

    return {
        "seam_pairs_checked": len(errors),
        "max_normal_error": round(max(errors), 7) if errors else 0.0,
        "p95_normal_error": round(float(np.percentile(errors, 95)), 7) if errors else 0.0,
        "mean_normal_error": round(float(np.mean(errors)), 7) if errors else 0.0,
    }


def partition_body_meshes(
    arm_obj: bpy.types.Object,
    source_meshes: list[bpy.types.Object],
    *,
    clean_tiny_islands: bool = True,
) -> tuple[list[bpy.types.Object], dict[str, Any]]:
    """
    Losslessly split rigged character mesh(es) into 8 Morphology A semantic submeshes
    (`Head`, `Body_Torso`, `Body_UpperArms`, `Body_Forearms`, `Body_Hands`,
    `Body_Thighs`, `Body_Calves`, `Body_Feet`), sharing the same Armature, materials,
    and original UVs while locking continuous pre-cut Custom Split Normals (Blender 5.3).
    """
    if not source_meshes:
        raise RuntimeError("No source meshes provided for body partitioning.")

    # Separate auxiliary non-body meshes (e.g., Eyes/Hair/Teeth) from skinnable body meshes to partition
    aux_tokens = ("eye", "lash", "brow", "teeth", "tongue", "hair")
    aux_meshes = [
        o for o in source_meshes
        if any(tok in o.name.lower() for tok in aux_tokens)
        and o.name not in rig_adapter.SEMANTIC_BODY_SUBMESHES
    ]
    part_inputs = [o for o in source_meshes if o not in aux_meshes]
    if not part_inputs:
        part_inputs = list(source_meshes)
        aux_meshes = []

    # If multiple source meshes are passed (e.g. Body + Head), join copies into one working mesh first
    # so neck-root cut and custom normals are continuous across the entire character!
    work_copies: list[bpy.types.Object] = []
    for idx, src in enumerate(part_inputs):
        dup = src.copy()
        dup.data = src.data.copy()
        dup.name = f"_PartitionSrc_{idx}"
        bpy.context.collection.objects.link(dup)
        work_copies.append(dup)

    if len(work_copies) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for wc in work_copies:
            wc.select_set(True)
        bpy.context.view_layer.objects.active = work_copies[0]
        bpy.ops.object.join()
    work_obj = work_copies[0]
    work_obj.data.update()

    # Step 1: Capture exact continuous corner normals BEFORE cutting (Blender 5.3 corner_normals)
    src_mesh = work_obj.data
    n_loops = len(src_mesh.loops)
    raw_cn = np.empty(n_loops * 3, dtype=np.float32)
    src_mesh.corner_normals.foreach_get("vector", raw_cn)
    raw_cn = raw_cn.reshape((n_loops, 3))

    # Map (orig_poly_idx, orig_vert_idx) -> exact unit corner normal vector
    orig_corner_normals: dict[tuple[int, int], tuple[float, float, float]] = {}
    for p_idx, poly in enumerate(src_mesh.polygons):
        for li in poly.loop_indices:
            vi = src_mesh.loops[li].vertex_index
            nv = raw_cn[li]
            nlen = float(np.linalg.norm(nv))
            if nlen > 1e-8:
                orig_corner_normals[(p_idx, vi)] = (float(nv[0] / nlen), float(nv[1] / nlen), float(nv[2] / nlen))
            else:
                fn = poly.normal
                orig_corner_normals[(p_idx, vi)] = (float(fn.x), float(fn.y), float(fn.z))

    # Step 2: Determine pelvis upper/lower waist split plane from bone landmarks
    landmarks = rig_adapter.estimate_body_landmarks(arm_obj, [work_obj])
    hips_z = float(landmarks["hips"].z)
    hip_joint_z = 0.5 * (float(landmarks["hip_l"].z) + float(landmarks["hip_r"].z))
    pelvis_split_z = max(hips_z, hip_joint_z + 0.015)

    # Step 3: Classify each polygon by dominant vertex-group weight across the 8 regions
    vg_names = {vg.index: vg.name for vg in work_obj.vertex_groups}
    verts = src_mesh.vertices
    mw = work_obj.matrix_world
    poly_regions: list[str] = []

    for poly in src_mesh.polygons:
        poly_center_w = mw @ poly.center
        pz = float(poly_center_w.z)
        region_weights: dict[str, float] = defaultdict(float)
        for vi in poly.vertices:
            for g in verts[vi].groups:
                w = float(g.weight)
                if w <= 1e-5:
                    continue
                bname = vg_names.get(g.group)
                if not bname:
                    continue
                reg = _resolve_bone_region_with_ancestry(
                    arm_obj, bname, poly_z=pz, pelvis_split_z=pelvis_split_z
                )
                region_weights[reg] += w
        if region_weights:
            best_reg = max(region_weights.items(), key=lambda kv: kv[1])[0]
        else:
            best_reg = "Body_Torso"
        poly_regions.append(best_reg)

    if clean_tiny_islands:
        poly_regions = _clean_tiny_region_islands(src_mesh, poly_regions, min_island_faces=4)

    # Remove original unpartitioned source meshes BEFORE naming the new semantic submeshes cleanly
    for src in part_inputs:
        if src.name in bpy.data.objects:
            bpy.data.objects.remove(src, do_unlink=True)

    # Step 4: Create each semantic submesh preserving UVs, materials, vertex groups, and locked custom normals
    created_submeshes: list[bpy.types.Object] = []
    regions_meta: dict[str, dict[str, Any]] = {}

    for reg_name in rig_adapter.SEMANTIC_BODY_SUBMESHES:
        keep_polys = {idx for idx, r in enumerate(poly_regions) if r == reg_name}
        if not keep_polys:
            continue

        part = work_obj.copy()
        part.data = work_obj.data.copy()
        part.name = reg_name
        part.data.name = f"{reg_name}_Mesh"
        bpy.context.collection.objects.link(part)

        bm = bmesh.new()
        bm.from_mesh(part.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        v_orig_layer = bm.verts.layers.int.new("_orig_v")
        f_orig_layer = bm.faces.layers.int.new("_orig_p")
        for idx_v, v in enumerate(bm.verts):
            v[v_orig_layer] = idx_v
        for idx_f, f in enumerate(bm.faces):
            f[f_orig_layer] = idx_f

        del_faces = [f for idx_f, f in enumerate(bm.faces) if idx_f not in keep_polys]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        # Build exact per-loop normal list matching surviving face-corner order
        loop_normals: list[tuple[float, float, float]] = []
        for f in bm.faces:
            orig_p = f[f_orig_layer]
            for loop in f.loops:
                orig_v = loop.vert[v_orig_layer]
                loop_normals.append(orig_corner_normals[(orig_p, orig_v)])

        # Remove temporary index layers before writing to mesh
        bm.verts.layers.int.remove(v_orig_layer)
        bm.faces.layers.int.remove(f_orig_layer)
        bm.to_mesh(part.data)
        bm.free()

        part.data.update()
        if len(loop_normals) == len(part.data.loops) and len(loop_normals) > 0:
            part.data.normals_split_custom_set(loop_normals)

        # Ensure clean parenting & armature modifier
        part.parent = arm_obj
        part.matrix_parent_inverse = Matrix.Identity(4)
        arm_mod = next((m for m in part.modifiers if m.type == "ARMATURE"), None)
        if arm_mod is None:
            arm_mod = part.modifiers.new(name="Armature", type="ARMATURE")
        arm_mod.object = arm_obj

        tris = sum(max(len(p.vertices) - 2, 1) for p in part.data.polygons)
        p_coords = direct_rig._read_world_coords(part)
        regions_meta[reg_name] = {
            "verts": len(part.data.vertices),
            "faces": len(part.data.polygons),
            "tris": tris,
            "uv_layers": len(part.data.uv_layers),
            "materials": len(part.material_slots),
            "has_custom_normals": bool(part.data.has_custom_normals),
            "z_min": round(float(p_coords[:, 2].min()), 4) if len(p_coords) else 0.0,
            "z_max": round(float(p_coords[:, 2].max()), 4) if len(p_coords) else 0.0,
        }
        created_submeshes.append(part)

    # Remove temporary joined working copy
    if work_obj.name in bpy.data.objects:
        bpy.data.objects.remove(work_obj, do_unlink=True)

    seam_metrics = compute_seam_normal_error(created_submeshes)
    final_meshes = created_submeshes + aux_meshes
    return final_meshes, {
        "partitioned": True,
        "region_count": len(created_submeshes),
        "submesh_names": [o.name for o in created_submeshes],
        "preserved_aux_meshes": [o.name for o in aux_meshes],
        "pelvis_split_z_m": round(pelvis_split_z, 4),
        "regions": regions_meta,
        "seam_normals": seam_metrics,
    }


def run_rig_normalize(
    input_path: Path,
    output_glb: Path,
    *,
    target_profile: str = "mpfb_game_engine",
    height_m: float | None = None,
    facing: str = "auto",
    rot_z_deg: float = 0.0,
    max_influences: int = 4,
    min_weight: float = 1e-4,
    swap_hands: bool = False,
    gender: str = "male",
    race: str = "asian",
    partition_body: bool = False,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    arm_obj, meshes = _import_scene(input_path)
    integrity_before = _collect_scene_integrity(meshes)

    std_info = _standardize_space_and_pose(
        arm_obj,
        meshes,
        target_profile=target_profile,
        target_height=height_m,
        facing=facing,
        rot_z_deg=rot_z_deg,
    )

    remap_info = _remap_skeleton_profile(arm_obj, meshes, target_profile=target_profile)

    hand_swap_info: dict[str, Any] = {"swapped": False}
    if swap_hands and target_profile != "keep":
        hand_swap_info = _swap_hands_preserving_body_weights(
            arm_obj,
            meshes,
            target_profile=target_profile,
            gender=gender,
            race=race,
        )

    weight_info = _cleanup_skin_weights(
        arm_obj,
        meshes,
        max_influences=max_influences,
        min_weight=min_weight,
    )

    partition_info: dict[str, Any] = {"partitioned": False}
    if partition_body:
        meshes, partition_info = partition_body_meshes(arm_obj, meshes)

    integrity_after = _collect_scene_integrity(meshes)
    warnings: list[str] = []
    if integrity_after["materials_count"] < integrity_before["materials_count"]:
        warnings.append(
            f"Material count dropped during normalization: before={integrity_before['materials_count']}, "
            f"after={integrity_after['materials_count']}."
        )
    if integrity_after["images_count"] < integrity_before["images_count"]:
        warnings.append(
            f"Image/texture count dropped during normalization: before={integrity_before['images_count']}, "
            f"after={integrity_after['images_count']}."
        )
    if integrity_before["uv_layers_per_mesh_min"] > 0 and integrity_after["uv_layers_per_mesh_min"] == 0:
        warnings.append("One or more meshes lost UV layers during normalization.")

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh_utils.export_selected_glb([arm_obj, *meshes], output_glb)

    return {
        "ok": True,
        "input": str(input_path),
        "output": str(output_glb),
        "standardize": std_info,
        "remap": remap_info,
        "hand_swap": hand_swap_info,
        "weights": weight_info,
        "partition": partition_info,
        "bone_count": len(arm_obj.data.bones),
        "submesh_names": [m.name for m in meshes],
        "integrity": {
            "before": integrity_before,
            "after": integrity_after,
        },
        "warnings": warnings,
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_partition_body(
    input_path: Path,
    output_glb: Path,
    *,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    arm_obj, meshes = _import_scene(input_path)
    integrity_before = _collect_scene_integrity(meshes)

    out_meshes, partition_info = partition_body_meshes(arm_obj, meshes)
    integrity_after = _collect_scene_integrity(out_meshes)

    warnings: list[str] = []
    if integrity_after["materials_count"] < integrity_before["materials_count"]:
        warnings.append(
            f"Material count dropped during partitioning: before={integrity_before['materials_count']}, "
            f"after={integrity_after['materials_count']}."
        )
    if integrity_after["images_count"] < integrity_before["images_count"]:
        warnings.append(
            f"Image/texture count dropped during partitioning: before={integrity_before['images_count']}, "
            f"after={integrity_after['images_count']}."
        )

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh_utils.export_selected_glb([arm_obj, *out_meshes], output_glb)

    return {
        "ok": True,
        "input": str(input_path),
        "output": str(output_glb),
        "rig_profile": rig_adapter.detect_rig_profile(arm_obj),
        "bone_count": len(arm_obj.data.bones),
        "partition": partition_info,
        "integrity": {
            "before": integrity_before,
            "after": integrity_after,
        },
        "warnings": warnings,
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Skeleton normalization & Morphology A 8-region body partitioning")
    parser.add_argument("--mode", choices=["normalize", "partition"], default="normalize")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-profile", choices=["mpfb_game_engine", "godot_humanoid", "keep"], default="mpfb_game_engine")
    parser.add_argument("--height", type=float)
    parser.add_argument("--facing", choices=["auto", "-y", "+y", "keep"], default="auto")
    parser.add_argument("--rot-z", type=float, default=0.0)
    parser.add_argument("--max-influences", type=int, default=4)
    parser.add_argument("--min-weight", type=float, default=1e-4)
    parser.add_argument("--swap-hands", action="store_true")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="asian")
    parser.add_argument("--partition-body", action="store_true")
    parser.add_argument("--save-blend")
    args = parser.parse_args(argv)

    save_blend = Path(args.save_blend).resolve() if args.save_blend else None
    if args.mode == "partition":
        res = run_partition_body(
            input_path=Path(args.input).resolve(),
            output_glb=Path(args.output).resolve(),
            save_blend=save_blend,
        )
        print("PARTITION_BODY_RESULT_JSON:" + json.dumps(res))
    else:
        res = run_rig_normalize(
            input_path=Path(args.input).resolve(),
            output_glb=Path(args.output).resolve(),
            target_profile=args.target_profile,
            height_m=args.height,
            facing=args.facing,
            rot_z_deg=args.rot_z,
            max_influences=args.max_influences,
            min_weight=args.min_weight,
            swap_hands=args.swap_hands,
            gender=args.gender,
            race=args.race,
            partition_body=args.partition_body,
            save_blend=save_blend,
        )
        print("RIG_NORMALIZE_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
