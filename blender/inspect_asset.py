"""
Non-destructive headless Blender 5.3.1 asset inspector (`inspect` subcommand).

Supports .glb / .gltf / .fbx / .obj / .blend inputs and outputs a structured JSON report covering:
  - Per-submesh geometry metrics (verts/tris/quads/ngons, UV layers, non-manifold edges, loose verts)
  - Material and texture channel resolutions
  - Skinning integrity (armature linkage, bound bone groups, unweighted vertex counts)
  - Armature bone hierarchy, detected rig profile, anatomical landmarks, orphan IK warnings, FK foot checks
  - Bounds in both Blender (Z-up) and glTF (Y-up) conventions, foot-sole Z, and total height
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter


def load_asset(filepath: Path) -> None:
    ext = filepath.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(filepath))
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported asset format: {ext}")
    bpy.context.view_layer.update()


def _bounds_pair(pts_world: np.ndarray) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    bmin = pts_world.min(axis=0)
    bmax = pts_world.max(axis=0)
    bext = bmax - bmin
    blender_b = {
        "min": [round(float(v), 4) for v in bmin],
        "max": [round(float(v), 4) for v in bmax],
        "extents": [round(float(v), 4) for v in bext],
    }
    # Blender (X, Y, Z) -> glTF Y-up (X, Z, -Y)
    gmin = [float(bmin[0]), float(bmin[2]), float(-bmax[1])]
    gmax = [float(bmax[0]), float(bmax[2]), float(-bmin[1])]
    gext = [gmax[0] - gmin[0], gmax[1] - gmin[1], gmax[2] - gmin[2]]
    gltf_b = {
        "min": [round(v, 4) for v in gmin],
        "max": [round(v, 4) for v in gmax],
        "extents": [round(v, 4) for v in gext],
    }
    return blender_b, gltf_b


def _inspect_material(mat: bpy.types.Material | None) -> dict[str, Any]:
    if mat is None:
        return {"name": None, "textures": []}
    textures: list[dict[str, Any]] = []
    if mat.use_nodes and mat.node_tree:
        seen_imgs: set[tuple[str, str]] = set()
        for link in mat.node_tree.links:
            src = link.from_node
            dst = link.to_node
            # Walk back one hop for NormalMap / SeparateColor / MapRange
            img_node = src if src.bl_idname == "ShaderNodeTexImage" else None
            slot_name = link.to_socket.name if dst.bl_idname == "ShaderNodeBsdfPrincipled" else dst.bl_idname
            if img_node is None and src.bl_idname in ("ShaderNodeNormalMap", "ShaderNodeSeparateColor", "ShaderNodeMix"):
                for inp in src.inputs:
                    if inp.is_linked and inp.links[0].from_node.bl_idname == "ShaderNodeTexImage":
                        img_node = inp.links[0].from_node
                        if dst.bl_idname == "ShaderNodeBsdfPrincipled":
                            slot_name = link.to_socket.name
                        break
            if img_node and img_node.image:
                img = img_node.image
                key = (slot_name, img.name)
                if key in seen_imgs:
                    continue
                seen_imgs.add(key)
                w, h = img.size
                textures.append({
                    "slot": slot_name,
                    "image_name": img.name,
                    "width": int(w),
                    "height": int(h),
                    "channels": int(img.channels),
                    "colorspace": img.colorspace_settings.name,
                    "packed": img.packed_file is not None,
                })
        # Also catch any standalone ShaderNodeTexImage nodes not directly linked to BSDF
        known_names = {t["image_name"] for t in textures}
        for node in mat.node_tree.nodes:
            if node.bl_idname == "ShaderNodeTexImage" and node.image and node.image.name not in known_names:
                img = node.image
                w, h = img.size
                textures.append({
                    "slot": "unlinked_or_custom",
                    "image_name": img.name,
                    "width": int(w),
                    "height": int(h),
                    "channels": int(img.channels),
                    "colorspace": img.colorspace_settings.name,
                    "packed": img.packed_file is not None,
                })
                known_names.add(img.name)
    return {"name": mat.name, "textures": textures}


def inspect_scene(filepath: Path) -> dict[str, Any]:
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    primary_arm = armatures[0] if armatures else None
    all_bone_names = {b.name for a in armatures for b in a.data.bones}

    meshes_report: list[dict[str, Any]] = []
    all_world_pts: list[np.ndarray] = []
    warnings: list[str] = []

    tot_verts = 0
    tot_tris = 0
    tot_quads = 0
    tot_ngons = 0
    tot_non_manifold = 0

    custom_shapes = rig_adapter.get_bone_custom_shapes()
    scene_meshes = sorted(
        (o for o in bpy.data.objects if rig_adapter.is_scene_mesh(o, custom_shapes)),
        key=lambda x: x.name,
    )
    for obj in scene_meshes:
        mesh = obj.data
        n_verts = len(mesh.vertices)
        n_edges = len(mesh.edges)
        n_faces = len(mesh.polygons)

        tris = 0
        quads = 0
        ngons = 0
        pure_tris = 0
        for p in mesh.polygons:
            lv = len(p.vertices)
            tris += max(lv - 2, 1)
            if lv == 3:
                pure_tris += 1
            elif lv == 4:
                quads += 1
            elif lv > 4:
                ngons += 1

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
        loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
        welded_non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
        bm.free()

        uv_layers = [uv.name for uv in mesh.uv_layers]
        mats = [_inspect_material(ms.material) for ms in obj.material_slots]

        arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None), None)
        target_arm = arm_mod.object if arm_mod else (obj.parent if obj.parent and obj.parent.type == "ARMATURE" else None)
        target_bones = {b.name for b in target_arm.data.bones} if target_arm else all_bone_names

        vg_names = [vg.name for vg in obj.vertex_groups]
        bound_vg_indices = {vg.index for vg in obj.vertex_groups if vg.name in target_bones}
        has_valid_weights = False
        unweighted_verts = 0
        if target_arm is not None or bound_vg_indices:
            for v in mesh.vertices:
                w_sum = sum(g.weight for g in v.groups if g.group in bound_vg_indices)
                if w_sum > 1e-5:
                    has_valid_weights = True
                else:
                    unweighted_verts += 1
        else:
            unweighted_verts = n_verts

        if n_verts > 0:
            arr = np.empty(n_verts * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", arr)
            pts = arr.reshape((n_verts, 3))
            mw = np.array(obj.matrix_world, dtype=np.float32)
            pts_w = pts @ mw[:3, :3].T + mw[:3, 3]
            all_world_pts.append(pts_w)
            b_blender, b_gltf = _bounds_pair(pts_w)
        else:
            b_blender = {"min": [0, 0, 0], "max": [0, 0, 0], "extents": [0, 0, 0]}
            b_gltf = {"min": [0, 0, 0], "max": [0, 0, 0], "extents": [0, 0, 0]}

        if not uv_layers and n_faces > 0:
            warnings.append(f"Mesh '{obj.name}' has no UV layer.")
        if non_manifold_edges > 0:
            warnings.append(f"Mesh '{obj.name}' has {non_manifold_edges} non-manifold edge(s).")
        if target_arm is not None and unweighted_verts > 0:
            warnings.append(f"Rigged mesh '{obj.name}' has {unweighted_verts} unweighted vertex(es).")

        meshes_report.append({
            "name": obj.name,
            "verts": n_verts,
            "edges": n_edges,
            "faces": n_faces,
            "tris": tris,
            "tri_faces": pure_tris,
            "quads": quads,
            "ngons": ngons,
            "uv_layers": uv_layers,
            "materials": mats,
            "non_manifold_edges": non_manifold_edges,
            "welded_non_manifold_edges": welded_non_manifold_edges,
            "loose_verts": loose_verts,
            "armature": target_arm.name if target_arm else None,
            "has_armature_modifier": arm_mod is not None,
            "vertex_groups_count": len(vg_names),
            "bound_bone_groups_count": len(bound_vg_indices),
            "has_valid_skin_weights": has_valid_weights,
            "unweighted_verts": unweighted_verts,
            "bounds_blender": b_blender,
            "bounds_gltf_yup": b_gltf,
        })

        tot_verts += n_verts
        tot_tris += tris
        tot_quads += quads
        tot_ngons += ngons
        tot_non_manifold += non_manifold_edges

    if all_world_pts:
        stacked = np.vstack(all_world_pts)
        scene_blender_b, scene_gltf_b = _bounds_pair(stacked)
        foot_sole_z = round(float(stacked[:, 2].min()), 4)
        height_m = round(float(stacked[:, 2].max() - stacked[:, 2].min()), 4)
    else:
        scene_blender_b = {"min": [0, 0, 0], "max": [0, 0, 0], "extents": [0, 0, 0]}
        scene_gltf_b = {"min": [0, 0, 0], "max": [0, 0, 0], "extents": [0, 0, 0]}
        foot_sole_z = 0.0
        height_m = 0.0

    armatures_report: list[dict[str, Any]] = []
    for arm in armatures:
        profile = rig_adapter.detect_rig_profile(arm)
        mw = arm.matrix_world
        bones_list = []
        for b in arm.data.bones:
            hw = mw @ b.head_local
            tw = mw @ b.tail_local
            bones_list.append({
                "name": b.name,
                "parent": b.parent.name if b.parent else None,
                "head_world": [round(float(hw.x), 4), round(float(hw.y), 4), round(float(hw.z), 4)],
                "tail_world": [round(float(tw.x), 4), round(float(tw.y), 4), round(float(tw.z), 4)],
                "length": round(float((tw - hw).length), 4),
                "canonical_role": rig_adapter.canonicalize_role_name(b.name),
                "armor_slot": rig_adapter.classify_bone_to_armor_slot(b.name),
            })
        landmarks = rig_adapter.landmarks_to_jsonable(rig_adapter.estimate_body_landmarks(arm))
        orphan_ik = rig_adapter.detect_orphan_ik_bones(arm)
        fk_feet = rig_adapter.check_fk_foot_parenting(arm)

        if orphan_ik:
            warnings.append(
                f"Armature '{arm.name}' contains {len(orphan_ik)} potential orphan IK/control bone(s): {orphan_ik[:8]}"
            )
        for side_k in ("left", "right"):
            if fk_feet.get(f"{side_k}_fk_ok") is False:
                warnings.append(
                    f"Armature '{arm.name}' {side_k} foot '{fk_feet.get(f'{side_k}_foot')}' is parented to "
                    f"'{fk_feet.get(f'{side_k}_foot_parent')}' instead of '{fk_feet.get(f'{side_k}_expected_parent')}'."
                )

        armatures_report.append({
            "name": arm.name,
            "bone_count": len(arm.data.bones),
            "rig_profile": profile,
            "landmarks": landmarks,
            "orphan_ik_bones": orphan_ik,
            "fk_foot_check": fk_feet,
            "bones": bones_list,
        })

    if abs(foot_sole_z) > 0.02 and armatures_report:
        warnings.append(f"Character foot sole Z is {foot_sole_z} m (expected near 0.0 m).")

    actions_report = [
        {
            "name": act.name,
            "frame_start": round(float(act.frame_range[0]), 2),
            "frame_end": round(float(act.frame_range[1]), 2),
        }
        for act in bpy.data.actions
    ]

    result: dict[str, Any] = {
        "ok": True,
        "file": str(filepath),
        "format": filepath.suffix.lower().lstrip("."),
        "file_size_kb": round(filepath.stat().st_size / 1024.0, 1) if filepath.exists() else 0.0,
        "totals": {
            "mesh_count": len(meshes_report),
            "armature_count": len(armatures_report),
            "verts": tot_verts,
            "tris": tot_tris,
            "quads": tot_quads,
            "ngons": tot_ngons,
            "non_manifold_edges": tot_non_manifold,
        },
        "foot_sole_z_m": foot_sole_z,
        "height_m": height_m,
        "bounds_blender": scene_blender_b,
        "bounds_gltf_yup": scene_gltf_b,
        "rig_profile": armatures_report[0]["rig_profile"] if armatures_report else None,
        "armature": armatures_report[0] if armatures_report else None,
        "armatures": armatures_report,
        "meshes": meshes_report,
        "animations": actions_report,
        "warnings": warnings,
    }
    return result


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Headless Blender 5.3.1 asset inspector")
    parser.add_argument("--input", required=True, help="Path to .glb/.gltf/.fbx/.obj/.blend")
    parser.add_argument("--json-out", help="Optional path to save full JSON report")
    args = parser.parse_args(argv)

    in_path = Path(args.input).resolve()
    if not in_path.exists():
        raise FileNotFoundError(f"Asset file not found: {in_path}")

    load_asset(in_path)
    report = inspect_scene(in_path)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["json_out"] = str(out_p)

    print("INSPECT_RESULT_JSON:" + json.dumps(report))


if __name__ == "__main__":
    main()
