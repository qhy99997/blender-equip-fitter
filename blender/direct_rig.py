"""
Headless Blender 5.3.1 / 4.2 Direct Preserve-Likeness Character Rigger (`direct-rig`).

Rigs a high-quality AI-generated character mesh (e.g. Colab Pixal3D + UltraTex `.glb`) DIRECTLY
without replacing its face, hair, body, or original 2K/4K PBR textures:

  1. Standardizes orientation (facing Blender `-Y` / glTF `+Z`), grounds feet at `Z = 0.0`,
     centers pelvis/torso X & Y, and scales uniformly to target height (`--height`).
  2. Optionally reduces polycount (`--target-tris`, default 45000) via UV/seam-preserving
     collapse decimation — keeping 100% of original baked PBR maps intact with ZERO re-baking!
  3. Traces the character's ACTUAL 3D anatomical joint centers (pelvis, spine, neck, head,
     shoulders, elbows, narrowest wrist creases, hips, knees, ankles, toe balls) directly from
     the mesh cross-sections so the 53-bone Godot-compatible humanoid skeleton fits its exact
     A-pose 1-to-1.
  4. Optional Seamless Wrist Hand-Swap (`--swap-hands`, default ON): cleanly slices fused AI
     hands at the exact wrist plane perpendicular to the forearm, aligns a clean separated
     5-finger hand mesh + 15 finger bones per hand onto the wrist ring, bridges the wrist loop
     watertight (`bmesh.ops.bridge_loops`), and matches the hand skin shader directly to the
     sampled Colab forearm wrist albedo & roughness!
  5. Hybrid Precision Skinning: runs Blender Biharmonic Heat Diffusion (`ARMATURE_AUTO`) on the
     body/head/limbs strictly against the 23 body bones (preventing finger bones from stealing
     thigh/hip weights in A-pose!), guards skull/face rigidity above the neck, and preserves
     exact pre-authored 15-bone finger weights per hand with smooth wrist blending.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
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

import mesh_utils
import rig_adapter


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _read_world_coords(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    buf = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", buf)
    pts = buf.reshape((n, 3))
    mw = np.array(obj.matrix_world, dtype=np.float32)
    return pts @ mw[:3, :3].T + mw[:3, 3]


def _import_joined_mesh(filepath: Path, name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    ext = filepath.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(filepath), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    bpy.context.view_layer.update()
    shapes = rig_adapter.get_bone_custom_shapes()
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if rig_adapter.is_scene_mesh(o, shapes)]
    if not meshes:
        raise RuntimeError(f"No meshes found in {filepath}")

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.parent = None
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Weld glTF UV-seam duplicate vertices (preserves all Loop UVs cleanly!) so mesh is manifold for heat skinning & wrist bridging!
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts[:], dist=1e-5)
    bm_w.to_mesh(obj.data)
    bm_w.free()
    obj.data.update()
    for o in added:
        if o != obj and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    return obj


def _standardize_character_mesh(obj: bpy.types.Object, target_height: float) -> dict[str, Any]:
    """Ensure -Y facing (foot-based), feet grounded at Z=0, centered X & pelvis Y, scaled to target_height."""
    pts = _read_world_coords(obj)
    b0, b1 = pts.min(axis=0), pts.max(axis=0)
    h = max(float(b1[2] - b0[2]), 1e-4)

    # Foot toe-vs-heel forward detection (immune to long back hair!)
    flipped = False
    feet = pts[pts[:, 2] <= float(b0[2]) + 0.055 * h]
    ankles = pts[(pts[:, 2] >= float(b0[2]) + 0.075 * h) & (pts[:, 2] <= float(b0[2]) + 0.135 * h)]
    if len(feet) > 30 and len(ankles) > 30:
        ay = float(np.median(ankles[:, 1]))
        neg_ext = ay - float(np.percentile(feet[:, 1], 1))
        pos_ext = float(np.percentile(feet[:, 1], 99)) - ay
        if pos_ext > neg_ext * 1.15:
            obj.data.transform(Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4())
            obj.data.update()
            pts = _read_world_coords(obj)
            b0, b1 = pts.min(axis=0), pts.max(axis=0)
            flipped = True

    cx = 0.5 * float(b0[0] + b1[0])
    pw = pts[(np.abs(pts[:, 0] - cx) < 0.10 * h) & (pts[:, 2] >= float(b0[2]) + 0.48 * h) & (pts[:, 2] <= float(b0[2]) + 0.62 * h)]
    cy = float(np.median(pw[:, 1])) if len(pw) > 30 else float(np.median(pts[:, 1]))
    scale_f = float(target_height) / h

    mat = (
        Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
        @ Matrix.Translation(Vector((-cx, -cy, -float(b0[2]))))
    )
    obj.data.transform(mat)
    obj.data.update()
    bpy.context.view_layer.update()

    # Keep clean smooth shading
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    return {"flipped_y": flipped, "scale_applied": round(scale_f, 5), "height_m": round(float(target_height), 4)}


def _decimate_preserving_uvs(
    obj: bpy.types.Object,
    target_tris: int,
    protect_above_z: float | None = None,
) -> dict[str, Any]:
    """Collapse-decimate dense AI meshes on the body while keeping head/face/bangs 100% untouched."""
    orig_tris = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)
    if target_tris <= 0 or orig_tris <= target_tris:
        return {"decimated": False, "orig_tris": orig_tris, "final_tris": orig_tris}

    vg_temp = None
    protected_tris = 0
    if protect_above_z is not None:
        # Protect all vertices above neck_z (head, face, eyes, ears, bangs) from UV-tearing collapse!
        vg_temp = obj.vertex_groups.new(name="_DecimateBodyOnly")
        body_verts = [v.index for v in obj.data.vertices if v.co.z < protect_above_z]
        if body_verts:
            vg_temp.add(body_verts, 1.0, "REPLACE")
        protected_tris = sum(
            max(len(p.vertices) - 2, 1)
            for p in obj.data.polygons
            if any(obj.data.vertices[vi].co.z >= protect_above_z for vi in p.vertices)
        )

    # Ensure ratio respects protected head triangles so Blender NEVER needs to collapse protected verts!
    min_achievable = protected_tris + max(8000, int((orig_tris - protected_tris) * 0.12))
    eff_target = max(target_tris, min_achievable)
    ratio = max(0.10, min(0.98, float(eff_target) / float(orig_tris)))

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="PreserveUVDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = False
    if hasattr(mod, "delimit"):
        mod.delimit = {"UV", "SEAM"}
    if vg_temp is not None:
        mod.vertex_group = vg_temp.name
        mod.vertex_group_factor = 100.0
    bpy.ops.object.modifier_apply(modifier=mod.name)
    if vg_temp is not None and vg_temp.name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_temp.name])
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    final_tris = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)
    return {
        "decimated": True,
        "orig_tris": orig_tris,
        "final_tris": final_tris,
        "protected_head_tris": protected_tris,
        "ratio": round(ratio, 4),
    }


def _sample_wrist_skin_pbr(obj: bpy.types.Object, wrist_pt: Vector, forearm_dir: Vector) -> tuple[tuple[float, float, float], float]:
    """Sample exact linear RGB albedo & ORM roughness directly from Colab's pure mid-forearm texture."""
    mesh = obj.data
    img_alb = None
    img_orm = None
    rgh_val = 0.56
    for mat in mesh.materials:
        if mat and mat.use_nodes:
            bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
            if bsdf:
                if bsdf.inputs["Base Color"].is_linked:
                    src = bsdf.inputs["Base Color"].links[0].from_node
                    if src.bl_idname == "ShaderNodeTexImage" and src.image and src.image.size[0] > 0:
                        img_alb = src.image
                if bsdf.inputs["Roughness"].is_linked:
                    r_src = bsdf.inputs["Roughness"].links[0].from_node
                    if r_src.bl_idname == "ShaderNodeSeparateColor" and r_src.inputs["Color"].is_linked:
                        tex_n = r_src.inputs["Color"].links[0].from_node
                        if tex_n.bl_idname == "ShaderNodeTexImage" and tex_n.image and tex_n.image.size[0] > 0:
                            img_orm = tex_n.image
                    elif r_src.bl_idname == "ShaderNodeTexImage" and r_src.image and r_src.image.size[0] > 0:
                        img_orm = r_src.image
                else:
                    rgh_val = float(bsdf.inputs["Roughness"].default_value)
                break
    if img_alb is None or len(mesh.uv_layers) == 0:
        return (0.48, 0.31, 0.23), rgh_val

    w, h = int(img_alb.size[0]), int(img_alb.size[1])
    px = np.empty(w * h * 4, dtype=np.float32)
    img_alb.pixels.foreach_get(px)
    rgb = px.reshape((h, w, 4))[:, :, :3]

    orm_g = None
    if img_orm is not None:
        ow, oh = int(img_orm.size[0]), int(img_orm.size[1])
        opx = np.empty(ow * oh * 4, dtype=np.float32)
        img_orm.pixels.foreach_get(opx)
        orm_g = opx.reshape((oh, ow, 4))[:, :, 1]

    pts = _read_world_coords(obj)
    wp = np.array([wrist_pt.x, wrist_pt.y, wrist_pt.z], dtype=np.float32)
    fd = np.array([forearm_dir.x, forearm_dir.y, forearm_dir.z], dtype=np.float32)
    rel = pts - wp[None, :]
    along = rel @ fd
    rad = np.linalg.norm(rel - along[:, None] * fd[None, :], axis=1)
    # Pure mid-to-distal forearm skin band: 2.0cm to 10.0cm proximal to true wrist (closest exact skin tone!)
    cand_v = set(np.flatnonzero((along >= -0.100) & (along <= -0.020) & (rad < 0.055)).tolist())

    # Optional AO texture (Colab Material_0 modulates forearm albedo by baked AO ~0.90-0.96)
    img_ao = None
    for mat in mesh.materials:
        if mat and mat.use_nodes:
            for n in mat.node_tree.nodes:
                if n.bl_idname == "ShaderNodeGroup" and "Occlusion" in n.inputs and n.inputs["Occlusion"].is_linked:
                    a_src = n.inputs["Occlusion"].links[0].from_node
                    if a_src.bl_idname == "ShaderNodeSeparateColor" and a_src.inputs["Color"].is_linked:
                        t_n = a_src.inputs["Color"].links[0].from_node
                        if t_n.bl_idname == "ShaderNodeTexImage" and t_n.image and t_n.image.size[0] > 0:
                            img_ao = t_n.image
                    elif a_src.bl_idname == "ShaderNodeTexImage" and a_src.image and a_src.image.size[0] > 0:
                        img_ao = a_src.image
    ao_r = None
    if img_ao is not None:
        aw, ah = int(img_ao.size[0]), int(img_ao.size[1])
        apx = np.empty(aw * ah * 4, dtype=np.float32)
        img_ao.pixels.foreach_get(apx)
        ao_r = apx.reshape((ah, aw, 4))[:, :, 0]

    uv_l = mesh.uv_layers.active.data
    samples = []
    rgh_samples = []
    ao_samples = []
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if vi in cand_v:
                uv = uv_l[li].uv
                u = float(uv.x) % 1.0
                v = float(uv.y) % 1.0
                c = rgb[int(v * (h - 1)), int(u * (w - 1))]
                lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                if 0.28 < lum < 0.94 and c[0] >= c[1] >= c[2] * 0.92:
                    samples.append(c)
                    if orm_g is not None:
                        rgh_samples.append(float(orm_g[int(v * (orm_g.shape[0] - 1)), int(u * (orm_g.shape[1] - 1))]))
                    if ao_r is not None:
                        ao_samples.append(float(ao_r[int(v * (ao_r.shape[0] - 1)), int(u * (ao_r.shape[1] - 1))]))
    if len(samples) < 10:
        return (0.48, 0.31, 0.23), rgh_val
    med_srgb = np.median(np.array(samples, dtype=np.float32), axis=0)
    if rgh_samples:
        rgh_val = float(np.median(rgh_samples))
    ao_mult = float(np.clip(np.median(ao_samples), 0.86, 1.0)) if ao_samples else 0.94
    r, g, b = float(med_srgb[0]), float(med_srgb[1]), float(med_srgb[2])
    def _s2l(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return (_s2l(r) * ao_mult, _s2l(g) * ao_mult, _s2l(b) * ao_mult), rgh_val


def _measure_anatomical_joints(obj: bpy.types.Object, height_m: float, gender: str) -> dict[str, Any]:
    """
    Measure ACTUAL 3D skeletal joint positions directly from the Colab character mesh:
    spine/neck/head, shoulders, elbows, narrowest wrist creases, forearm axes, wrist radii,
    hips, knees, ankles, and toe balls.
    """
    pts = _read_world_coords(obj)
    H = float(height_m)

    def _torso_mid_y(zf: float, half_x: float = 0.07) -> float:
        sl = pts[(np.abs(pts[:, 2] - zf * H) < 0.02 * H) & (np.abs(pts[:, 0]) < half_x * H)]
        if len(sl) < 12:
            return 0.0
        # Use anterior/posterior envelope midpoint so long back hair or breasts don't bias spine center!
        return 0.5 * (float(np.percentile(sl[:, 1], 10)) + float(np.percentile(sl[:, 1], 90)))

    # Neck waist & head center
    neck_zs = np.linspace(0.79 * H, 0.87 * H, 20)
    best_nw, neck_z = 999.0, 0.835 * H
    for zv in neck_zs:
        sl = pts[(np.abs(pts[:, 2] - zv) < 0.015 * H) & (np.abs(pts[:, 0]) < 0.10 * H)]
        if len(sl) > 15:
            w_n = float(np.percentile(sl[:, 0], 96) - np.percentile(sl[:, 0], 4))
            if w_n < best_nw:
                best_nw = w_n
                neck_z = float(zv)
    neck_sl = pts[(np.abs(pts[:, 2] - neck_z) < 0.018 * H) & (np.abs(pts[:, 0]) < 0.07 * H)]
    # Anterior neck midpoint (immune to female long back hair!)
    neck_y = float(np.percentile(neck_sl[:, 1], 25)) + 0.032 * (H / 1.75) if len(neck_sl) > 12 else 0.0

    pelvis_y = _torso_mid_y(0.52, 0.08)
    chest_y = _torso_mid_y(0.74, 0.08)

    # Shoulder X width (measured just inside deltoid caps at z ~ 0.815*H)
    sh_z = 0.815 * H if gender == "male" else 0.810 * H
    sh_sl = pts[(np.abs(pts[:, 2] - sh_z) < 0.025 * H)]
    sh_outer_x = 0.5 * float(np.percentile(sh_sl[:, 0], 98) - np.percentile(sh_sl[:, 0], 2)) if len(sh_sl) > 30 else (0.115 * H)
    # Shoulder joint sits ~3.8cm medial to outer deltoid skin surface
    sh_jx = max(0.075 * H, min(0.115 * H, sh_outer_x - 0.042 * (H / 1.75)))
    sh_y = 0.5 * (chest_y + neck_y) + 0.008

    joints: dict[str, Any] = {
        "pelvis": Vector((0.0, pelvis_y, 0.520 * H)),
        "spine_01": Vector((0.0, 0.7 * pelvis_y + 0.3 * chest_y, 0.595 * H)),
        "spine_02": Vector((0.0, 0.3 * pelvis_y + 0.7 * chest_y, 0.675 * H)),
        "spine_03": Vector((0.0, chest_y, 0.755 * H)),
        "neck_01": Vector((0.0, neck_y, neck_z)),
        "head": Vector((0.0, neck_y - 0.005, neck_z + 0.055 * (H / 1.75))),
        "crown": Vector((0.0, neck_y - 0.005, H)),
    }

    # Trace Left (+1) and Right (-1) arms cleanly along a tight cylinder around (shoulder -> fingertip)
    # so wide female hips/thighs NEVER contaminate the forearm/wrist cross-sections!
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        sh = Vector((sgn * sh_jx, sh_y, sh_z))
        sh_np = np.array([sh.x, sh.y, sh.z], dtype=np.float32)

        # Fingertips are ALWAYS near the maximum |X| extent in the upper/mid body (z in 0.32..0.88 H)
        side_band = pts[(pts[:, 2] > 0.32 * H) & (pts[:, 2] < 0.88 * H) & ((pts[:, 0] * sgn) > 0.18 * (H / 1.75))]
        if len(side_band) < 20:
            side_band = pts[(pts[:, 2] > 0.32 * H) & (pts[:, 2] < 0.88 * H) & ((pts[:, 0] * sgn) > sh_jx)]
        x_ext = float(np.percentile(side_band[:, 0] * sgn, 99.6))
        tip_cand = side_band[(side_band[:, 0] * sgn) >= x_ext - 0.032]
        tip_v = Vector(np.median(tip_cand, axis=0).tolist())

        # Strictly isolate arm vertices inside a 8.8cm radius tube around the (shoulder -> fingertip) ray!
        arm_vec = tip_v - sh
        max_reach = float(arm_vec.length)
        arm_axis = arm_vec.normalized()
        ax_np = np.array([arm_axis.x, arm_axis.y, arm_axis.z], dtype=np.float32)
        rel_all = pts - sh_np[None, :]
        proj_all = rel_all @ ax_np
        perp_all = np.linalg.norm(rel_all - proj_all[:, None] * ax_np[None, :], axis=1)
        tube_r = 0.088 * (H / 1.75)
        arm_mask = (proj_all >= 0.06 * max_reach) & (proj_all <= max_reach + 0.025) & (perp_all <= tube_r)
        arm_pts = pts[arm_mask]
        proj = proj_all[arm_mask]

        def _ring_center_and_rads(t_frac: float) -> tuple[Vector, float, float]:
            t_m = t_frac * max_reach
            ring = arm_pts[np.abs(proj - t_m) < 0.014]
            if len(ring) < 8:
                return sh + arm_axis * t_m, 0.030, 0.036
            cen = np.median(ring, axis=0)
            dists_r = np.linalg.norm(ring - cen[None, :], axis=1)
            return Vector(cen.tolist()), float(np.percentile(dists_r, 75)), float(np.percentile(dists_r, 95))

        # Exact elbow at ~41.5% of shoulder-to-fingertip length
        elbow, _, _ = _ring_center_and_rads(0.415)

        # Find EXACT NARROWEST WRIST CREASE strictly in 67%..76% reach using r95 (catches thumb/palm flare!)
        best_score, best_wr_r, best_wr_t, wrist = 999.0, 0.030, 0.725, sh + arm_axis * (0.725 * max_reach)
        for tf in np.linspace(0.67, 0.76, 19):
            cen, r75, r95 = _ring_center_and_rads(float(tf))
            if r95 < best_score:
                best_score = r95
                best_wr_r = r75
                best_wr_t = float(tf)
                wrist = cen

        # Refine forearm axis from elbow -> wrist and step 4mm proximal so cut NEVER grazes the thumb base!
        forearm_dir = (wrist - elbow).normalized()
        wrist = wrist - forearm_dir * 0.004
        joints[f"clavicle_{side}"] = Vector((sgn * 0.022 * (H / 1.75), chest_y - 0.005, sh_z - 0.010))
        joints[f"upperarm_{side}"] = sh
        joints[f"lowerarm_{side}"] = elbow
        joints[f"hand_{side}"] = wrist
        joints[f"hand_tip_{side}"] = tip_v
        joints[f"forearm_dir_{side}"] = forearm_dir
        joints[f"wrist_radius_{side}"] = max(0.018, min(0.042, float(best_wr_r)))

        # Trace Leg joints (thigh, knee, ankle, toe ball)
        def _leg_center(zf: float) -> Vector:
            sl = pts[(np.abs(pts[:, 2] - zf * H) < 0.020 * H) & ((pts[:, 0] * sgn) > 0.005) & ((pts[:, 0] * sgn) < 0.22 * H)]
            if len(sl) < 10:
                return Vector((sgn * 0.095 * (H / 1.75), pelvis_y, zf * H))
            return Vector((float(np.median(sl[:, 0])), float(np.median(sl[:, 1])), zf * H))

        thigh = _leg_center(0.495)
        knee = _leg_center(0.278)
        ankle = _leg_center(0.056)
        # Toe ball sits forward (-Y) along foot at z = 0.018*H
        foot_sl = pts[(pts[:, 2] < 0.045 * H) & ((pts[:, 0] * sgn) > 0.005) & ((pts[:, 0] * sgn) < 0.22 * H)]
        if len(foot_sl) > 15:
            toe_y = float(np.percentile(foot_sl[:, 1], 15))
            toe_x = float(np.median(foot_sl[:, 0]))
        else:
            toe_y = ankle.y - 0.12 * (H / 1.75)
            toe_x = ankle.x
        joints[f"thigh_{side}"] = thigh
        joints[f"calf_{side}"] = knee
        joints[f"foot_{side}"] = ankle
        joints[f"ball_{side}"] = Vector((toe_x, toe_y, 0.016 * H))

    return joints


def _extract_donor_hands_and_finger_bones(
    gender: str,
    race: str,
    height_m: float,
) -> dict[str, dict[str, Any]]:
    """
    Extract ONLY clean separated 5-finger left & right hand meshes + exact local finger bone
    transforms + exact pre-authored vertex weights from the bundled static humanoid reference
    GLB (`assets/standard_humanoid_ref.glb`).
    """
    _ = (gender, race, height_m)
    ref_glb = SCRIPT_DIR.parent / "assets" / "standard_humanoid_ref.glb"
    if not ref_glb.exists():
        raise FileNotFoundError(f"Missing static donor hand reference GLB: {ref_glb}")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ref_glb))
    bpy.context.view_layer.update()

    added = [o for o in bpy.data.objects if o not in before]
    rig = next((o for o in added if o.type == "ARMATURE"), None)
    human = next((o for o in added if o.type == "MESH" and o.name.startswith("Body")), None)
    if human is None:
        human = next((o for o in added if o.type == "MESH"), None)
    if rig is None or human is None:
        raise RuntimeError(f"Failed to load armature and Body mesh from {ref_glb}")

    finger_prefixes = ("thumb_", "index_", "middle_", "ring_", "pinky_")
    hand_data: dict[str, dict[str, Any]] = {}

    for side in ("l", "r"):
        hand_bn = f"hand_{side}"
        la_bn = f"lowerarm_{side}"
        b_hand = rig.data.bones[hand_bn]
        b_idx = rig.data.bones[f"index_01_{side}"]
        b_mid = rig.data.bones[f"middle_01_{side}"]
        b_mid3 = rig.data.bones[f"middle_03_{side}"]
        b_pnk = rig.data.bones[f"pinky_01_{side}"]

        w_pos = rig.matrix_world @ b_hand.head_local
        idx_p = rig.matrix_world @ b_idx.head_local
        mid_p = rig.matrix_world @ b_mid.head_local
        mid3_tip = rig.matrix_world @ b_mid3.tail_local
        pnk_p = rig.matrix_world @ b_pnk.head_local

        # True anatomical orthonormal hand frame:
        #   u_src: palm centerline (wrist -> middle knuckle)
        #   k_src: true dorsal knuckle line (pinky -> index, orthogonalized to u_src)
        #   n_src: u_src x k_src (det=+1 right-handed)
        u_src = (mid_p - w_pos).normalized()
        raw_k = idx_p - pnk_p
        k_src = (raw_k - raw_k.dot(u_src) * u_src).normalized()
        n_src = u_src.cross(k_src).normalized()
        frame_src = Matrix((
            (u_src.x, k_src.x, n_src.x, 0.0),
            (u_src.y, k_src.y, n_src.y, 0.0),
            (u_src.z, k_src.z, n_src.z, 0.0),
            (0.0,     0.0,     0.0,     1.0),
        ))

        # Copy donor mesh and keep ONLY polygons strictly distal to wrist crease!
        h_obj = human.copy()
        h_obj.data = human.data.copy()
        h_obj.name = f"_DonorHand_{side}"
        bpy.context.collection.objects.link(h_obj)
        h_obj.modifiers.clear()
        h_obj.parent = None
        h_obj.matrix_world = human.matrix_world.copy()
        bpy.ops.object.select_all(action="DESELECT")
        h_obj.select_set(True)
        bpy.context.view_layer.objects.active = h_obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # Weld glTF UV-seam duplicate verts so boundary detection strictly finds the open wrist ring
        bm_weld = bmesh.new()
        bm_weld.from_mesh(h_obj.data)
        bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts[:], dist=1e-5)
        bm_weld.to_mesh(h_obj.data)
        bm_weld.free()
        h_obj.data.update()

        # Keep polygons weighted to hand_{side} or any finger_{side} bone
        keep_vg_names = {hand_bn} | {
            b.name for b in rig.data.bones
            if b.name.endswith(f"_{side}") and any(b.name.startswith(p) for p in finger_prefixes)
        }
        keep_vg_idxs = {vg.index for vg in h_obj.vertex_groups if vg.name in keep_vg_names}

        bm = bmesh.new()
        bm.from_mesh(h_obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        verts_d = h_obj.data.vertices
        del_faces = []
        for f in bm.faces:
            c = f.calc_center_median()
            along = (c - w_pos).dot(u_src)
            # Check hand/finger bone weight on polygon
            hw = 0.0
            for v in f.verts:
                for g in verts_d[v.index].groups:
                    if g.group in keep_vg_idxs:
                        hw += g.weight
            hw /= max(len(f.verts), 1)
            if along < -0.008 or hw < 0.30:
                del_faces.append(f)
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
        bm.to_mesh(h_obj.data)
        bm.free()
        h_obj.data.update()

        # Measure donor open wrist boundary loop centroid & radius
        bm2 = bmesh.new()
        bm2.from_mesh(h_obj.data)
        bnd_pts = [v.co.copy() for v in bm2.verts if v.is_boundary]
        bm2.free()
        if bnd_pts:
            w_ring_c = sum(bnd_pts, Vector((0.0, 0.0, 0.0))) / len(bnd_pts)
            w_ring_r = float(np.median([(p - w_ring_c).length for p in bnd_pts]))
        else:
            w_ring_c = w_pos.copy()
            w_ring_r = 0.028

        # Snapshot exact hand + 15 finger bone head/tail/parent AND exact anatomical Z-roll axis in world space!
        mw3 = rig.matrix_world.to_3x3()
        bones_meta: list[dict[str, Any]] = []
        for b in rig.data.bones:
            if b.name in keep_vg_names:
                z_axis_w = (mw3 @ b.matrix_local.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                bones_meta.append({
                    "name": b.name,
                    "parent": b.parent.name if b.parent else la_bn,
                    "head": (rig.matrix_world @ b.head_local).copy(),
                    "tail": (rig.matrix_world @ b.tail_local).copy(),
                    "z_axis": z_axis_w,
                    "use_connect": bool(b.use_connect) and b.name != hand_bn,
                })

        # Clean unused non-hand vertex groups on donor hand so weights stay pure
        for vg in list(h_obj.vertex_groups):
            if vg.name not in keep_vg_names and vg.name != la_bn:
                h_obj.vertex_groups.remove(vg)

        hand_data[side] = {
            "obj": h_obj,
            "wrist_center": w_ring_c,
            "wrist_radius": max(w_ring_r, 0.016),
            "hand_len": max((mid3_tip - w_ring_c).length, 0.14),
            "frame": frame_src,
            "u_src": u_src,
            "bones": bones_meta,
        }

    # Delete donor rig & full body immediately — ONLY the two clean 5-finger hands survive!
    for o in list(bpy.data.objects):
        if o not in before and o not in (hand_data["l"]["obj"], hand_data["r"]["obj"]):
            bpy.data.objects.remove(o, do_unlink=True)
    return hand_data


def _swap_hands_at_wrists(
    hero_obj: bpy.types.Object,
    joints: dict[str, Any],
    donor_hands: dict[str, dict[str, Any]],
    gender: str = "male",
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[Vector, dict[str, float]]], dict[str, Any]]:
    """
    Slice fused AI hands off `hero_obj` at both wrists, rigidly align & bridge the clean separated
    5-finger donor hands watertight onto the Colab forearms, match skin color directly to the
    sampled wrist texture, and return transformed finger-bone specs + exact per-vertex hand weights.
    """
    # Sample wrist skin tone BEFORE slicing
    wrist_rgbs = []
    wrist_rghs = []
    for side in ("l", "r"):
        col, rgh = _sample_wrist_skin_pbr(hero_obj, joints[f"hand_{side}"], joints[f"forearm_dir_{side}"])
        wrist_rgbs.append(col)
        wrist_rghs.append(rgh)
    avg_rgb = tuple(float(np.mean([c[i] for c in wrist_rgbs])) for i in range(3))
    avg_rgh = float(np.mean(wrist_rghs))

    # Match Colab Material_0's exact BRDF (subsurface_weight=0.0 avoids red-pink shift on thin fingers!)
    hand_mat = mesh_utils.make_pbr_mat(
        "Hero_Hand_Skin_Matched",
        (avg_rgb[0], avg_rgb[1], avg_rgb[2], 1.0),
        metallic=0.0,
        roughness=max(0.42, min(0.78, avg_rgh)),
        subsurface_weight=0.0,
    )

    # 1. Cut off fused AI hands cleanly on BOTH sides via localized bisect_plane
    bm = bmesh.new()
    bm.from_mesh(hero_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    forearm_open_loops: dict[str, list[Vector]] = {}
    for side in ("l", "r"):
        wp = joints[f"hand_{side}"]
        fdir = joints[f"forearm_dir_{side}"]
        # Select ONLY geometry in the local forearm/hand cylinder near this wrist so torso/thighs are NEVER touched!
        local_geom = []
        for f in bm.faces:
            c = f.calc_center_median()
            rel = c - wp
            along = rel.dot(fdir)
            rad = (rel - along * fdir).length
            if along > -0.055 and rad < 0.13:
                local_geom.append(f)
                local_geom.extend(f.edges)
                local_geom.extend(f.verts)
        local_geom = list(set(local_geom))
        if local_geom:
            bmesh.ops.bisect_plane(
                bm,
                geom=local_geom,
                plane_co=wp,
                plane_no=fdir,
                clear_outer=True,
                clear_inner=False,
            )
        # Drop any disconnected hand scraps left beyond wrist
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        scrap_f = [
            f for f in bm.faces
            if (f.calc_center_median() - wp).dot(fdir) > 0.003
            and ((f.calc_center_median() - wp) - (f.calc_center_median() - wp).dot(fdir) * fdir).length < 0.14
        ]
        if scrap_f:
            bmesh.ops.delete(bm, geom=scrap_f, context="FACES")
        loose = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")

    # Keep ONLY the single largest connected component (main body) so ZERO detached thumb/palm scraps survive!
    bm.verts.ensure_lookup_table()
    vis_c: set[int] = set()
    comps: list[list[bmesh.types.BMVert]] = []
    for v in bm.verts:
        if v.index in vis_c:
            continue
        stack = [v]
        vis_c.add(v.index)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in vis_c:
                    vis_c.add(nb.index)
                    stack.append(nb)
        comps.append(comp)
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        drop_verts = [v for comp in comps[1:] for v in comp]
        if drop_verts:
            bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")

    bm.to_mesh(hero_obj.data)
    bm.free()
    hero_obj.data.update()

    # Record forearm open boundary loops (points + centroid + radius) on each wrist
    bm_chk = bmesh.new()
    bm_chk.from_mesh(hero_obj.data)
    wrist_cut_centers: dict[str, tuple[Vector, float]] = {}
    forearm_loop_pts: dict[str, list[Vector]] = {}
    for side in ("l", "r"):
        wp = joints[f"hand_{side}"]
        fdir = joints[f"forearm_dir_{side}"]
        loop_v = [
            v.co.copy() for v in bm_chk.verts
            if v.is_boundary and abs((v.co - wp).dot(fdir)) < 0.015 and (v.co - wp).length < 0.075
        ]
        forearm_loop_pts[side] = loop_v
        if len(loop_v) >= 4:
            wc = sum(loop_v, Vector((0.0, 0.0, 0.0))) / len(loop_v)
            wr = float(np.median([(p - wc).length for p in loop_v]))
            wrist_cut_centers[side] = (wc, max(wr, 0.018))
            joints[f"hand_{side}"] = wc
        else:
            wrist_cut_centers[side] = (wp, joints[f"wrist_radius_{side}"])
    bm_chk.free()

    # 2. Transform each clean 5-finger donor hand & its 16 bones onto the exact Colab wrist frame!
    transformed_bones: dict[str, list[dict[str, Any]]] = {}
    donor_objs: list[bpy.types.Object] = []
    # Store exact donor vertex weights keyed by world position after cuff morphing for zero-loss re-application!
    donor_weight_records: list[tuple[Vector, dict[str, float]]] = []

    def _polar_profile(pts_ring: list[Vector], cen: Vector, ax_k: Vector, ax_n: Vector, n_bins: int = 16) -> np.ndarray:
        bins: list[list[float]] = [[] for _ in range(n_bins)]
        for p in pts_ring:
            rel = p - cen
            ck = rel.dot(ax_k)
            cn = rel.dot(ax_n)
            r = math.hypot(ck, cn)
            if r < 1e-4:
                continue
            ang = math.atan2(cn, ck)
            bi = int(((ang + math.pi) / (2.0 * math.pi)) * n_bins) % n_bins
            bins[bi].append(r)
        all_r = [r for b in bins for r in b]
        fallback = float(np.median(all_r)) if all_r else 0.028
        prof = np.array([float(np.median(b)) if b else -1.0 for b in bins], dtype=np.float32)
        # Fill any empty angular bins by circular neighbor interpolation
        for i in range(n_bins):
            if prof[i] < 0:
                valid = [prof[(i + d) % n_bins] for d in (-2, -1, 1, 2) if prof[(i + d) % n_bins] > 0]
                prof[i] = float(np.mean(valid)) if valid else fallback
        # Circular 3-tap smoothing so wrist contour stays organic
        prof = 0.25 * np.roll(prof, -1) + 0.50 * prof + 0.25 * np.roll(prof, 1)
        return prof

    for side, sgn in (("l", 1.0), ("r", -1.0)):
        dd = donor_hands[side]
        h_obj = dd["obj"]
        wc_dst, wr_dst = wrist_cut_centers[side]
        u_dst = joints[f"forearm_dir_{side}"].normalized()

        # Target anatomical A-pose hand frame:
        #   k_dst (pinky -> index knuckle line) points cleanly forward (-Y) with slight ~6° natural inward relaxation;
        #   n_dst = u_dst x k_dst puts palm facing directly INWARD toward thigh on both left and right hands!
        raw_k_dst = Vector((-sgn * 0.10, -0.995, 0.0))
        k_dst = (raw_k_dst - raw_k_dst.dot(u_dst) * u_dst).normalized()
        n_dst = u_dst.cross(k_dst).normalized()
        frame_dst = Matrix((
            (u_dst.x, k_dst.x, n_dst.x, 0.0),
            (u_dst.y, k_dst.y, n_dst.y, 0.0),
            (u_dst.z, k_dst.z, n_dst.z, 0.0),
            (0.0,     0.0,     0.0,     1.0),
        ))

        # Scale strictly by TRUE human hand length (NEVER wrist radius ratio, which bloats hands into giant claws!)
        colab_hand_len = (joints[f"hand_tip_{side}"] - wc_dst).length
        max_cap = 0.92 if gender == "female" else 0.97
        s_hand = max(0.82, min(max_cap, colab_hand_len / dd["hand_len"]))

        # Seat donor hand +7mm distal along forearm to leave a clean gap for 2-cut smooth cuff bridging
        w_target = wc_dst + u_dst * 0.007
        rot_m = frame_dst @ dd["frame"].inverted()
        xform = (
            Matrix.Translation(w_target)
            @ rot_m
            @ Matrix.Diagonal((s_hand, s_hand, s_hand, 1.0))
            @ Matrix.Translation(-dd["wrist_center"])
        )

        h_obj.data.transform(xform)
        h_obj.data.update()

        # Elliptical wrist-cuff morphing: conform donor proximal 3.6cm wrist cuff smoothly to the exact
        # Colab forearm cross-section BEFORE bridging -> eliminates wrist steps, ledges, and pinch notches!
        f_ring = forearm_loop_pts.get(side, [])
        if len(f_ring) >= 6:
            bm_d = bmesh.new()
            bm_d.from_mesh(h_obj.data)
            d_ring = [v.co.copy() for v in bm_d.verts if v.is_boundary]
            bm_d.free()
            if len(d_ring) >= 6:
                d_cen = sum(d_ring, Vector((0.0, 0.0, 0.0))) / len(d_ring)
                # Offset donor wrist centroid slightly in cross-section plane toward forearm cut centroid
                cen_delta = wc_dst - d_cen
                cen_delta_perp = cen_delta - cen_delta.dot(u_dst) * u_dst
                prof_f = _polar_profile(f_ring, wc_dst, k_dst, n_dst, n_bins=16)
                prof_d = _polar_profile(d_ring, d_cen, k_dst, n_dst, n_bins=16)
                morph_len = 0.044
                for v in h_obj.data.vertices:
                    rel = v.co - d_cen
                    along = rel.dot(u_dst)
                    if -0.022 <= along <= morph_len:
                        t = max(0.0, min(1.0, along / morph_len))
                        fade = 0.5 * (1.0 + math.cos(math.pi * t))
                        rel_perp = rel - along * u_dst
                        ck = rel_perp.dot(k_dst)
                        cn = rel_perp.dot(n_dst)
                        r = math.hypot(ck, cn)
                        if r > 1e-4:
                            ang = math.atan2(cn, ck)
                            bf = ((ang + math.pi) / (2.0 * math.pi)) * 16.0
                            i0 = int(bf) % 16
                            i1 = (i0 + 1) % 16
                            frac = bf - math.floor(bf)
                            rf = float(prof_f[i0] * (1.0 - frac) + prof_f[i1] * frac)
                            rd = max(float(prof_d[i0] * (1.0 - frac) + prof_d[i1] * frac), 0.012)
                            ratio_r = max(0.65, min(1.85, rf / rd))
                            scale_r = 1.0 + fade * (ratio_r - 1.0)
                            v.co = d_cen + along * u_dst + rel_perp * scale_r + cen_delta_perp * fade
                h_obj.data.update()

        h_obj.data.materials.clear()
        h_obj.data.materials.append(hand_mat)
        h_obj.data.polygons.foreach_set("use_smooth", [True] * len(h_obj.data.polygons))

        # Capture exact pre-authored vertex weights AFTER cuff morphing so KDTree matches 100% of donor verts!
        vg_names = {vg.index: vg.name for vg in h_obj.vertex_groups}
        for v in h_obj.data.vertices:
            w_dict = {vg_names[g.group]: float(g.weight) for g in v.groups if g.group in vg_names and g.weight > 1e-4}
            if w_dict:
                donor_weight_records.append((v.co.copy(), w_dict))

        # Transform all 16 hand & finger bones AND their anatomical Z-roll axes identically!
        rot3 = rot_m.to_3x3()
        tb_list = []
        for bm_rec in dd["bones"]:
            tb_list.append({
                "name": bm_rec["name"],
                "parent": bm_rec["parent"],
                "head": xform @ bm_rec["head"],
                "tail": xform @ bm_rec["tail"],
                "z_axis": (rot3 @ bm_rec["z_axis"]).normalized(),
                "use_connect": bm_rec["use_connect"],
            })
        transformed_bones[side] = tb_list
        donor_objs.append(h_obj)

    # 3. Join donor hands into `hero_obj` & bridge both open wrist loops with 2-cut smooth interpolation!
    bpy.ops.object.select_all(action="DESELECT")
    hero_obj.select_set(True)
    for dob in donor_objs:
        dob.select_set(True)
    bpy.context.view_layer.objects.active = hero_obj
    bpy.ops.object.join()

    bm_br = bmesh.new()
    bm_br.from_mesh(hero_obj.data)
    bm_br.edges.ensure_lookup_table()
    bridged_counts = {}
    wrist_recalc_faces: set[bmesh.types.BMFace] = set()
    hand_mat_idx = len(hero_obj.data.materials) - 1
    orig_body_faces = {f for f in bm_br.faces if f.material_index != hand_mat_idx}
    for side in ("l", "r"):
        wc_dst, wr_dst = wrist_cut_centers[side]
        fdir = joints[f"forearm_dir_{side}"]
        ring_edges = [
            e for e in bm_br.edges
            if e.is_boundary
            and abs((0.5 * (e.verts[0].co + e.verts[1].co) - wc_dst).dot(fdir)) < 0.025
            and (0.5 * (e.verts[0].co + e.verts[1].co) - wc_dst).length < wr_dst * 2.4
        ]
        if len(ring_edges) >= 6:
            try:
                ring_edge_set = set(ring_edges)
                res_b = bmesh.ops.bridge_loops(bm_br, edges=ring_edges)
                new_faces = list(res_b.get("faces", []))
                # Immediately set hand material BEFORE subdividing so all child faces inherit hand_mat_idx!
                for nf in new_faces:
                    if nf.is_valid:
                        nf.smooth = True
                        nf.material_index = hand_mat_idx
                # Insert 2 smooth intermediate rings across the bridged wrist gap to eliminate hard steps!
                cross_edges = list({
                    e for f in new_faces for e in f.edges if e not in ring_edge_set
                })
                if cross_edges:
                    bmesh.ops.subdivide_edges(bm_br, edges=cross_edges, cuts=2, use_grid_fill=False)
                # Ensure EVERY non-original (bridged/subdivided) face cleanly gets hand_mat_idx (ZERO black UV strips!)
                bm_br.faces.ensure_lookup_table()
                b_cnt = 0
                for f in bm_br.faces:
                    if f not in orig_body_faces and f.material_index != hand_mat_idx:
                        f.material_index = hand_mat_idx
                        f.smooth = True
                        wrist_recalc_faces.add(f)
                        b_cnt += 1
                    elif f not in orig_body_faces:
                        c = f.calc_center_median()
                        if abs((c - wc_dst).dot(fdir)) < 0.030 and (c - wc_dst).length < wr_dst * 2.5:
                            f.smooth = True
                            wrist_recalc_faces.add(f)
                            b_cnt += 1
                bridged_counts[side] = b_cnt
            except Exception:
                bridged_counts[side] = 0
        else:
            bridged_counts[side] = 0

        # Gentle 8-pass Laplacian relaxation strictly inside the 3.8cm wrist transition band!
        bm_br.verts.ensure_lookup_table()
        smooth_vs = [
            v for v in bm_br.verts
            if -0.016 <= (v.co - wc_dst).dot(fdir) <= 0.022
            and (v.co - wc_dst).length < wr_dst * 2.1
        ]
        for _ in range(8):
            new_pos = {}
            for v in smooth_vs:
                nbs = [e.other_vert(v).co for e in v.link_edges]
                if not nbs:
                    continue
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos[v] = v.co.lerp(avg, 0.42)
            for v, co in new_pos.items():
                v.co = co
                for f in v.link_faces:
                    wrist_recalc_faces.add(f)

        # Final sweep: ANY face distal to the wrist plane (along > +0.0005) strictly uses hand_mat_idx
        bm_br.faces.ensure_lookup_table()
        for f in bm_br.faces:
            c = f.calc_center_median()
            rel = c - wc_dst
            along = rel.dot(fdir)
            rad = (rel - along * fdir).length
            if along > 0.0005 and rad < 0.14 and f.material_index != hand_mat_idx:
                f.material_index = hand_mat_idx
                f.smooth = True
                wrist_recalc_faces.add(f)

    bmesh.ops.remove_doubles(bm_br, verts=bm_br.verts[:], dist=1e-5)
    # Recalculate normals ONLY on bridged/smoothed wrist faces so head/hair normals are NEVER disturbed!
    valid_wf = [f for f in wrist_recalc_faces if f.is_valid]
    if valid_wf:
        bmesh.ops.recalc_face_normals(bm_br, faces=valid_wf)
    bm_br.to_mesh(hero_obj.data)
    bm_br.free()
    hero_obj.data.polygons.foreach_set("use_smooth", [True] * len(hero_obj.data.polygons))
    hero_obj.data.update()

    # Pack donor weight lookup info
    return transformed_bones, donor_weight_records, {
        "wrist_skin_rgb_lin": [round(x, 4) for x in avg_rgb],
        "wrist_roughness": round(avg_rgh, 3),
        "bridged_wrist_faces": bridged_counts,
    }


def _build_53bone_armature(
    joints: dict[str, Any],
    finger_bones: dict[str, list[dict[str, Any]]] | None,
) -> bpy.types.Object:
    """Build a clean 53-bone Godot/MPFB2 GameEngine skeleton matching the exact Colab character pose."""
    arm_data = bpy.data.armatures.new("Hero_Armature")
    rig = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(rig)

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_data.edit_bones

    def _add_bone(
        name: str,
        head: Vector,
        tail: Vector,
        parent_name: str | None = None,
        connect: bool = False,
        deform: bool = True,
        z_axis: Vector | None = None,
    ) -> bpy.types.EditBone:
        eb = ebs.new(name)
        eb.head = head.copy()
        eb.tail = tail.copy() if (tail - head).length > 1e-4 else (head + Vector((0.0, 0.0, 0.05)))
        if parent_name and parent_name in ebs:
            eb.parent = ebs[parent_name]
            eb.use_connect = connect
        eb.use_deform = deform
        if z_axis is not None and z_axis.length > 1e-4:
            eb.align_roll(z_axis)
        return eb

    # Root (at origin Z=0, non-deforming!)
    _add_bone("Root", Vector((0.0, 0.0, 0.0)), Vector((0.0, -0.15, 0.0)), None, False, deform=False)
    _add_bone("pelvis", joints["pelvis"], joints["spine_01"], "Root", False)
    _add_bone("spine_01", joints["spine_01"], joints["spine_02"], "pelvis", True)
    _add_bone("spine_02", joints["spine_02"], joints["spine_03"], "spine_01", True)
    _add_bone("spine_03", joints["spine_03"], joints["neck_01"], "spine_02", True)
    _add_bone("neck_01", joints["neck_01"], joints["head"], "spine_03", True)
    _add_bone("head", joints["head"], joints["crown"], "neck_01", True)

    for side in ("l", "r"):
        _add_bone(f"clavicle_{side}", joints[f"clavicle_{side}"], joints[f"upperarm_{side}"], "spine_03", False)
        _add_bone(f"upperarm_{side}", joints[f"upperarm_{side}"], joints[f"lowerarm_{side}"], f"clavicle_{side}", True)
        _add_bone(f"lowerarm_{side}", joints[f"lowerarm_{side}"], joints[f"hand_{side}"], f"upperarm_{side}", True)

        if finger_bones and side in finger_bones:
            # Create hand_{side} first, then all 15 exact-aligned finger bones preserving MPFB2 anatomical roll!
            hb_list = finger_bones[side]
            hand_rec = next((b for b in hb_list if b["name"] == f"hand_{side}"), None)
            if hand_rec:
                _add_bone(
                    f"hand_{side}",
                    joints[f"hand_{side}"],
                    hand_rec["tail"],
                    f"lowerarm_{side}",
                    True,
                    z_axis=hand_rec.get("z_axis"),
                )
            else:
                _add_bone(f"hand_{side}", joints[f"hand_{side}"], joints[f"hand_tip_{side}"], f"lowerarm_{side}", True)
            # Add finger bones in topological order (01 -> 02 -> 03) with exact preserved Z-roll!
            for tier in ("_01_", "_02_", "_03_"):
                for rec in hb_list:
                    if tier in rec["name"]:
                        _add_bone(
                            rec["name"],
                            rec["head"],
                            rec["tail"],
                            rec["parent"],
                            rec["use_connect"],
                            z_axis=rec.get("z_axis"),
                        )
        else:
            _add_bone(f"hand_{side}", joints[f"hand_{side}"], joints[f"hand_tip_{side}"], f"lowerarm_{side}", True)

        _add_bone(f"thigh_{side}", joints[f"thigh_{side}"], joints[f"calf_{side}"], "pelvis", False)
        _add_bone(f"calf_{side}", joints[f"calf_{side}"], joints[f"foot_{side}"], f"thigh_{side}", True)
        _add_bone(f"foot_{side}", joints[f"foot_{side}"], joints[f"ball_{side}"], f"calf_{side}", True)
        toe_end = joints[f"ball_{side}"] + Vector((0.0, -0.055, 0.0))
        _add_bone(f"ball_{side}", joints[f"ball_{side}"], toe_end, f"foot_{side}", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def _hybrid_skin_hero(
    rig: bpy.types.Object,
    hero_obj: bpy.types.Object,
    joints: dict[str, Any],
    donor_weight_records: list[tuple[Vector, dict[str, float]]] | None,
) -> dict[str, Any]:
    """
    Hybrid skinning:
      1. Temporarily mark all 30 finger bones non-deforming during Blender Heat Diffusion so
         hanging A-pose fingers NEVER steal weights from thighs/hips!
      2. Enforce clean skull/face rigidity above neck (prevents rubbery jaw/cheek stretching).
      3. Re-enable finger deform bones and restore exact pre-authored 5-finger weights onto
         swapped hand vertices via exact KDTree match + smooth wrist cuff blend!
    """
    finger_tokens = ("thumb_", "index_", "middle_", "ring_", "pinky_")
    finger_bone_names = [b.name for b in rig.data.bones if any(b.name.startswith(t) for t in finger_tokens)]

    for bn in finger_bone_names:
        rig.data.bones[bn].use_deform = False

    # Clear any old vertex groups before clean heat solve
    hero_obj.vertex_groups.clear()
    hero_obj.modifiers.clear()

    bpy.ops.object.select_all(action="DESELECT")
    hero_obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        auto_ok = True
    except Exception:
        bpy.ops.object.parent_set(type="ARMATURE_NAME")
        auto_ok = False

    # Re-enable finger deform bones & ensure vertex groups exist
    for bn in finger_bone_names:
        rig.data.bones[bn].use_deform = True
        if hero_obj.vertex_groups.get(bn) is None:
            hero_obj.vertex_groups.new(name=bn)

    # Restore exact pre-authored 5-finger weights on swapped hand vertices!
    hand_verts_restored = 0
    if donor_weight_records:
        kd_d = KDTree(len(donor_weight_records))
        for i, (co, _) in enumerate(donor_weight_records):
            kd_d.insert(co, i)
        kd_d.balance()

        all_vgs = list(hero_obj.vertex_groups)
        vg_by_name = {vg.name: vg for vg in all_vgs}
        for v in hero_obj.data.vertices:
            co_near, idx, dist = kd_d.find(v.co)
            if dist < 0.0040:
                # Exact donor hand vertex: clear body heat weights and write pure anatomical finger weights!
                for vg in all_vgs:
                    vg.remove([v.index])
                for bname, wt in donor_weight_records[idx][1].items():
                    if bname in vg_by_name:
                        vg_by_name[bname].add([v.index], wt, "REPLACE")
                hand_verts_restored += 1

        # Smooth wrist-cuff skin transition across the bridged wrist band (-1.6cm .. +1.6cm) so wrist bends never pinch!
        for side in ("l", "r"):
            wp = joints[f"hand_{side}"]
            fdir = joints[f"forearm_dir_{side}"]
            la_vg = vg_by_name.get(f"lowerarm_{side}")
            h_vg = vg_by_name.get(f"hand_{side}")
            if la_vg and h_vg:
                for v in hero_obj.data.vertices:
                    rel = v.co - wp
                    along = rel.dot(fdir)
                    rad = (rel - along * fdir).length
                    if -0.016 <= along <= 0.016 and rad < 0.065:
                        t = (along + 0.016) / 0.032
                        w_h = t * t * (3.0 - 2.0 * t)
                        for vg in all_vgs:
                            if vg.name not in (f"lowerarm_{side}", f"hand_{side}"):
                                vg.remove([v.index])
                        la_vg.add([v.index], round(1.0 - w_h, 4), "REPLACE")
                        h_vg.add([v.index], round(w_h, 4), "REPLACE")

    # Rigid head/face protection: vertices clearly above the neck (not arms/shoulders) get smooth head/neck weights
    neck_z = float(joints["neck_01"].z)
    head_z = float(joints["head"].z)
    vg_head = hero_obj.vertex_groups.get("head") or hero_obj.vertex_groups.new(name="head")
    vg_neck = hero_obj.vertex_groups.get("neck_01") or hero_obj.vertex_groups.new(name="neck_01")
    all_vgs = list(hero_obj.vertex_groups)
    head_guarded = 0
    for v in hero_obj.data.vertices:
        # Head dome & face strictly inside central skull cylinder above chin/upper neck
        if v.co.z >= head_z - 0.015 and abs(v.co.x) < 0.14:
            # Exclude long back hair hanging below neck (already filtered by z >= head_z - 0.015)
            t = max(0.0, min(1.0, (v.co.z - (head_z - 0.015)) / 0.045))
            for vg in all_vgs:
                if vg.name not in ("head", "neck_01"):
                    vg.remove([v.index])
            vg_head.add([v.index], round(0.35 + 0.65 * t, 4), "REPLACE")
            if t < 0.99:
                vg_neck.add([v.index], round(0.65 * (1.0 - t), 4), "REPLACE")
            head_guarded += 1

    # Mesh-graph geodesic (Dijkstra) fallback if Heat Diffusion ever leaves unweighted vertices!
    # Because Dijkstra walks strictly ALONG mesh edges, arm/hand bones can NEVER jump across the air
    # gap onto hips/thighs!
    deform_bones = [b for b in rig.data.bones if b.use_deform and not any(b.name.startswith(t) for t in finger_tokens)]
    vg_by_name = {vg.name: vg for vg in hero_obj.vertex_groups}
    for b in deform_bones:
        if b.name not in vg_by_name:
            vg_by_name[b.name] = hero_obj.vertex_groups.new(name=b.name)

    def _pt_seg_dist(p: Vector, a: Vector, b_pt: Vector) -> float:
        ab = b_pt - a
        l2 = ab.length_squared
        if l2 < 1e-8:
            return (p - a).length
        t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
        return (p - (a + ab * t)).length

    fixed_unweighted = 0
    unweighted_verts = [v for v in hero_obj.data.vertices if sum(g.weight for g in v.groups) < 1e-4]
    if unweighted_verts:
        mesh = hero_obj.data
        n_verts = len(mesh.vertices)
        adj_w: list[list[tuple[int, float]]] = [[] for _ in range(n_verts)]
        adj: list[list[int]] = [[] for _ in range(n_verts)]
        v_cos = [v.co.copy() for v in mesh.vertices]
        for edge in mesh.edges:
            a, b = edge.vertices[0], edge.vertices[1]
            elen = float((v_cos[a] - v_cos[b]).length)
            adj_w[a].append((b, elen))
            adj_w[b].append((a, elen))
            adj[a].append(b)
            adj[b].append(a)

        # Compute geodesic distance along mesh surface from each bone's closest seed vertices
        # (seed = vertices strictly within 1.25x min Euclidean distance to that bone segment)
        unweighted_set = {v.index for v in unweighted_verts}
        per_vert_bone_d: list[list[tuple[float, str]]] = [[] for _ in range(n_verts)]
        for b in deform_bones:
            ha, tb = b.head_local.copy(), b.tail_local.copy()
            bn = b.name
            seed_dists = []
            for vi in range(n_verts):
                p = v_cos[vi]
                if bn.endswith("_l") and p.x < -0.02:
                    continue
                if bn.endswith("_r") and p.x > 0.02:
                    continue
                seed_dists.append((_pt_seg_dist(p, ha, tb), vi))
            if not seed_dists:
                continue
            seed_dists.sort(key=lambda x: x[0])
            d_min = seed_dists[0][0]
            # Seed vertices strictly right on top of this bone (radius <= d_min + 0.035m, capped at 80 nearest)
            seeds = [(d, vi) for d, vi in seed_dists[:80] if d <= d_min + 0.035]
            dist_g = [1e9] * n_verts
            pq: list[tuple[float, int]] = []
            for d0, vi in seeds:
                dist_g[vi] = d0
                heapq.heappush(pq, (d0, vi))
            while pq:
                cd, u = heapq.heappop(pq)
                if cd > dist_g[u]:
                    continue
                for nb, wlen in adj_w[u]:
                    nd = cd + wlen
                    if nd < dist_g[nb]:
                        dist_g[nb] = nd
                        heapq.heappush(pq, (nd, nb))
            for vi in unweighted_set:
                per_vert_bone_d[vi].append((dist_g[vi], bn))

        for vi in unweighted_set:
            cand = sorted(per_vert_bone_d[vi], key=lambda x: x[0])
            if not cand:
                continue
            top = cand[:3]
            d0 = top[0][0]
            ws = [(bn, math.exp(-((d - d0) / 0.055) ** 2)) for d, bn in top if d < d0 + 0.14]
            wsum = sum(w for _, w in ws) or 1.0
            for bn, w in ws:
                if w / wsum > 0.02:
                    vg_by_name[bn].add([vi], round(w / wsum, 4), "REPLACE")
            fixed_unweighted += 1

        # Headless-safe Laplacian weight smoothing over mesh adjacency (8 passes)
        # Keeps already-weighted hand/head rings locked while smoothly blending body joints & wrist cuffs!
        if fixed_unweighted > 200:
            vg_names = [vg.name for vg in hero_obj.vertex_groups]
            weights_map: list[dict[str, float]] = [
                {vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-4}
                for v in mesh.vertices
            ]
            for _ in range(8):
                next_w = list(weights_map)
                for vi in unweighted_set:
                    nbs = adj[vi]
                    if not nbs:
                        continue
                    acc: dict[str, float] = {}
                    for bn, wt in weights_map[vi].items():
                        acc[bn] = acc.get(bn, 0.0) + wt * 0.40
                    nb_scale = 0.60 / len(nbs)
                    for nb in nbs:
                        for bn, wt in weights_map[nb].items():
                            acc[bn] = acc.get(bn, 0.0) + wt * nb_scale
                    top4 = sorted(acc.items(), key=lambda x: -x[1])[:4]
                    t4_sum = sum(w for _, w in top4) or 1.0
                    next_w[vi] = {bn: w / t4_sum for bn, w in top4 if w / t4_sum > 0.01}
                weights_map = next_w

            all_vgs = list(hero_obj.vertex_groups)
            vg_by_name = {vg.name: vg for vg in all_vgs}
            for vi in unweighted_set:
                for vg in all_vgs:
                    vg.remove([vi])
                for bn, wt in weights_map[vi].items():
                    if bn in vg_by_name:
                        vg_by_name[bn].add([vi], round(wt, 4), "REPLACE")

    # Normalize all weights cleanly to sum=1.0 and limit to 4 bones per vertex (glTF/Godot standard!)
    bpy.ops.object.select_all(action="DESELECT")
    hero_obj.select_set(True)
    bpy.context.view_layer.objects.active = hero_obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    return {
        "auto_heat_ok": auto_ok,
        "hand_verts_restored": hand_verts_restored,
        "head_verts_guarded": head_guarded,
        "fixed_unweighted": fixed_unweighted,
    }


def run_direct_rig(
    input_path: Path,
    output_glb: Path,
    gender: str = "male",
    race: str = "asian",
    height_m: float | None = None,
    target_tris: int = 45000,
    swap_hands: bool = True,
    partition_body: bool = False,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    clear_scene()
    target_h = float(height_m) if height_m is not None else (1.68 if gender == "female" else 1.82)

    # 1. Import & standardize Colab direct hero mesh (100% original likeness & textures!)
    hero_obj = _import_joined_mesh(input_path, "HeroBody")
    std_info = _standardize_character_mesh(hero_obj, target_h)

    # 2. Trace actual 3D joint positions on full-res mesh first (exact neck & wrist measurements!)
    joints = _measure_anatomical_joints(hero_obj, target_h, gender=gender)

    # 3. Decimate ONLY below neck (keeps head/face/eyes/bangs at 100% original Colab vertex & UV fidelity!)
    dec_info = _decimate_preserving_uvs(
        hero_obj,
        target_tris=target_tris,
        protect_above_z=float(joints["neck_01"].z) - 0.025,
    )

    # 3. Optional seamless wrist hand-swap (replaces ONLY fused hands with clean separated 5-finger hands!)
    finger_bones = None
    donor_weights = None
    hand_swap_info: dict[str, Any] = {"swapped": False}
    if swap_hands:
        donor_hands = _extract_donor_hands_and_finger_bones(gender=gender, race=race, height_m=target_h)
        finger_bones, donor_weights, swap_meta = _swap_hands_at_wrists(hero_obj, joints, donor_hands, gender=gender)
        hand_swap_info = {"swapped": True, **swap_meta}

    # 4. Build exact-pose 53-bone Godot humanoid armature & hybrid skinning
    rig = _build_53bone_armature(joints, finger_bones)
    skin_info = _hybrid_skin_hero(rig, hero_obj, joints, donor_weights)

    export_meshes: list[bpy.types.Object] = [hero_obj]
    partition_info: dict[str, Any] = {"partitioned": False}
    if partition_body:
        import rig_normalize

        export_meshes, partition_info = rig_normalize.partition_body_meshes(rig, [hero_obj])

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh_utils.export_selected_glb([rig, *export_meshes], output_glb)

    final_verts = sum(len(m.data.vertices) for m in export_meshes)
    final_tris = sum(max(len(p.vertices) - 2, 1) for m in export_meshes for p in m.data.polygons)
    return {
        "ok": True,
        "input": str(input_path),
        "output": str(output_glb),
        "gender": gender,
        "height_m": round(target_h, 4),
        "standardize": std_info,
        "decimate": dec_info,
        "hand_swap": hand_swap_info,
        "skinning": skin_info,
        "partition": partition_info,
        "submesh_names": [m.name for m in export_meshes],
        "bone_count": len(rig.data.bones),
        "final_verts": final_verts,
        "final_tris": final_tris,
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Direct preserve-likeness character rigger + seamless wrist 5-finger hand swap")
    parser.add_argument("--input", required=True, help="High-quality AI character .glb/.fbx/.obj")
    parser.add_argument("--output", required=True, help="Output rigged Godot-ready .glb")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="asian")
    parser.add_argument("--height", type=float)
    parser.add_argument("--target-tris", type=int, default=45000, help="UV-preserving decimation target (0 disables)")
    parser.add_argument("--no-swap-hands", action="store_true", help="Keep original hands without wrist 5-finger hand swap")
    parser.add_argument("--partition-body", action="store_true", help="Partition rigged body into 8 seamless semantic submeshes")
    parser.add_argument("--save-blend", help="Optional .blend handoff path")
    args = parser.parse_args(argv)

    res = run_direct_rig(
        input_path=Path(args.input).resolve(),
        output_glb=Path(args.output).resolve(),
        gender=args.gender,
        race=args.race,
        height_m=args.height,
        target_tris=args.target_tris,
        swap_hands=not args.no_swap_hands,
        partition_body=bool(args.partition_body),
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
    )
    print("DIRECT_RIG_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
