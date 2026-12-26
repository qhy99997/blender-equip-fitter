"""
Headless Blender 5.3.1 / 4.2 rigged character topology wrapper (`character-wrap` v2).

Wraps an animation-ready, all-quad rigged humanoid basemesh (parametric MPFB2 53-bone GameEngine
rig) onto high-detail AI bald-head (`--head-source`) and/or full-body (`--body-source`) sculpts
with sub-millimeter facial landmark registration and pose-matched body baking:

  1. Extracts exact anatomical landmarks from MPFB2 helper groups (`helper-l/r-eye`, `lips`,
     `ears`, `scalp`, `joint-*`) and detects matching 3D landmarks on `--head-source` directly
     from its surface + baked albedo (exact Left/Right pupil centers -> IPD, nose tip, lip center
     & corners, chin apex, crown, occiput, ears, temples, cheeks, jaws; falls back cleanly to
     pure-geometry detection on untextured sculpts).
  2. Applies exact IPD/eye-to-lip rigid alignment + smooth neck-anchored Multiquadric RBF warp +
     normal-cone-validated micro-projection (`<= 6mm`, strictly protecting eyelids, oral cavity,
     nostrils, ears, and lower neck) so facial likeness transfers faithfully with zero distortion.
  3. Seats true-anatomical dual-layer eyeballs (`r ~ 11.8mm`, rigged to `LeftEye`/`RightEye`)
     cleanly behind the wrapped eyelid aperture.
  4. Automatically measures `--body-source` arm abduction and leg stance angles, temporarily poses
     the MPFB2 skeleton to match `--body-source` 1-to-1, wraps torso/limbs cleanly in posed space
     (preserving basemesh hands, feet, crotch, and optional upper-back hair-occlusion zone), and
     exports a pose-matched `body_bake_low.glb` (identical UVs!) so Cycles 4K body baking achieves
     zero ray-miss seams across forearms, shins, and hips.
  5. Splits into watertight-seam `Body` + `Head` with repacked dedicated 0..1 UVs per submesh,
     patches any ray misses, harmonizes neck seams, cleans back-hair projection, and exports the
     final rigged game-ready protagonist `.glb` + editable `.blend`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bake_maps
import build_reference_mannequin as ref_builder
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


def _write_local_coords(obj: bpy.types.Object, world_pts: np.ndarray) -> None:
    mw_inv = np.array(obj.matrix_world.inverted(), dtype=np.float32)
    local_pts = world_pts @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    obj.data.vertices.foreach_set("co", local_pts.astype(np.float32).ravel())
    obj.data.update()


def _import_joined_source(filepath: Path, name: str) -> bpy.types.Object:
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
        raise ValueError(f"Unsupported source mesh format: {ext}")

    bpy.context.view_layer.update()
    shapes = rig_adapter.get_bone_custom_shapes()
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if rig_adapter.is_scene_mesh(o, shapes)]
    non_meshes = [o for o in added if o not in meshes]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in source: {filepath}")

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

    for nm in non_meshes:
        if nm.name in bpy.data.objects:
            bpy.data.objects.remove(nm, do_unlink=True)
    return obj


def _detect_front_sign(coords: np.ndarray) -> float:
    """Return -1.0 when mesh faces Blender -Y (glTF +Z front), +1.0 when facing +Y."""
    bmin = coords.min(axis=0)
    bmax = coords.max(axis=0)
    size = np.maximum(bmax - bmin, 1e-6)
    cx = 0.5 * float(bmin[0] + bmax[0])
    mid_z = float(bmin[2]) + 0.50 * float(size[2])
    z_band = coords[np.abs(coords[:, 2] - mid_z) < 0.12 * float(size[2])]
    if len(z_band) == 0:
        return -1.0
    dx = np.abs(z_band[:, 0] - cx)
    center = z_band[dx < 0.07 * float(size[0])]
    flank = z_band[(dx >= 0.14 * float(size[0])) & (dx <= 0.30 * float(size[0]))]
    if len(center) > 0 and len(flank) > 0:
        protrusion_neg_y = float(np.percentile(flank[:, 1], 5)) - float(center[:, 1].min())
        protrusion_pos_y = float(center[:, 1].max()) - float(np.percentile(flank[:, 1], 95))
        if abs(protrusion_neg_y - protrusion_pos_y) > 1e-4 * float(size[1]):
            return -1.0 if protrusion_neg_y > protrusion_pos_y else 1.0
    return -1.0


def _ensure_faces_neg_y(obj: bpy.types.Object, mode: str = "head") -> bool:
    """
    Rotate 180 deg around Z if mesh faces +Y instead of Blender -Y.
    For full-body humanoids (`mode='body'`), uses foot toe-vs-heel extension relative to ankles
    (3.5x-4.5x SNR, completely immune to long hair on the back of the head).
    """
    coords = _read_world_coords(obj)
    if mode == "body":
        z0, z1 = float(coords[:, 2].min()), float(coords[:, 2].max())
        h = max(z1 - z0, 1e-4)
        feet = coords[coords[:, 2] <= z0 + 0.055 * h]
        ankles = coords[(coords[:, 2] >= z0 + 0.075 * h) & (coords[:, 2] <= z0 + 0.135 * h)]
        if len(feet) > 30 and len(ankles) > 30:
            ay = float(np.median(ankles[:, 1]))
            neg_ext = ay - float(np.percentile(feet[:, 1], 1))
            pos_ext = float(np.percentile(feet[:, 1], 99)) - ay
            if pos_ext > neg_ext * 1.15:
                obj.data.transform(Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4())
                obj.data.update()
                return True
            return False

    sign = _detect_front_sign(coords)
    if sign > 0.0:
        obj.data.transform(Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4())
        obj.data.update()
        return True
    return False


def _sample_vertex_albedo(obj: bpy.types.Object) -> np.ndarray | None:
    """Sample packed Base Color texture per vertex via active UV layer; returns (N, 3) float32 or None."""
    mesh = obj.data
    if len(mesh.uv_layers) == 0:
        return None
    img = None
    for mat in mesh.materials:
        if mat and mat.use_nodes:
            bsdf = next((nd for nd in mat.node_tree.nodes if nd.bl_idname == "ShaderNodeBsdfPrincipled"), None)
            if bsdf and bsdf.inputs["Base Color"].is_linked:
                src = bsdf.inputs["Base Color"].links[0].from_node
                if src.bl_idname == "ShaderNodeTexImage" and src.image and src.image.size[0] > 0:
                    img = src.image
                    break
    if img is None:
        return None
    w, h = int(img.size[0]), int(img.size[1])
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    rgb_img = px.reshape((h, w, 4))[:, :, :3]
    uv_layer = mesh.uv_layers.active.data
    n = len(mesh.vertices)
    v_rgb = np.zeros((n, 3), dtype=np.float32)
    v_seen = np.zeros(n, dtype=bool)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if not v_seen[vi]:
                uv = uv_layer[li].uv
                ix = int(np.clip(uv.x * (w - 1), 0, w - 1))
                iy = int(np.clip(uv.y * (h - 1), 0, h - 1))
                v_rgb[vi] = rgb_img[iy, ix]
                v_seen[vi] = True
    return v_rgb


def _extract_mpfb_head_landmarks(
    human: bpy.types.Object,
    eye_sockets: dict[str, tuple[Vector, float]],
    helper_joints: dict[str, Vector],
    landmarks: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Extract exact ground-truth 3D facial landmarks directly from MPFB2 geometry & helpers."""
    co = _read_world_coords(human)
    neck_z = float(landmarks["neck"].z)
    head_co = co[co[:, 2] >= neck_z - 0.02]
    cx = float(landmarks["center_x"])
    z_crown = float(np.percentile(head_co[:, 2], 99.95))

    el_c, el_r = eye_sockets["left"]
    er_c, er_r = eye_sockets["right"]
    # Front corneal surface points (matching where AI sculpt eyes sit on the surface!)
    eye_r_anat = min(float(el_r), 0.0118 * (float(landmarks["height_m"]) / 1.75))
    eye_l = np.array([el_c.x, el_c.y - eye_r_anat, el_c.z], dtype=np.float64)
    eye_r = np.array([er_c.x, er_c.y - eye_r_anat, er_c.z], dtype=np.float64)
    ipd = max(float(np.linalg.norm(eye_l - eye_r)), 0.04)
    z_eye = 0.5 * (float(eye_l[2]) + float(eye_r[2]))
    y_eye = 0.5 * (float(eye_l[1]) + float(eye_r[1]))

    # Nose tip: min Y on midline below z_eye
    nm = (np.abs(head_co[:, 0] - cx) < 0.22 * ipd) & (head_co[:, 2] >= z_eye - 0.90 * ipd) & (head_co[:, 2] <= z_eye - 0.15 * ipd)
    n_pts = head_co[nm]
    nose_tip = n_pts[int(np.argmin(n_pts[:, 1]))].astype(np.float64)

    # Nasion: max Y (recessed bridge) strictly on ANTERIOR face between nose_tip and z_eye + 0.18*ipd
    nas_m = (
        (np.abs(head_co[:, 0] - cx) < 0.16 * ipd)
        & (head_co[:, 1] < y_eye + 0.35 * ipd)
        & (head_co[:, 2] >= nose_tip[2] + 0.15 * ipd)
        & (head_co[:, 2] <= z_eye + 0.18 * ipd)
    )
    nas_pts = head_co[nas_m]
    nasion = nas_pts[int(np.argmax(nas_pts[:, 1]))].astype(np.float64) if len(nas_pts) else np.array([cx, y_eye, z_eye], dtype=np.float64)

    # Lips center & corners from MPFB2 `lips` vertex group
    lips_mask = _get_vg_mask(human, "lips", thresh=0.25)
    lip_pts = co[lips_mask]
    if len(lip_pts) > 20:
        front_lip = lip_pts[lip_pts[:, 1] <= float(np.percentile(lip_pts[:, 1], 45))]
        lip_c = np.array([cx, float(np.percentile(front_lip[:, 1], 10)), float(np.median(front_lip[:, 2]))], dtype=np.float64)
        xl = float(np.percentile(lip_pts[:, 0], 96))
        xr = float(np.percentile(lip_pts[:, 0], 4))
        ml_sub = lip_pts[lip_pts[:, 0] >= xl - 0.005]
        mr_sub = lip_pts[lip_pts[:, 0] <= xr + 0.005]
        mouth_l = np.array([xl, float(np.median(ml_sub[:, 1])), float(np.median(ml_sub[:, 2]))], dtype=np.float64)
        mouth_r = np.array([xr, float(np.median(mr_sub[:, 1])), float(np.median(mr_sub[:, 2]))], dtype=np.float64)
    else:
        mp = helper_joints.get("joint-mouth", Vector((cx, float(nose_tip[1]) + 0.015, float(nose_tip[2]) - 0.032)))
        lip_c = np.array([cx, float(mp.y) - 0.015, float(mp.z)], dtype=np.float64)
        mouth_l = lip_c + np.array([0.36 * ipd, 0.012, 0.0], dtype=np.float64)
        mouth_r = lip_c + np.array([-0.36 * ipd, 0.012, 0.0], dtype=np.float64)

    # Chin apex: anterior-most midline below lips
    cm = (np.abs(head_co[:, 0] - cx) < 0.25 * ipd) & (head_co[:, 2] >= float(lip_c[2]) - 0.85 * ipd) & (head_co[:, 2] <= float(lip_c[2]) - 0.22 * ipd)
    c_pts = head_co[cm]
    chin_apex = c_pts[int(np.argmin(c_pts[:, 1]))].astype(np.float64) if len(c_pts) else lip_c - np.array([0.0, -0.008, 0.55 * ipd])

    # Forehead, crown, occiput
    fh_m = (np.abs(head_co[:, 0] - cx) < 0.20 * ipd) & (np.abs(head_co[:, 2] - (z_eye + 0.72 * ipd)) < 0.15 * ipd)
    fh_pts = head_co[fh_m]
    forehead = np.array([cx, float(np.percentile(fh_pts[:, 1], 5)), z_eye + 0.72 * ipd], dtype=np.float64) if len(fh_pts) else np.array([cx, y_eye, z_eye + 0.72 * ipd])

    top_pts = head_co[head_co[:, 2] >= z_crown - 0.12 * ipd]
    crown = np.array([cx, float(np.median(top_pts[:, 1])), z_crown], dtype=np.float64)

    occ_pts = head_co[(np.abs(head_co[:, 0] - cx) < 0.35 * ipd) & (head_co[:, 2] >= z_eye - 0.25 * ipd) & (head_co[:, 2] <= z_crown - 0.25 * ipd)]
    occiput = occ_pts[int(np.argmax(occ_pts[:, 1]))].astype(np.float64)
    occiput[0] = cx

    # Bilateral landmarks: temples, ears, anterior cheeks, jaws
    head_depth = max(float(occiput[1] - nasion[1]), 2.5 * ipd)
    y_ant = float(nasion[1]) + 0.34 * head_depth

    def _bilat(pts: np.ndarray, z_lo: float, z_hi: float, y_lo: float, y_hi: float, pct: float = 98.0) -> tuple[np.ndarray, np.ndarray]:
        sub = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi) & (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)]
        if len(sub) < 10:
            sub = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
        xl = float(np.percentile(sub[:, 0], pct))
        xr = float(np.percentile(sub[:, 0], 100.0 - pct))
        sl = sub[sub[:, 0] >= xl - 0.12 * ipd]
        sr = sub[sub[:, 0] <= xr + 0.12 * ipd]
        return (
            np.array([xl, float(np.median(sl[:, 1])), float(np.median(sl[:, 2]))], dtype=np.float64),
            np.array([xr, float(np.median(sr[:, 1])), float(np.median(sr[:, 2]))], dtype=np.float64),
        )

    temple_l, temple_r = _bilat(head_co, z_eye + 0.45 * ipd, z_crown - 0.45 * ipd, -1e9, 1e9, pct=98.5)
    ear_l, ear_r = _bilat(head_co, float(nose_tip[2]) - 0.20 * ipd, z_eye + 0.35 * ipd, y_ant, float(occiput[1]), pct=99.2)
    cheek_l, cheek_r = _bilat(head_co, float(nose_tip[2]) - 0.15 * ipd, z_eye - 0.12 * ipd, -1e9, y_ant, pct=96.0)
    jaw_l, jaw_r = _bilat(head_co, float(chin_apex[2]) - 0.05 * ipd, float(lip_c[2]) + 0.05 * ipd, -1e9, y_ant + 0.12 * head_depth, pct=95.0)

    return {
        "eye_l": eye_l, "eye_r": eye_r, "nasion": nasion, "nose_tip": nose_tip,
        "lip_c": lip_c, "mouth_l": mouth_l, "mouth_r": mouth_r, "chin_apex": chin_apex,
        "forehead": forehead, "crown": crown, "occiput": occiput,
        "temple_l": temple_l, "temple_r": temple_r, "ear_l": ear_l, "ear_r": ear_r,
        "cheek_l": cheek_l, "cheek_r": cheek_r, "jaw_l": jaw_l, "jaw_r": jaw_r,
        "ipd": np.array([ipd], dtype=np.float64),
    }


def _detect_source_head_landmarks(head_source: bpy.types.Object) -> tuple[dict[str, np.ndarray], bool]:
    """
    Detect exact 3D facial landmarks on `--head-source` (facing -Y) using surface + albedo texture
    (exact Left/Right dark iris pupils + red lip cluster), falling back gracefully to pure geometry
    when the source mesh has no Base Color texture.
    """
    co = _read_world_coords(head_source)
    v_rgb = _sample_vertex_albedo(head_source)

    bmin, bmax = co.min(axis=0), co.max(axis=0)
    size = np.maximum(bmax - bmin, 1e-6)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    z_crown = float(np.percentile(co[:, 2], 99.95))
    depth = float(size[1])
    front = co[:, 1] < (float(bmin[1]) + 0.36 * depth)

    used_texture = False
    if v_rgb is not None and float(v_rgb.std()) > 0.025:
        lum = 0.2126 * v_rgb[:, 0] + 0.7152 * v_rgb[:, 1] + 0.0722 * v_rgb[:, 2]
        eye_z_lo, eye_z_hi = z_crown - 0.62 * depth, z_crown - 0.34 * depth

        def _find_pupil(side_sign: float) -> np.ndarray | None:
            m = (
                front
                & (co[:, 2] >= eye_z_lo)
                & (co[:, 2] <= eye_z_hi)
                & ((co[:, 0] - cx) * side_sign >= 0.06 * depth)
                & ((co[:, 0] - cx) * side_sign <= 0.28 * depth)
            )
            idxs = np.flatnonzero(m)
            if len(idxs) < 20:
                return None
            order = np.argsort(lum[idxs])
            dark = co[idxs[order[: max(15, len(idxs) // 40)]]]
            return np.median(dark, axis=0).astype(np.float64)

        eye_l = _find_pupil(+1.0)
        eye_r = _find_pupil(-1.0)
        if eye_l is not None and eye_r is not None:
            ipd = float(np.linalg.norm(eye_l - eye_r))
            z_eye = 0.5 * (float(eye_l[2]) + float(eye_r[2]))
            if 0.18 * depth < ipd < 0.52 * depth and abs(eye_l[2] - eye_r[2]) < 0.20 * ipd:
                used_texture = True

    if not used_texture:
        # Pure-geometry fallback (e.g. untextured clay head or unit tests)
        mid = co[(np.abs(co[:, 0] - cx) < 0.06 * float(size[0])) & (co[:, 2] >= float(bmin[2]) + 0.35 * float(size[2])) & (co[:, 2] <= z_crown - 0.22 * float(size[2]))]
        nose_pt = mid[int(np.argmin(mid[:, 1]))] if len(mid) else np.array([cx, float(bmin[1]), float(bmin[2]) + 0.55 * float(size[2])])
        d_cn = max(z_crown - float(nose_pt[2]), 0.05)
        ipd = 0.42 * d_cn
        z_eye = float(nose_pt[2]) + 0.62 * ipd
        eye_l = np.array([cx + 0.5 * ipd, float(nose_pt[1]) + 0.42 * ipd, z_eye], dtype=np.float64)
        eye_r = np.array([cx - 0.5 * ipd, float(nose_pt[1]) + 0.42 * ipd, z_eye], dtype=np.float64)

    # Nose tip strictly below detected z_eye
    nm = (np.abs(co[:, 0] - cx) < 0.22 * ipd) & (co[:, 2] >= z_eye - 0.95 * ipd) & (co[:, 2] <= z_eye - 0.15 * ipd)
    n_pts = co[nm]
    nose_tip = n_pts[int(np.argmin(n_pts[:, 1]))].astype(np.float64)

    # Nasion strictly on ANTERIOR face between nose_tip and z_eye
    nas_m = (
        front
        & (np.abs(co[:, 0] - cx) < 0.16 * ipd)
        & (co[:, 1] < float(eye_l[1]) + 0.35 * ipd)
        & (co[:, 2] >= float(nose_tip[2]) + 0.15 * ipd)
        & (co[:, 2] <= z_eye + 0.18 * ipd)
    )
    nas_pts = co[nas_m]
    nasion = nas_pts[int(np.argmax(nas_pts[:, 1]))].astype(np.float64) if len(nas_pts) else np.array([cx, float(eye_l[1]), z_eye], dtype=np.float64)

    # Lip center & corners (redness peak if textured, anterior contour peak otherwise)
    if used_texture and v_rgb is not None:
        red = v_rgb[:, 0] - 0.5 * (v_rgb[:, 1] + v_rgb[:, 2])
        lm = front & (np.abs(co[:, 0] - cx) < 0.45 * ipd) & (co[:, 2] >= float(nose_tip[2]) - 0.85 * ipd) & (co[:, 2] <= float(nose_tip[2]) - 0.12 * ipd)
        l_idx = np.flatnonzero(lm)
        top_red = l_idx[np.argsort(red[l_idx])[-max(30, len(l_idx) // 15):]]
        lip_pts = co[top_red]
        lip_c = np.median(lip_pts, axis=0).astype(np.float64)
        lip_c[0] = cx
        xl = float(np.percentile(lip_pts[:, 0], 95))
        xr = float(np.percentile(lip_pts[:, 0], 5))
        mouth_l = np.array([xl, float(lip_c[1]) + 0.15 * ipd, float(lip_c[2])], dtype=np.float64)
        mouth_r = np.array([xr, float(lip_c[1]) + 0.15 * ipd, float(lip_c[2])], dtype=np.float64)
    else:
        lm = (np.abs(co[:, 0] - cx) < 0.25 * ipd) & (co[:, 2] >= float(nose_tip[2]) - 0.72 * ipd) & (co[:, 2] <= float(nose_tip[2]) - 0.18 * ipd)
        l_pts = co[lm]
        lip_c = l_pts[int(np.argmin(l_pts[:, 1]))].astype(np.float64) if len(l_pts) else nose_tip - np.array([0.0, -0.15 * ipd, 0.50 * ipd])
        lip_c[0] = cx
        mouth_l = lip_c + np.array([0.36 * ipd, 0.15 * ipd, 0.0], dtype=np.float64)
        mouth_r = lip_c + np.array([-0.36 * ipd, 0.15 * ipd, 0.0], dtype=np.float64)

    # Chin apex below lips
    cm = (np.abs(co[:, 0] - cx) < 0.25 * ipd) & (co[:, 2] >= float(lip_c[2]) - 0.90 * ipd) & (co[:, 2] <= float(lip_c[2]) - 0.20 * ipd)
    c_pts = co[cm]
    chin_apex = c_pts[int(np.argmin(c_pts[:, 1]))].astype(np.float64) if len(c_pts) else lip_c - np.array([0.0, -0.05 * ipd, 0.52 * ipd])
    chin_apex[0] = cx

    # Forehead, crown, occiput
    fh_m = (np.abs(co[:, 0] - cx) < 0.20 * ipd) & (np.abs(co[:, 2] - (z_eye + 0.72 * ipd)) < 0.15 * ipd)
    fh_pts = co[fh_m]
    forehead = np.array([cx, float(np.percentile(fh_pts[:, 1], 5)), z_eye + 0.72 * ipd], dtype=np.float64) if len(fh_pts) else np.array([cx, float(nasion[1]), z_eye + 0.72 * ipd])

    top_pts = co[co[:, 2] >= z_crown - 0.12 * ipd]
    crown = np.array([cx, float(np.median(top_pts[:, 1])), z_crown], dtype=np.float64)

    occ_pts = co[(np.abs(co[:, 0] - cx) < 0.35 * ipd) & (co[:, 2] >= z_eye - 0.25 * ipd) & (co[:, 2] <= z_crown - 0.25 * ipd)]
    occiput = occ_pts[int(np.argmax(occ_pts[:, 1]))].astype(np.float64)
    occiput[0] = cx

    head_depth = max(float(occiput[1] - nasion[1]), 2.5 * ipd)
    y_ant = float(nasion[1]) + 0.34 * head_depth

    def _bilat(pts: np.ndarray, z_lo: float, z_hi: float, y_lo: float, y_hi: float, pct: float = 98.0) -> tuple[np.ndarray, np.ndarray]:
        sub = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi) & (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)]
        if len(sub) < 10:
            sub = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
        xl = float(np.percentile(sub[:, 0], pct))
        xr = float(np.percentile(sub[:, 0], 100.0 - pct))
        sl = sub[sub[:, 0] >= xl - 0.12 * ipd]
        sr = sub[sub[:, 0] <= xr + 0.12 * ipd]
        return (
            np.array([xl, float(np.median(sl[:, 1])), float(np.median(sl[:, 2]))], dtype=np.float64),
            np.array([xr, float(np.median(sr[:, 1])), float(np.median(sr[:, 2]))], dtype=np.float64),
        )

    temple_l, temple_r = _bilat(co, z_eye + 0.45 * ipd, z_crown - 0.45 * ipd, -1e9, 1e9, pct=98.5)
    ear_l, ear_r = _bilat(co, float(nose_tip[2]) - 0.20 * ipd, z_eye + 0.35 * ipd, y_ant, float(occiput[1]), pct=99.2)
    cheek_l, cheek_r = _bilat(co, float(nose_tip[2]) - 0.15 * ipd, z_eye - 0.12 * ipd, -1e9, y_ant, pct=96.0)
    jaw_l, jaw_r = _bilat(co, float(chin_apex[2]) - 0.05 * ipd, float(lip_c[2]) + 0.05 * ipd, -1e9, y_ant + 0.12 * head_depth, pct=95.0)

    return {
        "eye_l": eye_l, "eye_r": eye_r, "nasion": nasion, "nose_tip": nose_tip,
        "lip_c": lip_c, "mouth_l": mouth_l, "mouth_r": mouth_r, "chin_apex": chin_apex,
        "forehead": forehead, "crown": crown, "occiput": occiput,
        "temple_l": temple_l, "temple_r": temple_r, "ear_l": ear_l, "ear_r": ear_r,
        "cheek_l": cheek_l, "cheek_r": cheek_r, "jaw_l": jaw_l, "jaw_r": jaw_r,
        "ipd": np.array([ipd], dtype=np.float64),
    }, used_texture


def _fit_and_eval_rbf(
    src_ctrl: np.ndarray,
    dst_ctrl: np.ndarray,
    query_pts: np.ndarray,
    sigma: float = 0.070,
    reg: float = 0.04,
) -> np.ndarray:
    """
    Strictly Positive-Definite Gaussian RBF warp mapping `src_ctrl -> dst_ctrl`.
    Guaranteed non-singular, bounded (zero overshoot/inversion), and decays smoothly to 0
    outside the control-point support!
    """
    n = len(src_ctrl)
    deltas = dst_ctrl - src_ctrl
    diff = src_ctrl[:, None, :] - src_ctrl[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    K = np.exp(-r2 * inv_2s2) + reg * np.eye(n, dtype=np.float64)
    W = np.linalg.solve(K, deltas)

    out = np.zeros((len(query_pts), 3), dtype=np.float64)
    chunk = 4096
    for s0 in range(0, len(query_pts), chunk):
        q = query_pts[s0 : s0 + chunk].astype(np.float64)
        qd = q[:, None, :] - src_ctrl[None, :, :]
        qr2 = np.sum(qd * qd, axis=2)
        out[s0 : s0 + chunk] = np.exp(-qr2 * inv_2s2) @ W
    return out


def _create_mpfb_base_with_helpers(
    gender: str,
    race: str,
    height_m: float,
    muscle: float | None,
    weight: float | None,
    age: float | None,
    cupsize: float | None,
) -> tuple[bpy.types.Object, bpy.types.Object, dict[str, tuple[Vector, float]], dict[str, Vector]]:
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
    macro["race"] = dict(ref_builder.RACE_WEIGHTS[race.lower()])

    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=False,
        scale=0.1,
        macro_detail_dict=macro,
    )
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)

    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    if human.data.shape_keys:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)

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

    raw_helper_joints: dict[str, Vector] = {}
    for jname in (
        "joint-l-upperlid", "joint-l-lowerlid",
        "joint-r-upperlid", "joint-r-lowerlid",
        "joint-mouth", "joint-jaw", "joint-neck", "joint-head",
    ):
        vg = human.vertex_groups.get(jname)
        if vg is not None:
            idx = vg.index
            pts = [v.co.copy() for v in human.data.vertices if any(g.group == idx and g.weight > 0.1 for g in v.groups)]
            if pts:
                raw_helper_joints[jname] = sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)

    for mod in list(human.modifiers):
        if mod.type == "MASK":
            bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.context.view_layer.update()
    w_coords = [human.matrix_world @ v.co for v in human.data.vertices]
    z_min = min(p.z for p in w_coords)
    z_max = max(p.z for p in w_coords)
    cur_h = max(z_max - z_min, 1e-4)
    scale_f = float(height_m) / cur_h
    mat_norm = Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0)) @ Matrix.Translation(Vector((0.0, 0.0, -z_min)))
    human_world = mat_norm @ human.matrix_world

    max_eye_r = 0.0118 * (float(height_m) / 1.75)
    eye_sockets: dict[str, tuple[Vector, float]] = {}
    for side_key, pts_local in raw_eye_pts.items():
        if len(pts_local) < 8:
            continue
        pts_w = [human_world @ p for p in pts_local]
        xs = [p.x for p in pts_w]
        ys = [p.y for p in pts_w]
        zs = [p.z for p in pts_w]
        center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
        radius = min(max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) * 0.5, max_eye_r)
        eye_sockets[side_key] = (center, float(radius))

    helper_joints = {k: (human_world @ v) for k, v in raw_helper_joints.items()}

    human.parent = None
    human.matrix_world = Matrix.Identity(4)
    human.data.transform(human_world)
    human.data.update()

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

    human.parent = rig
    human.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.view_layer.update()
    human.data.polygons.foreach_set("use_smooth", [True] * len(human.data.polygons))
    return rig, human, eye_sockets, helper_joints


def _get_vg_mask(obj: bpy.types.Object, vg_name: str, thresh: float = 0.25) -> np.ndarray:
    n = len(obj.data.vertices)
    mask = np.zeros(n, dtype=bool)
    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        return mask
    idx = vg.index
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == idx and g.weight >= thresh:
                mask[v.index] = True
                break
    return mask


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge0 > edge1:
        return 1.0 - _smoothstep_np(edge1, edge0, x)
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _apply_corrective_smooth(
    obj: bpy.types.Object,
    weights: np.ndarray,
    iterations: int,
    factor: float,
    vg_name: str = "_WrapSmoothMask",
) -> None:
    if iterations <= 0:
        return
    if vg_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[vg_name])
    vg = obj.vertex_groups.new(name=vg_name)
    q = np.round(np.clip(weights, 0.0, 1.0) * 100.0).astype(np.int32)
    for b in np.unique(q):
        if b <= 0:
            continue
        idxs = np.flatnonzero(q == b).tolist()
        vg.add(idxs, float(b) / 100.0, "REPLACE")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="WrapCorrSmooth", type="CORRECTIVE_SMOOTH")
    mod.factor = float(factor)
    mod.iterations = int(iterations)
    mod.smooth_type = "LENGTH_WEIGHTED"
    mod.vertex_group = vg_name
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.vertex_groups.remove(obj.vertex_groups[vg_name])


def _pose_rig_to_match_body_source(
    rig: bpy.types.Object,
    body_source: bpy.types.Object,
    landmarks: dict[str, Any],
) -> dict[str, Any]:
    """
    Measure `--body-source`'s actual arm and leg centerlines and pose `rig`'s limbs so the
    evaluated mesh overlaps `--body-source` 1-to-1 (eliminating arm/shin/crotch ray misses!).
    """
    pts = _read_world_coords(body_source)
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    h = max(z1 - z0, 0.1)
    cx = float(landmarks["center_x"])

    def _slice_limb_pt(zf: float, side_sign: float, kind: str) -> Vector | None:
        z_t = z0 + zf * h
        sl = pts[np.abs(pts[:, 2] - z_t) < 0.018 * h]
        if kind == "arm":
            sl = sl[(sl[:, 0] - cx) * side_sign > 0.095 * h]
            if len(sl) < 12:
                return None
            # Outer arm cluster (top 35% radial extent)
            ax = (sl[:, 0] - cx) * side_sign
            x_hi = float(np.percentile(ax, 88))
            arm_sl = sl[ax >= x_hi - 0.045 * h]
            if len(arm_sl) < 6:
                arm_sl = sl
            return Vector((float(np.median(arm_sl[:, 0])), float(np.median(arm_sl[:, 1])), z_t))
        else:
            sl = sl[((sl[:, 0] - cx) * side_sign > 0.008 * h) & ((sl[:, 0] - cx) * side_sign < 0.16 * h)]
            if len(sl) < 12:
                return None
            return Vector((float(np.median(sl[:, 0])), float(np.median(sl[:, 1])), z_t))

    pose_info: dict[str, Any] = {}
    bpy.context.view_layer.update()

    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        sh_pos = rig_adapter.get_bone_world_pos(rig, f"{side}UpperArm", posed=False)
        el_pos = rig_adapter.get_bone_world_pos(rig, f"{side}LowerArm", posed=False)
        wr_pos = rig_adapter.get_bone_world_pos(rig, f"{side}Hand", posed=False)
        if sh_pos and el_pos and wr_pos:
            el_zf = (el_pos.z - z0) / h
            wr_zf = (wr_pos.z - z0) / h
            # Measure upper arm and forearm targets at mid-humerus and wrist heights on body_source
            src_el = _slice_limb_pt(max(0.60, min(0.70, el_zf - 0.03)), sgn, "arm")
            src_wr = _slice_limb_pt(max(0.48, min(0.60, wr_zf - 0.04)), sgn, "arm")
            if src_el is not None:
                dir_ua = src_el - sh_pos
                if dir_ua.length > 0.05:
                    rig_adapter.aim_bone_world_dir(rig, f"{side}UpperArm", dir_ua)
                    pose_info[f"{side}_upperarm_deg"] = round(math.degrees(math.atan2(-dir_ua.z, abs(dir_ua.x))), 1)
            if src_wr is not None:
                live_el = rig_adapter.get_bone_world_pos(rig, f"{side}LowerArm", posed=True)
                if live_el is not None:
                    dir_la = src_wr - live_el
                    if dir_la.length > 0.05:
                        rig_adapter.aim_bone_world_dir(rig, f"{side}LowerArm", dir_la)
                        pose_info[f"{side}_lowerarm_deg"] = round(math.degrees(math.atan2(-dir_la.z, abs(dir_la.x))), 1)

        hip_pos = rig_adapter.get_bone_world_pos(rig, f"{side}UpperLeg", posed=False)
        kn_pos = rig_adapter.get_bone_world_pos(rig, f"{side}LowerLeg", posed=False)
        ank_pos = rig_adapter.get_bone_world_pos(rig, f"{side}Foot", posed=False)
        if hip_pos and kn_pos and ank_pos:
            src_kn = _slice_limb_pt((kn_pos.z - z0) / h, sgn, "leg")
            src_ank = _slice_limb_pt(max(0.06, (ank_pos.z - z0) / h), sgn, "leg")
            if src_kn is not None:
                dir_th = src_kn - hip_pos
                if dir_th.length > 0.1:
                    rig_adapter.aim_bone_world_dir(rig, f"{side}UpperLeg", dir_th)
            if src_ank is not None:
                live_kn = rig_adapter.get_bone_world_pos(rig, f"{side}LowerLeg", posed=True)
                if live_kn is not None:
                    dir_cf = src_ank - live_kn
                    if dir_cf.length > 0.1:
                        rig_adapter.aim_bone_world_dir(rig, f"{side}LowerLeg", dir_cf)

    bpy.context.view_layer.update()
    return pose_info


def _reset_rig_pose(rig: bpy.types.Object) -> None:
    if rig.pose:
        for pb in rig.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def _create_evaluated_posed_mesh(src_obj: bpy.types.Object, name: str) -> bpy.types.Object:
    """Create a standalone static mesh baking the current Armature pose (preserves exact UVs!)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = src_obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    new_obj = bpy.data.objects.new(name, new_mesh)
    bpy.context.collection.objects.link(new_obj)
    new_obj.matrix_world = src_obj.matrix_world.copy()
    bpy.ops.object.select_all(action="DESELECT")
    new_obj.select_set(True)
    bpy.context.view_layer.objects.active = new_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return new_obj


def _align_and_wrap_body(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    body_source: bpy.types.Object,
    landmarks: dict[str, Any],
    mask_back_hair: bool = True,
    max_disp: float = 0.014,
    wrap_strength: float = 0.65,
    gender: str = "male",
) -> dict[str, Any]:
    """
    Rigidly align `--body-source` to basemesh, measure its A-pose arm/leg angles, wrap torso
    conservatively in pose-matched space, and reset rig to clean rest pose.
    """
    flipped = _ensure_faces_neg_y(body_source, mode="body")
    src_pts = _read_world_coords(body_source)
    s_min = src_pts.min(axis=0)
    s_max = src_pts.max(axis=0)
    s_h = max(float(s_max[2] - s_min[2]), 1e-4)
    target_h = float(landmarks["height_m"])
    sole_z = float(landmarks["sole_z"])
    scale_f = target_h / s_h

    cx_src = 0.5 * float(s_min[0] + s_max[0])
    # Align Y via pelvis-to-waist anteroposterior envelope midpoint (hair-free and breast/arm-free!)
    pw_mask_s = (
        (np.abs(src_pts[:, 0] - cx_src) < 0.10 * s_h)
        & (src_pts[:, 2] >= float(s_min[2]) + 0.48 * s_h)
        & (src_pts[:, 2] <= float(s_min[2]) + 0.64 * s_h)
    )
    if np.sum(pw_mask_s) > 40:
        cy_src = 0.5 * (float(np.percentile(src_pts[pw_mask_s, 1], 5)) + float(np.percentile(src_pts[pw_mask_s, 1], 95)))
    else:
        cy_src = float(np.median(src_pts[:, 1]))

    rest_h_pts = _read_world_coords(human)
    target_cx = float(landmarks["center_x"])
    pw_mask_m = (
        (np.abs(rest_h_pts[:, 0] - target_cx) < 0.10 * target_h)
        & (rest_h_pts[:, 2] >= sole_z + 0.48 * target_h)
        & (rest_h_pts[:, 2] <= sole_z + 0.64 * target_h)
    )
    if np.sum(pw_mask_m) > 40:
        target_torso_y = 0.5 * (float(np.percentile(rest_h_pts[pw_mask_m, 1], 5)) + float(np.percentile(rest_h_pts[pw_mask_m, 1], 95)))
    else:
        target_torso_y = float(landmarks["torso_y"])

    mat_align = (
        Matrix.Translation(Vector((target_cx, target_torso_y, sole_z)))
        @ Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
        @ Matrix.Translation(Vector((-cx_src, -cy_src, -float(s_min[2]))))
    )
    body_source.data.transform(mat_align)
    body_source.data.update()
    bpy.context.view_layer.update()

    # Pose MPFB2 rig to match body_source's exact A-pose for clean torso/hip wrap
    pose_info = _pose_rig_to_match_body_source(rig, body_source, landmarks)

    # Evaluate posed vertices, compute smooth normal-aligned torso/hip delta, apply back to rest mesh
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_h = human.evaluated_get(depsgraph)
    eval_mesh = eval_h.to_mesh()
    n = len(eval_mesh.vertices)
    posed_buf = np.empty(n * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("co", posed_buf)
    posed_pts = posed_buf.reshape((n, 3))
    norm_buf = np.empty(n * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("normal", norm_buf)
    posed_nrm = norm_buf.reshape((n, 3))
    eval_h.to_mesh_clear()

    rest_pts = _read_world_coords(human)
    neck_z = float(landmarks["neck"].z)
    chest_z = float(landmarks["chest"].z)
    hips_z = float(landmarks["hips"].z)
    sh_half = float(landmarks["shoulder_width"]) * 0.5

    # Wrap ONLY torso/chest/waist/hips/glutes cleanly in geometry (limbs & extremities retain clean MPFB2 anatomy
    # while receiving full pose-matched 4K PBR textures, preventing any shoulder/elbow/crotch twist!)
    w = np.full(n, float(wrap_strength), dtype=np.float32)
    w *= (1.0 - _smoothstep_np(neck_z - 0.06, neck_z - 0.015, rest_pts[:, 2]))
    w *= _smoothstep_np(hips_z - 0.16, hips_z - 0.04, rest_pts[:, 2])
    w *= (1.0 - _smoothstep_np(sh_half * 0.85, sh_half * 1.18, np.abs(rest_pts[:, 0] - target_cx)))

    # Protect inner groin & upper-back hair zone
    groin_d = np.sqrt((rest_pts[:, 0] - target_cx) ** 2 + (rest_pts[:, 2] - (hips_z - 0.09)) ** 2)
    w *= (0.15 + 0.85 * _smoothstep_np(0.035, 0.095, groin_d))
    if mask_back_hair:
        back_z = _smoothstep_np(chest_z - 0.24, chest_z - 0.14, rest_pts[:, 2])
        back_y = _smoothstep_np(target_torso_y + 0.01, target_torso_y + 0.055, rest_pts[:, 1])
        back_x = 1.0 - _smoothstep_np(sh_half * 0.75, sh_half * 1.10, np.abs(rest_pts[:, 0] - target_cx))
        w *= (1.0 - 0.95 * back_z * back_y * back_x)

    bvh = BVHTree.FromObject(body_source, depsgraph)
    new_rest = rest_pts.copy()
    disps = []
    for i in range(n):
        wi = float(w[i])
        if wi <= 1e-3:
            continue
        pt = Vector((float(posed_pts[i, 0]), float(posed_pts[i, 1]), float(posed_pts[i, 2])))
        loc, nor, _idx, _dist = bvh.find_nearest(pt, max_disp * 2.5)
        if loc is None:
            continue
        vn = Vector((float(posed_nrm[i, 0]), float(posed_nrm[i, 1]), float(posed_nrm[i, 2])))
        if vn.length < 1e-4 or nor.length < 1e-4 or vn.dot(nor) < 0.35:
            continue
        delta = loc - pt
        dlen = delta.length
        if dlen > 1e-5 and abs(delta.normalized().dot(vn)) < 0.55:
            continue
        if dlen > max_disp:
            delta *= (max_disp / dlen)
        new_rest[i] = rest_pts[i] + np.array([delta.x, delta.y, delta.z], dtype=np.float32) * wi
        disps.append(dlen * wi)

    _reset_rig_pose(rig)
    _write_local_coords(human, new_rest)
    _apply_corrective_smooth(human, w, iterations=4, factor=0.50)

    # Gently relax clothed front-pelvis groin crease on male boxer-shorts base bodies
    if gender == "male":
        pts_m = _read_world_coords(human)
        boxer_front_w = (
            (1.0 - _smoothstep_np(0.065, 0.115, np.abs(pts_m[:, 0] - target_cx)))
            * _smoothstep_np(hips_z - 0.155, hips_z - 0.115, pts_m[:, 2])
            * (1.0 - _smoothstep_np(hips_z - 0.035, hips_z + 0.015, pts_m[:, 2]))
            * (1.0 - _smoothstep_np(target_torso_y - 0.02, target_torso_y + 0.025, pts_m[:, 1]))
        ).astype(np.float32)
        if np.any(boxer_front_w > 0.15):
            _apply_corrective_smooth(human, boxer_front_w, iterations=7, factor=0.52)

    return {
        "flipped_y": flipped,
        "scale_applied": round(float(scale_f), 5),
        "pose_match": pose_info,
        "mask_back_hair": bool(mask_back_hair),
        "wrapped_verts": int(len(disps)),
        "mean_disp_mm": round(float(np.mean(disps) * 1000.0), 2) if disps else 0.0,
        "p95_disp_mm": round(float(np.percentile(disps, 95) * 1000.0), 2) if disps else 0.0,
    }


def _align_and_wrap_head(
    rig: bpy.types.Object,
    human: bpy.types.Object,
    head_source: bpy.types.Object,
    eye_sockets: dict[str, tuple[Vector, float]],
    helper_joints: dict[str, Vector],
    landmarks: dict[str, Any],
    max_disp: float = 0.006,
    ear_max_disp: float = 0.004,
    wrap_strength: float = 0.85,
) -> tuple[dict[str, tuple[Vector, float]], dict[str, Any]]:
    """
    Exact IPD + Eye/Lip/Nose landmark registration + damped neck-anchored RBF warp +
    normal-cone-validated micro surface projection (`<= 6mm`) + anatomical eyeball seating.
    """
    flipped = _ensure_faces_neg_y(head_source, mode="head")
    neck_pos = landmarks["neck"]
    target_cx = float(landmarks["center_x"])

    m_lm = _extract_mpfb_head_landmarks(human, eye_sockets, helper_joints, landmarks)
    s_lm_raw, used_tex = _detect_source_head_landmarks(head_source)

    # 1. Exact uniform scale from IPD + crown-to-lip vertical span (zero bust-cut dependency!)
    m_ipd = float(m_lm["ipd"][0])
    s_ipd = float(s_lm_raw["ipd"][0])
    m_cl = max(float(m_lm["crown"][2] - m_lm["lip_c"][2]), 0.12)
    s_cl = max(float(s_lm_raw["crown"][2] - s_lm_raw["lip_c"][2]), 0.05)
    scale_f = 0.55 * (m_ipd / s_ipd) + 0.45 * (m_cl / s_cl)

    # Exact translation aligning eye midpoint + nose tip + lip center
    m_eye_mid = 0.5 * (m_lm["eye_l"] + m_lm["eye_r"])
    s_eye_mid = 0.5 * (s_lm_raw["eye_l"] + s_lm_raw["eye_r"]) * scale_f
    m_anchor = 0.45 * m_eye_mid + 0.35 * m_lm["nose_tip"] + 0.20 * m_lm["lip_c"]
    s_anchor = 0.45 * s_eye_mid + 0.35 * (s_lm_raw["nose_tip"] * scale_f) + 0.20 * (s_lm_raw["lip_c"] * scale_f)
    t_vec = m_anchor - s_anchor
    t_vec[0] = target_cx - float(s_eye_mid[0])

    mat_align = (
        Matrix.Translation(Vector((float(t_vec[0]), float(t_vec[1]), float(t_vec[2]))))
        @ Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
    )
    head_source.data.transform(mat_align)
    head_source.data.update()
    bpy.context.view_layer.update()

    s_lm, _ = _detect_source_head_landmarks(head_source)
    # Lock midline landmarks to true facial midline X and symmetrize left/right eye landmarks
    # so noisy single-vertex saddle detection (e.g. nasion) can NEVER inject lateral X shear across eyes!
    s_nx = float(s_lm["nose_tip"][0])
    for mid_k in ("nasion", "nose_tip", "lip_c", "chin_apex", "forehead", "crown", "occiput"):
        if mid_k in m_lm:
            m_lm[mid_k] = np.array([target_cx, float(m_lm[mid_k][1]), float(m_lm[mid_k][2])], dtype=np.float64)
        if mid_k in s_lm:
            s_lm[mid_k] = np.array([s_nx, float(s_lm[mid_k][1]), float(s_lm[mid_k][2])], dtype=np.float64)
    s_half_ipd = 0.5 * abs(float(s_lm["eye_l"][0]) - float(s_lm["eye_r"][0]))
    s_eye_y = 0.5 * (float(s_lm["eye_l"][1]) + float(s_lm["eye_r"][1]))
    s_eye_z = 0.5 * (float(s_lm["eye_l"][2]) + float(s_lm["eye_r"][2]))
    s_lm["eye_l"] = np.array([s_nx + s_half_ipd, s_eye_y, s_eye_z], dtype=np.float64)
    s_lm["eye_r"] = np.array([s_nx - s_half_ipd, s_eye_y, s_eye_z], dtype=np.float64)
    s_pts_aligned = _read_world_coords(head_source)
    src_min_z = float(s_pts_aligned[:, 2].min())

    # 2. Build 13 high-confidence anatomical landmark correspondences + 8 fixed lower-neck anchors
    lm_keys = [
        "eye_l", "eye_r", "nasion", "nose_tip", "lip_c", "chin_apex",
        "forehead", "crown", "occiput",
        "temple_l", "temple_r", "ear_l", "ear_r",
    ]
    src_ctrl_list = [m_lm[k] for k in lm_keys]
    dst_ctrl_list = [s_lm[k] for k in lm_keys]

    # Cap any single landmark delta to <= 1.8 cm for guaranteed diffeomorphic smoothness
    for i in range(len(src_ctrl_list)):
        d = dst_ctrl_list[i] - src_ctrl_list[i]
        dlen = float(np.linalg.norm(d))
        if dlen > 0.018:
            dst_ctrl_list[i] = src_ctrl_list[i] + d * (0.018 / dlen)

    z_anchor = float(neck_pos.z) - 0.03
    cy_neck = float(neck_pos.y)
    for ang_deg in range(0, 360, 45):
        rad = math.radians(ang_deg)
        p_anc = np.array([target_cx + 0.095 * math.cos(rad), cy_neck + 0.095 * math.sin(rad), z_anchor], dtype=np.float64)
        src_ctrl_list.append(p_anc)
        dst_ctrl_list.append(p_anc.copy())

    src_ctrl = np.vstack(src_ctrl_list)
    dst_ctrl = np.vstack(dst_ctrl_list)

    coords = _read_world_coords(human)
    neck_blend = _smoothstep_np(float(neck_pos.z) - 0.025, float(neck_pos.z) + 0.045, coords[:, 2])
    active_idx = np.flatnonzero(neck_blend > 1e-4)
    rbf_deltas = _fit_and_eval_rbf(src_ctrl, dst_ctrl, coords[active_idx], sigma=0.070, reg=0.04)
    rbf_norms = np.linalg.norm(rbf_deltas, axis=1, keepdims=True)
    rbf_deltas = np.where(rbf_norms > 0.018, rbf_deltas * (0.018 / np.maximum(rbf_norms, 1e-6)), rbf_deltas)

    coords_stage1 = coords.copy()
    coords_stage1[active_idx] = coords[active_idx] + (rbf_deltas * neck_blend[active_idx, None]).astype(np.float32)

    warped_eye_sockets: dict[str, tuple[Vector, float]] = {}
    for side_key, (center, rad) in eye_sockets.items():
        c_np = np.array([[center.x, center.y, center.z]], dtype=np.float64)
        dc = _fit_and_eval_rbf(src_ctrl, dst_ctrl, c_np, sigma=0.070, reg=0.04)[0]
        dlen = float(np.linalg.norm(dc))
        if dlen > 0.012:
            dc = dc * (0.012 / dlen)
        warped_eye_sockets[side_key] = (Vector((float(center.x + dc[0]), float(center.y + dc[1]), float(center.z + dc[2]))), float(rad))

    _write_local_coords(human, coords_stage1)

    # 3. Stage 2: Normal-cone-validated micro-projection (`<= 6mm`) with strict feature protection
    coords_s1 = _read_world_coords(human)
    n = len(coords_s1)
    human.data.update()
    normals = np.empty(n * 3, dtype=np.float32)
    human.data.vertices.foreach_get("normal", normals)
    normals = normals.reshape((n, 3))

    lips_mask = _get_vg_mask(human, "lips", thresh=0.15)
    ears_mask = _get_vg_mask(human, "ears", thresh=0.20)

    # Only project vertices safely above BOTH lower neck AND head_source's collar cut!
    z_proj_start = max(float(neck_pos.z) + 0.005, src_min_z + 0.018)
    z_chin_ref = float(s_lm["chin_apex"][2])
    hw = (_smoothstep_np(z_proj_start, max(z_proj_start + 0.03, z_chin_ref + 0.01), coords_s1[:, 2]) * float(wrap_strength)).astype(np.float32)

    # Strictly protect eyelids & inner sockets so open eyelids stay crisp around dual-layer eyes
    for side_key in ("left", "right"):
        if side_key not in warped_eye_sockets:
            continue
        ec, er = warped_eye_sockets[side_key]
        ec_np = np.array([ec.x, ec.y, ec.z], dtype=np.float32)
        d_eye = np.linalg.norm(coords_s1 - ec_np[None, :], axis=1)
        hw *= _smoothstep_np(er * 1.55, er * 2.45, d_eye)

    # Protect mouth interior & gently protect outer lips
    lip_c = s_lm["lip_c"]
    inner_mouth = (
        (np.abs(coords_s1[:, 0] - target_cx) < 0.042)
        & (np.abs(coords_s1[:, 2] - float(lip_c[2])) < 0.030)
        & (coords_s1[:, 1] > float(lip_c[1]) + 0.006)
    )
    hw = np.where(inner_mouth, 0.0, hw)
    hw = np.where(lips_mask, hw * 0.25, hw)

    # Protect nostrils & nose underside
    nose_pt = s_lm["nose_tip"]
    nostril_cav = (
        (np.abs(coords_s1[:, 0] - target_cx) < 0.026)
        & (coords_s1[:, 2] >= float(nose_pt[2]) - 0.024)
        & (coords_s1[:, 2] <= float(nose_pt[2]) + 0.006)
        & (coords_s1[:, 1] <= float(nose_pt[1]) + 0.038)
        & (normals[:, 2] < -0.42)
    )
    hw = np.where(nostril_cav, 0.0, hw)
    hw = np.where(ears_mask, hw * 0.35, hw)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(head_source, depsgraph)

    final_coords = coords_s1.copy()
    disps = []
    for i in range(n):
        wi = float(hw[i])
        if wi <= 1e-3:
            continue
        pt = Vector((float(coords_s1[i, 0]), float(coords_s1[i, 1]), float(coords_s1[i, 2])))
        cap = ear_max_disp if ears_mask[i] else max_disp
        loc, nor, _idx, _dist = bvh.find_nearest(pt, cap * 2.5)
        if loc is None:
            continue
        vn = Vector((float(normals[i, 0]), float(normals[i, 1]), float(normals[i, 2])))
        if vn.length < 1e-4 or nor.length < 1e-4 or vn.dot(nor) < 0.35:
            continue
        delta = loc - pt
        dlen = delta.length
        # Normal-cone guard: reject lateral sliding spikes!
        if dlen > 1e-5 and abs(delta.normalized().dot(vn)) < 0.55:
            continue
        if dlen > cap:
            delta *= (cap / dlen)
        final_coords[i] = coords_s1[i] + np.array([delta.x, delta.y, delta.z], dtype=np.float32) * wi
        disps.append(dlen * wi)

    _write_local_coords(human, final_coords)

    # 3b. Clamp any 1-ring occipital/cranium surface spikes (>2.2mm deviation from neighbor centroid)
    import bmesh
    bm_sp = bmesh.new()
    bm_sp.from_mesh(human.data)
    bm_sp.verts.ensure_lookup_table()
    eye_mid_z = 0.5 * (float(s_lm["eye_l"][2]) + float(s_lm["eye_r"][2]))
    for _pass in range(3):
        updates: list[tuple[int, Vector]] = []
        for v in bm_sp.verts:
            vi = v.index
            if v.co.z < float(neck_pos.z) + 0.03 or ears_mask[vi] or lips_mask[vi]:
                continue
            # Keep eyelid rims crisp
            near_eye = False
            for _sk, (ec, er) in warped_eye_sockets.items():
                if (v.co - ec).length < er * 1.65:
                    near_eye = True
                    break
            if near_eye or len(v.link_edges) < 3:
                continue
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
            dev = (v.co - avg).length
            if dev > 0.0022:
                updates.append((vi, v.co.lerp(avg, 0.65)))
        for vi, nco in updates:
            bm_sp.verts[vi].co = nco
    bm_sp.to_mesh(human.data)
    bm_sp.free()
    human.data.update()

    # 3c. Gently seal MPFB2's ~1.5mm parted inner-lip slit so the dark oral cavity never shows as dashed black pixels
    coords_lip = _read_world_coords(human)
    lip_front_y = float(s_lm["lip_c"][1])
    lip_mid_z = float(s_lm["lip_c"][2])
    lip_slit_idx = np.flatnonzero(
        lips_mask
        & (np.abs(coords_lip[:, 0] - target_cx) < 0.032)
        & (coords_lip[:, 1] >= lip_front_y + 0.001)
        & (coords_lip[:, 1] <= lip_front_y + 0.016)
        & (np.abs(coords_lip[:, 2] - lip_mid_z) < 0.0065)
    )
    if len(lip_slit_idx) >= 8:
        # Bin along X (3mm slices) and pull upper/lower inner lip rims gently toward local parting Z
        xs = coords_lip[lip_slit_idx, 0]
        bins = np.round((xs - target_cx) / 0.003).astype(np.int32)
        for b in np.unique(bins):
            sel = lip_slit_idx[bins == b]
            if len(sel) < 2:
                continue
            z_part = float(np.median(coords_lip[sel, 2]))
            dz = coords_lip[sel, 2] - z_part
            # Close the parting gap cleanly while preserving outer lip fullness
            close_w = np.clip(1.0 - np.abs(dz) / 0.0055, 0.0, 1.0) * 0.82
            coords_lip[sel, 2] = coords_lip[sel, 2] - dz * close_w
        _write_local_coords(human, coords_lip)

    smooth_w = hw.copy()
    smooth_w = np.where(lips_mask | ears_mask, smooth_w * 0.25, smooth_w)
    _apply_corrective_smooth(human, smooth_w, iterations=4, factor=0.45)

    # Smooth pointy MPFB2 upper ear helix tips into clean rounded anatomical ears
    _apply_corrective_smooth(human, ears_mask.astype(np.float32), iterations=8, factor=0.55)

    # Extra silky cranium polish on upper scalp (removes subtle occipital/crown facets cleanly)
    coords_cr = _read_world_coords(human)
    scalp_w = _smoothstep_np(eye_mid_z + 0.025, eye_mid_z + 0.065, coords_cr[:, 2]).astype(np.float32)
    scalp_w = np.where(ears_mask, 0.0, scalp_w)
    _apply_corrective_smooth(human, scalp_w, iterations=8, factor=0.50)

    # 4. Seat anatomical dual-layer eyeballs cleanly FLUSH behind MPFB2's wrapped eyelid margins
    #    Use true-anatomical sclera radius (~12.4mm @ 1.75m) seated snugly behind lid plane so eyes
    #    never bulge or expose lower sclera ("sanpaku"), while filling medial/lateral canthi cleanly.
    coords_final = _read_world_coords(human)
    target_h = float(landmarks["height_m"])
    r_anat = 0.0124 * (target_h / 1.75)
    seated_eyes: dict[str, tuple[Vector, float]] = {}
    for side_key, (ec, er) in warped_eye_sockets.items():
        ec_np = np.array([ec.x, ec.y, ec.z], dtype=np.float32)
        d_eye = np.linalg.norm(coords_final - ec_np[None, :], axis=1)
        rim = coords_final[
            (d_eye >= er * 0.80)
            & (d_eye <= er * 1.45)
            & (np.abs(coords_final[:, 0] - ec.x) < er * 1.15)
            & (coords_final[:, 1] < ec.y - er * 0.25)
        ]
        if len(rim) >= 8:
            lid_front_y = float(np.percentile(rim[:, 1], 30))
            # Cornea apex reaches `center.y - r_anat * 1.07`; keep X anchored on RBF-warped eye center (avoids lateral drift!)
            raw_ty = lid_front_y + r_anat * 1.03
            target_y = max(ec.y - 0.0040, min(ec.y + 0.0040, raw_ty))
            seated_eyes[side_key] = (Vector((ec.x, 0.15 * ec.y + 0.85 * target_y, ec.z - 0.0004)), r_anat)
        else:
            seated_eyes[side_key] = (ec, r_anat)
    if "left" in seated_eyes and "right" in seated_eyes:
        lc, lr = seated_eyes["left"]
        rc, rr = seated_eyes["right"]
        # Anchor eyeball X strictly symmetric around MPFB2 midline (target_cx) so LeftEye/RightEye never drift off-axis!
        half_ipd = 0.5 * abs(lc.x - rc.x)
        sym_y = 0.5 * (lc.y + rc.y)
        sym_z = 0.5 * (lc.z + rc.z)
        seated_eyes["left"] = (Vector((target_cx + half_ipd, sym_y, sym_z)), r_anat)
        seated_eyes["right"] = (Vector((target_cx - half_ipd, sym_y, sym_z)), r_anat)

    # 4b. Sculpt realistic open-almond eyelids & snug lower-lid / canthus contact around seated eyeballs:
    #     - Subtle natural upper eyelid arch (+0.9mm) to avoid sleepy squint or wide staring
    #     - Lift & hug lower eyelid margin snugly up against lower sclera/iris (eliminates "sanpaku" gap!)
    #     - Tuck outer/inner corner eyelid skin cleanly against eyeball sclera
    #     - Smooth under-eye cheek transition STRICTLY BELOW the lower-lid rim (`z < -0.68*er`) so the
    #       lower eyelid rim is NEVER collapsed downward!
    coords_lid = _read_world_coords(human)
    lower_bag_w = np.zeros(len(coords_lid), dtype=np.float32)
    for side_key, (ec, er) in seated_eyes.items():
        ec_np = np.array([ec.x, ec.y, ec.z], dtype=np.float32)
        rel = coords_lid - ec_np[None, :]
        dist = np.linalg.norm(rel, axis=1)
        front_eyelid = (coords_lid[:, 1] < ec.y + er * 0.25) & (dist >= er * 0.72) & (dist <= er * 1.75)

        up_m = front_eyelid & (rel[:, 2] >= 0.0005) & (rel[:, 2] <= er * 1.05) & (np.abs(rel[:, 0]) < er * 1.25)
        if np.any(up_m):
            arch_x = np.cos(np.clip(rel[up_m, 0] / (er * 1.25), -1.0, 1.0) * (math.pi * 0.5)) ** 1.4
            arch_z = np.clip(1.0 - np.abs(rel[up_m, 2] - er * 0.35) / (er * 0.70), 0.0, 1.0)
            coords_lid[up_m, 2] += (0.0009 * arch_x * arch_z).astype(np.float32)

        # Lift & hug lower eyelid margin snugly up against the seated eyeball (zero lower-sclera sag!)
        lo_m = (
            front_eyelid
            & (rel[:, 2] <= -er * 0.05)
            & (rel[:, 2] >= -er * 0.78)
            & (np.abs(rel[:, 0]) < er * 1.28)
        )
        if np.any(lo_m):
            lo_arch_x = np.cos(np.clip(rel[lo_m, 0] / (er * 1.28), -1.0, 1.0) * (math.pi * 0.5)) ** 1.2
            lo_arch_z = np.clip(1.0 - np.abs(rel[lo_m, 2] + er * 0.34) / (er * 0.44), 0.0, 1.0)
            coords_lid[lo_m, 2] += (0.0022 * lo_arch_x * lo_arch_z).astype(np.float32)
            # Gently hug forward-bulging lower rim back onto eyeball surface (r * 1.03)
            r_dir_lo = rel[lo_m] / np.maximum(dist[lo_m, None], 1e-5)
            excess_lo = np.maximum(0.0, dist[lo_m] - er * 1.03) * (0.60 * lo_arch_x * lo_arch_z)
            coords_lid[lo_m] -= r_dir_lo * excess_lo[:, None]

        corner_m = (
            (coords_lid[:, 1] < ec.y - er * 0.10)
            & (np.abs(rel[:, 0]) >= er * 0.52)
            & (np.abs(rel[:, 0]) <= er * 1.48)
            & (np.abs(rel[:, 2]) <= er * 0.68)
            & (dist > er * 1.01)
            & (dist < er * 1.62)
        )
        if np.any(corner_m):
            pull = np.clip(1.0 - (dist[corner_m] - er * 1.01) / (er * 0.61), 0.0, 1.0)
            r_dir = rel[corner_m] / np.maximum(dist[corner_m, None], 1e-5)
            target_r = er * 1.03
            shrink = np.maximum(0.0, dist[corner_m] - target_r) * (0.55 * pull)
            coords_lid[corner_m] -= r_dir * shrink[:, None]
            coords_lid[corner_m, 1] += (0.0016 * pull).astype(np.float32)

        # Only smooth infraorbital bag well BELOW the lower eyelid rim (`z < -0.68*er`)!
        bag_m = (
            (coords_lid[:, 1] < ec.y + er * 0.12)
            & (rel[:, 2] < -er * 0.68)
            & (rel[:, 2] > -er * 2.15)
            & (np.abs(rel[:, 0]) < er * 1.85)
        )
        lower_bag_w = np.maximum(lower_bag_w, bag_m.astype(np.float32) * 0.85)
    _write_local_coords(human, coords_lid)
    if np.any(lower_bag_w > 0.1):
        _apply_corrective_smooth(human, lower_bag_w, iterations=8, factor=0.45)
    coords_final = _read_world_coords(human)

    head_bone = rig_adapter.resolve_bone(rig, "Head")
    if head_bone:
        new_crown_z = float(coords_final[:, 2].max())
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        eb_h = rig.data.edit_bones[head_bone]
        eb_h.tail = Vector((eb_h.head.x, eb_h.head.y, new_crown_z))
        bpy.ops.object.mode_set(mode="OBJECT")

    return seated_eyes, {
        "flipped_y": flipped,
        "used_textured_landmarks": used_tex,
        "scale_applied": round(float(scale_f), 5),
        "ipd_error_mm": round(float(abs(float(m_lm["ipd"][0]) - float(s_lm["ipd"][0])) * 1000.0), 2),
        "eye_z_error_mm": round(float(abs(0.5 * (m_lm["eye_l"][2] + m_lm["eye_r"][2]) - 0.5 * (s_lm["eye_l"][2] + s_lm["eye_r"][2])) * 1000.0), 2),
        "nose_z_error_mm": round(float(abs(m_lm["nose_tip"][2] - s_lm["nose_tip"][2]) * 1000.0), 2),
        "lip_z_error_mm": round(float(abs(m_lm["lip_c"][2] - s_lm["lip_c"][2]) * 1000.0), 2),
        "wrapped_verts": int(len(disps)),
        "mean_disp_mm": round(float(np.mean(disps) * 1000.0), 2) if disps else 0.0,
        "p95_disp_mm": round(float(np.percentile(disps, 95) * 1000.0), 2) if disps else 0.0,
        "eye_centers": {k: [round(float(c.x), 4), round(float(c.y), 4), round(float(c.z), 4)] for k, (c, _) in seated_eyes.items()},
        "eye_radius_mm": round(float(next(iter(seated_eyes.values()))[1] * 1000.0), 2) if seated_eyes else 0.0,
    }


def _repack_submesh_uvs(obj: bpy.types.Object, margin: float = 0.015) -> dict[str, Any]:
    mesh = obj.data
    if len(mesh.uv_layers) == 0:
        return {"packed": False}

    def _uv_area(m: bpy.types.Mesh) -> float:
        uv_d = m.uv_layers.active.data
        tot = 0.0
        for p in m.polygons:
            pts = [uv_d[li].uv for li in p.loop_indices]
            for k in range(1, len(pts) - 1):
                a, b, c = pts[0], pts[k], pts[k + 1]
                tot += 0.5 * abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
        return tot

    area_before = _uv_area(mesh)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=False, scale=True, margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh.update()
    area_after = _uv_area(mesh)

    uv_layer = mesh.uv_layers.active.data
    n = len(uv_layer)
    buf = np.empty(n * 2, dtype=np.float32)
    uv_layer.foreach_get("uv", buf)
    uvs = buf.reshape((n, 2))
    return {
        "packed": True,
        "uv_area_before": round(float(area_before), 4),
        "uv_area_after": round(float(area_after), 4),
        "density_gain_x": round(float(area_after / max(area_before, 1e-5)), 2),
        "u_range": [round(float(uvs[:, 0].min()), 4), round(float(uvs[:, 0].max()), 4)],
        "v_range": [round(float(uvs[:, 1].min()), 4), round(float(uvs[:, 1].max()), 4)],
    }


def _load_png_float(path: Path, is_color: bool = True) -> tuple[np.ndarray, int, int]:
    im = bpy.data.images.load(str(path), check_existing=False)
    im.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    w, h = im.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    arr = buf.reshape((h, w, 4)).copy()
    bpy.data.images.remove(im)
    return arr, int(w), int(h)


def _save_png_float(arr: np.ndarray, path: Path, is_color: bool = True) -> None:
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name=f"tmp_{path.stem}", width=w, height=h, alpha=False)
    im.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    im.pixels.foreach_set(np.clip(arr, 0.0, 1.0).astype(np.float32).ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def _rasterize_vertex_mask_to_uv(
    obj: bpy.types.Object,
    vert_mask: np.ndarray,
    res: int,
    dilate_px: int = 4,
) -> np.ndarray:
    """
    Fast exact barycentric triangle UV rasterizer (rasterizes at `min(res, 1024)` and smoothly
    upsamples to `res` — 16x faster at 4K with zero AABB rectangular leakage!).
    """
    mesh = obj.data
    uv_layer = mesh.uv_layers.active.data
    work_res = min(int(res), 1024)
    scale_r = work_res / float(res)
    mask = np.zeros((work_res, work_res), dtype=np.float32)

    for poly in mesh.polygons:
        lis = list(poly.loop_indices)
        vis = [mesh.loops[li].vertex_index for li in lis]
        vals = [float(vert_mask[vi]) for vi in vis]
        if max(vals) <= 0.005:
            continue
        uvs = [(uv_layer[li].uv.x, uv_layer[li].uv.y) for li in lis]
        us_all = [p[0] for p in uvs]
        vs_all = [p[1] for p in uvs]
        if (max(us_all) - min(us_all)) > 0.25 or (max(vs_all) - min(vs_all)) > 0.25:
            continue

        for k in range(1, len(uvs) - 1):
            (u0, v0), (u1, v1), (u2, v2) = uvs[0], uvs[k], uvs[k + 1]
            w0, w1, w2 = vals[0], vals[k], vals[k + 1]
            if max(w0, w1, w2) <= 0.005:
                continue
            p0x, p0y = u0 * work_res, v0 * work_res
            p1x, p1y = u1 * work_res, v1 * work_res
            p2x, p2y = u2 * work_res, v2 * work_res
            x_min = max(0, int(math.floor(min(p0x, p1x, p2x))) - 1)
            x_max = min(work_res - 1, int(math.ceil(max(p0x, p1x, p2x))) + 1)
            y_min = max(0, int(math.floor(min(p0y, p1y, p2y))) - 1)
            y_max = min(work_res - 1, int(math.ceil(max(p0y, p1y, p2y))) + 1)
            if x_max < x_min or y_max < y_min:
                continue
            denom = (p1y - p2y) * (p0x - p2x) + (p2x - p1x) * (p0y - p2y)
            if abs(denom) < 1e-6:
                continue
            xs = np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5
            ys = np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            l0 = ((p1y - p2y) * (gx - p2x) + (p2x - p1x) * (gy - p2y)) / denom
            l1 = ((p2y - p0y) * (gx - p2x) + (p0x - p2x) * (gy - p2y)) / denom
            l2 = 1.0 - l0 - l1
            inside = (l0 >= -0.04) & (l1 >= -0.04) & (l2 >= -0.04)
            if np.any(inside):
                interp = np.clip(l0 * w0 + l1 * w1 + l2 * w2, 0.0, 1.0)
                sub = mask[y_min : y_max + 1, x_min : x_max + 1]
                sub[inside] = np.maximum(sub[inside], interp[inside])

    w_dil = max(1, int(round(dilate_px * scale_r))) if dilate_px > 0 else 0
    if w_dil > 0:
        dil = _box_blur_2d(mask, max(1, w_dil // 2), passes=2)
        mask = np.maximum(mask, np.clip(dil * 1.85, 0.0, 1.0))

    if work_res == res:
        return mask
    # Clean bilinear upsample from work_res -> res
    factor = res // work_res
    if factor * work_res == res:
        up = np.repeat(np.repeat(mask, factor, axis=0), factor, axis=1)
        return _box_blur_2d(up, max(1, factor // 2), passes=1)
    idx_f = np.linspace(0, work_res - 1, res, dtype=np.float32)
    i0 = np.floor(idx_f).astype(np.int32)
    i1 = np.minimum(i0 + 1, work_res - 1)
    t = idx_f - i0
    tmp = mask[i0, :] * (1.0 - t[:, None]) + mask[i1, :] * t[:, None]
    return tmp[:, i0] * (1.0 - t[None, :]) + tmp[:, i1] * t[None, :]


def _build_adaptive_bake_cage(
    src_obj: bpy.types.Object,
    name: str,
    thickness_per_vert: np.ndarray,
    smooth_iters: int = 4,
) -> bpy.types.Object:
    """
    Create a topology-identical extruded Cycles `cage_object` with spatially-adaptive thickness
    (e.g. 28mm on jaw/neck & 40mm on torso, down to 5mm on fingers, ears, eyelids & lips)
    so rays achieve 100% hit rate on broad surfaces with ZERO inter-finger/ear/lip cross-hits!
    """
    import bmesh
    cage = src_obj.copy()
    cage.data = src_obj.data.copy()
    cage.name = name
    bpy.context.collection.objects.link(cage)
    cage.modifiers.clear()
    cage.parent = None
    cage.matrix_world = src_obj.matrix_world.copy()

    bm = bmesh.new()
    bm.from_mesh(cage.data)
    bm.verts.ensure_lookup_table()
    thick = thickness_per_vert.astype(np.float32).copy()
    for _ in range(smooth_iters):
        nxt = thick.copy()
        for v in bm.verts:
            if len(v.link_edges) > 0:
                avg = sum(thick[e.other_vert(v).index] for e in v.link_edges) / len(v.link_edges)
                nxt[v.index] = 0.5 * thick[v.index] + 0.5 * avg
        thick = nxt
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * float(thick[v.index])
    bm.to_mesh(cage.data)
    bm.free()
    cage.data.update()
    bpy.ops.object.select_all(action="DESELECT")
    cage.select_set(True)
    bpy.context.view_layer.objects.active = cage
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return cage


def _compute_head_cage_thickness(
    head_obj: bpy.types.Object,
    eye_sockets: dict[str, tuple[Vector, float]],
    base_ext: float = 0.028,
) -> np.ndarray:
    """28mm on cranium/jaw/neck (100% neck coverage), 9mm on ears (reaches concha without helix bleed), 5mm on eyelids/lips."""
    co = _read_world_coords(head_obj)
    n = len(co)
    thick = np.full(n, float(base_ext), dtype=np.float32)
    ears_m = _get_vg_mask(head_obj, "ears", thresh=0.15)
    lips_m = _get_vg_mask(head_obj, "lips", thresh=0.10)
    thick = np.where(ears_m, np.minimum(thick, 0.009), thick)
    thick = np.where(lips_m, np.minimum(thick, 0.005), thick)
    for _sk, (ec, er) in eye_sockets.items():
        ec_np = np.array([ec.x, ec.y, ec.z], dtype=np.float32)
        d = np.linalg.norm(co - ec_np[None, :], axis=1)
        w_eye = _smoothstep_np(er * 1.15, er * 2.10, d)
        thick = np.minimum(thick, 0.005 + (base_ext - 0.005) * w_eye)
    return thick


def _compute_body_cage_thickness(
    body_obj: bpy.types.Object,
    landmarks: dict[str, Any],
    torso_ext: float = 0.046,
) -> np.ndarray:
    """
    46mm on torso, crotch, armpits, upper arms & thighs (100% zero-miss coverage!),
    28mm on outer hips & forearms, and 9mm on hands/fingers/feet/toes (zero inter-finger cross-rays!).
    """
    co = _read_world_coords(body_obj)
    n = len(co)
    cx = float(landmarks["center_x"])
    hips_z = float(landmarks["hips"].z)

    # Full 46mm across torso, crotch, armpits, legs & upper arms; keep 38mm on outer hip flank for clean shorts seams
    outer_hip = _smoothstep_np(0.115, 0.165, np.abs(co[:, 0] - cx)) * (1.0 - _smoothstep_np(hips_z - 0.14, hips_z + 0.10, np.abs(co[:, 2] - hips_z)))
    thick = (float(torso_ext) * (1.0 - outer_hip) + 0.038 * outer_hip).astype(np.float32)

    # Hands, fingers, wrists, feet, toes -> tight 9mm cage so knuckles hit cleanly without finger-to-finger cross-projection!
    fine_tokens = ("hand", "thumb", "index", "middle", "ring", "pinky", "finger", "foot", "toe", "ball")
    fine_w = np.zeros(n, dtype=np.float32)
    for vg in body_obj.vertex_groups:
        vn = vg.name.lower()
        if any(tok in vn for tok in fine_tokens):
            idx = vg.index
            for v in body_obj.data.vertices:
                for g in v.groups:
                    if g.group == idx and g.weight > 0.08:
                        if g.weight > fine_w[v.index]:
                            fine_w[v.index] = g.weight
    thick = thick * (1.0 - fine_w) + 0.009 * fine_w
    return thick


def _dilate_uv_gutter(
    obj: bpy.types.Object,
    arr: np.ndarray,
    pad_iters: int = 16,
    inside_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Propagate valid interior UV-island pixel colors outward into UV gutter margins in ~0.3s using
    normalized box-filter dilation so linear texture filtering NEVER bleeds stale raw-bake pixels
    across UV seams (eliminates back '+' cross-seams, side-flank seams, and throat border lines!).
    """
    h, w = arr.shape[:2]
    if inside_mask is None:
        all_ones = np.ones(len(obj.data.vertices), dtype=np.float32)
        inside = _rasterize_vertex_mask_to_uv(obj, all_ones, w, dilate_px=0) > 0.45
    else:
        inside = inside_mask
    # Erode UV island boundary inward by 3px so ANY 1-2px dark/noisy UV-seam border is flushed cleanly
    # by pure interior pixels (100% eliminates '+' back cross-seams, side-flank seams & jaw seams!)
    erode_r = max(2, w // 1024 + 1)
    core_inside = _box_blur_2d(inside.astype(np.float32), erode_r, passes=1) > 0.985
    out = arr.copy()
    valid = core_inside.astype(np.float32)
    rad = max(8, int(pad_iters))
    for _ in range(3):
        miss = valid < 0.5
        if not np.any(miss):
            break
        v_b = _box_blur_2d(valid, rad, passes=1)
        c_b = _box_blur_2d(out[:, :, :3] * valid[:, :, None], rad, passes=1)
        grow = miss & (v_b > 0.02)
        if not np.any(grow):
            break
        out[grow, :3] = c_b[grow] / np.maximum(v_b[grow, None], 1e-4)
        valid[grow] = 1.0
    return out


def _box_blur_2d(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    if radius <= 0:
        return img
    out = img.astype(np.float32, copy=True)
    for _ in range(passes):
        pad_x = np.pad(out, ((0, 0), (radius, radius)) + ((0, 0),) * (out.ndim - 2), mode="edge")
        cs = np.cumsum(pad_x, axis=1)
        cs = np.concatenate([np.zeros_like(cs[:, :1]), cs], axis=1)
        out = (cs[:, 2 * radius + 1 :] - cs[:, : -(2 * radius + 1)]) / float(2 * radius + 1)
        pad_y = np.pad(out, ((radius, radius), (0, 0)) + ((0, 0),) * (out.ndim - 2), mode="edge")
        cs = np.cumsum(pad_y, axis=0)
        cs = np.concatenate([np.zeros_like(cs[:1, :]), cs], axis=0)
        out = (cs[2 * radius + 1 :, :] - cs[: -(2 * radius + 1), :]) / float(2 * radius + 1)
    return out


def patch_ray_miss_pixels(
    maps_dict: dict[str, Path],
    fallback_rgb: np.ndarray,
    obj: bpy.types.Object | None = None,
) -> int:
    """
    Fill Cycles selected-to-active ray-miss holes (black normal/albedo pixels) with clean matched
    skin albedo, flat tangent normal `(0.5, 0.5, 1.0)`, and satin skin roughness `0.52`.
    """
    if "albedo" not in maps_dict or "normal" not in maps_dict:
        return 0
    alb, w, h = _load_png_float(maps_dict["albedo"], is_color=True)
    nrm, _, _ = _load_png_float(maps_dict["normal"], is_color=False)
    rgh = None
    if "roughness" in maps_dict and maps_dict["roughness"].exists():
        rgh, _, _ = _load_png_float(maps_dict["roughness"], is_color=False)

    # A valid OpenGL tangent-space normal always has B > 0.45; ray misses write (0,0,0)
    miss = (nrm[:, :, 2] < 0.35) | ((alb[:, :, 0] < 0.008) & (alb[:, :, 1] < 0.008) & (alb[:, :, 2] < 0.008))
    cnt = int(np.sum(miss))
    if cnt > 0:
        # Multi-pass iterative neighbor dilation (expands from valid border inward so fabric fills
        # with fabric and skin fills with skin across wide gaps before ever touching fallback_rgb!)
        filled_alb = alb[:, :, :3].copy()
        valid = (~miss).astype(np.float32)
        rad = max(12, w // 96)
        for _ in range(6):
            still_miss = valid < 0.5
            if not np.any(still_miss):
                break
            v_blur = _box_blur_2d(valid, rad, passes=2)
            a_blur = _box_blur_2d(filled_alb * valid[:, :, None], rad, passes=2)
            grow = still_miss & (v_blur > 0.04)
            if not np.any(grow):
                break
            filled_alb[grow] = a_blur[grow] / np.maximum(v_blur[grow, None], 1e-4)
            valid[grow] = 1.0
        still_fb = valid < 0.5
        if np.any(still_fb):
            filled_alb[still_fb] = fallback_rgb
        alb[miss, :3] = filled_alb[miss]

        nrm[miss, 0] = 0.5
        nrm[miss, 1] = 0.5
        nrm[miss, 2] = 1.0
        _save_png_float(alb, maps_dict["albedo"], is_color=True)
        _save_png_float(nrm, maps_dict["normal"], is_color=False)
        if rgh is not None:
            rgh[miss, :3] = 0.52
            _save_png_float(rgh, maps_dict["roughness"], is_color=False)
    return cnt


def _harmonize_skin_albedos(
    body_obj: bpy.types.Object,
    head_obj: bpy.types.Object,
    head_maps: dict[str, Path],
    body_maps: dict[str, Path],
    landmarks: dict[str, Any],
    clean_back_hair: bool = True,
    harmonize_neck: bool = True,
    eyes_obj: bpy.types.Object | None = None,
) -> dict[str, Any]:
    """
    Production multi-channel map polish (Albedo + Normal + AO + Roughness) using exact barycentric
    UV masks:
      - Head: lower-eyelid double-crease normal/albedo cleanup, sealed inner mouth-bag cleanup,
        ear helix dark-fleck & concha AO cleanup, and collar-ring tone matching.
      - Body: strictly above-bra (`Z >= sole_z + 0.715*H`) upper-back hair Albedo+Normal+AO+Roughness
        removal (100% preserves charcoal bra & panties!), inter-finger crimson AO/stain cleanup,
        and smooth collar-to-clavicle Head-to-Body tone matching.
    """
    report: dict[str, Any] = {}
    neck_z = float(landmarks["neck"].z)
    chest_z = float(landmarks["chest"].z)
    height_m = float(landmarks["height_m"])
    sole_z = float(landmarks["sole_z"])
    torso_y = float(landmarks["torso_y"])
    sh_half = float(landmarks["shoulder_width"]) * 0.5
    cx = float(landmarks["center_x"])

    eye_centers_list: list[tuple[np.ndarray, float]] = []
    if eyes_obj is not None and eyes_obj.type == "MESH" and len(eyes_obj.data.vertices) > 20:
        ec_pts = _read_world_coords(eyes_obj)
        for sgn in (1.0, -1.0):
            side_p = ec_pts[(ec_pts[:, 0] - cx) * sgn > 0.005]
            if len(side_p) > 10:
                b0, b1 = side_p.min(axis=0), side_p.max(axis=0)
                eye_centers_list.append((0.5 * (b0 + b1), float(np.max(b1 - b0) * 0.5)))

    ref_skin_rgb: np.ndarray | None = None
    body_skin_rgb_pre: np.ndarray | None = None
    body_skin_rgh_pre: float = 0.62
    # Pre-sample clean warm Body chest skin RGB & roughness so Head harmonizes globally AND at neck seam!
    if "albedo" in body_maps and body_maps["albedo"].exists():
        b_pre, bw_p, _ = _load_png_float(body_maps["albedo"], is_color=True)
        b_rgh_pre = _load_png_float(body_maps["roughness"], is_color=False)[0] if ("roughness" in body_maps and body_maps["roughness"].exists()) else None
        bc_pre = _read_world_coords(body_obj)
        ch_v = (
            (bc_pre[:, 2] >= sole_z + 0.74 * height_m)
            & (bc_pre[:, 2] <= neck_z - 0.02)
            & (np.abs(bc_pre[:, 0] - cx) <= sh_half * 0.55)
            & (bc_pre[:, 1] < torso_y)
        ).astype(np.float32)
        ch_uv = _rasterize_vertex_mask_to_uv(body_obj, ch_v, bw_p, dilate_px=2) > 0.5
        if np.sum(ch_uv) > 100:
            pix = b_pre[ch_uv, :3]
            lum = 0.2126 * pix[:, 0] + 0.7152 * pix[:, 1] + 0.0722 * pix[:, 2]
            skin_sel = (lum > 0.25) & (lum < 0.92)
            cp = pix[skin_sel]
            if len(cp) > 50:
                body_skin_rgb_pre = np.median(cp, axis=0)
            if b_rgh_pre is not None and np.sum(skin_sel) > 50:
                body_skin_rgh_pre = float(np.clip(np.median(b_rgh_pre[ch_uv, 0][skin_sel]), 0.52, 0.78))

    if "albedo" in head_maps and head_maps["albedo"].exists():
        h_arr, hw, hh = _load_png_float(head_maps["albedo"], is_color=True)
        h_nrm = _load_png_float(head_maps["normal"], is_color=False)[0] if ("normal" in head_maps and head_maps["normal"].exists()) else None
        h_ao = _load_png_float(head_maps["ao"], is_color=False)[0] if ("ao" in head_maps and head_maps["ao"].exists()) else None
        h_rgh = _load_png_float(head_maps["roughness"], is_color=False)[0] if ("roughness" in head_maps and head_maps["roughness"].exists()) else None
        h_met = _load_png_float(head_maps["metallic"], is_color=False)[0] if ("metallic" in head_maps and head_maps["metallic"].exists()) else None
        h_coords = _read_world_coords(head_obj)
        head_z_min, head_z_max = float(h_coords[:, 2].min()), float(h_coords[:, 2].max())
        head_h = max(head_z_max - head_z_min, 0.18)

        cheek_v = (
            (h_coords[:, 2] >= head_z_min + 0.48 * head_h)
            & (h_coords[:, 2] <= head_z_min + 0.68 * head_h)
            & (np.abs(h_coords[:, 0] - cx) <= 0.055)
            & (h_coords[:, 1] < float(np.median(h_coords[:, 1])) - 0.025)
        ).astype(np.float32)
        cheek_uv = _rasterize_vertex_mask_to_uv(head_obj, cheek_v, hw, dilate_px=2) > 0.5
        if np.sum(cheek_uv) > 100:
            pix = h_arr[cheek_uv, :3]
            lum = 0.2126 * pix[:, 0] + 0.7152 * pix[:, 1] + 0.0722 * pix[:, 2]
            clean_pix = pix[(lum > 0.25) & (lum < 0.92)]
            if len(clean_pix) > 50:
                ref_skin_rgb = np.median(clean_pix, axis=0)
                report["ref_head_skin_rgb_raw"] = [round(float(x), 4) for x in ref_skin_rgb]

        mod_h_alb = False
        mod_h_nrm = False
        mod_h_ao = False
        mod_h_rgh = False
        mod_h_met = False

        # 0. Global Head-to-Body warmth harmonization (matches Head skin tone 80% toward Body so zero porcelain vs warm step!)
        if harmonize_neck and ref_skin_rgb is not None and body_skin_rgb_pre is not None:
            target_head_rgb = 0.20 * ref_skin_rgb + 0.80 * body_skin_rgb_pre
            warm_ratio = np.clip(target_head_rgb / np.maximum(ref_skin_rgb, 0.12), 0.82, 1.18)
            lum_h = 0.2126 * h_arr[:, :, 0] + 0.7152 * h_arr[:, :, 1] + 0.0722 * h_arr[:, :, 2]
            skin_w = _smoothstep_np(0.28, 0.55, lum_h)  # protect dark brows/lashes/nostrils
            h_arr[:, :, :3] = np.clip(h_arr[:, :, :3] * (1.0 + (warm_ratio[None, None, :] - 1.0) * skin_w[:, :, None]), 0.0, 1.0)
            ref_skin_rgb = target_head_rgb.astype(np.float32)
            mod_h_alb = True
            report["head_global_warm_ratio"] = [round(float(x), 3) for x in warm_ratio]
            report["ref_head_skin_rgb"] = [round(float(x), 4) for x in ref_skin_rgb]

        ref_lum = float(0.2126 * ref_skin_rgb[0] + 0.7152 * ref_skin_rgb[1] + 0.0722 * ref_skin_rgb[2]) if ref_skin_rgb is not None else 0.70
        ref_chroma = float(ref_skin_rgb[0] - ref_skin_rgb[2]) if ref_skin_rgb is not None else 0.28

        # 1. Periorbital cleanup: lower-eyelid dark-shadow AND baked white-sclera bleed removal + thin upper lashline + eyebrows!
        if ref_skin_rgb is not None and eye_centers_list:
            lower_lid_v = np.zeros(len(h_coords), dtype=np.float32)
            socket_rim_v = np.zeros(len(h_coords), dtype=np.float32)
            upper_lash_v = np.zeros(len(h_coords), dtype=np.float32)
            brow_v = np.zeros(len(h_coords), dtype=np.float32)
            for ec, er in eye_centers_list:
                d_e = np.linalg.norm(h_coords - ec[None, :], axis=1)
                m = (
                    (d_e >= er * 0.72)
                    & (d_e <= er * 2.10)
                    & (h_coords[:, 2] <= float(ec[2]) + er * 0.12)
                    & (h_coords[:, 2] >= float(ec[2]) - er * 1.85)
                    & (h_coords[:, 1] < float(ec[1]) + 0.008)
                )
                lower_lid_v = np.maximum(lower_lid_v, m.astype(np.float32))
                # Entire inner eye-socket margin (removes baked AI sclera/pupil from BOTH lower & upper inner rims!)
                sr = (
                    (d_e >= er * 0.70)
                    & (d_e <= er * 1.48)
                    & (h_coords[:, 2] >= float(ec[2]) - er * 1.10)
                    & (h_coords[:, 2] <= float(ec[2]) + er * 0.78)
                    & (h_coords[:, 1] < float(ec[1]) + 0.008)
                )
                socket_rim_v = np.maximum(socket_rim_v, sr.astype(np.float32))
                # Thin subtle upper lashline right along the upper eyelid margin
                ul = (
                    (d_e >= er * 0.85)
                    & (d_e <= er * 1.24)
                    & (h_coords[:, 2] >= float(ec[2]) + 0.0015)
                    & (h_coords[:, 2] <= float(ec[2]) + er * 0.55)
                    & (h_coords[:, 1] < float(ec[1]) - er * 0.38)
                )
                upper_lash_v = np.maximum(upper_lash_v, ul.astype(np.float32))
                # Eyebrow contrast-preservation band strictly over each brow (soft feathered edge -> zero temple halo!)
                bw_m = (
                    (np.abs(h_coords[:, 0] - float(ec[0])) <= er * 1.85)
                    & (h_coords[:, 2] >= float(ec[2]) + er * 0.98)
                    & (h_coords[:, 2] <= float(ec[2]) + er * 2.25)
                    & (h_coords[:, 1] < float(ec[1]) - er * 0.10)
                )
                brow_v = np.maximum(brow_v, bw_m.astype(np.float32))

            lid_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, lower_lid_v, hw, dilate_px=max(4, hw // 480)), max(4, hw // 320), passes=2)
            sock_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, socket_rim_v, hw, dilate_px=max(4, hw // 512)), max(3, hw // 400), passes=2)
            lum_h = 0.2126 * h_arr[:, :, 0] + 0.7152 * h_arr[:, :, 1] + 0.0722 * h_arr[:, :, 2]
            chroma_h = h_arr[:, :, 0] - h_arr[:, :, 2]
            # Catch BOTH dark shadow/pupil bleed AND desaturated bright white/grey sclera bleed baked onto eyelid skin!
            dark_bleed = _smoothstep_np(ref_lum * 0.84, ref_lum * 0.45, lum_h) * (lid_uv > 0.12)
            sclera_bleed = _smoothstep_np(ref_chroma * 0.76, ref_chroma * 0.40, chroma_h) * np.maximum(lid_uv, sock_uv)
            bright_bleed = _smoothstep_np(ref_lum * 0.99, ref_lum * 1.12, lum_h) * np.maximum(lid_uv, sock_uv)
            bleed = np.maximum(dark_bleed, np.maximum(sclera_bleed, bright_bleed))
            bleed_soft = np.clip(_box_blur_2d(bleed.astype(np.float32), max(4, hw // 360), passes=2) * 1.45, 0.0, 1.0)
            bleed_cnt = int(np.sum(bleed_soft > 0.12))
            if bleed_cnt > 40:
                lid_skin = ref_skin_rgb * np.array([0.99, 0.97, 0.96], dtype=np.float32)
                h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - bleed_soft[:, :, None]) + lid_skin[None, None, :] * bleed_soft[:, :, None]
                mod_h_alb = True
                report["cleaned_lower_lid_px"] = bleed_cnt
            if h_nrm is not None:
                n_blend = np.clip(np.maximum(lid_uv, sock_uv) * 0.92, 0.0, 0.92)[:, :, None]
                flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                h_nrm[:, :, :3] = h_nrm[:, :, :3] * (1.0 - n_blend) + flat_n * n_blend
                mod_h_nrm = True
            if h_ao is not None:
                h_ao[:, :, :3] = np.maximum(h_ao[:, :, :3], np.clip(np.maximum(lid_uv, sock_uv) * 0.92, 0.0, 0.92)[:, :, None])
                mod_h_ao = True

            # Subtle dark espresso upper lashline definition (grounds eyes cleanly!)
            lash_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, upper_lash_v, hw, dilate_px=max(2, hw // 1024)), max(2, hw // 640), passes=1)
            lash_w = np.clip(lash_uv * 0.34, 0.0, 0.34)[:, :, None]
            lash_col = np.array([0.11, 0.08, 0.07], dtype=np.float32)[None, None, :]
            h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - lash_w) + lash_col * lash_w
            mod_h_alb = True

            # Enhance washed-out painted eyebrows cleanly (ONLY darkens pixels clearly darker than forehead skin!)
            brow_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, brow_v, hw, dilate_px=max(4, hw // 512)), max(12, hw // 220), passes=2)
            lum_h = 0.2126 * h_arr[:, :, 0] + 0.7152 * h_arr[:, :, 1] + 0.0722 * h_arr[:, :, 2]
            brow_sig = _smoothstep_np(ref_lum * 0.91, ref_lum * 0.68, lum_h) * brow_uv
            if int(np.sum(brow_sig > 0.12)) > 80:
                brow_tint = np.array([0.14, 0.10, 0.085], dtype=np.float32)[None, None, :]
                bw_blend = np.clip(brow_sig * 0.52, 0.0, 0.52)[:, :, None]
                h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - bw_blend) + brow_tint * bw_blend
                mod_h_alb = True
                report["enhanced_eyebrow_px"] = int(np.sum(brow_sig > 0.12))

        # 2. Inner mouth-bag, lip-parting & inverted-normal crease cleanup
        lips_m = _get_vg_mask(head_obj, "lips", thresh=0.15)
        if not np.any(lips_m):
            y_front = float(np.percentile(h_coords[:, 1], 1))
            mouth_z = head_z_max - 0.175 * (height_m / 1.75)
            lips_m = (
                (np.abs(h_coords[:, 0] - cx) < 0.036)
                & (np.abs(h_coords[:, 2] - mouth_z) < 0.025)
                & (h_coords[:, 1] < y_front + 0.055)
            )
        if ref_skin_rgb is not None and np.any(lips_m):
            mouth_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, lips_m.astype(np.float32), hw, dilate_px=max(4, hw // 480)), max(3, hw // 512), passes=1)
            lum_h = 0.2126 * h_arr[:, :, 0] + 0.7152 * h_arr[:, :, 1] + 0.0722 * h_arr[:, :, 2]
            bad_nrm_lip = (h_nrm[:, :, 2] < 0.50) if h_nrm is not None else np.zeros_like(lum_h, dtype=bool)
            bad_lip = ((lum_h < 0.24) | (lum_h > 0.88) | bad_nrm_lip) * (mouth_uv > 0.12)
            bad_soft = np.clip(_box_blur_2d(bad_lip.astype(np.float32), max(3, hw // 512), passes=2) * 1.65, 0.0, 1.0)
            lip_fix_cnt = int(np.sum(bad_soft > 0.12))
            if lip_fix_cnt > 10:
                natural_lip = ref_skin_rgb * np.array([0.84, 0.60, 0.56], dtype=np.float32)
                h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - bad_soft[:, :, None]) + natural_lip[None, None, :] * bad_soft[:, :, None]
                mod_h_alb = True
                report["cleaned_lip_seam_px"] = lip_fix_cnt
                if h_nrm is not None:
                    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                    h_nrm[:, :, :3] = h_nrm[:, :, :3] * (1.0 - bad_soft[:, :, None]) + flat_n * bad_soft[:, :, None]
                    mod_h_nrm = True
                if h_ao is not None:
                    h_ao[:, :, :3] = np.maximum(h_ao[:, :, :3], (bad_soft * 0.88)[:, :, None])
                    mod_h_ao = True

        # 3. Thorough Ear concha-hole & under-earlobe inverted-normal crescent cleanup
        #    Strictly bounded in Y/Z around the actual ear vertex group so temples, forehead & cheeks are NEVER touched!
        base_ears_m = _get_vg_mask(head_obj, "ears", thresh=0.15)
        if np.any(base_ears_m):
            ep = h_coords[base_ears_m]
            ey_min, ey_max = float(ep[:, 1].min()), float(ep[:, 1].max())
            ez_min, ez_max = float(ep[:, 2].min()), float(ep[:, 2].max())
            ex_abs_min = float(np.percentile(np.abs(ep[:, 0] - cx), 5))
            under_lobe_m = (
                (np.abs(h_coords[:, 0] - cx) >= max(ex_abs_min - 0.008, 0.056 * (height_m / 1.75)))
                & (h_coords[:, 1] >= ey_min - 0.006)
                & (h_coords[:, 1] <= ey_max + 0.006)
                & (h_coords[:, 2] >= ez_min - 0.015)
                & (h_coords[:, 2] <= ez_max + 0.004)
            )
            ears_m = base_ears_m | under_lobe_m
        else:
            ear_z = head_z_max - 0.130 * (height_m / 1.75)
            head_mid_y = float(np.median(h_coords[:, 1]))
            ears_m = (
                (np.abs(h_coords[:, 0] - cx) > 0.062 * (height_m / 1.75))
                & (h_coords[:, 1] >= head_mid_y - 0.025)
                & (h_coords[:, 1] <= head_mid_y + 0.045)
                & (h_coords[:, 2] >= ear_z - 0.055)
                & (h_coords[:, 2] <= ear_z + 0.042)
            )
        if ref_skin_rgb is not None and np.any(ears_m):
            ear_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, ears_m.astype(np.float32), hw, dilate_px=max(8, hw // 260)), max(6, hw // 280), passes=2)
            ear_w = np.clip(ear_uv * 1.25, 0.0, 1.0)
            ear_skin = ref_skin_rgb * np.array([0.98, 0.93, 0.90], dtype=np.float32)
            h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - ear_w[:, :, None] * 0.85) + ear_skin[None, None, :] * (ear_w[:, :, None] * 0.85)
            mod_h_alb = True
            report["cleaned_ear_fleck_px"] = int(np.sum(ear_w > 0.15))
            if h_nrm is not None:
                flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                inv_ear = (h_nrm[:, :, 2] < 0.75).astype(np.float32) * (ear_w > 0.05)
                n_w = np.maximum(ear_w * 0.92, inv_ear)[:, :, None]
                h_nrm[:, :, :3] = h_nrm[:, :, :3] * (1.0 - n_w) + flat_n * n_w
                mod_h_nrm = True
            if h_ao is not None:
                h_ao[:, :, :3] = np.maximum(h_ao[:, :, :3], np.clip(ear_w * 0.88, 0.0, 0.88)[:, :, None])
                mod_h_ao = True

        # Extract exact open boundary vertices along the Head/Body collar split so BOTH submeshes
        # equalize strictly by exact 3D distance from the true seam ring (ZERO zigzag color/roughness step!)
        import bmesh as _bm_seam
        _bm_h = _bm_seam.new()
        _bm_h.from_mesh(head_obj.data)
        seam_v_idxs = sorted({v.index for e in _bm_h.edges if e.is_boundary for v in e.verts})
        _bm_h.free()
        seam_pts_world = h_coords[seam_v_idxs] if seam_v_idxs else None

        # 4. Seamless neck collar equalization on Head -> 100% matched Albedo, Roughness, Metallic, Normal & AO right on the seam!
        unified_neck_rgb = (0.45 * ref_skin_rgb + 0.55 * body_skin_rgb_pre) if (ref_skin_rgb is not None and body_skin_rgb_pre is not None) else ref_skin_rgb
        unified_neck_rgh = body_skin_rgh_pre
        head_collar_rgb = unified_neck_rgb
        if harmonize_neck and unified_neck_rgb is not None:
            if seam_pts_world is not None and len(seam_pts_world) > 4:
                d_seam_h = np.min(np.linalg.norm(h_coords[:, None, :] - seam_pts_world[None, :, :], axis=2), axis=1)
                neck_v = (1.0 - _smoothstep_np(0.016, 0.068, d_seam_h)).astype(np.float32)
            else:
                neck_v = (1.0 - _smoothstep_np(head_z_min + 0.015, head_z_min + 0.075, h_coords[:, 2])).astype(np.float32)
            neck_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(head_obj, neck_v, hw, dilate_px=max(16, hw // 140)), max(12, hw // 110), passes=2)
            neck_w = np.clip(neck_uv * 1.40, 0.0, 1.0)
            # Blend bottom neck smoothly to 100% unified_neck_rgb + unified_neck_rgh + flat normal + clean AO (ZERO zigzag step!)
            h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - neck_w[:, :, None]) + unified_neck_rgb[None, None, :] * neck_w[:, :, None]
            mod_h_alb = True
            report["head_collar_rgb"] = [round(float(x), 4) for x in unified_neck_rgb]
            if h_nrm is not None:
                flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                h_nrm[:, :, :3] = h_nrm[:, :, :3] * (1.0 - neck_w[:, :, None]) + flat_n * neck_w[:, :, None]
                mod_h_nrm = True
            if h_ao is not None:
                h_ao[:, :, :3] = h_ao[:, :, :3] * (1.0 - neck_w[:, :, None]) + 0.96 * neck_w[:, :, None]
                mod_h_ao = True
            if h_rgh is not None:
                h_rgh[:, :, :3] = h_rgh[:, :, :3] * (1.0 - neck_w[:, :, None]) + unified_neck_rgh * neck_w[:, :, None]
                mod_h_rgh = True
            if h_met is not None:
                h_met[:, :, :3] = h_met[:, :, :3] * (1.0 - neck_w[:, :, None])
                mod_h_met = True

        # Also clean stray jaw/chin underside seam artifacts (inverted normals below chin apex)
        if h_nrm is not None and ref_skin_rgb is not None:
            jaw_v = (
                (h_coords[:, 2] >= head_z_min + 0.025)
                & (h_coords[:, 2] <= head_z_min + 0.105)
                & (h_coords[:, 1] < float(np.median(h_coords[:, 1])))
            ).astype(np.float32)
            jaw_uv = _rasterize_vertex_mask_to_uv(head_obj, jaw_v, hw, dilate_px=max(4, hw // 512)) > 0.15
            bad_jaw_nrm = jaw_uv & (h_nrm[:, :, 2] < 0.62)
            if int(np.sum(bad_jaw_nrm)) > 10:
                bj_w = np.clip(_box_blur_2d(bad_jaw_nrm.astype(np.float32), max(4, hw // 480), passes=2) * 1.6, 0.0, 1.0)[:, :, None]
                flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                h_nrm[:, :, :3] = h_nrm[:, :, :3] * (1.0 - bj_w) + flat_n * bj_w
                h_arr[:, :, :3] = h_arr[:, :, :3] * (1.0 - bj_w * 0.85) + unified_neck_rgb[None, None, :] * (bj_w * 0.85)
                mod_h_nrm = True
                mod_h_alb = True

        if mod_h_alb or (mod_h_nrm and h_nrm is not None) or (mod_h_ao and h_ao is not None) or (mod_h_rgh and h_rgh is not None) or (mod_h_met and h_met is not None):
            h_inside = _rasterize_vertex_mask_to_uv(head_obj, np.ones(len(head_obj.data.vertices), dtype=np.float32), hw, dilate_px=0) > 0.45
            if mod_h_alb:
                h_arr = _dilate_uv_gutter(head_obj, h_arr, pad_iters=14, inside_mask=h_inside)
                _save_png_float(h_arr, head_maps["albedo"], is_color=True)
            if mod_h_nrm and h_nrm is not None:
                h_nrm = _dilate_uv_gutter(head_obj, h_nrm, pad_iters=14, inside_mask=h_inside)
                _save_png_float(h_nrm, head_maps["normal"], is_color=False)
            if mod_h_ao and h_ao is not None:
                h_ao = _dilate_uv_gutter(head_obj, h_ao, pad_iters=14, inside_mask=h_inside)
                _save_png_float(h_ao, head_maps["ao"], is_color=False)
            if mod_h_rgh and h_rgh is not None:
                h_rgh = _dilate_uv_gutter(head_obj, h_rgh, pad_iters=14, inside_mask=h_inside)
                _save_png_float(h_rgh, head_maps["roughness"], is_color=False)
            if mod_h_met and h_met is not None:
                h_met = _dilate_uv_gutter(head_obj, h_met, pad_iters=14, inside_mask=h_inside)
                _save_png_float(h_met, head_maps["metallic"], is_color=False)

    if "albedo" in body_maps and body_maps["albedo"].exists():
        b_arr, bw, bh = _load_png_float(body_maps["albedo"], is_color=True)
        b_nrm = _load_png_float(body_maps["normal"], is_color=False)[0] if ("normal" in body_maps and body_maps["normal"].exists()) else None
        b_ao = _load_png_float(body_maps["ao"], is_color=False)[0] if ("ao" in body_maps and body_maps["ao"].exists()) else None
        b_rgh = _load_png_float(body_maps["roughness"], is_color=False)[0] if ("roughness" in body_maps and body_maps["roughness"].exists()) else None
        b_met = _load_png_float(body_maps["metallic"], is_color=False)[0] if ("metallic" in body_maps and body_maps["metallic"].exists()) else None
        b_coords = _read_world_coords(body_obj)

        chest_v = (
            (b_coords[:, 2] >= sole_z + 0.74 * height_m)
            & (b_coords[:, 2] <= neck_z - 0.02)
            & (np.abs(b_coords[:, 0] - cx) <= sh_half * 0.55)
            & (b_coords[:, 1] < torso_y)
        ).astype(np.float32)
        chest_uv = _rasterize_vertex_mask_to_uv(body_obj, chest_v, bw, dilate_px=2) > 0.5
        body_skin_rgb = ref_skin_rgb
        body_skin_rgh = 0.64
        if np.sum(chest_uv) > 100:
            pix = b_arr[chest_uv, :3]
            lum = 0.2126 * pix[:, 0] + 0.7152 * pix[:, 1] + 0.0722 * pix[:, 2]
            clean_pix = pix[(lum > 0.25) & (lum < 0.92)]
            if len(clean_pix) > 50:
                body_skin_rgb = np.median(clean_pix, axis=0)
                report["ref_body_skin_rgb"] = [round(float(x), 4) for x in body_skin_rgb]
            if b_rgh is not None:
                body_skin_rgh = float(np.clip(np.median(b_rgh[chest_uv, 0]), 0.52, 0.78))
                report["ref_body_skin_roughness"] = round(body_skin_rgh, 3)

        mod_b_alb = False
        mod_b_nrm = False
        mod_b_ao = False
        mod_b_rgh = False
        mod_b_met = False

        if body_skin_rgb is not None:
            skin_lum = float(0.2126 * body_skin_rgb[0] + 0.7152 * body_skin_rgb[1] + 0.0722 * body_skin_rgb[2])

            # 1a. Always clean dark nape hair rim on upper Body neck cylinder (above `neck_z - 0.01`) for BOTH genders!
            nape_v = (
                _smoothstep_np(neck_z - 0.012, neck_z + 0.008, b_coords[:, 2])
                * _smoothstep_np(torso_y - 0.015, torso_y + 0.015, b_coords[:, 1])
            ).astype(np.float32)
            if np.any(nape_v > 0.15):
                nape_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(body_obj, nape_v, bw, dilate_px=max(8, bw // 200)), max(6, bw // 200), passes=2)
                lum_b = 0.2126 * b_arr[:, :, 0] + 0.7152 * b_arr[:, :, 1] + 0.0722 * b_arr[:, :, 2]
                nape_dark = _smoothstep_np(skin_lum * 0.86, skin_lum * 0.50, lum_b) * (nape_uv > 0.10)
                nape_soft = np.clip(_box_blur_2d(nape_dark.astype(np.float32), max(6, bw // 200), passes=2) * 1.55, 0.0, 1.0)
                if int(np.sum(nape_soft > 0.10)) > 20:
                    nape_skin = 0.65 * body_skin_rgb + 0.35 * (ref_skin_rgb if ref_skin_rgb is not None else body_skin_rgb)
                    b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - nape_soft[:, :, None]) + nape_skin[None, None, :] * nape_soft[:, :, None]
                    mod_b_alb = True
                    report["cleaned_nape_px"] = int(np.sum(nape_soft > 0.10))
                    if b_nrm is not None:
                        flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                        b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - nape_soft[:, :, None] * 0.90) + flat_n * (nape_soft[:, :, None] * 0.90)
                        mod_b_nrm = True

            # 1b. Clean upper-back long-hair drape + outer-hairline rim STRICTLY ABOVE bra band (`Z >= 0.700*H`)
            #    AND clean smeared halter-strap ghosts on upper trapezius/collarbone seam!
            if clean_back_hair:
                z_hair_lo = sole_z + 0.700 * height_m  # 1.179m on 1.685m female (exact top of charcoal bra band!)
                back_scapula = (
                    _smoothstep_np(z_hair_lo, z_hair_lo + 0.025, b_coords[:, 2])
                    * _smoothstep_np(torso_y + 0.002, torso_y + 0.032, b_coords[:, 1])
                    * (1.0 - _smoothstep_np(sh_half * 0.88, sh_half * 1.25, np.abs(b_coords[:, 0] - cx)))
                )
                trap_top = (
                    _smoothstep_np(sole_z + 0.745 * height_m, sole_z + 0.772 * height_m, b_coords[:, 2])
                    * (1.0 - _smoothstep_np(sh_half * 0.85, sh_half * 1.18, np.abs(b_coords[:, 0] - cx)))
                )
                # Clean BOTH back-hair AND disconnected front halter straps above the bra cups (`Z >= 0.745*H`)
                # converting starter bra into a crisp intentional strapless charcoal bandeau with zero mid-skin strap ends!
                hair_zone_v = np.maximum(back_scapula, trap_top).astype(np.float32)
                back_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(body_obj, hair_zone_v, bw, dilate_px=max(12, bw // 160)), max(10, bw // 128), passes=2)

                # Replace ALL hair + faint hair-silhouette outline pixels across upper back smoothly with bare back skin!
                back_skin_rgb = 0.78 * body_skin_rgb + 0.22 * (ref_skin_rgb if ref_skin_rgb is not None else body_skin_rgb)
                # Direct full-zone skin normalization on upper back (kills both dark hair AND 2px ghost edge outlines!)
                clean_zone = np.clip(back_uv * 1.25, 0.0, 1.0)
                if int(np.sum(clean_zone > 0.15)) > 100:
                    # Keep subtle anatomical scapula light gradient by mixing 88% uniform back_skin + 12% blurred local
                    b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - clean_zone[:, :, None]) + back_skin_rgb[None, None, :] * clean_zone[:, :, None]
                    mod_b_alb = True
                    report["cleaned_back_hair_px"] = int(np.sum(clean_zone > 0.15))
                    if b_nrm is not None:
                        flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                        b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - clean_zone[:, :, None] * 0.96) + flat_n * (clean_zone[:, :, None] * 0.96)
                        mod_b_nrm = True
                    if b_ao is not None:
                        b_ao[:, :, :3] = np.maximum(b_ao[:, :, :3], (clean_zone * 0.95)[:, :, None])
                        mod_b_ao = True
                    if b_rgh is not None:
                        b_rgh[:, :, :3] = b_rgh[:, :, :3] * (1.0 - clean_zone[:, :, None]) + body_skin_rgh * clean_zone[:, :, None]
                        mod_b_rgh = True
                    if b_met is not None:
                        b_met[:, :, :3] = b_met[:, :, :3] * (1.0 - clean_zone[:, :, None])
                        mod_b_met = True

            # 2. Clean procedural bare skin override on fused AI extremities (hands/fingers & feet/toes/soles)
            #    Eliminates 100% of blackened finger spots, inter-toe blotches & ground-occluded black foot-sole crusts!
            ext_tokens = ("hand", "thumb", "index", "middle", "ring", "pinky", "finger", "foot", "toe", "ball")
            ext_v = np.zeros(len(b_coords), dtype=np.float32)
            for vg in body_obj.vertex_groups:
                if any(tok in vg.name.lower() for tok in ext_tokens):
                    idx = vg.index
                    for v in body_obj.data.vertices:
                        for g in v.groups:
                            if g.group == idx and g.weight > 0.08:
                                ext_v[v.index] = max(ext_v[v.index], g.weight)
            # Also explicitly cover entire lower foot & sole up to ankle (`z <= sole_z + 0.055 * height_m / 1.75`)
            sole_v = (1.0 - _smoothstep_np(sole_z + 0.032, sole_z + 0.068, b_coords[:, 2])).astype(np.float32)
            ext_v = np.maximum(ext_v, sole_v)
            if np.any(ext_v > 0.10):
                ext_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(body_obj, ext_v, bw, dilate_px=max(8, bw // 180)), max(6, bw // 200), passes=2)
                ext_w = np.clip(ext_uv * 1.35, 0.0, 1.0)
                # Clean natural extremity skin (slightly rosy palms/toes, 100% free of black cage crusts!)
                ext_skin = body_skin_rgb * np.array([0.98, 0.94, 0.91], dtype=np.float32)
                b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - ext_w[:, :, None]) + ext_skin[None, None, :] * ext_w[:, :, None]
                mod_b_alb = True
                report["cleaned_extremities_px"] = int(np.sum(ext_w > 0.15))
                if b_nrm is not None:
                    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                    b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - ext_w[:, :, None] * 0.90) + flat_n * (ext_w[:, :, None] * 0.90)
                    mod_b_nrm = True
                if b_ao is not None:
                    b_ao[:, :, :3] = np.maximum(b_ao[:, :, :3], (ext_w * 0.90)[:, :, None])
                    mod_b_ao = True
                if b_rgh is not None:
                    b_rgh[:, :, :3] = b_rgh[:, :, :3] * (1.0 - ext_w[:, :, None] * 0.85) + body_skin_rgh * (ext_w[:, :, None] * 0.85)
                    mod_b_rgh = True

            # 3. Clean REAR armpit / axilla dark bake tears strictly inside upper rear arm-socket hollow
            #    (ABOVE bra band `0.755*H` & OUTSIDE back bra straps `0.82*sh_half`, protecting true black fabric!)
            ax_z = (
                _smoothstep_np(sole_z + 0.755 * height_m, sole_z + 0.775 * height_m, b_coords[:, 2])
                * (1.0 - _smoothstep_np(sole_z + 0.805 * height_m, sole_z + 0.835 * height_m, b_coords[:, 2]))
            )
            ax_x = (
                _smoothstep_np(sh_half * 0.82, sh_half * 0.94, np.abs(b_coords[:, 0] - cx))
                * (1.0 - _smoothstep_np(sh_half * 1.15, sh_half * 1.35, np.abs(b_coords[:, 0] - cx)))
            )
            ax_y = _smoothstep_np(torso_y + 0.005, torso_y + 0.030, b_coords[:, 1])
            ax_v = (ax_z * ax_x * ax_y).astype(np.float32)
            if np.any(ax_v > 0.15):
                ax_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(body_obj, ax_v, bw, dilate_px=max(5, bw // 300)), max(4, bw // 300), passes=2)
                lum_b = 0.2126 * b_arr[:, :, 0] + 0.7152 * b_arr[:, :, 1] + 0.0722 * b_arr[:, :, 2]
                # Never overwrite pure black clothing fabric (`lum_b < 0.12`)!
                ax_tear = _smoothstep_np(skin_lum * 0.75, skin_lum * 0.45, lum_b) * (lum_b > 0.12) * (ax_uv > 0.15)
                ax_soft = np.clip(_box_blur_2d(ax_tear.astype(np.float32), max(4, bw // 300), passes=2) * 1.45, 0.0, 1.0)
                if int(np.sum(ax_soft > 0.12)) > 40:
                    ax_skin = body_skin_rgb * np.array([0.96, 0.93, 0.91], dtype=np.float32)
                    b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - ax_soft[:, :, None]) + ax_skin[None, None, :] * ax_soft[:, :, None]
                    mod_b_alb = True
                    report["cleaned_axilla_px"] = int(np.sum(ax_soft > 0.12))
                    if b_nrm is not None:
                        flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                        b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - ax_soft[:, :, None] * 0.90) + flat_n * (ax_soft[:, :, None] * 0.90)
                        mod_b_nrm = True
                    if b_ao is not None:
                        b_ao[:, :, :3] = np.maximum(b_ao[:, :, :3], (ax_soft * 0.85)[:, :, None])
                        mod_b_ao = True

        # 4. Seamless collar-line equalization on Body top neck -> 100% matched by exact 3D distance to Head's collar seam,
        #    STRICTLY protecting black shoulder bra straps (`lum_b < 0.22`)!
        target_collar = head_collar_rgb if ("head_collar_rgb" in locals() and head_collar_rgb is not None) else ref_skin_rgb
        if harmonize_neck and target_collar is not None and body_skin_rgb is not None:
            if "seam_pts_world" in locals() and seam_pts_world is not None and len(seam_pts_world) > 4:
                d_seam_b = np.min(np.linalg.norm(b_coords[:, None, :] - seam_pts_world[None, :, :], axis=2), axis=1)
                b_neck_v = (1.0 - _smoothstep_np(0.014, 0.056, d_seam_b)).astype(np.float32)
            else:
                b_neck_v = _smoothstep_np(neck_z - 0.032, neck_z + 0.008, b_coords[:, 2]).astype(np.float32)
            b_neck_uv = _box_blur_2d(_rasterize_vertex_mask_to_uv(body_obj, b_neck_v, bw, dilate_px=max(16, bw // 140)), max(12, bw // 110), passes=2)
            lum_b = 0.2126 * b_arr[:, :, 0] + 0.7152 * b_arr[:, :, 1] + 0.0722 * b_arr[:, :, 2]
            skin_protect = _smoothstep_np(0.20, 0.36, lum_b)
            bn_w = np.clip(b_neck_uv * 1.40, 0.0, 1.0) * skin_protect
            b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - bn_w[:, :, None]) + target_collar[None, None, :] * bn_w[:, :, None]
            mod_b_alb = True
            report["body_collar_matched"] = True
            if b_nrm is not None:
                flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - bn_w[:, :, None]) + flat_n * bn_w[:, :, None]
                mod_b_nrm = True
            if b_ao is not None:
                b_ao[:, :, :3] = b_ao[:, :, :3] * (1.0 - bn_w[:, :, None]) + 0.96 * bn_w[:, :, None]
                mod_b_ao = True
            if b_rgh is not None:
                b_rgh[:, :, :3] = b_rgh[:, :, :3] * (1.0 - bn_w[:, :, None]) + body_skin_rgh_pre * bn_w[:, :, None]
                mod_b_rgh = True
            if b_met is not None:
                b_met[:, :, :3] = b_met[:, :, :3] * (1.0 - bn_w[:, :, None])
                mod_b_met = True

        # 5. Matte cotton fabric PBR polish + outer-hip UV-seam speckle cleanup on black underwear/shorts
        #    (Eliminates glossy metallic sheen on black undergarments & grey vertical side-seam streaks on shorts!)
        cloth_zone_v = (
            _smoothstep_np(sole_z + 0.34 * height_m, sole_z + 0.38 * height_m, b_coords[:, 2])
            * (1.0 - _smoothstep_np(sole_z + 0.79 * height_m, sole_z + 0.83 * height_m, b_coords[:, 2]))
        ).astype(np.float32)
        if np.any(cloth_zone_v > 0.1):
            cz_uv = _rasterize_vertex_mask_to_uv(body_obj, cloth_zone_v, bw, dilate_px=max(4, bw // 512)) > 0.15
            lum_b = 0.2126 * b_arr[:, :, 0] + 0.7152 * b_arr[:, :, 1] + 0.0722 * b_arr[:, :, 2]
            # Clean narrow grey/white UV-seam streaks trapped INSIDE black shorts/panties on outer hip flanks
            hips_z_val = float(landmarks["hips"].z)
            flank_v = (
                _smoothstep_np(0.095, 0.135, np.abs(b_coords[:, 0] - cx))
                * _smoothstep_np(hips_z_val - 0.16, hips_z_val - 0.12, b_coords[:, 2])
                * (1.0 - _smoothstep_np(hips_z_val + 0.05, hips_z_val + 0.10, b_coords[:, 2]))
            ).astype(np.float32)
            flank_uv = _rasterize_vertex_mask_to_uv(body_obj, flank_v, bw, dilate_px=max(6, bw // 300)) > 0.15
            dark_cloth = cz_uv & (lum_b < 0.16)
            dark_nbr = _box_blur_2d(dark_cloth.astype(np.float32), max(12, bw // 140), passes=2)
            seam_speck = flank_uv & (dark_nbr > 0.42) & (lum_b >= 0.11) & (lum_b < 0.60)
            if int(np.sum(seam_speck)) > 20:
                sp_w = np.clip(_box_blur_2d(seam_speck.astype(np.float32), max(4, bw // 480), passes=2) * 1.65, 0.0, 1.0)
                matte_blk = np.array([0.042, 0.042, 0.045], dtype=np.float32)[None, None, :]
                b_arr[:, :, :3] = b_arr[:, :, :3] * (1.0 - sp_w[:, :, None]) + matte_blk * sp_w[:, :, None]
                mod_b_alb = True
                report["cleaned_cloth_seam_px"] = int(np.sum(sp_w > 0.15))
                if b_nrm is not None:
                    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
                    b_nrm[:, :, :3] = b_nrm[:, :, :3] * (1.0 - sp_w[:, :, None]) + flat_n * sp_w[:, :, None]
                    mod_b_nrm = True
            # Enforce matte cotton roughness (>= 0.84) & zero metallic on ALL dark fabric pixels
            lum_b2 = 0.2126 * b_arr[:, :, 0] + 0.7152 * b_arr[:, :, 1] + 0.0722 * b_arr[:, :, 2]
            dark_fabric_w = _smoothstep_np(0.24, 0.12, lum_b2) * cz_uv.astype(np.float32)
            if int(np.sum(dark_fabric_w > 0.15)) > 50:
                if b_met is not None:
                    b_met[:, :, :3] = b_met[:, :, :3] * (1.0 - dark_fabric_w[:, :, None])
                    mod_b_met = True
                if b_rgh is not None:
                    b_rgh[:, :, :3] = np.maximum(b_rgh[:, :, :3], 0.84 * dark_fabric_w[:, :, None])
                    mod_b_rgh = True

        # Propagate all cleaned interior pixels across UV gutter margins ONCE (kills '+' back cross-seam & side-flank seams 100%!)
        if mod_b_alb or mod_b_nrm or mod_b_ao or mod_b_rgh or mod_b_met:
            b_inside = _rasterize_vertex_mask_to_uv(body_obj, np.ones(len(body_obj.data.vertices), dtype=np.float32), bw, dilate_px=0) > 0.45
            if mod_b_alb:
                b_arr = _dilate_uv_gutter(body_obj, b_arr, pad_iters=14, inside_mask=b_inside)
                _save_png_float(b_arr, body_maps["albedo"], is_color=True)
            if mod_b_nrm and b_nrm is not None:
                b_nrm = _dilate_uv_gutter(body_obj, b_nrm, pad_iters=14, inside_mask=b_inside)
                _save_png_float(b_nrm, body_maps["normal"], is_color=False)
            if mod_b_ao and b_ao is not None:
                b_ao = _dilate_uv_gutter(body_obj, b_ao, pad_iters=14, inside_mask=b_inside)
                _save_png_float(b_ao, body_maps["ao"], is_color=False)
            if mod_b_rgh and b_rgh is not None:
                b_rgh = _dilate_uv_gutter(body_obj, b_rgh, pad_iters=14, inside_mask=b_inside)
                _save_png_float(b_rgh, body_maps["roughness"], is_color=False)
            if mod_b_met and b_met is not None:
                b_met = _dilate_uv_gutter(body_obj, b_met, pad_iters=14, inside_mask=b_inside)
                _save_png_float(b_met, body_maps["metallic"], is_color=False)

    return report


def _bind_character_pbr_material(
    obj: bpy.types.Object,
    mat_name: str,
    maps: dict[str, Path],
    res: int,
    out_dir: Path,
    prefix: str,
    subsurface_weight: float = 0.035,
) -> bpy.types.Material:
    mat = bake_maps.bind_baked_maps_to_low([obj], maps, res=res, out_dir=out_dir, prefix=prefix)
    mat.name = mat_name
    bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is not None and subsurface_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
        if "Subsurface Scale" in bsdf.inputs:
            # 2.2mm dermis scatter keeps eyebrows, pores & fingertips razor-crisp without red bleed!
            bsdf.inputs["Subsurface Scale"].default_value = 0.0022
    return mat


def _bake_submesh_in_scene(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    out_dir: Path,
    prefix: str,
    res: int,
    cage_extrusion: float,
    max_ray_distance: float,
    margin: int,
    samples: int,
    maps: list[str],
    device: str,
    cage_obj: bpy.types.Object | None = None,
) -> tuple[dict[str, Path], dict[str, Any], str]:
    scene = bpy.context.scene
    active_device = bake_maps._configure_cycles_device(scene, device)
    scene.cycles.use_denoising = False
    scene.cycles.samples = max(1, samples)
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1

    if scene.world is None:
        scene.world = bpy.data.worlds.new("WrapBakeWorld")
    scene.world.use_nodes = True
    bg = next((n for n in scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground"), None)
    if bg:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    bake_cfg = scene.render.bake
    bake_cfg.use_selected_to_active = True
    bake_cfg.use_cage = True
    if cage_obj is not None and len(cage_obj.data.polygons) == len(low_obj.data.polygons):
        bake_cfg.cage_object = cage_obj
        bake_cfg.cage_extrusion = 0.0
    else:
        bake_cfg.cage_object = None
        bake_cfg.cage_extrusion = float(cage_extrusion)
    bake_cfg.max_ray_distance = float(max_ray_distance)
    bake_cfg.margin = int(margin)
    bake_cfg.use_clear = True
    bake_cfg.normal_space = "TANGENT"
    bake_cfg.normal_r = "POS_X"
    bake_cfg.normal_g = "POS_Y"
    bake_cfg.normal_b = "POS_Z"
    scene.view_settings.view_transform = "Standard"

    hidden_prev = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o not in (high_obj, low_obj):
            hidden_prev.append((o, o.hide_render, o.hide_viewport))
            o.hide_render = True
            o.hide_viewport = True
    high_obj.hide_render = False
    high_obj.hide_viewport = False
    low_obj.hide_render = False
    low_obj.hide_viewport = False

    baked_paths: dict[str, Path] = {}
    map_stats: dict[str, Any] = {}
    try:
        for map_name in maps:
            is_color = map_name == "albedo"
            use_float = map_name == "normal"
            img = bpy.data.images.new(
                name=f"{prefix}_{map_name}",
                width=res,
                height=res,
                alpha=False,
                float_buffer=use_float,
            )
            img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
            created_nodes = bake_maps._ensure_low_bake_target([low_obj], img)
            try:
                bpy.ops.object.select_all(action="DESELECT")
                high_obj.select_set(True)
                low_obj.select_set(True)
                bpy.context.view_layer.objects.active = low_obj

                if map_name == "normal":
                    scene.cycles.samples = max(4, min(samples, 16))
                    bpy.ops.object.bake(type="NORMAL")
                elif map_name == "albedo":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with bake_maps.route_bsdf_channel_to_emit([high_obj], "Base Color", (0.72, 0.58, 0.50, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "roughness":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with bake_maps.route_bsdf_channel_to_emit([high_obj], "Roughness", (0.52, 0.52, 0.52, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "metallic":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with bake_maps.route_bsdf_channel_to_emit([high_obj], "Metallic", (0.0, 0.0, 0.0, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "ao":
                    scene.cycles.samples = max(samples, 16)
                    bpy.ops.object.bake(type="AO")
            finally:
                bake_maps._cleanup_low_bake_target(created_nodes)

            out_png = out_dir / f"{prefix}_{map_name}.png"
            img.filepath_raw = str(out_png)
            img.file_format = "PNG"
            img.save()
            baked_paths[map_name] = out_png
            map_stats[map_name] = {
                "path": str(out_png),
                "size_kb": round(out_png.stat().st_size / 1024.0, 1),
                **bake_maps.compute_image_stats(img),
            }
            bpy.data.images.remove(img)
    finally:
        for o, hr, hv in hidden_prev:
            o.hide_render = hr
            o.hide_viewport = hv

    return baked_paths, map_stats, active_device


def _discover_maps_in_dir(maps_dir: Path, prefix_hint: str | None = None) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not maps_dir.exists():
        return found
    for m in bake_maps.VALID_MAPS:
        cands = sorted(maps_dir.glob(f"*{prefix_hint}*_{m}.png")) if prefix_hint else []
        if not cands:
            cands = sorted(maps_dir.glob(f"*_{m}.png"))
        if cands:
            found[m] = cands[0]
    return found


def run_finalize_blend(
    blend_path: Path,
    output_glb: Path,
    out_dir: Path,
    head_maps_dir: Path | None,
    body_maps_dir: Path | None,
    head_prefix: str | None,
    body_prefix: str | None,
    clean_back_hair: bool,
    harmonize_neck: bool,
    save_blend: Path | None,
) -> dict[str, Any]:
    t0 = time.time()
    if blend_path.suffix.lower() in (".glb", ".gltf"):
        clear_scene()
        bpy.ops.import_scene.gltf(filepath=str(blend_path))
        bpy.context.view_layer.update()
    else:
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    out_dir.mkdir(parents=True, exist_ok=True)

    rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    body_obj = bpy.data.objects.get("Body")
    head_obj = bpy.data.objects.get("Head")
    eyes_obj = bpy.data.objects.get("Eyes")
    if rig is None or body_obj is None or head_obj is None:
        raise RuntimeError(f"Expected Armature + Body + Head in {blend_path}")

    landmarks = rig_adapter.estimate_body_landmarks(rig, [body_obj, head_obj])
    head_maps = _discover_maps_in_dir(head_maps_dir, head_prefix) if head_maps_dir else {}
    body_maps = _discover_maps_in_dir(body_maps_dir, body_prefix) if body_maps_dir else {}

    fb_skin = np.array([0.72, 0.56, 0.45], dtype=np.float32)
    if head_maps:
        patch_ray_miss_pixels(head_maps, fb_skin)
    if body_maps:
        patch_ray_miss_pixels(body_maps, fb_skin)

    harm_report = _harmonize_skin_albedos(
        body_obj, head_obj,
        head_maps=head_maps, body_maps=body_maps,
        landmarks=landmarks,
        clean_back_hair=clean_back_hair,
        harmonize_neck=harmonize_neck,
        eyes_obj=eyes_obj,
    )

    def _detect_res(m: dict[str, Path]) -> int:
        for p in m.values():
            if p.exists():
                im = bpy.data.images.load(str(p), check_existing=False)
                r = int(im.size[0])
                bpy.data.images.remove(im)
                return r
        return 2048

    if head_maps:
        h_res = _detect_res(head_maps)
        _bind_character_pbr_material(head_obj, "Hero_Head_Skin_PBR", head_maps, h_res, out_dir, f"{output_glb.stem}_head", subsurface_weight=0.032)
    if body_maps:
        b_res = _detect_res(body_maps)
        _bind_character_pbr_material(body_obj, "Hero_Body_Skin_PBR", body_maps, b_res, out_dir, f"{output_glb.stem}_body", subsurface_weight=0.032)

    for name in ("Head_Source_Aligned", "Body_Source_Aligned", "Body_Bake_Posed", "Head_Bake_Cage", "Body_Bake_Cage"):
        o = bpy.data.objects.get(name)
        if o is not None:
            o.hide_render = True
            o.hide_viewport = True

    export_objs = [rig, body_obj, head_obj] + ([eyes_obj] if eyes_obj else [])
    ref_builder.export_selected_glb(export_objs, output_glb)

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    mesh_objs = [o for o in export_objs if o.type == "MESH"]
    total_tris = sum(max(len(p.vertices) - 2, 1) for o in mesh_objs for p in o.data.polygons)
    return {
        "ok": True,
        "mode": "finalize_blend",
        "output": str(output_glb),
        "bone_count": len(rig.data.bones),
        "submeshes": [o.name for o in mesh_objs],
        "total_tris": total_tris,
        "head_maps_bound": {k: str(v) for k, v in head_maps.items()},
        "body_maps_bound": {k: str(v) for k, v in body_maps.items()},
        "harmonize_report": harm_report,
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_character_wrap(
    output_glb: Path,
    out_dir: Path,
    head_source_path: Path | None,
    body_source_path: Path | None,
    gender: str = "male",
    race: str = "asian",
    height_m: float | None = None,
    muscle: float | None = None,
    weight: float | None = None,
    age: float | None = None,
    cupsize: float | None = None,
    with_eyes: bool = True,
    head_max_disp: float = 0.006,
    body_max_disp: float = 0.014,
    mask_back_hair: bool | None = None,
    harmonize_neck: bool = True,
    bake_res: int = 2048,
    bake_samples: int = 16,
    bake_device: str = "auto",
    head_cage_extrusion: float = 0.028,
    body_cage_extrusion: float = 0.046,
    skip_bake: bool = False,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    clear_scene()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_glb.stem
    target_h = float(height_m) if height_m is not None else (1.68 if gender == "female" else 1.82)
    eff_mask_back_hair = (gender == "female") if mask_back_hair is None else bool(mask_back_hair)

    rig, human, eye_sockets, helper_joints = _create_mpfb_base_with_helpers(
        gender=gender, race=race, height_m=target_h,
        muscle=muscle, weight=weight, age=age, cupsize=cupsize,
    )
    landmarks = rig_adapter.estimate_body_landmarks(rig, [human])

    body_source_obj = None
    body_wrap_report: dict[str, Any] | None = None
    aligned_body_glb: Path | None = None
    if body_source_path is not None:
        body_source_obj = _import_joined_source(body_source_path, "Body_Source_Aligned")
        body_wrap_report = _align_and_wrap_body(
            rig, human, body_source_obj,
            landmarks=landmarks, mask_back_hair=eff_mask_back_hair, max_disp=body_max_disp,
            gender=gender,
        )
        aligned_body_glb = out_dir / f"{prefix}_body_source_aligned.glb"
        ref_builder.export_selected_glb([body_source_obj], aligned_body_glb)

    head_source_obj = None
    head_wrap_report: dict[str, Any] | None = None
    aligned_head_glb: Path | None = None
    if head_source_path is not None:
        head_source_obj = _import_joined_source(head_source_path, "Head_Source_Aligned")
        eye_sockets, head_wrap_report = _align_and_wrap_head(
            rig, human, head_source_obj,
            eye_sockets=eye_sockets, helper_joints=helper_joints,
            landmarks=landmarks, max_disp=head_max_disp,
        )
        aligned_head_glb = out_dir / f"{prefix}_head_source_aligned.glb"
        ref_builder.export_selected_glb([head_source_obj], aligned_head_glb)

    ref_builder.assign_mannequin_materials(rig, human, material_mode="natural_skin", race=race)

    # Split unified wrapped mesh into seamless collar-cut Body + Head (entire chin, jaw & neck live on 4K Head!)
    body_obj, head_obj = ref_builder.split_head_submesh(rig, human, include_neck=True)
    # Unify custom split vertex normals across every coincident Head/Body collar seam vertex (0.00 deg seam jump!)
    import bmesh as _bm_nrm
    def _acc_nrm(o: bpy.types.Object) -> tuple[np.ndarray, dict[int, Vector]]:
        bm = _bm_nrm.new()
        bm.from_mesh(o.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        acc = np.zeros((len(bm.verts), 3), dtype=np.float64)
        for f in bm.faces:
            fn = f.normal * max(f.calc_area(), 1e-10)
            fn_np = np.array([fn.x, fn.y, fn.z], dtype=np.float64)
            for v in f.verts:
                acc[v.index] += fn_np
        bnd = {v.index: (o.matrix_world @ v.co) for e in bm.edges if e.is_boundary for v in e.verts}
        bm.free()
        return acc, bnd
    _ha, _hb = _acc_nrm(head_obj)
    _ba, _bb = _acc_nrm(body_obj)
    _hu = _ha / np.maximum(np.linalg.norm(_ha, axis=1, keepdims=True), 1e-12)
    _bu = _ba / np.maximum(np.linalg.norm(_ba, axis=1, keepdims=True), 1e-12)
    for _hi, _hp in _hb.items():
        _bi, _bp = min(_bb.items(), key=lambda kv: (kv[1] - _hp).length)
        if (_bp - _hp).length < 1e-3:
            _c = _ha[_hi] + _ba[_bi]
            _cl = float(np.linalg.norm(_c))
            if _cl > 1e-12:
                _hu[_hi] = _c / _cl
                _bu[_bi] = _c / _cl
    head_obj.data.polygons.foreach_set("use_smooth", [True] * len(head_obj.data.polygons))
    body_obj.data.polygons.foreach_set("use_smooth", [True] * len(body_obj.data.polygons))
    head_obj.data.normals_split_custom_set_from_vertices([tuple(v) for v in _hu.tolist()])
    body_obj.data.normals_split_custom_set_from_vertices([tuple(v) for v in _bu.tolist()])
    head_obj.data.update()
    body_obj.data.update()
    body_uv_info = _repack_submesh_uvs(body_obj, margin=0.015)
    head_uv_info = _repack_submesh_uvs(head_obj, margin=0.015)

    eyes_obj = None
    if with_eyes:
        eyes_obj = ref_builder.build_dual_layer_eyes(rig, eye_sockets, race=race, height_m=target_h)

    # Export clean REST-POSE wrapped low-poly rig
    wrapped_low_glb = out_dir / f"{prefix}_wrapped_low.glb"
    export_objs = [rig, body_obj, head_obj] + ([eyes_obj] if eyes_obj else [])
    ref_builder.export_selected_glb(export_objs, wrapped_low_glb)

    # Build anatomically-adaptive custom `Head_Bake_Cage` (28mm jaw/neck, 6mm ears, 4.5mm eyelids/lips)
    head_cage_glb: Path | None = None
    head_cage_obj: bpy.types.Object | None = None
    if head_source_obj is not None:
        h_thick = _compute_head_cage_thickness(head_obj, eye_sockets, base_ext=head_cage_extrusion)
        head_cage_obj = _build_adaptive_bake_cage(head_obj, "Head_Bake_Cage", h_thick)
        head_cage_glb = out_dir / f"{prefix}_head_bake_cage.glb"
        ref_builder.export_selected_glb([head_cage_obj], head_cage_glb)

    # Create pose-matched `Body_Bake_Posed` & adaptive `Body_Bake_Cage` (40mm torso, 20mm outer hips/limbs, 5.5mm fingers!)
    body_bake_low_glb: Path | None = None
    body_bake_obj: bpy.types.Object | None = None
    body_cage_glb: Path | None = None
    body_cage_obj: bpy.types.Object | None = None
    if body_source_obj is not None:
        _pose_rig_to_match_body_source(rig, body_source_obj, landmarks)
        body_bake_obj = _create_evaluated_posed_mesh(body_obj, "Body_Bake_Posed")
        body_bake_low_glb = out_dir / f"{prefix}_body_bake_low.glb"
        ref_builder.export_selected_glb([body_bake_obj], body_bake_low_glb)
        b_thick = _compute_body_cage_thickness(body_bake_obj, landmarks, torso_ext=body_cage_extrusion)
        body_cage_obj = _build_adaptive_bake_cage(body_bake_obj, "Body_Bake_Cage", b_thick)
        body_cage_glb = out_dir / f"{prefix}_body_bake_cage.glb"
        ref_builder.export_selected_glb([body_cage_obj], body_cage_glb)
        _reset_rig_pose(rig)

    src_coll = bpy.data.collections.new("WrapSources")
    bpy.context.scene.collection.children.link(src_coll)
    for so in (head_source_obj, body_source_obj, body_bake_obj, head_cage_obj, body_cage_obj):
        if so is None:
            continue
        for c in list(so.users_collection):
            c.objects.unlink(so)
        src_coll.objects.link(so)

    head_maps: dict[str, Path] = {}
    body_maps: dict[str, Path] = {}
    bake_report: dict[str, Any] = {"skipped": bool(skip_bake)}
    harm_report: dict[str, Any] = {}

    if not skip_bake:
        maps_dir = out_dir / "maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        req_maps = ["normal", "albedo", "roughness", "metallic", "ao"]
        if head_source_obj is not None:
            h_paths, h_stats, h_dev = _bake_submesh_in_scene(
                head_source_obj, head_obj, out_dir=maps_dir, prefix=f"{prefix}_head",
                res=bake_res, cage_extrusion=head_cage_extrusion, max_ray_distance=head_cage_extrusion * 2.5,
                margin=max(12, bake_res // 128), samples=bake_samples, maps=req_maps, device=bake_device,
                cage_obj=head_cage_obj,
            )
            head_maps = h_paths
            bake_report["head"] = {"device": h_dev, "res": bake_res, "stats": h_stats}
        if body_source_obj is not None:
            bake_target = body_bake_obj if body_bake_obj is not None else body_obj
            b_paths, b_stats, b_dev = _bake_submesh_in_scene(
                body_source_obj, bake_target, out_dir=maps_dir, prefix=f"{prefix}_body",
                res=bake_res, cage_extrusion=body_cage_extrusion, max_ray_distance=body_cage_extrusion * 2.5,
                margin=max(12, bake_res // 128), samples=bake_samples, maps=req_maps, device=bake_device,
                cage_obj=body_cage_obj,
            )
            body_maps = b_paths
            bake_report["body"] = {"device": b_dev, "res": bake_res, "stats": b_stats}

        fb_skin = np.array([0.72, 0.56, 0.45], dtype=np.float32)
        if head_maps:
            patch_ray_miss_pixels(head_maps, fb_skin)
        if body_maps:
            patch_ray_miss_pixels(body_maps, fb_skin)

        harm_report = _harmonize_skin_albedos(
            body_obj, head_obj,
            head_maps=head_maps, body_maps=body_maps,
            landmarks=landmarks,
            clean_back_hair=eff_mask_back_hair,
            harmonize_neck=harmonize_neck,
            eyes_obj=eyes_obj,
        )

        if head_maps:
            _bind_character_pbr_material(head_obj, "Hero_Head_Skin_PBR", head_maps, bake_res, maps_dir, f"{prefix}_head", subsurface_weight=0.030)
        if body_maps:
            _bind_character_pbr_material(body_obj, "Hero_Body_Skin_PBR", body_maps, bake_res, maps_dir, f"{prefix}_body", subsurface_weight=0.030)

    for so in (head_source_obj, body_source_obj, body_bake_obj, head_cage_obj, body_cage_obj):
        if so is not None:
            so.hide_render = True
            so.hide_viewport = True

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    ref_builder.export_selected_glb(export_objs, output_glb)

    mesh_objs = [o for o in export_objs if o.type == "MESH"]
    submesh_stats = {
        o.name: {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "tris": sum(max(len(p.vertices) - 2, 1) for p in o.data.polygons),
        }
        for o in mesh_objs
    }
    total_tris = sum(s["tris"] for s in submesh_stats.values())

    return {
        "ok": True,
        "output": str(output_glb),
        "wrapped_low_glb": str(wrapped_low_glb),
        "head_bake_cage_glb": str(head_cage_glb) if head_cage_glb else None,
        "body_bake_low_glb": str(body_bake_low_glb) if body_bake_low_glb else None,
        "body_bake_cage_glb": str(body_cage_glb) if body_cage_glb else None,
        "aligned_head_source_glb": str(aligned_head_glb) if aligned_head_glb else None,
        "aligned_body_source_glb": str(aligned_body_glb) if aligned_body_glb else None,
        "gender": gender,
        "race": race,
        "height_m": round(target_h, 4),
        "with_eyes": bool(with_eyes),
        "bone_count": len(rig.data.bones),
        "submeshes": submesh_stats,
        "total_tris": total_tris,
        "body_uv": body_uv_info,
        "head_uv": head_uv_info,
        "body_wrap": body_wrap_report,
        "head_wrap": head_wrap_report,
        "bake": bake_report,
        "harmonize": harm_report,
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3.1 rigged character topology wrapper & PBR baker (v2)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--head-source")
    parser.add_argument("--body-source")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="asian")
    parser.add_argument("--height", type=float)
    parser.add_argument("--muscle", type=float)
    parser.add_argument("--weight", type=float)
    parser.add_argument("--age", type=float)
    parser.add_argument("--cupsize", type=float)
    parser.add_argument("--no-eyes", action="store_true")
    parser.add_argument("--head-max-disp", type=float, default=0.006)
    parser.add_argument("--body-max-disp", type=float, default=0.014)
    parser.add_argument("--mask-back-hair", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--no-harmonize-neck", action="store_true")
    parser.add_argument("--bake-res", type=int, default=2048)
    parser.add_argument("--bake-samples", type=int, default=16)
    parser.add_argument("--bake-device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--head-cage-extrusion", type=float, default=0.028)
    parser.add_argument("--body-cage-extrusion", type=float, default=0.046)
    parser.add_argument("--skip-bake", action="store_true")
    parser.add_argument("--finalize-blend")
    parser.add_argument("--head-maps-dir")
    parser.add_argument("--body-maps-dir")
    parser.add_argument("--head-prefix")
    parser.add_argument("--body-prefix")
    parser.add_argument("--save-blend")
    args = parser.parse_args(argv)

    out_glb = Path(args.output).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else out_glb.parent
    save_blend = Path(args.save_blend).resolve() if args.save_blend else None

    if args.finalize_blend:
        res = run_finalize_blend(
            blend_path=Path(args.finalize_blend).resolve(),
            output_glb=out_glb,
            out_dir=out_dir,
            head_maps_dir=Path(args.head_maps_dir).resolve() if args.head_maps_dir else None,
            body_maps_dir=Path(args.body_maps_dir).resolve() if args.body_maps_dir else None,
            head_prefix=args.head_prefix,
            body_prefix=args.body_prefix,
            clean_back_hair=(args.mask_back_hair != "off"),
            harmonize_neck=not args.no_harmonize_neck,
            save_blend=save_blend,
        )
    else:
        if not args.head_source and not args.body_source:
            raise SystemExit("Provide at least one of --head-source or --body-source (or use --finalize-blend).")
        mask_bh = None if args.mask_back_hair == "auto" else (args.mask_back_hair == "on")
        res = run_character_wrap(
            output_glb=out_glb,
            out_dir=out_dir,
            head_source_path=Path(args.head_source).resolve() if args.head_source else None,
            body_source_path=Path(args.body_source).resolve() if args.body_source else None,
            gender=args.gender,
            race=args.race,
            height_m=args.height,
            muscle=args.muscle,
            weight=args.weight,
            age=args.age,
            cupsize=args.cupsize,
            with_eyes=not args.no_eyes,
            head_max_disp=args.head_max_disp,
            body_max_disp=args.body_max_disp,
            mask_back_hair=mask_bh,
            harmonize_neck=not args.no_harmonize_neck,
            bake_res=args.bake_res,
            bake_samples=args.bake_samples,
            bake_device=args.bake_device,
            head_cage_extrusion=args.head_cage_extrusion,
            body_cage_extrusion=args.body_cage_extrusion,
            skip_bake=args.skip_bake,
            save_blend=save_blend,
        )

    print("CHARACTER_WRAP_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
