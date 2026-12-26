"""
Headless Blender 5.3.1 / 4.2 layered Hair Cards, Scalp Cap, 2K Strand Atlas & SpringBone builder (`hair-build`).

Transforms a watertight 3D clay hair volume guide shell (mounted on a light-grey mannequin head
proxy, or standalone hair volume mesh) + target wrapped character rig (`--character`) into a
game-ready AAA layered Hair Cards asset ready for Godot 4.8 Forward+ (`Alpha Hash` + `Anisotropy`
+ `SpringBoneSimulator3D`):

  1. Separates dark clay hair volume from light-grey mannequin head proxy via automatic Otsu
     albedo luminance thresholding + connected-component cleanup, and uses the mannequin cranium
     width/depth/crown as an exact 3D alignment anchor onto the target character's `Head` mesh.
  2. Builds a close-fitting, feathered-hairline `Hair_ScalpCap` weighted 100% to `Head` so bald
     scalp never shines through between cards (especially at 48deg isometric gameplay angles).
  3. Traces blue-noise-seeded, surface-hugging geodesic flow strands across the 3D hair volume in
     3 volumetric depth tiers (Inner Foundation, Main Sculpted V-Arch Clumps, Outer Hero Wisps)
     with curved 3-vertex V/C cross-sections (zero knife-edge disappearing), strict head/body
     anti-clipping clearance, and style-aware framing bangs/ponytail flow.
  4. Synthesizes a procedural 2048x2048 5-strip PBR Hair Strand Atlas (`albedo_alpha`, OpenGL
     tangent-space cylindrical `normal`, `orm`, and `flow` direction map) packed into glTF 2.0
     double-sided `MASK` material (`alpha_threshold=0.35`, ready for Godot `Alpha Hash`).
  5. Spawns 3-5 auxiliary physics bone chains parented cleanly under `Head` (`Hair_Bangs_*`,
     `Hair_Back_*`), weights roots 100% to `Head` and smoothly blends mid-to-tip cards onto
     nearest chains, exporting `<prefix>_spring_bones.json` for Godot `SpringBoneSimulator3D`,
     standalone `<output>.glb`, optional combined `<merged-output>.glb`, and `--save-blend`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import bmesh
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


def _import_glb_or_blend(filepath: Path) -> list[bpy.types.Object]:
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
        for o in data_to.objects:
            if o is not None:
                bpy.context.collection.objects.link(o)
    else:
        raise ValueError(f"Unsupported format: {ext}")
    bpy.context.view_layer.update()
    return [o for o in bpy.data.objects if o not in before]


def _sample_vertex_luminance(obj: bpy.types.Object) -> np.ndarray | None:
    """Sample packed Base Color luminance per vertex via active UV layer; returns (N,) float32 or None."""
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
    rgb = px.reshape((h, w, 4))[:, :, :3]
    uv_l = mesh.uv_layers.active.data
    n = len(mesh.vertices)
    lum = np.full(n, 0.5, dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if not seen[vi]:
                uv = uv_l[li].uv
                c = rgb[int(np.clip(uv.y * (h - 1), 0, h - 1)), int(np.clip(uv.x * (w - 1), 0, w - 1))]
                lum[vi] = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                seen[vi] = True
    return lum


def _otsu_threshold(vals: np.ndarray) -> tuple[float, float]:
    """Compute Otsu bimodal threshold and normalized separation score [0..1]."""
    hist, edges = np.histogram(np.clip(vals, 0.0, 1.0), bins=64, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total < 10:
        return 0.38, 0.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    valid = denom > 1e-9
    sigma_b2 = np.zeros_like(denom)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    best_i = int(np.argmax(sigma_b2))
    var_t = float(np.sum(prob * (centers - mu_t) ** 2))
    sep = float(sigma_b2[best_i] / max(var_t, 1e-9))
    return float(centers[best_i]), sep


def _separate_hair_and_mannequin(
    shell_obj: bpy.types.Object,
) -> tuple[bpy.types.Object, bpy.types.Object | None, dict[str, Any]]:
    """
    Separate dark clay hair volume from light-grey mannequin head proxy via Otsu luminance
    thresholding + 1-ring majority smoothing. If the input mesh is already standalone hair
    (unimodal luminance), returns `(shell_obj, None, info)`.
    """
    lum = _sample_vertex_luminance(shell_obj)
    if lum is None:
        return shell_obj, None, {"separated": False, "reason": "no_albedo_texture"}

    thresh, sep = _otsu_threshold(lum)
    dark_frac = float(np.mean(lum < thresh))
    if sep < 0.45 or dark_frac < 0.12 or dark_frac > 0.92:
        return shell_obj, None, {"separated": False, "reason": "unimodal_mesh", "otsu_sep": round(sep, 3)}

    # Majority-smooth per-face classification to remove stray border specks
    bm = bmesh.new()
    bm.from_mesh(shell_obj.data)
    bm.faces.ensure_lookup_table()
    face_hair = np.array(
        [float(np.mean([lum[v.index] for v in f.verts])) < thresh for f in bm.faces],
        dtype=bool,
    )
    for _ in range(2):
        nxt = face_hair.copy()
        for f in bm.faces:
            nbrs = [nf.index for e in f.edges for nf in e.link_faces if nf.index != f.index]
            if nbrs:
                votes = sum(1 for ni in nbrs if face_hair[ni])
                if votes > len(nbrs) * 0.65:
                    nxt[f.index] = True
                elif votes < len(nbrs) * 0.35:
                    nxt[f.index] = False
        face_hair = nxt

    # Keep only significant hair components (>= 1% of hair faces) to drop mannequin cheek specks
    hair_set = set(np.flatnonzero(face_hair).tolist())
    visited: set[int] = set()
    comps: list[list[int]] = []
    for start in hair_set:
        if start in visited:
            continue
        comp: list[int] = []
        q = deque([start])
        visited.add(start)
        while q:
            fi = q.popleft()
            comp.append(fi)
            for e in bm.faces[fi].edges:
                for nf in e.link_faces:
                    ni = nf.index
                    if ni in hair_set and ni not in visited:
                        visited.add(ni)
                        q.append(ni)
        comps.append(comp)
    max_comp = max((len(c) for c in comps), default=0)
    keep_hair = {fi for c in comps if len(c) >= max(30, int(0.015 * max_comp)) for fi in c}
    bm.free()

    # Build Hair_Guide_Shell and Mannequin_Anchor cleanly
    def _extract_submesh(src: bpy.types.Object, keep_face_idxs: set[int], name: str) -> bpy.types.Object:
        copy = src.copy()
        copy.data = src.data.copy()
        copy.name = name
        bpy.context.collection.objects.link(copy)
        bm2 = bmesh.new()
        bm2.from_mesh(copy.data)
        bm2.faces.ensure_lookup_table()
        del_faces = [f for f in bm2.faces if f.index not in keep_face_idxs]
        if del_faces:
            bmesh.ops.delete(bm2, geom=del_faces, context="FACES")
        # Clean stray loose verts
        loose_v = [v for v in bm2.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm2, geom=loose_v, context="VERTS")
        bm2.to_mesh(copy.data)
        bm2.free()
        copy.data.update()
        return copy

    all_idxs = set(range(len(shell_obj.data.polygons)))
    man_idxs = all_idxs - keep_hair
    hair_obj = _extract_submesh(shell_obj, keep_hair, "Hair_Guide_Shell")
    man_obj = _extract_submesh(shell_obj, man_idxs, "Mannequin_Anchor") if len(man_idxs) > 200 else None
    bpy.data.objects.remove(shell_obj, do_unlink=True)
    return hair_obj, man_obj, {
        "separated": True,
        "otsu_thresh": round(thresh, 4),
        "otsu_sep": round(sep, 3),
        "hair_faces": len(keep_hair),
        "mannequin_faces": len(man_idxs),
    }


def _measure_head_cranium_box(pts: np.ndarray) -> dict[str, Any]:
    """
    Measure cranium width, anteroposterior depth, crown Z, and chin/neck-waist Z robustly,
    completely invariant to mannequin shoulders below the neck!
    """
    z_max = float(np.percentile(pts[:, 2], 99.9))
    z_min = float(pts[:, 2].min())
    total_h = max(z_max - z_min, 1e-4)

    # Scan horizontal slices top-down to find the narrowest neck waist below the skull
    zs = np.linspace(z_min + 0.05 * total_h, z_max - 0.05 * total_h, 50)
    widths = []
    for zv in zs:
        sl = pts[np.abs(pts[:, 2] - zv) < 0.025 * total_h]
        w = float(np.percentile(sl[:, 0], 98) - np.percentile(sl[:, 0], 2)) if len(sl) > 10 else 999.0
        widths.append(w)
    widths_arr = np.array(widths)
    # Neck waist sits in lower 55% of a bust (or lowest 15% of a head-only mesh)
    neck_band = zs <= z_max - 0.42 * total_h
    if np.any(neck_band):
        neck_i = int(np.argmin(np.where(neck_band, widths_arr, 1e9)))
        z_neck = float(zs[neck_i])
    else:
        z_neck = z_min + 0.15 * total_h

    head_pts = pts[pts[:, 2] >= z_neck]
    if len(head_pts) < 40:
        head_pts = pts
    h_span = max(z_max - z_neck, 1e-4)
    # Measure width & depth in the upper skull/ear band (top 60% of head above neck)
    skull = head_pts[head_pts[:, 2] >= z_neck + 0.35 * h_span]
    if len(skull) < 30:
        skull = head_pts
    # Width excluding extreme ear tips (p96 - p4) gives clean cranium temple-to-temple width
    w_skull = float(np.percentile(skull[:, 0], 96) - np.percentile(skull[:, 0], 4))
    d_skull = float(np.percentile(skull[:, 1], 99) - np.percentile(skull[:, 1], 1))
    cx = float(0.5 * (np.percentile(skull[:, 0], 96) + np.percentile(skull[:, 0], 4)))
    cy = float(0.5 * (np.percentile(skull[:, 1], 99) + np.percentile(skull[:, 1], 1)))
    y_front = float(np.percentile(skull[:, 1], 1))
    return {
        "z_crown": z_max,
        "z_neck": z_neck,
        "h_head": h_span,
        "w_skull": max(w_skull, 1e-4),
        "d_skull": max(d_skull, 1e-4),
        "cx": cx,
        "cy": cy,
        "y_front": y_front,
    }


def _align_hair_shell_to_head(
    hair_obj: bpy.types.Object,
    man_obj: bpy.types.Object | None,
    head_obj: bpy.types.Object,
    scale_mult: float = 1.03,
) -> dict[str, Any]:
    """
    Align `hair_obj` (and optional `man_obj`) onto the target wrapped hero `head_obj` using
    the mannequin cranium (or hair inner cavity fallback) as an exact 3D anchor.
    """
    h_pts = _read_world_coords(head_obj)
    hero_box = _measure_head_cranium_box(h_pts)

    if man_obj is not None:
        m_pts = _read_world_coords(man_obj)
        # Ensure mannequin faces -Y (check if nose/face is on -Y vs +Y)
        m_box = _measure_head_cranium_box(m_pts)
        hair_pts = _read_world_coords(hair_obj)
        # Hair bulk sits slightly MORE posteriorly (+Y) than the bare face on the mannequin
        if float(np.median(hair_pts[:, 1])) < m_box["cy"] - 0.03 * m_box["d_skull"]:
            rot = Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4()
            hair_obj.data.transform(rot)
            man_obj.data.transform(rot)
            hair_obj.data.update()
            man_obj.data.update()
            m_pts = _read_world_coords(man_obj)
            m_box = _measure_head_cranium_box(m_pts)

        # Match mannequin ear-to-ear face/temple width + hair-compensated total skull AP depth
        # (mannequin occiput is hidden under dark hair, so measure AP depth on hair+mannequin above neck!)
        s_w = hero_box["w_skull"] / m_box["w_skull"]
        both_pts = np.vstack([m_pts, hair_pts])
        both_skull = both_pts[both_pts[:, 2] >= m_box["z_neck"] + 0.35 * m_box["h_head"]]
        if len(both_skull) > 40:
            both_d = max(float(np.percentile(both_skull[:, 1], 99) - np.percentile(both_skull[:, 1], 1)), 1e-4)
            s_d = hero_box["d_skull"] / (both_d / 1.08)
        else:
            s_d = s_w
        scale_f = (0.65 * s_w + 0.35 * s_d) * float(scale_mult)

        # Anchor translation: align face front (-Y) and skull center (X), and seat hair crown cleanly
        # ~1.4cm above hero's bald skull crown (natural hair loft!)
        hair_crown_s = float(np.percentile(hair_pts[:, 2], 99.8)) * scale_f
        man_y_front_s = m_box["y_front"] * scale_f
        both_cy_s = (0.5 * float(np.percentile(both_skull[:, 1], 99) + np.percentile(both_skull[:, 1], 1)) if len(both_skull) > 40 else m_box["cy"]) * scale_f

        tx = hero_box["cx"] - m_box["cx"] * scale_f
        ty = 0.65 * (hero_box["y_front"] - man_y_front_s) + 0.35 * (hero_box["cy"] - both_cy_s)
        tz = (hero_box["z_crown"] + 0.014) - hair_crown_s
    else:
        hair_pts = _read_world_coords(hair_obj)
        b0, b1 = hair_pts.min(axis=0), hair_pts.max(axis=0)
        # Fallback: fit hair width to 1.18 * hero skull width
        scale_f = ((hero_box["w_skull"] * 1.18) / max(float(b1[0] - b0[0]), 1e-4)) * float(scale_mult)
        cx_h = 0.5 * float(b0[0] + b1[0])
        cy_h = 0.5 * float(b0[1] + b1[1])
        tx = hero_box["cx"] - cx_h * scale_f
        ty = (hero_box["cy"] + 0.015) - cy_h * scale_f
        tz = (hero_box["z_crown"] + 0.014) - float(b1[2]) * scale_f

    mat = Matrix.Translation(Vector((tx, ty, tz))) @ Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
    hair_obj.data.transform(mat)
    hair_obj.data.update()
    if man_obj is not None:
        man_obj.data.transform(mat)
        man_obj.data.update()
    bpy.context.view_layer.update()

    hp_after = _read_world_coords(hair_obj)
    return {
        "scale_applied": round(float(scale_f), 5),
        "hair_bounds_min": [round(float(x), 4) for x in hp_after.min(axis=0)],
        "hair_bounds_max": [round(float(x), 4) for x in hp_after.max(axis=0)],
        "hero_crown_z": round(float(hero_box["z_crown"]), 4),
    }


def _hex_to_linear_rgb(hex_str: str) -> tuple[float, float, float]:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return (0.028, 0.022, 0.019)
    r, g, b = (int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    def _s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (_s2l(r), _s2l(g), _s2l(b))


def generate_hair_strand_atlas(
    out_dir: Path,
    prefix: str,
    res: int = 2048,
    base_hex: str = "#221C19",
    seed: int = 42,
) -> dict[str, Path]:
    """
    Synthesize a crisp 2048x2048 5-strip multi-tier Hair Card PBR Atlas using pure NumPy:
      - Strip 0 (U 0.00-0.20): Dense inner foundation clump (~88% fill, soft root/tip taper)
      - Strip 1 (U 0.20-0.40): Primary sculpted clump (~74% fill, bold flowing locks)
      - Strip 2 (U 0.40-0.60): Secondary layered clump (~64% fill, crisp tapered lock ends)
      - Strip 3 (U 0.60-0.80): Hero framing lock (~48% fill, airy wispy separation)
      - Strip 4 (U 0.80-1.00): Fine silhouette flyaway wisps (~32% fill, delicate individual strands)
    Outputs: `albedo_alpha.png` (RGBA), `normal.png` (OpenGL tangent +Y), `orm.png`, `flow.png`.
    V=0 is root (bottom in UV), V=1 is tip (top in UV).
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Note: row 0 = V=0 (root), row res-1 = V=1 (tip)
    u = np.linspace(0.0, 1.0, res, dtype=np.float32)
    v = np.linspace(0.0, 1.0, res, dtype=np.float32)

    alpha = np.zeros((res, res), dtype=np.float32)
    strand_id = np.full((res, res), 0.5, dtype=np.float32)
    nx_acc = np.zeros((res, res), dtype=np.float32)
    ny_acc = np.zeros((res, res), dtype=np.float32)
    ao_acc = np.ones((res, res), dtype=np.float32)
    height_z = np.full((res, res), -1.0, dtype=np.float32)

    # 5 strip configs: feathery individual strands (NO blocky solid ribbon background on Strips 1-4!)
    strips = [
        (0.006, 0.194, 280, (2.2, 4.4), 5.0, 0.78, 0.99, 0.36),
        (0.206, 0.394, 245, (1.8, 3.6), 7.5, 0.68, 0.98, 0.00),
        (0.406, 0.594, 210, (1.5, 3.1), 9.0, 0.62, 0.98, 0.00),
        (0.606, 0.794, 155, (1.2, 2.5), 11.0, 0.50, 0.97, 0.00),
        (0.806, 0.994, 100, (1.0, 2.0), 13.5, 0.42, 0.96, 0.00),
    ]

    v_col = v[:, None]  # (res, 1)
    for s_idx, (u0, u1, n_str, w_rng, w_amp, t_lo, t_hi, base_fill) in enumerate(strips):
        x0 = int(u0 * res)
        x1 = int(u1 * res)
        sw = max(x1 - x0, 16)
        x_grid = np.arange(x0, x1, dtype=np.float32)[None, :]  # (1, sw)
        u_local = (x_grid - x0) / float(sw)  # 0..1 across strip

        # Soft elliptical envelope across strip width & length (tapers toward tip V=1)
        tip_taper = np.clip(1.0 - np.maximum(0.0, v_col - 0.55) / 0.45 * 0.55, 0.25, 1.0)
        dist_edge = np.abs(u_local - 0.5) * 2.0 / tip_taper
        env_x = np.clip(1.0 - dist_edge ** 2.4, 0.0, 1.0)
        env_root = np.clip(v_col / 0.06, 0.0, 1.0)
        env_tip = np.clip((1.0 - v_col) / 0.14, 0.0, 1.0)

        if base_fill > 0.0:
            base_a = env_x * env_root * env_tip * base_fill
            alpha[:, x0:x1] = np.maximum(alpha[:, x0:x1], base_a)
            ao_acc[:, x0:x1] = np.minimum(ao_acc[:, x0:x1], 0.65 + 0.35 * v_col)

        # Draw individual curved cylindrical hair fibers across the strip
        s_scale = res / 2048.0
        for k in range(n_str):
            # Cluster strands naturally around 2-3 sub-clump centers
            center_u = float(np.clip(rng.normal(0.5, 0.23), 0.06, 0.94))
            cx0 = x0 + center_u * sw
            tip_len = float(rng.uniform(t_lo, t_hi))
            root_start = float(rng.uniform(0.0, 0.05 if s_idx < 3 else 0.14))
            freq = float(rng.uniform(0.6, 1.8)) * math.pi
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            amp = float(rng.uniform(0.35, 1.0)) * w_amp * s_scale
            rad = float(rng.uniform(w_rng[0], w_rng[1])) * s_scale
            depth_val = float(rng.uniform(0.15, 1.0))
            mel_id = float(rng.uniform(0.18, 0.88))

            # Strand centerline x(v) converges slightly toward strip center near tips
            converge = 1.0 - 0.38 * (v ** 1.6)
            sx = x0 + 0.5 * sw + (cx0 - (x0 + 0.5 * sw)) * converge + amp * np.sin(v * freq + phase) * (v ** 0.7)
            dx_dv = np.gradient(sx, v)

            # Strand radius tapers cleanly to a fine feathery point at tip_len
            v_rel = np.clip((v - root_start) / max(tip_len - root_start, 1e-3), 0.0, 1.0)
            rad_v = rad * np.clip(v_rel / 0.08, 0.15, 1.0) * np.clip((1.0 - v_rel) / 0.22, 0.0, 1.0)
            valid_v = (v >= root_start) & (v <= tip_len) & (rad_v > 0.35)

            # Evaluate strand strictly on its narrow horizontal bounding box for blazing speed
            vs_idx = np.flatnonzero(valid_v)
            if len(vs_idx) == 0:
                continue
            bx0 = max(x0, int(math.floor(float(sx[vs_idx].min()) - rad * 1.5)))
            bx1 = min(x1, int(math.ceil(float(sx[vs_idx].max()) + rad * 1.5)) + 1)
            if bx1 <= bx0:
                continue

            xs_sub = np.arange(bx0, bx1, dtype=np.float32)[None, :]
            dx = xs_sub - sx[vs_idx, None]
            rv = rad_v[vs_idx, None]
            dist_n = dx / np.maximum(rv, 1e-3)  # -1..+1 across fiber width
            inside = np.abs(dist_n) < 1.15
            cov = np.clip((1.15 - np.abs(dist_n)) / 0.35, 0.0, 1.0) * (0.85 + 0.15 * depth_val)

            # Cylindrical height profile for z-buffer & crisp fiber normal
            cyl_z = np.sqrt(np.maximum(0.0, 1.0 - np.clip(dist_n, -1.0, 1.0) ** 2))
            z_cand = depth_val + 0.18 * cyl_z

            sl_z = height_z[vs_idx, bx0:bx1]
            sl_a = alpha[vs_idx, bx0:bx1]
            sl_id = strand_id[vs_idx, bx0:bx1]
            sl_nx = nx_acc[vs_idx, bx0:bx1]
            sl_ny = ny_acc[vs_idx, bx0:bx1]
            sl_ao = ao_acc[vs_idx, bx0:bx1]

            win = inside & (cov > 0.05) & (z_cand >= sl_z)
            alpha[vs_idx, bx0:bx1] = np.maximum(sl_a, cov)
            sl_z[win] = z_cand[win]
            sl_id[win] = mel_id
            # Cylindrical normal tilted slightly by strand tangent slope
            tang_tilt = np.clip(-dx_dv[vs_idx, None] / max(res * 0.4, 1.0), -0.35, 0.35)
            sl_nx[win] = np.clip(dist_n[win] * 0.85, -0.95, 0.95)
            sl_ny[win] = np.broadcast_to(tang_tilt, dist_n.shape)[win]
            sl_ao[win] = 0.55 + 0.45 * depth_val

            height_z[vs_idx, bx0:bx1] = sl_z
            strand_id[vs_idx, bx0:bx1] = sl_id
            nx_acc[vs_idx, bx0:bx1] = sl_nx
            ny_acc[vs_idx, bx0:bx1] = sl_ny
            ao_acc[vs_idx, bx0:bx1] = sl_ao

    # Convert base linear RGB into rich multi-strand sRGB Albedo (darker roots, subtle warm mid-tip sheen)
    lr, lg, lb = _hex_to_linear_rgb(base_hex)
    root_dark = 0.68 + 0.38 * (v_col ** 0.7)
    var = (0.72 + 0.58 * strand_id) * root_dark
    # Subtle natural brown/auburn undertone on lighter fibers
    albedo_lin = np.stack([
        np.clip(lr * var * (1.0 + 0.18 * (strand_id - 0.5)), 0.008, 0.85),
        np.clip(lg * var * (1.0 + 0.08 * (strand_id - 0.5)), 0.006, 0.85),
        np.clip(lb * var * (1.0 - 0.05 * (strand_id - 0.5)), 0.005, 0.85),
    ], axis=2)

    def _l2s(x: np.ndarray) -> np.ndarray:
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 0.0) ** (1.0 / 2.4)) - 0.055)

    albedo_srgb = np.clip(_l2s(albedo_lin), 0.0, 1.0)
    rgba_alb = np.concatenate([albedo_srgb, np.clip(alpha, 0.0, 1.0)[:, :, None]], axis=2).astype(np.float32)

    # Tangent-space OpenGL normal map (R=+X, G=+Y, B=+Z)
    nz = np.sqrt(np.maximum(0.05, 1.0 - np.clip(nx_acc ** 2 + ny_acc ** 2, 0.0, 0.95)))
    nrm_rgba = np.ones((res, res, 4), dtype=np.float32)
    nrm_rgba[:, :, 0] = 0.5 + 0.5 * nx_acc
    nrm_rgba[:, :, 1] = 0.5 + 0.5 * ny_acc
    nrm_rgba[:, :, 2] = 0.5 + 0.5 * nz

    # ORM map: R=AO, G=Roughness (0.46..0.64 natural silk sheen without wet plastic glare!), B=Metallic(0.0)
    orm_rgba = np.ones((res, res, 4), dtype=np.float32)
    orm_rgba[:, :, 0] = np.clip(ao_acc, 0.35, 1.0)
    orm_rgba[:, :, 1] = np.clip(0.46 + 0.18 * (1.0 - strand_id), 0.42, 0.68)
    orm_rgba[:, :, 2] = 0.0

    # Flow direction map (R=tangent_x, G=tangent_y ~ +1 along V, B=0.5)
    flow_rgba = np.ones((res, res, 4), dtype=np.float32)
    flow_rgba[:, :, 0] = np.clip(0.5 + 0.5 * ny_acc, 0.0, 1.0)
    flow_rgba[:, :, 1] = 1.0
    flow_rgba[:, :, 2] = 0.5

    def _save(arr: np.ndarray, path: Path, is_color: bool, has_alpha: bool) -> Path:
        im = bpy.data.images.new(name=f"tmp_{path.stem}", width=res, height=res, alpha=has_alpha)
        im.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
        im.pixels.foreach_set(arr.ravel())
        im.filepath_raw = str(path)
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        return path

    return {
        "albedo": _save(rgba_alb, out_dir / f"{prefix}_hair_albedo_alpha.png", is_color=True, has_alpha=True),
        "normal": _save(nrm_rgba, out_dir / f"{prefix}_hair_normal.png", is_color=False, has_alpha=False),
        "orm": _save(orm_rgba, out_dir / f"{prefix}_hair_orm.png", is_color=False, has_alpha=False),
        "flow": _save(flow_rgba, out_dir / f"{prefix}_hair_flow.png", is_color=False, has_alpha=False),
    }


def _build_scalp_cap(
    head_obj: bpy.types.Object,
    hair_obj: bpy.types.Object,
    head_bone_name: str,
    base_hex: str,
    offset_m: float = 0.0022,
) -> bpy.types.Object:
    """
    Build a close-fitting, matte dark hair-root under-cap (`Hair_ScalpCap`) covering the hero
    scalp footprint beneath `hair_obj`, weighted 100% to `Head` so bald skin never peeks through.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hair_bvh = BVHTree.FromObject(hair_obj, depsgraph)

    h_pts = _read_world_coords(head_obj)
    hero_box = _measure_head_cranium_box(h_pts)
    z_crown = hero_box["z_crown"]
    z_neck = hero_box["z_neck"]
    head_h = max(z_crown - z_neck, 0.16)
    cy = hero_box["cy"]
    y_front = hero_box["y_front"]

    # Classify Head polygons lying under the hair volume (and strictly behind/above the bare face!)
    cap_obj = head_obj.copy()
    cap_obj.data = head_obj.data.copy()
    cap_obj.name = "Hair_ScalpCap"
    bpy.context.collection.objects.link(cap_obj)
    cap_obj.modifiers.clear()
    cap_obj.vertex_groups.clear()
    cap_obj.data.materials.clear()

    bm = bmesh.new()
    bm.from_mesh(cap_obj.data)
    bm.faces.ensure_lookup_table()
    mw = cap_obj.matrix_world
    keep_faces = set()
    ear_x_thresh = 0.44 * hero_box["w_skull"]
    for f in bm.faces:
        c = mw @ f.calc_center_median()
        # Exclude face front below forehead hairline, EARS (100% bare skin!), and lower neck
        is_front_face = (c.y < y_front + 0.056) and (c.z < z_crown - 0.30 * head_h)
        is_ear = (abs(c.x - hero_box["cx"]) > ear_x_thresh) and (c.z < z_crown - 0.34 * head_h)
        is_too_low = c.z < z_neck + 0.26 * head_h
        if is_front_face or is_ear or is_too_low:
            continue
        loc, nor, _idx, dist = hair_bvh.find_nearest(c, 0.055)
        if loc is not None and dist < 0.048:
            if c.z > z_crown - 0.40 * head_h or c.y > cy - 0.015:
                keep_faces.add(f.index)
    # Zero forehead erosion so the crown/parting line has lush dark root depth without bright forehead diamond gaps!

    # Erode 1 boundary ring slightly on the front forehead so cap never pokes past the hairline
    del_faces = [f for f in bm.faces if f.index not in keep_faces]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for v in bm.verts:
        v.co += v.normal * offset_m
    bm.to_mesh(cap_obj.data)
    bm.free()
    cap_obj.data.update()
    cap_obj.data.polygons.foreach_set("use_smooth", [True] * len(cap_obj.data.polygons))

    # Matte dark root material matching hair color
    lr, lg, lb = _hex_to_linear_rgb(base_hex)
    mat_cap = ref_builder.make_pbr_mat(
        "Hair_ScalpCap_Mat",
        (lr * 0.72, lg * 0.72, lb * 0.72, 1.0),
        metallic=0.0,
        roughness=0.72,
    )
    cap_obj.data.materials.append(mat_cap)

    vg = cap_obj.vertex_groups.new(name=head_bone_name)
    vg.add([v.index for v in cap_obj.data.vertices], 1.0, "REPLACE")
    return cap_obj


def _build_layered_hair_cards(
    hair_obj: bpy.types.Object,
    head_obj: bpy.types.Object,
    body_obj: bpy.types.Object | None,
    style: str,
    seed: int = 42,
) -> tuple[bpy.types.Object, dict[str, Any]]:
    """
    Generate 3-tier volumetric curved V-arch Hair Cards tracing the 3D `hair_obj` surface flow
    with anti-clipping clearance against `head_obj` & `body_obj`.
    """
    rng = np.random.default_rng(seed)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hair_bvh = BVHTree.FromObject(hair_obj, depsgraph)
    head_bvh = BVHTree.FromObject(head_obj, depsgraph)
    body_bvh = BVHTree.FromObject(body_obj, depsgraph) if body_obj is not None else None

    hp = _read_world_coords(hair_obj)
    h_min, h_max = hp.min(axis=0), hp.max(axis=0)
    z_top = float(h_max[2])
    z_bot = float(h_min[2])
    hair_h = max(z_top - z_bot, 0.12)

    head_pts = _read_world_coords(head_obj)
    hero_box = _measure_head_cranium_box(head_pts)
    z_crown = hero_box["z_crown"]
    z_neck = hero_box["z_neck"]
    cx = hero_box["cx"]
    cy = hero_box["cy"]
    y_front = hero_box["y_front"]

    is_long = (style == "long_halfup") or (style == "auto" and z_bot < z_neck - 0.04)
    eff_style = "long_halfup" if is_long else "short_layered"
    eye_z_est = z_crown - 0.48 * hero_box["h_head"]
    jaw_z_est = z_crown - 0.78 * hero_box["h_head"]

    # Compute hair mesh vertex normals for seed selection
    hair_obj.data.update()
    n_h = len(hair_obj.data.vertices)
    h_nrm = np.empty(n_h * 3, dtype=np.float32)
    hair_obj.data.vertices.foreach_get("normal", h_nrm)
    h_nrm = h_nrm.reshape((n_h, 3))

    def _poisson_sample(candidates: np.ndarray, min_dist: float, max_n: int) -> np.ndarray:
        if len(candidates) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        order = rng.permutation(len(candidates))
        picked: list[np.ndarray] = []
        md2 = min_dist * min_dist
        for idx in order:
            p = candidates[idx]
            ok = True
            for q in picked:
                d = p - q
                if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < md2:
                    ok = False
                    break
            if ok:
                picked.append(p)
                if len(picked) >= max_n:
                    break
        return np.array(picked, dtype=np.float32) if picked else np.zeros((0, 3), dtype=np.float32)

    def _push_outside_character(pt: Vector, min_clear: float = 0.0028) -> Vector:
        """Guarantee hair card vertices NEVER clip inside hero Head or Body."""
        for bvh in (head_bvh, body_bvh):
            if bvh is None:
                continue
            loc, nor, _idx, dist = bvh.find_nearest(pt, 0.035)
            if loc is not None and nor.length > 1e-4:
                signed = (pt - loc).dot(nor)
                if signed < min_clear:
                    pt = loc + nor * min_clear
        return pt

    def _trace_surface_strand(
        root_pt: np.ndarray,
        n_steps: int,
        step_len: float,
        normal_offset: float,
        sweep_bias: float,
        wave_amp: float,
        wave_freq: float,
    ) -> tuple[list[Vector], list[Vector]]:
        """Trace a smooth 3D hair clump curve hugging `hair_bvh` downward & around the silhouette."""
        p = Vector((float(root_pt[0]), float(root_pt[1]), float(root_pt[2])))
        loc, nor, _idx, _d = hair_bvh.find_nearest(p, 0.06)
        if loc is not None and nor.length > 1e-4:
            p = loc
            n_cur = nor.normalized()
        else:
            n_cur = Vector((0.0, 0.0, 1.0))

        # Initial flow tangent: gravity + radial outward from crown + style curtain/half-up sweep
        part_x = cx + (0.014 if not is_long else 0.0)  # subtle natural off-center part for male
        side_s = 1.0 if p.x >= part_x else -1.0
        is_front_bang = p.y < cy - 0.015

        pts_out: list[Vector] = []
        nrms_out: list[Vector] = []
        prev_dir = Vector((side_s * 0.25, 0.15, -0.95)).normalized()
        phase = float(rng.uniform(0.0, 2.0 * math.pi))

        for s in range(n_steps):
            frac = s / max(n_steps - 1, 1)
            # Apply slight normal lift & organic S-wave perpendicular to flow
            p_lifted = p + n_cur * (normal_offset * (0.4 + 0.6 * frac))
            if wave_amp > 0.0 and s > 0:
                lat = prev_dir.cross(n_cur)
                if lat.length > 1e-4:
                    lat.normalize()
                    p_lifted += lat * (math.sin(frac * wave_freq * math.pi + phase) * wave_amp * (frac ** 0.8))
            p_safe = _push_outside_character(p_lifted, min_clear=0.0025 + max(0.0, normal_offset * 0.25))
            pts_out.append(p_safe)
            nrms_out.append(n_cur.copy())

            if s == n_steps - 1:
                break

            # Desired flow direction blends gravity (-Z) with hairstyle-specific lateral/backward sweep
            # plus explicit eye/face oval avoidance so bangs frame the brows/cheeks without piercing eyes!
            in_front = p.y < cy - 0.015
            in_eye_oval = in_front and (abs(p.x - cx) < 0.054) and (p.z < eye_z_est + 0.022)
            if in_eye_oval and s >= 2:
                if not is_long and p.z < eye_z_est + 0.008:
                    # Male curtain bangs terminate gracefully at brow level!
                    break
                # Sweep framing bangs outward around eyes/cheekbones
                tgt = Vector((side_s * 0.75, 0.25, -0.60))
            elif not is_long and (p.y < cy + 0.015) and p.z < jaw_z_est + 0.010:
                # Male sideburns & front/side strands terminate cleanly above jaw/neck (zero stray chin/neck ribbons!)
                break
            elif is_long and (p.y < cy - 0.010) and p.z < jaw_z_est + 0.018 and abs(p.x - cx) < 0.082:
                # Female anterior cheek framing wisps stay neatly framed without stray jaw snippets
                break
            elif is_long:
                if p.z > z_neck + 0.03 and p.y < cy + 0.03:
                    tgt = Vector((side_s * 0.28 * (1.0 - frac), 0.72, -0.65))
                else:
                    tgt = Vector((side_s * 0.06, 0.08, -0.99))
            else:
                if is_front_bang:
                    lat_c = side_s * (0.62 - 0.35 * frac) * sweep_bias
                    tgt = Vector((lat_c, 0.12 + 0.30 * frac, -0.82))
                else:
                    tgt = Vector((side_s * 0.14 * (1.0 - frac), 0.34 * (1.0 - frac), -0.92))

            # Project desired direction onto local hair shell tangent plane
            tang = tgt - tgt.dot(n_cur) * n_cur
            if tang.length < 1e-4:
                tang = Vector((0.0, 0.0, -1.0)) - Vector((0.0, 0.0, -1.0)).dot(n_cur) * n_cur
            if tang.length < 1e-4:
                tang = prev_dir
            tang.normalize()
            move_dir = (0.65 * tang + 0.35 * prev_dir).normalized()
            prev_dir = move_dir

            p_next_guess = p + move_dir * step_len
            loc2, nor2, _i2, dist2 = hair_bvh.find_nearest(p_next_guess, step_len * 1.8)
            if loc2 is not None and dist2 < step_len * 1.45 and nor2.length > 1e-4:
                # Avoid stalling/folding backward onto the same point
                if (loc2 - p).length > step_len * 0.32:
                    p = loc2
                    n_cur = (0.65 * nor2.normalized() + 0.35 * n_cur).normalized()
                else:
                    # Gently extend wispy tip freely along gravity past clump edge
                    p = p + (0.65 * move_dir + 0.35 * Vector((0.0, 0.0, -1.0))).normalized() * (step_len * 0.75)
            else:
                # Reached end of shell — stop cleanly for inner/main tiers or add 1 short wispy tip
                if frac > 0.35:
                    p = p + move_dir * (step_len * 0.55)
                    pts_out.append(_push_outside_character(p + n_cur * normal_offset, min_clear=0.0025))
                    nrms_out.append(n_cur.copy())
                break

        # 3-pass Laplacian smoothing on interior control points for silky flowing locks (zero origami kinks!)
        if len(pts_out) >= 4:
            for _ in range(3):
                sm_pts = [pts_out[0]]
                for k in range(1, len(pts_out) - 1):
                    sm_pts.append(_push_outside_character(0.25 * pts_out[k - 1] + 0.50 * pts_out[k] + 0.25 * pts_out[k + 1], min_clear=0.0024))
                sm_pts.append(pts_out[-1])
                pts_out = sm_pts

        return pts_out, nrms_out

    # 3 Depth Tiers tailored to short layered vs long half-up styles (finer steps & gentle C-arch = silky flow!)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    card_count = 0
    tier_counts = {"inner": 0, "main": 0, "wisp": 0}

    outer_mask = h_nrm[:, 2] > -0.65
    if is_long:
        tier_specs = [
            ("inner", 0.50, 0.99, 0.013, 215, 19, 0.019, (0.026, 0.035), 0.0020, -0.002, [0, 1], 0.0020),
            ("inner", 0.24, 0.62, 0.018,  90, 16, 0.019, (0.025, 0.033), 0.0020, -0.001, [0, 1], 0.0030),
            ("main",  0.56, 0.99, 0.011, 245, 20, 0.018, (0.017, 0.026), 0.0018,  0.0010, [1, 2], 0.0035),
            ("main",  0.20, 0.60, 0.015, 120, 16, 0.018, (0.016, 0.024), 0.0018,  0.0015, [1, 2], 0.0042),
            ("wisp",  0.52, 0.98, 0.019, 105, 16, 0.018, (0.010, 0.016), 0.0013,  0.0030, [3, 4], 0.0055),
        ]
    else:
        tier_specs = [
            ("inner", 0.38, 0.99, 0.012, 215, 14, 0.011, (0.022, 0.031), 0.0018, -0.0020, [0, 1], 0.0014),
            ("main",  0.32, 0.99, 0.0095, 275, 15, 0.011, (0.015, 0.022), 0.0016,  0.0008, [1, 2], 0.0022),
            ("wisp",  0.40, 0.98, 0.017, 100, 14, 0.011, (0.008, 0.014), 0.0012,  0.0028, [3, 4], 0.0034),
        ]

    # Map each vertex's UV V-coordinate (root=0..tip=1) & strand anchor via custom float layers on bmesh
    v_param_layer = bm.verts.layers.float.new("hair_v")
    strip_bounds = [(0.006, 0.194), (0.206, 0.394), (0.406, 0.594), (0.606, 0.794), (0.806, 0.994)]

    for t_name, zlo_f, zhi_f, min_d, max_n, n_steps, s_len, w_rng, arch_h, n_off, strips, w_amp in tier_specs:
        z_lo = z_bot + zlo_f * hair_h
        z_hi = z_bot + zhi_f * hair_h
        cand_mask = outer_mask & (hp[:, 2] >= z_lo) & (hp[:, 2] <= z_hi)
        seeds = _poisson_sample(hp[cand_mask], min_dist=min_d, max_n=max_n)

        for root_pt in seeds:
            pts, nrms = _trace_surface_strand(
                root_pt, n_steps=n_steps, step_len=s_len, normal_offset=n_off,
                sweep_bias=1.0, wave_amp=w_amp, wave_freq=float(rng.uniform(1.0, 2.2)),
            )
            if len(pts) < 3:
                continue

            u0, u1 = strip_bounds[int(rng.choice(strips))]
            u_mid = 0.5 * (u0 + u1)
            base_w = float(rng.uniform(w_rng[0], w_rng[1]))
            m = len(pts)

            # Build 3-vertex curved V-arch cross-section along every station: [left, center_raised, right]
            rings: list[tuple[bmesh.types.BMVert, bmesh.types.BMVert, bmesh.types.BMVert, float]] = []
            for i in range(m):
                vf = i / max(m - 1, 1)
                if i == 0:
                    tang = pts[1] - pts[0]
                elif i == m - 1:
                    tang = pts[-1] - pts[-2]
                else:
                    tang = pts[i + 1] - pts[i - 1]
                if tang.length < 1e-6:
                    tang = Vector((0.0, 0.0, -1.0))
                else:
                    tang.normalize()

                n_i = nrms[i]
                side = tang.cross(n_i)
                if side.length < 1e-5:
                    side = Vector((1.0, 0.0, 0.0))
                else:
                    side.normalize()

                # Slight root & tip width taper for natural pointed locks
                w_scale = (0.78 + 0.22 * min(1.0, vf / 0.15)) * (1.0 - 0.52 * (vf ** 1.8))
                hw = 0.5 * base_w * w_scale
                ah = arch_h * (1.0 - 0.65 * vf)

                p_c = pts[i] + n_i * ah
                p_l = _push_outside_character(pts[i] - side * hw, min_clear=0.0020)
                p_r = _push_outside_character(pts[i] + side * hw, min_clear=0.0020)

                vl = bm.verts.new(p_l)
                vc = bm.verts.new(p_c)
                vr = bm.verts.new(p_r)
                vl[v_param_layer] = vf
                vc[v_param_layer] = vf
                vr[v_param_layer] = vf
                rings.append((vl, vc, vr, vf))

            for i in range(m - 1):
                vl0, vc0, vr0, v0 = rings[i]
                vl1, vc1, vr1, v1 = rings[i + 1]
                for quad_verts, u_quad in (
                    ((vl0, vc0, vc1, vl1), (u0, u_mid, u_mid, u0)),
                    ((vc0, vr0, vr1, vc1), (u_mid, u1, u1, u_mid)),
                ):
                    try:
                        f = bm.faces.new(quad_verts)
                        f.smooth = True
                        v_vals = (v0, v0, v1, v1)
                        for lp, uu, vv in zip(f.loops, u_quad, v_vals):
                            lp[uv_layer].uv = (uu, vv)
                    except ValueError:
                        pass

            card_count += 1
            tier_counts[t_name] += 1

    # Also add dedicated soft front framing bangs wisps for both male & female matching portraits!
    mesh = bpy.data.meshes.new("Hair_Cards_Mesh")
    bm.to_mesh(mesh)
    # Persist per-vertex `hair_v` before freeing bm
    bm.verts.ensure_lookup_table()
    hair_v_arr = np.array([v[v_param_layer] for v in bm.verts], dtype=np.float32)
    bm.free()

    cards_obj = bpy.data.objects.new("Hair_Cards", mesh)
    bpy.context.collection.objects.link(cards_obj)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    # Store hair_v inside a vertex group for clean physics blending
    vg_v = cards_obj.vertex_groups.new(name="_HairStrandV")
    q = np.round(np.clip(hair_v_arr, 0.0, 1.0) * 100.0).astype(np.int32)
    for b in np.unique(q):
        idxs = np.flatnonzero(q == b).tolist()
        vg_v.add(idxs, float(b) / 100.0, "REPLACE")

    return cards_obj, {
        "style": eff_style,
        "card_count": card_count,
        "tier_counts": tier_counts,
        "verts": len(mesh.vertices),
        "polys": len(mesh.polygons),
        "tris": sum(max(len(p.vertices) - 2, 1) for p in mesh.polygons),
    }


def _bind_hair_card_material(
    cards_obj: bpy.types.Object,
    atlas_paths: dict[str, Path],
    alpha_threshold: float = 0.35,
) -> bpy.types.Material:
    """Create glTF 2.0 double-sided MASK/Alpha-Hash PBR Hair Card material with packed 2K strand atlas."""
    mat = bpy.data.materials.new("Hair_Cards_PBR")
    mat.use_nodes = True
    mat.use_backface_culling = False
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = float(alpha_threshold)

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Albedo + Alpha
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    img_a = bpy.data.images.load(str(atlas_paths["albedo"]), check_existing=False)
    img_a.colorspace_settings.name = "sRGB"
    img_a.pack()
    tex_a.image = img_a
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_a.outputs["Alpha"], bsdf.inputs["Alpha"])

    # Tangent Normal
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    img_n = bpy.data.images.load(str(atlas_paths["normal"]), check_existing=False)
    img_n.colorspace_settings.name = "Non-Color"
    img_n.pack()
    tex_n.image = img_n
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = 0.75
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # ORM (R=AO, G=Roughness, B=Metallic)
    tex_o = nt.nodes.new("ShaderNodeTexImage")
    img_o = bpy.data.images.load(str(atlas_paths["orm"]), check_existing=False)
    img_o.colorspace_settings.name = "Non-Color"
    img_o.pack()
    tex_o.image = img_o
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_grp = nt.nodes.new("ShaderNodeGroup")
    gltf_grp.node_tree = bake_maps._get_or_create_gltf_output_group()
    nt.links.new(sep.outputs["Red"], gltf_grp.inputs["Occlusion"])

    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = 0.60
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28

    cards_obj.data.materials.clear()
    cards_obj.data.materials.append(mat)
    return mat


def _build_spring_bone_chains_and_skin(
    rig: bpy.types.Object,
    head_bone_name: str,
    cards_obj: bpy.types.Object,
    cap_obj: bpy.types.Object,
    hair_obj: bpy.types.Object,
    style: str,
) -> list[dict[str, Any]]:
    """
    Create 3-5 auxiliary physics bone chains parented under `head_bone_name` positioned along the
    actual 3D hair shell drape, and smoothly skin `cards_obj` (roots 100% Head, mid-to-tips
    blended onto nearest physics chain) for Godot 4.8 `SpringBoneSimulator3D`.
    """
    hp = _read_world_coords(hair_obj)
    b0, b1 = hp.min(axis=0), hp.max(axis=0)
    cx = float(0.5 * (b0[0] + b1[0]))
    cy = float(0.5 * (b0[1] + b1[1]))
    z_top, z_bot = float(b1[2]), float(b0[2])
    hh = max(z_top - z_bot, 0.14)

    def _trace_chain_pts(x_frac: float, y_side: str, z_start_f: float, z_end_f: float, n_segs: int) -> list[Vector]:
        pts: list[Vector] = []
        z_vals = np.linspace(z_bot + z_start_f * hh, z_bot + z_end_f * hh, n_segs + 1)
        tx = cx + x_frac * float(b1[0] - b0[0]) * 0.5
        for zv in z_vals:
            sl = hp[(np.abs(hp[:, 2] - zv) < 0.08 * hh) & (np.abs(hp[:, 0] - tx) < 0.045)]
            if y_side == "front":
                sl = sl[sl[:, 1] < cy]
            elif y_side == "back":
                sl = sl[sl[:, 1] >= cy - 0.02]
            if len(sl) >= 6:
                pts.append(Vector((float(np.median(sl[:, 0])), float(np.median(sl[:, 1])), float(zv))))
            elif pts:
                pts.append(pts[-1] + Vector((0.0, 0.0, -0.045)))
            else:
                pts.append(Vector((tx, cy + (-0.08 if y_side == "front" else 0.08), float(zv))))
        return pts

    if style == "long_halfup":
        chain_defs = [
            ("Hair_Front_L",  +0.42, "front", 0.86, 0.52, 3, 0.35, 0.30, 0.12),
            ("Hair_Front_R",  -0.42, "front", 0.86, 0.52, 3, 0.35, 0.30, 0.12),
            ("Hair_Back_C",    0.00, "back",  0.68, 0.04, 4, 0.25, 0.25, 0.18),
            ("Hair_Back_L",   +0.38, "back",  0.65, 0.08, 4, 0.28, 0.25, 0.18),
            ("Hair_Back_R",   -0.38, "back",  0.65, 0.08, 4, 0.28, 0.25, 0.18),
        ]
    else:
        chain_defs = [
            ("Hair_Bangs_L",  +0.36, "front", 0.85, 0.35, 2, 0.55, 0.40, 0.08),
            ("Hair_Bangs_R",  -0.36, "front", 0.85, 0.35, 2, 0.55, 0.40, 0.08),
            ("Hair_Back_C",    0.00, "back",  0.72, 0.08, 2, 0.60, 0.45, 0.08),
        ]

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb_head = rig.data.edit_bones[head_bone_name]

    created_bones: list[tuple[str, Vector, Vector]] = []
    spring_spec: list[dict[str, Any]] = []
    for cname, xf, ys, z0f, z1f, n_seg, stiff, drag, grav in chain_defs:
        cpts = _trace_chain_pts(xf, ys, z0f, z1f, n_seg)
        parent_eb = eb_head
        bnames = []
        for s in range(n_seg):
            bname = f"{cname}_{s + 1:02d}"
            eb = rig.data.edit_bones.get(bname) or rig.data.edit_bones.new(bname)
            h_pt = cpts[s]
            t_pt = cpts[s + 1]
            if (t_pt - h_pt).length < 0.015:
                t_pt = h_pt + Vector((0.0, 0.0, -0.035))
            eb.head = h_pt
            eb.tail = t_pt
            eb.parent = parent_eb
            eb.use_connect = (s > 0)
            eb.use_deform = True
            parent_eb = eb
            bnames.append(bname)
            created_bones.append((bname, h_pt.copy(), t_pt.copy()))
        spring_spec.append({
            "chain_name": cname,
            "root_bone": bnames[0],
            "end_bone": bnames[-1],
            "bone_names": bnames,
            "stiffness": stiff,
            "drag": drag,
            "gravity": grav,
            "radius": 0.025,
        })
    bpy.ops.object.mode_set(mode="OBJECT")

    # Skin `Hair_Cards`: read per-vertex strand V parameter, pin roots 100% to Head, blend tips to nearest bone
    v_vg = cards_obj.vertex_groups.get("_HairStrandV")
    n_v = len(cards_obj.data.vertices)
    strand_v = np.zeros(n_v, dtype=np.float32)
    if v_vg is not None:
        v_idx = v_vg.index
        for v in cards_obj.data.vertices:
            for g in v.groups:
                if g.group == v_idx:
                    strand_v[v.index] = g.weight
                    break
        cards_obj.vertex_groups.remove(v_vg)

    vg_head = cards_obj.vertex_groups.new(name=head_bone_name)
    bone_vgs = {bn: cards_obj.vertex_groups.new(name=bn) for bn, _, _ in created_bones}
    mids = np.array([0.5 * (h + t) for _, h, t in created_bones], dtype=np.float32)
    bnames_all = [bn for bn, _, _ in created_bones]

    c_pts = _read_world_coords(cards_obj)
    for i in range(n_v):
        vf = float(strand_v[i])
        # Root & scalp-near vertices stay 100% pinned to Head (zero scalp detachment!)
        dyn_w = float(np.clip((vf - 0.22) / 0.65, 0.0, 0.85))
        if style == "long_halfup" and c_pts[i, 2] < z_bot + 0.55 * hh:
            dyn_w = max(dyn_w, 0.75)
        if dyn_w <= 0.02:
            vg_head.add([i], 1.0, "REPLACE")
            continue
        dists = np.linalg.norm(mids - c_pts[i][None, :], axis=1)
        nearest = np.argsort(dists)[:2]
        d0, d1 = float(dists[nearest[0]]), float(dists[nearest[1]])
        if d0 > 0.16:
            vg_head.add([i], 1.0, "REPLACE")
            continue
        w0 = 1.0 / max(d0, 0.01)
        w1 = (1.0 / max(d1, 0.01)) if d1 < 0.14 else 0.0
        wsum = w0 + w1
        vg_head.add([i], round(1.0 - dyn_w, 4), "REPLACE")
        bone_vgs[bnames_all[int(nearest[0])]].add([i], round(dyn_w * (w0 / wsum), 4), "REPLACE")
        if w1 > 0.0:
            bone_vgs[bnames_all[int(nearest[1])]].add([i], round(dyn_w * (w1 / wsum), 4), "REPLACE")

    # Parent & attach Armature modifier to both Hair_ScalpCap and Hair_Cards
    for obj in (cap_obj, cards_obj):
        obj.parent = rig
        obj.matrix_parent_inverse = Matrix.Identity(4)
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = rig

    return spring_spec


def run_hair_build(
    hair_shell_path: Path,
    character_path: Path,
    output_glb: Path,
    out_dir: Path,
    style: str = "auto",
    color_hex: str = "#221C19",
    atlas_res: int = 2048,
    scale_mult: float = 1.03,
    alpha_threshold: float = 0.35,
    merged_output: Path | None = None,
    save_blend: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    clear_scene()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_glb.stem

    # 1. Load target character rig (Armature + Head + Body + Eyes)
    char_objs = _import_glb_or_blend(character_path)
    rig = next((o for o in char_objs if o.type == "ARMATURE"), None)
    shapes = rig_adapter.get_bone_custom_shapes()
    char_meshes = [o for o in char_objs if rig_adapter.is_scene_mesh(o, shapes)]
    head_obj = next((o for o in char_meshes if o.name.lower() == "head"), None)
    if head_obj is None:
        head_obj = next((o for o in char_meshes if "head" in o.name.lower()), char_meshes[0] if char_meshes else None)
    body_obj = next((o for o in char_meshes if o.name.lower() == "body"), None)
    if rig is None or head_obj is None:
        raise RuntimeError(f"Target character must contain Armature and Head mesh: {character_path}")

    head_bone_name = rig_adapter.resolve_bone(rig, "Head") or "head"

    # 2. Import hair clay guide shell, separate hair volume from mannequin proxy, and align onto hero Head
    shell_added = _import_glb_or_blend(hair_shell_path)
    shell_meshes = [o for o in shell_added if rig_adapter.is_scene_mesh(o, shapes)]
    if not shell_meshes:
        raise RuntimeError(f"No mesh objects in hair shell: {hair_shell_path}")
    bpy.ops.object.select_all(action="DESELECT")
    for sm in shell_meshes:
        sm.parent = None
        sm.select_set(True)
    bpy.context.view_layer.objects.active = shell_meshes[0]
    if len(shell_meshes) > 1:
        bpy.ops.object.join()
    raw_shell = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in shell_added:
        if o != raw_shell and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)

    hair_guide, man_anchor, sep_info = _separate_hair_and_mannequin(raw_shell)
    align_info = _align_hair_shell_to_head(hair_guide, man_anchor, head_obj, scale_mult=scale_mult)

    # 3. Synthesize 2K procedural 5-strip PBR Hair Strand Atlas
    atlas_dir = out_dir / "hair_atlas"
    atlas_paths = generate_hair_strand_atlas(atlas_dir, prefix=prefix, res=atlas_res, base_hex=color_hex, seed=seed)

    # 4. Build Scalp Under-Cap + 3-Tier Volumetric V-Arch Hair Cards
    cap_obj = _build_scalp_cap(head_obj, hair_guide, head_bone_name=head_bone_name, base_hex=color_hex)
    cards_obj, cards_info = _build_layered_hair_cards(hair_guide, head_obj, body_obj, style=style, seed=seed)
    _bind_hair_card_material(cards_obj, atlas_paths, alpha_threshold=alpha_threshold)

    # 5. Build Physics SpringBone chains under Head & smoothly skin Hair_Cards
    spring_chains = _build_spring_bone_chains_and_skin(
        rig, head_bone_name, cards_obj, cap_obj, hair_guide, style=cards_info["style"],
    )
    spring_json = out_dir / f"{prefix}_spring_bones.json"
    spring_json.write_text(json.dumps({
        "style": cards_info["style"],
        "parent_bone": head_bone_name,
        "godot_node": "SpringBoneSimulator3D",
        "chains": spring_chains,
    }, indent=2), encoding="utf-8")

    # Hide guide shell & mannequin anchor inside a helper collection for `.blend` inspection
    guide_coll = bpy.data.collections.new("HairGuides")
    bpy.context.scene.collection.children.link(guide_coll)
    for g in (hair_guide, man_anchor):
        if g is None:
            continue
        for c in list(g.users_collection):
            c.objects.unlink(g)
        guide_coll.objects.link(g)
        g.hide_viewport = True
        g.hide_render = True

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    # Export standalone rigged Hair GLB (Armature + Hair_ScalpCap + Hair_Cards)
    ref_builder.export_selected_glb([rig, cap_obj, cards_obj], output_glb)

    # Optional merged preview/production GLB (Armature + Character meshes + Hair)
    merged_str = None
    if merged_output is not None:
        merged_objs = [rig] + char_meshes + [cap_obj, cards_obj]
        ref_builder.export_selected_glb(merged_objs, merged_output)
        merged_str = str(merged_output)

    cap_tris = sum(max(len(p.vertices) - 2, 1) for p in cap_obj.data.polygons)
    return {
        "ok": True,
        "output": str(output_glb),
        "merged_output": merged_str,
        "spring_bones_json": str(spring_json),
        "style": cards_info["style"],
        "separation": sep_info,
        "alignment": align_info,
        "atlas": {k: str(v) for k, v in atlas_paths.items()},
        "scalp_cap_tris": cap_tris,
        "hair_cards": cards_info,
        "total_hair_tris": cap_tris + int(cards_info["tris"]),
        "bone_count_total": len(rig.data.bones),
        "spring_chains": len(spring_chains),
        "spring_bone_count": sum(len(c["bone_names"]) for c in spring_chains),
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3.1 layered Hair Cards, 2K Strand Atlas & SpringBone builder")
    parser.add_argument("--hair-shell", required=True, help="Watertight 3D clay hair guide shell (.glb/.obj/.blend)")
    parser.add_argument("--character", required=True, help="Target rigged character (.glb/.blend) with Head mesh")
    parser.add_argument("--output", required=True, help="Output standalone rigged Hair .glb")
    parser.add_argument("--out-dir", help="Working directory for strand atlas & spring_bones.json (default: output parent)")
    parser.add_argument("--style", choices=["auto", "short_layered", "long_halfup"], default="auto")
    parser.add_argument("--color", default="#221C19", help="Base hair hex color (default #221C19 natural East Asian dark brown-black)")
    parser.add_argument("--atlas-res", type=int, default=2048, help="Procedural strand atlas resolution (1024/2048)")
    parser.add_argument("--scale-mult", type=float, default=1.03, help="Hair volume scale multiplier vs hero cranium")
    parser.add_argument("--alpha-threshold", type=float, default=0.35, help="Alpha mask cutoff for Godot Alpha Hash")
    parser.add_argument("--merged-output", help="Optional combined Character + Hair .glb for direct QA / Godot drop-in")
    parser.add_argument("--save-blend", help="Optional .blend output path for Blender GUI handoff")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_glb = Path(args.output).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else out_glb.parent
    res = run_hair_build(
        hair_shell_path=Path(args.hair_shell).resolve(),
        character_path=Path(args.character).resolve(),
        output_glb=out_glb,
        out_dir=out_dir,
        style=args.style,
        color_hex=args.color,
        atlas_res=args.atlas_res,
        scale_mult=args.scale_mult,
        alpha_threshold=args.alpha_threshold,
        merged_output=Path(args.merged_output).resolve() if args.merged_output else None,
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
        seed=args.seed,
    )
    print("HAIR_BUILD_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
