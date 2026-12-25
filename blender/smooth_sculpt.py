"""
Headless Blender 5.3.1 regional feature-preserving sculpt smoother & seamless UV prep (`smooth-sculpt`).

Designed to eliminate coarse 32^3 voxel faceting on watertight AI-generated high-poly sculpts
(e.g. Pixal3D MultiView / TRELLIS.2 bald heads or organic sculpts) before UltraTex re-texturing,
Cycles cage baking, or topology wrapping:

  1. Optional flat pedestal slice (`--bottom-slice-frac`, default 0.11 for `head_bust`) + watertight cap
     BEFORE voxel remeshing to eliminate wafer-thin collarbone edges and pinhole artifacts.
  2. Uniform volume-preserving Voxel Remesh (`--voxel-rel` / `--voxel-size`) + largest-shell cleanup.
  3. Regional Gaussian feature-protection mask (`SmoothMask` vertex group) in `head_bust` mode:
     strongly smooths cranium, back of head, temples, cheeks, and neck while preserving sharp
     eyes/brows/nose/lips, full ear helix/concha/lobe, and the flat pedestal rim.
  4. Guaranteed-clean 2-island UV unwrap (`head_2island`: 1 seamless head/face skin island with
     a single continuous midline seam down the back of the head + 1 flat bottom cap island),
     or Smart UV Project (`smart`), or `keep`/`none`.
  5. Optional neutral white PBR base (`neutral_white`) ready for `--geom mesh --tex ultratex`
     without darkening/attenuating projected textures, plus optional `--save-blend` GUI handoff.
"""

from __future__ import annotations

import argparse
from collections import deque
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
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_meshes(filepath: Path) -> list[bpy.types.Object]:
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
        raise ValueError(f"Unsupported mesh format: {ext}")

    bpy.context.view_layer.update()
    shapes = rig_adapter.get_bone_custom_shapes()
    return [o for o in bpy.data.objects if rig_adapter.is_scene_mesh(o, shapes)]


def _read_vertex_coords(mesh: bpy.types.Mesh) -> np.ndarray:
    n = len(mesh.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    buf = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", buf)
    return buf.reshape((n, 3))


def _slice_bottom_pedestal(obj: bpy.types.Object, slice_frac: float) -> float:
    """Slice bottom `slice_frac` of Z height flat and cap open boundaries cleanly before voxel remesh."""
    coords = _read_vertex_coords(obj.data)
    z_min = float(coords[:, 2].min())
    z_max = float(coords[:, 2].max())
    z_slice = z_min + slice_frac * (z_max - z_min)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        dist=1e-5,
        plane_co=Vector((0.0, 0.0, z_slice)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )
    open_edges = [e for e in bm.edges if e.is_boundary]
    if open_edges:
        bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
    rem_open = [e for e in bm.edges if e.is_boundary]
    if rem_open:
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=rem_open)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    return z_slice


def _keep_largest_component(obj: bpy.types.Object) -> int:
    """Drop stray floating disconnected components after remeshing; returns count of dropped components."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    n_faces = len(bm.faces)
    if n_faces == 0:
        bm.free()
        return 0

    visited = [False] * n_faces
    components: list[list[int]] = []
    for start_idx in range(n_faces):
        if visited[start_idx]:
            continue
        comp: list[int] = []
        q = deque([start_idx])
        visited[start_idx] = True
        while q:
            fi = q.popleft()
            comp.append(fi)
            f = bm.faces[fi]
            for e in f.edges:
                for nf in e.link_faces:
                    ni = nf.index
                    if not visited[ni]:
                        visited[ni] = True
                        q.append(ni)
        components.append(comp)

    if len(components) <= 1:
        bm.free()
        return 0

    largest_idx = max(range(len(components)), key=lambda i: len(components[i]))
    drop_faces = [bm.faces[fi] for i, comp in enumerate(components) if i != largest_idx for fi in comp]
    bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(components) - 1


def _detect_front_sign(coords: np.ndarray, front_axis: str) -> float:
    """Return -1.0 when mesh faces Blender -Y (glTF +Z front), +1.0 when mesh faces +Y."""
    if front_axis == "-y":
        return -1.0
    if front_axis == "+y":
        return 1.0

    bmin = coords.min(axis=0)
    bmax = coords.max(axis=0)
    size = np.maximum(bmax - bmin, 1e-6)
    cx = 0.5 * float(bmin[0] + bmax[0])
    mid_z = float(bmin[2]) + 0.50 * float(size[2])

    # Compare midline nose protrusion past flanking cheek strips on -Y vs +Y sides.
    # Unlike comparing against bbox midpoint cy (which degenerates when nose and occiput
    # define bmin_y and bmax_y), local midline-vs-flank prominence isolates the nose ridge.
    z_band = coords[np.abs(coords[:, 2] - mid_z) < 0.09 * float(size[2])]
    if len(z_band) == 0:
        return -1.0
    dx = np.abs(z_band[:, 0] - cx)
    center = z_band[dx < 0.06 * float(size[0])]
    flank = z_band[(dx >= 0.14 * float(size[0])) & (dx <= 0.30 * float(size[0]))]
    if len(center) > 0 and len(flank) > 0:
        protrusion_neg_y = float(np.percentile(flank[:, 1], 5)) - float(center[:, 1].min())
        protrusion_pos_y = float(center[:, 1].max()) - float(np.percentile(flank[:, 1], 95))
        if abs(protrusion_neg_y - protrusion_pos_y) > 1e-4 * float(size[1]):
            return -1.0 if protrusion_neg_y > protrusion_pos_y else 1.0

    mean_y = float(z_band[:, 1].mean())
    ref = center if len(center) > 0 else z_band
    return -1.0 if abs(float(ref[:, 1].min()) - mean_y) >= abs(float(ref[:, 1].max()) - mean_y) else 1.0


def _build_smooth_mask(
    obj: bpy.types.Object,
    mode: str,
    front_sign: float,
    protect_face: bool,
    protect_ears: bool,
    protect_bottom: bool,
    min_weight: float,
) -> dict[str, Any]:
    """Create `SmoothMask` vertex group (1.0 = full smooth, `min_weight` = strongly protected features)."""
    coords = _read_vertex_coords(obj.data)
    bmin = coords.min(axis=0)
    bmax = coords.max(axis=0)
    size = np.maximum(bmax - bmin, 1e-6)
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])

    nx = (coords[:, 0] - cx) / (0.5 * size[0])
    ny = front_sign * (coords[:, 1] - cy) / (0.5 * size[1])
    nz = (coords[:, 2] - bmin[2]) / size[2]

    protect = np.zeros(len(coords), dtype=np.float32)

    if mode == "head_bust":
        if protect_face:
            dx_f = np.maximum(0.0, np.abs(nx) - 0.34) / 0.16
            dz_f = np.where(nz < 0.34, (0.34 - nz) / 0.07, np.where(nz > 0.67, (nz - 0.67) / 0.07, 0.0))
            dy_f = np.maximum(0.0, 0.56 - ny) / 0.22
            face_protect = np.exp(-(dx_f * dx_f + dz_f * dz_f + dy_f * dy_f) * 1.8)
            protect = np.maximum(protect, face_protect)

        if protect_ears:
            dx_e = np.maximum(0.0, 0.60 - np.abs(nx)) / 0.12
            dy_e = np.where(ny < -0.34, (-0.34 - ny) / 0.14, np.where(ny > 0.20, (ny - 0.20) / 0.14, 0.0))
            dz_e = np.where(nz < 0.40, (0.40 - nz) / 0.08, np.where(nz > 0.72, (nz - 0.72) / 0.08, 0.0))
            ear_protect = np.exp(-(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e) * 2.0)
            protect = np.maximum(protect, ear_protect)

    if protect_bottom:
        bot_protect = np.where(nz < 0.025, 1.0, 0.0).astype(np.float32)
        protect = np.maximum(protect, bot_protect)

    mw = float(np.clip(min_weight, 0.0, 1.0))
    weights = np.maximum(mw, 1.0 - (1.0 - mw) * protect)

    if "SmoothMask" in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups["SmoothMask"])
    vg = obj.vertex_groups.new(name="SmoothMask")

    # Bucket weights to 0.005 precision for fast batch VertexGroup.add calls
    quantized = np.round(weights * 200.0).astype(np.int32)
    unique_bins = np.unique(quantized)
    for b in unique_bins:
        idxs = np.flatnonzero(quantized == b).tolist()
        vg.add(idxs, float(b) / 200.0, "REPLACE")

    return {
        "protected_verts_gt_50pct": int(np.sum(protect > 0.5)),
        "mean_smooth_weight": round(float(weights.mean()), 4),
    }


def _unwrap_head_2island(
    obj: bpy.types.Object,
    front_sign: float,
    uv_method: str,
    uv_margin: float,
) -> int:
    """
    Mark a guaranteed 2-island seam topology on a watertight head/bust mesh:
      1. Clean single-component bottom cap loop at `z_bot_ring` (eliminates jagged micro-islands).
      2. Single non-branching A* shortest-path midline seam up the back of the head from the bottom
         ring to the top crown (opens the dome for low-distortion face UVs without ever splitting
         the head skin into extra islands).
    """
    coords = _read_vertex_coords(obj.data)
    bmin = coords.min(axis=0)
    bmax = coords.max(axis=0)
    size = np.maximum(bmax - bmin, 1e-6)
    cx = 0.5 * float(bmin[0] + bmax[0])
    cy = 0.5 * float(bmin[1] + bmax[1])
    z_bot_ring = float(bmin[2]) + 0.018 * float(size[2])
    half_sx = max(0.5 * float(size[0]), 1e-6)
    half_sy = max(0.5 * float(size[1]), 1e-6)

    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for e in bm.edges:
        e.seam = False

    def _largest_face_component(face_indices: set[int]) -> set[int]:
        visited: set[int] = set()
        best: set[int] = set()
        for start in face_indices:
            if start in visited:
                continue
            comp: set[int] = set()
            q = deque([start])
            visited.add(start)
            while q:
                fi = q.popleft()
                comp.add(fi)
                for e in bm.faces[fi].edges:
                    for nf in e.link_faces:
                        ni = nf.index
                        if ni in face_indices and ni not in visited:
                            visited.add(ni)
                            q.append(ni)
            if len(comp) > len(best):
                best = comp
        return best

    all_face_ids = {f.index for f in bm.faces}
    cand_bottom = {f.index for f in bm.faces if f.calc_center_median().z < z_bot_ring}
    if not cand_bottom:
        # Fallback if mesh has very sparse bottom vertices: take bottom-most 1% faces
        z_order = sorted(bm.faces, key=lambda f: f.calc_center_median().z)
        cand_bottom = {f.index for f in z_order[: max(1, len(z_order) // 100)]}

    # Ensure both head_faces and bottom_faces are single connected regions
    head_faces = _largest_face_component(all_face_ids - cand_bottom)
    bottom_faces = _largest_face_component(all_face_ids - head_faces)
    head_faces = all_face_ids - bottom_faces

    seam_count = 0
    ring_verts: set[int] = set()
    for e in bm.edges:
        if len(e.link_faces) == 2:
            in0 = e.link_faces[0].index in bottom_faces
            in1 = e.link_faces[1].index in bottom_faces
            if in0 != in1:
                e.seam = True
                seam_count += 1
                ring_verts.add(e.verts[0].index)
                ring_verts.add(e.verts[1].index)

    # Identify vertices strictly inside bottom cap (excluded from back midline path)
    bottom_only_verts = {
        v.index for fi in bottom_faces for v in bm.faces[fi].verts
    } - ring_verts

    # Pick back-midline start vertex on the bottom ring and crown end vertex on the head
    if ring_verts:
        def _start_score(vi: int) -> float:
            co = bm.verts[vi].co
            nx = (co.x - cx) / half_sx
            ny = front_sign * (co.y - cy) / half_sy
            # Prefer back side (ny < 0) and centered at nx = 0
            return abs(nx) * 4.0 + ny

        start_vi = min(ring_verts, key=_start_score)
        head_interior_verts = {
            v.index for fi in head_faces for v in bm.faces[fi].verts
        } - ring_verts - bottom_only_verts

        if head_interior_verts:
            def _crown_score(vi: int) -> float:
                co = bm.verts[vi].co
                nx = (co.x - cx) / half_sx
                ny = front_sign * (co.y - cy) / half_sy
                nz = (co.z - float(bmin[2])) / float(size[2])
                # Target top crown slightly toward the back midline (nz ~ 1.0, nx ~ 0, ny ~ -0.08)
                return (1.0 - nz) * 4.0 + abs(nx) * 2.0 + abs(ny + 0.08) * 1.2

            goal_vi = min(head_interior_verts, key=_crown_score)
            goal_co = bm.verts[goal_vi].co

            # A* shortest simple path strictly inside head_interior_verts U {start_vi}
            blocked = bottom_only_verts | (ring_verts - {start_vi})
            pq: list[tuple[float, float, int]] = [(0.0, 0.0, start_vi)]
            best_g: dict[int, float] = {start_vi: 0.0}
            parent_edge: dict[int, tuple[int, bmesh.types.BMEdge]] = {}

            while pq:
                _f, g_cost, cur = heapq.heappop(pq)
                if cur == goal_vi:
                    break
                if g_cost > best_g.get(cur, float("inf")):
                    continue
                v_cur = bm.verts[cur]
                for e in v_cur.link_edges:
                    if e.seam:
                        continue
                    nxt_v = e.other_vert(v_cur)
                    nxt = nxt_v.index
                    if nxt in blocked:
                        continue
                    mid = 0.5 * (v_cur.co + nxt_v.co)
                    nx = (mid.x - cx) / half_sx
                    ny = front_sign * (mid.y - cy) / half_sy
                    elen = max(e.calc_length(), 1e-6)
                    # Strong penalty for drifting off x=cx or crossing onto the front face (ny > 0.05)
                    front_pen = 120.0 * max(0.0, ny - 0.05)
                    step_cost = elen * (1.0 + 35.0 * (nx * nx) + front_pen)
                    ng = g_cost + step_cost
                    if ng < best_g.get(nxt, float("inf")):
                        best_g[nxt] = ng
                        parent_edge[nxt] = (cur, e)
                        h = (nxt_v.co - goal_co).length
                        heapq.heappush(pq, (ng + h, ng, nxt))

            if goal_vi in parent_edge:
                cur = goal_vi
                while cur != start_vi:
                    prev, edge = parent_edge[cur]
                    if not edge.seam:
                        edge.seam = True
                        seam_count += 1
                    cur = prev

    bmesh.update_edit_mesh(obj.data)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method=uv_method, margin=uv_margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    return seam_count


def _unwrap_smart(obj: bpy.types.Object, uv_margin: float) -> None:
    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=uv_margin)
    bpy.ops.object.mode_set(mode="OBJECT")


def _analyze_mesh_topology_and_uv(obj: bpy.types.Object) -> dict[str, Any]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    seam_edges = sum(1 for e in bm.edges if e.seam)
    tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)

    uv_islands = 0
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is not None and len(bm.faces) > 0:
        n_faces = len(bm.faces)
        visited = [False] * n_faces
        for start in range(n_faces):
            if visited[start]:
                continue
            uv_islands += 1
            q = deque([start])
            visited[start] = True
            while q:
                fi = q.popleft()
                f = bm.faces[fi]
                f_uv = {lp.vert.index: lp[uv_layer].uv for lp in f.loops}
                for e in f.edges:
                    if e.seam:
                        continue
                    v0, v1 = e.verts[0].index, e.verts[1].index
                    for nf in e.link_faces:
                        ni = nf.index
                        if visited[ni]:
                            continue
                        nf_uv = {lp.vert.index: lp[uv_layer].uv for lp in nf.loops}
                        if (
                            (f_uv[v0] - nf_uv[v0]).length_squared < 1e-8
                            and (f_uv[v1] - nf_uv[v1]).length_squared < 1e-8
                        ):
                            visited[ni] = True
                            q.append(ni)

    bm.free()
    return {
        "verts": len(obj.data.vertices),
        "polys": len(obj.data.polygons),
        "tris": tris,
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "is_watertight": (non_manifold == 0 and boundary == 0),
        "uv_layers": [u.name for u in obj.data.uv_layers],
        "uv_seam_edges": seam_edges,
        "uv_islands": uv_islands,
    }


def _apply_material(obj: bpy.types.Object, material_mode: str) -> str | None:
    if material_mode == "keep":
        return obj.data.materials[0].name if obj.data.materials and obj.data.materials[0] else None

    if material_mode == "neutral_white":
        mat = bpy.data.materials.new("SmoothSculpt_NeutralWhite")
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
        bsdf.inputs["Metallic"].default_value = 1.0
    elif material_mode == "clay":
        mat = bpy.data.materials.new("SmoothSculpt_Clay")
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.55, 0.42, 0.34, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.52
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        raise ValueError(f"Unsupported material_mode: {material_mode}")

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat.name


def run_smooth_sculpt(
    input_path: Path,
    output_path: Path,
    mode: str = "head_bust",
    bottom_slice_frac: float | None = None,
    voxel_size: float | None = None,
    voxel_rel: float = 0.0063,
    front_axis: str = "auto",
    protect_face: bool = True,
    protect_ears: bool = True,
    min_smooth_weight: float = 0.03,
    smooth_iters: int | None = None,
    smooth_factor: float = 0.5,
    corrective_iters: int | None = None,
    corrective_factor: float = 0.85,
    finish_iters: int = 2,
    finish_factor: float = 0.35,
    target_tris: int = 0,
    uv_mode: str = "auto",
    uv_method: str = "CONFORMAL",
    uv_margin: float = 0.02,
    material_mode: str = "neutral_white",
    save_blend: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    clear_scene()
    warnings: list[str] = []

    meshes = import_meshes(input_path)
    if not meshes:
        raise RuntimeError(f"No mesh objects found in input: {input_path}")

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
        warnings.append(f"Joined {len(meshes)} input mesh objects prior to sculpt smoothing.")
    obj = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    input_verts = len(obj.data.vertices)
    input_polys = len(obj.data.polygons)

    # Resolve mode defaults
    eff_slice = (0.11 if mode == "head_bust" else 0.0) if bottom_slice_frac is None else float(bottom_slice_frac)
    eff_smooth_iters = (50 if mode == "head_bust" else 15) if smooth_iters is None else int(smooth_iters)
    eff_corr_iters = (30 if mode == "head_bust" else 10) if corrective_iters is None else int(corrective_iters)
    eff_uv_mode = ("head_2island" if mode == "head_bust" else "smart") if uv_mode == "auto" else uv_mode

    # 1. Optional flat bottom pedestal slice + watertight cap BEFORE voxel remesh
    z_sliced_at: float | None = None
    if eff_slice > 0.0:
        if eff_slice >= 0.5:
            raise ValueError(f"--bottom-slice-frac must be < 0.5, got {eff_slice}")
        z_sliced_at = round(_slice_bottom_pedestal(obj, eff_slice), 5)

    # 2. Optional uniform volume-preserving Voxel Remesh + stray component cleanup
    coords_pre = _read_vertex_coords(obj.data)
    extents_pre = coords_pre.max(axis=0) - coords_pre.min(axis=0)
    max_extent = float(np.max(extents_pre))
    if voxel_size is None:
        eff_voxel_size = max(1e-4, float(voxel_rel) * max_extent) if voxel_rel > 0.0 else 0.0
    else:
        eff_voxel_size = float(voxel_size)

    dropped_components = 0
    if eff_voxel_size > 0.0:
        obj.data.remesh_voxel_size = eff_voxel_size
        obj.data.remesh_voxel_adaptivity = 0.0
        obj.data.use_remesh_preserve_volume = True
        bpy.ops.object.voxel_remesh()
        dropped_components = _keep_largest_component(obj)
        if dropped_components > 0:
            warnings.append(f"Dropped {dropped_components} tiny disconnected floating component(s) after voxel remesh.")

    # 3. Regional feature-preserving smooth mask + multi-stage smoothing
    coords_mid = _read_vertex_coords(obj.data)
    front_sign = _detect_front_sign(coords_mid, front_axis)
    mask_stats = _build_smooth_mask(
        obj,
        mode=mode,
        front_sign=front_sign,
        protect_face=protect_face,
        protect_ears=protect_ears,
        protect_bottom=(eff_slice > 0.0 or mode == "head_bust"),
        min_weight=min_smooth_weight,
    )

    bpy.context.view_layer.objects.active = obj
    if eff_smooth_iters > 0:
        m1 = obj.modifiers.new("SmoothStrong", "SMOOTH")
        m1.factor = float(smooth_factor)
        m1.iterations = eff_smooth_iters
        m1.vertex_group = "SmoothMask"
        bpy.ops.object.modifier_apply(modifier=m1.name)

    if eff_corr_iters > 0:
        m2 = obj.modifiers.new("CorrSmooth", "CORRECTIVE_SMOOTH")
        m2.factor = float(corrective_factor)
        m2.iterations = eff_corr_iters
        m2.smooth_type = "LENGTH_WEIGHTED"
        m2.vertex_group = "SmoothMask"
        bpy.ops.object.modifier_apply(modifier=m2.name)

    if finish_iters > 0:
        m3 = obj.modifiers.new("GlobalFinish", "CORRECTIVE_SMOOTH")
        m3.factor = float(finish_factor)
        m3.iterations = int(finish_iters)
        m3.smooth_type = "LENGTH_WEIGHTED"
        bpy.ops.object.modifier_apply(modifier=m3.name)

    # 4. Optional decimation before UV unwrap
    if target_tris > 0:
        cur_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
        if cur_tris > target_tris:
            dec = obj.modifiers.new("Decimate", "DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = max(0.01, min(1.0, float(target_tris) / float(cur_tris)))
            bpy.ops.object.modifier_apply(modifier=dec.name)

    # Smooth normals across all polygons
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

    # 5. Seamless UV unwrap
    if eff_uv_mode == "head_2island":
        _unwrap_head_2island(obj, front_sign=front_sign, uv_method=uv_method, uv_margin=uv_margin)
    elif eff_uv_mode == "smart":
        _unwrap_smart(obj, uv_margin=uv_margin)
    elif eff_uv_mode in ("keep", "none"):
        pass
    else:
        raise ValueError(f"Unsupported uv_mode: {eff_uv_mode}")

    # 6. Material setup
    mat_name = _apply_material(obj, material_mode)

    # 7. Final inspection metrics
    topo = _analyze_mesh_topology_and_uv(obj)
    if not topo["is_watertight"]:
        warnings.append(
            f"Output mesh is not strictly watertight (non_manifold={topo['non_manifold_edges']}, boundary={topo['boundary_edges']})."
        )

    coords_final = _read_vertex_coords(obj.data)
    bmin_f = coords_final.min(axis=0)
    bmax_f = coords_final.max(axis=0)
    size_f = bmax_f - bmin_f

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(output_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_texcoords=(eff_uv_mode != "none"),
        export_normals=True,
        export_materials="EXPORT",
        export_animations=False,
    )

    return {
        "ok": True,
        "input": str(input_path),
        "output": str(output_path),
        "mode": mode,
        "front_sign": front_sign,
        "bottom_slice_frac": eff_slice,
        "bottom_slice_z": z_sliced_at,
        "voxel_size_used": round(eff_voxel_size, 6),
        "dropped_components": dropped_components,
        "smooth_iters": eff_smooth_iters,
        "corrective_iters": eff_corr_iters,
        "finish_iters": int(finish_iters),
        "mask_stats": mask_stats,
        "uv_mode": eff_uv_mode,
        "material": mat_name,
        "input_verts": input_verts,
        "input_polys": input_polys,
        "output_verts": topo["verts"],
        "output_polys": topo["polys"],
        "output_tris": topo["tris"],
        "non_manifold_edges": topo["non_manifold_edges"],
        "boundary_edges": topo["boundary_edges"],
        "is_watertight": topo["is_watertight"],
        "uv_layers": topo["uv_layers"],
        "uv_seam_edges": topo["uv_seam_edges"],
        "uv_islands": topo["uv_islands"],
        "bounds_min": [round(float(x), 4) for x in bmin_f],
        "bounds_max": [round(float(x), 4) for x in bmax_f],
        "size_xyz": [round(float(x), 4) for x in size_f],
        "blend_path": str(save_blend) if save_blend else None,
        "elapsed_s": round(time.time() - t0, 2),
        "warnings": warnings,
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3.1 feature-preserving sculpt smoother & 2-island UV prep")
    parser.add_argument("--input", required=True, help="Input high-poly sculpt (.glb/.gltf/.fbx/.obj/.blend)")
    parser.add_argument("--output", required=True, help="Output smoothed .glb path")
    parser.add_argument("--mode", choices=["head_bust", "organic"], default="head_bust")
    parser.add_argument("--bottom-slice-frac", type=float, help="Bottom Z fraction sliced flat & capped before remesh (default 0.11 for head_bust, 0.0 for organic)")
    parser.add_argument("--voxel-size", type=float, help="Explicit voxel remesh size in meters (0 skips voxel remesh; default auto via --voxel-rel)")
    parser.add_argument("--voxel-rel", type=float, default=0.0063, help="Auto voxel size relative to max bounding extent (default 0.0063 -> ~80k quads)")
    parser.add_argument("--front-axis", choices=["auto", "-y", "+y"], default="auto", help="Front direction of head in Blender Z-up space")
    parser.add_argument("--no-protect-face", action="store_true", help="Disable eyes/nose/lips protection mask in head_bust mode")
    parser.add_argument("--no-protect-ears", action="store_true", help="Disable ear helix/lobe protection mask in head_bust mode")
    parser.add_argument("--min-smooth-weight", type=float, default=0.03, help="Minimum smooth weight inside protected zones (default 0.03)")
    parser.add_argument("--smooth-iters", type=int, help="Laplacian SMOOTH iterations (default 50 for head_bust, 15 for organic)")
    parser.add_argument("--smooth-factor", type=float, default=0.5, help="Laplacian SMOOTH factor (default 0.5)")
    parser.add_argument("--corrective-iters", type=int, help="LENGTH_WEIGHTED CORRECTIVE_SMOOTH iterations (default 30 for head_bust, 10 for organic)")
    parser.add_argument("--corrective-factor", type=float, default=0.85, help="CORRECTIVE_SMOOTH factor (default 0.85)")
    parser.add_argument("--finish-iters", type=int, default=2, help="Global gentle finish CORRECTIVE_SMOOTH iterations (default 2)")
    parser.add_argument("--finish-factor", type=float, default=0.35, help="Global finish factor (default 0.35)")
    parser.add_argument("--target-tris", type=int, default=0, help="Optional target triangle count after smoothing (0 keeps uniform remesh)")
    parser.add_argument("--uv-mode", choices=["auto", "head_2island", "smart", "keep", "none"], default="auto")
    parser.add_argument("--uv-method", choices=["CONFORMAL", "ANGLE_BASED"], default="CONFORMAL")
    parser.add_argument("--uv-margin", type=float, default=0.02)
    parser.add_argument("--material-mode", choices=["neutral_white", "clay", "keep"], default="neutral_white")
    parser.add_argument("--save-blend", help="Optional .blend path to save smoothed sculpt & SmoothMask for GUI handoff")
    args = parser.parse_args(argv)

    res = run_smooth_sculpt(
        input_path=Path(args.input).resolve(),
        output_path=Path(args.output).resolve(),
        mode=args.mode,
        bottom_slice_frac=args.bottom_slice_frac,
        voxel_size=args.voxel_size,
        voxel_rel=args.voxel_rel,
        front_axis=args.front_axis,
        protect_face=not args.no_protect_face,
        protect_ears=not args.no_protect_ears,
        min_smooth_weight=args.min_smooth_weight,
        smooth_iters=args.smooth_iters,
        smooth_factor=args.smooth_factor,
        corrective_iters=args.corrective_iters,
        corrective_factor=args.corrective_factor,
        finish_iters=args.finish_iters,
        finish_factor=args.finish_factor,
        target_tris=args.target_tris,
        uv_mode=args.uv_mode,
        uv_method=args.uv_method,
        uv_margin=args.uv_margin,
        material_mode=args.material_mode,
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
    )
    print("SMOOTH_SCULPT_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
