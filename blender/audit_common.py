"""
Shared headless Blender 5.3.1 utilities for `rig-audit` and `anim-audit`.

Provides:
  - Universal asset loading (.glb/.gltf/.fbx/.obj/.blend)
  - Blender 5.3+ Slotted Actions & NLA track-safe action assignment
  - Rig-agnostic bilateral bone name mirroring (via `rig_adapter` + regex fallback)
  - UV-seam-aware mesh Topology (eliminates false-positive islands on glTF split seams)
  - Evaluated mesh array extraction & rest-pose snapshot helpers
  - Zero-dependency bitmap canvas, polyline, 3x5 ASCII text, and PNG I/O
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector
from mathutils.kdtree import KDTree

import rig_adapter

FONT_3X5: dict[str, str] = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", "A": "111101111101101", "B": "110101110101110",
    "C": "111100100100111", "D": "110101101101110", "E": "111100111100111", "F": "111100111100100",
    "G": "111100101101111", "H": "101101111101101", "I": "111010010010111", "J": "001001001101111",
    "K": "101101110101101", "L": "100100100100111", "M": "101111111101101", "N": "111101101101101",
    "O": "111101101101111", "P": "111101111100100", "Q": "111101101111001", "R": "111101110101101",
    "S": "111100111001111", "T": "111010010010010", "U": "101101101101111", "V": "101101101101010",
    "W": "101111111101101", "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
    ".": "000000000000010", "-": "000000111000000", ":": "000010000010000", "=": "000111000111000",
    "%": "101001010100101", "/": "001001010100100", "_": "000000000000111", "+": "000010111010000",
    " ": "000000000000000",
}

_SWAP_SIDE = {
    "l": "r", "r": "l", "L": "R", "R": "L",
    "left": "right", "right": "left",
    "Left": "Right", "Right": "Left",
    "LEFT": "RIGHT", "RIGHT": "LEFT",
}
_SIDE_PATTERNS = (
    re.compile(r"(?<=[_.\- ])[lrLR](?=$|[_.\- ])|^[lrLR](?=[_.\- ])"),
    re.compile(r"left|right|Left|Right|LEFT|RIGHT"),
)


def unit_mm() -> float:
    """Millimeters per Blender scene unit (1000.0 for standard 1m scenes)."""
    return float(bpy.context.scene.unit_settings.scale_length) * 1000.0


def load_asset(filepath: Path) -> None:
    """Load any supported 3D asset (.blend/.glb/.gltf/.fbx/.obj) into a clean scene."""
    ext = filepath.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(filepath))
        bpy.context.view_layer.update()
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


def find_armature(explicit_name: str | None = None) -> bpy.types.Object | None:
    """Return matching armature or the armature with the most bones."""
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        return None
    if explicit_name:
        for a in arms:
            if a.name == explicit_name:
                return a
        for a in arms:
            if explicit_name.lower() in a.name.lower():
                return a
        raise RuntimeError(f"Armature '{explicit_name}' not found. Available: {[a.name for a in arms]}")
    return max(arms, key=lambda a: len(a.data.bones))


def find_primary_mesh(arm_obj: bpy.types.Object, explicit_name: str | None = None) -> bpy.types.Object | None:
    """Select the target rigged mesh (explicit name, or largest body mesh via rig_adapter)."""
    if explicit_name:
        meshes = rig_adapter.find_rigged_meshes(arm_obj) if arm_obj else [
            o for o in bpy.data.objects if rig_adapter.is_scene_mesh(o)
        ]
        for m in meshes:
            if m.name == explicit_name:
                return m
        for m in meshes:
            if explicit_name.lower() in m.name.lower():
                return m
        raise RuntimeError(f"Mesh '{explicit_name}' not found. Available: {[m.name for m in meshes]}")
    bodies = rig_adapter.find_body_meshes(arm_obj, include_head=False) if arm_obj else []
    if bodies:
        return bodies[0]
    rigged = rig_adapter.find_rigged_meshes(arm_obj) if arm_obj else []
    if rigged:
        return max(rigged, key=lambda o: len(o.data.vertices))
    return None


def other_side(name: str, arm_obj: bpy.types.Object | None = None) -> str | None:
    """Return contralateral bone/group/key name; None for midline names."""
    if not name:
        return None
    if arm_obj is not None:
        canon = rig_adapter.canonicalize_role_name(name)
        if canon:
            if canon.startswith("Left"):
                hit = rig_adapter.resolve_bone(arm_obj, "Right" + canon[4:])
                if hit and hit != name:
                    return hit
            elif canon.startswith("Right"):
                hit = rig_adapter.resolve_bone(arm_obj, "Left" + canon[5:])
                if hit and hit != name:
                    return hit
    for pat in _SIDE_PATTERNS:
        if pat.search(name):
            swapped = pat.sub(lambda m: _SWAP_SIDE[m.group()], name)
            if swapped != name:
                return swapped
    return None


def lonely_names(names: list[str], arm_obj: bpy.types.Object | None = None) -> list[str]:
    """Return bilateral names whose opposite-side counterpart is missing."""
    pool = set(names)
    out: list[str] = []
    for n in names:
        mate = other_side(n, arm_obj)
        if mate and mate not in pool:
            out.append(n)
    return out


def list_actions_for_armature(arm_obj: bpy.types.Object) -> list[bpy.types.Action]:
    """Collect unique actions referenced by active action, NLA strips, or bpy.data.actions."""
    ordered: list[bpy.types.Action] = []
    seen: set[int] = set()

    def _add(act: bpy.types.Action | None) -> None:
        if act is not None and id(act) not in seen:
            seen.add(id(act))
            ordered.append(act)

    ad = arm_obj.animation_data if arm_obj else None
    if ad:
        _add(ad.action)
        for tr in ad.nla_tracks:
            for st in tr.strips:
                _add(st.action)
    for act in bpy.data.actions:
        _add(act)
    return ordered


def action_frame_range(action: bpy.types.Action) -> tuple[int, int]:
    """Return integer (start, end) frame bounds for an Action (Blender 5.3 Slotted Actions safe)."""
    lo, hi = action.frame_range
    if hi > lo:
        return int(math.floor(lo)), int(math.ceil(hi))
    # Fallback: scan channelbags / fcurves directly
    frames: list[float] = []
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        for fc in cb.fcurves:
                            for kp in fc.keyframe_points:
                                frames.append(float(kp.co.x))
    elif hasattr(action, "fcurves"):
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                frames.append(float(kp.co.x))
    if frames:
        return int(math.floor(min(frames))), int(math.ceil(max(frames)))
    return int(bpy.context.scene.frame_start), int(bpy.context.scene.frame_end)


def assign_action(arm_obj: bpy.types.Object, action: bpy.types.Action | str | None) -> bpy.types.Action | None:
    """Assign an Action to `arm_obj` safely on Blender 5.3+ (Slotted Actions + mute competing NLA tracks)."""
    if action is None:
        return None
    act = bpy.data.actions.get(action) if isinstance(action, str) else action
    if act is None:
        raise RuntimeError(f"Action '{action}' not found. Available: {[a.name for a in bpy.data.actions]}")
    ad = arm_obj.animation_data or arm_obj.animation_data_create()
    for tr in ad.nla_tracks:
        tr.mute = True
    ad.action = act
    if hasattr(ad, "action_slot"):
        slots = list(getattr(act, "slots", []))
        if slots and ad.action_slot is None:
            for slot in slots:
                try:
                    ad.action_slot = slot
                    break
                except Exception:
                    continue
    bpy.context.view_layer.update()
    return act


def clear_pose(arm_obj: bpy.types.Object) -> None:
    """Reset all pose bone transforms to rest identity."""
    if not arm_obj or not arm_obj.pose:
        return
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        pb.rotation_quaternion = Quaternion()
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
    bpy.context.view_layer.update()


def set_bone_rotation(arm_obj: bpy.types.Object, bone_name: str, quat: Quaternion) -> None:
    """Write a local rotation respecting the pose bone's native rotation_mode."""
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        raise RuntimeError(f"Pose bone '{bone_name}' not found on armature '{arm_obj.name}'.")
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = quat
    elif pb.rotation_mode == "AXIS_ANGLE":
        axis, angle = quat.to_axis_angle()
        pb.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
    else:
        pb.rotation_euler = quat.to_euler(pb.rotation_mode)


def bone_quat(arm_obj: bpy.types.Object, bone_name: str) -> Quaternion:
    """Read local rotation as Quaternion regardless of bone rotation_mode."""
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        raise RuntimeError(f"Pose bone '{bone_name}' not found on armature '{arm_obj.name}'.")
    if pb.rotation_mode == "QUATERNION":
        return pb.rotation_quaternion.copy()
    if pb.rotation_mode == "AXIS_ANGLE":
        angle, x, y, z = pb.rotation_axis_angle
        return Quaternion((x, y, z), angle)
    return pb.rotation_euler.to_quaternion()


def parse_frames(text: str | None) -> list[int]:
    """Parse '1,15,30' or '1:60:2' frame specs into integer frame list."""
    if not text:
        return [int(bpy.context.scene.frame_current)]
    frames: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            parts = [int(v) for v in token.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid frame range '{token}', expected start:end[:step]")
            start, end = parts[0], parts[1]
            step = parts[2] if len(parts) == 3 else (1 if end >= start else -1)
            if step == 0 or (end - start) * step < 0:
                raise ValueError(f"Invalid frame step in '{token}'")
            frames.extend(range(start, end + (1 if step > 0 else -1), step))
        else:
            frames.append(int(token))
    return frames


def evaluated_arrays(obj: bpy.types.Object, subsurf: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return world-space (vertices [N,3] float64, loop_triangles [T,3] int64) of evaluated mesh."""
    toggled: list[bpy.types.Modifier] = []
    if not subsurf:
        for mod in obj.modifiers:
            if mod.type in {"SUBSURF", "MULTIRES"} and mod.show_viewport:
                mod.show_viewport = False
                toggled.append(mod)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        count = len(mesh.vertices)
        co = np.empty(count * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        world = np.array(obj.matrix_world, dtype=np.float64)
        co = co @ world[:3, :3].T + world[:3, 3]
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        eval_obj.to_mesh_clear()
    finally:
        for mod in toggled:
            mod.show_viewport = True
    return co, tris


def rest_positions(arm_obj: bpy.types.Object, mesh_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate mesh in armature REST pose."""
    old = arm_obj.data.pose_position
    arm_obj.data.pose_position = "REST"
    bpy.context.view_layer.update()
    try:
        return evaluated_arrays(mesh_obj, subsurf=False)
    finally:
        arm_obj.data.pose_position = old
        bpy.context.view_layer.update()


def vertex_normals(co: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals from world positions and triangle indices."""
    face = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    out = np.zeros_like(co)
    for axis in range(3):
        for corner in range(3):
            out[:, axis] += np.bincount(tris[:, corner], face[:, axis], len(co))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Topology:
    """
    Base-mesh edge graph, UV-seam-bridged connectivity graph, and dominant deform bone per vertex.

    Real edges (`self.a`, `self.b`) are used for geometric edge length / Laplacian bump measurements.
    Seam-bridged adjacency (`self.conn_targets`, `self.conn_starts`) merges coincident UV-seam vertices
    (within 1e-5 m) so glTF UV-split seams never trigger false-positive weight islands or split hotspots.
    """

    def __init__(
        self,
        mesh_obj: bpy.types.Object,
        arm_obj: bpy.types.Object,
        tris: np.ndarray,
        rest_co: np.ndarray | None = None,
        weld_eps: float = 1e-5,
    ) -> None:
        mesh = mesh_obj.data
        self.count = len(mesh.vertices)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", edges)
        self.edges = edges.reshape(-1, 2)
        self.a = self.edges[:, 0]
        self.b = self.edges[:, 1]
        self.degree = np.maximum(np.bincount(self.edges.ravel(), minlength=self.count), 1)
        self.tris = tris

        # Build UV-seam-bridged adjacency (real edges + coincident vertex bridges)
        seam_a_list: list[int] = []
        seam_b_list: list[int] = []
        if rest_co is not None and self.count > 0 and weld_eps > 0.0:
            tree = KDTree(self.count)
            for idx in range(self.count):
                tree.insert(Vector(rest_co[idx]), idx)
            tree.balance()
            visited_root: dict[int, int] = {}
            for idx in range(self.count):
                if idx in visited_root:
                    continue
                hits = tree.find_range(Vector(rest_co[idx]), weld_eps)
                if len(hits) > 1:
                    rep = min(h[1] for h in hits)
                    for _, h_idx, _ in hits:
                        visited_root[h_idx] = rep
                        if h_idx != rep:
                            seam_a_list.append(rep)
                            seam_b_list.append(h_idx)

        self.seam_bridge_count = len(seam_a_list)
        if seam_a_list:
            sa = np.array(seam_a_list, dtype=np.int64)
            sb = np.array(seam_b_list, dtype=np.int64)
            ca = np.concatenate([self.a, sa])
            cb = np.concatenate([self.b, sb])
        else:
            ca, cb = self.a, self.b

        src = np.concatenate([ca, cb])
        dst = np.concatenate([cb, ca])
        order = np.argsort(src, kind="stable")
        self.conn_targets = dst[order]
        self.conn_starts = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=self.count))])

        # Dominant deform bone per vertex
        deform = {b.name for b in arm_obj.data.bones if b.use_deform}
        if not deform:
            deform = {b.name for b in arm_obj.data.bones}
        names = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform}
        dom_bones: list[str] = []
        for vert in mesh.vertices:
            best = max(((g.weight, names[g.group]) for g in vert.groups if g.group in names), default=(0.0, "(unweighted)"))
            dom_bones.append(best[1])
        self.bone = np.array(dom_bones)

    def neighbours(self, index: int) -> np.ndarray:
        return self.conn_targets[self.conn_starts[index] : self.conn_starts[index + 1]]

    def average(self, values: np.ndarray) -> np.ndarray:
        """Vertex + 1-ring neighbor average over real edges, ignoring NaNs."""
        ok = np.isfinite(values)
        filled = np.where(ok, values, 0.0)
        total = filled + np.bincount(self.a, filled[self.b], self.count) + np.bincount(self.b, filled[self.a], self.count)
        weight = ok.astype(np.float64) + np.bincount(self.a, ok[self.b].astype(np.float64), self.count) + np.bincount(self.b, ok[self.a].astype(np.float64), self.count)
        return np.where(weight > 0, total / np.maximum(weight, 1.0), np.nan)

    def components(self, flagged: np.ndarray) -> list[np.ndarray]:
        """Connected components of flagged vertices using UV-seam-bridged adjacency."""
        left = set(np.nonzero(flagged)[0].tolist())
        groups: list[np.ndarray] = []
        while left:
            stack = [left.pop()]
            group: list[int] = []
            while stack:
                idx = stack.pop()
                group.append(idx)
                for near in self.neighbours(idx).tolist():
                    if near in left:
                        left.remove(near)
                        stack.append(near)
            groups.append(np.array(group, dtype=np.int64))
        return groups


# ----------------------------------------------------------------- bitmap & PNG --

def canvas(height: int, width: int, color: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = color
    return img


def draw_polyline(
    image: np.ndarray,
    points: list[tuple[float, float]] | np.ndarray,
    color: tuple[int, int, int],
    closed: bool = False,
) -> None:
    height, width, _ = image.shape
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return
    ends = np.roll(pts, -1, axis=0) if closed else pts[1:]
    starts = pts if closed else pts[:-1]
    for (x0, y0), (x1, y1) in zip(starts, ends):
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        xs = np.rint(np.linspace(x0, x1, steps)).astype(int)
        ys = np.rint(np.linspace(y0, y1, steps)).astype(int)
        ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        image[ys[ok], xs[ok]] = color


def draw_text(
    image: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (0, 0, 0),
    scale: int = 2,
) -> None:
    height, width, _ = image.shape
    cursor = int(x)
    for char in text.upper():
        glyph = FONT_3X5.get(char, FONT_3X5[" "])
        for row in range(5):
            for col in range(3):
                if glyph[row * 3 + col] == "1":
                    y0 = int(y) + row * scale
                    x0 = cursor + col * scale
                    if 0 <= y0 <= height - scale and 0 <= x0 <= width - scale:
                        image[y0 : y0 + scale, x0 : x0 + scale] = color
        cursor += 4 * scale


def save_png(path: str | Path, rgb: np.ndarray) -> None:
    """Save HxWx3 uint8 RGB image (top-left origin) as PNG using Blender's built-in image API."""
    height, width, _ = rgb.shape
    image = bpy.data.images.new("_audit_tmp_png", width, height, alpha=False)
    buf = np.ones((height, width, 4), dtype=np.float32)
    buf[..., :3] = rgb[::-1].astype(np.float32) / 255.0
    image.pixels.foreach_set(buf.ravel())
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def load_png(path: str | Path) -> np.ndarray:
    """Load PNG as HxWx3 uint8 RGB array (top-left origin)."""
    image = bpy.data.images.load(str(path))
    width, height = image.size
    buf = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    bpy.data.images.remove(image)
    rgb = buf.reshape(height, width, 4)[::-1, :, :3]
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def set_background(scene: bpy.types.Scene, color: tuple[float, float, float]) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("_AuditWorld")
    world = scene.world
    world.color = color
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            world.use_nodes = True
        except Exception:
            pass
    if world.node_tree:
        for node in world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs[0].default_value = (*color, 1.0)
