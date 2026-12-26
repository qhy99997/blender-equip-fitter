"""
Headless Blender 5.3.1 dynamic skinning, weight hygiene, mirror symmetry & regression auditor (`rig-audit`).

Supports .glb / .gltf / .fbx / .obj / .blend via `rig_adapter` (auto-resolving Godot, MPFB2,
UE Mannequin, CC4/CC5, Mixamo, and Rigify skeletons with zero manual bone name typing).

Checks (`--checks all` or comma-separated subset of `islands,weights,mirror,scan,diff`):
  - islands : UV-seam-aware stray weight island scan + Godot/glTF per-vertex influence count hygiene
              (max influences, >4 and >8 influence vertex counts, unweighted vertex counts).
  - weights : Across-joint proximal bone weight leakage audit across all major limb joints (or deep
              per-bone linear-skinning displacement decomposition around `--focus-bone`), plus
              in-memory `--drop-weight` root-cause falsification.
  - mirror  : Bilateral symmetry audit (one-sided bones/groups/shape-keys/modifiers, rest shape gap,
              mirrored weight gap, and posed mirror limb comparison with optional contact sheets).
  - scan    : Automated anatomical preset stress scan (`shoulder` + `hip` via `rig_adapter`, or custom
              `--preset` / `--sweep` / `--action`) detecting thinning, thickening, whole-segment girth
              collapse, isolated spikes/pits, edge stretching, unintended distant drag, and frame pops,
              with optional Workbench clay + wireframe + rest hotspot contact sheets (`--shots N`).
  - diff    : Vertex-by-vertex regression comparison against a prior `--dump <file.npz>` baseline
              with `--intend <regex>` separation of planned vs unplanned deformation deltas.

Never modifies or saves the input file. Emits `RIG_AUDIT_RESULT_JSON:<json>` on stdout.

Algorithms adapted from `character-rig-craft` (MIT License, Copyright (c) 2026 YILING0013).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_common as ac
import rig_adapter

# Signal specification: key -> (description, default_threshold, unit)
SIGNALS: dict[str, tuple[str, float, str]] = {
    "thin": ("Cross-limb thickness loss vs rest (collapse/pinch/twist)", 0.28, "ratio"),
    "thick": ("Cross-limb thickness gain vs rest (inflation/bulge)", 0.35, "ratio"),
    "girth": ("Whole-segment volume change vs rest (uniform collapse/swelling)", 0.10, "ratio"),
    "spike": ("Isolated vertex spike or pit relative to neighbors", 1.8, "mm"),
    "stretch": ("Edge stretch ratio beyond rest length", 0.85, "factor"),
    "jump": ("Sudden frame-to-frame local pop (dense sequential frames only)", 0.8, "mm"),
    "drag": ("Unintended drift far from rotated joints", 2.0, "mm"),
}

# Anatomical stress-test directions in (front, outward, up)
SHOULDER_POSES: list[tuple[str, tuple[float, float, float]]] = [
    ("arm_down", (0.0, 0.05, -1.0)),
    ("arm_back_40", (-0.64, 0.1, -0.77)),
    ("arm_fwd_60", (0.87, 0.0, -0.5)),
    ("arm_fwd_90", (1.0, 0.0, 0.0)),
    ("arm_diag_90", (0.71, 0.71, 0.0)),
    ("arm_side_90", (0.0, 1.0, 0.0)),
    ("arm_fwd_150", (0.5, 0.0, 0.87)),
    ("arm_side_150", (0.0, 0.5, 0.87)),
    ("arm_low_cross", (0.55, -0.4, -0.73)),
    ("arm_across_chest", (0.8, -0.6, 0.0)),
    ("arm_high_cross", (0.6, -0.5, 0.62)),
]

# (name, thigh_dir, calf_fold, knee_bend_deg, bilateral)
HIP_POSES: list[tuple[str, tuple[float, float, float], str, float, bool]] = [
    ("leg_raise_60", (0.87, 0.0, -0.5), "down", 60.0, False),
    ("sit_90", (1.0, 0.1, 0.0), "down", 90.0, True),
    ("deep_squat", (0.9, 0.2, 0.4), "down", 135.0, True),
    ("wide_squat", (0.66, 0.66, 0.36), "down", 125.0, True),
    ("side_raise_60", (0.0, 0.87, -0.5), "back", 0.0, False),
    ("diag_raise_80", (0.7, 0.7, -0.17), "down", 45.0, False),
    ("ext_back_25", (-0.42, 0.0, -0.91), "back", 0.0, False),
    ("ext_back_bend", (-0.42, 0.0, -0.91), "back", 90.0, False),
    ("adduct_cross", (0.35, -0.35, -0.87), "back", 20.0, False),
]

HELPER_BONE_RE = re.compile(r"ctrl|control|ik|pole|target|helper|twist|roll|corr|jiggle", re.I)

DEFAULT_JOINT_AUDIT_ROLES = [
    "LeftUpperArm", "RightUpperArm",
    "LeftLowerArm", "RightLowerArm",
    "LeftHand", "RightHand",
    "LeftUpperLeg", "RightUpperLeg",
    "LeftLowerLeg", "RightLowerLeg",
    "LeftFoot", "RightFoot",
]

MIRROR_LIMB_ROLES = [
    ("LeftUpperLeg", False),
    ("LeftLowerLeg", True),
    ("LeftFoot", False),
    ("LeftUpperArm", False),
    ("LeftLowerArm", True),
    ("LeftHand", False),
]

VIEW_DIRS = [
    Vector((
        math.sin(math.radians(a)) * math.cos(math.radians(e)),
        -math.cos(math.radians(a)) * math.cos(math.radians(e)),
        math.sin(math.radians(e)),
    ))
    for a in range(0, 360, 30)
    for e in (-60, -30, 0, 30, 60)
]


# ----------------------------------------------------------------- geometry math --

def _barycentric_3d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Fast closed-form barycentric weights for point p projected onto triangle (a, b, c)."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-18:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return np.array([u, v, w], dtype=np.float64)


class OppositeSurface:
    """Maps each rest-pose vertex along its inward normal to the opposing surface triangle."""

    def __init__(self, rest: np.ndarray, tris: np.ndarray, normals: np.ndarray) -> None:
        tree = BVHTree.FromPolygons(rest.tolist(), tris.tolist(), epsilon=0.0)
        reach = float(np.max(rest.max(axis=0) - rest.min(axis=0))) * 1.5
        step = max(reach * 2e-5, 1e-6)
        n = len(rest)
        self.corner = np.zeros((n, 3), dtype=np.int64)
        self.share = np.zeros((n, 3), dtype=np.float64)
        self.known = np.zeros(n, dtype=bool)
        for idx in range(n):
            origin = Vector(rest[idx])
            direction = Vector(-normals[idx])
            travelled = step
            hits: list[tuple[Vector, int, int]] = []
            for _ in range(12):
                spot, hit_normal, face, dist = tree.ray_cast(origin + direction * travelled, direction, reach)
                if hit_normal is None or face is None:
                    break
                travelled += dist
                hits.append((spot, int(face), -1 if hit_normal.dot(direction) > 0 else 1))
                travelled += step
            layers = -sum(t for _, _, t in hits)
            for spot, face, turn in hits:
                layers += turn
                if layers <= 0:
                    tri = tris[face]
                    self.corner[idx] = tri
                    self.share[idx] = _barycentric_3d(
                        np.array((spot.x, spot.y, spot.z), dtype=np.float64),
                        rest[tri[0]], rest[tri[1]], rest[tri[2]],
                    )
                    self.known[idx] = True
                    break

    def distance(self, co: np.ndarray) -> np.ndarray:
        far = np.einsum("ij,ijk->ik", self.share, co[self.corner])
        return np.where(self.known, np.linalg.norm(co - far, axis=1), np.nan)


class SegmentGirth:
    """Whole-segment volume ratio around limb cross-sections (robust against opposing flatten/bulge)."""

    def __init__(
        self,
        rest: np.ndarray,
        topo: ac.Topology,
        opposite: OppositeSurface,
        solid: np.ndarray,
        mm: float,
    ) -> None:
        self.topo = topo
        self.opposite = opposite
        self.count = topo.count
        self.solid = np.nonzero(solid)[0]
        if len(self.solid) == 0:
            self.cells = 0
            self.centre = np.zeros((0, 3), dtype=np.float64)
            self.cell = np.zeros(0, dtype=np.int64)
            self.row = np.zeros(0, dtype=np.int64)
            self.member = np.zeros(0, dtype=np.int64)
            return
        far_rest = np.einsum("ij,ijk->ik", opposite.share, rest[opposite.corner])
        middle = (rest + far_rest) * 0.5 * mm
        cells, inv = np.unique(np.floor(middle[self.solid] / 25.0).astype(np.int64), axis=0, return_inverse=True)
        self.cell = inv.ravel()
        tree = KDTree(len(self.solid))
        for slot, idx in enumerate(self.solid):
            tree.insert(Vector(middle[idx]), slot)
        tree.balance()
        size = np.bincount(self.cell, minlength=len(cells))
        self.centre = np.stack(
            [np.bincount(self.cell, middle[self.solid, k], len(cells)) for k in range(3)],
            axis=1,
        ) / np.maximum(size[:, None], 1)
        near = [[slot for _, slot, _ in tree.find_range(Vector(c), 38.0)] for c in self.centre]
        self.row = np.repeat(np.arange(len(cells), dtype=np.int64), [len(n) for n in near])
        self.member = self.solid[np.array([s for n in near for s in n], dtype=np.int64)]
        self.cells = len(cells)

    def _pillars(self, co: np.ndarray) -> np.ndarray:
        tris = self.topo.tris
        face = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
        area = np.stack(
            [sum(np.bincount(tris[:, k], face[:, axis], self.topo.count) for k in range(3)) for axis in range(3)],
            axis=1,
        )
        far = np.einsum("ij,ijk->ik", self.opposite.share, co[self.opposite.corner])
        return np.einsum("ij,ij->i", area, co - far)

    def change(self, co: np.ndarray, ref_co: np.ndarray, joints_mm: list[np.ndarray] = ()) -> np.ndarray:
        out = np.zeros(self.count, dtype=np.float64)
        if self.cells == 0 or len(self.member) == 0:
            return out
        now = np.bincount(self.row, self._pillars(co)[self.member], self.cells)
        base = np.bincount(self.row, self._pillars(ref_co)[self.member], self.cells)
        ratio = now / np.where(np.abs(base) < 1e-12, 1e-12, base) - 1.0
        for joint in joints_mm:
            ratio[np.linalg.norm(self.centre - joint, axis=1) < 75.0] = 0.0
        out[self.solid] = ratio[self.cell]
        return out


def _bent_joints_mm(arm: bpy.types.Object, mm: float) -> list[np.ndarray]:
    found: list[np.ndarray] = []
    for pb in arm.pose.bones:
        if pb.parent is None or not pb.bone.use_deform or pb.bone.length * mm < 90.0 or HELPER_BONE_RE.search(pb.name):
            continue
        own = pb.matrix @ pb.bone.matrix_local.inverted()
        above = pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()
        if (above.inverted() @ own).to_quaternion().angle > math.radians(25.0):
            found.append(np.array(arm.matrix_world @ pb.bone.head_local, dtype=np.float64) * mm)
    return found


def _shape_of(co: np.ndarray, topo: ac.Topology, mm: float, opposite: OppositeSurface) -> dict[str, np.ndarray]:
    normals = ac.vertex_normals(co, topo.tris)
    mean = np.stack(
        [np.bincount(topo.a, co[topo.b, k], topo.count) + np.bincount(topo.b, co[topo.a, k], topo.count) for k in range(3)],
        axis=1,
    ) / topo.degree[:, None]
    bump = np.einsum("ij,ij->i", co - mean, normals) * mm
    length = np.linalg.norm(co[topo.a] - co[topo.b], axis=1) * mm
    return {"co": co, "normal": normals, "bump": bump, "length": length, "thick": opposite.distance(co) * mm}


def _isolated_spike(values: np.ndarray, topo: ac.Topology) -> np.ndarray:
    gap = values[topo.a] - values[topo.b]
    least = np.full(topo.count, np.inf)
    np.minimum.at(least, topo.a, np.abs(gap))
    np.minimum.at(least, topo.b, np.abs(gap))
    least[~np.isfinite(least)] = 0.0
    around = topo.average(values)
    return np.sign(values - around) * least


def _edge_to_vertex(values: np.ndarray, topo: ac.Topology) -> np.ndarray:
    out = np.zeros(topo.count, dtype=np.float64)
    np.maximum.at(out, topo.a, values)
    np.maximum.at(out, topo.b, values)
    return out


def _where_on_body(normal: np.ndarray, height_mm: float) -> str:
    if abs(normal[2]) > 0.75:
        side = "top" if normal[2] > 0 else "bottom"
    else:
        turn = math.degrees(math.atan2(normal[0], -normal[1])) % 360.0
        side = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")[
            int((turn + 22.5) // 45.0) % 8
        ]
    return f"{side}, z={height_mm / 10.0:.0f}cm"


def _allowed_mask(topo: ac.Topology, only_re: str | None, skip_re: str | None) -> np.ndarray:
    keep = np.ones(topo.count, dtype=bool)
    if only_re:
        pat = re.compile(only_re, re.I)
        keep &= np.array([bool(pat.search(b)) for b in topo.bone])
    if skip_re:
        pat = re.compile(skip_re, re.I)
        keep &= ~np.array([bool(pat.search(b)) for b in topo.bone])
    if not keep.any():
        raise RuntimeError(f"--only / --skip filtered out all vertices. Dominant bones: {sorted(set(topo.bone))[:30]}")
    return keep


# ----------------------------------------------------------------- in-memory falsification --

def apply_drop_weights(arm: bpy.types.Object, mesh_obj: bpy.types.Object, specs: list[str], mm: float) -> list[dict[str, Any]]:
    """Drop weights of matching deform bones in memory and redistribute proportionally to remaining bones."""
    results: list[dict[str, Any]] = []
    deform = {b.name for b in arm.data.bones if b.use_deform} or {b.name for b in arm.data.bones}
    groups = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform}
    for spec in specs:
        pattern, _, place = spec.partition("@")
        wanted = re.compile(pattern, re.I)
        doomed = {i for i, name in groups.items() if wanted.search(name)}
        # Also allow matching via canonical bone role
        resolved_single = rig_adapter.resolve_bone(arm, pattern.strip())
        if resolved_single:
            for i, name in groups.items():
                if name == resolved_single:
                    doomed.add(i)
        if not doomed:
            raise RuntimeError(f"--drop-weight '{spec}': no deform bone group matched '{pattern}'.")
        low, high = -math.inf, math.inf
        ref_bone = None
        start = Vector((0.0, 0.0, 0.0))
        way = Vector((0.0, 0.0, 1.0))
        if place:
            parts = place.split(":")
            bname = rig_adapter.resolve_bone(arm, parts[0]) or parts[0]
            ref_bone = arm.data.bones.get(bname)
            if ref_bone is None:
                raise RuntimeError(f"--drop-weight '{spec}': reference bone '{parts[0]}' not found.")
            low = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
            high = float(parts[2]) if len(parts) > 2 and parts[2] else math.inf
            start = arm.matrix_world @ ref_bone.head_local
            vec = (arm.matrix_world @ ref_bone.tail_local) - start
            way = vec.normalized() if vec.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        touched = 0
        sole_skipped = 0
        for vert in mesh_obj.data.vertices:
            if ref_bone is not None:
                dist_mm = ((mesh_obj.matrix_world @ vert.co) - start).dot(way) * mm
                if not (low <= dist_mm <= high):
                    continue
            pairs = [g for g in vert.groups if g.group in groups and g.weight > 0.0]
            gone = sum(g.weight for g in pairs if g.group in doomed)
            if gone <= 1e-6:
                continue
            rem = sum(g.weight for g in pairs if g.group not in doomed)
            if rem <= 1e-6:
                sole_skipped += 1
                continue
            scale = (gone + rem) / rem
            for g in pairs:
                g.weight = 0.0 if g.group in doomed else g.weight * scale
            touched += 1
        results.append({
            "spec": spec,
            "matched_bones": sorted(groups[i] for i in doomed),
            "verts_modified": touched,
            "verts_sole_bone_skipped": sole_skipped,
        })
    if results:
        bpy.context.view_layer.update()
    return results


# ----------------------------------------------------------------- pose preset builder --

def _frame_of(direction: Vector, second: Vector) -> Matrix:
    main = direction.normalized()
    side = second - main * second.dot(main)
    if side.length < 1e-6:
        fallback = Vector((1.0, 0.0, 0.0)) if abs(main.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        side = fallback - main * fallback.dot(main)
    side.normalize()
    return Matrix((main, side, main.cross(side))).transposed()


def _build_anatomical_preset_poses(
    arm: bpy.types.Object,
    preset_spec: str,
    facing: str,
    twists_shoulder: tuple[int, ...] = (-35, 0, 35),
    twists_hip: tuple[int, ...] = (-20, 0, 20),
) -> list[tuple[str, dict[str, Quaternion]]]:
    """Generate rig-agnostic anatomical stress poses using `rig_adapter` or explicit bone names."""
    spin = arm.matrix_world.to_3x3().normalized()
    up = Vector((0.0, 0.0, 1.0))
    front = {
        "-y": Vector((0.0, -1.0, 0.0)),
        "y": Vector((0.0, 1.0, 0.0)),
        "x": Vector((1.0, 0.0, 0.0)),
        "-x": Vector((-1.0, 0.0, 0.0)),
    }[facing]
    left = up.cross(front)

    def b_head(bname: str) -> Vector:
        return arm.matrix_world @ arm.data.bones[bname].head_local

    def local_rot(bname: str, turn_w: Matrix) -> Quaternion:
        rest = spin @ arm.data.bones[bname].matrix_local.to_3x3().normalized()
        return (rest.transposed() @ turn_w @ rest).to_quaternion()

    def limb_dir(bname: str) -> Vector:
        b = arm.data.bones[bname]
        v = spin @ (b.tail_local - b.head_local)
        return v.normalized() if v.length > 1e-6 else Vector((0.0, 0.0, -1.0))

    def world_vec(d: tuple[float, float, float], out: Vector) -> Vector:
        return (front * d[0] + out * d[1] + up * d[2]).normalized()

    def add_shoulder(upper_arm: str) -> list[tuple[str, dict[str, Quaternion]]]:
        mate = ac.other_side(upper_arm, arm)
        mid = (b_head(upper_arm) + (b_head(mate) if mate and mate in arm.data.bones else b_head(upper_arm))) * 0.5
        out = left if (b_head(upper_arm) - mid).dot(left) >= 0 else -left
        sign = 1.0 if out.dot(left) > 0 else -1.0
        out_poses: list[tuple[str, dict[str, Quaternion]]] = []
        for label, d in SHOULDER_POSES:
            goal = world_vec(d, out)
            swing = limb_dir(upper_arm).rotation_difference(goal)
            for tw in twists_shoulder:
                turn = (Quaternion(goal, math.radians(tw * sign)) @ swing).to_matrix()
                tag = f"{label}_tw{tw:+d}" if tw else label
                out_poses.append((tag, {upper_arm: local_rot(upper_arm, turn)}))
        return out_poses

    def add_hip(thigh: str, calf: str) -> list[tuple[str, dict[str, Quaternion]]]:
        mate_t = ac.other_side(thigh, arm)
        mate_c = ac.other_side(calf, arm)
        sides: list[tuple[str, str]] = [(thigh, calf)]
        if mate_t and mate_c and mate_t in arm.data.bones and mate_c in arm.data.bones:
            sides.append((mate_t, mate_c))
        mid = sum((b_head(t) for t, _ in sides), Vector()) / len(sides)
        out_poses: list[tuple[str, dict[str, Quaternion]]] = []
        for label, d, fold, bend, bilateral in HIP_POSES:
            for tw in twists_hip:
                pose: dict[str, Quaternion] = {}
                for idx, (tb, cb) in enumerate(sides):
                    if idx > 0 and not bilateral:
                        pose[tb] = Quaternion()
                        pose[cb] = Quaternion()
                        continue
                    out = left if (b_head(tb) - mid).dot(left) >= 0 else -left
                    sign = 1.0 if out.dot(left) > 0 else -1.0
                    goal = world_vec(d, out)
                    toward = {"down": -up, "back": -front, "in": -out}[fold]
                    turn = _frame_of(goal, toward) @ _frame_of(limb_dir(tb), -front).transposed()
                    turn = Quaternion(goal, math.radians(tw * sign)).to_matrix() @ turn
                    pose[tb] = local_rot(tb, turn)
                    pose[cb] = local_rot(cb, Quaternion(left, math.radians(bend)).to_matrix())
                tag = f"{label}_tw{tw:+d}" if tw else label
                out_poses.append((tag, pose))
        return out_poses

    spec = preset_spec.strip()
    if spec in ("auto", "both"):
        batch: list[tuple[str, dict[str, Quaternion]]] = []
        u_arm = rig_adapter.resolve_bone(arm, "LeftUpperArm") or rig_adapter.resolve_bone(arm, "RightUpperArm")
        if u_arm:
            batch.extend(add_shoulder(u_arm))
        thigh = rig_adapter.resolve_bone(arm, "LeftUpperLeg") or rig_adapter.resolve_bone(arm, "RightUpperLeg")
        calf = rig_adapter.resolve_bone(arm, "LeftLowerLeg") or rig_adapter.resolve_bone(arm, "RightLowerLeg")
        if thigh and calf:
            batch.extend(add_hip(thigh, calf))
        return batch

    kind, _, bone_str = spec.partition(":")
    kind = kind.strip().lower()
    explicit = [b.strip() for b in bone_str.split(",") if b.strip()]
    if kind == "shoulder":
        bname = (rig_adapter.resolve_bone(arm, explicit[0]) or explicit[0]) if explicit else rig_adapter.resolve_bone(arm, "LeftUpperArm")
        if not bname or bname not in arm.data.bones:
            raise RuntimeError(f"Could not resolve shoulder bone for preset '{preset_spec}'.")
        return add_shoulder(bname)
    if kind == "hip":
        if len(explicit) == 2:
            tb = rig_adapter.resolve_bone(arm, explicit[0]) or explicit[0]
            cb = rig_adapter.resolve_bone(arm, explicit[1]) or explicit[1]
        else:
            tb = rig_adapter.resolve_bone(arm, "LeftUpperLeg")
            cb = rig_adapter.resolve_bone(arm, "LeftLowerLeg")
        if not tb or not cb or tb not in arm.data.bones or cb not in arm.data.bones:
            raise RuntimeError(f"Could not resolve hip thigh/calf bones for preset '{preset_spec}'.")
        return add_hip(tb, cb)
    raise ValueError(f"Unsupported --preset '{preset_spec}'. Use auto, shoulder[:bone], or hip[:thigh,calf].")


def _parse_sweep_poses(arm: bpy.types.Object, sweep_spec: str) -> list[tuple[str, dict[str, Quaternion]]]:
    parts = sweep_spec.split(":")
    if len(parts) != 5 or parts[1].lower() not in ("x", "y", "z"):
        raise ValueError("--sweep format is bone:axis:start:end:step (e.g. LeftLowerLeg:x:0:140:10)")
    bname = rig_adapter.resolve_bone(arm, parts[0]) or parts[0]
    if bname not in arm.pose.bones:
        raise RuntimeError(f"--sweep bone '{parts[0]}' not found on armature.")
    axis = {"x": Vector((1, 0, 0)), "y": Vector((0, 1, 0)), "z": Vector((0, 0, 1))}[parts[1].lower()]
    start, end, step = float(parts[2]), float(parts[3]), float(parts[4])
    if step == 0 or (end - start) * step < 0:
        raise ValueError("--sweep step sign must match start->end and be non-zero.")
    count = int(math.floor((end - start) / step + 1e-6)) + 1
    out: list[tuple[str, dict[str, Quaternion]]] = []
    for i in range(count):
        deg = round(start + i * step, 2)
        out.append((f"{bname}.{parts[1].lower()}={deg:g}", {bname: Quaternion(axis, math.radians(deg))}))
    return out


# ----------------------------------------------------------------- Check 1: islands + influence hygiene --

def run_islands_check(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    topo: ac.Topology,
    rest: np.ndarray,
    keep: np.ndarray,
    min_weight: float,
    mm: float,
    top: int,
) -> dict[str, Any]:
    """Detect disconnected stray weight islands (UV-seam welded) and per-vertex influence count stats."""
    deform = {b.name: b for b in arm.data.bones if b.use_deform}
    if not deform:
        deform = {b.name: b for b in arm.data.bones}
    names = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform}
    fields: dict[str, dict[int, float]] = {}
    infl_counts = np.zeros(topo.count, dtype=np.int32)
    for vert in mesh_obj.data.vertices:
        pairs = [(names[g.group], g.weight) for g in vert.groups if g.group in names and g.weight > 1e-5]
        infl_counts[vert.index] = len(pairs)
        total = sum(w for _, w in pairs) or 1.0
        for name, w in pairs:
            nw = w / total
            if nw > min_weight:
                fields.setdefault(name, {})[vert.index] = nw

    found: list[dict[str, Any]] = []
    for name, field in fields.items():
        flagged = np.zeros(topo.count, dtype=bool)
        flagged[list(field.keys())] = True
        pieces = sorted(topo.components(flagged), key=lambda g: -sum(field[int(i)] for i in g))
        if len(pieces) < 2:
            continue
        head = np.array(arm.matrix_world @ deform[name].head_local, dtype=np.float64)
        tail = np.array(arm.matrix_world @ deform[name].tail_local, dtype=np.float64)
        way = tail - head
        way_len2 = max(float(np.dot(way, way)), 1e-12)
        for piece in pieces[1:]:
            if len(piece) < 3 or not keep[piece].any():
                continue
            share = np.clip((rest[piece] - head) @ way / way_len2, 0.0, 1.0)
            dist_mm = np.linalg.norm(rest[piece] - head - share[:, None] * way, axis=1) * mm
            peak = max(field[int(i)] for i in piece)
            near, counts = np.unique(topo.bone[piece], return_counts=True)
            found.append({
                "bone": name,
                "points": int(len(piece)),
                "peak_weight": round(float(peak), 4),
                "near_bone": str(near[np.argmax(counts)]),
                "away_mm": round(float(np.median(dist_mm)), 1),
            })

    found.sort(key=lambda f: -f["peak_weight"] * f["away_mm"] * math.sqrt(f["points"]))
    return {
        "seam_bridges_welded": int(topo.seam_bridge_count),
        "influence_stats": {
            "total_verts": int(topo.count),
            "unweighted_verts": int((infl_counts == 0).sum()),
            "max_influences_per_vert": int(infl_counts.max()) if topo.count else 0,
            "verts_gt_4_influences": int((infl_counts > 4).sum()),
            "verts_gt_8_influences": int((infl_counts > 8).sum()),
        },
        "total_islands": len(found),
        "islands": found[:top],
    }


# ----------------------------------------------------------------- Check 2: across-joint weights --

def _across_joint_for_bone(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    bone_name: str,
    rest: np.ndarray,
    group_names: dict[int, str],
    mm: float,
) -> list[dict[str, Any]]:
    """Measure proximal ancestor bone weights leaking distally past `bone_name`'s joint center."""
    bone = arm.data.bones.get(bone_name)
    if bone is None:
        return []
    head = np.array(arm.matrix_world @ bone.head_local, dtype=np.float64)
    tail = np.array(arm.matrix_world @ bone.tail_local, dtype=np.float64)
    vec = tail - head
    seg_len = float(np.linalg.norm(vec))
    if seg_len < 1e-5:
        return []
    way = vec / seg_len
    rel = rest - head
    along = (rel @ way) * mm
    aside = np.linalg.norm(rel - np.outer(rel @ way, way), axis=1) * mm
    family = {b.name for b in bone.children_recursive} | {bone_name}
    peaks: dict[str, list[float]] = {}
    for idx in np.nonzero((along > 0.0) & (along < 200.0) & (aside < 130.0))[0]:
        pairs = [
            (group_names[g.group], g.weight)
            for g in mesh_obj.data.vertices[int(idx)].groups
            if g.group in group_names and g.weight > 0.0
        ]
        total = sum(w for _, w in pairs)
        if total <= 0.0 or sum(w for n, w in pairs if n in family) / total < 0.2:
            continue
        slot = int(np.searchsorted([20.0, 50.0, 100.0], along[idx], side="right"))
        for n, w in pairs:
            if n not in family:
                row = peaks.setdefault(n, [0.0, 0.0, 0.0, 0.0])
                row[slot] = max(row[slot], w / total)

    ancestors: set[str] = set()
    cur = bone.parent
    while cur:
        ancestors.add(cur.name)
        cur = cur.parent

    out: list[dict[str, Any]] = []
    for pname, row in peaks.items():
        if pname not in ancestors or max(row) < 0.02:
            continue
        far_peak = max(row[2:])
        flag = ""
        if far_peak > row[0] + 0.05 or far_peak > row[1] + 0.05:
            flag = "rebounds_distally_possible_stray_ring"
        elif far_peak > 0.10:
            flag = "leaks_beyond_50mm"
        out.append({
            "proximal_bone": pname,
            "bands_mm_0_20_50_100_200": [round(v, 4) for v in row],
            "far_peak_gt_50mm": round(far_peak, 4),
            "flag": flag,
        })
    out.sort(key=lambda r: -r["far_peak_gt_50mm"])
    return out[:6]


def run_weights_check(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    rest: np.ndarray,
    mm: float,
    focus_bone: str | None,
    radius_mm: float,
    expect_re: str | None,
    top: int,
) -> dict[str, Any]:
    """Audit across-joint proximal bone leakage and optional per-bone displacement around `--focus-bone`."""
    deform = {b.name for b in arm.data.bones if b.use_deform} or {b.name for b in arm.data.bones}
    group_names = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform}

    target_bones: list[str] = []
    if focus_bone:
        resolved = rig_adapter.resolve_bone(arm, focus_bone) or focus_bone
        if resolved not in arm.data.bones:
            raise RuntimeError(f"--focus-bone '{focus_bone}' not found on armature.")
        target_bones = [resolved]
    else:
        seen: set[str] = set()
        for role in DEFAULT_JOINT_AUDIT_ROLES:
            b = rig_adapter.resolve_bone(arm, role)
            if b and b not in seen:
                seen.add(b)
                target_bones.append(b)

    across_joint_leaks: list[dict[str, Any]] = []
    for bname in target_bones:
        leaks = _across_joint_for_bone(arm, mesh_obj, bname, rest, group_names, mm)
        flagged = [lk for lk in leaks if lk["flag"]]
        if focus_bone or flagged:
            across_joint_leaks.append({
                "joint_bone": bname,
                "flagged_count": len(flagged),
                "proximal_weights": leaks,
            })

    result: dict[str, Any] = {
        "joints_checked": len(target_bones),
        "flagged_joint_leaks": sum(j["flagged_count"] for j in across_joint_leaks),
        "across_joint": across_joint_leaks,
    }

    # Deep local per-bone weight & pull breakdown when --focus-bone is given
    if focus_bone:
        bname = target_bones[0]
        actual = ac.evaluated_arrays(mesh_obj, subsurf=False)[0]
        pb = arm.pose.bones[bname]
        centre = np.array(arm.matrix_world @ pb.head, dtype=np.float64)
        region = np.where(np.linalg.norm(actual - centre, axis=1) < radius_mm / mm)[0]
        per_bone: dict[str, np.ndarray] = {}
        counts: list[int] = []
        for local_i, v_idx in enumerate(region):
            pairs = [
                (group_names[g.group], g.weight)
                for g in mesh_obj.data.vertices[int(v_idx)].groups
                if g.group in group_names and g.weight > 1e-5
            ]
            total = sum(w for _, w in pairs) or 1.0
            counts.append(len(pairs))
            for n, w in pairs:
                per_bone.setdefault(n, np.zeros(len(region), dtype=np.float64))[local_i] = w / total

        expect = re.compile(expect_re, re.I) if expect_re else None
        pts = rest[region]
        homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) if len(pts) else np.zeros((0, 4))
        world_arm = arm.matrix_world
        world_arm_inv = world_arm.inverted()
        table: list[dict[str, Any]] = []
        for n, w_arr in per_bone.items():
            pbone = arm.pose.bones[n]
            mat = np.array(world_arm @ pbone.matrix @ pbone.bone.matrix_local.inverted() @ world_arm_inv, dtype=np.float64)
            moved = homo @ mat.T
            pull = np.linalg.norm((moved[:, :3] - pts) * w_arr[:, None], axis=1) * mm if len(pts) else np.zeros(0)
            table.append({
                "bone": n,
                "weight_share_pct": round(float(w_arr.sum() / max(len(region), 1) * 100.0), 2),
                "verts_influenced": int((w_arr > 0.01).sum()),
                "max_weight": round(float(w_arr.max()), 4) if len(w_arr) else 0.0,
                "mean_pull_mm": round(float(pull.mean()), 2) if len(pull) else 0.0,
                "max_pull_mm": round(float(pull.max()), 2) if len(pull) else 0.0,
                "unexpected": bool(expect and not expect.search(n)),
            })
        table.sort(key=lambda r: -r["weight_share_pct"])
        result["focus_breakdown"] = {
            "bone": bname,
            "radius_mm": radius_mm,
            "verts_in_region": int(len(region)),
            "unexpected_bones": [r["bone"] for r in table if r["unexpected"]],
            "bones": table[:top],
        }
    return result


# ----------------------------------------------------------------- Workbench shot renderer --

def _open_views(
    tree: BVHTree,
    co: np.ndarray,
    normals: np.ndarray,
    order: np.ndarray | list[int],
) -> tuple[int, tuple[int, int], tuple[int, int], bool]:
    def angles(way: Vector) -> tuple[int, int]:
        az = round(math.degrees(math.atan2(way.x, -way.y)) % 360.0)
        el = round(math.degrees(math.asin(max(-1.0, min(1.0, way.z)))))
        return int(az), int(el)

    for idx in list(order)[:16]:
        point = Vector(co[idx])
        normal = Vector(normals[idx])
        ways = sorted((w for w in VIEW_DIRS if w.dot(normal) > 0.25), key=lambda w: -w.dot(normal))
        clear = [w for w in ways if tree.ray_cast(point + normal * 0.002 + w * 0.003, w, 10.0)[0] is None]
        if clear:
            side = next((w for w in clear if w.dot(clear[0]) < math.cos(math.radians(35.0))), clear[-1])
            return int(idx), angles(clear[0]), angles(side), True
    first = int(order[0])
    v = Vector(normals[first])
    return first, angles(v), angles(v), False


def _make_snapshot(obj: bpy.types.Object, name: str) -> bpy.types.Object:
    toggled: list[bpy.types.Modifier] = []
    for mod in obj.modifiers:
        if mod.type in {"SUBSURF", "MULTIRES"} and mod.show_viewport:
            mod.show_viewport = False
            toggled.append(mod)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        for mod in toggled:
            mod.show_viewport = True
    mesh.name = name
    snap = bpy.data.objects.new(name, mesh)
    snap.matrix_world = obj.matrix_world.copy()
    bpy.context.scene.collection.objects.link(snap)
    for poly in mesh.polygons:
        poly.use_smooth = True
    return snap


def _trim_snapshot(snap: bpy.types.Object, topo: ac.Topology, show_re: str | None) -> bpy.types.Object:
    if not show_re:
        return snap
    wanted = re.compile(show_re, re.I)
    doomed = np.nonzero(~np.array([bool(wanted.search(b)) for b in topo.bone]))[0]
    if len(doomed) == 0 or len(doomed) >= len(snap.data.vertices):
        return snap
    bm = bmesh.new()
    bm.from_mesh(snap.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[int(i)] for i in doomed], context="VERTS")
    bm.to_mesh(snap.data)
    bm.free()
    return snap


def _setup_workbench_studio(scene: bpy.types.Scene, res: int) -> tuple[bpy.types.Object, bpy.types.Camera, dict[str, bool]]:
    prev_hidden = {o.name: o.hide_render for o in bpy.data.objects}
    for obj in bpy.data.objects:
        obj.hide_render = True
    cam_data = bpy.data.cameras.new("_rig_audit_cam")
    cam_data.type = "ORTHO"
    cam_obj = bpy.data.objects.new("_rig_audit_cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    display = scene.display.shading
    display.color_type = "OBJECT"
    display.light = "STUDIO"
    display.show_cavity = True
    display.cavity_type = "BOTH"
    display.show_shadows = False
    display.show_object_outline = False
    ac.set_background(scene, (0.16, 0.20, 0.30))
    return cam_obj, cam_data, prev_hidden


def _shoot_tile(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    obj: bpy.types.Object,
    focus: np.ndarray,
    azimuth: float,
    elevation: float,
    size: float,
    tmp_dir: Path,
    wire: bool = False,
) -> np.ndarray:
    obj.hide_render = False
    obj.data.materials.clear()
    obj.color = (0.78, 0.78, 0.76, 1.0)
    extra = None
    if wire:
        extra = bpy.data.objects.new("_audit_wire", obj.data.copy())
        extra.matrix_world = obj.matrix_world.copy()
        scene.collection.objects.link(extra)
        mod = extra.modifiers.new("wire", "WIREFRAME")
        mod.thickness = size * 0.004
        mod.use_replace = True
        extra.color = (0.05, 0.05, 0.08, 1.0)

    az, el = math.radians(azimuth), math.radians(elevation)
    way = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    cam_data.ortho_scale = size
    cam_data.clip_start = 0.001
    cam_data.clip_end = size * 20.0 + 50.0
    cam_obj.location = Vector(focus) + way * (size * 8.0 + 5.0)
    cam_obj.rotation_euler = way.to_track_quat("Z", "Y").to_euler()
    tmp_png = tmp_dir / "_audit_tile.png"
    scene.render.filepath = str(tmp_png)
    bpy.ops.render.render(write_still=True)
    pixels = ac.load_png(tmp_png).copy()
    if tmp_png.exists():
        tmp_png.unlink()
    if extra is not None:
        bpy.data.objects.remove(extra, do_unlink=True)
    obj.hide_render = True
    return pixels


def _mark_centre(tile: np.ndarray) -> None:
    h, w, _ = tile.shape
    for angle in np.linspace(0.0, 2.0 * math.pi, 180):
        for r in (16, 17):
            y = int(h / 2 + math.sin(angle) * r)
            x = int(w / 2 + math.cos(angle) * r)
            if 0 <= y < h and 0 <= x < w:
                tile[y, x] = (235, 80, 40)


# ----------------------------------------------------------------- Check 3: mirror symmetry --

def _pose_state(arm: bpy.types.Object) -> dict[str, Matrix]:
    return {b.name: b.matrix_basis.copy() for b in arm.pose.bones}


def _put_state(arm: bpy.types.Object, state: dict[str, Matrix], flip: bool) -> None:
    turn = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
    for name, basis in state.items():
        target = (ac.other_side(name, arm) or name) if flip else name
        pb = arm.pose.bones.get(target)
        if pb is None:
            continue
        mat = basis
        if flip:
            src = arm.data.bones[name].matrix_local.to_3x3().to_4x4()
            dst = arm.data.bones[target].matrix_local.to_3x3().to_4x4()
            mat = dst.inverted() @ turn @ src @ basis @ src.inverted() @ turn @ dst
        pb.matrix_basis = mat
    arm.update_tag()
    bpy.context.view_layer.update()


def _weight_gap_mirror(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    pair: np.ndarray,
) -> tuple[np.ndarray, dict[int, tuple[str, float, float]]]:
    deform = {b.name for b in arm.data.bones if b.use_deform} or {b.name for b in arm.data.bones}
    names = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform}
    table: list[dict[str, float]] = []
    for vert in mesh_obj.data.vertices:
        row = {names[g.group]: g.weight for g in vert.groups if g.group in names and g.weight > 0.0}
        total = sum(row.values()) or 1.0
        table.append({k: v / total for k, v in row.items()})
    gap = np.zeros(len(table), dtype=np.float64)
    detail: dict[int, tuple[str, float, float]] = {}
    for idx, mate in enumerate(pair):
        if mate < 0:
            continue
        mine = table[idx]
        theirs = {(ac.other_side(k, arm) or k): v for k, v in table[int(mate)].items()}
        worst = max(set(mine) | set(theirs), key=lambda k: abs(mine.get(k, 0.0) - theirs.get(k, 0.0)), default=None)
        if worst is not None:
            gap[idx] = mine.get(worst, 0.0) - theirs.get(worst, 0.0)
            detail[idx] = (worst, mine.get(worst, 0.0), theirs.get(worst, 0.0))
    return gap, detail


def _collect_spots(
    signal: str,
    sample_id: int,
    values: np.ndarray,
    threshold: float,
    topo: ac.Topology,
    keep: np.ndarray,
    min_points: int,
    spots: list[dict[str, Any]],
    rest_mm: np.ndarray,
) -> None:
    strength = np.where(np.isfinite(values), np.abs(values), 0.0)
    flagged = keep & (strength > threshold)
    if not flagged.any():
        return
    for group in topo.components(flagged):
        if len(group) < min_points:
            continue
        top_v = int(group[np.argmax(strength[group])])
        peak = float(values[top_v])
        centre = rest_mm[group].mean(axis=0)
        found = None
        for sp in spots:
            if sp["signal"] == signal and np.linalg.norm(sp["centre"] - centre) < 45.0 and (sp["peak"] > 0) == (peak > 0):
                found = sp
                break
        if found is None:
            found = {"signal": signal, "centre": centre, "peak": 0.0, "samples": [], "points": 0}
            spots.append(found)
        found["samples"].append(sample_id)
        if abs(peak) > abs(found["peak"]):
            found.update(
                peak=peak,
                sample=sample_id,
                vertex=top_v,
                points=int(len(group)),
                centre=centre,
                group=group[np.argsort(-strength[group])],
            )


def run_mirror_check(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    topo: ac.Topology,
    rest: np.ndarray,
    keep: np.ndarray,
    mm: float,
    min_mm: float,
    min_weight: float,
    pair_mm: float,
    top: int,
    shots: int,
    out_dir: Path | None,
    shot_res: int,
    shot_size_mm: float,
    show_re: str | None,
) -> dict[str, Any]:
    """Audit bilateral structural, rest-mesh, weight, and posed-limb symmetry."""
    heads = []
    for b in arm.data.bones:
        mate = ac.other_side(b.name, arm)
        if mate and mate in arm.data.bones:
            heads.append((
                np.array(arm.matrix_world @ b.head_local, dtype=np.float64),
                np.array(arm.matrix_world @ arm.data.bones[mate].head_local, dtype=np.float64),
            ))
    if not heads:
        return {"skipped": True, "reason": "No bilateral bone pairs detected on armature."}

    plane = float(np.median([(a[0] + b[0]) * 0.5 for a, b in heads]))
    flip = np.array([-1.0, 1.0, 1.0])
    offset = np.array([2.0 * plane, 0.0, 0.0])

    tree = KDTree(topo.count)
    for idx in range(topo.count):
        tree.insert(Vector(rest[idx]), idx)
    tree.balance()
    pair = np.full(topo.count, -1, dtype=np.int64)
    for idx in range(topo.count):
        _, mate_idx, dist = tree.find(Vector(rest[idx] * flip + offset))
        if dist * mm <= pair_mm:
            pair[idx] = int(mate_idx)
    paired = pair >= 0
    paired &= np.where(paired, pair[np.maximum(pair, 0)] == np.arange(topo.count), False)
    pair[~paired] = -1
    mate_idx_arr = np.where(paired, pair, 0)

    keys = mesh_obj.data.shape_keys
    one_sided = {
        "bones": ac.lonely_names([b.name for b in arm.data.bones], arm),
        "vertex_groups": ac.lonely_names([g.name for g in mesh_obj.vertex_groups], arm),
        "shape_keys": ac.lonely_names([k.name for k in keys.key_blocks], arm) if keys else [],
        "modifiers": ac.lonely_names([m.name for m in mesh_obj.modifiers], arm),
    }

    rest_gap_mm = np.where(paired, np.linalg.norm(rest - (rest[mate_idx_arr] * flip + offset), axis=1) * mm, 0.0)
    w_gap, w_detail = _weight_gap_mirror(arm, mesh_obj, pair)
    w_groups = sorted(
        topo.components(keep & (np.abs(w_gap) > min_weight)),
        key=lambda g: -np.abs(w_gap[g]).max() * math.sqrt(len(g)),
    )
    weight_diffs: list[dict[str, Any]] = []
    for g in w_groups[:top]:
        worst = int(g[np.argmax(np.abs(w_gap[g]))])
        bname, mine, theirs = w_detail[worst]
        weight_diffs.append({
            "points": int(len(g)),
            "near_bone": str(topo.bone[worst]),
            "bone": bname,
            "this_side": round(float(mine), 4),
            "other_side": round(float(theirs), 4),
            "delta": round(float(mine - theirs), 4),
        })

    # Build standard bilateral pose sweep across resolved limb bones
    limb_batch: list[tuple[str, dict[str, Quaternion]]] = []
    for role, deep in MIRROR_LIMB_ROLES:
        bname = rig_adapter.resolve_bone(arm, role)
        if not bname or bname not in arm.pose.bones:
            continue
        mate = ac.other_side(bname, arm)
        if not mate or mate not in arm.pose.bones:
            continue
        for axis_name, axis_vec in (("x", Vector((1, 0, 0))), ("y", Vector((0, 1, 0))), ("z", Vector((0, 0, 1)))):
            angles = (-100, -55, 55, 100) if (deep and axis_name != "y") else (-55, 55)
            for ang in angles:
                limb_batch.append((f"{bname}.{axis_name}={ang}", {bname: Quaternion(axis_vec, math.radians(ang))}))

    states: dict[int, dict[str, Matrix]] = {}
    here: dict[int, np.ndarray] = {}
    labels: dict[int, str] = {}
    spots: list[dict[str, Any]] = []

    ac.clear_pose(arm)
    for sid, (lbl, pose_map) in enumerate(limb_batch, 1):
        ac.clear_pose(arm)
        for bname, q in pose_map.items():
            ac.set_bone_rotation(arm, bname, q)
        bpy.context.view_layer.update()
        states[sid] = _pose_state(arm)
        here[sid] = ac.evaluated_arrays(mesh_obj, subsurf=False)[0].astype(np.float32)
        labels[sid] = lbl

    for sid in range(1, len(limb_batch) + 1):
        _put_state(arm, states[sid], flip=True)
        there = ac.evaluated_arrays(mesh_obj, subsurf=False)[0].astype(np.float32)
        delta = np.where(paired[:, None], here[sid] - (there[mate_idx_arr] * flip + offset), 0.0)
        extra = np.maximum(np.linalg.norm(delta, axis=1) * mm - rest_gap_mm, 0.0)
        outward = np.einsum("ij,ij->i", delta, ac.vertex_normals(here[sid].astype(np.float64), topo.tris))
        _collect_spots("mirror", sid, np.where(outward >= 0, extra, -extra), min_mm, topo, keep & paired, 2, spots, rest * mm)

    ac.clear_pose(arm)
    spots.sort(key=lambda s: -abs(s["peak"]) * math.sqrt(min(s["points"], 60)))
    posed_records: list[dict[str, Any]] = []
    for num, sp in enumerate(spots[:top], 1):
        names, counts = np.unique(topo.bone[sp["group"]], return_counts=True)
        bones = [str(n) for n in names[np.argsort(-counts)][:3]]
        posed_records.append({
            "no": num,
            "peak_mm": round(float(sp["peak"]), 2),
            "worst_sample": int(sp["sample"]),
            "pose_label": labels[int(sp["sample"])],
            "points": int(sp["points"]),
            "bones": bones,
            "vertex": int(sp["vertex"]),
        })

    shot_paths: list[str] = []
    if shots > 0 and posed_records and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cam_obj, cam_data, prev_hidden = _setup_workbench_studio(scene, shot_res)
        size = shot_size_mm / mm
        rows: list[np.ndarray] = []
        for rec, sp in zip(posed_records[:shots], spots[:shots]):
            co = here[rec["worst_sample"]].astype(np.float64)
            normals = ac.vertex_normals(co, topo.tris)
            shown, view, _, _ = _open_views(BVHTree.FromPolygons(co.tolist(), topo.tris.tolist(), epsilon=0.0), co, normals, sp["group"])
            pair_tiles: list[np.ndarray] = []
            for mirrored in (False, True):
                _put_state(arm, states[rec["worst_sample"]], flip=mirrored)
                snap = _trim_snapshot(_make_snapshot(mesh_obj, "_mirror_snap"), topo, show_re)
                focus = co[shown] * flip + offset if mirrored else co[shown]
                tile = _shoot_tile(scene, cam_obj, cam_data, snap, focus, -view[0] if mirrored else view[0], view[1], size, out_dir, wire=True)
                bpy.data.objects.remove(snap, do_unlink=True)
                if mirrored:
                    tile = tile[:, ::-1].copy()
                _mark_centre(tile)
                tile[:20, :] = (25, 25, 25)
                ac.draw_text(tile, 6, 5, f"{rec['no']} " + ("OTHER FLIP" if mirrored else "THIS SIDE"), color=(255, 255, 255), scale=2)
                pair_tiles.append(tile)
            rows.append(np.concatenate(pair_tiles, axis=1))
        for page, start in enumerate(range(0, len(rows), 3), 1):
            p = out_dir / f"mirror_p{page}.png"
            ac.save_png(p, np.concatenate(rows[start : start + 3], axis=0))
            shot_paths.append(str(p))
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        for o in bpy.data.objects:
            if o.name in prev_hidden:
                o.hide_render = prev_hidden[o.name]
        ac.clear_pose(arm)

    return {
        "symmetry_plane_x": round(plane, 5),
        "paired_verts": int(paired.sum()),
        "total_verts": int(topo.count),
        "paired_ratio": round(float(paired.mean()), 4),
        "one_sided": one_sided,
        "rest_max_asymmetry_mm": round(float(rest_gap_mm.max()), 2) if topo.count else 0.0,
        "rest_asymmetric_verts": int((rest_gap_mm > min_mm).sum()),
        "weight_asymmetry_patches": len(w_groups),
        "weight_diffs": weight_diffs,
        "posed_samples_tested": len(limb_batch),
        "posed_asymmetry_spots": len(spots),
        "posed_diffs": posed_records,
        "shot_sheets": shot_paths,
    }


# ----------------------------------------------------------------- Check 4: dynamic stress scan + dump/diff --

def _apply_sample(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    sample_kind: str,
    sample_item: Any,
) -> None:
    if sample_kind == "poses":
        ac.clear_pose(arm)
        _, pose_map = sample_item
        for bname, q in pose_map.items():
            ac.set_bone_rotation(arm, bname, q)
        bpy.context.view_layer.update()
    else:
        scene.frame_set(int(sample_item))
        bpy.context.view_layer.update()


def run_scan_and_diff(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    topo: ac.Topology,
    rest: np.ndarray,
    keep: np.ndarray,
    mm: float,
    args: argparse.Namespace,
    do_scan: bool,
    do_dump: bool,
    do_diff: bool,
    out_dir: Path | None,
) -> dict[str, Any]:
    """Run dynamic pose stress scan, optional vertex dump, and/or regression diff against a baseline."""
    sample_kind = "poses"
    sample_items: list[Any] = []
    sample_labels: list[str] = []
    turned_bones: set[str] = set()

    if args.action:
        act = ac.assign_action(arm, args.action)
        if args.frames:
            frames = ac.parse_frames(args.frames)
        else:
            f0, f1 = ac.action_frame_range(act)
            step = max(1, math.ceil((f1 - f0 + 1) / 80))
            frames = list(range(f0, f1 + 1, step))
        sample_kind = "frames"
        sample_items = frames
        sample_labels = [f"F{f}" for f in frames]
    elif args.sweep:
        sample_items = _parse_sweep_poses(arm, args.sweep)
        sample_labels = [lbl for lbl, _ in sample_items]
        turned_bones = {b for _, pm in sample_items for b in pm}
    elif args.preset and args.preset.lower() != "none":
        tw_sh = (0,) if args.fast_preset else (-35, 0, 35)
        tw_hp = (0,) if args.fast_preset else (-20, 0, 20)
        sample_items = _build_anatomical_preset_poses(arm, args.preset, args.facing, tw_sh, tw_hp)
        sample_labels = [lbl for lbl, _ in sample_items]
        turned_bones = {b for _, pm in sample_items for b in pm}
    else:
        frames = ac.parse_frames(args.frames)
        sample_kind = "frames"
        sample_items = frames
        sample_labels = [f"F{f}" for f in frames]

    if not sample_items:
        return {"skipped": True, "reason": "No pose samples could be generated for this skeleton."}

    out: dict[str, Any] = {
        "sample_mode": sample_kind,
        "sample_count": len(sample_items),
    }

    # Optional dump
    if do_dump:
        dump_path = Path(args.dump)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.empty((len(sample_items), topo.count, 3), dtype=np.float32)
        for i, item in enumerate(sample_items):
            _apply_sample(scene, arm, sample_kind, item)
            stack[i] = ac.evaluated_arrays(mesh_obj, subsurf=False)[0].astype(np.float32)
        np.savez_compressed(
            dump_path,
            co=stack,
            rest=rest.astype(np.float32),
            labels=np.array(sample_labels),
        )
        out["dump_path"] = str(dump_path)
        if not do_scan and not do_diff:
            ac.clear_pose(arm)
            return out

    # Optional regression diff against baseline dump
    old_data = None
    old_by_label: dict[str, int] = {}
    if do_diff:
        against_path = Path(args.against)
        if not against_path.exists():
            raise RuntimeError(f"Baseline dump not found: {against_path}")
        old_data = np.load(against_path, allow_pickle=False)
        if old_data["co"].shape[1] != topo.count:
            raise RuntimeError(
                f"Vertex count mismatch vs dump ({old_data['co'].shape[1]} vs {topo.count}); cannot diff vertex-by-vertex."
            )
        old_by_label = {str(lbl): idx for idx, lbl in enumerate(old_data["labels"])}
        rest_shift = np.linalg.norm(rest - old_data["rest"].astype(np.float64), axis=1) * mm
        intend_re = re.compile(args.intend, re.I) if args.intend else None
        planned_mask = np.array([bool(intend_re and intend_re.search(b)) for b in topo.bone])
        outside_mask = keep & ~planned_mask
        diff_spots: list[dict[str, Any]] = []
        diff_rows: list[list[Any]] = []
        matched = 0
        for i, (item, lbl) in enumerate(zip(sample_items, sample_labels)):
            if lbl not in old_by_label:
                continue
            matched += 1
            _apply_sample(scene, arm, sample_kind, item)
            co = ac.evaluated_arrays(mesh_obj, subsurf=False)[0]
            delta = co - old_data["co"][old_by_label[lbl]].astype(np.float64)
            moved = np.linalg.norm(delta, axis=1) * mm
            outward = np.einsum("ij,ij->i", delta, ac.vertex_normals(co, topo.tris)) * mm
            signed = np.where(outward >= 0, moved, -moved)
            max_out = float(moved[outside_mask].max()) if outside_mask.any() else 0.0
            pts_out = int((moved[outside_mask] > args.min_mm).sum()) if outside_mask.any() else 0
            diff_rows.append([i + 1, lbl, round(float(moved[keep].max()), 3), round(max_out, 3), pts_out])
            _collect_spots("unplanned", i + 1, signed, args.min_mm, topo, outside_mask, 2, diff_spots, rest * mm)
            if intend_re:
                _collect_spots("planned", i + 1, signed, args.min_mm, topo, keep & planned_mask, 2, diff_spots, rest * mm)

        unplanned = sorted((s for s in diff_spots if s["signal"] == "unplanned"), key=lambda s: -abs(s["peak"]) * math.sqrt(min(s["points"], 60)))
        planned = sorted((s for s in diff_spots if s["signal"] == "planned"), key=lambda s: -abs(s["peak"]) * math.sqrt(min(s["points"], 60)))

        def _fmt_diff(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            res_list: list[dict[str, Any]] = []
            for sp in items[: args.top]:
                names, counts = np.unique(topo.bone[sp["group"]], return_counts=True)
                res_list.append({
                    "peak_mm": round(float(sp["peak"]), 2),
                    "worst_sample": int(sp["sample"]),
                    "pose_label": sample_labels[int(sp["sample"]) - 1],
                    "hits": len(set(sp["samples"])),
                    "points": int(sp["points"]),
                    "bones": [str(n) for n in names[np.argsort(-counts)][:3]],
                })
            return res_list

        diff_csv = None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            diff_csv = out_dir / "diff.csv"
            with diff_csv.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["sample", "label", "max_mm", "max_outside_plan_mm", "points_outside_plan"])
                w.writerows(diff_rows)

        out["diff"] = {
            "against": str(against_path),
            "intend": args.intend,
            "samples_matched": matched,
            "rest_max_shift_mm": round(float(rest_shift.max()), 2),
            "rest_shifted_verts": int((rest_shift > args.min_mm).sum()),
            "unplanned_count": len(unplanned),
            "unplanned": _fmt_diff(unplanned),
            "planned_count": len(planned),
            "planned": _fmt_diff(planned),
            "diff_csv": str(diff_csv) if diff_csv else None,
        }
        if not do_scan:
            ac.clear_pose(arm)
            return out

    # Full dynamic stress scan
    limits = {k: v[1] for k, v in SIGNALS.items()}
    for item in args.threshold or []:
        k, _, val = item.partition("=")
        if k not in limits:
            raise ValueError(f"Unknown signal '{k}'. Valid: {list(limits)}")
        limits[k] = float(val)
    wanted = [s.strip() for s in args.signals.split(",") if s.strip()] if args.signals else list(SIGNALS.keys())

    rest_normals = ac.vertex_normals(rest, topo.tris)
    opposite = OppositeSurface(rest, topo.tris, rest_normals)
    still = _shape_of(rest, topo, mm, opposite)
    solid = np.isfinite(still["thick"]) & (still["thick"] > 12.0) & (still["thick"] < 300.0)
    rest_mm = rest * mm
    girth = SegmentGirth(rest, topo, opposite, solid, mm)

    away_mask = None
    if turned_bones and "drag" in wanted:
        joint_pts = np.array([np.array(arm.matrix_world @ arm.data.bones[b].head_local) for b in turned_bones])
        away_mask = np.min(np.linalg.norm(rest[:, None, :] - joint_pts[None], axis=2), axis=1) * mm > 220.0
        family = set(turned_bones)
        for bname in turned_bones:
            family |= {c.name for c in arm.data.bones[bname].children_recursive}
        away_mask &= ~np.isin(topo.bone, list(family))

    steady_seq = (
        sample_kind == "frames"
        and len(sample_items) > 2
        and len(set(np.diff(sample_items))) == 1
        and abs(int(sample_items[1]) - int(sample_items[0])) <= 2
    )

    spots: list[dict[str, Any]] = []
    history: list[tuple[int, np.ndarray, np.ndarray]] = []
    for idx, item in enumerate(sample_items, 1):
        _apply_sample(scene, arm, sample_kind, item)
        co = ac.evaluated_arrays(mesh_obj, subsurf=False)[0]
        shape = _shape_of(co, topo, mm, opposite)
        joints_mm = _bent_joints_mm(arm, mm)

        ratio = topo.average(np.where(solid, shape["thick"] / np.maximum(still["thick"], 1e-6), np.nan)) - 1.0
        lost = topo.average(np.where(solid, shape["thick"] - still["thick"], np.nan))
        ratio = np.where(np.abs(lost) > 5.0, ratio, 0.0)

        sig_fields: dict[str, np.ndarray] = {
            "thin": np.where(ratio < 0.0, ratio, 0.0),
            "thick": np.where(ratio > 0.0, ratio, 0.0),
            "girth": girth.change(co, still["co"], joints_mm),
            "spike": _isolated_spike(shape["bump"] - still["bump"], topo),
            "stretch": _edge_to_vertex(shape["length"] / np.maximum(still["length"], 0.3) - 1.0, topo),
        }
        if away_mask is not None:
            drift = np.linalg.norm(co - rest, axis=1) * mm
            sig_fields["drag"] = np.where(away_mask, drift, 0.0)

        for sname, field in sig_fields.items():
            if sname in wanted:
                min_pts = 1 if sname == "spike" else 2
                _collect_spots(sname, idx, field, limits[sname], topo, keep, min_pts, spots, rest_mm)

        if steady_seq and "jump" in wanted:
            history.append((idx, shape["bump"], shape["length"]))
            if len(history) == 3:
                (_, b0, l0), (mid_i, b1, l1), (_, b2, l2) = history
                jump = np.maximum(np.abs(b2 - 2.0 * b1 + b0), _edge_to_vertex(np.abs(l2 - 2.0 * l1 + l0), topo) * 0.5)
                _collect_spots("jump", mid_i, jump, limits["jump"], topo, keep, 2, spots, rest_mm)
                history.pop(0)

    ranked: list[dict[str, Any]] = []
    for sname in wanted:
        grp = [s for s in spots if s["signal"] == sname]
        grp.sort(key=lambda s: -(abs(s["peak"]) / limits[sname]) * math.sqrt(min(s["points"], 60)))
        ranked.extend(grp[: args.top])

    records: list[dict[str, Any]] = []
    for num, sp in enumerate(ranked, 1):
        si = int(sp["sample"])
        _apply_sample(scene, arm, sample_kind, sample_items[si - 1])
        co, tris = ac.evaluated_arrays(mesh_obj, subsurf=False)
        normals = ac.vertex_normals(co, tris)
        bvh = BVHTree.FromPolygons(co.tolist(), tris.tolist(), epsilon=0.0)
        shown_v, straight, aside, visible = _open_views(bvh, co, normals, sp["group"])
        names, counts = np.unique(topo.bone[sp["group"]], return_counts=True)
        bones = [str(n) for n in names[np.argsort(-counts)][:3]]
        records.append({
            "no": num,
            "signal": sp["signal"],
            "peak": round(float(sp["peak"]), 3),
            "unit": SIGNALS[sp["signal"]][2],
            "worst_sample": si,
            "pose_label": sample_labels[si - 1],
            "hits": len(set(sp["samples"])),
            "points": int(sp["points"]),
            "bones": bones,
            "location": _where_on_body(rest_normals[sp["vertex"]], float(rest_mm[sp["vertex"]][2])),
            "focus": [round(float(v), 4) for v in co[shown_v]],
            "view": [straight[0], straight[1]],
            "side_view": [aside[0], aside[1]],
            "visible": visible,
            "vertex": int(shown_v),
        })

    shot_paths: list[str] = []
    if args.shots > 0 and records and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        picked: list[dict[str, Any]] = []
        by_sig: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_sig.setdefault(r["signal"], []).append(r)
        while len(picked) < args.shots and any(by_sig.values()):
            for q in by_sig.values():
                if q and len(picked) < args.shots:
                    picked.append(q.pop(0))
        picked.sort(key=lambda r: r["no"])

        cam_obj, cam_data, prev_hidden = _setup_workbench_studio(scene, args.shot_res)
        size = args.shot_size_mm / mm
        old_pp = arm.data.pose_position
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        still_snap = _trim_snapshot(_make_snapshot(mesh_obj, "_scan_rest_snap"), topo, args.show)
        still_snap.hide_render = True
        arm.data.pose_position = old_pp
        bpy.context.view_layer.update()
        rest_bvh = BVHTree.FromPolygons(rest.tolist(), topo.tris.tolist(), epsilon=0.0)

        rows: list[np.ndarray] = []
        for rec in picked:
            _apply_sample(scene, arm, sample_kind, sample_items[rec["worst_sample"] - 1])
            posed_snap = _trim_snapshot(_make_snapshot(mesh_obj, "_scan_posed_snap"), topo, args.show)
            focus = np.array(rec["focus"], dtype=np.float64)
            t1 = _shoot_tile(scene, cam_obj, cam_data, posed_snap, focus, rec["view"][0], rec["view"][1], size, out_dir, wire=False)
            t2 = _shoot_tile(scene, cam_obj, cam_data, posed_snap, focus, rec["side_view"][0], rec["side_view"][1], size, out_dir, wire=True)
            bpy.data.objects.remove(posed_snap, do_unlink=True)
            _, r_view, _, _ = _open_views(rest_bvh, rest, rest_normals, [rec["vertex"]])
            t3 = _shoot_tile(scene, cam_obj, cam_data, still_snap, rest[rec["vertex"]], r_view[0], r_view[1], size, out_dir, wire=False)
            for slot_i, tile in enumerate((t1, t2, t3)):
                _mark_centre(tile)
                tile[:20, :] = (25, 25, 25)
                lbl = f"{rec['no']} {rec['signal'].upper()} S{rec['worst_sample']}" if slot_i < 2 else f"{rec['no']} REST"
                ac.draw_text(tile, 6, 5, lbl, color=(255, 255, 255), scale=2)
            rows.append(np.concatenate([t1, t2, t3], axis=1))

        bpy.data.objects.remove(still_snap, do_unlink=True)
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        for o in bpy.data.objects:
            if o.name in prev_hidden:
                o.hide_render = prev_hidden[o.name]

        for page, start in enumerate(range(0, len(rows), 3), 1):
            p = out_dir / f"spots_p{page}.png"
            ac.save_png(p, np.concatenate(rows[start : start + 3], axis=0))
            shot_paths.append(str(p))

    ac.clear_pose(arm)
    out["scan"] = {
        "preset": args.preset if sample_kind == "poses" and not args.sweep else None,
        "verts_evaluated": int(keep.sum()),
        "total_hotspots": len(records),
        "by_signal": {k: sum(1 for r in records if r["signal"] == k) for k in wanted if any(r["signal"] == k for r in records)},
        "hotspots": records,
        "shot_sheets": shot_paths,
    }
    return out


# ----------------------------------------------------------------- CLI entry --

def _merge_signed_args(raw: list[str]) -> list[str]:
    """Rewrite `['--facing', '-y']` -> `['--facing=-y']` so argparse accepts leading '-' values."""
    out: list[str] = []
    i = 0
    while i < len(raw):
        if raw[i] in ("--facing", "--frames") and i + 1 < len(raw) and raw[i + 1].startswith("-"):
            out.append(f"{raw[i]}={raw[i + 1]}")
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return out


def main() -> None:
    raw = _merge_signed_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(description="Headless Blender 5.3.1 dynamic rig & skinning auditor")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--json-out")
    parser.add_argument("--checks", default="all", help="Comma-separated: all | islands,weights,mirror,scan,diff")
    parser.add_argument("--mesh")
    parser.add_argument("--armature")
    parser.add_argument("--preset", default="auto", help="auto | shoulder[:bone] | hip[:thigh,calf] | none")
    parser.add_argument("--fast-preset", action="store_true", help="Use neutral twist only for faster stress scans")
    parser.add_argument("--facing", choices=["-y", "y", "x", "-x"], default="-y")
    parser.add_argument("--action")
    parser.add_argument("--frames")
    parser.add_argument("--sweep")
    parser.add_argument("--only")
    parser.add_argument("--skip", default="eye|lash|brow|teeth|tongue")
    parser.add_argument("--focus-bone")
    parser.add_argument("--radius-mm", type=float, default=90.0)
    parser.add_argument("--expect")
    parser.add_argument("--drop-weight", action="append", default=[])
    parser.add_argument("--signals")
    parser.add_argument("--threshold", action="append", default=[])
    parser.add_argument("--min-weight", type=float, default=0.03)
    parser.add_argument("--min-mm", type=float, default=1.5)
    parser.add_argument("--pair-mm", type=float, default=3.0)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--shot-res", type=int, default=420)
    parser.add_argument("--shot-size-mm", type=float, default=180.0)
    parser.add_argument("--show")
    parser.add_argument("--dump")
    parser.add_argument("--against")
    parser.add_argument("--intend")
    args = parser.parse_args(raw)

    inp = Path(args.input).resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Input asset not found: {inp}")

    ac.load_asset(inp)
    scene = bpy.context.scene
    arm = ac.find_armature(args.armature)
    if arm is None:
        raise RuntimeError(f"No armature found in '{inp}'.")
    mesh_obj = ac.find_primary_mesh(arm, args.mesh)
    if mesh_obj is None:
        raise RuntimeError(f"No rigged mesh found for armature '{arm.name}' in '{inp}'.")

    mm = ac.unit_mm()
    profile = rig_adapter.detect_rig_profile(arm)

    drop_log = apply_drop_weights(arm, mesh_obj, args.drop_weight, mm) if args.drop_weight else []

    rest, tris = ac.rest_positions(arm, mesh_obj)
    if len(rest) != len(mesh_obj.data.vertices):
        raise RuntimeError(
            f"Modifier changed vertex count ({len(mesh_obj.data.vertices)} -> {len(rest)}); disable topology-changing modifiers."
        )
    topo = ac.Topology(mesh_obj, arm, tris, rest_co=rest)
    keep = _allowed_mask(topo, args.only, args.skip)

    check_tokens = {t.strip().lower() for t in args.checks.split(",") if t.strip()}
    if "all" in check_tokens:
        active = {"islands", "weights", "mirror", "scan"}
        if args.against:
            active.add("diff")
    else:
        active = check_tokens
    if args.dump and not (active & {"scan", "diff"}):
        active = set(active)
    if args.against:
        active.add("diff")

    out_dir: Path | None = Path(args.out_dir).resolve() if args.out_dir else None
    if out_dir is None and (args.shots > 0):
        out_dir = Path(tempfile.mkdtemp(prefix="rig_audit_"))

    report: dict[str, Any] = {
        "ok": True,
        "input": str(inp),
        "armature": arm.name,
        "rig_profile": profile,
        "bone_count": len(arm.data.bones),
        "mesh": mesh_obj.name,
        "mesh_verts": int(topo.count),
        "checks_run": sorted(active | ({"dump"} if args.dump else set())),
    }
    if drop_log:
        report["dropped_weights"] = drop_log
    if out_dir is not None:
        report["out_dir"] = str(out_dir)

    if "islands" in active:
        report["islands"] = run_islands_check(arm, mesh_obj, topo, rest, keep, args.min_weight, mm, args.top)

    if "weights" in active:
        # If --focus-bone is paired with --action or --sweep, pose the rig at the target frame/end-angle
        # so per-bone pull_mm values reflect actual deformation.
        if args.focus_bone and args.action:
            act = ac.assign_action(arm, args.action)
            fr = ac.parse_frames(args.frames)[0] if args.frames else ac.action_frame_range(act)[1]
            scene.frame_set(fr)
            bpy.context.view_layer.update()
        elif args.focus_bone and args.sweep:
            sw = _parse_sweep_poses(arm, args.sweep)
            if sw:
                _apply_sample(scene, arm, "poses", sw[-1])
        report["weights"] = run_weights_check(
            arm, mesh_obj, rest, mm, args.focus_bone, args.radius_mm, args.expect, args.top
        )
        ac.clear_pose(arm)

    if "mirror" in active:
        report["mirror"] = run_mirror_check(
            scene, arm, mesh_obj, topo, rest, keep, mm,
            args.min_mm, min(args.min_weight, 0.02), args.pair_mm,
            args.top, args.shots, out_dir, args.shot_res, args.shot_size_mm, args.show,
        )

    if ("scan" in active) or ("diff" in active) or bool(args.dump):
        sd = run_scan_and_diff(
            scene, arm, mesh_obj, topo, rest, keep, mm, args,
            do_scan=("scan" in active),
            do_dump=bool(args.dump),
            do_diff=("diff" in active),
            out_dir=out_dir,
        )
        for k, v in sd.items():
            report[k] = v

    # Compact summary for quick gating & qa-brief ingestion
    warnings_list: list[str] = []
    if "islands" in report:
        ist = report["islands"]["influence_stats"]
        if ist["unweighted_verts"] > 0:
            warnings_list.append(f"unweighted_verts={ist['unweighted_verts']}")
        if ist["verts_gt_4_influences"] > 0:
            warnings_list.append(f"verts_gt_4_influences={ist['verts_gt_4_influences']}")
        if report["islands"]["total_islands"] > 0:
            warnings_list.append(f"stray_weight_islands={report['islands']['total_islands']}")
    if "weights" in report and report["weights"]["flagged_joint_leaks"] > 0:
        warnings_list.append(f"flagged_across_joint_leaks={report['weights']['flagged_joint_leaks']}")
    if "mirror" in report and not report["mirror"].get("skipped"):
        if report["mirror"]["posed_asymmetry_spots"] > 0:
            warnings_list.append(f"posed_mirror_asymmetry_spots={report['mirror']['posed_asymmetry_spots']}")
        if report["mirror"]["weight_asymmetry_patches"] > 0:
            warnings_list.append(f"weight_asymmetry_patches={report['mirror']['weight_asymmetry_patches']}")
    if "scan" in report and report["scan"]["total_hotspots"] > 0:
        warnings_list.append(f"dynamic_scan_hotspots={report['scan']['total_hotspots']}")
    if "diff" in report and report["diff"]["unplanned_count"] > 0:
        warnings_list.append(f"unplanned_regression_spots={report['diff']['unplanned_count']}")

    artifacts: list[str] = []
    for key in ("scan", "mirror"):
        if isinstance(report.get(key), dict):
            artifacts.extend(report[key].get("shot_sheets", []))
    if isinstance(report.get("diff"), dict) and report["diff"].get("diff_csv"):
        artifacts.append(report["diff"]["diff_csv"])
    if report.get("dump_path"):
        artifacts.append(report["dump_path"])

    report["warnings"] = warnings_list
    report["artifacts"] = artifacts

    json_target = Path(args.json_out).resolve() if args.json_out else (out_dir / "rig_audit_report.json" if out_dir else None)
    if json_target is not None:
        json_target.parent.mkdir(parents=True, exist_ok=True)
        json_target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_json"] = str(json_target)

    print("RIG_AUDIT_RESULT_JSON:" + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
