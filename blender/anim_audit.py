"""
Headless Blender 5.3.1 animation quality & motion-curve auditor (`anim-audit`).

Supports both:
  - Skinned character + animation files (.glb/.gltf/.fbx/.blend) — measures foot sole mesh height,
    foot slide, pelvis/head bob, joint jerk, AND bone-local skin jerk.
  - Skeleton-only Godot AnimationLibrary GLBs (direct output of `anim-prep`) — gracefully measures
    foot bone/toe height, foot slide, loop seam mismatch, pelvis bob, frozen holds, and joint jerk.

Features:
  - Blender 5.3+ Slotted Actions & NLA track safe; audits one `--action` or ALL clips in the file.
  - Auto-resolves Hips, Head, Hands, Feet, and Toes via `rig_adapter` across all supported skeletons.
  - Emits structured `ANIM_AUDIT_RESULT_JSON:<json>` plus optional per-clip `motion_<clip>.png`
    curve sheets, `motion_<clip>.csv` tables, and `--against <old_report.json>` regression diffs.

Algorithms adapted from `character-rig-craft` (MIT License, Copyright (c) 2026 YILING0013).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_common as ac
import rig_adapter

TRACKED_ROLES: list[tuple[str, str]] = [
    ("hips", "Hips"),
    ("head", "Head"),
    ("hand_l", "LeftHand"),
    ("hand_r", "RightHand"),
    ("foot_l", "LeftFoot"),
    ("foot_r", "RightFoot"),
]


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned or "clip"


def _resolve_parts(arm: bpy.types.Object, override_text: str | None) -> dict[str, str]:
    given: dict[str, str] = {}
    for item in (override_text or "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            given[k.strip().lower()] = v.strip()

    found: dict[str, str] = {}
    for key, canon in TRACKED_ROLES:
        override = given.get(key) or given.get(canon.lower())
        if override:
            bname = rig_adapter.resolve_bone(arm, override) or override
            if bname not in arm.pose.bones:
                raise RuntimeError(f"--parts bone '{override}' for '{key}' not found on armature '{arm.name}'.")
            found[key] = bname
            continue
        resolved = rig_adapter.resolve_bone(arm, canon)
        if resolved and resolved in arm.pose.bones:
            found[key] = resolved

    # Optional toe bones for skeleton-only sole grounding
    for key, canon in (("toes_l", "LeftToes"), ("toes_r", "RightToes")):
        b = rig_adapter.resolve_bone(arm, canon)
        if b and b in arm.pose.bones:
            found[key] = b
    return found


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def _spans(mask: np.ndarray, loop: bool) -> list[list[int]]:
    if len(mask) == 0:
        return []
    if not loop or len(mask) < 3:
        return [list(range(a, b + 1)) for a, b in _runs(mask)]
    ring = mask[:-1]
    if ring.all():
        return [list(range(len(ring)))]
    offset = int(np.flatnonzero(~ring)[0])
    return [[(i + offset) % len(ring) for i in range(a, b + 1)] for a, b in _runs(np.roll(ring, -offset))]


def _valleys(values: np.ndarray, prominence: float) -> list[int]:
    found: list[int] = []
    if len(values) < 3:
        return found
    low, high = 0, 0
    going_down = True
    for i, v in enumerate(values):
        if going_down:
            if v < values[low]:
                low = i
            elif v > values[low] + prominence:
                if low > 0 and float(np.max(values[: low + 1])) > values[low] + prominence:
                    found.append(low)
                going_down, high = False, i
        else:
            if v > values[high]:
                high = i
            elif v < values[high] - prominence:
                going_down, low = True, i
    return found


def _second_diff(values: np.ndarray, loop: bool) -> np.ndarray:
    if len(values) < 3:
        return np.zeros_like(values)
    if loop:
        ring = values[:-1]
        inner = np.roll(ring, -1, axis=0) - 2.0 * ring + np.roll(ring, 1, axis=0)
        return np.concatenate([inner, inner[:1]], axis=0)
    out = np.zeros_like(values)
    out[1:-1] = values[2:] - 2.0 * values[1:-1] + values[:-2]
    return out


def _top_frames(score: np.ndarray, frames: list[int], count: int, gap: int = 3) -> list[tuple[int, float, int]]:
    chosen: list[int] = []
    for i in np.argsort(-score):
        if len(chosen) >= count or score[i] <= 0.0:
            break
        if all(abs(int(i) - j) >= gap for j in chosen):
            chosen.append(int(i))
    return [(frames[i], float(score[i]), i) for i in chosen]


def _plot_motion_curves(
    path: Path,
    frames: list[int],
    curves: list[tuple[str, np.ndarray]],
    bars: list[tuple[str, np.ndarray]],
) -> None:
    width, row_h, left = 1200, 125, 155
    height = row_h * len(curves) + 26 * len(bars) + 42
    image = ac.canvas(height, width, color=(252, 252, 252))
    span = max(len(frames) - 1, 1)
    xs = left + (np.arange(len(frames)) / span) * (width - left - 20)
    y0 = 0
    for name, values in curves:
        lo, hi = float(np.min(values)), float(np.max(values))
        scale = (row_h - 38) / max(hi - lo, 1e-6)
        ac.draw_polyline(image, [(left, y0 + row_h - 10), (width - 20, y0 + row_h - 10)], (215, 215, 215))
        pts = list(zip(xs, y0 + row_h - 16 - (values - lo) * scale))
        ac.draw_polyline(image, pts, (30, 95, 200))
        ac.draw_text(image, 6, y0 + 16, name, color=(20, 20, 20), scale=2)
        ac.draw_text(image, 6, y0 + 36, f"{hi:.1f}", color=(120, 120, 120), scale=2)
        ac.draw_text(image, 6, y0 + row_h - 24, f"{lo:.1f}", color=(120, 120, 120), scale=2)
        y0 += row_h
    for name, mask in bars:
        ac.draw_text(image, 6, y0 + 6, name, color=(20, 20, 20), scale=2)
        for a, b in _runs(mask):
            x0 = int(xs[a])
            x1 = min(width - 1, int(xs[b]) + 3)
            image[y0 + 6 : y0 + 18, x0:x1] = (65, 165, 90)
        y0 += 26
    step = max(1, round(len(frames) / 12))
    for i in range(0, len(frames), step):
        ac.draw_text(image, max(0, int(xs[i]) - 8), y0 + 12, str(frames[i]), color=(40, 40, 40), scale=2)
    ac.save_png(path, image)


def audit_single_action(
    scene: bpy.types.Scene,
    arm: bpy.types.Object,
    meshes: list[bpy.types.Object],
    action: bpy.types.Action,
    parts: dict[str, str],
    args: argparse.Namespace,
    out_dir: Path | None,
) -> dict[str, Any]:
    """Evaluate one Action frame-by-frame and compute motion curves & quantitative diagnostics."""
    ac.clear_pose(arm)
    ac.assign_action(arm, action)

    if args.frames:
        frames = ac.parse_frames(args.frames)
    else:
        f0, f1 = ac.action_frame_range(action)
        frames = list(range(f0, f1 + 1))

    if len(frames) < 4:
        return {
            "name": action.name,
            "skipped": True,
            "reason": f"Clip has only {len(frames)} frames (need >= 4 for motion audit).",
            "frame_range": [frames[0], frames[-1]] if frames else [],
        }

    mm = ac.unit_mm()
    fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    n_frames = len(frames)

    # All deform bones (or all bones if none marked deform)
    joints = [b.name for b in arm.data.bones if b.use_deform]
    if not joints:
        joints = [b.name for b in arm.data.bones]

    # Prepare optional skinned-mesh evaluation (supports multi-part rigged characters like Body+Legs+Feet)
    has_skin = len(meshes) > 0
    mesh_topos: list[tuple[bpy.types.Object, ac.Topology, np.ndarray]] = []
    if has_skin:
        for m in meshes:
            rest_m, tris_m = ac.rest_positions(arm, m)
            if len(rest_m) != len(m.data.vertices):
                continue
            topo_m = ac.Topology(m, arm, tris_m, rest_co=rest_m)
            keep_m = np.ones(topo_m.count, dtype=bool)
            if args.only:
                pat = re.compile(args.only, re.I)
                keep_m &= np.array([bool(pat.search(b)) for b in topo_m.bone])
            if args.skip:
                pat = re.compile(args.skip, re.I)
                keep_m &= ~np.array([bool(pat.search(b)) for b in topo_m.bone])
            mesh_topos.append((m, topo_m, keep_m))
        has_skin = len(mesh_topos) > 0

    total_skin_verts = sum(t.count for _, t, _ in mesh_topos)
    concat_bone = np.concatenate([t.bone for _, t, _ in mesh_topos]) if has_skin else np.array([])
    concat_keep = np.concatenate([km for _, _, km in mesh_topos]) if has_skin else np.zeros(0, dtype=bool)

    foot_skin_idx: dict[str, np.ndarray] = {}
    if has_skin:
        for side in ("foot_l", "foot_r"):
            if side in parts:
                fb = parts[side]
                fam = {fb} | {b.name for b in arm.data.bones[fb].children_recursive}
                idx = np.flatnonzero(np.isin(concat_bone, list(fam)))
                if len(idx) > 0:
                    foot_skin_idx[side] = idx

    # Allocate frame arrays
    heads = np.empty((n_frames, len(joints), 3), dtype=np.float32)
    spots: dict[str, np.ndarray] = {k: np.empty((n_frames, 3), dtype=np.float64) for k in parts}
    foot_bone_pts: dict[str, np.ndarray] = {}
    for side, toe_key in (("foot_l", "toes_l"), ("foot_r", "toes_r")):
        if side in parts:
            n_pts = 3 if toe_key in parts else 2  # head + tail (+ toe tail)
            foot_bone_pts[side] = np.empty((n_frames, n_pts, 3), dtype=np.float64)

    skin = np.empty((n_frames, total_skin_verts, 3), dtype=np.float32) if has_skin else None
    local_skin = np.empty_like(skin) if has_skin else None
    bone_groups = (
        {b: np.flatnonzero(concat_bone == b) for b in sorted(set(concat_bone) & {pb.name for pb in arm.pose.bones})}
        if has_skin
        else {}
    )

    for fi, fr in enumerate(frames):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw = arm.matrix_world
        for j, bname in enumerate(joints):
            heads[fi, j] = np.array(mw @ arm.pose.bones[bname].head, dtype=np.float32) * mm
        for k, bname in parts.items():
            spots[k][fi] = np.array(mw @ arm.pose.bones[bname].head, dtype=np.float64) * mm
        for side, toe_key in (("foot_l", "toes_l"), ("foot_r", "toes_r")):
            if side in foot_bone_pts:
                pb_f = arm.pose.bones[parts[side]]
                foot_bone_pts[side][fi, 0] = np.array(mw @ pb_f.head, dtype=np.float64) * mm
                foot_bone_pts[side][fi, 1] = np.array(mw @ pb_f.tail, dtype=np.float64) * mm
                if toe_key in parts:
                    pb_t = arm.pose.bones[parts[toe_key]]
                    foot_bone_pts[side][fi, 2] = np.array(mw @ pb_t.tail, dtype=np.float64) * mm

        if has_skin and skin is not None and local_skin is not None:
            offset = 0
            for m, topo_m, _ in mesh_topos:
                co = ac.evaluated_arrays(m, subsurf=False)[0]
                skin[fi, offset : offset + topo_m.count] = (co * mm).astype(np.float32)
                offset += topo_m.count
            co_all_m = skin[fi] / mm
            for bname, idx_arr in bone_groups.items():
                inv = np.array((mw @ arm.pose.bones[bname].matrix).inverted(), dtype=np.float32)
                local_skin[fi, idx_arr] = (co_all_m[idx_arr] @ inv[:3, :3].T + inv[:3, 3]) * mm

    # Loop seam analysis (first frame vs last frame after subtracting median bulk translation)
    ref_pts = skin if (has_skin and skin is not None) else heads
    drift_end = ref_pts[-1] - ref_pts[0]
    travel = np.median(drift_end, axis=0)
    seam_errs = np.linalg.norm(drift_end - travel, axis=1)
    loop_seam_p95_mm = float(np.percentile(seam_errs, 95))
    loop_seam_max_mm = float(np.max(seam_errs))
    loop_detected = bool(loop_seam_p95_mm < 5.0 and n_frames > 8)
    name_has_loop = action.name.endswith("_Loop")

    # Root horizontal drift across entire clip (using Hips if available, else median joint)
    if "hips" in spots:
        hips_xy = spots["hips"][:, :2] - spots["hips"][0, :2]
        horiz_drift_mm = float(np.max(np.linalg.norm(hips_xy, axis=1)))
    else:
        med_xy = np.median(heads[:, :, :2], axis=1)
        horiz_drift_mm = float(np.max(np.linalg.norm(med_xy - med_xy[0], axis=1)))

    # Foot height, ground height, stance contact & foot slide
    has_feet = ("foot_l" in parts) and ("foot_r" in parts)
    foot_mode = "mesh_sole" if (has_feet and "foot_l" in foot_skin_idx and "foot_r" in foot_skin_idx and skin is not None) else (
        "foot_bones" if has_feet else "none"
    )

    lowest: dict[str, np.ndarray] = {}
    contact: dict[str, np.ndarray] = {}
    stances: list[dict[str, Any]] = []
    swings: list[dict[str, Any]] = []
    flight_spans: list[list[int]] = []
    ground_mm: float | None = None
    in_place = False
    belt_speed_mps = 0.0

    if foot_mode != "none":
        if foot_mode == "mesh_sole" and skin is not None:
            for side in ("foot_l", "foot_r"):
                lowest[side] = skin[:, foot_skin_idx[side], 2].min(axis=1).astype(np.float64)
        else:
            for side in ("foot_l", "foot_r"):
                lowest[side] = foot_bone_pts[side][:, :, 2].min(axis=1).astype(np.float64)

        ground_mm = float(args.ground_mm) if args.ground_mm is not None else float(
            np.percentile(np.minimum(lowest["foot_l"], lowest["foot_r"]), 5)
        )
        for side in ("foot_l", "foot_r"):
            contact[side] = lowest[side] < (ground_mm + args.contact_mm)

        # Compute per-frame horizontal velocity of lowest foot surface/bone points
        speed: dict[str, np.ndarray] = {}
        for side in ("foot_l", "foot_r"):
            per_f = np.zeros((n_frames, 2), dtype=np.float64)
            if foot_mode == "mesh_sole" and skin is not None:
                fidx = foot_skin_idx[side]
                for i in range(1, n_frames):
                    z = skin[i, fidx, 2]
                    sole = fidx[z < z.min() + 6.0]
                    per_f[i] = np.median(skin[i, sole, :2] - skin[i - 1, sole, :2], axis=0)
            else:
                pts = foot_bone_pts[side]
                for i in range(1, n_frames):
                    low_i = int(np.argmin(pts[i, :, 2]))
                    per_f[i] = pts[i, low_i, :2] - pts[i - 1, low_i, :2]
            per_f[0] = per_f[-1] if loop_detected else per_f[1]
            speed[side] = per_f

        planted = (
            np.concatenate([speed[s][contact[s]] for s in ("foot_l", "foot_r") if contact[s].any()])
            if any(contact[s].any() for s in ("foot_l", "foot_r"))
            else np.zeros((1, 2))
        )
        belt = np.median(planted, axis=0)
        belt_norm = float(np.linalg.norm(belt))
        travel_xy_per_frame = float(np.linalg.norm(travel[:2])) / max(n_frames, 1)
        in_place = bool(belt_norm > 3.0 and travel_xy_per_frame < 0.3 * belt_norm)
        if not in_place:
            belt = np.zeros(2, dtype=np.float64)
            belt_norm = 0.0
        belt_speed_mps = round(belt_norm * fps / 1000.0, 3)

        for side in ("foot_l", "foot_r"):
            off = np.linalg.norm(speed[side] - belt, axis=1)
            for sp in _spans(contact[side], loop_detected):
                if len(sp) >= 3:
                    inner = sp[1:-1]
                    worst_i = max(inner, key=lambda idx: float(off[idx]))
                    stances.append({
                        "side": side,
                        "land_frame": int(frames[sp[0]]),
                        "lift_frame": int(frames[sp[-1]]),
                        "total_slide_mm": round(float(sum(off[idx] for idx in inner)), 1),
                        "worst_frame": int(frames[worst_i]),
                        "worst_mm_per_frame": round(float(off[worst_i]), 1),
                        "_start_idx": int(sp[0]),
                    })
            for sp in _spans(~contact[side], loop_detected):
                if len(sp) >= 4:
                    cut = max(1, len(sp) // 4)
                    mid_slice = sp[cut:-cut] or sp
                    low_i = min(mid_slice, key=lambda idx: float(lowest[side][idx]))
                    swings.append({
                        "side": side,
                        "frames": [int(frames[sp[0]]), int(frames[sp[-1]])],
                        "mid_low_mm": round(float(lowest[side][low_i] - ground_mm), 1),
                        "mid_low_frame": int(frames[low_i]),
                        "max_height_mm": round(float(max(lowest[side][idx] for idx in sp) - ground_mm), 1),
                    })

        flight = ~(contact["foot_l"] | contact["foot_r"])
        if flight.any() and not flight.all():
            flight_spans = [[int(frames[sp[0]]), int(frames[sp[-1]])] for sp in _spans(flight, loop_detected)]

    # Pelvis & head bob
    pelvis_z = spots["hips"][:, 2] if "hips" in spots else np.median(heads[:, :, 2], axis=1)
    head_z = spots["head"][:, 2] if "head" in spots else pelvis_z
    dips = _valleys(np.concatenate([pelvis_z[:-1]] * 2) if loop_detected else pelvis_z, args.dip_mm)
    if loop_detected:
        dips = sorted({d % (n_frames - 1) for d in dips})
    lands = sorted(s["_start_idx"] for s in stances if s["_start_idx"] > 0 or loop_detected)
    double_dip = bool(lands and len(dips) > len(lands))

    step_spread_pct = None
    if len(lands) >= 4 and not loop_detected and "hips" in spots and "hand_l" in spots:
        step_rows = [
            (
                b - a,
                float(np.ptp(pelvis_z[a : b + 1])),
                float(np.ptp(np.linalg.norm(spots["hand_l"][a : b + 1] - spots["hips"][a : b + 1], axis=1))),
            )
            for a, b in zip(lands, lands[1:])
        ]
        spread = np.std(step_rows, axis=0) / np.maximum(np.mean(step_rows, axis=0), 1e-6) * 100.0
        step_spread_pct = [round(float(v), 1) for v in spread]

    # Simultaneous start/stop & frozen dead holds
    tracked_keys = [k for k in ("hips", "head", "hand_l", "hand_r", "foot_l", "foot_r") if k in spots]
    pace = {k: np.concatenate([[0.0], np.linalg.norm(np.diff(spots[k], axis=0), axis=1)]) for k in tracked_keys}
    moving = {k: v > max(float(np.percentile(v, 90)) * 0.15, 0.3) for k, v in pace.items()}
    together_start: list[int] = []
    together_stop: list[int] = []
    if len(tracked_keys) >= 5 and not loop_detected:
        thresh_parts = max(len(tracked_keys) - 1, 5)
        for sign, target_list in ((1, together_start), (-1, together_stop)):
            hits = np.zeros(n_frames, dtype=int)
            for m in moving.values():
                changes = np.flatnonzero(np.diff(m.astype(int)) == sign) + 1
                for c in changes:
                    hits[max(0, c - 1) : c + 2] += 1
            for a, _ in _runs(hits >= thresh_parts):
                target_list.append(int(frames[min(a + 1, n_frames - 1)]))

    still_step = np.percentile(np.linalg.norm(np.diff(ref_pts, axis=0), axis=2), 95, axis=1) < 0.05
    still_mask = np.concatenate([[False], still_step])
    frozen_spans = [
        [int(frames[a]), int(frames[b])]
        for a, b in _runs(still_mask)
        if (b - a + 1) >= max(4, int(round(fps * 0.25)))
    ]

    # Joint jerk (2nd-difference snaps across all deform bones)
    joint_jerk_mat = np.linalg.norm(_second_diff(heads.astype(np.float64), loop_detected), axis=2)
    joint_jerk_max = joint_jerk_mat.max(axis=1)
    joint_jerk_med = float(np.median(joint_jerk_max))
    joint_jerk_peaks: list[dict[str, Any]] = []
    for fr, val, fi in _top_frames(joint_jerk_max, frames, args.top):
        bname = joints[int(np.argmax(joint_jerk_mat[fi]))]
        joint_jerk_peaks.append({
            "frame": int(fr),
            "mm": round(val, 2),
            "ratio_to_median": round(val / max(joint_jerk_med, 0.01), 2),
            "bone": bname,
        })

    # Skin jerk in dominant-bone local coordinates (when meshes are present)
    skin_jerk_score = None
    skin_jerk_med = 0.0
    skin_jerk_peaks: list[dict[str, Any]] = []
    if has_skin and local_skin is not None and total_skin_verts > 0:
        sj = np.linalg.norm(_second_diff(local_skin.astype(np.float64), loop_detected), axis=2)
        sj[:, ~concat_keep] = 0.0
        k_top = min(8, sj.shape[1])
        ranked_sj = -np.sort(-sj, axis=1)[:, :k_top]
        skin_jerk_score = ranked_sj[:, min(4, k_top - 1)]
        skin_jerk_med = float(np.median(skin_jerk_score))
        for fr, val, fi in _top_frames(skin_jerk_score, frames, args.top):
            v_idxs = np.argsort(-sj[fi])[:8]
            names, counts = np.unique(concat_bone[v_idxs], return_counts=True)
            bones_str = "/".join(str(n) for n in names[np.argsort(-counts)][:3])
            skin_jerk_peaks.append({
                "frame": int(fr),
                "mm": round(val, 2),
                "ratio_to_median": round(val / max(skin_jerk_med, 0.01), 2),
                "bones": bones_str,
            })

    # Strip internal index from stances
    clean_stances = [{k: v for k, v in s.items() if not k.startswith("_")} for s in stances]
    max_slide_mm = max((s["total_slide_mm"] for s in clean_stances), default=0.0)

    # Warnings for fast automated triage
    clip_warnings: list[str] = []
    if name_has_loop and loop_seam_p95_mm >= 5.0:
        clip_warnings.append(f"loop_clip_seam_mismatch_p95={loop_seam_p95_mm:.1f}mm")
    if max_slide_mm >= 25.0:
        clip_warnings.append(f"foot_slide_max={max_slide_mm:.1f}mm")
    if double_dip:
        clip_warnings.append("pelvis_double_dip_suspected")
    if frozen_spans:
        clip_warnings.append(f"frozen_holds={len(frozen_spans)}")
    if joint_jerk_peaks and joint_jerk_peaks[0]["mm"] >= 15.0 and joint_jerk_peaks[0]["ratio_to_median"] >= 5.0:
        jp = joint_jerk_peaks[0]
        clip_warnings.append(f"joint_snap_F{jp['frame']}_{jp['bone']}={jp['mm']:.1f}mm")
    if swings:
        min_clear = min(s["mid_low_mm"] for s in swings)
        if min_clear < -5.0:
            clip_warnings.append(f"foot_ground_penetration={min_clear:.1f}mm")

    # Write motion plot PNG and frame CSV if out_dir provided
    plot_png = None
    csv_path = None
    if out_dir is not None and not args.no_plots:
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = _safe_filename(action.name)
        table: dict[str, np.ndarray] = {
            "pelvis_z": pelvis_z,
            "head_z": head_z,
        }
        if foot_mode != "none" and ground_mm is not None:
            table["foot_l_clear"] = lowest["foot_l"] - ground_mm
            table["foot_r_clear"] = lowest["foot_r"] - ground_mm
        if "hand_l" in pace:
            table["hand_l_spd"] = pace["hand_l"]
        if "hand_r" in pace:
            table["hand_r_spd"] = pace["hand_r"]
        table["joint_jerk"] = joint_jerk_max
        if skin_jerk_score is not None:
            table["skin_jerk"] = skin_jerk_score

        csv_p = out_dir / f"motion_{safe}.csv"
        with csv_p.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            headers = ["frame", *table.keys()]
            if foot_mode != "none":
                headers.extend(["contact_l", "contact_r"])
            w.writerow(headers)
            for i, fr in enumerate(frames):
                row = [fr, *(round(float(arr[i]), 3) for arr in table.values())]
                if foot_mode != "none":
                    row.extend([int(contact["foot_l"][i]), int(contact["foot_r"][i])])
                w.writerow(row)
        csv_path = str(csv_p)

        png_p = out_dir / f"motion_{safe}.png"
        bars = [("CONTACT L", contact["foot_l"]), ("CONTACT R", contact["foot_r"])] if foot_mode != "none" else []
        _plot_motion_curves(png_p, frames, [(k.replace("_", " "), v) for k, v in table.items()], bars)
        plot_png = str(png_p)

    return {
        "name": action.name,
        "mode": "skinned" if has_skin else "skeleton_only",
        "foot_measurement_mode": foot_mode,
        "frame_range": [int(frames[0]), int(frames[-1])],
        "frame_count": n_frames,
        "fps": round(fps, 3),
        "name_has_loop_suffix": name_has_loop,
        "loop_detected": loop_detected,
        "loop_seam_p95_mm": round(loop_seam_p95_mm, 2),
        "loop_seam_max_mm": round(loop_seam_max_mm, 2),
        "in_place_detected": in_place,
        "horizontal_root_drift_mm": round(horiz_drift_mm, 2),
        "belt_speed_mps": belt_speed_mps,
        "ground_mm": round(ground_mm, 2) if ground_mm is not None else None,
        "max_stance_slide_mm": round(max_slide_mm, 2),
        "stances": clean_stances,
        "swings": swings,
        "flight_spans": flight_spans,
        "pelvis": {
            "range_mm": round(float(np.ptp(pelvis_z)), 2),
            "head_range_mm": round(float(np.ptp(head_z)), 2),
            "dips": [int(frames[d]) for d in dips],
            "lands": [int(frames[i]) for i in lands],
            "double_dip_suspected": double_dip,
            "step_spread_percent": step_spread_pct,
        },
        "together_start_frames": together_start,
        "together_stop_frames": together_stop,
        "frozen_spans": frozen_spans,
        "joint_jerk": {
            "median_mm": round(joint_jerk_med, 2),
            "peaks": joint_jerk_peaks,
        },
        "skin_jerk": {
            "median_mm": round(skin_jerk_med, 2),
            "peaks": skin_jerk_peaks,
        } if has_skin else None,
        "warnings": clip_warnings,
        "motion_png": plot_png,
        "motion_csv": csv_path,
    }


def _compare_against(old_path: Path, clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old_data = json.loads(old_path.read_text(encoding="utf-8"))
    old_clips = {c["name"]: c for c in old_data.get("clips", []) if not c.get("skipped")}
    diffs: list[dict[str, Any]] = []
    for cur in clips:
        if cur.get("skipped") or cur["name"] not in old_clips:
            continue
        prev = old_clips[cur["name"]]
        prev_jj = prev["joint_jerk"]["peaks"][0]["mm"] if prev.get("joint_jerk", {}).get("peaks") else 0.0
        cur_jj = cur["joint_jerk"]["peaks"][0]["mm"] if cur.get("joint_jerk", {}).get("peaks") else 0.0
        diffs.append({
            "clip": cur["name"],
            "pelvis_range_mm": [prev["pelvis"]["range_mm"], cur["pelvis"]["range_mm"]],
            "max_stance_slide_mm": [prev["max_stance_slide_mm"], cur["max_stance_slide_mm"]],
            "loop_seam_p95_mm": [prev["loop_seam_p95_mm"], cur["loop_seam_p95_mm"]],
            "peak_joint_jerk_mm": [prev_jj, cur_jj],
        })
    return diffs


def main() -> None:
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Headless Blender 5.3.1 animation motion-curve & quality auditor")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--json-out")
    parser.add_argument("--armature")
    parser.add_argument("--mesh", help="Optional explicit mesh name; defaults to all rigged meshes in scene")
    parser.add_argument("--action", help="Specific action name (or substring); omit to audit all clips")
    parser.add_argument("--frames", help="Optional explicit frame range start:end:1")
    parser.add_argument("--parts", help="Manual bone override: hips=...,head=...,hand_l=...,hand_r=...,foot_l=...,foot_r=...")
    parser.add_argument("--only", help="Dominant-bone regex filter for skin jerk")
    parser.add_argument("--skip", default="eye|lash|brow|teeth|tongue|hair")
    parser.add_argument("--ground-mm", type=float)
    parser.add_argument("--contact-mm", type=float, default=12.0)
    parser.add_argument("--dip-mm", type=float, default=2.0)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--against", help="Prior anim_audit_report.json for side-by-side metric comparison")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(raw)

    inp = Path(args.input).resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Input animation file not found: {inp}")

    ac.load_asset(inp)
    scene = bpy.context.scene
    arm = ac.find_armature(args.armature)
    if arm is None:
        raise RuntimeError(f"No armature found in '{inp}'.")

    if args.mesh:
        meshes = [ac.find_primary_mesh(arm, args.mesh)]
    else:
        meshes = rig_adapter.find_rigged_meshes(arm)

    all_actions = ac.list_actions_for_armature(arm)
    if not all_actions:
        raise RuntimeError(f"No animations/actions found in '{inp}'.")

    if args.action:
        selected = [a for a in all_actions if a.name == args.action]
        if not selected:
            selected = [a for a in all_actions if args.action.lower() in a.name.lower()]
        if not selected:
            raise RuntimeError(f"Action '{args.action}' not found. Available: {[a.name for a in all_actions]}")
    else:
        selected = all_actions

    parts = _resolve_parts(arm, args.parts)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None

    clip_reports: list[dict[str, Any]] = []
    for act in selected:
        clip_reports.append(audit_single_action(scene, arm, meshes, act, parts, args, out_dir))

    all_warnings = [f"{c['name']}: {w}" for c in clip_reports for w in c.get("warnings", [])]
    artifacts = [p for c in clip_reports for p in (c.get("motion_png"), c.get("motion_csv")) if p]

    report: dict[str, Any] = {
        "ok": True,
        "input": str(inp),
        "armature": arm.name,
        "rig_profile": rig_adapter.detect_rig_profile(arm),
        "bone_count": len(arm.data.bones),
        "skinned_meshes": [m.name for m in meshes],
        "resolved_parts": parts,
        "clip_count": len(clip_reports),
        "clips": clip_reports,
        "warnings": all_warnings,
        "artifacts": artifacts,
    }
    if out_dir is not None:
        report["out_dir"] = str(out_dir)
    if args.against:
        against_p = Path(args.against).resolve()
        if not against_p.exists():
            raise FileNotFoundError(f"Comparison report not found: {against_p}")
        report["comparison"] = _compare_against(against_p, clip_reports)

    json_target = Path(args.json_out).resolve() if args.json_out else (out_dir / "anim_audit_report.json" if out_dir else None)
    if json_target is not None:
        json_target.parent.mkdir(parents=True, exist_ok=True)
        json_target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_json"] = str(json_target)

    print("ANIM_AUDIT_RESULT_JSON:" + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
