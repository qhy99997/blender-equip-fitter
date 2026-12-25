"""
Animation sanitizer for Godot 4.8 AnimationLibrary (`anim-prep` subcommand).

Takes one or more `.fbx`/`.glb`/`.gltf` animation clips and:
  1. Strips horizontal (X, Y) root/hips world translation to enforce In-Place animations
     while preserving vertical (Z) pelvis bob (supports Blender 5.3.1 Slotted Actions).
  2. Optionally strips non-deform / orphan IK target & control bones and their FCurves.
  3. Verifies pure-FK foot parenting under LeftLowerLeg / RightLowerLeg.
  4. Appends `_Loop` suffix to clips matching `--loop-clips` (or `--loop-all`) for Godot auto-looping.
  5. Exports a clean AnimationLibrary-ready `.glb` plus a structured JSON validation report.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter

GENERIC_ACTION_NAMES = {
    "action", "armatureaction", "armature|mixamo.com|layer0", "mixamo.com",
    "scene", "animation", "default", "take 001", "take_001",
}


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def iter_action_channelbags(action: bpy.types.Action) -> list[Any]:
    """Blender 5.3+ Slotted Actions compatible channelbag collector."""
    bags = []
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        bags.append(cb)
    return bags


def iter_action_fcurves(action: bpy.types.Action) -> list[tuple[Any, Any]]:
    """Return list of `(container, fcurve)` across Blender 5.3+ channelbags (or legacy action)."""
    out: list[tuple[Any, Any]] = []
    bags = iter_action_channelbags(action)
    if bags:
        for cb in bags:
            for fc in list(cb.fcurves):
                out.append((cb.fcurves, fc))
    elif hasattr(action, "fcurves"):
        for fc in list(action.fcurves):
            out.append((action.fcurves, fc))
    return out


def _import_anim_file(filepath: Path) -> tuple[list[bpy.types.Object], list[bpy.types.Action]]:
    before_objs = set(bpy.data.objects)
    before_acts = set(bpy.data.actions)
    ext = filepath.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported animation format: {ext}")
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    new_acts = [a for a in bpy.data.actions if a not in before_acts]
    return new_objs, new_acts


def _parse_pose_bone_from_datapath(data_path: str) -> tuple[str | None, str | None]:
    m = re.match(r'^pose\.bones\["([^"]+)"\]\.(.+)$', data_path)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def strip_ik_bones_and_curves(
    arm_obj: bpy.types.Object,
    actions: list[bpy.types.Action],
) -> list[str]:
    orphans = rig_adapter.detect_orphan_ik_bones(arm_obj)
    if not orphans:
        return []
    orphan_set = set(orphans)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for bname in orphans:
        eb = arm_obj.data.edit_bones.get(bname)
        if eb is not None:
            arm_obj.data.edit_bones.remove(eb)
    bpy.ops.object.mode_set(mode="OBJECT")

    for act in actions:
        for fcurves_coll, fc in iter_action_fcurves(act):
            bname, _ = _parse_pose_bone_from_datapath(fc.data_path)
            if bname in orphan_set:
                fcurves_coll.remove(fc)

    return orphans


def strip_horizontal_root_motion(
    arm_obj: bpy.types.Object,
    action: bpy.types.Action,
) -> dict[str, Any]:
    """
    Remove world-horizontal (X, Y) translation from Object-level location and Root/Hips
    PoseBone location FCurves while strictly preserving vertical (Z) bob.
    """
    root_candidates: set[str] = set()
    for role in ("Root", "Hips"):
        b = rig_adapter.resolve_bone(arm_obj, role)
        if b:
            root_candidates.add(b)
    for b in arm_obj.data.bones:
        if b.parent is None:
            root_candidates.add(b.name)

    max_orig_horiz = 0.0
    max_clean_horiz = 0.0
    max_vert_range = 0.0
    affected_bones: list[str] = []

    # Group FCurves by container (channelbag) so we handle slotted actions accurately
    containers = [cb.fcurves for cb in iter_action_channelbags(action)]
    if not containers and hasattr(action, "fcurves"):
        containers = [action.fcurves]

    mw3 = arm_obj.matrix_world.to_3x3()

    for fcurves_coll in containers:
        # 1. Object-level location (already in world/parent space: X=0, Y=1 horizontal; Z=2 vertical)
        obj_loc = {
            fc.array_index: fc
            for fc in fcurves_coll
            if fc.data_path == "location" and fc.array_index in (0, 1, 2)
        }
        if obj_loc:
            zs = [kp.co.y for kp in obj_loc[2].keyframe_points] if 2 in obj_loc else []
            if zs:
                max_vert_range = max(max_vert_range, float(max(zs) - min(zs)))
            for idx in (0, 1):
                if idx in obj_loc:
                    fc = obj_loc[idx]
                    for kp in fc.keyframe_points:
                        max_orig_horiz = max(max_orig_horiz, abs(float(kp.co.y)))
                        kp.co.y = 0.0
                        kp.handle_left.y = 0.0
                        kp.handle_right.y = 0.0
                    fc.update()
            affected_bones.append("<Object>")

        # 2. PoseBone location for Root/Hips (convert bone local rest space <-> world space!)
        bone_loc_map: dict[str, dict[int, Any]] = {}
        for fc in fcurves_coll:
            bname, prop = _parse_pose_bone_from_datapath(fc.data_path)
            if bname in root_candidates and prop == "location" and fc.array_index in (0, 1, 2):
                bone_loc_map.setdefault(bname, {})[fc.array_index] = fc

        for bname, idx_map in bone_loc_map.items():
            bone = arm_obj.data.bones.get(bname)
            if bone is None:
                continue
            r_bw = mw3 @ bone.matrix_local.to_3x3()
            r_bw_inv = r_bw.inverted()

            frames_set: set[float] = set()
            for fc in idx_map.values():
                for kp in fc.keyframe_points:
                    frames_set.add(round(float(kp.co.x), 4))
            if not frames_set:
                continue
            frames = sorted(frames_set)

            world_zs: list[float] = []
            cleaned_locals: dict[float, Vector] = {}
            for fr in frames:
                v_loc = Vector((
                    float(idx_map[0].evaluate(fr)) if 0 in idx_map else 0.0,
                    float(idx_map[1].evaluate(fr)) if 1 in idx_map else 0.0,
                    float(idx_map[2].evaluate(fr)) if 2 in idx_map else 0.0,
                ))
                v_w = r_bw @ v_loc
                max_orig_horiz = max(max_orig_horiz, math.hypot(v_w.x, v_w.y))
                world_zs.append(float(v_w.z))
                v_w_clean = Vector((0.0, 0.0, v_w.z))
                v_loc_clean = r_bw_inv @ v_w_clean
                v_verify = r_bw @ v_loc_clean
                max_clean_horiz = max(max_clean_horiz, math.hypot(v_verify.x, v_verify.y))
                cleaned_locals[fr] = v_loc_clean

            if world_zs:
                max_vert_range = max(max_vert_range, float(max(world_zs) - min(world_zs)))

            dp = f'pose.bones["{bname}"].location'
            for axis_i in (0, 1, 2):
                fc = idx_map.get(axis_i)
                if fc is None:
                    # Only create missing axis if non-zero after inverse rotation
                    if any(abs(cleaned_locals[fr][axis_i]) > 1e-6 for fr in frames):
                        fc = fcurves_coll.new(data_path=dp, index=axis_i)
                    else:
                        continue
                # Rewrite keyframes cleanly at union frames so bezier overshoots never leak XY drift
                while len(fc.keyframe_points) > 0:
                    fc.keyframe_points.remove(fc.keyframe_points[-1], fast=True)
                for fr in frames:
                    val = float(cleaned_locals[fr][axis_i])
                    if abs(val) < 1e-6:
                        val = 0.0
                    kp = fc.keyframe_points.insert(fr, val, options={"FAST"})
                    kp.interpolation = "LINEAR"
                fc.update()

            affected_bones.append(bname)

    return {
        "affected_targets": sorted(set(affected_bones)),
        "max_original_horizontal_m": round(max_orig_horiz, 4),
        "max_residual_horizontal_m": round(max_clean_horiz, 6),
        "vertical_bob_range_m": round(max_vert_range, 4),
    }


def _should_loop(clip_name: str, loop_patterns: list[str], loop_all: bool) -> bool:
    if loop_all:
        return True
    if not loop_patterns:
        return False
    base = clip_name[:-5] if clip_name.lower().endswith("_loop") else clip_name
    low_base = base.lower()
    for pat in loop_patterns:
        p = pat.strip().lower()
        if not p:
            continue
        if low_base == p or low_base.startswith(p + "_") or low_base.endswith("_" + p) or p in low_base:
            return True
    return False


def run_anim_prep(
    input_paths: list[Path],
    output_glb: Path,
    loop_clips: list[str],
    loop_all: bool = False,
    strip_root_xy: bool = True,
    strip_ik_bones: bool = True,
    keep_meshes: bool = False,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    clear_scene()
    if not input_paths:
        raise ValueError("At least one animation input file is required.")

    primary_arm: bpy.types.Object | None = None
    kept_meshes: list[bpy.types.Object] = []
    collected_actions: list[bpy.types.Action] = []

    for idx, inp in enumerate(input_paths):
        new_objs, new_acts = _import_anim_file(inp)
        arms = [o for o in new_objs if o.type == "ARMATURE"]
        meshes = [o for o in new_objs if o.type == "MESH"]

        if primary_arm is None:
            if not arms:
                raise RuntimeError(f"No armature found in primary animation file: {inp}")
            primary_arm = arms[0]
            if keep_meshes:
                kept_meshes.extend(meshes)
            else:
                for o in new_objs:
                    if o != primary_arm:
                        bpy.data.objects.remove(o, do_unlink=True)
        else:
            # Remove duplicate objects from secondary clip imports; retain imported Actions
            for o in new_objs:
                bpy.data.objects.remove(o, do_unlink=True)

        for act in new_acts:
            if len(new_acts) == 1 and act.name.strip().lower() in GENERIC_ACTION_NAMES:
                act.name = inp.stem
            collected_actions.append(act)

    assert primary_arm is not None
    # Also include any actions already bound to primary_arm if importer reused existing action
    if primary_arm.animation_data and primary_arm.animation_data.action:
        if primary_arm.animation_data.action not in collected_actions:
            collected_actions.append(primary_arm.animation_data.action)

    removed_ik_bones: list[str] = []
    if strip_ik_bones:
        removed_ik_bones = strip_ik_bones_and_curves(primary_arm, collected_actions)

    fk_foot_check = rig_adapter.check_fk_foot_parenting(primary_arm)
    rig_profile = rig_adapter.detect_rig_profile(primary_arm)

    warnings: list[str] = []
    for side_k in ("left", "right"):
        if fk_foot_check.get(f"{side_k}_fk_ok") is False:
            warnings.append(
                f"{side_k.capitalize()} foot '{fk_foot_check.get(f'{side_k}_foot')}' is parented to "
                f"'{fk_foot_check.get(f'{side_k}_foot_parent')}' instead of '{fk_foot_check.get(f'{side_k}_expected_parent')}'."
            )

    # Ensure animation_data & NLA tracks for deterministic multi-clip glTF export
    if primary_arm.animation_data is None:
        primary_arm.animation_data_create()
    for tr in list(primary_arm.animation_data.nla_tracks):
        primary_arm.animation_data.nla_tracks.remove(tr)

    clips_report: list[dict[str, Any]] = []
    valid_bones = {b.name for b in primary_arm.data.bones}

    for act in collected_actions:
        orig_name = act.name
        if _should_loop(orig_name, loop_clips, loop_all) and not orig_name.endswith("_Loop"):
            act.name = f"{orig_name}_Loop"

        root_stats = strip_horizontal_root_motion(primary_arm, act) if strip_root_xy else None

        # Verify animated bone names against armature
        animated_bones: set[str] = set()
        missing_bones: set[str] = set()
        for _, fc in iter_action_fcurves(act):
            bname, _ = _parse_pose_bone_from_datapath(fc.data_path)
            if bname:
                animated_bones.add(bname)
                if bname not in valid_bones:
                    missing_bones.add(bname)

        if missing_bones:
            warnings.append(f"Clip '{act.name}' references {len(missing_bones)} bone(s) not on armature: {sorted(missing_bones)[:6]}")

        # Bind action to primary_arm slot and push to NLA track so glTF exports every clip cleanly
        primary_arm.animation_data.action = act
        if hasattr(act, "slots") and len(act.slots) > 0:
            primary_arm.animation_data.action_slot = act.slots[0]
        track = primary_arm.animation_data.nla_tracks.new()
        track.name = act.name
        f_start = int(round(float(act.frame_range[0])))
        strip = track.strips.new(act.name, f_start, act)
        strip.name = act.name
        if hasattr(strip, "action_slot") and hasattr(act, "slots") and len(act.slots) > 0:
            strip.action_slot = act.slots[0]
        primary_arm.animation_data.action = None

        f0, f1 = float(act.frame_range[0]), float(act.frame_range[1])
        clips_report.append({
            "original_name": orig_name,
            "name": act.name,
            "is_loop": act.name.endswith("_Loop"),
            "frame_start": round(f0, 2),
            "frame_end": round(f1, 2),
            "frame_count": round(max(f1 - f0, 0.0), 2),
            "animated_bone_count": len(animated_bones),
            "missing_bones": sorted(missing_bones),
            "root_motion": root_stats,
        })

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    # glTF 2.0 requires a skinned mesh referencing the armature so importers (Godot Skeleton3D & Blender)
    # reconstruct an actual Skeleton/Armature instead of plain Empty nodes.
    carrier_mesh = None
    if not kept_meshes:
        mesh_data = bpy.data.meshes.new("_AnimSkeletonCarrier")
        mesh_data.from_pydata([(0.0, 0.0, 0.0), (1e-5, 0.0, 0.0), (0.0, 1e-5, 0.0)], [], [(0, 1, 2)])
        mesh_data.update()
        carrier_mesh = bpy.data.objects.new("_AnimSkeletonCarrier", mesh_data)
        bpy.context.collection.objects.link(carrier_mesh)
        root_b = primary_arm.data.bones[0].name if len(primary_arm.data.bones) > 0 else "Root"
        vg = carrier_mesh.vertex_groups.new(name=root_b)
        vg.add([0, 1, 2], 1.0, "REPLACE")
        carrier_mesh.parent = primary_arm
        amod = carrier_mesh.modifiers.new(name="Armature", type="ARMATURE")
        amod.object = primary_arm

    bpy.ops.object.select_all(action="DESELECT")
    export_objs = [primary_arm] + (kept_meshes if kept_meshes else [carrier_mesh])
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = primary_arm

    bpy.ops.export_scene.gltf(
        filepath=str(output_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_skins=True,
        export_def_bones=False,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_optimize_animation_size=False,
        export_optimize_animation_keep_anim_armature=True,
    )

    if carrier_mesh is not None:
        bpy.data.objects.remove(carrier_mesh, do_unlink=True)

    report = {
        "ok": True,
        "output_glb": str(output_glb),
        "size_kb": round(output_glb.stat().st_size / 1024.0, 1) if output_glb.exists() else 0.0,
        "armature": primary_arm.name,
        "rig_profile": rig_profile,
        "bone_count": len(primary_arm.data.bones),
        "removed_ik_bones": removed_ik_bones,
        "fk_foot_check": fk_foot_check,
        "clip_count": len(clips_report),
        "clips": clips_report,
        "blend_path": str(save_blend) if save_blend else None,
        "warnings": warnings,
    }
    report_json = output_glb.with_name(f"{output_glb.stem}_report.json")
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_json"] = str(report_json)
    return report


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender 5.3.1 Godot AnimationLibrary sanitizer")
    parser.add_argument("--input", required=True, action="append", help="Input .fbx/.glb animation file (repeatable or comma-separated)")
    parser.add_argument("--output", required=True, help="Output AnimationLibrary .glb path")
    parser.add_argument("--loop-clips", default="", help="Comma-separated clip names/patterns to receive _Loop suffix (e.g. Idle,Walk,Run)")
    parser.add_argument("--loop-all", action="store_true", help="Append _Loop suffix to all clips")
    parser.add_argument("--keep-root-xy", action="store_true", help="Keep horizontal root/hips translation instead of enforcing In-Place")
    parser.add_argument("--keep-ik-bones", action="store_true", help="Keep orphan IK target/pole bones instead of stripping them")
    parser.add_argument("--keep-meshes", action="store_true", help="Include character meshes in output GLB (default exports pure skeleton AnimationLibrary)")
    parser.add_argument("--save-blend", help="Optional .blend output path")
    args = parser.parse_args(argv)

    expanded_inputs: list[Path] = []
    for raw in args.input:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            p = Path(item).resolve()
            if p.is_dir():
                for ext in ("*.glb", "*.gltf", "*.fbx"):
                    expanded_inputs.extend(sorted(p.glob(ext)))
            else:
                expanded_inputs.append(p)

    loop_list = [s.strip() for s in args.loop_clips.split(",") if s.strip()]
    res = run_anim_prep(
        input_paths=expanded_inputs,
        output_glb=Path(args.output).resolve(),
        loop_clips=loop_list,
        loop_all=args.loop_all,
        strip_root_xy=not args.keep_root_xy,
        strip_ik_bones=not args.keep_ik_bones,
        keep_meshes=args.keep_meshes,
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
    )
    print("ANIM_PREP_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
