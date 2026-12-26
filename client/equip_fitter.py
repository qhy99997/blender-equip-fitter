"""
Agent-native local Blender 5.3.1 atomic asset workstation CLI (`blender-equip-fitter`).

Subcommands:
  inspect    Non-destructive headless JSON asset inspector (meshes, UVs, textures, skinning, rig profile, bounds).
  build-ref  Parametric MPFB2 humanoid reference mannequin generator (gender, race, height, dual-layer eyes, templates).
  fit        Cross-rig equipment calibration, optional decimation/PBR tuning, armor rigging/splitting, wear-test.
  batch      Sequential runner for multiple fit jobs from a JSON manifest.
  bake          Cycles GPU/CPU high-to-low cage map baker (normal, albedo, roughness, metallic, ao) + optional GLB packing.
  render-qa     Decoupled multi-preset studio QA renderer (character_turnaround, face_closeup, gameplay_48deg, equip_wear_test, object_6view).
  smooth-sculpt Feature-preserving regional sculpt smoother, pedestal base slicer, and seamless 2-island UV prep.
  character-wrap Non-rigid landmark + feature-protected character topology wrapper (MPFB2 rig + dual-layer eyes + 2K/4K bake + seam harmonization).
  direct-rig     Preserve-likeness direct character rigger (UV-preserving decimate + seamless wrist 5-finger hand swap + 53-bone auto-rig, zero re-baking).
  hair-build     Layered volumetric V-arch Hair Cards, Scalp Under-Cap, 2K Strand Atlas & SpringBone physics rig builder.
  anim-prep     In-Place & pure-FK animation sanitizer exporting Godot AnimationLibrary-ready GLB + report JSON.
  rig-audit     Dynamic skinning, weight island, across-joint leakage, bilateral mirror, stress-pose & regression auditor.
  anim-audit    Frame-by-frame animation motion-curve auditor (foot slide, swing clearance, loop seam, pelvis bob, joint/skin jerk).
  params     Self-discovery JSON registry of all tunable subcommand parameters, defaults, and tuning hints.
  qa-brief   Generate an objective Visual QA prompt for an independent reviewer (equipment, character, animation, or rig_audit).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
BLENDER_DIR = ROOT_DIR / "blender"
ASSETS_DIR = ROOT_DIR / "assets"

SLOTS = [
    "weapon_1h",
    "weapon_2h",
    "staff",
    "shield",
    "helmet_closed",
    "helmet_open",
    "pauldron_l",
    "pauldron_pair",
    "back_prop",
    "prop",
    "monster",
    "armor_suit",
]

TIERS = ["common", "standard", "hero"]

RENDER_PRESETS = [
    "character_turnaround",
    "face_closeup",
    "gameplay_48deg",
    "equip_wear_test",
    "object_6view",
]


def find_blender(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which("blender")
    if found:
        return found
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Blender Foundation" / "Blender 5.3" / "blender.exe")
    candidates.extend([
        Path.home() / "AppData" / "Local" / "Programs" / "Blender Foundation" / "Blender 5.3" / "blender.exe",
        Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
    ])
    for cand in candidates:
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(
        "Blender 5.3 executable not found on PATH, %LOCALAPPDATA%\\Programs\\Blender Foundation\\Blender 5.3, or Program Files."
    )


def run_blender_script(
    blender_bin: str,
    script: Path,
    script_args: list[str],
    marker: str | None = None,
) -> dict[str, Any]:
    cmd = [blender_bin, "--background", "--python-exit-code", "1", "--python", str(script), "--", *script_args]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    out = proc.stdout
    if marker:
        for line in reversed(out.splitlines()):
            if line.startswith(marker):
                return json.loads(line[len(marker):])
        raise RuntimeError(
            f"Expected marker '{marker}' not found in Blender output.\nSTDOUT:\n{out[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    start = out.rfind("{")
    end = out.rfind("}")
    if start != -1 and end > start:
        return json.loads(out[start : end + 1])
    return {"ok": True, "stdout": out[-1000:]}


def cmd_inspect(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args = ["--input", str(cfg["input"])]
    if cfg.get("json_out"):
        args.extend(["--json-out", str(cfg["json_out"])])
    return run_blender_script(blender_bin, BLENDER_DIR / "inspect_asset.py", args, marker="INSPECT_RESULT_JSON:")


def cmd_build_ref(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--out-dir", str(cfg.get("out_dir", ASSETS_DIR)),
        "--out-name", str(cfg.get("out_name", "standard_humanoid_ref.glb")),
        "--gender", str(cfg.get("gender", "male")),
        "--race", str(cfg.get("race", "balanced")),
        "--material-mode", str(cfg.get("material_mode", "auto")),
    ]
    for key, flag in [
        ("height", "--height"),
        ("muscle", "--muscle"),
        ("weight", "--weight"),
        ("age", "--age"),
        ("cupsize", "--cupsize"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    if cfg.get("with_eyes"):
        args.append("--with-eyes")
    if cfg.get("no_templates"):
        args.append("--no-templates")
    return run_blender_script(blender_bin, BLENDER_DIR / "build_reference_mannequin.py", args, marker="BUILD_REF_JSON:")


def cmd_fit(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--slot", str(cfg["slot"]),
        "--tier", str(cfg.get("tier", "standard")),
        "--output", str(cfg["output"]),
        "--scale-mult", str(cfg.get("scale_mult", 1.0)),
        "--pbr-mode", str(cfg.get("pbr_mode", "keep")),
        "--roughness-mult", str(cfg.get("roughness_mult", 1.0)),
        "--metallic-mult", str(cfg.get("metallic_mult", 1.0)),
        "--albedo-val-mult", str(cfg.get("albedo_val_mult", 1.0)),
    ]
    for key, flag in [
        ("length", "--length"),
        ("grip_ratio", "--grip-ratio"),
        ("pivot_offset", "--pivot-offset"),
        ("rot_deg", "--rot-deg"),
        ("socket_rot_deg", "--socket-rot-deg"),
        ("socket_offset", "--socket-offset"),
        ("target_tris", "--target-tris"),
        ("mannequin", "--mannequin"),
        ("mannequin_spec", "--mannequin-spec"),
        ("body_mesh", "--body-mesh"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    for key, flag in [
        ("wear_test", "--wear-test"),
        ("split_parts", "--split-parts"),
        ("no_join_meshes", "--no-join-meshes"),
        ("neck_liner", "--neck-liner"),
        ("collapse_fingers", "--collapse-fingers"),
        ("preserve_seams", "--preserve-seams"),
        ("keep_quads", "--keep-quads"),
    ]:
        if cfg.get(key):
            args.append(flag)
    return run_blender_script(blender_bin, BLENDER_DIR / "fit_equipment.py", args, marker="FIT_RESULT_JSON:")


def cmd_bake(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--high", str(cfg["high"]),
        "--low", str(cfg["low"]),
        "--out-dir", str(cfg["out_dir"]),
        "--res", str(cfg.get("res", 2048)),
        "--cage-extrusion", str(cfg.get("cage_extrusion", 0.03)),
        "--max-ray-distance", str(cfg.get("max_ray_distance", 0.0)),
        "--margin", str(cfg.get("margin", 16)),
        "--samples", str(cfg.get("samples", 16)),
        "--maps", str(cfg.get("maps", "normal,albedo,roughness,metallic,ao")),
        "--device", str(cfg.get("device", "auto")),
    ]
    for key, flag in [
        ("prefix", "--prefix"),
        ("target_mesh", "--target-mesh"),
        ("cage_object", "--cage-object"),
        ("pack_glb", "--pack-glb"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    return run_blender_script(blender_bin, BLENDER_DIR / "bake_maps.py", args, marker="BAKE_RESULT_JSON:")


def cmd_character_wrap(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--output", str(cfg["output"]),
        "--gender", str(cfg.get("gender", "male")),
        "--race", str(cfg.get("race", "asian")),
        "--head-max-disp", str(cfg.get("head_max_disp", 0.006)),
        "--body-max-disp", str(cfg.get("body_max_disp", 0.014)),
        "--mask-back-hair", str(cfg.get("mask_back_hair", "auto")),
        "--bake-res", str(cfg.get("bake_res", 2048)),
        "--bake-samples", str(cfg.get("bake_samples", 16)),
        "--bake-device", str(cfg.get("bake_device", "auto")),
        "--head-cage-extrusion", str(cfg.get("head_cage_extrusion", 0.028)),
        "--body-cage-extrusion", str(cfg.get("body_cage_extrusion", 0.040)),
    ]
    for key, flag in [
        ("out_dir", "--out-dir"),
        ("head_source", "--head-source"),
        ("body_source", "--body-source"),
        ("height", "--height"),
        ("muscle", "--muscle"),
        ("weight", "--weight"),
        ("age", "--age"),
        ("cupsize", "--cupsize"),
        ("finalize_blend", "--finalize-blend"),
        ("head_maps_dir", "--head-maps-dir"),
        ("body_maps_dir", "--body-maps-dir"),
        ("head_prefix", "--head-prefix"),
        ("body_prefix", "--body-prefix"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    for key, flag in [
        ("no_eyes", "--no-eyes"),
        ("no_harmonize_neck", "--no-harmonize-neck"),
        ("skip_bake", "--skip-bake"),
    ]:
        if cfg.get(key):
            args.append(flag)
    return run_blender_script(blender_bin, BLENDER_DIR / "character_wrap.py", args, marker="CHARACTER_WRAP_RESULT_JSON:")


def cmd_direct_rig(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--output", str(cfg["output"]),
        "--gender", str(cfg.get("gender", "male")),
        "--race", str(cfg.get("race", "asian")),
        "--target-tris", str(cfg.get("target_tris", 45000)),
    ]
    if cfg.get("height") is not None:
        args.extend(["--height", str(cfg["height"])])
    if cfg.get("no_swap_hands"):
        args.append("--no-swap-hands")
    if cfg.get("save_blend"):
        args.extend(["--save-blend", str(cfg["save_blend"])])
    return run_blender_script(blender_bin, BLENDER_DIR / "direct_rig.py", args, marker="DIRECT_RIG_RESULT_JSON:")


def cmd_hair_build(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--hair-shell", str(cfg["hair_shell"]),
        "--character", str(cfg["character"]),
        "--output", str(cfg["output"]),
        "--style", str(cfg.get("style", "auto")),
        "--color", str(cfg.get("color", "#221C19")),
        "--atlas-res", str(cfg.get("atlas_res", 2048)),
        "--scale-mult", str(cfg.get("scale_mult", 1.03)),
        "--alpha-threshold", str(cfg.get("alpha_threshold", 0.35)),
        "--seed", str(cfg.get("seed", 42)),
    ]
    for key, flag in [
        ("out_dir", "--out-dir"),
        ("merged_output", "--merged-output"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    return run_blender_script(blender_bin, BLENDER_DIR / "hair_build.py", args, marker="HAIR_BUILD_RESULT_JSON:")


def cmd_render_qa(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--out", str(cfg["out"]),
        "--preset", str(cfg.get("preset", "character_turnaround")),
        "--res", str(cfg.get("res", 1024)),
        "--engine", str(cfg.get("engine", "eevee")),
        "--samples", str(cfg.get("samples", 32)),
        "--hdri-strength", str(cfg.get("hdri_strength", 1.0)),
        "--hdri-rot-z", str(cfg.get("hdri_rot_z", 0.0)),
    ]
    for key, flag in [
        ("hdri", "--hdri"),
        ("mannequin_spec", "--mannequin-spec"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    return run_blender_script(blender_bin, BLENDER_DIR / "render_qa.py", args, marker="RENDER_QA_RESULT_JSON:")


def cmd_anim_prep(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    inputs = cfg["input"] if isinstance(cfg["input"], list) else [cfg["input"]]
    args: list[str] = []
    for item in inputs:
        args.extend(["--input", str(item)])
    args.extend(["--output", str(cfg["output"])])
    if cfg.get("loop_clips"):
        args.extend(["--loop-clips", str(cfg["loop_clips"])])
    for key, flag in [
        ("loop_all", "--loop-all"),
        ("keep_root_xy", "--keep-root-xy"),
        ("keep_ik_bones", "--keep-ik-bones"),
        ("keep_meshes", "--keep-meshes"),
    ]:
        if cfg.get(key):
            args.append(flag)
    if cfg.get("save_blend"):
        args.extend(["--save-blend", str(cfg["save_blend"])])
    return run_blender_script(blender_bin, BLENDER_DIR / "anim_prep.py", args, marker="ANIM_PREP_RESULT_JSON:")


def cmd_rig_audit(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--checks", str(cfg.get("checks", "all")),
        "--preset", str(cfg.get("preset", "auto")),
        f"--facing={cfg.get('facing', '-y')}",
        "--radius-mm", str(cfg.get("radius_mm", 90.0)),
        "--min-weight", str(cfg.get("min_weight", 0.03)),
        "--min-mm", str(cfg.get("min_mm", 1.5)),
        "--pair-mm", str(cfg.get("pair_mm", 3.0)),
        "--top", str(cfg.get("top", 8)),
        "--shots", str(cfg.get("shots", 0)),
        "--shot-res", str(cfg.get("shot_res", 420)),
        "--shot-size-mm", str(cfg.get("shot_size_mm", 180.0)),
    ]
    for key, flag in [
        ("out_dir", "--out-dir"),
        ("json_out", "--json-out"),
        ("mesh", "--mesh"),
        ("armature", "--armature"),
        ("action", "--action"),
        ("frames", "--frames"),
        ("sweep", "--sweep"),
        ("only", "--only"),
        ("skip", "--skip"),
        ("focus_bone", "--focus-bone"),
        ("expect", "--expect"),
        ("signals", "--signals"),
        ("show", "--show"),
        ("dump", "--dump"),
        ("against", "--against"),
        ("intend", "--intend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    if cfg.get("fast_preset"):
        args.append("--fast-preset")
    for item in cfg.get("drop_weight") or []:
        args.extend(["--drop-weight", str(item)])
    for item in cfg.get("threshold") or []:
        args.extend(["--threshold", str(item)])
    return run_blender_script(blender_bin, BLENDER_DIR / "rig_audit.py", args, marker="RIG_AUDIT_RESULT_JSON:")


def cmd_anim_audit(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--contact-mm", str(cfg.get("contact_mm", 12.0)),
        "--dip-mm", str(cfg.get("dip_mm", 2.0)),
        "--top", str(cfg.get("top", 5)),
    ]
    for key, flag in [
        ("out_dir", "--out-dir"),
        ("json_out", "--json-out"),
        ("armature", "--armature"),
        ("mesh", "--mesh"),
        ("action", "--action"),
        ("frames", "--frames"),
        ("parts", "--parts"),
        ("only", "--only"),
        ("skip", "--skip"),
        ("ground_mm", "--ground-mm"),
        ("against", "--against"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    if cfg.get("no_plots"):
        args.append("--no-plots")
    return run_blender_script(blender_bin, BLENDER_DIR / "anim_audit.py", args, marker="ANIM_AUDIT_RESULT_JSON:")


def cmd_smooth_sculpt(blender_bin: str, cfg: dict[str, Any]) -> dict[str, Any]:
    args: list[str] = [
        "--input", str(cfg["input"]),
        "--output", str(cfg["output"]),
        "--mode", str(cfg.get("mode", "head_bust")),
        "--voxel-rel", str(cfg.get("voxel_rel", 0.0063)),
        "--front-axis", str(cfg.get("front_axis", "auto")),
        "--min-smooth-weight", str(cfg.get("min_smooth_weight", 0.03)),
        "--smooth-factor", str(cfg.get("smooth_factor", 0.5)),
        "--corrective-factor", str(cfg.get("corrective_factor", 0.85)),
        "--finish-iters", str(cfg.get("finish_iters", 2)),
        "--finish-factor", str(cfg.get("finish_factor", 0.35)),
        "--target-tris", str(cfg.get("target_tris", 0)),
        "--uv-mode", str(cfg.get("uv_mode", "auto")),
        "--uv-method", str(cfg.get("uv_method", "CONFORMAL")),
        "--uv-margin", str(cfg.get("uv_margin", 0.02)),
        "--material-mode", str(cfg.get("material_mode", "neutral_white")),
    ]
    for key, flag in [
        ("bottom_slice_frac", "--bottom-slice-frac"),
        ("voxel_size", "--voxel-size"),
        ("smooth_iters", "--smooth-iters"),
        ("corrective_iters", "--corrective-iters"),
        ("save_blend", "--save-blend"),
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    for key, flag in [
        ("no_protect_face", "--no-protect-face"),
        ("no_protect_ears", "--no-protect-ears"),
    ]:
        if cfg.get(key):
            args.append(flag)
    return run_blender_script(blender_bin, BLENDER_DIR / "smooth_sculpt.py", args, marker="SMOOTH_SCULPT_RESULT_JSON:")


def get_params_registry() -> dict[str, Any]:
    """Structured self-discovery metadata for all tunable blender-equip-fitter parameters."""
    return {
        "tool": "blender-equip-fitter",
        "supported_rig_profiles": [
            "godot_humanoid",
            "mpfb_game_engine",
            "cc4_cc5",
            "ue_mannequin",
            "mixamo",
            "rigify",
        ],
        "subcommands": {
            "inspect": {
                "purpose": "Non-destructive headless JSON inspection of meshes, UVs, textures, skinning, rig profile, and bounds.",
                "params": [
                    {"name": "--input", "default": None, "range_or_choices": ".glb|.gltf|.fbx|.obj|.blend", "when_to_tune": "Always run first on unknown assets to check rig_profile, height_m, foot_sole_z_m, and orphan IK bones."},
                    {"name": "--json-out", "default": None, "range_or_choices": "path", "when_to_tune": "Persist JSON report for downstream scripts or QA."},
                ],
            },
            "build-ref": {
                "purpose": "Generate parametric MPFB2 humanoid reference mannequin and optional armor templates.",
                "params": [
                    {"name": "--gender", "default": "male", "range_or_choices": ["male", "female"], "when_to_tune": "Select male or female anatomical proportions."},
                    {"name": "--race", "default": "balanced", "range_or_choices": ["asian", "caucasian", "african", "balanced"], "when_to_tune": "Set facial/body ethnicity macro weights."},
                    {"name": "--height", "default": "1.82 (male) / 1.68 (female)", "range_or_choices": "1.30..2.30 (meters)", "when_to_tune": "Match exact character target height."},
                    {"name": "--muscle", "default": "0.72 (male) / 0.34 (female)", "range_or_choices": "0.0..1.0", "when_to_tune": "Adjust athletic vs slender build."},
                    {"name": "--weight", "default": "0.48 (male) / 0.40 (female)", "range_or_choices": "0.0..1.0", "when_to_tune": "Adjust body mass."},
                    {"name": "--with-eyes", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Add dual-layer realistic sclera/iris + glossy cornea eyeballs rigged to LeftEye/RightEye."},
                    {"name": "--material-mode", "default": "auto", "range_or_choices": ["auto", "studio_clay", "natural_skin"], "when_to_tune": "auto uses natural_skin with --with-eyes and studio_clay otherwise."},
                    {"name": "--no-templates", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Skip rebuilding armor_light/medium/heavy_template.glb for fast character base generation."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Hand off rigged base mesh to Blender GUI."},
                ],
            },
            "fit": {
                "purpose": "Calibrate equipment scale/pivot/PBR, rig full-body armor across any skeleton, and optionally render wear-tests.",
                "params": [
                    {"name": "--slot", "default": None, "range_or_choices": SLOTS, "when_to_tune": "Select bone socket and pivot strategy."},
                    {"name": "--target-tris", "default": "tier default", "range_or_choices": "int >= 0 (0 disables decimation)", "when_to_tune": "Set 0 to preserve full topology; override freely per asset budget."},
                    {"name": "--preserve-seams", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Enable when decimation stretches UV islands or distorts texture seams."},
                    {"name": "--keep-quads", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Keep quad topology when decimating instead of triangulating."},
                    {"name": "--no-join-meshes", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Preserve separate submeshes (Head/Eyes/Hair/Body) instead of merging into one mesh."},
                    {"name": "--mannequin", "default": "assets/standard_humanoid_ref.glb", "range_or_choices": "path.glb", "when_to_tune": "Target any Godot, MPFB2, CC4, UE, Mixamo, or Rigify character rig."},
                    {"name": "--body-mesh", "default": "auto-detect", "range_or_choices": "mesh name", "when_to_tune": "Explicitly pick donor body mesh when custom mannequin has ambiguous mesh names."},
                    {"name": "--neck-liner", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Enable only for enclosed heavy gorget armor that hides Body and needs an inner neck fill."},
                    {"name": "--collapse-fingers", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Enable on fused single-mesh gauntlets to prevent webbed finger tearing during fist curl."},
                    {"name": "--split-parts", "default": False, "range_or_choices": "bool flag", "when_to_tune": "For armor_suit: export 4 mix-and-match skinned GLBs (chest, gloves, legs, boots)."},
                    {"name": "--pbr-mode", "default": "keep", "range_or_choices": ["keep", "dark_fantasy"], "when_to_tune": "dark_fantasy boosts metallic (>0.35 only) & deepens albedo/roughness contrast."},
                    {"name": "--rot-deg / --pivot-offset / --length / --scale-mult / --grip-ratio", "default": "slot default", "range_or_choices": "floats", "when_to_tune": "Fix orientation, grip centering, or physical scale flagged during Visual QA."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Save fitted scene for manual adjustment in Blender GUI."},
                ],
            },
            "bake": {
                "purpose": "Cycles GPU/CPU high-to-low cage map baker with optional skinned GLB packing.",
                "params": [
                    {"name": "--res", "default": 2048, "range_or_choices": [1024, 2048, 4096], "when_to_tune": "Use 1024 for small props, 2048 standard, 4096 hero faces/armor."},
                    {"name": "--device", "default": "auto", "range_or_choices": ["auto", "gpu", "cpu"], "when_to_tune": "auto prefers OPTIX/CUDA GPU when available (e.g. Colab L4) and falls back cleanly to CPU."},
                    {"name": "--target-mesh", "default": None, "range_or_choices": "mesh name", "when_to_tune": "Bake a single submesh (e.g. Head or Body) inside a multi-submesh target."},
                    {"name": "--cage-extrusion", "default": 0.03, "range_or_choices": "0.005..0.15 (meters)", "when_to_tune": "Decrease (0.008-0.015) around fingers/eyelids to prevent cross-projection; increase if high-poly pokes outside low-poly."},
                    {"name": "--maps", "default": "normal,albedo,roughness,metallic,ao", "range_or_choices": "subset of normal,albedo,roughness,metallic,ao", "when_to_tune": "Select required bake passes."},
                    {"name": "--samples", "default": 16, "range_or_choices": "4..128", "when_to_tune": "Increase to 32-64 for cleaner AO gradients."},
                    {"name": "--pack-glb", "default": None, "range_or_choices": "path.glb", "when_to_tune": "Bind baked maps + packed ORM onto low-poly mesh while preserving armature & skin weights."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Inspect cage/ray alignment in Blender GUI."},
                ],
            },
            "character-wrap": {
                "purpose": "Wrap a clean rigged MPFB2 humanoid onto high-detail AI bald-head & full-body sculpts with eyelid/lip/hand/foot protection, re-seated dual-layer eyes, dedicated Head/Body UVs, and optional 2K/4K Cycles bake + neck/back-hair harmonization.",
                "params": [
                    {"name": "--head-source / --body-source", "default": None, "range_or_choices": ".glb|.obj|.blend", "when_to_tune": "Provide smoothed bald head sculpt and/or full-body sculpt."},
                    {"name": "--gender / --race / --height", "default": "male / asian / 1.82 (1.68 female)", "range_or_choices": "gender/race/meters", "when_to_tune": "Match target protagonist proportions before wrapping."},
                    {"name": "--head-max-disp / --body-max-disp", "default": "0.006 / 0.014 (m)", "range_or_choices": "0.004..0.04", "when_to_tune": "Clamp per-vertex micro-projection displacement to prevent spikes or tearing."},
                    {"name": "--mask-back-hair", "default": "auto", "range_or_choices": ["auto", "on", "off"], "when_to_tune": "Protects upper back geometry & cleans dark hair projection when body source has long hair (auto=on for female)."},
                    {"name": "--bake-res / --bake-device / --skip-bake", "default": "2048 / auto / False", "range_or_choices": "1024|2048|4096, auto|gpu|cpu", "when_to_tune": "Use --skip-bake + --save-blend on low-spec laptops, bake 4K on GPU, then run --finalize-blend."},
                    {"name": "--finalize-blend / --head-maps-dir / --body-maps-dir", "default": None, "range_or_choices": "paths", "when_to_tune": "Harmonize neck seams, clean back hair, bind external baked maps, and export final rigged GLB."},
                ],
            },
            "direct-rig": {
                "purpose": "Rig a high-quality AI character mesh directly while preserving 100% of original face, hair, body, and PBR textures (zero re-baking), with optional seamless wrist 5-finger hand swap and 53-bone Godot humanoid skeleton.",
                "params": [
                    {"name": "--input", "default": None, "range_or_choices": ".glb|.fbx|.obj|.blend", "when_to_tune": "High-quality Colab/AI full-body character sculpt with original PBR textures."},
                    {"name": "--gender / --race / --height", "default": "male / asian / 1.82 (1.68 female)", "range_or_choices": "gender/race/meters", "when_to_tune": "Target character height and donor 5-finger hand proportions."},
                    {"name": "--target-tris", "default": 45000, "range_or_choices": "int >= 0 (0 disables)", "when_to_tune": "UV/seam-preserving decimation target for real-time game budgets."},
                    {"name": "--no-swap-hands", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Set if source mesh already has clean separated 5 fingers."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Inspect skeleton, wrist bridge, and skin weights in Blender GUI."},
                ],
            },
            "hair-build": {
                "purpose": "Convert a watertight 3D clay hair guide shell + target rigged character into layered V-arch Hair Cards, Scalp Under-Cap, 2K 5-strip PBR Hair Strand Atlas, and SpringBone physics chains.",
                "params": [
                    {"name": "--hair-shell", "default": None, "range_or_choices": ".glb|.obj|.blend", "when_to_tune": "Watertight clay hair guide shell (mounted on light-grey mannequin proxy or standalone hair volume)."},
                    {"name": "--character", "default": None, "range_or_choices": ".glb|.blend", "when_to_tune": "Target rigged hero character containing Armature, Head, and optional Body mesh."},
                    {"name": "--style", "default": "auto", "range_or_choices": ["auto", "short_layered", "long_halfup"], "when_to_tune": "auto infers long vs short from shell drop below neck; set explicitly to force curtain bangs or half-up flow."},
                    {"name": "--color", "default": "#221C19", "range_or_choices": "hex RGB", "when_to_tune": "Base sRGB hair tint for both Scalp Under-Cap and 5-strip PBR Hair Strand Atlas."},
                    {"name": "--atlas-res", "default": 2048, "range_or_choices": [1024, 2048], "when_to_tune": "Procedural 5-strip Hair Strand Atlas resolution (2048 for hero characters)."},
                    {"name": "--scale-mult", "default": 1.03, "range_or_choices": "0.95..1.15", "when_to_tune": "Adjust overall hair volume shell fit relative to the hero cranium."},
                    {"name": "--alpha-threshold", "default": 0.35, "range_or_choices": "0.15..0.60", "when_to_tune": "Alpha mask cutoff for glTF MASK / Godot Alpha Hash; lower for softer wisps, raise for crisper clump silhouettes."},
                    {"name": "--merged-output", "default": None, "range_or_choices": "path.glb", "when_to_tune": "Export combined Character + Hair GLB alongside standalone Hair GLB for direct QA rendering."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Hand off Hair_Cards, Hair_ScalpCap, guide shell, and SpringBone chains to Blender GUI."},
                ],
            },
            "render-qa": {
                "purpose": "Decoupled multi-preset studio QA renderer with procedural multi-reflector dome or real HDRI.",
                "params": [
                    {"name": "--preset", "default": "character_turnaround", "range_or_choices": RENDER_PRESETS, "when_to_tune": "Use face_closeup for head/eyes, character_turnaround for full body, gameplay_48deg for top-down readability, object_6view for props."},
                    {"name": "--res", "default": 1024, "range_or_choices": [1024, 2048], "when_to_tune": "Use 2048 (1024px per panel) for facial pores, eyes, and fine PBR inspection."},
                    {"name": "--engine", "default": "eevee", "range_or_choices": ["eevee", "cycles"], "when_to_tune": "eevee for fast turnaround; cycles for ground-truth cornea/metal reflections."},
                    {"name": "--hdri", "default": None, "range_or_choices": "path.hdr|path.exr", "when_to_tune": "Match target game engine lighting environment."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Inspect lighting and cameras in Blender GUI."},
                ],
            },
            "smooth-sculpt": {
                "purpose": "Eliminate coarse voxel faceting on AI high-poly sculpts via pedestal slicing, uniform voxel remesh, regional feature-preserving smoothing, and clean 2-island UV unwrap.",
                "params": [
                    {"name": "--mode", "default": "head_bust", "range_or_choices": ["head_bust", "organic"], "when_to_tune": "Use head_bust for bald heads/busts (protects eyes/nose/lips/ears + 2-island UV); organic for bodies/props."},
                    {"name": "--bottom-slice-frac", "default": "0.11 (head_bust) / 0.0 (organic)", "range_or_choices": "0.0..0.49", "when_to_tune": "Slice flat at 0.10-0.12 to eliminate wafer-thin collarbone edges that cause voxel pinholes; set 0.0 to disable."},
                    {"name": "--voxel-rel", "default": 0.0063, "range_or_choices": "0.003..0.02 (or override --voxel-size)", "when_to_tune": "Scale-invariant voxel resolution (~80k uniform quads at 0.0063); pass --voxel-size 0 to skip remeshing."},
                    {"name": "--smooth-iters / --corrective-iters / --finish-iters", "default": "50 / 30 / 2 (head_bust)", "range_or_choices": "ints >= 0", "when_to_tune": "Increase smooth/corrective iterations if coarse 32^3 cranial/cheek facets remain; lower if fine contours soften."},
                    {"name": "--no-protect-face / --no-protect-ears", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Keep face & ear protection ON for character heads to preserve sharp eyelids, nostrils, lips, and ear helices."},
                    {"name": "--uv-mode", "default": "auto (head_2island / smart)", "range_or_choices": ["auto", "head_2island", "smart", "keep", "none"], "when_to_tune": "head_2island produces 1 continuous head/face island (single back midline seam) + 1 flat bottom cap island for seamless UltraTex re-texturing."},
                    {"name": "--material-mode", "default": "neutral_white", "range_or_choices": ["neutral_white", "clay", "keep"], "when_to_tune": "neutral_white avoids darkening UltraTex projection; clay is ready for direct 3D lighting QA."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Inspect SmoothMask weights, seams, and UVs in Blender GUI."},
                ],
            },
            "anim-prep": {
                "purpose": "Sanitize animation FBX/GLB clips into In-Place, pure-FK Godot AnimationLibrary GLB.",
                "params": [
                    {"name": "--input", "default": None, "range_or_choices": "one or more .fbx/.glb files or directory", "when_to_tune": "Combine multiple clips into one AnimationLibrary."},
                    {"name": "--loop-clips", "default": "", "range_or_choices": "comma-separated clip patterns (e.g. Idle,Walk,Run)", "when_to_tune": "Auto-append `_Loop` suffix for Godot loop import."},
                    {"name": "--keep-root-xy", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Default strips horizontal Root/Hips XY drift while preserving vertical bob; pass this only for root-motion clips."},
                    {"name": "--keep-ik-bones", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Default strips orphan IK target/pole bones for clean FK retargeting."},
                    {"name": "--save-blend", "default": None, "range_or_choices": "path.blend", "when_to_tune": "Inspect cleaned FCurves/NLA tracks in Blender GUI."},
                ],
            },
            "rig-audit": {
                "purpose": "Non-destructive dynamic skinning, stray weight island, across-joint leakage, bilateral mirror symmetry, anatomical stress-pose, and regression diff auditor.",
                "params": [
                    {"name": "--input", "default": None, "range_or_choices": ".glb|.gltf|.fbx|.obj|.blend", "when_to_tune": "Run after direct-rig, character-wrap, or armor_suit fitting to catch dynamic deformation & weight defects."},
                    {"name": "--checks", "default": "all", "range_or_choices": "all | subset of islands,weights,mirror,scan,diff", "when_to_tune": "Use islands,weights for fast static weight triage; use all (or scan,mirror) for full dynamic verification."},
                    {"name": "--preset", "default": "auto", "range_or_choices": "auto | shoulder[:bone] | hip[:thigh,calf] | none", "when_to_tune": "auto resolves LeftUpperArm + LeftUpperLeg/LeftLowerLeg via RigAdapter across all supported skeletons."},
                    {"name": "--fast-preset", "default": False, "range_or_choices": "bool flag", "when_to_tune": "Evaluate neutral twist only (3x faster) during quick iterations; omit for full twisted stress poses."},
                    {"name": "--focus-bone / --expect / --radius-mm", "default": "None / None / 90.0", "range_or_choices": "canonical or exact bone name", "when_to_tune": "Deep per-bone pull decomposition around a suspected joint (pair with --sweep or --action)."},
                    {"name": "--drop-weight", "default": [], "range_or_choices": "bone_regex[@ref_bone:start_mm[:end_mm]] (repeatable)", "when_to_tune": "In-memory weight ablation to falsify whether a specific bone causes a pinch or collapse before editing weights."},
                    {"name": "--shots / --out-dir", "default": "0 / None", "range_or_choices": "int >= 0 / dir path", "when_to_tune": "Set --shots 6 --out-dir <DIR> to render clay+wire+rest hotspot sheets (spots_p*.png / mirror_p*.png) for independent visual QA."},
                    {"name": "--dump / --against / --intend", "default": "None", "range_or_choices": "path.npz / path.npz / bone regex", "when_to_tune": "Save a baseline dump before weight edits, then diff after edits to confirm zero unplanned regressions outside --intend."},
                ],
            },
            "anim-audit": {
                "purpose": "Frame-by-frame motion-curve auditor detecting foot slide, swing clearance, loop seam mismatch, pelvis bob, frozen holds, and joint/skin jerk (works on both skinned rigs and skeleton-only anim-prep GLBs).",
                "params": [
                    {"name": "--input", "default": None, "range_or_choices": ".glb|.gltf|.fbx|.blend", "when_to_tune": "Run right after anim-prep or on raw locomotion/combat clips to verify loop seams, foot contact, and snaps."},
                    {"name": "--action", "default": None, "range_or_choices": "clip name or substring", "when_to_tune": "Omit to audit every Action/NLA clip in the file; set to focus on a single clip."},
                    {"name": "--out-dir", "default": None, "range_or_choices": "dir path", "when_to_tune": "Outputs motion_<clip>.png curve plots, motion_<clip>.csv tables, and anim_audit_report.json."},
                    {"name": "--ground-mm / --contact-mm", "default": "auto / 12.0", "range_or_choices": "float (mm)", "when_to_tune": "Set --ground-mm 0 for Z=0 grounded assets if feet never touch the floor during a jump/flight clip."},
                    {"name": "--against", "default": None, "range_or_choices": "prior anim_audit_report.json", "when_to_tune": "Side-by-side metric comparison before/after animation cleanup to catch regressions."},
                ],
            },
        },
    }


def cmd_qa_brief(
    image_path: str,
    template: str = "equipment",
    meta_json: str | None = None,
    concept: str | None = None,
    criteria: str | None = None,
) -> str:
    meta_str = ""
    if meta_json and Path(meta_json).exists():
        m = json.loads(Path(meta_json).read_text(encoding="utf-8"))
        summary_keys = [
            k for k in (
                "slot", "bone", "rig_profile", "height_m", "mannequin_height_m", "final_tris",
                "extents_gltf_xyz_m", "grip_diameter_cm", "hide_submeshes", "clip_count", "warnings",
            )
            if k in m and m[k] is not None
        ]
        summary = ", ".join(f"{k}={m[k]}" for k in summary_keys)
        if summary:
            meta_str = f"\nAsset metadata: {summary}.\n"

    concept_line = f"1. Reference concept art: `{concept}`\n2. " if concept else "1. "
    extra_criteria = f"\nAdditional project criteria: {criteria}\n" if criteria else ""

    if template == "character":
        return (
            "You are a brand-new, independent 3D Character Visual QA Reviewer with NO prior context.\n"
            "Inspect the image(s) using `read_file` with `MediaResolution: high`:\n"
            f"{concept_line}Character QA render sheet (`{image_path}`)\n"
            f"{meta_str}{extra_criteria}\n"
            "Evaluate strictly and objectively:\n"
            "1. **Anatomy & Proportions**: Check silhouette balance, head-to-body ratio, limb lengths, joint placement, and stance grounding.\n"
            "2. **Face & Eye Alignment**: Inspect facial planes, symmetry, eyelids, cornea specular catch-lights, and check for eyeball gaps/protrusion or texture distortion.\n"
            "3. **Surface & PBR Readability**: Check shading smoothness, normal/roughness response, seams, and silhouette readability across turnaround and gameplay angles.\n"
            "4. **Verdict**: `PASS`, `PASS WITH NOTES`, or `FAIL`, plus exact CLI parameters to tune (`build-ref`, `bake`, or `render-qa`)."
        )
    if template == "rig_audit":
        return (
            "You are a brand-new, independent 3D Character Rigging & Deformation QA Reviewer with NO prior context.\n"
            "Inspect the contact sheet(s) using `read_file` with `MediaResolution: high`:\n"
            f"{concept_line}Rig audit hotspot / mirror contact sheet (`{image_path}`)\n"
            "   - Scan sheets (`spots_p*.png`): Left = posed clay, Middle = oblique wireframe, Right = rest pose (red ring marks hotspot).\n"
            "   - Mirror sheets (`mirror_p*.png`): Left = this side, Right = opposite side mirrored & flipped for direct comparison.\n"
            f"{meta_str}{extra_criteria}\n"
            "Evaluate strictly and objectively:\n"
            "1. **Natural Form Over Zero-Intersection**: Accept normal skin/cloth contact in tight joint creases; fail unnatural gaps, pinched/collapsed volume, candy-wrapper twisting, or jagged spikes.\n"
            "2. **True Defect vs Normal Crease**: Distinguish real skinning bugs (stray weight pulls, stretched edges, broken symmetry) from expected bending creases.\n"
            "3. **Severity at Target Camera Distance**: Flag which numbered hotspots visibly break silhouette or animation readability vs harmless micro-artifacts.\n"
            "4. **Verdict**: `PASS`, `PASS WITH NOTES`, or `FAIL`, listing the exact numbered hotspots that require weight/rig fixes."
        )
    if template == "animation":
        return (
            "You are a brand-new, independent 3D Character Animation QA Reviewer with NO prior context.\n"
            "Inspect the image(s) and report metadata using `read_file`:\n"
            f"{concept_line}Animation QA render / motion curve sheet (`{image_path}`)\n"
            f"{meta_str}{extra_criteria}\n"
            "Evaluate strictly and objectively:\n"
            "1. **In-Place Grounding & Foot Contact**: Confirm no unintended horizontal root sliding or foot skate during stance phases while retaining natural vertical pelvis bob and swing clearance.\n"
            "2. **Loop Seam & Curve Continuity**: For `_Loop` clips, verify smooth start/end transition without snaps, dead frozen holds, or sharp joint-jerk spikes.\n"
            "3. **Joint Deformation & Skinning**: Check shoulders, elbows, wrists, hips, knees, and ankles for pinching, twisting, or mesh tearing (fix underlying rig defects in the rig, not by masking in animation).\n"
            "4. **Clip & Rig Hygiene**: Verify pure-FK foot hierarchy, absence of orphan IK bones, and `_Loop` suffix consistency for looping clips.\n"
            "5. **Verdict**: `PASS`, `PASS WITH NOTES`, or `FAIL`, plus concrete fixes (`anim-prep` flags, curve cleanup, or `rig-audit` weight fixes)."
        )
    # Default: equipment template (clean, agnostic to target character height & art direction)
    return (
        "You are a brand-new, independent 3D Equipment Fit & Visual QA Reviewer with NO prior context.\n"
        "Inspect the image(s) using `read_file` with `MediaResolution: high`:\n"
        f"{concept_line}Equipment wear-test render (`{image_path}`):\n"
        "   - Top-Left: Top-Down 48deg Gameplay View (Idle pose)\n"
        "   - Top-Right: Top-Down 48deg Gameplay View (Action / Attack pose)\n"
        "   - Bottom-Left: Front Close-Up on socket/grip\n"
        "   - Bottom-Right: Side Close-Up on socket/grip\n"
        f"{meta_str}{extra_criteria}\n"
        "Evaluate strictly and objectively:\n"
        "1. **Socket & Grip Alignment**: Is the handle/grip centered in the hand (not floating, not grabbing the blade, not twisted)? Or for helmet/shield/pauldron/armor, is it seated cleanly on the target anatomy?\n"
        "2. **Proportion vs Target Character**: Does equipment length, width, and thickness fit the target mannequin naturally without looking undersized or overly bulky?\n"
        "3. **Multi-Pose Clearance & Skinning**: In BOTH Idle and Action poses, check for severe clipping into torso, head, limbs, or ground, and check joint deformation.\n"
        "4. **Silhouette & PBR Material Separation**: Under studio lighting, do silhouette details read cleanly at gameplay distance and do metallic/dielectric materials separate cleanly?\n"
        "5. **Verdict**: `PASS`, `PASS WITH NOTES`, or `FAIL`, plus exact numeric tuning knobs to fix any issue (`--rot-deg`, `--socket-rot-deg`, `--pivot-offset`, `--length`, `--scale-mult`, `--grip-ratio`)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blender 5.3.1 atomic 3D asset workstation CLI")
    parser.add_argument("--blender", help="Explicit path to blender.exe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # inspect
    p_ins = sub.add_parser("inspect", help="Non-destructive headless JSON inspection of a 3D asset")
    p_ins.add_argument("--input", required=True)
    p_ins.add_argument("--json-out", help="Optional path to write JSON report")

    # build-ref
    p_ref = sub.add_parser("build-ref", help="Build parametric MPFB2 humanoid reference mannequin + optional armor templates")
    p_ref.add_argument("--out-dir", default=str(ASSETS_DIR))
    p_ref.add_argument("--out-name", default="standard_humanoid_ref.glb")
    p_ref.add_argument("--gender", choices=["male", "female"], default="male")
    p_ref.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="balanced")
    p_ref.add_argument("--height", type=float)
    p_ref.add_argument("--muscle", type=float)
    p_ref.add_argument("--weight", type=float)
    p_ref.add_argument("--age", type=float)
    p_ref.add_argument("--cupsize", type=float)
    p_ref.add_argument("--with-eyes", action="store_true")
    p_ref.add_argument("--material-mode", choices=["auto", "studio_clay", "natural_skin"], default="auto")
    p_ref.add_argument("--no-templates", action="store_true")
    p_ref.add_argument("--save-blend")

    # fit
    p_fit = sub.add_parser("fit", help="Standardize an equipment .glb across any skeleton and optionally run wear-test")
    p_fit.add_argument("--input", required=True)
    p_fit.add_argument("--slot", required=True, choices=SLOTS)
    p_fit.add_argument("--tier", choices=TIERS, default="standard")
    p_fit.add_argument("--output", required=True)
    p_fit.add_argument("--length", type=float)
    p_fit.add_argument("--scale-mult", type=float, default=1.0)
    p_fit.add_argument("--grip-ratio", type=float)
    p_fit.add_argument("--pivot-offset")
    p_fit.add_argument("--rot-deg")
    p_fit.add_argument("--socket-rot-deg")
    p_fit.add_argument("--socket-offset")
    p_fit.add_argument("--target-tris", type=int)
    p_fit.add_argument("--pbr-mode", choices=["keep", "dark_fantasy"], default="keep")
    p_fit.add_argument("--roughness-mult", type=float, default=1.0)
    p_fit.add_argument("--metallic-mult", type=float, default=1.0)
    p_fit.add_argument("--albedo-val-mult", type=float, default=1.0)
    p_fit.add_argument("--mannequin")
    p_fit.add_argument("--mannequin-spec")
    p_fit.add_argument("--body-mesh")
    p_fit.add_argument("--wear-test", action="store_true")
    p_fit.add_argument("--split-parts", action="store_true")
    p_fit.add_argument("--no-join-meshes", action="store_true")
    p_fit.add_argument("--neck-liner", action="store_true")
    p_fit.add_argument("--collapse-fingers", action="store_true")
    p_fit.add_argument("--preserve-seams", action="store_true")
    p_fit.add_argument("--keep-quads", action="store_true")
    p_fit.add_argument("--save-blend")

    # batch
    p_batch = sub.add_parser("batch", help="Run multiple equipment fit jobs from a JSON file")
    p_batch.add_argument("--manifest", required=True)

    # bake
    p_bake = sub.add_parser("bake", help="Cycles GPU/CPU high-to-low cage PBR map baker")
    p_bake.add_argument("--high", required=True)
    p_bake.add_argument("--low", required=True)
    p_bake.add_argument("--out-dir", required=True)
    p_bake.add_argument("--prefix")
    p_bake.add_argument("--res", type=int, default=2048)
    p_bake.add_argument("--cage-extrusion", type=float, default=0.03)
    p_bake.add_argument("--max-ray-distance", type=float, default=0.0)
    p_bake.add_argument("--margin", type=int, default=16)
    p_bake.add_argument("--samples", type=int, default=16)
    p_bake.add_argument("--maps", default="normal,albedo,roughness,metallic,ao")
    p_bake.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    p_bake.add_argument("--target-mesh")
    p_bake.add_argument("--cage-object")
    p_bake.add_argument("--pack-glb")
    p_bake.add_argument("--save-blend")

    # character-wrap
    p_cw = sub.add_parser("character-wrap", help="Non-rigid character topology wrapper, dual-layer eyes, and PBR baker")
    p_cw.add_argument("--output", required=True)
    p_cw.add_argument("--out-dir")
    p_cw.add_argument("--head-source")
    p_cw.add_argument("--body-source")
    p_cw.add_argument("--gender", choices=["male", "female"], default="male")
    p_cw.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="asian")
    p_cw.add_argument("--height", type=float)
    p_cw.add_argument("--muscle", type=float)
    p_cw.add_argument("--weight", type=float)
    p_cw.add_argument("--age", type=float)
    p_cw.add_argument("--cupsize", type=float)
    p_cw.add_argument("--no-eyes", action="store_true")
    p_cw.add_argument("--head-max-disp", type=float, default=0.006)
    p_cw.add_argument("--body-max-disp", type=float, default=0.014)
    p_cw.add_argument("--mask-back-hair", choices=["auto", "on", "off"], default="auto")
    p_cw.add_argument("--no-harmonize-neck", action="store_true")
    p_cw.add_argument("--bake-res", type=int, default=2048)
    p_cw.add_argument("--bake-samples", type=int, default=16)
    p_cw.add_argument("--bake-device", choices=["auto", "gpu", "cpu"], default="auto")
    p_cw.add_argument("--head-cage-extrusion", type=float, default=0.028)
    p_cw.add_argument("--body-cage-extrusion", type=float, default=0.040)
    p_cw.add_argument("--skip-bake", action="store_true")
    p_cw.add_argument("--finalize-blend")
    p_cw.add_argument("--head-maps-dir")
    p_cw.add_argument("--body-maps-dir")
    p_cw.add_argument("--head-prefix")
    p_cw.add_argument("--body-prefix")
    p_cw.add_argument("--save-blend")

    # direct-rig
    p_dr = sub.add_parser("direct-rig", help="Preserve-likeness direct character rigger + seamless wrist 5-finger hand swap")
    p_dr.add_argument("--input", required=True)
    p_dr.add_argument("--output", required=True)
    p_dr.add_argument("--gender", choices=["male", "female"], default="male")
    p_dr.add_argument("--race", choices=["asian", "caucasian", "african", "balanced"], default="asian")
    p_dr.add_argument("--height", type=float)
    p_dr.add_argument("--target-tris", type=int, default=45000)
    p_dr.add_argument("--no-swap-hands", action="store_true")
    p_dr.add_argument("--save-blend")

    # hair-build
    p_hb = sub.add_parser("hair-build", help="Layered V-arch Hair Cards, Scalp Cap, 2K Strand Atlas & SpringBone builder")
    p_hb.add_argument("--hair-shell", required=True)
    p_hb.add_argument("--character", required=True)
    p_hb.add_argument("--output", required=True)
    p_hb.add_argument("--out-dir")
    p_hb.add_argument("--style", choices=["auto", "short_layered", "long_halfup"], default="auto")
    p_hb.add_argument("--color", default="#221C19")
    p_hb.add_argument("--atlas-res", type=int, default=2048)
    p_hb.add_argument("--scale-mult", type=float, default=1.03)
    p_hb.add_argument("--alpha-threshold", type=float, default=0.35)
    p_hb.add_argument("--merged-output")
    p_hb.add_argument("--save-blend")
    p_hb.add_argument("--seed", type=int, default=42)

    # render-qa
    p_rqa = sub.add_parser("render-qa", help="Decoupled multi-preset studio QA renderer")
    p_rqa.add_argument("--input", required=True)
    p_rqa.add_argument("--out", required=True)
    p_rqa.add_argument("--preset", choices=RENDER_PRESETS, default="character_turnaround")
    p_rqa.add_argument("--res", type=int, default=1024)
    p_rqa.add_argument("--engine", choices=["eevee", "cycles"], default="eevee")
    p_rqa.add_argument("--samples", type=int, default=32)
    p_rqa.add_argument("--hdri")
    p_rqa.add_argument("--hdri-strength", type=float, default=1.0)
    p_rqa.add_argument("--hdri-rot-z", type=float, default=0.0)
    p_rqa.add_argument("--mannequin-spec")
    p_rqa.add_argument("--save-blend")

    # smooth-sculpt
    p_ss = sub.add_parser("smooth-sculpt", help="Feature-preserving regional sculpt smoother, base slicer, and 2-island UV prep")
    p_ss.add_argument("--input", required=True)
    p_ss.add_argument("--output", required=True)
    p_ss.add_argument("--mode", choices=["head_bust", "organic"], default="head_bust")
    p_ss.add_argument("--bottom-slice-frac", type=float)
    p_ss.add_argument("--voxel-size", type=float)
    p_ss.add_argument("--voxel-rel", type=float, default=0.0063)
    p_ss.add_argument("--front-axis", choices=["auto", "-y", "+y"], default="auto")
    p_ss.add_argument("--no-protect-face", action="store_true")
    p_ss.add_argument("--no-protect-ears", action="store_true")
    p_ss.add_argument("--min-smooth-weight", type=float, default=0.03)
    p_ss.add_argument("--smooth-iters", type=int)
    p_ss.add_argument("--smooth-factor", type=float, default=0.5)
    p_ss.add_argument("--corrective-iters", type=int)
    p_ss.add_argument("--corrective-factor", type=float, default=0.85)
    p_ss.add_argument("--finish-iters", type=int, default=2)
    p_ss.add_argument("--finish-factor", type=float, default=0.35)
    p_ss.add_argument("--target-tris", type=int, default=0)
    p_ss.add_argument("--uv-mode", choices=["auto", "head_2island", "smart", "keep", "none"], default="auto")
    p_ss.add_argument("--uv-method", choices=["CONFORMAL", "ANGLE_BASED"], default="CONFORMAL")
    p_ss.add_argument("--uv-margin", type=float, default=0.02)
    p_ss.add_argument("--material-mode", choices=["neutral_white", "clay", "keep"], default="neutral_white")
    p_ss.add_argument("--save-blend")

    # anim-prep
    p_anim = sub.add_parser("anim-prep", help="Sanitize animation FBX/GLB clips for Godot AnimationLibrary")
    p_anim.add_argument("--input", required=True, action="append", help="Input .fbx/.glb file or directory (repeatable)")
    p_anim.add_argument("--output", required=True)
    p_anim.add_argument("--loop-clips", default="")
    p_anim.add_argument("--loop-all", action="store_true")
    p_anim.add_argument("--keep-root-xy", action="store_true")
    p_anim.add_argument("--keep-ik-bones", action="store_true")
    p_anim.add_argument("--keep-meshes", action="store_true")
    p_anim.add_argument("--save-blend")

    # rig-audit
    p_ra = sub.add_parser("rig-audit", help="Dynamic skinning, weight island, mirror symmetry, stress-pose & regression auditor")
    p_ra.add_argument("--input", required=True)
    p_ra.add_argument("--out-dir")
    p_ra.add_argument("--json-out")
    p_ra.add_argument("--checks", default="all", help="all | comma-separated subset of islands,weights,mirror,scan,diff")
    p_ra.add_argument("--mesh")
    p_ra.add_argument("--armature")
    p_ra.add_argument("--preset", default="auto", help="auto | shoulder[:bone] | hip[:thigh,calf] | none")
    p_ra.add_argument("--fast-preset", action="store_true")
    p_ra.add_argument("--facing", choices=["-y", "y", "x", "-x"], default="-y")
    p_ra.add_argument("--action")
    p_ra.add_argument("--frames")
    p_ra.add_argument("--sweep")
    p_ra.add_argument("--only")
    p_ra.add_argument("--skip", default="eye|lash|brow|teeth|tongue")
    p_ra.add_argument("--focus-bone")
    p_ra.add_argument("--radius-mm", type=float, default=90.0)
    p_ra.add_argument("--expect")
    p_ra.add_argument("--drop-weight", action="append", default=[])
    p_ra.add_argument("--signals")
    p_ra.add_argument("--threshold", action="append", default=[])
    p_ra.add_argument("--min-weight", type=float, default=0.03)
    p_ra.add_argument("--min-mm", type=float, default=1.5)
    p_ra.add_argument("--pair-mm", type=float, default=3.0)
    p_ra.add_argument("--top", type=int, default=8)
    p_ra.add_argument("--shots", type=int, default=0)
    p_ra.add_argument("--shot-res", type=int, default=420)
    p_ra.add_argument("--shot-size-mm", type=float, default=180.0)
    p_ra.add_argument("--show")
    p_ra.add_argument("--dump")
    p_ra.add_argument("--against")
    p_ra.add_argument("--intend")

    # anim-audit
    p_aa = sub.add_parser("anim-audit", help="Frame-by-frame motion-curve auditor (foot slide, loop seam, pelvis bob, joint/skin jerk)")
    p_aa.add_argument("--input", required=True)
    p_aa.add_argument("--out-dir")
    p_aa.add_argument("--json-out")
    p_aa.add_argument("--armature")
    p_aa.add_argument("--mesh")
    p_aa.add_argument("--action")
    p_aa.add_argument("--frames")
    p_aa.add_argument("--parts")
    p_aa.add_argument("--only")
    p_aa.add_argument("--skip", default="eye|lash|brow|teeth|tongue|hair")
    p_aa.add_argument("--ground-mm", type=float)
    p_aa.add_argument("--contact-mm", type=float, default=12.0)
    p_aa.add_argument("--dip-mm", type=float, default=2.0)
    p_aa.add_argument("--top", type=int, default=5)
    p_aa.add_argument("--against")
    p_aa.add_argument("--no-plots", action="store_true")

    # params
    p_params = sub.add_parser("params", help="Print JSON registry of all tunable subcommand parameters and hints")
    p_params.add_argument("--subcommand", help="Optional filter for a single subcommand")

    # qa-brief
    p_qa = sub.add_parser("qa-brief", help="Generate an independent Visual QA prompt (equipment, character, animation, or rig_audit)")
    p_qa.add_argument("--wear-png", "--image", dest="image", required=True)
    p_qa.add_argument("--template", choices=["equipment", "character", "animation", "rig_audit"], default="equipment")
    p_qa.add_argument("--socket-json", "--meta-json", dest="meta_json")
    p_qa.add_argument("--concept")
    p_qa.add_argument("--criteria")

    raw_argv: list[str] = []
    sys_argv = sys.argv[1:]
    idx = 0
    while idx < len(sys_argv):
        if sys_argv[idx] in ("--facing", "--front-axis", "--ground-mm") and idx + 1 < len(sys_argv) and sys_argv[idx + 1].startswith("-"):
            raw_argv.append(f"{sys_argv[idx]}={sys_argv[idx + 1]}")
            idx += 2
        else:
            raw_argv.append(sys_argv[idx])
            idx += 1
    args = parser.parse_args(raw_argv)

    if args.cmd == "params":
        reg = get_params_registry()
        if args.subcommand:
            sub_info = reg["subcommands"].get(args.subcommand)
            if sub_info is None:
                raise SystemExit(f"Unknown subcommand '{args.subcommand}'. Available: {sorted(reg['subcommands'].keys())}")
            print(json.dumps({args.subcommand: sub_info}, indent=2))
        else:
            print(json.dumps(reg, indent=2))
        return

    if args.cmd == "qa-brief":
        print(cmd_qa_brief(args.image, template=args.template, meta_json=args.meta_json, concept=args.concept, criteria=args.criteria))
        return

    blender_bin = find_blender(args.blender)

    if args.cmd == "inspect":
        res = cmd_inspect(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "build-ref":
        res = cmd_build_ref(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "fit":
        res = cmd_fit(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "bake":
        res = cmd_bake(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "character-wrap":
        res = cmd_character_wrap(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "direct-rig":
        res = cmd_direct_rig(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "hair-build":
        res = cmd_hair_build(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "render-qa":
        res = cmd_render_qa(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "smooth-sculpt":
        res = cmd_smooth_sculpt(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "anim-prep":
        res = cmd_anim_prep(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "rig-audit":
        res = cmd_rig_audit(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "anim-audit":
        res = cmd_anim_audit(blender_bin, vars(args))
        print(json.dumps(res, indent=2))
    elif args.cmd == "batch":
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        results = []
        for idx, job in enumerate(jobs):
            try:
                results.append(cmd_fit(blender_bin, job))
            except Exception as e:
                results.append({"ok": False, "index": idx, "input": job.get("input"), "error": str(e)})
        print(json.dumps({
            "ok": all(r.get("ok") for r in results),
            "total": len(results),
            "succeeded": sum(1 for r in results if r.get("ok")),
            "failed": sum(1 for r in results if not r.get("ok")),
            "results": results,
        }, indent=2))


if __name__ == "__main__":
    main()
