"""
Agent-native local CLI for equipment calibration, game decimation, PBR tuning, and
multi-pose character wear-test rendering using local Blender 5.3 (C:\\Users\\12050\\Documents\\tools\\blender-equip-fitter).

Subcommands:
  build-ref   Generate the canonical 1.80m rigged humanoid reference mannequin and 3 pre-rigged
              UV-unwrapped armor shell templates (Light / Medium / Heavy) for UltraTex reskinning.
  fit         Standardize a raw 3D equipment .glb for a specific character slot using tested
              defaults (plus optional tuning overrides) and optionally render a 4-panel wear-test.
  batch       Run a list of fit jobs from a JSON file sequentially.
  qa-brief    Generate a strict wear-test Visual QA prompt for a brand-new independent QA subagent.
"""

from __future__ import annotations

import argparse
import json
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


def find_blender(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which("blender")
    if found:
        return found
    default_win = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
    if default_win.exists():
        return str(default_win)
    raise FileNotFoundError("Blender 5.3 executable not found on PATH or default install location.")


def run_blender_script(blender_bin: str, script: Path, script_args: list[str], marker: str | None = None) -> dict[str, Any]:
    cmd = [blender_bin, "--background", "--python", str(script), "--", *script_args]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    out = proc.stdout
    if marker:
        for line in reversed(out.splitlines()):
            if line.startswith(marker):
                return json.loads(line[len(marker):])
        raise RuntimeError(f"Expected marker '{marker}' not found in Blender output.\n{out[-2000:]}")
    # Fallback: parse last JSON block
    start = out.rfind("{")
    end = out.rfind("}")
    if start != -1 and end > start:
        return json.loads(out[start : end + 1])
    return {"ok": True, "stdout": out[-1000:]}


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
    ]:
        if cfg.get(key) is not None:
            args.extend([flag, str(cfg[key])])
    if cfg.get("wear_test"):
        args.append("--wear-test")
    if cfg.get("split_parts"):
        args.append("--split-parts")
    return run_blender_script(blender_bin, BLENDER_DIR / "fit_equipment.py", args, marker="FIT_RESULT_JSON:")


def cmd_qa_brief(wear_png: str, socket_json: str | None, concept: str | None) -> str:
    meta_str = ""
    slot = "equipment"
    if socket_json and Path(socket_json).exists():
        m = json.loads(Path(socket_json).read_text(encoding="utf-8"))
        slot = m.get("slot", slot)
        meta_str = (
            f"\nFitted metadata: slot={slot}, bone={m.get('bone')}, final_tris={m.get('final_tris')}, "
            f"extents_gltf_xyz_m={m.get('extents_gltf_xyz_m')}, grip_diameter_cm={m.get('grip_diameter_cm')}, "
            f"hide_submeshes={m.get('hide_submeshes')}, warnings={m.get('warnings')}.\n"
        )
    concept_line = f"1. Reference concept art: `{concept}`\n2. " if concept else "1. "
    return (
        "You are a brand-new, independent 3D Character Equipment Fit & Visual QA Reviewer with NO prior context.\n"
        "Inspect the image(s) using `read_file` with `MediaResolution: high`:\n"
        f"{concept_line}4-panel character wear-test render (`{wear_png}`):\n"
        "   - Top-Left: Top-Down 48deg Gameplay View (Idle pose)\n"
        "   - Top-Right: Top-Down 48deg Gameplay View (Attack Swing raised-arm pose)\n"
        "   - Bottom-Left: Front Close-Up on socket/grip\n"
        "   - Bottom-Right: Side Close-Up on socket/grip\n"
        f"{meta_str}\n"
        "Evaluate strictly and objectively:\n"
        "1. **Socket & Grip Alignment**: Is the weapon grip centered in the hand (not floating, not grabbing the blade, not twisted sideways)? Or for helmet/shield/pauldron, is it seated cleanly on head/forearm/shoulder?\n"
        "2. **Proportion vs 1.80m Humanoid**: Does the equipment length/width/thickness look natural for a dark-fantasy ARPG character (neither tiny toothpick nor absurdly oversized)?\n"
        "3. **Multi-Pose Clearance**: In BOTH Idle and Attack Swing (raised-arm) poses, check for severe clipping into the torso, head, arm, or ground.\n"
        "4. **48deg Top-Down Readability & PBR Reflections**: Under studio EEVEE lighting, does the silhouette pop clearly at gameplay distance and do metallic/leather surfaces separate cleanly after decimation?\n"
        "5. **Verdict**: `PASS`, `PASS WITH NOTES`, or `FAIL`, plus exact numeric tuning knobs to fix any issue (e.g. `--rot-deg`, `--socket-rot-deg`, `--pivot-offset`, `--length`, `--scale-mult`)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blender 5.3 equipment fitter & character wear-test CLI")
    parser.add_argument("--blender", help="Explicit path to blender.exe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("build-ref", help="Build canonical 1.80m rigged mannequin + 3 rigged UV armor templates")
    p_ref.add_argument("--out-dir", default=str(ASSETS_DIR))

    p_fit = sub.add_parser("fit", help="Standardize an equipment .glb and optionally run multi-pose wear-test")
    p_fit.add_argument("--input", required=True)
    p_fit.add_argument("--slot", required=True, choices=SLOTS)
    p_fit.add_argument("--tier", choices=TIERS, default="standard", help="Quality tier controlling default PC triangle budget (overridable via --target-tris)")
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
    p_fit.add_argument("--wear-test", action="store_true")
    p_fit.add_argument("--split-parts", action="store_true", help="For armor_suit: also export 4 mix-and-match skinned sub-part GLBs (chest, gloves, legs, boots)")

    p_batch = sub.add_parser("batch", help="Run multiple equipment fit jobs from a JSON file")
    p_batch.add_argument("--manifest", required=True)

    p_qa = sub.add_parser("qa-brief", help="Generate a strict wear-test Visual QA prompt for a fresh QA subagent")
    p_qa.add_argument("--wear-png", required=True)
    p_qa.add_argument("--socket-json")
    p_qa.add_argument("--concept")

    args = parser.parse_args()

    if args.cmd == "qa-brief":
        print(cmd_qa_brief(args.wear_png, args.socket_json, args.concept))
        return

    blender_bin = find_blender(args.blender)

    if args.cmd == "build-ref":
        res = run_blender_script(blender_bin, BLENDER_DIR / "build_reference_mannequin.py", ["--out-dir", args.out_dir], marker="BUILD_REF_JSON:")
        print(json.dumps(res, indent=2))
    elif args.cmd == "fit":
        res = cmd_fit(blender_bin, vars(args))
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
