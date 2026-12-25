---
name: blender-equip-fitter
description: >-
  Use when processing 3D equipment, armor, character, or prop .glb files with local Blender 5.3
  (C:\Users\12050\Documents\tools\blender-equip-fitter): pivot/scale calibration, optional decimation,
  PBR adjustments, pauldron mirroring, armor rigging/splitting, Godot BoneAttachment3D socket JSON export,
  and multi-pose character wear-test rendering.
---

# Blender 5.3 Asset Fitter CLI Reference (`C:\Users\12050\Documents\tools\blender-equip-fitter`)

Local headless Blender 5.3 utility for calibrating `.glb` assets, generating Godot socket JSONs, rigging wearable armor onto a humanoid skeleton, and rendering 4-panel EEVEE wear-tests.

Treat all slot defaults and `--tier` values as optional conveniences—override triangle budgets (`--target-tris <N>`, or `0` to keep full raw geometry), scales, rigs (`--mannequin`), and PBR multipliers freely to match the project's actual art target.

---

## 1. CLI Commands

### Fit Single Asset (`fit`)
```pwsh
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py fit `
  --input "<RAW_GLB_PATH>" `
  --slot "<SLOT>" `
  --output "<OUTPUT_GLB_PATH>"
```
Available `--slot` values: `weapon_1h`, `weapon_2h`, `staff`, `shield`, `helmet_closed`, `helmet_open`, `pauldron_l`, `pauldron_pair`, `back_prop`, `armor_suit`, `prop`, `monster`.

Key optional flags:
- `--target-tris <N>`: triangle count target (`0` keeps un-decimated geometry)
- `--tier <common|standard|hero>`: optional shorthand preset for defaults
- `--length <meters>`, `--scale-mult <float>`: physical size control
- `--grip-ratio <0..1>`, `--pivot-offset <x,y,z>`, `--rot-deg <rx,ry,rz>`: mesh pivot & orientation
- `--socket-offset <x,y,z>`, `--socket-rot-deg <rx,ry,rz>`: bone-attachment transform in `_socket.json`
- `--pbr-mode <keep|dark_fantasy>`, `--roughness-mult <f>`, `--metallic-mult <f>`, `--albedo-val-mult <f>`: PBR tuning
- `--split-parts`: for `armor_suit`, also export separate `_chest`, `_gloves`, `_legs`, `_boots` skinned `.glb` files
- `--mannequin <CUSTOM_RIG_GLB>` / `--mannequin-spec <JSON>`: target any custom character rig (maps Godot `SkeletonProfileHumanoid`, MPFB2/GameEngine, Quaternius, and Mixamo skeletons)
- `--wear-test`: render a 4-panel `1024×1024` EEVEE studio sheet (`<name>_wear_test.png`)

Outputs returned as JSON on stdout:
- `<name>.glb` (plus `<name>_right.glb` for `pauldron_pair`, or split parts for `--split-parts`)
- `<name>_socket.json` (bone socket metadata and mesh metrics)
- `<name>_wear_test.png` (when `--wear-test` is set)

### Batch Processing (`batch`)
```pwsh
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py batch --manifest "<JOBS_JSON>"
```

### Generate Wear-Test QA Brief (`qa-brief`)
```pwsh
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py qa-brief `
  --wear-png "<OUTPUT_WEAR_TEST_PNG>" `
  --socket-json "<OUTPUT_SOCKET_JSON>" `
  --concept "<ORIGINAL_CONCEPT_IMAGE>"
```
Optionally dispatch a fresh read-only subagent (`invoke_subagent` with `TypeName: "research"`) to independently review the wear-test render.
