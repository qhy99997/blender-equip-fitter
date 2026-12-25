# Blender 5.3 Equipment Fitter & Character Wear-Test Service (`C:\Users\12050\Documents\tools\blender-equip-fitter`)

Standalone, AI-Agent-native Blender 5.3 headless pipeline for turning raw AI-generated 3D `.glb` assets (e.g. from `C:\Users\12050\Documents\tools\colab-comfy3d`) into **game-ready, socket-aligned, decimated, PBR-calibrated equipment** and validating real **multi-pose character wearability** before engine import.

Completely decoupled from any game workspace so any project (Godot 4.8+, Unity, Unreal) can consume its standardized `.glb` + `_socket.json` outputs.

---

## 1. Directory Structure

```text
C:\Users\12050\Documents\tools\blender-equip-fitter\
├── README.md                          # Architecture, slot defaults, tuning knobs, Godot assembly guide
├── skill\
│   └── SKILL.md                       # Canonical AI Agent skill (synced into global plugin at C:\Users\<user>\.gemini\config\plugins\blender-equip-fitter\skills\blender-equip-fitter\SKILL.md)
├── assets\
│   ├── standard_humanoid_ref.glb      # 1.80m MPFB2 (CC0) anatomically sculpted 5-finger warrior + 53-bone GameEngine rig (separable Head/Body)
│   ├── mannequin_spec.json            # World-space directional Idle & Attack_Swing poses (curled fist grip) + socket/hide-submesh mapping
│   ├── armor_light_template.glb       # Anatomically molded, pre-rigged UV-unwrapped light armor shell (ready for UltraTex --tier skin)
│   ├── armor_medium_template.glb      # Anatomically molded, pre-rigged UV-unwrapped medium armor shell
│   └── armor_heavy_template.glb       # Anatomically molded, pre-rigged UV-unwrapped heavy plate armor shell
├── blender\
│   ├── build_reference_mannequin.py   # Deterministic Blender 5.3 generator for mannequin + 3 rigged UV armor templates
│   └── fit_equipment.py               # Headless calibration, auto grip detection, decimation, pixel-level PBR tuning & EEVEE 4-panel wear-test
├── client\
│   └── equip_fitter.py                # Zero-dependency Python 3.12 CLI: build-ref | fit | batch | qa-brief
└── samples\                           # Verified fitted 5,000-tri sword .glb, _socket.json & 4-panel wear-test render
```

---

## 2. Two-Track Character Assembly Model

1. **Rigid Socket Equipment** (`weapon_1h`, `weapon_2h`, `staff`, `shield`, `helmet_closed`, `helmet_open`, `pauldron_l`, `pauldron_pair`, `back_prop`):
   - Processed by `equip_fitter.py fit` so origin `(0, 0, 0)` sits directly on the exact bone contact point (palm grip center, forearm strap center, head socket, or acromion) with Y-up glTF 2.0 orientation.
   - Attached rigidly in Godot 4.8 via `BoneAttachment3D` using the emitted `<name>_socket.json` (`bone`, `socket_offset`, `socket_rot_deg`, `hide_submeshes`).
   - Closed helmets set `hide_submeshes: ["Head", "Hair"]` so the engine hides the base head/hair submeshes at runtime for guaranteed zero clipping.
   - Symmetric pauldrons use `--slot pauldron_pair`, which mirrors the left pauldron across X with recalculated normals and exports both left and right `.glb` files.

2. **Deforming Full-Body Armor (`--slot armor_suit`, Empirically Verified Primary Track)**:
   - Do **not** project layered plate armor onto a bare mannequin template via `UltraTex --tier skin` (empirically failed: painted-spandex flatness, Smart-UV muddiness, and ComfyUI `SaveGLB` strips glTF skinning).
   - Instead, generate a headless standing A-pose 3D armor suit in `colab-comfy3d --tier standard` (~75 s) with real 3D gorget, pauldrons, cuirass, belt, tassets, and greaves, then run `equip_fitter.py fit --slot armor_suit --wear-test`.
   - `fit_equipment.py` automatically scales and registers the 3D armor onto the MPFB2 warrior, aligns the skeleton into the armor's measured A-pose, transfers bone weights via `DATA_TRANSFER`, collapses single-mesh gauntlet fingers into `hand_l`/`hand_r`, applies Dual Quaternion volume-preserving bind-pose retargeting back to the untouched 53-bone game skeleton, adds an integrated dark mail neck liner, and exports a genuinely rigged glTF 2.0 `.glb` (`export_skins=True`, `hide_submeshes: ["Body"]`). Pass `--split-parts` to also export **4 mix-and-match skinned sub-parts** (`_chest.glb`, `_gloves.glb`, `_legs.glb`, `_boots.glb`) sharing the exact same 53-bone skeleton for per-slot RPG equipment swapping.
   - Reserve the pre-rigged templates (`assets/armor_{light,medium,heavy}_template.glb`) + `--tier skin` strictly for tight zero-relief undersuits or cloth layers (requiring texture re-binding onto the rigged template).

---

## 3. Code-Enforced Asset Tiers (`--tier`) & Smart Slot Defaults

Default triangle budgets are tuned for modern **PC 3D ARPGs (Godot 4.8 Forward+)** with clean silhouettes even in inventory close-ups, and are **100% overridable** by the calling AI via `--target-tris <N>` (`0` keeps full un-decimated geometry):

| Slot (`--slot`) | Target Length | `common` Tris | `standard` Tris *(default)* | `hero` Tris | Bone Socket | Runtime Hide |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `weapon_1h` | `1.05 m` | `2,500` | `5,000` | `9,000` | `RightHand` (`hand_r`) | — |
| `weapon_2h` | `1.55 m` | `3,000` | `6,000` | `11,000` | `RightHand` (`hand_r`) | — |
| `staff` | `1.85 m` | `2,800` | `5,500` | `10,000` | `RightHand` (`hand_r`) | — |
| `shield` | `0.72 m` | `2,200` | `4,500` | `8,500` | `LeftLowerArm` (`lowerarm_l`) | — |
| `helmet_closed` | `0.30 m` | `2,500` | `5,000` | `10,000` | `Head` (`head` base) | `Head`, `Hair` |
| `helmet_open` | `0.27 m` | `2,500` | `5,000` | `10,000` | `Head` (`head` base) | `Hair` |
| `pauldron_l` / `pauldron_pair` | `0.24 m` | `1,800` | `3,500` | `6,500` | `LeftUpperArm` (+ `RightUpperArm`) | — |
| `back_prop` | `0.65 m` | `2,200` | `4,500` | `8,500` | `UpperChest` (`spine_03`) | — |
| `armor_suit` | `1.60 m` | `8,000` | `14,000` | `22,000` | *(53-bone skinned glTF)* | `Body` |
| `prop` | `1.00 m` | `3,000` | `5,500` | `12,000` | *(floor grounded `min_y=0`)* | — |
| `monster` | `2.00 m` | `6,000` | `10,000` | `18,000` | *(floor grounded `min_y=0`)* | — |

### Optional Personalization / Tuning Flags
Pass only when overriding defaults or acting on independent QA feedback:
- `--length <meters>` / `--scale-mult <float>`: Override physical size.
- `--grip-ratio <0..1>` / `--pivot-offset <x,y,z>`: Shift socket pivot along the shaft or laterally (meters).
- `--rot-deg <rx,ry,rz>`: Rotate mesh before export.
- `--socket-rot-deg <rx,ry,rz>` / `--socket-offset <x,y,z>`: Tune bone-attachment rotation/offset in `<name>_socket.json` and wear-test.
- `--target-tris <int>`: Override game triangle budget (`0` keeps un-decimated high-poly).
- `--pbr-mode keep|dark_fantasy`: `keep` preserves textures; `dark_fantasy` applies glTF-native pixel-level contrast tuning (`albedo * 0.90`, `roughness * 0.88`, `metallic * 1.12`).
- `--roughness-mult`, `--metallic-mult`, `--albedo-val-mult`: Fine pixel-level PBR multipliers.
- `--mannequin <path.glb>` / `--mannequin-spec <path.json>`: Swap in a custom character rig (auto-maps Godot `SkeletonProfileHumanoid`, Quaternius `UAL1_Standard`, and Mixamo bone names).

---

## 4. Mandatory Fresh-Subagent Wear-Test QA Protocol

Pass `--wear-test` to render a 4-panel `1024×1024` Blender 5.3 EEVEE studio sheet (`Top-Down 48° Idle`, `Top-Down 48° Attack Swing`, `Front Close-Up`, `Side Close-Up`) in ~5 seconds, then generate a strict QA prompt with `equip_fitter.py qa-brief` and dispatch a **brand-new independent Visual QA subagent** to verify grip centering, scale, multi-pose clearance, and PBR reflections before promoting the asset to a game repository.

---

## 5. Quick CLI Reference (`pwsh`)

```pwsh
# 1. Fit a 1H sword with smart defaults + dark_fantasy PBR + 4-panel character wear-test
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py fit `
  --input C:\Users\12050\Documents\tools\colab-comfy3d\samples\e2e_test\e2e_sword_prod_utex_00001_.glb `
  --slot weapon_1h --pbr-mode dark_fantasy --wear-test `
  --output C:\Users\12050\Documents\tools\blender-equip-fitter\samples\iron_runeblade_fitted.glb

# 2. Generate wear-test QA brief for a newly spawned independent QA subagent
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py qa-brief `
  --wear-png C:\Users\12050\Documents\tools\blender-equip-fitter\samples\iron_runeblade_fitted_wear_test.png `
  --socket-json C:\Users\12050\Documents\tools\blender-equip-fitter\samples\iron_runeblade_fitted_socket.json `
  --concept C:\Users\12050\Documents\tools\colab-comfy3d\samples\test_sword_concept.jpg

# 3. Rebuild reference mannequin & 3 rigged UV armor templates (only if customized)
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py build-ref
```
