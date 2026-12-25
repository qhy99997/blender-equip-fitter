---
name: blender-equip-fitter
description: >-
  Use when processing 3D characters, equipment, armor, animations, or prop assets with local Blender 5.3
  (C:\Users\12050\Documents\tools\blender-equip-fitter): non-destructive asset inspection, parametric MPFB2
  mannequin generation (gender/race/height/dual-layer eyes), cross-rig equipment calibration & armor
  rigging/splitting, regional feature-preserving sculpt smoothing & 2-island UV prep, Cycles high-to-low
  cage PBR map baking, multi-preset studio QA rendering, and Godot AnimationLibrary sanitization.
---

# Blender 5.3 Asset Workstation CLI Reference (`C:\Users\12050\Documents\tools\blender-equip-fitter`)

Local headless Blender 5.3.1 atomic 3D asset CLI with a cross-skeleton `RigAdapter` supporting
`godot_humanoid` (`SkeletonProfileHumanoid` & Quaternius dotted `.L`/`.R`), `mpfb_game_engine`,
`cc4_cc5`, `ue_mannequin`, `mixamo`, and `rigify`.

All CLI subcommands accept `--blender <PATH>` (auto-detects `PATH`, `%LOCALAPPDATA%\Programs\Blender Foundation\Blender 5.3\blender.exe`, and `Program Files`) and return structured JSON on stdout. Every authoring/render subcommand supports `--save-blend <PATH>` for seamless Blender GUI handoff.

---

## 1. CLI Entry Point

```pwsh
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py <SUBCOMMAND> [FLAGS]
```

Discover all tunable parameters, defaults, and tuning hints programmatically at any time:
```pwsh
python C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py params [--subcommand <NAME>]
```

---

## 2. Subcommands

### `inspect` — Non-Destructive Asset Inspection
Inspect `.glb`, `.gltf`, `.fbx`, `.obj`, or `.blend` files for submeshes, verts/tris/quads/ngons, UV layers, material textures, non-manifold edges, skin weights & unweighted verts, detected `rig_profile`, anatomical landmarks, bounds (Blender Z-up & glTF Y-up), foot-sole Z, height, FK foot checks, and orphan IK bone warnings.
```pwsh
python ...\equip_fitter.py inspect --input "<ASSET_PATH>" [--json-out "<REPORT_JSON>"]
```

### `build-ref` — Parametric MPFB2 Humanoid Reference Builder
Generate a rigged MPFB2 humanoid base with dynamic bone-weight head separation, optional dual-layer realistic eyeballs (`Eyes` rigged to `LeftEye`/`RightEye` under `head`), and optional UV armor templates.
```pwsh
python ...\equip_fitter.py build-ref `
  --out-dir "<DIR>" `
  [--out-name "<FILE.glb>"] `
  [--gender male|female] `
  [--race asian|caucasian|african|balanced] `
  [--height <METERS>] `
  [--muscle <0..1>] [--weight <0..1>] [--age <0..1>] [--cupsize <0..1>] `
  [--with-eyes] `
  [--material-mode auto|studio_clay|natural_skin] `
  [--no-templates] `
  [--save-blend "<OUT.blend>"]
```

### `fit` — Cross-Rig Equipment Calibration, Armor Rigging & Wear-Test
Standardize weapons, shields, helmets, pauldrons, back props, props, monsters, or full-body `armor_suit` meshes onto any supported target skeleton (`--mannequin`).
```pwsh
python ...\equip_fitter.py fit `
  --input "<RAW_ASSET>" `
  --slot "<SLOT>" `
  --output "<OUTPUT.glb>"
```
`--slot` choices: `weapon_1h`, `weapon_2h`, `staff`, `shield`, `helmet_closed`, `helmet_open`, `pauldron_l`, `pauldron_pair`, `back_prop`, `armor_suit`, `prop`, `monster`.

Key optional flags:
- Geometry & topology: `--target-tris <N>` (`0` disables decimation), `--tier <common|standard|hero>`, `--preserve-seams`, `--keep-quads`, `--no-join-meshes`
- Alignment & sockets: `--length <m>`, `--scale-mult <f>`, `--grip-ratio <0..1>`, `--pivot-offset <x,y,z>`, `--rot-deg <rx,ry,rz>`, `--socket-offset <x,y,z>`, `--socket-rot-deg <rx,ry,rz>`
- PBR: `--pbr-mode <keep|dark_fantasy>`, `--roughness-mult <f>`, `--metallic-mult <f>`, `--albedo-val-mult <f>` (non-metallic pixels `<= 0.35` are protected from metallic boost)
- Rigging & armor: `--mannequin <RIG.glb>`, `--mannequin-spec <SPEC.json>`, `--body-mesh <NAME>`, `--split-parts` (exports `_chest`, `_gloves`, `_legs`, `_boots` across any rig profile), `--neck-liner` (off by default), `--collapse-fingers` (off by default)
- Preview & handoff: `--wear-test`, `--save-blend "<OUT.blend>"`

### `batch` — Sequential Fit Runner
```pwsh
python ...\equip_fitter.py batch --manifest "<JOBS_JSON>"
```

### `bake` — Cycles CPU Cage High-to-Low PBR Baker
Bake OpenGL tangent-space `normal`, `albedo`, `roughness`, `metallic`, and `ao` PNGs from a high-poly source onto a UV-unwrapped low-poly target, optionally binding them (with packed glTF ORM) back onto the low-poly mesh while preserving armature and skinning weights.
```pwsh
python ...\equip_fitter.py bake `
  --high "<HIGH_POLY>" `
  --low "<LOW_POLY>" `
  --out-dir "<MAPS_DIR>" `
  [--prefix "<NAME>"] `
  [--res 1024|2048|4096] `
  [--cage-extrusion <METERS>] [--max-ray-distance <METERS>] [--margin <PX>] [--samples <N>] `
  [--maps normal,albedo,roughness,metallic,ao] `
  [--pack-glb "<BAKED_LOW.glb>"] `
  [--save-blend "<OUT.blend>"]
```

### `render-qa` — Decoupled Studio QA Renderer
Render high-resolution multi-panel QA sheets with a multi-reflector procedural studio dome (or external `--hdri <.hdr/.exr>`) using EEVEE or Cycles CPU.
```pwsh
python ...\equip_fitter.py render-qa `
  --input "<ASSET>" `
  --out "<OUT.png>" `
  [--preset character_turnaround|face_closeup|gameplay_48deg|equip_wear_test|object_6view] `
  [--res 1024|2048] `
  [--engine eevee|cycles] [--samples <N>] `
  [--hdri "<ENV.hdr|.exr>"] [--hdri-strength <f>] [--hdri-rot-z <DEG>] `
  [--mannequin-spec "<SPEC.json>"] `
  [--save-blend "<OUT.blend>"]
```

### `smooth-sculpt` — Regional Feature-Preserving Sculpt Smoother & 2-Island UV Prep
Clean coarse `32³` voxel faceting on watertight AI high-poly sculpts (e.g. bald heads/busts) before UltraTex re-texturing or Cycles baking: slices wafer-thin pedestal bottoms flat (`--bottom-slice-frac 0.11`) and caps watertight before uniform Voxel Remesh, smooths cranium/cheeks/back while protecting eyes/nose/lips/ears via `SmoothMask`, and unwraps into a seamless 2-island UV (`head_2island`: 1 continuous head island with a single back midline seam + 1 flat bottom cap).
```pwsh
python ...\equip_fitter.py smooth-sculpt `
  --input "<HIGH_POLY_SCULPT>" `
  --output "<CLEAN_SCULPT.glb>" `
  [--mode head_bust|organic] `
  [--bottom-slice-frac 0.11] `
  [--voxel-rel 0.0063 | --voxel-size <METERS>] `
  [--smooth-iters 50] [--corrective-iters 30] [--finish-iters 2] `
  [--uv-mode auto|head_2island|smart|keep|none] `
  [--material-mode neutral_white|clay|keep] `
  [--save-blend "<OUT.blend>"]
```

### `anim-prep` — Godot AnimationLibrary Sanitizer
Sanitize one or more `.fbx`/`.glb` animation files: strips horizontal `(X, Y)` translation from Root/Hips to enforce In-Place while keeping vertical bob, strips orphan IK bones, checks FK foot parenting, appends `_Loop` to matching clips, and exports a clean `.glb` + `<stem>_report.json`.
```pwsh
python ...\equip_fitter.py anim-prep `
  --input "<CLIP_OR_DIR>" [--input "<CLIP2>"] `
  --output "<ANIM_LIB.glb>" `
  [--loop-clips "Idle,Walk,Run"] [--loop-all] `
  [--keep-root-xy] [--keep-ik-bones] [--keep-meshes] `
  [--save-blend "<OUT.blend>"]
```

### `qa-brief` — Independent Visual QA Prompt Generator
```pwsh
python ...\equip_fitter.py qa-brief `
  --image "<QA_RENDER.png>" `
  [--template equipment|character|animation] `
  [--meta-json "<SOCKET_OR_REPORT_JSON>"] `
  [--concept "<REFERENCE_IMAGE>"] `
  [--criteria "<EXTRA_CRITERIA>"]
```
`--wear-png` and `--socket-json` remain accepted aliases for `--image` and `--meta-json`.

---

## 3. Production Guardrails & Recipes

- **Dense AI high-poly remeshing (>200k faces)**: Use `smooth-sculpt` (uniform volume-preserving `voxel_remesh` + regional smooth) rather than running `QuadriFlow` directly on raw 1M+ face meshes, which can stall indefinitely.
- **Preventing bust base pinholes**: Slice wafer-thin collarbone/neck bottoms flat before voxel remeshing via `smooth-sculpt --mode head_bust --bottom-slice-frac 0.11` (keep within `0.10–0.12`). Lower slices (`<= 0.065`) leave thin rims that voxel remeshing perforates into pinholes.
- **Watertightness checks on UV-mapped `.glb` files**: Gate on `welded_non_manifold_edges == 0` in `inspect` output. Raw `non_manifold_edges` reflects normal glTF 2.0 vertex splitting along UV seams (`2 × uv_seam_edges`).
- **3D-lit visual QA before re-texturing or rigging**: Render smoothed sculpts and final PBR assets with `render-qa` (`object_6view` or `face_closeup` at `--res 1536` or `2048`) to verify cranial smoothness, eyelid/ear sharpness, and base closure under directional 3D lighting.
