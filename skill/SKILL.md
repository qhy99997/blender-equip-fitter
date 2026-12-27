---
name: blender-equip-fitter
description: >-
  Use when processing or auditing 3D characters, equipment, armor, hair, animations, or prop assets with local
  Blender 5.3 (C:\Users\12050\Documents\tools\blender-equip-fitter): non-destructive asset inspection, direct
  likeness-preserving character rigging with wrist-only 5-finger hand swap (direct-rig), cloud/external skeleton
  normalization with VRoid/Mixamo/anonymous remapping (rig-normalize), seamless 8-region semantic body
  partitioning (partition-body), layered hair cards & SpringBone rigging (hair-build), cross-rig equipment
  calibration & armor rigging/splitting, regional feature-preserving sculpt smoothing & 2-island UV prep, Cycles
  high-to-low cage PBR map baking, multi-preset studio QA rendering, Godot AnimationLibrary sanitization, dynamic
  skinning & mirror symmetry auditing (rig-audit), and frame-by-frame animation motion-curve auditing (anim-audit).
---

# Blender 5.3 Asset Workstation CLI Reference (`C:\Users\12050\Documents\tools\blender-equip-fitter`)

Local headless Blender 5.3.1 atomic 3D asset CLI with a cross-skeleton `RigAdapter` supporting
`godot_humanoid` (`SkeletonProfileHumanoid` & Quaternius dotted `.L`/`.R`), `mpfb_game_engine`,
`cc4_cc5`, `ue_mannequin`, `mixamo`, `vroid` (`J_Bip_*`), and `rigify`.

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
Inspect `.glb`, `.gltf`, `.fbx`, `.obj`, or `.blend` files for submeshes, verts/tris/quads/ngons, UV layers, material textures, non-manifold edges (raw and welded), skin weights & unweighted verts, detected `rig_profile`, anatomical landmarks, bounds (Blender Z-up & glTF Y-up), foot-sole Z, height, FK foot checks, and orphan IK bone warnings.
```pwsh
python ...\equip_fitter.py inspect --input "<ASSET_PATH>" [--json-out "<REPORT_JSON>"]
```

### `direct-rig` — Direct Likeness-Preserving Character Rigger & Wrist 5-Finger Hand Swap
Rig high-quality textured full-body character `.glb` meshes directly onto a 53-bone Godot-compatible (`mpfb_game_engine`) humanoid skeleton while preserving the original face, hair, body geometry, and baked 2K/4K PBR textures intact:
- Standardizes forward facing (`-Y`), grounds feet at `Z=0`, and scales uniformly to `--height` (`1.82m` male / `1.68m` female default).
- Decimates only below the neck (`--target-tris 45000` default) via UV/seam-preserving collapse while keeping the entire head, face, eyes, and bangs at full original fidelity.
- Traces actual 3D joint centers along tight anatomical limb tubes (shoulders, elbows, narrowest wrist creases, hips, knees, ankles, toe balls).
- Optionally performs a seamless wrist-only 5-finger hand swap (enabled by default; disable with `--no-swap-hands`): slices fused hands cleanly at the wrist plane, aligns clean separated 5-finger hands + 15 finger bones per hand, bridges wrist loops watertight, and matches hand albedo and ORM roughness directly to the mid-forearm texture.
- Runs hybrid Biharmonic Heat skinning against the 23 body bones (with finger bones deferred during body heat solve, skull rigidity protection, exact restored 5-finger weights, and a mesh-graph geodesic Dijkstra fallback for self-intersecting meshes).
```pwsh
python ...\equip_fitter.py direct-rig `
  --input "<CHARACTER.glb>" `
  --output "<RIGGED_HERO.glb>" `
  [--gender male|female] `
  [--race asian|caucasian|african|balanced] `
  [--height <METERS>] `
  [--target-tris 52000] `
  [--no-swap-hands] `
  [--partition-body] `
  [--save-blend "<OUT.blend>"]
```

### `rig-normalize` — Cloud/External Skeleton Normalization & Remapping
Standardize rigged characters and creatures (including `colab-rig` / `SkinTokens` outputs, VRoid `J_Bip_*`, Mixamo, Godot Humanoid, and anonymous humanoid trees) for Godot 4:
- Aligns facing to Blender `-Y` / glTF `+Z` (for humanoids), grounds feet at `Z=0`, centers X/pelvis Y, and applies optional uniform `--height` scaling cleanly to both armature and meshes.
- Remaps known skeletons (`vroid`, `mixamo`, `godot_humanoid`, `mpfb_game_engine`, `ue_mannequin`, `cc4_cc5`, `rigify`) 1-to-1 onto `--target-profile mpfb_game_engine|godot_humanoid`, infers anonymous humanoid hierarchies topologically (preserving secondary cape/tail/hair bones), or keeps non-humanoid skeletons intact via `--target-profile keep`.
- Cleans skin weights (`--max-influences 4`, `--min-weight 1e-4`, normalization, zero-weight recovery), optionally swaps fused hands at the wrists (`--swap-hands`) while keeping torso/limb AI weights untouched, optionally partitions into 8 semantic body submeshes (`--partition-body`), and verifies material/texture/UV counts before vs after export.
```pwsh
python ...\equip_fitter.py rig-normalize `
  --input "<RIGGED_CHARACTER.glb>" `
  --output "<NORMALIZED_GODOT.glb>" `
  [--target-profile mpfb_game_engine|godot_humanoid|keep] `
  [--height <METERS>] `
  [--facing auto|-y|+y|keep] [--rot-z <DEG>] `
  [--max-influences 4] [--min-weight 0.0001] `
  [--swap-hands] [--gender male|female] [--race asian|caucasian|african|balanced] `
  [--partition-body] `
  [--save-blend "<OUT.blend>"]
```

### `partition-body` — Seamless 8-Region Semantic Body Partitioner
Losslessly split an already-rigged character body by dominant bone weights into 8 shared-armature submeshes (`Head` cut at the neck base / collarbone line, `Body_Torso`, `Body_UpperArms`, `Body_Forearms`, `Body_Hands`, `Body_Thighs`, `Body_Calves`, `Body_Feet`), preserving original materials and UVs while locking continuous Custom Split Normals before cutting (`<1e-4` seam boundary normal error). Works seamlessly with `fit --slot armor_suit --split-parts`, which automatically emits localized per-slot `hide_submeshes` lists on 8-region mannequins while keeping `["Body"]` backward compatibility on legacy monolithic bodies.
```pwsh
python ...\equip_fitter.py partition-body `
  --input "<RIGGED_CHARACTER.glb>" `
  --output "<PARTITIONED_CHARACTER.glb>" `
  [--save-blend "<OUT.blend>"]
```

### `hair-build` — Layered Hair Cards, Scalp Cap, 2K Strand Atlas & SpringBone Builder
Convert a watertight 3D clay hair guide shell (`--hair-shell`) + target rigged character (`--character`) into layered volumetric V/C-arch Hair Cards, feathered `Hair_ScalpCap`, procedural 2K 5-strip PBR Hair Strand Atlas (glTF `MASK` / Godot `Alpha Hash`), and 3–5 auxiliary physics chains (`<prefix>_spring_bones.json` for Godot `SpringBoneSimulator3D`).
```pwsh
python ...\equip_fitter.py hair-build `
  --hair-shell "<HAIR_SHELL.glb>" `
  --character "<RIGGED_HERO.glb>" `
  --output "<HAIR.glb>" `
  [--style auto|short_layered|long_halfup] `
  [--color "#221C19"] [--atlas-res 2048] [--scale-mult 1.03] [--alpha-threshold 0.35] `
  [--merged-output "<HERO_WITH_HAIR.glb>"] `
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

### `bake` — Cycles GPU/CPU Cage High-to-Low PBR Baker
Bake OpenGL tangent-space `normal`, `albedo`, `roughness`, `metallic`, and `ao` PNGs from a high-poly source onto a UV-unwrapped low-poly target, optionally binding them (with packed glTF ORM) back onto the low-poly mesh while preserving armature and skinning weights.
```pwsh
python ...\equip_fitter.py bake `
  --high "<HIGH_POLY>" `
  --low "<LOW_POLY>" `
  --out-dir "<MAPS_DIR>" `
  [--prefix "<NAME>"] `
  [--res 1024|2048|4096] [--device auto|gpu|cpu] `
  [--cage-extrusion <METERS>] [--max-ray-distance <METERS>] [--margin <PX>] [--samples <N>] `
  [--maps normal,albedo,roughness,metallic,ao] `
  [--pack-glb "<BAKED_LOW.glb>"] `
  [--save-blend "<OUT.blend>"]
```

### `render-qa` — Decoupled Studio QA Renderer
Render high-resolution multi-panel QA sheets with a multi-reflector procedural studio dome (or external `--hdri <.hdr/.exr>`) using EEVEE or Cycles.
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
Clean coarse `32³` voxel faceting on watertight high-poly sculpts (e.g. bald heads/busts) before re-texturing or Cycles baking: slices wafer-thin pedestal bottoms flat (`--bottom-slice-frac 0.11`) and caps watertight before uniform Voxel Remesh, smooths cranium/cheeks/back while protecting eyes/nose/lips/ears via `SmoothMask`, and unwraps into a seamless 2-island UV (`head_2island`: 1 continuous head island with a single back midline seam + 1 flat bottom cap).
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

### `rig-audit` — Dynamic Skinning, Weight Hygiene, Mirror Symmetry & Regression Auditor
Non-destructive quantitative verification for rigged `.glb`/`.fbx`/`.blend` characters and fitted `armor_suit` meshes across any supported skeleton (`RigAdapter` resolves bone names automatically):
- `islands`: UV-seam-welded stray weight island detection plus Godot/glTF per-vertex influence hygiene (`unweighted_verts`, `max_influences_per_vert`, `verts_gt_4_influences`, `verts_gt_8_influences`).
- `weights`: across-joint proximal bone leakage check across all major limb joints (or deep per-bone pull breakdown with `--focus-bone`), plus in-memory `--drop-weight "bone_regex[@ref_bone:start_mm[:end_mm]]"` ablation to falsify suspected bones before editing weights.
- `mirror`: bilateral one-sided element check, rest shape gap, mirrored weight gap, and posed limb symmetry sweep.
- `scan`: automated anatomical stress-pose sweep (`--preset auto` tests shoulder + hip presets, or `--preset shoulder|hip`, `--sweep`, `--action`) flagging thinning, thickening, whole-segment girth collapse, isolated spikes, edge stretching, unintended distant drag, and frame pops. Pass `--shots N --out-dir <DIR>` to render Workbench clay + oblique wireframe + rest hotspot contact sheets (`spots_p*.png` / `mirror_p*.png`) for independent visual QA.
- `dump` / `diff`: save baseline poses with `--dump <base.npz>` before edits, then pass `--against <base.npz> --intend "<bone_regex>"` afterward to isolate planned vs unplanned vertex regressions.
```pwsh
python ...\equip_fitter.py rig-audit `
  --input "<RIGGED_ASSET.glb>" `
  [--checks all|islands,weights,mirror,scan,diff] `
  [--preset auto|shoulder|hip|none] [--fast-preset] `
  [--focus-bone "<BONE_OR_ROLE>" --expect "<REGEX>"] `
  [--drop-weight "<BONE_REGEX[@REF_BONE:START_MM[:END_MM]]>"] `
  [--shots 6 --out-dir "<AUDIT_DIR>"] `
  [--dump "<BASE.npz>" | --against "<BASE.npz>" --intend "<REGEX>"]
```

### `anim-audit` — Frame-by-Frame Motion-Curve & Clip Quality Auditor
Quantitative animation auditor supporting both full skinned rigs and skeleton-only Godot AnimationLibrary GLBs (direct output of `anim-prep`), with full Blender 5.3 Slotted Actions & NLA support:
- Audits one `--action` or every clip in the file automatically.
- Measures loop seam error (`loop_seam_p95_mm` / `loop_seam_max_mm` and flags `_Loop` clips with boundary pops), In-Place root drift & treadmill belt speed, stance foot slide, swing clearance & ground penetration, pelvis/head bob & double-dip, dead frozen holds, simultaneous robotic starts/stops, deform-bone joint jerk peaks, and (when skinned) bone-local skin jerk peaks.
- Writes per-clip `motion_<clip>.png` curve charts, `motion_<clip>.csv`, and `anim_audit_report.json` when `--out-dir` is given, and compares before/after metrics via `--against <old_report.json>`.
```pwsh
python ...\equip_fitter.py anim-audit `
  --input "<ANIM_LIB_OR_CHAR.glb>" `
  [--action "<CLIP_NAME>"] `
  [--out-dir "<AUDIT_DIR>"] `
  [--ground-mm <MM>] [--contact-mm 12.0] `
  [--against "<OLD_REPORT.json>"]
```

### `qa-brief` — Independent Visual QA Prompt Generator
```pwsh
python ...\equip_fitter.py qa-brief `
  --image "<QA_RENDER.png>" `
  [--template equipment|character|animation|rig_audit] `
  [--meta-json "<SOCKET_OR_REPORT_JSON>"] `
  [--concept "<REFERENCE_IMAGE>"] `
  [--criteria "<EXTRA_CRITERIA>"]
```
`--wear-png` and `--socket-json` remain accepted aliases for `--image` and `--meta-json`.

---

## 3. Production & QA Guardrails

- **Rigging full-body characters (`direct-rig`)**: Verify the source mesh has clean underarm and inner-thigh separation (run `smooth-sculpt --mode organic` first if minor underarm lumps remain), then rig directly with `direct-rig` to preserve original facial likeness, 5-finger hands, and baked PBR textures (`--target-tris` around `48000–55000` preserves head/face fidelity while keeping body budgets lean). If `rig-audit` still flags elevated cross-joint weight leaks or axillary drag, refine weights in place via cloud `colab-rig` `mode="skin_only"` without altering the 53-bone skeleton.
- **Dense high-poly remeshing (>200k faces)**: Use `smooth-sculpt` (uniform volume-preserving `voxel_remesh` + regional smooth) rather than running `QuadriFlow` directly on raw 1M+ face meshes. Slice bust bases cleanly with `--bottom-slice-frac 0.11` (keep within `0.10–0.12`) to prevent thin-rim voxel pinholes.
- **Watertightness checks on UV-mapped `.glb` files**: Gate on `welded_non_manifold_edges == 0` in `inspect` output. Raw `non_manifold_edges` reflects normal glTF 2.0 vertex splitting along UV seams (`2 × uv_seam_edges`).
- **Dynamic skinning verification (`rig-audit`)**:
  - **Prioritize natural form over artificial surface separation**: tight joint creases naturally bring surfaces into contact; avoid hollowing volume or introducing visible gaps purely to reduce face intersection counts.
  - **Falsify root causes before editing weights**: when a pinch, pull, or collapse appears, run `rig-audit --checks weights,scan --drop-weight "<suspected_bone>@<joint>:15"` to confirm the defect disappears when that bone's influence is removed.
  - **Check symmetry and unintended regressions**: save a baseline with `--dump` before modifying weights, then run `--checks mirror,diff --against <base.npz> --intend "<edited_region>"` to catch bilateral drift and collateral deformation.
  - **Fix issues at their source layer**: repair rig or skinning defects discovered during playback in the rig asset rather than masking them inside animation clips.
- **Quantitative CLI audit + independent visual sign-off**: Use `inspect`, `rig-audit`, and `anim-audit` for deterministic numeric gating and hotspot capture, and dispatch `qa-brief` (`equipment`, `character`, `animation`, or `rig_audit`) to a fresh independent visual reviewer subagent for final visual verification.
