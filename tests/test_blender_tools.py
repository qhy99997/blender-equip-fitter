"""
End-to-end headless Blender 5.3.1 integration test suite for `blender-equip-fitter`.

Run with:
    python -m unittest discover -s C:\\Users\\12050\\Documents\\tools\\blender-equip-fitter\\tests -v
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CLI_SCRIPT = ROOT_DIR / "client" / "equip_fitter.py"
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLES_DIR = ROOT_DIR / "samples"
TMP_DIR = Path(__file__).resolve().parent / "_tmp"
VERIFY_DIR = Path(__file__).resolve().parent / "last_verify_outputs"

HERO_MALE_GLB = Path(r"C:\Users\12050\Documents\1Project\FND\src\Fnd.Client.Godot\Assets\Characters\HeroMale\HeroMale.glb")
REF_MANNEQUIN_GLB = ASSETS_DIR / "standard_humanoid_ref.glb"
SAMPLE_SWORD_GLB = SAMPLES_DIR / "iron_runeblade_fitted.glb"
SAMPLE_ARMOR_GLB = ASSETS_DIR / "armor_heavy_template.glb"


def run_cli(*args: str, parse_json: bool = True) -> dict | str:
    cmd = [sys.executable, str(CLI_SCRIPT), *args]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    if not parse_json:
        return proc.stdout
    return json.loads(proc.stdout)


def find_blender_bin() -> str:
    sys.path.insert(0, str(ROOT_DIR / "client"))
    import equip_fitter
    return equip_fitter.find_blender()


def read_png_dimensions(png_path: Path) -> tuple[int, int]:
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"{png_path} is not a valid PNG")
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def run_blender_expr(expr: str) -> str:
    blender = find_blender_bin()
    proc = subprocess.run([blender, "--background", "--python-expr", expr], text=True, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Blender expr failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc.stdout


class TestBlenderEquipFitter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        VERIFY_DIR.mkdir(parents=True, exist_ok=True)

    def test_01_params_and_qa_brief(self) -> None:
        reg = run_cli("params")
        self.assertEqual(reg["tool"], "blender-equip-fitter")
        for sub in (
            "inspect", "fit", "bake", "render-qa", "smooth-sculpt",
            "direct-rig", "rig-normalize", "partition-body",
            "hair-build", "anim-prep", "rig-audit", "anim-audit",
        ):
            self.assertIn(sub, reg["subcommands"])
        self.assertNotIn("character-wrap", reg["subcommands"])
        self.assertNotIn("build-ref", reg["subcommands"])
        for profile in ("godot_humanoid", "mpfb_game_engine", "cc4_cc5", "ue_mannequin", "mixamo", "vroid", "rigify"):
            self.assertIn(profile, reg["supported_rig_profiles"])

        for tmpl in ("equipment", "character", "animation", "rig_audit"):
            brief = run_cli("qa-brief", "--image", "test.png", "--template", tmpl, parse_json=False)
            self.assertNotIn("1.80m", brief)
            self.assertNotIn("dark-fantasy", brief.lower())

    def test_02_inspect_fnd_hero_and_ref_mannequin(self) -> None:
        # 1. Inspect bundled static standard_humanoid_ref.glb
        ref_rep = run_cli("inspect", "--input", str(REF_MANNEQUIN_GLB))
        self.assertTrue(ref_rep["ok"])
        self.assertEqual(ref_rep["rig_profile"], "mpfb_game_engine")
        self.assertAlmostEqual(ref_rep["height_m"], 1.80, delta=0.03)
        self.assertAlmostEqual(ref_rep["foot_sole_z_m"], 0.0, delta=0.02)
        self.assertGreaterEqual(ref_rep["armature"]["bone_count"], 50)
        self.assertTrue(ref_rep["armature"]["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(ref_rep["armature"]["fk_foot_check"]["right_fk_ok"])

        # 2. Inspect FND HeroMale.glb (read-only) if present on disk
        if HERO_MALE_GLB.exists():
            hero_rep = run_cli("inspect", "--input", str(HERO_MALE_GLB))
            self.assertTrue(hero_rep["ok"])
            self.assertEqual(hero_rep["rig_profile"], "godot_humanoid")
            self.assertGreater(hero_rep["totals"]["verts"], 5000)
            self.assertGreater(hero_rep["height_m"], 1.0)
            self.assertTrue(hero_rep["armature"]["fk_foot_check"]["left_fk_ok"])
            self.assertTrue(hero_rep["armature"]["fk_foot_check"]["right_fk_ok"])

    def test_04_render_qa_face_and_turnaround(self) -> None:
        face_png = VERIFY_DIR / "ref_mannequin_face_closeup.png"
        turn_png = VERIFY_DIR / "ref_mannequin_turnaround.png"

        r1 = run_cli(
            "render-qa",
            "--input", str(REF_MANNEQUIN_GLB),
            "--out", str(face_png),
            "--preset", "face_closeup",
            "--res", "1024",
            "--engine", "eevee",
        )
        self.assertTrue(r1["ok"])
        self.assertTrue(face_png.exists())
        self.assertEqual(read_png_dimensions(face_png), (1024, 1024))

        r2 = run_cli(
            "render-qa",
            "--input", str(REF_MANNEQUIN_GLB),
            "--out", str(turn_png),
            "--preset", "character_turnaround",
            "--res", "1024",
            "--engine", "eevee",
            "--save-blend", str(TMP_DIR / "turnaround_scene.blend"),
        )
        self.assertTrue(r2["ok"])
        self.assertTrue(turn_png.exists())
        self.assertTrue((TMP_DIR / "turnaround_scene.blend").exists())
        self.assertEqual(read_png_dimensions(turn_png), (1024, 1024))

        # Verify non-blank pixel variance on both renders via Blender image buffer
        out = run_blender_expr(
            "import bpy, numpy as np\n"
            f"for p in [r'{face_png}', r'{turn_png}']:\n"
            "    im = bpy.data.images.load(p)\n"
            "    arr = np.empty(im.size[0]*im.size[1]*4, dtype=np.float32)\n"
            "    im.pixels.foreach_get(arr)\n"
            "    std = float(arr.reshape((-1, 4))[:, :3].std())\n"
            "    print('IMG_STD:', p, round(std, 4))\n"
            "    assert std > 0.02, f'Render too flat: {std}'\n"
        )
        self.assertIn("IMG_STD:", out)

    def test_05_fit_mpfb_and_fnd_godot_rig_split_parts_and_flags(self) -> None:
        # 1. Weapon fit on FND Godot rig (HeroMale.glb) with wear-test + preserve-seams + keep-quads
        sword_out = TMP_DIR / "sword_on_hero.glb"
        res_w = run_cli(
            "fit",
            "--input", str(SAMPLE_SWORD_GLB),
            "--slot", "weapon_1h",
            "--output", str(sword_out),
            "--mannequin", str(HERO_MALE_GLB),
            "--preserve-seams",
            "--keep-quads",
            "--wear-test",
            "--save-blend", str(TMP_DIR / "sword_on_hero.blend"),
        )
        self.assertTrue(res_w["ok"])
        self.assertTrue(sword_out.exists())
        self.assertTrue(Path(res_w["wear_test_png"]).exists())
        self.assertTrue((TMP_DIR / "sword_on_hero.blend").exists())

        # 2. Armor suit on MPFB2 rig with --split-parts (neck-liner OFF by default!)
        armor_mpfb_out = TMP_DIR / "armor_mpfb.glb"
        res_m = run_cli(
            "fit",
            "--input", str(SAMPLE_ARMOR_GLB),
            "--slot", "armor_suit",
            "--output", str(armor_mpfb_out),
            "--mannequin", str(REF_MANNEQUIN_GLB),
            "--split-parts",
            "--target-tris", "6000",
        )
        self.assertTrue(res_m["ok"])
        self.assertFalse(res_m["neck_liner_added"])
        for part in ("chest", "gloves", "legs", "boots"):
            self.assertIn(part, res_m["split_parts"], f"MPFB2 missing split part {part}")
            self.assertGreater(res_m["split_parts"][part]["tris"], 0)
            self.assertTrue(Path(res_m["split_parts"][part]["glb"]).exists())

        # Verify DarkMailNeckLiner is NOT injected when --neck-liner is omitted
        ins_mpfb = run_cli("inspect", "--input", str(armor_mpfb_out))
        mat_names = {m["name"] for mesh in ins_mpfb["meshes"] for m in mesh["materials"]}
        self.assertNotIn("DarkMailNeckLiner", mat_names)

        # Verify DarkMailNeckLiner IS injected when --neck-liner is explicitly enabled
        armor_liner_out = TMP_DIR / "armor_mpfb_liner.glb"
        res_liner = run_cli(
            "fit",
            "--input", str(SAMPLE_ARMOR_GLB),
            "--slot", "armor_suit",
            "--output", str(armor_liner_out),
            "--mannequin", str(REF_MANNEQUIN_GLB),
            "--neck-liner",
            "--target-tris", "6000",
        )
        self.assertTrue(res_liner["ok"])
        self.assertTrue(res_liner["neck_liner_added"])
        ins_liner = run_cli("inspect", "--input", str(armor_liner_out))
        liner_mats = {m["name"] for mesh in ins_liner["meshes"] for m in mesh["materials"]}
        self.assertIn("DarkMailNeckLiner", liner_mats)

        # 3. Armor suit on FND HeroMale.glb (Godot/Quaternius rig) with --split-parts!
        armor_hero_out = TMP_DIR / "armor_hero.glb"
        res_h = run_cli(
            "fit",
            "--input", str(SAMPLE_ARMOR_GLB),
            "--slot", "armor_suit",
            "--output", str(armor_hero_out),
            "--mannequin", str(HERO_MALE_GLB),
            "--split-parts",
            "--target-tris", "6000",
        )
        self.assertTrue(res_h["ok"])
        self.assertEqual(res_h["rig_profile"], "godot_humanoid")
        self.assertFalse(res_h["neck_liner_added"])
        for part in ("chest", "gloves", "legs", "boots"):
            self.assertIn(part, res_h["split_parts"], f"HeroMale missing split part {part}: {res_h['split_parts']}")
            self.assertGreater(res_h["split_parts"][part]["tris"], 0)
            self.assertTrue(Path(res_h["split_parts"][part]["glb"]).exists())

        # 4. Verify --no-join-meshes preserves submeshes & dark_fantasy protects dielectric metallic <= 0.35
        multi_in = TMP_DIR / "multi_submesh_pbr.glb"
        multi_out = TMP_DIR / "multi_submesh_fitted.glb"
        run_blender_expr(
            "import bpy, numpy as np\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0, 0, 0.2))\n"
            "a = bpy.context.active_object; a.name = 'PartA'\n"
            "bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, location=(0, 0, 0.65))\n"
            "b = bpy.context.active_object; b.name = 'PartB'\n"
            "mat = bpy.data.materials.new('MixMat'); mat.use_nodes = True\n"
            "nt = mat.node_tree\n"
            "bsdf = next(n for n in nt.nodes if n.bl_idname=='ShaderNodeBsdfPrincipled')\n"
            "img = bpy.data.images.new('ORM', width=32, height=32, alpha=False)\n"
            "img.colorspace_settings.name = 'Non-Color'\n"
            "arr = np.zeros((32, 32, 4), dtype=np.float32)\n"
            "arr[:, :, 0] = 1.0; arr[:, :, 1] = 0.6; arr[:, :, 3] = 1.0\n"
            "arr[:16, :, 2] = 0.20\n"  # non-metallic pixel <= 0.35
            "arr[16:, :, 2] = 0.70\n"  # metallic pixel > 0.35
            "img.pixels.foreach_set(arr.ravel()); img.pack()\n"
            "tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img\n"
            "sep = nt.nodes.new('ShaderNodeSeparateColor')\n"
            "nt.links.new(tex.outputs['Color'], sep.inputs['Color'])\n"
            "nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])\n"
            "nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])\n"
            "a.data.materials.append(mat); b.data.materials.append(mat)\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{multi_in}', export_format='GLB')\n"
        )
        res_multi = run_cli(
            "fit",
            "--input", str(multi_in),
            "--slot", "prop",
            "--output", str(multi_out),
            "--target-tris", "0",
            "--no-join-meshes",
            "--pbr-mode", "dark_fantasy",
        )
        self.assertTrue(res_multi["ok"])
        self.assertEqual(len(res_multi["submesh_names"]), 2)
        # Inspect exported ORM texture to verify dielectric 0.20 was NOT amplified while 0.70 WAS amplified!
        run_blender_expr(
            "import bpy, numpy as np\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{multi_out}')\n"
            "imgs = [im for im in bpy.data.images if im.size[0] == 32]\n"
            "assert imgs, 'No 32x32 ORM image found'\n"
            "arr = np.empty(32*32*4, dtype=np.float32)\n"
            "imgs[0].pixels.foreach_get(arr)\n"
            "bch = arr.reshape((32, 32, 4))[:, :, 2]\n"
            "low_val = float(np.median(bch[:16, :]))\n"
            "hi_val = float(np.median(bch[16:, :]))\n"
            "print('MET_CHECK:', round(low_val, 3), round(hi_val, 3))\n"
            "assert abs(low_val - 0.20) < 0.02, f'Dielectric pixel amplified: {low_val}'\n"
            "assert hi_val > 0.75, f'Metallic pixel not amplified: {hi_val}'\n"
        )

    def test_06_bake_high_to_low_cycles_and_pack_glb(self) -> None:
        high_glb = TMP_DIR / "synth_high.glb"
        low_glb = TMP_DIR / "synth_low_rigged.glb"
        bake_dir = TMP_DIR / "baked_maps"
        packed_glb = TMP_DIR / "synth_low_baked.glb"

        # Generate synthetic sculpted high-poly bumpy sphere + smooth rigged low-poly sphere
        run_blender_expr(
            "import bpy, math\n"
            "from mathutils import Vector\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            # High-poly bumpy sphere with patterned PBR colors
            "bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.5, location=(0,0,0.5))\n"
            "hi = bpy.context.active_object; hi.name = 'HighSphere'\n"
            "for v in hi.data.vertices:\n"
            "    n = (v.co - Vector((0,0,0.5))).normalized()\n"
            "    bump = 0.03 * math.sin(n.x * 16.0) * math.cos(n.y * 16.0) + 0.02 * math.sin(n.z * 20.0)\n"
            "    v.co += n * bump\n"
            "hi.data.update()\n"
            "hi.data.polygons.foreach_set('use_smooth', [True]*len(hi.data.polygons))\n"
            "mat = bpy.data.materials.new('HighMat'); mat.use_nodes = True\n"
            "nt = mat.node_tree\n"
            "bsdf = next(n for n in nt.nodes if n.bl_idname=='ShaderNodeBsdfPrincipled')\n"
            "chk = nt.nodes.new('ShaderNodeTexChecker')\n"
            "chk.inputs['Scale'].default_value = 8.0\n"
            "chk.inputs['Color1'].default_value = (0.75, 0.22, 0.12, 1.0)\n"
            "chk.inputs['Color2'].default_value = (0.18, 0.45, 0.72, 1.0)\n"
            "nt.links.new(chk.outputs['Color'], bsdf.inputs['Base Color'])\n"
            "bsdf.inputs['Roughness'].default_value = 0.35\n"
            "bsdf.inputs['Metallic'].default_value = 0.65\n"
            "hi.data.materials.append(mat)\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{high_glb}', export_format='GLB')\n"
            # Low-poly rigged smooth sphere
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "arm_d = bpy.data.armatures.new('Rig'); arm = bpy.data.objects.new('Rig', arm_d)\n"
            "bpy.context.collection.objects.link(arm)\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "eb = arm_d.edit_bones.new('Root'); eb.head = (0,0,0); eb.tail = (0,0,0.5)\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.5, location=(0,0,0.5))\n"
            "lo = bpy.context.active_object; lo.name = 'LowSphere'\n"
            "lo.data.polygons.foreach_set('use_smooth', [True]*len(lo.data.polygons))\n"
            "vg = lo.vertex_groups.new(name='Root')\n"
            "vg.add([v.index for v in lo.data.vertices], 1.0, 'REPLACE')\n"
            "lo.parent = arm\n"
            "m = lo.modifiers.new('Armature', 'ARMATURE'); m.object = arm\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{low_glb}', export_format='GLB', export_skins=True)\n"
        )

        res = run_cli(
            "bake",
            "--high", str(high_glb),
            "--low", str(low_glb),
            "--out-dir", str(bake_dir),
            "--prefix", "sphere",
            "--res", "1024",
            "--cage-extrusion", "0.08",
            "--samples", "8",
            "--maps", "normal,albedo,roughness,metallic,ao",
            "--pack-glb", str(packed_glb),
            "--save-blend", str(TMP_DIR / "bake_scene.blend"),
        )
        self.assertTrue(res["ok"])
        self.assertTrue(packed_glb.exists())
        self.assertTrue((TMP_DIR / "bake_scene.blend").exists())

        for mname in ("normal", "albedo", "roughness", "metallic", "ao"):
            mp = Path(res["maps"][mname])
            self.assertTrue(mp.exists(), f"Missing baked map {mname}")
            self.assertEqual(read_png_dimensions(mp), (1024, 1024))

        # Verify non-flat normal, albedo, and ao
        self.assertGreater(res["map_stats"]["normal"]["std"], 0.01)
        self.assertGreater(res["map_stats"]["albedo"]["std"], 0.02)
        self.assertGreater(res["map_stats"]["ao"]["max"], 0.2)

        # Save normal map artifact for parent visual inspection
        shutil.copy2(res["maps"]["normal"], VERIFY_DIR / "bake_normal.png")

        # Verify packed GLB preserved skinning & armature!
        ins = run_cli("inspect", "--input", str(packed_glb))
        self.assertTrue(ins["ok"])
        self.assertEqual(ins["totals"]["armature_count"], 1)
        self.assertTrue(ins["meshes"][0]["has_valid_skin_weights"])
        self.assertEqual(ins["meshes"][0]["unweighted_verts"], 0)

    def test_07_anim_prep_inplace_ik_strip_and_loop_suffix(self) -> None:
        raw_anim_glb = TMP_DIR / "raw_anim_with_drift_and_ik.glb"
        clean_anim_glb = TMP_DIR / "clean_anim_library.glb"

        # Create synthetic Godot-like armature with Root, Hips, Legs, Feet (FK) + orphan ik_foot_l,
        # and 2 actions ("Idle" with XY root drift + Z bob, "Attack" with XY drift).
        run_blender_expr(
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "arm_d = bpy.data.armatures.new('HeroRig')\n"
            "arm = bpy.data.objects.new('HeroRig', arm_d)\n"
            "bpy.context.collection.objects.link(arm)\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "def add_b(name, h, t, parent=None):\n"
            "    b = arm_d.edit_bones.new(name); b.head = h; b.tail = t\n"
            "    if parent: b.parent = parent\n"
            "    return b\n"
            "b_root = add_b('Root', (0,0,0), (0,0,0.2))\n"
            "b_hips = add_b('Hips', (0,0,0.95), (0,0,1.10), b_root)\n"
            "b_sp = add_b('Spine', (0,0,1.10), (0,0,1.45), b_hips)\n"
            "b_ul = add_b('LeftUpperArm', (0.18,0,1.42), (0.42,0,1.35), b_sp)\n"
            "add_b('LeftLowerArm', (0.42,0,1.35), (0.65,0,1.28), b_ul)\n"
            "b_ll_u = add_b('LeftUpperLeg', (0.10,0,0.90), (0.10,0,0.48), b_hips)\n"
            "b_ll_l = add_b('LeftLowerLeg', (0.10,0,0.48), (0.10,0,0.08), b_ll_u)\n"
            "add_b('LeftFoot', (0.10,0,0.08), (0.10,-0.12,0.02), b_ll_l)\n"
            "b_rl_u = add_b('RightUpperLeg', (-0.10,0,0.90), (-0.10,0,0.48), b_hips)\n"
            "b_rl_l = add_b('RightLowerLeg', (-0.10,0,0.48), (-0.10,0,0.08), b_rl_u)\n"
            "add_b('RightFoot', (-0.10,0,0.08), (-0.10,-0.12,0.02), b_rl_l)\n"
            "add_b('ik_foot_l', (0.10,0,0.0), (0.10,-0.15,0.0), b_root)\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "arm.animation_data_create()\n"
            "def make_clip(name, drift_x, drift_y, bob_z):\n"
            "    act = bpy.data.actions.new(name)\n"
            "    arm.animation_data.action = act\n"
            "    for fr, t in ((1, 0.0), (15, 0.5), (30, 1.0)):\n"
            # Note: Hips bone points +Z, so bone local +Y is World +Z (vertical bob), local X/Z are horizontal!
            "        arm.pose.bones['Hips'].location = (drift_x * t, bob_z * (1.0 - abs(2*t - 1.0)), drift_y * t)\n"
            "        arm.pose.bones['Hips'].keyframe_insert('location', frame=fr)\n"
            "        arm.pose.bones['ik_foot_l'].location = (0.2 * t, 0.0, 0.0)\n"
            "        arm.pose.bones['ik_foot_l'].keyframe_insert('location', frame=fr)\n"
            "    tr = arm.animation_data.nla_tracks.new(); tr.name = name\n"
            "    st = tr.strips.new(name, 1, act); st.name = name\n"
            "    arm.animation_data.action = None\n"
            "make_clip('Idle', 1.5, 2.0, 0.12)\n"
            "make_clip('Attack', 0.8, 1.2, 0.08)\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{raw_anim_glb}', export_format='GLB', export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True)\n"
        )

        res = run_cli(
            "anim-prep",
            "--input", str(raw_anim_glb),
            "--output", str(clean_anim_glb),
            "--loop-clips", "Idle",
            "--save-blend", str(TMP_DIR / "clean_anim.blend"),
        )
        self.assertTrue(res["ok"])
        self.assertTrue(clean_anim_glb.exists())
        self.assertTrue((TMP_DIR / "clean_anim.blend").exists())
        self.assertIn("ik_foot_l", res["removed_ik_bones"])
        self.assertTrue(res["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(res["fk_foot_check"]["right_fk_ok"])

        clips_by_name = {c["name"]: c for c in res["clips"]}
        self.assertIn("Idle_Loop", clips_by_name)
        self.assertIn("Attack", clips_by_name)
        self.assertTrue(clips_by_name["Idle_Loop"]["is_loop"])
        self.assertFalse(clips_by_name["Attack"]["is_loop"])

        idle_rm = clips_by_name["Idle_Loop"]["root_motion"]
        self.assertGreater(idle_rm["max_original_horizontal_m"], 1.0)
        self.assertLess(idle_rm["max_residual_horizontal_m"], 1e-4)
        self.assertAlmostEqual(idle_rm["vertical_bob_range_m"], 0.12, delta=0.01)

        # Re-inspect exported GLB to verify ik_foot_l is gone and Idle_Loop is present
        ins = run_cli("inspect", "--input", str(clean_anim_glb))
        self.assertTrue(ins["ok"])
        self.assertEqual(ins["armature"]["orphan_ik_bones"], [])
        anim_names = {a["name"] for a in ins["animations"]}
        self.assertIn("Idle_Loop", anim_names)
        self.assertIn("Attack", anim_names)

    def test_08_smooth_sculpt_head_bust_zero_pinholes_and_2island_uv(self) -> None:
        raw_head_glb = TMP_DIR / "synth_faceted_head_bust.glb"
        clean_head_glb = TMP_DIR / "synth_silky_head_bust.glb"
        clean_head_blend = TMP_DIR / "synth_silky_head_bust.blend"

        # Synthesize a faceted watertight head bust with a nose protrusion on -Y, two ears on +-X,
        # cranium faceting bumps on the back/top/cheeks, and a flared thin collarbone skirt at the bottom.
        run_blender_expr(
            "import bpy, math\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48, radius=0.42, location=(0, 0, 0.50))\n"
            "obj = bpy.context.active_object; obj.name = 'FacetedHeadBust'\n"
            "bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)\n"
            "for v in obj.data.vertices:\n"
            "    x, y, z = v.co.x, v.co.y, v.co.z\n"
            "    # Taper lower neck & add thin collarbone skirt near bottom\n"
            "    if z < 0.28:\n"
            "        t = (0.28 - z) / 0.20\n"
            "        x *= (1.0 + 0.35 * max(0.0, t - 0.3))\n"
            "        y *= (0.75 + 0.10 * t)\n"
            "    # Nose ridge on -Y at mid height (protected facial zone)\n"
            "    nose = 0.09 * math.exp(-((x / 0.05) ** 2 + ((z - 0.50) / 0.06) ** 2)) if y < -0.20 else 0.0\n"
            "    # Ear lobes on +-X (protected ear zone)\n"
            "    ear = 0.055 * math.exp(-(((abs(x) - 0.38) / 0.06) ** 2 + ((z - 0.52) / 0.07) ** 2 + ((y - 0.02) / 0.08) ** 2))\n"
            "    # Coarse blocky faceting noise on cranium/back/cheeks (y > -0.15 or z > 0.72)\n"
            "    facet = 0.018 * math.sin(x * 32.0) * math.cos(y * 32.0) * math.sin(z * 32.0)\n"
            "    r = math.sqrt(x*x + y*y + (z - 0.50)**2) + 1e-6\n"
            "    v.co.x = x + (ear * (1.0 if x >= 0 else -1.0)) + facet * (x / r)\n"
            "    v.co.y = y - nose + facet * (y / r)\n"
            "    v.co.z = z + facet * ((z - 0.50) / r)\n"
            "obj.data.update()\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{raw_head_glb}', export_format='GLB')\n"
        )

        res = run_cli(
            "smooth-sculpt",
            "--input", str(raw_head_glb),
            "--output", str(clean_head_glb),
            "--mode", "head_bust",
            "--bottom-slice-frac", "0.11",
            "--voxel-rel", "0.014",
            "--save-blend", str(clean_head_blend),
        )
        self.assertTrue(res["ok"])
        self.assertTrue(clean_head_glb.exists())
        self.assertTrue(clean_head_blend.exists())
        self.assertEqual(res["front_sign"], -1.0)
        self.assertEqual(res["non_manifold_edges"], 0)
        self.assertEqual(res["boundary_edges"], 0)
        self.assertTrue(res["is_watertight"])
        self.assertEqual(res["uv_islands"], 2, f"Expected 2 clean UV islands (head + bottom cap), got {res['uv_islands']}")
        self.assertGreater(res["uv_seam_edges"], 10)
        self.assertGreater(res["mask_stats"]["protected_verts_gt_50pct"], 50)

        # Verify exported GLB is clean, watertight, UV-mapped, and preserves nose sharpness while smoothing cranium
        ins = run_cli("inspect", "--input", str(clean_head_glb))
        self.assertTrue(ins["ok"])
        self.assertEqual(len(ins["meshes"]), 1)
        m = ins["meshes"][0]
        self.assertEqual(m["welded_non_manifold_edges"], 0)
        self.assertEqual(m["non_manifold_edges"], 2 * res["uv_seam_edges"])
        self.assertGreaterEqual(len(m["uv_layers"]), 1)
        self.assertIn("SmoothSculpt_NeutralWhite", [mat["name"] for mat in m["materials"]])

    def test_09_direct_rig_preserve_likeness_and_wrist_hand_swap(self) -> None:
        raw_unrigged_glb = TMP_DIR / "synth_unrigged_character.glb"
        rigged_out_glb = TMP_DIR / "synth_direct_rigged_female.glb"
        rigged_out_blend = TMP_DIR / "synth_direct_rigged_female.blend"

        # Export an unrigged static character mesh (Body + Head joined, armature stripped) to test direct-rig end-to-end
        run_blender_expr(
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{REF_MANNEQUIN_GLB}')\n"
            "for o in list(bpy.data.objects):\n"
            "    if o.type == 'ARMATURE' or o.name == 'Eyes':\n"
            "        bpy.data.objects.remove(o, do_unlink=True)\n"
            "meshes = [o for o in bpy.data.objects if o.type == 'MESH']\n"
            "for m in meshes:\n"
            "    m.modifiers.clear(); m.vertex_groups.clear(); m.parent = None\n"
            "bpy.ops.object.select_all(action='DESELECT')\n"
            "for m in meshes: m.select_set(True)\n"
            "bpy.context.view_layer.objects.active = meshes[0]\n"
            "if len(meshes) > 1: bpy.ops.object.join()\n"
            "bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{raw_unrigged_glb}', export_format='GLB', export_skins=False)\n"
        )

        res = run_cli(
            "direct-rig",
            "--input", str(raw_unrigged_glb),
            "--output", str(rigged_out_glb),
            "--gender", "female",
            "--race", "asian",
            "--height", "1.68",
            "--target-tris", "26000",
            "--save-blend", str(rigged_out_blend),
        )
        self.assertTrue(res["ok"])
        self.assertTrue(rigged_out_glb.exists())
        self.assertTrue(rigged_out_blend.exists())
        self.assertEqual(res["bone_count"], 53)
        self.assertTrue(res["hand_swap"]["swapped"])
        self.assertGreater(res["hand_swap"]["bridged_wrist_faces"]["l"], 10)
        self.assertGreater(res["hand_swap"]["bridged_wrist_faces"]["r"], 10)
        self.assertGreater(res["skinning"]["hand_verts_restored"], 1500)
        self.assertEqual(res["skinning"]["fixed_unweighted"], 0)

        ins = run_cli("inspect", "--input", str(rigged_out_glb))
        self.assertTrue(ins["ok"])
        self.assertEqual(ins["rig_profile"], "mpfb_game_engine")
        self.assertAlmostEqual(ins["height_m"], 1.68, delta=0.015)
        self.assertAlmostEqual(ins["foot_sole_z_m"], 0.0, delta=0.01)
        self.assertEqual(ins["armature"]["bone_count"], 53)
        self.assertTrue(ins["armature"]["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(ins["armature"]["fk_foot_check"]["right_fk_ok"])
        self.assertTrue(ins["meshes"][0]["has_valid_skin_weights"])
        self.assertEqual(ins["meshes"][0]["unweighted_verts"], 0)

    def test_10_rig_audit_clean_defects_falsification_and_regression(self) -> None:
        audit_clean_dir = TMP_DIR / "rig_audit_clean"
        dump_npz = TMP_DIR / "rig_audit_base.npz"
        tampered_blend = TMP_DIR / "rig_audit_tampered.blend"
        diff_dir = TMP_DIR / "rig_audit_diff"

        # 1. Full rig-audit on standard_humanoid_ref.glb (auto-resolves MPFB2 bones + Workbench hotspot sheets)
        res_clean = run_cli(
            "rig-audit",
            "--input", str(REF_MANNEQUIN_GLB),
            "--checks", "all",
            "--fast-preset",
            "--shots", "2",
            "--out-dir", str(audit_clean_dir),
            "--dump", str(dump_npz),
        )
        self.assertTrue(res_clean["ok"])
        self.assertEqual(res_clean["rig_profile"], "mpfb_game_engine")
        self.assertEqual(res_clean["islands"]["influence_stats"]["unweighted_verts"], 0)
        self.assertGreater(res_clean["mirror"]["paired_ratio"], 0.85)
        self.assertGreaterEqual(res_clean["sample_count"], 18)
        self.assertTrue(dump_npz.exists())
        self.assertTrue(Path(res_clean["report_json"]).exists())
        for sheet in res_clean.get("scan", {}).get("shot_sheets", []):
            p = Path(sheet)
            self.assertTrue(p.exists())
            w, h = read_png_dimensions(p)
            self.assertGreater(w, 400)
            self.assertGreater(h, 200)

        # 2. Inject three known defects into a copy of standard_humanoid_ref.glb:
        #    (a) stray weight island: paint hand_r=0.9 onto a small patch on the left thigh
        #    (b) proximal across-joint leak: paint thigh_l=0.45 onto left calf 80-130mm below calf_l head
        #    (c) both are unilateral -> breaks bilateral symmetry & causes unplanned diff outside hand_r
        run_blender_expr(
            "import bpy, numpy as np\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{REF_MANNEQUIN_GLB}')\n"
            "arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')\n"
            "body = bpy.data.objects['Body']\n"
            "vg_hr = body.vertex_groups['hand_r']\n"
            "vg_tl = body.vertex_groups['thigh_l']\n"
            "calf_b = arm.data.bones['calf_l']\n"
            "c_head = arm.matrix_world @ calf_b.head_local\n"
            "c_way = ((arm.matrix_world @ calf_b.tail_local) - c_head).normalized()\n"
            "island_v, leak_v = [], []\n"
            "for v in body.data.vertices:\n"
            "    w = body.matrix_world @ v.co\n"
            "    if w.x > 0.08 and w.y < 0.0 and 0.62 < w.z < 0.72:\n"
            "        island_v.append(v.index)\n"
            "    rel = w - c_head\n"
            "    along = rel.dot(c_way) * 1000.0\n"
            "    aside = (rel - c_way * rel.dot(c_way)).length * 1000.0\n"
            "    if 80.0 < along < 130.0 and aside < 90.0:\n"
            "        leak_v.append(v.index)\n"
            "assert len(island_v) >= 6 and len(leak_v) >= 6, f'Too few verts: {len(island_v)}, {len(leak_v)}'\n"
            "vg_hr.add(island_v, 0.90, 'REPLACE')\n"
            "vg_tl.add(leak_v, 0.45, 'REPLACE')\n"
            f"bpy.ops.wm.save_as_mainfile(filepath=r'{tampered_blend}')\n"
        )

        # 3. Verify rig-audit catches stray island, across-joint leak, mirror asymmetry, and unplanned regression
        res_bad = run_cli(
            "rig-audit",
            "--input", str(tampered_blend),
            "--checks", "islands,weights,mirror,diff",
            "--focus-bone", "LeftLowerLeg",
            "--expect", "calf|foot|ball",
            "--sweep", "LeftLowerLeg:x:0:90:45",
            "--against", str(dump_npz),
            "--intend", "hand_r",
            "--fast-preset",
            "--out-dir", str(diff_dir),
        )
        # Note: when --sweep is set, diff matches labels against dump; verify static + mirror + weights here,
        # and run preset-matched diff right after.
        self.assertTrue(res_bad["ok"])
        island_bones = [item["bone"] for item in res_bad["islands"]["islands"]]
        self.assertIn("hand_r", island_bones, f"Expected hand_r stray island, got {island_bones}")
        self.assertGreaterEqual(res_bad["weights"]["flagged_joint_leaks"], 1)
        leak_entry = next(
            p for p in res_bad["weights"]["across_joint"][0]["proximal_weights"] if p["proximal_bone"] == "thigh_l"
        )
        self.assertGreater(leak_entry["far_peak_gt_50mm"], 0.25)
        self.assertGreaterEqual(res_bad["mirror"]["weight_asymmetry_patches"], 1)
        self.assertGreaterEqual(res_bad["mirror"]["posed_asymmetry_spots"], 1)

        # 4. Falsify proximal thigh_l leak in memory via --drop-weight (must drop far_peak_gt_50mm to 0)
        res_drop = run_cli(
            "rig-audit",
            "--input", str(tampered_blend),
            "--checks", "weights",
            "--focus-bone", "LeftLowerLeg",
            "--drop-weight", "thigh_l@LeftLowerLeg:50",
        )
        self.assertTrue(res_drop["ok"])
        self.assertGreater(res_drop["dropped_weights"][0]["verts_modified"], 5)
        thigh_after = [
            p for p in res_drop["weights"]["across_joint"][0]["proximal_weights"] if p["proximal_bone"] == "thigh_l"
        ]
        self.assertTrue(not thigh_after or thigh_after[0]["far_peak_gt_50mm"] < 0.01)

        # 5. Preset-matched regression diff against baseline dump (unplanned thigh_l leak outside --intend hand_r)
        res_diff = run_cli(
            "rig-audit",
            "--input", str(tampered_blend),
            "--checks", "diff",
            "--fast-preset",
            "--against", str(dump_npz),
            "--intend", "hand_r",
            "--out-dir", str(diff_dir),
        )
        self.assertTrue(res_diff["ok"])
        self.assertGreater(res_diff["diff"]["samples_matched"], 10)
        self.assertGreaterEqual(res_diff["diff"]["unplanned_count"], 1)
        self.assertTrue(Path(res_diff["diff"]["diff_csv"]).exists())

    def test_11_anim_audit_skeleton_only_and_skinned_defects(self) -> None:
        skel_anim_glb = TMP_DIR / "synth_anim_audit_skel.glb"
        skel_out_dir = TMP_DIR / "anim_audit_skel_out"
        skinned_anim_blend = TMP_DIR / "synth_anim_audit_skinned.blend"
        skinned_out_dir = TMP_DIR / "anim_audit_skinned_out"

        # 1. Skeleton-only multi-clip GLB (like anim-prep output):
        #    - Walk_Loop: smooth periodic loop (seam error ~ 0)
        #    - BrokenLoop_Loop: intentional loop seam mismatch + sharp foot snap at frame 12
        run_blender_expr(
            "import bpy, math\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "arm_d = bpy.data.armatures.new('HeroRig')\n"
            "arm = bpy.data.objects.new('HeroRig', arm_d)\n"
            "bpy.context.collection.objects.link(arm)\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "def add_b(name, h, t, parent=None):\n"
            "    b = arm_d.edit_bones.new(name); b.head = h; b.tail = t\n"
            "    if parent: b.parent = parent\n"
            "    return b\n"
            "b_root = add_b('Root', (0,0,0), (0,0,0.2))\n"
            "b_hips = add_b('Hips', (0,0,0.95), (0,0,1.10), b_root)\n"
            "b_sp = add_b('Spine', (0,0,1.10), (0,0,1.45), b_hips)\n"
            "add_b('Head', (0,0,1.52), (0,0,1.72), b_sp)\n"
            "b_ul = add_b('LeftUpperArm', (0.18,0,1.42), (0.38,0,1.25), b_sp)\n"
            "add_b('LeftHand', (0.38,0,1.25), (0.48,0,1.15), b_ul)\n"
            "b_ur = add_b('RightUpperArm', (-0.18,0,1.42), (-0.38,0,1.25), b_sp)\n"
            "add_b('RightHand', (-0.38,0,1.25), (-0.48,0,1.15), b_ur)\n"
            "b_llu = add_b('LeftUpperLeg', (0.10,0,0.90), (0.10,0,0.48), b_hips)\n"
            "b_lll = add_b('LeftLowerLeg', (0.10,0,0.48), (0.10,0,0.08), b_llu)\n"
            "add_b('LeftFoot', (0.10,0,0.08), (0.10,-0.12,0.02), b_lll)\n"
            "b_rlu = add_b('RightUpperLeg', (-0.10,0,0.90), (-0.10,0,0.48), b_hips)\n"
            "b_rll = add_b('RightLowerLeg', (-0.10,0,0.48), (-0.10,0,0.08), b_rlu)\n"
            "add_b('RightFoot', (-0.10,0,0.08), (-0.10,-0.12,0.02), b_rll)\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "arm.animation_data_create()\n"
            "def make_clip(name, broken=False):\n"
            "    act = bpy.data.actions.new(name)\n"
            "    arm.animation_data.action = act\n"
            "    for fr in range(1, 25):\n"
            "        t = (fr - 1) / 23.0\n"
            "        ang = 2.0 * math.pi * t\n"
            "        arm.pose.bones['Hips'].location = (0.0, 0.03 * math.sin(2.0 * ang), 0.0)\n"
            "        arm.pose.bones['Hips'].keyframe_insert('location', frame=fr)\n"
            "        arm.pose.bones['LeftUpperLeg'].rotation_mode = 'XYZ'\n"
            "        arm.pose.bones['RightUpperLeg'].rotation_mode = 'XYZ'\n"
            "        l_rot = 0.35 * math.sin(ang)\n"
            "        if broken:\n"
            "            l_rot += 0.45 * t\n"
            "            if fr == 12:\n"
            "                l_rot += 0.60\n"
            "        arm.pose.bones['LeftUpperLeg'].rotation_euler = (l_rot, 0.0, 0.0)\n"
            "        arm.pose.bones['LeftUpperLeg'].keyframe_insert('rotation_euler', frame=fr)\n"
            "        arm.pose.bones['RightUpperLeg'].rotation_euler = (-0.35 * math.sin(ang), 0.0, 0.0)\n"
            "        arm.pose.bones['RightUpperLeg'].keyframe_insert('rotation_euler', frame=fr)\n"
            "    tr = arm.animation_data.nla_tracks.new(); tr.name = name\n"
            "    st = tr.strips.new(name, 1, act); st.name = name\n"
            "    arm.animation_data.action = None\n"
            "make_clip('Walk_Loop', broken=False)\n"
            "make_clip('BrokenLoop_Loop', broken=True)\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{skel_anim_glb}', export_format='GLB', export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True)\n"
        )

        res_sk = run_cli(
            "anim-audit",
            "--input", str(skel_anim_glb),
            "--out-dir", str(skel_out_dir),
        )
        self.assertTrue(res_sk["ok"])
        self.assertEqual(res_sk["clip_count"], 2)
        by_name = {c["name"]: c for c in res_sk["clips"]}
        self.assertIn("Walk_Loop", by_name)
        self.assertIn("BrokenLoop_Loop", by_name)

        walk = by_name["Walk_Loop"]
        broken = by_name["BrokenLoop_Loop"]
        self.assertEqual(walk["mode"], "skeleton_only")
        self.assertTrue(walk["loop_detected"])
        self.assertLess(walk["loop_seam_p95_mm"], 5.0)
        self.assertFalse(broken["loop_detected"])
        self.assertGreater(broken["loop_seam_p95_mm"], 20.0)
        self.assertTrue(any("loop_clip_seam_mismatch" in w for w in broken["warnings"]))
        self.assertEqual(broken["joint_jerk"]["peaks"][0]["frame"], 12)
        self.assertGreater(broken["joint_jerk"]["peaks"][0]["mm"], 50.0)
        for clip in (walk, broken):
            png = Path(clip["motion_png"])
            self.assertTrue(png.exists())
            w, h = read_png_dimensions(png)
            self.assertEqual(w, 1200)
            self.assertGreater(h, 400)

        # 2. Skinned character with deliberate foot slide during stance + --against comparison
        run_blender_expr(
            "import bpy, math\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{REF_MANNEQUIN_GLB}')\n"
            "arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')\n"
            "arm.animation_data_create()\n"
            "act = bpy.data.actions.new('SlideTest')\n"
            "arm.animation_data.action = act\n"
            "for fr in range(1, 25):\n"
            "    t = (fr - 1) / 23.0\n"
            # Right foot stays on ground while sliding horizontally ~80mm via root/pelvis horizontal drift;
            # Left leg lifts in middle frames to create a clear swing span.
            "    arm.pose.bones['pelvis'].location = (0.0, 0.0, 0.08 * t)\n"
            "    arm.pose.bones['pelvis'].keyframe_insert('location', frame=fr)\n"
            "    lift = max(0.0, math.sin(math.pi * t))\n"
            "    arm.pose.bones['thigh_l'].rotation_mode = 'XYZ'\n"
            "    arm.pose.bones['calf_l'].rotation_mode = 'XYZ'\n"
            "    arm.pose.bones['thigh_l'].rotation_euler = (-0.55 * lift, 0.0, 0.0)\n"
            "    arm.pose.bones['calf_l'].rotation_euler = (0.90 * lift, 0.0, 0.0)\n"
            "    arm.pose.bones['thigh_l'].keyframe_insert('rotation_euler', frame=fr)\n"
            "    arm.pose.bones['calf_l'].keyframe_insert('rotation_euler', frame=fr)\n"
            f"bpy.ops.wm.save_as_mainfile(filepath=r'{skinned_anim_blend}')\n"
        )

        res_skin = run_cli(
            "anim-audit",
            "--input", str(skinned_anim_blend),
            "--out-dir", str(skinned_out_dir),
        )
        self.assertTrue(res_skin["ok"])
        self.assertEqual(res_skin["clip_count"], 1)
        c0 = res_skin["clips"][0]
        self.assertEqual(c0["mode"], "skinned")
        self.assertEqual(c0["foot_measurement_mode"], "mesh_sole")
        self.assertIsNotNone(c0["skin_jerk"])
        self.assertGreater(c0["max_stance_slide_mm"], 35.0)
        self.assertTrue(Path(c0["motion_png"]).exists())

        # Verify --against self-comparison works cleanly
        res_cmp = run_cli(
            "anim-audit",
            "--input", str(skinned_anim_blend),
            "--against", str(res_skin["report_json"]),
            "--no-plots",
        )
        self.assertTrue(res_cmp["ok"])
        self.assertEqual(len(res_cmp["comparison"]), 1)
        self.assertEqual(res_cmp["comparison"][0]["clip"], "SlideTest")

    def test_12_vroid_profile_rig_normalize_and_8region_seamless_partition(self) -> None:
        vroid_in_glb = TMP_DIR / "synth_vroid_character.glb"
        norm_out_glb = TMP_DIR / "synth_vroid_normalized_8part.glb"
        norm_out_blend = TMP_DIR / "synth_vroid_normalized_8part.blend"

        # Synthesize a rigged VRoid (J_Bip_*) humanoid GLB with packed PBR texture + UV,
        # rotated 180 deg (+Y facing), lifted +0.35m, scaled to 1.50m, with >4 weights & tiny noise injected
        run_blender_expr(
            "import bpy, math, numpy as np\n"
            "from mathutils import Euler, Matrix, Vector\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{REF_MANNEQUIN_GLB}')\n"
            "arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')\n"
            "for o in list(bpy.data.objects):\n"
            "    if o.type == 'MESH' and o.name == 'Eyes':\n"
            "        bpy.data.objects.remove(o, do_unlink=True)\n"
            "meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.name in ('Body', 'Head')]\n"
            "bpy.ops.object.select_all(action='DESELECT')\n"
            "for m in meshes: m.select_set(True)\n"
            "bpy.context.view_layer.objects.active = meshes[0]\n"
            "if len(meshes) > 1: bpy.ops.object.join()\n"
            "body = bpy.context.active_object; body.name = 'VRoidBody'\n"
            # Attach a real packed 32x32 PBR texture so texture preservation is verified end-to-end
            "mat = bpy.data.materials.new('VRoidSkinMat'); mat.use_nodes = True\n"
            "nt = mat.node_tree\n"
            "bsdf = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')\n"
            "img = bpy.data.images.new('VRoidAlbedo', width=32, height=32, alpha=False)\n"
            "arr = np.full((32, 32, 4), [0.78, 0.62, 0.52, 1.0], dtype=np.float32)\n"
            "img.pixels.foreach_set(arr.ravel()); img.pack()\n"
            "tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img\n"
            "nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])\n"
            "body.data.materials.clear(); body.data.materials.append(mat)\n"
            # Rename MPFB2 bones & vertex groups to VRoid J_Bip_* standard
            "mpfb_to_vroid = {\n"
            "    'pelvis': 'J_Bip_C_Hips', 'spine_01': 'J_Bip_C_Spine', 'spine_02': 'J_Bip_C_Chest',\n"
            "    'spine_03': 'J_Bip_C_UpperChest', 'neck_01': 'J_Bip_C_Neck', 'head': 'J_Bip_C_Head',\n"
            "    'clavicle_l': 'J_Bip_L_Shoulder', 'upperarm_l': 'J_Bip_L_UpperArm',\n"
            "    'lowerarm_l': 'J_Bip_L_LowerArm', 'hand_l': 'J_Bip_L_Hand',\n"
            "    'clavicle_r': 'J_Bip_R_Shoulder', 'upperarm_r': 'J_Bip_R_UpperArm',\n"
            "    'lowerarm_r': 'J_Bip_R_LowerArm', 'hand_r': 'J_Bip_R_Hand',\n"
            "    'thigh_l': 'J_Bip_L_UpperLeg', 'calf_l': 'J_Bip_L_LowerLeg',\n"
            "    'foot_l': 'J_Bip_L_Foot', 'ball_l': 'J_Bip_L_ToeBase',\n"
            "    'thigh_r': 'J_Bip_R_UpperLeg', 'calf_r': 'J_Bip_R_LowerLeg',\n"
            "    'foot_r': 'J_Bip_R_Foot', 'ball_r': 'J_Bip_R_ToeBase',\n"
            "}\n"
            "for side_l, side_u in (('l', 'L'), ('r', 'R')):\n"
            "    for m_f, v_f in (('thumb','Thumb'),('index','Index'),('middle','Middle'),('ring','Ring'),('pinky','Little')):\n"
            "        for seg_m, seg_v in (('01','1'),('02','2'),('03','3')):\n"
            "            mpfb_to_vroid[f'{m_f}_{seg_m}_{side_l}'] = f'J_Bip_{side_u}_{v_f}{seg_v}'\n"
            "bpy.ops.object.select_all(action='DESELECT'); arm.select_set(True)\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "if 'Root' in arm.data.edit_bones: arm.data.edit_bones.remove(arm.data.edit_bones['Root'])\n"
            "for old, new in mpfb_to_vroid.items():\n"
            "    if old in arm.data.edit_bones: arm.data.edit_bones[old].name = new\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "for old, new in mpfb_to_vroid.items():\n"
            "    vg = body.vertex_groups.get(old)\n"
            "    if vg: vg.name = new\n"
            # Inject 6 torso influences & tiny noise (<1e-4) on interior torso vertices to test weight cleanup
            "extra_vgs = [body.vertex_groups[n] for n in ('J_Bip_C_Hips','J_Bip_C_Spine','J_Bip_C_Chest','J_Bip_C_UpperChest','J_Bip_L_Shoulder','J_Bip_R_Shoulder')]\n"
            "torso_vs = [v.index for v in body.data.vertices if 1.15 < v.co.z < 1.30 and abs(v.co.x) < 0.08][:25]\n"
            "for vi in torso_vs:\n"
            "    for k, vg in enumerate(extra_vgs):\n"
            "        vg.add([vi], 0.00002 if k == 5 else 0.25 / (k + 1), 'REPLACE')\n"
            # Transform armature: flip 180 deg (+Y facing), lift +0.35m, scale 1.50/1.80
            "arm.rotation_mode = 'QUATERNION'\n"
            "arm.rotation_quaternion = Euler((0.0, 0.0, math.pi), 'XYZ').to_quaternion()\n"
            "arm.scale = (1.50 / 1.80, 1.50 / 1.80, 1.50 / 1.80)\n"
            "arm.location = (0.20, -0.15, 0.35)\n"
            "bpy.context.view_layer.update()\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{vroid_in_glb}', export_format='GLB', export_skins=True, export_all_influences=True)\n"
        )

        # 1. Inspect detects `vroid` profile cleanly
        ins_vr = run_cli("inspect", "--input", str(vroid_in_glb))
        self.assertTrue(ins_vr["ok"])
        self.assertEqual(ins_vr["rig_profile"], "vroid")
        self.assertTrue(ins_vr["armature"]["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(ins_vr["armature"]["fk_foot_check"]["right_fk_ok"])

        # 2. Run rig-normalize -> mpfb_game_engine + height 1.72m + 8-region seamless partition
        res = run_cli(
            "rig-normalize",
            "--input", str(vroid_in_glb),
            "--output", str(norm_out_glb),
            "--target-profile", "mpfb_game_engine",
            "--height", "1.72",
            "--partition-body",
            "--save-blend", str(norm_out_blend),
        )
        self.assertTrue(res["ok"])
        self.assertTrue(norm_out_glb.exists())
        self.assertTrue(norm_out_blend.exists())
        self.assertEqual(res["remap"]["source_profile"], "vroid")
        self.assertEqual(res["remap"]["detected_after"], "mpfb_game_engine")
        self.assertEqual(res["remap"]["mapping_method"], "profile_exact")
        self.assertTrue(res["standardize"]["flipped_y"])
        self.assertAlmostEqual(res["standardize"]["height_m"], 1.72, delta=0.01)
        self.assertAlmostEqual(res["standardize"]["foot_sole_z_m"], 0.0, delta=0.01)
        self.assertLessEqual(res["weights"]["max_influences_after"], 4)
        self.assertGreater(res["weights"]["truncated_verts"], 0)
        self.assertEqual(res["warnings"], [])

        expected_8 = {
            "Head", "Body_Torso", "Body_UpperArms", "Body_Forearms",
            "Body_Hands", "Body_Thighs", "Body_Calves", "Body_Feet",
        }
        self.assertEqual(set(res["partition"]["submesh_names"]), expected_8)
        self.assertGreater(res["partition"]["seam_normals"]["seam_pairs_checked"], 30)
        # Blender 5.3 stores custom split normals in INT16_2D (clnor, 1 LSB ~ 9.6e-5 rad)
        self.assertLess(res["partition"]["seam_normals"]["mean_normal_error"], 1e-4)
        self.assertLess(res["partition"]["seam_normals"]["max_normal_error"], 6e-4)

        # Verify Head cut sits at neck base / collarbone line (well below head bone center)
        head_z_min = res["partition"]["regions"]["Head"]["z_min"]
        torso_z_max = res["partition"]["regions"]["Body_Torso"]["z_max"]
        self.assertLessEqual(head_z_min, torso_z_max + 0.03)

        # 3. Independently re-import exported GLB in fresh Blender 5.3 & audit bones, UVs, textures, top-4, seam normals!
        ins_out = run_cli("inspect", "--input", str(norm_out_glb))
        self.assertTrue(ins_out["ok"])
        self.assertEqual(ins_out["rig_profile"], "mpfb_game_engine")
        self.assertAlmostEqual(ins_out["height_m"], 1.72, delta=0.015)
        self.assertAlmostEqual(ins_out["foot_sole_z_m"], 0.0, delta=0.01)
        self.assertEqual({m["name"] for m in ins_out["meshes"]}, expected_8)
        for m in ins_out["meshes"]:
            self.assertEqual(m["unweighted_verts"], 0)
            self.assertGreaterEqual(len(m["uv_layers"]), 1)
            self.assertGreaterEqual(len(m["materials"]), 1)
            self.assertGreaterEqual(len(m["materials"][0]["textures"]), 1)

        out_seam = run_blender_expr(
            "import bpy, sys\n"
            f"sys.path.insert(0, r'{ROOT_DIR / 'blender'}')\n"
            "import rig_normalize\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{norm_out_glb}')\n"
            "meshes = [o for o in bpy.data.objects if o.type == 'MESH']\n"
            "max_inf = max(len([g for g in v.groups if g.weight > 1e-5]) for m in meshes for v in m.data.vertices)\n"
            "sm = rig_normalize.compute_seam_normal_error(meshes)\n"
            "print('REIMPORT_CHECK:', max_inf, sm['seam_pairs_checked'], sm['mean_normal_error'], sm['max_normal_error'])\n"
            "assert max_inf <= 4, f'Expected <=4 influences, got {max_inf}'\n"
            "assert sm['seam_pairs_checked'] > 30\n"
            "assert sm['mean_normal_error'] < 2e-4, f'Seam mean normal drift after GLB roundtrip: {sm}'\n"
            "assert sm['max_normal_error'] < 7e-4, f'Seam max normal drift after GLB roundtrip: {sm}'\n"
        )
        self.assertIn("REIMPORT_CHECK:", out_seam)

    def test_13_rig_normalize_anonymous_topology_and_nonhumanoid_keep(self) -> None:
        anon_in_glb = TMP_DIR / "synth_anon_humanoid.glb"
        anon_out_glb = TMP_DIR / "synth_anon_normalized.glb"
        quad_in_glb = TMP_DIR / "synth_quadruped.glb"
        quad_out_glb = TMP_DIR / "synth_quadruped_keep.glb"

        # Part A: Anonymous bone_0..N humanoid + secondary cape_01 bone
        run_blender_expr(
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "arm_d = bpy.data.armatures.new('AnonRig'); arm = bpy.data.objects.new('AnonRig', arm_d)\n"
            "bpy.context.collection.objects.link(arm)\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "def ab(n, h, t, p=None):\n"
            "    b = arm_d.edit_bones.new(n); b.head = h; b.tail = t\n"
            "    if p: b.parent = p\n"
            "    return b\n"
            "b0 = ab('bone_0', (0,0,0.92), (0,0,1.05))\n"
            "b1 = ab('bone_1', (0,0,1.05), (0,0,1.22), b0)\n"
            "b2 = ab('bone_2', (0,0,1.22), (0,0,1.38), b1)\n"
            "b3 = ab('bone_3', (0,0,1.38), (0,0,1.50), b2)\n"
            "b4 = ab('bone_4', (0,0,1.50), (0,0,1.60), b3)\n"
            "ab('bone_5', (0,0,1.60), (0,0,1.78), b4)\n"
            "ab('cape_01', (0,0.10,1.42), (0,0.22,0.95), b3)\n"  # secondary cloth bone
            "bl_cl = ab('bone_6', (0.04,0,1.45), (0.18,0,1.46), b3)\n"
            "bl_ua = ab('bone_7', (0.18,0,1.46), (0.42,0,1.34), bl_cl)\n"
            "bl_la = ab('bone_8', (0.42,0,1.34), (0.64,0,1.22), bl_ua)\n"
            "ab('bone_9', (0.64,0,1.22), (0.76,0,1.16), bl_la)\n"
            "br_cl = ab('bone_10', (-0.04,0,1.45), (-0.18,0,1.46), b3)\n"
            "br_ua = ab('bone_11', (-0.18,0,1.46), (-0.42,0,1.34), br_cl)\n"
            "br_la = ab('bone_12', (-0.42,0,1.34), (-0.64,0,1.22), br_ua)\n"
            "ab('bone_13', (-0.64,0,1.22), (-0.76,0,1.16), br_la)\n"
            "bl_th = ab('bone_14', (0.10,0,0.90), (0.10,0,0.48), b0)\n"
            "bl_ca = ab('bone_15', (0.10,0,0.48), (0.10,0,0.08), bl_th)\n"
            "ab('bone_16', (0.10,0,0.08), (0.10,-0.12,0.01), bl_ca)\n"
            "br_th = ab('bone_17', (-0.10,0,0.90), (-0.10,0,0.48), b0)\n"
            "br_ca = ab('bone_18', (-0.10,0,0.48), (-0.10,0,0.08), br_th)\n"
            "ab('bone_19', (-0.10,0,0.08), (-0.10,-0.12,0.01), br_ca)\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0,0,0.89))\n"
            "m = bpy.context.active_object; m.name = 'AnonMesh'; m.scale = (0.5, 0.25, 1.78)\n"
            "bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n"
            "vg = m.vertex_groups.new(name='bone_0'); vg.add([v.index for v in m.data.vertices], 1.0, 'REPLACE')\n"
            "m.parent = arm; mod = m.modifiers.new('Armature', 'ARMATURE'); mod.object = arm\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{anon_in_glb}', export_format='GLB', export_skins=True)\n"
            # Part B: Non-humanoid quadruped creature
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "qd = bpy.data.armatures.new('BeastRig'); q = bpy.data.objects.new('BeastRig', qd)\n"
            "bpy.context.collection.objects.link(q); bpy.context.view_layer.objects.active = q\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "qr = qd.edit_bones.new('quad_root'); qr.head = (0,0,0.8); qr.tail = (0,-0.5,0.8)\n"
            "qt = qd.edit_bones.new('tail_01'); qt.head = (0,0.4,0.8); qt.tail = (0,0.9,0.7); qt.parent = qr\n"
            "qf = qd.edit_bones.new('front_leg_l'); qf.head = (0.25,-0.4,0.7); qf.tail = (0.25,-0.4,0.0); qf.parent = qr\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0,0,0.75))\n"
            "qm = bpy.context.active_object; qm.name = 'BeastMesh'\n"
            "vgq = qm.vertex_groups.new(name='quad_root'); vgq.add([v.index for v in qm.data.vertices], 1.0, 'REPLACE')\n"
            "qm.parent = q; qmod = qm.modifiers.new('Armature', 'ARMATURE'); qmod.object = q\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{quad_in_glb}', export_format='GLB', export_skins=True)\n"
        )

        res_anon = run_cli(
            "rig-normalize",
            "--input", str(anon_in_glb),
            "--output", str(anon_out_glb),
            "--target-profile", "mpfb_game_engine",
        )
        self.assertTrue(res_anon["ok"])
        self.assertEqual(res_anon["remap"]["mapping_method"], "topology_inferred")
        self.assertGreaterEqual(res_anon["remap"]["confidence"], 0.85)
        self.assertEqual(res_anon["remap"]["detected_after"], "mpfb_game_engine")
        self.assertIn("cape_01", res_anon["remap"]["unmapped_bones"])

        res_quad = run_cli(
            "rig-normalize",
            "--input", str(quad_in_glb),
            "--output", str(quad_out_glb),
            "--target-profile", "keep",
        )
        self.assertTrue(res_quad["ok"])
        self.assertEqual(res_quad["remap"]["mapping_method"], "keep")
        self.assertAlmostEqual(res_quad["standardize"]["foot_sole_z_m"], 0.0, delta=0.01)
        ins_q = run_cli("inspect", "--input", str(quad_out_glb))
        q_bones = {b["name"] for b in ins_q["armature"]["bones"]}
        self.assertEqual(q_bones, {"quad_root", "tail_01", "front_leg_l"})

    def test_14_partition_body_and_fit_hide_submeshes_8region_vs_legacy(self) -> None:
        part_mannequin = TMP_DIR / "mannequin_8part.glb"
        armor_8part_out = TMP_DIR / "armor_on_8part.glb"
        armor_legacy_out = TMP_DIR / "armor_on_legacy.glb"

        # 1. Run standalone `partition-body` on standard_humanoid_ref.glb
        res_p = run_cli(
            "partition-body",
            "--input", str(REF_MANNEQUIN_GLB),
            "--output", str(part_mannequin),
        )
        self.assertTrue(res_p["ok"])
        self.assertTrue(part_mannequin.exists())
        expected_8 = {
            "Head", "Body_Torso", "Body_UpperArms", "Body_Forearms",
            "Body_Hands", "Body_Thighs", "Body_Calves", "Body_Feet",
        }
        self.assertEqual(set(res_p["partition"]["submesh_names"]), expected_8)
        self.assertLess(res_p["partition"]["seam_normals"]["mean_normal_error"], 1e-4)
        self.assertLess(res_p["partition"]["seam_normals"]["max_normal_error"], 5e-4)

        # 2. Run `fit --slot armor_suit --split-parts` against 8-region semantic mannequin
        res_8 = run_cli(
            "fit",
            "--input", str(SAMPLE_ARMOR_GLB),
            "--slot", "armor_suit",
            "--output", str(armor_8part_out),
            "--mannequin", str(part_mannequin),
            "--split-parts",
            "--target-tris", "6000",
        )
        self.assertTrue(res_8["ok"])
        self.assertTrue(res_8["semantic_body_partition"])
        self.assertNotIn("Head", res_8["hide_submeshes"])
        self.assertNotIn("Body", res_8["hide_submeshes"])
        self.assertIn("Body_Torso", res_8["hide_submeshes"])

        sp = res_8["split_parts"]
        self.assertIn("Body_Torso", sp["chest"]["hide_submeshes"])
        self.assertNotIn("Head", sp["chest"]["hide_submeshes"])
        self.assertNotIn("Body_Feet", sp["chest"]["hide_submeshes"])

        # armor_heavy_template.glb has open-hand vambraces (covers Body_Forearms, leaves bare Body_Hands uncovered)
        self.assertIn("Body_Forearms", sp["gloves"]["hide_submeshes"])
        self.assertNotIn("Body_Hands", sp["gloves"]["hide_submeshes"])
        self.assertNotIn("Body_Thighs", sp["gloves"]["hide_submeshes"])

        self.assertIn("Body_Thighs", sp["legs"]["hide_submeshes"])
        self.assertNotIn("Body_Hands", sp["legs"]["hide_submeshes"])

        self.assertIn("Body_Feet", sp["boots"]["hide_submeshes"])
        self.assertNotIn("Body_Torso", sp["boots"]["hide_submeshes"])

        # Verify enclosed gauntlets covering Body_Hands hide Body_Hands cleanly via compute_part_hide_submeshes
        out_hand_cov = run_blender_expr(
            "import bpy, sys\n"
            f"sys.path.insert(0, r'{ROOT_DIR / 'blender'}')\n"
            "import fit_equipment, rig_adapter\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{part_mannequin}')\n"
            "arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')\n"
            "bms = rig_adapter.find_body_meshes(arm, include_head=False)\n"
            "hands = bpy.data.objects['Body_Hands']\n"
            "gauntlet = hands.copy(); gauntlet.data = hands.data.copy(); gauntlet.name = 'FullGauntlets'\n"
            "bpy.context.collection.objects.link(gauntlet)\n"
            "hides = fit_equipment.compute_part_hide_submeshes(gauntlet, bms, 'gloves', body_h=1.80)\n"
            "print('GAUNTLET_HIDES:', hides)\n"
            "assert 'Body_Hands' in hides and 'Body_Torso' not in hides and 'Body_Feet' not in hides\n"
        )
        self.assertIn("GAUNTLET_HIDES:", out_hand_cov)

        # Verify helmet_closed on 8-region mannequin hides Head & Hair without hiding Body_* regions
        helm_out = TMP_DIR / "helmet_on_8part.glb"
        res_helm = run_cli(
            "fit",
            "--input", str(SAMPLES_DIR / "knight_helmet_fitted.glb"),
            "--slot", "helmet_closed",
            "--output", str(helm_out),
            "--mannequin", str(part_mannequin),
            "--target-tris", "2000",
        )
        self.assertTrue(res_helm["ok"])
        self.assertTrue(res_helm["semantic_body_partition"])
        self.assertEqual(res_helm["hide_submeshes"], ["Head", "Hair"])

        # 3. Verify legacy monolithic `Body` mannequin preserves exact `["Body"]` hide_submeshes
        res_leg = run_cli(
            "fit",
            "--input", str(SAMPLE_ARMOR_GLB),
            "--slot", "armor_suit",
            "--output", str(armor_legacy_out),
            "--mannequin", str(REF_MANNEQUIN_GLB),
            "--split-parts",
            "--target-tris", "6000",
        )
        self.assertTrue(res_leg["ok"])
        self.assertFalse(res_leg["semantic_body_partition"])
        self.assertEqual(res_leg["hide_submeshes"], ["Body"])
        for slot_k in ("chest", "gloves", "legs", "boots"):
            self.assertEqual(res_leg["split_parts"][slot_k]["hide_submeshes"], ["Body"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
