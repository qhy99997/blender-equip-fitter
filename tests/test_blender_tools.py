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
    asian_female_glb: Path = TMP_DIR / "asian_female_168.glb"

    @classmethod
    def setUpClass(cls) -> None:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        VERIFY_DIR.mkdir(parents=True, exist_ok=True)

        # Build the Asian female 1.68m mannequin with dual-layer eyes once for downstream tests
        res = run_cli(
            "build-ref",
            "--out-dir", str(TMP_DIR),
            "--out-name", cls.asian_female_glb.name,
            "--gender", "female",
            "--race", "asian",
            "--height", "1.68",
            "--with-eyes",
            "--no-templates",
            "--save-blend", str(TMP_DIR / "asian_female_168.blend"),
        )
        cls.build_ref_result = res

    def test_01_params_and_qa_brief(self) -> None:
        reg = run_cli("params")
        self.assertEqual(reg["tool"], "blender-equip-fitter")
        for sub in ("inspect", "build-ref", "fit", "bake", "render-qa", "smooth-sculpt", "anim-prep"):
            self.assertIn(sub, reg["subcommands"])
        for profile in ("godot_humanoid", "mpfb_game_engine", "cc4_cc5", "ue_mannequin", "mixamo", "rigify"):
            self.assertIn(profile, reg["supported_rig_profiles"])

        for tmpl in ("equipment", "character", "animation"):
            brief = run_cli("qa-brief", "--image", "test.png", "--template", tmpl, parse_json=False)
            self.assertNotIn("1.80m", brief)
            self.assertNotIn("dark-fantasy", brief.lower())

    def test_02_inspect_fnd_hero_and_mpfb_ref(self) -> None:
        # 1. Inspect MPFB2 standard_humanoid_ref.glb
        ref_rep = run_cli("inspect", "--input", str(REF_MANNEQUIN_GLB))
        self.assertTrue(ref_rep["ok"])
        self.assertEqual(ref_rep["rig_profile"], "mpfb_game_engine")
        self.assertAlmostEqual(ref_rep["height_m"], 1.80, delta=0.03)
        self.assertAlmostEqual(ref_rep["foot_sole_z_m"], 0.0, delta=0.02)
        self.assertGreaterEqual(ref_rep["armature"]["bone_count"], 50)
        self.assertTrue(ref_rep["armature"]["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(ref_rep["armature"]["fk_foot_check"]["right_fk_ok"])

        # 2. Inspect FND HeroMale.glb (read-only)
        self.assertTrue(HERO_MALE_GLB.exists(), f"Missing FND HeroMale.glb at {HERO_MALE_GLB}")
        hero_rep = run_cli("inspect", "--input", str(HERO_MALE_GLB))
        self.assertTrue(hero_rep["ok"])
        self.assertEqual(hero_rep["rig_profile"], "godot_humanoid")
        self.assertGreater(hero_rep["totals"]["verts"], 5000)
        self.assertGreater(hero_rep["height_m"], 1.0)
        self.assertTrue(hero_rep["armature"]["fk_foot_check"]["left_fk_ok"])
        self.assertTrue(hero_rep["armature"]["fk_foot_check"]["right_fk_ok"])

    def test_03_build_ref_asian_female_with_eyes(self) -> None:
        res = self.build_ref_result
        self.assertTrue(res["ok"])
        self.assertTrue(self.asian_female_glb.exists())
        self.assertTrue((TMP_DIR / "asian_female_168.blend").exists())

        rep = run_cli("inspect", "--input", str(self.asian_female_glb))
        self.assertTrue(rep["ok"])
        self.assertAlmostEqual(rep["height_m"], 1.68, delta=0.015)
        self.assertAlmostEqual(rep["foot_sole_z_m"], 0.0, delta=0.01)

        mesh_names = {m["name"] for m in rep["meshes"]}
        self.assertTrue({"Body", "Head", "Eyes"}.issubset(mesh_names), f"Got meshes: {mesh_names}")

        eyes_mesh = next(m for m in rep["meshes"] if m["name"] == "Eyes")
        self.assertTrue(eyes_mesh["has_valid_skin_weights"])
        self.assertEqual(eyes_mesh["unweighted_verts"], 0)
        eye_mat_names = {m["name"] for m in eyes_mesh["materials"]}
        self.assertIn("Eye_Iris_Sclera", eye_mat_names)
        self.assertIn("Eye_Cornea", eye_mat_names)

        bone_map = {b["name"]: b for b in rep["armature"]["bones"]}
        self.assertIn("LeftEye", bone_map)
        self.assertIn("RightEye", bone_map)
        self.assertEqual(bone_map["LeftEye"]["parent"], "head")
        self.assertEqual(bone_map["RightEye"]["parent"], "head")

    def test_04_render_qa_face_and_turnaround(self) -> None:
        face_png = VERIFY_DIR / "asian_female_face_closeup.png"
        turn_png = VERIFY_DIR / "asian_female_turnaround.png"

        r1 = run_cli(
            "render-qa",
            "--input", str(self.asian_female_glb),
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
            "--input", str(self.asian_female_glb),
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
