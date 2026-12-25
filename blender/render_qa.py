"""
Decoupled Blender 5.3.1 studio QA renderer (`render-qa` subcommand + shared rendering library).

Presets:
  - character_turnaround : 2x2 Front / Right 3-4 / Back / 48deg Top-Down
  - face_closeup         : 2x2 Front Portrait / 3-4 Catchlight Portrait / Side Profile / Full-Body Ref
  - gameplay_48deg       : 2x2 48deg Front-Right Idle / 48deg Action / 48deg Front-Left / 48deg Rear-3-4
  - equip_wear_test      : 2x2 48deg Idle / 48deg Attack / Front Close-Up / Side Close-Up
  - object_6view         : 3x2 Front / Right / Back / Left / Top-Front 3-4 / Top-Back 3-4

Features:
  - Enhanced multi-reflector procedural studio world by default (overhead softbox + twin specular strips)
    for realistic metallic & corneal catch-lights matching Godot Forward+, OR real `--hdri <.hdr/.exr>`.
  - Supports `--res 1024|2048`, `--engine eevee|cycles`, and `--save-blend`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter

VALID_PRESETS = (
    "character_turnaround",
    "face_closeup",
    "gameplay_48deg",
    "equip_wear_test",
    "object_6view",
)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_studio_world(
    scene: bpy.types.Scene,
    hdri_path: Path | None = None,
    hdri_strength: float = 1.0,
    hdri_rot_z_deg: float = 0.0,
) -> None:
    """
    Build either an HDRI environment world or a multi-reflector procedural studio dome
    (vertical studio gradient + overhead softbox + twin specular strip reflectors) so both
    metallic armor and glossy eye corneas catch realistic highlights.
    """
    world = bpy.data.worlds.new("StudioQAWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")

    if hdri_path is not None and hdri_path.exists():
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(hdri_rot_z_deg))
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
        bg.inputs["Strength"].default_value = float(hdri_strength)
        nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        return

    # Procedural multi-reflector studio HDRI dome
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    # Base vertical studio gradient
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.09, 0.10, 0.12, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.38, 0.42, 0.48, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])

    def _add_reflector(
        base_sock: bpy.types.NodeSocket,
        dir_vec: tuple[float, float, float],
        threshold: float,
        color: tuple[float, float, float, float],
        weight: float,
    ) -> bpy.types.NodeSocket:
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        v = Vector(dir_vec).normalized()
        dot.inputs[1].default_value = (v.x, v.y, v.z)
        nt.links.new(tex_coord.outputs["Generated"], dot.inputs[0])

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = threshold
        mr.inputs["From Max"].default_value = min(0.995, threshold + 0.08)
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = weight
        nt.links.new(dot.outputs["Value"], mr.inputs["Value"])

        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "ADD"
        mix.inputs["B"].default_value = color
        nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(base_sock, mix.inputs["A"])
        return mix.outputs["Result"]

    # Overhead softbox + warm key catch-light + cool fill strip + subtle rim strip
    # Keep reflectors visible to glossy/diffuse lighting rays, while camera rays see a clean dark studio backdrop!
    col_sock = ramp.outputs["Color"]
    col_sock = _add_reflector(col_sock, (0.0, -0.25, 0.96), 0.78, (1.10, 1.08, 1.04, 1.0), 0.75)
    col_sock = _add_reflector(col_sock, (0.48, -0.80, 0.36), 0.92, (2.60, 2.50, 2.35, 1.0), 1.0)
    col_sock = _add_reflector(col_sock, (-0.62, -0.70, 0.32), 0.90, (1.25, 1.45, 1.85, 1.0), 0.75)
    col_sock = _add_reflector(col_sock, (0.10, 0.85, 0.50), 0.86, (1.40, 1.50, 1.70, 1.0), 0.65)

    bg_light = bg
    bg_light.inputs["Strength"].default_value = 0.68
    nt.links.new(col_sock, bg_light.inputs["Color"])

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 0.55
    ramp_cam = nt.nodes.new("ShaderNodeValToRGB")
    ramp_cam.color_ramp.elements[0].position = 0.0
    ramp_cam.color_ramp.elements[0].color = (0.055, 0.060, 0.072, 1.0)
    ramp_cam.color_ramp.elements[1].position = 1.0
    ramp_cam.color_ramp.elements[1].color = (0.16, 0.175, 0.205, 1.0)
    nt.links.new(sep.outputs["Z"], ramp_cam.inputs["Fac"])
    nt.links.new(ramp_cam.outputs["Color"], bg_cam.inputs["Color"])

    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])


def setup_studio_render_scene(
    panel_res_x: int = 512,
    panel_res_y: int = 512,
    engine: str = "eevee",
    samples: int = 32,
    hdri_path: Path | None = None,
    hdri_strength: float = 1.0,
    hdri_rot_z_deg: float = 0.0,
    floor_z: float = 0.0,
    floor_radius: float = 2.4,
    light_scale: float = 1.0,
    add_floor: bool = True,
) -> None:
    """Configure Blender 5.3.1 EEVEE or Cycles CPU studio render environment + 3-point lights."""
    scene = bpy.context.scene
    eng = engine.strip().lower()
    if eng == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = max(4, samples)
        scene.cycles.use_denoising = False
    else:
        scene.render.engine = "BLENDER_EEVEE"

    scene.render.resolution_x = int(panel_res_x)
    scene.render.resolution_y = int(panel_res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    vt_items = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vt_items else "Standard"
    scene.view_settings.exposure = 0.0

    setup_studio_world(scene, hdri_path=hdri_path, hdri_strength=hdri_strength, hdri_rot_z_deg=hdri_rot_z_deg)

    s = max(0.35, float(light_scale))
    e_scale = s * s
    lights = [
        ("StudioKeyLight", "AREA", (2.1 * s, -2.7 * s, 2.9 * s), (52, 0, 36), 105.0 * e_scale, (1.0, 0.97, 0.93), 2.2 * s),
        ("StudioFillLight", "AREA", (-2.5 * s, -1.8 * s, 2.1 * s), (65, 0, -52), 48.0 * e_scale, (0.84, 0.91, 1.0), 2.6 * s),
        ("StudioRimLight", "AREA", (0.2 * s, 2.7 * s, 2.5 * s), (125, 0, 180), 92.0 * e_scale, (0.93, 0.96, 1.0), 2.0 * s),
    ]
    for name, ltype, loc, rot_d, energy, col, size in lights:
        ldata = bpy.data.lights.new(name, type=ltype)
        ldata.energy = energy
        ldata.color = col
        ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc) + Vector((0.0, 0.0, floor_z))
        lobj.rotation_euler = Euler([math.radians(a) for a in rot_d], "XYZ")
        bpy.context.collection.objects.link(lobj)

    if add_floor:
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=48,
            radius=max(1.5, floor_radius),
            depth=0.02,
            location=(0.0, 0.0, floor_z - 0.01),
        )
        floor = bpy.context.active_object
        floor.name = "StudioQAFloor"
        fmat = bpy.data.materials.new("StudioQAFloorMat")
        fmat.use_nodes = True
        bsdf = next(n for n in fmat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.056, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.88
        floor.data.materials.append(fmat)


def point_camera(cam_obj: bpy.types.Object, eye: Vector, target: Vector, lens: float = 50.0) -> None:
    cam_obj.data.lens = float(lens)
    cam_obj.data.clip_start = 0.01
    cam_obj.data.clip_end = 500.0
    cam_obj.location = eye
    direction = target - eye
    if direction.length < 1e-5:
        direction = Vector((0.0, 1.0, 0.0))
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def stitch_grid_png(panel_paths: list[Path], out_path: Path, cols: int, rows: int) -> tuple[int, int]:
    """
    Stitch `cols * rows` equal-sized PNGs into one sheet (row-major: index 0 is top-left).
    Uses Blender's built-in numpy + bpy.data.images (zero external Pillow dependency).
    """
    first = bpy.data.images.load(str(panel_paths[0]), check_existing=False)
    pw, ph = int(first.size[0]), int(first.size[1])
    bpy.data.images.remove(first)

    out_w, out_h = pw * cols, ph * rows
    canvas = np.zeros((out_h, out_w, 4), dtype=np.float32)

    for idx, p in enumerate(panel_paths[: cols * rows]):
        r = idx // cols
        c = idx % cols
        # Blender image row 0 is bottom -> top row r=0 goes to [out_h - ph : out_h]
        y1 = out_h - r * ph
        y0 = y1 - ph
        x0 = c * pw
        x1 = x0 + pw

        im = bpy.data.images.load(str(p), check_existing=False)
        w, h = int(im.size[0]), int(im.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        canvas[y0:y1, x0:x1, :] = buf.reshape((h, w, 4))
        bpy.data.images.remove(im)

    # Crisp 2px dark divider lines
    for r in range(1, rows):
        y = r * ph
        canvas[max(0, y - 1) : min(out_h, y + 1), :, :3] = 0.05
    for c in range(1, cols):
        x = c * pw
        canvas[:, max(0, x - 1) : min(out_w, x + 1), :3] = 0.05

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_im = bpy.data.images.new("StudioQASheet", width=out_w, height=out_h, alpha=True)
    out_im.pixels.foreach_set(canvas.ravel())
    out_im.filepath_raw = str(out_path)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)
    return out_w, out_h


def stitch_2x2_png(panel_paths: list[Path], out_path: Path) -> tuple[int, int]:
    return stitch_grid_png(panel_paths, out_path, cols=2, rows=2)


def _compute_subject_bounds(exclude_names: set[str] | None = None) -> tuple[Vector, Vector, Vector]:
    excl = exclude_names or {"StudioQAFloor", "WearTestFloor"}
    deps = bpy.context.evaluated_depsgraph_get()
    shapes = rig_adapter.get_bone_custom_shapes()
    pts: list[Vector] = []
    for o in bpy.data.objects:
        if not rig_adapter.is_scene_mesh(o, shapes) or o.hide_render or o.name in excl:
            continue
        eo = o.evaluated_get(deps)
        for c in eo.bound_box:
            pts.append(eo.matrix_world @ Vector(c))
    if not pts:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.8)), Vector((0.0, 0.0, 0.9))
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return bmin, bmax, (bmin + bmax) * 0.5


def _import_asset(filepath: Path) -> None:
    ext = filepath.suffix.lower()
    if ext == ".blend":
        with bpy.data.libraries.load(str(filepath), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported input asset format: {ext}")
    bpy.context.view_layer.update()


def _default_idle_attack_poses(spec_path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if spec_path and spec_path.exists():
        poses_data = json.loads(spec_path.read_text(encoding="utf-8")).get("poses_euler_deg", {})
        return poses_data.get("Idle", {}), poses_data.get("Attack_Swing", {})
    default_spec = SCRIPT_DIR.parent / "assets" / "mannequin_spec.json"
    if default_spec.exists():
        poses_data = json.loads(default_spec.read_text(encoding="utf-8")).get("poses_euler_deg", {})
        return poses_data.get("Idle", {}), poses_data.get("Attack_Swing", {})
    return {}, {}


def render_preset(
    input_path: Path,
    out_png: Path,
    preset: str,
    res: int = 1024,
    engine: str = "eevee",
    samples: int = 32,
    hdri_path: Path | None = None,
    hdri_strength: float = 1.0,
    hdri_rot_z_deg: float = 0.0,
    spec_path: Path | None = None,
    save_blend: Path | None = None,
) -> dict[str, Any]:
    clear_scene()
    _import_asset(input_path)

    arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    bmin, bmax, center = _compute_subject_bounds()
    ext = bmax - bmin
    height = max(ext.z, 0.2)
    max_dim = max(ext.x, ext.y, ext.z, 0.25)

    landmarks = rig_adapter.estimate_body_landmarks(arm_obj) if arm_obj else None

    if preset == "object_6view":
        cols, rows = 3, 2
        panel_px = max(256, res // 2)  # 1024 -> 512px per panel (1536x1024); 2048 -> 1024px (3072x2048)
    else:
        cols, rows = 2, 2
        panel_px = max(256, res // 2)  # 1024 -> 512px (1024x1024); 2048 -> 1024px (2048x2048)

    setup_studio_render_scene(
        panel_res_x=panel_px,
        panel_res_y=panel_px,
        engine=engine,
        samples=samples,
        hdri_path=hdri_path,
        hdri_strength=hdri_strength,
        hdri_rot_z_deg=hdri_rot_z_deg,
        floor_z=float(bmin.z),
        floor_radius=max(1.8, max_dim * 1.4),
        light_scale=max(0.55, height / 1.8),
        add_floor=(preset != "object_6view"),
    )

    cam_data = bpy.data.cameras.new("StudioQACam")
    cam_obj = bpy.data.objects.new("StudioQACam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    tmp_dir = out_png.parent / f"_qa_panels_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    panel_paths: list[Path] = []
    panel_labels: list[str] = []

    def _shoot(idx: int, label: str, eye: Vector, target: Vector, lens: float) -> None:
        point_camera(cam_obj, eye, target, lens=lens)
        p = tmp_dir / f"p{idx}.png"
        bpy.context.scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        panel_paths.append(p)
        panel_labels.append(label)

    # Full-body framing helper (fits height cleanly with ~10% headroom/footroom)
    full_target = Vector((center.x, center.y, bmin.z + height * 0.51))
    full_dist = max(height * 1.78, max_dim * 1.65)

    if preset == "character_turnaround":
        _shoot(0, "front", full_target + Vector((0.0, -full_dist, height * 0.03)), full_target, 52.0)
        _shoot(1, "side_3_4", full_target + Vector((full_dist * 0.88, -full_dist * 0.45, height * 0.04)), full_target, 52.0)
        _shoot(2, "back", full_target + Vector((0.0, full_dist, height * 0.04)), full_target, 52.0)
        td_dist = height * 1.85
        elev = math.radians(48.0)
        horiz = td_dist * math.cos(elev)
        vert = td_dist * math.sin(elev)
        _shoot(3, "topdown_48deg", full_target + Vector((-horiz * 0.52, -horiz * 0.85, vert)), full_target, 48.0)

    elif preset == "face_closeup":
        # Dynamically frame head & eyes using landmarks or top 16% of mesh
        eye_l = rig_adapter.get_bone_world_pos(arm_obj, "LeftEye") if arm_obj else None
        eye_r = rig_adapter.get_bone_world_pos(arm_obj, "RightEye") if arm_obj else None
        if eye_l is not None and eye_r is not None:
            face_center = (eye_l + eye_r) * 0.5 + Vector((0.0, 0.0, -0.015))
            head_h = max(bmax.z - (landmarks["neck"].z if landmarks else bmin.z + height * 0.82), 0.22)
        elif landmarks is not None:
            neck_p = landmarks["neck"]
            head_h = max(bmax.z - neck_p.z, 0.22)
            face_center = Vector((landmarks["head"].x, landmarks["head"].y - 0.04, neck_p.z + head_h * 0.54))
        else:
            head_h = max(height * 0.16, 0.22)
            face_center = Vector((center.x, center.y - ext.y * 0.2, bmax.z - head_h * 0.48))

        # Add crisp low-energy specular eye catch-light bounce card angled toward front-upper face
        cl_data = bpy.data.lights.new("EyeCatchLight", type="AREA")
        cl_data.energy = 3.2
        cl_data.color = (1.0, 0.99, 0.97)
        cl_data.size = 0.16
        cl_obj = bpy.data.objects.new("EyeCatchLight", cl_data)
        cl_obj.location = face_center + Vector((0.26, -0.68, 0.24))
        cl_obj.rotation_euler = (face_center - cl_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(cl_obj)

        p_dist = max(head_h * 2.55, 0.58)
        _shoot(0, "face_front", face_center + Vector((0.0, -p_dist, 0.01)), face_center, 85.0)
        _shoot(1, "face_3_4", face_center + Vector((p_dist * 0.52, -p_dist * 0.85, 0.02)), face_center, 85.0)
        _shoot(2, "face_profile", face_center + Vector((p_dist * 0.98, -p_dist * 0.12, 0.01)), face_center, 85.0)
        _shoot(3, "full_body_ref", full_target + Vector((0.0, -full_dist, height * 0.03)), full_target, 52.0)

    elif preset in ("gameplay_48deg", "equip_wear_test"):
        idle_pose, attack_pose = _default_idle_attack_poses(spec_path)
        td_dist = height * 1.90
        elev = math.radians(48.0)
        horiz = td_dist * math.cos(elev)
        vert = td_dist * math.sin(elev)

        if arm_obj and idle_pose:
            rig_adapter.apply_pose(arm_obj, idle_pose)
        _shoot(0, "48deg_idle_front_right", full_target + Vector((-horiz * 0.55, -horiz * 0.84, vert)), full_target, 48.0)

        if arm_obj and attack_pose:
            rig_adapter.apply_pose(arm_obj, attack_pose)
        _shoot(1, "48deg_action", full_target + Vector((horiz * 0.45, -horiz * 0.89, vert)), full_target + Vector((0, 0, height * 0.06)), 46.0)

        if arm_obj and idle_pose:
            rig_adapter.apply_pose(arm_obj, idle_pose)
        if preset == "gameplay_48deg":
            _shoot(2, "48deg_front_left", full_target + Vector((horiz * 0.55, -horiz * 0.84, vert)), full_target, 48.0)
            _shoot(3, "48deg_rear_3_4", full_target + Vector((-horiz * 0.55, horiz * 0.84, vert)), full_target, 48.0)
        else:
            _shoot(2, "front_closeup", full_target + Vector((0.06, -full_dist * 0.88, height * 0.03)), full_target, 54.0)
            _shoot(3, "side_closeup", full_target + Vector((-full_dist * 0.85, -full_dist * 0.25, height * 0.04)), full_target, 54.0)

    elif preset == "object_6view":
        d = max_dim * 1.85
        _shoot(0, "front", center + Vector((0.0, -d, 0.0)), center, 50.0)
        _shoot(1, "right", center + Vector((d, 0.0, 0.0)), center, 50.0)
        _shoot(2, "back", center + Vector((0.0, d, 0.0)), center, 50.0)
        _shoot(3, "left", center + Vector((-d, 0.0, 0.0)), center, 50.0)
        _shoot(4, "top_front_3_4", center + Vector((d * 0.62, -d * 0.68, d * 0.62)), center, 50.0)
        _shoot(5, "top_back_3_4", center + Vector((-d * 0.62, d * 0.68, d * 0.62)), center, 50.0)
    else:
        raise ValueError(f"Unsupported preset: {preset}")

    out_w, out_h = stitch_grid_png(panel_paths, out_png, cols=cols, rows=rows)

    for p in panel_paths:
        if p.exists():
            p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    return {
        "ok": True,
        "input": str(input_path),
        "out_png": str(out_png),
        "preset": preset,
        "engine": engine,
        "width": out_w,
        "height": out_h,
        "panels": panel_labels,
        "hdri": str(hdri_path) if hdri_path else None,
        "blend_path": str(save_blend) if save_blend else None,
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Headless Blender 5.3.1 Studio QA Renderer")
    parser.add_argument("--input", required=True, help="Input .glb/.fbx/.obj/.blend")
    parser.add_argument("--out", required=True, help="Output stitched PNG path")
    parser.add_argument("--preset", choices=VALID_PRESETS, default="character_turnaround")
    parser.add_argument("--res", type=int, default=1024, help="Output base resolution (1024 or 2048)")
    parser.add_argument("--engine", choices=["eevee", "cycles"], default="eevee")
    parser.add_argument("--samples", type=int, default=32, help="Cycles CPU sample count (when --engine cycles)")
    parser.add_argument("--hdri", help="Optional .hdr/.exr HDRI environment map path")
    parser.add_argument("--hdri-strength", type=float, default=1.0)
    parser.add_argument("--hdri-rot-z", type=float, default=0.0, help="HDRI Z rotation in degrees")
    parser.add_argument("--mannequin-spec", help="Optional mannequin_spec.json for pose definitions")
    parser.add_argument("--save-blend", help="Optional .blend file output path")
    args = parser.parse_args(argv)

    res = render_preset(
        input_path=Path(args.input).resolve(),
        out_png=Path(args.out).resolve(),
        preset=args.preset,
        res=args.res,
        engine=args.engine,
        samples=args.samples,
        hdri_path=Path(args.hdri).resolve() if args.hdri else None,
        hdri_strength=args.hdri_strength,
        hdri_rot_z_deg=args.hdri_rot_z,
        spec_path=Path(args.mannequin_spec).resolve() if args.mannequin_spec else None,
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
    )
    print("RENDER_QA_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
