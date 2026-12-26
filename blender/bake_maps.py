"""
Headless Blender 5.3.1 Cycles CPU cage high-to-low PBR map baker (`bake` subcommand).

Bakes 1K/2K/4K (or custom resolution) maps from a high-poly mesh onto a UV-unwrapped low-poly mesh:
  - normal    (Tangent Space, OpenGL/glTF +Y up, Non-Color)
  - albedo    (Base Color extracted via Emission bypass so metallic surfaces bake cleanly, sRGB)
  - roughness (Cycles ROUGHNESS / BSDF Roughness, Non-Color)
  - metallic  (BSDF Metallic extracted via Emission bypass, Non-Color)
  - ao        (Ambient Occlusion with neutral white world, Non-Color)

Optional `--pack-glb` binds the baked maps (including packed glTF ORM texture) back onto the target
low-poly mesh while preserving its original armature and skinning weights.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rig_adapter


VALID_MAPS = ("normal", "albedo", "roughness", "metallic", "ao")


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_objects(filepath: Path, tag: str) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    ext = filepath.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(filepath), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported format for {tag}: {ext}")

    added = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    return added


def ensure_uv_layer(mesh_obj: bpy.types.Object) -> bool:
    """Return True if a Smart UV Project had to be auto-created."""
    if len(mesh_obj.data.uv_layers) > 0:
        return False
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    return True


def _ensure_low_bake_target(low_meshes: list[bpy.types.Object], img: bpy.types.Image) -> list[tuple[bpy.types.Material, bpy.types.Node]]:
    """
    Create and select an active ShaderNodeTexImage targeting `img` in every material slot of
    every low-poly mesh (adding a temporary material if a low mesh has none).
    """
    created_nodes: list[tuple[bpy.types.Material, bpy.types.Node]] = []
    seen_mats: set[str] = set()
    for obj in low_meshes:
        if len(obj.data.materials) == 0:
            mat = bpy.data.materials.new(name=f"{obj.name}_BakeMat")
            mat.use_nodes = True
            obj.data.materials.append(mat)
        for ms in obj.material_slots:
            mat = ms.material
            if mat is None:
                mat = bpy.data.materials.new(name=f"{obj.name}_BakeMatSlot")
                mat.use_nodes = True
                ms.material = mat
            if not mat.use_nodes:
                mat.use_nodes = True
            if mat.name in seen_mats:
                continue
            seen_mats.add(mat.name)
            nt = mat.node_tree
            for n in nt.nodes:
                n.select = False
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.name = "__BAKE_TARGET_NODE__"
            tex_node.image = img
            tex_node.select = True
            nt.nodes.active = tex_node
            created_nodes.append((mat, tex_node))
    return created_nodes


def _cleanup_low_bake_target(created_nodes: list[tuple[bpy.types.Material, bpy.types.Node]]) -> None:
    for mat, node in created_nodes:
        if mat and mat.node_tree and node.name in mat.node_tree.nodes:
            mat.node_tree.nodes.remove(node)


@contextmanager
def route_bsdf_channel_to_emit(
    high_meshes: list[bpy.types.Object],
    channel_name: str,
    fallback_rgba: tuple[float, float, float, float],
) -> Iterator[None]:
    """
    Temporarily wire a Principled BSDF input channel ('Base Color', 'Metallic', 'Roughness')
    directly to a Strength=1.0 Emission shader on every high-poly material so Cycles `EMIT`
    bakes exact PBR values even for 100% metallic surfaces (where DIFFUSE would bake black).
    """
    restore_records: list[tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.NodeSocket | None, bpy.types.Node]] = []
    visited: set[str] = set()
    try:
        for obj in high_meshes:
            for ms in obj.material_slots:
                mat = ms.material
                if mat is None or mat.name in visited:
                    continue
                visited.add(mat.name)
                if not mat.use_nodes:
                    mat.use_nodes = True
                nt = mat.node_tree
                out_node = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
                if out_node is None:
                    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
                surf_in = out_node.inputs["Surface"]
                orig_from = surf_in.links[0].from_socket if surf_in.is_linked else None

                bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
                emit = nt.nodes.new("ShaderNodeEmission")
                emit.inputs["Strength"].default_value = 1.0

                if bsdf is not None and channel_name in bsdf.inputs:
                    inp = bsdf.inputs[channel_name]
                    if inp.is_linked:
                        nt.links.new(inp.links[0].from_socket, emit.inputs["Color"])
                    else:
                        dv = inp.default_value
                        if isinstance(dv, (int, float)):
                            f = float(dv)
                            emit.inputs["Color"].default_value = (f, f, f, 1.0)
                        else:
                            vals = list(dv)
                            if len(vals) == 3:
                                vals.append(1.0)
                            emit.inputs["Color"].default_value = tuple(vals[:4])
                else:
                    emit.inputs["Color"].default_value = fallback_rgba

                for link in list(surf_in.links):
                    nt.links.remove(link)
                nt.links.new(emit.outputs["Emission"], surf_in)
                restore_records.append((nt, out_node, orig_from, emit))
        yield
    finally:
        for nt, out_node, orig_from, emit in restore_records:
            surf_in = out_node.inputs["Surface"]
            for link in list(surf_in.links):
                nt.links.remove(link)
            if orig_from is not None:
                nt.links.new(orig_from, surf_in)
            if emit.name in nt.nodes:
                nt.nodes.remove(emit)


def compute_image_stats(img: bpy.types.Image) -> dict[str, Any]:
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgb = buf.reshape((h, w, 4))[:, :, :3]
    return {
        "width": int(w),
        "height": int(h),
        "min": round(float(rgb.min()), 4),
        "max": round(float(rgb.max()), 4),
        "mean": round(float(rgb.mean()), 4),
        "std": round(float(rgb.std()), 4),
    }


def _get_or_create_gltf_output_group() -> bpy.types.NodeTree:
    """Create the standard Blender glTF Material Output node group for Occlusion export."""
    gname = "glTF Material Output"
    if gname in bpy.data.node_groups:
        return bpy.data.node_groups[gname]
    ng = bpy.data.node_groups.new(gname, "ShaderNodeTree")
    ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return ng


def _build_orm_image(
    ao_path: Path | None,
    rough_path: Path | None,
    met_path: Path | None,
    res: int,
    out_path: Path,
) -> Path:
    """Pack R=AO, G=Roughness, B=Metallic into a single glTF-native ORM PNG."""
    orm = np.ones((res, res, 4), dtype=np.float32)
    orm[:, :, 1] = 0.5  # default roughness if not baked
    orm[:, :, 2] = 0.0  # default metallic if not baked

    def _read_channel(p: Path | None) -> np.ndarray | None:
        if p is None or not p.exists():
            return None
        im = bpy.data.images.load(str(p), check_existing=False)
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[:, :, 0].copy()
        bpy.data.images.remove(im)
        return arr

    ao_arr = _read_channel(ao_path)
    r_arr = _read_channel(rough_path)
    m_arr = _read_channel(met_path)
    if ao_arr is not None:
        orm[:, :, 0] = np.clip(ao_arr, 0.0, 1.0)
    if r_arr is not None:
        orm[:, :, 1] = np.clip(r_arr, 0.0, 1.0)
    if m_arr is not None:
        orm[:, :, 2] = np.clip(m_arr, 0.0, 1.0)

    out_im = bpy.data.images.new("Baked_ORM", width=res, height=res, alpha=False)
    out_im.colorspace_settings.name = "Non-Color"
    out_im.pixels.foreach_set(orm.ravel())
    out_im.filepath_raw = str(out_path)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)
    return out_path


def bind_baked_maps_to_low(
    low_meshes: list[bpy.types.Object],
    baked_paths: dict[str, Path],
    res: int,
    out_dir: Path,
    prefix: str,
) -> bpy.types.Material:
    """Create a glTF 2.0-ready Principled BSDF material using baked maps and assign it to low_meshes."""
    mat = bpy.data.materials.new(name=f"{prefix}_BakedPBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    if "albedo" in baked_paths and baked_paths["albedo"].exists():
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        img_a = bpy.data.images.load(str(baked_paths["albedo"]), check_existing=False)
        img_a.colorspace_settings.name = "sRGB"
        img_a.pack()
        tex_a.image = img_a
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

    if "normal" in baked_paths and baked_paths["normal"].exists():
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        img_n = bpy.data.images.load(str(baked_paths["normal"]), check_existing=False)
        img_n.colorspace_settings.name = "Non-Color"
        img_n.pack()
        tex_n.image = img_n
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    has_orm = any(k in baked_paths for k in ("ao", "roughness", "metallic"))
    if has_orm:
        orm_path = out_dir / f"{prefix}_orm.png"
        _build_orm_image(
            baked_paths.get("ao"),
            baked_paths.get("roughness"),
            baked_paths.get("metallic"),
            res,
            orm_path,
        )
        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        img_orm = bpy.data.images.load(str(orm_path), check_existing=False)
        img_orm.colorspace_settings.name = "Non-Color"
        img_orm.pack()
        tex_orm.image = img_orm

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])

        if "roughness" in baked_paths:
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        if "metallic" in baked_paths:
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        if "ao" in baked_paths:
            gltf_grp = nt.nodes.new("ShaderNodeGroup")
            gltf_grp.node_tree = _get_or_create_gltf_output_group()
            nt.links.new(sep.outputs["Red"], gltf_grp.inputs["Occlusion"])

    for obj in low_meshes:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return mat


def _configure_cycles_device(scene: bpy.types.Scene, device_mode: str) -> str:
    """Configure Cycles CPU or GPU (OPTIX -> CUDA fallback) safely across Blender 4.2 & 5.3."""
    scene.render.engine = "CYCLES"
    mode = (device_mode or "auto").lower()
    if mode in ("gpu", "auto"):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
                    if gpu_devs:
                        for d in prefs.devices:
                            d.use = (d.type != "CPU")
                        scene.cycles.device = "GPU"
                        return f"GPU:{backend}"
                except Exception:
                    continue
        except Exception:
            pass
        if mode == "gpu":
            raise RuntimeError("Requested --device gpu, but no Cycles GPU device (OPTIX/CUDA/HIP/METAL) is available.")
    scene.cycles.device = "CPU"
    return "CPU"


def run_bake(
    high_path: Path,
    low_path: Path,
    out_dir: Path,
    prefix: str,
    res: int,
    cage_extrusion: float,
    max_ray_distance: float,
    margin: int,
    samples: int,
    maps: list[str],
    pack_glb: Path | None,
    save_blend: Path | None,
    device: str = "auto",
    target_mesh: str | None = None,
    cage_path: Path | None = None,
) -> dict[str, Any]:
    clear_scene()
    out_dir.mkdir(parents=True, exist_ok=True)

    high_added = import_objects(high_path, "high")
    low_added = import_objects(low_path, "low")
    cage_added = import_objects(cage_path, "cage") if cage_path is not None else []

    shapes = rig_adapter.get_bone_custom_shapes()
    high_meshes = [o for o in high_added if rig_adapter.is_scene_mesh(o, shapes)]
    low_meshes = [o for o in low_added if rig_adapter.is_scene_mesh(o, shapes)]
    cage_meshes = [o for o in cage_added if rig_adapter.is_scene_mesh(o, shapes)]
    low_arms = [o for o in low_added if o.type == "ARMATURE"]
    for cm in cage_meshes:
        cm.hide_render = True
        cm.hide_viewport = True

    if target_mesh:
        filtered = [o for o in low_meshes if o.name == target_mesh or o.name.lower() == target_mesh.lower()]
        if not filtered:
            raise RuntimeError(
                f"Requested --target-mesh '{target_mesh}' not found in low-poly input. Available: {[o.name for o in low_meshes]}"
            )
        low_meshes = filtered

    if not high_meshes:
        raise RuntimeError(f"No mesh objects found in high-poly input: {high_path}")
    if not low_meshes:
        raise RuntimeError(f"No mesh objects found in low-poly input: {low_path}")

    # Hide high-poly armatures or empties if any; keep high_meshes visible for Cycles raycasting
    warnings: list[str] = []
    for lm in low_meshes:
        if ensure_uv_layer(lm):
            warnings.append(f"Low-poly mesh '{lm.name}' had no UVs; auto-generated Smart UV Project.")

    # Configure Blender Cycles Baker (GPU OPTIX/CUDA or CPU)
    scene = bpy.context.scene
    active_device = _configure_cycles_device(scene, device)
    scene.cycles.use_denoising = False
    scene.cycles.samples = max(1, samples)
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1

    # Neutral white world for AO bake
    world = bpy.data.worlds.new("BakeWorld")
    scene.world = world
    world.use_nodes = True
    nt_w = world.node_tree
    bg = next((n for n in nt_w.nodes if n.bl_idname == "ShaderNodeBackground"), None)
    if bg:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Bake settings
    bake_cfg = scene.render.bake
    bake_cfg.use_selected_to_active = True
    bake_cfg.use_cage = True
    if cage_meshes and len(low_meshes) == 1 and len(cage_meshes[0].data.polygons) == len(low_meshes[0].data.polygons):
        bake_cfg.cage_object = cage_meshes[0]
        bake_cfg.cage_extrusion = 0.0
    else:
        bake_cfg.cage_object = None
        bake_cfg.cage_extrusion = float(cage_extrusion)
    bake_cfg.max_ray_distance = float(max_ray_distance)
    bake_cfg.margin = int(margin)
    bake_cfg.use_clear = True
    bake_cfg.normal_space = "TANGENT"
    bake_cfg.normal_r = "POS_X"
    bake_cfg.normal_g = "POS_Y"
    bake_cfg.normal_b = "POS_Z"

    # Keep view transform Raw during save/bake to prevent color distortion on data maps
    scene.view_settings.view_transform = "Standard"

    baked_paths: dict[str, Path] = {}
    map_stats: dict[str, dict[str, Any]] = {}

    for map_name in maps:
        is_color = map_name == "albedo"
        use_float = map_name == "normal"
        img = bpy.data.images.new(
            name=f"{prefix}_{map_name}",
            width=res,
            height=res,
            alpha=False,
            float_buffer=use_float,
        )
        img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"

        created_nodes = _ensure_low_bake_target(low_meshes, img)
        try:
            for idx, low_obj in enumerate(low_meshes):
                bake_cfg.use_clear = (idx == 0)
                bpy.ops.object.select_all(action="DESELECT")
                for hm in high_meshes:
                    hm.select_set(True)
                low_obj.select_set(True)
                bpy.context.view_layer.objects.active = low_obj

                if map_name == "normal":
                    scene.cycles.samples = max(4, min(samples, 16))
                    bpy.ops.object.bake(type="NORMAL")
                elif map_name == "albedo":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with route_bsdf_channel_to_emit(high_meshes, "Base Color", (0.8, 0.8, 0.8, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "roughness":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with route_bsdf_channel_to_emit(high_meshes, "Roughness", (0.5, 0.5, 0.5, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "metallic":
                    scene.cycles.samples = max(4, min(samples, 16))
                    with route_bsdf_channel_to_emit(high_meshes, "Metallic", (0.0, 0.0, 0.0, 1.0)):
                        bpy.ops.object.bake(type="EMIT")
                elif map_name == "ao":
                    scene.cycles.samples = max(samples, 16)
                    bpy.ops.object.bake(type="AO")
        finally:
            _cleanup_low_bake_target(created_nodes)

        out_png = out_dir / f"{prefix}_{map_name}.png"
        img.filepath_raw = str(out_png)
        img.file_format = "PNG"
        img.save()
        baked_paths[map_name] = out_png
        map_stats[map_name] = {
            "path": str(out_png),
            "size_kb": round(out_png.stat().st_size / 1024.0, 1),
            **compute_image_stats(img),
        }
        bpy.data.images.remove(img)

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    packed_glb_str = None
    if pack_glb is not None:
        bind_baked_maps_to_low(low_meshes, baked_paths, res, out_dir, prefix)
        pack_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        export_objs = list(low_arms) + list(low_meshes)
        for o in export_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = export_objs[0]
        bpy.ops.export_scene.gltf(
            filepath=str(pack_glb),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_skins=bool(low_arms),
            export_materials="EXPORT",
            export_animations=False,
        )
        packed_glb_str = str(pack_glb)

    return {
        "ok": True,
        "high": str(high_path),
        "low": str(low_path),
        "device_used": active_device,
        "target_meshes": [o.name for o in low_meshes],
        "res": res,
        "cage_extrusion": cage_extrusion,
        "maps": {k: str(v) for k, v in baked_paths.items()},
        "map_stats": map_stats,
        "packed_glb": packed_glb_str,
        "low_armatures_preserved": [a.name for a in low_arms],
        "blend_path": str(save_blend) if save_blend else None,
        "warnings": warnings,
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Blender Cycles high-to-low cage map baker (GPU/CPU)")
    parser.add_argument("--high", required=True, help="High-poly source mesh (.glb/.fbx/.obj/.blend)")
    parser.add_argument("--low", required=True, help="Low-poly UV-unwrapped target mesh (.glb/.fbx/.obj/.blend)")
    parser.add_argument("--out-dir", required=True, help="Directory for output baked PNG maps")
    parser.add_argument("--prefix", help="Output filename prefix (defaults to low-poly file stem)")
    parser.add_argument("--res", type=int, default=2048, help="Output texture resolution (e.g. 1024, 2048, 4096)")
    parser.add_argument("--cage-extrusion", type=float, default=0.03, help="Cage extrusion distance in meters")
    parser.add_argument("--max-ray-distance", type=float, default=0.0, help="Max ray distance in meters (0 = unlimited)")
    parser.add_argument("--margin", type=int, default=16, help="UV island dilation margin in pixels")
    parser.add_argument("--samples", type=int, default=16, help="Cycles bake samples")
    parser.add_argument("--maps", default="normal,albedo,roughness,metallic,ao", help="Comma-separated maps to bake")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="Cycles bake device (default auto)")
    parser.add_argument("--target-mesh", help="Optional single low-poly submesh name to bake (e.g. Head or Body)")
    parser.add_argument("--cage-object", help="Optional custom extruded bake cage mesh (.glb/.blend) matching low-poly topology")
    parser.add_argument("--pack-glb", help="Optional output .glb with baked maps bound onto low-poly mesh (preserves skinning)")
    parser.add_argument("--save-blend", help="Optional .blend path to save baking scene")
    args = parser.parse_args(argv)

    high_p = Path(args.high).resolve()
    low_p = Path(args.low).resolve()
    out_dir = Path(args.out_dir).resolve()
    prefix = args.prefix or low_p.stem

    req_maps = [m.strip().lower() for m in args.maps.split(",") if m.strip()]
    invalid = [m for m in req_maps if m not in VALID_MAPS]
    if invalid:
        raise ValueError(f"Unsupported bake map(s): {invalid}. Valid: {VALID_MAPS}")

    res = run_bake(
        high_path=high_p,
        low_path=low_p,
        out_dir=out_dir,
        prefix=prefix,
        res=args.res,
        cage_extrusion=args.cage_extrusion,
        max_ray_distance=args.max_ray_distance,
        margin=args.margin,
        samples=args.samples,
        maps=req_maps,
        pack_glb=Path(args.pack_glb).resolve() if args.pack_glb else None,
        save_blend=Path(args.save_blend).resolve() if args.save_blend else None,
        device=args.device,
        target_mesh=args.target_mesh,
        cage_path=Path(args.cage_object).resolve() if args.cage_object else None,
    )
    print("BAKE_RESULT_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()
