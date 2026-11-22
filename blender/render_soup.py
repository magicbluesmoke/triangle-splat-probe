"""F0 — render a triangle soup under real lights and dump albedo / normal passes.

Usage:
    blender --background --python blender/render_soup.py -- \
        --npz data/selftest/synth.npz --out out/f0 --views "0,10,3;90,20,3" --res 1280x720

Every render writes three images:
  <name>_beauty.png  lit render (the only one that uses an illumination model)
  <name>_albedo.png  flat emission of the per-face colour (no lighting; the albedo ceiling)
  <name>_normal.png  world-space normals encoded as RGB

The flat passes exist so that "it looks fine lit" can never be confused with "the albedo is right".
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from tsp.off_io import load_npz  # noqa: E402


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.float64) / 255.0 if c.max() > 1.0 else c.astype(np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def build_mesh(soup, name="soup"):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(soup.verts.tolist(), [], soup.faces.tolist())
    mesh.update()
    mesh.validate(verbose=False)

    col = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    rgba = srgb_to_linear(soup.colors).astype(np.float32)
    for poly in mesh.polygons:
        c = rgba[poly.index]
        for li in poly.loop_indices:
            col.data[li].color = (float(c[0]), float(c[1]), float(c[2]), 1.0)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_material(kind="shaded", roughness=0.75):
    mat = bpy.data.materials.new(f"soup_{kind}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"

    if kind == "shaded":
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.3
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    elif kind == "albedo":
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(vcol.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    elif kind == "normal":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(geo.outputs["Normal"], mul.inputs[0])
        nt.links.new(mul.outputs["Vector"], add.inputs[0])
        nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    else:
        raise ValueError(kind)
    return mat


def make_world(color=(0.05, 0.05, 0.05), strength=0.3):
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    bpy.context.scene.world = world
    return world


def add_light(name, kind, location, energy, size=2.0, color=(1, 1, 1), target=(0, 0, 0)):
    light = bpy.data.lights.new(name, type=kind)
    light.energy = energy
    light.color = color
    if kind == "AREA":
        light.size = size
    if kind == "SUN":
        light.angle = math.radians(3.0)
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    return obj


def set_rig(key_energy=120.0, fill_energy=40.0, center=(0, 0, 0), radius=1.0):
    """Two-light rig positioned and powered relative to the scene scale.

    Energy scales with radius^2 so inverse-square falloff does not turn a 150-unit capture
    into a black frame; positions scale with the bounding radius for the same reason.
    """
    k = max(radius, 1e-6) / 1.35
    e2 = k * k
    c = Vector(center)
    key_dir = Vector((0.6, -0.55, 0.85)).normalized()
    fill_dir = Vector((-0.7, 0.4, 0.45)).normalized()
    add_light(
        "key", "AREA", c + key_dir * radius * 1.9, key_energy * e2,
        size=radius * 0.9, target=tuple(c),
    )
    add_light(
        "fill", "AREA", c + fill_dir * radius * 1.9, fill_energy * e2,
        size=radius * 1.1, color=(0.85, 0.9, 1.0), target=tuple(c),
    )


def add_camera(az_deg, el_deg, dist, target=(0, 0, 0)):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 35.0
    cam = bpy.data.objects.new("cam", cam_data)
    az, el = math.radians(az_deg), math.radians(el_deg)
    loc = Vector(
        (
            target[0] + dist * math.cos(el) * math.sin(az),
            target[1] - dist * math.cos(el) * math.cos(az),
            target[2] + dist * math.sin(el),
        )
    )
    cam.location = loc
    cam.rotation_euler = (Vector(target) - loc).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def setup_render(res, samples, transparent=False, rgba=False):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 4
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = transparent
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA" if rgba else "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0


def render_to(path: Path) -> float:
    bpy.context.scene.render.filepath = str(path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - t0


def parse_views(spec: str):
    views = []
    for chunk in spec.split(";"):
        az, el, dist = (float(x) for x in chunk.split(","))
        views.append((az, el, dist))
    return views


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="out/f0")
    ap.add_argument("--views", default="0,12,3;70,25,3.2;200,5,2.6")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--flat-samples", type=int, default=8)
    ap.add_argument(
        "--coverage",
        action="store_true",
        help="also render an RGBA coverage pass (<name>_alpha.png) for hole/silhouette metrics",
    )
    ap.add_argument("--target", default="0,0,0")
    ap.add_argument(
        "--radius",
        type=float,
        default=None,
        help="scene radius for the light rig when --fit is not used (reproduce a fixed rig)",
    )
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--fit",
        action="store_true",
        help="frame from the soup bounding box: views are (az, el, distance-in-bbox-radii)",
    )
    args = ap.parse_args(argv)

    W, H = (int(x) for x in args.res.lower().split("x"))
    target = tuple(float(x) for x in args.target.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    soup = load_npz(args.npz)
    if args.fit:
        lo, hi = soup.verts.min(axis=0), soup.verts.max(axis=0)
        target = tuple(((lo + hi) / 2.0).tolist())
        radius = float(np.linalg.norm(hi - lo) / 2.0)
        # robust framing: raw triangular splats carry stray floaters that inflate the AABB
        p2, p98 = np.percentile(soup.verts, [2, 98], axis=0)
        target = tuple(((p2 + p98) / 2.0).tolist())
        radius = float(np.linalg.norm(p98 - p2) / 2.0)
        print(
            f"TSP_FIT aabb {lo.round(2).tolist()} .. {hi.round(2).tolist()} | "
            f"robust centre {np.round(target, 2).tolist()} radius {radius:.2f}"
        )
    else:
        radius = args.radius if args.radius is not None else 1.0
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = build_mesh(soup)
    shaded = make_material("shaded")
    obj.data.materials.append(shaded)

    make_world()
    set_rig(center=target, radius=radius)
    setup_render((W, H), args.samples)

    stats = {"npz": str(args.npz), "tris": int(len(soup.faces)), "views": [], "warnings": []}
    stats.update(soup.stats())

    # push camera far plane out for large scenes
    bpy.context.scene.camera = None

    for i, (az, el, dist) in enumerate(parse_views(args.views)):
        name = f"{args.name or Path(args.npz).stem}_v{i:02d}"
        if args.fit:
            dist = dist * radius
        cam = add_camera(az, el, dist, target)
        cam.data.clip_end = max(100.0, dist * 100)
        beauty = out / f"{name}_beauty.png"
        t_beauty = render_to(beauty)

        # flat albedo pass
        obj.data.materials[0] = make_material("albedo")
        setup_render((W, H), args.flat_samples, transparent=False)
        bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
        t_albedo = render_to(out / f"{name}_albedo.png")

        # flat normal pass
        obj.data.materials[0] = make_material("normal")
        t_normal = render_to(out / f"{name}_normal.png")

        # coverage pass: geometry seen against a transparent film, so holes inside the
        # silhouette can be told apart from background outside it
        t_alpha = 0.0
        if args.coverage:
            setup_render((W, H), args.flat_samples, transparent=True, rgba=True)
            t_alpha = render_to(out / f"{name}_alpha.png")

        # restore lighting state for the next beauty render
        obj.data.materials[0] = shaded
        make_world()
        setup_render((W, H), args.samples)

        stats["views"].append(
            {
                "view": i,
                "az": az,
                "el": el,
                "dist": dist,
                "beauty_png": str(beauty),
                "seconds": {
                    "beauty": round(t_beauty, 2),
                    "albedo": round(t_albedo, 2),
                    "normal": round(t_normal, 2),
                    "alpha": round(t_alpha, 2),
                },
            }
        )
        bpy.data.objects.remove(cam, do_unlink=True)

    (out / "render_stats.json").write_text(json.dumps(stats, indent=2))
    print("TSP_STATS " + json.dumps({"out": str(out), "tris": stats["tris"], "views": len(stats["views"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
