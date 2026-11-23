"""Render a camera/rig set against an arbitrary soup — the F2 ground-truth pass.

F1's GT builder (`build_synthetic.py`) owns its scene: it builds the room, the
materials and the rigs and writes all three. F2 needs the same thing for a
capture that already exists (`data/external/room.npz`), so this script takes the
soup, a `cameras.json` and a `rigs.json` and renders only what those files say.

Deliberate match to the analytic model:
  * ``max_bounces = 0`` — the probe is direct-only (see the gt24_flat decision in
    GT_MANIFEST.json); indirect light here would be scored as model error.
  * world strength 0 — no ambient term the probe does not have.
  * ``view_transform = Standard`` — the same 8-bit sRGB the scorer decodes.
  * lights are built exactly as ``tsp.shade.parse_lights`` reads them: SUN
    direction from ``rotation_deg``, POINT position/radius, AREA position/size
    facing ``target`` (default 0,0,0.6).

Usage:
    blender --background --python blender/render_rigs.py -- \
        --npz data/external/room.npz --dir data/external/room_f2 \
        --res 640x480 --samples 16 --views v000,v001 --rigs A,B
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from render_soup import (
    build_mesh,
    make_material,
    make_world,
    render_to,
    setup_render,
)

from tsp.off_io import load_npz


def clear_lights() -> None:
    for ob in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(ob, do_unlink=True)


def build_light(lt: dict) -> None:
    kind = lt["type"].upper()
    if kind == "SUN":
        data = bpy.data.lights.new("sun", type="SUN")
        data.angle = math.radians(float(lt.get("angle_deg", 6.0)))
        ob = bpy.data.objects.new("sun", data)
        ob.rotation_euler = tuple(math.radians(v) for v in lt["rotation_deg"])
    elif kind == "POINT":
        data = bpy.data.lights.new("point", type="POINT")
        data.shadow_soft_size = float(lt.get("radius", 0.0))
        ob = bpy.data.objects.new("point", data)
        ob.location = tuple(lt["location"])
    elif kind == "AREA":
        data = bpy.data.lights.new("area", type="AREA")
        data.size = float(lt.get("size", 1.0))
        ob = bpy.data.objects.new("area", data)
        ob.location = tuple(lt["location"])
        target = tuple(lt.get("target", [0.0, 0.0, 0.6]))
        ob.rotation_euler = (Vector(target) - Vector(ob.location)).to_track_quat(
            "-Z", "Y"
        ).to_euler()
    else:
        raise ValueError(f"unsupported light type {kind}")
    data.energy = float(lt["energy"])
    data.color = tuple(lt.get("color", [1.0, 1.0, 1.0]))
    bpy.context.collection.objects.link(ob)


def set_rig(rig: dict) -> None:
    clear_lights()
    for lt in rig["lights"]:
        build_light(lt)


def add_camera(cam: dict):
    data = bpy.data.cameras.new(cam["view"])
    data.lens = float(cam.get("lens", 28.0))
    ob = bpy.data.objects.new(cam["view"], data)
    ob.location = tuple(cam["location"])
    ob.rotation_euler = tuple(cam["rotation_euler"])
    bpy.context.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--dir", required=True, help="dataset dir holding cameras.json/rigs.json")
    ap.add_argument("--out", default=None, help="image dir (default <dir>/gt)")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--specular", type=float, default=0.0,
                    help="Principled specular IOR level; 0 matches the Lambertian probe")
    ap.add_argument("--flat", action="store_true",
                    help="also write <view>_albedo.png / <view>_normal.png (F1-style flat passes)")
    ap.add_argument("--views", default=None, help="comma-separated subset of view names")
    ap.add_argument("--rigs", default=None, help="comma-separated subset of rig names")
    ap.add_argument("--rigs-file", default=None,
                    help="rig list to use instead of <dir>/rigs.json (e.g. per-light isolation)")
    args = ap.parse_args(argv)

    W, H = (int(x) for x in args.res.lower().split("x"))
    root = Path(args.dir)
    out = Path(args.out) if args.out else root / "gt"
    out.mkdir(parents=True, exist_ok=True)
    cams = json.loads((root / "cameras.json").read_text())
    rigs_path = Path(args.rigs_file) if args.rigs_file else root / "rigs.json"
    rigs = {r["name"]: r for r in json.loads(rigs_path.read_text())}
    if args.views:
        want = set(args.views.split(","))
        cams = [c for c in cams if c["view"] in want]
    if args.rigs:
        keep = set(args.rigs.split(","))
        rigs = {k: v for k, v in rigs.items() if k in keep}

    soup = load_npz(args.npz)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = build_mesh(soup)
    shaded = make_material("shaded", roughness=0.75)
    bsdf = next(n for n in shaded.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = args.specular
    obj.data.materials.append(shaded)
    make_world(color=(0.0, 0.0, 0.0), strength=0.0)
    setup_render((W, H), args.samples)
    sc = bpy.context.scene
    sc.cycles.max_bounces = 0  # direct-only, matching the probe's lighting model
    sc.cycles.diffuse_bounces = 0
    sc.cycles.glossy_bounces = 0
    sc.cycles.transmission_bounces = 0

    t_import = time.perf_counter()
    stats = {"npz": args.npz, "dir": str(root), "tris": len(soup.faces),
             "res": [W, H], "samples": args.samples, "bounces": 0, "views": []}
    print(f"TSP_RIGS imported {len(soup.faces)} faces", flush=True)

    if args.flat:
        # geometry check: the same emission passes the synthetic GT uses, so the
        # analytic G-buffer can be compared without any light model in the way
        for cam in cams:
            ob = add_camera(cam)
            ob.data.clip_end = 1000.0
            for kind in ("albedo", "normal"):
                obj.data.materials[0] = make_material(kind)
                path = out / f"{cam['view']}_{kind}.png"
                render_to(path)
                print(f"TSP_RIGS {cam['view']}_{kind} -> {path}", flush=True)
            obj.data.materials[0] = shaded
            bpy.data.objects.remove(ob, do_unlink=True)

    for rig_name, rig in rigs.items():
        set_rig(rig)
        for cam in cams:
            ob = add_camera(cam)
            ob.data.clip_end = 1000.0
            path = out / f"{cam['view']}_{rig_name}.png"
            seconds = render_to(path)
            stats["views"].append({"view": cam["view"], "rig": rig_name,
                                   "file": str(path), "seconds": round(seconds, 2)})
            print(f"TSP_RIGS {cam['view']}_{rig_name} {seconds:.2f}s -> {path}", flush=True)
            bpy.data.objects.remove(ob, do_unlink=True)
    stats["import_seconds"] = round(time.perf_counter() - t_import, 2)
    (root / "render_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("TSP_RIGS done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
