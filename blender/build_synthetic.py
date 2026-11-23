"""F1 — generate the ground-truth scene, two light rigs and a camera set.

Why a synthetic scene first: the probe must separate "wrong albedo" from "wrong shading", and that
is only possible when ground-truth albedo and normals exist. Real captures are evaluation, not
development.

Outputs (under --out):
  gt/<view>_A.png        beauty under rig A (training lighting)
  gt/<view>_B.png        beauty under rig B (held-out lighting, never seen during fitting)
  gt/<view>_albedo.png   flat albedo
  gt/<view>_normal.png   world-space normals (RGB)
  scene.npz              ground-truth-albedo triangle soup (also a valid F0 input)
  cameras.json           per-view extrinsics/intrinsics
  rigs.json              both light rigs in a portable form

Usage:
    blender --background --python blender/build_synthetic.py -- --out data/synthetic --views 24
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from tsp.off_io import TriangleSoup, save_npz

ROOM = {"w": 5.2, "d": 5.2, "h": 2.6}

# Second geometry class for F7. Same open-top / open-front set convention as the
# room (a ceiling or a back wall behind the camera would block the sun, which is
# what rig A is for), but a different class: 12 x 5 x 3.6 instead of 5.2 cubed,
# five columns down the length, a raised platform, and a longer face-size tail
# from 48-sided cylinders meeting flat walls. The answer F7 wants is whether the
# albedo solve and the prior transfer to this, not whether the room repeats.
# Obstacles are the column/plinth footprints. A camera ring that crosses one
# puts the camera *inside* a column: the frame renders 100% covered and 100%
# dark, contributes equations for those faces, and looks like a lighting result.
# They are declared so main() can assert clearances instead of hoping.
# The hall keeps its historical layout verbatim (ring_frac 1.0, columns at
# |x| <= 3.6, no clearance check): its solve report is the first F7 result and
# re-jigging the geometry would orphan it. One of its 24 rig A frames (v007)
# stands 0.185 m from a column face and is 96% black at full coverage - stated
# in the README rather than fixed here.
HALL = {"w": 12.0, "d": 5.0, "h": 3.6}

# Third class, for the lambda question: same open-set convention, but a dense
# column screen (2 x 4) so rig A sees a much smaller fraction of faces than the
# room's 77% and rather more than the hall's 46%. Coverage is the variable the
# selection rule appears to depend on, so this class exists to move it, not to
# be a nicer picture.
GALLERY = {
    "w": 8.0, "d": 6.0, "h": 3.0, "ring_frac": 0.9, "check_clearance": True,
    "obstacles": [(-1.2, -1.4, 0.30), (1.2, -1.4, 0.30), (-1.2, 0.4, 0.30), (1.2, 0.4, 0.30)],
}
CLASSES = {"room": ROOM, "hall": HALL, "gallery": GALLERY}

# Fourth class, built for the F8 lambda rule and not used to derive it. The rule
# is dimensioned (a smoothing length in metres), so the class has to move the
# quantity that converts metres into graph steps: median triangle edge length.
# Same open-set convention, but a 14 m set carrying deliberately coarse
# primitives (0.9 m columns and spheres at 48 segments, a large torus), which
# puts the median edge roughly 2-3x the room's. If the rule is real it predicts
# a *smaller* relative lambda here than on the room, before the sweep runs.
ATRIUM = {
    "w": 14.0, "d": 14.0, "h": 4.5, "ring_frac": 0.78, "check_clearance": True,
    "obstacles": [(-2.4, -2.4, 0.90), (2.4, -2.4, 0.90), (-2.4, 2.4, 0.90),
                  (2.4, 2.4, 0.90), (0.0, -3.2, 0.90), (0.0, 3.2, 0.90)],
}
CLASSES["atrium"] = ATRIUM

# Dielectric specular level of the Principled BSDF. The probe's shading model is
# pure Lambertian, so a specular lobe in the GT shows up as a Fresnel rim the
# analytic model cannot reproduce (6x error at grazing incidence). Zero it for
# a GT that matches the probe's premise.
SPECULAR_IOR = 0.5

# albedo in sRGB 0-255, roughness in 0-1
MATERIALS = [
    ("wall", (232, 228, 220), 0.85),
    ("floor", (120, 96, 74), 0.55),
    ("red", (196, 62, 52), 0.45),
    ("blue", (48, 92, 176), 0.30),
    ("green", (74, 140, 84), 0.70),
    ("gold", (204, 164, 62), 0.20),
    ("white", (240, 240, 236), 0.60),
    # hall-only: a second class should not reuse the room's palette exactly, or
    # a material-clustered report cannot tell the two sets apart
    ("stone", (198, 198, 196), 0.80),
    ("ochre", (168, 120, 64), 0.60),
]


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def make_material(name, rgb255, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    lin = srgb_to_linear(rgb255)
    bsdf.inputs["Base Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = SPECULAR_IOR
    mat["albedo_srgb"] = list(rgb255)
    mat["roughness"] = roughness
    return mat


def add_plane(name, size, location, rotation, mat):
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    return ob


def add_primitive(kind, location, scale, mat, **kw):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=location)
    elif kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(location=location, major_radius=1.0, minor_radius=0.35, major_segments=64, minor_segments=24)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1.0, depth=2.0, location=location)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=1.0, radius2=0.0, depth=2.0, location=location)
    else:
        raise ValueError(kind)
    ob = bpy.context.active_object
    ob.scale = scale
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth() if kind in ("sphere", "torus", "cone", "cylinder") else bpy.ops.object.shade_flat()
    return ob


def build_room():
    mats = {name: make_material(name, rgb, rough) for name, rgb, rough in MATERIALS}
    w, d, h = ROOM["w"], ROOM["d"], ROOM["h"]
    add_plane("floor", max(w, d) * 2, (0, 0, 0), (0, 0, 0), mats["floor"])
    # open-top set: a ceiling would block the sun, which is the whole point of rig A
    add_plane("wall_back", max(w, d) * 2, (0, d / 2, h / 2), (math.pi / 2, 0, 0), mats["wall"])
    # no front wall: the camera films the set from outside the open side
    add_plane("wall_left", max(w, d) * 2, (-w / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), mats["wall"])
    add_plane("wall_right", max(w, d) * 2, (w / 2, 0, h / 2), (math.pi / 2, 0, -math.pi / 2), mats["wall"])

    objects = [
        add_primitive("sphere", (-0.7, -0.2, 0.55), (0.55, 0.55, 0.55), mats["red"]),
        add_primitive("cube", (0.55, 0.35, 0.35), (0.5, 0.5, 0.7), mats["blue"]),
        add_primitive("torus", (0.0, -0.9, 0.8), (0.45, 0.45, 0.45), mats["green"]),
        add_primitive("cylinder", (0.95, -0.55, 0.35), (0.28, 0.28, 0.35), mats["gold"]),
        add_primitive("cone", (-0.95, 0.6, 0.45), (0.35, 0.35, 0.45), mats["white"]),
    ]
    return mat_mats(mats), objects


def build_hall():
    """Long hall with columns: same set convention, different topology class."""
    mats = {name: make_material(name, rgb, rough) for name, rgb, rough in MATERIALS}
    w, d, h = HALL["w"], HALL["d"], HALL["h"]
    add_plane("floor", max(w, d) * 1.5, (0, 0, 0), (0, 0, 0), mats["floor"])
    add_plane("wall_back", max(w, d) * 1.5, (0, d / 2, h / 2), (math.pi / 2, 0, 0), mats["wall"])
    # no front wall: the camera films the length of the hall from the open end
    add_plane("wall_left", max(w, d) * 1.5, (-w / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), mats["wall"])
    add_plane("wall_right", max(w, d) * 1.5, (w / 2, 0, h / 2), (math.pi / 2, 0, -math.pi / 2), mats["wall"])

    objects = []
    # five columns down the length: 48-sided cylinders against flat walls give
    # the face-size distribution the room does not have
    for i, x in enumerate((-3.6, -1.8, 0.0, 1.8, 3.6)):
        objects.append(add_primitive("cylinder", (x, 0.55, h / 2), (0.32, 0.32, h / 2),
                                     mats["stone" if i % 2 else "wall"]))
    objects += [
        add_primitive("cube", (-3.4, -0.9, 0.15), (2.2, 1.6, 0.3), mats["stone"]),
        add_primitive("torus", (-3.4, -0.9, 0.75), (0.55, 0.55, 0.55), mats["ochre"]),
        add_primitive("cone", (3.2, -1.0, 0.45), (0.5, 0.5, 0.45), mats["red"]),
        add_primitive("sphere", (1.5, -1.2, 0.42), (0.42, 0.42, 0.42), mats["green"]),
        add_primitive("cube", (2.6, 0.1, 0.35), (0.7, 0.7, 0.7), mats["blue"]),
    ]
    return mat_mats(mats), objects


def build_gallery():
    """Courtyard gallery: a 2 x 4 column screen plus a central plinth."""
    mats = {name: make_material(name, rgb, rough) for name, rgb, rough in MATERIALS}
    w, d, h = GALLERY["w"], GALLERY["d"], GALLERY["h"]
    span = max(w, d) * 1.4
    add_plane("floor", span, (0, 0, 0), (0, 0, 0), mats["floor"])
    add_plane("wall_back", span, (0, d / 2, h / 2), (math.pi / 2, 0, 0), mats["wall"])
    add_plane("wall_left", span, (-w / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), mats["wall"])
    add_plane("wall_right", span, (w / 2, 0, h / 2), (math.pi / 2, 0, -math.pi / 2), mats["wall"])

    objects = []
    for i, (x, y, rad) in enumerate(GALLERY["obstacles"]):
        objects.append(add_primitive("cylinder", (x, y, h / 2), (rad, rad, h / 2),
                                     mats["stone" if i % 2 else "wall"]))
    objects += [
        add_primitive("cube", (0.0, 1.9, 0.35), (1.1, 0.5, 0.35), mats["stone"]),
        add_primitive("sphere", (0.0, 1.9, 0.95), (0.32, 0.32, 0.32), mats["blue"]),
        add_primitive("cube", (-3.0, -1.9, 0.2), (0.6, 1.4, 0.2), mats["ochre"]),
        add_primitive("cube", (3.0, -1.9, 0.2), (0.6, 1.4, 0.2), mats["ochre"]),
        add_primitive("cone", (0.0, -2.0, 0.4), (0.45, 0.45, 0.4), mats["red"]),
    ]
    return mat_mats(mats), objects


def build_atrium():
    """F8 class: a 14 m set of deliberately coarse primitives.

    Not a picture — a measurement. The lambda rule is a smoothing length in
    metres, so this class moves the metres-per-graph-step conversion: 0.9 m
    columns and spheres at 48 segments put the median triangle edge 2-3x the
    room's, and a wall-to-wall plinth band gives the prior a real boundary to
    blur across. Coverage here is not tuned to match F7's range; the point is a
    different scale, not a fourth point on the same curve.
    """
    mats = {name: make_material(name, rgb, rough) for name, rgb, rough in MATERIALS}
    w, d, h = ATRIUM["w"], ATRIUM["d"], ATRIUM["h"]
    span = max(w, d) * 1.35
    add_plane("floor", span, (0, 0, 0), (0, 0, 0), mats["floor"])
    add_plane("wall_back", span, (0, d / 2, h / 2), (math.pi / 2, 0, 0), mats["wall"])
    add_plane("wall_left", span, (-w / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), mats["wall"])
    add_plane("wall_right", span, (w / 2, 0, h / 2), (math.pi / 2, 0, -math.pi / 2), mats["wall"])

    objects = []
    for i, (x, y, rad) in enumerate(ATRIUM["obstacles"]):
        objects.append(add_primitive("cylinder", (x, y, h / 2), (rad, rad, h / 2),
                                     mats["stone" if i % 2 else "wall"]))
    objects += [
        add_primitive("sphere", (-1.8, 0.4, 0.90), (0.90, 0.90, 0.90), mats["red"]),
        add_primitive("sphere", (1.8, 0.4, 0.90), (0.90, 0.90, 0.90), mats["blue"]),
        add_primitive("sphere", (0.0, 1.9, 0.90), (0.90, 0.90, 0.90), mats["green"]),
        add_primitive("torus", (0.0, -1.6, 0.70), (1.40, 1.40, 1.40), mats["gold"]),
        add_primitive("cube", (0.0, 0.0, 0.25), (4.0, 1.2, 0.25), mats["ochre"]),
    ]
    return mat_mats(mats), objects


def mat_mats(m):
    return list(m.values())


def clear_lights():
    for ob in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(ob, do_unlink=True)


def rig_a():
    clear_lights()
    sun = bpy.data.lights.new("sunA", type="SUN")
    sun.energy = 4.0
    sun.angle = math.radians(6.0)
    ob = bpy.data.objects.new("sunA", sun)
    ob.rotation_euler = (math.radians(52), 0.0, math.radians(35))
    bpy.context.collection.objects.link(ob)

    area = bpy.data.lights.new("fillA", type="AREA")
    area.energy = 60.0
    area.size = 2.0
    area.color = (0.9, 0.95, 1.0)
    ob2 = bpy.data.objects.new("fillA", area)
    ob2.location = (-1.4, -1.0, 2.2)
    ob2.rotation_euler = (Vector((0, 0, 0.6)) - Vector(ob2.location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob2)
    return {
        "name": "A",
        "lights": [
            {"type": "SUN", "energy": 4.0, "rotation_deg": [52, 0, 35], "color": [1, 1, 1], "angle_deg": 6.0},
            {"type": "AREA", "energy": 60.0, "location": [-1.4, -1.0, 2.2], "size": 2.0, "color": [0.9, 0.95, 1.0]},
        ],
    }


def rig_b():
    clear_lights()
    sun = bpy.data.lights.new("sunB", type="SUN")
    sun.energy = 3.0
    sun.angle = math.radians(2.0)
    sun.color = (1.0, 0.86, 0.68)
    ob = bpy.data.objects.new("sunB", sun)
    ob.rotation_euler = (math.radians(28), 0, math.radians(-130))
    bpy.context.collection.objects.link(ob)

    lamp = bpy.data.lights.new("lampB", type="POINT")
    lamp.energy = 90.0
    lamp.color = (1.0, 0.72, 0.45)
    lamp.shadow_soft_size = 0.25
    ob2 = bpy.data.objects.new("lampB", lamp)
    ob2.location = (1.1, 1.1, 0.9)
    bpy.context.collection.objects.link(ob2)
    return {
        "name": "B",
        "lights": [
            {"type": "SUN", "energy": 3.0, "rotation_deg": [28, 0, -130], "color": [1.0, 0.86, 0.68], "angle_deg": 2.0},
            {"type": "POINT", "energy": 90.0, "location": [1.1, 1.1, 0.9], "radius": 0.25, "color": [1.0, 0.72, 0.45]},
        ],
    }


def add_camera(az_deg, el_deg, dist, target=(0, 0, 0.9)):
    data = bpy.data.cameras.new("cam")
    data.lens = 28.0
    cam = bpy.data.objects.new("cam", data)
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


def setup_render(res, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    # direct light only: the F1 probe evaluates an analytic direct model, so
    # global illumination would be absorbed into the fitted albedo
    sc.cycles.max_bounces = 0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"


def render_to(path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def flat_materials(kind):
    """Emission materials that dump albedo or world normal without any lighting."""
    out = []
    for name, rgb, rough in MATERIALS:
        mat = bpy.data.materials.new(f"{name}_{kind}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        if kind == "albedo":
            lin = srgb_to_linear(rgb)
            emit.inputs["Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
        else:
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            mul = nt.nodes.new("ShaderNodeVectorMath")
            mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = (0.5, 0.5, 0.5)
            add = nt.nodes.new("ShaderNodeVectorMath")
            add.operation = "ADD"
            add.inputs[1].default_value = (0.5, 0.5, 0.5)
            nt.links.new(geo.outputs["Normal"], mul.inputs[0])
            nt.links.new(mul.outputs["Vector"], add.inputs[0])
            nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], o.inputs["Surface"])
        out.append(mat)
    return out


def swap_all_materials(kind):
    """Replace every object's material slots with the flat pass material of the matching name."""
    by_name = {name: m for name, m in zip([m[0] for m in MATERIALS], flat_materials(kind))}
    swapped = 0
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for slot in ob.material_slots:
            if slot.material is None:
                continue
            base = slot.material.name.split(".")[0]
            for suffix in ("_albedo", "_normal"):
                base = base.removesuffix(suffix)
            if base in by_name:
                slot.material = by_name[base]
                swapped += 1
    if swapped == 0:
        raise RuntimeError(f"flat {kind} pass swapped no materials — names did not match")
    return swapped


def snapshot_materials():
    """Record each object's material slots so a flat pass cannot leak into the next beauty render."""
    return [
        (ob, [slot.material for slot in ob.material_slots])
        for ob in bpy.data.objects
        if ob.type == "MESH"
    ]


def restore_materials(snapshot):
    for ob, mats in snapshot:
        for slot, mat in zip(ob.material_slots, mats):
            slot.material = mat


def build_from_soup(npz_path: Path):
    """Load a triangle soup and build the set from it, so GT and probe share identical geometry."""
    from tsp.off_io import load_npz

    soup = load_npz(npz_path)
    mesh = bpy.data.meshes.new("soup")
    mesh.from_pydata(soup.verts.tolist(), [], soup.faces.tolist())
    mesh.update()
    col = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    lin = np.where(
        soup.colors[:, :3].astype(np.float64) / 255.0 <= 0.04045,
        (soup.colors[:, :3].astype(np.float64) / 255.0) / 12.92,
        (((soup.colors[:, :3].astype(np.float64) / 255.0) + 0.055) / 1.055) ** 2.4,
    )
    for poly in mesh.polygons:
        c = lin[poly.index]
        for li in poly.loop_indices:
            col.data[li].color = (float(c[0]), float(c[1]), float(c[2]), 1.0)
    obj = bpy.data.objects.new("soup", mesh)
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("soup_shaded")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    bsdf.inputs["Roughness"].default_value = 0.6
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = SPECULAR_IOR
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def soup_flat_material(kind):
    mat = bpy.data.materials.new(f"soup_{kind}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    if kind == "albedo":
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        nt.links.new(vcol.outputs["Color"], emit.inputs["Color"])
    else:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geo.outputs["Normal"], mul.inputs[0])
        nt.links.new(mul.outputs["Vector"], add.inputs[0])
        nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def export_soup(path: Path) -> dict:
    """Export the whole scene as one triangle soup with ground-truth albedo colours."""
    dg = bpy.context.evaluated_depsgraph_get()
    verts, faces, colors = [], [], []
    color_of = {m[0]: m[1] for m in MATERIALS}
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mw = ob.matrix_world
        base = len(verts)
        for v in me.vertices:
            co = mw @ v.co
            verts.append([co.x, co.y, co.z])
        mat_name = ob.material_slots[0].material.name.split(".")[0] if ob.material_slots else "wall"
        rgb = color_of.get(mat_name, (200, 200, 200))
        for lt in me.loop_triangles:
            faces.append([base + lt.vertices[0], base + lt.vertices[1], base + lt.vertices[2]])
            colors.append([rgb[0], rgb[1], rgb[2], 255])
        ev.to_mesh_clear()
    soup = TriangleSoup(np.array(verts), np.array(faces), np.array(colors, dtype=np.uint8))
    save_npz(soup, path)
    return soup.stats()


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--flat-samples", type=int, default=4)
    ap.add_argument("--class", dest="cls", choices=sorted(CLASSES), default="room",
                    help="which synthetic geometry class to build (F7 needs a second one)")
    ap.add_argument("--dist", type=float, default=None,
                    help="camera ring radius; defaults to the class's open half-depth")
    ap.add_argument("--no-specular", action="store_true", help="zero the Principled specular lobe (Lambertian GT)")
    ap.add_argument("--only-view", type=int, default=None, help="render just this view index (debug)")
    ap.add_argument("--both-rigs", action="store_true", default=True)
    ap.add_argument(
        "--soup",
        default=None,
        help="render an existing .npz soup instead of the procedural room; GT and probe then share geometry",
    )
    args = ap.parse_args(argv)
    if args.no_specular:
        global SPECULAR_IOR
        SPECULAR_IOR = 0.0

    setcfg = CLASSES[args.cls]
    if args.dist is None:
        # ring radius = a fraction of the open half-depth. At exactly d/2 the
        # az=180 cameras sit in the back-wall plane: with a column screen in
        # front they render an all-black frame that still has coverage and is
        # silently counted in the solve. The room's historical set uses 1.0 and
        # is left alone so its published numbers stay reproducible.
        args.dist = setcfg.get("ring_frac", 1.0) * setcfg["d"] / 2.0
    W, H = (int(x) for x in args.res.lower().split("x"))
    out = Path(args.out)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    soup_mode = bool(args.soup)
    if soup_mode:
        soup_obj = build_from_soup(Path(args.soup))
        soup_shaded = soup_obj.data.materials[0]
        scene_stats = {"soup": str(args.soup), "faces": len(soup_obj.data.polygons)}
        (out / "scene.npz").write_bytes(Path(args.soup).read_bytes())
    else:
        {"room": build_room, "hall": build_hall, "gallery": build_gallery,
         "atrium": build_atrium}[args.cls]()

    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.03, 0.035, 0.04, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.12
    bpy.context.scene.world = world

    scene_stats = {"soup": str(args.soup)} if soup_mode else export_soup(out / "scene.npz")
    (out / "frame.json").write_text(json.dumps({
        "class": args.cls, "dims": setcfg, "dist": args.dist,
        "camera_target_z": setcfg["h"] * 0.35,
    }, indent=2) + "\n")

    rigs = [rig_a(), rig_b()]
    (out / "rigs.json").write_text(json.dumps(rigs, indent=2))

    snap = snapshot_materials()
    ambience = 0.0

    setup_render((W, H), args.samples)
    cameras = []
    cam_locations = []
    for i in range(args.views):
        az = 360.0 * i / args.views
        el = 8.0 + 10.0 * math.sin(math.radians(360.0 * i / args.views))
        cam = add_camera(az, el, args.dist, target=(0, 0, setcfg["h"] * 0.35))
        cam_locations.append((i, cam.location.copy()))
        # a camera inside a column renders a 100%-covered, 100%-dark frame that
        # still feeds the solve: assert the clearance instead of reviewing it
        for ox, oy, rad in (setcfg.get("obstacles", []) if setcfg.get("check_clearance") else []):
            d = math.hypot(cam.location.x - ox, cam.location.y - oy)
            if d < rad + 0.15:
                raise RuntimeError(
                    f"camera {i} at ({cam.location.x:.2f},{cam.location.y:.2f}) is {d:.2f} from "
                    f"the obstacle at ({ox},{oy}) r={rad}: inside the clearance"
                )
        cam.data.clip_end = 100.0
        # A camera outside the set wall films the wall's exterior and silently
        # ruins the GT (it happened: dist 2.6 with walls at +-1.8).
        half_w, half_d = setcfg["w"] / 2.0, setcfg["d"] / 2.0
        if abs(cam.location.x) > half_w or cam.location.y > half_d:
            msg = (
                f"camera {i} at {tuple(round(v, 2) for v in cam.location)} is outside the "
                f"set walls (half extents {half_w}/{half_d}, open front); reduce --dist"
            )
            if soup_mode:
                print(f"TSP_WARN {msg}", flush=True)
            else:
                raise RuntimeError(msg)
        name = f"v{i:03d}"
        cameras.append(
            {
                "view": name,
                "az": az,
                "el": el,
                "dist": args.dist,
                "location": list(cam.location),
                "rotation_euler": list(cam.rotation_euler),
                "lens": cam.data.lens,
            }
        )

        if args.only_view is not None and i != args.only_view:
            bpy.data.objects.remove(cam, do_unlink=True)
            continue

        for rig in rigs:
            # re-apply the rig (lights are cheap to rebuild, and it keeps state explicit)
            rig_a() if rig["name"] == "A" else rig_b()
            setup_render((W, H), args.samples)
            render_to(out / "gt" / f"{name}_{rig['name']}.png")

        # flat passes, lights off
        clear_lights()
        bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
        setup_render((W, H), args.flat_samples)
        if soup_mode:
            alb = soup_flat_material("albedo")
            nrm = soup_flat_material("normal")
            soup_obj.data.materials[0] = alb
            render_to(out / "gt" / f"{name}_albedo.png")
            soup_obj.data.materials[0] = nrm
            render_to(out / "gt" / f"{name}_normal.png")
        else:
            swap_all_materials("albedo")
            render_to(out / "gt" / f"{name}_albedo.png")
            swap_all_materials("normal")
            render_to(out / "gt" / f"{name}_normal.png")

        # restore real materials and ambience, or the next view renders as a flat pass
        if not soup_mode:
            restore_materials(snap)
        else:
            soup_obj.data.materials[0] = soup_shaded
        bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = ambience

        bpy.data.objects.remove(cam, do_unlink=True)
        print(f"TSP_VIEW {name} done", flush=True)

    (out / "cameras.json").write_text(json.dumps(cameras, indent=2))
    print(
        "TSP_STATS "
        + json.dumps({"out": str(out), "views": len(cameras), "res": [W, H], **scene_stats}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
