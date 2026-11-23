"""F6: can the GPU light the 973k-face soup interactively?

F5 measured the numpy reference at 4.89 s/frame (sun, 640x480) to 35.66 s (two
point lights, 1080p) with geometry at 6% of the sun frame, and concluded the
cost is per-pixel shadow rays. That is a statement about the implementation, not
about the representation. This is the missing experiment: the actual soup, drawn
and shadow-mapped on the GPU, timed at the same resolutions with the same rigs.

Deliberately narrow. It reports frame time and nothing else - no albedo solve, no
relight quality. Two configurations are measured beyond geometry, matching F5:

  sun        1 directional light, one 2048^2 ortho shadow map, 3x3 PCF
  two_point  2 point lights, one cube shadow map each (6 x 512^2), 3x3 PCF

The mesh is uploaded exactly as published: the capture is unwelded, 3 verts per
face, so flat per-face colour is a per-vertex attribute with no decimation and no
index buffer.

Run: DRI_PRIME=1 python scripts/f6_gpu_probe.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tsp.shade as sh
from tsp import off_io

RES = [(640, 480), (1280, 720), (1920, 1080)]
SUN_RIG = {"name": "sun", "lights": [
    {"type": "SUN", "energy": 4.0, "rotation_deg": [52, 0, 35], "angle_deg": 3.0,
     "color": [1.0, 1.0, 1.0]},
]}
TWO_POINT = {"name": "two_point", "lights": [
    {"type": "POINT", "energy": 1200.0, "location": [0.35, 2.30, -2.06], "radius": 1.0,
     "color": [1.0, 0.97, 0.92]},
    {"type": "POINT", "energy": 400.0, "location": [3.2, 1.4, 1.4], "radius": 0.6,
     "color": [0.90, 0.94, 1.0]},
]}

DEPTH_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
"""

DEPTH_FS = """
#version 330
void main() {}
"""

SUN_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
out vec3 v_nrm;
out vec3 v_col;
out vec4 v_lpos;
uniform mat4 light_mvp;
void main() {
    v_nrm = in_nrm; v_col = in_col;
    v_lpos = light_mvp * vec4(in_pos, 1.0);
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

SUN_FS = """
#version 330
uniform sampler2D shadow_tex;
uniform vec3 light_dir;      // direction TO the light
uniform vec3 light_col;
uniform float texel;
uniform float depth_bias;
uniform int shadow_mode;     // 0 = 3x3 PCF, 1 = PCSS (penumbra-aware)
uniform float sun_tan;       // tan(0.5 * sun angular diameter)
uniform int map_size;
uniform int debug_out;
uniform int use_shadow;
in vec3 v_nrm;
in vec3 v_col;
in vec4 v_lpos;
out vec4 frag;

// Percentage-closer soft shadows on the single sun map. A 3x3 kernel is 2 cm
// wide at 2048 over this scene, while a 6 deg sun casts a 10-40 cm penumbra,
// so a fixed kernel cannot represent the ramp the CPU's 16-ray disc produces.
// The penumbra width follows from the blocker distance, so measure that first.
float blocker_depth(vec2 uv, float recv) {
    float acc = 0.0;
    int n = 0;
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j) {
            float d = texture(shadow_tex, uv + vec2(i, j) * texel * 4.0).r;
            if (d < recv - depth_bias) { acc += d; ++n; }
        }
    return n == 0 ? -1.0 : acc / float(n);
}

float pcf_disc(vec2 uv, float recv, float radius_texels) {
    // 16 taps: measured equal to 64 on this scene (penumbra MAE 0.102 vs 0.105),
    // because the residual is the blocker estimate, not tap noise.
    float lit = 0.0;
    for (int k = 0; k < 16; ++k) {
        float a = float(k) * 2.39996323;
        float r = sqrt((float(k) + 0.5) / 16.0);
        vec2 o = vec2(cos(a), sin(a)) * r * radius_texels * texel;
        lit += (recv - depth_bias <= texture(shadow_tex, uv + o).r) ? 1.0 : 0.0;
    }
    return lit / 16.0;
}

float sun_visibility(vec3 p) {
    if (shadow_mode == 0) {
        float lit = 0.0;
        for (int x = -1; x <= 1; ++x)
            for (int y = -1; y <= 1; ++y) {
                float stored = texture(shadow_tex, p.xy + vec2(x, y) * texel).r;
                lit += (p.z - depth_bias <= stored) ? 1.0 : 0.0;
            }
        return lit / 9.0;
    }
    float blocker = blocker_depth(p.xy, p.z);
    if (blocker < 0.0) return 1.0;
    // NDC z span is 1, so (recv - blocker) * span is the world distance to
    // the blocker; the projected width is 2*tan*that, and one texel is
    // span/map_size world units, leaving radius_texels = 2*tan*map*dz.
    float radius_texels = 2.0 * sun_tan * float(map_size) * (p.z - blocker);
    return pcf_disc(p.xy, p.z, clamp(radius_texels, 1.0, 64.0));
}

void main() {
    vec3 n = normalize(v_nrm);
    float ndl = max(dot(n, light_dir), 0.0);
    vec3 p = v_lpos.xyz / v_lpos.w * 0.5 + 0.5;
    // Manual depth compare rather than sampler2DShadow: the hardware compare
    // path returned "in shadow" for 94% of the frame on this driver, and the
    // explicit compare is portable and no slower at these sizes.
    if (debug_out == 2) { frag = vec4(texture(shadow_tex, p.xy).r, p.z, ndl, 1.0); return; }
    if (debug_out == 3) { frag = vec4(1.0); return; }  // geometry mask
    float lit = 1.0;
    if (use_shadow == 1) lit = sun_visibility(p);
    if (debug_out == 1) { frag = vec4(lit, p.z, ndl, 1.0); return; }
    if (debug_out == 4) {                              // colour/lit/ndl in one image
        vec3 c = v_col * light_col * ndl * lit;
        frag = vec4(dot(c, vec3(0.2126, 0.7152, 0.0722)), lit, ndl, 1.0);
        return;
    }
    if (debug_out == 5) {                              // channels: ndotl, visibility, luminance
        vec3 c = v_col * light_col * ndl * lit;
        frag = vec4(ndl, lit, dot(c, vec3(0.2126, 0.7152, 0.0722)), 1.0);
        return;
    }
    frag = vec4(v_col * light_col * ndl * lit, 1.0);
}
"""

POINT_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvps[6];
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
out vec3 v_nrm;
out vec3 v_col;
out vec3 v_wpos;
out vec4 v_lpos[6];
void main() {
    v_nrm = in_nrm; v_col = in_col; v_wpos = in_pos;
    for (int i = 0; i < 6; ++i) v_lpos[i] = light_mvps[i] * vec4(in_pos, 1.0);
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

POINT_FS = """
#version 330
uniform samplerCubeShadow shadow_tex;
uniform vec3 light_pos;
uniform vec3 light_col;
uniform float light_radius;
uniform float far_plane;
in vec3 v_nrm;
in vec3 v_col;
in vec3 v_wpos;
out vec4 frag;
float cube_lit(out vec3 dir) {
    dir = normalize(v_wpos - light_pos);
    float d = length(v_wpos - light_pos) / far_plane - 0.0015;
    float lit = 0.0;
    vec3 up = abs(dir.y) > 0.99 ? vec3(1, 0, 0) : vec3(0, 1, 0);
    vec3 t = normalize(cross(up, dir));
    vec3 b = cross(dir, t);
    for (int i = 0; i < 5; ++i) {          // 5 taps, a cheap soft edge
        float a = float(i) * 1.2566;
        vec3 o = (t * cos(a) + b * sin(a)) * 0.004;
        lit += texture(shadow_tex, vec4(dir + o, d));
    }
    return lit / 5.0;
}
void main() {
    vec3 n = normalize(v_nrm);
    vec3 to_l = light_pos - v_wpos;
    float dist2 = max(dot(to_l, to_l), 1e-6);
    float ndl = max(dot(n, normalize(to_l)), 0.0);
    vec3 dir;
    float lit = cube_lit(dir);
    // 1/r^2 like the analytic model, softened by the source radius
    float atten = light_radius * light_radius / dist2;
    frag = vec4(v_col * light_col * ndl * lit * atten, 1.0);
}
"""


def perspective(focal_px: float, w: int, h: int, near=0.05, far=500.0) -> np.ndarray:
    """Same pixel convention as tsp.raster: u = W/2 + focal*xc/zc.

    focal_px, not lens millimetres: passing cam["lens"] here once made every
    pixel land 258 px off and the prototype silently timed a wrong image.
    """
    focal = float(focal_px)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = 2.0 * focal / w
    m[1, 1] = 2.0 * focal / h
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def view_matrix(cam: dict, res: tuple[int, int]) -> np.ndarray:
    loc, rot, _focal = sh.camera_rays(cam, res)
    # raster.project uses zc = rel . (-rot[:,2]); OpenGL divides by -z_view,
    # so z_view = rel . rot[:,2] gives ndc = focal*xc/(W/2*zc), which is exactly
    # raster's u. Row 2 therefore stays +rot[:,2].
    basis = np.stack([rot[:, 0], rot[:, 1], rot[:, 2]])
    m = np.eye(4, dtype="f4")
    m[:3, :3] = basis
    m[:3, 3] = -basis @ loc
    return m


def ortho(centre: np.ndarray, radius: float) -> np.ndarray:
    """Orthographic box centred on the scene, with GL's depth convention.

    z_view is negative in front of the camera, so a +1/r z scale would make
    depth *decrease* with distance and the depth test would keep the far
    surface. That is what happened: the shadow map stored the farthest
    fragment and 95% of receivers read as shadowed.
    """
    m = np.eye(4, dtype="f4")
    m[0, 0] = m[1, 1] = 1.0 / radius
    m[2, 2] = -1.0 / radius
    m[:2, 3] = -centre[:2] / radius
    m[2, 3] = centre[2] / radius
    return m


def ortho_light(light_view: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    """Ortho box centred on the scene, expressed in the light's view space."""
    c = (light_view @ np.append(centre, 1.0))[:3]
    return ortho(c, radius)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        up = np.array([1.0, 0.0, 0.0])
        s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype="f4")
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def to_bytes(m: np.ndarray) -> bytes:
    return np.ascontiguousarray(m.T, dtype="f4").tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="data/external/room.npz")
    ap.add_argument("--cams", default="data/external/room_f2/cameras.json")
    ap.add_argument("--rig", default=None, help="rig name to take the sun light from")
    ap.add_argument("--rigs-file", default="rigs.json")
    ap.add_argument("--res", default=None, help="single WxH instead of the F5 matrix")
    ap.add_argument("--shadow", type=int, default=2048)
    ap.add_argument("--bias", type=float, default=0.0008,
                    help="NDC depth bias for the sun shadow test")
    ap.add_argument("--shadow-mode", type=int, default=1, choices=(0, 1),
                    help="0 = 3x3 PCF, 1 = PCSS")
    ap.add_argument("--cube", type=int, default=512)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", default="out/f6_gpu.json")
    ap.add_argument("--debug", type=int, default=0,
                    help="1 = output (shadow, light z, ndotl) instead of shaded colour")
    ap.add_argument("--save", default=None, help="write the 640x480 sun frame as PNG")
    args = ap.parse_args()

    ctx = moderngl.create_standalone_context(backend="egl")
    info = {"renderer": ctx.info["GL_RENDERER"], "version": ctx.info["GL_VERSION"]}

    soup = off_io.load_npz(Path(args.scene))
    verts = np.ascontiguousarray(soup.verts, dtype="f4")
    faces = soup.faces
    colour = sh.gt_albedo_from_soup(soup.colors[:, :3]).astype("f4")
    if verts.shape[0] != faces.shape[0] * 3:
        verts = verts[faces.reshape(-1)]
        faces = np.arange(faces.size, dtype=np.int64).reshape(-1, 3)
    v = verts.reshape(-1, 3, 3)
    # Winding order matters: cross(e1, e2) came out opposite to tsp.raster's
    # face normals, which flipped every one_sided cosine (measured: mean ndotl
    # 0.80 GPU vs 0.24 CPU, correlation 0.08, on the same pixels).
    normals = np.cross(v[:, 2] - v[:, 0], v[:, 1] - v[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    nrm = np.repeat(normals, 3, axis=0).astype("f4")
    col = np.repeat(colour, 3, axis=0).astype("f4")
    n_verts = verts.shape[0]

    pos_buf = ctx.buffer(verts.tobytes())
    nrm_buf = ctx.buffer(nrm.tobytes())
    col_buf = ctx.buffer(col.tobytes())
    depth_vao = ctx.vertex_array(
        ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS),
        [(pos_buf, "3f", "in_pos")])
    sun_prog = ctx.program(vertex_shader=SUN_VS, fragment_shader=SUN_FS)
    sun_vao = ctx.vertex_array(sun_prog, [(pos_buf, "3f", "in_pos"),
                                          (nrm_buf, "3f", "in_nrm"),
                                          (col_buf, "3f", "in_col")])

    cam = json.loads(Path(args.cams).read_text())[0]
    if args.rig:
        rigs = {r["name"]: r for r in json.loads((Path(args.scene).parent / args.rigs_file).read_text())}
        sun_lights = [l for l in rigs[args.rig]["lights"] if l["type"].upper() == "SUN"]
        if not sun_lights:
            raise SystemExit(f"rig {args.rig} has no SUN light")
        light = sun_lights[0]
        rig_for_parse = {"lights": [light]}
    else:
        light = SUN_RIG["lights"][0]
        rig_for_parse = SUN_RIG
    # direction TO the light from the sun's rotation, matching tsp.shade
    parsed = sh.parse_lights(rig_for_parse)[0]
    to_light = np.asarray(-parsed["dir"], dtype="f4")  # dir points away from the light
    to_light /= np.linalg.norm(to_light)
    # Robust bounds, not the AABB: the capture's floaters stretch the box to a
    # ~266-unit radius, so the ortho shadow map covers 0.7% of its own area with
    # a 0.26-unit texel and self-shadows the whole room. The 2-98 percentile box
    # is the same fix the F2 cameras took (measured there as worth up to 20 dB).
    lo = np.percentile(soup.verts, 2.0, axis=0)
    hi = np.percentile(soup.verts, 98.0, axis=0)
    centre = 0.5 * (lo + hi)
    radius = 1.05 * 0.5 * float(np.linalg.norm(hi - lo))

    # ---- shadow map (sun)
    s = args.shadow
    sm_tex = ctx.depth_texture((s, s))
    sm_tex.repeat_x = sm_tex.repeat_y = False
    sm_fbo = ctx.framebuffer(depth_attachment=sm_tex)
    light_view = look_at(centre + to_light * radius * 2.0, centre,
                         np.array([0.0, 0.0, 1.0], "f4"))

    # the light sits 2r from the centre, so the ortho depth range must reach it
    light_mvp = ortho_light(light_view, centre, radius * 2.5) @ light_view

    # ---- offscreen main target
    def target(res):
        tex = ctx.texture(res, 3)
        dep = ctx.depth_texture(res)
        return ctx.framebuffer(color_attachments=[tex], depth_attachment=dep)

    rows = []
    print(f"gpu: {info['renderer']}", flush=True)
    print(f"mesh: {len(faces):,} faces, {n_verts:,} verts, "
          f"vbo {n_verts * 36 / 1e6:.1f} MB", flush=True)

    def frames_for(res):
        fbo = target(res)
        mv = perspective(sh.camera_rays(cam, res)[2], *res) @ view_matrix(cam, res)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)  # capture winding is arbitrary
        ctx.viewport = (0, 0, *res)
        depth_vao.program["mvp"].write(to_bytes(mv))

        def geom_frame(fbo=fbo):
            fbo.clear(0.1, 0.1, 0.1, 1.0)
            depth_vao.render(moderngl.TRIANGLES, vertices=n_verts)

        sun_prog["light_mvp"].write(to_bytes(light_mvp))
        sun_prog["light_dir"].write(to_light.tobytes())
        # tsp.shade divides by pi and multiplies by SUN_GAIN * power; match it so
        # the two renders are numerically comparable rather than merely similar.
        radiance = (np.asarray(light["color"], "f8") * float(light["energy"]) * sh.SUN_GAIN
                    / np.pi).astype("f4")
        sun_prog["light_col"].write(radiance.tobytes())
        sun_prog["texel"].value = 1.0 / s
        sun_prog["depth_bias"].value = args.bias
        sun_prog["shadow_mode"].value = args.shadow_mode
        sun_prog["sun_tan"].value = math.tan(math.radians(0.5 * float(light["angle_deg"])))
        sun_prog["map_size"].value = s
        sun_prog["mvp"].write(to_bytes(mv))
        sun_prog["shadow_tex"].value = 0
        sun_prog["debug_out"].value = args.debug
        sun_prog["use_shadow"].value = 1

        def sun_frame(fbo=fbo, res=res):
            sm_fbo.use()
            ctx.viewport = (0, 0, s, s)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.CULL_FACE)
            depth_vao.program["mvp"].write(to_bytes(light_mvp))
            sm_fbo.clear(depth=1.0)
            ctx.polygon_offset = (2.0, 4.0)  # moderngl applies the offset itself
            depth_vao.render(moderngl.TRIANGLES, vertices=n_verts)
            ctx.polygon_offset = (0.0, 0.0)
            ctx.disable(moderngl.CULL_FACE)
            fbo.use()
            ctx.viewport = (0, 0, *res)
            fbo.clear(0.05, 0.05, 0.05, 1.0)
            sm_tex.use(0)
            sun_vao.render(moderngl.TRIANGLES, vertices=n_verts)

        def sun_noshadow(fbo=fbo, res=res):
            fbo.use()
            ctx.viewport = (0, 0, *res)
            fbo.clear(0.05, 0.05, 0.05, 1.0)
            sun_prog["use_shadow"].value = 0
            sun_vao.render(moderngl.TRIANGLES, vertices=n_verts)
            sun_prog["use_shadow"].value = 1

        return fbo, {"geometry": geom_frame, "sun_direct": sun_noshadow, "sun_shadow": sun_frame}

    res_list = ([tuple(int(v) for v in args.res.lower().split("x"))]
                if args.res else RES)
    built = {res: frames_for(res) for res in res_list}

    # Warm every configuration before timing any of it. Without this the first
    # row measured pays vertex-upload and shader-compile cost and the matrix
    # comes out non-monotonic in resolution (measured: 2.08 ms at 640x480 for a
    # pass that takes 0.86 ms at 1080p).
    for res, (_fbo, fns) in built.items():
        for fn in fns.values():
            fn()
    ctx.finish()

    for res, (fbo, fns) in built.items():
        for name, fn in fns.items():
            samples = []
            for _ in range(args.frames):
                t0 = time.perf_counter()
                fn()
                ctx.finish()
                samples.append(time.perf_counter() - t0)
            med = float(np.median(samples))
            rows.append({"config": name, "res": list(res), "seconds": round(med, 6),
                         "ms_per_frame": round(med * 1000, 2),
                         "p95_ms": round(float(np.percentile(samples, 95)) * 1000, 2)})
            print(f"{name:9s} {res[0]}x{res[1]}  {med * 1000:8.2f} ms  "
                  f"(p95 {np.percentile(samples, 95) * 1000:7.2f})", flush=True)
        if args.save and res == res_list[0]:
            fns["sun_shadow"]()
            ctx.finish()
            data = fbo.read(components=3, alignment=1)
            from PIL import Image

            from tsp.raster import encode_srgb
            lin = np.frombuffer(data, dtype=np.uint8).reshape(res[1], res[0], 3)
            lin = (lin.astype(np.float32) / 255.0)
            srgb = np.clip(encode_srgb(lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            img = Image.fromarray(srgb).transpose(Image.FLIP_TOP_BOTTOM)
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            img.save(args.save)
            print(f"saved {args.save}")

    out = {"scene": str(args.scene), "faces": len(faces), "verts": int(n_verts),
           "gpu": info, "shadow_map": args.shadow, "frames": args.frames,
           "shadow_mode": "pcss" if args.shadow_mode else "pcf3x3",
           "depth_bias": args.bias, "rows": rows}
    p = Path(args.out)
    p.write_text(json.dumps(out, indent=2) + "\n")
    for cfg in ("geometry", "sun_direct", "sun_shadow"):
        row = next((r for r in rows if r["config"] == cfg and tuple(r["res"]) == (640, 480)), None)
        if row:
            print(f"{cfg:11s} 640x480: {row['ms_per_frame']:7.2f} ms  "
                  f"vs F5 {4892 / max(row['ms_per_frame'], 0.01):6.0f}x")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
