"""F6 validation: one process, pinned inputs, CPU reference vs one GPU frame.

The F6 timing probe showed the GPU path is fast; it did not show it is *right*.
Comparing across runs lets the inputs drift (env-selected raster backend, a
module constant read at import, a different albedo convention), and then a
disagreement has no single cause. This harness removes that degree of freedom:

  1. every knob the two paths read is pinned in-process and asserted, not
     inherited from the environment (see PINS / MODE);
  2. one CPU reference frame is computed from the pinned inputs;
  3. one GPU frame is rendered from the *same* mesh, albedo, normals, camera
     and light;
  4. three channels - luminance, N.L, sun visibility - are compared on the
     pixels both paths cover, and the first channel outside its threshold is
     named in the exit status.

If this cannot make the GPU match on the 5,582-face F1 scene, the hand-rolled
shader is the wrong vehicle and the prototype needs an engine renderer. That is
the decision the JSON report exists to support: it carries the measured channel
errors, not just a pass/fail bit.

Run: DRI_PRIME=1 .venv/bin/python scripts/f6_validate.py
     ... --views v000,v006,v014,v022 [--report-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tsp.shade as sh
from tsp import off_io
from tsp.metrics import psnr
from tsp.raster import camera_rays, corner_normals

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

# Pinned shading inputs. Each is a module constant that a caller could otherwise
# set from the environment or leave at whatever the last experiment wrote.
PINS = {
    "SUN_VIS_MODE": "ray",       # the shipped N.L gate path, not the legacy pcf jitter
    "RASTER_BACKEND": "scanline",  # geometry is not the variable under test
    "SUN_GAIN": 1.0,             # physical: sun.energy is irradiance in W/m^2
    "PCF_BIAS_TEXELS": 4.0,      # pinned so a later sweep cannot move the reference
}
MODE = "one_sided"               # canonical F1 convention for gt24_flat

# Regression guards. The ndotl and coverage limits are near-exact because the
# two paths share the mesh, camera and normals, so any drift there is a bug.
# The others are pinned from a measured run on gt24_flat and sit outside the
# CPU reference's own 16-sample noise (vis MAE 0.0097, penumbra MAE 0.0337,
# vis-vs-vis64 corr 0.9987) - the GPU's penumbra residual is 3x that floor and
# is reported, not hidden. lum_psnr_db 30 matches the project's other gates.
THRESHOLDS = {
    "coverage_iou": 0.98,
    "ndotl_corr": 0.999,
    "ndotl_mae": 0.0005,
    "vis_corr": 0.95,
    "vis_mae": 0.06,
    "vis_binary_agreement": 0.99,
    "vis_penumbra_mae": 0.15,
    "lum_corr": 0.97,
    "lum_psnr_db": 30.0,
}
# A pixel is "binary" for visibility when the CPU reference itself is saturated;
# the 16-ray disc and the 3x3 PCF map are allowed to disagree in the penumbra.
VIS_BINARY_LO = 0.99
VIS_BINARY_HI = 0.01


def load_probe():
    """Import the timing probe so both scripts share one shader source."""
    path = ROOT / "scripts" / "f6_gpu_probe.py"
    spec = importlib.util.spec_from_file_location("f6_gpu_probe", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def pin_inputs() -> dict:
    for name, value in PINS.items():
        setattr(sh, name, value)
    for name, value in PINS.items():
        got = getattr(sh, name)
        if got != value:
            raise SystemExit(f"pin failed: sh.{name} is {got!r}, wanted {value!r}")
    return {**PINS, "mode": MODE, "n_samples": None}


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return 1.0
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom == 0:
        # Constant channels: correlation is undefined, but equal constants are
        # a perfect match and unequal ones are a total mismatch. Returning 1.0
        # for both would let a constant-but-wrong channel pass.
        return 1.0 if math.isclose(float(np.mean(a)), float(np.mean(b)), abs_tol=1e-12) else 0.0
    return float((da * db).sum() / denom)


def channel_stats(cpu: np.ndarray, gpu: np.ndarray) -> dict:
    d = gpu.astype(np.float64) - cpu.astype(np.float64)
    return {
        "mae": round(float(np.mean(np.abs(d))), 6),
        "rmse": round(float(np.sqrt(np.mean(d * d))), 6),
        "p95_abs": round(float(np.percentile(np.abs(d), 95)), 6),
        "max_abs": round(float(np.max(np.abs(d))), 6),
        "corr": round(correlation(cpu, gpu), 6),
        "mean_cpu": round(float(np.mean(cpu)), 6),
        "mean_gpu": round(float(np.mean(gpu)), 6),
    }


def cpu_reference(verts, faces, cam, sun, res, albedo, n_samples) -> dict:
    """One CPU frame: G-buffer, N.L, sun visibility, luminance."""
    rast = sh.rasterize(verts, faces, cam, res)
    fid = rast["face_id"]
    H, W = fid.shape
    mask = fid >= 0
    tri = verts[faces]
    b = rast["bary"][:, mask].T
    P = np.einsum("mk,mkj->mj", b, tri[fid[mask]])
    cn = corner_normals(verts, faces)
    N = np.einsum("mk,mkj->mj", b, cn[fid[mask]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    V = np.asarray(cam["location"], dtype=np.float64)[None, :] - P
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    L = np.broadcast_to(sun["dir"], P.shape)
    ndotl = sh.lambert_cosine(N, L, V, "SUN", MODE)
    vis = sh.ray_sun_visibility(verts, faces, P, N, sun, n_samples)
    atten = sh.SUN_GAIN * sun["power"]
    e = (atten * ndotl * vis)[:, None] * sun["color"][None, :]
    rgb = (albedo[fid[mask]] / math.pi) * e
    lum = rgb @ LUMA

    ndotl_img = np.zeros((H, W), np.float64)
    vis_img = np.zeros((H, W), np.float64)
    lum_img = np.zeros((H, W), np.float64)
    ndotl_img[mask], vis_img[mask], lum_img[mask] = ndotl, vis, lum
    return {"mask": mask, "ndotl": ndotl_img, "vis": vis_img, "lum": lum_img,
            "face_id": fid, "P": P, "N": N}


def cross_check_shipped(cpu, verts, faces, cam, sun_rig, res, albedo, n_samples):
    """Prove the harness reference is the shipped shade_view, not a re-derivation."""
    out = sh.shade_view(verts, faces, cam, sun_rig, res, albedo, n_samples, mode=MODE)
    mask = cpu["mask"]
    if not np.array_equal(out["mask"], mask):
        return {"ok": False, "reason": "mask differs from shade_view"}
    lum = out["rgb"][mask] @ LUMA
    vis_term = out["terms"][0]["vis"]
    dl = float(np.max(np.abs(lum - cpu["lum"][mask]))) if lum.size else 0.0
    dv = float(np.max(np.abs(vis_term - cpu["vis"][mask]))) if lum.size else 0.0
    return {"ok": dl < 1e-6 and dv < 1e-9, "lum_max_abs": dl, "vis_max_abs": dv}


def gpu_channels(mr, ctx, verts, faces, albedo, cam, sun, res, shadow, bias,
                 shadow_mode=1):
    """Render the channel buffer on the GPU from the same pinned inputs."""
    from moderngl import CULL_FACE, DEPTH_TEST, TRIANGLES

    # Upload the CPU's corner normals, not a second face-normal derivation:
    # normals are an input to the test, not an implementation detail of it.
    # gt24_flat is *indexed* (2811 verts / 5582 faces), while the GPU path is a
    # non-indexed triangle list, so expand by faces in the same face/corner
    # order corner_normals uses. Drawing the raw vertex array in order instead
    # rendered a different mesh (measured: 52% of pixels at N.L == 0).
    tri_verts = np.asarray(verts, dtype=np.float64)[np.asarray(faces).reshape(-1)]
    cn = corner_normals(np.asarray(verts, dtype=np.float64),
                        np.asarray(faces)).reshape(-1, 3).astype("f4")
    n_verts = int(tri_verts.shape[0])
    pos_buf = ctx.buffer(np.ascontiguousarray(tri_verts, dtype="f4").tobytes())
    nrm_buf = ctx.buffer(cn.tobytes())
    col_buf = ctx.buffer(np.repeat(albedo, 3, axis=0).astype("f4").tobytes())

    depth_prog = ctx.program(vertex_shader=mr.DEPTH_VS, fragment_shader=mr.DEPTH_FS)
    depth_vao = ctx.vertex_array(depth_prog, [(pos_buf, "3f", "in_pos")])
    sun_prog = ctx.program(vertex_shader=mr.SUN_VS, fragment_shader=mr.SUN_FS)
    sun_vao = ctx.vertex_array(sun_prog, [(pos_buf, "3f", "in_pos"),
                                          (nrm_buf, "3f", "in_nrm"),
                                          (col_buf, "3f", "in_col")])

    centre, radius = sh.scene_bounds(verts)
    to_light = np.asarray(-sun["dir"], dtype="f4")
    to_light /= np.linalg.norm(to_light)

    s = int(shadow)
    sm_tex = ctx.depth_texture((s, s))
    sm_tex.repeat_x = sm_tex.repeat_y = False
    sm_fbo = ctx.framebuffer(depth_attachment=sm_tex)
    light_view = mr.look_at(centre + to_light * radius * 2.0, centre,
                            np.array([0.0, 0.0, 1.0], "f4"))
    light_mvp = mr.ortho_light(light_view, centre, radius * 2.5) @ light_view

    tex = ctx.texture(res, 4, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[tex], depth_attachment=ctx.depth_texture(res))

    focal = camera_rays(cam, res)[2]
    mvp = mr.perspective(focal, *res) @ mr.view_matrix(cam, res)
    sun_prog["light_mvp"].write(mr.to_bytes(light_mvp))
    radiance = (np.asarray(sun["color"], "f8") * float(sun["power"]) * sh.SUN_GAIN
                / math.pi).astype("f4")

    ctx.enable(DEPTH_TEST)
    ctx.disable(CULL_FACE)

    # shadow map
    sm_fbo.use()
    ctx.viewport = (0, 0, s, s)
    depth_prog["mvp"].write(mr.to_bytes(light_mvp))
    sm_fbo.clear(depth=1.0)
    ctx.polygon_offset = (2.0, 4.0)
    depth_vao.render(TRIANGLES, vertices=n_verts)
    ctx.polygon_offset = (0.0, 0.0)

    # channel frame
    fbo.use()
    ctx.viewport = (0, 0, *res)
    fbo.clear(0.0, 0.0, 0.0, 0.0)
    sun_prog["mvp"].write(mr.to_bytes(mvp))
    sun_prog["light_dir"].write(to_light.tobytes())
    sun_prog["light_col"].write(radiance.tobytes())
    sun_prog["texel"].value = 1.0 / s
    sun_prog["depth_bias"].value = float(bias)
    sun_prog["shadow_mode"].value = int(shadow_mode)
    sun_prog["sun_tan"].value = math.tan(math.radians(0.5 * float(sun["angle_deg"])))
    sun_prog["map_size"].value = s
    sun_prog["shadow_tex"].value = 0
    sun_prog["debug_out"].value = 5
    sun_prog["use_shadow"].value = 1
    sm_tex.use(0)
    sun_vao.render(TRIANGLES, vertices=n_verts)
    ctx.finish()

    raw = np.frombuffer(fbo.read(components=4, dtype="f4"), dtype="f4")
    img = raw.reshape(res[1], res[0], 4)[::-1]  # GL rows are bottom-up
    return {"ndotl": img[..., 0].astype(np.float64), "vis": img[..., 1].astype(np.float64),
            "lum": img[..., 2].astype(np.float64), "mask": img[..., 3] > 0.5}


def evaluate(cpu: dict, gpu: dict) -> dict:
    both = cpu["mask"] & gpu["mask"]
    union = cpu["mask"] | gpu["mask"]
    inter = int(both.sum())
    iou = inter / max(int(union.sum()), 1)
    # Visibility and luminance are only defined where the surface faces the
    # light. On a backfacing surface cos(N,L) is clamped to 0, so any shadow
    # value lands in a term that is multiplied by zero. Measured: 20,499 of
    # 21,661 "light leaks" were on ndotl == 0 (the far walls, whose shading
    # normal points into the room), so including them measures an undefined
    # quantity and buries the real signal.
    front = both & (cpu["ndotl"] > 1e-6)
    res = {"coverage": {"cpu_px": int(cpu["mask"].sum()), "gpu_px": int(gpu["mask"].sum()),
                        "both_px": inter, "iou": round(iou, 6)},
           "domain": {"front_px": int(front.sum()),
                      "backfacing_px": int((both & ~front).sum())}}
    if int(front.sum()) < 100:
        res["error"] = "fewer than 100 front-facing pixels covered by both paths"
        return res

    nd = channel_stats(cpu["ndotl"][front], gpu["ndotl"][front])
    vi = channel_stats(cpu["vis"][front], gpu["vis"][front])
    lu = channel_stats(cpu["lum"][front], gpu["lum"][front])
    lu["psnr_db"] = round(psnr(cpu["lum"][front], gpu["lum"][front]), 3)

    binary = (cpu["vis"][front] >= VIS_BINARY_LO) | (cpu["vis"][front] <= VIS_BINARY_HI)
    agree = np.abs(gpu["vis"][front] - cpu["vis"][front]) < 0.5
    vi["binary_px"] = int(binary.sum())
    vi["binary_agreement"] = round(float(np.mean(agree[binary])), 6) if binary.any() else None
    vi["penumbra_px"] = int((~binary).sum())
    vi["penumbra_mae"] = (round(float(np.mean(np.abs(
        gpu["vis"][front][~binary] - cpu["vis"][front][~binary]))), 6) if (~binary).any() else None)

    res.update({"ndotl": nd, "vis": vi, "lum": lu})
    return res


def verdict(res: dict) -> list[str]:
    fails = []
    if "error" in res:
        return [res["error"]]
    if res["coverage"]["iou"] < THRESHOLDS["coverage_iou"]:
        fails.append(f"coverage: iou {res['coverage']['iou']:.4f} < "
                     f"{THRESHOLDS['coverage_iou']}")
    checks = (
        ("ndotl", "corr", ">=", THRESHOLDS["ndotl_corr"]),
        ("ndotl", "mae", "<=", THRESHOLDS["ndotl_mae"]),
        ("vis", "corr", ">=", THRESHOLDS["vis_corr"]),
        ("vis", "mae", "<=", THRESHOLDS["vis_mae"]),
        ("vis", "binary_agreement", ">=", THRESHOLDS["vis_binary_agreement"]),
        ("vis", "penumbra_mae", "<=", THRESHOLDS["vis_penumbra_mae"]),
        ("lum", "corr", ">=", THRESHOLDS["lum_corr"]),
        ("lum", "psnr_db", ">=", THRESHOLDS["lum_psnr_db"]),
    )
    for channel, key, op, limit in checks:
        got = res[channel][key]
        if got is None or (isinstance(got, float) and math.isnan(got)):
            fails.append(f"{channel}: {key} unavailable")
            continue
        bad = got < limit if op == ">=" else got > limit
        if bad:
            fails.append(f"{channel}: {key} {got:.4f} not {op} {limit}")
    return fails


def save_images(cpu, gpu, out_dir: Path, view: str) -> None:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)

    def enc(a):
        return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    for name in ("ndotl", "vis", "lum"):
        Image.fromarray(enc(cpu[name])).save(out_dir / f"{view}_{name}_cpu.png")
        Image.fromarray(enc(gpu[name])).save(out_dir / f"{view}_{name}_gpu.png")
        Image.fromarray(enc(np.abs(gpu[name] - cpu[name]) * 4.0)).save(
            out_dir / f"{view}_{name}_diff4x.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24_flat")
    ap.add_argument("--rig", default="A")
    ap.add_argument("--views", default="v000,v006,v014,v022")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--shadow", type=int, default=2048)
    ap.add_argument("--bias", type=float, default=0.0008,
                    help="NDC depth bias for the GPU shadow test")
    ap.add_argument("--shadow-mode", type=int, default=1, choices=(0, 1),
                    help="0 = 3x3 PCF, 1 = PCSS")
    ap.add_argument("--out", default="out/f6_validate.json")
    ap.add_argument("--save-dir", default=None, help="write channel PNGs here")
    ap.add_argument("--report-only", action="store_true",
                    help="print metrics but exit 0 regardless of thresholds")
    args = ap.parse_args()

    pins = pin_inputs()
    pins["n_samples"] = args.samples
    pins["gpu_depth_bias"] = args.bias
    pins["gpu_shadow_map"] = args.shadow
    pins["gpu_shadow_mode"] = "pcss" if args.shadow_mode else "pcf3x3"
    env = {k: v for k, v in __import__("os").environ.items() if k.startswith("TSP_")}

    gt = Path(args.gt)
    soup = off_io.load_npz(gt / "scene.npz")
    verts = np.asarray(soup.verts, dtype=np.float64)
    faces = np.asarray(soup.faces, dtype=np.int64)
    albedo = sh.gt_albedo_from_soup(soup.colors[:, :3])
    cameras = {c["view"]: c for c in json.loads((gt / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((gt / "rigs.json").read_text())}
    rig = rigs[args.rig]
    suns_raw = [lt for lt in rig["lights"] if lt["type"].upper() == "SUN"]
    if len(suns_raw) != 1:
        raise SystemExit(f"rig {args.rig} must have exactly one SUN light, has {len(suns_raw)}")
    parsed = sh.parse_lights({"lights": suns_raw})
    sun = parsed[0]
    sun_rig = {"lights": suns_raw}
    w, h = (int(v) for v in args.res.lower().split("x"))
    res = (w, h)

    mr = load_probe()
    ctx = mr.moderngl.create_standalone_context(backend="egl")
    gpu_info = {"renderer": ctx.info["GL_RENDERER"], "version": ctx.info["GL_VERSION"]}

    report = {"scene": str(gt / "scene.npz"), "faces": len(faces),
              "rig": args.rig, "res": [w, h], "pins": pins,
              "env_seen": env, "gpu": gpu_info,
              "thresholds": THRESHOLDS, "views": []}
    print(f"gpu: {gpu_info['renderer']}", flush=True)
    print("pins: " + ", ".join(f"{k}={v}" for k, v in pins.items()), flush=True)

    for view in [v.strip() for v in args.views.split(",") if v.strip()]:
        cam = cameras[view]
        cpu = cpu_reference(verts, faces, cam, sun, res, albedo, args.samples)
        xc = cross_check_shipped(cpu, verts, faces, cam, sun_rig, res, albedo, args.samples)
        gpu = gpu_channels(mr, ctx, verts, faces, albedo, cam, sun, res,
                           args.shadow, args.bias, args.shadow_mode)
        metrics = evaluate(cpu, gpu)
        fails = verdict(metrics)
        if not xc.get("ok"):
            fails = [("reference: harness output differs from tsp.shade.shade_view "
                      f"({xc})")] + fails
        entry = {"view": view, "cross_check": xc, "metrics": metrics, "fails": fails}
        report["views"].append(entry)

        c = metrics["coverage"]
        print(f"\n{view}: cpu {c['cpu_px']} px, gpu {c['gpu_px']} px, "
              f"both {c['both_px']}, iou {c['iou']:.4f}", flush=True)
        if "error" in metrics:
            print(f"  {metrics['error']}", flush=True)
        else:
            dom = metrics["domain"]
            print(f"  domain: {dom['front_px']} front-facing px, "
                  f"{dom['backfacing_px']} backfacing (visibility undefined)", flush=True)
            for ch in ("ndotl", "vis", "lum"):
                m = metrics[ch]
                extra = ""
                if ch == "vis":
                    extra = (f"  binary {m['binary_agreement']} on {m['binary_px']} px,"
                             f" penumbra mae {m['penumbra_mae']} on {m['penumbra_px']} px")
                if ch == "lum":
                    extra = f"  psnr {m['psnr_db']} dB"
                print(f"  {ch:5s} mae {m['mae']:.5f} p95 {m['p95_abs']:.5f} "
                      f"max {m['max_abs']:.5f} corr {m['corr']:.5f}"
                      f" mean {m['mean_cpu']:.4f}/{m['mean_gpu']:.4f}{extra}", flush=True)
        print(f"  cross-check vs shade_view: {xc}", flush=True)
        if fails:
            for f in fails:
                print(f"  FAIL {f}", flush=True)
        else:
            print("  PASS", flush=True)
        if args.save_dir:
            save_images(cpu, gpu, Path(args.save_dir), view)

    all_fails = [f for v in report["views"] for f in v["fails"]]
    report["ok"] = not all_fails
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {p}")
    if all_fails and not args.report_only:
        print(f"FAILED: {len(all_fails)} channel check(s)")
        return 1
    print("F6 VALIDATION OK" if not all_fails else "F6 VALIDATION: reported only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
