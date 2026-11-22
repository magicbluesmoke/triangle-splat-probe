"""COFF / OFF triangle-soup IO and the npz handoff format.

COFF (as written by the Triangle Splatting repo's create_off.py):

    COFF
    <nverts> <nfaces> 0
    x y z
    ...
    3 i j k r g b a
    ...

Plain OFF with 3-index faces and no colours is also accepted.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HANDOFF_KEYS = ("verts", "faces", "colors")


@dataclass
class TriangleSoup:
    verts: np.ndarray  # (V,3) float32
    faces: np.ndarray  # (F,3) int32
    colors: np.ndarray  # (F,4) uint8 sRGB

    def __post_init__(self) -> None:
        self.verts = np.asarray(self.verts, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)
        if self.colors is None or len(self.colors) == 0:
            self.colors = np.full((len(self.faces), 4), 255, dtype=np.uint8)
        self.colors = np.asarray(self.colors, dtype=np.uint8).reshape(-1, 4)
        if len(self.colors) != len(self.faces):
            raise ValueError(
                f"colour count {len(self.colors)} != face count {len(self.faces)}"
            )
        if len(self.faces) and self.faces.max() >= len(self.verts):
            raise ValueError("face index out of range")

    def stats(self) -> dict:
        f = self.faces
        if len(f) == 0:
            return {"verts": len(self.verts), "faces": 0}
        a = self.verts[f[:, 0]]
        b = self.verts[f[:, 1]]
        c = self.verts[f[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        return {
            "verts": int(len(self.verts)),
            "faces": int(len(f)),
            "degenerate_faces": int((area <= 1e-12).sum()),
            "mean_area": float(area.mean()),
            "bbox_min": self.verts.min(axis=0).round(4).tolist(),
            "bbox_max": self.verts.max(axis=0).round(4).tolist(),
            "unique_colors": int(len(np.unique(self.colors[:, :3], axis=0))),
        }


def read_coff(path: str | Path) -> TriangleSoup:
    path = Path(path)
    with path.open("r", errors="strict") as fh:
        raw = fh.read().splitlines()

    lines = [ln.strip() for ln in raw]
    # strip comments / blanks, keep order
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"{path}: empty file")

    header = lines[0].upper()
    if header.startswith("COFF"):
        rest = header[4:].strip()
        idx = 1
        verts, faces, colors = [], [], []
        if rest:  # counts on the header line
            counts = [int(float(x)) for x in rest.split()]
        else:
            counts = [int(float(x)) for x in lines[idx].split()]
            idx += 1
        if len(counts) < 2:
            raise ValueError(f"{path}: bad COFF counts line {counts}")
        nv, nf = counts[0], counts[1]
        for _ in range(nv):
            verts.append([float(x) for x in lines[idx].split()[:3]])
            idx += 1
        for _ in range(nf):
            parts = lines[idx].split()
            idx += 1
            n = int(float(parts[0]))
            if n != 3:
                raise ValueError(f"{path}: face with {n} vertices at line {idx}")
            f = [int(float(x)) for x in parts[1:4]]
            col = [int(float(x)) for x in parts[4:8]] if len(parts) >= 8 else [255] * 4
            faces.append(f)
            colors.append(col[:4] if len(col) >= 4 else col + [255])
    elif header.startswith("OFF"):
        idx = 1
        counts = [int(float(x)) for x in lines[idx].split()]
        idx += 1
        nv, nf = counts[0], counts[1]
        verts = [[float(x) for x in lines[idx + i].split()[:3]] for i in range(nv)]
        idx += nv
        faces, colors = [], []
        for _ in range(nf):
            parts = lines[idx].split()
            idx += 1
            n = int(float(parts[0]))
            if n != 3:
                raise ValueError(f"{path}: only triangle OFF supported (got {n})")
            faces.append([int(float(x)) for x in parts[1:4]])
            colors.append([255, 255, 255, 255])
    else:
        raise ValueError(f"{path}: unknown header {lines[0]!r}")

    return TriangleSoup(np.array(verts), np.array(faces), np.array(colors, dtype=np.uint8))


def write_coff(soup: TriangleSoup, path: str | Path) -> Path:
    path = Path(path)
    with path.open("w") as fh:
        fh.write("COFF\n")
        fh.write(f"{len(soup.verts)} {len(soup.faces)} 0\n")
        for v in soup.verts:
            fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face, col in zip(soup.faces, soup.colors):
            r, g, b, a = (int(x) for x in col)
            fh.write(f"3 {face[0]} {face[1]} {face[2]} {r} {g} {b} {a}\n")
    return path


def save_npz(soup: TriangleSoup, path: str | Path) -> Path:
    path = Path(path)
    np.savez_compressed(
        path, verts=soup.verts, faces=soup.faces, colors=soup.colors
    )
    return path


def load_npz(path: str | Path) -> TriangleSoup:
    with np.load(Path(path)) as d:
        missing = [k for k in HANDOFF_KEYS if k not in d]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        return TriangleSoup(d["verts"], d["faces"], d["colors"])


def write_obj(soup: TriangleSoup, path: str | Path) -> Path:
    """Viewer-friendly OBJ with per-vertex colours (non-standard but widely read)."""
    path = Path(path)
    with path.open("w") as fh:
        for v in soup.verts:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in soup.faces:
            fh.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
    return path


def synth_soup(n: int = 400, seed: int = 0) -> TriangleSoup:
    """Deterministic test soup: a jittered height field with real relief so lighting is visible."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    verts, faces, colors = [], [], []

    def height(x: float, y: float) -> float:
        return 0.10 * np.sin(7.0 * x) * np.cos(7.0 * y) + 0.18 * (x * x + y * y)

    for i in range(side):
        for j in range(side):
            if len(faces) >= n:
                break
            x, y = i / side - 0.5, j / side - 0.5
            base = len(verts)
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                px = x + dx / side
                py = y + dy / side
                verts.append([px, py, float(height(px, py))])
            faces.append([base, base + 1, base + 2])
            faces.append([base + 1, base + 3, base + 2])
            for _ in range(2):
                colors.append(
                    [
                        int(255 * np.clip(0.55 + 2.2 * x, 0, 1)),
                        int(255 * np.clip(0.55 + 2.2 * y, 0, 1)),
                        int(255 * np.clip(0.35 + 1.6 * height(x, y), 0, 1)),
                        255,
                    ]
                )
    soup = TriangleSoup(np.array(verts), np.array(faces[:n]), np.array(colors[:n]))
    # jitter so the soup is not a clean grid
    soup.verts += rng.normal(0, 0.004, size=soup.verts.shape).astype(np.float32)
    return soup


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="COFF/OFF <-> npz/OBJ converter and probe.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="COFF/OFF -> npz (+ optional OBJ)")
    c.add_argument("src")
    c.add_argument("dst", help="output .npz")
    c.add_argument("--obj", default=None)

    s = sub.add_parser("selftest", help="build a synthetic COFF, round-trip it, print stats")
    s.add_argument("--dir", default="data/selftest")
    s.add_argument("--n", type=int, default=400)

    args = ap.parse_args(argv)

    if args.cmd == "convert":
        soup = read_coff(args.src)
        save_npz(soup, args.dst)
        if args.obj:
            write_obj(soup, args.obj)
        import json

        print(json.dumps({"src": args.src, "npz": args.dst, **soup.stats()}, indent=2))
        return 0

    if args.cmd == "selftest":
        out = Path(args.dir)
        out.mkdir(parents=True, exist_ok=True)
        soup = synth_soup(args.n)
        coff = write_coff(soup, out / "synth.off")
        back = read_coff(coff)
        npz = save_npz(back, out / "synth.npz")
        again = load_npz(npz)
        write_obj(again, out / "synth.obj")
        assert np.allclose(back.verts, again.verts, atol=1e-5), "vertex round-trip mismatch"
        assert (back.faces == again.faces).all(), "face round-trip mismatch"
        assert (back.colors == again.colors).all(), "colour round-trip mismatch"
        import json

        print(json.dumps({"coff": str(coff), "npz": str(npz), **again.stats()}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
