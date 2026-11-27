"""F9 — a two-lighting capture at capture scale, with an authored albedo.

F2 solved one lighting condition over the published Room export (973,048 faces,
16 views, 16.9% of faces observed) and could not say whether the result was
albedo, because the export's colours *are* baked radiance: there is no albedo
ground truth to score against. F3 answered the identifiability question on a
5.6k-face synthetic set and found that a second condition substitutes for the
prior rather than adding to it. F9 puts that question at capture scale.

The geometry, occlusion and camera rig are the real export, unchanged. The one
thing a real capture cannot supply is the answer, so the albedo field here is
authored: a deterministic 8-cluster segmentation of the mesh (position and
normal), painted with the project's material palette, and rendered under both
rigs by Cycles. The albedo is therefore independent of the lighting by
construction, which is exactly what makes the recovery question answerable.

    data/external/room_f2/scene.npz  -> geometry + authored colours
    data/external/room_f2/{cameras,rigs}.json -> the F2 rig, copied verbatim
    blender/render_rigs.py --npz ... --dir data/f9_twolight
    scripts/f3_twolight.py --gt data/f9_twolight --adjacency knn

Run: python scripts/build_f9_twolight.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsp.off_io import load_npz, save_npz

SRC = ROOT / "data/external/room_f2"
DST = ROOT / "data/f9_twolight"
K = 8
SEED = 20261123

# The same palette the synthetic classes use, so a material-clustered report is
# comparable across datasets. sRGB 0-255.
PALETTE = [
    (232, 228, 220),  # wall
    (120, 96, 74),    # floor
    (196, 62, 52),    # red
    (48, 92, 176),    # blue
    (74, 140, 84),    # green
    (204, 164, 62),   # gold
    (240, 240, 236),  # white
    (198, 198, 196),  # stone
]


def assign(x: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centre and its squared distance, one centre at a time.

    A 973k x 8 x 6 broadcast is 370 MB of churn per iteration; accumulating the
    minimum per centre keeps the peak at one (n,) vector.
    """
    best = np.full(len(x), np.inf)
    labels = np.zeros(len(x), dtype=np.int64)
    for j, cj in enumerate(c):
        d = ((x - cj) ** 2).sum(axis=1)
        m = d < best
        best[m] = d[m]
        labels[m] = j
    return labels, best


def kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = SEED) -> np.ndarray:
    """Deterministic k-means (k-means++ init, Lloyd). numpy only: no sklearn here."""
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = [x[rng.integers(n)]]
    for _ in range(k - 1):
        _, d = assign(x, np.array(centers))
        p = d / d.sum()
        centers.append(x[rng.choice(n, p=p)])
    c = np.array(centers)
    labels = None
    for _ in range(iters):
        new, _ = assign(x, c)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                c[j] = x[m].mean(axis=0)
    return labels


def main() -> int:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    (DST / "gt").mkdir()

    soup = load_npz(SRC / "scene.npz")
    tri = soup.verts[soup.faces].astype(np.float64)
    centroids = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    # position in metres (scaled down: the room is ~14 m across) and orientation
    # weighted up, so the clusters are surfaces rather than slabs of space
    extent = float(np.ptp(soup.verts, axis=0).max())
    feats = np.hstack([centroids / max(extent, 1e-6), 1.5 * np.abs(normals)])
    labels = kmeans(feats, K)

    colors = np.array([(*PALETTE[i % len(PALETTE)], 255) for i in labels], dtype=np.uint8)
    out = type(soup)(verts=soup.verts, faces=soup.faces, colors=colors)
    save_npz(out, DST / "scene.npz")
    for name in ("cameras.json", "rigs.json"):
        shutil.copyfile(SRC / name, DST / name)

    counts = {int(j): int((labels == j).sum()) for j in range(K)}
    meta = {
        "source_geometry": str(SRC / "scene.npz"),
        "faces": len(soup.faces),
        "clusters": K,
        "seed": SEED,
        "cluster_faces": counts,
        "distinct_colours": len(set(map(tuple, colors.tolist()))),
        "note": "authored albedo: deterministic 8-cluster segmentation of the real capture geometry",
    }
    (DST / "authored_albedo.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
