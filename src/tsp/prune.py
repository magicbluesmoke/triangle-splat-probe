"""Geometric pruning for raw triangle-splat COFF exports.

Why this exists
---------------
The COFF exports are unindexed *soups*: every triangle carries its own three vertices.
room.off is 973,048 faces / 2,919,144 verts with **no repeated position** at 1e-6..1e-4,
so index-space connectivity says "a million isolated triangles" and every edge is a
boundary edge. That is an artefact of the export, not geometry, and it makes any
pre-pruning facet/hole judgement meaningless.

This module therefore measures connectivity geometrically:

1. weld vertices that fall within ``weld_tol`` of each other (spatial hash + union),
2. union faces that share a welded edge,
3. report boundary edges, non-manifold edges, components and area coverage,
4. prune degenerate triangles, small-area triangles, and components that do not
   contribute meaningful surface area.

Nothing here uses colour or opacity; opacity does not survive the COFF export.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tsp.off_io import TriangleSoup, load_npz, save_npz


# --------------------------------------------------------------------------- basics


def face_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _pack(cells: np.ndarray) -> np.ndarray:
    """View an (N,3) int64 array as a 1-D structured array for fast unique/sort."""
    cells = np.ascontiguousarray(cells, dtype=np.int64)
    return cells.view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()


def weld_vertices(verts: np.ndarray, tol: float) -> tuple[np.ndarray, int]:
    """Return per-vertex welded ids and the welded vertex count.

    Vertices closer than ``tol`` end up in the same id (grid-cell adjacency, so the
    effective radius is tol..sqrt(3)*tol rather than an exact ball; that is fine for
    deciding whether two splat corners are the same corner, and it is O(N log N)).
    """
    if tol <= 0:
        return np.arange(len(verts), dtype=np.int64), len(verts)

    cells = np.floor(verts.astype(np.float64) / tol).astype(np.int64)
    packed = _pack(cells)
    _, cell_id = np.unique(packed, return_inverse=True)
    ncell = int(cell_id.max()) + 1
    cell_coords = np.zeros((ncell, 3), dtype=np.int64)
    cell_coords[cell_id] = cells
    sorted_packed = _pack(cell_coords)

    rows, cols = [], []
    # 13 forward neighbours cover all 26 surrounding cells exactly once
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)
    ]
    for dx, dy, dz in offsets:
        target = cell_coords + np.array([dx, dy, dz], dtype=np.int64)
        pos = np.searchsorted(sorted_packed, _pack(target))
        pos = np.clip(pos, 0, ncell - 1)
        hit = sorted_packed[pos] == _pack(target)
        src = np.flatnonzero(hit)
        rows.append(src)
        cols.append(pos[hit])

    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        g = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(ncell, ncell)).tocsr()
        ncomp, cell_lab = connected_components(g, directed=False)
    else:
        cell_lab = np.arange(ncell)
    return cell_lab[cell_id].astype(np.int64), int(len(np.unique(cell_lab)))


def face_components(faces: np.ndarray, weld: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Union faces sharing a welded edge. Returns (labels, component sizes)."""
    nf = len(faces)
    w = weld[faces]
    e = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]])
    e.sort(axis=1)
    owner = np.tile(np.arange(nf), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    idx = np.flatnonzero(same)
    if len(idx):
        a, b = owner[idx], owner[idx + 1]
        g = coo_matrix(
            (np.ones(2 * len(a), dtype=np.int8), (np.r_[a, b], np.r_[b, a])), shape=(nf, nf)
        ).tocsr()
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.arange(nf)
    ncomp = int(lab.max()) + 1 if nf else 0
    return lab, np.bincount(lab, minlength=ncomp)


def boundary_metrics(faces: np.ndarray, weld: np.ndarray) -> dict:
    """Open-boundary and non-manifold edge counts on the welded mesh."""
    w = weld[faces]
    keys = np.sort(
        np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1
    )
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    n_edges = max(len(uniq), 1)
    b = uniq[counts == 1]
    nested = counts > 2
    loops = 0
    if len(b):
        verts = np.unique(b)
        _, vlab = np.unique(np.sort(b, axis=1).ravel(), return_inverse=True)
        vlab = vlab.reshape(-1, 2)
        gv = coo_matrix(
            (np.ones(len(b), dtype=np.int8), (vlab[:, 0], vlab[:, 1])),
            shape=(len(verts), len(verts)),
        ).tocsr()
        n_comp, _ = connected_components(gv, directed=False)
        loops = int(len(b) - len(verts) + n_comp)
    return {
        "edges": int(n_edges),
        "boundary_edges": int(len(b)),
        "boundary_edge_frac": float(len(b) / n_edges),
        "nonmanifold_edges": int(nested.sum()),
        "nonmanifold_frac": float(nested.sum() / n_edges),
        "boundary_loops": loops,
    }


def mesh_metrics(soup: TriangleSoup, weld_tol: float) -> dict:
    v, f = soup.verts, soup.faces
    if len(f) == 0:
        return {"faces": 0}
    area = face_areas(v, f)
    weld, nweld = weld_vertices(v, weld_tol)
    lab, sizes = face_components(f, weld)
    area_per = np.bincount(lab, weights=area, minlength=len(sizes))
    order = np.argsort(area_per)[::-1]
    total = float(area.sum())
    return {
        "faces": int(len(f)),
        "verts": int(len(v)),
        "welded_verts": nweld,
        "weld_tol": weld_tol,
        "degenerate_faces": int((area <= 1e-12).sum()),
        "area_total": total,
        "area_median": float(np.median(area)),
        "area_p01": float(np.percentile(area, 1)),
        "area_p05": float(np.percentile(area, 5)),
        "components": int(len(sizes)),
        "largest_component_faces": int(sizes[order[0]]),
        "largest_component_area_frac": float(area_per[order[0]] / total) if total else 0.0,
        "components_ge10_faces": int((sizes >= 10).sum()),
        "components_ge100_faces": int((sizes >= 100).sum()),
        **boundary_metrics(f, weld),
    }


# --------------------------------------------------------------------------- pruning


@dataclass
class PruneReport:
    input: str
    output: str | None
    weld_tol: float
    min_area_quantile: float | None = None
    min_area: float | None = None
    component_coverage: float = 1.0
    min_component_faces: int = 1
    max_radius_mult: float | None = None
    faces_in: int = 0
    faces_out: int = 0
    kept_area_frac: float = 1.0
    removed: dict = field(default_factory=dict)
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _robust_center_radius(verts: np.ndarray) -> tuple[np.ndarray, float]:
    p2, p98 = np.percentile(verts, [2, 98], axis=0)
    return (p2 + p98) / 2.0, float(np.linalg.norm(p98 - p2) / 2.0)


def prune_soup(
    soup: TriangleSoup,
    *,
    weld_tol: float = 1e-3,
    min_area_quantile: float | None = None,
    min_area: float | None = None,
    component_coverage: float = 1.0,
    min_component_faces: int = 1,
    max_radius_mult: float | None = None,
) -> tuple[TriangleSoup, PruneReport]:
    """Drop triangles that cannot contribute surface, keeping the big picture intact.

    Order matters: degenerates -> small-area -> distant -> isolated components.
    Components are computed last so that the area coverage target is measured on the
    geometry that will actually be drawn.
    """
    v, f, col = soup.verts, soup.faces, soup.colors
    area = face_areas(v, f)
    keep = np.ones(len(f), dtype=bool)
    removed: dict[str, int] = {}

    deg = area <= 1e-12
    if deg.any():
        removed["degenerate"] = int(deg.sum())
        keep &= ~deg

    if min_area is not None:
        small = keep & (area < min_area)
        removed["small_area"] = int(small.sum())
        keep &= ~small
    elif min_area_quantile is not None:
        cut = float(np.quantile(area[keep], min_area_quantile / 100.0))
        small = keep & (area < cut)
        removed["small_area"] = int(small.sum())
        keep &= ~small
        removed["small_area_cut"] = cut  # type: ignore[assignment]

    if max_radius_mult is not None:
        centre, radius = _robust_center_radius(v)
        d = np.linalg.norm(v[f].mean(axis=1) - centre, axis=1)
        far = keep & (d > max_radius_mult * radius)
        removed["distant"] = int(far.sum())
        keep &= ~far

    if component_coverage < 1.0 or min_component_faces > 1:
        weld, _ = weld_vertices(v, weld_tol)
        lab, sizes = face_components(f, weld)
        area_per = np.bincount(lab, weights=area, minlength=len(sizes))
        order = np.argsort(area_per)[::-1]
        cum = np.cumsum(area_per[order]) / max(area_per.sum(), 1e-12)
        n_keep = int(np.searchsorted(cum, component_coverage) + 1) if len(order) else 0
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        comp_drop = (rank >= n_keep) | (sizes < min_component_faces)
        drop = comp_drop[lab] & keep
        removed["isolated_components"] = int((drop & keep).sum())
        keep &= ~drop

    out = TriangleSoup(v, f[keep], col[keep])
    report = PruneReport(
        input="",
        output=None,
        weld_tol=weld_tol,
        min_area_quantile=min_area_quantile,
        min_area=min_area,
        component_coverage=component_coverage,
        min_component_faces=min_component_faces,
        max_radius_mult=max_radius_mult,
        faces_in=int(len(f)),
        faces_out=int(len(out.faces)),
        kept_area_frac=float(area[keep].sum() / max(area.sum(), 1e-12)),
        removed=removed,
        before=mesh_metrics(soup, weld_tol),
        after=mesh_metrics(out, weld_tol),
    )
    return out, report


# --------------------------------------------------------------------------- CLI


def _cmd_analyze(args: argparse.Namespace) -> int:
    soup = load_npz(args.input)
    print(json.dumps(mesh_metrics(soup, args.weld_tol), indent=2))
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    soup = load_npz(args.input)
    out, report = prune_soup(
        soup,
        weld_tol=args.weld_tol,
        min_area_quantile=args.min_area_quantile,
        min_area=args.min_area,
        component_coverage=args.component_coverage,
        min_component_faces=args.min_component_faces,
        max_radius_mult=args.max_radius_mult,
    )
    report.input = str(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(out, out_path)
    report.output = str(out_path)
    report_path = out_path.with_suffix(".prune.json")
    report_path.write_text(report.to_json())
    print(
        f"pruned {report.faces_in:,} -> {report.faces_out:,} faces "
        f"({report.faces_out / max(report.faces_in, 1) * 100:.2f}%), "
        f"area kept {report.kept_area_frac * 100:.3f}%; report {report_path}"
    )
    print(json.dumps(report.removed, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="geometric pruning of triangle-splat soups")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="report weld/component/boundary structure")
    a.add_argument("input")
    a.add_argument("--weld-tol", type=float, default=1e-3)
    a.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("prune", help="write a pruned npz + JSON report")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--weld-tol", type=float, default=1e-3)
    p.add_argument("--min-area-quantile", type=float, default=None,
                   help="drop the smallest N%% of triangles by area")
    p.add_argument("--min-area", type=float, default=None)
    p.add_argument("--component-coverage", type=float, default=1.0,
                   help="keep components until this fraction of surface area is covered")
    p.add_argument("--min-component-faces", type=int, default=1)
    p.add_argument("--max-radius-mult", type=float, default=None,
                   help="drop faces farther than N x robust radius from the robust centre")
    p.set_defaults(func=_cmd_prune)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
