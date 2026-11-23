"""Per-face albedo prior for low-evidence faces.

The linear solve ``a_f = pi * atb_f / (ata_f + ridge)`` is exact where ``ata_f``
(summed squared irradiance) is large. Faces seen only at grazing angles or in
shadow have ``ata_f ~ 0``: the ratio is noise amplified by ``1/ata_f`` and then
clipped to [0,1], so those faces carry no real estimate — the 190-face failure
band in rig A/B relight.

Replace the global scalar ridge with a graph smoothness prior over the mesh:

    min_a  sum_f w_f (a_f - a_obs_f)^2 + lam * sum_(f,g) in E (a_f - a_g)^2

``w_f = ata_f`` (Fisher information, not pixel count: a face in shadow has
pixels but no information), ``E`` = face pairs sharing an edge. ``lam = 0``
degenerates to the current per-face solve; ``lam -> inf`` is pure diffusion
from the observed faces. Both ends are wrong, so ``lam`` is chosen by the
sweep in ``scripts/solve_albedo.py``, never hardcoded.

numpy + scipy.sparse only. Faces in a component with no evidence at all are not
interpolated (nothing to interpolate from); they take the observed median.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.linalg import factorized

# relative ridge applied to zero-information rows so the operator stays
# non-singular; it does not bias faces that have evidence
NULL_RIDGE = 1e-9


def face_adjacency(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique face pairs sharing two vertices (an edge), i.e. real neighbours.

    A triangle soup can be unwelded, so match on undirected vertex pairs rather
    than vertex ids alone; diagonal-only contact is deliberately not an edge.
    """
    faces = np.asarray(faces)
    n = faces.shape[0]
    left = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    left = np.sort(left, axis=1)
    key = left[:, 0].astype(np.int64) * (int(left.max()) + 1) + left[:, 1]
    owner = np.tile(np.arange(n), 3)
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    same = key[1:] == key[:-1]
    a, b = owner[:-1][same], owner[1:][same]
    keep = a != b
    a, b = a[keep], b[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs = np.unique(lo.astype(np.int64) * n + hi, return_index=False)
    return pairs // n, pairs % n


def face_adjacency_welded(
    verts: np.ndarray, faces: np.ndarray, decimals: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Face adjacency for a soup whose faces do not share vertex indices.

    :func:`face_adjacency` matches on vertex ids, which is correct for the F1
    synthetic soup (2,811 vertices for 5,582 faces) and silently wrong for a
    capture: the Room export is 2,919,144 vertices for 973,048 faces, i.e. three
    per face, so no id is ever shared and the edge list comes back empty. An
    empty edge list turns the smoothing prior into a plain ridge, which measured
    as a 0.81 median albedo error and a 0.02 fill value.

    Positions are rounded to `decimals` and welded first, exactly as
    ``raster.corner_normals`` does, so the graph is over real neighbours.
    """
    key = np.round(np.asarray(verts, dtype=np.float64), decimals)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return face_adjacency(inv[np.asarray(faces)])


def face_adjacency_knn(
    verts: np.ndarray, faces: np.ndarray, k: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Spatial k-nearest-neighbour graph over face centroids.

    The published Triangle Splatting capture is not a connected mesh at all: the
    Room export carries 2,919,144 vertices for 973,048 faces, every position
    distinct, so no two faces share a vertex. Welding at 1e-5 still yields zero
    edges, and even a 1 cm weld finds 4,636 edges where a connected mesh of this
    size has ~1.46M. The topological prior therefore cannot regularise anything
    on a capture; a spatial graph can, because albedo varies slowly across a
    surface even when the triangles do not touch.

    Neighbours are chosen by centroid distance, so the graph crosses the seams a
    mesh would call edges — which is the point, and also the risk: it can smooth
    across a real albedo boundary. That is what `lambda` selection on held-out
    faces measures.
    """
    from scipy.spatial import cKDTree

    tri = np.asarray(verts, dtype=np.float64)[np.asarray(faces)]
    centroids = tri.mean(axis=1)
    n = len(centroids)
    if n <= 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    k = int(min(k, n - 1))
    tree = cKDTree(centroids)
    _, idx = tree.query(centroids, k=k + 1)
    i = np.repeat(np.arange(n, dtype=np.int64), k)
    j = np.asarray(idx[:, 1:], dtype=np.int64).ravel()
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    keep = lo != hi  # duplicate centroids can return the face itself
    pairs = np.unique(lo[keep] * n + hi[keep])
    return pairs // n, pairs % n


def laplacian(n: int, i: np.ndarray, j: np.ndarray) -> csr_matrix:
    """Graph Laplacian D - A with unit edge weights, symmetric."""
    deg = np.bincount(np.r_[i, j], minlength=n).astype(np.float64)
    rows = np.r_[i, j]
    cols = np.r_[j, i]
    vals = np.r_[-np.ones(len(i)), -np.ones(len(j))]
    off = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return off + csr_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n))


def solve(
    ata: np.ndarray,
    atb: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray],
    lam: float,
    ridge: float,
) -> np.ndarray:
    """Solve the prior-regularised per-face albedo, one channel at a time.

    ``lam`` is in absolute information units; pass ``0`` for the plain solve.
    Each channel needs its own diagonal because the evidence differs per
    channel (a face can be seen with zero blue information and plenty of red).
    Rows with no evidence contribute only smoothness, so a fully unobserved
    connected component of the mesh is filled from its observed neighbours.
    """
    n, ch = ata.shape
    L = laplacian(n, *edges) if lam > 0.0 else None
    diag_idx = np.arange(n)
    out = np.empty((n, ch), dtype=np.float64)
    for c in range(ch):
        w = ata[:, c]
        a_obs = np.pi * atb[:, c] / np.maximum(w, 1e-12)
        A = csr_matrix((w, (diag_idx, diag_idx)), shape=(n, n))
        if L is not None:
            A = A + lam * L
        floor = NULL_RIDGE * float(np.median(w[w > 0])) if (w > 0).any() else NULL_RIDGE
        A = A + floor * identity(n, format="csr")
        out[:, c] = factorized(A.tocsc())(w * a_obs)
    return out


def solve_amg(
    ata: np.ndarray,
    atb: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray],
    lam: float,
    ridge: float,
    rtol: float = 1e-9,
    maxiter: int = 200,
) -> tuple[np.ndarray, dict]:
    """Normal equations solved by algebraic-multigrid-preconditioned CG.

    Jacobi-preconditioned CG is not enough on this operator: the per-face
    information ``w`` spans several orders of magnitude, so on the 5,582-face GT
    it stalls at a 3.5e-3 relative residual after n**0.5*4 iterations, which is
    a 0.9 albedo error on the worst face — worse than the prior is meant to fix.
    The Laplacian is exactly the kind of operator smoothed aggregation is built
    for, and it keeps the iteration count roughly mesh-size independent, which
    is what makes the 973k-face capture affordable.
    """
    import pyamg
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import cg

    n, ch = ata.shape
    Lt = laplacian(n, *edges).tocsr() if lam > 0.0 else None
    out = np.empty((n, ch), dtype=np.float64)
    info: dict = {"code": [], "rel_residual": [], "converged": True, "levels": []}
    for c in range(ch):
        w = ata[:, c]
        a_obs = np.pi * atb[:, c] / np.maximum(w, 1e-12)
        floor = NULL_RIDGE * float(np.median(w[w > 0])) if (w > 0).any() else NULL_RIDGE
        A = csr_matrix((w + floor, (np.arange(n), np.arange(n))), shape=(n, n))
        if Lt is not None:
            A = A + lam * Lt
        ml = pyamg.smoothed_aggregation_solver(A, max_coarse=500, symmetry="symmetric")
        info["levels"].append(len(ml.levels))
        x0 = np.clip(a_obs, 0.0, 1.0) if (w > 0).any() else np.full(n, 0.5)
        b = w * a_obs
        x, code = cg(A, b, x0=x0, rtol=rtol, atol=0.0, maxiter=int(maxiter),
                     M=ml.aspreconditioner())
        if code != 0:
            info["converged"] = False
        info["code"].append(int(code))
        info["rel_residual"].append(
            float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-30))
        )
        out[:, c] = x
    return out, info


def components(faces: np.ndarray, edges: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Face connected-component labels (union-find over the edge list)."""
    n = faces.shape[0]
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(*edges):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    _, label = np.unique(roots, return_inverse=True)
    return label


def smoothing_length_lambda(
    verts: np.ndarray,
    faces: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray],
    ata: np.ndarray,
    seen: np.ndarray,
    length_m: float,
) -> tuple[float, dict]:
    """Relative lambda for a stated smoothing length in metres.

    ``lambda`` in the normal equations carries information units, so a swept
    value transfers between scenes only by accident. The prior's reach is
    geometric: minimising ``sum w (a-a_obs)^2 + lam * sum (a_i-a_j)^2`` decays
    over ``xi = sqrt(lam*deg / w)`` graph steps, and a step is one face spacing.
    Setting ``xi * spacing = L`` gives

        lam_rel = (L / spacing)^2 / median_degree

    with ``lam_rel`` relative to the median evidence (what the sweep reports and
    what ``solve_albedo`` multiplies by ``cap``). ``L`` is then a modelling
    statement in metres — "albedo detail below this is not trusted" — not a
    minimum read off a curve that may have none.

    Returns ``(lam_rel, stats)``; ``stats`` carries the spacing and degree the
    number came from so a report can be checked against the mesh.
    """
    tri = np.asarray(verts, dtype=np.float64)[np.asarray(faces)]
    centroids = tri.mean(axis=1)
    n = len(centroids)
    i, j = edges
    if n < 2 or len(i) == 0:
        return 0.0, {"spacing_m": None, "median_degree": None, "faces": int(n),
                     "note": "no adjacency: no graph to smooth over"}
    spacing = float(np.median(np.linalg.norm(centroids[i] - centroids[j], axis=1)))
    deg = np.bincount(np.r_[i, j], minlength=n).astype(np.float64)
    med_deg = float(np.median(deg[deg > 0]))
    lam_rel = (float(length_m) / max(spacing, 1e-12)) ** 2 / max(med_deg, 1.0)
    return lam_rel, {
        "spacing_m": round(spacing, 5),
        "median_degree": round(med_deg, 3),
        "smoothing_length_m": float(length_m),
        "reach_faces": round(float(length_m) / max(spacing, 1e-12), 2),
        "faces": int(n),
        "seen_fraction": float((np.asarray(seen) > 0).mean()),
    }


def fill_unobserved(
    albedo: np.ndarray, ata: np.ndarray, faces: np.ndarray, edges
) -> tuple[np.ndarray, dict]:
    """Give components holding no evidence the observed median instead of 0.

    The Laplacian solve returns ~0 for a component whose every row has w=0
    (nothing pins it). Those faces were never seen, so no prior can recover
    them; the honest value is the scene median, and the count is reported.
    """
    out = albedo.copy()
    has_info = (ata > 0).any(axis=1)
    label = components(faces, edges)
    informed = np.zeros(label.max() + 1, dtype=bool)
    np.logical_or.at(informed, label, has_info)
    dead = ~informed[label]
    med = np.median(out[has_info], axis=0) if has_info.any() else np.full(3, 0.5)
    out[dead] = med
    return out, {"unobserved_faces": int(dead.sum()), "median": np.round(med, 4).tolist()}
