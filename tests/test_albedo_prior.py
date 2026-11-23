"""Prior solver unit tests: adjacency, operator invariants, recovery."""

import numpy as np

from tsp import albedo_prior as ap

# quad split into two triangles sharing edge (1,2)
QUAD = np.array([[0, 1, 2], [2, 1, 3]])


def _strip(n_faces: int) -> np.ndarray:
    """A strip of n_faces triangles, each sharing one edge with the next."""
    faces = []
    for k in range(n_faces):
        faces.append([2 * k, 2 * k + 1, 2 * k + 2])
        faces.append([2 * k + 2, 2 * k + 1, 2 * k + 3])
    return np.array(faces[:n_faces])


def test_adjacency_finds_shared_edge_only():
    i, j = ap.face_adjacency(QUAD)
    assert list(zip(i, j)) == [(0, 1)]


def test_adjacency_ignores_vertex_only_contact():
    # two triangles meeting at a single vertex are not neighbours
    faces = np.array([[0, 1, 2], [2, 3, 4]])
    i, _ = ap.face_adjacency(faces)
    assert len(i) == 0


def test_laplacian_is_symmetric_with_zero_rows():
    faces = _strip(6)
    i, j = ap.face_adjacency(faces)
    L = ap.laplacian(faces.shape[0], i, j)
    assert np.allclose(L.toarray(), L.toarray().T)
    assert np.allclose(np.asarray(L.sum(axis=1)).ravel(), 0.0)


def test_no_prior_recovers_observed_albedo():
    n = 4
    gt = np.array([[0.2, 0.3, 0.4]] * n)
    ata = np.full((n, 3), 1e4)
    atb = np.pi ** -1 * ata * gt
    i, j = ap.face_adjacency(np.array([[0, 1, 2], [2, 1, 3]]))
    got = ap.solve(ata, atb, (i, j), 0.0, 0.0)
    assert np.allclose(got, gt, atol=1e-6)


def test_prior_recovers_dark_face_from_observed_neighbours():
    # three collinear quads: faces 0-1 and 4-5 observed, 2-3 in shadow
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5], [4, 5, 6], [6, 5, 7]])
    n = faces.shape[0]
    gt = np.array([[0.5, 0.2, 0.1]] * n)
    ata = np.zeros((n, 3))
    ata[[0, 1, 4, 5]] = 1e5
    atb = np.pi ** -1 * ata * gt
    i, j = ap.face_adjacency(faces)
    got = ap.solve(ata, atb, (i, j), 1e3, 0.0)
    assert np.allclose(got[[2, 3]], gt[[2, 3]], atol=2e-2)


def test_prior_keeps_material_boundary():
    # observed 0.8 on the left, observed 0.1 on the right; the prior must not
    # smear them into a single value even with a strong lambda
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]])
    n = 4
    gt = np.array([[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]])
    ata = np.full((n, 3), 1e5)
    atb = np.pi ** -1 * ata * gt
    i, j = ap.face_adjacency(faces)
    got = ap.solve(ata, atb, (i, j), 1e3, 0.0)
    assert np.allclose(got, gt, atol=2e-2)


def test_unobserved_component_takes_median():
    faces = np.array([[0, 1, 2], [2, 1, 3], [10, 11, 12]])
    albedo = np.array([[0.4, 0.4, 0.4], [0.4, 0.4, 0.4], [0.0, 0.0, 0.0]])
    ata = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    i, j = ap.face_adjacency(faces)
    out, stats = ap.fill_unobserved(albedo, ata, faces, (i, j))
    assert np.allclose(out[2], [0.4, 0.4, 0.4])
    assert stats["unobserved_faces"] == 1


def test_amg_matches_the_direct_solve_on_the_prior_system():
    """Solver swap must be numerically invisible, or the F1 numbers change.

    The direct factorisation is exact but its LU fill-in does not fit a
    973k-face capture; AMG-preconditioned CG is the scalable path. This pins
    that both answer the same normal equations.
    """
    faces = _strip(12)
    n = faces.shape[0]
    i, j = ap.face_adjacency(faces)
    gt = np.tile(np.array([[0.2, 0.5, 0.8]]), (n, 1))
    ata = np.full((n, 3), 1e3)
    ata[4:8] = 0.0  # a shadowed band, so the prior actually does work
    atb = np.pi ** -1 * ata * gt
    lam = 1e2
    direct = ap.solve(ata, atb, (i, j), lam, 1e-6)
    amg, info = ap.solve_amg(ata, atb, (i, j), lam, 1e-6)
    assert info["converged"] is True
    assert max(info["rel_residual"]) < 1e-8
    assert np.allclose(amg, direct, atol=1e-6)


def test_amg_without_prior_is_the_closed_form():
    faces = _strip(4)
    n = faces.shape[0]
    i, j = ap.face_adjacency(faces)
    gt = np.tile(np.array([[0.1, 0.4, 0.7]]), (n, 1))
    ata = np.full((n, 3), 1e4)
    atb = np.pi ** -1 * ata * gt
    amg, info = ap.solve_amg(ata, atb, (i, j), 0.0, 1e-6)
    assert np.allclose(amg, gt, atol=1e-8)
    assert info["converged"] is True


def test_welded_adjacency_matches_shared_vertex_adjacency():
    # a welded quad: both helpers must find the same one edge
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    a = ap.face_adjacency(faces)
    b = ap.face_adjacency_welded(verts, faces)
    assert np.array_equal(np.stack(a), np.stack(b))


def test_welded_adjacency_recovers_edges_from_an_unwelded_soup():
    """The Room export has three vertices per face, so id-based matching finds nothing."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]],
                     dtype=float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])  # same quad, duplicated positions
    assert len(ap.face_adjacency(faces)[0]) == 0
    i, _j = ap.face_adjacency_welded(verts, faces)
    assert len(i) == 1


def test_knn_adjacency_connects_an_unwelded_soup():
    """A capture shares no vertices; the graph must still exist."""
    rng = np.random.default_rng(0)
    grid = np.array([[x, y, 0.0] for x in range(4) for y in range(4)], dtype=float)
    cent = grid[rng.integers(0, 16, size=20)]
    verts, faces = [], []
    for c in cent:  # each face gets its own three vertices, like the Room export
        base = len(verts)
        verts.extend([c, c + np.array([0.1, 0, 0]), c + np.array([0, 0.1, 0])])
        faces.append([base, base + 1, base + 2])
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    assert len(ap.face_adjacency(faces)[0]) == 0
    i, j = ap.face_adjacency_knn(verts, faces, k=4)
    assert len(i) > 0
    assert i.min() >= 0 and i.max() < len(faces)
    assert set(zip(i, j)) == set(zip(j, i)) or (i < j).all()
