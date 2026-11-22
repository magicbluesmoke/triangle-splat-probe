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
