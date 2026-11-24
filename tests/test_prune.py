"""Unit tests for geometric pruning. No Blender required."""

from __future__ import annotations

import numpy as np

from tsp.off_io import TriangleSoup
from tsp.prune import (
    boundary_metrics,
    face_components,
    mesh_metrics,
    prune_soup,
    weld_vertices,
)


def square(far: float = 0.0, dup: bool = False) -> TriangleSoup:
    """Two triangles forming a unit square, optionally unindexed and/or moved away."""
    quads = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32
    ) + np.array([far, 0, 0], dtype=np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    if dup:  # every face carries its own copy of the three corners, as the COFF export does
        verts = quads[faces].reshape(-1, 3)
        faces = np.arange(6, dtype=np.int32).reshape(-1, 3)
    else:
        verts = quads
    return TriangleSoup(verts, faces, np.full((len(faces), 4), 200, dtype=np.uint8))


def test_weld_merges_unindexed_duplicates() -> None:
    soup = square(dup=True)
    weld, n = weld_vertices(soup.verts, tol=1e-3)
    assert n == 4
    assert len(np.unique(weld[soup.faces])) == 4
    _lab, sizes = face_components(soup.faces, weld)
    assert len(sizes) == 1 and sizes[0] == 2


def test_no_weld_reports_a_soup() -> None:
    soup = square(dup=True)
    weld, n = weld_vertices(soup.verts, tol=0)
    assert n == len(soup.verts)
    _lab, sizes = face_components(soup.faces, weld)
    assert len(sizes) == 2  # index-space isolation is real, and why welding exists


def test_boundary_metrics_shared_diagonal() -> None:
    soup = square()
    weld, _ = weld_vertices(soup.verts, 1e-3)
    m = boundary_metrics(soup.faces, weld)
    assert m["edges"] == 5
    assert m["boundary_edges"] == 4
    assert m["nonmanifold_edges"] == 0
    assert m["boundary_loops"] == 1


def test_mesh_metrics_counts_components_by_distance() -> None:
    a = square()
    b = square(far=10.0)
    soup = TriangleSoup(
        np.vstack([a.verts, b.verts]),
        np.vstack([a.faces, b.faces + 4]),
        np.vstack([a.colors, b.colors]),
    )
    m = mesh_metrics(soup, 1e-3)
    assert m["components"] == 2
    assert m["largest_component_faces"] == 2


def test_prune_drops_degenerate_and_small() -> None:
    soup = square(far=0.0)
    degen = TriangleSoup(
        np.array([[5, 0, 0], [6, 0, 0], [7, 0, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int32),
        np.array([[1, 2, 3, 255]], dtype=np.uint8),
    )
    tiny = TriangleSoup(
        np.array([[5, 1, 0], [5.001, 1, 0], [5, 1.001, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int32),
        np.array([[4, 5, 6, 255]], dtype=np.uint8),
    )
    big = TriangleSoup(
        np.vstack([soup.verts, degen.verts, tiny.verts]),
        np.vstack([soup.faces, degen.faces + 4, tiny.faces + 7]),
        np.vstack([soup.colors, degen.colors, tiny.colors]),
    )
    out, rep = prune_soup(big, weld_tol=1e-3, min_area=1e-2)
    assert out.faces.dtype == np.int32
    assert rep.faces_in == 4
    assert out.faces.shape[0] == 2
    assert rep.removed["degenerate"] == 1
    assert rep.removed["small_area"] == 1
    assert rep.kept_area_frac > 0.999


def test_prune_component_coverage_drops_isolated_island() -> None:
    a = square()
    b = square(far=100.0)
    soup = TriangleSoup(
        np.vstack([a.verts, b.verts]),
        np.vstack([a.faces, b.faces + 4]),
        np.vstack([a.colors, b.colors]),
    )
    out, rep = prune_soup(soup, weld_tol=1e-3, component_coverage=0.4)
    assert out.faces.shape[0] == 2
    assert rep.removed["isolated_components"] == 2
    assert rep.faces_out == 2
