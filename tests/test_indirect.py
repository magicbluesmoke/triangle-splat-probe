"""Tests for the single-bounce indirect gather."""

from __future__ import annotations

import numpy as np
import pytest

from tsp.indirect import face_frame, one_bounce

pytest.importorskip("trimesh")


def _two_faces(blocker: bool):
    # lower face in z=0 (normal +z), upper face in z=2 (normal -z)
    verts = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 0.0, 2.0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    if blocker:
        # a triangle at z=1 that covers the line of sight
        verts = np.vstack([verts, [[-1.0, -1.0, 1.0], [2.0, -1.0, 1.0], [-1.0, 2.0, 1.0]]])
        faces = np.vstack([faces, [[6, 7, 8]]])
    return verts, faces


def test_face_normals_and_areas():
    verts, faces = _two_faces(False)
    _C, N, area = face_frame(verts, faces)
    assert np.allclose(area, 0.5)
    assert N[0, 2] > 0.99 and N[1, 2] < -0.99


def test_one_bounce_transfers_energy_and_respects_occlusion():
    for blocker, expected_positive in ((False, True), (True, False)):
        verts, faces = _two_faces(blocker)
        albedo = np.ones((len(faces), 3))
        E_direct = np.zeros((len(faces), 3))
        E_direct[1] = 1.0  # only the upper face is lit
        E_ind = one_bounce(verts, faces, albedo, E_direct)
        if expected_positive:
            # B_g = 1/pi, form factor = A_g cos cos / d^2 = 0.5/4
            assert E_ind[0, 0] == pytest.approx(0.5 / (4.0 * np.pi), rel=0.05)
            assert np.all(E_ind[1] == 0.0)
        else:
            assert np.allclose(E_ind[0], 0.0, atol=1e-9)


def test_one_bounce_is_zero_without_positive_cosines():
    verts, faces = _two_faces(False)
    # flip the lower face so it looks away from the emitter
    faces[0] = faces[0][::-1]
    albedo = np.ones((len(faces), 3))
    E_direct = np.zeros((len(faces), 3))
    E_direct[1] = 1.0
    E_ind = one_bounce(verts, faces, albedo, E_direct)
    assert np.allclose(E_ind[0], 0.0, atol=1e-9)
