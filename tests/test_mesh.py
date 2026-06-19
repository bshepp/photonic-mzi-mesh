import numpy as np
import mesh


def test_mzi_is_unitary():
    U = mesh.mzi(0.7, -1.3)
    assert np.allclose(U.conj().T @ U, np.eye(2), atol=1e-12)


def test_mzi_zero_phase_value():
    # bs @ ps(0) @ bs @ ps(0) with bs = (1/sqrt2)[[1,i],[i,1]] -> [[0,i],[i,0]]
    U = mesh.mzi(0.0, 0.0)
    assert np.allclose(U, np.array([[0, 1j], [1j, 0]]), atol=1e-12)


def test_n_mzi_count():
    assert mesh.n_mzi(4) == 6
    assert mesh.n_mzi(2) == 1


def test_build_unitary_is_unitary():
    rng = np.random.default_rng(0)
    N = 4
    k = mesh.n_mzi(N)
    thetas = rng.uniform(0, 2 * np.pi, k)
    phis = rng.uniform(0, 2 * np.pi, k)
    out = rng.uniform(0, 2 * np.pi, N)
    U = mesh.build_unitary(thetas, phis, N, out_phases=out)
    assert U.shape == (N, N)
    assert np.allclose(U.conj().T @ U, np.eye(N), atol=1e-10)
