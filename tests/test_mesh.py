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


def test_build_unitary_rejects_wrong_length():
    import pytest
    with pytest.raises(ValueError):
        mesh.build_unitary([0.1, 0.2], [0.3, 0.4], 4)  # N=4 needs 6 phases, not 2


def test_block_matrix_unitary_when_sigma_off():
    rng = np.random.default_rng(1)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert np.allclose(M.conj().T @ M, np.eye(4), atol=1e-10)


def test_block_matrix_nonunitary_when_sigma_on():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng, use_sigma=True)
    net.blocks[0].sigma[:] = np.array([0.5, 0.9, 1.0, 0.3])
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert not np.allclose(M.conj().T @ M, np.eye(4), atol=1e-3)


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(3)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="identity", rng=rng, use_sigma=True)
    vec, meta = mesh.pack(net)
    net2 = mesh.unpack(vec, meta)
    vec2, _ = mesh.pack(net2)
    assert np.allclose(vec, vec2, atol=1e-12)


def test_pack_unpack_roundtrip_no_sigma():
    rng = np.random.default_rng(11)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="identity", rng=rng, use_sigma=False)
    vec, meta = mesh.pack(net)
    net2 = mesh.unpack(vec, meta)
    vec2, _ = mesh.pack(net2)
    assert np.allclose(vec, vec2, atol=1e-12)
    # sigma stays all-ones (off) after a round trip
    assert np.allclose(net2.blocks[0].sigma, 1.0)


import nonlinearity as nl


def test_forward_linear_matches_matrix():
    rng = np.random.default_rng(5)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    x = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    out, _ = mesh.forward(net, x)
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert np.allclose(out, M @ x, atol=1e-10)


def test_forward_two_block_nonlinear_runs():
    rng = np.random.default_rng(6)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    x = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    out, cache = mesh.forward(net, x)
    assert out.shape == (4, 2)
    assert len(cache) == 2
    assert "psi_in" in cache[0] and "psi_lin" in cache[0]


def test_read_intensities():
    field = np.array([[3 + 4j], [0 + 0j]])
    I = mesh.read_intensities(field, np.array([0, 1]))
    assert np.allclose(I[:, 0], [25.0, 0.0])
