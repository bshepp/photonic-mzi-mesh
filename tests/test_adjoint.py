import numpy as np
import mesh
import tasks
import adjoint


def test_finite_diff_grad_shape_and_descent():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    g = adjoint.finite_diff_grad(net, t["loss"])
    vec, meta = mesh.pack(net)
    assert g.shape == vec.shape
    # A small step along -g must reduce the loss.
    l0 = t["loss"](net)
    net2 = mesh.unpack(vec - 1e-3 * g, meta)
    assert t["loss"](net2) < l0


def test_offline_grad_matches_finite_diff_linear():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    g_adj, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-5)


def test_offline_grad_matches_finite_diff_nonlinear():
    rng = np.random.default_rng(4)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    t = tasks.regression_task(N=4, rng=np.random.default_rng(5), P=4)
    g_adj, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)


def test_offline_grad_matches_finite_diff_with_sigma():
    rng = np.random.default_rng(20)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng, use_sigma=True)
    net.blocks[0].sigma[:] = rng.uniform(0.4, 1.2, size=4)
    t = tasks.regression_task(N=4, rng=np.random.default_rng(21), P=4)
    g_adj, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)


def test_interference_overlap_recovers_imag():
    a = np.array([1 + 2j, -1 + 0.5j])
    b = np.array([0.3 - 1j, 2 + 1j])
    got = adjoint.interference_overlap(a, b)
    want = 2.0 * (np.conj(a) * b).imag
    assert np.allclose(got, want, atol=1e-12)


def test_insitu_grad_matches_finite_diff_linear():
    rng = np.random.default_rng(7)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(8))
    g_is, _ = adjoint.insitu_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_is, g_fd, atol=1e-5)


def test_insitu_grad_matches_finite_diff_nonlinear():
    rng = np.random.default_rng(30)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    t = tasks.regression_task(N=4, rng=np.random.default_rng(31), P=4)
    g_is, _ = adjoint.insitu_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_is, g_fd, atol=1e-4)


def test_insitu_grad_intensity_matches_finite_diff():
    # The measurable-recipe intensity gradient (in-situ, Arm 2) must equal the
    # finite-difference ground truth on a parity (intensity-readout) task.
    rng = np.random.default_rng(40)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(41))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    g_is, _ = adjoint.insitu_grad_intensity(net, t["x"], t["target"], t["out_ports"])
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_is, g_fd, atol=1e-4)
