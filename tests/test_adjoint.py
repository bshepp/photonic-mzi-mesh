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
