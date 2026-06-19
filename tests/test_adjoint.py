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
