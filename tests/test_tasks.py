import numpy as np
import mesh
import tasks


def test_mse_loss_zero_on_match():
    out = np.ones((2, 3))
    assert tasks.mse_loss(out, out) == 0.0


def test_unitary_fit_loss_drops_when_closer():
    rng = np.random.default_rng(0)
    t = tasks.unitary_fit_task(N=4, rng=rng)
    far = mesh.make_network(N=4, n_blocks=1, nonlin="identity",
                            rng=np.random.default_rng(1))
    # A network initialized AT the target should have ~0 loss.
    near = tasks.network_from_unitary(t["U_target"])
    assert t["loss"](near) < t["loss"](far)
    assert t["loss"](near) < 1e-6


def test_regression_untrained_null_sanity():
    rng = np.random.default_rng(2)
    t = tasks.regression_task(N=4, rng=rng, P=8)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(3))
    assert t["loss"](net) > 0.0  # untrained network is not already solved
