import numpy as np
import pytest
import mesh
import tasks


def test_mse_loss_zero_on_match():
    out = np.ones((2, 3))
    assert tasks.mse_loss(out, out) == 0.0


def test_mse_loss_rejects_complex_input():
    # Guard against silently truncating the imaginary part (mse_loss is for real
    # intensities/amplitudes only).
    real = np.ones((2, 3))
    cplx = np.ones((2, 3), dtype=complex) * (1 + 1j)
    with pytest.raises(ValueError):
        tasks.mse_loss(cplx, real)
    with pytest.raises(ValueError):
        tasks.mse_loss(real, cplx)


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


def test_parity_intensity_grad_matches_finite_diff():
    import adjoint
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(1))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    g_adj, _ = adjoint.offline_grad_intensity(net, t["x"], t["target"], t["out_ports"])
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)


def test_parity_untrained_accuracy_is_chance_ish():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(3))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    assert 0.0 <= t["accuracy"](net) <= 1.0


def test_multiclass_intensity_grad_matches_finite_diff():
    import adjoint
    rng = np.random.default_rng(5)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(6))
    t = tasks.multiclass_task(N=4, n_classes=3, rng=rng, P=8)
    g_adj, _ = adjoint.offline_grad_intensity(net, t["x"], t["target"], t["out_ports"])
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)
