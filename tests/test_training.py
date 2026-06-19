import numpy as np
import pytest
import mesh
import tasks
import audit
import training
import config


def test_offline_reduces_loss_on_unitary_fit():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    a = audit.Audit()
    r = training.train_offline(net, t, epochs=200, eta=0.1, audit=a)
    assert r["final_loss"] < 0.5 * t["loss"](mesh.make_network(
        N=4, n_blocks=1, nonlin="identity", rng=np.random.default_rng(0)))
    a.assert_provenance("cpu", "electronic")


def test_insitu_reduces_loss_and_is_optical_electronic():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    a = audit.Audit()
    r = training.train_insitu_adjoint(net, t, epochs=200, eta=0.1, beta=1e-3, audit=a)
    assert r["loss_curve"][-1] < r["loss_curve"][0]
    a.assert_provenance("optical", "electronic")


def test_colocated_is_pure_physical_medium():
    rng = np.random.default_rng(4)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(5))
    a = audit.Audit()
    r = training.train_colocated_medium(net, t, epochs=50, eta=0.05, beta=1e-3,
                                        audit=a, rng=np.random.default_rng(6))
    a.assert_provenance("optical", "physical-medium")
    assert r["loss_curve"][-1] <= r["loss_curve"][0]


def test_colocated_intensity_path_reduces_loss_on_parity():
    # Exercises the intensity drive path of the co-located medium arm: the
    # contrastive in-situ intensity gradient drives the index, audit stays pure
    # physical-medium, and the loss does not increase.
    rng = np.random.default_rng(7)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(8))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    a = audit.Audit()
    r = training.train_colocated_medium(net, t, epochs=40, eta=0.05, beta=1e-3,
                                        audit=a, rng=np.random.default_rng(9))
    a.assert_provenance("optical", "physical-medium")
    assert r["loss_curve"][-1] <= r["loss_curve"][0]


def test_colocated_medium_rejects_use_sigma():
    rng = np.random.default_rng(99)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng, use_sigma=True)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(98))
    a = audit.Audit()
    with pytest.raises(NotImplementedError):
        training.train_colocated_medium(net, t, epochs=2, eta=0.05, beta=1e-3,
                                        audit=a, rng=np.random.default_rng(97))
