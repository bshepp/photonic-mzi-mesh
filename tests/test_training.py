import numpy as np
import pytest
import mesh
import tasks
import audit
import training
import config
import medium as medium_mod


class _StepCountingMedium(medium_mod.Medium):
    """Medium spy that counts ``step`` invocations.

    Used to pin the physical-subtraction commitment (spec §3 commitment 2): the
    co-located (non-naive) arm must integrate the contrastive difference via TWO
    opposite-coupling medium steps per epoch, so a regression to a single
    CPU-subtraction step would change the count and fail the test.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_step_calls = 0

    def step(self, *args, **kwargs):
        self.n_step_calls += 1
        return super().step(*args, **kwargs)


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


def test_colocated_medium_accumulates_difference_physically():
    # Spec §3 commitment 2 (physical subtraction): the supervised co-located arm
    # must net the contrastive ±β difference IN THE MEDIUM, via two opposite-
    # coupling integration steps per epoch -- NOT by a single CPU-subtracted
    # step. Pin the step count so a regression to a CPU subtraction fails here.
    epochs = 7
    captured = {}

    def factory(size, n0):
        spy = _StepCountingMedium(size=size, n0=n0)
        captured["spy"] = spy
        return spy

    rng = np.random.default_rng(11)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(12))
    a = audit.Audit()
    training.train_colocated_medium(net, t, epochs=epochs, eta=0.05, beta=1e-3,
                                    audit=a, rng=np.random.default_rng(13),
                                    medium_factory=factory)
    # Two physical integration events per epoch (one per ±β coupling sign).
    assert captured["spy"].n_step_calls == 2 * epochs
    # One audit record per physical step (each records n_updates = n_params), so
    # the accumulated total is 2 records/epoch worth of params, all pure.
    n_params = mesh.pack(net)[0].size
    assert a.total() == 2 * epochs * n_params
    a.assert_provenance("optical", "physical-medium")


def test_colocated_naive_uses_single_step_per_epoch():
    # The naive (3a) control has no error signal, so it integrates a single
    # unsupervised step per epoch (no contrastive netting).
    epochs = 5
    captured = {}

    def factory(size, n0):
        spy = _StepCountingMedium(size=size, n0=n0)
        captured["spy"] = spy
        return spy

    rng = np.random.default_rng(14)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(15))
    a = audit.Audit()
    training.train_colocated_medium(net, t, epochs=epochs, eta=0.05, beta=1e-3,
                                    audit=a, rng=np.random.default_rng(16),
                                    naive=True, medium_factory=factory)
    assert captured["spy"].n_step_calls == epochs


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


# ---------------------------------------------------------------------------
# Task 7: eta_schedule backward-compat + provenance tests
# ---------------------------------------------------------------------------

def _matched_pair():
    init = mesh.make_network(4, 1, "identity", np.random.default_rng(123))
    a = mesh.unpack(*mesh.pack(init))
    b = mesh.unpack(*mesh.pack(init))
    return a, b


def test_eta_schedule_constant_callable_matches_scalar():
    task = tasks.unitary_fit_task(4, np.random.default_rng(0))
    a, b = _matched_pair()
    r1 = training.train_colocated_medium(a, task, 25, 0.05, 1e-3,
                                         audit.Audit(), np.random.default_rng(0))
    r2 = training.train_colocated_medium(b, task, 25, 0.05, 1e-3,
                                         audit.Audit(), np.random.default_rng(0),
                                         eta_schedule=lambda ep: 0.05)
    assert r2["final_loss"] == r1["final_loss"]


def test_eta_schedule_keeps_two_step_provenance():
    task = tasks.unitary_fit_task(4, np.random.default_rng(0))
    _, b = _matched_pair()
    au = audit.Audit()
    training.train_colocated_medium(b, task, 10, 0.05, 1e-3, au,
                                    np.random.default_rng(0),
                                    eta_schedule=lambda ep: 0.05 * 0.5 ** ep)
    assert au.is_pure("optical", "physical-medium")
    assert au.total() == 2 * 10 * mesh.pack(b)[0].size  # 2 steps/epoch, every shifter
