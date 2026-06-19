import numpy as np
import config
import mesh
import tasks
import adjoint
import medium


def test_phase_tracks_index():
    m = medium.Medium(size=3)
    m.n[:] = np.array([0.1, 0.2, 0.3])
    assert np.allclose(m.phase(), config.PHASE_PER_INDEX * m.n)


def test_saturation_caps_index():
    m = medium.Medium(size=2)
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        m.step(drive=np.array([1e3, 1e3]), dt=1.0, rng=rng)
    assert np.all(m.n <= config.N_MAX + 1e-9)


def test_decay_relaxes_to_rest():
    m = medium.Medium(size=1)
    m.n[:] = config.N_MAX
    rng = np.random.default_rng(0)
    # turn off drive; with finite TAU_DECAY the index relaxes toward N_REST
    old = m.n.copy()
    for _ in range(50):
        m.step(drive=np.array([0.0]), dt=1.0, rng=rng)
    assert m.n[0] < old[0]


def test_rate_is_bounded():
    m = medium.Medium(size=1)
    rng = np.random.default_rng(0)
    before = m.n.copy()
    m.step(drive=np.array([1e9]), dt=1.0, rng=rng)
    assert abs(m.n[0] - before[0]) <= config.DN_MAX / config.TAU + 1e-9


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def test_colocated_drive_aligns_with_negative_gradient_as_beta_small():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    g, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    drive = medium.colocated_drive(net, t["x"], t["field_target"], beta=1e-4)
    sign_match = np.mean(np.sign(drive) == np.sign(-g))
    assert sign_match >= 0.95
    assert _pearson(drive, -g) >= 0.9


def test_naive_drive_does_not_align_with_gradient():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    g, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    drive = medium.naive_drive(net, t["x"])
    # naive (unsupervised) drive should be ~uncorrelated with the task gradient
    assert _pearson(drive, -g) < 0.5


def test_naive_drive_uncorrelated_on_multiblock_nonlinear():
    # Strengthened control (deferred from Task 12): on a non-degenerate 2-block
    # saturable network with a real regression task, the unsupervised naive
    # drive must still be uncorrelated with the (negative) task gradient.
    rng = np.random.default_rng(11)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    t = tasks.regression_task(N=4, rng=np.random.default_rng(12), P=6)
    g, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    drive = medium.naive_drive(net, t["x"])
    # Non-degenerate: the drive is not a constant vector (it varies per block).
    assert np.std(drive) > 0.0
    assert _pearson(drive, -g) < 0.5
