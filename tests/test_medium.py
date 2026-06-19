import numpy as np
import config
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
