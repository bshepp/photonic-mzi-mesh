import numpy as np
import nonlinearity as nl


def _fd_jac(name, z, h=1e-6):
    dfa = (nl.apply(name, z + h) - nl.apply(name, z - h)) / (2 * h)
    dfb = (nl.apply(name, z + 1j * h) - nl.apply(name, z - 1j * h)) / (2 * h)
    return dfa, dfb


def test_identity_passthrough():
    z = np.array([1 + 2j, -3 + 0.5j])
    assert np.allclose(nl.apply("identity", z), z)
    dfa, dfb = nl.jacobian("identity", z)
    assert np.allclose(dfa, 1.0) and np.allclose(dfb, 1j)


def test_saturable_jacobian_matches_finite_diff():
    rng = np.random.default_rng(0)
    z = rng.normal(size=5) + 1j * rng.normal(size=5)
    dfa, dfb = nl.jacobian("saturable", z)
    fda, fdb = _fd_jac("saturable", z)
    assert np.allclose(dfa, fda, atol=1e-5)
    assert np.allclose(dfb, fdb, atol=1e-5)


def test_saturable_attenuates_high_intensity():
    z = np.array([10.0 + 0j])
    assert abs(nl.apply("saturable", z)[0]) < abs(z[0])
