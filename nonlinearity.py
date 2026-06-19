"""Per-layer optical activations and their elementwise real Jacobians.

Jacobian returns (df/da, df/db) where z = a + i b, each a complex array; the
adjoint uses these to push real-loss cotangents back through the activation.
"""
import numpy as np

I_SAT = 1.0


def apply(name, z):
    """Elementwise activation on a complex field."""
    z = np.asarray(z, dtype=complex)
    if name == "identity":
        return z
    if name == "saturable":
        return z / (1.0 + (np.abs(z) ** 2) / I_SAT)
    raise ValueError(f"unknown nonlinearity {name!r}")


def jacobian(name, z):
    """Jacobian (df/da, df/db) where z = a + i b."""
    z = np.asarray(z, dtype=complex)
    if name == "identity":
        return np.ones_like(z), 1j * np.ones_like(z)
    if name == "saturable":
        a, b = z.real, z.imag
        D = 1.0 + (a * a + b * b) / I_SAT
        dfa = (D - z * (2 * a / I_SAT)) / (D * D)
        dfb = (1j * D - z * (2 * b / I_SAT)) / (D * D)
        return dfa, dfb
    raise ValueError(f"unknown nonlinearity {name!r}")
