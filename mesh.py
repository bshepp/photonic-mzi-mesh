"""Coherent MZI mesh: Clements rectangular parameterization (forward direction).

A 2x2 MZI is built from two 50:50 beamsplitters and two phase shifters
(internal theta, external phi). build_unitary places MZIs on a rectangular
mesh of N modes and depth N, followed by an output phase screen, giving a
universal U(N) parameterization (Clements et al., Optica 2016).
"""
import numpy as np

_BS = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0j], [1.0j, 1.0]], dtype=complex)


def mzi(theta, phi):
    """2x2 MZI transfer matrix _BS @ ps_int(theta) @ _BS @ ps_ext(phi): external phase phi on input mode 0, then a 50:50 beamsplitter, internal phase theta on mode 0, then a 50:50 beamsplitter. Unitary."""
    ps_int = np.array([[np.exp(1j * theta), 0.0], [0.0, 1.0]], dtype=complex)
    ps_ext = np.array([[np.exp(1j * phi), 0.0], [0.0, 1.0]], dtype=complex)
    return _BS @ ps_int @ _BS @ ps_ext


def n_mzi(N):
    """Number of MZIs in one N-mode Clements rectangular block: N*(N-1)//2."""
    return N * (N - 1) // 2


def build_unitary(thetas, phis, N, out_phases=None):
    """Compose the Clements rectangular mesh (alternating even/odd layer offsets) into an NxN unitary, then apply the optional output phase screen diag(exp(i*out_phases))."""
    thetas = np.asarray(thetas, dtype=float)
    phis = np.asarray(phis, dtype=float)
    k = n_mzi(N)
    if thetas.shape[0] != k or phis.shape[0] != k:
        raise ValueError(f"build_unitary: expected {k} thetas and phis for N={N}, got {thetas.shape[0]} and {phis.shape[0]}")
    U = np.eye(N, dtype=complex)
    idx = 0
    for layer in range(N):
        start = 0 if layer % 2 == 0 else 1
        for m in range(start, N - 1, 2):
            T = np.eye(N, dtype=complex)
            T[m:m + 2, m:m + 2] = mzi(thetas[idx], phis[idx])
            U = T @ U
            idx += 1
    if out_phases is not None:
        U = np.diag(np.exp(1j * np.asarray(out_phases, dtype=float))) @ U
    return U
