"""Coherent MZI mesh: Clements rectangular parameterization (forward direction).

A 2x2 MZI is built from two 50:50 beamsplitters and two phase shifters
(internal theta, external phi). build_unitary places MZIs on a rectangular
mesh of N modes and depth N, followed by an output phase screen, giving a
universal U(N) parameterization (Clements et al., Optica 2016).
"""
import numpy as np
from dataclasses import dataclass
import nonlinearity as _nl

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


@dataclass
class Block:
    """A single photonic block: MZI array + output phases + attenuator + nonlinearity name."""
    thetas: np.ndarray
    phis: np.ndarray
    out_phases: np.ndarray
    sigma: np.ndarray
    nonlin: str
    use_sigma: bool
    raw_matrix: object = None


@dataclass
class Network:
    """A photonic mesh network: N modes, list of Blocks, input/output port indices."""
    N: int
    blocks: list
    in_ports: np.ndarray
    out_ports: np.ndarray


def make_network(N, n_blocks, nonlin, rng, use_sigma=False):
    """Construct a Network with n_blocks random blocks, each with N modes."""
    blocks = []
    for _ in range(n_blocks):
        k = n_mzi(N)
        blocks.append(Block(
            thetas=rng.uniform(0, 2 * np.pi, k),
            phis=rng.uniform(0, 2 * np.pi, k),
            out_phases=rng.uniform(0, 2 * np.pi, N),
            sigma=np.ones(N),
            nonlin=nonlin,
            use_sigma=use_sigma,
        ))
    return Network(N=N, blocks=blocks,
                   in_ports=np.arange(N), out_ports=np.arange(N))


def block_matrix(block, N):
    """Compute the linear transfer matrix of a block: diag(sigma) @ build_unitary(...) when use_sigma=True, else just unitary."""
    if getattr(block, "raw_matrix", None) is not None:
        return block.raw_matrix
    U = build_unitary(block.thetas, block.phis, N, out_phases=block.out_phases)
    if block.use_sigma:
        U = np.diag(block.sigma) @ U
    return U


def pack(network):
    """Pack a Network into a flat vector and metadata dict. Vector order: [thetas, phis, out_phases, (log_sigma)] per block."""
    vecs, meta = [], {"N": network.N, "blocks": []}
    for b in network.blocks:
        parts = [b.thetas, b.phis, b.out_phases]
        bmeta = {"k": len(b.thetas), "N": network.N,
                 "nonlin": b.nonlin, "use_sigma": b.use_sigma}
        if b.use_sigma:
            if np.any(b.sigma <= 0):
                raise ValueError("pack: sigma must be strictly positive (log-space parameterization)")
            parts.append(np.log(b.sigma))
        vecs.append(np.concatenate(parts))
        meta["blocks"].append(bmeta)
    meta["in_ports"] = network.in_ports
    meta["out_ports"] = network.out_ports
    return np.concatenate(vecs), meta


def unpack(vec, meta):
    """Unpack a flat vector and metadata dict back into a Network, reconstructing sigma from log if use_sigma=True."""
    blocks, off = [], 0
    for bmeta in meta["blocks"]:
        k, N = bmeta["k"], bmeta["N"]
        thetas = vec[off:off + k]; off += k
        phis = vec[off:off + k]; off += k
        out_phases = vec[off:off + N]; off += N
        if bmeta["use_sigma"]:
            sigma = np.exp(vec[off:off + N]); off += N
        else:
            sigma = np.ones(N)
        blocks.append(Block(thetas=thetas.copy(), phis=phis.copy(),
                            out_phases=out_phases.copy(), sigma=sigma,
                            nonlin=bmeta["nonlin"], use_sigma=bmeta["use_sigma"]))
    return Network(N=meta["N"], blocks=blocks,
                   in_ports=meta["in_ports"], out_ports=meta["out_ports"])


def forward(network, x):
    """Forward pass through network blocks with cached per-block fields for adjoint."""
    field = np.asarray(x, dtype=complex)
    if field.ndim == 1:
        field = field[:, None]
    cache = []
    for b in network.blocks:
        M = block_matrix(b, network.N)
        psi_in = field
        psi_lin = M @ psi_in
        field = _nl.apply(b.nonlin, psi_lin)
        cache.append({"psi_in": psi_in, "psi_lin": psi_lin, "M": M})
    return field, cache


def read_intensities(field, out_ports):
    """Intensity readout at specified output ports: |field[out_ports]|^2."""
    return np.abs(field[out_ports, :]) ** 2
