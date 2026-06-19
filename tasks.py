"""Tasks + losses. Losses return floats (real intensities/amplitudes only)."""
import numpy as np
import mesh


def mse_loss(out, target):
    """Mean squared error between two real arrays of equal shape.

    Rejects complex inputs with a ``ValueError`` rather than silently truncating
    the imaginary part: this loss is for real readouts (intensities / amplitudes)
    and a complex argument almost always signals a caller bug (e.g. passing a
    raw field where an intensity was expected).
    """
    if np.iscomplexobj(out) or np.iscomplexobj(target):
        raise ValueError(
            "mse_loss expects real arrays; got complex input "
            "(intensities/amplitudes are real -- did you mean |E|^2?)")
    out = np.asarray(out, dtype=float)
    target = np.asarray(target, dtype=float)
    return float(np.mean((out - target) ** 2))


def network_from_unitary(U):
    """Wrap a unitary U in a 1-block identity-nonlinearity Network via raw_matrix."""
    N = U.shape[0]
    b = mesh.Block(thetas=np.zeros(mesh.n_mzi(N)), phis=np.zeros(mesh.n_mzi(N)),
                   out_phases=np.zeros(N), sigma=np.ones(N),
                   nonlin="identity", use_sigma=False, raw_matrix=np.array(U, dtype=complex))
    return mesh.Network(N=N, blocks=[b], in_ports=np.arange(N), out_ports=np.arange(N))


def unitary_fit_task(N, rng):
    """Return a task dict for fitting a Haar-random N×N unitary target."""
    Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Q, R = np.linalg.qr(Z)
    U_target = Q @ np.diag(np.exp(1j * np.angle(np.diag(R))))
    x = np.eye(N, dtype=complex)
    field_target = U_target @ x

    def loss(network):
        out, _ = mesh.forward(network, x)
        return float(np.mean(np.abs(out - field_target) ** 2))

    return {"x": x, "U_target": U_target, "field_target": field_target,
            "out_ports": np.arange(N), "kind": "field", "loss": loss}


def regression_task(N, rng, P):
    """Return a task dict for fitting a random complex linear map on P probe columns."""
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    A = A / np.linalg.norm(A)
    x = rng.normal(size=(N, P)) + 1j * rng.normal(size=(N, P))
    field_target = A @ x

    def loss(network):
        out, _ = mesh.forward(network, x)
        return float(np.mean(np.abs(out - field_target) ** 2))

    return {"x": x, "A": A, "field_target": field_target,
            "out_ports": np.arange(N), "kind": "field", "loss": loss}


def _bits(n_bits):
    """Return all 2^n_bits binary vectors as a float array of shape (2^n_bits, n_bits)."""
    import itertools
    return np.array(list(itertools.product([0, 1], repeat=n_bits)), dtype=float)


def parity_task(N, n_bits, rng):
    """Return a task dict for the parity (XOR) classification problem.

    Encodes all 2^n_bits binary patterns into the first n_bits input ports
    using +/-1 amplitude encoding. The target for output-port-0 intensity is
    the parity bit (sum of bits mod 2). Loss is MSE on intensities; accuracy
    is fraction of patterns where ``I > 0.5`` matches the parity label.

    Parameters
    ----------
    N : int
        Number of mesh ports (must be >= n_bits).
    n_bits : int
        Number of input bits; number of patterns = 2^n_bits.
    rng : numpy.random.Generator
        Random generator (unused here but kept for API uniformity).

    Returns
    -------
    dict with keys: x, target, out_ports, kind, loss, accuracy.
    """
    B = _bits(n_bits)                          # (2^n_bits, n_bits)
    P = B.shape[0]
    x = np.zeros((N, P), dtype=complex)
    x[:n_bits, :] = (2 * B.T - 1)             # +/-1 amplitude encoding
    target = (B.sum(axis=1) % 2).astype(float)  # parity bit per pattern
    out_ports = np.array([0])

    def loss(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)[0, :]
        return float(np.mean((I - target) ** 2))

    def accuracy(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)[0, :]
        return float(np.mean((I > 0.5) == (target > 0.5)))

    return {"x": x, "target": target, "out_ports": out_ports,
            "kind": "intensity", "loss": loss, "accuracy": accuracy}


def multiclass_task(N, n_classes, rng, P):
    """Return a task dict for Gaussian-blob multiclass classification.

    Generates P random samples from n_classes Gaussian clusters; the first
    two input ports carry the 2-D coordinates, remaining ports are zero.
    One output port per class; target is one-hot. Loss is MSE on intensities;
    accuracy is fraction of samples where argmax of output intensities equals
    the true label.

    Parameters
    ----------
    N : int
        Number of mesh ports (must be >= n_classes).
    n_classes : int
        Number of Gaussian clusters / output ports.
    rng : numpy.random.Generator
        Random generator for cluster centers and sample generation.
    P : int
        Number of samples.

    Returns
    -------
    dict with keys: x, labels, onehot, out_ports, kind, loss, accuracy.
    """
    centers = rng.normal(size=(n_classes, 2)) * 3.0
    labels = rng.integers(0, n_classes, size=P)
    pts = centers[labels] + rng.normal(size=(P, 2))
    x = np.zeros((N, P), dtype=complex)
    x[0, :] = pts[:, 0]
    x[1, :] = pts[:, 1]
    out_ports = np.arange(n_classes)
    onehot = np.zeros((n_classes, P))
    onehot[labels, np.arange(P)] = 1.0

    def loss(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)
        return float(np.mean((I - onehot) ** 2))

    def accuracy(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)
        return float(np.mean(I.argmax(axis=0) == labels))

    return {"x": x, "labels": labels, "onehot": onehot, "target": onehot,
            "out_ports": out_ports,
            "kind": "intensity", "loss": loss, "accuracy": accuracy}
