"""Tasks + losses. Losses return floats; loss_grad_wrt_field returns the
complex cotangent that seeds the adjoint backward pass."""
import numpy as np
import mesh


def mse_loss(out, target):
    """Mean squared error between two real arrays of equal shape."""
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


def loss_grad_wrt_field(out_field, target_field, kind):
    """Cotangent dL/dE* for L = mean |E - target|^2 (field) seeding the adjoint."""
    n = out_field.size
    if kind == "field":
        return (out_field - target_field) / n * 2.0
    raise ValueError(f"unsupported kind {kind!r} in L1")
