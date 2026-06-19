"""Gradients. finite_diff_grad is the ground truth; offline_grad (adjoint) and
insitu_grad (quadrature interference) are validated against it."""
import numpy as np
import mesh
import nonlinearity as _nl


def finite_diff_grad(network, loss_fn, h=1e-6):
    """Finite-difference gradient wrt packed parameters (central differences)."""
    vec, meta = mesh.pack(network)
    g = np.zeros_like(vec)
    for i in range(vec.size):
        vp = vec.copy(); vp[i] += h
        vm = vec.copy(); vm[i] -= h
        lp = loss_fn(mesh.unpack(vp, meta))
        lm = loss_fn(mesh.unpack(vm, meta))
        g[i] = (lp - lm) / (2 * h)
    return g


def _mzi_layout(N):
    """Yield (idx, m) pairs in build order so the reverse pass can mirror it."""
    layout, idx = [], 0
    for layer in range(N):
        start = 0 if layer % 2 == 0 else 1
        for m in range(start, N - 1, 2):
            layout.append((idx, m)); idx += 1
    return layout


def _unitary_partials(thetas, phis, N, out_phases):
    """Return the list of (idx, m, T) matrices (in build order) and the
    output phase screen diagonal D = diag(exp(i*out_phases))."""
    Ts = []
    for (idx, m) in _mzi_layout(N):
        T = np.eye(N, dtype=complex)
        T[m:m + 2, m:m + 2] = mesh.mzi(thetas[idx], phis[idx])
        Ts.append((idx, m, T))
    D = np.diag(np.exp(1j * np.asarray(out_phases, dtype=float)))
    return Ts, D


def _mzi_partials(theta, phi):
    """Analytic d(mzi)/dtheta and d(mzi)/dphi for mzi = _BS @ ps_int(theta)
    @ _BS @ ps_ext(phi); ps_int/ps_ext put exp(i*phase) on mode 0 only."""
    bs = mesh._BS
    dps_int = np.array([[1j * np.exp(1j * theta), 0], [0, 0]], dtype=complex)
    ps_int = np.array([[np.exp(1j * theta), 0], [0, 1]], dtype=complex)
    dps_ext = np.array([[1j * np.exp(1j * phi), 0], [0, 0]], dtype=complex)
    ps_ext = np.array([[np.exp(1j * phi), 0], [0, 1]], dtype=complex)
    dtheta = bs @ dps_int @ bs @ ps_ext
    dphi = bs @ ps_int @ bs @ dps_ext
    return dtheta, dphi


def _block_param_grads(block, psi_in, lam_out_lin):
    """Accumulate dL/dparams for one block from the forward field psi_in
    entering the block and the adjoint field lam_out_lin defined just AFTER
    the block's linear map M (and before the nonlinearity).

    lam carries the real-pairing cotangent (lam.real = dL/dRe(y),
    lam.imag = dL/dIm(y)); each real parameter p gives
    dL/dp = sum Re(conj(lam) * (dy/dp)).
    """
    N = psi_in.shape[0]
    Ts, D = _unitary_partials(block.thetas, block.phis, N, block.out_phases)
    # Forward partial products: fields[k] = state entering Ts[k].
    fields = [psi_in]
    f = psi_in
    for (_, _, T) in Ts:
        f = T @ f
        fields.append(f)
    Uf = fields[-1]                 # state before the output phase screen D
    g_out_phases = np.zeros(N)
    g_log_sigma = np.zeros(N)
    lam = lam_out_lin
    # M = diag(sigma) @ D @ (T_k ... T_1). Peel sigma first (it sits outermost).
    if block.use_sigma:
        # y_out_j = sigma_j * (D @ Uf)_j; d/d log_sigma_j = sigma_j * (D@Uf)_j.
        y = D @ Uf
        for j in range(N):
            g_log_sigma[j] = np.sum(
                (np.conj(lam[j, :]) * block.sigma[j] * y[j, :]).real)
        lam = np.diag(block.sigma) @ lam     # push adjoint through sigma
    # output phase screen D: y_j = e^{i*out_j} (Uf)_j; d/d out_j brings i.
    yD = D @ Uf
    for j in range(N):
        g_out_phases[j] = np.sum((np.conj(lam[j, :]) * 1j * yD[j, :]).real)
    lam = D.conj().T @ lam            # push adjoint through D
    # Walk MZIs in reverse, accumulating theta/phi grads.
    g_thetas = np.zeros(len(Ts)); g_phis = np.zeros(len(Ts))
    for k in range(len(Ts) - 1, -1, -1):
        idx, m, T = Ts[k]
        state_in = fields[k]          # field entering T_k
        dT_dtheta, dT_dphi = _mzi_partials(block.thetas[idx], block.phis[idx])
        # The embedded partial is zero OUTSIDE the 2x2 block (only the modes
        # touched by this MZI depend on its theta/phi); the rest is constant.
        Pdt = np.zeros((N, N), dtype=complex); Pdt[m:m + 2, m:m + 2] = dT_dtheta
        Pdp = np.zeros((N, N), dtype=complex); Pdp[m:m + 2, m:m + 2] = dT_dphi
        g_thetas[idx] = np.sum((np.conj(lam) * (Pdt @ state_in)).real)
        g_phis[idx] = np.sum((np.conj(lam) * (Pdp @ state_in)).real)
        lam = T.conj().T @ lam        # push adjoint back through T_k
    return {"thetas": g_thetas, "phis": g_phis,
            "out_phases": g_out_phases, "log_sigma": g_log_sigma}


def b_input_cotangent(block, psi_in, lam_lin):
    """Cotangent wrt the block input field = M^H lam_lin (real-pairing form)."""
    N = psi_in.shape[0]
    M = mesh.block_matrix(block, N)
    return M.conj().T @ lam_lin


def _offline_core(network, cache, lam):
    """Reverse pass over blocks, given the seeded cotangent ``lam`` on the
    FINAL output field. Returns the packed gradient vector in the same order
    as ``mesh.pack`` ([thetas, phis, out_phases, (log_sigma)] per block).

    For each block (last to first): push lam through the nonlinearity Jacobian
    to get the linear-output cotangent ``lam_lin``, accumulate the per-block
    parameter grads via ``_block_param_grads``, then propagate to the previous
    block's output field via ``b_input_cotangent``. Factored out of
    ``offline_grad`` so Task 13 (intensity losses) can reuse the loop.
    """
    grads = [None] * len(network.blocks)
    for bi in range(len(network.blocks) - 1, -1, -1):
        b = network.blocks[bi]
        psi_lin = cache[bi]["psi_lin"]
        # Push the cotangent back through the elementwise nonlinearity.
        # jacobian returns (df/da, df/db) for z = a + i b; with lam carrying
        # (dL/dRe f, dL/dIm f) the cotangent wrt z is the real chain rule:
        dfa, dfb = _nl.jacobian(b.nonlin, psi_lin)
        gr, gi = lam.real, lam.imag
        cz_re = gr * dfa.real + gi * dfa.imag
        cz_im = gr * dfb.real + gi * dfb.imag
        lam_lin = cz_re + 1j * cz_im
        grads[bi] = _block_param_grads(b, cache[bi]["psi_in"], lam_lin)
        # Propagate to the previous block's output field cotangent.
        lam = b_input_cotangent(b, cache[bi]["psi_in"], lam_lin)
    flat = []
    for bi, b in enumerate(network.blocks):
        parts = [grads[bi]["thetas"], grads[bi]["phis"], grads[bi]["out_phases"]]
        if b.use_sigma:
            parts.append(grads[bi]["log_sigma"])
        flat.append(np.concatenate(parts))
    return np.concatenate(flat)


def offline_grad(network, x, target_field, kind="field"):
    """Offline complex adjoint gradient (Arm 1: the CPU computes the update).

    Runs the cached forward pass, evaluates the field MSE loss
    ``L = mean|out - target|^2``, seeds the complex cotangent on the final
    output field, and reverse-propagates it through the cached blocks via
    ``_offline_core`` to obtain ``dL/dparams`` packed in ``mesh.pack`` order.

    Returns ``(vec, loss)`` where ``vec`` is the packed gradient vector.
    """
    if kind != "field":
        raise ValueError(f"offline_grad supports kind='field' only; got {kind!r}")
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    # Seed adjoint at output field: lam.real = dL/dRe(out), lam.imag = dL/dIm(out)
    # for L = mean|out - target|^2.
    lam = (out - target_field) * 2.0 / out.size
    return _offline_core(network, cache, lam), loss
