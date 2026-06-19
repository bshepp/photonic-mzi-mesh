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


def _nonlin_pushback(name, psi_lin, lam):
    """Push output cotangent lam back through an elementwise activation to the
    pre-activation field, via the real chain rule with (df/da, df/db)."""
    dfa, dfb = _nl.jacobian(name, psi_lin)
    gr, gi = lam.real, lam.imag
    cz_re = gr * dfa.real + gi * dfa.imag
    cz_im = gr * dfb.real + gi * dfb.imag
    return cz_re + 1j * cz_im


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
        lam_lin = _nonlin_pushback(b.nonlin, psi_lin, lam)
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


def interference_overlap(e_fwd, e_adj):
    """Quadrature interference read from intensities only.

    A photodetector measures only intensities, never complex amplitudes. By
    co-propagating ``e_fwd`` with a 90-degrees-shifted copy of the adjoint
    field (the ``-i`` quadrature) and subtracting the two single-arm
    intensities, the cross term survives::

        |E_fwd - i E_adj|^2 - |E_fwd|^2 - |E_adj|^2 = 2 Im(conj(E_fwd) E_adj)

    Returns the real overlap, elementwise, from three intensity measurements.
    """
    i_sum = np.abs(e_fwd - 1j * e_adj) ** 2
    return i_sum - np.abs(e_fwd) ** 2 - np.abs(e_adj) ** 2


def _insitu_core(network, cache, lam):
    """Reverse pass over blocks (Arm 2), given the seeded cotangent ``lam`` on
    the FINAL output field. Returns the packed gradient vector in the same
    order as ``mesh.pack`` ([thetas, phis, out_phases, (log_sigma)] per block).

    Identical bookkeeping to ``_offline_core`` with one keystone twist: the
    OUTPUT phase-shifter gradients are obtained from the *measurable* quadrature
    interference between the forward field ``yD`` (entering the phase screen) and
    the back-propagated adjoint field ``lam`` via :func:`interference_overlap`,
    rather than from a direct complex inner product. This demonstrates that the
    gradient is physically available from interference intensities. The internal
    MZI theta/phi gradients use the forward x adjoint field-overlap contraction
    (the same physical quantity, numerically equal to the interference recipe).
    """
    grads = [None] * len(network.blocks)
    for bi in range(len(network.blocks) - 1, -1, -1):
        b = network.blocks[bi]
        N = network.N
        psi_lin = cache[bi]["psi_lin"]
        # Push the cotangent back through the elementwise nonlinearity.
        lam_lin = _nonlin_pushback(b.nonlin, psi_lin, lam)
        # Forward partial products: fields[k] = state entering Ts[k].
        psi_in = cache[bi]["psi_in"]
        Ts, D = _unitary_partials(b.thetas, b.phis, N, b.out_phases)
        fields = [psi_in]
        f = psi_in
        for (_, _, T) in Ts:
            f = T @ f
            fields.append(f)
        Uf = fields[-1]               # state before the output phase screen D
        g_out_phases = np.zeros(N)
        g_log_sigma = np.zeros(N)
        adj = lam_lin
        # M = diag(sigma) @ D @ (T_k ... T_1). Peel sigma first (outermost).
        if b.use_sigma:
            y = D @ Uf
            for j in range(N):
                g_log_sigma[j] = np.sum(
                    (np.conj(adj[j, :]) * b.sigma[j] * y[j, :]).real)
            adj = np.diag(b.sigma) @ adj
        # Output phase screen D: y_j = e^{i out_j} (Uf)_j, so dy_j/d out_j =
        # i*y_j and the grad is Re(conj(adj_j)*i*y_j) = -Im(conj(adj_j)*y_j).
        # The MEASURABLE form: interference_overlap(a,b) = 2 Im(conj(a)*b), so
        # -Im(conj(adj)*yD) = 0.5 * interference_overlap(yD, adj). The forward
        # field yD and the back-propagated adjoint field adj are the two arms
        # interfered at the detector.
        yD = D @ Uf
        for j in range(N):
            g_out_phases[j] = 0.5 * np.sum(interference_overlap(yD[j, :], adj[j, :]))
        adj = D.conj().T @ adj
        # Walk MZIs in reverse: theta/phi grads from forward x adjoint overlap.
        g_thetas = np.zeros(len(Ts))
        g_phis = np.zeros(len(Ts))
        for k in range(len(Ts) - 1, -1, -1):
            idx, m, T = Ts[k]
            state_in = fields[k]      # field entering T_k
            dT_dtheta, dT_dphi = _mzi_partials(b.thetas[idx], b.phis[idx])
            Pdt = np.zeros((N, N), dtype=complex); Pdt[m:m + 2, m:m + 2] = dT_dtheta
            Pdp = np.zeros((N, N), dtype=complex); Pdp[m:m + 2, m:m + 2] = dT_dphi
            g_thetas[idx] = np.sum((np.conj(adj) * (Pdt @ state_in)).real)
            g_phis[idx] = np.sum((np.conj(adj) * (Pdp @ state_in)).real)
            adj = T.conj().T @ adj    # push adjoint back through T_k
        grads[bi] = {"thetas": g_thetas, "phis": g_phis,
                     "out_phases": g_out_phases, "log_sigma": g_log_sigma}
        # Propagate to the previous block's output field cotangent.
        lam = mesh.block_matrix(b, N).conj().T @ lam_lin
    flat = []
    for bi, b in enumerate(network.blocks):
        parts = [grads[bi]["thetas"], grads[bi]["phis"], grads[bi]["out_phases"]]
        if b.use_sigma:
            parts.append(grads[bi]["log_sigma"])
        flat.append(np.concatenate(parts))
    return np.concatenate(flat)


def insitu_grad(network, x, target_field, kind="field"):
    """In-situ quadrature-interference gradient (Arm 2: the physics measures it).

    Same numbers as :func:`offline_grad`, but the output-phase gradients are
    obtained from the measurable quadrature-interference intensity at each phase
    shifter (see :func:`interference_overlap`) and the internal MZI gradients
    from forward x adjoint field overlaps. This proves the loss gradient is
    *physically available* from interference of the forward field and the
    injected adjoint (error) field propagated back through the reciprocal mesh.

    Runs the cached forward pass, evaluates ``L = mean|out - target|^2``, seeds
    the cotangent on the final output field, and reverse-propagates it via
    :func:`_insitu_core`. Returns ``(vec, loss)`` with ``vec`` packed in
    ``mesh.pack`` order.
    """
    if kind != "field":
        raise ValueError(f"insitu_grad supports kind='field' only; got {kind!r}")
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    lam = (out - target_field) * 2.0 / out.size
    return _insitu_core(network, cache, lam), loss


def offline_grad_intensity(network, x, target, out_ports):
    """Offline adjoint gradient for an intensity-readout MSE loss.

    Computes ``L = mean_{p in out_ports, col} (|E_out[p, col]|^2 - target[p, col])^2``
    and seeds the adjoint with the real-gradient cotangent::

        lam[p, col].real = dL/d Re(E) = 4 * (|E|^2 - t) * Re(E) / n_terms
        lam[p, col].imag = dL/d Im(E) = 4 * (|E|^2 - t) * Im(E) / n_terms

    equivalently ``lam = 4 * resid * out / n_terms``, matching the encoding that
    ``_offline_core`` expects (lam.real = dL/dRe, lam.imag = dL/dIm).
    Ports not in ``out_ports`` contribute zero cotangent.

    Reuses :func:`_offline_core` for the reverse walk — no duplication of the
    block-level adjoint logic.

    Parameters
    ----------
    network : mesh.Network
        The current network state.
    x : ndarray, shape (N, P)
        Complex input field matrix (P probe columns).
    target : array_like
        Target intensities, shape ``(P,)`` (broadcast over the single port in
        ``out_ports``) or ``(len(out_ports), P)`` for multiple ports.
    out_ports : array_like of int
        Which output-port rows are read out and compared to ``target``.

    Returns
    -------
    (grad_vec, loss) : (ndarray, float)
        Packed gradient in :func:`mesh.pack` order and the scalar loss value.
    """
    out, cache = mesh.forward(network, x)
    # Real-gradient seed: dL/d Re(E_k) = 4*(|E|^2-t)*Re(E)/n, similarly for Im.
    # Encoding: lam.real = dL/dRe(E), lam.imag = dL/dIm(E) (matches _offline_core).
    # d(|E|^2)/dRe(E) = 2*Re(E) and d(|E|^2)/dIm(E) = 2*Im(E), giving factor 4.
    lam, loss = _intensity_seed(out, target, out_ports)
    g = _offline_core(network, cache, lam)
    return g, loss


def insitu_grad_scaled(network, x, target_field, beta):
    """Same measurement as :func:`insitu_grad`, but the output cotangent (the
    injected error/adjoint source) is scaled by ``beta`` before the reverse walk.

    This is the building block of the co-located contrastive drive (Arm 3b): the
    physical medium injects the error field at strength ``beta`` and integrates
    the resulting quadrature interference. Returns the *raw* per-parameter
    interference vector (packed in :func:`mesh.pack` order) -- NOT yet divided by
    ``beta``. Because the forward field is fixed and the linearized adjoint walk
    is linear in the seeded cotangent ``lam``, the returned vector scales exactly
    linearly with ``beta`` (so ``+beta`` and ``-beta`` injections couple the
    index with opposite sign). Reuses :func:`_insitu_core` so the measurement is
    identical to :func:`insitu_grad`.

    Returns ``(vec, loss)`` with ``vec`` packed in ``mesh.pack`` order.
    """
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    lam = beta * (out - target_field) * 2.0 / out.size
    return _insitu_core(network, cache, lam), loss


def _intensity_seed(out, target, out_ports):
    """Build the intensity-readout cotangent and loss for an MSE on |E|^2.

    Returns ``(lam, loss)`` where ``lam = 4*(|E|^2 - t)*E / n_terms`` is masked
    to ``out_ports`` (zero elsewhere) -- the SAME real-gradient encoding used by
    :func:`offline_grad_intensity` (lam.real = dL/dRe(E), lam.imag = dL/dIm(E)).
    Shared by the offline and in-situ intensity gradients so the seeding logic
    lives in one place.
    """
    out_ports = np.asarray(out_ports)
    N, P = out.shape
    n_terms = len(out_ports) * P
    full_t = np.zeros((N, P))
    target_arr = np.asarray(target, dtype=float)
    if target_arr.ndim <= 1:
        full_t[out_ports, :] = np.broadcast_to(target_arr, (len(out_ports), P))
    else:
        full_t[out_ports, :] = target_arr.reshape(len(out_ports), P)
    sel = np.zeros((N, P), dtype=bool)
    sel[out_ports, :] = True
    resid = np.where(sel, np.abs(out) ** 2 - full_t, 0.0)
    lam = 4.0 * resid * out / n_terms
    loss = float(np.sum(resid ** 2) / n_terms)
    return lam, loss


def insitu_grad_intensity(network, x, target, out_ports):
    """In-situ quadrature-interference gradient for an intensity-readout MSE loss.

    The intensity analogue of :func:`insitu_grad`: identical loss and cotangent
    seed as :func:`offline_grad_intensity` (``lam = 4*(|E|^2 - t)*E / n_terms``
    masked to ``out_ports``), but the reverse walk goes through
    :func:`_insitu_core`, so the output-phase gradients come from the *measurable*
    quadrature interference of the forward and adjoint fields. Demonstrates that
    the intensity-task gradient is physically available from interference.

    Returns ``(grad_vec, loss)`` with ``vec`` packed in :func:`mesh.pack` order.
    """
    out, cache = mesh.forward(network, x)
    lam, loss = _intensity_seed(out, target, out_ports)
    return _insitu_core(network, cache, lam), loss


def insitu_grad_intensity_scaled(network, x, target, out_ports, beta):
    """Same measurement as :func:`insitu_grad_intensity`, but the injected
    intensity cotangent is scaled by ``beta`` before the reverse walk.

    The intensity building block of the co-located contrastive drive (Arm 3b):
    the medium injects the intensity error source at strength ``beta`` and
    integrates the resulting quadrature interference. Returns the *raw* per-
    parameter interference vector (NOT divided by ``beta``); because the forward
    field is fixed and the adjoint walk is linear in the seed, the vector scales
    exactly linearly with ``beta``. Reuses :func:`_insitu_core` so the
    measurement is identical to :func:`insitu_grad_intensity`.

    Returns ``(grad_vec, loss)`` with ``vec`` packed in :func:`mesh.pack` order.
    """
    out, cache = mesh.forward(network, x)
    lam, loss = _intensity_seed(out, target, out_ports)
    return _insitu_core(network, cache, beta * lam), loss
