"""The three training arms. All share the forward pass + provenance audit; they
differ only in WHO computes the gradient and WHO writes the parameter update.

- :func:`train_offline` -- Arm 1: the CPU computes the adjoint gradient and the
  CPU writes the (electronic) update. Audit ``(cpu, electronic)``.
- :func:`train_insitu_adjoint` -- Arm 2: the physics measures the gradient via
  quadrature interference, but the CPU still writes the (electronic) update.
  Audit ``(optical, electronic)``.
- :func:`train_colocated_medium` -- Arm 3: the optically measured contrastive
  drive feeds a self-adapting physical medium that integrates the update through
  its index; the network phases are read back from ``Medium.phase()``. Audit
  ``(optical, physical-medium)``. With ``naive=True`` it runs the unsupervised
  control (Arm 3a) that has no task/error signal.
"""
import numpy as np
import mesh
import adjoint
import medium as medium_mod


def _grad_fn(task):
    """Return ``net -> (grad_vec, loss)`` using the OFFLINE adjoint gradient,
    dispatched on the task readout kind (field vs intensity)."""
    if task["kind"] == "field":
        return lambda net: adjoint.offline_grad(
            net, task["x"], task["field_target"], "field")
    return lambda net: adjoint.offline_grad_intensity(
        net, task["x"], task["target"], task["out_ports"])


def _insitu_fn(task):
    """Return ``net -> (grad_vec, loss)`` using the IN-SITU (measurable
    quadrature-interference) gradient, dispatched on the task readout kind."""
    if task["kind"] == "field":
        return lambda net: adjoint.insitu_grad(
            net, task["x"], task["field_target"], "field")
    return lambda net: adjoint.insitu_grad_intensity(
        net, task["x"], task["target"], task["out_ports"])


def _loss(task, network):
    """Evaluate the task loss on ``network`` (the task owns its loss closure)."""
    return float(task["loss"](network))


def _contrastive_readings(network, task, beta):
    """Return the two raw in-situ interference READINGS ``(g_plus, g_minus)`` at
    ``+beta`` and ``-beta`` for the current ``network``, dispatched on task kind.

    These are the two locally-measurable quadrature-interference vectors (packed
    in :func:`mesh.pack` order). Crucially this helper does NOT subtract them: the
    medium nets the contrastive difference physically via two opposite-coupling
    integration steps in :func:`train_colocated_medium` (spec §3 commitment 2 —
    "physical subtraction"). Forming ``g_plus - g_minus`` here would be a CPU
    write and would collapse the verdict from PASS to BOUNDARY.
    """
    kind = task["kind"]
    if kind == "field":
        g_plus, _ = adjoint.insitu_grad_scaled(
            network, task["x"], task["field_target"], beta=+beta)
        g_minus, _ = adjoint.insitu_grad_scaled(
            network, task["x"], task["field_target"], beta=-beta)
    elif kind == "intensity":
        g_plus, _ = adjoint.insitu_grad_intensity_scaled(
            network, task["x"], task["target"], task["out_ports"], beta=+beta)
        g_minus, _ = adjoint.insitu_grad_intensity_scaled(
            network, task["x"], task["target"], task["out_ports"], beta=-beta)
    else:
        raise ValueError(f"_contrastive_readings: unknown task kind {kind!r}")
    return g_plus, g_minus


def _finalize(task, network, curve):
    """Assemble the standard return dict, computing accuracy if the task has it."""
    acc = float(task["accuracy"](network)) if "accuracy" in task else None
    return {"loss_curve": curve, "final_loss": curve[-1], "final_accuracy": acc}


def train_offline(network, task, epochs, eta, audit):
    """Arm 1: CPU-computed adjoint gradient, CPU-written update.

    Each epoch: compute the offline adjoint gradient and loss, take a gradient-
    descent step on the packed parameter vector, and record one ``(cpu,
    electronic)`` provenance entry (one per parameter written). After the loop
    the network's blocks are set from the trained vector.

    Returns ``{"loss_curve", "final_loss", "final_accuracy"}``.
    """
    gfn = _grad_fn(task)
    vec, meta = mesh.pack(network)
    curve = []
    for _ in range(epochs):
        g, loss = gfn(mesh.unpack(vec, meta))
        vec = vec - eta * g
        audit.record("cpu", "electronic", n_updates=g.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(vec, meta).blocks
    return _finalize(task, network, curve)


def train_insitu_adjoint(network, task, epochs, eta, beta, audit):
    """Arm 2: optically measured gradient, CPU-written update.

    Identical to :func:`train_offline` except the gradient is the in-situ
    measurable quadrature-interference gradient (the physics measures it), while
    the CPU still writes the electronic update. Records ``(optical, electronic)``.
    ``beta`` is accepted for API uniformity with Arm 3 (unused here: the in-situ
    recipe needs no contrastive nudge).

    Returns ``{"loss_curve", "final_loss", "final_accuracy"}``.
    """
    ifn = _insitu_fn(task)
    vec, meta = mesh.pack(network)
    curve = []
    for _ in range(epochs):
        g, loss = ifn(mesh.unpack(vec, meta))
        vec = vec - eta * g                      # CPU writes the phase update
        audit.record("optical", "electronic", n_updates=g.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(vec, meta).blocks
    return _finalize(task, network, curve)


def train_colocated_medium(network, task, epochs, eta, beta, audit, rng, naive=False,
                           medium_factory=None, eta_schedule=None):
    """Arm 3: optically measured drive integrated by a physical medium.

    The phases are NOT written by the CPU: the contrastive optical drive feeds a
    medium (default :class:`medium.Medium`), whose index integrates the update
    (``medium.step``) and whose phase is read back into the network each epoch.
    The medium index is seeded from the network's packed phases wrapped into one
    period so it can represent the current unitary (``n0 = vec % (2*pi)``); since
    ``PHASE_PER_INDEX == 1`` the drive (a phase-gradient) is already in index
    units. Records ``(optical, physical-medium)``.

    For the supervised (non-naive) arm the contrastive ``I_nudged - I_free``
    difference is netted **by the medium itself**, not by a CPU subtraction (spec
    §3 commitment 2 — "physical subtraction"): at the CURRENT net we take the two
    locally-measurable interference readings ``g_plus`` (at ``+beta``) and
    ``g_minus`` (at ``-beta``) WITHOUT updating between them, then integrate them
    as TWO separate medium steps with opposite coupling sign::

        med.step(drive = -(eta/(2*beta)) * g_plus  * sat, dt=1.0, rng=rng)
        med.step(drive = +(eta/(2*beta)) * g_minus * sat, dt=1.0, rng=rng)

    so the index physically accumulates ``-(eta/(2*beta)) * (g_plus - g_minus)``
    (the saturation gate ``sat`` is re-evaluated before each step). No
    ``g_plus - g_minus`` vector is ever formed on the CPU; each step records its
    own ``(optical, physical-medium)`` audit entry, giving ``2*epochs`` entries.

    With ``naive=True`` the medium is driven by the unsupervised
    :func:`medium.naive_drive` (Arm 3a control) in a SINGLE step per epoch (no
    contrastive netting, since there is no error signal).

    Parameters
    ----------
    medium_factory : callable or None
        Factory called as ``medium_factory(size=N, n0=vec)`` to construct the
        medium integrator.  Must duck-type the ``Medium`` seam (``phase()``,
        ``saturation_factor()``, ``step(drive, dt, rng)``).  Defaults to
        :class:`medium.Medium`.  Pass ``field_pde.FieldMedium`` to swap in the
        spatially-resolved PDE backend.
    eta_schedule : callable or sequence or None
        Per-epoch learning rate schedule.  When ``None`` (default), the scalar
        ``eta`` is used every epoch — byte-for-byte identical to the previous
        behavior.  When a callable, it is called as ``eta_schedule(ep)`` for
        epoch index ``ep`` and must return a scalar learning rate.  When a
        sequence, ``eta_schedule[ep]`` is used.  Both contrastive steps in a
        supervised epoch use the SAME ``eta_t`` from the schedule; the naive
        branch also uses ``eta_t``.  Scheduling ``eta`` scales the drive
        magnitude only — provenance tags and the two-step structure are
        unchanged.

    Returns ``{"loss_curve", "final_loss", "final_accuracy"}``.
    """
    if any(b.use_sigma for b in network.blocks):
        raise NotImplementedError(
            "train_colocated_medium does not support use_sigma networks "
            "(the medium index models phases only, not log-sigma attenuators)")
    if medium_factory is None:
        medium_factory = medium_mod.Medium
    vec, meta = mesh.pack(network)
    def _eta_at(ep):
        # Backward-compatible: None -> the scalar eta (unchanged behavior).
        if eta_schedule is None:
            return eta
        return eta_schedule(ep) if callable(eta_schedule) else eta_schedule[ep]
    # Seed the index from the current phases wrapped into one period [0, 2*pi).
    med = medium_factory(size=vec.size, n0=(vec % (2.0 * np.pi)))
    curve = []
    for ep in range(epochs):
        eta_t = _eta_at(ep)
        net = mesh.unpack(med.phase(), meta)
        loss = _loss(task, net)
        # PHASE_PER_INDEX == 1, so the phase-gradient drive is already in index
        # units; the saturation gate limits growth near the period boundary.
        if naive:
            # Arm 3a control: unsupervised drive, a single integration step.
            drive = medium_mod.naive_drive(net, task["x"])
            med.step(drive=eta_t * drive * med.saturation_factor(), dt=1.0, rng=rng)
            audit.record("optical", "physical-medium", n_updates=vec.size)
        else:
            # Arm 3b (spec §3 commitment 2): the medium nets the contrastive
            # difference PHYSICALLY via two opposite-coupling integration steps.
            # Both readings are taken at the CURRENT net (no update between them).
            g_plus, g_minus = _contrastive_readings(net, task, beta)
            # Step 1: integrate +beta reading with -coupling.
            med.step(drive=-(eta_t / (2.0 * beta)) * g_plus * med.saturation_factor(),
                     dt=1.0, rng=rng)
            audit.record("optical", "physical-medium", n_updates=vec.size)
            # Step 2: integrate -beta reading with +coupling (saturation gate
            # re-evaluated against the index updated by step 1).
            med.step(drive=+(eta_t / (2.0 * beta)) * g_minus * med.saturation_factor(),
                     dt=1.0, rng=rng)
            audit.record("optical", "physical-medium", n_updates=vec.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(med.phase(), meta).blocks
    return _finalize(task, network, curve)
