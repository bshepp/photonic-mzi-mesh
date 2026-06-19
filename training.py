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
                           medium_factory=None):
    """Arm 3: optically measured drive integrated by a physical medium.

    The phases are NOT written by the CPU: the contrastive optical drive feeds a
    medium (default :class:`medium.Medium`), whose index integrates the update
    (``medium.step``) and whose phase is read back into the network each epoch.
    The medium index is seeded from the network's packed phases wrapped into one
    period so it can represent the current unitary (``n0 = vec % (2*pi)``); since
    ``PHASE_PER_INDEX == 1`` the drive (a phase-gradient) is already in index
    units. Records ``(optical, physical-medium)``.

    With ``naive=True`` the medium is driven by the unsupervised
    :func:`medium.naive_drive` (Arm 3a control) instead of the contrastive task
    drive.

    Parameters
    ----------
    medium_factory : callable or None
        Factory called as ``medium_factory(size=N, n0=vec)`` to construct the
        medium integrator.  Must duck-type the ``Medium`` seam (``phase()``,
        ``saturation_factor()``, ``step(drive, dt, rng)``).  Defaults to
        :class:`medium.Medium`.  Pass ``field_pde.FieldMedium`` to swap in the
        spatially-resolved PDE backend.

    Returns ``{"loss_curve", "final_loss", "final_accuracy"}``.
    """
    if any(b.use_sigma for b in network.blocks):
        raise NotImplementedError(
            "train_colocated_medium does not support use_sigma networks "
            "(the medium index models phases only, not log-sigma attenuators)")
    if medium_factory is None:
        medium_factory = medium_mod.Medium
    vec, meta = mesh.pack(network)
    # Seed the index from the current phases wrapped into one period [0, 2*pi).
    med = medium_factory(size=vec.size, n0=(vec % (2.0 * np.pi)))
    curve = []
    for _ in range(epochs):
        net = mesh.unpack(med.phase(), meta)
        loss = _loss(task, net)
        if naive:
            drive = medium_mod.naive_drive(net, task["x"])
        else:
            drive = medium_mod.colocated_drive_task(net, task, beta)
        # PHASE_PER_INDEX == 1, so the phase-gradient drive is already in index
        # units; the saturation gate limits growth near the period boundary.
        med.step(drive=eta * drive * med.saturation_factor(), dt=1.0, rng=rng)
        audit.record("optical", "physical-medium", n_updates=vec.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(med.phase(), meta).blocks
    return _finalize(task, network, curve)
