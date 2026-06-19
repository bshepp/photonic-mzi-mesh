"""Self-adapting photorefractive medium (lumped index per phase shifter)."""
import numpy as np
import config
import mesh as _mesh
import adjoint as _adjoint


class Medium:
    """Lumped refractive-index model for a phase-shifter array.

    Wraps per-shifter index state `n` with:
    - `phase()`: Convert index to phase contribution.
    - `saturation_factor()`: Nonlinear gate limiting growth near N_MAX.
    - `step(drive, dt, rng)`: Integrate dn/dt with finite response, decay, and noise.
    """

    def __init__(self, size, n0=None):
        """Initialize Medium with flat index array.

        Parameters
        ----------
        size : int
            Number of phase shifters (length of index array).
        n0 : float, optional
            Initial index value. Defaults to config.N_REST.
        """
        self.n = np.full(size, config.N_REST if n0 is None else n0, dtype=float)

    def phase(self):
        """Return phase contribution from index.

        Returns
        -------
        np.ndarray
            Phase = PHASE_PER_INDEX * n.
        """
        return config.PHASE_PER_INDEX * self.n

    def saturation_factor(self):
        """Return nonlinear saturation gate limiting index growth.

        Returns
        -------
        np.ndarray
            Saturation factor = clip(1 - n/N_MAX, 0, 1).
            Approaches 0 as n approaches N_MAX.
        """
        return np.clip(1.0 - self.n / config.N_MAX, 0.0, 1.0)

    def step(self, drive, dt, rng):
        """Integrate index dn/dt for one timestep.

        Integrates:
            dn/dt = (1/TAU)*clip(drive, ±DN_MAX)
                    - (n - N_REST)/TAU_DECAY
                    + noise

        Then clips result to [N_MIN, N_MAX].

        Note: this REASSIGNS ``self.n`` to a fresh array (it does not mutate in
        place), so any caller holding a reference to the previous ``self.n`` must
        copy it if they need the pre-step values.

        Parameters
        ----------
        drive : array-like
            Per-shifter driving force (e.g., intensity derivative).
        dt : float
            Timestep.
        rng : np.random.Generator
            Random number generator for noise.

        Returns
        -------
        np.ndarray
            Updated index array.
        """
        drive = np.clip(np.asarray(drive, dtype=float), -config.DN_MAX, config.DN_MAX)
        dn = (drive / config.TAU
              - (self.n - config.N_REST) / config.TAU_DECAY)
        if config.NOISE_STD > 0:
            dn = dn + rng.normal(0.0, config.NOISE_STD, size=self.n.shape)
        self.n = np.clip(self.n + dn * dt, config.N_MIN, config.N_MAX)
        return self.n


def _phase_param_count(network):
    """Number of packed phase-shifter parameters (length of ``mesh.pack`` vec)."""
    vec, _ = _mesh.pack(network)
    return vec.size


def colocated_drive(network, x, target_field, beta):
    """Co-located contrastive forcing -- DIAGNOSTIC ONLY (alignment measurement).

    NOTE: this returns a CPU-subtracted ``-(g_plus - g_minus)/(2*beta)`` vector
    and is used ONLY for the gradient-alignment diagnostic in ``experiment.py``
    (measuring the drive DIRECTION). The physical training accumulation -- where
    the medium nets the contrastive difference itself via two opposite-coupling
    steps -- lives in :func:`training.train_colocated_medium` (spec §3
    commitment 2). Do not use this for the training write.

    The physical two-phase contrastive measurement: inject the error/adjoint
    field at ``+beta`` and at ``-beta`` and let the medium integrate the
    quadrature interference each time. Because the two injections couple the
    index with opposite sign, the medium nets

        drive = -(I(+beta) - I(-beta)) / (2 * beta)

    per shifter, where ``I(+-beta) = insitu_grad_scaled(network, x, target,
    +-beta)`` is the raw integrated interference. The forward field is fixed and
    the linearized adjoint walk is linear in the cotangent seed, so this
    antisymmetric difference equals ``-dL/dphi`` exactly here (the ``beta->0``
    equilibrium-propagation limit). Crucially the result is assembled from
    interference intensities only -- no CPU computes a per-element update --
    which the audit records as ``physical-medium``.

    Returns the per-shifter forcing vector packed in :func:`mesh.pack` order,
    aligned with ``-offline_grad``.
    """
    g_plus, _ = _adjoint.insitu_grad_scaled(network, x, target_field, beta=+beta)
    g_minus, _ = _adjoint.insitu_grad_scaled(network, x, target_field, beta=-beta)
    return -(g_plus - g_minus) / (2.0 * beta)


def colocated_drive_task(network, task, beta):
    """Co-located contrastive forcing dispatched on the task kind -- DIAGNOSTIC
    ONLY (alignment measurement; see :func:`colocated_drive`).

    Like :func:`colocated_drive`, this forms the CPU-subtracted drive vector and
    is used ONLY for the ``experiment.py`` alignment diagnostic. The physical
    training write nets the contrastive difference in the medium itself (two
    opposite-coupling steps) in :func:`training.train_colocated_medium`.

    Wraps :func:`colocated_drive` for both readout types so the training driver
    need not know whether the task is field- or intensity-based:

    - ``"field"``:  antisymmetric contrastive over
      :func:`adjoint.insitu_grad_scaled` (the field error/adjoint source).
    - ``"intensity"``:  antisymmetric contrastive over
      :func:`adjoint.insitu_grad_intensity_scaled` (the intensity error source,
      ports given by ``task["out_ports"]``).

    In both cases the medium nets ``drive = -(I(+beta) - I(-beta)) / (2*beta)``,
    assembled from interference intensities only (no CPU per-element update),
    aligned with ``-dL/dphi`` in the ``beta->0`` limit. Returns the per-shifter
    forcing vector packed in :func:`mesh.pack` order.
    """
    kind = task["kind"]
    if kind == "field":
        g_plus, _ = _adjoint.insitu_grad_scaled(
            network, task["x"], task["field_target"], beta=+beta)
        g_minus, _ = _adjoint.insitu_grad_scaled(
            network, task["x"], task["field_target"], beta=-beta)
    elif kind == "intensity":
        g_plus, _ = _adjoint.insitu_grad_intensity_scaled(
            network, task["x"], task["target"], task["out_ports"], beta=+beta)
        g_minus, _ = _adjoint.insitu_grad_intensity_scaled(
            network, task["x"], task["target"], task["out_ports"], beta=-beta)
    else:
        raise ValueError(f"colocated_drive_task: unknown task kind {kind!r}")
    return -(g_plus - g_minus) / (2.0 * beta)


def naive_drive(network, x):
    """Unsupervised naive forcing (Arm 3a control) -- no task/error signal.

    Forces each shifter from the local forward intensity ``|E_fwd|^2`` only: the
    mean intensity of the field entering each block is broadcast uniformly across
    that block's parameters. With no error field there is no task gradient
    information, so this drive is ~uncorrelated with the loss gradient (the
    control that the PASS rule must beat).

    Returns a forcing vector shaped to match the packed parameter vector
    (:func:`mesh.pack` order).
    """
    _, cache = _mesh.forward(network, x)
    n_params = _phase_param_count(network)
    drive = np.zeros(n_params)
    _, meta = _mesh.pack(network)
    off = 0
    for bi, bmeta in enumerate(meta["blocks"]):
        k, N = bmeta["k"], bmeta["N"]
        block_size = 2 * k + N + (N if bmeta["use_sigma"] else 0)
        intens = np.mean(np.abs(cache[bi]["psi_in"]) ** 2)
        drive[off:off + block_size] = intens
        off += block_size
    return drive
