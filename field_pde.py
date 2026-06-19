"""Faithful photorefractive backend: each shifter carries a 1-D index profile
n(x) evolving by a diffusion + local-response PDE.  Duck-types the Medium seam
so :func:`training.train_colocated_medium` can use it unchanged via the
``medium_factory`` keyword argument.

PDE (per profile, spatial coordinate x ∈ {0, …, n_x-1}, periodic BC):

    ∂n/∂t = D * ∂²n/∂x² + drive/TAU - (n - N_REST)/TAU_DECAY + noise

The effective phase for each shifter is the path integral:

    φ_i = PHASE_PER_INDEX * mean(n_i)

so in the fast-diffusion limit (D → ∞) the profile homogenises to its spatial
mean, which then evolves exactly as the lumped :class:`medium.Medium` index.
"""
import numpy as np
import config


class FieldMedium:
    """Spatially-resolved photorefractive medium.

    Each of the ``size`` phase shifters carries a 1-D index profile of length
    ``n_x`` (periodic boundary conditions).  The profile evolves by a diffusion
    + local-response PDE; the effective phase is the spatial mean of the profile.

    Parameters
    ----------
    size : int
        Number of phase shifters.
    n_x : int
        Number of spatial grid points per profile.
    diffusion : float
        Diffusion coefficient D in ∂n/∂t = D ∂²n/∂x² + …
    n0 : float or None
        Per-shifter initial index value (scalar broadcast to all x).
        Defaults to config.N_REST, matching the lumped Medium default.

    Note
    ----
    The diffusion term is integrated with explicit forward-Euler, which is
    conditionally stable only for diffusion * dt <= 0.5 (CFL stability for the
    3-point Laplacian). The default diffusion=1.0 is stable at dt=1.0; for
    large diffusion values (e.g., 1e3 in the lumped-limit test), use a
    correspondingly small dt (e.g., 1e-3).
    """

    def __init__(self, size, n_x=8, diffusion=1.0, n0=None):
        if n0 is None:
            inits = [config.N_REST] * size
        else:
            n0 = np.asarray(n0, dtype=float)
            # Accept either a scalar (broadcast to all shifters) or a per-shifter array.
            if n0.ndim == 0:
                inits = [float(n0)] * size
            else:
                if n0.shape != (size,):
                    raise ValueError(
                        f"n0 shape {n0.shape} must be scalar or ({size},)")
                inits = list(n0)
        self.profiles = [np.full(n_x, v, dtype=float) for v in inits]
        self.n_x = n_x
        self.D = float(diffusion)

    def phase(self):
        """Return effective phase for each shifter: PHASE_PER_INDEX * mean(n_i).

        Returns
        -------
        np.ndarray, shape (size,)
        """
        return np.array([config.PHASE_PER_INDEX * p.mean() for p in self.profiles])

    def saturation_factor(self):
        """Return saturation gate based on mean index, matching the lumped seam.

        Returns
        -------
        np.ndarray, shape (size,)
            clip(1 - mean(n_i)/N_MAX, 0, 1) for each shifter.
        """
        return np.array(
            [np.clip(1.0 - p.mean() / config.N_MAX, 0.0, 1.0)
             for p in self.profiles]
        )

    def step(self, drive, dt, rng):
        """Integrate each index profile for one timestep using Euler forward.

        Applies the PDE:
            dn/dt = D * ∂²n/∂x² + drive_i/TAU - (n - N_REST)/TAU_DECAY + noise

        where the Laplacian uses a periodic 3-point finite-difference stencil
        and drive is broadcast uniformly over all x for each shifter i.

        Parameters
        ----------
        drive : array-like, shape (size,)
            Per-shifter drive signal (clipped to ±DN_MAX).
        dt : float
            Timestep.
        rng : np.random.Generator
            Random number generator for optional noise.

        Returns
        -------
        np.ndarray, shape (size,)
            Updated effective phase (PHASE_PER_INDEX * mean(n_i)).
        """
        drive = np.clip(np.asarray(drive, dtype=float), -config.DN_MAX, config.DN_MAX)
        for i, p in enumerate(self.profiles):
            # 1-D Laplacian with periodic boundary conditions.
            lap = np.roll(p, 1) + np.roll(p, -1) - 2.0 * p
            dn = (self.D * lap
                  + drive[i] / config.TAU
                  - (p - config.N_REST) / config.TAU_DECAY)
            if config.NOISE_STD > 0:
                dn = dn + rng.normal(0.0, config.NOISE_STD, size=p.shape)
            self.profiles[i] = np.clip(p + dn * dt, config.N_MIN, config.N_MAX)
        return self.phase()
