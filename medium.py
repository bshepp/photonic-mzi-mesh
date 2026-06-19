"""Self-adapting photorefractive medium (lumped index per phase shifter)."""
import numpy as np
import config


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
