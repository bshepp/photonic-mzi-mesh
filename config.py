"""Project-wide constants. Keep this the single source of tunable numbers."""
import numpy as np

SEED = 0

# Mesh / task sizes (small, controlled).
N_MODES = 4
N_LAYERS_NONLINEAR = 2  # blocks for the optical-NN tasks (L2/L3)

# Coupled-learning nudge and its sweep (descends toward the β->0 gradient limit).
BETA = 1e-3
BETA_SWEEP = [1e-1, 1e-2, 1e-3, 1e-4]

# Learning rate (offline + medium).
ETA = 0.05
EPOCHS = 400

# Pre-registered verdict thresholds (deliberately high; see spec §5).
TOL_REL = 0.15
SIGN_MATCH_MIN = 0.95
RHO_MIN = 0.9

# Self-adapting medium (lumped index) parameters.
# The index represents the PHASE IN RADIANS accumulated over one period, so the
# medium can span a full unitary's phase range. With PHASE_PER_INDEX = 1 the
# index IS the phase (no unit conversion in the drive), and the [N_MIN, N_MAX]
# clip in Medium.step preserves phases up to 2*pi (a clip to [0, 1] would
# destroy any phase > 1 and the medium could never represent a unitary).
N_MIN = 0.0
N_MAX = 2.0 * np.pi    # one full period of phase
N_REST = np.pi         # passive drift target n_0 (mid-period)
TAU = 1.0              # index response time (low-pass on dn/dt)
TAU_DECAY = 1.0e3      # passive drift/decay time constant (>> TAU when "off")
DN_MAX = 1.0e-1        # bound on |dn/dt| per step
NOISE_STD = 0.0        # additive index noise std (0 = ideal)
PHASE_PER_INDEX = 1.0  # k*L in phi = k*L*n (index == phase in radians)
