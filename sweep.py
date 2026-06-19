"""Non-ideality sensitivity sweep + honest recovery (spec 2026-06-19).

Layered on the UNCHANGED forward model / training arms / audit / verdict. Finds
which device non-ideality pushes field-readout tasks from ideal-PASS to
non-ideal-AMBIGUOUS, locates the critical magnitude per knob, and attempts a
physically-honest recovery (device-spec improvement or a provenance-safe
eta-anneal schedule). Thresholds are frozen; every co-located run asserts
``("optical", "physical-medium")`` purity.
"""
import numpy as np

import config
import experiment

TWO_PI = 2.0 * np.pi

# Each factor maps a single scalar "severity" magnitude to a config patch on top
# of experiment._IDEAL_PATCH. Magnitudes are ordered ideal -> worse.
FACTORS = {
    "noise": {
        "magnitudes": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        "override": lambda s: {"NOISE_STD": s},
        "stochastic": lambda s: s > 0.0,
        "device": 1e-3,
        "primary": True,
    },
    "decay": {
        "magnitudes": [1e12, 1e5, 1e4, 1e3, 1e2, 1e1],
        "override": lambda t: {"TAU_DECAY": t},
        "stochastic": lambda t: False,
        "device": 1e3,
        "primary": True,
    },
    "saturation": {
        # Index headroom m: N_MAX = m * 2*pi with the rest point centered.
        # Smaller m = tighter headroom = worse; m == 1 is the device value.
        "magnitudes": [16.0, 8.0, 4.0, 2.0, 1.0],
        "override": lambda m: {"N_MIN": 0.0, "N_MAX": m * TWO_PI, "N_REST": m * np.pi},
        "stochastic": lambda m: False,
        "device": 1.0,
        "primary": True,
    },
    "dn_max": {  # completeness only (active in both ideal and non-ideal runs)
        "magnitudes": [1e1, 1e0, 1e-1, 1e-2, 1e-3],
        "override": lambda d: {"DN_MAX": d},
        "stochastic": lambda d: False,
        "device": 1e-1,
        "primary": False,
    },
    "tau": {  # completeness only
        "magnitudes": [0.5, 1.0, 2.0, 5.0, 10.0],
        "override": lambda t: {"TAU": t},
        "stochastic": lambda t: False,
        "device": 1.0,
        "primary": False,
    },
}

PRIMARY = [name for name, spec in FACTORS.items() if spec["primary"]]


def factor_patch(name, magnitude):
    """Return the full config patch for ``name`` at ``magnitude``.

    The ideal patch is the base; the factor's override is merged on top. This is
    the OAT recipe: exactly one non-ideality is active, all others stay ideal.
    """
    patch = dict(experiment._IDEAL_PATCH)
    patch.update(FACTORS[name]["override"](magnitude))
    return patch
