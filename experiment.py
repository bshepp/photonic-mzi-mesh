"""Driver: task ladder x arms -> verdict table + JSON.

Runs all five training arms on each task in the ladder and returns a verdict:

- Arm 1  (offline)            : CPU adjoint gradient, CPU-written update.
- Arm 2  (in-situ)            : optical gradient, CPU-written update.
- Arm 3b (colocated, IDEAL)   : optical drive, physical-medium update, no non-idealities.
- Arm 3b (colocated, NON-IDEAL): same but with noise/decay/saturation active.
- Arm 3a (naive control)       : unsupervised drive, physical-medium update (IDEAL config).

Gradient alignment is computed at the shared initial network (matched init)
between the colocated drive and the negative offline gradient.
"""
import json
import os
import numpy as np

import mesh
import tasks
import training
import adjoint
import medium
import audit
import verdict
import config

# Attributes to snapshot/restore around each medium run.
_CONFIG_ATTRS = ("NOISE_STD", "TAU_DECAY", "N_MIN", "N_MAX", "N_REST")

# Config patches for the IDEAL medium (clean integrator, non-idealities effectively off).
_IDEAL_PATCH = {
    "NOISE_STD": 0.0,
    "TAU_DECAY": 1e12,   # stands in for infinity (no passive decay); finite to avoid div-by-zero
    "N_MIN": -1e6,
    "N_MAX": 1e6,
    "N_REST": 0.0,   # mid-range for the unbounded ideal case
}

# Config patches for the NON-IDEAL medium (realistic bounded device).
_NONIDEAL_PATCH = {
    "NOISE_STD": 1e-3,
    "TAU_DECAY": 1e3,
    "N_MIN": 0.0,
    "N_MAX": 2.0 * np.pi,
    "N_REST": np.pi,
}


def _snapshot_config():
    """Return a dict of current config values for the tracked attributes."""
    return {attr: getattr(config, attr) for attr in _CONFIG_ATTRS}


def _apply_config(patch):
    """Apply a patch dict to the config module (in-place)."""
    for attr, val in patch.items():
        setattr(config, attr, val)


def _make_task(name, rng, N):
    """Instantiate a task dict for *name* with a given mode count and RNG.

    Returns ``(task, nonlin, nblocks)`` where ``nonlin`` is the nonlinearity
    string for :func:`mesh.make_network` and ``nblocks`` is the depth.
    """
    if name == "unitary_fit":
        return tasks.unitary_fit_task(N, rng), "identity", 1
    if name == "regression":
        return tasks.regression_task(N, rng, P=16), "identity", 1
    if name == "parity2":
        return tasks.parity_task(N, n_bits=2, rng=rng), "saturable", config.N_LAYERS_NONLINEAR
    raise ValueError(f"_make_task: unknown task name {name!r}")


def run_task(name, rng, epochs=config.EPOCHS, N=config.N_MODES):
    """Train all arms on one task and return the verdict dict.

    The five arms are:

    1. ``train_offline``           — Arm 1 (cpu / electronic).
    2. ``train_insitu_adjoint``    — Arm 2 (optical / electronic).
    3. ``train_colocated_medium``  — Arm 3b IDEAL (optical / physical-medium, clean).
    4. ``train_colocated_medium``  — Arm 3b NON-IDEAL (optical / physical-medium, noisy).
    5. ``train_colocated_medium``  — Arm 3a NAIVE control (optical / physical-medium, IDEAL).

    Arms 3b-IDEAL and 3a run under the ``_IDEAL_PATCH`` config (non-idealities
    off).  Arm 3b-NON-IDEAL runs under the ``_NONIDEAL_PATCH`` config.  All
    config attributes listed in ``_CONFIG_ATTRS`` are snapshotted and restored
    in a ``try/finally`` block so a failure does not leak mutated config.

    Gradient alignment is computed at the shared initial network (a fresh copy
    of the init) between the colocated drive and the negative offline gradient.

    Parameters
    ----------
    name : str
        Task name: ``"unitary_fit"``, ``"regression"``, or ``"parity2"``.
    rng : numpy.random.Generator
        Random generator for task construction.
    epochs : int
        Number of training epochs for all arms.
    N : int
        Number of mesh modes.

    Returns
    -------
    dict
        Keys: ``offline_loss``, ``insitu_loss``, ``colocated_loss``,
        ``colocated_loss_nonideal``, ``align_sign``, ``align_rho``,
        ``colocated_pure``, ``naive_loss``, ``verdict``, ``audit_breakdown``.
    """
    task, nonlin, nblocks = _make_task(name, rng, N)
    init = mesh.make_network(N, nblocks, nonlin, np.random.default_rng(123))

    def fresh():
        """Return a deep copy of the initial network via pack/unpack."""
        return mesh.unpack(*mesh.pack(init))

    # --- Arm 1: offline (no config dependency) ---
    a_off = audit.Audit()
    r_off = training.train_offline(fresh(), task, epochs, config.ETA, a_off)

    # --- Arm 2: in-situ (no config dependency) ---
    a_is = audit.Audit()
    r_is = training.train_insitu_adjoint(fresh(), task, epochs, config.ETA, config.BETA, a_is)

    # --- Arm 3b IDEAL + Arm 3a NAIVE: run under IDEAL config ---
    a_co = audit.Audit()
    a_naive = audit.Audit()
    snap = _snapshot_config()
    try:
        _apply_config(_IDEAL_PATCH)
        r_co = training.train_colocated_medium(
            fresh(), task, epochs, config.ETA, config.BETA,
            a_co, np.random.default_rng(7))
        r_naive = training.train_colocated_medium(
            fresh(), task, epochs, config.ETA, config.BETA,
            a_naive, np.random.default_rng(9), naive=True)
    finally:
        _apply_config(snap)

    # --- Arm 3b NON-IDEAL: run under NON-IDEAL config ---
    a_co_ni = audit.Audit()
    snap = _snapshot_config()
    try:
        _apply_config(_NONIDEAL_PATCH)
        r_co_ni = training.train_colocated_medium(
            fresh(), task, epochs, config.ETA, config.BETA,
            a_co_ni, np.random.default_rng(8))
    finally:
        _apply_config(snap)

    # --- Alignment at matched init ---
    if task["kind"] == "field":
        g, _ = adjoint.offline_grad(fresh(), task["x"], task["field_target"], "field")
        drive = medium.colocated_drive(fresh(), task["x"], task["field_target"], config.BETA)
    else:
        g, _ = adjoint.offline_grad_intensity(
            fresh(), task["x"], task.get("target", task.get("onehot")), task["out_ports"])
        drive = medium.colocated_drive_task(fresh(), task, config.BETA)
    al = verdict.alignment(drive, -g)

    vin = dict(
        offline_loss=r_off["final_loss"],
        insitu_loss=r_is["final_loss"],
        colocated_loss=r_co["final_loss"],
        colocated_loss_nonideal=r_co_ni["final_loss"],
        align_sign=al["sign_match"],
        align_rho=al["pearson"],
        colocated_pure=a_co.is_pure("optical", "physical-medium"),
    )
    v = verdict.classify(vin)
    return {
        **vin,
        "naive_loss": r_naive["final_loss"],
        "verdict": v,
        "audit_breakdown": {str(k): val for k, val in a_co.breakdown().items()},
    }


def main():
    """Run the task ladder, print a verdict table, and write results/experiment.json."""
    rng = np.random.default_rng(config.SEED)
    out = {}
    for name in ["unitary_fit", "regression", "parity2"]:
        print(f"Running {name}...", flush=True)
        out[name] = run_task(name, rng)

    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "experiment.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nWrote {json_path}\n")

    header = (f"{'task':14} {'verdict':10} {'offline':>9} {'insitu':>9} "
              f"{'coloc':>9} {'coloc_ni':>9} {'naive':>9} {'sign':>6} {'rho':>6}")
    print(header)
    print("-" * len(header))
    for task_name, r in out.items():
        print(f"{task_name:14} {r['verdict']:10} {r['offline_loss']:9.2e} "
              f"{r['insitu_loss']:9.2e} {r['colocated_loss']:9.2e} "
              f"{r['colocated_loss_nonideal']:9.2e} {r['naive_loss']:9.2e} "
              f"{r['align_sign']:6.2f} {r['align_rho']:6.2f}")


if __name__ == "__main__":
    main()
