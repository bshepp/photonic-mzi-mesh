"""Non-ideality sensitivity sweep + honest recovery (spec 2026-06-19).

Layered on the UNCHANGED forward model / training arms / audit / verdict. Finds
which device non-ideality pushes field-readout tasks from ideal-PASS to
non-ideal-AMBIGUOUS, locates the critical magnitude per knob, and attempts a
physically-honest recovery (device-spec improvement or a provenance-safe
eta-anneal schedule). Thresholds are frozen; every co-located run asserts
``("optical", "physical-medium")`` purity.
"""
import json
import multiprocessing as mp
import os

import numpy as np

import config
import experiment
import mesh
import training
import audit as audit_mod
import verdict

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


# Snapshot/restore set: experiment._CONFIG_ATTRS plus the two "always-on"
# non-idealities this study also sweeps (DN_MAX, TAU). Restoring all of them in a
# finally block guarantees a swept run never leaks mutated config.
_SWEEP_ATTRS = ("NOISE_STD", "TAU_DECAY", "N_MIN", "N_MAX", "N_REST", "DN_MAX", "TAU")


def _snapshot():
    return {a: getattr(config, a) for a in _SWEEP_ATTRS}


def _apply(patch):
    for a, v in patch.items():
        setattr(config, a, v)


def _fresh(init):
    """Deep copy of the init network via pack/unpack (matches experiment.run_task)."""
    return mesh.unpack(*mesh.pack(init))


def _task_and_init(name, rng, N=config.N_MODES):
    """Build a task + its matched init network, mirroring experiment.run_task.

    ``rng`` constructs the task (must match the RNG used to build the headline
    verdict for comparability); the init is always seeded with rng=123.
    """
    task, nonlin, nblocks = experiment._make_task(name, rng, N)
    init = mesh.make_network(N, nblocks, nonlin, np.random.default_rng(123))
    return task, init


def offline_baseline(task, init, epochs, eta):
    """Arm-1 (cpu/electronic) final loss — the per-task baseline the gate uses."""
    a = audit_mod.Audit()
    r = training.train_offline(_fresh(init), task, epochs, eta, a)
    return r["final_loss"]


def run_colocated(task, init, patch, epochs, eta, beta, rng_seed, eta_schedule=None):
    """One co-located (Arm 3b) run under config ``patch``.

    The patch is applied around the run and ALWAYS restored (try/finally), so a
    swept config never leaks even if the run raises. Returns the final loss and
    whether the run's audit was pure ``("optical", "physical-medium")``.
    ``eta_schedule`` is an optional per-epoch schedule passed through to
    :func:`training.train_colocated_medium`; ``None`` (default) uses the scalar ``eta``.
    """
    snap = _snapshot()
    a = audit_mod.Audit()
    try:
        _apply(patch)
        r = training.train_colocated_medium(
            _fresh(init), task, epochs, eta, beta, a,
            np.random.default_rng(rng_seed), eta_schedule=eta_schedule)
    finally:
        _apply(snap)
    return {"loss": r["final_loss"], "pure": a.is_pure("optical", "physical-medium")}


def _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds,
                   eta_schedule=None):
    """Run ``run_colocated`` once (deterministic patch) or averaged over
    ``n_seeds`` medium RNG seeds when the patch turns noise on. Returns mean loss,
    its std (``spread``), and whether ALL runs were pure.
    ``eta_schedule`` is passed through to each ``run_colocated`` call.
    """
    if patch.get("NOISE_STD", 0.0) > 0.0:
        losses, pures = [], []
        for s in range(n_seeds):
            r = run_colocated(task, init, patch, epochs, eta, beta, base_seed + s,
                              eta_schedule=eta_schedule)
            losses.append(r["loss"])
            pures.append(r["pure"])
        return {"loss": float(np.mean(losses)), "spread": float(np.std(losses)),
                "pure": all(pures)}
    r = run_colocated(task, init, patch, epochs, eta, beta, base_seed,
                      eta_schedule=eta_schedule)
    return {"loss": r["loss"], "spread": 0.0, "pure": r["pure"]}


def sweep_factor(task, init, name, offline_loss, epochs, eta, beta,
                 n_seeds=5, base_seed=7):
    """OAT sweep of one ``name`` factor over its magnitudes (ideal->worse).

    Holds every other knob at its ideal value (via ``factor_patch``). Averages
    medium seeds when the magnitude turns noise on. ``passes`` is measured
    against the frozen tolerance gate.
    """
    gate = offline_loss * (1.0 + config.TOL_REL)
    rows = []
    for mag in FACTORS[name]["magnitudes"]:
        res = _run_maybe_avg(task, init, factor_patch(name, mag),
                             epochs, eta, beta, base_seed, n_seeds)
        rows.append({"magnitude": mag, "loss": res["loss"], "spread": res["spread"],
                     "pure": res["pure"], "passes": res["loss"] <= gate})
    return rows


def _minus_factor_patch(name):
    """Full NONIDEAL bundle with one primary factor reset to its ideal value(s)."""
    patch = dict(experiment._NONIDEAL_PATCH)
    # The magnitude passed to override() is irrelevant here -- we only need the SET
    # of config keys this factor controls, to reset exactly those keys to ideal.
    for key in FACTORS[name]["override"](FACTORS[name]["magnitudes"][0]).keys():
        patch[key] = experiment._IDEAL_PATCH[key]
    return patch


def leave_one_out(task, init, offline_loss, epochs, eta, beta,
                  n_seeds=5, base_seed=7):
    """From the full NONIDEAL bundle, reset each primary factor to ideal in turn.

    OAT (sweep_factor) asks "which factor alone breaks it from clean"; this asks
    "which factor's removal fixes it from the full bundle". Disagreement is the
    interaction signal. Returns the full-bundle reference plus one entry per
    primary factor.
    """
    gate = offline_loss * (1.0 + config.TOL_REL)

    def _entry(patch):
        res = _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds)
        return {"loss": res["loss"], "spread": res["spread"],
                "pure": res["pure"], "passes": res["loss"] <= gate}

    out = {"full_bundle": _entry(dict(experiment._NONIDEAL_PATCH))}
    for name in PRIMARY:
        out[f"minus_{name}"] = _entry(_minus_factor_patch(name))
    return out


def critical_magnitude(rows):
    """Return the (last_pass, first_fail) magnitudes bracketing the gate crossing.

    ``rows`` are ordered ideal->worse, each with a boolean ``"passes"``. Returns
    ``None`` if all rows pass (the factor never breaks the task alone in range),
    or ``(None, m0)`` if the first (mildest) row already fails. No interpolation:
    the discrete bracket is the honest resolution of the sweep.
    """
    last_pass = None
    for row in rows:
        if row["passes"]:
            last_pass = row["magnitude"]
        else:
            return (last_pass, row["magnitude"])
    return None


# Improving-direction sequences: start from the device value and improve the one
# dominant factor while the rest of the bundle stays at its device (non-ideal)
# value. "What must this one knob become for the device to reach PASS?"
RECOVERY_SEQ = {
    "saturation": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],      # more headroom (longer shifter)
    "noise":      [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 0.0],   # lower noise floor
    "decay":      [1e3, 1e4, 1e5, 1e6, 1e9, 1e12],       # longer hold time
}


def attempt_recovery(task, init, dominant, baseline, epochs, eta, beta,
                     n_seeds=5, base_seed=7):
    """Improve only the ``dominant`` factor (rest of bundle held at device value)
    until the run re-classifies to PASS through the UNCHANGED verdict logic.

    This is a device-spec recovery: the requirement is the first magnitude in
    ``RECOVERY_SEQ[dominant]`` that reaches PASS (or ``None`` if none do in
    range). The real measured ``baseline`` (offline / insitu / ideal-colocated /
    alignment) is reused so ``verdict.classify`` runs on honest numbers; only the
    non-ideal co-located loss is swapped per trial. Thresholds are frozen.
    """
    trials = []
    requirement = None
    for mag in RECOVERY_SEQ[dominant]:
        patch = dict(experiment._NONIDEAL_PATCH)
        patch.update(FACTORS[dominant]["override"](mag))
        res = _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds)
        vin = dict(offline_loss=baseline["offline_loss"],
                   insitu_loss=baseline["insitu_loss"],
                   colocated_loss=baseline["colocated_loss"],
                   colocated_loss_nonideal=res["loss"],
                   align_sign=baseline["align_sign"],
                   align_rho=baseline["align_rho"],
                   colocated_pure=res["pure"])
        v = verdict.classify(vin)
        # ``passes`` is a loss-only gate proxy for the table; the load-bearing
        # outcome is ``verdict`` (which also requires purity + alignment). The
        # recovery ``requirement`` below gates on verdict == "PASS", not passes.
        passes = res["loss"] <= baseline["offline_loss"] * (1.0 + config.TOL_REL)
        trials.append({"magnitude": mag, "loss": res["loss"], "pure": res["pure"],
                       "verdict": v, "passes": passes})
        if v == "PASS" and requirement is None:
            requirement = mag
    return {"dominant": dominant, "requirement": requirement, "trials": trials}


def make_anneal(eta0, eta1, epochs):
    """Geometric eta anneal: epoch 0 -> eta0, epoch (epochs-1) -> eta1."""
    span = max(1, epochs - 1)
    ratio = eta1 / eta0
    return lambda ep: eta0 * (ratio ** (ep / span))


def attempt_recovery_anneal(task, init, baseline, epochs, eta0, eta1, beta,
                            n_seeds=5, base_seed=7):
    """Provenance-safe algorithmic recovery: run the FULL non-ideal bundle with a
    geometric eta anneal (eta is already a CPU-chosen scalar in every arm, so a
    schedule on it moves no provenance tag). Re-classify through the unchanged
    verdict logic on honest baseline numbers.

    Returns ``{"requirement": "eta-anneal", "eta0", "eta1", "loss", "pure",
    "verdict", "passes"}``.
    """
    sched = make_anneal(eta0, eta1, epochs)
    # eta0 is passed in the scalar ``eta`` slot too, but the schedule governs every
    # epoch (sched(0) == eta0), so the scalar fallback never actually fires here.
    res = _run_maybe_avg(task, init, dict(experiment._NONIDEAL_PATCH),
                         epochs, eta0, beta, base_seed, n_seeds, eta_schedule=sched)
    vin = dict(offline_loss=baseline["offline_loss"],
               insitu_loss=baseline["insitu_loss"],
               colocated_loss=baseline["colocated_loss"],
               colocated_loss_nonideal=res["loss"],
               align_sign=baseline["align_sign"],
               align_rho=baseline["align_rho"],
               colocated_pure=res["pure"])
    return {"requirement": "eta-anneal", "eta0": eta0, "eta1": eta1,
            "loss": res["loss"], "pure": res["pure"],
            "verdict": verdict.classify(vin),
            "passes": res["loss"] <= baseline["offline_loss"] * (1.0 + config.TOL_REL)}


# Same magnitudes as RECOVERY_SEQ["saturation"], but a distinct sequence by intent:
# this is the N_REST-FIXED headroom sweep, not the device-spec (N_REST=m*pi) one.
HEADROOM_SEQ = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]


def _headroom_patch(m, relieve_decay=False):
    """Full NONIDEAL bundle widened to headroom ``m`` with the rest point FIXED.

    Unlike ``FACTORS["saturation"]["override"]`` (which couples ``N_REST = m*pi``
    to the headroom), this holds ``N_REST`` at the device value (pi) and widens
    only ``N_MAX = m*2*pi`` upward (``N_MIN`` stays 0). That decouples "more
    headroom" from the passive-decay target -- the confound the prior study
    flagged. With ``relieve_decay`` it also sets ``TAU_DECAY`` to ideal (the joint
    decay+headroom probe).
    """
    patch = dict(experiment._NONIDEAL_PATCH)
    patch["N_MIN"] = 0.0
    patch["N_MAX"] = m * 2.0 * np.pi
    patch["N_REST"] = np.pi
    if relieve_decay:
        patch["TAU_DECAY"] = experiment._IDEAL_PATCH["TAU_DECAY"]
    return patch


def attempt_recovery_headroom(task, init, baseline, epochs, eta, beta,
                              n_seeds=5, base_seed=7, relieve_decay=False):
    """Clean headroom recovery: widen N_MAX with N_REST held at the device pi.

    Tests whether saturation relief -- decoupled from the decay target -- recovers
    a field task. ``relieve_decay=True`` additionally sets decay to ideal (joint
    decay+headroom probe). Re-classifies through the UNCHANGED ``verdict.classify``
    on honest ``baseline`` numbers; only the non-ideal co-located loss and purity
    are swapped per trial. Thresholds frozen.
    """
    mode = "headroom_fixed_rest" + ("+decay" if relieve_decay else "")
    trials = []
    requirement = None
    for m in HEADROOM_SEQ:
        patch = _headroom_patch(m, relieve_decay=relieve_decay)
        res = _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds)
        vin = dict(offline_loss=baseline["offline_loss"],
                   insitu_loss=baseline["insitu_loss"],
                   colocated_loss=baseline["colocated_loss"],
                   colocated_loss_nonideal=res["loss"],
                   align_sign=baseline["align_sign"],
                   align_rho=baseline["align_rho"],
                   colocated_pure=res["pure"])
        v = verdict.classify(vin)
        passes = res["loss"] <= baseline["offline_loss"] * (1.0 + config.TOL_REL)
        trials.append({"magnitude": m, "loss": res["loss"], "pure": res["pure"],
                       "verdict": v, "passes": passes})
        if v == "PASS" and requirement is None:
            requirement = m
    return {"mode": mode, "relieve_decay": relieve_decay,
            "requirement": requirement, "trials": trials}


# Field-readout tasks are the ones under investigation; parity2 is the PASS control.
_FIELD_TASKS = {"unitary_fit", "regression"}


def _baseline_from_ctx(ctx):
    """Pull the real measured baseline context out of experiment.run_task output."""
    return dict(offline_loss=ctx["offline_loss"], insitu_loss=ctx["insitu_loss"],
                colocated_loss=ctx["colocated_loss"],
                align_sign=ctx["align_sign"], align_rho=ctx["align_rho"])


def _baseline_job(name, epochs, N):
    """Phase-1 job: the headline baseline context for one task (picklable args)."""
    ctx = experiment.run_task(name, np.random.default_rng(0), epochs=epochs, N=N)
    return (name, ctx)


def _factor_job(name, N, factor, offline_loss, epochs, n_seeds):
    """Phase-2a job: one OAT factor sweep for one task (reconstructs task/init)."""
    task, init = _task_and_init(name, np.random.default_rng(0), N=N)
    rows = sweep_factor(task, init, factor, offline_loss, epochs, config.ETA,
                        config.BETA, n_seeds=n_seeds)
    return (name, factor, rows)


def _loo_job(name, N, offline_loss, epochs, n_seeds):
    """Phase-2a job: leave-one-out for one task (reconstructs task/init)."""
    task, init = _task_and_init(name, np.random.default_rng(0), N=N)
    loo = leave_one_out(task, init, offline_loss, epochs, config.ETA, config.BETA,
                        n_seeds=n_seeds)
    return (name, loo)


def _recovery_job(kind, name, N, baseline, dominant, epochs, n_seeds):
    """Phase-2b job: one recovery for one field task. ``kind`` selects the lever."""
    task, init = _task_and_init(name, np.random.default_rng(0), N=N)
    if kind == "device":
        res = attempt_recovery(task, init, dominant, baseline, epochs,
                               config.ETA, config.BETA, n_seeds=n_seeds)
    elif kind == "headroom":
        res = attempt_recovery_headroom(task, init, baseline, epochs,
                                        config.ETA, config.BETA, n_seeds=n_seeds)
    elif kind == "joint":
        res = attempt_recovery_headroom(task, init, baseline, epochs,
                                        config.ETA, config.BETA, n_seeds=n_seeds,
                                        relieve_decay=True)
    elif kind == "anneal":
        res = attempt_recovery_anneal(task, init, baseline, epochs, config.ETA,
                                      config.ETA / 20.0, config.BETA, n_seeds=n_seeds)
    else:
        raise ValueError(f"_recovery_job: unknown kind {kind!r}")
    return (name, kind, res)


def _dispatch(func, arglist, nproc):
    """Run ``func(*args)`` over ``arglist`` serially (nproc==1) or via a Pool.

    The serial path (no Pool) is the local/test default and is deterministic; the
    Pool path is used on the multi-core box. Either way each job reconstructs its
    own task/init and restores config process-locally, so results are identical
    and order-independent. ``nproc <= 1`` (incl. 0 / negatives) degrades to serial
    rather than letting ``mp.Pool`` raise a cryptic ValueError.
    """
    if nproc <= 1:
        return [func(*a) for a in arglist]
    with mp.Pool(nproc) as pool:
        return pool.starmap(func, arglist)


def run_sweep(tasks=("unitary_fit", "regression", "parity2"),
              epochs=config.EPOCHS, n_seeds=5, N=config.N_MODES, nproc=1):
    """Run the full sensitivity + recovery study for one mesh size ``N``.

    Phased so the work parallelizes over ``nproc`` processes at the
    (task, section) granularity while staying byte-identical to the serial path:
    Phase 1 baselines (``experiment.run_task``), Phase 2a factor sweeps + LOO
    (-> critical, dominant), Phase 2b recoveries for the field tasks (device-spec
    on the dominant factor, clean headroom, joint decay+headroom, and the
    eta-anneal), Phase 3 packaging.
    """
    tasks = tuple(tasks)

    # Phase 1: baselines
    ctx_by = {name: ctx for (name, ctx) in
              _dispatch(_baseline_job, [(name, epochs, N) for name in tasks], nproc)}
    offline_by = {name: ctx_by[name]["offline_loss"] for name in tasks}

    # Phase 2a: factor sweeps + LOO
    factor_results = _dispatch(
        _factor_job,
        [(name, N, f, offline_by[name], epochs, n_seeds) for name in tasks for f in FACTORS],
        nproc)
    loo_results = _dispatch(
        _loo_job, [(name, N, offline_by[name], epochs, n_seeds) for name in tasks], nproc)

    factor_sweeps = {name: {} for name in tasks}
    critical = {name: {} for name in tasks}
    for (name, f, rows) in factor_results:
        factor_sweeps[name][f] = rows
        critical[name][f] = critical_magnitude(rows)
    loo_by = {name: loo for (name, loo) in loo_results}
    dominant_by = {}
    for name in tasks:
        full = loo_by[name]["full_bundle"]["loss"]
        dominant_by[name] = max(
            PRIMARY, key=lambda f: full - loo_by[name][f"minus_{f}"]["loss"])

    # Phase 2b: recoveries (field tasks only; device-spec needs the dominant factor)
    rec_args = []
    for name in tasks:
        if name in _FIELD_TASKS:
            baseline = _baseline_from_ctx(ctx_by[name])
            dom = dominant_by[name]
            rec_args.append(("device", name, N, baseline, dom, epochs, n_seeds))
            rec_args.append(("headroom", name, N, baseline, dom, epochs, n_seeds))
            rec_args.append(("anneal", name, N, baseline, dom, epochs, n_seeds))
            # Joint decay+headroom probe for ALL field tasks: tests whether
            # relieving both dominant contributors recovers a task that no
            # single-factor relief can (it recovered unitary_fit at N=4).
            rec_args.append(("joint", name, N, baseline, dom, epochs, n_seeds))
    rec_by = {name: {} for name in tasks}
    for (name, kind, res) in _dispatch(_recovery_job, rec_args, nproc):
        rec_by[name][kind] = res

    # Phase 3: packaging
    out = {}
    for name in tasks:
        out[name] = {"verdict": ctx_by[name]["verdict"], "offline_loss": offline_by[name],
                     "factor_sweeps": factor_sweeps[name], "critical": critical[name],
                     "loo": loo_by[name], "dominant": dominant_by[name],
                     "recovery": rec_by[name].get("device"),
                     "recovery_headroom": rec_by[name].get("headroom"),
                     "recovery_joint": rec_by[name].get("joint"),
                     "recovery_anneal": rec_by[name].get("anneal")}
    return out


def _print_summary(out):
    """Print a compact per-(N, task) verdict / dominant / recovery summary."""
    for nkey, per_task in out.items():
        print(f"\n##### N = {nkey} #####")
        for name, r in per_task.items():
            print(f"=== {name}  (verdict: {r['verdict']}, offline={r['offline_loss']:.3e}) ===")
            for fname, crit in r["critical"].items():
                mark = "<<" if fname == r["dominant"] else ""
                print(f"  {fname:12} critical={str(crit):28} {mark}")
            if r.get("recovery") is not None:
                print(f"  device-spec (dominant={r['recovery']['dominant']}): "
                      f"requirement={r['recovery']['requirement']}")
                print(f"  clean-headroom: requirement={r['recovery_headroom']['requirement']}")
                if r.get("recovery_joint") is not None:
                    print(f"  joint decay+headroom: "
                          f"requirement={r['recovery_joint']['requirement']}")
                ra = r["recovery_anneal"]
                print(f"  eta-anneal: verdict={ra['verdict']} passes={ra['passes']}")


def main(argv=None):
    """CLI: run the study over a grid of mesh sizes and dump JSON.

    Mirrors the 03 house pattern (--seeds/--epochs/--nproc/--out) plus --modes
    (comma-separated N values). Results are keyed by str(N).
    """
    import argparse
    ap = argparse.ArgumentParser(description="Non-ideality sensitivity + recovery sweep")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("NPROC", "1")))
    ap.add_argument("--modes", default="4", help="comma-separated mesh sizes, e.g. 4,6,8")
    ap.add_argument("--out", default=os.path.join("results", "sweep_scaled.json"))
    args = ap.parse_args(argv)

    modes = [int(x) for x in args.modes.split(",") if x.strip()]
    out = {}
    for N in modes:
        print(f"=== N={N} (seeds={args.seeds}, epochs={args.epochs}, "
              f"nproc={args.nproc}) ===", flush=True)
        out[str(N)] = run_sweep(epochs=args.epochs, n_seeds=args.seeds, N=N, nproc=args.nproc)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nWrote {args.out}\n")
    _print_summary(out)
    return out


if __name__ == "__main__":
    main()
