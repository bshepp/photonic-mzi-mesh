# Clean Headroom Recovery + Parallelized, N-Scaled Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a clean (N_REST-decoupled) headroom recovery to the non-ideality sweep, parallelize + parameterize `sweep.py` over a process Pool with a CLI, and add an `infra/` to run the study at N∈{4,6,8} on an AWS spot instance — to decide whether the field-readout foreclosure is a parametrization artifact and whether it is robust to mesh size.

**Architecture:** All new logic lives in `sweep.py` (+ `tests/test_sweep.py`) and a new `infra/`. The clean-headroom recovery is a sibling of the existing `attempt_recovery`; the parallel refactor wraps the *unchanged* serial helpers (`sweep_factor`, `leave_one_out`, `attempt_recovery*`) in picklable per-`(task,N,section)` job functions dispatched serially (`nproc=1`) or via `multiprocessing.Pool`. The AWS infra mirrors `03-energy-based-ising/infra/` and reuses shared `3body` cloud resources.

**Tech Stack:** Python 3.13, numpy, pytest, `multiprocessing`. AWS via the `aws` CLI (only on the launch path, never in tests). Flat module layout at repo root.

## Global Constraints

- **Frozen thresholds (never weaken):** `TOL_REL = 0.15`, `SIGN_MATCH_MIN = 0.95`, `RHO_MIN = 0.9`.
- **Provenance purity:** every co-located run keeps `audit.is_pure("optical","physical-medium") == True`. No CPU per-element correction of the update.
- **No semantic change** to `verdict.py`, `config.py` defaults, `mesh.py`, `adjoint.py`, `medium.py`, `training.py`, `experiment.py`. New code only in `sweep.py`, `tests/`, `infra/`.
- **Output-file separation:** the scaled run writes `results/sweep_scaled.json`; the original `results/sweep.json` (prior findings' source) is left untouched.
- **Determinism:** parallel results MUST equal serial results — every job reconstructs its task/init from fixed seeds (`np.random.default_rng(0)` for task, `123` for init) and does process-local config snapshot/restore.
- **Cost gate:** infra is written, `--upload`-able, and `--dry-run`-validated, but **no paid spot instance is launched without an explicit user go-ahead** (it reuses the shared `3body` bucket/IAM/key and costs money).
- **Clean-headroom invariant:** `_headroom_patch` holds `N_REST = np.pi` fixed for ALL `m` (decoupled from headroom), widening only `N_MAX = m·2π` (and `N_MIN = 0`).
- **Flat imports** by bare module name. House pattern: small focused module; `main()` prints a table + dumps JSON; one pytest module per source module.

---

## File Structure

- `sweep.py` (modify) — add clean-headroom recovery (`_headroom_patch`, `HEADROOM_SEQ`, `attempt_recovery_headroom`); add picklable job wrappers + `_dispatch`; rewrite `run_sweep` to phased parallel dispatch with an `nproc` param; replace `main()` with an argparse CLI + `--modes` loop + `_print_summary`.
- `tests/test_sweep.py` (modify) — clean-headroom tests; parallel==serial determinism test; updated smoke test; CLI smoke test.
- `infra/launch_study.py` (create) — spot-launch script ported from 03.
- `infra/userdata.sh` (create) — instance bootstrap ported from 03.
- `tests/test_infra.py` (create) — light infra sanity (MODULES exist, PREFIX, dry-run, userdata content).
- `docs/findings/2026-06-19-headroom-recovery-and-scaling.md` (create, Task 5; date = actual completion date) — Observed/Interpretation.
- `docs/findings/2026-06-19-nonideality-sensitivity.md` (modify, Task 5) — one-line cross-link.
- `results/sweep_scaled.json` (generated).

**Runtime note:** tests use `nproc=1` (serial) and tiny `epochs`, except one small `nproc=2` determinism test. The real publication run uses the AWS box.

---

### Task 1: Clean (N_REST-decoupled) headroom recovery

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment._NONIDEAL_PATCH`, `experiment._IDEAL_PATCH`, `_run_maybe_avg`, `verdict.classify`, `config.TOL_REL`, `np`.
- Produces:
  - `HEADROOM_SEQ = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]`.
  - `_headroom_patch(m, relieve_decay=False) -> dict`.
  - `attempt_recovery_headroom(task, init, baseline, epochs, eta, beta, n_seeds=5, base_seed=7, relieve_decay=False) -> {"mode", "relieve_decay", "requirement", "trials"}` (trials: `{"magnitude","loss","pure","verdict","passes"}`).

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_sweep.py


def test_headroom_patch_holds_rest_fixed():
    for m in sweep.HEADROOM_SEQ:
        p = sweep._headroom_patch(m)
        assert p["N_REST"] == pytest.approx(np.pi)            # decoupled from m
        assert p["N_MAX"] == pytest.approx(m * 2.0 * np.pi)
        assert p["N_MIN"] == 0.0
        # the rest of the bundle stays at device values
        assert p["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]
        assert p["TAU_DECAY"] == experiment._NONIDEAL_PATCH["TAU_DECAY"]


def test_headroom_patch_m1_matches_device_saturation_keys():
    p = sweep._headroom_patch(1.0)
    assert p["N_MAX"] == pytest.approx(experiment._NONIDEAL_PATCH["N_MAX"])
    assert p["N_REST"] == pytest.approx(experiment._NONIDEAL_PATCH["N_REST"])
    assert p["N_MIN"] == experiment._NONIDEAL_PATCH["N_MIN"]


def test_headroom_patch_relieve_decay_sets_ideal_decay():
    p = sweep._headroom_patch(4.0, relieve_decay=True)
    assert p["TAU_DECAY"] == experiment._IDEAL_PATCH["TAU_DECAY"]
    assert p["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]   # noise still device
    assert p["N_REST"] == pytest.approx(np.pi)


def test_attempt_recovery_headroom_structure_and_purity():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=80, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_headroom(task, init, baseline, epochs=80,
                                          eta=config.ETA, beta=config.BETA, n_seeds=2)
    assert rec["mode"] == "headroom_fixed_rest"
    assert rec["relieve_decay"] is False
    assert rec["requirement"] is None or rec["requirement"] in sweep.HEADROOM_SEQ
    assert all(t["pure"] for t in rec["trials"])
    valid = {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert all(t["verdict"] in valid for t in rec["trials"])
    if rec["requirement"] is not None:
        hit = [t for t in rec["trials"] if t["magnitude"] == rec["requirement"]][0]
        assert hit["verdict"] == "PASS"


def test_attempt_recovery_headroom_joint_mode_tag():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_headroom(task, init, baseline, epochs=60,
                                          eta=config.ETA, beta=config.BETA,
                                          n_seeds=2, relieve_decay=True)
    assert rec["mode"] == "headroom_fixed_rest+decay"
    assert rec["relieve_decay"] is True
    assert all(t["pure"] for t in rec["trials"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_sweep.py -k headroom -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'HEADROOM_SEQ'` / `_headroom_patch`.

- [ ] **Step 3: Write minimal implementation**

Add to `sweep.py` (after the `attempt_recovery` / `RECOVERY_SEQ` block; `verdict` and `np` are already imported):

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_sweep.py -k headroom -q`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): clean (N_REST-decoupled) headroom recovery + joint decay+headroom probe"
```

---

### Task 2: Parallelize `run_sweep` (picklable jobs + Pool dispatch)

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment.run_task`, `_task_and_init`, `sweep_factor`, `leave_one_out`, `attempt_recovery`, `attempt_recovery_headroom`, `attempt_recovery_anneal`, `critical_magnitude`, `_baseline_from_ctx`, `FACTORS`, `PRIMARY`, `_FIELD_TASKS`, `config`.
- Produces:
  - module-level picklable jobs: `_baseline_job(name, epochs, N)`, `_factor_job(name, N, factor, offline_loss, epochs, n_seeds)`, `_loo_job(name, N, offline_loss, epochs, n_seeds)`, `_recovery_job(kind, name, N, baseline, dominant, epochs, n_seeds)` with `kind ∈ {"device","headroom","joint","anneal"}`.
  - `_dispatch(func, arglist, nproc)`.
  - `run_sweep(tasks=("unitary_fit","regression","parity2"), epochs=config.EPOCHS, n_seeds=5, N=config.N_MODES, nproc=1)` → per-task dict now also carrying `recovery_headroom`, `recovery_joint`.

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_sweep.py


def test_run_sweep_smoke_single_task():   # REPLACES the existing smoke test of this name
    out = sweep.run_sweep(tasks=("unitary_fit",), epochs=20, n_seeds=2)
    r = out["unitary_fit"]
    assert r["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert "offline_loss" in r
    assert set(r["factor_sweeps"].keys()) >= set(sweep.PRIMARY)
    assert set(r["critical"].keys()) >= set(sweep.PRIMARY)
    assert r["dominant"] in sweep.PRIMARY
    assert "full_bundle" in r["loo"]
    # new recovery modes (unitary_fit is a field task)
    assert r["recovery"] is not None
    assert r["recovery_headroom"]["mode"] == "headroom_fixed_rest"
    assert r["recovery_joint"]["mode"] == "headroom_fixed_rest+decay"
    assert r["recovery_anneal"]["requirement"] == "eta-anneal"


def test_run_sweep_parallel_matches_serial():
    serial = sweep.run_sweep(tasks=("unitary_fit",), epochs=8, n_seeds=2, N=4, nproc=1)
    parallel = sweep.run_sweep(tasks=("unitary_fit",), epochs=8, n_seeds=2, N=4, nproc=2)
    rs, rp = serial["unitary_fit"], parallel["unitary_fit"]
    for f in sweep.FACTORS:
        ls = [row["loss"] for row in rs["factor_sweeps"][f]]
        lp = [row["loss"] for row in rp["factor_sweeps"][f]]
        assert ls == lp                         # parallel must be bit-identical to serial
    assert rs["dominant"] == rp["dominant"]
    for k in rs["loo"]:
        assert rs["loo"][k]["loss"] == rp["loo"][k]["loss"]
```

Note: if `nproc=2` losses differ from serial only in the last bits (BLAS multithreading across processes), change the three `==` loss comparisons to `pytest.approx(rel=1e-9)` and add a one-line comment that the scientific guarantee is unaffected. At N=4 they should be bit-identical.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_sweep.py -k "run_sweep" -q`
Expected: FAIL — `run_sweep() got an unexpected keyword argument 'nproc'` and missing `recovery_headroom`.

- [ ] **Step 3: Add the import and the job/dispatch functions**

Add near the top of `sweep.py` (with the other imports):

```python
import multiprocessing as mp
```

Add (just above the current `run_sweep`):

```python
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
    and order-independent.
    """
    if nproc == 1:
        return [func(*a) for a in arglist]
    with mp.Pool(nproc) as pool:
        return pool.starmap(func, arglist)
```

- [ ] **Step 4: Replace `run_sweep` with the phased parallel version**

Replace the entire current `run_sweep` function body with:

```python
def run_sweep(tasks=("unitary_fit", "regression", "parity2"),
              epochs=config.EPOCHS, n_seeds=5, N=config.N_MODES, nproc=1):
    """Run the full sensitivity + recovery study for one mesh size ``N``.

    Phased so the work parallelizes over ``nproc`` processes at the
    (task, section) granularity while staying byte-identical to the serial path:
    Phase 1 baselines (``experiment.run_task``), Phase 2a factor sweeps + LOO
    (-> critical, dominant), Phase 2b recoveries for the field tasks (device-spec
    on the dominant factor, clean headroom, joint decay+headroom for unitary_fit,
    and the eta-anneal), Phase 3 packaging.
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
            if name == "unitary_fit":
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_sweep.py -k "run_sweep" -q`
Expected: PASS (smoke + determinism). The determinism test spins up a 2-process Pool; allow ~10–20 s.

- [ ] **Step 6: Run the full sweep test module**

Run: `python -m pytest tests/test_sweep.py -q`
Expected: all green (the old smoke test was replaced in place; no duplicate name).

- [ ] **Step 7: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): parallelize run_sweep over a process Pool (picklable per-section jobs, nproc param, parallel==serial)"
```

---

### Task 3: CLI `main` (`--seeds/--epochs/--nproc/--modes/--out`) + N-grid loop

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `run_sweep`, `PRIMARY`, `json`, `os`.
- Produces: `main(argv=None) -> dict` (results keyed by `str(N)`); `_print_summary(out)`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_main_cli_smoke(tmp_path):
    outp = tmp_path / "scaled.json"
    res = sweep.main(["--modes", "4", "--seeds", "1", "--epochs", "5",
                      "--nproc", "1", "--out", str(outp)])
    assert "4" in res
    assert set(res["4"].keys()) == {"unitary_fit", "regression", "parity2"}
    import json as _json
    saved = _json.loads(outp.read_text())
    assert "4" in saved and "unitary_fit" in saved["4"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_sweep.py -k cli_smoke -q`
Expected: FAIL — `main()` takes no argument / writes the wrong shape.

- [ ] **Step 3: Replace `main` and add `_print_summary`**

Replace the current `main()` (and keep the `if __name__ == "__main__": main()` guard) with:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_sweep.py -k cli_smoke -q`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest -q`
Expected: all green (existing 80 + the new sweep tests).

- [ ] **Step 6: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): argparse CLI (--seeds/--epochs/--nproc/--modes/--out) + N-grid loop + summary"
```

---

### Task 4: AWS `infra/` (mirror 03, reuse shared resources)

**Files:**
- Create: `infra/launch_study.py`
- Create: `infra/userdata.sh`
- Test: `tests/test_infra.py`

**Interfaces:**
- Produces: `infra/launch_study.py` with module constants `MODULES` (list), `PREFIX = "photonic-mzi-mesh"`, `BUCKET`, and a `main()` honoring `--upload/--dry-run/--on-demand`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_infra.py
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_launch():
    spec = importlib.util.spec_from_file_location(
        "launch_study", os.path.join(ROOT, "infra", "launch_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launch_modules_exist_and_prefix():
    mod = _load_launch()
    assert mod.PREFIX == "photonic-mzi-mesh"
    assert "field_pde.py" not in mod.MODULES          # sweep uses the lumped Medium only
    assert "sweep.py" in mod.MODULES
    for m in mod.MODULES:
        assert os.path.exists(os.path.join(ROOT, m)), f"missing runtime module {m}"


def test_launch_dry_run_does_not_call_aws():
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "infra", "launch_study.py"), "--dry-run"],
        capture_output=True, text=True)
    assert res.returncode == 0
    assert "DRY RUN" in res.stdout


def test_userdata_runs_scaled_sweep():
    with open(os.path.join(ROOT, "infra", "userdata.sh"), encoding="utf-8") as f:
        ud = f.read()
    assert "sweep.py" in ud
    assert "sweep_scaled.json" in ud
    assert "OMP_NUM_THREADS" in ud
    assert "--modes 4,6,8" in ud
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_infra.py -q`
Expected: FAIL — `infra/launch_study.py` does not exist.

- [ ] **Step 3: Create `infra/launch_study.py`**

```python
#!/usr/bin/env python3
"""Launch one AWS spot instance to run the photonic-mzi-mesh non-ideality study
at scale (N in {4,6,8}). Ported + adapted from 03-energy-based-ising/infra/launch_study.py
(house AWS pattern); reuses the siblings' shared resources (bucket/IAM/SG/key) by
user authorization.

Usage:
    python infra/launch_study.py --upload      # sync runtime modules to S3
    python infra/launch_study.py --dry-run     # show planned launch, do nothing
    python infra/launch_study.py               # spot launch (default)
    python infra/launch_study.py --on-demand
"""
import argparse
import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "userdata.sh")

AMI = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
KEY_NAME = "3body-compute2"
SECURITY_GROUP = "sg-01db2d9932427a00a"
IAM_PROFILE = "3body-profile"
INSTANCE_TYPE = "c6i.8xlarge"             # 32 vCPU compute-optimized; CPU-bound numpy
JOB_NAME = "photonic-mzi-mesh-nonideality-study"
BUCKET = "3body-compute-290318"
PREFIX = "photonic-mzi-mesh"

# Runtime modules the study imports (uploaded flat to s3://BUCKET/PREFIX/code/).
# field_pde.py is intentionally excluded -- the sweep uses the lumped Medium only.
MODULES = ["sweep.py", "experiment.py", "config.py", "mesh.py", "tasks.py",
           "training.py", "adjoint.py", "medium.py", "audit.py", "verdict.py",
           "nonlinearity.py"]


def upload_code():
    for m in MODULES:
        src = os.path.join(ROOT, m)
        dst = f"s3://{BUCKET}/{PREFIX}/code/{m}"
        print(f"upload {m} -> {dst}")
        subprocess.run(["aws", "s3", "cp", src, dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="sync runtime modules to S3, then exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-demand", action="store_true", help="on-demand instead of spot")
    args = ap.parse_args()

    if args.upload:
        upload_code()
        return

    with open(TEMPLATE, "r", encoding="utf-8") as f:
        userdata = f.read()
    ud_b64 = base64.b64encode(userdata.encode("utf-8")).decode("ascii")

    cmd = [
        "aws", "ec2", "run-instances",
        "--image-id", AMI,
        "--instance-type", INSTANCE_TYPE,
        "--key-name", KEY_NAME,
        "--security-group-ids", SECURITY_GROUP,
        "--iam-instance-profile", f"Name={IAM_PROFILE}",
        "--user-data", ud_b64,
        "--tag-specifications",
        f"ResourceType=instance,Tags=[{{Key=Name,Value={JOB_NAME}}}]",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if not args.on_demand:
        cmd.extend(["--instance-market-options", json.dumps({
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate"},
        })])

    if args.dry_run:
        market = "on-demand" if args.on_demand else "SPOT"
        print(f"[DRY RUN] would launch {INSTANCE_TYPE} ({market}) for {JOB_NAME}")
        print(f"  userdata = {len(userdata)} bytes; results -> s3://{BUCKET}/{PREFIX}/out/")
        return

    market = "on-demand" if args.on_demand else "SPOT"
    print(f"Launching {INSTANCE_TYPE} ({market}) for {JOB_NAME}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: {res.stderr.strip()}")
        raise SystemExit(1)
    iid = res.stdout.strip()
    print(f"Instance: {iid}")
    print(f"Watch:  aws ec2 describe-instances --instance-ids {iid} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text")
    print(f"Result: aws s3 ls s3://{BUCKET}/{PREFIX}/out/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Create `infra/userdata.sh`**

```bash
#!/bin/bash
# Ported + adapted from 03-energy-based-ising/infra/userdata.sh (house AWS pattern).
set -x
exec > /var/log/mzi-sweep.log 2>&1

# Hard watchdog: terminate within 6 h no matter what happens below.
( sleep 21600; shutdown -h now ) &

# Avoid BLAS/process oversubscription -- one numpy thread per pool worker.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUCKET=3body-compute-290318
PREFIX=photonic-mzi-mesh

cleanup() {
  aws s3 cp /var/log/mzi-sweep.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
trap cleanup EXIT

dnf install -y python3-pip
pip3 install numpy

mkdir -p /opt/mzi && cd /opt/mzi
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

NPROC=$(nproc) python3 sweep.py --seeds 20 --epochs 400 --modes 4,6,8 --nproc $(nproc) --out sweep_scaled.json
aws s3 cp /opt/mzi/sweep_scaled.json s3://$BUCKET/$PREFIX/out/sweep_scaled.json
# trap(EXIT) uploads the log and terminates the instance.
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_infra.py -q`
Expected: PASS (3 tests).

- [ ] **Step 6: Commit**

```bash
git add infra/launch_study.py infra/userdata.sh tests/test_infra.py
git commit -m "feat(infra): AWS spot launcher + userdata for the scaled N-sweep (mirror 03; reuse shared 3body resources)"
```

---

### Task 5: Local N=4 validation run + findings doc

**Files:**
- Generated: `results/sweep_scaled.json` (N=4 for now)
- Create: `docs/findings/2026-06-19-headroom-recovery-and-scaling.md` (use the actual run date)
- Modify: `docs/findings/2026-06-19-nonideality-sensitivity.md` (cross-link)

**Interfaces:**
- Consumes: `sweep.main`.

- [ ] **Step 1: Run the N=4 study locally**

Run: `python sweep.py --modes 4 --seeds 5 --epochs 400 --nproc 1`
(Serial `nproc=1` avoids any Windows Pool friction for this one-mode validation; it is a few minutes.)
Expected: prints the N=4 summary and `Wrote results/sweep_scaled.json`.

- [ ] **Step 2: Confirm provenance purity (integrity gate)**

Inspect `results/sweep_scaled.json`: every `pure` flag in every `factor_sweeps` row, `loo` entry, and every recovery trial (`recovery`, `recovery_headroom`, `recovery_joint`, `recovery_anneal`) must be `true`. If any is `false`, STOP and report it — that is an integrity failure to investigate, not document around.

- [ ] **Step 3: Write the findings doc**

Create `docs/findings/2026-06-19-headroom-recovery-and-scaling.md` (rename the date prefix to the actual completion date) following the house format of `docs/findings/2026-06-19-nonideality-sensitivity.md`:
- `## Observed` — run command + suite status; **regression**: a side-by-side table of the *confounded* device-spec saturation recovery (from the prior `results/sweep.json`) vs the *clean* headroom recovery (from `results/sweep_scaled.json`) at N=4 — magnitudes, losses, `passes`, and whether the clean sweep is monotone and whether it reaches the gate; compare the large-`m` clean value to the LOO `minus_saturation` value. **unitary_fit**: the joint decay+headroom probe table (does relieving both dominant contributors reach PASS?). Use the ACTUAL numbers from the JSON.
- `## Interpretation` — Is the regression non-monotonicity an artifact (does the clean sweep behave monotonically)? Is regression genuinely foreclosed (clean headroom still fails) or recoverable (it passes)? Does unitary_fit recover under joint relief — i.e. is the foreclosure a current-parameter-set limit rather than fundamental? State the **cross-N {6,8} result as PENDING the AWS run** (a clearly marked placeholder subsection to be filled after the box run).
- `## Who computed the update?` — every co-located run (sweeps + all recoveries) is `(optical, physical-medium)`-pure; the clean-headroom and joint recoveries only change config magnitudes (`N_MAX`, `N_REST`, `TAU_DECAY`) within the snapshot/restore harness — no CPU per-element correction.
- `## Reproducibility` — the exact `python sweep.py --modes ... ` command and the `infra/` path for the AWS run.
- `## Threshold changes` — "None. TOL_REL=0.15, SIGN_MATCH_MIN=0.95, RHO_MIN=0.9 held throughout."

- [ ] **Step 4: Cross-link the prior findings doc**

Add one line near the top of `docs/findings/2026-06-19-nonideality-sensitivity.md`:

```markdown
> **Follow-up:** the saturation-recovery confound (N_REST=m·π) is removed and the foreclosure re-tested
> at scale (N∈{4,6,8}) in [`2026-06-19-headroom-recovery-and-scaling.md`](2026-06-19-headroom-recovery-and-scaling.md).
```

- [ ] **Step 5: Run the full suite once more**

Run: `python -m pytest -q`
Expected: all green.

- [ ] **Step 6: Commit**

```bash
git add results/sweep_scaled.json docs/findings/2026-06-19-headroom-recovery-and-scaling.md docs/findings/2026-06-19-nonideality-sensitivity.md
git commit -m "docs(findings): N=4 clean-headroom vs confounded recovery + joint probe (cross-N {6,8} pending AWS)"
```

---

## Post-implementation: AWS scaled run (MANUAL, user-gated)

**Not a TDD task. Do NOT launch a paid instance without an explicit user go-ahead.** After Tasks 1–5 are merged (or on the branch), with the user's confirmation:

1. `aws sts get-caller-identity` — confirm credentials/account.
2. `python infra/launch_study.py --upload` — sync the runtime modules to `s3://3body-compute-290318/photonic-mzi-mesh/code/`.
3. `python infra/launch_study.py --dry-run` — sanity-check the planned launch.
4. **[await explicit user "go"]** `python infra/launch_study.py` — spot launch.
5. Poll: `aws ec2 describe-instances ...` / `aws s3 ls s3://3body-compute-290318/photonic-mzi-mesh/out/`.
6. On completion: `aws s3 cp s3://.../out/sweep_scaled.json results/sweep_scaled.json`, re-verify all `pure` flags true, fill the **cross-N {4,6,8}** section of the findings doc with the real numbers, and commit. Inspect `run.log` if anything looks off.

---

## Self-Review

**1. Spec coverage:**
- §2 clean headroom recovery (`_headroom_patch` fixed `N_REST`, `attempt_recovery_headroom`, joint via `relieve_decay`) → Task 1. ✓
- §3 parameterize + parallelize (job granularity, `_dispatch`, phased `run_sweep`, `nproc`, CLI) → Tasks 2, 3. ✓
- §3.1 output-file separation (`results/sweep_scaled.json` default; original untouched) → Task 3 (`--out` default) + Task 5 (writes scaled). ✓
- §4 scale N {4,6,8} → Task 3 `--modes` loop; Task 5 local N=4; AWS step {4,6,8}. ✓
- §5 infra mirror 03, MODULES (no field_pde), launch gate → Task 4 + Post-implementation. ✓
- §6 components → Tasks 1–4. ✓
- §7 tests (`_headroom_patch`, recovery structure/purity, parallel==serial, CLI smoke, existing green) → Tasks 1–4 tests. ✓
- §8 deliverables (sweep.py, infra, sweep_scaled.json, findings, cross-link) → Tasks 1–5. ✓
- §9 out-of-scope (no field_pde/U·Σ·V†, no verdict/config/arm change, no factorial, single instance, reuse shared resources) → Global Constraints + Task 4 MODULES. ✓
- Integrity (frozen thresholds, purity, honest findings) → Global Constraints + Task 1/5 + Task 5 Step 2 gate. ✓

**2. Placeholder scan:** No TBD/TODO; every code step has complete code; findings prose (Task 5) is content-generation from real numbers with the section structure spelled out and the {6,8} portion explicitly marked pending the user-gated AWS run.

**3. Type consistency:** `attempt_recovery_headroom` returns `{"mode","relieve_decay","requirement","trials"}` (Task 1) consumed by `_recovery_job` kinds `headroom`/`joint` and surfaced as `recovery_headroom`/`recovery_joint` (Task 2), asserted in the smoke test (Task 2) and printed (Task 3). Job functions take only picklable args and return `(name, …)` tuples consumed by `run_sweep`'s reassembly (Task 2). `run_sweep(..., nproc=1)` and `main(argv=None)` signatures are consistent across Tasks 2–3 and tests. `_headroom_patch(m, relieve_decay=False)` signature matches all call sites. ✓
