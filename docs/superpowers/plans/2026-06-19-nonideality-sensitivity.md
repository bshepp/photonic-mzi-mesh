# Non-Ideality Sensitivity & Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the device non-ideality bundle to find *which* knob pushes the field-readout tasks (`unitary_fit`, `regression`) from ideal-PASS to non-ideal-AMBIGUOUS, locate the critical magnitude per knob, then attempt a physically-honest recovery and report the device-spec / schedule that reaches PASS — without weakening thresholds or leaking provenance.

**Architecture:** A new `sweep.py` module layered on top of the *unchanged* forward model, training arms, audit, and verdict logic. It reuses `experiment._make_task`, `experiment._IDEAL_PATCH`, `experiment._NONIDEAL_PATCH`, the matched init (`mesh.make_network(..., rng=123)`), and the config snapshot/restore discipline. One-at-a-time (OAT) sweeps + leave-one-out (LOO) cross-check + a data-driven recovery stage. Results print as tables and dump to `results/sweep.json`; findings are written to a dated doc.

**Tech Stack:** Python 3.13, numpy, scipy, pytest. Flat module layout at repo root (`conftest.py` puts root on `sys.path`). No new dependencies.

## Global Constraints

- **Frozen thresholds (never weaken):** `TOL_REL = 0.15`, `SIGN_MATCH_MIN = 0.95`, `RHO_MIN = 0.9`.
- **Provenance purity:** every co-located run in this study must satisfy `audit.is_pure("optical", "physical-medium") == True`. No recovery may introduce a CPU per-element correction of the update.
- **AMBIGUOUS / foreclosure is a valid result.** If no honest recovery reaches PASS, report the requirement and stop. Never manufacture a PASS.
- **No semantic change to the three training arms.** The only permitted edit to `training.py` is a backward-compatible optional `eta_schedule` arg on `train_colocated_medium` that defaults to current scalar behavior and changes no provenance tag and no step count (Task 7).
- **Do not change** `verdict.py`, `config.py` defaults, `mesh.py`, `adjoint.py`, `medium.py`, or `experiment.py`.
- **Flat imports** by bare module name (`import mesh`, `import config`, `import experiment`). Keep the flat layout.
- **House pattern:** small focused module; functions return numbers/dicts; `main()` prints a table + dumps JSON; one pytest module per source module.
- **Matched init + RNG discipline:** task construction RNG and the init network RNG must mirror `experiment.run_task` (init via `mesh.make_network(N, nblocks, nonlin, np.random.default_rng(123))`; per-run medium RNGs via explicit seeds) so sweep numbers are comparable to the headline verdict.

---

## File Structure

- `sweep.py` (new) — sensitivity sweep + recovery orchestration. Responsibilities: factor registry, single co-located run harness (with config safety + seed averaging), OAT sweep, critical-magnitude finder, leave-one-out, recovery (device-spec + η-anneal), top-level orchestration, `main()`.
- `tests/test_sweep.py` (new) — one test module mirroring `sweep.py`.
- `training.py` (modify, Task 7 only) — add backward-compatible `eta_schedule` to `train_colocated_medium`.
- `tests/test_training.py` (modify, Task 7 only) — add the backward-compat regression test for `eta_schedule`.
- `docs/findings/2026-06-19-nonideality-sensitivity.md` (new, Task 9) — Observed / Interpretation / provenance / threshold-changes.
- `docs/findings/2026-06-18-initial-verdict.md` (modify, Task 9) — add a one-line cross-link to the follow-up.
- `results/sweep.json` (generated, Task 9).

**Runtime note for implementers:** co-located runs at `N=4` are fast but not free. Tests deliberately use small `epochs` (20–150) and small `n_seeds` (2–3). The real publication run (Task 9) uses `config.EPOCHS`.

---

### Task 1: Factor registry

**Files:**
- Create: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment._IDEAL_PATCH`, `experiment._NONIDEAL_PATCH` (dicts of config overrides).
- Produces:
  - `FACTORS: dict[str, dict]` — keys `"noise"`, `"decay"`, `"saturation"`, `"dn_max"`, `"tau"`; each value has `"magnitudes"` (list, ordered ideal→worse), `"override"` (callable `magnitude -> dict` of config keys), `"stochastic"` (callable `magnitude -> bool`), `"device"` (the magnitude matching `_NONIDEAL_PATCH`), `"primary"` (bool).
  - `PRIMARY: list[str]` = `["noise", "decay", "saturation"]`.
  - `factor_patch(name: str, magnitude) -> dict` — full config patch (ideal base merged with the factor override).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sweep.py
import numpy as np
import pytest
import config
import experiment
import sweep


def test_factor_patch_device_values_match_nonideal_bundle():
    # Each primary factor at its device magnitude reproduces the NONIDEAL value(s).
    p_noise = sweep.factor_patch("noise", sweep.FACTORS["noise"]["device"])
    assert p_noise["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]

    p_decay = sweep.factor_patch("decay", sweep.FACTORS["decay"]["device"])
    assert p_decay["TAU_DECAY"] == experiment._NONIDEAL_PATCH["TAU_DECAY"]

    p_sat = sweep.factor_patch("saturation", sweep.FACTORS["saturation"]["device"])
    for k in ("N_MIN", "N_MAX", "N_REST"):
        assert p_sat[k] == pytest.approx(experiment._NONIDEAL_PATCH[k])


def test_factor_patch_ideal_end_reproduces_ideal_base():
    # The mildest (first) magnitude of a primary factor leaves the ideal base intact.
    p = sweep.factor_patch("noise", sweep.FACTORS["noise"]["magnitudes"][0])
    assert p["NOISE_STD"] == experiment._IDEAL_PATCH["NOISE_STD"]
    # Untouched keys equal the ideal base.
    assert p["TAU_DECAY"] == experiment._IDEAL_PATCH["TAU_DECAY"]


def test_primary_list_and_stochastic_flag():
    assert sweep.PRIMARY == ["noise", "decay", "saturation"]
    assert sweep.FACTORS["noise"]["stochastic"](1e-3) is True
    assert sweep.FACTORS["noise"]["stochastic"](0.0) is False
    assert sweep.FACTORS["decay"]["stochastic"](1e3) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'sweep'`.

- [ ] **Step 3: Write minimal implementation**

```python
# sweep.py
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
```

Note: the device value for `saturation` is `N_MAX = 1*2*pi = 2*pi`, `N_REST = 1*pi = pi`, `N_MIN = 0` — matching `_NONIDEAL_PATCH` exactly. `PRIMARY` is derived from the `primary` flags but the test pins the order `["noise", "decay", "saturation"]`; keep the dict in that insertion order.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): factor registry + factor_patch for OAT non-ideality sweeps"
```

---

### Task 2: Run harness (matched init, config safety, seed averaging)

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment._make_task`, `mesh.make_network`, `mesh.pack`, `mesh.unpack`, `training.train_offline`, `training.train_colocated_medium`, `audit.Audit`, `config.*`, `factor_patch` (Task 1).
- Produces:
  - `_SWEEP_ATTRS: tuple` — config attrs snapshotted/restored (superset of `experiment._CONFIG_ATTRS`, adds `"DN_MAX"`, `"TAU"`).
  - `_task_and_init(name, rng, N=config.N_MODES) -> (task_dict, init_network)`.
  - `offline_baseline(task, init, epochs, eta) -> float`.
  - `run_colocated(task, init, patch, epochs, eta, beta, rng_seed) -> {"loss": float, "pure": bool}`.
  - `_run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds) -> {"loss": float, "spread": float, "pure": bool}`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_ideal_colocated_passes_gate_and_is_pure():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=150, eta=config.ETA)
    co = sweep.run_colocated(task, init, experiment._IDEAL_PATCH,
                             epochs=150, eta=config.ETA, beta=config.BETA, rng_seed=7)
    assert co["pure"] is True
    # Under the ideal medium the co-located arm reaches the offline baseline
    # within the (frozen) tolerance gate.
    assert co["loss"] <= off * (1.0 + config.TOL_REL)


def test_run_colocated_restores_config_even_on_error(monkeypatch):
    before = {a: getattr(config, a) for a in sweep._SWEEP_ATTRS}
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))

    def boom(*a, **k):
        raise RuntimeError("forced")

    monkeypatch.setattr(sweep.training, "train_colocated_medium", boom)
    with pytest.raises(RuntimeError):
        sweep.run_colocated(task, init, experiment._NONIDEAL_PATCH,
                            epochs=5, eta=config.ETA, beta=config.BETA, rng_seed=1)
    after = {a: getattr(config, a) for a in sweep._SWEEP_ATTRS}
    assert before == after


def test_run_maybe_avg_single_vs_seed_averaged():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    # deterministic factor -> single run, spread 0
    det = sweep._run_maybe_avg(task, init, sweep.factor_patch("saturation", 8.0),
                               epochs=40, eta=config.ETA, beta=config.BETA,
                               base_seed=7, n_seeds=3)
    assert det["spread"] == 0.0
    # stochastic factor -> averaged, finite, non-negative spread
    sto = sweep._run_maybe_avg(task, init, sweep.factor_patch("noise", 1e-2),
                               epochs=40, eta=config.ETA, beta=config.BETA,
                               base_seed=7, n_seeds=3)
    assert np.isfinite(sto["loss"]) and sto["spread"] >= 0.0 and sto["pure"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k "ideal_colocated or restores_config or maybe_avg" -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute '_task_and_init'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py imports near the top
import mesh
import training
import audit as audit_mod

# add after factor_patch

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


def run_colocated(task, init, patch, epochs, eta, beta, rng_seed):
    """One co-located (Arm 3b) run under config ``patch``.

    The patch is applied around the run and ALWAYS restored (try/finally), so a
    swept config never leaks even if the run raises. Returns the final loss and
    whether the run's audit was pure ``("optical", "physical-medium")``.
    """
    snap = _snapshot()
    a = audit_mod.Audit()
    try:
        _apply(patch)
        r = training.train_colocated_medium(
            _fresh(init), task, epochs, eta, beta, a, np.random.default_rng(rng_seed))
    finally:
        _apply(snap)
    return {"loss": r["final_loss"], "pure": a.is_pure("optical", "physical-medium")}


def _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds):
    """Run ``run_colocated`` once (deterministic patch) or averaged over
    ``n_seeds`` medium RNG seeds when the patch turns noise on. Returns mean loss,
    its std (``spread``), and whether ALL runs were pure."""
    if patch.get("NOISE_STD", 0.0) > 0.0:
        losses, pures = [], []
        for s in range(n_seeds):
            r = run_colocated(task, init, patch, epochs, eta, beta, base_seed + s)
            losses.append(r["loss"])
            pures.append(r["pure"])
        return {"loss": float(np.mean(losses)), "spread": float(np.std(losses)),
                "pure": all(pures)}
    r = run_colocated(task, init, patch, epochs, eta, beta, base_seed)
    return {"loss": r["loss"], "spread": 0.0, "pure": r["pure"]}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -q`
Expected: PASS (6 tests total). The gate test may take a few seconds (150 epochs × co-located).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): co-located run harness with matched init, config snapshot/restore, seed averaging"
```

---

### Task 3: Critical-magnitude finder (pure logic)

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Produces: `critical_magnitude(rows) -> tuple | None`. `rows` is a list of dicts each with a `"magnitude"` and a `"passes"` bool, ordered ideal→worse. Returns `(last_pass_magnitude, first_fail_magnitude)` bracketing the gate crossing; `(None, first_magnitude)` if the very first row already fails; `None` if every row passes.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_critical_magnitude_brackets_crossing():
    rows = [{"magnitude": m, "passes": p} for m, p in
            [(16.0, True), (8.0, True), (4.0, True), (2.0, False), (1.0, False)]]
    assert sweep.critical_magnitude(rows) == (4.0, 2.0)


def test_critical_magnitude_none_when_all_pass():
    rows = [{"magnitude": m, "passes": True} for m in [16.0, 8.0, 4.0]]
    assert sweep.critical_magnitude(rows) is None


def test_critical_magnitude_first_fails():
    rows = [{"magnitude": 16.0, "passes": False}, {"magnitude": 8.0, "passes": False}]
    assert sweep.critical_magnitude(rows) == (None, 16.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k critical_magnitude -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'critical_magnitude'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -k critical_magnitude -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): critical_magnitude bracket finder"
```

---

### Task 4: OAT sweep over one factor

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `FACTORS`, `factor_patch`, `_run_maybe_avg`, `config.TOL_REL`.
- Produces: `sweep_factor(task, init, name, offline_loss, epochs, eta, beta, n_seeds=5, base_seed=7) -> list[dict]`. Each row: `{"magnitude", "loss", "spread", "pure", "passes"}`, ordered ideal→worse, where `passes = loss <= offline_loss * (1 + config.TOL_REL)`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_sweep_factor_saturation_degrades_field_task():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=150, eta=config.ETA)
    rows = sweep.sweep_factor(task, init, "saturation", off,
                              epochs=150, eta=config.ETA, beta=config.BETA)
    assert [r["magnitude"] for r in rows] == sweep.FACTORS["saturation"]["magnitudes"]
    assert rows[0]["passes"] is True                     # ample headroom -> within gate
    assert rows[-1]["loss"] >= rows[0]["loss"] - 1e-9    # tighter headroom is no better
    assert all(r["pure"] for r in rows)


def test_sweep_factor_noise_rows_well_formed():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    rows = sweep.sweep_factor(task, init, "noise", off, epochs=60,
                              eta=config.ETA, beta=config.BETA, n_seeds=3)
    assert [r["magnitude"] for r in rows] == sweep.FACTORS["noise"]["magnitudes"]
    assert all(np.isfinite(r["loss"]) and r["spread"] >= 0.0 for r in rows)
    assert isinstance(rows[0]["passes"], bool)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k sweep_factor -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'sweep_factor'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -k sweep_factor -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): sweep_factor OAT sweep over one non-ideality"
```

---

### Task 5: Leave-one-out cross-check

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment._NONIDEAL_PATCH`, `experiment._IDEAL_PATCH`, `FACTORS`, `PRIMARY`, `_run_maybe_avg`, `config.TOL_REL`.
- Produces: `leave_one_out(task, init, offline_loss, epochs, eta, beta, n_seeds=5, base_seed=7) -> dict`. Keys: `"full_bundle"` and `"minus_<name>"` for each `name` in `PRIMARY`; each value is `{"loss", "spread", "pure", "passes"}`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_leave_one_out_keys_and_purity():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    loo = sweep.leave_one_out(task, init, off, epochs=60,
                              eta=config.ETA, beta=config.BETA, n_seeds=2)
    assert "full_bundle" in loo
    for name in sweep.PRIMARY:
        assert f"minus_{name}" in loo
    assert all(np.isfinite(v["loss"]) for v in loo.values())
    assert all(v["pure"] for v in loo.values())


def test_leave_one_out_minus_saturation_uses_ideal_bounds():
    # Sanity: removing 'saturation' from the bundle restores the ideal index bounds
    # (this is what the helper must set internally); we verify via the patch builder.
    patch = dict(experiment._NONIDEAL_PATCH)
    for k in sweep.FACTORS["saturation"]["override"](1.0).keys():
        patch[k] = experiment._IDEAL_PATCH[k]
    assert patch["N_MAX"] == experiment._IDEAL_PATCH["N_MAX"]
    assert patch["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]  # others untouched
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k leave_one_out -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'leave_one_out'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py


def _minus_factor_patch(name):
    """Full NONIDEAL bundle with one primary factor reset to its ideal value(s)."""
    patch = dict(experiment._NONIDEAL_PATCH)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -k leave_one_out -q`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): leave-one-out bundle cross-check"
```

---

### Task 6: Device-spec recovery

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment._NONIDEAL_PATCH`, `FACTORS`, `_run_maybe_avg`, `verdict.classify`, `config.TOL_REL`.
- Produces:
  - `RECOVERY_SEQ: dict[str, list]` — improving-direction magnitudes for `"saturation"`, `"noise"`, `"decay"`.
  - `attempt_recovery(task, init, dominant, baseline, epochs, eta, beta, n_seeds=5, base_seed=7) -> dict`. `baseline` is a dict with `offline_loss`, `insitu_loss`, `colocated_loss` (ideal), `align_sign`, `align_rho` (the real measured context). Returns `{"dominant", "requirement", "trials"}` where `requirement` is the first magnitude that re-classifies to `"PASS"` (or `None`), and each trial is `{"magnitude", "loss", "pure", "verdict", "passes"}`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_attempt_recovery_structure_purity_and_classification():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=120, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery(task, init, "saturation", baseline,
                                 epochs=120, eta=config.ETA, beta=config.BETA)
    assert rec["dominant"] == "saturation"
    assert rec["requirement"] is None or rec["requirement"] in sweep.RECOVERY_SEQ["saturation"]
    assert all(t["pure"] for t in rec["trials"])
    valid = {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert all(t["verdict"] in valid for t in rec["trials"])
    # If a requirement was found, that trial must actually classify PASS.
    if rec["requirement"] is not None:
        hit = [t for t in rec["trials"] if t["magnitude"] == rec["requirement"]][0]
        assert hit["verdict"] == "PASS"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k attempt_recovery -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'attempt_recovery'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py imports
import verdict

# add to sweep.py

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
        passes = res["loss"] <= baseline["offline_loss"] * (1.0 + config.TOL_REL)
        trials.append({"magnitude": mag, "loss": res["loss"], "pure": res["pure"],
                       "verdict": v, "passes": passes})
        if v == "PASS" and requirement is None:
            requirement = mag
    return {"dominant": dominant, "requirement": requirement, "trials": trials}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -k attempt_recovery -q`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): device-spec recovery via verdict re-classification (frozen thresholds)"
```

---

### Task 7: η-anneal lever (provenance-safe algorithmic recovery)

**Files:**
- Modify: `training.py` (add backward-compatible `eta_schedule` to `train_colocated_medium`)
- Modify: `tests/test_training.py` (backward-compat regression)
- Modify: `sweep.py` (thread `eta_schedule` through the harness; add `make_anneal` + `attempt_recovery_anneal`)
- Test: `tests/test_sweep.py`

**Interfaces:**
- Produces (training):
  - `train_colocated_medium(..., eta_schedule=None)` — when `None`, behavior is byte-for-byte the current scalar behavior. When a callable `epoch_index -> eta` (or a length-`epochs` sequence), the per-epoch `eta` is taken from it; both contrastive steps in an epoch use the same `eta_t`; provenance and the 2-step structure are unchanged.
- Produces (sweep):
  - `run_colocated(..., eta_schedule=None)` and `_run_maybe_avg(..., eta_schedule=None)` — optional pass-through.
  - `make_anneal(eta0, eta1, epochs) -> callable` — geometric schedule `epoch -> eta0*(eta1/eta0)**(ep/(epochs-1))`.
  - `attempt_recovery_anneal(task, init, baseline, epochs, eta0, eta1, beta, n_seeds=5, base_seed=7) -> dict` — full NONIDEAL bundle with the η-anneal; returns `{"requirement": "eta-anneal", "eta0", "eta1", "loss", "pure", "verdict", "passes"}`.

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_training.py
import numpy as np
import mesh
import tasks
import training
import audit


def _matched_pair():
    init = mesh.make_network(4, 1, "identity", np.random.default_rng(123))
    a = mesh.unpack(*mesh.pack(init))
    b = mesh.unpack(*mesh.pack(init))
    return a, b


def test_eta_schedule_constant_callable_matches_scalar():
    task = tasks.unitary_fit_task(4, np.random.default_rng(0))
    a, b = _matched_pair()
    r1 = training.train_colocated_medium(a, task, 25, 0.05, 1e-3,
                                         audit.Audit(), np.random.default_rng(0))
    r2 = training.train_colocated_medium(b, task, 25, 0.05, 1e-3,
                                         audit.Audit(), np.random.default_rng(0),
                                         eta_schedule=lambda ep: 0.05)
    assert r2["final_loss"] == r1["final_loss"]


def test_eta_schedule_keeps_two_step_provenance():
    task = tasks.unitary_fit_task(4, np.random.default_rng(0))
    _, b = _matched_pair()
    au = audit.Audit()
    training.train_colocated_medium(b, task, 10, 0.05, 1e-3, au,
                                    np.random.default_rng(0),
                                    eta_schedule=lambda ep: 0.05 * 0.5 ** ep)
    assert au.is_pure("optical", "physical-medium")
    assert au.total() == 2 * 10 * mesh.pack(b)[0].size  # 2 steps/epoch, every shifter
```

```python
# add to tests/test_sweep.py


def test_attempt_recovery_anneal_structure_and_purity():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=80, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_anneal(task, init, baseline, epochs=80,
                                        eta0=config.ETA, eta1=config.ETA / 20.0,
                                        beta=config.BETA, n_seeds=2)
    assert rec["requirement"] == "eta-anneal"
    assert rec["pure"] is True
    assert rec["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_training.py -k eta_schedule tests/test_sweep.py -k anneal -q`
Expected: FAIL — `train_colocated_medium() got an unexpected keyword argument 'eta_schedule'`.

- [ ] **Step 3: Modify `training.py`**

In `train_colocated_medium`, add the parameter and a per-epoch resolver, then use `eta_t` in place of `eta` in all three `med.step` drives. Exact edits:

Change the signature line:

```python
def train_colocated_medium(network, task, epochs, eta, beta, audit, rng, naive=False,
                           medium_factory=None, eta_schedule=None):
```

Immediately after `vec, meta = mesh.pack(network)` (before `med = ...`), add a resolver:

```python
    def _eta_at(ep):
        # Backward-compatible: None -> the scalar eta (unchanged behavior).
        if eta_schedule is None:
            return eta
        return eta_schedule(ep) if callable(eta_schedule) else eta_schedule[ep]
```

At the top of the `for _ in range(epochs):` loop, capture the epoch index and the per-epoch eta. Change the loop header to:

```python
    for ep in range(epochs):
        eta_t = _eta_at(ep)
```

Replace the three drive expressions:
- naive branch: `med.step(drive=eta * drive * med.saturation_factor(), dt=1.0, rng=rng)` → use `eta_t`.
- supervised step 1: `-(eta / (2.0 * beta)) * g_plus * med.saturation_factor()` → `-(eta_t / (2.0 * beta)) * ...`.
- supervised step 2: `+(eta / (2.0 * beta)) * g_minus * med.saturation_factor()` → `+(eta_t / (2.0 * beta)) * ...`.

Update the docstring's `Parameters` section to document `eta_schedule` (callable `epoch -> eta` or length-`epochs` sequence; defaults to the scalar `eta`; scales drive magnitude only — provenance and the two-step structure are unchanged).

- [ ] **Step 4: Modify `sweep.py`**

Thread the optional schedule through the harness and add the anneal recovery:

```python
# replace run_colocated signature + the training call
def run_colocated(task, init, patch, epochs, eta, beta, rng_seed, eta_schedule=None):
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


# replace _run_maybe_avg signature + both run_colocated calls to pass eta_schedule
def _run_maybe_avg(task, init, patch, epochs, eta, beta, base_seed, n_seeds,
                   eta_schedule=None):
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
    verdict logic on honest baseline numbers."""
    sched = make_anneal(eta0, eta1, epochs)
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_training.py -q tests/test_sweep.py -q`
Expected: PASS (existing training tests still pass — backward compat held; new anneal test passes).

- [ ] **Step 6: Commit**

```bash
git add training.py tests/test_training.py sweep.py tests/test_sweep.py
git commit -m "feat(sweep,training): provenance-safe eta-anneal lever (backward-compatible eta_schedule)"
```

---

### Task 8: Orchestration + `main()`

**Files:**
- Modify: `sweep.py`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `experiment.run_task` (for the per-task baseline context: offline/insitu/ideal-colocated losses + alignment, guaranteeing consistency with the headline verdict), `_task_and_init`, `sweep_factor`, `critical_magnitude`, `leave_one_out`, `attempt_recovery`, `attempt_recovery_anneal`, `FACTORS`, `PRIMARY`.
- Produces:
  - `run_sweep(tasks=("unitary_fit", "regression", "parity2"), epochs=config.EPOCHS, n_seeds=5, N=config.N_MODES) -> dict` — per task: `{"verdict", "offline_loss", "factor_sweeps", "critical", "loo", "dominant", "recovery", "recovery_anneal"}`.
  - `main()` — prints the sensitivity table, the LOO table, and the recovery summary; writes `results/sweep.json`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_sweep.py


def test_run_sweep_smoke_single_task():
    out = sweep.run_sweep(tasks=("unitary_fit",), epochs=20, n_seeds=2)
    r = out["unitary_fit"]
    assert r["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert "offline_loss" in r
    assert set(r["factor_sweeps"].keys()) >= set(sweep.PRIMARY)
    assert set(r["critical"].keys()) >= set(sweep.PRIMARY)
    assert r["dominant"] in sweep.PRIMARY
    assert "full_bundle" in r["loo"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sweep.py -k run_sweep -q`
Expected: FAIL — `AttributeError: module 'sweep' has no attribute 'run_sweep'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to sweep.py imports
import json
import os

# add to sweep.py

# Field-readout tasks are the ones under investigation; parity2 is the PASS control.
_FIELD_TASKS = {"unitary_fit", "regression"}


def _baseline_from_ctx(ctx):
    """Pull the real measured baseline context out of experiment.run_task output."""
    return dict(offline_loss=ctx["offline_loss"], insitu_loss=ctx["insitu_loss"],
                colocated_loss=ctx["colocated_loss"],
                align_sign=ctx["align_sign"], align_rho=ctx["align_rho"])


def run_sweep(tasks=("unitary_fit", "regression", "parity2"),
              epochs=config.EPOCHS, n_seeds=5, N=config.N_MODES):
    """Run the full sensitivity + recovery study across the task ladder.

    For each task: reuse ``experiment.run_task`` for the headline baseline +
    alignment (identical matched init / RNG), OAT-sweep every factor, compute
    critical magnitudes, run leave-one-out, pick the dominant primary factor by
    LOO impact, then attempt device-spec + eta-anneal recovery (field tasks only).
    """
    out = {}
    for name in tasks:
        ctx = experiment.run_task(name, np.random.default_rng(0), epochs=epochs, N=N)
        task, init = _task_and_init(name, np.random.default_rng(0), N=N)
        off = ctx["offline_loss"]

        factor_sweeps, critical = {}, {}
        for fname in FACTORS:
            rows = sweep_factor(task, init, fname, off, epochs, config.ETA,
                                config.BETA, n_seeds=n_seeds)
            factor_sweeps[fname] = rows
            critical[fname] = critical_magnitude(rows)

        loo = leave_one_out(task, init, off, epochs, config.ETA, config.BETA,
                            n_seeds=n_seeds)
        # Dominant primary factor = the one whose REMOVAL most reduces loss.
        full = loo["full_bundle"]["loss"]
        dominant = max(PRIMARY, key=lambda f: full - loo[f"minus_{f}"]["loss"])

        recovery, recovery_anneal = None, None
        if name in _FIELD_TASKS:
            baseline = _baseline_from_ctx(ctx)
            recovery = attempt_recovery(task, init, dominant, baseline, epochs,
                                        config.ETA, config.BETA, n_seeds=n_seeds)
            recovery_anneal = attempt_recovery_anneal(
                task, init, baseline, epochs, config.ETA, config.ETA / 20.0,
                config.BETA, n_seeds=n_seeds)

        out[name] = {"verdict": ctx["verdict"], "offline_loss": off,
                     "factor_sweeps": factor_sweeps, "critical": critical,
                     "loo": loo, "dominant": dominant,
                     "recovery": recovery, "recovery_anneal": recovery_anneal}
    return out


def main():
    """Run the study, print tables, and write results/sweep.json."""
    out = run_sweep()
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "sweep.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nWrote {path}\n")

    for name, r in out.items():
        print(f"=== {name}  (headline verdict: {r['verdict']}, "
              f"offline={r['offline_loss']:.3e}) ===")
        print(f"{'factor':12} {'critical (last_pass -> first_fail)':36} {'dominant?':9}")
        print("-" * 60)
        for fname, crit in r["critical"].items():
            mark = "<<" if fname == r["dominant"] else ""
            print(f"{fname:12} {str(crit):36} {mark:9}")
        print(f"\nLOO (full bundle loss={r['loo']['full_bundle']['loss']:.3e}):")
        for fname in PRIMARY:
            e = r["loo"][f"minus_{fname}"]
            print(f"  minus {fname:11} loss={e['loss']:.3e}  passes={e['passes']}")
        if r["recovery"] is not None:
            rec = r["recovery"]
            print(f"\nRecovery (device-spec, dominant={rec['dominant']}): "
                  f"requirement={rec['requirement']}")
            ann = r["recovery_anneal"]
            print(f"Recovery (eta-anneal {ann['eta0']:.3g}->{ann['eta1']:.3g}): "
                  f"verdict={ann['verdict']} loss={ann['loss']:.3e} passes={ann['passes']}")
        print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sweep.py -k run_sweep -q`
Expected: PASS. (This runs `experiment.run_task` at 20 epochs plus the sweeps; allow ~10–20 s.)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: all green (existing 62 + the new sweep tests + the 2 new training tests).

- [ ] **Step 6: Commit**

```bash
git add sweep.py tests/test_sweep.py
git commit -m "feat(sweep): run_sweep orchestration + main() table/JSON output"
```

---

### Task 9: Run the study + write findings

**Files:**
- Create: `docs/findings/2026-06-19-nonideality-sensitivity.md`
- Modify: `docs/findings/2026-06-18-initial-verdict.md` (add a cross-link line)
- Generated: `results/sweep.json`

**Interfaces:**
- Consumes: `sweep.main()`.
- Produces: the findings document with **Observed** (sensitivity table per task, critical magnitudes, dominant factor, LOO table, recovery requirements) separated from **Interpretation**, plus a "who computed the update?" provenance note and an explicit "threshold changes: none" statement.

- [ ] **Step 1: Run the real study**

Run: `python sweep.py`
Expected: prints the per-task tables and `Wrote results/sweep.json`. Capture the numbers (and read `results/sweep.json`) for the findings doc. If runtime is long, it is acceptable to run `run_sweep(epochs=config.EPOCHS)` — do NOT reduce epochs for the publication numbers.

- [ ] **Step 2: Confirm provenance purity across the study**

Verify in `results/sweep.json` that every `pure` flag in every `factor_sweeps` row, every `loo` entry, and every recovery trial is `true`. If any is `false`, STOP — that is an integrity failure to investigate, not to document around.

- [ ] **Step 3: Write the findings doc**

Create `docs/findings/2026-06-19-nonideality-sensitivity.md` following the house format of `2026-06-18-initial-verdict.md`:
- `# Findings — 2026-06-19 — Non-Ideality Sensitivity & Recovery`
- `## Observed` — run command + suite status; per field-task sensitivity table (factor → critical bracket → dominant); the LOO table; the recovery results (device-spec requirement per dominant factor, e.g. headroom `m*` / noise floor `σ*` / hold-time; and the η-anneal verdict). Use the ACTUAL numbers from `results/sweep.json`. Note whether OAT and LOO agree (single dominant factor) or disagree (interaction).
- `## Interpretation` — which physical non-ideality limits field-readout and why; whether any honest recovery reaches PASS and what device/operating-point it demands; if none does, state the foreclosure honestly.
- `## Who computed the update?` — confirm every co-located run (sweeps + recovery) is `("optical","physical-medium")`-pure; the recovery introduces no CPU per-element correction; the η-anneal schedules a pre-existing CPU scalar (η) and moves no provenance tag.
- `## Threshold changes` — "None. TOL_REL=0.15, SIGN_MATCH_MIN=0.95, RHO_MIN=0.9 held throughout."

- [ ] **Step 4: Cross-link the initial verdict doc**

Add one line near the top of `docs/findings/2026-06-18-initial-verdict.md`:

```markdown
> **Follow-up:** the AMBIGUOUS field-readout verdicts are decomposed and (attempted-)recovered in
> [`2026-06-19-nonideality-sensitivity.md`](2026-06-19-nonideality-sensitivity.md).
```

- [ ] **Step 5: Run the full suite once more**

Run: `pytest -q`
Expected: all green.

- [ ] **Step 6: Commit**

```bash
git add docs/findings/2026-06-19-nonideality-sensitivity.md docs/findings/2026-06-18-initial-verdict.md results/sweep.json
git commit -m "docs(findings): non-ideality sensitivity + recovery results (dominant factor, device-spec requirement, eta-anneal)"
```

---

## Self-Review

**1. Spec coverage:**
- §1 two-stage (diagnose + recover) → Tasks 1–6 (diagnose) + Tasks 6–7 (recover) + Task 9 (report). ✓
- §1 integrity constraints (no threshold weakening, purity, AMBIGUOUS-is-valid) → Global Constraints + purity asserted in every harness path (Task 2 `run_colocated` returns `pure`; sweeps/LOO/recovery propagate it) + Task 9 Step 2 gate. ✓
- §2 three-suspect narrowing → `PRIMARY = [noise, decay, saturation]`; `dn_max`/`tau` swept as non-primary completeness factors. ✓
- §3.1 OAT scalar sweep + headroom parametrization + stochastic seed-averaging → Tasks 1, 4 + `_run_maybe_avg`. ✓
- §3.2 critical magnitude (bracket, None when never breaks) → Task 3. ✓
- §3.3 leave-one-out → Task 5. ✓
- §3.4 recovery (device-spec table + η-anneal as the one algorithmic lever; re-classify via unchanged verdict) → Tasks 6, 7. ✓
- §4 components (`sweep.py` functions, reuse of snapshot/restore, lumped medium only) → Tasks 1–8. ✓
- §5 tests (ideal-reproduces-baseline as gate-level, monotonic-where-expected, critical bracketing, provenance held, config restore leak-free) → Task 2/3/4 tests + purity propagation. ✓
- §6 deliverables (`sweep.py`, `tests/test_sweep.py`, `results/sweep.json`, findings doc, cross-link) → Tasks 1–9. ✓
- §7 out-of-scope (no PDE, no U·Σ·V†, no verdict/config/arm semantic change) → Global Constraints; only additive `eta_schedule` touches `training.py`. ✓

**2. Placeholder scan:** No TBD/TODO; every code step shows complete code; the findings prose (Task 9) is content-generation from real numbers, with the required section structure spelled out. ✓

**3. Type consistency:** `run_colocated` returns `{"loss","pure"}` (Tasks 2, 7); `_run_maybe_avg` returns `{"loss","spread","pure"}` (Tasks 2, 4, 5, 6, 7); `sweep_factor` rows add `"magnitude","passes"`; `critical_magnitude` consumes rows with `"magnitude"/"passes"` (Tasks 3, 4, 8); `attempt_recovery` returns `{"dominant","requirement","trials"}` and `attempt_recovery_anneal` returns `{"requirement","eta0","eta1","loss","pure","verdict","passes"}` (Tasks 6, 7, 8). `eta_schedule` is consistently optional/keyword across `train_colocated_medium`, `run_colocated`, `_run_maybe_avg` (Task 7). Names align across tasks. ✓
