# Design — 04 · Clean Headroom Recovery + Parallelized, N-Scaled Study (on AWS)

**Date:** 2026-06-19
**Status:** DESIGN (approved; next step `writing-plans`).
**Builds on:** `2026-06-19-nonideality-sensitivity-design.md` + its merged implementation (`sweep.py`,
the OAT/LOO/recovery machinery, `results/sweep.json`, findings
`docs/findings/2026-06-19-nonideality-sensitivity.md`). Reuses the existing forward model, training arms,
audit, and verdict logic **unchanged**.
**House AWS pattern source:** `../../../03-energy-based-ising/infra/{launch_study.py,userdata.sh}` and its
`schedule_study.py` (`multiprocessing.Pool` + `--seeds/--epochs/--nproc/--out` CLI).

---

## 1. Scope & intent

The non-ideality study left two open items. First, the **regression** device-spec recovery was confounded:
the saturation override couples the passive-decay rest point to the headroom (`N_REST = m·π` alongside
`N_MAX = m·2π`), so under active decay a wider headroom drags the index toward a distant rest point — making
the "more headroom" sweep non-monotone for the wrong reason. Second, the entire study ran at the **N=4 toy
size**; we do not know whether the field-readout foreclosure is robust as the mesh grows.

This work does three things:

1. **Clean headroom recovery** — a saturation-relief recovery that holds `N_REST` fixed at the device value
   (π) and widens only `N_MAX`, decoupling headroom from the decay target. Applied to **both** field tasks;
   plus a **joint decay×headroom** probe for `unitary_fit` (whose decay-relief residual floor is itself set
   by the m=1 saturation).
2. **Parallelize + parameterize** `sweep.py` so the study runs over a `multiprocessing.Pool` with a CLI,
   mirroring the 03 house pattern.
3. **Scale N** over `{4, 6, 8}` and run the publication-scale sweep on an AWS spot instance via a new 04
   `infra/`, to test whether the foreclosure is a fundamental result or an artifact of the toy size.

**Non-negotiable integrity constraints (inherited):**
- **No threshold weakening.** `TOL_REL=0.15`, `SIGN_MATCH_MIN=0.95`, `RHO_MIN=0.9` frozen.
- **No provenance leak.** Every co-located run keeps `audit.is_pure("optical","physical-medium") == True`.
  No CPU per-element correction of the update.
- **No semantic change** to `verdict.py`, `config.py` defaults, `mesh.py`, `adjoint.py`, `medium.py`,
  `training.py`, `experiment.py`. All new code lives in `sweep.py` / `tests/test_sweep.py` / `infra/`.
- **Foreclosure is a valid result.** If clean headroom still fails, report it honestly.
- **Cost gate.** Infra is written and `--dry-run`-validated, but **no paid instance is launched without an
  explicit user go-ahead.**

## 2. Clean headroom recovery (science)

### 2.1 The confound being removed

The existing `attempt_recovery(task, init, "saturation", …)` builds each trial from
`FACTORS["saturation"]["override"](m) = {N_MIN:0, N_MAX:m·2π, N_REST:m·π}`. With the bundle's decay active
(`TAU_DECAY=1e3`), `N_REST=m·π` places the rest point far above the operating phase range `[0,2π)` for large
`m`, so the decay term drags the index away — the non-monotone "headroom hurts" artifact. The OAT saturation
sweep is **not** affected (it runs from the ideal base where decay is off, so `N_REST` is inert).

### 2.2 New components (in `sweep.py`)

- `_headroom_patch(m, relieve_decay=False) -> dict`: start from `dict(experiment._NONIDEAL_PATCH)`; set
  `N_MIN=0.0`, `N_MAX=m*2*pi`, and **`N_REST=np.pi` (fixed device rest point, independent of `m`)**. If
  `relieve_decay`, also set `TAU_DECAY = experiment._IDEAL_PATCH["TAU_DECAY"]`. (`N_MIN` stays 0 — widen the
  range *upward* only, the "longer phase shifter, same operating point" model.)
- `HEADROOM_SEQ = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]` (improving direction; `m=1` reproduces the device
  bundle).
- `attempt_recovery_headroom(task, init, baseline, epochs, eta, beta, n_seeds=5, base_seed=7,
  relieve_decay=False) -> dict`: for each `m` in `HEADROOM_SEQ`, run `_run_maybe_avg` under
  `_headroom_patch(m, relieve_decay)`, build the honest `vin` (real `baseline` numbers; only
  `colocated_loss_nonideal` and `colocated_pure` swapped per trial), and `verdict.classify(vin)`. Returns
  `{"mode": "headroom_fixed_rest" (+"+decay" if relieve_decay), "relieve_decay": bool,
  "requirement": <first m with verdict=="PASS" or None>, "trials": [...]}`. Same structure/contract as
  `attempt_recovery`.

### 2.3 What it answers

- **Regression (clean headroom):** if still failing the gate → genuinely foreclosed (saturation relief does
  not recover it; the floor is decay), and the published non-monotonicity is confirmed an artifact. If
  passing → recoverable with a longer shifter; the published foreclosure was partly a parametrization
  artifact. Either outcome is reported honestly. Cross-check: the m=1 trial must reproduce the full-bundle
  loss; large `m` should approach (and may beat, via the sensible `N_REST=π` target) the LOO
  `minus_saturation` value.
- **unitary_fit (joint decay×headroom):** with decay relieved to ideal *and* headroom widened (fixed rest),
  test whether relieving both dominant contributors recovers it — i.e. whether the foreclosure is a
  "current device parameter set" limit rather than fundamental.

## 3. Parallelize + parameterize `sweep.py`

### 3.1 CLI (mirrors 03)

`main()` parses: `--seeds` (int, default 5), `--epochs` (default `config.EPOCHS`),
`--nproc` (default `int(os.environ.get("NPROC","1"))`), `--modes` (comma list, default `"4"`), `--out`
(default `results/sweep_scaled.json`). `if __name__ == "__main__": main()` is retained (required for the
spawn start method).

**Output-file separation (do not clobber prior findings):** the original `results/sweep.json` is the source
data for the prior nonideality-sensitivity findings doc and must be left intact. The scaled run writes to a
**distinct** file — `results/sweep_scaled.json` (the CLI default) — and the new findings doc references that.

### 3.2 Parallel architecture (job granularity, phased)

The parallel unit is **one `(task, N, section)` job** — a whole factor sweep, a LOO, a baseline, or one
recovery — not a single co-located run. Rationale: this keeps the existing, already-tested serial helpers
(`sweep_factor`, `leave_one_out`, `attempt_recovery*`) **unchanged** (each job is a thin picklable wrapper
that reconstructs its task/init and calls the helper as-is), which makes the parallel==serial determinism
guarantee trivial. With the `{4,6,8}×3-task` grid there are ~60–70 jobs, enough to saturate a 32-vCPU box;
the longest single job (a noise factor sweep or a recovery, ~100–120 co-located runs) is the wall-clock
floor at roughly a minute, which is acceptable for a one-shot study. `run_sweep(tasks, epochs, n_seeds, N,
nproc)` runs in phases:

- **Phase 1 — baselines:** `experiment.run_task(name, default_rng(0), epochs, N)` per task → headline `ctx`
  (offline/insitu/ideal-colocated losses + alignment + verdict). Dispatched over the tasks.
- **Phase 2a — sweeps + LOO:** one `_factor_job` per `(task, factor)` and one `_loo_job` per task. Reassemble
  `factor_sweeps`, `critical`, `loo`; compute `dominant`.
- **Phase 2b — recoveries (field tasks):** `_recovery_job`s — device-spec (`dominant`), clean headroom,
  joint (unitary_fit only), η-anneal. (Phase 2b follows 2a because the device-spec recovery needs
  `dominant`, which depends on the LOO results.)
- **Phase 3 — packaging (serial, cheap):** assemble the per-task result dict and the headline `verdict` from
  Phase-1 `ctx`.

### 3.3 The job workers (picklable, deterministic) and dispatch

Each job worker is a **module-level** function (picklable; safe under Windows `spawn`, which re-imports
`sweep`): `_baseline_job(name, epochs, N)`, `_factor_job(name, N, factor, offline_loss, epochs, n_seeds)`,
`_loo_job(name, N, offline_loss, epochs, n_seeds)`, and `_recovery_job(kind, name, N, baseline, dominant,
epochs, n_seeds)` (where `kind ∈ {"device","headroom","joint","anneal"}`). Each takes only **picklable
plain args** (no Network objects, no task dicts with closures), internally calls
`_task_and_init(name, np.random.default_rng(0), N)` to reconstruct its task/init deterministically (identical
to serial), and calls the corresponding existing helper unchanged. The η-anneal travels as the helper's
scalar args (`eta0, eta1`), never a closure.

A `_dispatch(func, arglist, nproc)` helper runs `[func(*a) for a in arglist]` when `nproc == 1` (the serial
path — tests and local default) and `pool.starmap(func, arglist)` over a `multiprocessing.Pool(nproc)`
otherwise. Determinism: every job reconstructs its own task/init and applies its own config (process-local
snapshot/restore inside the unchanged helpers), so results are **order-independent and identical to the
serial path** — pinned by a `nproc=2` vs `nproc=1` test. On the box, `OMP_NUM_THREADS=1` (set in
`userdata.sh`) avoids BLAS/process oversubscription.

### 3.4 Output

`main()` iterates the `--modes` grid, calling `run_sweep` per `N`, and writes `{str(N): {task: ...}}` to
`--out` as JSON (`indent=2, default=float`), then prints a compact per-(N,task) summary (verdicts,
dominant factor, recovery requirements incl. the new clean-headroom and joint rows).

## 4. Scale N

`--modes 4,6,8`. All downstream code is already N-general (`mesh`, `adjoint`, `medium`, `training`,
`experiment._make_task`, the task constructors; `parity_task` needs `N ≥ n_bits=2`). Per-N results are kept
separate so the findings can state whether the field-readout foreclosure persists, weakens, or lifts as the
mesh grows.

## 5. `infra/` (AWS, mirror 03)

- `infra/launch_study.py` — ported from `03-energy-based-ising/infra/launch_study.py`. `PREFIX =
  "photonic-mzi-mesh"`; reuse shared `BUCKET="3body-compute-290318"`, `IAM_PROFILE="3body-profile"`,
  `SECURITY_GROUP`, `KEY_NAME` by authorization; spot `c6i.8xlarge` (32 vCPU, CPU-bound numpy);
  `--upload`/`--dry-run`/`--on-demand` flags; `instance-initiated-shutdown-behavior=terminate`.
  `MODULES` = the runtime set `sweep.py` transitively imports: `sweep.py, experiment.py, config.py, mesh.py,
  tasks.py, training.py, adjoint.py, medium.py, audit.py, verdict.py, nonlinearity.py` (**not** `field_pde.py`
  — the sweep uses the lumped `Medium` only).
- `infra/userdata.sh` — ported from 03. Bootstrap (`dnf install python3-pip; pip3 install numpy`), pull code
  from `s3://BUCKET/PREFIX/code/`, run
  `NPROC=$(nproc) python3 sweep.py --seeds 20 --epochs 400 --modes 4,6,8 --nproc $(nproc) --out sweep_scaled.json`,
  upload `sweep_scaled.json` + the log to `s3://BUCKET/PREFIX/out/`, **generous watchdog (~6 h)**, `trap`-based
  log upload + `shutdown -h now` on any exit.
- **Launch gating:** the plan covers writing the files, `--upload`, and `--dry-run`. The actual
  `python infra/launch_study.py` (paid spot launch) is a **manual, user-confirmed step** — never executed by
  an implementer/agent without an explicit go-ahead. Estimated cost: c6i.8xlarge spot ≈ \$0.5–0.7/h ×
  a few hours ≈ a few dollars.

## 6. Components & data flow (summary)

New/changed in `sweep.py`: `_headroom_patch`, `HEADROOM_SEQ`, `attempt_recovery_headroom`, the picklable
per-section job workers (`_baseline_job`/`_factor_job`/`_loo_job`/`_recovery_job`) + `_dispatch`, a
parallel-aware phased `run_sweep`, a CLI `main`. New `infra/launch_study.py`,
`infra/userdata.sh`. New tests in `tests/test_sweep.py`. New findings doc. Reused unchanged: everything
else (`mesh/adjoint/medium/training/experiment/audit/verdict/config/tasks/nonlinearity`).

## 7. Testing

`tests/test_sweep.py` additions (serial path / `nproc=1`, small epochs):
- **`_headroom_patch`**: `N_REST == np.pi` for every `m` (decoupled); `N_MAX == m*2*pi`; `N_MIN == 0.0`;
  `relieve_decay=True` sets `TAU_DECAY == experiment._IDEAL_PATCH["TAU_DECAY"]` while other bundle keys (e.g.
  `NOISE_STD`) stay at NONIDEAL; `m=1` patch equals the device bundle for the saturation keys.
- **`attempt_recovery_headroom`**: structure (`mode`, `relieve_decay`, `requirement`, `trials`), all trials
  pure, verdicts in the valid set, requirement is `None` or in `HEADROOM_SEQ`; if a requirement is found that
  trial's verdict is `"PASS"`. A second call with `relieve_decay=True` returns `mode` tagged accordingly.
- **Parallel == serial determinism**: `run_sweep(tasks=("unitary_fit",), epochs=small, n_seeds=2, N=4,
  nproc=2)` returns the same losses (within exact float equality on the deterministic factors; the
  seed-averaged means equal too since seeds are fixed) as `nproc=1`. Kept tiny; if Windows Pool flakiness
  appears, the test may set `nproc=2` guarded by a spawn-safe `if __name__` and a small timeout.
- **CLI smoke**: invoking the arg parser with `--modes 4 --seeds 1 --epochs 5 --nproc 1` yields a results
  dict keyed by `"4"` with the expected task keys (exercise `run_sweep` via the programmatic entry, not a
  subprocess).
- The existing 80 tests stay green; the new recovery dicts must not break the `run_sweep` smoke test
  (update it to assert the new recovery keys exist for field tasks).

All gradient/loss numbers continue to trace to the existing finite-difference-anchored adjoint; this work
adds no gradient math.

## 8. Deliverables

- `sweep.py` (clean headroom recovery + parallel/CLI refactor), `tests/test_sweep.py`.
- `infra/launch_study.py`, `infra/userdata.sh`.
- `results/sweep_scaled.json` — the at-scale (`{4,6,8}`) results, produced on AWS (or locally for `N=4` as a
  smoke). The original `results/sweep.json` is left untouched.
- `docs/findings/2026-06-19-headroom-recovery-and-scaling.md` (date set to actual completion date when
  written) — **Observed** (clean-headroom vs confounded
  comparison for regression; joint probe for unitary_fit; per-N verdict/dominant/recovery tables across
  `{4,6,8}`) separated from **Interpretation** (is the foreclosure robust to mesh size? did clean headroom or
  joint relief lift it?), plus the standard "who computed the update?" provenance note and "threshold
  changes: none". Cross-link from the prior findings doc.
- A short note that the AWS run is reproducible via `infra/` (commands recorded in the findings doc).

## 9. Out of scope (YAGNI)

- The `field_pde.FieldMedium` backend and the `U·Σ·V†` path.
- Any change to `verdict.py`, `config.py` defaults, or the training arms.
- A full 2-D factorial recovery (the joint probe is a single targeted 1-D sweep with decay relieved, not a
  grid).
- Multi-instance / Batch / distributed orchestration — one spot instance with a process Pool, exactly like
  03.
- Standing up new AWS resources — reuse the shared `3body` bucket/IAM/SG/key.
