# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install -r requirements.txt   # numpy, scipy, pytest

pytest -q                         # full suite (one test module per source module)
pytest tests/test_training.py -q  # single module
pytest tests/test_training.py::test_name -q   # single test

python experiment.py              # run the task ladder x arms -> verdict table (stdout) + results/experiment.json
```

There is no build step, linter, or type checker configured. Modules live at the repo root (not a package);
`conftest.py` inserts the root onto `sys.path` so tests and modules import each other by bare name
(`import mesh`, `import adjoint`, ...). Keep that flat layout.

## The one question this repo exists to answer

> **Who computes the weight update — the medium's own physics, or a CPU?**

A programmable MZI mesh trivially realizes any unitary (Clements decomposition) and, with a nonlinearity,
an optical neural net — that part is cheap complex linear algebra. The whole point of the project is
*learning*: a real **PASS** requires the gradient to be physically measurable AND the parameter update to
be integrated by a self-adapting medium (not written by a CPU), AND to survive device non-idealities.

Every result is tagged on **two independent axes** by `audit.py`:

| Arm | gradient_source | write_mechanism | verdict meaning |
|---|---|---|---|
| 1 — offline backprop | `cpu` | `electronic` | the "CPU computes it" control |
| 2 — in-situ adjoint | `optical` | `electronic` | gradient physical, write not → **BOUNDARY** |
| 3 — self-adapting medium | `optical` | `physical-medium` | medium integrates the update → **PASS candidate** |

`Audit.is_pure("optical", "physical-medium")` gating the PASS verdict is load-bearing: if any update leaks
a `cpu`/`electronic` tag, the verdict downgrades. Do not record provenance loosely.

## Architecture / data flow

`experiment.run_task(name)` is the spine. For each task it trains **five runs** and classifies a verdict:

1. `training.train_offline`          — Arm 1 (`cpu`/`electronic`)
2. `training.train_insitu_adjoint`   — Arm 2 (`optical`/`electronic`)
3. `training.train_colocated_medium` — Arm 3b IDEAL (non-idealities off, `_IDEAL_PATCH`)
4. `training.train_colocated_medium` — Arm 3b NON-IDEAL (`_NONIDEAL_PATCH`)
5. `training.train_colocated_medium(naive=True)` — Arm 3a control (unsupervised drive)

All five share one matched init (`mesh.make_network(..., rng=123)`, deep-copied per run via `pack`/`unpack`).
The module layering:

- **`mesh.py`** — the physical forward model. `build_unitary` composes a Clements rectangular mesh of 2x2
  `mzi(theta, phi)` blocks + an output phase screen. `forward` runs blocks (linear map → nonlinearity) and
  **caches per-block fields** (`psi_in`, `psi_lin`, `M`) — the adjoint pass depends on this cache.
  `pack`/`unpack` flatten a `Network` to/from a vector with a fixed order: **`[thetas, phis, out_phases,
  (log_sigma if use_sigma)]` per block**. Every gradient and drive vector in the codebase is in this order.
- **`adjoint.py`** — gradients, all reusing `_offline_core` / `_insitu_core` (reverse walk over the cache).
  `finite_diff_grad` is ground truth; `offline_grad*` is the analytic adjoint; `insitu_grad*` computes the
  SAME numbers but derives output-phase gradients from **measurable quadrature interference**
  (`interference_overlap`: `|E_fwd - i·E_adj|² - |E_fwd|² - |E_adj|² = 2·Im(conj(E_fwd)·E_adj)`), proving the
  gradient is physically available. `*_scaled` variants scale the injected adjoint source by `beta` — the
  vector scales exactly linearly in `beta`, which is what makes the contrastive netting below work.
- **`medium.py`** — `Medium`, the lumped self-adapting index. `step` integrates
  `dn/dt = drive/TAU − (n−N_REST)/TAU_DECAY + noise`, clipped to `[N_MIN, N_MAX]`; `phase()` reads index out
  as phase (`PHASE_PER_INDEX == 1` ⇒ index *is* phase in radians). `saturation_factor()` gates growth near
  the period boundary.
- **`field_pde.py`** — `FieldMedium`, a spatially-resolved photorefractive backend (1-D diffusion PDE per
  shifter). It **duck-types the `Medium` seam** (`phase`/`saturation_factor`/`step`) and is passed via
  `train_colocated_medium(..., medium_factory=...)`. In the fast-diffusion limit it reduces to `Medium`.
  Forward-Euler diffusion is only CFL-stable for `D·dt ≤ 0.5` (default `D=1, dt=1` is fine; large `D` needs small `dt`).
- **`tasks.py`** — task dicts (`unitary_fit`, `regression` → `kind="field"`; `parity2`, `multiclass` →
  `kind="intensity"`). Each owns its `loss` closure (and `accuracy` where applicable). `kind` dispatches
  which gradient/drive functions get called everywhere downstream.
- **`verdict.py` / `config.py`** — `classify` applies the pre-registered thresholds (`TOL_REL`,
  `SIGN_MATCH_MIN`, `RHO_MIN`). `config.py` is the single source of all tunable numbers.

## Invariants that are easy to break (and load-bearing)

- **The contrastive difference must be netted *physically*, not on the CPU** (spec §3 commitment 2). In
  `train_colocated_medium` the supervised arm takes two raw interference readings `g_plus` (at `+beta`) and
  `g_minus` (at `-beta`) **at the same network, without updating between them**, then integrates them as
  **two opposite-coupling `med.step` calls**. The index physically accumulates `−(eta/2β)·(g_plus − g_minus)`;
  no `g_plus − g_minus` vector is ever formed. Forming that subtraction on the CPU would collapse PASS →
  BOUNDARY. This is why there are two `audit.record(...)` calls per epoch (2·epochs entries).
- **`medium.colocated_drive` / `colocated_drive_task` are DIAGNOSTIC ONLY.** They *do* CPU-subtract
  `−(g_plus − g_minus)/(2β)` and are used **solely** for the gradient-alignment measurement in
  `experiment.py` (sign/rho vs `−offline_grad`). Never wire them into a training write.
- **`config.py` is mutated then restored** around medium runs (`_snapshot_config` / `_apply_config` in a
  `try/finally`). The medium modules read `config.*` at call time, so patches must be applied around the
  call and always restored. Don't capture config constants at import time inside the medium path.
- `train_colocated_medium` rejects `use_sigma` networks (the index models phases only, not attenuators).
- `tasks.mse_loss` rejects complex input by design — intensities/amplitudes are real; a complex arg signals
  a caller bug (passing a field where `|E|²` was expected).

## Project methodology (inherited from the portfolio — see `../README.md`)

- **Separate observation from interpretation.** Findings docs (`docs/findings/`) keep an *Observed* section
  apart from *Interpretation*. Foreclosure / BOUNDARY is a valid, publishable outcome — don't force a PASS.
- **House code pattern:** small focused modules; functions return numbers; `main()` prints a table + dumps
  JSON; one pytest module per source module.
- Design spec and build plan live under `docs/superpowers/`; current findings in
  `docs/findings/2026-06-18-initial-verdict.md`. Current verdict: **parity2 = PASS**, **unitary_fit /
  regression = AMBIGUOUS** (ideal co-located matches baseline; non-idealities push loss outside `TOL_REL`).

## The commons — read at session start

`00` (`../00-shared-harness/`, repo `physical-learning-commons`) is the portfolio's shared **commons**:
it harvests cross-project lessons and advertises what each project should adopt. **Two directions:**
*down*, `00` advertises (it publishes `BULLETIN.md` and you port what's recommended — a pull model; the one
thing it writes into this repo is this pointer); *up*, you contribute reusable work to the commons via the
**promotion-branch handoff** below (the old "never touch `00`" rule is lifted for this).

**At session start, read:**
- `../00-shared-harness/BULLETIN.md` — what's newly available + the **Recommended adoptions** (find this
  project's entry, incl. the `Hardware — 04` note: the printable self-adapting medium is the cousin of
  your photorefractive medium).
- `../00-shared-harness/synthesis/glossary.md` — shared vocabulary; use these terms.

**Worth knowing:** your **two-axis audit** (`gradient_source × write_mechanism`) is the portfolio
reference — the commons promotes it as the canonical `commons/audit.py` (`lessons-ledger#audit-is-two-axis`).
Also check `verdict-registry.md` and `hardware-paths.md`.

**Contribute up (promotion-branch handoff):** with a reusable module or harvest-ready finding (your
two-axis `audit.py` is the promote-candidate for `commons/audit.py`), stage it in `../00-shared-harness/`
on a branch `promote/04-<topic>` with a root `PROMOTION-04.md` handoff (generalize code into the `commons/`
stubs with attribution, or add lessons to `synthesis/`; flag provisional spots `# RECONCILE(00-agent): …`).
**Keep it local — don't push, don't touch `00`'s `master` or `BULLETIN.md`.** The 00 agent reviews → merges
(`--no-ff`) → advertises → deletes the branch. (A dated findings doc for `00` to harvest still works too.)
