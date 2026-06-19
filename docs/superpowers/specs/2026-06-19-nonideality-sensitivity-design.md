# Design — 04 · Non-Ideality Sensitivity & Recovery (why field-readout goes AMBIGUOUS)

**Date:** 2026-06-19
**Status:** DESIGN (approved; next step `writing-plans`).
**Builds on:** `2026-06-18-photonic-mzi-mesh-design.md` (the full-arc design) and the merged
implementation. Reuses the existing forward model, three training arms, audit, and verdict logic
**unchanged** — this is a diagnostic study layered on top, not a change to the substrate.
**Findings to date:** `docs/findings/2026-06-18-initial-verdict.md` — `parity2 = PASS`,
`unitary_fit = AMBIGUOUS`, `regression = AMBIGUOUS`.

---

## 1. Scope & intent

The initial verdict left two field-readout tasks (`unitary_fit`, `regression`) at **AMBIGUOUS**: under
the *ideal* medium they match the offline baseline to ~1e-6 with perfect gradient alignment
(sign≈1, ρ≈1), but the **bundle** of device non-idealities (`_NONIDEAL_PATCH`) pushes their loss past
the `TOL_REL=0.15` gate (unitary_fit +105%, regression +33%). The findings doc *attributes* this to
"saturation, noise, bounded rate, drift" — but that attribution was never isolated. This study closes
that gap in two stages:

1. **Diagnose** — decompose the bundle and measure each non-ideality's *individual* contribution to the
   field-readout degradation; locate the **critical magnitude** at which each crosses the tolerance gate.
2. **Recover** — for the dominant factor(s), attempt a **physically-honest** mitigation and report what
   device improvement or provenance-safe operating schedule (if any) brings a field task back to PASS.

**Non-negotiable integrity constraints (inherited, load-bearing):**
- **No threshold weakening.** `TOL_REL=0.15`, `SIGN_MATCH_MIN=0.95`, `RHO_MIN=0.9` are frozen.
- **No provenance leak.** Every co-located run in this study must keep
  `audit.is_pure("optical","physical-medium") == True`. No recovery may introduce a CPU per-element
  correction of the update.
- **AMBIGUOUS / foreclosure is a publishable result.** If no honest recovery reaches PASS, we report the
  device-spec requirement and stop. We do not manufacture a PASS.

## 2. The suspect list is already three (not five)

`_IDEAL_PATCH` and `_NONIDEAL_PATCH` differ on **exactly three** axes; the other two non-idealities are
active in *both* runs and therefore cannot be what flips ideal→non-ideal:

| knob | ideal | non-ideal | varies between runs? |
|---|---|---|---|
| `NOISE_STD` (additive index noise) | 0.0 | 1e-3 | **yes** |
| `TAU_DECAY` (passive drift/decay) | 1e12 (≈∞) | 1e3 | **yes** |
| index bounds `N_MIN/N_MAX/N_REST` (saturation) | unbounded, `N_REST=0` | `[0, 2π]`, `N_REST=π` | **yes** |
| `DN_MAX` (bounded `\|dn/dt\|`) | 0.1 | 0.1 | no — common to both |
| `TAU` (finite response time) | 1.0 | 1.0 | no — common to both |

So the cliff between ideal-PASS and non-ideal-AMBIGUOUS is governed by **noise, decay, and
saturation-headroom**. Those three are the spine of the sweep. `DN_MAX` and `TAU` are swept too (for a
complete sensitivity picture), but the hypothesis is that they do not move the verdict.

## 3. Method

### 3.1 OAT (one-at-a-time) scalar sweep

Start from `_IDEAL_PATCH`. Turn on **exactly one** non-ideality, sweep it across a log-spaced range from
ideal → device value → beyond, holding every other knob at its ideal value. For each
`(task, factor, magnitude)` run **only the co-located arm** (matched init, same RNG discipline as
`experiment.run_task`) and record `colocated_loss` against the fixed `offline_loss` baseline for that task.

**Each factor as a single scalar (worse → larger "severity"):**
- `NOISE_STD ∈ {0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}` — larger is worse.
- decay via `TAU_DECAY ∈ {1e12, 1e5, 1e4, 1e3, 1e2, 1e1}` — *smaller* is worse (more drift).
- saturation via **index headroom** `N_MAX = m·2π` for `m ∈ {16, 8, 4, 2, 1}`, with `N_MIN=0` and
  `N_REST = N_MAX/2` (operating point centered). Smaller `m` = tighter headroom = worse. `m=1` is the
  device value. This is the subtle factor: "saturation severity" is *how little room the index has above
  the operating phases*, gated by `saturation_factor() = clip(1 − n/N_MAX, 0, 1)` plus the hard `[N_MIN,
  N_MAX]` clip.
- `DN_MAX ∈ {1e1, 1e0, 1e-1, 1e-2, 1e-3}` — smaller is worse (kept for completeness).
- `TAU ∈ {0.5, 1, 2, 5, 10}` — larger is worse (more sluggish; kept for completeness).

**Stochastic factor handling:** `NOISE_STD > 0` makes the run stochastic. Its sweep averages
`N_SEEDS` (default 5) medium RNG seeds per magnitude and reports mean and spread (min/max or std).
Deterministic factors run once.

### 3.2 Critical magnitude

For each `(task, factor)` the **critical magnitude** is the swept value at which `colocated_loss` first
crosses `offline_loss·(1+TOL_REL)`, found by scanning the ordered sweep and reporting the bracketing pair
(last-passing, first-failing). No root-polish — the bracket is the honest resolution of a discrete sweep.
A factor whose entire swept range stays under the gate has **critical magnitude = None** ("never breaks
it alone in range").

### 3.3 Leave-one-out (LOO) cross-check

From the **full** `_NONIDEAL_PATCH`, turn each of the three primary factors **off** (to its ideal value)
one at a time and re-run the co-located arm. OAT asks "which factor alone breaks it from clean"; LOO asks
"which factor's removal fixes it from the full bundle." Agreement confirms a single dominant factor;
disagreement is the interaction signal (and we say so) — bought without a full factorial.

### 3.4 Recovery (data-driven, integrity-gated)

Driven by which factor dominates in §3.2/§3.3. Each recovery is reported as one of two honest outcomes —
a **device/operating-point requirement** or a **provenance-safe schedule** — and then re-classified
through the *unchanged* `verdict.classify`:

| dominant factor | honest recovery | reported as |
|---|---|---|
| saturation-headroom | larger `N_MAX` (longer phase shifter) | device requirement: headroom `m*` for PASS |
| noise | physical averaging (medium dwells / more readings; or smaller η to average) | noise floor `σ*` for PASS |
| decay | larger `TAU_DECAY` (longer hold) or holding drive | hold-time requirement |
| any (algorithmic) | η (or β) **anneal schedule** — η is already a CPU-chosen scalar in *every* arm, so a schedule on it changes no per-element update provenance | provenance-safe schedule |

The η-anneal is the single algorithmic lever permitted, precisely because the existing arms already let
the CPU set η; scheduling it does not move the `gradient_source × write_mechanism` tag. Each recovery run
**asserts `colocated_pure`** and re-runs `verdict.classify` with frozen thresholds.

## 4. Components & data flow

New module `sweep.py` (house pattern: small, focused, `main()` prints a table + dumps JSON):

- `FACTORS` — registry mapping factor name → (config attr(s), ordered magnitudes, "worse" direction,
  stochastic?). The headroom factor expands to the `N_MIN/N_MAX/N_REST` triple.
- `run_colocated(task, name, nblocks, nonlin, patch, epochs, eta, rng_seed)` — one co-located arm run
  under a given config `patch`, using the same matched init (`rng=123`) and pack/unpack deep-copy as
  `experiment.run_task`. Returns final loss + `colocated_pure`. Wraps the body in the existing
  snapshot/`_apply`/restore **try/finally** so no mutated config leaks.
- `offline_baseline(task, ...)` — the fixed Arm-1 loss for the task (cached per task).
- `sweep_factor(task_spec, factor, epochs, n_seeds)` — runs the OAT sweep for one factor over its
  magnitudes (averaging seeds if stochastic); returns list of `{magnitude, loss, loss_spread, passes}`.
- `critical_magnitude(sweep_rows, offline_loss)` — returns the bracketing `(last_pass, first_fail)` or
  `None`.
- `leave_one_out(task_spec, epochs)` — full bundle minus each primary factor; returns per-factor loss.
- `attempt_recovery(task_spec, dominant, epochs)` — applies the mapped recovery, returns recovered loss,
  the requirement value (e.g. `m*`, `σ*`), `colocated_pure`, and the re-classified verdict.
- `run_sweep(tasks, epochs, n_seeds)` — orchestrates all of the above across the task ladder; returns a
  nested results dict.
- `main()` — prints (a) per-factor sensitivity table with critical magnitudes, (b) LOO table, (c)
  recovery summary; writes `results/sweep.json`.

Reused unchanged: `mesh`, `tasks`, `adjoint`, `medium`, `training.train_colocated_medium`,
`training.train_offline`, `audit`, `verdict`, and the config snapshot/restore pattern. The medium
backend stays the lumped `Medium` (the `field_pde.FieldMedium` backend is out of scope here).

**Runtime note.** The sweep is **co-located-arm-only**. Cost ≈ tasks × Σ(magnitudes per factor) ×
(seeds for the noise factor) co-located runs of `epochs`. At `N=4` this is seconds-to-low-minutes;
`epochs` and `n_seeds` are parameters so `main()` can run a lighter default and a heavier "publication"
pass. Tests run a tiny `epochs`.

## 5. Testing

`tests/test_sweep.py` (one module, mirroring the source):
- **Ideal reproduces baseline:** the co-located run under `_IDEAL_PATCH` matches the offline baseline on a
  field task to the known ~1e-6 tolerance (anchors the sweep against the existing verdict).
- **Monotonic-where-expected:** for a deterministic factor (e.g. headroom or decay), loss is
  non-decreasing as severity increases on a field task (allowing a small slack for discretization).
- **Critical-magnitude bracketing:** `critical_magnitude` returns a `(pass, fail)` pair straddling the
  gate on a synthetic monotone sweep, and `None` when all rows pass.
- **Provenance held:** every co-located run in a sweep reports `colocated_pure == True` (including
  recovery runs) — the integrity assertion, mechanically checked.
- **Config restore is leak-free:** config attributes are identical before and after a `sweep_factor` call,
  even if a run raises (inject a failing run).
- **parity2 stays PASS-ish under its known-good point:** sanity that the harness reproduces the control.

All gradient/loss numbers continue to trace to the existing finite-difference-anchored adjoint; this study
adds no new gradient math.

## 6. Deliverables

- `sweep.py`, `tests/test_sweep.py`.
- `results/sweep.json` (generated).
- `docs/findings/2026-06-19-nonideality-sensitivity.md` — **Observed** (sensitivity tables, critical
  magnitudes, dominant factor per task, LOO, recovery results) separated from **Interpretation**; an
  explicit "who computed the update?" provenance note for the recovery runs; and a "threshold changes:
  none" statement.
- A short note appended to / cross-linked from the existing initial-verdict findings doc pointing to this
  follow-up.

## 7. Out of scope (YAGNI)

- The `field_pde.FieldMedium` backend (separate thread).
- The `U·Σ·V†` attenuator path.
- Any change to `verdict.py` or `config.py` defaults, or any *semantic/provenance* change to the three
  training arms. (A backward-compatible optional `eta_schedule` argument on `train_colocated_medium`,
  defaulting to current scalar behavior, is permitted solely to realize the §3.4 η-anneal lever; it scales
  the drive magnitude per epoch and changes no `gradient_source × write_mechanism` tag and no step count.)
- Full factorial / response-surface modeling (OAT + LOO is the agreed resolution).
