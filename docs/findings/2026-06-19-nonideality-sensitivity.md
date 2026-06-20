# Findings — 2026-06-19 — Non-Ideality Sensitivity & Recovery

> **Follow-up:** the saturation-recovery confound (N_REST=m·π) is removed and the foreclosure re-tested
> at scale (N∈{4,6,8}) in [`2026-06-19-headroom-recovery-and-scaling.md`](2026-06-19-headroom-recovery-and-scaling.md).

## Observed

Study run: `python sweep.py` (full `config.EPOCHS = 400`, all OAT sweeps + LOO + device-spec recovery
+ η-anneal recovery). Full test suite: 80 tests passed, 0 failures.

Source data: `results/sweep.json`. All quantitative claims below are taken directly from that file.

### Provenance integrity

Every `pure` flag in every `factor_sweeps` row, every `loo` entry, and every recovery trial is `true`.
No `(cpu, ...)` or `(optical, electronic)` provenance tag appears in any co-located run across the study.

### Headline verdicts (unchanged from initial run)

| task | verdict | offline loss |
|---|---|---|
| unitary_fit | AMBIGUOUS | 2.050e-01 |
| regression | AMBIGUOUS | 8.192e-01 |
| parity2 | PASS | 2.985e-01 |

---

### OAT sensitivity — unitary_fit

Full non-ideal bundle loss: 4.209e-01 (gate = offline × 1.15 = 2.358e-01).

| factor | magnitudes swept (ideal → worse) | critical bracket (last pass → first fail) | dominant? |
|---|---|---|---|
| noise (σ) | 0, 1e-5, 1e-4, 1e-3, 0.01, 0.1 | (0.01, 0.1) | |
| decay (τ_decay) | ∞, 1e5, 1e4, 1e3, 100, 10 | **(1e5, 1e4)** | **<<** |
| saturation (headroom m) | 16, 8, 4, 2, 1 | (4, 2) | |
| dn_max | 10, 1, 0.1, 0.01, 0.001 | (0.01, 0.001) | |
| τ (response time) | 0.5, 1, 2, 5, 10 | (1, 2) | |

Decay (τ_decay) and saturation are the two factors that are already in their failing regime at the
device value. In OAT (each factor degraded from ideal, all others held ideal), decay still passes at
τ_decay = 1e5 but fails by τ_decay = 1e4 — and the device default (1e3) is tighter still (shorter
hold), so decay alone would need ≈2 decades of improvement (to ~1e5) to clear the gate in isolation.
Saturation likewise fails at the device headroom (m=1) and needs m≥4 in isolation. Noise, dn_max, and
τ all still pass at their device values in OAT. LOO (below) selects decay as the single dominant
factor for unitary_fit.

Loss at selected decay magnitudes: τ_decay=1e5 → 2.069e-01 (pass); τ_decay=1e4 → 2.364e-01 (fail);
τ_decay=1e3 → 3.407e-01; τ_decay=100 → 4.280e-01; τ_decay=10 → 5.486e-01.

---

### OAT sensitivity — regression

Full non-ideal bundle loss: 1.257e+00 (gate = offline × 1.15 = 9.421e-01).

| factor | magnitudes swept (ideal → worse) | critical bracket (last pass → first fail) | dominant? |
|---|---|---|---|
| noise (σ) | 0, 1e-5, 1e-4, 1e-3, 0.01, 0.1 | (0.01, 0.1) | |
| decay (τ_decay) | ∞, 1e5, 1e4, 1e3, 100, 10 | (1e4, 1e3) | |
| saturation (headroom m) | 16, 8, 4, 2, 1 | **(2, 1)** | **<<** |
| dn_max | 10, 1, 0.1, 0.01, 0.001 | (0.01, 0.001) | |
| τ (response time) | 0.5, 1, 2, 5, 10 | (1, 2) | |

Saturation (headroom m) is the most sensitive factor by critical bracket: the index range collapses
to one full period [0, 2π] (m = 1) before the gate breaks, while m = 2 still passes in isolation.
All other factors share identical or wider critical brackets (decay bracket spans 1 decade more headroom).

Loss at selected saturation magnitudes: m=16 → 8.381e-01 (pass); m=8 → 8.493e-01 (pass); m=4 →
8.756e-01 (pass); m=2 → 9.414e-01 (pass); m=1 → 1.106e+00 (fail).

---

### OAT sensitivity — parity2 (control)

Full non-ideal bundle loss: 3.041e-01 (gate = offline × 1.15 = 3.433e-01 — PASS).

| factor | critical bracket | dominant? |
|---|---|---|
| noise (σ) | (0.01, 0.1) | << |
| decay (τ_decay) | (1e3, 100) | |
| saturation | None (never fails within sweep range) | |
| dn_max | None (never fails within sweep range) | |
| τ | (5, 10) | |

Noise is the most sensitive factor; the task is robust to saturation and dn_max limits across the
full sweep range, consistent with the intensity-readout mechanism being less sensitive to index
headroom than field-readout tasks.

---

### Leave-one-out (LOO) — field-readout tasks

LOO isolates each factor by running the full non-ideal bundle with one factor restored to its ideal
value. The largest loss drop from the full-bundle baseline identifies the factor that contributes
most when interacting with all others.

**unitary_fit** (full bundle = 4.209e-01):

| configuration | loss | drop from full bundle | passes |
|---|---|---|---|
| full bundle | 4.209e-01 | — | False |
| minus noise | 4.216e-01 | −0.001 (noise removal makes no improvement) | False |
| minus decay | 2.937e-01 | **+0.127** | False |
| minus saturation | 3.411e-01 | +0.080 | False |

**regression** (full bundle = 1.257e+00):

| configuration | loss | drop from full bundle | passes |
|---|---|---|---|
| full bundle | 1.257e+00 | — | False |
| minus noise | 1.257e+00 | −0.0001 (negligible, within noise) | False |
| minus decay | 1.107e+00 | +0.150 | False |
| minus saturation | 1.094e+00 | **+0.164** | False |

**LOO–OAT agreement:** For unitary_fit, both OAT (decay has the widest critical bracket among
tight factors) and LOO (decay removal gives the largest drop, +0.127) point to **decay** as the
single dominant factor. For regression, OAT marks saturation as dominant (tightest bracket) and
LOO also ranks saturation removal highest (+0.164 vs. +0.150 for decay), though the gap is narrow
(0.014). OAT and LOO broadly **agree** on a single dominant factor per task, with regression
showing a close secondary interaction between saturation and decay.

Neither field-readout task passes under any LOO configuration: eliminating even the single dominant
factor is insufficient to recover the gate. This indicates non-additive interaction — the secondary
factors (particularly the pairing of decay + saturation in the bundle) prevent recovery by fixing
one factor alone.

Noise has no measurable impact in LOO (drops of −0.001 and −0.0001, within stochastic variation):
the bundle's noise level (`NOISE_STD = 1e-3`) sits well below its own OAT critical bracket
(σ between 0.01 and 0.1), so removing it from the bundle changes little.

---

### Device-spec recovery

For each field-readout task, the dominant factor was swept upward (toward ideal) in isolation
against the full non-ideal bundle. The device-spec requirement is the magnitude needed to cross the
TOL_REL gate.

**unitary_fit (dominant: decay)**

| τ_decay (device spec) | loss | passes |
|---|---|---|
| 1,000 (default) | 4.209e-01 | False |
| 10,000 | 3.139e-01 | False |
| 100,000 | 2.952e-01 | False |
| 1,000,000 | 2.938e-01 | False |
| 1e9 | 2.937e-01 | False |
| 1e12 (effective infinity) | 2.937e-01 | False |

The loss asymptotes at ~2.937e-01 (gate = 2.358e-01) as τ_decay → ∞ — i.e., **eliminating decay
entirely does not pass the gate**. Device-spec requirement: **None** (no finite device-spec
improvement on the dominant factor recovers the field-readout task).

**regression (dominant: saturation / headroom m)**

| m (headroom factor) | N range | loss | passes |
|---|---|---|---|
| 1 | [0, 2π] | 1.257e+00 | False |
| 2 | [0, 4π] | 1.159e+00 | False |
| 4 | [0, 8π] | 1.891e+00 | False |
| 8 | [0, 16π] | 2.733e+00 | False |
| 16 | [0, 32π] | 2.397e+00 | False |
| 32 | [0, 64π] | 3.848e+00 | False |

Recovery trials for regression show a non-monotone pattern: loss improves slightly from m=1 to m=2,
then worsens sharply at m≥4. This is an **artifact of the saturation parametrization**, not a
physical regularization effect: the saturation override couples the passive-decay rest point to the
headroom, setting `N_REST = m·π` alongside `N_MAX = m·2π`. With the bundle's decay term active
(`TAU_DECAY = 1e3`), a larger m places N_REST far above the operating phase range [0, 2π), so the
decay term drags the index toward that distant rest point and convergence degrades. This device-spec
sweep therefore does **not** cleanly isolate "more headroom" — it confounds headroom with the decay
target. The clean test of removing saturation is the LOO `minus_saturation` configuration (index
fully ideal: unbounded range, `N_REST = 0`), which still gives **1.094e+00**, well above the
9.421e-01 gate. Saturation relief does not recover regression either way. Device-spec requirement:
**None**. A cleaner future headroom recovery should hold N_REST fixed (near the operating range)
while widening only N_MAX.

---

### η-anneal recovery

A geometric η-anneal (η: 0.05 → 0.0025 over 400 epochs, i.e. η₁ = η₀/20; `make_anneal`, monotone
decay) was run on the full non-ideal bundle for both field-readout tasks as the one provenance-safe
algorithmic lever. The CPU schedules only a scalar (η) and moves no provenance tag.

| task | η0 → η1 | loss | passes | verdict |
|---|---|---|---|---|
| unitary_fit | 0.05 → 0.0025 | 4.982e-01 | False | AMBIGUOUS |
| regression | 0.05 → 0.0025 | 2.191e+00 | False | AMBIGUOUS |

The η-anneal does not recover either task; losses are higher than the constant-η full-bundle
baseline (4.982e-01 vs. 4.209e-01 for unitary_fit; 2.191e+00 vs. 1.257e+00 for regression). The
decaying step size, as parameterized, actively worsens convergence on these tasks.

---

## Interpretation

**Decay (τ_decay) is the dominant single factor for unitary_fit, but relieving it does not reach
PASS.** OAT and LOO agree that passive index drift contributes most: removing decay from the bundle
drops the loss the most (LOO `minus_decay` = 2.937e-01, the largest drop). Yet even infinite hold
time does not pass the gate — sweeping τ_decay → ∞ within the full bundle asymptotes at 2.937e-01,
above the 2.358e-01 gate. The residual floor after decay is removed is set chiefly by saturation: at
the device headroom m=1 (all else ideal) the OAT loss is already ~2.927e-01, essentially equal to
the decay-removed residual. So decay and saturation jointly impose the convergence floor, and no
honest device-spec improvement on decay alone recovers unitary_fit.

**Saturation (index headroom m) is the dominant single factor for regression, but no recovery
reaches PASS.** OAT identifies saturation as the dominant factor (tightest critical bracket), and
LOO ranks saturation removal highest (1.094e+00, drop 0.164), narrowly above decay (1.107e+00, drop
0.150). Removing saturation entirely (LOO `minus_saturation`, fully ideal index range) still fails
the gate (1.094e+00 vs. 9.421e-01), so saturation relief alone cannot recover regression. The
device-spec headroom sweep is non-monotone, but that is a parametrization confound rather than a
physical effect: the saturation override couples the decay rest point to the headroom (`N_REST = m·π`),
so under active decay a larger m drags the index toward a distant rest point (see Observed). The
robust conclusion — independent of that confound — is that single-factor relief does not recover
regression, because decay and saturation jointly impose the convergence floor.

**Noise is not limiting in isolation.** Noise removal in LOO produces no measurable improvement
(negative drops of order 1e-4), and the OAT critical bracket for noise is the same for both field
tasks (σ between 0.01 and 0.1). At the default config NOISE_STD = 0.0, bundled noise is not the
primary source of degradation.

**The η-anneal lever does not help.** The geometrically decaying η schedule (0.05 → 0.0025) shrinks
the drive over training; for the current co-located medium parameters this worsens convergence
rather than improving it, suggesting the medium benefits from a sustained steady-state drive rather
than a decaying one.

**Foreclosure on field-readout tasks.** Neither honest device-spec improvement (dominant factor
swept to infinity in the full bundle) nor the η-anneal algorithmic lever recovers unitary_fit or
regression within the frozen thresholds. The non-ideality interactions create a convergence floor
that single-factor relief cannot lift. This is an honest negative result: **the co-located
physical-medium rule is correct in principle (ideal conditions reproduce the baseline), but the
device parameter set surveyed here does not support field-readout task convergence under the bundled
non-idealities.** The parity task (intensity-readout) remains a PASS throughout.

---

## Who computed the update?

Every co-located run in this study — all OAT factor sweeps, all LOO configurations, all device-spec
recovery trials, and both η-anneal attempts — carries exclusively `(optical, physical-medium)`
provenance. No `(cpu, ...)` or `(optical, electronic)` entry appears in any run's audit.

The two opposite-coupling integration steps per epoch (`drive = −(η/2β)·g₊` followed by
`drive = +(η/2β)·g₋`) net the contrastive difference entirely within the medium's index dynamics.
No `g_plus − g_minus` vector is computed on the CPU in any run.

The η-anneal recovery modifies only a pre-existing CPU scalar (the step size η). It does not
introduce a per-element CPU correction, does not compute a gradient on the CPU, and does not change
the provenance tags. Scheduling η is within the scope of an experiment controller that shares the
same physical apparatus — the same category as the existing constant η selection.

All recovery requirements of `None` reflect that no finite device-spec improvement passed the gate,
not that the provenance was compromised. The foreclosure is physical, not provenance-driven.

---

## Threshold changes

**None.** TOL_REL=0.15, SIGN_MATCH_MIN=0.95, RHO_MIN=0.9 held throughout. No threshold was
weakened or adjusted for any run in this study.
