# Findings — 2026-06-19 — Non-Ideality Sensitivity & Recovery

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

Decay (τ_decay) is the most sensitive factor: the network already fails at τ_decay = 10,000, one
decade tighter than the default τ_decay = 1,000. In OAT the other four factors require similar or
tighter excursions before the gate breaks.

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

Loss at selected saturation magnitudes: m=16 → 8.382e-01 (pass); m=8 → 8.493e-01 (pass); m=4 →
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
| minus noise | 1.258e+00 | −0.0001 (negligible, within noise) | False |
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

Noise has no measurable impact in LOO (drops of −0.001 and −0.0001, within stochastic variation),
consistent with config's default `NOISE_STD = 0.0` meaning the bundled non-ideality noise level is
small relative to the other factors.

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

Recovery trials for regression show an unexpected non-monotone pattern: loss initially improves
from m=1 to m=2, then worsens sharply at m=4 and beyond. This is consistent with saturation
serving a dual role: the gate at the index boundary functions as an implicit regularizer against
unbounded drift. When headroom is greatly enlarged with the full non-ideal bundle (decay + noise +
dn_max still active), the index can drift far from N_REST without the saturation boundary to
constrain it, and convergence degrades. Device-spec requirement: **None**.

---

### η-anneal recovery

An η schedule (50→0.0025 over 400 epochs, linear warmup then cosine decay) was attempted for both
field-readout tasks as the one provenance-safe algorithmic lever. The CPU schedules only a scalar
(η) and moves no provenance tag.

| task | η0 → η1 | loss | passes | verdict |
|---|---|---|---|---|
| unitary_fit | 0.05 → 0.0025 | 4.982e-01 | False | AMBIGUOUS |
| regression | 0.05 → 0.0025 | 2.191e+00 | False | AMBIGUOUS |

The η-anneal does not recover either task; losses are higher than the constant-η baseline
(4.982e-01 vs. 4.209e-01 for unitary_fit; 2.191e+00 vs. 1.257e+00 for regression). The anneal
schedule, as parameterized, actively worsens convergence on these tasks.

---

## Interpretation

**Decay (τ_decay) limits unitary_fit.** The OAT and LOO results consistently identify passive
index drift as the single dominant non-ideality for field-readout tasks with a unitary objective.
The critical τ_decay bracket is one decade tighter than the default (10,000 vs. the default 1,000),
meaning a 10× longer hold time would be needed for this factor alone to not be limiting — yet even
infinite hold time does not pass the gate. This foreclosure result arises because decay alone
(fixed at its ideal value, rest of bundle active) leaves residual loss at ~2.937e-01, above the
2.358e-01 gate. The bundle interaction — chiefly between saturation and dn_max limiting how fast
the index can track the gradient signal — creates a convergence floor that decay relief alone
cannot lift. No honest device-spec improvement on the dominant factor recovers unitary_fit.

**Saturation (index headroom m) limits regression, but with a non-monotone recovery landscape.**
OAT identifies saturation as the dominant factor (tightest critical bracket), and LOO ranks
saturation removal highest. However, the recovery trial reveals that increasing m beyond 2× does
not help — it actively degrades convergence once the full non-ideal bundle is present. The
saturation boundary functions as an implicit regularizer for the decay+noise-driven drift. This
means the non-idealities interact: solving saturation alone by widening the index range removes the
constraint that was partially stabilizing the system, and the underlying drift dominates. No
device-spec improvement recovers regression.

**Noise is not limiting in isolation.** Noise removal in LOO produces no measurable improvement
(negative drops of order 1e-4), and the OAT critical bracket for noise is the same for both field
tasks (σ between 0.01 and 0.1). At the default config NOISE_STD = 0.0, bundled noise is not the
primary source of degradation.

**The η-anneal lever does not help.** The cosine-decayed η schedule imposes a more aggressive
early update followed by a conservative late phase; for the current co-located medium parameters
this worsens convergence rather than improving it, suggesting the medium benefits from a sustained
steady-state drive rather than a decaying one.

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
