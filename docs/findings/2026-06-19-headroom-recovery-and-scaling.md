# Findings — 2026-06-19 — Clean Headroom Recovery, Joint Probe, and Cross-N Scaling

> **Precursor:** the non-ideality sensitivity study and the initial (confounded) saturation-recovery
> sweep are in [`2026-06-19-nonideality-sensitivity.md`](2026-06-19-nonideality-sensitivity.md).

## Observed

Study run: `python sweep.py --modes 4 --seeds 5 --epochs 400 --nproc 1` (serial, N=4 only).
Full test suite: 90 tests passed, 0 failures.

Source data: `results/sweep_scaled.json` (key `"4"`) for the clean headroom and joint-probe results;
`results/sweep.json` for the prior confounded device-spec saturation recovery (side-by-side reference).
All quantitative claims below are taken directly from those files.

### Provenance integrity

Every `pure` flag in every `factor_sweeps` row, every `loo` entry, and every recovery trial
(`recovery`, `recovery_headroom`, `recovery_joint`, `recovery_anneal`) in `results/sweep_scaled.json`
is `true`. No `(cpu, ...)` or `(optical, electronic)` provenance tag appears in any run.

---

### Regression — confounded vs. clean headroom recovery

Gate: offline loss × 1.15 = 8.192e-01 × 1.15 = **9.421e-01**.

LOO `minus_saturation` (full bundle, saturation factor removed / ideal index range): **1.094e+00**
(fails gate; this is the clean-signal upper bound from the prior study).

#### Side-by-side: confounded device-spec (prior study) vs. clean headroom (this study)

| m (headroom) | N_MAX range | Confounded loss (N_REST = m·π) | Clean loss (N_REST = π fixed) | Passes gate |
|---|---|---|---|---|
| 1 | [0, 2π] | 1.257e+00 | 1.257e+00 | False |
| 2 | [0, 4π] | 1.159e+00 | 1.184e+00 | False |
| 4 | [0, 8π] | 1.891e+00 | 1.146e+00 | False |
| 8 | [0, 16π] | 2.733e+00 | 1.126e+00 | False |
| 16 | [0, 32π] | 2.397e+00 | 1.117e+00 | False |
| 32 | [0, 64π] | 3.848e+00 | 1.112e+00 | False |

The confounded sweep is non-monotone: loss improves m=1→2 then worsens sharply at m≥4 (artifact of
`N_REST = m·π` dragging the index under active decay). The clean sweep (N_REST = π, fixed at the
operating-range center, only N_MAX widened) is **strictly monotone decreasing**: loss falls from
1.257e+00 at m=1 to 1.112e+00 at m=32. The non-monotonicity is entirely an artifact of the
parametrization confound.

However, the clean sweep does **not** cross the gate. At m=32 (index range [0, 64π]) the loss
(1.112e+00) remains above the 9.421e-01 gate, and its value is comparable to the LOO
`minus_saturation` bound of 1.094e+00. The asymptote is approximately the LOO bound, as expected:
fixing N_REST and widening N_MAX to infinity approaches the "ideal saturation" LOO configuration.
Device-spec requirement: **None** (no finite m recovers regression via headroom relief alone).

---

### Unitary_fit — joint decay + headroom probe

Gate: offline loss × 1.15 = 2.050e-01 × 1.15 = **2.358e-01**.

The joint probe (`recovery_joint`) relieves both the dominant (decay, τ_decay → ∞) and saturation
simultaneously, sweeping headroom factor m with fixed N_REST = π:

| m (headroom) | loss | verdict | passes gate |
|---|---|---|---|
| 1 (decay only) | 2.937e-01 | AMBIGUOUS | False |
| 2 | 2.501e-01 | AMBIGUOUS | False |
| 4 | 2.318e-01 | **PASS** | **True** |
| 8 | 2.234e-01 | PASS | True |
| 16 | 2.193e-01 | PASS | True |
| 32 | 2.173e-01 | PASS | True |

At m=1 (joint, decay-only relief) the loss is 2.937e-01 — identical to the decay-only single-factor
asymptote (the saturation floor), confirming the two-factor floor. Relieving both decay and headroom
jointly first passes at m=4 (loss 2.318e-01, gate 2.358e-01), and continues to improve monotonically
thereafter. Device-spec requirement: joint τ_decay ≥ ~1e12 (effective infinity) AND m ≥ 4.

---

### Regression — joint decay + headroom probe

The joint probe (`recovery_joint`) is now run for regression too (it was extended from unitary_fit to
all field tasks after the single-factor sweep above). It relieves decay (τ_decay → ∞) AND sweeps
headroom with fixed N_REST = π:

| m (headroom) | loss | verdict | passes gate (9.421e-01) |
|---|---|---|---|
| 1 (decay only) | 1.107e+00 | AMBIGUOUS | False |
| 2 | 9.420e-01 | **PASS** | **True (marginal)** |
| 4 | 8.754e-01 | PASS | True |
| 8 | 8.490e-01 | PASS | True |
| 16 | 8.378e-01 | PASS | True |
| 32 | 8.327e-01 | PASS | True |

At m=1 (joint, decay-only relief) the loss is 1.107e+00 — identical to the LOO `minus_decay` value
(decay removed, saturation at device), the expected internal anchor. Relieving both decay and headroom
jointly **first passes at m=2** (loss 9.4201e-01 vs. gate 9.4210e-01 — a razor-thin ~9e-5 margin) and
passes comfortably from m=4 (8.754e-01). Joint requirement: τ_decay → ∞ AND m ≥ 2 (robustly m ≥ 4).

---

## Interpretation

### Is the regression non-monotonicity an artifact?

Yes. The clean-headroom sweep (N_REST = π fixed, only N_MAX widened) is strictly monotone for all
six m values. The prior confounded non-monotonicity — loss 1.257e+00, 1.159e+00, 1.891e+00,
2.733e+00, ... — was entirely produced by the `N_REST = m·π` coupling: under active decay
(TAU_DECAY = 1e3), larger m placed N_REST far above the operating phase range [0, 2π), and the decay
term dragged the index toward that distant rest point, degrading convergence. The clean sweep
eliminates this artifact and confirms that widening headroom (correctly parametrized) is uniformly
beneficial for regression — but insufficient to pass the gate.

### Is regression genuinely foreclosed? No — only to single-factor relief.

To every **single-factor** recovery, yes: the clean headroom sweep asymptotes near the LOO
`minus_saturation` bound (1.094e+00) without crossing the 9.421e-01 gate, and removing decay alone
also fails (LOO `minus_decay` = 1.107e+00; decay-alone OAT at the device value τ_decay = 1e3 is
~1.101e+00). No single knob — headroom, full saturation removal, or decay removal — recovers
regression at N=4.

But **joint** decay+headroom relief *does* recover it. With decay relieved (τ_decay → ∞) and headroom
widened (fixed N_REST = π), regression crosses the gate at m=2 (marginally, 9.4201e-01 vs. 9.4210e-01)
and comfortably from m=4 (8.754e-01). So regression is **not** fundamentally foreclosed: like
unitary_fit, its full-bundle foreclosure is a current-device-parameter-set limit imposed by decay and
saturation **jointly**, which two-factor relief lifts. This was the cautionary pattern unitary_fit
predicted (single-factor LOO failures do not imply joint failure), now confirmed directly for
regression. The regression margin at m=2 is razor-thin, so the honest device statement is "needs both a
long hold time and m ≥ 4 headroom for a comfortable pass."

### Does unitary_fit recover under joint relief? Is the foreclosure current-parameter-set-limited?

Yes, unitary_fit recovers under joint relief. With both decay (τ_decay → ∞) and headroom (m ≥ 4,
fixed N_REST = π) relieved simultaneously, unitary_fit first passes the gate at m=4 (loss
2.318e-01, gate 2.358e-01) and continues improving monotonically. This confirms that the
unitary_fit foreclosure under the full non-ideal bundle is a current-parameter-set limit: the
device's τ_decay (1e3) combined with its index headroom (m=1) jointly impose a convergence floor
that neither factor alone can lift, but that two-factor relief removes. The gate is physically
achievable for unitary_fit given sufficient decay hold time and index range — the question for the
AWS scaled run is whether this conclusion holds as N grows.

### Bottom line at N=4: neither field task is fundamentally foreclosed

Both field-readout tasks fail the gate under the full non-ideal bundle and under every *single-factor*
relief, yet both *recover* under *joint* decay+headroom relief (unitary_fit at m ≥ 4, regression at
m ≥ 2 marginally / m ≥ 4 comfortably). The field-readout "foreclosure" reported in the prior study is
therefore a **current-device-parameter-set limit, not a fundamental one**: the co-located
physical-medium rule reaches the offline baseline whenever the device provides both a long enough hold
time (large τ_decay) and enough index headroom (large N_MAX) — the two non-idealities bind jointly,
not separately. The open question is whether this joint-recovery picture survives larger mesh size.

### Cross-N {6,8} scaling — PENDING AWS run

> **[PLACEHOLDER — to be filled after the AWS spot run]**

The cross-N scaling study (N ∈ {6, 8}) requires the AWS run defined in `infra/launch_study.py`. The
local N=4 results establish the clean baseline. Whether:
- the joint-relief requirement (unitary_fit m ≥ 4; regression m ≥ 2 marginal / m ≥ 4) tightens or
  relaxes with N,
- the joint-recovery picture for both field tasks survives larger mode counts (or whether some task
  becomes genuinely foreclosed even under joint relief),
- the parity2 PASS remains robust across N,

are all open questions pending the `results/sweep_scaled.json` AWS entries for keys `"6"` and `"8"`.
This section will be filled after the user-gated launch and result retrieval.

---

## Who computed the update?

Every co-located run in this study — all OAT factor sweeps, all LOO configurations, the
device-spec recovery, the clean-headroom recovery (`recovery_headroom`), the joint decay+headroom
probe (`recovery_joint`), and the η-anneal attempt — carries exclusively `(optical, physical-medium)`
provenance. No `(cpu, ...)` or `(optical, electronic)` entry appears in any run.

The clean-headroom and joint recoveries change only config magnitudes (`N_MAX`, `N_REST`, `TAU_DECAY`)
within the sweep's `_snapshot_config` / `_apply_config` snapshot-and-restore harness. These are
scalar device-parameter changes applied identically across all training epochs. They do not introduce
any per-element CPU correction, do not compute any gradient on the CPU, and do not change any
provenance tag. The medium still integrates the contrastive difference purely through its own index
dynamics.

The `medium.colocated_drive` diagnostic (CPU subtraction, used only for gradient-alignment
measurement in `experiment.py`) was not invoked in any of these sweep runs.

---

## Reproducibility

Local N=4 run:
```bash
python sweep.py --modes 4 --seeds 5 --epochs 400 --nproc 1
```
Output: `results/sweep_scaled.json` (key `"4"`).

AWS scaled run (N ∈ {4,6,8}), user-gated — see `infra/launch_study.py`:
```bash
python infra/launch_study.py --dry-run   # sanity check
python infra/launch_study.py             # spot launch (requires explicit user go-ahead)
```
Output: `s3://3body-compute-290318/photonic-mzi-mesh/out/sweep_scaled.json` → `results/sweep_scaled.json`.

---

## Threshold changes

**None.** TOL_REL=0.15, SIGN_MATCH_MIN=0.95, RHO_MIN=0.9 held throughout. No threshold was
weakened or adjusted for any run in this study.
