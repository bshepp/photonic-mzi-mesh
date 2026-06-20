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

### Regression — no joint probe

The `recovery_joint` field for regression is `null` in `results/sweep_scaled.json`: the joint probe
was scoped to unitary_fit only (its decay-relief residual floor is the saturation term). The LOO and
clean-headroom data fully characterize regression's **single-factor** foreclosure; the **joint**
decay+headroom pathway — the one that recovered unitary_fit (below) — is **untested** for regression,
so the null entry is a deliberate scope choice, not evidence that joint relief would fail here.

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

### Is regression genuinely foreclosed?

To every **single-factor** recovery tried, yes. The clean headroom sweep asymptotes near the LOO
`minus_saturation` bound (1.094e+00) without crossing the 9.421e-01 gate, so removing the saturation
constraint entirely is not enough; and removing decay alone also fails (LOO `minus_decay` = 1.107e+00,
and decay-alone OAT at the device value τ_decay = 1e3 is ~1.101e+00 — both above the gate). No
single-factor relief — headroom, full saturation removal, or decay removal — recovers regression at
N=4.

What is **not** settled is whether **joint** decay+headroom relief would recover regression, because
that probe was scoped to unitary_fit and not run for regression. unitary_fit is a direct cautionary
precedent: there, decay-alone relief *failed* (residual 2.937e-01) yet joint decay+headroom *passed*
at m=4 — so individual single-factor LOO failures do **not** imply the joint relief fails. By that
analogy the regression joint pathway is a genuine open question, not foreclosed by the single-factor
data here. Honest summary: **regression is foreclosed to every single-factor recovery, but the
joint-relief pathway that rescued unitary_fit is untested for it** — a worthwhile addition to the
scaled run.

### Does unitary_fit recover under joint relief? Is the foreclosure current-parameter-set-limited?

Yes, unitary_fit recovers under joint relief. With both decay (τ_decay → ∞) and headroom (m ≥ 4,
fixed N_REST = π) relieved simultaneously, unitary_fit first passes the gate at m=4 (loss
2.318e-01, gate 2.358e-01) and continues improving monotonically. This confirms that the
unitary_fit foreclosure under the full non-ideal bundle is a current-parameter-set limit: the
device's τ_decay (1e3) combined with its index headroom (m=1) jointly impose a convergence floor
that neither factor alone can lift, but that two-factor relief removes. The gate is physically
achievable for unitary_fit given sufficient decay hold time and index range — the question for the
AWS scaled run is whether this conclusion holds as N grows.

For regression the same joint-relief pathway has not been tried, so its foreclosure is established
only against single-factor relief — strictly weaker evidence than unitary_fit's clean recovery.
Running the joint decay+headroom probe for regression (and seeing whether either result survives
larger N) are the open questions.

### Cross-N {6,8} scaling — PENDING AWS run

> **[PLACEHOLDER — to be filled after the AWS spot run]**

The cross-N scaling study (N ∈ {6, 8}) requires the AWS run defined in `infra/launch_study.py`. The
local N=4 results establish the clean baseline. Whether:
- the joint-relief requirement (m ≥ 4 for unitary_fit) scales up or tightens with N,
- the regression foreclosure persists or deepens at larger mode counts,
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
