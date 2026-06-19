# Findings — 2026-06-18 — Initial Verdict: Co-Located Adaptation on MZI Mesh

## Observed

Experiment run: `python experiment.py` (full task ladder, all three arms + naive control).
Full test suite: 59 tests passed, 0 failures.

### Verdict table

| task | verdict | offline (Arm 1) | insitu (Arm 2) | coloc-ideal (Arm 3) | coloc-nonideal (Arm 3) | naive | sign_match | rho |
|---|---|---|---|---|---|---|---|---|
| unitary_fit | AMBIGUOUS | 2.05e-01 | 2.05e-01 | 2.05e-01 | 4.63e-01 | 4.71e-01 | 1.00 | 1.00 |
| regression | AMBIGUOUS | 9.55e-01 | 9.55e-01 | 9.55e-01 | 1.25e+00 | 2.47e+00 | 1.00 | 1.00 |
| parity2 | PASS | 2.99e-01 | 2.99e-01 | 2.99e-01 | 3.36e-01 | 4.67e-01 | 0.97 | 1.00 |

Note: `insitu (Arm 2)` and `coloc-ideal (Arm 3)` losses coincide because, in this linear/linearized substrate, the ideal co-located contrastive drive equals the in-situ adjoint gradient exactly (β-independent); they differ only in who writes the update (electronic vs. medium), which is the BOUNDARY-vs-PASS distinction.

Raw numbers from `results/experiment.json`:

- **unitary_fit**: offline=0.20505, insitu=0.20505, coloc_ideal=0.20505, coloc_ni=0.46326, naive=0.47074, sign=1.0000, rho=1.0000; audit: `('optical','physical-medium')` × 6400 steps
- **regression**: offline=0.95508, insitu=0.95508, coloc_ideal=0.95508, coloc_ni=1.25098, naive=2.46695, sign=1.0000, rho=1.0000; audit: `('optical','physical-medium')` × 6400 steps
- **parity2**: offline=0.29855, insitu=0.29855, coloc_ideal=0.29855, coloc_ni=0.33590, naive=0.46738, sign=0.96875, rho=1.0000; audit: `('optical','physical-medium')` × 12800 steps

### Audit breakdown (co-located arm)

All co-located steps carry provenance `('optical', 'physical-medium')` with `colocated_pure=true` in every task. No `('cpu', ...)` or `('optical', 'electronic')` steps appear in the co-located arm's audit.

Tolerances applied: TOL_REL=0.15 (non-ideal loss vs offline baseline), SIGN_MATCH_MIN=0.95, RHO_MIN=0.90 (align_rho is 0.9999999999999999 in the JSON; shown as 1.00).

---

## Interpretation

**parity2 — PASS**: Under device non-idealities (finite response time τ, saturation, bounded index rate, additive noise, decay), the co-located medium's non-ideal loss (0.336) remains within 15% of the offline baseline (0.299) — it passes the tolerance gate. The parity task uses an intensity readout, where the measurable is directly the squared-amplitude of the forward field at each arm. Gradient alignment is near-perfect (sign=0.97, rho=1.00), confirming that the physical-medium write rule descends the loss in essentially the same direction as the true gradient. **The medium integrates the weight update using local optical interference intensity alone — no CPU.**

**unitary_fit — AMBIGUOUS**: The ideal co-located loss (0.205) is numerically identical to the offline baseline, and alignment is perfect (sign=1.00, rho=1.00). The gradient direction is correct. However, under non-idealities the loss degrades to 0.463, which is a 126% increase over the offline baseline — far outside the 15% tolerance. The task requires a field-readout (the full complex forward field), and the non-ideality budget (saturation, noise, bounded rate, drift) prevents the medium from sustaining the precision needed to converge to the baseline. Verdict is AMBIGUOUS: the rule is correct in principle, but the non-ideality model at the chosen parameters forecloses convergence on this task.

**regression — AMBIGUOUS**: Same pattern as unitary_fit. The ideal co-located loss (0.955) matches the offline baseline exactly; under non-idealities it rises to 1.251, a 31% excess (outside 15% tolerance). Perfect alignment (sign=1.00, rho=1.00) under ideal conditions confirms the rule direction is sound. Non-idealities degrade convergence beyond tolerance. Verdict: AMBIGUOUS.

**On the two learning modes distinguished by this experiment:**

The in-situ adjoint arm (Arm 2) produces `('optical','electronic')` provenance: the gradient is optical (quadrature interference), but the write is electronic (a CPU applies the phase update). This is the **boundary mode** of physical learning — the gradient computation is in the physics, but the parameter update crosses into electronics. It matches the offline baseline numerically (within floating-point rounding) on all three tasks because the update rule is identical in magnitude; only the gradient *source* differs.

The co-located medium arm (Arm 3) produces `('optical','physical-medium')` provenance exclusively: both the gradient signal and the index change that encodes the update arise from the optical field in the medium. This is the **genuinely co-located** regime. The parity task confirms it can reach offline-baseline performance even with device non-idealities; the field-readout tasks show that non-idealities impose a convergence floor that the current parameter set does not overcome.

The naive control arm confirms that uninformed random drives produce substantially higher loss on all tasks (naive losses: 0.471, 2.467, 0.467 vs. offline baselines of 0.205, 0.955, 0.299), validating that the verdict table is not a floor effect.

---

## Who computed the update?

Per-arm provenance from the audit hook (`gradient_source × write_mechanism`):

| Arm | gradient_source | write_mechanism | update integrator |
|---|---|---|---|
| 1 — offline backprop | cpu | electronic | CPU (automatic differentiation via JAX) |
| 2 — in-situ adjoint | optical | electronic | Gradient from quadrature interference field; phase written electronically by CPU |
| 3 — co-located medium | optical | physical-medium | Medium's own index evolution (`dn/dt`) integrates the update — **100% physical** |

The co-located arm's audit contains exclusively `('optical', 'physical-medium')` entries across all 6400–12800 training steps per task. `experiment.py` records every co-located update as `('optical', 'physical-medium')` and the run asserts `colocated_pure=true`, mechanically verifying that the headline co-located result is 100% physics-local and not asserted in prose. No CPU computation enters the update path. The drive signal (quadrature interference intensity) is a local observable available in the physical medium; the index shift is the medium's intrinsic response to that observable.

The in-situ arm's gradient is optical (it is computed from the quadrature interference measurable, not from AD on a CPU graph), but the write is electronic: a CPU reads the gradient and applies the phase-shifter update. This places Arm 2 at the **boundary** — the gradient is genuinely physical, but co-location is not achieved because the write mechanism is not the medium's own physics.

The offline arm (Arm 1) is the explicit CPU control: gradient via AD, write via electronic phase update. It defines the loss floor against which other arms are judged.

---

## Threshold changes

**No thresholds were weakened to obtain these verdicts.**

The thresholds held throughout all development and in the final experiment run:

- `TOL_REL = 0.15` (non-ideal loss must remain within 15% of offline baseline)
- `SIGN_MATCH_MIN = 0.95` (fraction of gradient components with matching sign)
- `RHO_MIN = 0.90` (Pearson correlation of gradient vectors)

The AMBIGUOUS verdict for unitary_fit and regression was **accepted** rather than tuned away. Weakening TOL_REL to ~1.3 would have converted regression to PASS; weakening it further would convert unitary_fit. No such adjustment was made. The findings are reported as-is: parity2 passes the co-location test including non-idealities; the field-readout tasks are genuinely ambiguous given the current non-ideality parameters.
