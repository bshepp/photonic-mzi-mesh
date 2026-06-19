# Findings — 2026-06-18 — Initial Verdict: Co-Located Adaptation on MZI Mesh

> **Follow-up:** the AMBIGUOUS field-readout verdicts are decomposed and (attempted-)recovered in
> [`2026-06-19-nonideality-sensitivity.md`](2026-06-19-nonideality-sensitivity.md).

## Observed

Experiment run: `python experiment.py` (full task ladder, all three arms + naive control).
Full test suite: 62 tests passed, 0 failures.

This run reflects the **physical-subtraction** fix (spec §3 commitment 2): the supervised
co-located arm now nets the contrastive `±β` difference **in the medium itself**, via two
opposite-coupling integration steps per epoch (no CPU forms `g_plus - g_minus`). The audit
counts therefore double versus the previous single-step run (e.g. 12800 vs 6400 for the
field tasks), and the non-ideal losses shift slightly because each non-ideality (saturation
re-evaluation, decay, noise) is applied twice per epoch.

### Verdict table

| task | verdict | offline (Arm 1) | insitu (Arm 2) | coloc-ideal (Arm 3) | coloc-nonideal (Arm 3) | naive | sign_match | rho |
|---|---|---|---|---|---|---|---|---|
| unitary_fit | AMBIGUOUS | 2.05e-01 | 2.05e-01 | 2.05e-01 | 4.21e-01 | 4.71e-01 | 1.00 | 1.00 |
| regression | AMBIGUOUS | 9.55e-01 | 9.55e-01 | 9.55e-01 | 1.27e+00 | 2.47e+00 | 1.00 | 1.00 |
| parity2 | PASS | 2.99e-01 | 2.99e-01 | 2.99e-01 | 3.03e-01 | 4.67e-01 | 0.97 | 1.00 |

Note: `insitu (Arm 2)` and `coloc-ideal (Arm 3)` losses coincide (to ~1e-6) because, in this
linear/linearized substrate, the medium's two-step physical netting of the ideal co-located
contrastive drive equals the in-situ adjoint gradient (β-independent); they differ only in who
writes the update (electronic CPU vs. the medium's own integration), which is the
BOUNDARY-vs-PASS distinction.

Raw numbers from `results/experiment.json`:

- **unitary_fit**: offline=0.205046, insitu=0.205046, coloc_ideal=0.205046, coloc_ni=0.421236, naive=0.470736, sign=1.0000, rho=1.0000; audit: `('optical','physical-medium')` × 12800 (= 2 steps/epoch)
- **regression**: offline=0.955082, insitu=0.955082, coloc_ideal=0.955082, coloc_ni=1.274407, naive=2.466947, sign=1.0000, rho=1.0000; audit: `('optical','physical-medium')` × 12800 (= 2 steps/epoch)
- **parity2**: offline=0.298547, insitu=0.298547, coloc_ideal=0.298548, coloc_ni=0.303179, naive=0.467384, sign=0.96875, rho=1.0000; audit: `('optical','physical-medium')` × 25600 (= 2 steps/epoch)

### Audit breakdown (co-located arm)

All co-located steps carry provenance `('optical', 'physical-medium')` with `colocated_pure=true` in every task. No `('cpu', ...)` or `('optical', 'electronic')` steps appear in the co-located arm's audit.

Tolerances applied: TOL_REL=0.15 (non-ideal loss vs offline baseline), SIGN_MATCH_MIN=0.95, RHO_MIN=0.90 (align_rho is 0.9999999999999999 in the JSON; shown as 1.00).

---

## Interpretation

**parity2 — PASS**: Under device non-idealities (finite response time τ, saturation, bounded index rate, additive noise, decay), the co-located medium's non-ideal loss (0.303) remains within 15% of the offline baseline (0.299) — it passes the tolerance gate. The parity task uses an intensity readout, where the measurable is directly the squared-amplitude of the forward field at each arm. Gradient alignment is near-perfect (sign=0.97, rho=1.00), confirming that the physical-medium write rule descends the loss in essentially the same direction as the true gradient. **The medium integrates the weight update — including the contrastive ±β subtraction — using local optical interference intensity alone, no CPU.**

**unitary_fit — AMBIGUOUS**: The ideal co-located loss (0.205046) matches the offline baseline to ~1e-6, and alignment is perfect (sign=1.00, rho=1.00). The gradient direction is correct. However, under non-idealities the loss degrades to 0.421, which is a ~105% increase over the offline baseline — far outside the 15% tolerance. The task requires a field-readout (the full complex forward field), and the non-ideality budget (saturation, noise, bounded rate, drift) — now applied twice per epoch as the medium integrates each ±β coupling step separately — prevents the medium from sustaining the precision needed to converge to the baseline. Verdict is AMBIGUOUS: the rule is correct in principle, but the non-ideality model at the chosen parameters forecloses convergence on this task.

**regression — AMBIGUOUS**: Same pattern as unitary_fit. The ideal co-located loss (0.955082) matches the offline baseline to ~1e-6; under non-idealities it rises to 1.274, a ~33% excess (outside 15% tolerance). Perfect alignment (sign=1.00, rho=1.00) under ideal conditions confirms the rule direction is sound. Non-idealities degrade convergence beyond tolerance. Verdict: AMBIGUOUS.

**On the two learning modes distinguished by this experiment:**

The in-situ adjoint arm (Arm 2) produces `('optical','electronic')` provenance: the gradient is optical (quadrature interference), but the write is electronic (a CPU applies the phase update). This is the **boundary mode** of physical learning — the gradient computation is in the physics, but the parameter update crosses into electronics. It matches the offline baseline numerically (within floating-point rounding) on all three tasks because the update rule is identical in magnitude; only the gradient *source* differs.

The co-located medium arm (Arm 3) produces `('optical','physical-medium')` provenance exclusively: both the gradient signal and the index change that encodes the update arise from the optical field in the medium. Crucially, the contrastive `I_nudged − I_free` netting is now performed **by the medium's own integration** — two opposite-coupling integration steps per epoch (`drive = −(η/2β)·g₊` then `drive = +(η/2β)·g₋`) — so the index physically accumulates the difference and the CPU never forms a `g₊ − g₋` vector. This is the **genuinely co-located** regime. The parity task confirms it can reach offline-baseline performance even with device non-idealities; the field-readout tasks show that non-idealities impose a convergence floor that the current parameter set does not overcome.

The naive control arm confirms that uninformed random drives produce substantially higher loss on all tasks (naive losses: 0.471, 2.467, 0.467 vs. offline baselines of 0.205, 0.955, 0.299), validating that the verdict table is not a floor effect.

---

## Who computed the update?

Per-arm provenance from the audit hook (`gradient_source × write_mechanism`):

| Arm | gradient_source | write_mechanism | update integrator |
|---|---|---|---|
| 1 — offline backprop | cpu | electronic | CPU (hand-written complex adjoint; Wirtinger, no autodiff library) |
| 2 — in-situ adjoint | optical | electronic | Gradient from quadrature interference field; phase written electronically by CPU |
| 3 — co-located medium | optical | physical-medium | Medium's own index evolution (`dn/dt`) integrates the update, **including the contrastive ±β subtraction** (two opposite-coupling steps), — **100% physical** |

The co-located arm's audit contains exclusively `('optical', 'physical-medium')` entries across all 12800–25600 weight-writes per task (two integration steps per epoch, each writing every shifter). `experiment.py` records every co-located update as `('optical', 'physical-medium')` and the run asserts `colocated_pure=true`, mechanically verifying that the headline co-located result is 100% physics-local and not asserted in prose. No CPU computation enters the update path: in particular, the contrastive `I_nudged − I_free` difference is netted by the medium's two opposite-coupling integration steps, not by a CPU subtraction — the subtlest audit point (spec §3 commitment 2), since a CPU subtraction would silently downgrade the run from PASS to BOUNDARY. The drive signal (quadrature interference intensity) is a local observable available in the physical medium; the index shift is the medium's intrinsic response to that observable.

The in-situ arm's gradient is optical (it is computed from the quadrature interference measurable, not from the hand-written CPU adjoint), but the write is electronic: a CPU reads the gradient and applies the phase-shifter update. This places Arm 2 at the **boundary** — the gradient is genuinely physical, but co-location is not achieved because the write mechanism is not the medium's own physics.

The offline arm (Arm 1) is the explicit CPU control: gradient via the hand-written complex adjoint (Wirtinger; no autodiff library), write via electronic phase update. It defines the loss floor against which other arms are judged.

---

## Threshold changes

**No thresholds were weakened to obtain these verdicts.**

The thresholds held throughout all development and in the final experiment run:

- `TOL_REL = 0.15` (non-ideal loss must remain within 15% of offline baseline)
- `SIGN_MATCH_MIN = 0.95` (fraction of gradient components with matching sign)
- `RHO_MIN = 0.90` (Pearson correlation of gradient vectors)

The AMBIGUOUS verdict for unitary_fit and regression was **accepted** rather than tuned away. Weakening TOL_REL to ~1.3 would have converted regression to PASS; weakening it further would convert unitary_fit. No such adjustment was made. The findings are reported as-is: parity2 passes the co-location test including non-idealities; the field-readout tasks are genuinely ambiguous given the current non-ideality parameters.
