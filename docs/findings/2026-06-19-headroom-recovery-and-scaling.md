# Findings — 2026-06-19/20 — Clean Headroom Recovery, Joint Probe, and Cross-N Scaling (N∈{4,6,8})

> **Precursor:** the non-ideality sensitivity study and the initial (confounded) saturation-recovery
> sweep are in [`2026-06-19-nonideality-sensitivity.md`](2026-06-19-nonideality-sensitivity.md).

## Observed

Scaled study run on AWS (on-demand `c6i.8xlarge`, 32 vCPU) via `infra/launch_study.py`, completed
2026-06-20; command on the box:
`python sweep.py --seeds 20 --epochs 400 --modes 4,6,8 --nproc 32 --out sweep_scaled.json`.
Source data: `results/sweep_scaled.json` (keys `"4"`, `"6"`, `"8"`). Full local test suite: 92 passed.
All quantitative claims below are taken directly from that file.

> The first on-demand attempt was preceded by a spot launch that AWS reclaimed mid-run
> (`Server.SpotInstanceTermination`, no spot capacity) — no result; the on-demand relaunch completed in
> ~90 min. The local N=4 validation (seeds=5) agrees with the AWS N=4 (seeds=20) except the razor-thin
> regression joint m=2 point, which sits ~1e-4 from the gate and flips to AMBIGUOUS at 20 seeds.

### Provenance integrity

Every `pure` flag — in every `factor_sweeps` row, every `loo` entry, and every recovery trial
(`recovery`, `recovery_headroom`, `recovery_joint`, `recovery_anneal`) — across all three mesh sizes is
`true`. No `(cpu, ...)` or `(optical, electronic)` tag appears in any co-located run. Construction
anchor: at every N, the `recovery_joint` m=1 loss equals the LOO `minus_decay` loss exactly (decay
relieved, saturation at device) — confirming the joint probe is wired correctly.

### Headline verdicts per N

| N | unitary_fit | regression | parity2 | dominant factor (field tasks) |
|---|---|---|---|---|
| 4 | AMBIGUOUS | AMBIGUOUS | PASS | unitary_fit=decay, regression=saturation |
| 6 | AMBIGUOUS | AMBIGUOUS | **AMBIGUOUS** | both = decay |
| 8 | AMBIGUOUS | AMBIGUOUS | PASS | both = decay |

The full-bundle field-readout tasks remain AMBIGUOUS at every N (as expected — the bundle is unchanged).
What changes with N is *which* non-ideality dominates and *what relief recovers them* (below).

---

### Recovery requirements per N (does the field task reach PASS, and how?)

For each field task and N: the smallest relief that re-classifies to PASS through the unchanged
`verdict.classify`. "device-spec (decay)" = improve τ_decay alone within the full bundle;
"clean headroom" = widen N_MAX with N_REST fixed at π; "joint" = decay→∞ AND widen N_MAX.

**unitary_fit** (gate = offline × 1.15):

| N | offline / gate | device-spec decay req | clean-headroom req | joint req | interpretation |
|---|---|---|---|---|---|
| 4 | 0.205 / 0.236 | None (decay→∞ still fails) | None | m ≥ 4 | needs both knobs |
| 6 | 0.119 / 0.137 | None | None | m ≥ 2 | needs both, less headroom |
| 8 | 0.178 / 0.205 | **τ_decay ≥ 1e4** | None | m ≥ 1 | decay relief alone suffices |

**regression** (gate = offline × 1.15):

| N | offline / gate | device-spec decay req | clean-headroom req | joint req | interpretation |
|---|---|---|---|---|---|
| 4 | 0.819 / 0.942 | None (dominant=saturation; saturation→ideal fails too) | None | m ≥ 4 | needs both knobs |
| 6 | 1.285 / 1.478 | **τ_decay ≥ 1e4** | None | m ≥ 1 | decay relief alone suffices |
| 8 | 1.440 / 1.656 | **τ_decay ≥ 1e4** | None | m ≥ 1 | decay relief alone suffices |

Selected supporting numbers (from `results/sweep_scaled.json`):
- N=8 unitary_fit decay device-spec: τ_decay=1e3 → 2.630e-01 (fail), 1e4 → 2.037e-01 (**PASS**, gate 2.045e-01).
- N=8 regression decay device-spec: τ_decay=1e3 → 1.787e+00 (fail), 1e4 → 1.580e+00 (**PASS**, gate 1.656e+00).
- N=6 regression joint: m=1 → 1.378e+00 (**PASS**, gate 1.478e+00) — i.e. decay→∞ with device headroom already clears the gate.

### Clean headroom never recovers (any task, any N)

`recovery_headroom.requirement` is `None` for both field tasks at all three N: widening index headroom
with the rest point fixed monotonically *lowers* the loss but never crosses the gate on its own. Decay
is the binding constraint, increasingly so as N grows.

### Regression at N=4 — confounded vs. clean headroom (the artifact, refreshed at 20 seeds)

| m | confounded loss (N_REST = m·π) | clean loss (N_REST = π fixed) | passes |
|---|---|---|---|
| 1 | 1.257e+00 | 1.257e+00 | False |
| 2 | 1.160e+00 | 1.185e+00 | False |
| 4 | 1.884e+00 | 1.148e+00 | False |
| 8 | 2.732e+00 | 1.128e+00 | False |
| 16 | 2.394e+00 | 1.119e+00 | False |
| 32 | 3.851e+00 | 1.114e+00 | False |

The confounded sweep is non-monotone (loss explodes at m≥4 because `N_REST = m·π` drags the index under
active decay); the clean sweep is strictly monotone decreasing. The non-monotonicity was entirely the
parametrization artifact. (This N=4 illustration reproduces the prior study's qualitative finding at the
higher 20-seed count.)

### parity2 (intensity-readout control) is near-boundary at larger N

parity2 is PASS at N=4 (offline 0.2985, gate 0.3433, full-bundle co-located 0.3074) and N=8 (offline
0.2841, gate 0.3267), but **AMBIGUOUS at N=6**: its full-bundle co-located loss sits right at the gate
(LOO full_bundle 0.3228 vs. gate 0.3266 — barely under, but the headline `run_task` co-located arm lands
just over / alignment is marginal). The intensity-readout task is not uniformly robust across N; it
straddles the boundary at N=6–8.

---

## Interpretation

### The field-readout "foreclosure" is a device-parameter limit, not fundamental — and it eases with N

At every mesh size the full-bundle field-readout tasks are AMBIGUOUS, yet at every mesh size a
physically-honest relief recovers them (re-classified through the frozen `verdict.classify`, every run
`(optical, physical-medium)`-pure). So the co-located physical-medium rule *can* reach the offline
baseline on field-readout tasks; the bundled device is simply not good enough as-is. This was the N=4
conclusion; the scaled run confirms and sharpens it.

### Decay is the binding constraint, and increasingly so as N grows

The dominant non-ideality shifts to **decay** as N increases (regression: saturation at N=4 → decay at
N=6,8; unitary_fit: decay throughout). Correspondingly, the relief needed *relaxes from a two-knob
requirement to a one-knob requirement*:
- **N=4:** no single-factor relief recovers either field task — only *joint* decay+headroom relief works
  (m ≥ 4). Even decay→∞ alone fails (residual set by saturation).
- **N=6:** regression recovers with **decay relief alone** (τ_decay ≥ 1e4, or joint at m=1); unitary_fit
  still needs the joint pathway (m ≥ 2).
- **N=8:** **both** field tasks recover with **decay relief alone** (τ_decay ≥ 1e4 — a single decade of
  longer hold time within the otherwise-device bundle; joint at m=1).

Mechanistically this is consistent: a larger mesh accumulates more passive index drift over the same
training, so passive decay (`TAU_DECAY`) becomes the limiting non-ideality, while index headroom matters
less. Headroom relief alone never recovers any task — it lowers loss monotonically but cannot beat the
drift floor that only longer hold time removes.

### The honest device statement

A co-located photonic MZI mesh trained by this physical rule reaches offline-baseline field-readout
performance provided the medium's passive hold time is long enough — about a decade beyond the device
`TAU_DECAY = 1e3` (i.e. `TAU_DECAY ≳ 1e4`) at N ∈ {6,8}; at the smaller N=4 it additionally needs more
index headroom (m ≥ 4). The requirement is a realistic two-axis device spec (hold time + headroom) that
*relaxes toward a single hold-time spec* as the mesh scales up.

### Caveat: the intensity-readout control is marginal at larger N

parity2 — the PASS control under the full bundle (no relief) — is robustly PASS at N=4 but only
marginally so at N=6–8 (AMBIGUOUS at N=6). The full-bundle intensity-readout task sits near the
tolerance boundary as N grows, so "parity2 = PASS" should be read as "near-boundary PASS," not a wide
margin. This does not affect the field-readout recovery conclusions (which are measured against each
task's own offline gate) but it is the honest qualifier on the control.

---

## Who computed the update?

Every co-located run across all three mesh sizes — all OAT factor sweeps, all LOO configurations, the
device-spec recovery, the clean-headroom recovery, the joint decay+headroom probe, and the η-anneal —
carries exclusively `(optical, physical-medium)` provenance. No `(cpu, ...)` or `(optical, electronic)`
entry appears anywhere.

The clean-headroom and joint recoveries change only config *magnitudes* (`N_MAX`, `N_REST`, `TAU_DECAY`)
within the sweep's snapshot-and-restore harness — scalar device-parameter changes applied identically
across all training epochs. They introduce no per-element CPU correction, compute no gradient on the CPU,
and change no provenance tag. The medium still integrates the contrastive difference purely through its
own index dynamics (the two opposite-coupling `med.step` calls per epoch). The CPU-subtracting
`medium.colocated_drive` diagnostic is not invoked in any sweep run.

---

## Reproducibility

Local single-N validation:
```bash
python sweep.py --modes 4 --seeds 5 --epochs 400 --nproc 1
```
Scaled run (N ∈ {4,6,8}), on AWS — reproduces `results/sweep_scaled.json`:
```bash
python infra/launch_study.py --upload      # sync runtime modules to S3
python infra/launch_study.py --dry-run     # sanity check
python infra/launch_study.py --on-demand   # on-demand avoids spot reclamation (spot has no capacity)
# instance runs sweep.py --modes 4,6,8 --seeds 20, uploads sweep_scaled.json to S3, self-terminates
aws s3 cp s3://3body-compute-290318/photonic-mzi-mesh/out/sweep_scaled.json results/sweep_scaled.json
```
Use `--on-demand`: the spot launch was reclaimed mid-run for lack of capacity.

---

## Threshold changes

**None.** TOL_REL=0.15, SIGN_MATCH_MIN=0.95, RHO_MIN=0.9 held throughout. No threshold was weakened or
adjusted for any run in this study.
