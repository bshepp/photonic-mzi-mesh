# Design — 04 · Photonic MZI Mesh (coherent optical mesh + co-located adaptation)

**Date:** 2026-06-18
**Status:** DESIGN (approved; next step `writing-plans`).
**Source seed:** `../../../SEED.md` (project 04). Portfolio conventions: `../../../../README.md`.
**Depends on:** standalone — linear-algebra core; does **not** use `00-shared-harness` or the
`self-assembly` solver (different math). The coupled-learning *rule* is re-expressed here in
phase/amplitude form so the audit question stays identical to the rest of the portfolio.

---

## 1. Scope & intent

This spec covers the **full arc** of project 04 in one plan: the forward mesh (unitary blocks plus
trainable `U·Σ·V†` attenuators), an offline baseline, the in-situ adjoint arm, the self-adapting-medium arm
(including device non-idealities), and a spatially-resolved field-PDE medium backend that cross-validates
the lumped-index verdict against a faithful photorefractive model. Unlike project
01 — which split off its speculative Experiment B because that needed a genuinely new nonlinear vector
solver — project 04's headline experiment (the self-adapting medium) is *an extra index-ODE over the same
forward simulator*, so bundling it is cheap and the scientific payload **requires** the contrast between
arms to mean anything.

**The thesis under test (portfolio throughline):** a learning substrate where *the signal being processed
is the same physical event that reshapes the processor* — compute and weight-update co-located. **The
audit question, asked of every weight change: *who computes the update?*** If a CPU optimizer produces the
weight change, the substrate is a peripheral, not the learner.

**What makes project 04 distinctive.** For photonics the audit question splits cleanly into **two axes**:

- *Who computes the gradient (descent direction)?* — a CPU, or the optics (a physically measurable
  interference intensity)?
- *Who writes the update?* — an electronic controller setting voltages, or the medium integrating the
  change by its own dynamics?

The classic in-situ-training result (Hughes et al. 2018) makes the **gradient** optical while the **write**
stays electronic. That is the honest **BOUNDARY** verdict the seed names: a fast *inference* substrate, not
a *co-located learner*. A true PASS requires **both** axes physical — a self-adapting medium whose index
integrates the update from the light field itself. The whole project is the contrast between these.

**Honest framing of stakes.** Arms 1–2 are near-foregone (Shen et al. 2017 trained a coherent mesh; Hughes
et al. 2018 demonstrated in-situ adjoint gradients). Their value here is to **validate the simulator,
establish the representability ceiling and the BOUNDARY control, and prove the gradient machinery** the
PASS test depends on. The genuine scientific bet lives in **Arm 3b** (the co-located medium rule) and
whether it survives device non-idealities.

---

## 2. Architecture (Approach A — lumped unitary mesh + hand-written complex adjoint)

Build the mesh as a stack of MZI layers giving a unitary `U(θ,φ)`; forward is complex matvec + per-layer
nonlinearity — "pure complex linear algebra, very cheap," as the seed asks. All three training arms plug
into the **same forward** and the **same audit hook**. The self-adapting medium's index is a **lumped `n`
per phase shifter** (not a spatial PDE): enough to carry finite response, saturation, noise, and drift
while staying cheap. The adjoint is **hand-written** (no jax) — appropriate, because the adjoint method is
the very physics under study.

Rejected alternatives: a full field/PDE simulator (Approach B — physically faithful but expensive and risks
becoming the project); reusing a photonic library (Approach C — loses tight control over the audited
mechanism and the custom medium ODE).

### Module layout

House code pattern: small focused modules; functions return numbers; each runnable module has a `main()`
that prints a table + dumps JSON; one pytest module per source module. Dependencies: `numpy`, `scipy`,
`pytest`. All files in the project root.

| Module | Purpose | Origin |
|---|---|---|
| `mesh.py` | 2×2 MZI block (internal phase θ, external phase φ) → **Clements rectangular** decomposition → layered N×N unitary `U(θ,φ)`; forward complex-field propagation; **trainable** diagonal attenuator `Σ` enabling non-unitary `U·Σ·V†` linear maps (in scope; off by default). | new |
| `nonlinearity.py` | Per-layer optical activation: electro-optic (Williamson et al. 2020) and saturable-absorption, each as `f(z)` and `f'(z)` (the derivative is needed by the adjoint). | new |
| `medium.py` | The self-adapting layer (lumped backend): index `n` per phase shifter; the law `dn/dt = g(|E|²,n)`; non-idealities (finite response τ, saturation `n_max`, bounded `dn/dt`, noise, drift/decay). Phase maps linearly from index: `φ = k·L·n`. | new |
| `field_pde.py` | The self-adapting layer (faithful backend): a spatially-resolved photorefractive index PDE `∂n/∂t = D∇²n + g(|E(x)|²,n)` behind the **same seam** as `medium.py`; used to confirm the lumped-index PASS/BOUNDARY verdict survives a faithful model. Sequenced last; cannot block the core verdict. | new |
| `adjoint.py` | Hand-written complex adjoint / in-situ backprop: forward field, injected adjoint (error) field, per-shifter gradient — the **quadrature** field-overlap (`Im(E_fwd*·E_adj)` for phase shifters; see §3) — recovered from an interference-intensity measurement; finite-difference cross-check. | new |
| `training.py` | The three drivers — `train_offline`, `train_insitu_adjoint`, `train_colocated_medium` — sharing forward + audit. | new |
| `tasks.py` | The task ladder (datasets + error metrics). | new |
| `audit.py` | The audit hook — two-axis provenance per update (§6). | new |
| `verdict.py` | Pre-registered PASS/BOUNDARY/FORECLOSE/AMBIGUOUS logic + gradient-alignment stats. | new |
| `experiment.py` | Driver: runs the ladder across all arms → verdict table + JSON. | new |

Plus `tests/` (one per source module), `README.md`, `requirements.txt`, a Python `.gitignore`, and `docs/`.

### The forward model

Data `x` is **amplitude-encoded** into the input complex field. A *layer* = unitary mesh `U(θ,φ)`
(with a **trainable** diagonal attenuator `Σ` for the `U·Σ·V†` / Shen-2017 factorization — in scope,
**off by default**, enabled when a task needs non-unitary amplitude transforms; `Σ` trains under all three
arms with its own audit provenance) followed by a nonlinearity `f`. Layers stack; the output is read as **port intensities `|E_out|²`**
(photodetection — the optical phase is not directly observable, which is the constraint the in-situ method
must respect). Linear-mesh tasks use a single unitary with `f = identity`; optical-NN tasks alternate
unitary + nonlinearity. Mesh size `N` is configurable, small (4–8 modes) for the demos.

---

## 3. The three training arms (the heart)

### Arm 1 — Offline baseline (the "CPU computes the update" control)

Hand-written complex backprop (Wirtinger gradients) through the mesh + nonlinearities; gradient descent to
convergence → the **representability ceiling**. Cross-checked against finite differences. Provenance
`(gradient: cpu, write: electronic)`. Allowed *only* as the baseline.

### Arm 2 — In-situ adjoint (Hughes 2018) — the BOUNDARY arm

Per example, three *physical* steps:

1. **Forward** — inject input; the forward field `E_fwd` is present at every phase shifter.
2. **Adjoint** — inject an adjoint source `∝ (target − output)*` from the output ports; propagate back
   through the reciprocal mesh → `E_adj`.
3. **Gradient** — at each shifter, `∂L/∂φ = 2·Im(E_fwd*·E_adj)`, recovered from the *photodetectable*
   **quadrature** interference intensity `|E_fwd + i·E_adj|² − |E_fwd|² − |E_adj|²` (the 90° reference is
   required for phase shifters; see §3 Arm 3b commitment 1).

Then **a CPU reads the gradients and writes the phase updates electronically** → provenance
`(gradient: optical, write: electronic)` → **BOUNDARY**.

- *Correctness commitment.* This gradient must agree with Arm 1's backprop **and** finite differences (the
  test is the proof).
- *Nonlinear note.* Through nonlinear layers the adjoint propagates through the **linearized** system (the
  activation's local derivative): exact for the linear mesh, a stated small-signal approximation for the
  optical NN.

### Arm 3 — Self-adapting medium — the PASS candidate

The lumped index `n` per shifter evolves by `dn/dt = g(|E|²,n)`; the phase follows `φ = k·L·n`.

- **3a — naive unsupervised control.** `g` sees only `|E_fwd|²` → self-organizes to the input statistics,
  **expected not** to descend task loss (the clean negative result). If it *does* descend loss, the task is
  trivial or there is a supervision leak — flagged.
- **3b — co-located supervised rule (the bet).** Present the forward field **and** the injected error field
  together; the index responds to the interference intensity `I = |E_fwd + β·E_adj|²`, whose contrastive
  difference recovers a bilinear field overlap:

  ```
  (1/β) (I_nudged − I_free)  →  2·Re(E_fwd*·E_adj_q)   as β→0
  ```

  The medium **integrates this into `Δn` by its own physics** — no CPU computes a per-element update.
  Expressed in the two-phase contrastive form (free field → nudged field) so the audit is identical to the
  portfolio's coupled-learning rule. Provenance `(gradient: optical, write: physical-medium)` → **PASS
  candidate**. The "nudge" (injecting the error field) is a global *boundary* action — allowed, exactly like
  clamping outputs in coupled learning — but no global gradient is computed or written per element.

  **Three mechanism commitments (each would silently sink the PASS if wrong; all are pinned by tests):**

  1. *Quadrature.* The loss gradient at a **phase** shifter is `∂L/∂φ = 2·Im(E_fwd*·E_adj)` — differentiating
     `e^{iφ}` brings a factor `i` that rotates the real overlap into the imaginary one. A raw
     `|E_fwd + E_adj|²` interference measures the **real** overlap; to make the medium integrate the
     **imaginary** one, the adjoint must be injected at **90°** (`E_adj_q = i·E_adj`, i.e. `|E_fwd + i·E_adj|²`).
     `test_medium.py`/`test_adjoint.py` pin the correct quadrature and sign — a mismatch fails the
     alignment test, which *is* the proof.
  2. *Physical subtraction (the subtlest audit point).* The contrastive `I_nudged − I_free` must be netted
     **by the medium itself** — via an antisymmetric `±β` nudge with sign-flipped coupling between the two
     phases, so the index physically accumulates the difference. If a CPU instead reads two intensities and
     subtracts them to form `Δn`, that is an **electronic write** and the run collapses from PASS to BOUNDARY.
     The audit must therefore confirm the subtraction is physical, not just that the gradient is optical.
  3. *Response-time coupling.* During the two phases the index is itself drifting (finite τ), so free/nudged
     separability is not free; the non-ideality arm stress-tests whether the contrastive difference survives
     a realistic τ relative to the phase dwell time.
- **Non-idealities (required for a hardware-credible verdict).** finite response time τ (low-pass on
  `dn/dt`), saturation (`g→0` as `n→n_max`; `n` clipped to `[n_min, n_max]`), bounded `|dn/dt|`, additive
  noise, and passive drift/decay (`n` relaxes toward `n_0` with time constant `τ_decay`). The PASS must
  **survive these** to count.

### Sign correctness (both physical arms)

The `±` convention is **verified, not asserted**: the update must descend the loss, checked against the
adjoint/offline gradient (§5). A sign error fails the gradient-alignment test — the test *is* the proof.

### The `β` sweep

Coupled learning / equilibrium propagation equals the true gradient only as `β→0` (Scellier & Bengio 2017).
A small `β` sweep shows the alignment-vs-`β` tradeoff (smaller `β` → better alignment, more numerical noise)
and picks the operating `β` for Arms 2 and 3b.

---

## 4. Tasks & data flow

### Task ladder

- **L1 — linear mesh (the clean alignment keystone).** (i) **target-unitary fit**: train phases so the mesh
  reproduces a random Haar unitary (Frobenius distance); (ii) **linear regression**: map input-field
  amplitudes to an output drawn from a linear ground truth. `f = identity`, single unitary — no
  nonlinearity confound, so a failure to learn is attributable to the *rule*.
- **L2 — nonlinear mesh (the throughline).** **XOR (parity-2) → parity-N**: requires the nonlinearity and
  connects to the portfolio's parity-wall thesis ("does the signed-amplitude mesh escape the wall?"). The
  mesh has signed/complex amplitudes + nonlinearity, so parity is *representable*; the question is whether
  the co-located rule can *learn* it.
- **L3 — optional stretch.** A small multiclass task (e.g. 3-class synthetic).

### Data flow (per arm, per task)

```
build_mesh (N modes, layers, I/O ports)  →  init phases (random)
   └─ for epoch in epochs:
        forward(inputs)                    → E_fwd, output intensities
        [Arm 2/3b] inject adjoint(target)  → E_adj
        Δ = update_rule(...)               → phase/index update (tagged by audit)
        apply update (clip phases / integrate n with non-idealities)
        record task_error(epoch)
   →  evaluate vs Arm-1 baseline  →  verdict + JSON
```

Full-batch is fine; the forward is batched over patterns.

**Error metric.** Normalized MSE between output intensities and target (relative error for the unitary fit;
classification accuracy + cross-entropy for L2/L3).

---

## 5. Baselines, alignment & verdict logic

**True gradient (offline reference).** Hand-written complex backprop through the mesh + nonlinearities,
cross-checked by finite differences on a tiny mesh. Gradient descent to convergence = the **representability
+ learnability ceiling** and the `(cpu, electronic)` control.

**Gradient alignment (mechanism check).** At matched phases, compare each physical update to `−∂L/∂φ`:

- **sign-match fraction** (elements where signs agree),
- **Pearson ρ / cosine similarity**,

measured across the `β` sweep (expect → 1.0 as `β→0`) for both Arm 2 (the measured adjoint gradient) and
Arm 3b (the medium's `Δn`).

### Pre-registered verdicts

| Verdict | Condition |
|---|---|
| **PASS** | Arm 3b reaches Arm-1 baseline error within `tol`, **survives the non-idealities**, audit shows 100% `(optical, physical-medium)`, and `Δn` aligns with `−∂L/∂φ` (sign-match ≥ 0.95, ρ ≥ 0.9 at operating `β`) → *the medium computes **and** writes the update; a co-located learner.* |
| **BOUNDARY** | Arm 2 trains the task well (gradient optical) but Arm 3b fails to descend loss, or descends it only **without** the non-idealities → *a fast in-situ-gradient substrate, not a co-located learner* (the seed's honest expected outcome for current photonic hardware). |
| **FORECLOSE** | Even Arm 2 cannot train where Arm 1 can → *representable but not in-situ learnable* (separates representability from learnability). |
| **AMBIGUOUS** | Learns but misses baseline, alignment is weak, or PASS holds only in the idealized (non-ideality-free) limit. |

`tol` (~10–20% relative) and the alignment thresholds are config constants set **deliberately high** (a
linear substrate should align near-perfectly). They are loosened **only incrementally and only if they are
demonstrably blocking** a genuine result, with each relaxation recorded in the findings doc (so a moved
goalpost is always visible). **Control sanity:** Arm 3a (naive unsupervised) must **not** descend task loss;
if it does, the task is trivial or there is a leak.

---

## 6. The audit hook

The honesty mechanism that makes *"who computes the update?"* a logged, checkable fact — and, uniquely for
photonics, splits it into two axes recorded for **every** update:

- `gradient_source ∈ {cpu, optical}` — descent direction from a CPU, or from a physical interference
  intensity?
- `write_mechanism ∈ {electronic, physical-medium}` — written by a controller, or integrated by the
  medium's own dynamics?

The three arms log distinctly: Arm 1 `(cpu, electronic)`, Arm 2 `(optical, electronic)`, Arm 3b
`(optical, physical-medium)`. **Run-end assertions:** the headline PASS run must be 100%
`(optical, physical-medium)`; the baseline must be `(cpu, electronic)`; any unexpected mix is flagged as a
bug. The JSON summary reports the provenance breakdown. The thesis claim becomes mechanically verifiable,
not asserted in prose — and the BOUNDARY-vs-PASS distinction is exactly the difference between the
`write_mechanism` values.

---

## 7. Testing strategy

TDD; one test module per source module; `numpy` + `scipy` + `pytest`. **No jax** — the adjoint is
hand-written (it is the physics under study). Two keystones carry the whole thesis.

| Test module | Key checks |
|---|---|
| `test_mesh.py` | Clements decomposition reconstructs a target unitary; `U†U = I`; forward matches a hand-solved 2×2 / 4×4 mesh; layer composition; `U·Σ·V†` reproduces a target non-unitary linear map when `Σ` is enabled. |
| `test_nonlinearity.py` | `f'` matches finite difference for electro-optic + saturable forms; identity passthrough. |
| `test_adjoint.py` | **[keystone]** measured adjoint gradient ≡ Arm-1 backprop ≡ finite difference on a tiny mesh; the **quadrature** interference measurement recovers `Im(E_fwd*·E_adj) = ½·∂L/∂φ` with the correct sign; reciprocity. |
| `test_medium.py` | **[keystone]** supervised `Δn → −∂L/∂φ` as `β→0` (sign-match→1, ρ→1) **only** with the correct quadrature; the contrastive difference is physically netted by the index (antisymmetric `±β`), not by a CPU subtraction; each non-ideality behaves (saturation caps, decay relaxes, bounded rate, noise statistics); naive 3a does not descend loss. |
| `test_field_pde.py` | The spatially-resolved backend agrees with the lumped model in the appropriate limit (small element, fast diffusion); the field-PDE medium reproduces the same PASS/BOUNDARY verdict on a tiny task. |
| `test_tasks.py` | L1/L2/L3 datasets & error metrics; untrained-network null sanity. |
| `test_audit.py` | two-axis provenance tagging; PASS run asserts 100% `(optical, physical-medium)`; mixed run flagged. |
| `test_verdict.py` | known synthetic inputs → correct PASS / BOUNDARY / FORECLOSE / AMBIGUOUS. |
| `test_training.py` | each driver runs an epoch, reduces loss on a representable task (Arms 1, 2, 3b), tags provenance correctly. |
| `test_experiment.py` | end-to-end smoke on a tiny config → verdict + JSON. |

`test_adjoint.py` (the gradient is real and measurable) and `test_medium.py` (`Δn ≡ −gradient` as `β→0`
under non-idealities) are the two tests the PASS verdict rests on.

---

## 8. Repository setup (after the implementation plan)

Once the implementation plan exists, create a proper repository for this project:

- **Name:** `photonic-mzi-mesh` (drops the `04-` portfolio-ordering prefix, per user request; user runs
  01–05 simultaneously, so the repo name must not collide with the folder numbering).
- **Contents:** full repo skeleton — source modules, `tests/`, `docs/` (with this spec), `README.md`,
  `requirements.txt`, and a Python **`.gitignore`** (`__pycache__/`, `*.pyc`, `.pytest_cache/`, venv,
  results scratch, etc.).
- `git init` at the start of implementation; frequent commits.
- **Outward-facing confirmation gate.** Creating a GitHub remote and pushing is a publish action. Before
  pushing, confirm **name, visibility (public/private), and GitHub account/owner** with the user. Do not
  push without that confirmation.

---

## 9. Scope notes

**Pulled into scope (per user, "because we can"):**

- **Spatially-resolved field-PDE medium backend** (`field_pde.py`) — a faithful photorefractive PDE behind
  the same medium seam, cross-validating that the lumped-index verdict survives a realistic model. Sequenced
  **last** so it cannot block or delay the core verdict; the lumped model remains the primary path.
- **`U·Σ·V†` factorization with trainable attenuators** — `Σ` is a first-class trainable layer (off by
  default), enabling non-unitary amplitude transforms and general linear maps under all three arms.

**Deferred (genuinely out):**

- **Hardware** — compute/simulation first, per portfolio convention.
- **Large meshes / real datasets** (Shen-2017-scale vowel/image classification) — the project isolates the
  learning-rule question on small, controlled tasks; scale-up is a later concern.

---

## 10. References

- Shen et al., *Nat. Photonics* 11, 441 (2017) — "Deep learning with coherent nanophotonic circuits."
- Hughes, Minkov, Shi, Fan, *Optica* 5, 864 (2018) — "Training of photonic neural networks through in situ
  backpropagation and gradient measurement" (the adjoint / measurable-intensity method).
- Clements et al., *Optica* 3, 1460 (2016) — "Optimal design for universal multiport interferometers"
  (rectangular mesh decomposition).
- Reck et al., *PRL* 73, 58 (1994) — original triangular interferometer decomposition (background).
- Williamson et al., *IEEE J. Sel. Top. Quantum Electron.* 26, 7700412 (2020) — "Reprogrammable electro-optic
  nonlinear activation functions for optical neural networks."
- Wright et al., *Nature* 601, 549 (2022) — "Deep physical neural networks trained with backpropagation"
  (physics-aware training; the BOUNDARY framing).
- Stern, Hexner, Rocks, Liu, *PRX* 11, 021045 (2021) — coupled learning (the local two-phase rule re-expressed
  here). Scellier & Bengio (2017) — equilibrium propagation (the `β→0` gradient limit).
- Psaltis et al. — photorefractive volume-hologram learning (background for the self-adapting medium).
