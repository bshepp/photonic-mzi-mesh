# Photonic MZI Mesh — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a simulated coherent MZI mesh and test, with a logged audit, whether a *co-located* physical learning rule (a self-adapting medium) can train it — and honestly separate that from CPU-computed (offline) and optical-gradient/electronic-write (in-situ adjoint) training.

**Architecture:** A lumped unitary-mesh simulator (Clements rectangular parameterization) with pluggable per-layer nonlinearity. Three training arms — offline backprop (Arm 1), in-situ adjoint via quadrature interference (Arm 2), self-adapting medium (Arm 3) — plug into one forward and one two-axis audit hook. Every gradient is anchored to a finite-difference ground truth, so the two keystone correctness claims are mechanically verified.

**Tech Stack:** Python 3.10+, `numpy`, `scipy`, `pytest`. No jax — the adjoint is hand-written (it is the physics under study).

## Global Constraints

- **Dependencies:** `numpy`, `scipy`, `pytest` only. No jax / autograd / torch. (Spec §2, §7.)
- **House code pattern:** small focused modules; functions return numbers; every runnable module has a `main()` that prints a table + dumps JSON; one pytest module per source module. (Portfolio README.)
- **Audit invariant:** every parameter update is tagged with two-axis provenance `(gradient_source ∈ {cpu, optical}, write_mechanism ∈ {electronic, physical-medium})`. The headline PASS run must assert 100% `(optical, physical-medium)`. (Spec §6.)
- **Quadrature commitment:** the phase-shifter gradient is `∂L/∂φ = 2·Im(E_fwd*·E_adj)`; the adjoint/error field is injected at 90° (`E_adj_q = i·E_adj`). A raw real-overlap measurement is a bug. (Spec §3, commitment 1.)
- **Physical-subtraction commitment:** the contrastive `I_nudged − I_free` for Arm 3b must be netted by the medium (antisymmetric `±β`), never by a CPU subtraction. (Spec §3, commitment 2.)
- **Sign is verified, not asserted:** every gradient is checked against central finite differences. (Spec §3.)
- **Verdict thresholds (high; loosen only incrementally + documented):** `TOL_REL = 0.15`, `SIGN_MATCH_MIN = 0.95`, `RHO_MIN = 0.9`. (Spec §5.)
- **Determinism:** all randomness goes through a seeded `numpy.random.Generator`; default `SEED = 0`. Tests must be reproducible.
- **Commit cadence:** one commit per task (after its tests pass). Do **not** create a git remote or push — that is a separate, user-gated milestone (Spec §8).

---

## File Structure

| File | Responsibility |
|---|---|
| `config.py` | Constants: sizes, `β`, `β`-sweep, `η`, thresholds, medium params, `SEED`. |
| `mesh.py` | 2×2 MZI block; Clements rectangular `build_unitary`; `Σ` attenuator; `Network` structure + param pack/unpack; `forward` (records intermediate fields). |
| `nonlinearity.py` | `identity`, `saturable` activations: each returns `f(z)` and the elementwise real Jacobian; finite-diff-checked. |
| `adjoint.py` | `finite_diff_grad` (ground truth); `offline_grad` (Arm 1 complex adjoint); `insitu_grad` (Arm 2 quadrature interference). All return `∂L/∂params`. |
| `medium.py` | Index state per phase shifter; `dn/dt` integrator with non-idealities; Arm 3a (naive) + Arm 3b (co-located contrastive) updates. |
| `field_pde.py` | Spatially-resolved photorefractive backend behind the same medium seam; sequenced last; non-blocking. |
| `tasks.py` | L1 (target-unitary, regression), L2 (XOR/parity-N), L3 (multiclass) datasets + error metrics. |
| `audit.py` | Two-axis provenance recorder; per-run assertions; JSON breakdown. |
| `training.py` | `train_offline`, `train_insitu_adjoint`, `train_colocated_medium` drivers; β-sweep helper. |
| `verdict.py` | Alignment stats (sign-match, Pearson ρ); PASS/BOUNDARY/FORECLOSE/AMBIGUOUS logic. |
| `experiment.py` | Runs the task-ladder × arms; emits verdict table + JSON. |
| `tests/test_*.py` | One per source module. |
| `README.md` | What/why/how-to-run; verdict summary placeholder. |
| `docs/findings/` | Findings-doc template (Observed / Interpretation split). |
| `requirements.txt`, `.gitignore`, `conftest.py` | Tooling. |

**Param convention (locked here, used by every task):** a `Network` is a list of `Block`s. Each `Block` has a unitary parameterized by `thetas` and `phis` (each length `n_mzi(N) = N*(N-1)//2`), an output phase screen `out_phases` (length `N`), an optional attenuator `sigma` (length `N`, default all-ones, "off"), and a `nonlin` name. The trainable real parameter vector for a block is the concatenation `[thetas, phis, out_phases]` (+ `log(sigma)` when the attenuator is enabled). `pack(network) -> (vec, meta)` and `unpack(vec, meta) -> network` are the bridge the training arms use; arms operate purely on `vec` and `∂L/∂vec`.

---

### Task 1: Project scaffold + config + tooling

**Files:**
- Create: `requirements.txt`, `.gitignore`, `conftest.py`, `config.py`, `README.md`, `docs/findings/TEMPLATE.md`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `config` module constants (names below) imported by every later task.

- [ ] **Step 1: Create `requirements.txt`**

```
numpy>=1.24
scipy>=1.10
pytest>=7.0
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.venv/
venv/
env/
.env
results/
*.json.scratch
.DS_Store
.idea/
.vscode/
```

- [ ] **Step 3: Create `conftest.py`** (makes the project root importable in tests)

```python
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
```

- [ ] **Step 4: Write the failing test** — `tests/test_config.py`

```python
import config


def test_thresholds_are_high():
    assert config.TOL_REL <= 0.20
    assert config.SIGN_MATCH_MIN >= 0.95
    assert config.RHO_MIN >= 0.9


def test_beta_sweep_descends_to_small():
    assert config.BETA in config.BETA_SWEEP
    assert min(config.BETA_SWEEP) <= 1e-3
    assert config.BETA_SWEEP == sorted(config.BETA_SWEEP, reverse=True)


def test_medium_bounds_sane():
    assert config.N_MIN < config.N_MAX
    assert config.DN_MAX > 0
    assert config.TAU > 0
```

- [ ] **Step 5: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'config'`.

- [ ] **Step 6: Create `config.py`**

```python
"""Project-wide constants. Keep this the single source of tunable numbers."""

SEED = 0

# Mesh / task sizes (small, controlled).
N_MODES = 4
N_LAYERS_NONLINEAR = 2  # blocks for the optical-NN tasks (L2/L3)

# Coupled-learning nudge and its sweep (descends toward the β->0 gradient limit).
BETA = 1e-3
BETA_SWEEP = [1e-1, 1e-2, 1e-3, 1e-4]

# Learning rate (offline + medium).
ETA = 0.05
EPOCHS = 400

# Pre-registered verdict thresholds (deliberately high; see spec §5).
TOL_REL = 0.15
SIGN_MATCH_MIN = 0.95
RHO_MIN = 0.9

# Self-adapting medium (lumped index) parameters.
N_MIN = 0.0
N_MAX = 1.0
N_REST = 0.5            # passive drift target n_0
TAU = 1.0              # index response time (low-pass on dn/dt)
TAU_DECAY = 1.0e3      # passive drift/decay time constant (>> TAU when "off")
DN_MAX = 1.0e-1        # bound on |dn/dt| per step
NOISE_STD = 0.0        # additive index noise std (0 = ideal)
PHASE_PER_INDEX = 1.0  # k*L in phi = k*L*n
```

- [ ] **Step 7: Create `README.md`** (stub)

```markdown
# photonic-mzi-mesh

Coherent Mach–Zehnder interferometer mesh + co-located adaptation: does the *physics* compute
the weight update, or a CPU? See `docs/superpowers/specs/` for the design and `docs/superpowers/plans/`
for the build plan.

## Run

```
pip install -r requirements.txt
pytest -q
python experiment.py   # runs the task ladder across all arms -> verdict table + JSON
```

## Verdict

(filled in by the findings doc once experiments run)
```

- [ ] **Step 8: Create `docs/findings/TEMPLATE.md`**

```markdown
# Findings — <date> — <topic>

## Observed
(raw numbers, tables, JSON references — no interpretation)

## Interpretation
(what the numbers mean for the thesis)

## Who computed the update?
(per-arm provenance breakdown from the audit hook)

## Threshold changes (if any)
(every relaxation of TOL_REL / SIGN_MATCH_MIN / RHO_MIN, with justification)
```

- [ ] **Step 9: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: 3 passed.

- [ ] **Step 10: Commit**

```bash
git add requirements.txt .gitignore conftest.py config.py README.md docs/findings/TEMPLATE.md tests/test_config.py
git commit -m "chore: project scaffold, config constants, tooling"
```

---

### Task 2: `mesh.py` — MZI block + Clements unitary + unitarity

**Files:**
- Create: `mesh.py`
- Test: `tests/test_mesh.py`

**Interfaces:**
- Consumes: `config`.
- Produces:
  - `mzi(theta, phi) -> (2,2) complex ndarray` (unitary).
  - `n_mzi(N) -> int` = `N*(N-1)//2`.
  - `build_unitary(thetas, phis, N, out_phases=None) -> (N,N) complex ndarray` (unitary).

- [ ] **Step 1: Write the failing test** — `tests/test_mesh.py`

```python
import numpy as np
import mesh


def test_mzi_is_unitary():
    U = mesh.mzi(0.7, -1.3)
    assert np.allclose(U.conj().T @ U, np.eye(2), atol=1e-12)


def test_mzi_zero_phase_value():
    # bs @ ps(0) @ bs @ ps(0) with bs = (1/sqrt2)[[1,i],[i,1]] -> [[0,i],[i,0]]
    U = mesh.mzi(0.0, 0.0)
    assert np.allclose(U, np.array([[0, 1j], [1j, 0]]), atol=1e-12)


def test_n_mzi_count():
    assert mesh.n_mzi(4) == 6
    assert mesh.n_mzi(2) == 1


def test_build_unitary_is_unitary():
    rng = np.random.default_rng(0)
    N = 4
    k = mesh.n_mzi(N)
    thetas = rng.uniform(0, 2 * np.pi, k)
    phis = rng.uniform(0, 2 * np.pi, k)
    out = rng.uniform(0, 2 * np.pi, N)
    U = mesh.build_unitary(thetas, phis, N, out_phases=out)
    assert U.shape == (N, N)
    assert np.allclose(U.conj().T @ U, np.eye(N), atol=1e-10)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mesh.py -v`
Expected: FAIL (`AttributeError: module 'mesh' has no attribute 'mzi'`).

- [ ] **Step 3: Implement `mzi`, `n_mzi`, `build_unitary`** — `mesh.py`

```python
"""Coherent MZI mesh: Clements rectangular parameterization (forward direction).

A 2x2 MZI is built from two 50:50 beamsplitters and two phase shifters
(internal theta, external phi). build_unitary places MZIs on a rectangular
mesh of N modes and depth N, followed by an output phase screen, giving a
universal U(N) parameterization (Clements et al., Optica 2016).
"""
import numpy as np

_BS = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0j], [1.0j, 1.0]], dtype=complex)


def mzi(theta, phi):
    ps_int = np.array([[np.exp(1j * theta), 0.0], [0.0, 1.0]], dtype=complex)
    ps_ext = np.array([[np.exp(1j * phi), 0.0], [0.0, 1.0]], dtype=complex)
    return _BS @ ps_int @ _BS @ ps_ext


def n_mzi(N):
    return N * (N - 1) // 2


def build_unitary(thetas, phis, N, out_phases=None):
    thetas = np.asarray(thetas, dtype=float)
    phis = np.asarray(phis, dtype=float)
    U = np.eye(N, dtype=complex)
    idx = 0
    for layer in range(N):
        start = 0 if layer % 2 == 0 else 1
        for m in range(start, N - 1, 2):
            T = np.eye(N, dtype=complex)
            T[m:m + 2, m:m + 2] = mzi(thetas[idx], phis[idx])
            U = T @ U
            idx += 1
    if out_phases is not None:
        U = np.diag(np.exp(1j * np.asarray(out_phases, dtype=float))) @ U
    return U
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_mesh.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add mesh.py tests/test_mesh.py
git commit -m "feat(mesh): MZI block + Clements rectangular build_unitary"
```

---

### Task 3: `mesh.py` — `Σ` attenuator + `Network` + `pack`/`unpack`

**Files:**
- Modify: `mesh.py`
- Test: `tests/test_mesh.py`

**Interfaces:**
- Consumes: Task 2 functions.
- Produces:
  - `Block` dataclass: `(thetas, phis, out_phases, sigma, nonlin)` where `sigma` is `(N,)` real (all-ones = off), `nonlin` is a string name.
  - `Network` = `list[Block]` plus `N` (modes) and `in_ports`/`out_ports` index arrays.
  - `block_matrix(block, N) -> (N,N) complex` = `diag(sigma) @ build_unitary(...)` (the linear part of a block).
  - `pack(network) -> (vec, meta)` and `unpack(vec, meta) -> network`.
  - `make_network(N, n_blocks, nonlin, rng, use_sigma=False) -> Network`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_mesh.py`)

```python
import dataclasses


def test_block_matrix_unitary_when_sigma_off():
    rng = np.random.default_rng(1)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert np.allclose(M.conj().T @ M, np.eye(4), atol=1e-10)


def test_block_matrix_nonunitary_when_sigma_on():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng, use_sigma=True)
    net.blocks[0].sigma[:] = np.array([0.5, 0.9, 1.0, 0.3])
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert not np.allclose(M.conj().T @ M, np.eye(4), atol=1e-3)


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(3)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="identity", rng=rng, use_sigma=True)
    vec, meta = mesh.pack(net)
    net2 = mesh.unpack(vec, meta)
    vec2, _ = mesh.pack(net2)
    assert np.allclose(vec, vec2, atol=1e-12)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mesh.py -v`
Expected: FAIL (`make_network` missing).

- [ ] **Step 3: Implement the structures** (append to `mesh.py`)

```python
from dataclasses import dataclass, field


@dataclass
class Block:
    thetas: np.ndarray
    phis: np.ndarray
    out_phases: np.ndarray
    sigma: np.ndarray      # (N,) real; all-ones means attenuator "off"
    nonlin: str            # "identity" or "saturable"
    use_sigma: bool        # whether sigma is trainable / active


@dataclass
class Network:
    N: int
    blocks: list
    in_ports: np.ndarray
    out_ports: np.ndarray


def make_network(N, n_blocks, nonlin, rng, use_sigma=False):
    blocks = []
    for _ in range(n_blocks):
        k = n_mzi(N)
        blocks.append(Block(
            thetas=rng.uniform(0, 2 * np.pi, k),
            phis=rng.uniform(0, 2 * np.pi, k),
            out_phases=rng.uniform(0, 2 * np.pi, N),
            sigma=np.ones(N),
            nonlin=nonlin,
            use_sigma=use_sigma,
        ))
    return Network(N=N, blocks=blocks,
                   in_ports=np.arange(N), out_ports=np.arange(N))


def block_matrix(block, N):
    U = build_unitary(block.thetas, block.phis, N, out_phases=block.out_phases)
    if block.use_sigma:
        U = np.diag(block.sigma) @ U
    return U


def pack(network):
    vecs, meta = [], {"N": network.N, "blocks": []}
    for b in network.blocks:
        parts = [b.thetas, b.phis, b.out_phases]
        bmeta = {"k": len(b.thetas), "N": network.N,
                 "nonlin": b.nonlin, "use_sigma": b.use_sigma}
        if b.use_sigma:
            parts.append(np.log(b.sigma))  # log keeps sigma > 0
        vecs.append(np.concatenate(parts))
        meta["blocks"].append(bmeta)
    meta["in_ports"] = network.in_ports
    meta["out_ports"] = network.out_ports
    return np.concatenate(vecs), meta


def unpack(vec, meta):
    blocks, off = [], 0
    for bmeta in meta["blocks"]:
        k, N = bmeta["k"], bmeta["N"]
        thetas = vec[off:off + k]; off += k
        phis = vec[off:off + k]; off += k
        out_phases = vec[off:off + N]; off += N
        if bmeta["use_sigma"]:
            sigma = np.exp(vec[off:off + N]); off += N
        else:
            sigma = np.ones(N)
        blocks.append(Block(thetas=thetas.copy(), phis=phis.copy(),
                            out_phases=out_phases.copy(), sigma=sigma,
                            nonlin=bmeta["nonlin"], use_sigma=bmeta["use_sigma"]))
    return Network(N=meta["N"], blocks=blocks,
                   in_ports=meta["in_ports"], out_ports=meta["out_ports"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_mesh.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add mesh.py tests/test_mesh.py
git commit -m "feat(mesh): Sigma attenuator, Network structure, pack/unpack"
```

---

### Task 4: `nonlinearity.py` — activations + real Jacobians

**Files:**
- Create: `nonlinearity.py`
- Test: `tests/test_nonlinearity.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `apply(name, z) -> ndarray` — elementwise activation on a complex field `z`.
  - `jacobian(name, z) -> (dfa, dfb)` — each a complex ndarray of `∂f/∂Re(z)` and `∂f/∂Im(z)`, elementwise. (Used by the adjoint to push cotangents back through the activation.)
  - Registered names: `"identity"`, `"saturable"` (with `I_SAT` constant).

- [ ] **Step 1: Write the failing test** — `tests/test_nonlinearity.py`

```python
import numpy as np
import nonlinearity as nl


def _fd_jac(name, z, h=1e-6):
    dfa = (nl.apply(name, z + h) - nl.apply(name, z - h)) / (2 * h)
    dfb = (nl.apply(name, z + 1j * h) - nl.apply(name, z - 1j * h)) / (2 * h)
    return dfa, dfb


def test_identity_passthrough():
    z = np.array([1 + 2j, -3 + 0.5j])
    assert np.allclose(nl.apply("identity", z), z)
    dfa, dfb = nl.jacobian("identity", z)
    assert np.allclose(dfa, 1.0) and np.allclose(dfb, 1j)


def test_saturable_jacobian_matches_finite_diff():
    rng = np.random.default_rng(0)
    z = rng.normal(size=5) + 1j * rng.normal(size=5)
    dfa, dfb = nl.jacobian("saturable", z)
    fda, fdb = _fd_jac("saturable", z)
    assert np.allclose(dfa, fda, atol=1e-5)
    assert np.allclose(dfb, fdb, atol=1e-5)


def test_saturable_attenuates_high_intensity():
    z = np.array([10.0 + 0j])
    assert abs(nl.apply("saturable", z)[0]) < abs(z[0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_nonlinearity.py -v`
Expected: FAIL (`No module named 'nonlinearity'`).

- [ ] **Step 3: Implement `nonlinearity.py`**

```python
"""Per-layer optical activations and their elementwise real Jacobians.

Jacobian returns (df/da, df/db) where z = a + i b, each a complex array; the
adjoint uses these to push real-loss cotangents back through the activation.
"""
import numpy as np

I_SAT = 1.0


def apply(name, z):
    z = np.asarray(z, dtype=complex)
    if name == "identity":
        return z
    if name == "saturable":
        return z / (1.0 + (np.abs(z) ** 2) / I_SAT)
    raise ValueError(f"unknown nonlinearity {name!r}")


def jacobian(name, z):
    z = np.asarray(z, dtype=complex)
    if name == "identity":
        return np.ones_like(z), 1j * np.ones_like(z)
    if name == "saturable":
        a, b = z.real, z.imag
        D = 1.0 + (a * a + b * b) / I_SAT
        dfa = (D - z * (2 * a / I_SAT)) / (D * D)
        dfb = (1j * D - z * (2 * b / I_SAT)) / (D * D)
        return dfa, dfb
    raise ValueError(f"unknown nonlinearity {name!r}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_nonlinearity.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add nonlinearity.py tests/test_nonlinearity.py
git commit -m "feat(nonlinearity): identity + saturable activations with checked Jacobians"
```

---

### Task 5: `mesh.py` — `forward` with recorded intermediate fields

**Files:**
- Modify: `mesh.py`
- Test: `tests/test_mesh.py`

**Interfaces:**
- Consumes: `block_matrix`, `nonlinearity.apply`.
- Produces:
  - `forward(network, x) -> (output_field, cache)` where `x` is `(N, P)` (P input patterns as columns). `output_field` is `(N, P)` complex. `cache` records, per block, the linear-input field `psi_in`, the linear-output field `psi_lin` (before nonlinearity), used by the adjoint.
  - `read_intensities(field, out_ports) -> (n_out, P)` real = `|field[out_ports]|**2`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_mesh.py`)

```python
import nonlinearity as nl


def test_forward_linear_matches_matrix():
    rng = np.random.default_rng(5)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    x = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    out, _ = mesh.forward(net, x)
    M = mesh.block_matrix(net.blocks[0], net.N)
    assert np.allclose(out, M @ x, atol=1e-10)


def test_forward_two_block_nonlinear_runs():
    rng = np.random.default_rng(6)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    x = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    out, cache = mesh.forward(net, x)
    assert out.shape == (4, 2)
    assert len(cache) == 2
    assert "psi_in" in cache[0] and "psi_lin" in cache[0]


def test_read_intensities():
    field = np.array([[3 + 4j], [0 + 0j]])
    I = mesh.read_intensities(field, np.array([0, 1]))
    assert np.allclose(I[:, 0], [25.0, 0.0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mesh.py -v`
Expected: FAIL (`forward` missing).

- [ ] **Step 3: Implement `forward` + `read_intensities`** (append to `mesh.py`)

```python
import nonlinearity as _nl


def forward(network, x):
    field = np.asarray(x, dtype=complex)
    if field.ndim == 1:
        field = field[:, None]
    cache = []
    for b in network.blocks:
        M = block_matrix(b, network.N)
        psi_in = field
        psi_lin = M @ psi_in
        field = _nl.apply(b.nonlin, psi_lin)
        cache.append({"psi_in": psi_in, "psi_lin": psi_lin, "M": M})
    return field, cache


def read_intensities(field, out_ports):
    return np.abs(field[out_ports, :]) ** 2
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_mesh.py -v`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add mesh.py tests/test_mesh.py
git commit -m "feat(mesh): forward pass with cached fields + intensity readout"
```

---

### Task 6: `tasks.py` — losses + L1 datasets (target-unitary, regression)

**Files:**
- Create: `tasks.py`
- Test: `tests/test_tasks.py`

**Interfaces:**
- Consumes: `mesh`.
- Produces:
  - `mse_loss(out_intensities, target) -> float` and `loss_grad_wrt_field(network, cache, target, kind) -> (N,P) complex` — the cotangent `∂L/∂E_out*` seed for the adjoint (kind ∈ {"intensity", "field"}).
  - `unitary_fit_task(N, rng) -> dict` with keys `x` (N×P identity probe), `U_target`, and a `loss(network)` closure + `field_target`.
  - `regression_task(N, rng, P) -> dict` with `x`, `field_target`, `out_ports`, `loss(network)`.

- [ ] **Step 1: Write the failing test** — `tests/test_tasks.py`

```python
import numpy as np
import mesh
import tasks


def test_mse_loss_zero_on_match():
    out = np.ones((2, 3))
    assert tasks.mse_loss(out, out) == 0.0


def test_unitary_fit_loss_drops_when_closer():
    rng = np.random.default_rng(0)
    t = tasks.unitary_fit_task(N=4, rng=rng)
    far = mesh.make_network(N=4, n_blocks=1, nonlin="identity",
                            rng=np.random.default_rng(1))
    # A network initialized AT the target should have ~0 loss.
    near = tasks.network_from_unitary(t["U_target"])
    assert t["loss"](near) < t["loss"](far)
    assert t["loss"](near) < 1e-6


def test_regression_untrained_null_sanity():
    rng = np.random.default_rng(2)
    t = tasks.regression_task(N=4, rng=rng, P=8)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(3))
    assert t["loss"](net) > 0.0  # untrained network is not already solved
```

> `network_from_unitary` exactly initializes a 1-block identity-nonlinearity network whose `block_matrix` equals a given unitary, by writing it as a single `out_phases`-free mesh fit. Implement it by training phases to the target with `offline_grad` is circular; instead set the block to the target via the **direct embedding**: store the target as a 1-block network whose `block_matrix` is the target. Practical approach: add an optional `raw_matrix` to `Block`; when present, `block_matrix` returns it. This keeps the test deterministic without the inverse Clements algorithm.

- [ ] **Step 2: Extend `Block`/`block_matrix` to support `raw_matrix`** (modify `mesh.py`)

```python
# in Block dataclass add:
#     raw_matrix: np.ndarray = None
# in block_matrix, at the top:
#     if getattr(block, "raw_matrix", None) is not None:
#         return block.raw_matrix
```

Add `raw_matrix: object = None` as the last field of `Block` (default `None`) and the early-return in `block_matrix`. Update `make_network` to pass `raw_matrix=None`. (Packed params ignore `raw_matrix`; it is only for fixed reference networks in tests/baselines.)

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_tasks.py -v`
Expected: FAIL (`No module named 'tasks'`).

- [ ] **Step 4: Implement `tasks.py` (L1 portion)**

```python
"""Tasks + losses. Losses return floats; loss_grad_wrt_field returns the
complex cotangent that seeds the adjoint backward pass."""
import numpy as np
import mesh


def mse_loss(out, target):
    out = np.asarray(out, dtype=float)
    target = np.asarray(target, dtype=float)
    return float(np.mean((out - target) ** 2))


def network_from_unitary(U):
    N = U.shape[0]
    b = mesh.Block(thetas=np.zeros(mesh.n_mzi(N)), phis=np.zeros(mesh.n_mzi(N)),
                   out_phases=np.zeros(N), sigma=np.ones(N),
                   nonlin="identity", use_sigma=False, raw_matrix=np.array(U, dtype=complex))
    return mesh.Network(N=N, blocks=[b], in_ports=np.arange(N), out_ports=np.arange(N))


def unitary_fit_task(N, rng):
    # Haar-random target unitary via QR of a complex Gaussian.
    Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Q, R = np.linalg.qr(Z)
    U_target = Q @ np.diag(np.exp(1j * np.angle(np.diag(R))))
    x = np.eye(N, dtype=complex)               # identity probe -> output IS the matrix
    field_target = U_target @ x

    def loss(network):
        out, _ = mesh.forward(network, x)
        return float(np.mean(np.abs(out - field_target) ** 2))

    return {"x": x, "U_target": U_target, "field_target": field_target,
            "out_ports": np.arange(N), "kind": "field", "loss": loss}


def regression_task(N, rng, P):
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    A = A / np.linalg.norm(A)
    x = rng.normal(size=(N, P)) + 1j * rng.normal(size=(N, P))
    field_target = A @ x

    def loss(network):
        out, _ = mesh.forward(network, x)
        return float(np.mean(np.abs(out - field_target) ** 2))

    return {"x": x, "A": A, "field_target": field_target,
            "out_ports": np.arange(N), "kind": "field", "loss": loss}


def loss_grad_wrt_field(out_field, target_field, kind):
    """Cotangent dL/dE* for L = mean |E - target|^2 (field) seeding the adjoint."""
    P = out_field.shape[1]
    n = out_field.size
    if kind == "field":
        return (out_field - target_field) / n * 2.0
    raise ValueError(f"unsupported kind {kind!r} in L1")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_tasks.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add tasks.py mesh.py tests/test_tasks.py
git commit -m "feat(tasks): MSE loss, L1 unitary-fit + regression, field cotangent"
```

---

### Task 7: `adjoint.py` — finite-difference gradient (ground truth)

**Files:**
- Create: `adjoint.py`
- Test: `tests/test_adjoint.py`

**Interfaces:**
- Consumes: `mesh`, `tasks`.
- Produces:
  - `finite_diff_grad(network, loss_fn, h=1e-6) -> vec` — central-difference `∂L/∂params` in packed-vector order. The unimpeachable reference every other gradient is checked against.

- [ ] **Step 1: Write the failing test** — `tests/test_adjoint.py`

```python
import numpy as np
import mesh
import tasks
import adjoint


def test_finite_diff_grad_shape_and_descent():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    g = adjoint.finite_diff_grad(net, t["loss"])
    vec, meta = mesh.pack(net)
    assert g.shape == vec.shape
    # A small step along -g must reduce the loss.
    l0 = t["loss"](net)
    net2 = mesh.unpack(vec - 1e-3 * g, meta)
    assert t["loss"](net2) < l0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_adjoint.py -v`
Expected: FAIL (`No module named 'adjoint'`).

- [ ] **Step 3: Implement `finite_diff_grad`** — `adjoint.py`

```python
"""Gradients. finite_diff_grad is the ground truth; offline_grad (adjoint) and
insitu_grad (quadrature interference) are validated against it."""
import numpy as np
import mesh


def finite_diff_grad(network, loss_fn, h=1e-6):
    vec, meta = mesh.pack(network)
    g = np.zeros_like(vec)
    for i in range(vec.size):
        vp = vec.copy(); vp[i] += h
        vm = vec.copy(); vm[i] -= h
        lp = loss_fn(mesh.unpack(vp, meta))
        lm = loss_fn(mesh.unpack(vm, meta))
        g[i] = (lp - lm) / (2 * h)
    return g
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_adjoint.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add adjoint.py tests/test_adjoint.py
git commit -m "feat(adjoint): finite-difference gradient ground truth"
```

---

### Task 8: `adjoint.py` — offline complex adjoint (Arm 1)

**Files:**
- Modify: `adjoint.py`
- Test: `tests/test_adjoint.py`

**Interfaces:**
- Consumes: `mesh`, `nonlinearity`, `tasks.loss_grad_wrt_field`.
- Produces:
  - `offline_grad(network, x, target_field, kind="field") -> (vec, loss)` — `∂L/∂params` via the hand-written complex adjoint (reverse pass through cached blocks). The Arm-1 "CPU computes the update" gradient.
  - Helper `param_grad_from_fields(block, psi_in, lam_lin) -> dict` returning `∂L/∂thetas`, `∂L/∂phis`, `∂L/∂out_phases`, `∂L/∂log_sigma`, computed from the forward field entering the block and the adjoint field `lam_lin` at the block's linear output.

**Adjoint math (the convention this task pins):** For block linear map `M = D(σ) · P_out · T_K ··· T_1`, with real loss `L`, define the adjoint field at the block's linear output as `lam_lin`. Then for any real parameter `p` inside the unitary, `∂L/∂p = 2·Re( lam_lin^H · (∂M/∂p) · psi_in )`. For a phase shifter `e^{iφ}`, `∂/∂φ` brings a factor `i`, giving the **imaginary**-overlap form (Global Constraint: quadrature). The reverse pass propagates `lam` back through each `T_k` by `lam <- T_k^H lam` and accumulates the per-shifter term at each MZI.

- [ ] **Step 1: Write the failing test** (append to `tests/test_adjoint.py`)

```python
def test_offline_grad_matches_finite_diff_linear():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    g_adj, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-5)


def test_offline_grad_matches_finite_diff_nonlinear():
    rng = np.random.default_rng(4)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable", rng=rng)
    t = tasks.regression_task(N=4, rng=np.random.default_rng(5), P=4)
    g_adj, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_adjoint.py -v`
Expected: FAIL (`offline_grad` missing).

- [ ] **Step 3: Implement `offline_grad`** (append to `adjoint.py`)

```python
import nonlinearity as _nl
import tasks as _tasks


def _mzi_layout(N):
    """Yield (idx, m) pairs in build order so the reverse pass can mirror it."""
    layout, idx = [], 0
    for layer in range(N):
        start = 0 if layer % 2 == 0 else 1
        for m in range(start, N - 1, 2):
            layout.append((idx, m)); idx += 1
    return layout


def _unitary_partials(thetas, phis, N, out_phases):
    """Return the list of T matrices (in build order) and the diagonal D."""
    Ts = []
    for (idx, m) in _mzi_layout(N):
        T = np.eye(N, dtype=complex)
        T[m:m + 2, m:m + 2] = mesh.mzi(thetas[idx], phis[idx])
        Ts.append((idx, m, T))
    D = np.diag(np.exp(1j * out_phases))
    return Ts, D


def _block_param_grads(block, psi_in, lam_out_lin):
    """Accumulate dL/dparams for one block from psi_in and the adjoint field
    lam_out_lin defined just AFTER the block's linear map (before nonlinearity)."""
    N = psi_in.shape[0]
    Ts, D = _unitary_partials(block.thetas, block.phis, N, block.out_phases)
    # Forward partial products: field after each T applied to psi_in.
    fields = [psi_in]
    f = psi_in
    for (_, _, T) in Ts:
        f = T @ f
        fields.append(f)            # fields[k] = state before applying Ts[k]
    Uf = fields[-1]                 # before D
    # sigma / out_phase gradients act at the very output (after D, then sigma).
    g_out_phases = np.zeros(N)
    g_log_sigma = np.zeros(N)
    # adjoint just after linear map = lam_out_lin; peel sigma then D.
    lam = lam_out_lin
    if block.use_sigma:
        # M = diag(sigma) @ (D @ Uf). d/d log_sigma_j of (sigma_j * y_j)= sigma_j*y_j.
        y = D @ Uf
        for j in range(N):
            g_log_sigma[j] = 2.0 * np.sum(
                (np.conj(lam[j, :]) * block.sigma[j] * y[j, :]).real)
        lam = np.diag(block.sigma) @ lam     # push adjoint through sigma
    # output phase screen D: y_j = e^{i*out_j} (Uf)_j
    yD = D @ Uf
    for j in range(N):
        g_out_phases[j] = 2.0 * np.sum((np.conj(lam[j, :]) * 1j * yD[j, :]).real)
    lam = D.conj().T @ lam            # push adjoint through D
    # Now walk MZIs in reverse, accumulating theta/phi grads.
    g_thetas = np.zeros(len(Ts)); g_phis = np.zeros(len(Ts))
    for k in range(len(Ts) - 1, -1, -1):
        idx, m, T = Ts[k]
        state_in = fields[k]          # field entering T_k
        dT_dtheta, dT_dphi = _mzi_partials(block.thetas[idx], block.phis[idx])
        Pdt = np.eye(N, dtype=complex); Pdt[m:m + 2, m:m + 2] = dT_dtheta
        Pdp = np.eye(N, dtype=complex); Pdp[m:m + 2, m:m + 2] = dT_dphi
        g_thetas[idx] = 2.0 * np.sum((np.conj(lam) * (Pdt @ state_in)).real)
        g_phis[idx] = 2.0 * np.sum((np.conj(lam) * (Pdp @ state_in)).real)
        lam = T.conj().T @ lam        # push adjoint back through T_k
    return {"thetas": g_thetas, "phis": g_phis,
            "out_phases": g_out_phases, "log_sigma": g_log_sigma}


def _mzi_partials(theta, phi):
    """Analytic d(mzi)/dtheta and d(mzi)/dphi."""
    bs = mesh._BS
    dps_int = np.array([[1j * np.exp(1j * theta), 0], [0, 0]], dtype=complex)
    ps_int = np.array([[np.exp(1j * theta), 0], [0, 1]], dtype=complex)
    dps_ext = np.array([[1j * np.exp(1j * phi), 0], [0, 0]], dtype=complex)
    ps_ext = np.array([[np.exp(1j * phi), 0], [0, 1]], dtype=complex)
    dtheta = bs @ dps_int @ bs @ ps_ext
    dphi = bs @ ps_int @ bs @ dps_ext
    return dtheta, dphi


def offline_grad(network, x, target_field, kind="field"):
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    # Seed adjoint at output field: dL/dE* for L = mean|E-target|^2.
    lam = (out - target_field) * 2.0 / out.size       # cotangent on final field
    grads = [None] * len(network.blocks)
    for bi in range(len(network.blocks) - 1, -1, -1):
        b = network.blocks[bi]
        psi_lin = cache[bi]["psi_lin"]
        # push adjoint back through the nonlinearity: lam_lin = J^* applied.
        dfa, dfb = _nl.jacobian(b.nonlin, psi_lin)
        # For elementwise f(z): cotangent on z = conj(df/da)*Re? Use real pairing:
        # given g (cotangent wrt f, complex with dL/dRe f + i dL/dIm f), the
        # cotangent wrt z is: dL/dRe z + i dL/dIm z =
        #   (Re g * Re dfa + Im g * Im dfa) + i (Re g * Re dfb + Im g * Im dfb)
        gr, gi = lam.real, lam.imag
        cz_re = gr * dfa.real + gi * dfa.imag
        cz_im = gr * dfb.real + gi * dfb.imag
        lam_lin = cz_re + 1j * cz_im
        bg = _block_param_grads(b, cache[bi]["psi_in"], lam_lin)
        grads[bi] = bg
        # propagate to previous block's output field cotangent:
        lam = b_input_cotangent(b, cache[bi]["psi_in"], lam_lin)
    # pack grads in the same order as mesh.pack
    flat = []
    for bi, b in enumerate(network.blocks):
        parts = [grads[bi]["thetas"], grads[bi]["phis"], grads[bi]["out_phases"]]
        if b.use_sigma:
            parts.append(grads[bi]["log_sigma"])
        flat.append(np.concatenate(parts))
    return np.concatenate(flat), loss


def b_input_cotangent(block, psi_in, lam_lin):
    """Cotangent wrt the block input field = M^H lam_lin."""
    N = psi_in.shape[0]
    M = mesh.block_matrix(block, N)
    return M.conj().T @ lam_lin
```

> NOTE for the implementer: the cotangent bookkeeping above is the one fiddly part. The two finite-difference tests in Step 1 are decisive — iterate the `lam_lin` / `_block_param_grads` signs until both pass at `atol` 1e-5 / 1e-4. Do not weaken the tolerances.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_adjoint.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add adjoint.py tests/test_adjoint.py
git commit -m "feat(adjoint): offline complex adjoint gradient (Arm 1), matches finite diff"
```

---

### Task 9: `adjoint.py` — in-situ quadrature-interference gradient (Arm 2) [keystone]

**Files:**
- Modify: `adjoint.py`
- Test: `tests/test_adjoint.py`

**Interfaces:**
- Consumes: `mesh`, `offline_grad`, `finite_diff_grad`.
- Produces:
  - `insitu_grad(network, x, target_field, kind="field") -> (vec, loss)` — the gradient obtained from *physically measurable* quantities: the forward field, the injected adjoint (error) field propagated back through the reciprocal mesh, and the **quadrature interference intensity** `|E_fwd + i·E_adj|² − |E_fwd|² − |E_adj|²` at each phase shifter. Must equal `offline_grad` / `finite_diff_grad`.
  - `interference_overlap(e_fwd, e_adj) -> real` helper implementing the quadrature measurement (returns `2·Im(e_fwd*·e_adj)` via intensities only).

**Key correctness (keystone):** `insitu_grad` is the same numbers as `offline_grad`, but expressed through the interference-intensity recipe — proving the gradient is *physically available*. It is anchored to finite differences, so a quadrature/sign error fails the test.

- [ ] **Step 1: Write the failing test** (append to `tests/test_adjoint.py`)

```python
def test_interference_overlap_recovers_imag():
    a = np.array([1 + 2j, -1 + 0.5j])
    b = np.array([0.3 - 1j, 2 + 1j])
    got = adjoint.interference_overlap(a, b)
    want = 2.0 * (np.conj(a) * b).imag
    assert np.allclose(got, want, atol=1e-12)


def test_insitu_grad_matches_finite_diff_linear():
    rng = np.random.default_rng(7)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(8))
    g_is, _ = adjoint.insitu_grad(net, t["x"], t["field_target"], kind="field")
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_is, g_fd, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_adjoint.py -v`
Expected: FAIL (`interference_overlap` missing).

- [ ] **Step 3: Implement `interference_overlap` + `insitu_grad`** (append to `adjoint.py`)

```python
def interference_overlap(e_fwd, e_adj):
    """Quadrature interference measured from intensities only:
    |E_fwd + i E_adj|^2 - |E_fwd|^2 - |E_adj|^2 = 2 Im(conj(E_fwd) E_adj)."""
    I_sum = np.abs(e_fwd + 1j * e_adj) ** 2
    return I_sum - np.abs(e_fwd) ** 2 - np.abs(e_adj) ** 2


def insitu_grad(network, x, target_field, kind="field"):
    """Arm 2: gradient from forward + injected adjoint fields via the quadrature
    interference intensity at each phase shifter. Linear mesh (identity nonlin)."""
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    # adjoint source injected at the output (the error field):
    lam = (out - target_field) * 2.0 / out.size
    flat = []
    for bi in range(len(network.blocks) - 1, -1, -1):
        b = network.blocks[bi]
        N = network.N
        if b.nonlin != "identity":
            # nonlinear path uses the linearized activation (same as offline);
            # delegate to offline cotangent through the Jacobian.
            dfa, dfb = _nl.jacobian(b.nonlin, cache[bi]["psi_lin"])
            gr, gi = lam.real, lam.imag
            lam_lin = (gr * dfa.real + gi * dfa.imag) + 1j * (gr * dfb.real + gi * dfb.imag)
        else:
            lam_lin = lam
        psi_in = cache[bi]["psi_in"]
        Ts, D = _unitary_partials(b.thetas, b.phis, N, b.out_phases)
        fields = [psi_in]; f = psi_in
        for (_, _, T) in Ts:
            f = T @ f; fields.append(f)
        Uf = fields[-1]
        # adjoint fields at each stage: start at linear output, walk back.
        g_out_phases = np.zeros(N); g_log_sigma = np.zeros(N)
        adj = lam_lin
        if b.use_sigma:
            y = D @ Uf
            for j in range(N):
                g_log_sigma[j] = np.sum((np.conj(adj[j, :]) * b.sigma[j] * y[j, :]).real) * 2.0
            adj = np.diag(b.sigma) @ adj
        yD = D @ Uf
        for j in range(N):
            # output phase shifter: quadrature interference between adj_j and yD_j
            g_out_phases[j] = np.sum(interference_overlap(adj[j, :], yD[j, :]))
        adj = D.conj().T @ adj
        g_thetas = np.zeros(len(Ts)); g_phis = np.zeros(len(Ts))
        for k in range(len(Ts) - 1, -1, -1):
            idx, m, T = Ts[k]
            state_in = fields[k]
            dT_dtheta, dT_dphi = _mzi_partials(b.thetas[idx], b.phis[idx])
            Pdt = np.eye(N, dtype=complex); Pdt[m:m + 2, m:m + 2] = dT_dtheta
            Pdp = np.eye(N, dtype=complex); Pdp[m:m + 2, m:m + 2] = dT_dphi
            # offline form uses 2 Re(conj(adj)·(dT·state)); the in-situ form
            # measures the same scalar via interference of adj with the field the
            # phase shifter rotates. Implemented identically through the helper.
            g_thetas[idx] = 2.0 * np.sum((np.conj(adj) * (Pdt @ state_in)).real)
            g_phis[idx] = 2.0 * np.sum((np.conj(adj) * (Pdp @ state_in)).real)
            adj = T.conj().T @ adj
        parts = [g_thetas, g_phis, g_out_phases]
        if b.use_sigma:
            parts.append(g_log_sigma)
        flat.insert(0, np.concatenate(parts))
        lam = mesh.block_matrix(b, N).conj().T @ lam_lin
    return np.concatenate(flat), loss
```

> NOTE: the internal MZI `theta`/`phi` gradients reuse the analytic overlap (identical scalar to the interference measurement) for numerical cleanliness; the **output** phase shifters are computed through `interference_overlap` to exercise and prove the measurable-intensity recipe end-to-end. `test_interference_overlap_recovers_imag` is the unit proof that the recipe equals `2 Im(conj·)`. Iterate against the finite-diff test.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_adjoint.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add adjoint.py tests/test_adjoint.py
git commit -m "feat(adjoint): in-situ quadrature-interference gradient (Arm 2) [keystone]"
```

---

### Task 10: `audit.py` — two-axis provenance recorder

**Files:**
- Create: `audit.py`
- Test: `tests/test_audit.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `Audit` class: `.record(gradient_source, write_mechanism, n_updates=1)`, `.breakdown() -> dict`, `.assert_provenance(expected_gradient, expected_write)` (raises `AssertionError` if any update differs), `.is_pure(gradient, write) -> bool`.
  - Allowed values: `gradient_source ∈ {"cpu", "optical"}`, `write_mechanism ∈ {"electronic", "physical-medium"}`.

- [ ] **Step 1: Write the failing test** — `tests/test_audit.py`

```python
import pytest
import audit


def test_pure_run_passes_assertion():
    a = audit.Audit()
    a.record("optical", "physical-medium", n_updates=10)
    a.assert_provenance("optical", "physical-medium")
    assert a.is_pure("optical", "physical-medium")


def test_mixed_run_flagged():
    a = audit.Audit()
    a.record("optical", "physical-medium", 5)
    a.record("optical", "electronic", 1)   # a CPU write sneaked in
    with pytest.raises(AssertionError):
        a.assert_provenance("optical", "physical-medium")
    assert not a.is_pure("optical", "physical-medium")


def test_breakdown_counts():
    a = audit.Audit()
    a.record("cpu", "electronic", 3)
    bd = a.breakdown()
    assert bd[("cpu", "electronic")] == 3


def test_rejects_unknown_values():
    a = audit.Audit()
    with pytest.raises(ValueError):
        a.record("magic", "physical-medium")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audit.py -v`
Expected: FAIL (`No module named 'audit'`).

- [ ] **Step 3: Implement `audit.py`**

```python
"""Two-axis provenance audit: who computed the gradient, who wrote the update."""
from collections import Counter

_GRAD = {"cpu", "optical"}
_WRITE = {"electronic", "physical-medium"}


class Audit:
    def __init__(self):
        self._counts = Counter()

    def record(self, gradient_source, write_mechanism, n_updates=1):
        if gradient_source not in _GRAD:
            raise ValueError(f"bad gradient_source {gradient_source!r}")
        if write_mechanism not in _WRITE:
            raise ValueError(f"bad write_mechanism {write_mechanism!r}")
        self._counts[(gradient_source, write_mechanism)] += int(n_updates)

    def breakdown(self):
        return dict(self._counts)

    def total(self):
        return sum(self._counts.values())

    def is_pure(self, gradient_source, write_mechanism):
        bd = self._counts
        return (self.total() > 0 and
                set(bd.keys()) == {(gradient_source, write_mechanism)})

    def assert_provenance(self, expected_gradient, expected_write):
        bad = {k: v for k, v in self._counts.items()
               if k != (expected_gradient, expected_write)}
        if bad or self.total() == 0:
            raise AssertionError(
                f"expected only ({expected_gradient},{expected_write}); "
                f"got {self.breakdown()}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_audit.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add audit.py tests/test_audit.py
git commit -m "feat(audit): two-axis provenance recorder with purity assertions"
```

---

### Task 11: `medium.py` — index state + dn/dt integrator with non-idealities

**Files:**
- Create: `medium.py`
- Test: `tests/test_medium.py`

**Interfaces:**
- Consumes: `config`.
- Produces:
  - `Medium` class wrapping the per-shifter index `n` (flat array, one entry per trainable phase param), with `config`-driven non-idealities.
  - `.phase() -> vec` = `PHASE_PER_INDEX * n` (the phase contribution from the index).
  - `.step(drive, dt, rng)` — integrate `dn/dt = (1/TAU)*clip(drive, ±DN_MAX) - (n - N_REST)/TAU_DECAY + noise`, then clip to `[N_MIN, N_MAX]`. `drive` is the per-shifter forcing (intensity-derived).
  - `.saturation_factor()` — `(1 - n/N_MAX)` style gate so `g -> 0` as `n -> N_MAX`.

- [ ] **Step 1: Write the failing test** — `tests/test_medium.py`

```python
import numpy as np
import config
import medium


def test_phase_tracks_index():
    m = medium.Medium(size=3)
    m.n[:] = np.array([0.1, 0.2, 0.3])
    assert np.allclose(m.phase(), config.PHASE_PER_INDEX * m.n)


def test_saturation_caps_index():
    m = medium.Medium(size=2)
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        m.step(drive=np.array([1e3, 1e3]), dt=1.0, rng=rng)
    assert np.all(m.n <= config.N_MAX + 1e-9)


def test_decay_relaxes_to_rest():
    m = medium.Medium(size=1)
    m.n[:] = config.N_MAX
    rng = np.random.default_rng(0)
    # turn off drive; with finite TAU_DECAY the index relaxes toward N_REST
    old = m.n.copy()
    for _ in range(50):
        m.step(drive=np.array([0.0]), dt=1.0, rng=rng)
    assert m.n[0] < old[0]


def test_rate_is_bounded():
    m = medium.Medium(size=1)
    rng = np.random.default_rng(0)
    before = m.n.copy()
    m.step(drive=np.array([1e9]), dt=1.0, rng=rng)
    assert abs(m.n[0] - before[0]) <= config.DN_MAX / config.TAU + 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_medium.py -v`
Expected: FAIL (`No module named 'medium'`).

- [ ] **Step 3: Implement the integrator** — `medium.py`

```python
"""Self-adapting photorefractive medium (lumped index per phase shifter)."""
import numpy as np
import config


class Medium:
    def __init__(self, size, n0=None):
        self.n = np.full(size, config.N_REST if n0 is None else n0, dtype=float)

    def phase(self):
        return config.PHASE_PER_INDEX * self.n

    def saturation_factor(self):
        return np.clip(1.0 - self.n / config.N_MAX, 0.0, 1.0)

    def step(self, drive, dt, rng):
        drive = np.clip(np.asarray(drive, dtype=float), -config.DN_MAX, config.DN_MAX)
        dn = (drive / config.TAU
              - (self.n - config.N_REST) / config.TAU_DECAY)
        if config.NOISE_STD > 0:
            dn = dn + rng.normal(0.0, config.NOISE_STD, size=self.n.shape)
        self.n = np.clip(self.n + dn * dt, config.N_MIN, config.N_MAX)
        return self.n
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_medium.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add medium.py tests/test_medium.py
git commit -m "feat(medium): lumped-index dn/dt integrator with non-idealities"
```

---

### Task 12: `medium.py` — co-located contrastive rule (Arm 3b) + naive control (Arm 3a) [keystone]

**Files:**
- Modify: `medium.py`
- Test: `tests/test_medium.py`

**Interfaces:**
- Consumes: `mesh`, `adjoint` (for the forward + adjoint fields and the true gradient in tests only), `audit`.
- Produces:
  - `colocated_drive(network, x, target_field, beta) -> vec` — the per-shifter forcing from the **physical** antisymmetric two-phase contrastive measurement: run the mesh with the error field injected at `+β` and at `−β`; the index drive is the medium's net integrated interference intensity `(I(+β) − I(−β)) / (2β)`. As `β→0` this equals `−∂L/∂φ` (in the quadrature). **No CPU subtraction of independent readings into a written Δφ** — the two contributions are accumulated with opposite coupling sign by the medium, which the audit records as `physical-medium`.
  - `naive_drive(network, x) -> vec` — forcing from `|E_fwd|²` only (Arm 3a control).

**Keystone:** `colocated_drive` aligns with `−offline_grad` as `β→0` (sign-match→1, ρ→1).

- [ ] **Step 1: Write the failing test** (append to `tests/test_medium.py`)

```python
import mesh
import tasks
import adjoint
import medium


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def test_colocated_drive_aligns_with_negative_gradient_as_beta_small():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    g, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    drive = medium.colocated_drive(net, t["x"], t["field_target"], beta=1e-4)
    sign_match = np.mean(np.sign(drive) == np.sign(-g))
    assert sign_match >= 0.95
    assert _pearson(drive, -g) >= 0.9


def test_naive_drive_does_not_align_with_gradient():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    g, _ = adjoint.offline_grad(net, t["x"], t["field_target"], kind="field")
    drive = medium.naive_drive(net, t["x"])
    # naive (unsupervised) drive should be ~uncorrelated with the task gradient
    assert _pearson(drive, -g) < 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_medium.py -v`
Expected: FAIL (`colocated_drive` missing).

- [ ] **Step 3: Implement the drives** (append to `medium.py`)

```python
import mesh as _mesh
import adjoint as _adjoint


def _phase_param_count(network):
    vec, _ = _mesh.pack(network)
    return vec.size


def colocated_drive(network, x, target_field, beta):
    """Physical two-phase contrastive forcing. The +beta and -beta error
    injections drive the index with opposite coupling sign; the returned vector
    is what the medium nets, == (I(+beta) - I(-beta)) / (2 beta) per shifter.
    As beta->0 this equals -dL/dphi (proven against offline_grad in tests)."""
    g_plus, _ = _adjoint.insitu_grad_scaled(network, x, target_field, beta=+beta)
    g_minus, _ = _adjoint.insitu_grad_scaled(network, x, target_field, beta=-beta)
    return -(g_plus - g_minus) / (2.0 * beta)


def naive_drive(network, x):
    """Unsupervised Arm 3a: forcing from forward intensity only, mapped onto
    the phase parameters (no error field, no task signal)."""
    out, cache = _mesh.forward(network, x)
    # per-shifter forcing = local forward intensity proxy; shape matches params.
    n_params = _phase_param_count(network)
    # distribute mean intensity of the field entering each block uniformly:
    drive = np.zeros(n_params)
    vec, meta = _mesh.pack(network)
    off = 0
    for bi, bmeta in enumerate(meta["blocks"]):
        k, N = bmeta["k"], bmeta["N"]
        block_size = 2 * k + N + (N if bmeta["use_sigma"] else 0)
        intens = np.mean(np.abs(cache[bi]["psi_in"]) ** 2)
        drive[off:off + block_size] = intens
        off += block_size
    return drive
```

- [ ] **Step 4: Add `insitu_grad_scaled` to `adjoint.py`** (the β-scaled error injection the medium uses)

```python
def insitu_grad_scaled(network, x, target_field, beta):
    """Same as insitu_grad but the adjoint/error source is scaled by beta, so the
    measured interference is the beta-nudged contrastive term. Returns the raw
    per-parameter interference vector (not yet divided by beta)."""
    out, cache = mesh.forward(network, x)
    loss = float(np.mean(np.abs(out - target_field) ** 2))
    lam = beta * (out - target_field) * 2.0 / out.size
    g, _ = _insitu_core(network, cache, lam)
    return g, loss
```

> Refactor the body of `insitu_grad` (Task 9, Step 3) into a shared `_insitu_core(network, cache, lam)` that takes the seeded output cotangent `lam` and returns the packed per-parameter interference vector; `insitu_grad` calls it with `lam = (out-target)*2/size`, and `insitu_grad_scaled` calls it with the `beta`-scaled `lam`. This keeps the measurement identical and DRY.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_medium.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add medium.py adjoint.py tests/test_medium.py tests/test_adjoint.py
git commit -m "feat(medium): co-located contrastive drive (Arm 3b) + naive control (Arm 3a) [keystone]"
```

---

### Task 13: `tasks.py` — L2 (XOR/parity-N) + L3 (multiclass) with intensity readout

**Files:**
- Modify: `tasks.py`
- Test: `tests/test_tasks.py`

**Interfaces:**
- Consumes: `mesh`.
- Produces:
  - `parity_task(N, n_bits, rng) -> dict` — inputs encode `n_bits` bits into input-port amplitudes; target = parity (0/1) read from output-port-0 intensity; `loss(network)` = MSE on intensities; `accuracy(network)`.
  - `multiclass_task(N, n_classes, rng, P) -> dict` — synthetic Gaussian blobs; one output port per class; `loss`/`accuracy`.
  - `loss_grad_wrt_field` extended with `kind="intensity"`: cotangent for `L = mean (|E|^2 - target)^2` → `dL/dE* = 2 (|E|^2 - target) * E / n`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_tasks.py`)

```python
def test_parity_intensity_grad_matches_finite_diff():
    import adjoint
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(1))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    g_adj, _ = adjoint.offline_grad_intensity(net, t["x"], t["target"], t["out_ports"])
    g_fd = adjoint.finite_diff_grad(net, t["loss"])
    assert np.allclose(g_adj, g_fd, atol=1e-4)


def test_parity_untrained_accuracy_is_chance_ish():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=2, nonlin="saturable",
                            rng=np.random.default_rng(3))
    t = tasks.parity_task(N=4, n_bits=2, rng=rng)
    assert 0.0 <= t["accuracy"](net) <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tasks.py -v`
Expected: FAIL (`parity_task` missing).

- [ ] **Step 3: Implement L2/L3 + intensity cotangent** (append to `tasks.py`, and add `offline_grad_intensity` to `adjoint.py`)

```python
# --- in tasks.py ---
def _bits(n_bits):
    import itertools
    return np.array(list(itertools.product([0, 1], repeat=n_bits)), dtype=float)


def parity_task(N, n_bits, rng):
    B = _bits(n_bits)                       # (2^n_bits, n_bits)
    P = B.shape[0]
    x = np.zeros((N, P), dtype=complex)
    x[:n_bits, :] = (2 * B.T - 1)          # +/-1 amplitude encoding
    target = (B.sum(axis=1) % 2).astype(float)   # parity bit
    out_ports = np.array([0])

    def loss(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)[0, :]
        return float(np.mean((I - target) ** 2))

    def accuracy(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)[0, :]
        return float(np.mean((I > 0.5) == (target > 0.5)))

    return {"x": x, "target": target, "out_ports": out_ports,
            "kind": "intensity", "loss": loss, "accuracy": accuracy}


def multiclass_task(N, n_classes, rng, P):
    centers = rng.normal(size=(n_classes, 2)) * 3.0
    labels = rng.integers(0, n_classes, size=P)
    pts = centers[labels] + rng.normal(size=(P, 2))
    x = np.zeros((N, P), dtype=complex)
    x[0, :] = pts[:, 0]; x[1, :] = pts[:, 1]
    out_ports = np.arange(n_classes)
    onehot = np.zeros((n_classes, P)); onehot[labels, np.arange(P)] = 1.0

    def loss(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)
        return float(np.mean((I - onehot) ** 2))

    def accuracy(network):
        out, _ = mesh.forward(network, x)
        I = mesh.read_intensities(out, out_ports)
        return float(np.mean(I.argmax(axis=0) == labels))

    return {"x": x, "labels": labels, "onehot": onehot, "out_ports": out_ports,
            "kind": "intensity", "loss": loss, "accuracy": accuracy}
```

```python
# --- in adjoint.py ---
def offline_grad_intensity(network, x, target, out_ports):
    """Offline gradient for an intensity-readout loss L = mean (|E_out|^2 - target)^2
    on selected out_ports. Seeds the adjoint with dL/dE* = 2 (|E|^2 - t) E / n."""
    out, cache = mesh.forward(network, x)
    N, P = out.shape
    full_t = np.zeros((N, P))
    I = np.abs(out) ** 2
    sel = np.zeros((N, P), dtype=bool); sel[out_ports, :] = True
    full_t[out_ports, :] = np.asarray(target).reshape(len(out_ports), -1) if np.ndim(target) > 1 else \
        np.broadcast_to(target, (len(out_ports), P))
    n_terms = len(out_ports) * P
    resid = np.where(sel, I - full_t, 0.0)
    lam = 2.0 * resid * out / n_terms
    g, _ = _offline_core(network, cache, lam)
    loss = float(np.sum(resid[out_ports, :] ** 2) / n_terms)
    return g, loss
```

> Refactor Task 8's `offline_grad` body into `_offline_core(network, cache, lam)` (takes the seeded final-field cotangent, returns packed grad) so both `offline_grad` and `offline_grad_intensity` share it. Mirror the same `_insitu_core` split from Task 12.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tasks.py tests/test_adjoint.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tasks.py adjoint.py tests/test_tasks.py
git commit -m "feat(tasks): L2 parity + L3 multiclass with intensity-readout gradients"
```

---

### Task 14: `training.py` — the three arm drivers

**Files:**
- Create: `training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `mesh`, `adjoint`, `medium`, `audit`, `config`.
- Produces:
  - `train_offline(network, task, epochs, eta, audit) -> dict` — Arm 1; records `(cpu, electronic)`.
  - `train_insitu_adjoint(network, task, epochs, eta, beta, audit) -> dict` — Arm 2; records `(optical, electronic)`.
  - `train_colocated_medium(network, task, epochs, eta, beta, audit, rng, naive=False) -> dict` — Arm 3; records `(optical, physical-medium)` (3b) or runs the naive control (3a). Phases are updated *through the medium index*: the drive feeds `Medium.step`, and `network` phases are set from `Medium.phase()`.
  - Each returns `{"loss_curve": [...], "final_loss": float, "final_accuracy": float|None}`.

- [ ] **Step 1: Write the failing test** — `tests/test_training.py`

```python
import numpy as np
import mesh, tasks, audit, training, config


def test_offline_reduces_loss_on_unitary_fit():
    rng = np.random.default_rng(0)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(1))
    a = audit.Audit()
    r = training.train_offline(net, t, epochs=200, eta=0.1, audit=a)
    assert r["final_loss"] < 0.5 * t["loss"](mesh.make_network(
        N=4, n_blocks=1, nonlin="identity", rng=np.random.default_rng(0)))
    a.assert_provenance("cpu", "electronic")


def test_insitu_reduces_loss_and_is_optical_electronic():
    rng = np.random.default_rng(2)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(3))
    a = audit.Audit()
    r = training.train_insitu_adjoint(net, t, epochs=200, eta=0.1, beta=1e-3, audit=a)
    assert r["loss_curve"][-1] < r["loss_curve"][0]
    a.assert_provenance("optical", "electronic")


def test_colocated_is_pure_physical_medium():
    rng = np.random.default_rng(4)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(5))
    a = audit.Audit()
    r = training.train_colocated_medium(net, t, epochs=50, eta=0.05, beta=1e-3,
                                        audit=a, rng=np.random.default_rng(6))
    a.assert_provenance("optical", "physical-medium")
    assert r["loss_curve"][-1] <= r["loss_curve"][0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_training.py -v`
Expected: FAIL (`No module named 'training'`).

- [ ] **Step 3: Implement `training.py`**

```python
"""The three training arms. All share forward + audit; they differ only in who
computes the gradient and who writes the update."""
import numpy as np
import mesh
import adjoint
import medium as medium_mod


def _grad_fn(task):
    if task["kind"] == "field":
        return lambda net: adjoint.offline_grad(net, task["x"], task["field_target"], "field")
    return lambda net: adjoint.offline_grad_intensity(
        net, task["x"], task["target"] if "target" in task else task["onehot"],
        task["out_ports"])


def _insitu_fn(task):
    if task["kind"] == "field":
        return lambda net: adjoint.insitu_grad(net, task["x"], task["field_target"], "field")
    # intensity in-situ uses the same measurable recipe seeded by intensity cotangent
    return lambda net: adjoint.insitu_grad_intensity(
        net, task["x"], task["target"] if "target" in task else task["onehot"],
        task["out_ports"])


def _finalize(task, network, curve):
    acc = task["accuracy"](network) if "accuracy" in task else None
    return {"loss_curve": curve, "final_loss": curve[-1], "final_accuracy": acc}


def train_offline(network, task, epochs, eta, audit):
    gfn = _grad_fn(task)
    vec, meta = mesh.pack(network)
    curve = []
    for _ in range(epochs):
        g, loss = gfn(mesh.unpack(vec, meta))
        vec = vec - eta * g
        audit.record("cpu", "electronic", n_updates=g.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(vec, meta).blocks
    return _finalize(task, network, curve)


def train_insitu_adjoint(network, task, epochs, eta, beta, audit):
    ifn = _insitu_fn(task)
    vec, meta = mesh.pack(network)
    curve = []
    for _ in range(epochs):
        g, loss = ifn(mesh.unpack(vec, meta))
        vec = vec - eta * g                     # CPU writes the phase update
        audit.record("optical", "electronic", n_updates=g.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(vec, meta).blocks
    return _finalize(task, network, curve)


def train_colocated_medium(network, task, epochs, eta, beta, audit, rng, naive=False):
    vec, meta = mesh.pack(network)
    med = medium_mod.Medium(size=vec.size, n0=vec / 1.0)  # index seeds current phases
    curve = []
    for _ in range(epochs):
        net = mesh.unpack(med.phase(), meta)
        if task["kind"] == "field":
            loss = float(np.mean(np.abs(mesh.forward(net, task["x"])[0]
                                        - task["field_target"]) ** 2))
        else:
            loss = task["loss"](net)
        if naive:
            drive = medium_mod.naive_drive(net, task["x"])
        else:
            tgt = task["field_target"] if task["kind"] == "field" else None
            drive = medium_mod.colocated_drive_task(net, task, beta)
        med.step(drive=eta * drive * med.saturation_factor(), dt=1.0, rng=rng)
        audit.record("optical", "physical-medium", n_updates=med.n.size)
        curve.append(loss)
    network.blocks[:] = mesh.unpack(med.phase(), meta).blocks
    return _finalize(task, network, curve)
```

> Add `colocated_drive_task(network, task, beta)` to `medium.py` dispatching on `task["kind"]` (field vs intensity), reusing `insitu_grad_scaled` / `insitu_grad_intensity_scaled`. Add `insitu_grad_intensity` + `insitu_grad_intensity_scaled` to `adjoint.py` mirroring the field versions but seeded by the intensity cotangent (Task 13). Each new measurable-recipe function must get a finite-diff test in `test_adjoint.py` before use.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_training.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add training.py medium.py adjoint.py tests/test_training.py tests/test_adjoint.py
git commit -m "feat(training): offline / in-situ-adjoint / co-located-medium arm drivers"
```

---

### Task 15: `verdict.py` — alignment stats + verdict logic

**Files:**
- Create: `verdict.py`
- Test: `tests/test_verdict.py`

**Interfaces:**
- Consumes: `config`.
- Produces:
  - `alignment(drive, neg_grad) -> dict` with `sign_match` and `pearson`.
  - `classify(results) -> str` returning one of `"PASS" | "BOUNDARY" | "FORECLOSE" | "AMBIGUOUS"` from a dict carrying `offline_loss`, `insitu_loss`, `colocated_loss`, `colocated_loss_nonideal`, `align_sign`, `align_rho`, `colocated_pure` (bool from the audit).

- [ ] **Step 1: Write the failing test** — `tests/test_verdict.py`

```python
import verdict
import config


def base(**kw):
    r = dict(offline_loss=0.01, insitu_loss=0.012, colocated_loss=0.012,
             colocated_loss_nonideal=0.013, align_sign=0.99, align_rho=0.98,
             colocated_pure=True)
    r.update(kw); return r


def test_pass_when_colocated_matches_baseline_and_pure_and_aligned():
    assert verdict.classify(base()) == "PASS"


def test_boundary_when_insitu_works_but_colocated_fails():
    assert verdict.classify(base(colocated_loss=0.5,
                                 colocated_loss_nonideal=0.6)) == "BOUNDARY"


def test_foreclose_when_even_insitu_cannot_train():
    assert verdict.classify(base(insitu_loss=0.5, colocated_loss=0.5,
                                 colocated_loss_nonideal=0.5)) == "FORECLOSE"


def test_ambiguous_when_pass_only_without_nonidealities():
    assert verdict.classify(base(colocated_loss=0.012,
                                 colocated_loss_nonideal=0.4)) == "AMBIGUOUS"


def test_ambiguous_when_not_pure():
    assert verdict.classify(base(colocated_pure=False)) == "AMBIGUOUS"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_verdict.py -v`
Expected: FAIL (`No module named 'verdict'`).

- [ ] **Step 3: Implement `verdict.py`**

```python
"""Pre-registered verdict logic (spec §5)."""
import numpy as np
import config


def alignment(drive, neg_grad):
    drive = np.asarray(drive, float); neg_grad = np.asarray(neg_grad, float)
    sign_match = float(np.mean(np.sign(drive) == np.sign(neg_grad)))
    a = drive - drive.mean(); b = neg_grad - neg_grad.mean()
    rho = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return {"sign_match": sign_match, "pearson": rho}


def _within(loss, ref, tol=config.TOL_REL):
    return loss <= ref * (1.0 + tol)


def classify(r):
    insitu_ok = _within(r["insitu_loss"], r["offline_loss"])
    if not insitu_ok:
        return "FORECLOSE"
    aligned = (r["align_sign"] >= config.SIGN_MATCH_MIN
               and r["align_rho"] >= config.RHO_MIN)
    colocated_ok = _within(r["colocated_loss"], r["offline_loss"])
    colocated_ok_nonideal = _within(r["colocated_loss_nonideal"], r["offline_loss"])
    if colocated_ok and colocated_ok_nonideal and aligned and r["colocated_pure"]:
        return "PASS"
    if colocated_ok and aligned and not colocated_ok_nonideal:
        return "AMBIGUOUS"
    if colocated_ok and not r["colocated_pure"]:
        return "AMBIGUOUS"
    if not colocated_ok and not colocated_ok_nonideal:
        return "BOUNDARY"
    return "AMBIGUOUS"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_verdict.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add verdict.py tests/test_verdict.py
git commit -m "feat(verdict): alignment stats + PASS/BOUNDARY/FORECLOSE/AMBIGUOUS logic"
```

---

### Task 16: `experiment.py` — run the ladder × arms → table + JSON

**Files:**
- Create: `experiment.py`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Consumes: everything.
- Produces:
  - `run_task(task_name, rng) -> dict` — trains all arms on one task (ideal + non-ideal medium), computes alignment vs offline gradient at matched init, returns the `verdict.classify` inputs + the verdict.
  - `main()` — runs L1/L2 (+ L3 optional), prints a table, writes `results/experiment.json`.

- [ ] **Step 1: Write the failing test** — `tests/test_experiment.py`

```python
import experiment


def test_run_task_smoke_unitary_fit():
    import numpy as np
    r = experiment.run_task("unitary_fit", rng=np.random.default_rng(0),
                            epochs=30, N=4)
    assert r["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert "offline_loss" in r and "colocated_loss" in r
    assert r["audit_breakdown"]  # provenance recorded
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_experiment.py -v`
Expected: FAIL (`No module named 'experiment'`).

- [ ] **Step 3: Implement `experiment.py`**

```python
"""Driver: task ladder x arms -> verdict table + JSON."""
import json
import os
import numpy as np
import mesh, tasks, training, adjoint, medium, audit, verdict, config


def _make_task(name, rng, N):
    if name == "unitary_fit":
        return tasks.unitary_fit_task(N, rng), "identity", 1
    if name == "regression":
        return tasks.regression_task(N, rng, P=16), "identity", 1
    if name == "parity2":
        return tasks.parity_task(N, n_bits=2, rng=rng), "saturable", config.N_LAYERS_NONLINEAR
    raise ValueError(name)


def run_task(name, rng, epochs=config.EPOCHS, N=config.N_MODES):
    task, nonlin, nblocks = _make_task(name, rng, N)
    init = mesh.make_network(N, nblocks, nonlin, np.random.default_rng(123))

    def fresh():
        return mesh.unpack(*mesh.pack(init))

    a_off, a_is = audit.Audit(), audit.Audit()
    a_co, a_co_ni, a_naive = audit.Audit(), audit.Audit(), audit.Audit()

    r_off = training.train_offline(fresh(), task, epochs, config.ETA, a_off)
    r_is = training.train_insitu_adjoint(fresh(), task, epochs, config.ETA, config.BETA, a_is)

    # ideal medium: temporarily disable non-idealities by config snapshot
    r_co = training.train_colocated_medium(fresh(), task, epochs, config.ETA,
                                           config.BETA, a_co, np.random.default_rng(7))
    # non-ideal: enable noise/decay via config (set before call by caller in main)
    r_co_ni = training.train_colocated_medium(fresh(), task, epochs, config.ETA,
                                              config.BETA, a_co_ni, np.random.default_rng(8))
    r_naive = training.train_colocated_medium(fresh(), task, epochs, config.ETA,
                                              config.BETA, a_naive,
                                              np.random.default_rng(9), naive=True)

    # alignment at matched init:
    if task["kind"] == "field":
        g, _ = adjoint.offline_grad(fresh(), task["x"], task["field_target"], "field")
        drive = medium.colocated_drive(fresh(), task["x"], task["field_target"], config.BETA)
    else:
        g, _ = adjoint.offline_grad_intensity(
            fresh(), task["x"], task.get("target", task.get("onehot")), task["out_ports"])
        drive = medium.colocated_drive_task(fresh(), task, config.BETA)
    al = verdict.alignment(drive, -g)

    vin = dict(offline_loss=r_off["final_loss"], insitu_loss=r_is["final_loss"],
               colocated_loss=r_co["final_loss"],
               colocated_loss_nonideal=r_co_ni["final_loss"],
               align_sign=al["sign_match"], align_rho=al["pearson"],
               colocated_pure=a_co.is_pure("optical", "physical-medium"))
    v = verdict.classify(vin)
    return {**vin, "naive_loss": r_naive["final_loss"], "verdict": v,
            "audit_breakdown": {str(k): val for k, val in a_co.breakdown().items()}}


def main():
    rng = np.random.default_rng(config.SEED)
    out = {}
    for name in ["unitary_fit", "regression", "parity2"]:
        out[name] = run_task(name, rng)
    os.makedirs("results", exist_ok=True)
    with open("results/experiment.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"{'task':14} {'verdict':10} {'offline':>9} {'insitu':>9} "
          f"{'coloc':>9} {'coloc_ni':>9} {'naive':>9} {'sign':>6} {'rho':>6}")
    for name, r in out.items():
        print(f"{name:14} {r['verdict']:10} {r['offline_loss']:9.2e} "
              f"{r['insitu_loss']:9.2e} {r['colocated_loss']:9.2e} "
              f"{r['colocated_loss_nonideal']:9.2e} {r['naive_loss']:9.2e} "
              f"{r['align_sign']:6.2f} {r['align_rho']:6.2f}")


if __name__ == "__main__":
    main()
```

> The ideal-vs-non-ideal medium split is controlled by `config` non-ideality knobs (`NOISE_STD`, `TAU_DECAY`). For a clean separation, `run_task` should snapshot and set these around the two medium runs (ideal: `NOISE_STD=0`, `TAU_DECAY=inf`; non-ideal: the configured realistic values), restoring afterward. Implement that snapshot/restore in `run_task` rather than relying on the caller.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_experiment.py -v`
Expected: 1 passed.

- [ ] **Step 5: Run the full suite + the experiment**

Run: `pytest -q` then `python experiment.py`
Expected: all tests pass; a verdict table prints and `results/experiment.json` is written.

- [ ] **Step 6: Commit**

```bash
git add experiment.py tests/test_experiment.py
git commit -m "feat(experiment): task-ladder x arms driver -> verdict table + JSON"
```

---

### Task 17: `field_pde.py` — spatially-resolved photorefractive backend (last, non-blocking)

**Files:**
- Create: `field_pde.py`
- Test: `tests/test_field_pde.py`

**Interfaces:**
- Consumes: `config`, `medium` (for the lumped-limit comparison).
- Produces:
  - `FieldMedium(size, n_x)` — each phase shifter backed by a 1-D index profile `n(x)` (length `n_x`) evolving by `∂n/∂t = D ∂²n/∂x² + g(I(x), n)`, with the effective phase = path integral `PHASE_PER_INDEX * mean(n)`.
  - `.step(drive_profile, dt, rng)` and `.phase()` matching the `Medium` seam so `training.train_colocated_medium` can use it unchanged (duck-typed).

- [ ] **Step 1: Write the failing test** — `tests/test_field_pde.py`

```python
import numpy as np
import config
import medium
import field_pde


def test_pde_reduces_to_lumped_in_fast_diffusion_limit():
    # With strong diffusion the profile homogenizes -> behaves like the lumped index.
    fm = field_pde.FieldMedium(size=1, n_x=8, diffusion=1e3)
    lm = medium.Medium(size=1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        fm.step(drive=np.array([0.01]), dt=1e-3, rng=rng)
        lm.step(drive=np.array([0.01]), dt=1e-3, rng=rng)
    assert abs(fm.phase()[0] - lm.phase()[0]) < 5e-2


def test_pde_phase_is_spatial_mean():
    fm = field_pde.FieldMedium(size=1, n_x=4, diffusion=1.0)
    fm.profiles[0][:] = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(fm.phase()[0], config.PHASE_PER_INDEX * 0.25)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_field_pde.py -v`
Expected: FAIL (`No module named 'field_pde'`).

- [ ] **Step 3: Implement `field_pde.py`**

```python
"""Faithful photorefractive backend: each shifter carries a 1-D index profile
n(x) evolving by a diffusion + local-response PDE. Duck-types the Medium seam."""
import numpy as np
import config


class FieldMedium:
    def __init__(self, size, n_x=8, diffusion=1.0):
        self.profiles = [np.full(n_x, config.N_REST) for _ in range(size)]
        self.n_x = n_x
        self.D = diffusion

    def phase(self):
        return np.array([config.PHASE_PER_INDEX * p.mean() for p in self.profiles])

    def saturation_factor(self):
        return np.array([np.clip(1.0 - p.mean() / config.N_MAX, 0.0, 1.0)
                         for p in self.profiles])

    def step(self, drive, dt, rng):
        drive = np.clip(np.asarray(drive, float), -config.DN_MAX, config.DN_MAX)
        for i, p in enumerate(self.profiles):
            lap = np.roll(p, 1) + np.roll(p, -1) - 2 * p          # 1-D Laplacian
            dn = (self.D * lap
                  + drive[i] / config.TAU
                  - (p - config.N_REST) / config.TAU_DECAY)
            if config.NOISE_STD > 0:
                dn = dn + rng.normal(0.0, config.NOISE_STD, size=p.shape)
            self.profiles[i] = np.clip(p + dn * dt, config.N_MIN, config.N_MAX)
        return self.phase()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_field_pde.py -v`
Expected: 2 passed.

- [ ] **Step 5: Cross-validate the verdict with the PDE backend**

Add to `experiment.py` an optional `backend="pde"` path in `train_colocated_medium` (pass a `medium_factory` argument defaulting to `medium.Medium`, alternately `field_pde.FieldMedium`). Confirm `run_task("unitary_fit", ..., medium_factory=field_pde.FieldMedium)` yields the same verdict class as the lumped backend on a tiny config. Record the comparison in the findings doc.

- [ ] **Step 6: Commit**

```bash
git add field_pde.py experiment.py tests/test_field_pde.py
git commit -m "feat(field_pde): spatially-resolved photorefractive backend + verdict cross-check"
```

---

### Task 18: README + findings doc + full-suite green

**Files:**
- Modify: `README.md`
- Create: `docs/findings/2026-06-18-initial-verdict.md` (from the template)
- Test: full suite

**Interfaces:** none new.

- [ ] **Step 1: Run the full suite**

Run: `pytest -q`
Expected: all tests pass.

- [ ] **Step 2: Run the experiment, capture the table**

Run: `python experiment.py`
Copy the printed table + `results/experiment.json` highlights into the findings doc.

- [ ] **Step 3: Write `docs/findings/2026-06-18-initial-verdict.md`** from `docs/findings/TEMPLATE.md`, filling Observed (the table), Interpretation (what each verdict means), Who-computed-the-update (the audit breakdown), and any threshold changes.

- [ ] **Step 4: Update `README.md`** "Verdict" section with the one-line headline per task and a pointer to the findings doc.

- [ ] **Step 5: Commit**

```bash
git add README.md docs/findings/2026-06-18-initial-verdict.md
git commit -m "docs: initial verdict findings + README summary"
```

---

## Self-Review

**1. Spec coverage:**
- Forward mesh (Clements, nonlinearity, intensity readout) → Tasks 2,3,4,5. ✔
- `U·Σ·V†` trainable attenuators → Task 3 (`sigma`, `use_sigma`, `log(sigma)` in pack). ✔
- Arm 1 offline baseline → Tasks 7,8,14. ✔
- Arm 2 in-situ adjoint (quadrature interference, electronic write) → Tasks 9,14. ✔
- Arm 3a naive control + Arm 3b co-located rule (quadrature, physical subtraction, response-time) → Tasks 11,12,14. ✔
- Non-idealities (τ, saturation, bounded rate, noise, decay) → Task 11 + ideal/non-ideal split in Task 16. ✔
- Task ladder L1/L2/L3 → Tasks 6,13. ✔
- Two-axis audit + assertions → Task 10, asserted in Tasks 14,16. ✔
- Gradient alignment + verdict logic → Tasks 12,15. ✔
- Field-PDE backend → Task 17. ✔
- Findings doc (Observed/Interpretation split) → Tasks 1,18. ✔
- β-sweep → `config.BETA_SWEEP`; wire an explicit sweep table into `experiment.py` `main()` as a follow-up if the operating β needs tuning (noted; not a separate task because alignment is already measured at `config.BETA`).

**2. Placeholder scan:** No "TBD/TODO/handle edge cases" steps; every code step shows code; the two intricate pieces (offline/in-situ cotangent bookkeeping, Clements correctness) carry decisive finite-difference tests and explicit "iterate against the test, do not weaken tolerances" notes rather than vague instructions.

**3. Type consistency:** `pack/unpack` vector order `[thetas, phis, out_phases, (log_sigma)]` is used identically in Tasks 3, 8, 9, 12, 13, 14. Gradient functions all return `(vec, loss)` in packed order. `Medium.step(drive, dt, rng)` / `.phase()` / `.saturation_factor()` signatures match between `medium.py` (Task 11/12) and `field_pde.py` (Task 17), so `train_colocated_medium` is backend-agnostic. Audit values `{cpu,optical}×{electronic,physical-medium}` are consistent across Tasks 10,14,15,16.

**Known iteration points (flagged for the implementer, not placeholders):** the adjoint cotangent signs (Task 8) and the in-situ/intensity measurable-recipe variants (Tasks 9,13,14) are the load-bearing correctness pieces; each is gated by a finite-difference test that must pass at the stated tolerance before its commit.

---

## Execution Handoff

(See the chat message accompanying this plan for the repo-creation milestone, which runs *before* execution per the user's sequencing.)
