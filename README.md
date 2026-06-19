# photonic-mzi-mesh

A coherent **Mach–Zehnder interferometer mesh** with **co-located adaptation** — and a logged audit of
the only question that matters for the portfolio thesis:

> **Who computes the weight update — the medium's own physics, or a CPU?**

A programmable MZI mesh realizes an arbitrary unitary (Clements decomposition); with an optical
nonlinearity between layers it is an optical neural network. Forward inference is cheap complex linear
algebra. The hard, interesting question is *learning*: can the phase shifters be set by an **in-situ**,
**co-located** rule — a self-adapting medium whose index `n` evolves under the light field
(`dn/dt = g(|E|², n)`) — so the substrate that *computes* also *remembers*?

For photonics the audit splits into **two axes**, recorded for every update:

| Arm | gradient_source | write_mechanism | meaning |
|---|---|---|---|
| 1 — offline backprop | `cpu` | `electronic` | the "CPU computes the update" control |
| 2 — in-situ adjoint (Hughes 2018) | `optical` | `electronic` | gradient is physical, write is not → **BOUNDARY** |
| 3 — self-adapting medium | `optical` | `physical-medium` | the medium integrates the update → **PASS candidate** |

A true **PASS** requires both axes physical *and* survival of device non-idealities (finite response time,
saturation, bounded rate, noise, drift).

## Status

Design and implementation plan complete; implementation in progress.

- Design spec: [`docs/superpowers/specs/2026-06-18-photonic-mzi-mesh-design.md`](docs/superpowers/specs/2026-06-18-photonic-mzi-mesh-design.md)
- Build plan: [`docs/superpowers/plans/2026-06-18-photonic-mzi-mesh.md`](docs/superpowers/plans/2026-06-18-photonic-mzi-mesh.md)
- Findings: `docs/findings/` (written once experiments run)

## Run

```bash
pip install -r requirements.txt
pytest -q
python experiment.py   # runs the task ladder across all arms -> verdict table + JSON
```

## Verdict

_(filled in by the findings doc once experiments run)_

## Context

Part of the **physical-learning-substrates** portfolio. The shared throughline: a learning substrate where
the signal being processed is the same physical event that reshapes the processor. This project is the
high-novelty "signed-amplitude" bet — it should escape the parity wall that forecloses on passive monotone
networks. References: Shen et al. *Nat. Photonics* 2017; Hughes et al. *Optica* 2018; Clements et al.
*Optica* 2016; Williamson et al. 2020; Stern et al. *PRX* 2021 (coupled learning).
