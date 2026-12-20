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

The co-located medium nets the contrastive ±β difference **physically** — two opposite-coupling
integration steps per epoch, not a CPU subtraction (spec §3 commitment 2).

- **parity2: PASS** — co-located medium (optical gradient + physical-medium write) matches offline baseline even under device non-idealities (τ, saturation, noise, decay); non-ideal loss 0.303 vs baseline 0.299; sign=0.97, rho=1.00.
- **unitary_fit: AMBIGUOUS** — gradient alignment is perfect (sign=1.00, rho=1.00) under ideal conditions, but non-idealities degrade loss by ~105% beyond offline baseline (outside TOL_REL=0.15 gate).
- **regression: AMBIGUOUS** — same pattern; ideal co-located loss matches baseline, non-ideal loss exceeds tolerance by ~33%.

Full findings (numbers, audit breakdown, provenance): [`docs/findings/2026-06-18-initial-verdict.md`](docs/findings/2026-06-18-initial-verdict.md)

## Context

Part of the **physical-learning-substrates** portfolio. The shared throughline: a learning substrate where
the signal being processed is the same physical event that reshapes the processor. This project is the
high-novelty "signed-amplitude" bet — it should escape the parity wall that forecloses on passive monotone
networks. References: Shen et al. *Nat. Photonics* 2017; Hughes et al. *Optica* 2018; Clements et al.
*Optica* 2016; Williamson et al. 2020; Stern et al. *PRX* 2021 (coupled learning).

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Brian Sheppard.
