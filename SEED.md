# SEED — 04 · Photonic MZI Mesh (coherent optical mesh + co-located adaptation)

**Status:** SEED (turn into a spec with `brainstorming` first).
**Depends on:** standalone (linear-algebra core; no `self-assembly` solver needed).
**Priority:** high-novelty bet — pursue once the mechanism validates in `01`/`03`.

## Goal

Test whether a **coherent photonic mesh** (a lattice of Mach–Zehnder interferometers) can be trained to a
task by a **physics-driven, co-located** rule — and, crucially, whether the *adaptation* is genuinely
co-located with the *compute* (the medium itself reshapes), or merely externally programmed (in which
case it fails the "who computes the update?" test).

## The question / verdict

- **Compute:** a programmable MZI mesh realizes an arbitrary unitary (Clements/Reck decomposition); with
  an optical nonlinearity between layers it's an optical neural net. Forward is cheap linear algebra.
- **Learn (the real question):** can the phase shifters be set by an **in-situ** rule — adjoint /
  in-situ backpropagation that uses *physically measurable* intensities, or a reconfigurable medium
  (photorefractive / phase-change) whose index *self-adjusts* under the optical field? Is the update
  co-located, or is a CPU computing it and writing the phases?

## Physics / simulation

- **Mesh forward:** build the unitary from MZI phases (Clements decomposition); apply per-layer
  nonlinearity. Pure complex linear algebra in numpy — very cheap. (See `neuroptica`-style simulators.)
- **In-situ training:** simulate the **adjoint method** (Hughes et al.) — gradients from measurable field
  intensities, the photonic analog of a physical learning rule.
- **Co-located adaptation (the dual-role part):** model a photorefractive / phase-change layer whose
  local index evolves with the light field — `dn/dt = g(|E|², n)` — so the medium that computes also
  remembers. This is what makes it dual-role rather than a programmed accelerator.

## Pre-registered verdicts

- **PASS:** an in-situ / medium-driven rule trains the mesh to the task with the update physically
  realizable on-chip (not CPU-computed).
- **BOUNDARY/FORECLOSE:** the mesh computes well but training requires CPU-side gradients / external
  programming → a fast *inference* substrate, not a *co-located learner* (state the distinction — this is
  the honest verdict for most current photonic NN hardware).

## Reuse / references

- Reuse: none from `self-assembly` (different math); the parity/task harness can be re-expressed.
- Shen et al., *Nat. Photonics* 2017 (deep learning with coherent nanophotonic circuits); Hughes,
  Minkov, Shi, Fan, *Optica* 2018 (in-situ training via adjoint); Clements et al., *Optica* 2016 (optimal
  mesh decomposition); Wright et al., *Nature* 2022 (physical neural networks / physics-aware training).

See `../README.md` for shared conventions.
