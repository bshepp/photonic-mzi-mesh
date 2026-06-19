"""Tests for field_pde.FieldMedium: spatially-resolved photorefractive backend.

Tests verify:
1. The spatial mean of the index profile gives the correct phase.
2. In the fast-diffusion limit the profile homogenises and behaviour converges
   to the lumped Medium.
3. FieldMedium can serve as a drop-in medium_factory in train_colocated_medium.
"""
import numpy as np
import pytest
import config
import medium
import field_pde
import mesh
import tasks
import audit
import training


def test_pde_phase_is_spatial_mean():
    """Phase is PHASE_PER_INDEX * mean(profile)."""
    fm = field_pde.FieldMedium(size=1, n_x=4, diffusion=1.0)
    fm.profiles[0][:] = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(fm.phase()[0], config.PHASE_PER_INDEX * 0.25)


def test_pde_reduces_to_lumped_in_fast_diffusion_limit():
    """With strong diffusion the profile homogenises -> behaves like lumped index."""
    fm = field_pde.FieldMedium(size=1, n_x=8, diffusion=1e3)
    lm = medium.Medium(size=1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        fm.step(drive=np.array([0.01]), dt=1e-3, rng=rng)
        lm.step(drive=np.array([0.01]), dt=1e-3, rng=rng)
    assert abs(fm.phase()[0] - lm.phase()[0]) < 5e-2


def test_pde_backend_smoke_via_medium_factory():
    """FieldMedium as a drop-in medium_factory in train_colocated_medium.

    Uses a tiny unitary_fit config (small N, few epochs) to confirm the PDE
    backend integrates through the same (optical, physical-medium) seam and
    that the loss does not increase.
    """
    rng = np.random.default_rng(42)
    net = mesh.make_network(N=4, n_blocks=1, nonlin="identity", rng=rng)
    t = tasks.unitary_fit_task(N=4, rng=np.random.default_rng(43))
    a = audit.Audit()
    r = training.train_colocated_medium(
        net, t, epochs=30, eta=0.05, beta=1e-3,
        audit=a, rng=np.random.default_rng(44),
        medium_factory=field_pde.FieldMedium,
    )
    a.assert_provenance("optical", "physical-medium")
    assert r["loss_curve"][-1] <= r["loss_curve"][0], (
        f"loss increased: {r['loss_curve'][0]:.4f} -> {r['loss_curve'][-1]:.4f}"
    )
