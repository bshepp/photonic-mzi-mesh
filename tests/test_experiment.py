"""Smoke tests for experiment.py — task ladder x arms -> verdict table + JSON."""
import numpy as np
import experiment


def test_run_task_smoke_unitary_fit():
    r = experiment.run_task("unitary_fit", rng=np.random.default_rng(0),
                            epochs=30, N=4)
    assert r["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert "offline_loss" in r and "colocated_loss" in r
    assert r["audit_breakdown"]  # provenance recorded
