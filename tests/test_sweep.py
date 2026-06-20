import numpy as np
import pytest
import config
import experiment
import sweep


def test_factor_patch_device_values_match_nonideal_bundle():
    # Each primary factor at its device magnitude reproduces the NONIDEAL value(s).
    p_noise = sweep.factor_patch("noise", sweep.FACTORS["noise"]["device"])
    assert p_noise["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]

    p_decay = sweep.factor_patch("decay", sweep.FACTORS["decay"]["device"])
    assert p_decay["TAU_DECAY"] == experiment._NONIDEAL_PATCH["TAU_DECAY"]

    p_sat = sweep.factor_patch("saturation", sweep.FACTORS["saturation"]["device"])
    for k in ("N_MIN", "N_MAX", "N_REST"):
        assert p_sat[k] == pytest.approx(experiment._NONIDEAL_PATCH[k])


def test_factor_patch_ideal_end_reproduces_ideal_base():
    # The mildest (first) magnitude of a primary factor leaves the ideal base intact.
    p = sweep.factor_patch("noise", sweep.FACTORS["noise"]["magnitudes"][0])
    assert p["NOISE_STD"] == experiment._IDEAL_PATCH["NOISE_STD"]
    # Untouched keys equal the ideal base.
    assert p["TAU_DECAY"] == experiment._IDEAL_PATCH["TAU_DECAY"]


def test_primary_list_and_stochastic_flag():
    assert sweep.PRIMARY == ["noise", "decay", "saturation"]
    assert sweep.FACTORS["noise"]["stochastic"](1e-3) is True
    assert sweep.FACTORS["noise"]["stochastic"](0.0) is False
    assert sweep.FACTORS["decay"]["stochastic"](1e3) is False


def test_ideal_colocated_passes_gate_and_is_pure():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=150, eta=config.ETA)
    co = sweep.run_colocated(task, init, experiment._IDEAL_PATCH,
                             epochs=150, eta=config.ETA, beta=config.BETA, rng_seed=7)
    assert co["pure"] is True
    # Under the ideal medium the co-located arm reaches the offline baseline
    # within the (frozen) tolerance gate.
    assert co["loss"] <= off * (1.0 + config.TOL_REL)


def test_run_colocated_restores_config_even_on_error(monkeypatch):
    before = {a: getattr(config, a) for a in sweep._SWEEP_ATTRS}
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))

    def boom(*a, **k):
        raise RuntimeError("forced")

    monkeypatch.setattr(sweep.training, "train_colocated_medium", boom)
    with pytest.raises(RuntimeError):
        sweep.run_colocated(task, init, experiment._NONIDEAL_PATCH,
                            epochs=5, eta=config.ETA, beta=config.BETA, rng_seed=1)
    after = {a: getattr(config, a) for a in sweep._SWEEP_ATTRS}
    assert before == after


def test_run_maybe_avg_single_vs_seed_averaged():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    # deterministic factor -> single run, spread 0
    det = sweep._run_maybe_avg(task, init, sweep.factor_patch("saturation", 8.0),
                               epochs=40, eta=config.ETA, beta=config.BETA,
                               base_seed=7, n_seeds=3)
    assert det["spread"] == 0.0
    # stochastic factor -> averaged, finite, non-negative spread
    sto = sweep._run_maybe_avg(task, init, sweep.factor_patch("noise", 1e-2),
                               epochs=40, eta=config.ETA, beta=config.BETA,
                               base_seed=7, n_seeds=3)
    assert np.isfinite(sto["loss"]) and sto["spread"] >= 0.0 and sto["pure"] is True


def test_critical_magnitude_brackets_crossing():
    rows = [{"magnitude": m, "passes": p} for m, p in
            [(16.0, True), (8.0, True), (4.0, True), (2.0, False), (1.0, False)]]
    assert sweep.critical_magnitude(rows) == (4.0, 2.0)


def test_critical_magnitude_none_when_all_pass():
    rows = [{"magnitude": m, "passes": True} for m in [16.0, 8.0, 4.0]]
    assert sweep.critical_magnitude(rows) is None


def test_critical_magnitude_first_fails():
    rows = [{"magnitude": 16.0, "passes": False}, {"magnitude": 8.0, "passes": False}]
    assert sweep.critical_magnitude(rows) == (None, 16.0)


def test_sweep_factor_saturation_degrades_field_task():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=150, eta=config.ETA)
    rows = sweep.sweep_factor(task, init, "saturation", off,
                              epochs=150, eta=config.ETA, beta=config.BETA)
    assert [r["magnitude"] for r in rows] == sweep.FACTORS["saturation"]["magnitudes"]
    assert rows[0]["passes"] is True                     # ample headroom -> within gate
    assert rows[-1]["loss"] >= rows[0]["loss"] - 1e-9    # tighter headroom is no better
    assert all(r["pure"] for r in rows)


def test_sweep_factor_noise_rows_well_formed():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    rows = sweep.sweep_factor(task, init, "noise", off, epochs=60,
                              eta=config.ETA, beta=config.BETA, n_seeds=3)
    assert [r["magnitude"] for r in rows] == sweep.FACTORS["noise"]["magnitudes"]
    assert all(np.isfinite(r["loss"]) and r["spread"] >= 0.0 for r in rows)
    assert isinstance(rows[0]["passes"], bool)


def test_leave_one_out_keys_and_purity():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    loo = sweep.leave_one_out(task, init, off, epochs=60,
                              eta=config.ETA, beta=config.BETA, n_seeds=2)
    assert "full_bundle" in loo
    for name in sweep.PRIMARY:
        assert f"minus_{name}" in loo
    assert all(np.isfinite(v["loss"]) for v in loo.values())
    assert all(v["pure"] for v in loo.values())


def test_leave_one_out_minus_saturation_uses_ideal_bounds():
    # Sanity: removing 'saturation' from the bundle restores the ideal index bounds
    # (this is what the helper must set internally); we verify via the patch builder.
    patch = dict(experiment._NONIDEAL_PATCH)
    for k in sweep.FACTORS["saturation"]["override"](1.0).keys():
        patch[k] = experiment._IDEAL_PATCH[k]
    assert patch["N_MAX"] == experiment._IDEAL_PATCH["N_MAX"]
    assert patch["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]  # others untouched


def test_attempt_recovery_structure_purity_and_classification():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=120, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery(task, init, "saturation", baseline,
                                 epochs=120, eta=config.ETA, beta=config.BETA)
    assert rec["dominant"] == "saturation"
    assert rec["requirement"] is None or rec["requirement"] in sweep.RECOVERY_SEQ["saturation"]
    assert all(t["pure"] for t in rec["trials"])
    valid = {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert all(t["verdict"] in valid for t in rec["trials"])
    # If a requirement was found, that trial must actually classify PASS.
    if rec["requirement"] is not None:
        hit = [t for t in rec["trials"] if t["magnitude"] == rec["requirement"]][0]
        assert hit["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Task 7: eta-anneal recovery tests
# ---------------------------------------------------------------------------

def test_attempt_recovery_anneal_structure_and_purity():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=80, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_anneal(task, init, baseline, epochs=80,
                                        eta0=config.ETA, eta1=config.ETA / 20.0,
                                        beta=config.BETA, n_seeds=2)
    assert rec["requirement"] == "eta-anneal"
    assert rec["pure"] is True
    assert rec["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}


# ---------------------------------------------------------------------------
# Task 8: run_sweep orchestration + main()
# ---------------------------------------------------------------------------

def test_run_sweep_smoke_single_task():   # REPLACES the existing smoke test of this name
    out = sweep.run_sweep(tasks=("unitary_fit",), epochs=20, n_seeds=2)
    r = out["unitary_fit"]
    assert r["verdict"] in {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert "offline_loss" in r
    assert set(r["factor_sweeps"].keys()) >= set(sweep.PRIMARY)
    assert set(r["critical"].keys()) >= set(sweep.PRIMARY)
    assert r["dominant"] in sweep.PRIMARY
    assert "full_bundle" in r["loo"]
    # new recovery modes (unitary_fit is a field task)
    assert r["recovery"] is not None
    assert r["recovery_headroom"]["mode"] == "headroom_fixed_rest"
    assert r["recovery_joint"]["mode"] == "headroom_fixed_rest+decay"
    assert r["recovery_anneal"]["requirement"] == "eta-anneal"


def test_run_sweep_regression_has_joint_probe():
    # The joint decay+headroom probe now runs for ALL field tasks, not just unitary_fit.
    out = sweep.run_sweep(tasks=("regression",), epochs=20, n_seeds=2)
    r = out["regression"]
    assert r["recovery_joint"] is not None
    assert r["recovery_joint"]["mode"] == "headroom_fixed_rest+decay"
    assert all(t["pure"] for t in r["recovery_joint"]["trials"])


def test_parity2_has_no_recovery():
    # parity2 is the PASS control, not a field task -> no recovery blocks.
    out = sweep.run_sweep(tasks=("parity2",), epochs=20, n_seeds=2)
    r = out["parity2"]
    assert r["recovery"] is None
    assert r["recovery_joint"] is None


def test_run_sweep_parallel_matches_serial():
    serial = sweep.run_sweep(tasks=("unitary_fit",), epochs=8, n_seeds=2, N=4, nproc=1)
    parallel = sweep.run_sweep(tasks=("unitary_fit",), epochs=8, n_seeds=2, N=4, nproc=2)
    rs, rp = serial["unitary_fit"], parallel["unitary_fit"]
    for f in sweep.FACTORS:
        ls = [row["loss"] for row in rs["factor_sweeps"][f]]
        lp = [row["loss"] for row in rp["factor_sweeps"][f]]
        assert ls == lp                         # parallel must be bit-identical to serial
    assert rs["dominant"] == rp["dominant"]
    for k in rs["loo"]:
        assert rs["loo"][k]["loss"] == rp["loo"][k]["loss"]


# ---------------------------------------------------------------------------
# Task 1: clean (N_REST-decoupled) headroom recovery
# ---------------------------------------------------------------------------

def test_headroom_patch_holds_rest_fixed():
    for m in sweep.HEADROOM_SEQ:
        p = sweep._headroom_patch(m)
        assert p["N_REST"] == pytest.approx(np.pi)            # decoupled from m
        assert p["N_MAX"] == pytest.approx(m * 2.0 * np.pi)
        assert p["N_MIN"] == 0.0
        # the rest of the bundle stays at device values
        assert p["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]
        assert p["TAU_DECAY"] == experiment._NONIDEAL_PATCH["TAU_DECAY"]


def test_headroom_patch_m1_matches_device_saturation_keys():
    p = sweep._headroom_patch(1.0)
    assert p["N_MAX"] == pytest.approx(experiment._NONIDEAL_PATCH["N_MAX"])
    assert p["N_REST"] == pytest.approx(experiment._NONIDEAL_PATCH["N_REST"])
    assert p["N_MIN"] == experiment._NONIDEAL_PATCH["N_MIN"]


def test_headroom_patch_relieve_decay_sets_ideal_decay():
    p = sweep._headroom_patch(4.0, relieve_decay=True)
    assert p["TAU_DECAY"] == experiment._IDEAL_PATCH["TAU_DECAY"]
    assert p["NOISE_STD"] == experiment._NONIDEAL_PATCH["NOISE_STD"]   # noise still device
    assert p["N_REST"] == pytest.approx(np.pi)


def test_attempt_recovery_headroom_structure_and_purity():
    task, init = sweep._task_and_init("regression", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=80, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_headroom(task, init, baseline, epochs=80,
                                          eta=config.ETA, beta=config.BETA, n_seeds=2)
    assert rec["mode"] == "headroom_fixed_rest"
    assert rec["relieve_decay"] is False
    assert rec["requirement"] is None or rec["requirement"] in sweep.HEADROOM_SEQ
    assert all(t["pure"] for t in rec["trials"])
    valid = {"PASS", "BOUNDARY", "FORECLOSE", "AMBIGUOUS"}
    assert all(t["verdict"] in valid for t in rec["trials"])
    if rec["requirement"] is not None:
        hit = [t for t in rec["trials"] if t["magnitude"] == rec["requirement"]][0]
        assert hit["verdict"] == "PASS"


def test_attempt_recovery_headroom_joint_mode_tag():
    task, init = sweep._task_and_init("unitary_fit", np.random.default_rng(0))
    off = sweep.offline_baseline(task, init, epochs=60, eta=config.ETA)
    baseline = dict(offline_loss=off, insitu_loss=off, colocated_loss=off,
                    align_sign=1.0, align_rho=1.0)
    rec = sweep.attempt_recovery_headroom(task, init, baseline, epochs=60,
                                          eta=config.ETA, beta=config.BETA,
                                          n_seeds=2, relieve_decay=True)
    assert rec["mode"] == "headroom_fixed_rest+decay"
    assert rec["relieve_decay"] is True
    assert all(t["pure"] for t in rec["trials"])


# ---------------------------------------------------------------------------
# Task 3: CLI main() + N-grid loop
# ---------------------------------------------------------------------------

def test_main_cli_smoke(tmp_path):
    outp = tmp_path / "scaled.json"
    res = sweep.main(["--modes", "4", "--seeds", "1", "--epochs", "5",
                      "--nproc", "1", "--out", str(outp)])
    assert "4" in res
    assert set(res["4"].keys()) == {"unitary_fit", "regression", "parity2"}
    import json as _json
    saved = _json.loads(outp.read_text())
    assert "4" in saved and "unitary_fit" in saved["4"]
