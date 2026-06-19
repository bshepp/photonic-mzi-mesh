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
