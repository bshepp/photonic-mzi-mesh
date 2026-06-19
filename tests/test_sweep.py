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
