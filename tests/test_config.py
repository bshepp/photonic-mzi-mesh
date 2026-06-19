import config


def test_thresholds_are_high():
    assert config.TOL_REL <= 0.15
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
