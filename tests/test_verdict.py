import numpy as np
import verdict
import config


def base(**kw):
    r = dict(offline_loss=0.010, insitu_loss=0.011, colocated_loss=0.011,
             colocated_loss_nonideal=0.011, align_sign=0.99, align_rho=0.98,
             colocated_pure=True)
    r.update(kw)
    return r


def test_pass_when_colocated_matches_baseline_and_pure_and_aligned():
    assert verdict.classify(base()) == "PASS"


def test_boundary_when_insitu_works_but_colocated_fails():
    assert verdict.classify(base(colocated_loss=0.5,
                                 colocated_loss_nonideal=0.6)) == "BOUNDARY"


def test_foreclose_when_even_insitu_cannot_train():
    assert verdict.classify(base(insitu_loss=0.5, colocated_loss=0.5,
                                 colocated_loss_nonideal=0.5)) == "FORECLOSE"


def test_ambiguous_when_pass_only_without_nonidealities():
    assert verdict.classify(base(colocated_loss_nonideal=0.4)) == "AMBIGUOUS"


def test_ambiguous_when_not_pure():
    assert verdict.classify(base(colocated_pure=False)) == "AMBIGUOUS"


def test_alignment_perfect_and_anti():
    g = np.array([1.0, -2.0, 3.0, -4.0])
    al = verdict.alignment(g, g)        # drive == neg_grad: perfectly aligned
    assert al["sign_match"] == 1.0
    assert al["pearson"] > 0.999
    al2 = verdict.alignment(-g, g)      # anti-aligned
    assert al2["sign_match"] == 0.0
    assert al2["pearson"] < -0.999
