import pytest
import audit


def test_pure_run_passes_assertion():
    a = audit.Audit()
    a.record("optical", "physical-medium", n_updates=10)
    a.assert_provenance("optical", "physical-medium")
    assert a.is_pure("optical", "physical-medium")


def test_mixed_run_flagged():
    a = audit.Audit()
    a.record("optical", "physical-medium", 5)
    a.record("optical", "electronic", 1)   # a CPU write sneaked in
    with pytest.raises(AssertionError):
        a.assert_provenance("optical", "physical-medium")
    assert not a.is_pure("optical", "physical-medium")


def test_breakdown_counts():
    a = audit.Audit()
    a.record("cpu", "electronic", 3)
    bd = a.breakdown()
    assert bd[("cpu", "electronic")] == 3


def test_rejects_unknown_values():
    a = audit.Audit()
    with pytest.raises(ValueError):
        a.record("magic", "physical-medium")


def test_rejects_unknown_write_mechanism():
    a = audit.Audit()
    with pytest.raises(ValueError):
        a.record("optical", "laser")  # valid gradient_source, invalid write_mechanism
