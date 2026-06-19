"""Two-axis provenance audit: who computed the gradient, who wrote the update."""
from collections import Counter

_GRAD = {"cpu", "optical"}
_WRITE = {"electronic", "physical-medium"}


class Audit:
    """Two-axis provenance recorder for gradient source and write mechanism."""

    def __init__(self):
        self._counts = Counter()

    def record(self, gradient_source, write_mechanism, n_updates=1):
        """Record an update with its gradient source and write mechanism."""
        if gradient_source not in _GRAD:
            raise ValueError(f"bad gradient_source {gradient_source!r}")
        if write_mechanism not in _WRITE:
            raise ValueError(f"bad write_mechanism {write_mechanism!r}")
        self._counts[(gradient_source, write_mechanism)] += int(n_updates)

    def breakdown(self):
        """Return dict of provenance counts by (gradient_source, write_mechanism)."""
        return dict(self._counts)

    def total(self):
        """Return total number of recorded updates."""
        return sum(self._counts.values())

    def is_pure(self, gradient_source, write_mechanism):
        """Check if all updates have the specified provenance."""
        bd = self._counts
        return (self.total() > 0 and
                set(bd.keys()) == {(gradient_source, write_mechanism)})

    def assert_provenance(self, expected_gradient, expected_write):
        """Raise AssertionError if any update differs from expected provenance."""
        bad = {k: v for k, v in self._counts.items()
               if k != (expected_gradient, expected_write)}
        if bad or self.total() == 0:
            raise AssertionError(
                f"expected only ({expected_gradient},{expected_write}); "
                f"got {self.breakdown()}")
