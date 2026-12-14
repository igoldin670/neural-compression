import torch

from interaction import bootstrap_ci, interaction

N = 100
base = torch.ones(N, dtype=torch.bool)  # original gets all 100 right


def wrong(*idx):
    c = base.clone()
    c[list(idx)] = False
    return c


def test_additive_when_errors_dont_overlap():
    # Layer 1 breaks images 0-4, layer 2 breaks 5-9, both together break exactly 0-9.
    only1, only2, both = wrong(*range(5)), wrong(*range(5, 10)), wrong(*range(10))
    assert interaction(base, only1, only2, both).item() == 0


def test_positive_when_together_is_worse():
    # Same as above, but together also breaks 3 extra images: +3 points.
    only1, only2, both = wrong(*range(5)), wrong(*range(5, 10)), wrong(*range(13))
    assert abs(interaction(base, only1, only2, both).item() - 3) < 1e-4


def test_negative_when_errors_overlap():
    # Both layers break the same 5 images; together still just those 5: -5 points.
    same = wrong(*range(5))
    assert abs(interaction(base, same, same, same).item() + 5) < 1e-4


def test_ci_contains_value_and_is_zero_width_without_differences():
    lo, hi = bootstrap_ci(base, base, base, base, n=200)
    assert lo == hi == 0
