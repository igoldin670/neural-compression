import torch

from mnist import SPLIT_SIZES, make_mlp, split_indices


def test_splits_are_disjoint_and_cover_all_60k():
    s = split_indices()
    assert {k: len(v) for k, v in s.items()} == SPLIT_SIZES
    allidx = torch.cat(list(s.values()))
    assert len(allidx.unique()) == 60_000


def test_split_is_repeatable():
    a, b = split_indices(), split_indices()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_mlp_output_shape():
    assert make_mlp()(torch.zeros(4, 784)).shape == (4, 10)
