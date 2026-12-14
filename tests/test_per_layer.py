from torch import nn

from compress import count_params, low_rank_linear
from per_layer import FULL, layer_params, options, select


def test_param_formula_matches_real_layers():
    layer = nn.Linear(784, 256)
    assert layer_params(layer, FULL) == count_params(layer)
    assert layer_params(layer, 32) == count_params(low_rank_linear(layer, 32))


def test_options_only_include_ranks_that_save_space():
    assert max(r for r in options(nn.Linear(256, 256)) if r is not FULL) <= 127
    assert max(r for r in options(nn.Linear(256, 10)) if r is not FULL) <= 9


def test_select_respects_budget_and_minimises_predicted_drop():
    # Layer A is cheap to compress, layer B is not: the selector should squeeze A.
    drops = [{FULL: 0, 1: 0.1}, {FULL: 0, 1: 5.0}]
    params = [{FULL: 100, 1: 10}, {FULL: 100, 1: 10}]
    assert select(drops, params, budget=110) == ([1, FULL], 0.1, 110)
    assert select(drops, params, budget=200) == ([FULL, FULL], 0, 200)
