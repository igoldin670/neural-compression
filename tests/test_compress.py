import pytest
import torch
from torch import nn

from compress import compress, count_params, low_rank_conv, low_rank_linear, saves_space
from mnist import make_mlp


def test_exact_when_weights_are_truly_low_rank():
    torch.manual_seed(0)
    layer = nn.Linear(64, 48)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(48, 2) @ torch.randn(2, 64))  # rank exactly 2
    x = torch.randn(10, 64)
    torch.testing.assert_close(low_rank_linear(layer, 2)(x), layer(x), atol=1e-4, rtol=1e-4)


def test_error_equals_discarded_singular_values():
    # Eckart-Young: ||W - W_r||_F^2 is the sum of the squared singular values we dropped.
    torch.manual_seed(0)
    layer, r = nn.Linear(64, 48), 10
    small = low_rank_linear(layer, r)
    W_r = small[1].weight @ small[0].weight
    S = torch.linalg.svdvals(layer.weight)
    err = (layer.weight - W_r).pow(2).sum()
    torch.testing.assert_close(err, S[r:].pow(2).sum(), atol=1e-4, rtol=1e-4)


def test_param_count_matches_formula():
    small = low_rank_linear(nn.Linear(784, 256), 32)
    assert count_params(small) == 32 * (784 + 256) + 256  # factors + kept bias


def test_rejects_ranks_that_save_nothing():
    assert saves_space(256, 256, 127) and not saves_space(256, 256, 128)
    with pytest.raises(ValueError):
        low_rank_linear(nn.Linear(256, 256), 128)
    with pytest.raises(ValueError):
        low_rank_linear(nn.Linear(256, 256), 0)


def test_compress_copies_and_leaves_original_alone():
    model = make_mlp()
    before = count_params(model)
    small = compress(model, {0: 16, 2: 16})
    assert count_params(model) == before
    assert count_params(small) < before
    assert small(torch.zeros(3, 784)).shape == (3, 10)


def test_conv_exact_when_weights_are_truly_low_rank():
    torch.manual_seed(0)
    conv = nn.Conv2d(8, 12, 3, stride=2, padding=1)
    with torch.no_grad():
        conv.weight.copy_((torch.randn(12, 2) @ torch.randn(2, 8 * 9)).view(12, 8, 3, 3))  # rank exactly 2
    x = torch.randn(2, 8, 9, 9)
    small = low_rank_conv(conv, 2)
    torch.testing.assert_close(small(x), conv(x), atol=1e-4, rtol=1e-4)
    assert count_params(small) == 2 * (8 * 9 + 12) + 12  # factors + kept bias


def test_compress_by_name_on_resnet():
    from cifar import ResNet20
    model = ResNet20()
    small = compress(model, {"blocks.0.conv1": 4, "blocks.8.conv2": 16})
    assert count_params(small) < count_params(model)
    assert isinstance(small.blocks[0].conv1, nn.Sequential) and isinstance(model.blocks[0].conv1, nn.Conv2d)
    assert small(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
