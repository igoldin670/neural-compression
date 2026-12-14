import torch

from cifar import SPLIT_SIZES, ResNet20, augment, recalibrate_bn
from compress import count_params
from mnist import split_indices


def test_split_is_disjoint_and_covers_50k():
    s = split_indices(50_000, SPLIT_SIZES)
    assert {k: len(v) for k, v in s.items()} == SPLIT_SIZES
    assert len(torch.cat(list(s.values())).unique()) == 50_000


def test_resnet20_size_and_output():
    model = ResNet20()
    assert count_params(model) == 269_722  # option A (no shortcut weights); option B with 1x1 shortcuts is 272,474
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_augment_keeps_shape_and_only_moves_pixels():
    torch.manual_seed(0)
    x = torch.randn(8, 3, 32, 32)
    out = augment(x)
    assert out.shape == x.shape
    # Every output pixel is either a copied input value or padding zero.
    assert torch.isin(out[out != 0], x).all()


def test_recalibrate_bn_stores_the_true_mean_of_its_input():
    torch.manual_seed(0)
    model, x = ResNet20(), torch.randn(64, 3, 32, 32)
    recalibrate_bn(model, x, batch=16)
    with torch.no_grad():
        expected = model.conv(x).mean((0, 2, 3))  # what the first batch norm sees
    torch.testing.assert_close(model.bn.running_mean, expected, atol=1e-5, rtol=1e-4)
    assert not model.training and model.bn.momentum == 0.1


def test_evaluate_matches_accuracy_and_cross_entropy():
    import torch.nn.functional as F
    from mnist import accuracy
    from profile_cifar import evaluate
    torch.manual_seed(0)
    model, x, y = ResNet20().eval(), torch.randn(30, 3, 32, 32), torch.randint(0, 10, (30,))
    acc, loss = evaluate(model, x, y, batch=7)  # batch that doesn't divide 30
    assert abs(acc - accuracy(model, x, y) * 100) < 1e-9
    with torch.no_grad():
        assert abs(loss - F.cross_entropy(model(x), y).item()) < 1e-5


def test_grid_terms_are_zero_when_additive_and_signed_when_not():
    from grid_cifar import terms
    ones = torch.ones(4, dtype=torch.bool)
    l0 = torch.tensor([0.1, 0.2, 0.3, 0.4])
    base = (ones, l0)
    a = (torch.tensor([0, 1, 1, 1], dtype=torch.bool), l0 + 1.0)  # drops 25 points
    b = (torch.tensor([1, 0, 1, 1], dtype=torch.bool), l0 + 2.0)  # drops 25 points
    additive = terms(base, a, b, (torch.tensor([0, 0, 1, 1], dtype=torch.bool), l0 + 3.0))
    assert abs(additive["interaction"]) < 1e-6 and abs(additive["loss_interaction"]) < 1e-6
    worse = terms(base, a, b, (torch.tensor([0, 0, 0, 1], dtype=torch.bool), l0 + 4.0))
    assert abs(worse["interaction"] - 25) < 1e-4 and abs(worse["loss_interaction"] - 1.0) < 1e-6
    assert abs(worse["drop_both"] - 75) < 1e-4
