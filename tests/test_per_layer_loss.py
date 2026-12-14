import torch

from mnist import make_mlp
from per_layer import FULL, options
from per_layer_loss import loss_profile


def test_profile_has_every_option_and_zero_for_uncompressed():
    torch.manual_seed(0)
    model = make_mlp()
    x, y = torch.randn(64, 784), torch.randint(0, 10, (64,))
    profile = loss_profile(model, x, y)
    assert [set(p) for p in profile] == [set(options(model[i])) for i in (0, 2, 4)]
    assert all(p[FULL] == 0.0 for p in profile)
