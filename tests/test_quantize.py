import torch
from torch import nn

from compress import compress
from mnist import make_mlp
from quantize import QuantLinear, quantize, quantize_tensor


def test_rounding_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(16, 32)
    q, scale = quantize_tensor(w, 8)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    assert ((q.float() * scale - w).abs() <= scale / 2 + 1e-6).all()


def test_fewer_bits_use_fewer_levels():
    q, _ = quantize_tensor(torch.randn(8, 64), 3)
    assert q.abs().max() <= 3


def test_int8_model_is_close_and_stores_int8():
    torch.manual_seed(0)
    model, x = make_mlp(), torch.randn(4, 784)
    qm = quantize(model, 8)
    assert all(isinstance(m, QuantLinear) for m in qm if not isinstance(m, nn.ReLU))
    assert qm.state_dict()["0.q"].dtype == torch.int8
    torch.testing.assert_close(qm(x), model(x), atol=2e-2, rtol=0)


def test_quantize_reaches_svd_factor_layers():
    qm = quantize(compress(make_mlp(), {0: 8}), 8)
    assert not any(isinstance(m, nn.Linear) for m in qm.modules())
