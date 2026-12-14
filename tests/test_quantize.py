import torch
from torch import nn

from compress import compress
from mnist import make_mlp
import pytest

from quantize import QuantLayer, pack, quantize, quantize_tensor, unpack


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
    assert all(isinstance(m, QuantLayer) for m in qm if not isinstance(m, nn.ReLU))
    assert qm.state_dict()["0.packed"].dtype == torch.uint8
    torch.testing.assert_close(qm(x), model(x), atol=2e-2, rtol=0)


def test_quantize_reaches_svd_factor_layers():
    qm = quantize(compress(make_mlp(), {0: 8}), 8)
    assert not any(isinstance(m, nn.Linear) for m in qm.modules())


@pytest.mark.parametrize("bits", [8, 6, 4, 3, 2])
def test_pack_round_trip_is_exact(bits):
    torch.manual_seed(0)
    q, _ = quantize_tensor(torch.randn(7, 13), bits)  # 91 values: not a multiple of 2 or 4, so padding is exercised
    q[0, 0], q[0, 1] = 2 ** (bits - 1) - 1, -(2 ** (bits - 1) - 1)  # include both extremes
    assert torch.equal(unpack(pack(q, bits), bits, q.shape), q)


def test_packed_byte_counts():
    q = torch.zeros(10, 10, dtype=torch.int8)
    assert [len(pack(q, b)) for b in (8, 6, 4, 3, 2)] == [100, 100, 50, 100, 25]


def test_loading_saved_weights_replaces_the_unpacked_copy():
    import io
    torch.manual_seed(0)
    a, b = QuantLayer(nn.Linear(16, 8), 4), QuantLayer(nn.Linear(16, 8), 4)
    buf = io.BytesIO()
    torch.save(b.state_dict(), buf)
    buf.seek(0)
    a.load_state_dict(torch.load(buf))
    x = torch.randn(3, 16)
    assert torch.equal(a(x), b(x))


def test_quantized_conv_is_close_and_reloads():
    import io
    torch.manual_seed(0)
    conv, other = nn.Conv2d(4, 6, 3, padding=1), nn.Conv2d(4, 6, 3, padding=1)
    x = torch.randn(2, 4, 8, 8)
    q = QuantLayer(conv, 8)
    torch.testing.assert_close(q(x), conv(x), atol=2e-2, rtol=0)
    buf = io.BytesIO()
    torch.save(QuantLayer(other, 8).state_dict(), buf)
    buf.seek(0)
    q.load_state_dict(torch.load(buf))
    assert torch.equal(q(x), QuantLayer(other, 8)(x))
