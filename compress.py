"""Low-rank SVD compression of nn.Linear and nn.Conv2d layers.

A Linear layer computes y = x W^T + b, where W has shape (out, in).
SVD writes W = U diag(S) V^T with singular values S sorted largest first.
Keeping only the top r gives W_r = U_r diag(S_r) V_r^T, the closest rank-r
matrix to W (Eckart-Young theorem). W_r is stored as two thin matrices, so
one Linear(in, out) becomes Linear(in, r) followed by Linear(r, out).

A Conv2d weight (out, in, k, k) is the matrix (out) x (in*k*k): each output channel
is a dot product with an in*k*k patch. The same truncation gives a k x k conv into
r channels followed by a 1x1 conv back to `out` channels.
"""
import copy

import torch
from torch import nn


def saves_space(in_f, out_f, r):
    """Two factors hold r*(in+out) weights; the original holds in*out."""
    return r * (in_f + out_f) < in_f * out_f


@torch.no_grad()
def _factors(M, r):
    """Rank-r factors of the matrix M (out, n): returns A (r, n) and B (out, r) with B @ A = M_r."""
    out_f, in_f = M.shape
    if not 1 <= r <= min(in_f, out_f):
        raise ValueError(f"rank {r} must be between 1 and {min(in_f, out_f)}")
    if not saves_space(in_f, out_f, r):
        raise ValueError(f"rank {r} saves nothing for a {in_f}->{out_f} layer: "
                         f"{r * (in_f + out_f)} >= {in_f * out_f} weights")
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    # Split each singular value as sqrt(s) * sqrt(s) so both factors have similar scale.
    root = S[:r].sqrt()
    return root[:, None] * Vh[:r], U[:, :r] * root   # diag(sqrt S_r) V_r^T,  U_r diag(sqrt S_r)


@torch.no_grad()
def low_rank_linear(layer, r):
    A, B = _factors(layer.weight, r)
    out_f, in_f = layer.weight.shape
    kw = dict(device=A.device, dtype=A.dtype)
    first = nn.Linear(in_f, r, bias=False, **kw)
    second = nn.Linear(r, out_f, bias=layer.bias is not None, **kw)
    first.weight.copy_(A)
    second.weight.copy_(B)
    if layer.bias is not None:
        second.bias.copy_(layer.bias)
    return nn.Sequential(first, second)


@torch.no_grad()
def low_rank_conv(conv, r):
    assert conv.groups == 1, "grouped convs are not supported"
    out_c, in_c, kh, kw_ = conv.weight.shape
    A, B = _factors(conv.weight.reshape(out_c, -1), r)
    kw = dict(device=A.device, dtype=A.dtype)
    first = nn.Conv2d(in_c, r, (kh, kw_), conv.stride, conv.padding, conv.dilation, bias=False, **kw)
    second = nn.Conv2d(r, out_c, 1, bias=conv.bias is not None, **kw)
    first.weight.copy_(A.view(r, in_c, kh, kw_))
    second.weight.copy_(B.view(out_c, r, 1, 1))
    if conv.bias is not None:
        second.bias.copy_(conv.bias)
    return nn.Sequential(first, second)


def compress(model, ranks):
    """Return a copy of model with each named layer replaced by its rank-r version.

    ranks: {layer name: rank}. Names are what model.named_modules() gives, e.g.
    {"blocks.0.conv1": 8}; for an nn.Sequential, an index works too: {0: 64, 2: 32}.
    The original model is not changed.
    """
    model = copy.deepcopy(model)
    for name, r in ranks.items():
        parent_name, _, child = str(name).rpartition(".")
        parent = model.get_submodule(parent_name)
        layer = getattr(parent, child)
        low_rank = low_rank_conv if isinstance(layer, nn.Conv2d) else low_rank_linear
        setattr(parent, child, low_rank(layer, r))
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())
