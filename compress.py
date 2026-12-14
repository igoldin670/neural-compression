"""Low-rank SVD compression of nn.Linear layers.

A Linear layer computes y = x W^T + b, where W has shape (out, in).
SVD writes W = U diag(S) V^T with singular values S sorted largest first.
Keeping only the top r gives W_r = U_r diag(S_r) V_r^T, the closest rank-r
matrix to W (Eckart-Young theorem). W_r is stored as two thin matrices, so
one Linear(in, out) becomes Linear(in, r) followed by Linear(r, out).
"""
import copy

import torch
from torch import nn


def saves_space(in_f, out_f, r):
    """Two factors hold r*(in+out) weights; the original holds in*out."""
    return r * (in_f + out_f) < in_f * out_f


@torch.no_grad()
def low_rank_linear(layer, r):
    W = layer.weight
    out_f, in_f = W.shape
    if not 1 <= r <= min(in_f, out_f):
        raise ValueError(f"rank {r} must be between 1 and {min(in_f, out_f)}")
    if not saves_space(in_f, out_f, r):
        raise ValueError(f"rank {r} saves nothing for a {in_f}->{out_f} layer: "
                         f"{r * (in_f + out_f)} >= {in_f * out_f} weights")

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    # Split each singular value as sqrt(s) * sqrt(s) so both factors have similar scale.
    root = S[:r].sqrt()
    first = nn.Linear(in_f, r, bias=False, device=W.device, dtype=W.dtype)
    second = nn.Linear(r, out_f, bias=layer.bias is not None, device=W.device, dtype=W.dtype)
    first.weight.copy_(root[:, None] * Vh[:r])   # (r, in):  diag(sqrt S_r) V_r^T
    second.weight.copy_(U[:, :r] * root)         # (out, r): U_r diag(sqrt S_r)
    if layer.bias is not None:
        second.bias.copy_(layer.bias)
    return nn.Sequential(first, second)


def compress(model, ranks):
    """Return a copy of an nn.Sequential with model[i] replaced by its rank-r version.

    ranks: {layer index: rank}, e.g. {0: 64, 2: 32}. The original model is not changed.
    """
    model = copy.deepcopy(model)
    for i, r in ranks.items():
        model[i] = low_rank_linear(model[i], r)
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())
