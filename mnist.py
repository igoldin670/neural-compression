"""MNIST data, the MLP, and an accuracy function shared by every script."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic CUDA matmuls

import torch
from torch import nn
from torchvision.datasets import MNIST

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_SIZES = {"train": 50_000, "calib": 5_000, "val": 5_000}


def seed_everything(seed=SEED):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def split_indices(n=60_000, sizes=SPLIT_SIZES, seed=SEED):
    """Shuffle 0..n-1 once with a fixed seed and cut it into non-overlapping pieces."""
    assert sum(sizes.values()) == n
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    out, start = {}, 0
    for name, size in sizes.items():
        out[name] = perm[start:start + size]
        start += size
    return out


def _to_tensors(ds):
    x = ds.data.float().div(255).sub(0.1307).div(0.3081).flatten(1)  # standard MNIST mean/std
    return x.to(DEVICE), ds.targets.to(DEVICE)


def load_splits(root="data"):
    """Return {"train", "calib", "val", "test"} -> (images, labels), all on DEVICE.

    MNIST is small (about 200 MB as floats), so everything lives on the GPU and
    batches are plain slices. That is faster than a DataLoader and easy to make deterministic.
    """
    x, y = _to_tensors(MNIST(root, train=True, download=True))
    splits = {k: (x[i], y[i]) for k, i in split_indices().items()}
    splits["test"] = _to_tensors(MNIST(root, train=False, download=True))
    return splits


def make_mlp():
    return nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )


@torch.no_grad()
def accuracy(model, x, y, batch=5_000):
    model.eval()
    correct = sum((model(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
                  for i in range(0, len(x), batch))
    return correct / len(x)
