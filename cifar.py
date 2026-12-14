"""CIFAR-10 data and ResNet-20 (He et al. 2016, CIFAR version, option-A shortcuts).

Split: the 50,000 training images become 40,000 train, 5,000 calibration, 5,000 validation,
with a fixed seed. The 10,000 test images are for final results only.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import CIFAR10

from mnist import DEVICE, split_indices

SPLIT_SIZES = {"train": 40_000, "calib": 5_000, "val": 5_000}
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def _to_tensors(ds):
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)  # (N, 32, 32, 3) uint8 -> (N, 3, 32, 32)
    return ((x - MEAN) / STD).to(DEVICE), torch.tensor(ds.targets).to(DEVICE)


def load_splits(root="data"):
    """{"train", "calib", "val", "test"} -> (images, labels) on DEVICE. About 600 MB as floats."""
    x, y = _to_tensors(CIFAR10(root, train=True, download=True))
    splits = {k: (x[i], y[i]) for k, i in split_indices(50_000, SPLIT_SIZES).items()}
    splits["test"] = _to_tensors(CIFAR10(root, train=False, download=True))
    return splits


def augment(x):
    """Random horizontal flip, then a random 32x32 crop from the image padded by 4 pixels."""
    n, dev = len(x), x.device
    x = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.5, x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4))
    rows = torch.randint(0, 9, (n, 1), device=dev) + torch.arange(32, device=dev)  # (n, 32) row indices
    cols = torch.randint(0, 9, (n, 1), device=dev) + torch.arange(32, device=dev)
    return padded[torch.arange(n, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
                  rows[:, None, :, None], cols[:, None, None, :]]


@torch.no_grad()
def recalibrate_bn(model, x, batch=500):
    """Re-measure every batch-norm layer's running mean and variance on x. No weights change.

    Compression shifts the activations, so the averages stored during training go stale.
    momentum=None makes PyTorch keep an exact average over all batches, not a decaying one.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    for i in range(0, len(x), batch):
        model(x[i:i + batch])
    for bn in bns:
        bn.momentum = 0.1  # PyTorch's default, used by training
    return model.eval()


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.stride, self.pad = stride, c_out - c_in

    def forward(self, x):
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        # Option A shortcut: skip every other pixel and zero-pad the new channels, so it has no weights.
        short = F.pad(x[:, :, ::self.stride, ::self.stride], (0, 0, 0, 0, 0, self.pad))
        return F.relu(out + short)


class ResNet20(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        blocks, c_in = [], 16
        for c_out, stride in [(16, 1), (32, 2), (64, 2)]:
            for k in range(3):
                blocks.append(Block(c_in, c_out, stride if k == 0 else 1))
                c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(F.relu(self.bn(self.conv(x))))
        return self.fc(x.mean((2, 3)))  # plain mean: adaptive pooling's backward has no deterministic CUDA version
