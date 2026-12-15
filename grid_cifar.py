"""Pairwise interaction grid for ResNet-20: every pair of the 18 block convs, compressed together.

For convs A and B at rank fractions (fa, fb):
    interaction = drop(A and B) - drop(A alone) - drop(B alone)
Positive: they hurt each other (worse than additive). Every model gets batch-norm recalibration on
augmented calibration images, and drops are against the recalibrated original.
Measured on calibration, repeated on validation as a noise check. The test set is not used.

Second-order check: if pairs explain compounding, then for every conv at fraction f,
    drop(all) ~= sum of single drops + sum of the 153 pairwise interactions at (f, f).

Usage: python grid_cifar.py  (needs resnet20.pt, ~15 min on an RTX 3060)
       ->  results/grid_cifar.json, assets/cifar_grid.png, assets/cifar_grid_noise.png
"""
import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

from cifar import ResNet20, augment, load_splits, recalibrate_bn
from compress import compress
from interaction import bootstrap_ci, interaction
from mnist import DEVICE, seed_everything
from sweep_cifar import CONVS, ranks_for

FRACS = [0.25, 0.375, 0.5]  # where compounding showed up; at 0.625+ single drops are ~0.3 points
SPLITS = ("calib", "val")


@torch.no_grad()
def per_image(model, x, y, batch=1000):
    """(correct, cross-entropy loss) for every image."""
    model.eval()
    out = torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])
    return out.argmax(1) == y, F.cross_entropy(out, y, reduction="none")


def score(model, ranks, data):
    m = recalibrate_bn(compress(model, ranks), data["calib_aug"])
    return {s: per_image(m, *data[s]) for s in SPLITS}


def terms(base, a, b, ab):
    """Accuracy and loss interaction for one split. Each argument is (correct, loss) per image."""
    (c0, l0), (ca, la), (cb, lb), (cab, lab) = base, a, b, ab
    lo, hi = bootstrap_ci(c0, ca, cb, cab)
    return {"drop_both": (c0.float().mean() - cab.float().mean()).item() * 100,
            "interaction": interaction(c0, ca, cb, cab).item(), "ci95": [lo, hi],
            "loss_interaction": (lab - la - lb + l0).mean().item()}


def short(name):
    b, c = name.split(".")[1], name[-1]
    return f"b{b}c{c}"


def plot_grid(cells, path):
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    idx = {n: i for i, n in enumerate(CONVS)}
    same = [c for c in cells if c["frac_a"] == c["frac_b"]]
    lim = max(abs(c["calib"]["interaction"]) for c in same)
    fig, axes = plt.subplots(1, len(FRACS), figsize=(16, 5.6), dpi=150, layout="constrained")
    for ax, f in zip(axes, FRACS):
        grid = torch.full((len(CONVS), len(CONVS)), float("nan"))
        for c in same:
            if c["frac_a"] == f:
                i, j = idx[c["a"]], idx[c["b"]]
                grid[i, j] = grid[j, i] = c["calib"]["interaction"]
        im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim)
        ticks = [short(n) for n in CONVS]
        ax.set_xticks(range(len(CONVS)), ticks, rotation=90, fontsize=7)
        ax.set_yticks(range(len(CONVS)), ticks, fontsize=7)
        for p in (5.5, 11.5):  # stage boundaries: 16, 32, 64 channels
            ax.axhline(p, color="#191919", lw=0.8)
            ax.axvline(p, color="#191919", lw=0.8)
        ax.set_title(f"both convs at {f:.3g} of rank", loc="left", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="interaction (points): red = worse than additive")
    fig.suptitle("Pairwise interaction on calibration, ResNet-20 with batch-norm recalibration", x=0.02, ha="left")
    fig.savefig(path)


def plot_noise(cells, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=150)
    for ax, key, unit in zip(axes, ("interaction", "loss_interaction"), ("accuracy, points", "loss")):
        xs = torch.tensor([c["calib"][key] for c in cells])
        ys = torch.tensor([c["val"][key] for c in cells])
        r = torch.corrcoef(torch.stack([xs, ys]))[0, 1].item()
        lo, hi = min(xs.min(), ys.min()).item(), max(xs.max(), ys.max()).item()
        ax.plot([lo, hi], [lo, hi], color="#666666", lw=1, ls="--")
        ax.scatter(xs, ys, s=10, color="#257de0", alpha=0.5, linewidths=0)
        ax.set_xlabel(f"interaction on calibration ({unit})")
        ax.set_ylabel(f"interaction on validation ({unit})")
        ax.set_title(f"{unit.split(',')[0].capitalize()}: r = {r:.2f}", loc="left", fontsize=10)
        ax.grid(color="#e5e5e5", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"The same {len(cells):,} pair cells measured on two image sets", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)


def main(ckpt="resnet20.pt", out="results/grid_cifar.json", plots=True):
    t0 = time.time()
    seed_everything()
    data = load_splits()
    data["calib_aug"] = augment(data["calib"][0])  # same fixed copy as sweep_cifar.py and profile_cifar.py
    model = ResNet20().to(DEVICE)
    model.load_state_dict(torch.load(ckpt))
    base = score(model, {}, data)
    rank = {(n, f): round(f * len(model.get_submodule(n).weight)) for n in CONVS for f in FRACS}
    alone = {(n, f): score(model, {n: rank[(n, f)]}, data) for n in CONVS for f in FRACS}
    print(f"singles done in {time.time() - t0:.0f}s", flush=True)

    cells = []
    for a, b in itertools.combinations(CONVS, 2):
        for fa, fb in itertools.product(FRACS, FRACS):
            both = score(model, {a: rank[(a, fa)], b: rank[(b, fb)]}, data)
            cells.append({"a": a, "b": b, "frac_a": fa, "frac_b": fb,
                          **{s: terms(base[s], alone[(a, fa)][s], alone[(b, fb)][s], both[s]) for s in SPLITS}})
        print(f"{a} x {b}: " + " ".join(f"{c['calib']['interaction']:+.2f}" for c in cells[-9:])
              + f"  [{time.time() - t0:.0f}s]", flush=True)

    drop = lambda s, r: (s[0].float().mean() - r[0].float().mean()).item() * 100
    loss_up = lambda s, r: (r[1].mean() - s[1].mean()).item()
    second_order = []
    for f in FRACS:
        both = score(model, ranks_for(model, f), data)
        same = [c for c in cells if c["frac_a"] == c["frac_b"] == f]
        row = {"fraction": f}
        for s in SPLITS:
            row[s] = {"measured": drop(base[s], both[s]),
                      "sum_singles": sum(drop(base[s], alone[(n, f)][s]) for n in CONVS),
                      "sum_pairwise": sum(c[s]["interaction"] for c in same),
                      "loss_measured": loss_up(base[s], both[s]),
                      "loss_sum_singles": sum(loss_up(base[s], alone[(n, f)][s]) for n in CONVS),
                      "loss_sum_pairwise": sum(c[s]["loss_interaction"] for c in same)}
            row[s]["singles_plus_pairs"] = row[s]["sum_singles"] + row[s]["sum_pairwise"]
            row[s]["loss_singles_plus_pairs"] = row[s]["loss_sum_singles"] + row[s]["loss_sum_pairwise"]
        second_order.append(row)
        print(f"all at {f}: " + " | ".join(
            f"{s} measured {row[s]['measured']:.2f}, singles {row[s]['sum_singles']:.2f}, "
            f"+ pairs {row[s]['singles_plus_pairs']:.2f}; loss +{row[s]['loss_measured']:.3f}, "
            f"singles +{row[s]['loss_sum_singles']:.3f}, + pairs +{row[s]['loss_singles_plus_pairs']:.3f}" for s in SPLITS),
            flush=True)

    pearson = lambda k: torch.corrcoef(torch.tensor([[c["calib"][k], c["val"][k]] for c in cells]).T)[0, 1].item()
    r = {k: pearson(k) for k in ("interaction", "loss_interaction")}
    Path(out).write_text(json.dumps(
        {"fractions": FRACS, "calib_val_pearson": r, "cells": cells, "second_order": second_order,
         "seconds": time.time() - t0}, indent=1))
    if plots:
        plot_grid(cells, "assets/cifar_grid.png")
        plot_noise(cells, "assets/cifar_grid_noise.png")
    print(f"calib vs val pearson {r}; done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
