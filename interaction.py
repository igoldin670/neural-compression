"""Does compressing two layers together cost more than the two separate costs added up?

For ranks (r1, r2) on layers 1 and 2:
    drop(m)     = accuracy(original) - accuracy(m)
    interaction = drop(both) - drop(layer 1 only) - drop(layer 2 only)
Positive: the layers hurt each other (worse than additive). Negative: less than additive.

Measured on the calibration set, then repeated on validation as a check.
The test set is not used here.

Usage: python interaction.py  (needs model.pt)  ->  results/interaction.json, assets/interaction.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from compress import compress
from mnist import DEVICE, SEED, load_splits, make_mlp, seed_everything

RANKS = [8, 16, 24, 32, 48, 64, 96]
L1, L2 = 0, 2          # Sequential indices of the first two Linear layers
BOOTSTRAP = 1000


@torch.no_grad()
def correct(model, x, y):
    """Per-image True/False, so every model is scored on the same images (a paired comparison)."""
    model.eval()
    return model(x).argmax(1) == y


def interaction(base, only1, only2, both):
    """Interaction in percentage points. Inputs are per-image correctness (bool tensors)."""
    acc = lambda c: c.float().mean(-1) * 100
    return (acc(base) - acc(both)) - (acc(base) - acc(only1)) - (acc(base) - acc(only2))


def bootstrap_ci(base, only1, only2, both, n=BOOTSTRAP, seed=SEED):
    """95% interval: resample the images with replacement, recompute, take the 2.5/97.5 percentiles."""
    g = torch.Generator(device=base.device).manual_seed(seed)
    idx = torch.randint(len(base), (n, len(base)), generator=g, device=base.device)
    vals = interaction(base[idx], only1[idx], only2[idx], both[idx])
    return vals.quantile(0.025).item(), vals.quantile(0.975).item()


def run(model, x, y):
    base = correct(model, x, y)
    alone = {(i, r): correct(compress(model, {i: r}), x, y) for i in (L1, L2) for r in RANKS}
    cells = []
    for r1 in RANKS:
        for r2 in RANKS:
            c1, c2 = alone[(L1, r1)], alone[(L2, r2)]
            cb = correct(compress(model, {L1: r1, L2: r2}), x, y)
            lo, hi = bootstrap_ci(base, c1, c2, cb)
            cells.append({
                "r1": r1, "r2": r2,
                "drop1": (base.float().mean() - c1.float().mean()).item() * 100,
                "drop2": (base.float().mean() - c2.float().mean()).item() * 100,
                "drop_both": (base.float().mean() - cb.float().mean()).item() * 100,
                "interaction": interaction(base, c1, c2, cb).item(),
                "ci95": [lo, hi],
            })
    return cells


def plot(results, path):
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    lim = max(abs(c["interaction"]) for cells in results.values() for c in cells)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    for ax, (split, cells) in zip(axes, results.items()):
        grid = torch.tensor([c["interaction"] for c in cells]).view(len(RANKS), len(RANKS))
        im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, origin="lower")
        for k, c in enumerate(cells):
            i, j = divmod(k, len(RANKS))
            sig = c["ci95"][0] > 0 or c["ci95"][1] < 0
            ax.text(j, i, f"{c['interaction']:+.1f}", ha="center", va="center", fontsize=8,
                    color="#191919", fontweight="bold" if sig else "normal", alpha=1 if sig else 0.55)
        ax.set_xticks(range(len(RANKS)), RANKS)
        ax.set_yticks(range(len(RANKS)), RANKS)
        ax.set_xlabel("layer 2 rank")
        ax.set_ylabel("layer 1 rank")
        ax.set_title(f"{split} set", loc="left", fontsize=11)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8)
    cbar.set_label("interaction (points): red = worse than additive")
    fig.suptitle("drop(both) − drop(layer 1) − drop(layer 2).  Bold: 95% interval excludes 0",
                 x=0.06, ha="left", fontsize=11)
    fig.savefig(path, bbox_inches="tight")


def main():
    seed_everything()
    data = load_splits()
    model = make_mlp().to(DEVICE)
    model.load_state_dict(torch.load("model.pt"))

    results = {
        "calibration": run(model, *data["calib"]),
        "validation": run(model, *data["val"]),
    }
    for split, cells in results.items():
        pos = sum(c["ci95"][0] > 0 for c in cells)
        neg = sum(c["ci95"][1] < 0 for c in cells)
        print(f"{split}: {pos} cells worse than additive, {neg} better than additive, "
              f"{len(cells) - pos - neg} not distinguishable from 0 (of {len(cells)})")
        for c in cells:
            print(f"  r1={c['r1']:3d} r2={c['r2']:3d}  drop1 {c['drop1']:6.2f}  drop2 {c['drop2']:6.2f}  "
                  f"both {c['drop_both']:6.2f}  interaction {c['interaction']:+6.2f}  "
                  f"[{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]")

    Path("results/interaction.json").write_text(json.dumps(
        {"ranks": RANKS, "layers": [L1, L2], "bootstrap": BOOTSTRAP, **results}, indent=2))
    plot(results, "assets/interaction.png")


if __name__ == "__main__":
    main()
