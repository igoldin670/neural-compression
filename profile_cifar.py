"""Per-layer profiles for ResNet-20: compress one block conv at a time, then check additivity.

Every model gets batch-norm recalibration on augmented calibration images. Drops are measured
against the recalibrated original, so the only difference is the compression.
Profiles are measured on calibration (they feed into choosing settings) and repeated on
validation as a noise check. The test set is not used.

Usage: python profile_cifar.py  (needs resnet20.pt)
       ->  results/profile_cifar.json, assets/cifar_profile.png, assets/cifar_additivity.png
"""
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
from mnist import DEVICE, seed_everything
from sweep_cifar import CONVS, FRACTIONS, ranks_for


@torch.no_grad()
def evaluate(model, x, y, batch=1000):
    """(accuracy %, mean cross-entropy loss) in one pass."""
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), batch):
        out = model(x[i:i + batch])
        correct += (out.argmax(1) == y[i:i + batch]).sum().item()
        loss += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
    return correct / len(x) * 100, loss / len(x)


def scores(model, data):
    (ac, lc), (av, lv) = evaluate(model, *data["calib"]), evaluate(model, *data["val"])
    return {"calib_acc": ac, "calib_loss": lc, "val_acc": av, "val_loss": lv}


def drops(s, base):
    return {"calib_acc_drop": base["calib_acc"] - s["calib_acc"], "calib_loss_up": s["calib_loss"] - base["calib_loss"],
            "val_acc_drop": base["val_acc"] - s["val_acc"], "val_loss_up": s["val_loss"] - base["val_loss"]}


def plot_profile(rows, path):
    grid = torch.tensor([[r["calib_acc_drop"] for r in rows if r["layer"] == name] for name in CONVS])
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#84b9f3", "#2370cd", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7, 7.5), dpi=150)
    im = ax.imshow(grid, cmap=cmap, vmin=0, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j].item()
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 * grid.max().item() else "#191919")
    ax.set_xticks(range(len(FRACTIONS)), [f"{f:.3g}" for f in FRACTIONS])
    ax.set_yticks(range(len(CONVS)), [n.replace("blocks.", "block ").replace(".conv", " conv") for n in CONVS], fontsize=8)
    for y in (5.5, 11.5):  # stage boundaries: 16, 32, 64 channels
        ax.axhline(y, color="#191919", lw=1)
    ax.set_xlabel("fraction of the layer's rank kept")
    ax.set_title("Calibration accuracy drop (points), one conv compressed at a time", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6, label="accuracy drop (points)")
    fig.tight_layout()
    fig.savefig(path)


def plot_additivity(uniform, base_calib_acc, path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ceiling = base_calib_acc - 10  # accuracy can't fall below chance (10% for 10 classes)
    ax.axhline(ceiling, color="#666666", lw=1, ls=":")
    ax.text(0.75, ceiling + 2, f"largest possible drop ({ceiling:.1f}: down to chance)", ha="right", fontsize=8, color="#666666")
    xs = [u["fraction"] for u in uniform]
    ax.plot(xs, [u["calib_acc_drop"] for u in uniform], "-o", lw=2, ms=7, color="#257de0", label="measured (all 18 together)")
    ax.plot(xs, [u["sum_of_single_drops"] for u in uniform], "-o", lw=2, ms=7, color="#f47230",
            label="predicted (sum of 18 single-layer drops)")
    ax.set_xlabel("fraction of every conv's rank kept")
    ax.set_ylabel("calibration accuracy drop (points)")
    ax.set_title("Do single-layer losses add up? ResNet-20, with batch-norm recalibration", loc="left", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(path)


def main(ckpt="resnet20.pt", out="results/profile_cifar.json", plots=True):
    t0 = time.time()
    seed_everything()
    data = load_splits()
    calib_aug = augment(data["calib"][0])  # same fixed copy as sweep_cifar.py (same seed, same order)
    model = ResNet20().to(DEVICE)
    model.load_state_dict(torch.load(ckpt))
    base = scores(recalibrate_bn(compress(model, {}), calib_aug), data)
    print("recalibrated original:", {k: round(v, 4) for k, v in base.items()}, flush=True)

    rows = []
    for name in CONVS:
        W = model.get_submodule(name).weight
        energy = torch.linalg.svdvals(W.reshape(len(W), -1)).pow(2)
        for f in FRACTIONS:
            r = round(f * len(W))
            s = scores(recalibrate_bn(compress(model, {name: r}), calib_aug), data)
            rows.append({"layer": name, "fraction": f, "rank": r,
                         "energy_dropped": (energy[r:].sum() / energy.sum()).item(), **s, **drops(s, base)})
        print(f"{name:16s} calib acc drop " + "  ".join(f"{r['calib_acc_drop']:5.2f}" for r in rows[-len(FRACTIONS):]), flush=True)

    uniform = []
    for f in FRACTIONS:
        s = scores(recalibrate_bn(compress(model, ranks_for(model, f)), calib_aug), data)
        single = [r for r in rows if r["fraction"] == f]
        uniform.append({"fraction": f, **s, **drops(s, base),
                        "sum_of_single_drops": sum(r["calib_acc_drop"] for r in single),
                        "sum_of_single_val_drops": sum(r["val_acc_drop"] for r in single),
                        "sum_of_single_loss_ups": sum(r["calib_loss_up"] for r in single)})
        u = uniform[-1]
        print(f"all at {f:.3g}: calib drop {u['calib_acc_drop']:.2f}  sum of singles {u['sum_of_single_drops']:.2f}  |  "
              f"val drop {u['val_acc_drop']:.2f}  sum {u['sum_of_single_val_drops']:.2f}  |  "
              f"calib loss +{u['calib_loss_up']:.3f}  sum +{u['sum_of_single_loss_ups']:.3f}", flush=True)

    Path(out).write_text(json.dumps(
        {"baseline_recalibrated": base, "single": rows, "uniform": uniform, "seconds": time.time() - t0}, indent=2))
    if plots:
        plot_profile(rows, "assets/cifar_profile.png")
        plot_additivity(uniform, base["calib_acc"], "assets/cifar_additivity.png")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
