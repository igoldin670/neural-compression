"""First compression sweep on ResNet-20 (CIFAR-10): SVD on all 18 block convs, and quantization.

SVD keeps the same fraction of each conv's maximum rank (its output channels), because the
layers are 16, 32 and 64 channels wide and one fixed rank would mean different things.
No fine-tuning. Each model is also scored after batch-norm recalibration on the calibration set,
augmented the way training images were (recalibrating on plain images cost the original model 0.8 points).
Validation only; the test set is not used.

Usage: python sweep_cifar.py  (needs resnet20.pt)  ->  results/sweep_cifar.json, assets/cifar_sweep.png
"""
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cifar import ResNet20, augment, load_splits, recalibrate_bn
from compress import compress, count_params, saves_space
from mnist import DEVICE, accuracy, seed_everything
from quantize import quantize
from sweep import cpu_us_per_image, file_bytes, gpu_ms_per_batch

CONVS = [f"blocks.{b}.conv{c}" for b in range(9) for c in (1, 2)]
FRACTIONS = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75]
BITS = [8, 6, 4, 3, 2]


def ranks_for(model, fraction):
    ranks = {}
    for name in CONVS:
        out_c, in_c, k, _ = model.get_submodule(name).weight.shape
        r = round(fraction * out_c)
        assert saves_space(in_c * k * k, out_c, r), f"{name}: rank {r} saves nothing"
        ranks[name] = r
    return ranks


def measure(name, model, data, **extra):
    x_val, y_val = data["val"]
    row = {"name": name, **extra, "val_acc": accuracy(model, x_val, y_val, batch=1000),
           "params": count_params(model), "file_kb": file_bytes(model) / 1024,
           "gpu_ms_1000": gpu_ms_per_batch(model, x_val[:1000]), "cpu_us_1": cpu_us_per_image(model, x_val)}
    row["val_acc_recal"] = accuracy(recalibrate_bn(copy.deepcopy(model), data["calib_aug"]), x_val, y_val, batch=1000)
    print(f"{name:18s} val {row['val_acc']:.4f}  recal {row['val_acc_recal']:.4f}  params {row['params']:7d}  file {row['file_kb']:7.1f} KB  "
          f"gpu {row['gpu_ms_1000']:.2f} ms/1000  cpu {row['cpu_us_1']:.0f} us/img", flush=True)
    return row


def plot(rows, path):
    base = rows[0]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.axhline(base["val_acc"] * 100, color="#666666", lw=1, ls="--")
    ax.plot(base["file_kb"], base["val_acc"] * 100, "o", ms=7, color="#666666")
    ax.annotate(f"original {base['val_acc']:.2%}", (base["file_kb"], base["val_acc"] * 100),
                textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9, color="#666666")
    svd = [r for r in rows if r.get("kind") == "svd"]
    packed = [r for r in rows if r.get("kind") == "quant" and 8 % r["bits"] == 0]
    unpacked = [r for r in rows if r.get("kind") == "quant" and 8 % r["bits"] != 0]
    ax.plot([r["file_kb"] for r in svd], [r["val_acc"] * 100 for r in svd], "-o", lw=2, ms=6, color="#257de0",
            label="SVD (fraction of rank kept)")
    ax.plot([r["file_kb"] for r in packed], [r["val_acc"] * 100 for r in packed], "-o", lw=2, ms=6, color="#f47230",
            label="quantization (bits)")
    ax.plot([r["file_kb"] for r in unpacked], [r["val_acc"] * 100 for r in unpacked], "o", ms=7, mfc="white",
            mec="#f47230", mew=2, label="3 and 6 bits (not packed: int8-sized file)")
    ax.plot([r["file_kb"] for r in svd], [r["val_acc_recal"] * 100 for r in svd], "-o", lw=2, ms=6, color="#00b894",
            label="SVD + batch-norm recalibration")
    ax.plot([r["file_kb"] for r in packed], [r["val_acc_recal"] * 100 for r in packed], "-o", lw=2, ms=6,
            color="#f2a600", label="quantization + batch-norm recalibration")
    for r in svd + packed + unpacked:
        tag = f"{r['fraction']:.3g}" if r["kind"] == "svd" else f"int{r['bits']}"
        left = r.get("bits") == 6  # int6 sits on top of int8
        ax.annotate(tag, (r["file_kb"], r["val_acc"] * 100), textcoords="offset points",
                    xytext=(-8 if left else 6, -12), ha="right" if left else "left", fontsize=8, color="#191919")
    ax.set_xlabel("saved file size (KB, measured)")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("ResNet-20 on CIFAR-10, no fine-tuning", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main():
    seed_everything()
    data = load_splits()
    data["calib_aug"] = augment(data["calib"][0])  # one fixed augmented copy, shared by every model
    model = ResNet20().to(DEVICE)
    model.load_state_dict(torch.load("resnet20.pt"))

    rows = [measure("original", model, data)]
    for f in FRACTIONS:
        rows.append(measure(f"svd {f:.3g} of rank", compress(model, ranks_for(model, f)), data, kind="svd", fraction=f))
    for b in BITS:
        rows.append(measure(f"int{b}", quantize(model, b), data, kind="quant", bits=b))

    Path("results/sweep_cifar.json").write_text(json.dumps({"convs_svd": CONVS, "rows": rows}, indent=2))
    plot(rows, "assets/cifar_sweep.png")


if __name__ == "__main__":
    main()
