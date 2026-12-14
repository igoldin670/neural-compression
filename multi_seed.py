"""Rerun the experiments for several training seeds, to see which findings hold beyond one model.

Only the training seed changes (initial weights, shuffle order). The data split is fixed,
so every model is scored on the same images. Calibration and validation only: the test
set is not touched. Speed and file size do not depend on the seed and are not rerun.

Usage: python multi_seed.py  ->  models/seed*.pt, results/seeds/*.json, assets/seeds.png
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import train
from compress import compress, count_params
from interaction import run as interaction_grid
from mnist import DEVICE, accuracy, load_splits, make_mlp
from per_layer import FULL, LAYERS, UNIFORM_RANKS, acc, build, layer_params, options, paired_ci, select
from per_layer_loss import loss_profile
from interaction import correct
from quantize import BITS, quantize
from sweep import RANKS as SWEEP_RANKS

SEEDS = [0, 1, 2, 3, 4]
KEY_CELLS = [(16, 8), (8, 16)]  # the largest effects in the seed-0 interaction grid


def summarize_grid(cells):
    mild = [c["interaction"] for c in cells if c["r1"] >= 32 and c["r2"] >= 16]
    by_cell = {(c["r1"], c["r2"]): c for c in cells}
    return {
        "mild_mean": statistics.mean(mild),
        "mild_positive": sum(v > 0 for v in mild), "mild_n": len(mild),
        "sig_worse": sum(c["ci95"][0] > 0 for c in cells),
        "sig_better": sum(c["ci95"][1] < 0 for c in cells),
        **{f"cell_{r1}_{r2}": by_cell[(r1, r2)]["interaction"] for r1, r2 in KEY_CELLS},
    }


def one_seed(seed, data):
    path = f"models/seed{seed}.pt"
    train.main(seed, path, f"results/seeds/train_seed{seed}.json", data)
    model = make_mlp().to(DEVICE)
    model.load_state_dict(torch.load(path))
    xc, yc = data["calib"]
    xv, yv = data["val"]

    profile = loss_profile(model, xc, yc)
    params = [{r: layer_params(model[i], r) for r in options(model[i])} for i in LAYERS]
    selector = []
    for u in UNIFORM_RANKS:
        uni = build(model, [u, u, FULL])
        ranks, _, _ = select(profile, params, count_params(uni))
        cu, cs = correct(uni, xv, yv), correct(build(model, ranks), xv, yv)
        selector.append({"uniform_rank": u, "ranks": ranks, "same_as_uniform": ranks == [u, u, FULL],
                         "val_diff": acc(cs) - acc(cu), "val_diff_ci95": list(paired_ci(cs, cu))})

    return {
        "seed": seed,
        "val_acc": accuracy(model, xv, yv),
        "svd_val_acc": {r: accuracy(compress(model, {0: r, 2: r}), xv, yv) for r in SWEEP_RANKS},
        "quant_val_acc": {b: accuracy(quantize(model, b), xv, yv) for b in BITS},
        "interaction": {"calibration": summarize_grid(interaction_grid(model, xc, yc)),
                        "validation": summarize_grid(interaction_grid(model, xv, yv))},
        "selector": selector,
    }


def spread(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "min": min(values), "max": max(values)}


def plot(results, path):
    keys = [("mild_mean", "modest ranks\n(mean of 24 cells)")] + \
           [(f"cell_{a}_{b}", f"layer 1 r={a}\nlayer 2 r={b}") for a, b in KEY_CELLS]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.axhline(0, color="#666666", lw=1)
    for split, color, dx in [("calibration", "#257de0", -0.1), ("validation", "#f47230", 0.1)]:
        for k, (key, _) in enumerate(keys):
            ys = [r["interaction"][split][key] for r in results]
            ax.plot([k + dx] * len(ys), ys, "o", ms=7, color=color, alpha=0.85,
                    label=split if k == 0 else None)
    ax.set_xticks(range(len(keys)), [label for _, label in keys])
    ax.set_ylabel("interaction (points)")
    ax.set_title(f"Interaction across {len(results)} training seeds (one dot per seed)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    data = load_splits()
    Path("models").mkdir(exist_ok=True)
    results = []
    for seed in SEEDS:
        results.append(one_seed(seed, data))
        Path(f"results/seeds/seed{seed}.json").write_text(json.dumps(results[-1], indent=2, default=str))
        if seed == 0:
            # Compare tensors, not file bytes: torch.save names the archive folder after the file.
            a, b = torch.load("models/seed0.pt"), torch.load("model.pt")
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "seed 0 no longer reproduces model.pt"
            print("check: seed 0 reproduces model.pt weights exactly")

    summary = {
        "seeds": SEEDS,
        "val_acc": spread([r["val_acc"] for r in results]),
        "svd_val_acc": {rk: spread([r["svd_val_acc"][rk] for r in results]) for rk in SWEEP_RANKS},
        "quant_val_acc": {b: spread([r["quant_val_acc"][b] for r in results]) for b in BITS},
        "interaction": {split: {k: [r["interaction"][split][k] for r in results]
                                for k in results[0]["interaction"][split]}
                        for split in ("calibration", "validation")},
        "selector_same_as_uniform": {u: sum(r["selector"][i]["same_as_uniform"] for r in results)
                                     for i, u in enumerate(UNIFORM_RANKS)},
        "selector_val_diff": {u: [r["selector"][i]["val_diff"] for r in results] for i, u in enumerate(UNIFORM_RANKS)},
        "selector_sig_better": sum(s["val_diff_ci95"][0] > 0 for r in results for s in r["selector"]),
        "selector_sig_worse": sum(s["val_diff_ci95"][1] < 0 for r in results for s in r["selector"]),
    }
    Path("results/seeds/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))
    plot(results, "assets/seeds.png")


if __name__ == "__main__":
    main()
