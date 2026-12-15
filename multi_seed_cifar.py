"""Rerun the ResNet-20 profiles and pair grid for 5 training seeds: which findings hold beyond one model?

Only the training seed changes (initial weights, shuffle order). The data split and the augmented
calibration copy are fixed, so every model is scored on the same images. Seed 0 reuses the
existing resnet20.pt and its results. Calibration and validation only: the test set is not touched.
Resumable: anything already saved is skipped, so rerunning after a crash continues where it stopped.

Usage: python multi_seed_cifar.py  (~2.2 h on an RTX 3060)
       ->  models/resnet20_seed*.pt, results/seeds_cifar/*.json, assets/cifar_seeds.png
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import grid_cifar
import profile_cifar
import train_cifar
from cifar import load_splits

SEEDS = [0, 1, 2, 3, 4]
OUT = Path("results/seeds_cifar")


def paths(seed):
    """(checkpoint, train log, profile results, grid results)."""
    if seed == 0:
        return "resnet20.pt", "results/train_cifar.json", "results/profile_cifar.json", "results/grid_cifar.json"
    return (f"models/resnet20_seed{seed}.pt", *(str(OUT / f"{k}_seed{seed}.json") for k in ("train", "profile", "grid")))


def run_missing():
    Path("models").mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    data = None
    for seed in SEEDS:
        ckpt, train_log, prof, grid = paths(seed)
        if not Path(ckpt).exists():
            data = data or load_splits()
            print(f"--- training seed {seed}", flush=True)
            train_cifar.main(seed=seed, out=ckpt, log_path=train_log, data=data)
        if not Path(prof).exists():
            print(f"--- profiles, seed {seed}", flush=True)
            profile_cifar.main(ckpt, prof, plots=False)
        if not Path(grid).exists():
            print(f"--- pair grid, seed {seed}", flush=True)
            grid_cifar.main(ckpt, grid, plots=False)


def pearson(a, b):
    return torch.corrcoef(torch.tensor([a, b]))[0, 1].item()


def summarize(seeds=SEEDS):
    load = lambda f: json.loads(Path(f).read_text())
    runs = {s: [load(f) for f in paths(s)[1:]] for s in seeds}
    keys = lambda cells: [(c["a"], c["b"], c["frac_a"], c["frac_b"]) for c in cells]
    assert all(keys(runs[s][2]["cells"]) == keys(runs[seeds[0]][2]["cells"]) for s in seeds)  # same cell order

    per_seed = {}
    for s, (train, prof, grid) in runs.items():
        cells = grid["cells"]
        both = lambda test: sum(test(c["calib"]["ci95"]) and test(c["val"]["ci95"]) for c in cells)
        top = sorted(cells, key=lambda c: -c["calib"]["loss_interaction"])[:5]
        per_seed[s] = {
            "final_val_acc": train["final_val_acc"],
            "recalibrated_val_acc": prof["baseline_recalibrated"]["val_acc"],
            "sig_worse_both_splits": both(lambda ci: ci[0] > 0),
            "sig_better_both_splits": both(lambda ci: ci[1] < 0),
            "calib_val_pearson": grid["calib_val_pearson"],
            "second_order": grid["second_order"],
            "top_loss_cells": [{k: c[k] for k in ("a", "b", "frac_a", "frac_b")} | {"loss_interaction": c["calib"]["loss_interaction"]}
                               for c in top],
        }
    pairs = list(itertools.combinations(seeds, 2))
    profile_vec = {s: [r["calib_loss_up"] for r in runs[s][1]["single"]] for s in seeds}
    grid_vec = {s: [c["calib"]["loss_interaction"] for c in runs[s][2]["cells"]] for s in seeds}
    across = {
        "profile_loss_pearson": {f"{a}-{b}": pearson(profile_vec[a], profile_vec[b]) for a, b in pairs},
        "grid_loss_interaction_pearson": {f"{a}-{b}": pearson(grid_vec[a], grid_vec[b]) for a, b in pairs},
    }
    return {"seeds": seeds, "per_seed": per_seed, "across_seeds": across}


def plot(summary, path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    fracs = [r["fraction"] for r in summary["per_seed"][summary["seeds"][0]]["second_order"]]
    for k, (key, color, label) in enumerate([("loss_sum_singles", "#257de0", "sum of single-layer losses"),
                                             ("loss_singles_plus_pairs", "#f47230", "singles + pairwise interactions")]):
        for i, f in enumerate(fracs):
            ratios = [run["second_order"][i]["calib"][key] / run["second_order"][i]["calib"]["loss_measured"]
                      for run in summary["per_seed"].values()]
            ax.scatter([i + (k - 0.5) * 0.18] * len(ratios), ratios, s=40, color=color,
                       label=label if i == 0 else None, edgecolors="white", linewidths=1)
    ax.axhline(1, color="#666666", lw=1, ls="--")
    ax.text(-0.3, 1.03, "perfect prediction", fontsize=8, color="#666666")
    ax.set_xticks(range(len(fracs)), [f"{f:.3g}" for f in fracs])
    ax.set_xlabel("fraction of every conv's rank kept")
    ax.set_ylabel("predicted / measured loss increase")
    ax.set_title(f"Do pairs explain compounding? {len(summary['seeds'])} trained ResNet-20s, calibration set",
                 loc="left", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)


def main():
    run_missing()
    summary = summarize()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary, "assets/cifar_seeds.png")
    for s, r in summary["per_seed"].items():
        closure = " ".join(f"{x['fraction']}: {x['calib']['loss_singles_plus_pairs'] / x['calib']['loss_measured']:.2f}"
                           for x in r["second_order"])
        print(f"seed {s}: val {r['recalibrated_val_acc']:.2f}%  sig worse/better {r['sig_worse_both_splits']}/"
              f"{r['sig_better_both_splits']}  (singles+pairs)/measured {closure}  top {r['top_loss_cells'][0]}")
    for k, v in summary["across_seeds"].items():
        print(k, f"mean {sum(v.values()) / len(v):.3f}", {p: round(x, 3) for p, x in v.items()})


if __name__ == "__main__":
    main()
