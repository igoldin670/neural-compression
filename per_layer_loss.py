"""Per-layer selection, version 2: profile each layer by cross-entropy loss instead of accuracy.

Accuracy only moves when an image flips between right and wrong, so small
compression effects are buried in noise (see per_layer.py). Loss moves with every
change in the model's confidence, so the profile should be smoother and the search
less likely to chase lucky measurements.

Same budgets and search as per_layer.py. Compared on validation only: the test set
was already used once for selection results, so it is not touched here.

Usage: python per_layer_loss.py  (needs model.pt and results/per_layer.json)
       ->  results/per_layer_loss.json, assets/per_layer_loss.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from compress import compress, count_params
from interaction import correct
from mnist import DEVICE, load_splits, make_mlp, seed_everything
from per_layer import FULL, LAYERS, UNIFORM_RANKS, acc, build, layer_params, options, paired_ci, select


@torch.no_grad()
def mean_loss(model, x, y):
    model.eval()
    return F.cross_entropy(model(x), y).item()


def loss_profile(model, x, y):
    """One dict per layer: {rank: loss increase when only that layer is compressed}."""
    base = mean_loss(model, x, y)
    return [{r: 0.0 if r is FULL else mean_loss(compress(model, {i: r}), x, y) - base
             for r in options(model[i])} for i in LAYERS]


def plot(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.axhline(0, color="#666666", lw=1)
    for key, label, color, dx in [("acc_sel", "accuracy-profiled", "#257de0", -0.12),
                                  ("loss_sel", "loss-profiled", "#f47230", 0.12)]:
        for k, r in enumerate(rows):
            lo, hi = r[key]["diff_vs_uniform_ci95"]
            ax.plot([k + dx, k + dx], [lo, hi], color=color, lw=2)
            ax.plot(k + dx, r[key]["diff_vs_uniform"], "o", ms=7, color=color,
                    label=label if k == 0 else None)
    ax.set_xticks(range(len(rows)), [f"r={r['uniform_rank']}\n{r['budget']/1000:.1f}k" for r in rows])
    ax.set_xlabel("budget = size of the uniform model (rank for layers 1 and 2, parameters)")
    ax.set_ylabel("selector − uniform (val points)")
    ax.set_title("Two selectors vs uniform rank, same budget (95% intervals)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)


def main():
    seed_everything()
    data = load_splits()
    model = make_mlp().to(DEVICE)
    model.load_state_dict(torch.load("model.pt"))
    xc, yc = data["calib"]
    xv, yv = data["val"]
    base_loss_c = mean_loss(model, xc, yc)

    profile = loss_profile(model, xc, yc)
    params = [{r: layer_params(model[i], r) for r in options(model[i])} for i in LAYERS]
    for i, p in zip(LAYERS, profile):
        print(f"layer {i}: " + "  ".join(f"r{r}:{d:+.4f}" for r, d in p.items() if r is not FULL))
        ranks = sorted(r for r in p if r is not FULL)
        bumps = [(a, b) for a, b in zip(ranks, ranks[1:]) if p[b] > p[a]]
        print(f"  higher rank with higher loss (should be rare): {bumps or 'none'}")

    acc_rows = {r["uniform_rank"]: r for r in json.loads(Path("results/per_layer.json").read_text())["rows"]}
    rows = []
    for u in UNIFORM_RANKS:
        uni = build(model, [u, u, FULL])
        budget = count_params(uni)
        loss_ranks, pred, n = select(profile, params, budget)
        acc_ranks = acc_rows[u]["selected"]["ranks"]  # JSON null loads as None (= FULL)
        cu = correct(uni, xv, yv)
        row = {"uniform_rank": u, "budget": budget, "uniform_val_acc": acc(cu)}
        for key, ranks in [("acc_sel", acc_ranks), ("loss_sel", loss_ranks)]:
            m = build(model, ranks)
            cm = correct(m, xv, yv)
            row[key] = {"ranks": ranks, "params": count_params(m), "val_acc": acc(cm),
                        "diff_vs_uniform": acc(cm) - acc(cu), "diff_vs_uniform_ci95": list(paired_ci(cm, cu))}
        row["loss_sel"]["predicted_calib_loss_increase"] = pred
        row["loss_sel"]["actual_calib_loss_increase"] = mean_loss(build(model, loss_ranks), xc, yc) - base_loss_c
        rows.append(row)
        L, A = row["loss_sel"], row["acc_sel"]
        print(f"budget {budget:6d} (r={u:2d}): uniform {row['uniform_val_acc']:.2f} | "
              f"acc-sel {A['ranks']} {A['val_acc']:.2f} | loss-sel {L['ranks']} {L['params']} {L['val_acc']:.2f} "
              f"diff {L['diff_vs_uniform']:+.2f} [{L['diff_vs_uniform_ci95'][0]:+.2f}, {L['diff_vs_uniform_ci95'][1]:+.2f}] | "
              f"calib loss +{L['predicted_calib_loss_increase']:.4f} predicted, +{L['actual_calib_loss_increase']:.4f} actual")

    Path("results/per_layer_loss.json").write_text(json.dumps(
        {"base_calib_loss": base_loss_c,
         "profile_calib": [{str(r): d for r, d in p.items()} for p in profile], "rows": rows}, indent=2))
    plot(rows, "assets/per_layer_loss.png")


if __name__ == "__main__":
    main()
