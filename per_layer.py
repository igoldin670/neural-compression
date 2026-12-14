"""Choose a rank for each layer, and compare against giving every layer the same rank.

1. Profile (calibration set): compress one layer at a time, record the accuracy drop.
2. Predict any combination as the sum of its single-layer drops (the interaction
   test found this holds when each drop is small).
3. For a parameter budget, search every combination that fits and keep the one
   with the smallest predicted drop.
4. Budgets are the exact sizes of the uniform models (same rank for layers 1 and 2),
   so both methods compete at equal size. Compared on validation, which the selector
   never sees; the test set is used once, at the end.

Usage: python per_layer.py  (needs model.pt)  ->  results/per_layer.json, assets/per_layer.png
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from compress import compress, count_params, saves_space
from interaction import correct
from mnist import DEVICE, SEED, load_splits, make_mlp, seed_everything

LAYERS = [0, 2, 4]                       # Sequential indices of the three Linear layers
CANDIDATES = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192]
UNIFORM_RANKS = [8, 16, 24, 32, 48, 64]  # the baseline: same rank for layers 1 and 2
FULL = None                              # "leave this layer uncompressed"


def layer_params(layer, r):
    out_f, in_f = layer.weight.shape
    return in_f * out_f + out_f if r is FULL else r * (in_f + out_f) + out_f


def options(layer):
    out_f, in_f = layer.weight.shape
    return [FULL] + [r for r in CANDIDATES if r <= min(in_f, out_f) and saves_space(in_f, out_f, r)]


def select(drops, params, budget):
    """drops/params: one dict per layer, {rank: value}. Returns (ranks, predicted_drop, n_params).

    Exhaustive search. Ties on predicted drop go to the smaller model.
    """
    best = None
    for combo in itertools.product(*[d.keys() for d in drops]):
        n = sum(p[r] for p, r in zip(params, combo))
        if n > budget:
            continue
        key = (sum(d[r] for d, r in zip(drops, combo)), n)
        if best is None or key < best[0]:
            best = (key, combo)
    (pred, n), combo = best
    return list(combo), pred, n


def acc(c):
    return c.float().mean().item() * 100


def paired_ci(a, b, n=1000, seed=SEED):
    """95% bootstrap interval for accuracy(a) - accuracy(b), resampling the same images."""
    g = torch.Generator(device=a.device).manual_seed(seed)
    idx = torch.randint(len(a), (n, len(a)), generator=g, device=a.device)
    d = (a[idx].float().mean(1) - b[idx].float().mean(1)) * 100
    return d.quantile(0.025).item(), d.quantile(0.975).item()


def build(model, ranks):
    return compress(model, {i: r for i, r in zip(LAYERS, ranks) if r is not FULL})


def plot(rows, path):
    """Validation accuracy difference (per-layer minus uniform) at each budget, with its 95% interval."""
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.axhline(0, color="#666666", lw=1)
    for k, r in enumerate(rows):
        lo, hi = r["val_diff_ci95"]
        ax.plot([k, k], [lo, hi], color="#f47230", lw=2)
        ax.plot(k, r["val_diff"], "o", ms=8, color="#f47230")
        saved = 1 - r["selected"]["params"] / r["budget"]
        note = f"{r['selected']['ranks']}" + (f"\n{saved:.0%} smaller" if saved >= 0.005 else "")
        ax.annotate(note.replace("None", "full"), (k, hi), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=8, color="#191919")
    ax.set_xticks(range(len(rows)), [f"r={r['uniform_rank']}\n{r['budget']/1000:.1f}k" for r in rows])
    ax.set_xlabel("budget = size of the uniform model (rank for layers 1 and 2, parameters)")
    ax.set_ylabel("per-layer − uniform (val points)")
    ax.set_title("Per-layer selection vs uniform rank, same budget (95% intervals)", loc="left", fontsize=11)
    ax.set_ylim(-1.2, 2.6)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    seed_everything()
    data = load_splits()
    model = make_mlp().to(DEVICE)
    model.load_state_dict(torch.load("model.pt"))
    xc, yc = data["calib"]
    base_c = acc(correct(model, xc, yc))

    # 1. Profile each layer alone on calibration.
    drops, params = [], []
    for i in LAYERS:
        opts = options(model[i])
        drops.append({r: 0.0 if r is FULL else base_c - acc(correct(compress(model, {i: r}), xc, yc))
                      for r in opts})
        params.append({r: layer_params(model[i], r) for r in opts})
        print(f"layer {i}: " + "  ".join(f"r{r}:{d:+.2f}" for r, d in drops[-1].items() if r is not FULL))

    # 2-4. Select at each uniform budget, compare on calibration (prediction check) and validation.
    xv, yv = data["val"]
    rows = []
    for u in UNIFORM_RANKS:
        uni_ranks = [u, u, FULL]
        uni = build(model, uni_ranks)
        budget = count_params(uni)
        sel_ranks, pred, n = select(drops, params, budget)
        sel = build(model, sel_ranks)
        assert count_params(sel) == n <= budget
        cu, cs = correct(uni, xv, yv), correct(sel, xv, yv)
        lo, hi = paired_ci(cs, cu)
        row = {
            "uniform_rank": u, "budget": budget,
            "uniform": {"ranks": uni_ranks, "params": budget, "val_acc": acc(cu)},
            "selected": {"ranks": sel_ranks, "params": n, "val_acc": acc(cs),
                         "predicted_calib_drop": pred,
                         "actual_calib_drop": base_c - acc(correct(sel, xc, yc))},
            "val_diff": acc(cs) - acc(cu), "val_diff_ci95": [lo, hi],
        }
        rows.append(row)
        print(f"budget {budget:6d} (uniform r={u:2d}): uniform {row['uniform']['val_acc']:.2f}  "
              f"selected {sel_ranks} {n} params {row['selected']['val_acc']:.2f}  "
              f"diff {row['val_diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
              f"calib drop predicted {pred:.2f} actual {row['selected']['actual_calib_drop']:.2f}")

    # Final: test set, once, for every model compared above. No decisions are made after this.
    xt, yt = data["test"]
    test = {"original": acc(correct(model, xt, yt))}
    for row in rows:
        u = row["uniform_rank"]
        test[f"uniform r={u}"] = acc(correct(build(model, row["uniform"]["ranks"]), xt, yt))
        test[f"selected @ r={u} budget"] = acc(correct(build(model, row["selected"]["ranks"]), xt, yt))
    for k, v in test.items():
        print(f"test  {k:26s} {v:.2f}")

    Path("results/per_layer.json").write_text(json.dumps(
        {"profile_calib": [{str(r): d for r, d in dl.items()} for dl in drops],
         "rows": rows, "test_acc": test}, indent=2))
    plot(rows, "assets/per_layer.png")


if __name__ == "__main__":
    main()
