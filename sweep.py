"""Compress layers 1 and 2 to the same rank, for several ranks, and measure each version.

Usage: python sweep.py  (needs model.pt from train.py)
Writes results/sweep.json and assets/rank_sweep.png.

Ranks are compared on validation only. The test set is used once, at the end,
for the original model and the one rank chosen on validation.
"""
import copy
import io
import json
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from compress import compress, count_params
from mnist import DEVICE, accuracy, load_splits, make_mlp, seed_everything

RANKS = [8, 16, 32, 64, 96, 120]
LAYERS = [0, 2]        # indices of the first two Linear layers in the Sequential
MAX_VAL_DROP = 0.005   # pick the smallest model within 0.5 points of the original


def file_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


@torch.inference_mode()
def gpu_ms_per_batch(model, x, warmup=10, iters=100):
    model.eval()
    for _ in range(warmup):
        model(x)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        model(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.inference_mode()
def cpu_us_per_image(model, x, warmup=200, iters=3000):
    model = copy.deepcopy(model).cpu().eval()  # copy: .cpu() moves in place
    x = x[:1].cpu()
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e6


def measure(name, rank, model, data):
    x_val, _ = data["val"]
    row = {
        "name": name, "rank": rank,
        "val_acc": accuracy(model, *data["val"]),
        "params": count_params(model),
        "file_kb": file_bytes(model) / 1024,
        "gpu_ms_5000": gpu_ms_per_batch(model, x_val),
        "cpu_us_1": cpu_us_per_image(model, x_val),
    }
    print(f"{name:10s} val {row['val_acc']:.4f}  params {row['params']:7d}  "
          f"file {row['file_kb']:7.1f} KB  gpu {row['gpu_ms_5000']:.3f} ms/5000  "
          f"cpu {row['cpu_us_1']:.1f} us/img")
    return row


def plot(rows, path):
    base, comp = rows[0], rows[1:]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.axhline(base["val_acc"] * 100, color="#666666", lw=1, ls="--")
    ax.annotate(f"original {base['val_acc']:.2%}", (base["params"], base["val_acc"] * 100),
                textcoords="offset points", xytext=(0, -18), ha="center", color="#666666", fontsize=9)
    ax.plot([r["params"] for r in comp], [r["val_acc"] * 100 for r in comp],
            color="#257de0", lw=2, marker="o", ms=7)
    for r in comp:
        ax.annotate(f"r={r['rank']}", (r["params"], r["val_acc"] * 100),
                    textcoords="offset points", xytext=(6, -16), ha="left",
                    fontsize=9, color="#191919")
    ax.plot([base["params"]], [base["val_acc"] * 100], marker="o", ms=7, color="#666666")
    ax.set_ylim(bottom=50)
    ax.set_xlabel("parameters")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Same rank for layers 1 and 2: accuracy vs size", loc="left", fontsize=11)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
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

    rows = [measure("original", None, model, data)]
    for r in RANKS:
        rows.append(measure(f"rank {r}", r, compress(model, {i: r for i in LAYERS}).to(DEVICE), data))

    ok = [row for row in rows[1:] if row["val_acc"] >= rows[0]["val_acc"] - MAX_VAL_DROP]
    chosen = min(ok, key=lambda row: row["params"]) if ok else None

    # The only place the test set is touched.
    test = {"original": accuracy(model, *data["test"])}
    if chosen:
        test[chosen["name"]] = accuracy(compress(model, {i: chosen["rank"] for i in LAYERS}).to(DEVICE), *data["test"])
    print("chosen on validation:", chosen["name"] if chosen else "none")
    print("test accuracy:", {k: round(v, 4) for k, v in test.items()})

    Path("results").mkdir(exist_ok=True)
    Path("results/sweep.json").write_text(json.dumps(
        {"layers_compressed": LAYERS, "max_val_drop": MAX_VAL_DROP,
         "gpu": torch.cuda.get_device_name(0), "cpu_threads": torch.get_num_threads(),
         "rows": rows, "chosen": chosen["name"] if chosen else None, "test_acc": test}, indent=2))
    plot(rows, "assets/rank_sweep.png")


if __name__ == "__main__":
    main()
