"""Train ResNet-20 on CIFAR-10. Keeps the final epoch (no picking the best epoch on validation).

Usage: python train_cifar.py  ->  resnet20.pt and results/train_cifar.json
"""
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from cifar import ResNet20, augment, load_splits
from mnist import DEVICE, SEED, accuracy, seed_everything

EPOCHS, BATCH, LR, MOMENTUM, WEIGHT_DECAY = 160, 128, 0.1, 0.9, 5e-4


def main(seed=SEED, epochs=EPOCHS, out="resnet20.pt", log_path="results/train_cifar.json", data=None):
    seed_everything(seed)
    data = data or load_splits()
    x, y = data["train"]
    model = ResNet20().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, nesterov=True)
    steps = epochs * math.ceil(len(x) / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))  # cosine to 0
    loss_fn = nn.CrossEntropyLoss()

    log, t0 = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order, total = torch.randperm(len(x), device=DEVICE), 0.0
        for i in range(0, len(x), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(augment(x[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val_acc = accuracy(model, *data["val"], batch=1000)
        log.append({"epoch": epoch, "train_loss": total / len(x), "val_acc": val_acc, "seconds": time.time() - t0})
        print(f"epoch {epoch:3d}  loss {total / len(x):.4f}  val acc {val_acc:.4f}  {time.time() - t0:.0f}s", flush=True)

    torch.save(model.state_dict(), out)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(json.dumps(
        {"seed": seed, "epochs": epochs, "batch": BATCH, "lr": LR, "momentum": MOMENTUM,
         "weight_decay": WEIGHT_DECAY, "final_val_acc": log[-1]["val_acc"], "log": log}, indent=2))


def plot(log, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    epochs = [r["epoch"] for r in log]
    a.plot(epochs, [r["val_acc"] * 100 for r in log], color="#257de0", lw=2)
    a.set_title("validation accuracy (%)", loc="left", fontsize=10)
    b.plot(epochs, [r["train_loss"] for r in log], color="#257de0", lw=2)
    b.set_title("training loss", loc="left", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("epoch")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    a.annotate(f"{log[-1]['val_acc']:.2%}", (epochs[-1], log[-1]["val_acc"] * 100), textcoords="offset points",
               xytext=(-4, -14), ha="right", fontsize=9, color="#191919")
    fig.suptitle("ResNet-20 on CIFAR-10, seed 0", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
    plot(json.loads(Path("results/train_cifar.json").read_text())["log"], "assets/cifar_training.png")
