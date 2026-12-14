"""Train the baseline MLP. Keeps the epoch with the best validation accuracy.

Usage: python train.py  ->  writes model.pt and results/train.json
"""
import json
import time
from pathlib import Path

import torch
from torch import nn

from mnist import DEVICE, SEED, accuracy, load_splits, make_mlp, seed_everything

EPOCHS, BATCH, LR = 15, 128, 1e-3


def main(seed=SEED, out="model.pt", log_path="results/train.json", data=None):
    """seed changes initial weights and shuffling only; the data split stays fixed."""
    seed_everything(seed)
    data = data or load_splits()
    x, y = data["train"]
    model = make_mlp().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    log, best_acc, best_state = [], -1.0, None
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x), device=DEVICE)
        for i in range(0, len(x), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        val_acc = accuracy(model, *data["val"])
        log.append({"epoch": epoch, "val_acc": val_acc})
        print(f"epoch {epoch:2d}  val acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, out)
    best_epoch = max(log, key=lambda r: r["val_acc"])["epoch"]
    print(f"kept epoch {best_epoch}, val acc {best_acc:.4f}, {time.time() - t0:.1f}s")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(json.dumps(
        {"seed": seed, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "best_epoch": best_epoch,
         "best_val_acc": best_acc, "log": log}, indent=2))


if __name__ == "__main__":
    main()
