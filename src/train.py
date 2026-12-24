"""Train: python -m src.train --data data/chest_xray"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import XrayDataset, list_images, split_by_patient
from .metrics import compute_metrics, pick_threshold
from .model import build_model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        probs += model(x.to(device)).softmax(1)[:, 1].cpu().tolist()
        ys += y.tolist()
    return ys, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chest_xray")
    ap.add_argument("--out", default="models/model.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # The official val/ folder is tiny, so pool it with train/ and re-split.
    items = list_images([Path(args.data, "train"), Path(args.data, "val")])
    if not items:
        raise SystemExit(f"No images found under {args.data}. See README.")
    train_items, val_items = split_by_patient(items, seed=args.seed)
    print(f"device={device} train={len(train_items)} val={len(val_items)}")

    train_dl = DataLoader(XrayDataset(train_items, train=True), args.batch_size,
                          shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(XrayDataset(val_items), args.batch_size, num_workers=args.workers)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    counts = np.bincount([y for _, y in train_items], minlength=2)
    class_weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)

        ys, probs = predict(model, val_dl, device)
        threshold = pick_threshold(ys, probs)
        m = compute_metrics(ys, probs, threshold)
        print(f"epoch {epoch}: loss={total / len(train_items):.4f} "
              f"val_auc={m['roc_auc']:.4f} val_spec={m['specificity']:.3f}")
        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]
            torch.save({"state_dict": model.state_dict(), "threshold": threshold}, args.out)
            print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
