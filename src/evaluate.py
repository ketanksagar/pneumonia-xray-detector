"""Test-set report: python -m src.evaluate --data data/chest_xray"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix
from torch.utils.data import DataLoader

from .data import CLASSES, XrayDataset, list_images
from .metrics import compute_metrics
from .model import load_checkpoint
from .train import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chest_xray")
    ap.add_argument("--model", default="models/model.pt")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, threshold = load_checkpoint(args.model, device)
    items = list_images([Path(args.data, "test")])
    if not items:
        raise SystemExit(f"No test images found under {args.data}. See README.")
    ys, probs = predict(model, DataLoader(XrayDataset(items), 32), device)

    m = compute_metrics(ys, probs, threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))

    RocCurveDisplay.from_predictions(ys, probs)
    plt.savefig(out / "roc_curve.png", dpi=150, bbox_inches="tight")
    cm = confusion_matrix(ys, [int(p >= threshold) for p in probs], labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot()
    plt.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
