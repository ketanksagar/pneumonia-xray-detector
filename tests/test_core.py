from pathlib import Path

import torch

from src.data import patient_id, split_by_patient
from src.metrics import compute_metrics, pick_threshold
from src.model import build_model, grad_cam


def test_patient_id():
    assert patient_id(Path("person12_bacteria_34.jpeg")) == "person12"
    assert patient_id(Path("IM-0115-0001.jpeg")) == "IM-0115"
    assert patient_id(Path("NORMAL2-IM-0115-0001.jpeg")) == "N2-IM-0115"


def test_split_has_no_patient_overlap():
    items = [(Path(f"person{i}_bacteria_{j}.jpeg"), i % 2) for i in range(60) for j in range(2)]
    train, val = split_by_patient(items)
    assert not {patient_id(p) for p, _ in train} & {patient_id(p) for p, _ in val}


def test_threshold_reaches_target_sensitivity():
    y = [1] * 20 + [0] * 5
    probs = [i / 20 for i in range(1, 21)] + [0.01] * 5
    t = pick_threshold(y, probs, 0.95)
    assert compute_metrics(y, probs, t)["sensitivity"] >= 0.95


def test_grad_cam_shape_and_range():
    model = build_model(pretrained=False).eval()
    prob, cam = grad_cam(model, torch.randn(1, 3, 224, 224))
    assert 0 <= prob <= 1
    assert cam.shape == (224, 224)
    assert cam.min() >= 0 and cam.max() <= 1
