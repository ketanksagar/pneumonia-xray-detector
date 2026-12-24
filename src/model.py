"""Model construction, checkpoint loading and Grad-CAM."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def load_checkpoint(path, device="cpu"):
    """Return (model, threshold)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["threshold"]


def grad_cam(model, x):
    """Return (P(pneumonia), heatmap in [0,1]) for a 1x3xHxW tensor."""
    saved = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: saved.update(act=o))
    try:
        with torch.enable_grad():
            logits = model(x.requires_grad_(True))
            grads = torch.autograd.grad(logits[0, 1], saved["act"])[0]
    finally:
        hook.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * saved["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    prob = logits.softmax(dim=1)[0, 1].item()
    return prob, cam.detach().cpu().numpy()
