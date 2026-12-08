"""ResNet-50 (ImageNet pretrained) with a new 1-logit head for REAL(0)/FAKE(1)."""
from pathlib import Path

import torch
import torch.nn as nn


def build_resnet50(weights: str = "IMAGENET1K_V2") -> nn.Module:
    """weights: 'IMAGENET1K_V2' (default), 'IMAGENET1K_V1', or 'none' (random init, smoke tests only)."""
    from torchvision.models import ResNet50_Weights, resnet50

    w = None if weights in (None, "none") else ResNet50_Weights[weights]
    model = resnet50(weights=w)
    model.fc = nn.Linear(model.fc.in_features, 1)  # 2048 -> 1 logit, sigmoid gives P(FAKE)
    return model


def save_checkpoint(path: Path, model: nn.Module, meta: dict, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "meta": meta, **extra}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device="cpu"):
    """Returns (model in eval mode on device, meta dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_resnet50("none")
    model.load_state_dict(ckpt["model"])
    model.to(device).to(memory_format=torch.channels_last).eval()
    return model, ckpt["meta"]
