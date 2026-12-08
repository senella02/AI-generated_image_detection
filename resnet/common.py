"""Shared paths, data access and the GPU-side input pipeline for Member B (ResNet-50).

Every script in resnet/ is run from the repo root, e.g. `python resnet/train.py ...`.
The data directory can be moved (e.g. to Google Drive on Colab) with --data-dir or the
CIFAKE_DATA environment variable.
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # lets `from preprocess import ...` work when run as a script
    sys.path.insert(0, str(ROOT))

RESNET_DIR = ROOT / "resnet"
DEFAULT_DATA = Path(os.environ.get("CIFAKE_DATA", ROOT / "data"))
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_MODELS = ROOT / "models"

CONDS = ("raw", "aug", "res", "fft")
PREP_METHOD = {"res": "residual", "fft": "fft"}  # condition name -> D's CLI method name
SPLIT_STEM = "cifake_split"
TESTSETS = {  # <testset> name used in results CSVs -> npz file stem in data/
    "clean": "cifake_split",
    "jpeg_q90": "test_jpeg_q90",
    "jpeg_q70": "test_jpeg_q70",
    "jpeg_q50": "test_jpeg_q50",
    "blur_s0.5": "test_blur_s0.5",
    "blur_s1.0": "test_blur_s1.0",
    "blur_s1.5": "test_blur_s1.5",
    "othergen_a": "test_othergen_a",
    "othergen_b": "test_othergen_b",
}

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- data
def npz_path(cond: str, stem: str, data_dir=DEFAULT_DATA) -> Path:
    """raw/aug read the original file; res/fft read D's cache in data/prep/."""
    data_dir = Path(data_dir)
    if cond in PREP_METHOD:
        return data_dir / "prep" / f"{PREP_METHOD[cond]}__{stem}.npz"
    return data_dir / f"{stem}.npz"


def _load(path: Path, keys):
    if not path.exists():
        hint = " Run `python resnet/prepare_prep.py` first." if "prep" in path.parts else ""
        raise FileNotFoundError(f"{path} not found.{hint}")
    with np.load(path, allow_pickle=False) as d:  # only the requested members are decompressed
        return {k: d[k] for k in keys}


def _check_images(X, name):
    if X.dtype != np.uint8 or X.ndim != 4 or X.shape[1:] != (32, 32, 3):
        raise ValueError(f"{name}: expected uint8 (N,32,32,3), got {X.dtype} {X.shape}")


def load_split(cond: str, data_dir=DEFAULT_DATA, keys=("X_train", "y_train", "X_val", "y_val", "subset20k_idx")):
    out = _load(npz_path(cond, SPLIT_STEM, data_dir), keys)
    for k, v in out.items():
        if k.startswith("y"):
            out[k] = v.astype(np.int64)
        elif k.startswith("X"):
            _check_images(v, k)
    return out


def load_testset(cond: str, testset: str, data_dir=DEFAULT_DATA):
    """Returns (X uint8 (N,32,32,3), y int64). Row order = idx in the results CSV."""
    d = _load(npz_path(cond, TESTSETS[testset], data_dir), ("X_test", "y_test"))
    X, y = d["X_test"], d["y_test"].astype(np.int64)  # othergen stores y as uint8
    _check_images(X, f"{testset}/{cond}")
    if len(X) != len(y):
        raise ValueError(f"{testset}/{cond}: X and y lengths differ")
    return X, y


def load_labels(testset: str, data_dir=DEFAULT_DATA) -> np.ndarray:
    return _load(npz_path("raw", TESTSETS[testset], data_dir), ("y_test",))["y_test"].astype(np.int64)


# --------------------------------------------------------------------------- model input
def gpu_preprocess(x_uint8: torch.Tensor, size: int = INPUT_SIZE) -> torch.Tensor:
    """(B,32,32,3) uint8 on any device -> (B,3,224,224) float, bicubic upsample + ImageNet norm.

    Agreed protocol (plan section 3.4): 32x32 -> bicubic 224x224 -> ImageNet mean/std.
    Bicubic can overshoot, so values are clamped to [0,1] before normalising (same as PIL on uint8).
    """
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def denormalize(x: torch.Tensor) -> np.ndarray:
    """(1,3,H,W) normalised tensor -> (H,W,3) float in [0,1] for display."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)[0].permute(1, 2, 0).detach().cpu().numpy()


@torch.no_grad()
def infer_logits(model, X, device, batch_size: int = 512, amp: bool | None = None) -> np.ndarray:
    """Logits (float32 numpy) for uint8 images X, in order."""
    amp = (device.type == "cuda") if amp is None else amp
    model.eval()
    X = torch.as_tensor(X)
    out = []
    for i in range(0, len(X), batch_size):
        xb = gpu_preprocess(X[i:i + batch_size].to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out.append(model(xb).float().squeeze(1).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- metrics / utils
def sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))


def bce_from_logits(z, y) -> float:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def quick_metrics(z, y) -> dict:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    acc = float(np.mean((np.asarray(z) >= 0).astype(int) == y))
    auc = float(roc_auc_score(y, z)) if len(np.unique(y)) == 2 else float("nan")
    return {"loss": bce_from_logits(z, y), "acc": acc, "auc": auc}


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def env_info() -> dict:
    import PIL
    import torchvision
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float))
    tmp.replace(path)
