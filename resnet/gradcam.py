"""Grad-CAM figures for the examples chosen by select_examples.py (runs fine on CPU).

The target is the logit for the *predicted* class (logit if P(FAKE) >= 0.5, else -logit), so the map
shows the evidence the model used for its decision. Maps from layer4 (7x7) and layer3 (14x14).
At 224x224 one layer4 cell covers about 4.6 pixels of the original 32x32 image, so maps are coarse.

  python resnet/gradcam.py --ckpt models/resnet50_raw_full_s42.pt
  python resnet/gradcam.py --ckpt models/resnet50_raw_full_s42.pt --all-candidates
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, RESNET_DIR, denormalize, gpu_preprocess, load_testset, pick_device  # noqa: E402
from model import load_checkpoint  # noqa: E402

LABEL = {0: "REAL", 1: "FAKE"}


class GradCAM:
    def __init__(self, model, layer_names=("layer4", "layer3")):
        self.model, self.acts, self.grads = model, {}, {}
        for name in layer_names:
            getattr(model, name).register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(_module, _inp, out):
            self.acts[name] = out
            out.register_hook(lambda g: self.grads.__setitem__(name, g))
        return fn

    def __call__(self, x):
        self.model.eval()
        with torch.enable_grad():
            logit = self.model(x)[0, 0]
            p = torch.sigmoid(logit).item()
            target = logit if p >= 0.5 else -logit
            self.model.zero_grad(set_to_none=True)
            target.backward()
        cams = {}
        for name, a in self.acts.items():
            w = self.grads[name].mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cams[name] = (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
        return p, cams


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--examples", type=Path, default=RESNET_DIR / "analysis" / "examples.json")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out-dir", type=Path, default=RESNET_DIR / "analysis")
    p.add_argument("--all-candidates", action="store_true", help="draw every candidate, not only the selected one")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = json.loads(args.examples.read_text())
    device = pick_device(args.device)
    model, meta = load_checkpoint(args.ckpt, device)
    cond, ts = meta["cond"], ex["testset"]
    if ex["dl_exp"] != f"resnet50_{cond}":
        print(f"WARNING: examples were chosen with {ex['dl_exp']} but this checkpoint is resnet50_{cond}")
    X_raw, y = load_testset("raw", ts, args.data_dir)
    X_in = X_raw if cond in ("raw", "aug") else load_testset(cond, ts, args.data_dir)[0]
    cam = GradCAM(model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for pool, info in ex["pools"].items():
        rows = info["candidates"] if args.all_candidates else [info["selected"]] if info["selected"] else []
        for r in rows:
            i = r["idx"]
            x = gpu_preprocess(torch.from_numpy(X_in[i:i + 1]).to(device))
            prob, cams = cam(x)
            shown = denormalize(x)
            panels = [("original 32×32", X_raw[i], None),
                      (f"model input ({cond}, 224×224)", shown, None),
                      ("Grad-CAM layer4 (7×7)", shown, cams["layer4"]),
                      ("Grad-CAM layer3 (14×14)", shown, cams["layer3"])]
            fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
            for ax, (title, img, heat) in zip(axes, panels):
                ax.imshow(img, interpolation="nearest")
                if heat is not None:
                    ax.imshow(heat, cmap="jet", alpha=0.45)
                ax.set_title(title, fontsize=9); ax.axis("off")
            pred = LABEL[int(prob >= 0.5)]
            fig.suptitle(f"{pool} | idx {i} ({ts}) | true {LABEL[int(y[i])]} | "
                         f"ResNet-50 ({cond}): P(FAKE)={prob:.3f} → {pred} | "
                         f"{ex['baseline_exp']}: P(FAKE)={r['baseline_score']:.3f} → "
                         f"{LABEL[int(r['baseline_score'] >= 0.5)]}", fontsize=9)
            fig.tight_layout()
            path = args.out_dir / f"gradcam_{pool}_idx{i}.png"
            fig.savefig(path, dpi=180); plt.close(fig)
            if abs(prob - r["dl_score"]) > 1e-3:
                print(f"  note: idx {i} P(FAKE) {prob:.4f} differs from CSV {r['dl_score']:.4f} (different checkpoint?)")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
