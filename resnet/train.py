"""Fine-tune ResNet-50 for one preprocessing condition (plan v4, protocol section 3.4).

Protocol: 32x32 -> bicubic 224 -> ImageNet norm; 1-logit head, BCEWithLogits, AdamW, all layers
trained; <= 5 epochs, keep the best-val-loss checkpoint, early stopping on val loss.

  raw : original images                       aug : original + RandomJpegBlur (train only)
  res : D's residual images (data/prep/)      fft : D's FFT images (data/prep/)

Examples (repo root):
  python resnet/train.py --cond raw --lr 1e-4 --train-set full
  python resnet/train.py --cond aug --lr 1e-4 --train-set sub20k --resume
  # CPU smoke test:
  python resnet/train.py --cond raw --lr 1e-4 --weights none --limit-train 256 --limit-val 128 \
      --epochs 1 --batch-size 32 --num-workers 0 --no-save

Outputs: models/<run>.pt (best val loss), models/<run>_last.pt (resume state, deleted when done),
         resnet/logs/<run>.json (config, per-epoch history, env info).
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONDS, DEFAULT_DATA, DEFAULT_MODELS, RESNET_DIR, env_info, gpu_preprocess,  # noqa: E402
                    infer_logits, load_split, pick_device, quick_metrics, set_seed, write_json)
from model import build_resnet50, save_checkpoint  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cond", required=True, choices=CONDS)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, default=5, help="max epochs (protocol: <= 5)")
    p.add_argument("--patience", type=int, default=2, help="early stopping patience on val loss")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-set", choices=["full", "sub20k"], default="full",
                   help="full = all 90k X_train; sub20k = X_train[subset20k_idx]")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--weights", default="IMAGENET1K_V2", help="IMAGENET1K_V2 | IMAGENET1K_V1 | none")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (aug only)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    p.add_argument("--log-dir", type=Path, default=RESNET_DIR / "logs")
    p.add_argument("--run-name", default=None, help="default: resnet50_<cond>_<train-set>_s<seed>")
    p.add_argument("--no-save", action="store_true", help="do not write checkpoints (LR sweep)")
    p.add_argument("--resume", action="store_true", help="continue from <run>_last.pt, skip if already done")
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--limit-train", type=int, default=None, help="random N train images (smoke tests)")
    p.add_argument("--limit-val", type=int, default=None, help="random N val images (smoke tests)")
    p.add_argument("--max-steps", type=int, default=None, help="max steps per epoch (smoke tests)")
    return p


class AugDataset(Dataset):
    """uint8 images -> RandomJpegBlur (Member D) -> uint8 tensor; resize/normalize happens on GPU."""

    def __init__(self, X, y):
        from preprocess import RandomJpegBlur
        self.X, self.y, self.aug = X, y, RandomJpegBlur()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.from_numpy(self.aug(self.X[i])), torch.tensor(float(self.y[i]))


def seed_worker(_worker_id):
    s = torch.initial_seed() % 2 ** 32  # differs per worker and per epoch (derived from the loader generator)
    random.seed(s)
    np.random.seed(s)


def epoch_batches(args, X, y, Xt, yt, epoch, device):
    """Yields (uint8 images on device, float labels on device). Shuffle order depends only on (seed, epoch)."""
    seed = args.seed * 1000 + epoch
    g = torch.Generator().manual_seed(seed)
    if args.cond == "aug":
        random.seed(seed)  # used directly when num_workers == 0
        loader = DataLoader(AugDataset(X, y), batch_size=args.batch_size, shuffle=True, drop_last=True,
                            generator=g, num_workers=args.num_workers, worker_init_fn=seed_worker,
                            pin_memory=device.type == "cuda")
        for xb, yb in loader:
            yield xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
    else:
        perm = torch.randperm(len(Xt), generator=g).to(Xt.device)
        for i in range(0, len(perm) - args.batch_size + 1, args.batch_size):  # drop_last
            idx = perm[i:i + args.batch_size]
            yield Xt[idx], yt[idx]


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def run(args) -> dict:
    device = pick_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    run_name = args.run_name or f"resnet50_{args.cond}_{args.train_set}_s{args.seed}"
    best_path = args.models_dir / f"{run_name}.pt"
    last_path = args.models_dir / f"{run_name}_last.pt"
    log_path = args.log_dir / f"{run_name}.json"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["run_name"] = run_name

    if args.resume and log_path.exists() and not last_path.exists():
        import json
        log = json.loads(log_path.read_text())
        if log.get("status") == "done" and (args.no_save or best_path.exists()):
            print(f"[{run_name}] already done, skipping (best val loss {log['best']['val_loss']:.4f})")
            return log["best"] | {"run_name": run_name, "ckpt": str(best_path), "skipped": True}

    set_seed(args.seed)
    # ---------------- data
    t0 = time.time()
    d = load_split(args.cond, args.data_dir)
    X, y = d["X_train"], d["y_train"]
    if args.train_set == "sub20k":
        X, y = X[d["subset20k_idx"]], y[d["subset20k_idx"]]
    Xv, yv = d["X_val"], d["y_val"]
    rng = np.random.default_rng(args.seed)
    if args.limit_train:
        keep = np.sort(rng.permutation(len(X))[:args.limit_train])
        X, y = X[keep], y[keep]
    if args.limit_val:
        keep = np.sort(rng.permutation(len(Xv))[:args.limit_val])
        Xv, yv = Xv[keep], yv[keep]
    del d
    if len(X) < args.batch_size:
        raise ValueError("training set smaller than one batch")
    Xt = yt = None
    if args.cond != "aug":  # whole uint8 train set lives on the device (90k images = 276 MB)
        Xt = torch.from_numpy(np.ascontiguousarray(X)).to(device)
        yt = torch.from_numpy(y.astype(np.float32)).to(device)
    print(f"[{run_name}] train {len(X)} (REAL {int((y == 0).sum())}/FAKE {int((y == 1).sum())}), "
          f"val {len(Xv)}, device {device}, amp {amp}, data load {time.time() - t0:.0f}s", flush=True)

    # ---------------- model / optim
    model = build_resnet50(args.weights).to(device).to(memory_format=torch.channels_last)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(X) // args.batch_size
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_per_epoch * args.epochs)
    scaler = make_scaler(amp)

    start_epoch, history, best, bad_epochs = 0, [], {"val_loss": math.inf}, 0
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, history, best, bad_epochs = st["epoch"] + 1, st["history"], st["best"], st["bad_epochs"]
        print(f"[{run_name}] resumed after epoch {st['epoch'] + 1}", flush=True)

    meta = {"cond": args.cond, "lr": args.lr, "seed": args.seed, "train_set": args.train_set,
            "weights": args.weights, "n_train": len(X), "run_name": run_name}
    log = {"status": "running", "config": config, "env": env_info(), "history": history, "best": best}

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        for step, (xb, yb) in enumerate(epoch_batches(args, X, y, Xt, yt, epoch, device)):
            if step >= steps_per_epoch:
                break
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(gpu_preprocess(xb)).squeeze(1)
            loss = criterion(logits.float(), yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            seen += len(xb)
            loss_sum += loss.item() * len(xb)
            if step % 100 == 0:
                print(f"  epoch {epoch + 1} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        train_time = time.time() - t0
        val = quick_metrics(infer_logits(model, Xv, device, amp=amp), yv)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / max(seen, 1), "val_loss": val["loss"],
               "val_acc": val["acc"], "val_auc": val["auc"], "lr_end": scheduler.get_last_lr()[0],
               "train_sec": train_time, "img_per_sec": seen / max(train_time, 1e-9)}
        history.append(row)
        improved = val["loss"] < best["val_loss"]
        if improved:
            best, bad_epochs = dict(row), 0
            if not args.no_save:
                save_checkpoint(best_path, model, meta | {"epoch": epoch + 1, "val": val})
        else:
            bad_epochs += 1
        print(f"[{run_name}] epoch {epoch + 1}/{args.epochs} train_loss {row['train_loss']:.4f} "
              f"val_loss {val['loss']:.4f} val_acc {val['acc']:.4f} val_auc {val['auc']:.4f} "
              f"({row['img_per_sec']:.0f} img/s){' *best*' if improved else ''}", flush=True)
        log.update(history=history, best=best)
        write_json(log_path, log)
        stop = bad_epochs >= args.patience
        if not args.no_save and epoch + 1 < args.epochs and not stop:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                        "history": history, "best": best, "bad_epochs": bad_epochs}, last_path)
        if stop:
            print(f"[{run_name}] early stopping (no val-loss improvement for {args.patience} epochs)")
            break

    log["status"] = "done"
    write_json(log_path, log)
    last_path.unlink(missing_ok=True)
    print(f"[{run_name}] done. best epoch {best['epoch']} val_loss {best['val_loss']:.4f} "
          f"val_acc {best['val_acc']:.4f} -> {best_path if not args.no_save else '(not saved)'}")
    return best | {"run_name": run_name, "ckpt": str(best_path)}


if __name__ == "__main__":
    run(build_parser().parse_args())
