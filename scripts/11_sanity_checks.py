"""Sanity checks before real training: parameter count, initial loss ~ ln(3), overfit one batch.

Usage (from the repo root):
    python scripts/11_sanity_checks.py --config configs/train/cnn_base.yaml

Passes if the initial loss is within 0.3 of ln(3) and one fixed batch can be driven to a loss
below 0.05. If the second check fails, the model/loss/labels have a bug: fix it before training.
"""
import argparse
import math

import torch
import torch.nn.functional as F

from rockclass.models import SmallCNN, count_params
from rockclass.train import load_run_config, load_tables, make_loaders, patch_mean_std
from rockclass.utils import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32, help="patches in the overfit batch (lower if out of memory)")
    args = ap.parse_args()
    cfg = load_run_config(args.config, ["aug.mode=none", "data.num_workers=0"])
    data_cfg = load_config(cfg["data"].get("data_config", "configs/data.yaml"))
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, _ = load_tables(cfg, data_cfg)
    mean, std = patch_mean_std(train, data_cfg["scale"]["processed_dir"], cfg["data"]["patch_size"],
                               cfg["data"]["empty_std_thresh"], n=50)
    train_dl, _, _ = make_loaders(cfg, data_cfg, train, val.head(4), mean, std, cfg["seed"])
    x, y = next(iter(train_dl))
    x, y = x[:args.batch].to(device), y[:args.batch].to(device)
    print(f"batch: {tuple(x.shape)} {x.dtype}, labels {torch.bincount(y, minlength=3).tolist()}")

    model = SmallCNN(widths=tuple(cfg["model"]["widths"]), dropout=0.0).to(device)
    print(f"parameters: {count_params(model):,}")
    model.eval()
    with torch.no_grad():
        loss0 = F.cross_entropy(model(x), y).item()
    ok0 = abs(loss0 - math.log(3)) < 0.3
    print(f"initial loss {loss0:.3f} vs ln(3) = {math.log(3):.3f}: {'OK' if ok0 else 'CHECK'}")

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"  overfit step {step}: loss {loss.item():.4f}")
    ok1 = loss.item() < 0.05
    print(f"overfit one batch: final loss {loss.item():.4f}: {'OK' if ok1 else 'FAILED'}")
    if not (ok0 and ok1):
        raise SystemExit("sanity checks did not pass")


if __name__ == "__main__":
    main()
