"""Config-driven training of the patch CNN, with image- and section-level validation.

Entry point: run(cfg) with a dict loaded from configs/train/*.yaml (see scripts/train_cnn.py).
Each run writes runs/<run_name>/: config.yaml (resolved, with git commit), metrics.csv,
best.pt, val_sections.csv, TensorBoard logs; and appends one summary row to results/runs.csv.
"""
import copy
import csv
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from rockclass.aggregate import aggregate_predictions
from rockclass.data.patches import (EvalPatchDataset, TrainPatchDataset, collate_eval,
                                    collate_train, patch_std, processed_path)
from rockclass.models import SmallCNN, count_params
from rockclass.utils import load_config, seed_worker, set_seed


# ----------------------------------------------------------------------------- config helpers
def set_by_path(cfg, dotted, value):
    """set_by_path(cfg, "train.lr", 3e-4) sets cfg["train"]["lr"]."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_value(text):
    """Parse a value like YAML does, but also read '3e-4' as a number (YAML itself keeps it a string)."""
    v = yaml.safe_load(text) if isinstance(text, str) else text
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _coerce(d):
    """Recursively turn numeric-looking strings (e.g. lr: 1e-3 in a YAML file) into numbers."""
    if isinstance(d, dict):
        return {k: _coerce(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_coerce(v) for v in d]
    return parse_value(d) if isinstance(d, str) else d


def load_run_config(path, overrides=()):
    """Load a YAML run config and apply 'a.b=value' overrides."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for o in overrides:
        k, v = o.split("=", 1)
        set_by_path(cfg, k, parse_value(v))
    return _coerce(cfg)


def git_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "unknown", None
    return commit, dirty


# ----------------------------------------------------------------------------- data
def load_tables(cfg, data_cfg):
    split = pd.read_csv(cfg["data"]["split_csv"])
    proc = pd.read_csv("notes/processed.csv")
    df = split[~split["excluded"]].merge(proc, on="relpath", how="inner")
    if cfg["data"]["modality"] != "all":
        df = df[df["modality"] == cfg["data"]["modality"]]
    size = cfg["data"]["patch_size"]
    too_small = (df[["proc_width", "proc_height"]].min(axis=1) < size)
    info = {"images_too_small": int(too_small.sum())}
    df = df[~too_small]
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    lost = sorted(set(split.loc[split.split == "val", "section_id"]) - set(val["section_id"]))
    info["val_sections_lost"] = len(lost)
    return train, val, info


def patch_mean_std(train, processed_dir, size, thresh, n=300, seed=0):
    """Per-channel mean/std from one random non-empty patch of up to n training images."""
    rng = np.random.default_rng(seed)
    rows = train.sample(min(n, len(train)), random_state=seed)
    vals = []
    from PIL import Image
    for rel in rows["relpath"]:
        with Image.open(processed_path(processed_dir, rel)) as im:
            img = im.convert("RGB")
        for _ in range(10):
            x = int(rng.integers(0, img.width - size + 1))
            y = int(rng.integers(0, img.height - size + 1))
            p = img.crop((x, y, x + size, y + size))
            if patch_std(p) >= thresh:
                break
        vals.append(np.asarray(p, dtype=np.float32).reshape(-1, 3) / 255)
    v = np.concatenate(vals)
    return v.mean(0).tolist(), v.std(0).tolist()


def make_loaders(cfg, data_cfg, train, val, mean, std, seed):
    d, a, t = cfg["data"], cfg["aug"], cfg["train"]
    pdir = data_cfg["scale"]["processed_dir"]
    train_ds = TrainPatchDataset(train, pdir, d["patch_size"], d["train_patches_per_image"],
                                 d["empty_std_thresh"], a["mode"], mean, std,
                                 brightness=a["brightness"], contrast=a["contrast"])
    val_ds = EvalPatchDataset(val, pdir, d["patch_size"], d["eval_stride"], d["empty_std_thresh"],
                              mean, std)
    images_per_batch = max(1, t["batch_size"] // d["train_patches_per_image"])
    g = torch.Generator().manual_seed(seed)
    common = dict(num_workers=d["num_workers"], worker_init_fn=seed_worker,
                  persistent_workers=d["num_workers"] > 0)
    if t["imbalance"] == "sampler":
        counts = np.bincount(train["label"], minlength=3)
        w = 1.0 / counts[train["label"].to_numpy()]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(train),
                                        replacement=True, generator=g)
        train_dl = DataLoader(train_ds, batch_size=images_per_batch, sampler=sampler,
                              collate_fn=collate_train, generator=g, **common)
    else:
        train_dl = DataLoader(train_ds, batch_size=images_per_batch, shuffle=True,
                              collate_fn=collate_train, generator=g, **common)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_eval, **common)
    return train_dl, val_dl, val_ds


# ----------------------------------------------------------------------------- training pieces
def lr_lambda_factory(schedule, total_steps, warmup_steps, step_every=None, gamma=0.1):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "cosine":
            p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
        if schedule == "step":
            return gamma ** ((step - warmup_steps) // step_every)
        return 1.0
    return f


def train_one_epoch(model, dl, opt, sched, loss_fn, device, use_amp, scaler):
    model.train()
    tot_loss, tot_correct, n = 0.0, 0, 0
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        sched.step()
        tot_loss += loss.item() * len(y)
        tot_correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, tot_correct / n


@torch.no_grad()
def predict(model, dl, device, use_amp):
    model.eval()
    logps, ys, idxs = [], [], []
    for x, y, idx in dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True))
        logps.append(F.log_softmax(logits.float(), dim=1).cpu())
        ys.append(y)
        idxs.append(idx)
    return torch.cat(logps).numpy(), torch.cat(ys).numpy(), torch.cat(idxs).numpy()


def evaluate_levels(logp, y, img_idx, val_df):
    """Patch-, image- and section-level metrics (sections: mean log-prob over all their patches)."""
    patch_nll = float(-logp[np.arange(len(y)), y].mean())
    out = {"patch_nll": patch_nll, "patch_acc": float((logp.argmax(1) == y).mean()),
           "patch_bal_acc": float(balanced_accuracy_score(y, logp.argmax(1)))}
    img = aggregate_predictions(logp, y, img_idx)
    out["image_bal_acc"] = float(balanced_accuracy_score(img["label"], img["pred"]))
    sec_keys = val_df["section_id"].to_numpy()[img_idx]
    sec = aggregate_predictions(logp, y, sec_keys)
    out["section_bal_acc"] = float(balanced_accuracy_score(sec["label"], sec["pred"]))
    out["section_acc"] = float((sec["label"] == sec["pred"]).mean())
    return out, sec


# ----------------------------------------------------------------------------- main entry
def run(cfg):
    cfg = copy.deepcopy(cfg)
    data_cfg = load_config(cfg["data"].get("data_config", "configs/data.yaml"))
    seed, t = cfg["seed"], cfg["train"]
    set_seed(seed, deterministic=t.get("deterministic", True))

    device = torch.device("cuda" if (t["device"] == "auto" and torch.cuda.is_available())
                          else ("cpu" if t["device"] == "auto" else t["device"]))
    use_amp = bool(t["amp"]) and device.type == "cuda"
    if t["amp"] and not use_amp:
        print("note: amp requested but no CUDA GPU; running in full precision")

    run_dir = Path("runs") / cfg["run_name"]
    if run_dir.exists():
        run_dir = Path("runs") / f"{cfg['run_name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    commit, dirty = git_info()
    if dirty:
        print("WARNING: uncommitted changes to tracked files; this run is not exactly "
              "reproducible from its commit. Commit first for runs you will report.")

    train_df, val_df, info = load_tables(cfg, data_cfg)
    mean, std = patch_mean_std(train_df, data_cfg["scale"]["processed_dir"], cfg["data"]["patch_size"],
                               cfg["data"]["empty_std_thresh"], seed=seed)
    train_dl, val_dl, val_ds = make_loaders(cfg, data_cfg, train_df, val_df, mean, std, seed)
    info.update({"train_images": len(train_df), "val_images": len(val_df),
                 "train_sections": int(train_df["section_id"].nunique()),
                 "val_sections": int(val_df["section_id"].nunique()),
                 "val_patches_dropped_empty": val_ds.n_dropped,
                 "val_images_fallback_patch": val_ds.n_fallback})

    model = SmallCNN(widths=tuple(cfg["model"]["widths"]), dropout=cfg["model"]["dropout"]).to(device)
    n_params = count_params(model)
    if t["imbalance"] == "weights":
        counts = np.bincount(train_df["label"], minlength=3).astype(float)
        w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=w)
    else:
        loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(
        t["schedule"], t["epochs"] * steps_per_epoch, t["warmup_epochs"] * steps_per_epoch,
        step_every=t.get("step_every_epochs", 10) * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    resolved = {**cfg, "resolved": {"git_commit": commit, "git_dirty": dirty, "device": str(device),
                                    "amp_used": use_amp, "torch": str(torch.__version__),
                                    "python": platform.python_version(), "n_params": n_params,
                                    "norm_mean": mean, "norm_std": std, "data": info}}
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, allow_unicode=True, sort_keys=False)
    print(f"run {run_dir} | device {device} | amp {use_amp} | params {n_params:,} | {json.dumps(info)}")

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(run_dir / "tb")
    except Exception:
        tb = None

    best_key, best_epoch, bad_epochs, history = None, -1, 0, []
    for epoch in range(1, t["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_dl, opt, sched, loss_fn, device, use_amp, scaler)
        logp, y, idx = predict(model, val_dl, device, use_amp)
        m, _ = evaluate_levels(logp, y, idx, val_df)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": tr_loss,
               "train_patch_acc": tr_acc, **{f"val_{k}": v for k, v in m.items()},
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if tb:
            for k, v in row.items():
                if k != "epoch":
                    tb.add_scalar(k, v, epoch)
        key = (m["section_bal_acc"], -m["patch_nll"])          # ties broken by lower val loss
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch, bad_epochs = key, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": resolved}, run_dir / "best.pt")
        else:
            bad_epochs += 1
        print(f"epoch {epoch:3d} | lr {row['lr']:.2e} | train loss {tr_loss:.3f} | "
              f"val nll {m['patch_nll']:.3f} | img bal acc {m['image_bal_acc']:.3f} | "
              f"sec bal acc {m['section_bal_acc']:.3f}{' *' if improved else ''} | {row['seconds']}s")
        pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False)
        if bad_epochs >= t["patience"]:
            print(f"early stopping: no improvement for {t['patience']} epochs")
            break

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    logp, y, idx = predict(model, val_dl, device, use_amp)
    final, sec = evaluate_levels(logp, y, idx, val_df)
    sec.to_csv(run_dir / "val_sections.csv")
    if tb:
        tb.close()

    summary = {"run_dir": str(run_dir), "git_commit": commit[:10], "git_dirty": dirty,
               "best_epoch": best_epoch, "epochs_run": len(history), "n_params": n_params,
               "modality": cfg["data"]["modality"], "patch_size": cfg["data"]["patch_size"],
               "aug": cfg["aug"]["mode"], "lr": t["lr"], "weight_decay": t["weight_decay"],
               "dropout": cfg["model"]["dropout"], "schedule": t["schedule"], "amp": use_amp,
               "imbalance": t["imbalance"], "seed": seed,
               **{f"val_{k}": round(v, 4) for k, v in final.items()}}
    results = Path("results/runs.csv")
    results.parent.mkdir(exist_ok=True)
    write_header = not results.exists()
    with open(results, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if write_header:
            w.writeheader()
        w.writerow(summary)
    print(f"best epoch {best_epoch}: val section bal acc {final['section_bal_acc']:.3f}, "
          f"image bal acc {final['image_bal_acc']:.3f} -> appended to {results}")
    return summary
