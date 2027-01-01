"""Run a small grid of training runs (validation only) and print a table.

Usage (from the repo root), e.g. a learning-rate sweep with short runs:
    python scripts/sweep_cnn.py --config configs/train/cnn_base.yaml --name lr_sweep \
        --grid train.lr=1e-4,3e-4,1e-3,3e-3 --set train.epochs=15

Every combination of the --grid values is run; --set values apply to all runs.
Results are appended to results/runs.csv as usual.
"""
import argparse
import itertools

import pandas as pd

from rockclass.train import load_run_config, parse_value, run, set_by_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True, help="prefix for the run names")
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2,...")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    axes = []
    for g in args.grid:
        k, vs = g.split("=", 1)
        axes.append([(k, parse_value(v)) for v in vs.split(",")])
    rows = []
    for combo in itertools.product(*axes):
        cfg = load_run_config(args.config, args.set)
        for k, v in combo:
            set_by_path(cfg, k, v)
        cfg["run_name"] = args.name + "_" + "_".join(f"{k.split('.')[-1]}{v}" for k, v in combo)
        s = run(cfg)
        rows.append({**{k: v for k, v in combo}, "best_epoch": s["best_epoch"],
                     "val_section_bal_acc": s["val_section_bal_acc"],
                     "val_image_bal_acc": s["val_image_bal_acc"], "val_patch_nll": s["val_patch_nll"]})
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
