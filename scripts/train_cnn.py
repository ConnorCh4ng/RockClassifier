"""Train the patch CNN from a config file.

Usage (from the repo root):
    python scripts/train_cnn.py --config configs/train/cnn_base.yaml
    python scripts/train_cnn.py --config configs/train/cnn_base.yaml --set train.lr=3e-4 --set run_name=lr3e-4

Outputs go to runs/<run_name>/ and a summary row is appended to results/runs.csv.
View curves with:  tensorboard --logdir runs
"""
import argparse

from rockclass.train import load_run_config, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. train.lr=3e-4 (repeatable)")
    args = ap.parse_args()
    run(load_run_config(args.config, args.set))


if __name__ == "__main__":          # required on Windows: DataLoader workers re-import this file
    main()
