import argparse, yaml
from rockclass.utils import set_seed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    print(cfg)  # later: build data, model, run training

if __name__ == "__main__":
    main()