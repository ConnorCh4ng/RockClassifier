import yaml

from rockclass.data.dataset import ThinSectionDataset
from rockclass.data.stats import channel_stats
from rockclass.data.transforms import stats_transform
from rockclass.utils import load_config


def main():
    cfg = load_config()
    ds = ThinSectionDataset("splits/split_v1.csv", cfg["raw_dir"], "train",
                            stats_transform(cfg["image"]["fit_size"]))
    mean, std = channel_stats(ds)
    print("mean", mean, "std", std)
    with open("configs/norm_stats.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"mean": mean, "std": std}, f)


if __name__ == "__main__":      # required on Windows because DataLoader uses workers
    main()