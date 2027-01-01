from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class ThinSectionDataset(Dataset):
    def __init__(self, split_csv, raw_dir, split, transform=None):
        df = pd.read_csv(split_csv)
        df = df[(df["split"] == split) & (~df["excluded"])].reset_index(drop=True)
        self.paths = [Path(raw_dir) / p for p in df["relpath"]]
        self.labels = df["label"].astype(int).tolist()
        self.groups = df["group"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]