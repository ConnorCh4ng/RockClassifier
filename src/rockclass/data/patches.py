"""Patch datasets for the preprocessed (scale-normalized) thin-section images.

Training: each item is ONE image, returned as K random patches (one JPEG decode per image
per epoch instead of K). Evaluation: each item is one image's fixed, centered grid of patches.
Patches that are nearly uniform (mounting medium, holes, empty background) are dropped by a
standard-deviation filter. Brightness is deliberately NOT used: isotropic minerals (garnet)
and glass are legitimately black in XPL and must not be thrown away.
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


def grid_positions(w, h, size, stride):
    """Top-left corners of a fixed grid of patches, centered in the image (deterministic)."""
    if w < size or h < size:
        return []
    nx, ny = (w - size) // stride + 1, (h - size) // stride + 1
    ox = (w - (size + (nx - 1) * stride)) // 2
    oy = (h - (size + (ny - 1) * stride)) // 2
    return [(ox + i * stride, oy + j * stride) for j in range(ny) for i in range(nx)]


def patch_std(img_patch):
    """Standard deviation of the grayscale patch, scaled to 0-1."""
    return float(np.asarray(img_patch.convert("L"), dtype=np.float32).std() / 255)


def processed_path(processed_dir, relpath):
    return Path(processed_dir) / relpath


class TrainPatchDataset(Dataset):
    def __init__(self, df, processed_dir, size, k, empty_thresh, aug_mode, mean, std,
                 brightness=0.1, contrast=0.1, max_tries=10):
        self.paths = [processed_path(processed_dir, r) for r in df["relpath"]]
        self.labels = df["label"].astype(int).tolist()
        self.size, self.k, self.thresh, self.max_tries = size, k, empty_thresh, max_tries
        self.aug_mode = aug_mode
        self.rot_size = math.ceil(size * math.sqrt(2)) + 2   # crop big enough for free rotation
        self.jitter = T.ColorJitter(brightness=brightness, contrast=contrast)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.paths)

    def _random_patch(self, img):
        w, h = img.size
        geo = self.aug_mode in ("geo", "geo_photo")
        if geo and w >= self.rot_size and h >= self.rot_size:
            s = self.rot_size
            x, y = random.randint(0, w - s), random.randint(0, h - s)
            big = img.crop((x, y, x + s, y + s)).rotate(random.uniform(0, 360),
                                                        resample=Image.BILINEAR)
            o = (s - self.size) // 2
            return big.crop((o, o, o + self.size, o + self.size))
        x, y = random.randint(0, w - self.size), random.randint(0, h - self.size)
        return img.crop((x, y, x + self.size, y + self.size))

    def _augment(self, patch):
        if self.aug_mode in ("geo", "geo_photo"):
            patch = patch.rotate(90 * random.randint(0, 3))
            if random.random() < 0.5:
                patch = TF.hflip(patch)
        if self.aug_mode == "geo_photo":
            patch = self.jitter(patch)
        return patch

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        patches = []
        for _ in range(self.k):
            best, best_std = None, -1.0
            for _ in range(self.max_tries):                 # retry until a non-empty patch
                p = self._random_patch(img)
                s = patch_std(p)
                if s > best_std:
                    best, best_std = p, s
                if s >= self.thresh:
                    break
            patches.append(self.to_tensor(self._augment(best)))
        return torch.stack(patches), self.labels[i]


class EvalPatchDataset(Dataset):
    """Fixed grid per image. Positions and the empty filter are computed once, at creation."""

    def __init__(self, df, processed_dir, size, stride, empty_thresh, mean, std):
        self.paths = [processed_path(processed_dir, r) for r in df["relpath"]]
        self.labels = df["label"].astype(int).tolist()
        self.size = size
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        self.positions, self.n_dropped, self.n_fallback = [], 0, 0
        for p in self.paths:
            with Image.open(p) as im:
                img = im.convert("RGB")
            pos = grid_positions(*img.size, size, stride)
            stds = [patch_std(img.crop((x, y, x + size, y + size))) for x, y in pos]
            keep = [q for q, s in zip(pos, stds) if s >= empty_thresh]
            if not keep and pos:                             # never lose an image completely
                keep = [pos[int(np.argmax(stds))]]
                self.n_fallback += 1
            self.n_dropped += len(pos) - len(keep)
            self.positions.append(keep)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        s = self.size
        x = torch.stack([self.to_tensor(img.crop((a, b, a + s, b + s))) for a, b in self.positions[i]])
        return x, self.labels[i], i


def collate_train(batch):
    x = torch.cat([b[0] for b in batch])
    y = torch.cat([torch.full((len(b[0]),), b[1], dtype=torch.long) for b in batch])
    return x, y


def collate_eval(batch):
    x = torch.cat([b[0] for b in batch])
    y = torch.cat([torch.full((len(b[0]),), b[1], dtype=torch.long) for b in batch])
    idx = torch.cat([torch.full((len(b[0]),), b[2], dtype=torch.long) for b in batch])
    return x, y, idx
