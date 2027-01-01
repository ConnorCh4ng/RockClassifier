import torch
import torchvision.transforms as T


class RandomRot90:
    def __call__(self, x):
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(1, 2))


def stats_transform(size):
    return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])


def build_transforms(size, mean, std):
    train = T.Compose([
        T.Resize(size),
        T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(1, 1), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(), RandomRot90(), T.Normalize(mean, std)])
    eval_ = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])
    return train, eval_

class CropBottom:
    """Remove the burned-in scale bar by cutting off the bottom strip of the image."""
    def __init__(self, frac=0.15):
        self.frac = frac

    def __call__(self, img):
        w, h = img.size
        return img.crop((0, 0, w, int(round(h * (1 - self.frac)))))