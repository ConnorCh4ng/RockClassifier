import numpy as np
from PIL import Image, ImageOps

from rockclass.data.transforms import CropBottom


def k_edges(N, n_bins):
    return np.logspace(np.log10(2 / N), np.log10(0.5), n_bins + 1)


def k_centers(N, n_bins):
    e = k_edges(N, n_bins)
    return np.sqrt(e[:-1] * e[1:])


def power_spectrum(gray, n_bins=24):
    N = gray.shape[0]
    assert gray.shape == (N, N)
    x = (gray - gray.mean()) * np.outer(np.hanning(N), np.hanning(N))
    P2 = np.abs(np.fft.fft2(x)) ** 2
    k1 = np.fft.fftfreq(N)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    k = np.hypot(kx, ky).ravel()
    idx = np.digitize(k, k_edges(N, n_bins)) - 1
    ok = (idx >= 0) & (idx < n_bins)
    counts = np.bincount(idx[ok], minlength=n_bins)
    assert (counts > 0).all(), "empty k bin: use fewer bins or larger N"
    Pk = np.bincount(idx[ok], weights=P2.ravel()[ok], minlength=n_bins) / counts
    return k_centers(N, n_bins), Pk


def pk_features(path, size, n_bins, crop_bottom_frac=0.15):
    """log P(k) normalized by total power, after removing the scale bar and center-cropping."""
    with Image.open(path) as im:
        g = CropBottom(crop_bottom_frac)(im.convert("L"))
        g = ImageOps.fit(g, (size, size), method=Image.LANCZOS)
    _, Pk = power_spectrum(np.asarray(g, dtype=np.float64) / 255, n_bins)
    return np.log(Pk / Pk.sum())