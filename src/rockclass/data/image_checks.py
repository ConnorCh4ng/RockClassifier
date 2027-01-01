import imagehash
import numpy as np
from PIL import Image


def inspect(path):
    rec = {"ok": False, "file_bytes": path.stat().st_size}
    try:
        with Image.open(path) as im:
            rec.update(format=im.format, mode=im.mode, width=im.width, height=im.height,
                       n_frames=getattr(im, "n_frames", 1))
            q = getattr(im, "quantization", None)
            rec["jpeg_q_mean"] = float(np.mean(q[0])) if q else np.nan
            im.load()
            rgb = im.convert("RGB")
            rec["phash"] = str(imagehash.phash(rgb))
            rec["dhash"] = str(imagehash.dhash(rgb))
        rec["ok"] = True
    except Exception as e:
        rec["error"] = repr(e)
    return rec


def color_stats(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((256, 256))
        rgb = np.asarray(im, dtype=np.float32) / 255
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255
    feats = {f"{c}_mean": float(rgb[..., i].mean()) for i, c in enumerate("rgb")}
    feats |= {f"{c}_std": float(rgb[..., i].std()) for i, c in enumerate("rgb")}
    feats |= {"s_mean": float(hsv[..., 1].mean()), "v_mean": float(hsv[..., 2].mean())}
    return feats