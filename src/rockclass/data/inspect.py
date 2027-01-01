import imagehash
import numpy as np
from PIL import Image


def inspect(path):
    rec = {"ok": False, "file_bytes": path.stat().st_size}
    try:
        with Image.open(path) as im:
            rec.update(format=im.format, mode=im.mode, width=im.width,
                       height=im.height, n_frames=getattr(im, "n_frames", 1))
            q = getattr(im, "quantization", None)
            rec["jpeg_q_mean"] = float(np.mean(q[0])) if q else np.nan
            im.load()                          # full decode: catches truncated files
            rgb = im.convert("RGB")
            rec["phash"] = str(imagehash.phash(rgb))
            rec["dhash"] = str(imagehash.dhash(rgb))
        rec["ok"] = True
    except Exception as e:
        rec["error"] = repr(e)
    return rec
