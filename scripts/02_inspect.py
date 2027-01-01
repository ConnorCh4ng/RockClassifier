from pathlib import Path
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw")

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

df = pd.read_csv("notes/manifest.csv")
info = pd.DataFrame([inspect(RAW / r) for r in df.relpath])
out = pd.concat([df, info.drop(columns="file_bytes")], axis=1)
out.to_csv("notes/inspect.csv", index=False)

print("unreadable:", (~out.ok).sum())
if "error" in out:
    print(out.loc[~out.ok, ["relpath", "error"]].to_string())
print(out["format"].value_counts())
print(out["mode"].value_counts())
print(out[["width", "height"]].describe())