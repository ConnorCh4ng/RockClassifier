"""Check and hash every image in the manifest. Writes notes/inspect.csv."""
from pathlib import Path
import pandas as pd
import yaml
from rockclass.data.inspect import inspect

with open("configs/data.yaml", encoding="utf-8") as f:
    raw = Path(yaml.safe_load(f)["raw_dir"])

df = pd.read_csv("notes/manifest.csv")
info = pd.DataFrame([inspect(raw / r) for r in df.relpath])
out = pd.concat([df, info.drop(columns="file_bytes")], axis=1)
out.to_csv("notes/inspect.csv", index=False)

print("unreadable:", (~out.ok).sum())
if "error" in out:
    print(out.loc[~out.ok, ["relpath", "error"]].to_string())
print(out["format"].value_counts())
print(out["mode"].value_counts())
print(out[["width", "height"]].describe())
