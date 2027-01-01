"""List every raw file with its hash and size. Writes notes/manifest.csv."""
from collections import Counter
from pathlib import Path
import pandas as pd
import yaml
from rockclass.data.files import list_files
from rockclass.data.hashing import sha256

with open("configs/data.yaml", encoding="utf-8") as f:
    raw = Path(yaml.safe_load(f)["raw_dir"])

files, skipped = list_files(raw)
if not files:
    raise SystemExit(f"no files found in {raw}")

# TODO: add genetic class and thin-section ID once the dataset's layout is known.
df = pd.DataFrame([{"relpath": p.relative_to(raw).as_posix(), "sha256": sha256(p),
                    "file_bytes": p.stat().st_size} for p in files])
print("files:", len(df))
print("skipped:", [p.relative_to(raw).as_posix() for p in skipped])
print(Counter(p.suffix.lower() for p in files))
Path("notes").mkdir(exist_ok=True)
df.to_csv("notes/manifest.csv", index=False)
