import hashlib
from collections import Counter
from pathlib import Path
import pandas as pd
import yaml

RAW = Path("data/raw")
JUNK = {"thumbs.db", "desktop.ini", ".ds_store"}
cfg = yaml.safe_load(open("configs/data.yaml", encoding="utf-8"))
genetic_of = cfg["genetic_of"]

def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

rows, skipped = [], []
for p in sorted(RAW.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(RAW)
    if p.name.lower() in JUNK or len(rel.parts) != 4:
        skipped.append(rel.as_posix())
        continue
    _, genetic, subtype, _ = (s.lower() for s in rel.parts)
    rows.append({"relpath": rel.as_posix(), "genetic": genetic, "subtype": subtype,
                 "sha256": sha256(p), "file_bytes": p.stat().st_size})

df = pd.DataFrame(rows)
assert set(df.subtype) == set(genetic_of), f"mismatch: {set(df.subtype) ^ set(genetic_of)}"
assert (df.subtype.map(genetic_of) == df.genetic).all(), "folder disagrees with config"
print("skipped:", skipped)
print(Counter(Path(r).suffix.lower() for r in df.relpath))
print(df.groupby(["genetic", "subtype"]).size().to_markdown())
Path("notes").mkdir(exist_ok=True)
df.to_csv("notes/manifest.csv", index=False)