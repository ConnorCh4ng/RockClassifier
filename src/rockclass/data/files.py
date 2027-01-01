from pathlib import Path

JUNK = {"thumbs.db", "desktop.ini", ".ds_store"}


def list_files(root):
    """Return (kept, skipped) sorted file paths under root; OS junk files are skipped."""
    kept, skipped = [], []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        (skipped if p.name.lower() in JUNK else kept).append(p)
    return kept, skipped
