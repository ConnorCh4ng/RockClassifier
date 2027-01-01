import hashlib

from PIL import Image
from rockclass.data.files import list_files
from rockclass.data.hashing import sha256
from rockclass.data.image_checks import inspect


def test_sha256_matches_hashlib_across_chunks(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc" * 100)
    assert sha256(p, chunk=7) == hashlib.sha256(b"abc" * 100).hexdigest()


def test_list_files_any_depth_and_skips_junk(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    for rel in ("top.png", "a/b/deep.png", "a/Thumbs.db"):
        (tmp_path / rel).write_bytes(b"x")
    kept, skipped = list_files(tmp_path)
    assert {p.name for p in kept} == {"top.png", "deep.png"}
    assert [p.name for p in skipped] == ["Thumbs.db"]


def test_inspect_good_and_corrupt_images(tmp_path):
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    Image.new("RGB", (40, 30), "red").save(good)
    bad.write_bytes(b"not an image")
    rec = inspect(good)
    assert rec["ok"] and (rec["width"], rec["height"]) == (40, 30)
    rec = inspect(bad)
    assert not rec["ok"] and "error" in rec
