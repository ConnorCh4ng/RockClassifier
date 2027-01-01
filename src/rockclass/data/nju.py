"""Parsing for the Nanjing University (NJU) thin-section dataset.

File names look like 变10硬绿泥石蓝晶石石英片岩1-3.jpg:
class prefix (火 igneous / 沉 sedimentary / 变 metamorphic), rock-type number,
rock name, thin-section number, then "-" and the image number.
Everything before the last "-" equals the table column 薄片原始编号 (original section ID).
"""
import re
from pathlib import Path

import pandas as pd

FILE_PAT = re.compile(r"^(?P<prefix>[火沉变])(?P<type_num>\d+)(?P<name>.+?)(?P<sec>\d+)-(?P<img>\d+)$")
# File names that spell a rock name differently from the info table -> table spelling.
NAME_ALIASES = {
    "夕线石": "矽线石",                  # sillimanite: modern vs older character (变67)
    "斑脱岩（膨润土）": "斑脱岩",        # bentonite: files add the alternative name (沉14)
}
CLASS_WORDS = {"火成岩": "igneous", "沉积岩": "sedimentary", "变质岩": "metamorphic"}

SECTION_COL = ("薄片原始编号",)           # original thin-section ID
GROUP_COL = ("所属岩类", "岩类")           # rock group, e.g. 糜棱岩 (mylonite), 灰岩 (limestone)
NAME_COL = ("岩石定名", "岩石名称")        # rock name
PHOTO_COL = ("照片编号", "图像编号")       # list of image names, one per line


def parse(relpath):
    stem = Path(relpath).stem.strip()
    m = FILE_PAT.match(stem)
    if not m:
        return {"section_id": None, "image_idx": None, "type_num": None,
                "modality": None, "stage_angle": None}
    name = m["name"]
    for alias, table_name in NAME_ALIASES.items():
        name = name.replace(alias, table_name)
    idx = int(m["img"])
    modality, stage_angle = lighting(idx)
    return {"section_id": f"{m['prefix']}{m['type_num']}{name}{m['sec']}",
            "image_idx": idx, "type_num": int(m["type_num"]),
            "modality": modality, "stage_angle": stage_angle}

def _find_header(raw):
    for i, row in raw.iterrows():
        cells = [str(c).strip() for c in row]
        if SECTION_COL[0] in cells:
            return i, cells
    raise ValueError("no header row containing 薄片原始编号")


def _col(cells, names):
    for j, c in enumerate(cells):
        if any(c.startswith(n) for n in names):
            return j
    raise ValueError(f"none of {names} found in header row")


def _read_sheet(raw, genetic, source):
    h, cells = _find_header(raw)
    js, jg, jn, jp = (_col(cells, c) for c in (SECTION_COL, GROUP_COL, NAME_COL, PHOTO_COL))
    body = raw.iloc[h + 1:]
    sec = body.iloc[:, js].astype(str).str.strip()
    keep = sec.str.match(r"^[火沉变]\d+")            # drops sub-header and empty rows
    body, sec = body[keep], sec[keep]
    name = body.iloc[:, jn]
    if "二者选一" in cells[jn]:                        # two naming schemes in adjacent columns
        name = name.fillna(body.iloc[:, jn + 1])
    photos = (body.iloc[:, jp].astype(str).str.split(r"[\r\n]+", regex=True)
              .apply(lambda xs: [x.strip() for x in xs if x.strip() and x.strip() != "nan"]))
    return pd.DataFrame({"section_id": sec.to_numpy(),
                         "rock_group": body.iloc[:, jg].astype(str).str.strip().to_numpy(),
                         "rock_name": name.astype(str).str.strip().to_numpy(),
                         "photos": photos.to_numpy(),
                         "genetic": genetic, "source_sheet": source})


def load_info(raw_dir):
    frames = []
    for path in sorted(Path(raw_dir).rglob("*信息表.xlsx")):
        genetic = next((v for k, v in CLASS_WORDS.items() if k in path.name), None)
        if genetic is None:
            raise ValueError(f"can't tell the class of table {path.name}")
        for sheet, raw in pd.read_excel(path, sheet_name=None, header=None).items():
            try:
                frames.append(_read_sheet(raw, genetic, f"{path.name}:{sheet}"))
            except ValueError as e:
                print(f"skipping sheet {path.name}:{sheet}: {e}")
    info = pd.concat(frames, ignore_index=True)
    dup = info.duplicated(["genetic", "section_id"], keep=False)
    if dup.any():
        raise ValueError(f"section IDs listed twice: {info.loc[dup, 'section_id'].tolist()[:5]}")
    print("sections per sheet:", info.groupby("source_sheet").size().to_dict())
    return info

def lighting(idx):
    """Lighting mode and stage angle from the image number."""
    if idx == 1:
        return "PPL", 0
    if 2 <= idx <= 8:
        return "XPL", (idx - 2) * 15
    if idx == 9:
        return "XPL_gypsum", 90
    return None, None