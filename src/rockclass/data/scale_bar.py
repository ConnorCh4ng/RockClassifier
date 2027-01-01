"""Read the burned-in scale bar (white box, red bar, red label) in the lower-right corner.

measure_bar_px() finds the bar's length in pixels; read_bar_label() reads the number on the
label with OCR (optional). Their ratio gives the physical pixel size: um_per_px = bar_um / bar_px.
"""
import re

import numpy as np

CORNER = (0.70, 0.80)              # search region: right 30% and bottom 20% of the image
PLAUSIBLE_UM = {10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000}


def _red_mask(arr):
    r, g, b = (arr[..., i].astype(np.int16) for i in range(3))
    return (r > 150) & (g < 110) & (b < 110)


def _white_mask(arr):
    return (arr > 215).all(axis=-1)


def _longest_run(row):
    """Start and length of the longest run of True values in a 1-D boolean array."""
    padded = np.concatenate([[False], row, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(starts) == 0:
        return 0, 0
    i = int(np.argmax(ends - starts))
    return int(starts[i]), int(ends[i] - starts[i])


def measure_bar_px(img, corner=CORNER, min_len=20):
    """Length in pixels of the red scale bar, plus its position (x, y) in full-image coordinates.

    The bar is the longest horizontal red run in the corner that has white box pixels both just
    above and just below the (possibly several pixels thick) bar. That rule ignores the label
    text (short runs) and red minerals (not enclosed in the white box).
    Returns (None, None) if no bar is found.
    """
    w, h = img.size
    x0, y0 = int(w * corner[0]), int(h * corner[1])
    arr = np.asarray(img.convert("RGB").crop((x0, y0, w, h)))
    red, white = _red_mask(arr), _white_mask(arr)
    H = arr.shape[0]
    best = (0, None)
    for y in np.flatnonzero(red.any(axis=1)):
        start, length = _longest_run(red[y])
        if length < max(min_len, best[0] + 1):
            continue
        span, col = slice(start, start + length), start + length // 2
        top, bottom = y, y
        while top > 0 and red[top - 1, col]:
            top -= 1
        while bottom < H - 1 and red[bottom + 1, col]:
            bottom += 1
        above = [white[r, span].mean() for r in range(top - 4, top) if 0 <= r < H]
        below = [white[r, span].mean() for r in range(bottom + 1, bottom + 5) if 0 <= r < H]
        if above and below and max(above) > 0.6 and max(below) > 0.6:
            best = (length, (x0 + start, y0 + int(y)))
    return (best[0], best[1]) if best[1] is not None else (None, None)


def label_region(img, bar_x, bar_y, bar_px):
    """Black-on-white image of just the label text: the white box area directly above the bar.

    Starting at the bar, walk upward while rows over the bar's width are mostly white; stop at the
    box's top edge. Inside the box every non-white pixel is text, so the result is clean
    black-on-white text with no rock texture to confuse the OCR.
    """
    arr = np.asarray(img.convert("RGB"))
    x0, x1 = int(bar_x), min(arr.shape[1], int(bar_x + bar_px))   # the label sits above the bar
    col = bar_x + bar_px // 2
    top = bar_y
    while top > 0 and _red_mask(arr[top - 1:top, col:col + 1])[0, 0]:
        top -= 1                                           # top edge of the (thick) bar
    y = top - 1
    while y > 0 and _white_mask(arr[y, x0:x1]).mean() > 0.5:
        y -= 1                                             # still inside the white box
    region = arr[y + 1:top, x0:x1]
    if region.shape[0] < 3:
        return None
    text = np.where(_white_mask(region), 255, 0).astype(np.uint8)   # inside the box: non-white = text
    from PIL import Image
    out = Image.fromarray(text)
    scale = max(1, int(np.ceil(120 / out.height)))         # make the text roughly 100+ px tall
    return out.resize((out.width * scale, out.height * scale), Image.NEAREST)


def read_bar_label(img, reader, bar_x, bar_y, bar_px):
    """Read the label number with an EasyOCR reader; returns an int or None."""
    region = label_region(img, bar_x, bar_y, bar_px)
    if region is None:
        return None
    text = " ".join(reader.readtext(np.asarray(region.convert("RGB")), detail=0,
                                    allowlist="0123456789"))
    for m in re.findall(r"\d{2,4}", text):
        if int(m) in PLAUSIBLE_UM:
            return int(m)
    return None
