import numpy as np
from PIL import Image, ImageDraw

from rockclass.data.scale_bar import label_region, measure_bar_px, parse_label_um


def test_measures_bar_and_ignores_red_minerals():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 120, (512, 640, 3), dtype=np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([450, 470, 470 + 300, 470 + 60], fill=(255, 0, 0))   # a long red "mineral", no white box
    d.rectangle([500, 440, 630, 500], fill=(255, 255, 255))           # white box
    d.text((510, 445), "200 um", fill=(230, 20, 20))
    d.rectangle([510, 480, 510 + 99, 482], fill=(230, 20, 20))        # the 100-px bar
    length, pos = measure_bar_px(img)
    assert length == 100 and pos[0] == 510


def test_no_bar_returns_none():
    img = Image.new("RGB", (640, 512), (80, 80, 80))
    assert measure_bar_px(img) == (None, None)


def test_parse_label_um_handles_common_ocr_readings():
    assert parse_label_um("500 um") == 500
    assert parse_label_um("200 pm") == 200
    assert parse_label_um("100 μm") == 100
    assert parse_label_um("5004") == 500          # the mu read as a 4
    assert parse_label_um("50040") == 500
    assert parse_label_um("2000") == 2000
    assert parse_label_um("um") is None
    assert parse_label_um("37") is None


def test_label_region_keeps_text_wider_than_the_bar():
    img = Image.new("RGB", (640, 512), (90, 90, 90))
    d = ImageDraw.Draw(img)
    d.rectangle([480, 430, 630, 500], fill=(255, 255, 255))           # white box
    for x in range(486, 620, 20):                                     # "letters" spanning the box width
        d.rectangle([x, 440, x + 13, 462], fill=(230, 20, 20))
    d.rectangle([520, 480, 520 + 59, 482], fill=(230, 20, 20))        # a 60-px bar, narrower than the text
    d.rectangle([520, 474, 521, 486], fill=(230, 20, 20))             # end ticks, above and below the bar
    d.rectangle([578, 474, 579, 486], fill=(230, 20, 20))
    length, pos = measure_bar_px(img)
    assert length == 60
    region = np.asarray(label_region(img, pos[0], pos[1], length))
    dark_cols = (region < 128).any(axis=0).sum()
    assert dark_cols > 2 * length                 # the whole text width, not just the bar's width
