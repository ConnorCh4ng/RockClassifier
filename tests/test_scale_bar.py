import numpy as np
from PIL import Image, ImageDraw

from rockclass.data.scale_bar import measure_bar_px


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
