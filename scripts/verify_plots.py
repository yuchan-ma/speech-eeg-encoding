"""Check print resolution and key spacing in exported PNGs."""

from pathlib import Path

import numpy as np
from PIL import Image

for path in sorted(Path("results").glob("*.png")):
    im = Image.open(path)
    assert all(abs(v - 600) < 0.01 for v in im.info["dpi"])
    if path.name.endswith("01_tracking.png"):
        a = np.asarray(im)
        gaps = []
        for x in [0.122, 0.251, 0.38, 0.51]:
            column = a[:, round(x * im.width), :3]
            rows = np.where(column.min(axis=1) < 246)[0]
            gaps.extend([int(diff - 1) for diff in np.diff(rows) if 112 <= diff <= 121])
        print(path.name, im.size, gaps)
