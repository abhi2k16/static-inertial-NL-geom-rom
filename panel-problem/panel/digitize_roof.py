"""Digitize the reference markers (Sze et al. 2004, as plotted by Kratos) from the load-displacement PNG.

    python -I digitize_roof.py <png> <out.json>

Axes calibrated from the plot frame (black box): x 0..0.035 m, y 0..4000 N. Markers: gray anti-aliased rings ~11 px; centroids of dark low-saturation
pixels (8 px ring template matched; peaks >= 40% of the ring).
"""
import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

img = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int)
dark = img.sum(axis=2) < 150
rows, cols = dark.sum(axis=1), dark.sum(axis=0)
frame_rows = np.where(rows > 0.6 * dark.shape[1] * 0.75)[0]
frame_cols = np.where(cols > 0.6 * dark.shape[0] * 0.75)[0]
top, bottom = frame_rows.min(), frame_rows.max()
left, right = frame_cols.min(), frame_cols.max()
sat = img.max(axis=2) - img.min(axis=2)
inner = (img.sum(axis=2) < 450) & (sat < 40)          # gray ring pixels (anti-aliased), not the colored curves or light grid dots
inner[: top + 3] = inner[bottom - 2:] = False
inner[:, : left + 3] = inner[:, right - 2:] = False
# ring template (diameter 11 px) matched against the mask; peaks with >= 40% of the ring present (partly covered rings score ~0.64, clean ~0.93), non-maximum suppression over 9 px
yy, xx = np.mgrid[-6:7, -6:7]
r = np.hypot(yy, xx)
ring = ((r >= 4.5) & (r <= 5.5)).astype(float)
score = ndimage.correlate(inner.astype(float), ring, mode="constant") / ring.sum()
peaks = (score == ndimage.maximum_filter(score, size=9)) & (score >= 0.40)
pts = []
for cy, cx in zip(*np.where(peaks)):
    x = (cx - left) / (right - left) * 0.035
    y = (bottom - cy) / (bottom - top) * 4000.0
    pts.append((float(x), float(y), float(score[cy, cx])))
pts.sort()
json.dump({"frame_px": [int(left), int(right), int(top), int(bottom)], "points_m_N": pts}, open(sys.argv[2], "w"), indent=1)
print("frame", left, right, top, bottom, "markers", len(pts))
for x, y, sc in pts:
    print(f"{x * 1000:7.3f} mm  {y:8.1f} N  (ring match {sc:.2f})")
