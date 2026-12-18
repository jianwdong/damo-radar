"""Made-up RADAR output for --mock: real preprocessing, invented organ masks and scores.

The masks are ellipsoids placed inside the body, roughly where a few abdominal organs sit, so
the page's organ overlay, organ table and "go to organ" links can be tried without the weights.
None of it comes from the model.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

# (organ key, label = DAMO index + 1, centre and radii as fractions of the body box).
# Model axes: z inferior->superior, y posterior->anterior, x patient right->left.
BLOBS = [
    ("肝", 21, (0.78, 0.55, 0.30), (0.16, 0.25, 0.20)),  # liver: right, upper
    ("脾", 30, (0.80, 0.35, 0.78), (0.09, 0.12, 0.08)),  # spleen: left, posterior, upper
    ("肾", 20, (0.55, 0.30, 0.33), (0.09, 0.08, 0.07)),  # kidneys
    ("肾", 20, (0.57, 0.30, 0.67), (0.09, 0.08, 0.07)),
    ("胃", 31, (0.76, 0.62, 0.62), (0.10, 0.12, 0.11)),  # stomach
    ("胰腺", 23, (0.64, 0.50, 0.52), (0.04, 0.05, 0.16)),  # pancreas
    ("主动脉", 2, (0.50, 0.40, 0.48), (0.45, 0.035, 0.035)),  # aorta
    ("胆囊", 11, (0.68, 0.66, 0.36), (0.05, 0.05, 0.04)),  # gallbladder
]


def _rng(prep):
    digest = hashlib.sha1(prep.image[::4, ::8, ::8].tobytes()).hexdigest()
    return np.random.default_rng(int(digest[:8], 16))


def segmentation(prep):
    image = prep.image
    body_level = (-200.0 - prep.vmin) / max(prep.vmax - prep.vmin, 1e-6)
    body = image > body_level
    seg = np.zeros(image.shape, dtype=np.uint8)
    if not body.any():
        return seg
    lo = np.array([np.flatnonzero(body.any(axis=a)).min() for a in ((1, 2), (0, 2), (0, 1))])
    hi = np.array([np.flatnonzero(body.any(axis=a)).max() for a in ((1, 2), (0, 2), (0, 1))]) + 1
    size = hi - lo
    zz, yy, xx = np.ogrid[: image.shape[0], : image.shape[1], : image.shape[2]]
    for _, label, centre, radii in BLOBS:
        c = lo + np.array(centre) * size
        r = np.maximum(np.array(radii) * size, 1.0)
        inside = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2 <= 1
        seg[inside & body & (seg == 0)] = label
    return seg


def run(prep, labels, progress=print):
    started = time.time()
    progress("Mock mode: inventing organ masks and scores")
    rng = _rng(prep)
    seg = segmentation(prep)
    found = {organs["key"] for organs, n in zip(labels["organs"], np.bincount(seg.ravel(), minlength=37)[1:]) if n}
    probs = {}
    for group in ("radct", "merlin"):
        probs[group] = {
            f["key"]: (float(rng.beta(0.35, 5)) if f["organ"] in found else None) for f in labels[group]
        }
    needed = {f["organ"] for g in ("radct", "merlin") for f in labels[g]}
    how = {o: ("window" if o in found else "not found") for o in needed}
    time.sleep(0.8)
    return probs, how, seg, 1, time.time() - started
