"""Check the reader's RADAR pipeline against DAMO's own output for DAMO's demo case.

    python webapp/check_demo.py                 # device: auto (CUDA, then Apple MPS, then CPU)
    python webapp/check_demo.py --device cpu

Runs the reader's conversion, preprocessing and inference on data/demo_cases/AC423ccbe.nii.gz
and compares its 146 RAD-CT scores with results/RADAR_infer_results_demo.csv, which DAMO made
with inference_demo.py on an NVIDIA GPU. It also checks that the reader's preprocessing of
the converted scan is identical to DAMO's preprocessing of the original file.

Scores from different hardware are not bit-identical (GPU arithmetic differs, and a voxel on
an organ's edge can change label, which changes which tokens are pooled), so the check
reports the size of the differences rather than demanding equality.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

DEMO = REPO / "data" / "demo_cases" / "AC423ccbe.nii.gz"
DAMO_CSV = REPO / "results" / "RADAR_infer_results_demo.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ckpt-dir", default=str(REPO / "ckpt"))
    args = parser.parse_args()

    import radar_model as rm
    import server
    from convert import InputFile, build_volume
    from preprocess import preprocess, write_radar_nifti

    for path in (DEMO, DAMO_CSV):
        if not path.exists():
            sys.exit(f"Missing {path}; run this from a full clone of damo-radar.")

    device = rm.pick_device(args.device)
    print(f"Device: {device}")
    work = Path(tempfile.mkdtemp(prefix="radar_check_"))

    # 1. The reader's input path: conversion, LAS rewrite, DAMO's preprocessing.
    volume, _, _ = build_volume([InputFile(DEMO, DEMO.name)], work)
    write_radar_nifti(volume.path, work / "radar_input.nii")
    t = time.time()
    prep = preprocess(work / "radar_input.nii", "monai")
    print(f"Preprocessing: {time.time() - t:.1f} s, model input {prep.image.shape} (z, y, x)")
    direct = preprocess(DEMO, "monai")
    same = direct.image.shape == prep.image.shape and np.array_equal(direct.image, prep.image)
    print(f"Same model input as DAMO's preprocessing of the original file: {'yes' if same else 'NO'}")

    # 2. The model.
    t = time.time()
    model = rm.load_model(args.ckpt_dir, device, lambda m: print(" ", m))
    text = rm.load_text_features(args.ckpt_dir)
    print(f"Model loaded in {time.time() - t:.1f} s")
    feats, how, seg, windows, seconds = rm.run(model, prep.image, device, server.NEEDED_ORGANS, lambda m: print(" ", m))
    probs = rm.score(feats, text["radct"], model.temp.detach().float().cpu())
    print(f"Inference: {seconds:.1f} s, {windows} window(s); organ features from: "
          + ", ".join(f"{k} {sum(1 for v in how.values() if v == k)}" for k in ("window", "organ crop", "not found", "not scored")))

    # 3. Compare with DAMO's CSV.
    with open(DAMO_CSV, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    header, values = rows[0], rows[1]
    damo = {}
    for col, val in zip(header[1:], values[1:]):
        key = col.split(" (")[0]
        damo[key] = float(val) if val.strip() else None
    labels = {f["key"]: f["english"] for f in rm.LABELS["radct"]}

    diffs, only_damo, only_reader = [], [], []
    for key, english in labels.items():
        a, b = probs.get(key), damo.get(key)
        if a is None and b is None:
            continue
        if a is None:
            only_damo.append(english)
        elif b is None:
            only_reader.append(english)
        else:
            diffs.append((abs(a - b), english, a, b))
    diffs.sort(reverse=True)
    d = np.array([x[0] for x in diffs]) if diffs else np.zeros(1)
    print(f"\nCompared {len(diffs)} of {len(labels)} findings with DAMO's CSV")
    print(f"  mean |difference| {d.mean():.4f}, median {np.median(d):.4f}, max {d.max():.4f}")
    print(f"  within 0.01: {(d <= 0.01).sum()}, within 0.05: {(d <= 0.05).sum()}")
    flips = [x for x in diffs if (x[2] >= 0.5) != (x[3] >= 0.5)]
    print(f"  findings on the other side of 50%: {len(flips)}")
    print("  largest differences (reader vs DAMO):")
    for diff, name, a, b in diffs[:10]:
        print(f"    {diff:.4f}  {name}: {a:.4f} vs {b:.4f}")
    if only_damo:
        print(f"  scored by DAMO but not by the reader (organ not found): {', '.join(only_damo)}")
    if only_reader:
        print(f"  scored by the reader but blank in DAMO's CSV: {', '.join(only_reader)}")

    if not same:
        verdict = "PROBLEM: the reader's model input differs from DAMO's preprocessing."
    elif d.max() <= 0.02 and not only_damo:
        verdict = "MATCH: the reader reproduces DAMO's scores."
    elif np.median(d) <= 0.02 and not flips:
        verdict = "CLOSE: small differences, as expected between devices."
    else:
        verdict = "DIFFERENT: larger differences than device arithmetic explains; please report the output above."
    print(f"\n{verdict}")


if __name__ == "__main__":
    main()
