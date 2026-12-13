"""Evaluate paired exported images using an explicit CSV pair manifest."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def read_image(path):
    value = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError("Cannot decode image: " + str(path))
    return value


def reference_metrics(output, reference, resize_reference=False):
    if output.shape != reference.shape:
        if not resize_reference:
            raise ValueError("Pair dimensions differ; prepare aligned pairs or explicitly use --resize-reference")
        reference = cv2.resize(reference, (output.shape[1], output.shape[0]), interpolation=cv2.INTER_AREA)
    if min(output.shape[:2]) < 7:
        raise ValueError("SSIM with the reported 7-pixel window requires both dimensions >= 7")
    out_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ref_rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return {"psnr": float(peak_signal_noise_ratio(ref_rgb, out_rgb, data_range=1.0)),
            "ssim": float(structural_similarity(ref_rgb, out_rgb, data_range=1.0, channel_axis=2)),
            "mae": float(np.mean(np.abs(ref_rgb - out_rgb))),
            "delta_e2000": float(np.mean(deltaE_ciede2000(rgb2lab(ref_rgb), rgb2lab(out_rgb))))}


def json_number(value):
    return value if math.isfinite(value) else ("inf" if value > 0 else "-inf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Fresh summary JSON; per-image CSV uses the same stem")
    parser.add_argument("--resize-reference", action="store_true")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("output must be a .json path")
    csv_path = args.output.with_suffix(".csv")
    if args.output.exists() or csv_path.exists():
        parser.error("Output paths must be fresh")
    base = args.data_root.resolve() if args.data_root else args.pairs.resolve().parent
    with args.pairs.open(encoding="utf-8-sig", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    if not pairs or not {"prediction", "reference"}.issubset(pairs[0]):
        parser.error("CSV must contain prediction and reference columns with at least one pair")
    records = []
    for row in pairs:
        metrics = reference_metrics(read_image(base / row["prediction"]),
                                    read_image(base / row["reference"]), args.resize_reference)
        records.append({"prediction": row["prediction"], "reference": row["reference"], **metrics})
    names = ("psnr", "ssim", "mae", "delta_e2000")
    report = {"status": "PASS", "n": len(records),
              "reference_resize": "INTER_AREA to prediction size" if args.resize_reference else "disabled",
              "metrics_input": "decoded 8-bit exported images, RGB float32 / 255",
              "aggregation": "unweighted arithmetic mean over images",
              "means": {name: json_number(float(np.mean([r[name] for r in records]))) for name in names}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
