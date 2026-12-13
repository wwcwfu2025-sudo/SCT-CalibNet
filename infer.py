"""Single-pass SCT-CalibNet inference from an explicitly supplied checkpoint."""
import argparse
import hashlib
import inspect
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from campaign_net import CalibratedSCTNet

PAPER_CHECKPOINT_SHA256 = "6d94d1b493b30fd52ad47415f3e0cee8e02c26fa9872a94f0420ff35120f9bfd"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_model(checkpoint, expected_sha256=PAPER_CHECKPOINT_SHA256, device="cpu"):
    payload = Path(checkpoint).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError("Checkpoint SHA-256 does not match the supplied value")
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    checkpoint_data = torch.load(io.BytesIO(payload), **options)
    state = checkpoint_data.get("model", checkpoint_data)
    model = CalibratedSCTNet()
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite checkpoint tensor: " + name)
    metadata = {"checkpoint_sha256": digest,
                "parameters": sum(p.numel() for p in model.parameters()),
                "epoch": checkpoint_data.get("epoch"),
                "step": checkpoint_data.get("step")}
    return model.to(torch.device(device)).eval(), metadata


def read_image(path):
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a decodable 8-bit, three-channel color image: " + str(path))
    return image


def enhance(model, bgr, device="cpu", max_long_edge=None):
    height, width = bgr.shape[:2]
    if max_long_edge is not None and max(height, width) > max_long_edge:
        scale = max_long_edge / max(height, width)
        width, height = max(4, round(width * scale)), max(4, round(height * scale))
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    if min(height, width) < 4:
        raise ValueError("Both image dimensions must be at least four pixels")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    value = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        prediction = model(value.to(device))[0].cpu()
    if not torch.isfinite(prediction).all():
        raise ValueError("Nonfinite model output")
    low, high = float(prediction.min()), float(prediction.max())
    if low < -1e-5 or high > 1.00001:
        raise ValueError("Output violates the bounded range")
    result = (prediction.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR), {"raw_min": low, "raw_max": high,
                                                   "height": height, "width": width}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", default=PAPER_CHECKPOINT_SHA256)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-long-edge", type=int)
    args = parser.parse_args()
    if args.threads < 1 or (args.max_long_edge is not None and args.max_long_edge < 4):
        parser.error("threads must be positive and max-long-edge must be at least four")
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        parser.error("device must be cpu or an explicit cuda:N device")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    source, target = args.input.resolve(), args.output.resolve()
    if source.is_file():
        if target.suffix.lower() != ".png":
            parser.error("A single image output must have the .png extension")
        plan = [(source, target)]
        receipt = target.with_suffix(".json")
    elif source.is_dir():
        if target == source or source in target.parents:
            parser.error("The output directory must be outside the input directory")
        plan = [(p, target / p.relative_to(source).with_suffix(".png"))
                for p in sorted(source.rglob("*")) if p.is_file() and p.suffix.lower() in EXTENSIONS]
        receipt = target / "inference.json"
    else:
        parser.error("Input does not exist")
    outputs = [p for _, p in plan] + [receipt]
    if not plan or len(outputs) != len(set(outputs)) or any(p.exists() for p in outputs):
        parser.error("Use nonempty inputs and fresh, unique output paths")
    model, metadata = load_model(args.checkpoint, args.checkpoint_sha256, args.device)
    records = []
    for source_file, destination in plan:
        started = time.perf_counter()
        result, details = enhance(model, read_image(source_file), args.device, args.max_long_edge)
        success, encoded = cv2.imencode(".png", result)
        if not success:
            raise RuntimeError("PNG encoding failed")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(encoded.tobytes())
        records.append({"input": source_file.name, "output": destination.name,
                        "seconds": time.perf_counter() - started, **details})
    report = {"status": "PASS", **metadata, "device": args.device,
              "model_forwards_per_image": 1, "max_long_edge": args.max_long_edge,
              "output_encoding": "RGB 8-bit PNG; round(255 * prediction)",
              "cuda_initialized": torch.cuda.is_initialized(), "images": records}
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({"status": "PASS", "images": len(records), "receipt": str(receipt)}))


if __name__ == "__main__":
    main()
