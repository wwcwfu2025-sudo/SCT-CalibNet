"""Train SCT-CalibNet on the recorded joint LSUI–UIEB partition."""
import argparse
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from campaign_net import CalibratedSCTNet
from infer import load_model
from training_data import make_batch, schedule, training_input
from training_loss import AblationLoss, optimize

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ImagePairs:
    def __init__(self, rows, lsui_root, uieb_input, uieb_reference):
        self.rows = rows
        self.lsui_root = Path(lsui_root)
        self.uieb_input = Path(uieb_input)
        self.uieb_reference = Path(uieb_reference)

    @lru_cache(maxsize=512)
    def image(self, index, kind):
        row = self.rows[index]
        target = kind == "target"
        if row["dataset"] == "LSUI":
            path = self.lsui_root / row["target_rel" if target else "input_rel"]
        else:
            root = self.uieb_reference if target else self.uieb_input
            path = root / row["target_filename" if target else "input_filename"]
        payload = path.read_bytes()
        expected = row["target_sha256" if target else "input_sha256"]
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Dataset file hash mismatch: " + str(path))
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode image: " + str(path))
        return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)

    def arrays(self):
        parent = self

        class View:
            def __init__(self, kind):
                self.kind = kind

            def __getitem__(self, index):
                return parent.image(index, self.kind)

        return {kind: View(kind) for kind in ("raw", "target")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lsui-root", required=True, type=Path)
    parser.add_argument("--uieb-input", required=True, type=Path)
    parser.add_argument("--uieb-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", choices=["scratch", "continuation"], default="scratch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        parser.error("device must be cpu or an explicit cuda:N device")
    config_path = ROOT / "configs/joint_training.json"
    split_path = ROOT / "data/splits.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = json.loads(split_path.read_text(encoding="utf-8"))
    ids = [i for i, row in enumerate(rows) if row["role"] == "train"]
    if len(ids) != 3925 or any(row["index"] != i for i, row in enumerate(rows)):
        raise ValueError("Unexpected partition size or row order")
    output = args.output.resolve()
    if args.resume:
        if not (output / "last.pt").exists():
            parser.error("Resume requires last.pt in the output directory")
    else:
        output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.variant == "continuation":
        model, _ = load_model(ROOT / "weights/sct_calibnet.pt")
    else:
        model = CalibratedSCTNet()
    model = model.to(args.device).train()
    lr0 = 1e-5 if args.variant == "continuation" else 2e-4
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr0, weight_decay=1e-4
    )
    loss = AblationLoss().to(args.device)
    arrays = ImagePairs(rows, args.lsui_root, args.uieb_input, args.uieb_reference).arrays()
    identity = {"config_sha256": digest(config_path), "split_sha256": digest(split_path),
                "variant": args.variant}
    completed = 0
    if args.resume:
        state = torch.load(str(output / "last.pt"), map_location=args.device)
        if state["identity"] != identity:
            raise ValueError("Resume configuration differs from the saved run")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        completed = state["epoch"]
    steps = math.ceil(len(ids) / 8)
    for epoch in range(completed, 24):
        optimizer.param_groups[0]["lr"] = lr0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * epoch / 23)))
        for record in schedule(ids, 3407, epoch):
            x, y = make_batch(arrays, record, args.device)
            x, _, _ = training_input(x, y, record, 0.25)
            values, norm = optimize(model, optimizer, loss, x, y, micro=2)
            if (record["step_before"] + 1) % 10 == 0:
                print(json.dumps({"epoch": epoch + 1, "update": record["step_before"] + 1,
                                  "loss": values["total"], "gradient_norm": norm}), flush=True)
        temporary = output / "last.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1, "identity": identity}, str(temporary))
        os.replace(temporary, output / "last.pt")
    report = {"epochs": 24, "updates": 24 * steps, "training_pairs": len(ids),
              "checkpoint_sha256": digest(output / "last.pt"), **identity}
    (output / "training_complete.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
