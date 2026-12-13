# SCT-CalibNet

**Soft Color Transport and Calibration for Underwater Image Enhancement**

Wencheng Wang, Lun Li, Xiaojun Chang, Zhenxue Chen, and Xiaohui Yuan

SCT-CalibNet combines statistics-conditioned color curves, spatial routing, bounded restoration, and global calibration. The network has 2,741,773 parameters.

## Contents

- Network definitions and image/directory inference.
- Three trained SCT-CalibNet checkpoints.
- Joint LSUI–UIEB training code and configuration.
- Image identities, split assignments, and file hashes.
- Per-image results for four trained models, input-stress results, and independent-module measurements.
- Paired-image evaluation for PSNR, SSIM, MAE, and CIEDE2000.

## Installation

The code was checked with Python 3.8.20 and PyTorch 1.10.0.

```bash
python -m pip install -r requirements.txt
```

## Inference

Original LSUI-trained checkpoint:

```bash
python infer.py --checkpoint weights/sct_calibnet.pt --input images/input.png --output outputs/enhanced.png --device cpu
```

Joint LSUI–UIEB checkpoint trained from scratch:

```bash
python infer.py --checkpoint weights/SCT_scratch.pt --checkpoint-sha256 68692824d7268cfc4e58a532037d39bfd2ec8084ed1ed761a3634ed9ef5a7002 --input images/input.png --output outputs/joint.png --device cpu
```

An input directory processes all supported images recursively. Use a separate, fresh output directory. Add `--device cuda:0` for GPU inference. Inputs are 8-bit three-channel images. Inference retains image dimensions unless `--max-long-edge` is specified and exports rounded 8-bit PNG files.

Checkpoint hashes and training lengths are listed in `weights/checkpoints.json`. `SCT_adapt.pt` continues the original checkpoint for 24 additional joint-training epochs. `SCT_scratch.pt` uses random initialization and 24 joint-training epochs.

## Training

Obtain LSUI and UIEB from their dataset providers. LSUI uses `input/` and `GT/` subdirectories. Supply the UIEB raw-image and reference-image directories separately.

```bash
python train.py --lsui-root datasets/LSUI --uieb-input datasets/UIEB/raw --uieb-reference datasets/UIEB/reference --output runs/joint_scratch --device cuda:0
```

For continued training, add `--variant continuation`. The loader verifies image hashes against `data/splits.json`, resizes pairs to 256 × 256, and uses the recorded row order. The configuration fixes 24 epochs, batch size 8, microbatch size 2, seed 3407, AdamW, cosine learning rates, and L1 + 0.2 SSIM + 2 MSE. The final epoch is the reported checkpoint. The training script implements the joint SCT experiment; the original 72-epoch staged schedule is described in the paper.

## Data and results

The joint training set contains 3,214 LSUI and 711 UIEB pairs. The reserved sets contain 340 LSUI development pairs, 89 UIEB validation pairs, and 89 UIEB test pairs. One overlapping UIEB image is excluded. The UIEB partition is study-specific and keeps near-duplicate groups together. UIEB images had been examined during earlier method development.

### Identical 89-pair UIEB test set

| Model | Initialization | PSNR | SSIM |
| --- | --- | ---: | ---: |
| Original SCT-CalibNet | LSUI training | 20.849 | 0.876 |
| Continued SCT-CalibNet | Original SCT weights | 22.345 | 0.900 |
| SCT-CalibNet | Random | **23.824** | **0.920** |
| DICAM | Random | 22.533 | 0.892 |
| U-Shape Transformer | Random | 20.697 | 0.752 |

The three randomly initialized models use the same joint data, reconstruction objective, augmentations, seed, and update budget. The continued model has additional prior training. Full-precision records are in `results/results/`. The `CR_DICAM` and `CR_USHAPE` labels identify the common reconstruction runs.

`data/evaluation_cases.json` identifies evaluation images and their hashes. `results/stress/` contains the input-perturbation protocol and measurements. `results/independent_modules.csv` reports module comparisons under the separate LSUI-only schedule. Source dataset images are obtained from their providers; this repository supplies identities, partitions, and numerical results.

## Paired evaluation

Create a CSV file with relative paths:

```csv
prediction,reference
outputs/sample.png,references/sample.png
```

```bash
python evaluate.py --pairs pairs.csv --output metrics/summary.json
```

The evaluator writes image-level scores and equally weighted means. It uses decoded RGB values in [0, 1], scikit-image SSIM with a 7 × 7 window, and per-pixel Lab CIEDE2000. Pair dimensions must match. `--resize-reference` explicitly enables area resizing to the prediction dimensions. Published LPIPS, UCIQE, and UIQM measurements are included in the result files.

## Method sources

The tone curve uses Zero-DCE (Guo et al., CVPR 2020). Gated restoration blocks use operations from NAFNet (Chen et al., ECCV 2022). Feature modulation follows FiLM (Perez et al., AAAI 2018). See `SOURCE_NOTES.md` for publication identifiers and dependency notices.
