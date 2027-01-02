# Multi-Modal Brain Tumor Segmentation on BraTS 2020

> A multi-modal MRI brain tumor segmentation study on BraTS 2020. ResNet34 U-Net with regional heads and hierarchy loss is the selected model.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/Dataset-BraTS%202020%20%7C%202023-green.svg" alt="BraTS Dataset">
  <img src="https://img.shields.io/badge/Model-ResNet34%20U--Net-purple.svg" alt="Selected model">
</p>

## Overview

This repository contains the code and experiment configurations for a graduation thesis on automatic brain tumor segmentation from multi-modal MRI. The project studies 2D and 2.5D segmentation pipelines using FLAIR, T1, T1ce, and T2 MRI modalities.

Models are trained on BraTS 2020. The selected `exp041` checkpoint is also evaluated on BraTS 2023 GLI without fine-tuning.

**Thesis topic:** Xây dựng hệ thống phân đoạn tự động khối u não trên ảnh MRI đa phương thái tích hợp ngữ cảnh đa lát cắt và ràng buộc giải phẫu.

## Key Contributions

- **Selected model.** `Exp041` uses a ResNet34 U-Net with three WT, TC and ET heads and a hierarchy loss. It reached 85.51% mean 3D Dice on the 39-case BraTS 2020 test split.
- **Weighted BCE comparison.** `Exp043` evaluates regional BCE weights and shows a trade-off between Dice and HD95.
- **Experiment record.** The [44 configurations](docs/ABLATION_SUMMARY.md) cover five groups of experiments. [Exp044](docs/EXP044.md) adds five-slice CNN–Mamba context to the ResNet34 comparison. It restores the original Exp052 v1 run under the new ID.
- **Direct evaluation on BraTS 2023 GLI.** Exp041 scored 86.68% mean Dice on 1,251 cases and 87.18% on the 895 remaining after excluding exact MRI matches with BraTS 2020. Patient independence remains unconfirmed.

See the [configuration guide](docs/best_configurations.md), [ablation results](docs/ABLATION_SUMMARY.md) and [evaluation report](docs/comprehensive_report.md).

## Table of Contents

- [Online demo](#online-demo)
- [Quickstart](#quickstart)
  - [Exp041 training RAM](#exp041-training-ram)
- [Dataset Setup](#dataset-setup)
- [Hardware and OS Setup](#hardware-and-os-setup)
- [Exp044 on NVIDIA GPUs](#exp044-on-nvidia-gpus)
- [Project Structure](#project-structure)
- [Terminology and Metrics](#terminology-and-metrics)
- [Results](#results)
- [Known Failure Cases](#known-failure-cases)
- [Experiment Roadmap](#experiment-roadmap)
- [Model Design](#model-design)
- [Usage](#usage)
- [Scripts](#scripts)
- [Reproducibility Notes](#reproducibility-notes)
- [Limitations](#limitations)
- [License](#license)

## Online demo

Open [BraTS Viewer](https://brats-viewer.vercel.app) to try Exp041 **without installing Python, training a model or supplying a checkpoint**. Bring your own aligned BraTS 2020 MRI files. The browser downloads the ONNX FP32 model (about 98 MB) on first use and processes the MRI files locally.

1. Click **Nạp ca MRI**, then **Chọn tệp MRI** or drag and drop the four files for one case. Use the same case ID with the suffixes `_flair`, `_t1`, `_t1ce` and `_t2` followed by `.nii` or `.nii.gz`.
2. Optionally add the matching `_seg` file to compare predictions with the reference mask and see Dice scores per slice. Without labels, the viewer displays predictions and leaves Dice blank.
3. Click **Nạp ca MRI** to confirm. Once the prediction appears, use the slider to browse slices.

The [local Python viewer](#local-mri-viewer) requires `outputs/exp041/best_model.pth`. You can skip the setup and training steps below when using the online demo.

## Quickstart

```bash
git clone https://github.com/DucPh4t/BraTS-Brain-Tumor-Segmentation.git
cd BraTS-Brain-Tumor-Segmentation
```

Install dependencies using the [steps for your OS](#hardware-and-os-setup), then set `data.root_dir` in `configs/exp041.yaml` to your [BraTS 2020 dataset folder](#dataset-setup).

### Exp041 training RAM

The default cache for 294 training and 36 validation cases uses about **25 GiB of system RAM**. The model and other processes need additional memory. This estimate applies to training on the full split.

On machines with 8 or 16 GB of RAM, change `cache_volumes: true` to `cache_volumes: false` under `data:` in [configs/exp041.yaml](configs/exp041.yaml). Keep the existing indentation. Loading volumes from disk on demand reduces memory use but can slow down training.

### Train and evaluate Exp041

```bash
python main.py --config configs/exp041.yaml --mode train
python main.py --config configs/exp041.yaml --mode eval
```

Evaluation uses `outputs/exp041/best_model.pth` created during training. Model weights are not included in the repository. For session-limited training, see [Usage](#usage).

## Dataset Setup

BraTS datasets are not included in this repository because they require official access and separate dataset terms. Download the datasets from the official BraTS distribution channels, then place or mount them locally.

For BraTS 2020, training, evaluation and visualization accept `.nii` and `.nii.gz` in the same case folder. If both exist for the same channel, the loader reads `.nii` first. Use the standard `<case>_seg` filename for labels to avoid ambiguity.

Expected layout:

```text
data/
  BraTS2020/
    name_mapping.csv
    BraTS20_Training_001/
      BraTS20_Training_001_flair.nii.gz
      BraTS20_Training_001_t1.nii.gz
      BraTS20_Training_001_t1ce.nii.gz
      BraTS20_Training_001_t2.nii.gz
      BraTS20_Training_001_seg.nii.gz
    ...
  BraTS2023_GLI/
    BraTS-GLI-00000-000/
      BraTS-GLI-00000-000-t2f.nii.gz
      BraTS-GLI-00000-000-t1n.nii.gz
      BraTS-GLI-00000-000-t1c.nii.gz
      BraTS-GLI-00000-000-t2w.nii.gz
      BraTS-GLI-00000-000-seg.nii.gz
    ...
```

Keep the original `name_mapping.csv` next to the case folders to reproduce the HGG/LGG stratified split used by `exp041`. The loader falls back to groups derived from sorted subject IDs when no mapping is available.

On Kaggle, replace the `KAGGLE_PATH` placeholder in `data.root_dir` with the mounted folder that directly contains the case folders, for example:

```yaml
data:
  root_dir: "/kaggle/input/brats2020-training-data/MICCAI_BraTS2020_TrainingData"
```

## Hardware and OS Setup

Use Python 3.10 or newer. Install a CUDA-enabled PyTorch build for NVIDIA GPU training. On Apple Silicon, the pipeline uses MPS when available; start with a lighter 2D experiment if memory is limited.

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows Command Prompt:

```cmd
python -m venv venv
venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

On Kaggle or Colab, enable an NVIDIA GPU runtime, keep its CUDA-enabled PyTorch, and run `python -m pip install -r requirements.txt` from the repository root. In a notebook, use `!` for shell commands and `%cd` to change the working directory across cells.

### Exp044 on NVIDIA GPUs

Use Linux with an NVIDIA GPU and CUDA-enabled PyTorch and torchvision. Install the base dependencies above, then install the [Mamba dependency](requirements-mamba.txt) in the same environment. Other models do not require Mamba.

```bash
python -m pip install -r requirements-mamba.txt --no-build-isolation
python -c "import torch; from mamba_ssm import Mamba; assert torch.cuda.is_available()"
cp configs/exp044.yaml exp044_run.yaml
```

In the copy, set `data.root_dir` to the BraTS 2020 folder containing `name_mapping.csv` and set `exp_name` to `exp044_run` to keep the archived results separate. Training requires the ImageNet weights for ResNet34 to be cached or downloadable.

```bash
python main.py --config exp044_run.yaml --mode train
python main.py --config exp044_run.yaml --mode eval
```

Evaluation uses `outputs/exp044_run/best_model.pth` by default. To evaluate an existing checkpoint instead, set `evaluation.checkpoint_path` in the copy. See [Exp044 verification](docs/EXP044.md) for the separate, read-only check of the original results.

## Local MRI viewer

The demo uses the existing **Exp041** checkpoint. Import a preprocessed BraTS 2020 case folder and select an axial slice to view predicted WT, TC, and ET masks. You can switch modalities, toggle regions, and adjust the overlay opacity. The Dice values in the viewer apply to the selected slice.

Install the project dependencies, place the checkpoint at `outputs/exp041/best_model.pth`, and start the viewer from the repository root:

```bash
python -m web_demo.app
```

Open [BraTS Viewer](http://127.0.0.1:8876) and choose one case folder. For local testing, copy case folders you already have access to into `demo_cases/`. Each folder must provide aligned BraTS NIfTI files ending in `_flair`, `_t1`, `_t1ce`, and `_t2` with extension `.nii` or `.nii.gz`. Include `_seg` to display a reference mask and slice Dice. Use `--device cpu` for CPU inference and `--port` to change the local port.

![BraTS Viewer showing prediction and reference masks on the same MRI slice](https://raw.githubusercontent.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/main/outputs/figures/brats_viewer_exp041.png)

### Browser inference with ONNX FP32

To use the hosted version, follow the [online demo instructions](#online-demo). The steps below are for building your own copy from an Exp041 checkpoint.

The browser build runs Exp041 with ONNX Runtime Web (WASM). It reads the selected NIfTI files locally and keeps the existing WT, TC, ET channel order and strict `> 0.5` threshold. The static build contains the exported model and runtime files. MRI files and labels remain on the user's device.

Install the [ONNX export dependencies](requirements-onnx.txt) after the base dependencies. From the repository root, export with one or more local case folders to compare the masks against PyTorch. The browser build also requires Node.js and npm.

```sh
python -m pip install -r requirements-onnx.txt
python -m scripts.export_exp041_onnx outputs/exp041/exp041.onnx demo_cases/BraTS20_Training_244
npm --prefix web_demo/browser ci
npm --prefix web_demo/browser run build
python -m http.server 8765 --bind 127.0.0.1 --directory web_demo/browser/dist
```

Open [the local browser viewer](http://127.0.0.1:8765) and choose a BraTS case folder. Deploy only the generated `web_demo/browser/dist` directory as a static site.

## Project Structure

```text
.
├── configs/                  # 44 experiment YAML files (exp001–exp044)
├── docs/                     # Configuration guide, ablation results, evaluation report
├── main.py                   # Train/eval entry point
├── scripts/                  # Evaluation, plotting, visualization, and audit tools
├── web_demo/                 # Local MRI slice and segmentation viewer
├── src/
│   ├── data/                 # BraTS dataset loaders and preprocessing
│   ├── engine/               # Training and evaluation loops
│   ├── models/               # U-Net, Attention U-Net, ResNet34 U-Net, Mamba adapter
│   └── utils/                # Metrics, losses, post-processing, provenance
├── outputs/                  # Local run outputs and selected repository figures
├── requirements-mamba.txt     # Exp044 only
├── requirements-onnx.txt      # Browser model export and verification
├── requirements.txt
└── LICENSE
```

## Terminology and Metrics

### Tumor subregions

For BraTS 2020:

- **WT - Whole Tumor:** labels `1 + 2 + 4`
- **TC - Tumor Core:** labels `1 + 4`
- **ET - Enhancing Tumor:** label `4`

For BraTS 2023 GLI, label naming and filenames may differ from BraTS 2020. This repository handles BraTS 2023 through the dedicated dataset/evaluation code in [src/data/dataset_brats2023.py](src/data/dataset_brats2023.py) and [scripts/evaluate_brats2023.py](scripts/evaluate_brats2023.py).

### Metrics

Dice Similarity Coefficient:

$$
\text{Dice}(P, G) = \frac{2 |P \cap G|}{|P| + |G|}
$$

Hausdorff Distance 95th Percentile (HD95) measures boundary error in millimeters using the 95th percentile of surface distances.

For a region where both masks are empty, the evaluator reports Dice `1` and HD95 `0`. When exactly one mask is empty, Dice is `0` and HD95 is set to the physical diagonal of the volume.

## Results

### BraTS 2020 evaluation

| Model or configuration | Config | WT Dice | TC Dice | ET Dice | Mean Dice | Mean HD95 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| U-Net 2D, sequential split | `Exp001` | 85.46% | 80.39% | 78.47% | 81.44% | 11.51 mm |
| Attention U-Net | `Exp017` | 90.47% | 84.40% | 77.33% | 84.07% | 9.07 mm |
| Shared/private fusion | `Exp020` | 91.00% | 85.62% | 78.21% | 84.94% | 11.23 mm |
| Three-slice shared/private fusion with TTA | `Exp027` | 88.49% | 81.30% | 75.83% | 81.87% | 12.74 mm |
| Shared/private fusion with regional heads and hierarchy loss | `Exp035` | 90.98% | 85.92% | 78.84% | 85.25% | 8.06 mm |
| **ResNet34 U-Net with hierarchy loss** | **`Exp041`** | 90.81% | 86.42% | 79.29% | **85.51%** | 10.84 mm |
| ResNet34 U-Net with weighted BCE | `Exp043` | 90.48% | 85.98% | 78.41% | 84.96% | **7.42 mm** |
| Five-slice Mamba adapter + ResNet34 U-Net | `Exp044` | 90.17% | 85.14% | 77.66% | 84.32% | 11.52 mm |

`Exp001` uses a different test set from the 39-case stratified split used by the other rows. `Exp041` had the highest mean Dice among the reported independent training runs. Selection on the same 39 cases may inflate the 85.51% estimate. A retrospective 3D evaluation on 36 validation cases ranked Exp041 first among four available checkpoints (84.77%).

`Exp043` is the primary comparison for `Exp041`. Mean Dice fell by 0.55 percentage points and mean HD95 fell by 3.42 mm. Case 307 accounts for most of the HD95 difference. Its ET mask received a penalty of 373.13 mm for `Exp041`, compared with 30.80 mm for `Exp043`. Neither prediction overlapped the reference ET.

### Cross-dataset evaluation on BraTS 2023 GLI

Exp041 was applied without fine-tuning. Comparing SHA-256 hashes of the voxel arrays showed that 356 cases matched BraTS 2020 in all four modalities, including 284 matches to training cases. Excluding those 356 cases left 895 with 87.18% mean Dice. Different scans or preprocessing can hide patient overlap.

| Evaluation set | WT Dice | TC Dice | ET Dice | Mean Dice | WT HD95 | TC HD95 | ET HD95 | Mean HD95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BraTS 2020 test split (39 cases) | 0.9081 | 0.8642 | 0.7929 | 0.8551 | 6.20 mm | 4.49 mm | 21.84 mm | 10.84 mm |
| BraTS 2023 GLI (1,251 cases) | 0.9017 | 0.8725 | 0.8261 | 0.8668 | 10.00 mm | 9.15 mm | 12.47 mm | 10.54 mm |

Both runs used a 0.5 threshold for WT, TC, and ET, with test-time augmentation (TTA), optional post-processing, and ET rescue disabled. Metrics are computed on reconstructed 3D volumes, not averaged across slices.

### Visualizations

<p align="center">
  <img src="https://raw.githubusercontent.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/main/outputs/figures/sampling_training_curves.png" width="48%" alt="Sampling training curves" />
</p>

**Exp022: axial predictions across 155 slices.** The Dice values shown on each frame are per-slice scores, not volumetric scores for the case.

<p align="center">
  <strong>BraTS20_Training_189</strong><br>
  <img src="https://raw.githubusercontent.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/main/outputs/figures/best_cases_gifs/BraTS20_Training_189_155slices.gif" width="90%" alt="Exp022 axial predictions across 155 slices for BraTS20 Training 189" />
</p>

<p align="center">
  <strong>BraTS20_Training_347</strong><br>
  <img src="https://raw.githubusercontent.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/main/outputs/figures/best_cases_gifs/BraTS20_Training_347_155slices.gif" width="90%" alt="Exp022 axial predictions across 155 slices for BraTS20 Training 347" />
</p>

## Known Failure Cases

Two recurring ET errors are missed very small regions and false positives in cases with no enhancing tumor:

| Case | Observation | Current behavior |
| :--- | :--- | :--- |
| `BraTS20_Training_307` | Ground-truth ET contains 32 voxels. | Several models segment WT and TC reasonably well but fail to overlap the true ET region, giving ET Dice `0.0`. |
| `BraTS20_Training_279` | Ground truth contains no ET. | Even a small false-positive ET prediction incurs the full-volume diagonal penalty for ET HD95. |

<p align="center">
  <img src="https://raw.githubusercontent.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/main/outputs/figures/exp017/bad_cases/BraTS20_Training_307/overlay.png" width="90%" alt="Exp017 failure case BraTS20 Training 307: tiny ET missed by prediction" />
</p>

**Exp017 example:** `BraTS20_Training_307` has ET Dice `0.0` despite substantially better WT and TC overlap.

## Experiment Roadmap

```mermaid
flowchart TD
    P1["Phase 1: Baselines and Sampling<br/>(Exp001-Exp008)"] --> P2["Phase 2: Loss, Optimization, Attention<br/>(Exp009-Exp017)"]
    P2 --> P3["Phase 3: Multi-Modal Stems and Fusion<br/>(Exp018-Exp033)"]
    P3 --> P4["Phase 4: Region Heads and Hierarchy Loss<br/>(Exp034-Exp039)"]
    P4 --> P5["Phase 5: ResNet34, loss calibration and context<br/>(Exp040-Exp044)"]
    P5 --> P6["Exp041 Evaluation on BraTS 2023 GLI"]
    P5 --> M["Exp044: five-slice Mamba comparison with Exp041"]
```

| Phase | Experiments | Main idea | Representative result |
| :--- | :--- | :--- | :--- |
| Baselines and sampling | `exp001`-`exp008` | 2D U-Net, normalization, fixed/weighted/oversampled slices | `exp004` reached 84.17% mean Dice |
| Loss and attention | `exp009`-`exp017` | Dice+BCE loss (`exp011`), then the same setup with AdamW plus LR schedulers, Attention U-Net | `exp017` reached 84.07% mean Dice |
| Multi-modal fusion | `exp018`-`exp033` | Modality-specific stems and shared/private fusion | `exp022` reached 85.15% mean Dice with TTA |
| Region hierarchy | `exp034`-`exp039` | WT/TC/ET heads and hierarchy consistency | `exp035` reached 85.25% mean Dice |
| ResNet34 trunk | `exp040`-`exp044` | ResNet34 encoder, hierarchy heads, BCE weighting and five-slice context | `exp041` reached 85.51% mean Dice |

## Model Design

[Exp044](configs/exp044.yaml) groups 20 input channels by modality. A [shared CNN–Mamba adapter](src/models/hybrid_mamba_unet.py) combines five adjacent slices per modality into four enriched central slices for the ResNet34 U-Net. The viewer continues to use the single-slice Exp041 model.

`Exp041` encodes the four MRI modalities from one axial slice with ResNet34. The U-Net decoder feeds regional heads for WT, TC and ET. `Exp043` uses the same architecture with BCE weights of 1.0, 1.2 and 1.5 for WT, TC and ET.

```mermaid
graph TD
    IN["Four MRI channels from one axial slice<br/>FLAIR, T1, T1ce, T2"] --> ENC["ResNet34 encoder"]
    ENC --> DEC["Decoder with skip connections"]
    DEC --> WT["WT head"]
    DEC --> TC["TC head"]
    DEC --> ET["ET head"]
    WT --> HIER["Hierarchy loss<br/>Penalize ET > TC or TC > WT"]
    TC --> HIER
    ET --> HIER
```

Hierarchy loss:

$$
\mathcal{L}_{\text{hier}} =
\frac{1}{N} \sum_{i=1}^{N}
\left[
\max(0, P_{\text{ET}, i} - P_{\text{TC}, i}) +
\max(0, P_{\text{TC}, i} - P_{\text{WT}, i})
\right]
$$

Total loss:

$$
\mathcal{L}_{\text{total}} =
w_{\text{dice}}\mathcal{L}_{\text{Dice}} +
w_{\text{bce}}\mathcal{L}_{\text{BCE}} +
w_{\text{hier}}\mathcal{L}_{\text{hier}}
$$

## Usage

### Pause and resume training

Use `--stop_epoch` to stop at a planned epoch boundary. The trainer saves `last_checkpoint.pth` at the end of each epoch.

```bash
python main.py --config configs/exp041.yaml --mode train --stop_epoch 10
```

For a new Kaggle session, export `outputs/exp041/` from the current session to persistent storage before it ends. Keep `last_checkpoint.pth`, `best_model.pth`, and their metadata together. In the next session, attach those files as input and replace the example path below with the actual mounted path. For a local run, use `outputs/exp041/last_checkpoint.pth` instead.

```bash
python main.py --config configs/exp041.yaml --mode train --resume_path "/kaggle/input/brats-checkpoints/exp041/last_checkpoint.pth"
```

Verify that the resume file exists before running: a missing path starts training from scratch. Keep the same dataset split and training config when resuming.

### Evaluate on BraTS 2023 GLI

```bash
python scripts/evaluate_brats2023.py --checkpoint outputs/exp041/best_model.pth --config configs/exp041.yaml --dataset_root "path/to/BraTS2023_GLI"
```

Use `--max_subjects 5` for a short smoke run. To require a verified non-overlap cohort, pass the JSON from [the overlap audit script](scripts/audit_brats_overlap.py) as `--overlap-audit` and add `--require-clean-audit`.

### Plot training curves

Run from the repository root after generating `outputs/<experiment>/history.json` files.

```bash
python scripts/plot_training_curves.py
```

### Visualize predictions

Run these commands from the repository root. Set `--data-dir` to the folder containing the BraTS 2020 case folders (default `data/BraTS2020`). The first two scripts load `outputs/<experiment>/best_model.pth` for Exp020, Exp035, Exp041 and Exp043. The outlier script only needs Exp020.

```bash
python scripts/visualize_best_cases.py --data-dir "data/BraTS2020"
python scripts/visualize_hard_cases.py --data-dir "data/BraTS2020"
python scripts/visualize_outliers.py --data-dir "data/BraTS2020"
```

## Scripts

| Script | Purpose |
| :--- | :--- |
| [scripts/audit_experiments.py](scripts/audit_experiments.py) | List all configurations and summarize available local metrics. |
| [scripts/verify_exp044.py](scripts/verify_exp044.py) | Verify the original local checkpoint, split and evaluation logs. Requires the private archive. |
| [scripts/evaluate_brats2023.py](scripts/evaluate_brats2023.py) | Evaluate a trained checkpoint on BraTS 2023 GLI. |
| [scripts/plot_training_curves.py](scripts/plot_training_curves.py) | Plot training history curves from experiment outputs. |
| [scripts/visualize_best_cases.py](scripts/visualize_best_cases.py) | Visualize high-performing segmentation cases. |
| [scripts/visualize_hard_cases.py](scripts/visualize_hard_cases.py) | Inspect difficult cases and failure modes. |
| [scripts/visualize_outliers.py](scripts/visualize_outliers.py) | Generate outlier visualizations. |
| [scripts/audit_brats_overlap.py](scripts/audit_brats_overlap.py) | Check possible subject identifier overlap between BraTS datasets. |
| [scripts/download_brats2023.py](scripts/download_brats2023.py) | Helper script for BraTS 2023 data preparation when access is available. |

## Reproducibility Notes

Run `python -m unittest discover -s tests` to check NIfTI loading with synthetic data. The submission ZIP includes the code and tests. Illustrations and analysis results linked on GitHub require internet access.

- Record the config, dataset version, seed, split, and preprocessing for each run. The default seed is `42` unless overridden.
- Keep the checkpoint and metrics JSON together. Record any threshold, TTA, or post-processing changes when comparing runs.

## Limitations

- Most experiments are 2D or 2.5D rather than full 3D, which reduces memory cost but may lose some volumetric context.
- Multiple configurations were compared on the same 39 internal test cases, with few independent runs per setting. Sensitivity to the seed remains unquantified.
- The BraTS 2023 scores describe the evaluated cases. Patient overlap with BraTS 2020 remains unverified.
- Very small ET regions can be missed, and false positives on ET-empty cases can heavily affect mean HD95. See [Known Failure Cases](#known-failure-cases).

## License

This project is released under the [MIT License](LICENSE).
