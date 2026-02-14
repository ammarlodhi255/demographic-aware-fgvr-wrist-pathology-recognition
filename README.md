# Demographic-Aware FGVR (Pediatric Wrist Radiographs) — Official Code

This repository contains the official implementation for our **demographic-aware fine-grained visual recognition (FGVR)** framework for **pediatric wrist abnormality recognition**. We build on the **MetaFormer / MetaFG** codebase and extend it with:

- **Multimodal fusion** of radiographs with **patient demographics** (age, sex)
- **Progressive metadata masking** during training to discourage shortcut learning
- Experiments on **two curated cohorts** derived from **GRAZPEDWRI-DX**:
  - **3-class**: *Fracture vs Bone Anomaly vs Soft Tissue*
  - **Binary**: *Fracture vs No Fracture*

## Upstream / Acknowledgements
This project is adapted from the official MetaFG (MetaFormer for FGVR) repository:

- Base repo: https://github.com/dqshuai/MetaFormer  
- Base paper: https://arxiv.org/abs/2203.02751

Please cite the MetaFormer/MetaFG work if you use the backbone implementation.

---

## What is in this repo

- Original MetaFG code (`main.py`, `models/`, `data/`, `configs/`).
- Demographic-aware research scripts in `modifications/`:
  - `train_eval.py`: single-run training/eval for variants.
  - `run_multiseed.py`: run multiple seeds and aggregate.
  - `run_suite.py`: run multiple variants/configs in one command.
  - `run_meta_ablation.py`: age/gender ablation experiments.
  - `compare_runs.py`, `bootstrap_ci.py`, `compute_mean_std.py`: statistics.
  - `analyze_failure_cases.py`, `summarize_failures.py`: failure-case analysis.

## Environment setup

Use the environment guide in `modifications/ENV_SETUP.md`.

Minimal package set used by current scripts:

```bash
conda create -n metafg_rr python=3.10 -y
conda activate metafg_rr
conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -U pip
pip install timm==1.0.22 yacs scikit-learn matplotlib seaborn pandas scipy pillow tensorboard termcolor pyyaml tqdm packaging
```

Optional:

```bash
pip install ultralytics
```

## Dataset format expected by `modifications/*`

```text
<data-root>/
  train/<class_name>/*.png
  val/<class_name>/*.png   # optional: falls back to test/ if missing
  test/<class_name>/*.png
```

- Class folders can be numeric (`0/1/2`) or names (mapped in sorted order).
- Metadata is parsed from filename suffix:
  - `..._<gender><age>.png`, e.g. `img123_M12.png`
  - `..._<gender><age0>-<age1>.png`, e.g. `img123_F10-14.png`
- Parsed metadata vector is `[age/19.0, gender_binary]` where `M=1`, `F=0`.

## Variants

Supported variants in `modifications/train_eval.py`:

- `token_fusion`: MetaFG metadata-token fusion (`MetaFG_meta_*`).
- `late_fusion`: image backbone + metadata MLP fused at classifier.
- `early_fusion`: metadata projected to channels and concatenated to input.
- `image_only`: image-only model (no metadata).

## Quick start

Train/eval one run:

```bash
python -m modifications.train_eval \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/new_split \
  --variant token_fusion \
  --seed 0 \
  --outdir output/modifications \
  --pretrain /path/to/metafg_2_inat21_384.pth \
  --save-best
```

Evaluate only from checkpoint:

```bash
python -m modifications.train_eval \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/new_split \
  --variant token_fusion \
  --seed 0 \
  --outdir output/eval \
  --eval-only \
  --no-pretrained \
  --opts MODEL.RESUME /path/to/best.pth \
  --save-preds \
  --save-confusion
```

Multi-seed run:

```bash
python -m modifications.run_multiseed \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/new_split \
  --variant token_fusion \
  --seeds 0 1 2 3 4 \
  --outdir output/multiseed \
  --pretrain /path/to/metafg_2_inat21_384.pth
```

Compare two conditions:

```bash
python -m modifications.compare_runs \
  --a output/multiseed/token_fusion/runs.jsonl \
  --b output/multiseed/image_only/runs.jsonl \
  --metric val.acc
```

Run metadata ablations:

```bash
python -m modifications.run_meta_ablation \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/new_split \
  --variant token_fusion \
  --seeds 0 1 2 3 4 \
  --outdir output/meta_ablation
```

Summarize high-confidence errors:

```bash
python -m modifications.summarize_failures \
  --preds-csv output/eval/MetaFG_meta_2/token_fusion_seed0/val_preds.csv \
  --topk 50
```

## Outputs

Runs are written under:

```text
<outdir>/<MODEL.NAME>/<variant>_seed<seed>/
```

Typical artifacts:

- `metrics.json`
- `best.pth` (if `--save-best`)
- `val_preds.csv` / `test_preds.csv` (if `--save-preds`)
- `val_confusion.csv` / `test_confusion.csv` (if `--save-confusion`)

## Legacy training path (original repo)

The original distributed entry point is still available in `main.py`. For this project’s demographic-aware experiments, prefer `modifications/train_eval.py` and companion scripts above.
