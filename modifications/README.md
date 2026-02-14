## Reviewer-response experiment scripts (non-invasive)

This folder contains standalone scripts to address common reviewer requests (multi-seed runs, basic significance testing, class-imbalance handling, and ablations) **without modifying the existing training code** in the repo.

If your YAML points `MODEL.PRETRAINED` to a checkpoint that doesn't exist on this machine, add `--no-pretrained`.

### Quick start (multi-seed)

Run a baseline across multiple seeds and summarize mean/std:

```bash
python modifications/run_multiseed.py \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/your/dataset_root \
  --seeds 0 1 2 3 4 \
  --variant token_fusion \
  --outdir ./output/modifications \
  --pretrain /path/to/metafg_2_inat21_384.pth
```

Then compare against an ablation (e.g., image-only) with paired bootstrap statistics:

```bash
python modifications/run_multiseed.py \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/your/dataset_root \
  --seeds 0 1 2 3 4 \
  --variant image_only \
  --outdir ./output/modifications

python modifications/compare_runs.py \
  --a ./output/modifications/token_fusion/runs.jsonl \
  --b ./output/modifications/image_only/runs.jsonl \
  --metric val.acc
```

### Run multiple variants + configs (suite)

One command to run multiple variants sequentially, for 5 seeds each, and keep results separated under `--outdir`:

```bash
python -m modifications.run_suite \
  --data-root /path/to/your/dataset_root \
  --outdir ./output/suite \
  --variants token_fusion late_fusion early_fusion image_only \
  --exp configs/MetaFG_meta_0_224.yaml /path/to/metafg_0_1k_224.pth \
  --exp configs/MetaFG_meta_1_224.yaml /path/to/metafg_1_1k_224.pth \
  --exp configs/MetaFG_meta_2_224.yaml /path/to/metafg_2_1k_224.pth \
  --exp configs/MetaFG_meta_2_224.yaml /path/to/metafg_2_inat21_384.pth
```

### Variants / ablations supported

- `token_fusion`: uses your original `MetaFG_meta_*` (metadata as extra tokens) and respects YAML `MODEL.META_DIMS` + `MODEL.EXTRA_TOKEN_NUM`.
- `late_fusion`: image backbone + MLP metadata encoder fused at the classifier head.
- `early_fusion`: metadata projected to channels and concatenated to the RGB input (stem conv uses `in_chans=3+Cmeta`).
- `image_only`: image backbone only (no metadata).
- Metadata masking toggle: `--meta-mask-prob` and `--meta-mask-type` (constant/linear).
- Class imbalance: `--imbalance loss_weight` (class-weighted CE).

### Failure cases (misclassifications)

Generate per-sample predictions (path, true/pred, confidence) and then export the highest-confidence errors:

```bash
python modifications/run_multiseed.py \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/your/dataset_root \
  --seeds 0 \
  --variant token_fusion \
  --outdir ./output/modifications \
  --eval-only \
  --save-preds \
  --save-confusion

python modifications/summarize_failures.py \
  --preds-csv ./output/modifications/token_fusion/MetaFG_meta_2/token_fusion_seed0/val_preds.csv \
  --topk 50
```

### One-command ablation grid

```bash
python modifications/ablation_grid.py \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root /path/to/your/dataset_root \
  --seeds 0 1 2 3 4 \
  --outdir ./output/modifications \
  --epochs 100
```

### Dataset expectations (for the *modifications* scripts)

By default these scripts use `--data-root` pointing to a folder with:

```
<data-root>/
  train/<class_name>/*.png
  val/<class_name>/*.png   (optional; falls back to `test/` if missing)
  test/<class_name>/*.png
```

Metadata is parsed from the filename suffix (same assumption as your existing loader):
`..._<gender><age>.png` or `..._<gender><age0>-<age1>.png` where `gender ∈ {M,F}`.

Class folders can be either numeric (e.g., `0/1/2`) like the original `graz` loader expects, or arbitrary names (mapped to 0..K-1 in sorted order).
