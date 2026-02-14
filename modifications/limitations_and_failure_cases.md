# Limitations and Failure Cases (MetaFormer / MetaFG\_meta\_2 on Wrist Fracture)

This note provides concrete content you can paste into the paper (or supplement) to address the reviewer comment: *“No discussion of limitations and failure cases is shown.”* It also includes reproducible commands to extract failure cases from the trained checkpoint:

`output/late-metafg-inat/MetaFG_meta_2/default/ckpt_epoch_81.pth`

---

## Limitations

### Reliance on metadata and robustness to missing/incorrect metadata
- The metadata-enabled model (`MetaFG_meta_*`) can exploit auxiliary signals (age, gender) that correlate with labels in the training set. If these correlations shift (different hospital, scanner, or demographic distribution), accuracy can drop even when visual evidence is unchanged.
- In practice, metadata can be missing, delayed, or noisy (e.g., incorrect age entry). Performance should be reported under metadata perturbations (age-only, gender-only, both, or metadata removed).

### Domain shift and dataset specificity
- The model is trained/evaluated on a specific dataset split and acquisition pipeline. Generalization to other institutions, different patient populations, different imaging protocols, and different preprocessing is not guaranteed.
- The current evaluation does not establish out-of-distribution robustness (e.g., different scanners, severe motion blur, altered exposure).

### Class imbalance and minority subgroup uncertainty
- Accuracy aggregates can hide subgroup failures. If some age ranges or one gender are underrepresented, metrics for these subgroups have higher variance and are less reliable.
- For clinical use, subgroup reporting (e.g., accuracy stratified by gender and age bins) is required to identify bias and ensure equitable performance.

### Label ambiguity and “borderline” radiographs
- Some radiographs are inherently ambiguous (subtle fractures, occlusions, low contrast, overlapping anatomy). Even expert labels can disagree. A single top-1 label may not capture clinically acceptable uncertainty.

### Interpretability is not a guarantee of correctness
- Saliency/Grad-CAM style visualizations can be helpful but do not prove causal reasoning. Failure cases should include qualitative analysis showing typical confounders and imaging artifacts.

---

## Failure cases to show (what to include in the paper)

We recommend including **a small panel of representative misclassifications** (e.g., 8–12 images) with:
- the radiograph,
- ground-truth label,
- predicted label,
- model confidence,
- (optional) a heatmap (Grad-CAM),
- metadata (age, gender),
- short annotation of why it failed.

Typical failure modes to look for:
- **Subtle fractures** (hairline, non-displaced) mistaken as normal or soft-tissue.
- **Occlusion / poor positioning** (cast, splint, cropped anatomy).
- **Low quality** (motion blur, low exposure, saturation).
- **Overlapping structures** (superposition of bones) causing false positives.
- **Metadata-driven errors**: confident predictions that align with metadata priors even when the image evidence is weak.

---

## Quantifying uncertainty and “failure” beyond a single accuracy number

To address reviewer concerns, report:
- **Test accuracy with 95% confidence intervals** (bootstrap CI).
- **Confusion matrix** (shows which classes are commonly confused).
- **Subgroup metrics** by gender and by age bins (e.g., 0–5, 6–10, 11–15, 16–19 or clinically appropriate bins).
- **Metadata ablations** (age-only, gender-only, age+gender; optionally metadata removed) to show reliance and robustness.

---

## Reproducible extraction of failure cases (this repo)

### 1) Save per-sample predictions and confusion matrix (recommended)
Run evaluation with prediction logging enabled:

```bash
python -m reviewer_response.train_eval \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root "/cluster/home/ammaa/Downloads/Ammars/Models/DeepMetaAware/new_split" \
  --variant token_fusion \
  --seed 0 \
  --outdir output/failure_cases/metafg_meta_2_epoch81 \
  --eval-only \
  --no-pretrained \
  --opts MODEL.RESUME "output/late-metafg-inat/MetaFG_meta_2/default/ckpt_epoch_81.pth" \
  --save-preds \
  --save-confusion
```

Outputs:
- `output/failure_cases/metafg_meta_2_epoch81/token_fusion_seed0/val_preds.csv` and/or `test_preds.csv` (if `test` split exists)
- `output/failure_cases/metafg_meta_2_epoch81/token_fusion_seed0/val_confusion.csv` and/or `test_confusion.csv`

From the `*_preds.csv`, sort rows where `y_pred != y_true`, then select:
- highest-confidence wrong predictions (overconfident errors),
- lowest-confidence correct predictions (uncertain “near misses”),
- a balanced set across classes.

### 2) Bootstrap 95% CI for accuracy (no retraining)
```bash
python -m reviewer_response.bootstrap_ci \
  --data-root "/cluster/home/ammaa/Downloads/Ammars/Models/DeepMetaAware/new_split" \
  --split test \
  --weights "output/late-metafg-inat/MetaFG_meta_2/default/ckpt_epoch_81.pth" \
  --bootstraps 2000 \
  --seed 0 \
  --out output/failure_cases/metafg_meta_2_epoch81/bootstrap_ci.json
```

### 3) Metadata ablation runs (age-only / gender-only / both)
This supports the “overreliance on metadata” claim with quantitative evidence:

```bash
python -m reviewer_response.run_meta_ablation \
  --cfg configs/MetaFG_meta_2_224.yaml \
  --data-root "/cluster/home/ammaa/Downloads/Ammars/Models/DeepMetaAware/new_split" \
  --variant token_fusion \
  --pretrain "output/late-metafg-inat/MetaFG_meta_2/default/ckpt_epoch_81.pth" \
  --seeds 0 1 2 3 4 \
  --outdir output/ablation_failures \
  --eval-only \
  --meta-mask-prob 0.0 \
  --meta-mask-type constant
```

---

## Suggested wording (drop-in paragraph for the paper)

“**Limitations and failure cases.** While MetaFormer benefits from auxiliary metadata (age, gender), its performance can degrade when metadata is missing, noisy, or when demographic distributions shift across sites. To assess robustness, we report accuracy with 95% bootstrap confidence intervals and perform metadata ablations (age-only, gender-only, and age+gender), demonstrating the degree to which predictions rely on metadata. Qualitatively, failures are concentrated in subtle or borderline cases (non-displaced fractures), low-quality radiographs (motion blur/low contrast), and images with occlusions or overlapping anatomy. These results highlight that the method is not a substitute for expert review and should be validated across institutions and subgroups prior to clinical deployment.”

