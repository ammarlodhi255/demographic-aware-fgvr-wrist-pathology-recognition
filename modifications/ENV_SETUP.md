## Create a fresh conda env

This repo needs: `torch`, `torchvision`, `timm`, `yacs`, plus common scientific/python plotting deps.

### Option A (recommended): CUDA build via conda (CUDA 11.8)

```bash
conda create -n metafg_rr python=3.10 -y
conda activate metafg_rr

# PyTorch + CUDA
conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Python deps used by this repo + modifications scripts
pip install -U pip
pip install timm==1.0.22 yacs scikit-learn matplotlib seaborn pandas scipy pillow tensorboard termcolor pyyaml tqdm packaging
```

### Option B: CUDA build via pip (pick your CUDA wheel index)

Example for CUDA 11.8:

```bash
conda create -n metafg_rr python=3.10 -y
conda activate metafg_rr
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm==1.0.22 yacs scikit-learn matplotlib seaborn pandas scipy pillow tensorboard termcolor pyyaml tqdm packaging
```

### Option C: CPU-only (quick sanity checks)

```bash
conda create -n metafg_rr_cpu python=3.10 -y
conda activate metafg_rr_cpu
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm==1.0.22 yacs scikit-learn matplotlib seaborn pandas scipy pillow tensorboard termcolor pyyaml tqdm packaging
```

### Optional: YOLO11s-cls baseline

```bash
pip install ultralytics
```
