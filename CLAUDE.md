# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

YOLOv8 systematic learning project — 6-week dual-track (theory + hands-on) covering object detection fundamentals through deployment, centered on a "power distribution equipment defect recognition" use case.

## Commands

```bash
# Virtual environment (uv)
uv venv --python 3.12 && source .venv/bin/activate
uv sync                                          # install deps
uv add <pkg>                                     # add dependency
uv add --dev <pkg>                               # add dev dependency

# Run main script
python main.py

# Lint
ruff check .

# Quick CUDA verification
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# YOLOv8 quick test
yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg'
```

## Architecture

**Cloud-Local split**: Training runs on AutoDL (A100 40GB, ~¥7/h) to avoid local GPU constraints. ONNX export happens on either side. TensorRT engine build and FastAPI deployment happen exclusively on the local Homelab GPU (RTX 4060/4090), since TRT engines are tied to the specific GPU SM architecture and driver version.

**Data flow**: `data/raw/` (never uploaded) → labeling (X-AnyLabeling) → `data/yolo_dataset/` (tar + scp to AutoDL) → training on AutoDL → `best.pt` rsync back to local → ONNX export → TRT engine build (Homelab Docker container) → FastAPI service.

**Target directory structure** (not yet created, Week 0 task):
```
docs/           # theory notes (01-...md through 06-...md)
notebooks/      # Jupyter demos and error analysis
data/
  raw/          # original inspection images/videos (git-ignored)
  labeled/      # annotation outputs (XML/JSON)
  yolo_dataset/ # YOLO txt format + data.yaml
configs/        # data.yaml, hyperparameter yaml
scripts/        # frame extraction, dedup, format conversion, eval, training, benchmark
runs/           # ultralytics training outputs (git-ignored)
app/            # FastAPI inference service
deploy/         # Dockerfile + docker-compose.yaml
tests/          # test scripts
```

## Key Constraints

- **Python version**: Must be 3.11 or 3.12. The current `pyproject.toml` has `>=3.14` which is incompatible with torch/ultralytics — this is Week 0's first task.
- **Package manager**: `uv` only.
- **Commits**: Conventional Commits in English.
- **AutoDL rule**: All data/weights/runs go to `/root/autodl-tmp/` (persistent). System disk `/root/` is wiped on shutdown. Always append `os.system("shutdown -h now")` to training scripts.
- **TRT rule**: Never copy `.engine` files between machines. Always build on the deployment GPU.
- **Data rule**: `data/raw/` never goes to cloud. Only `data/yolo_dataset/` gets uploaded.

## Current State

The project was initialized with `uv init` and is at Week 0. The `pyproject.toml` needs its Python constraint fixed, the `.venv` needs rebuilding, and the directory skeleton needs creation. All detailed weekly plans live in `docs/plans/`.
