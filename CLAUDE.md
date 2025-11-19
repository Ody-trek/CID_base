# CLAUDE.md - AI Assistant Guide for CID_base

## Project Overview

**CID_base** is a production-ready pose estimation framework built on MMPose (OpenMMLab). It implements "Contextual Instance Decouple" (CID) for robust multi-person pose estimation and supports 45+ datasets across humans, animals, hands, faces, and 3D body meshes.

### Technology Stack
- **Language:** Python 3.6+
- **Deep Learning:** PyTorch (>=1.3) + MMCV 1.3.17
- **Base Framework:** MMPose (OpenMMLab)
- **Architecture:** Modular registry-based pattern
- **Container:** Docker (PyTorch 1.6 + CUDA 10.1)

### Repository Statistics
- **298 Python files** | 320 total files | ~2.3 MB
- **40 Backbone architectures**
- **13 Pose detection models**
- **17 Output heads**
- **60+ Dataset implementations**
- **40+ Configuration files**

---

## Codebase Structure

```
CID_base/
├── models/           (942 KB) - Neural network architectures
│   ├── backbones/            - Feature extraction networks (40 models)
│   ├── detectors/            - Pose estimation paradigms (13 models)
│   ├── heads/                - Output prediction layers (17 types)
│   ├── losses/               - Training loss functions (7 types)
│   ├── necks/                - Feature aggregation layers (4 types)
│   ├── misc/                 - Utility layers and components
│   └── utils/                - Model helper functions
│
├── datasets/         (750 KB) - Data handling and loading
│   ├── datasets/             - 60+ dataset implementations
│   ├── pipelines/            - Data augmentation transforms (9 types)
│   └── samplers/             - Custom data samplers
│
├── core/             (236 KB) - Core functionality
│   ├── evaluation/           - Metrics and evaluation protocols
│   ├── post_processing/      - Temporal filters, NMS, refinement
│   ├── visualization/        - Result visualization utilities
│   ├── camera/               - Camera projection and 3D conversion
│   ├── bbox/                 - Bounding box operations
│   ├── fp16/                 - Mixed precision training utilities
│   ├── optimizers/           - Custom optimizers
│   └── utils/                - General utilities
│
├── configs/          (322 KB) - Configuration files
│   ├── _base_/               - Base configurations (datasets, models, schedules)
│   └── body/                 - Task-specific configs (2D, 3D, mesh)
│
├── tools/            (140 KB) - Scripts and utilities
│   ├── train.py              - Training script
│   ├── test.py               - Testing/evaluation script
│   ├── analysis/             - Performance analysis tools
│   ├── dataset/              - Dataset conversion utilities
│   ├── deployment/           - ONNX export, TorchServe setup
│   └── misc/                 - Benchmarking, debugging tools
│
├── docker/           (14 KB)  - Containerization
│   ├── Dockerfile            - Main Docker image
│   └── serve/                - TorchServe deployment image
│
└── requirements/     (8.5 KB) - Dependency specifications
    ├── runtime.txt           - Core runtime dependencies
    ├── build.txt             - Build-time dependencies
    ├── tests.txt             - Testing dependencies
    ├── optional.txt          - Optional features
    └── ...                   - Other specialized requirements
```

---

## Key Components and Architecture

### 1. Registry Pattern
CID_base uses MMPose's registry system for dynamic component registration:

- **BACKBONES** - Feature extractors (ResNet, HRNet, Swin, ViT, etc.)
- **HEADS** - Output prediction layers (heatmap, regression, decouple heads)
- **LOSSES** - Training objectives (MSE, BCE, focal, adaptive wing loss)
- **DETECTORS** - Top-level model classes (TopDown, BottomUp, Interhand3D, etc.)
- **NECKS** - Feature pyramid networks and aggregators
- **DATASETS** - Dataset implementations
- **PIPELINES** - Data transformation operations

### 2. Model Architecture Paradigms

#### Top-Down Approach
- Detect person → Estimate pose for each person
- Location: `models/detectors/top_down.py`
- Config: `configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/`

#### Bottom-Up Approach
- Detect all keypoints → Group into individuals
- Location: `models/detectors/bottom_up.py`
- Config: `configs/body/2d_kpt_sview_rgb_img/associative_embedding/`

#### CID (Contextual Instance Decouple)
- Main contribution of this repository
- Decouples instance-specific and context features
- Location: `models/detectors/` and `models/heads/`

#### 3D Pose Estimation
- 2D-to-3D lifting or direct 3D prediction
- Location: `models/detectors/pose_lifter.py`, `models/detectors/interhand_3d.py`

#### Mesh Recovery
- SMPL body mesh reconstruction
- Location: `models/detectors/mesh.py`

### 3. Supported Datasets

| Category | Datasets | Configuration Location |
|----------|----------|----------------------|
| **Human Body 2D** | COCO, MPII, AIC, CrowdPose, OCHuman, PoseTrack | `configs/_base_/datasets/` |
| **Human Body 3D** | H3.6M, MPI-INF-3DHP, Panoptic | `configs/_base_/datasets/` |
| **Hand** | InterHand2D/3D, FreiHAND, OneHand10K, Panoptic | `datasets/datasets/hand/` |
| **Face** | 300W, AFLW, WFLW, COFW | `datasets/datasets/face/` |
| **Animal** | AP-10K, Animal Pose, Horse-10, Macaque, Locust, Zebra | `datasets/datasets/animal/` |
| **Mesh** | Human3.6M+SMPL, MoSh, 3DPW | `datasets/datasets/mesh/` |

### 4. Data Pipeline

Data transformations are defined in `datasets/pipelines/`:

```python
# Common pipeline stages:
1. LoadImageFromFile     - Read images
2. TopDownAffine         - Crop and transform
3. ToTensor              - Convert to tensor
4. NormalizeTensor       - Normalize pixel values
5. Collect               - Package data for model
6. TopDownGenerateTarget - Generate heatmaps/targets
```

---

## Development Workflows

### Training a Model

```bash
# Single GPU
python tools/train.py <config_file> [--work-dir <output_dir>]

# Multi-GPU (distributed)
bash tools/dist_train.sh <config_file> <num_gpus> [--work-dir <output_dir>]

# Resume from checkpoint
python tools/train.py <config_file> --resume-from <checkpoint_file>

# With FP16 mixed precision
python tools/train.py <config_file> --fp16
```

**Key files:**
- `tools/train.py` - Main training script
- `tools/dist_train.sh` - Distributed training wrapper

### Testing and Evaluation

```bash
# Single GPU
python tools/test.py <config_file> <checkpoint_file> [--eval <metrics>]

# Multi-GPU
bash tools/dist_test.sh <config_file> <checkpoint_file> <num_gpus> [--eval <metrics>]

# Save predictions
python tools/test.py <config_file> <checkpoint_file> --out <output_file>
```

**Common metrics:**
- `--eval mAP` - Mean Average Precision (COCO)
- `--eval PCK` - Percentage of Correct Keypoints (MPII, H3.6M)
- `--eval AUC EPE` - Area Under Curve, End Point Error (3D pose)

**Key files:**
- `tools/test.py` - Main testing script
- `core/evaluation/` - Evaluation metric implementations

### Configuration System

CID_base uses hierarchical Python-based configurations:

```python
# Typical config structure:
_base_ = [
    '../_base_/datasets/coco.py',      # Dataset config
    '../_base_/default_runtime.py'     # Runtime settings
]

# Model definition
model = dict(
    type='TopDown',
    backbone=dict(...),
    keypoint_head=dict(...)
)

# Training settings
optimizer = dict(type='Adam', lr=5e-4)
lr_config = dict(policy='step', step=[170, 200])
total_epochs = 210
```

**Base configurations:** `configs/_base_/`
- `datasets/` - Dataset definitions
- `models/` - Model architectures
- `schedules/` - Training schedules
- `filters/` - Post-processing filters

**Task configurations:** `configs/body/`, `configs/hand/`, etc.

### Docker Workflow

```bash
# Build image
docker build -t cid_base:latest -f docker/Dockerfile .

# Run container
docker run --gpus all -it -v /path/to/data:/data cid_base:latest

# TorchServe deployment
docker build -t cid_serve:latest -f docker/serve/Dockerfile .
```

---

## Testing and Evaluation

### Running Tests

The repository includes various analysis and testing tools:

```bash
# Analyze logs
python tools/analysis/analyze_logs.py <log_file>

# Get FLOPs and parameters
python tools/analysis/get_flops.py <config_file>

# Benchmark inference speed
python tools/analysis/speed_test.py <config_file> <checkpoint_file>
```

**Key directories:**
- `tools/analysis/` - Performance analysis scripts
- `core/evaluation/` - Evaluation protocols

### Evaluation Metrics

Metrics are implemented in `core/evaluation/`:
- **top_down_eval.py** - Top-down pose estimation metrics
- **bottom_up_eval.py** - Bottom-up pose estimation metrics
- **mesh_eval.py** - 3D mesh reconstruction metrics
- **pose3d_eval.py** - 3D pose estimation metrics

---

## Deployment

### ONNX Export

```bash
# PyTorch to ONNX
python tools/deployment/pytorch2onnx.py \
    <config_file> \
    <checkpoint_file> \
    --output-file <output.onnx>
```

**Location:** `tools/deployment/pytorch2onnx.py`

### TorchServe Deployment

```bash
# Create model archive
torch-model-archiver \
    --model-name pose_model \
    --version 1.0 \
    --serialized-file model.pth \
    --handler custom_handler.py

# Start TorchServe
torchserve --start --model-store model_store
```

**Location:** `docker/serve/`

### Post-Processing

Temporal smoothing filters for video pose estimation:

- **Gaussian Filter** - `core/post_processing/temporal_filters/gaussian_filter.py`
- **One Euro Filter** - `core/post_processing/temporal_filters/one_euro_filter.py`
- **Savitzky-Golay Filter** - `core/post_processing/temporal_filters/savitzky_golay_filter.py`
- **SmoothNet** - `core/post_processing/temporal_filters/smoothnet_filter.py`

---

## Key Conventions for AI Assistants

### 1. Code Organization Principles

- **Registry-based architecture:** All models, datasets, and pipelines are registered using decorators (`@BACKBONES.register_module()`)
- **Factory pattern:** Use builder functions (e.g., `build_backbone()`, `build_head()`) to instantiate components
- **Modular design:** Components are highly decoupled and can be mixed/matched via configs
- **Inheritance hierarchy:** Most classes inherit from MMPose base classes

### 2. File Naming Conventions

- **Models:** `{architecture_name}.py` (e.g., `hrnet.py`, `resnet.py`)
- **Configs:** `{model}_{dataset}_{settings}.py` (e.g., `hrnet_w32_coco_256x192.py`)
- **Datasets:** `{dataset_name}_dataset.py` (e.g., `coco_dataset.py`)
- **Tests:** `test_{module_name}.py`

### 3. Configuration Best Practices

- **Always use _base_ configs:** Inherit from base configs rather than duplicating code
- **Override minimally:** Only specify changed parameters in task configs
- **Document changes:** Add comments explaining non-standard settings
- **Validate paths:** Ensure data paths are correct before training

### 4. Code Modification Guidelines

When modifying code:

1. **Check registry:** Verify component is properly registered
2. **Update __init__.py:** Add new modules to `__init__.py` for imports
3. **Follow MMPose style:** Match existing code patterns and naming
4. **Add docstrings:** Document new classes/functions
5. **Test registration:** Ensure new components can be built from config

### 5. Common Pitfalls to Avoid

- **Don't hardcode paths:** Use config system for all paths
- **Don't skip registration:** All components must be registered
- **Don't break inheritance:** Maintain compatibility with base classes
- **Don't ignore config hierarchy:** Respect base config structure
- **Don't modify base configs directly:** Override in task-specific configs

### 6. When Adding New Features

**New Backbone:**
1. Create `models/backbones/{name}.py`
2. Inherit from `BaseBackbone`
3. Register with `@BACKBONES.register_module()`
4. Add to `models/backbones/__init__.py`
5. Create config in `configs/_base_/models/`

**New Dataset:**
1. Create `datasets/datasets/{category}/{name}_dataset.py`
2. Inherit from appropriate base class (e.g., `Kpt2dSviewRgbImgTopDownDataset`)
3. Register with `@DATASETS.register_module()`
4. Add to `datasets/datasets/__init__.py`
5. Create config in `configs/_base_/datasets/`

**New Loss:**
1. Create `models/losses/{name}_loss.py`
2. Inherit from `torch.nn.Module`
3. Register with `@LOSSES.register_module()`
4. Add to `models/losses/__init__.py`

### 7. Debugging Tips

- **Check registry:** Use `registry.get()` to verify components
- **Validate configs:** Run with `--validate` flag first
- **Print model:** Use `print(model)` to inspect architecture
- **Check dimensions:** Add shape prints in forward passes
- **Use ipdb:** Insert `import ipdb; ipdb.set_trace()` for debugging

### 8. Performance Optimization

- **Use FP16:** Add `--fp16` flag for mixed precision training
- **Distributed training:** Use `dist_train.sh` for multi-GPU
- **Gradient accumulation:** Set `update_interval` in config for large batches
- **Efficient backbones:** Prefer HRNet or EfficientNet for speed/accuracy tradeoff

---

## Common Tasks and Commands

### Quick Reference

```bash
# 1. Train a model on COCO
python tools/train.py configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/hrnet_w32_coco_256x192.py

# 2. Evaluate a checkpoint
python tools/test.py configs/body/.../hrnet_w32_coco_256x192.py work_dirs/.../latest.pth --eval mAP

# 3. Visualize predictions
python tools/test.py <config> <checkpoint> --show --show-dir vis_results

# 4. Convert dataset format
python tools/dataset/convert_coco.py --src-dir /path/to/coco --out-dir data/coco

# 5. Analyze training logs
python tools/analysis/analyze_logs.py work_dirs/exp/train.log.json --keys loss_kpt

# 6. Benchmark model
python tools/analysis/speed_test.py <config> <checkpoint> --batch-size 1

# 7. Export to ONNX
python tools/deployment/pytorch2onnx.py <config> <checkpoint> --output-file model.onnx

# 8. Distributed training (4 GPUs)
bash tools/dist_train.sh <config> 4
```

### Data Preparation

Dataset locations are typically organized as:

```
data/
├── coco/
│   ├── annotations/
│   ├── train2017/
│   └── val2017/
├── mpii/
│   ├── annot/
│   └── images/
├── h36m/
│   ├── annotations/
│   └── images/
└── ...
```

### Checkpoint Management

```bash
# Save checkpoint interval in config
checkpoint_config = dict(interval=10)  # Every 10 epochs

# Keep only latest N checkpoints
checkpoint_config = dict(interval=10, max_keep_ckpts=3)

# Load checkpoint
load_from = 'path/to/checkpoint.pth'

# Resume training
resume_from = 'path/to/checkpoint.pth'
```

---

## File Navigation Guide

### Quick File Finder

**Need to modify...**

| Task | File Location |
|------|--------------|
| Add new backbone | `models/backbones/{name}.py` + `models/backbones/__init__.py` |
| Add new dataset | `datasets/datasets/{category}/{name}_dataset.py` + `datasets/datasets/__init__.py` |
| Add new loss function | `models/losses/{name}_loss.py` + `models/losses/__init__.py` |
| Add new head | `models/heads/{name}_head.py` + `models/heads/__init__.py` |
| Change data augmentation | `datasets/pipelines/` or config file |
| Modify evaluation metric | `core/evaluation/` |
| Add post-processing | `core/post_processing/` |
| Create new config | `configs/{task}/{method}/{dataset}/{model}.py` |
| Training logic | `tools/train.py` |
| Testing logic | `tools/test.py` |

### Important Configuration Files

- **Base datasets:** `configs/_base_/datasets/`
- **Base models:** `configs/_base_/models/`
- **Training schedules:** `configs/_base_/schedules/`
- **Runtime settings:** `configs/_base_/default_runtime.py`

### Core Utility Modules

- **Transforms:** `core/post_processing/transforms.py`
- **Visualization:** `core/visualization/image.py`
- **Camera operations:** `core/camera/camera.py`
- **BBox operations:** `core/bbox/transforms.py`

---

## Dependencies and Requirements

### Core Dependencies (runtime.txt)

```
numpy
opencv-python
pillow
scipy
torchvision
matplotlib
json_tricks
munkres
xtcocotools>=1.12
chumpy
```

### Installation Steps

```bash
# 1. Install PyTorch (example for CUDA 10.1)
pip install torch==1.6.0 torchvision==0.7.0

# 2. Install MMCV
pip install mmcv-full==1.3.17 -f https://download.openmmlab.com/mmcv/dist/cu101/torch1.6.0/index.html

# 3. Install dependencies
pip install -r requirements/runtime.txt
pip install -r requirements/optional.txt  # For optional features

# 4. Install in development mode
pip install -e .
```

### Optional Dependencies

- **Albumentations:** Advanced data augmentation (`requirements/albu.txt`)
- **Testing:** PyTest and coverage tools (`requirements/tests.txt`)
- **Documentation:** Sphinx and related tools (`requirements/docs.txt`)

---

## Project-Specific Notes

### CID (Contextual Instance Decouple)

This is the main contribution of the repository. When working with CID:

- **Implementation:** Check `models/heads/` for CID-specific heads
- **Configs:** Located in `configs/body/2d_kpt_sview_rgb_img/cid/`
- **Key concept:** Separates instance-specific features from contextual features for better generalization

### MMPose Integration

CID_base builds on MMPose infrastructure:

- **Inherits:** Registry system, data pipelines, evaluation protocols
- **Extends:** Adds CID-specific components and datasets
- **Compatible:** Can use most MMPose pretrained models

### Multi-Task Support

The framework supports simultaneous training on multiple tasks:

- Body + Hand + Face pose estimation
- 2D + 3D pose estimation
- Pose + Mesh recovery

Check multi-task configs in `configs/` for examples.

---

## Version Control and Branching

### Current Branch
- Working on: `claude/claude-md-mi5jd9rnawqc2tgx-01CMowGKgsfJg3v9soARfjA6`
- All development should happen on this branch

### Git Workflow
- Commit frequently with clear messages
- Push changes with: `git push -u origin <branch-name>`
- Follow conventional commit format when possible

---

## Additional Resources

### Documentation Locations
- **Model docs:** Individual model files contain docstrings
- **Config examples:** `configs/` directory with `.md` files
- **Dataset formats:** Check `datasets/datasets/` for format specifications

### Getting Help
- Check MMPose documentation for base functionality
- Review config examples in `configs/`
- Examine existing implementations for patterns

---

## Summary for AI Assistants

When working with this codebase:

1. **Understand the registry pattern** - All components are registered and built dynamically
2. **Use configs extensively** - Configuration over code modification
3. **Follow MMPose conventions** - This extends MMPose, so maintain compatibility
4. **Test registration** - Ensure new components can be instantiated from config
5. **Respect modularity** - Keep components decoupled and reusable
6. **Document changes** - Add clear comments and docstrings
7. **Validate before training** - Check configs and data paths first
8. **Use provided tools** - Leverage scripts in `tools/` for common tasks

### Quick Mental Model

```
Config File → Registry → Builder → Component Instance → Model
     ↓
  Datasets
     ↓
  DataLoader
     ↓
  Training Loop → Checkpoints → Evaluation → Results
```

---

**Last Updated:** 2025-11-19
**Repository:** CID_base (MMPose-based Pose Estimation Framework)
**AI Assistant:** This document is specifically designed to help AI assistants navigate and contribute to this codebase effectively.
