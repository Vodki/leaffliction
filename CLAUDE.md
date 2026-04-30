# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Leaffliction** — a computer vision pipeline for leaf disease classification. Four Python programs must be written from scratch:

| Program | Usage | Role |
|---|---|---|
| `Distribution.py` | `./Distribution.py <directory>` | Dataset analysis: pie chart + bar chart per plant type |
| `Augmentation.py` | `./Augmentation.py <image_path>` | Display 6 augmentation variants, save them alongside the original |
| `Transformation.py` | `./Transformation.py <image_path>` or `./Transformation.py -src <dir> -dst <dir> -mask` | Apply ≥6 plantCV transformations; display if single image, save to dst if directory |
| `train.py` | `./train.py <directory>` | Train a CNN on the augmented dataset, output a `.zip` with the model + data |
| `predict.py` | `./predict.py <image_path>` | Load saved model, display original + transformed image, print predicted class |

## Dataset Structure

```
images/
  Apple_Black_rot/   # 620 images
  Apple_healthy/     # 1647 images
  Apple_rust/        # 275 images  ← smallest class
  Apple_scab/        # 629 images
  Grape_Black_rot/   # 1178 images
  Grape_Esca/        # 1382 images
  Grape_healthy/     # 422 images
  Grape_spot/        # 1075 images
```

The dataset is **flat** (one directory per class directly under `images/`), unlike the nested `Plant/disease/` structure shown in the subject PDF. The class label is the directory name.

The dataset is **imbalanced** — Apple_rust has ~6× fewer images than Apple_healthy. Augmentation must balance all classes before training.

## Linting

```bash
flake8 <file.py>
# or: norminette_python <file.py>  (alias for flake8)
```

All Python code must pass flake8 with no errors.

## Key Technical Requirements

### Augmentation (Part 2)
- Display 6 types: Flip, Rotate, Skew, Shear, Crop, Distortion
- Save augmented files **in the same directory** as the original, with suffix: `image (1)_Flip.JPG`, `image (1)_Rotate.JPG`, etc.
- Augmented dataset must be delivered as `augmented_directory/` for evaluation

### Transformation (Part 3)
- Recommended library: **plantCV**
- Required transformations to display (min 6): Gaussian blur, Mask, ROI objects, Analyze object, Pseudolandmarks, Color histogram
- Single image path → display transformations interactively
- Directory path (`-src`/`-dst`/`-mask` flags) → save transformed images to dst

### Classification (Part 4)
- Train/validation split required; validation set must have **≥100 images**
- Validation accuracy target: **≥90%**
- Model + augmented images must be saved in a `.zip` file
- `predict.py` must show both the original image and a transformed version side by side, then print the predicted class name

## Submission

- Submit only your program files + `signature.txt`
- **Do NOT commit** `images/`, `leaves.zip`, or any dataset files
- Generate `signature.txt` on Linux: `sha1sum <dataset.zip> > signature.txt`
- The sha1 in `signature.txt` will be verified against your dataset during defense
