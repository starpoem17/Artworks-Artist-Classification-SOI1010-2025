# Artworks Artist Classification — SOI1010 2025

This repository contains my solution for the **Artworks Artist Classification SOI1010 2025** competition.

It was used for my final submission to a **Hanyang University internal Kaggle competition**, where I achieved **1st place**.

---

## Overview

The goal of this project is to classify artwork images by artist.

This was not a standard large-scale image classification setting. The dataset was both **small** and **severely imbalanced**, which made naive supervised training fragile:

- **Training images**: 5,311
- **Test images**: 600
- **Largest class**: *Vincent van Gogh* — 560 images
- **Smallest class example**: *Eugene Delacroix* — 19 images

This class distribution gap is substantial. In practice, that means a plain end-to-end classifier can easily overfit frequent artists while failing to learn stable representations for minority classes. Because of that, this project emphasized methods that are more robust in **low-data, long-tail settings** rather than relying only on straightforward supervised transfer learning.

The overall pipeline was:

1. **Self-supervised pretraining**
2. **Supervised finetuning**
3. **Ensemble-based inference with TTA**

---

## Competition Result

- **Competition**: Artworks Artist Classification SOI1010 2025
- **Platform**: Kaggle
- **Type**: Internal competition at Hanyang University
- **Final Standing**: **1st place**

---

## Why This Problem Was Difficult

This competition involved several practical difficulties:

### 1. Small dataset
With only 5,311 training images, the model could not rely on scale alone. Generalization had to come from better representation learning and a careful training pipeline.

### 2. Severe class imbalance
The number of images per artist varied dramatically. For example, one class had **560** images while another had only **19**. This makes optimization biased toward majority classes unless the training strategy explicitly accounts for imbalance.

### 3. Fine-grained visual recognition
Artist classification is not just object recognition. The model needs to distinguish subtle differences in:

- color usage
- composition
- stroke patterns
- texture
- recurring stylistic motifs

This makes representation quality especially important.

---

## Main Approach

### 1. ConvNeXt V2 backbone
The core models in this repository are based on the **ConvNeXt V2** family.

A strong image backbone was important because artist classification depends on subtle visual patterns rather than only coarse semantic content.

### 2. Self-supervised learning for low-data robustness
A key design choice was to avoid depending only on limited labeled data from the start.

Instead, the pipeline first uses **self-supervised learning (SSL)** to learn useful image representations before downstream finetuning. This is particularly helpful when the dataset is small and label efficiency matters.

The repository includes SSL-related experimentation such as:

- **MoCo v2**
- **BYOL**
- **SimCLR**

The main training pipeline is built around **MoCo v2 pretraining**, followed by supervised finetuning.

### 3. Loss design for imbalanced classification
Because the dataset is highly imbalanced, treating all optimization steps as if the class distribution were benign would be a mistake.

This repository uses a **focal-cosine style finetuning loss**, which is intended to make learning less dominated by easy majority-class examples and to encourage more discriminative feature geometry. This was one of the practical choices made to handle the long-tail nature of the dataset.

### 4. Ensemble inference with TTA
The final submission does not rely on a single checkpoint alone.

This repository includes **ensemble-based inference** combined with **multi-crop test-time augmentation (TTA)** to improve robustness and reduce sensitivity to any single training run or view of the image.

For a competition setting with a relatively small dataset, this kind of inference stabilization can matter.

---

## What Was Emphasized for the Small / Imbalanced Setting

A central point of this project is that the problem was approached as a **small-data, long-tail classification task**, not as a generic balanced image benchmark.

The following ideas were especially important:

- **SSL pretraining** to improve representation learning when labeled data is limited
- **Strong visual backbone** to capture subtle stylistic information
- **Imbalance-aware finetuning objective** rather than naive classification loss alone
- **Ensemble + TTA** to improve stability at inference time
- **Configuration-driven experimentation** to compare settings more systematically

In other words, performance did not come only from choosing a backbone. It came from treating data imbalance and sample scarcity as first-order problems.

---

## Repository Structure

```text
.
├── config/
│   ├── data/
│   ├── experiment/
│   ├── infer/
│   ├── loss/
│   ├── model/
│   ├── ssl/
│   ├── train/
│   ├── finetune.yaml
│   ├── predict.yaml
│   └── pretrain.yaml
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── inference/
│   ├── losses/
│   ├── models/
│   ├── training/
│   └── utils/
├── pyproject.toml
└── uv.lock
```

The repository is organized so that experiments can be controlled through configuration files rather than scattered hard-coded changes.

---

## Features

- **Hydra-based experiment management**
- **ConvNeXt V2 model variants**
- **Self-supervised pretraining pipeline**
- **Finetuning for downstream artist classification**
- **Focal-cosine style loss for downstream training**
- **Single-model and ensemble inference**
- **Multi-crop TTA for final prediction**
- **Notebook-based experimentation and analysis**
- **W&B-compatible experiment tracking**

---

## Environment

This project is managed with `pyproject.toml` and `uv.lock`.

Main dependencies include:

- Python 3.10+
- PyTorch
- torchvision
- Hydra
- pandas
- matplotlib
- W&B

Example setup:

```bash
uv sync
```

---

## Running the Project

The repository is structured around three main stages.

### 1. Self-supervised pretraining

```bash
uv run python -m src.training.pretrain
```

### 2. Supervised finetuning

```bash
uv run python -m src.training.finetune
```

### 3. Prediction / submission generation

```bash
uv run python -m src.inference.predict
```

The main settings can be adjusted through:

- `config/pretrain.yaml`
- `config/finetune.yaml`
- `config/predict.yaml`

---

## Practical Takeaways

This project reinforced several practical lessons:

### 1. Small-data classification is mostly a representation problem
When the dataset is limited, better representation learning often matters more than simply training longer.

### 2. Imbalance must be treated explicitly
A class distribution such as **560 vs. 19** is too extreme to ignore. If the training objective and evaluation strategy do not account for that, the model can appear strong while underperforming on minority classes.

### 3. Final leaderboard performance benefits from inference robustness
In tight competition settings, **ensemble inference** and **TTA** can provide a meaningful improvement over relying on a single run.

### 4. Better performance does not necessarily come from more complexity alone
For this kind of task, additional modules only help if they improve generalization under low-data and long-tail conditions.

---

## Possible Next Improvements

There are several directions that seem promising for future work.

### 1. bf16 training
Using **bf16 mixed precision** could improve throughput and memory efficiency, making it easier to run broader sweeps over resolution, augmentation, and backbone size.

### 2. MAE as an SSL method
The current project includes SSL directions such as MoCo v2, BYOL, and SimCLR. A natural next step would be to test **MAE-style self-supervised learning**.

For artwork images, MAE could be interesting because it forces the model to reconstruct missing visual structure and may help learn patch-level style information more effectively.

### 3. ViT-based models
This repository is centered on **ConvNeXt V2**, but **Vision Transformer (ViT)** variants are also worth testing.

Artist classification may benefit from transformer-based models that capture global composition differently from CNN-style backbones.

### 4. Heterogeneous ensemble
Another plausible direction is to build an ensemble from **architecturally different model families**, not just multiple variants of the same family.

For example:

- ConvNeXt V2
- ViT
- SSL-pretrained and differently finetuned models

A **heterogeneous ensemble** is often more useful than an ensemble of highly similar models because diversity matters.

### 5. More systematic long-tail analysis
Further gains would likely require tighter analysis rather than only adding more components. Useful follow-up work would include:

- confusion analysis for visually similar artists
- minority-class error analysis
- ablations across SSL methods
- backbone-by-resolution comparisons
- validation of whether ensemble diversity is actually improving weak classes

These should be treated as **plausible research directions**, not guaranteed improvements.

---

## Notes

Because this was a **Hanyang University internal competition**, some resources or leaderboard details may not be fully public.

This repository is intended to document both:

1. the final competition solution, and  
2. the broader experimentation process behind it

---

## Acknowledgment

This project was developed for the **Artworks Artist Classification SOI1010 2025** competition and used for a submission to a **Hanyang University internal Kaggle competition**, where it achieved **1st place**.
