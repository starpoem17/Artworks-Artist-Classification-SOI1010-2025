# Artworks Artist Classification — SOI1010 2025

This repository contains my solution for the **Artworks Artist Classification SOI1010 2025** competition.

The project focuses on **multi-class artist classification from artwork images** and was used for my final submission that achieved **1st place in a Hanyang University internal Kaggle competition**.

---

## Overview

The goal of this project is to classify artwork images by artist.

Instead of relying only on standard supervised transfer learning, this repository follows a more structured pipeline:

1. **Self-supervised pretraining** on artwork images  
2. **Supervised finetuning** for artist classification  
3. **Ensemble-based inference** for the final submission  

This design was intended to improve representation quality in a domain where visual style, texture, composition, and brushwork can be important cues.

---

## Competition Result

- **Competition**: Artworks Artist Classification SOI1010 2025  
- **Platform**: Kaggle  
- **Type**: Internal competition at Hanyang University  
- **Final Standing**: **1st place**

---

## Main Approach

### 1. ConvNeXt V2 backbone
The core models in this repository are based on the **ConvNeXt V2** family.  
Different model scales were explored to balance representation power and training efficiency.

### 2. Self-supervised learning before finetuning
A central idea in this project was to learn domain-relevant visual representations from artwork images before downstream supervision.

The repository includes SSL configurations such as:

- **MoCo v2**
- **BYOL**
- **SimCLR**

The current main pipeline is built around **MoCo v2 pretraining**, followed by supervised finetuning.

### 3. Supervised finetuning
After SSL pretraining, the encoder is finetuned for artist classification.  
The training setup was designed to transfer useful visual features from the pretraining stage into the final classification task.

### 4. Ensemble inference and TTA
The final submission does not rely on a single checkpoint alone.  
This repository includes an **ensemble inference** setup with **multi-crop test-time augmentation (TTA)** to improve robustness and reduce single-model variance.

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