# Interpretable Medical Image Diagnosis via VLM-based Concept Alignment and Graph Reasoning [MICCAI2026 Early Accept]

Official implementation of **ConceptAlignE-G**, an interpretable diagnostic framework that integrates vision-language model (VLM) based concept alignment with graph reasoning for medical image classification.

## Overview

Deep learning has achieved remarkable accuracy in medical image analysis, yet clinical adoption is hindered by the "black-box" nature of conventional models. This repository provides the code for **ConceptAlignE-G**, which bridges the gap between deep feature representations and clinically meaningful imaging signs:

- **Concept-Aware Perception (CAP)**: A dedicated module that extracts sign-specific features and aligns them with clinical text embeddings in a shared visual-semantic space.
- **Sign-Image Graph Reasoning**: A dynamic graph convolutional network (GCN) that fuses image semantics, concept text knowledge, and predicted sign probabilities for disease classification.
- **Concept Intervention**: Clinicians can override predicted sign probabilities at inference time, and the updated values propagate through the graph to revise the final diagnosis without retraining.

## Model Architecture

<p align="center">
  <img src="figures/Fig1.svg" width="90%" alt="ConceptAlignE-G Framework">
</p>
<p align="center"><b>Figure 1.</b> Overview of the proposed ConceptAlignE-G framework.</p>

The framework consists of three stages:

1. **Feature Extraction**: BiomedCLIP text encoder extracts fixed semantic anchors for each imaging sign; the image encoder (fine-tuned ViT-Base) extracts global image representations.
2. **Concept-Aware Alignment**: A gated residual adapter (CAP) carves out a sign-specific subspace from the image feature before cross-modal alignment.
3. **Graph Reasoning**: Predicted sign probabilities serve as edge weights in a star-topology sign-image graph, processed by a GCN to produce the final diagnosis.

> For full architectural details, please refer to our paper.

## Implemented Models

| Model | Description | Code |
|-------|-------------|------|
| **ConceptAlignE-G** | Full framework with GCN reasoning | `ConceptCLIP/ConceptCLIP_MS` + `class_predict='GCN'` |
| **ConceptAlignE** | Ablation with linear layer replacing GCN | `ConceptCLIP/ConceptCLIP_MS` + `class_predict='FC'` |
| **BiomedSigLIP** | Ablation removing the CAP module | `ConceptCLIP/ConceptCLIP_MS` + `use_adapter=False` |
| **CBM** | Concept Bottleneck Model [Koh et al., 2020] | `CBM2d/CBM3d` |
| **CEM** | Concept Embedding Model [Zarlenga et al., 2022] | `CEM2d/CEM3d` |
| **CCBM** | Concept Complement Bottleneck Model | `CCBM2d/CCBM3d` |
| **ResNet50** | Black-box baseline | `ResNet2d/ResNet3d` |
| **DenseNet121** | Black-box baseline | `DenseNet2d/DenseNet3d` |

## Datasets

### 1. Breast Cancer Diagnosis (2D Ultrasound)
- **Dataset**: Public BrEaST dataset
- **Images**: 252 breast tumor ultrasound images (98 malignant, 154 benign)
- **Signs** (7 BI-RADS-based concepts):
  - Irregular Shape (IRS)
  - Not Circumscribed Margin (NCM)
  - Hypoechoic or Heterogeneous Echogenicity (HoHE)
  - Posterior Features (PF)
  - Hyperechoic Halo (HH)
  - Calcifications (CAL)
  - Skin Thickening (ST)
- **Split**: 5-fold cross-validation

### 2. Appendicitis Differentiation (3D CT)
- **Images**: CT scans from 1,156 acute appendicitis patients across 3 hospitals
- **Signs** (6 CT imaging signs):
  - Enlarged Ileocecal Lymph Nodes (EILN)
  - Thickening of the Cecal Wall (TCW)
  - Gas in the Appendix Cavity (GIC)
  - Gas Outside the Appendix Cavity (GOC)
  - Coproliths in the Appendix Cavity (CIC)
  - Fluid Around the Appendix (FLU)
- **Split**: Training (n=695) + Validation (n=259) from Center 1; External Test (n=202) from Centers 2 & 3

## Installation

```bash
pip install -r requirements.txt
```

### Pre-trained Weights

This framework is built on [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224). Please download the following files and place them under `BiomedCLIP/microsoft/checkpoints/`:

```
BiomedCLIP/microsoft/checkpoints/
├── open_clip_config.json
└── open_clip_pytorch_model.bin
```

## Quick Start

### Training

```bash
# 2D - Breast Cancer (ConceptAlignE-G)
cd train_2d
python train_conceptaligne_g.py

# 3D - Appendicitis (ConceptAlignE-G)
cd train_3d
python train_conceptaligne_g.py
```

> **Note**: Please update the data paths in each script (marked with `# TODO`) before running.

### Testing

```bash
# 2D
cd test_2d
python test_conceptaligne_g.py

# 3D
cd test_3d
python test_conceptaligne_g.py
```

### Concept Intervention

You can simulate clinician intervention by overriding predicted sign probabilities:

```bash
python intervene_2d.py
python intervene_3d.py
```

Modify the `ic_index` variable in the scripts to select which signs to intervene on.

## Interpretability Analysis

<p align="center">
  <img src="figures/Fig2.svg" width="90%" alt="Interpretability Analysis">
</p>
<p align="center"><b>Figure 2.</b> Representative cases and concept intervention examples.</p>

<p align="center">
  <img src="figures/Fig3.svg" width="70%" alt="Learned Decision Weights">
</p>
<p align="center"><b>Figure 3.</b> Learned linear decision weights for both tasks.</p>

## Repository Structure

```
.
├── config.py                 # Sign concept definitions and dataset configs
├── dataset_2d.py             # 2D ultrasound data loader (BrEaST)
├── dataset_3d.py             # 3D CT data loader (Appendix)
├── diy_fuction.py            # Evaluation metrics (AUC, ACC, SEN, SPE)
├── intervene_2d.py           # 2D concept intervention demo
├── intervene_3d.py           # 3D concept intervention demo
├── net/
│   ├── ConceptCLIP.py        # 2D concept alignment model
│   ├── ConceptCLIP_MS.py     # 3D multi-slice concept alignment model
│   ├── CLIPAdapter.py        # Concept-Aware Perception (CAP) module
│   ├── CBM2d.py / CBM3d.py
│   ├── CEM2d.py / CEM3d.py
│   ├── CCBM2d.py / CCBM3d.py
│   ├── ResNet2d.py / ResNet3d.py
│   ├── DenseNet2d.py / DenseNet3d.py
│   └── loss.py
├── train_2d/                 # 2D training scripts for all models
├── train_3d/                 # 3D training scripts for all models
├── test_2d/                  # 2D testing scripts for all models
└── test_3d/                  # 3D testing scripts for all models
```

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{hu2025conceptaligneg,
  title={Interpretable Medical Image Diagnosis via VLM-based Concept Alignment and Graph Reasoning},
  author={Hu, Yilan and Xie, Haoyu and Dan, Liang and Wei, Xinhua and Zhou, Hui and Zhou, Hong and Huang, Bingsheng},
  year={2026}
}
```


