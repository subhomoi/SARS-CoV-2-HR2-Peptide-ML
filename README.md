# Structure-Guided Machine Learning for SARS-CoV-2 Fusion Inhibitor Peptide Design

Code and data accompanying the manuscript:

> **Computational Design of SARS-CoV-2 Fusion Inhibitor Peptides Through Structure-Guided Machine Learning**  
> Subhomoi Borkotoky  
> Kusuma School of Biological Sciences, Indian Institute of Technology Delhi, Hauz Khas, New Delhi – 110016, India

## Overview

This repository implements a structure-guided machine learning pipeline for optimizing coronavirus HR2-derived peptide fusion inhibitors targeting the SARS-CoV-2 spike S2 heptad repeat 1 (HR1) domain. The workflow consists of three sequential scripts:

1. **`step1_generate_embeddings.py`** — Curates 62 unique coronavirus fusion inhibitor peptides (`IC50`: 0.088–3,970 nM) and performs structure-aware data augmentation in the `< 50 nM` regime to generate 84 conservative single-point mutants (146 training samples total).
2. **`step2_train_predictor.py`** — Extracts 50 PCA-reduced ESM-2 (`facebook/esm2_t33_650M_UR50D`) embeddings, 11 physicochemical descriptors, and 6 structure-informed features (67 features total) to train an 8-model regression ensemble (Ridge, ElasticNet, Random Forest, Gradient Boosting, SVR, Kernel Ridge, MLP, and XGBoost) with leakage-free 5-fold cross-validation.
3. **`step3_enhanced_generation.py`** — Performs structure-guided single- and double-mutant generation on 8 experimentally validated parent scaffolds (`IC50`: 10–100 nM), enforces crystallographic HR1–HR2 binding constraints, applies physicochemical and prediction-uncertainty (`SD ≤ 10.0 nM`) filters, and prioritizes diverse lead candidates (`V01`–`V06`) via ESM-2 cosine similarity (`< 0.92`).

## Repository Structure

```text
.
├── step1_generate_embeddings.py     # Step 1: Data curation, QC, and augmentation
├── step2_train_predictor.py         # Step 2: Feature extraction and 8-model ensemble training