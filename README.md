# Structure-Guided Machine Learning for SARS-CoV-2 Fusion Inhibitor Peptide Design

Code and data accompanying the manuscript:

> **Computational Design of SARS-CoV-2 Fusion Inhibitor Peptides Through Structure-Guided Machine Learning**  
> Subhomoi Borkotoky  
> Kusuma School of Biological Sciences, Indian Institute of Technology Delhi, New Delhi, India

## Overview

This repository implements a structure-guided machine learning pipeline for optimizing coronavirus HR2-derived peptide fusion inhibitors targeting the SARS-CoV-2 spike S2 heptad repeat 1 (HR1) domain. The workflow combines:

1. **Data curation and structure-aware augmentation** (`step1_generate_embeddings.py`) — Curates 62 unique coronavirus fusion inhibitor peptides and generates 84 conservative single-point mutants in the `< 50 nM` regime (146 training samples total).
2. **Feature engineering and ensemble regression** (`step2_train_predictor.py`) — Integrates 50 PCA-reduced ESM-2 (`facebook/esm2_t33_650M_UR50D`) embeddings, 11 physicochemical descriptors, and 6 structure-informed features (67 features total) to train an 8-model regression ensemble with leakage-free 5-fold cross-validation.
3. **Constrained mutational scanning and diversity selection** (`step3_enhanced_generation.py`) — Performs structure-guided single- and double-mutant generation on 8 experimentally validated parent scaffolds (`IC50`: 10–100 nM), applies physicochemical and prediction-uncertainty (`SD ≤ 10.0 nM`) filters, and prioritizes diverse lead candidates (`V01`–`V06`) via ESM-2 cosine similarity (`< 0.92`).
4. **Consensus structural validation summary** (`plot_abcfold_combined_si.py`) — Parses AlphaFold 3 and Chai-1 outputs from ABCFold (`index.html` and `*_confidences.json`) to generate `ABCFold_metrics_summary.csv` and Supplementary Figure S1.

## Repository Structure

```text
.
├── step1_generate_embeddings.py     # Step 1: Data cleaning, QC, and augmentation
├── step2_train_predictor.py         # Step 2: ESM-2 + structural features and ensemble training
├── step3_enhanced_generation.py     # Step 3: Variant generation, screening, and selection
├── plot_abcfold_combined_si.py      # Supplementary Figure S1 and ABCFold metrics parser
├── data/
│   ├── merged_dataset_ML_READY_v3.csv
│   ├── model_comparison.csv
│   ├── top30_enhanced_variants.csv
│   ├── all_variants_enhanced.csv
│   └── ABCFold_metrics_summary.csv
├── requirements.txt
└── LICENSE
