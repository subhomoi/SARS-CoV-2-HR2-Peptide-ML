# SARS-CoV-2 HR2 Peptide ML

Python scripts for structure-guided machine learning, constrained mutational scanning, and prioritization of SARS-CoV-2 HR2-derived peptide fusion inhibitors.

## Overview

This repository contains the custom Python scripts used for the computational design and optimization of coronavirus HR2 fusion inhibitor peptides targeting the SARS-CoV-2 spike S2 heptad repeat 1 (HR1) domain, including:

- peptide dataset curation, quality control, and structure-aware data augmentation
- ESM-2 embedding extraction, physicochemical/structural feature engineering, and 8-model ensemble regression with leakage-free cross-validation
- structure-guided single- and double-mutant generation, physicochemical/uncertainty filtering, and diversity-based lead selection
- publication-style performance and distribution figure generation

The scripts are provided to support reproducibility of the computational analyses and associated figures described in the manuscript.

## Repository contents

```text
SARS-CoV-2-HR2-Peptide-ML/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── merged_dataset_ML_READY_v3.csv
│   ├── model_comparison.csv
│   ├── all_variants_enhanced.csv
│   └── top30_enhanced_variants.csv
├── step1_generate_embeddings.py
├── step2_train_predictor.py
└── step3_enhanced_generation.py
```

### `step1_generate_embeddings.py`

Performs dataset curation, quality control, IC50 distribution analysis, and structure-aware data augmentation.

The script executes:

- sequence deduplication and standard amino acid validation
- length filtering (15-85 aa) and statistical outlier removal (3x IQR)
- IC50 distribution analysis and figure generation (PNG and PDF)
- structure-aware conservative single-point augmentation for peptides with IC50 < 50 nM (5 variants per peptide, 85-115% parent IC50)

### `step2_train_predictor.py`

Extracts composite sequence-structure features and trains an eight-model regression ensemble with leakage-free 5-fold cross-validation.

The script computes:

- 50 PCA-reduced ESM-2 (`facebook/esm2_t33_650M_UR50D`) sequence embeddings
- 11 physicochemical descriptors (hydrophobicity, net charge with His weighted +0.5, molecular weight, length, and 7 residue-class fractions)
- 6 structure-informed features derived from the EK1-HR1 crystal structure (PDB: 7C53): EK1 critical-position match, salt-bridge potential, alpha-helix propensity, heptad-repeat hydrophobicity, charge clustering, and aromatic stacking
- 8 regression models (Ridge, ElasticNet, Random Forest, Gradient Boosting, SVR, Kernel Ridge, MLP, and XGBoost) with differential sample weighting for ultra-potent peptides
- pooled out-of-fold (OOF) cross-validation metrics with in-fold scaling and PCA

### `step3_enhanced_generation.py`

Performs structure-guided mutational scanning on experimentally validated parent scaffolds, applies developability and uncertainty filters, and selects diverse lead candidates.

The script executes:

- unweighted global alignment of each parent scaffold to EK1 (`Bio.pairwise2.align.globalxx`) to assign structural conservation priorities (Priority 0-5)
- systematic single-mutant generation (forbidding Priority 0-1 sites; restricting Priority 2 to conservative substitutions) and double-mutant combinations from top single mutants
- ensemble IC50 prediction with uncertainty filtering (`SD <= 10.0 nM`) and physicochemical filtering (`|net charge| <= 4`, maximum hydrophobic stretch `<= 5`, empirical stability penalty `< 40`)
- composite-score ranking and greedy diversity selection using ESM-2 cosine similarity (`< 0.92`)

**Important:** in the output CSV files (`all_variants_enhanced.csv` and `top30_enhanced_variants.csv`), the `Instability_Index` column stores the empirical physicochemical stability penalty (`|net charge| * 10 + |pI - 7| * 5`), where `net charge = (K + R + 0.5H) - (D + E)` and `pI` is the mean residue-level isoelectric point, rather than the Guruprasad dipeptide instability index.

---

## Requirements

Tested with Python 3.10.8 on Linux (CUDA-enabled GPU recommended for ESM-2 inference).

All Python dependencies are listed in `requirements.txt`.

## Installation

Clone the repository, create a Conda environment, and install the required packages:

```bash
git clone https://github.com/subhomoi/SARS-CoV-2-HR2-Peptide-ML.git
cd SARS-CoV-2-HR2-Peptide-ML

conda create -n peptide_ml python=3.10.8 -y
conda activate peptide_ml
pip install -r requirements.txt
```

Install PyTorch with the CUDA toolkit matching your GPU environment (CUDA 11.8 was used in this study).

---

# Step 1: Data curation and augmentation

## Input

Place the curated input dataset in the working directory:

- `merged_dataset_ML_READY_v3.csv`

## Usage

Run:

```bash
python step1_generate_embeddings.py
```

The main outputs used by downstream steps are:

```text
peptides_data.pkl
peptides_data_cleaned.csv
ic50_distribution_analysis.png
ic50_distribution_analysis.pdf
```

---

# Step 2: Feature extraction and ensemble training

## Input

Requires `peptides_data.pkl` generated by Step 1.

## Usage

Run:

```bash
python step2_train_predictor.py
```

The script outputs the trained ensemble, performance tables, and diagnostic plots:

```text
trained_models.pkl
model_comparison.csv
training_predictions.csv
training_performance.png
training_performance.pdf
```

---

# Step 3: Structure-guided variant generation and selection

## Input

Requires `peptides_data.pkl` (Step 1) and `trained_models.pkl` (Step 2) in the working directory.

## Usage

Run:

```bash
python step3_enhanced_generation.py
```

The default configuration screens 8 experimentally validated parent scaffolds (`IC50`: 10-100 nM), enforces EK1-aligned structural constraints, applies solubility and prediction-uncertainty (`SD <= 10.0 nM`) filters, and selects diverse leads at a cosine similarity threshold of `0.92`.

The resulting output tables are:

```text
all_variants_enhanced.csv
top30_enhanced_variants.csv
generation_summary_enhanced.csv
```

---

# Reproducibility

Random seeds, model hyperparameters, sample weights, structural priority definitions, and filtering thresholds are explicitly retained in each script.

The computational workflow can be summarized as:

```text
merged_dataset_ML_READY_v3.csv (62 curated peptides)
                    │
                    ▼
     Step 1: QC & structure-aware augmentation
                    │
                    ▼
        peptides_data.pkl (146 peptides)
                    │
                    ▼
     Step 2: Feature extraction & ensemble training
                    │
                    ├── ESM-2 embeddings (50 PCA)
                    ├── Physicochemical descriptors (11)
                    ├── Structural features (6)
                    └── 8-model ensemble + 5-fold OOF CV
                    │
                    ▼
            trained_models.pkl
                    │
                    ▼
     Step 3: Constrained mutational scanning
                    │
                    ├── Single & double mutant generation
                    ├── Uncertainty (SD <= 10 nM) & solubility filters
                    └── Composite ranking & ESM-2 diversity (< 0.92)
                    │
                    ▼
        top30_enhanced_variants.csv (V01-V06)
```

---

# Code availability

The custom Python scripts and datasets used for structure-guided machine learning and variant prioritization are available at:

https://github.com/subhomoi/SARS-CoV-2-HR2-Peptide-ML

---

# Citation

Please cite the associated manuscript (*Computational Design of SARS-CoV-2 Fusion Inhibitor Peptides Through Structure-Guided Machine Learning*, Borkotoky, 2026) when using these scripts.