#!/usr/bin/env python3
"""Data curation, quality control, and structure-aware augmentation."""

import os
import pickle
import random
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

GLOBAL_SEED = 20260118
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)

CONFIG = {
    "input_file": "merged_dataset_ML_READY_v3.csv",
    "min_length": 15,
    "max_length": 85,
    "augmentation_enabled": True,
    "augment_ic50_threshold": 50,
    "augment_variants_per_peptide": 5,
    "remove_outliers": True,
    "outlier_iqr_multiplier": 3,
    "create_plots": True,
}


def load_data(file_path):
    print(f"Loading data from: {file_path}")
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif file_path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Use .csv or .xlsx.")
    print(f"Loaded {len(df)} entries")
    return df


def standardize_columns(df):
    column_mapping = {
        "Peptide Name": "Name", "Peptide_Name": "Name", "name": "Name",
        "peptide": "Name", "ID": "Name", "Peptide_ID": "Name",
        "sequence": "Sequence", "seq": "Sequence", "Peptide_Sequence": "Sequence",
        "IC50_Cell_Fusion": "IC50_cellfusion_nM",
        "IC50_cellfusion": "IC50_cellfusion_nM",
        "Cell_Fusion_IC50": "IC50_cellfusion_nM",
        "IC50_cell_fusion": "IC50_cellfusion_nM",
        "IC50_Pseudovirus": "IC50_pseudovirus_nM",
        "IC50_pseudovirus": "IC50_pseudovirus_nM",
        "Pseudovirus_IC50": "IC50_pseudovirus_nM",
    }
    df = df.rename(columns=column_mapping)

    if "Name" not in df.columns:
        df["Name"] = df["Unnamed: 0"] if "Unnamed: 0" in df.columns else [f"Peptide_{i + 1}" for i in range(len(df))]
    if "Sequence" not in df.columns:
        raise ValueError("Required column 'Sequence' not found.")
    if "IC50_cellfusion_nM" not in df.columns:
        df["IC50_cellfusion_nM"] = np.nan
    if "IC50_pseudovirus_nM" not in df.columns:
        df["IC50_pseudovirus_nM"] = np.nan
    return df


def clean_peptide_data(df, config):
    print(f"Initial entries: {len(df)}")
    df = df.drop_duplicates(subset=["Sequence"], keep="first")
    print(f"After deduplication: {len(df)}")

    df["Sequence"] = df["Sequence"].str.upper().str.strip()
    standard_aa = set("ACDEFGHIKLMNPQRSTVWY")
    df["Valid_AA"] = df["Sequence"].apply(lambda s: set(s).issubset(standard_aa))
    invalid_count = (~df["Valid_AA"]).sum()
    if invalid_count > 0:
        print(f"Removing {invalid_count} sequences with non-standard amino acids")
        df = df[df["Valid_AA"]].drop(columns=["Valid_AA"])

    df["Length"] = df["Sequence"].str.len()
    df = df[(df["Length"] >= config["min_length"]) & (df["Length"] <= config["max_length"])]
    print(f"After length filter ({config['min_length']}-{config['max_length']} aa): {len(df)}")

    df["IC50_cellfusion_nM"] = pd.to_numeric(df["IC50_cellfusion_nM"], errors="coerce")
    df["IC50_pseudovirus_nM"] = pd.to_numeric(df["IC50_pseudovirus_nM"], errors="coerce")
    df = df[df["IC50_cellfusion_nM"].notna() | df["IC50_pseudovirus_nM"].notna()]
    print(f"After IC50 availability filter: {len(df)}")

    if config["remove_outliers"]:
        for col in ["IC50_cellfusion_nM", "IC50_pseudovirus_nM"]:
            if df[col].notna().sum() > 0:
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - config["outlier_iqr_multiplier"] * iqr
                upper = q3 + config["outlier_iqr_multiplier"] * iqr
                outliers = ((df[col] < lower) | (df[col] > upper)) & df[col].notna()
                if outliers.sum() > 0:
                    print(f"Removing {outliers.sum()} outliers from {col}")
                    df = df[~outliers]

    df["Data_Quality"] = "high"
    df.loc[df["IC50_cellfusion_nM"] < 0.01, "Data_Quality"] = "suspicious_low"
    df.loc[df["IC50_cellfusion_nM"] > 50000, "Data_Quality"] = "suspicious_high"
    df["IC50_consensus_nM"] = df[["IC50_cellfusion_nM", "IC50_pseudovirus_nM"]].mean(axis=1, skipna=True)

    print(f"Clean dataset size: {len(df)}")
    return df


def analyze_ic50_distribution(df, config):
    values = df["IC50_cellfusion_nM"].dropna()
    print(f"IC50_cellfusion_nM: n={len(values)}, range={values.min():.4f}-{values.max():.2f} nM, "
          f"median={values.median():.2f} nM, mean={values.mean():.2f} nM")

    bins = [(0, 1), (1, 10), (10, 100), (100, 1000), (1000, 10000)]
    for low, high in bins:
        count = ((values >= low) & (values < high)).sum()
        print(f"  {low:>5}-{high:>5} nM: {count:>4} ({100 * count / len(values):>5.1f}%)")

    ultra_potent = (values < 20).sum()

    if config["create_plots"]:
        try:
            plt.rcParams.update({
                "font.family": "Arial",
                "font.size": 8,
                "axes.linewidth": 0.5,
                "xtick.major.width": 0.5,
                "ytick.major.width": 0.5,
                "xtick.major.size": 3,
                "ytick.major.size": 3,
            })

            fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))

            axes[0].hist(np.log10(values), bins=50, edgecolor="black", alpha=0.8, color="#3B5998", linewidth=0.5)
            axes[0].set_xlabel("log$_{10}$(IC$_{50}$ [nM])", fontsize=8)
            axes[0].set_ylabel("Count", fontsize=8)
            axes[0].set_title("A", fontsize=9, fontweight="bold", loc="left")
            axes[0].axvline(np.log10(20), color="#D62728", linestyle="--", linewidth=1.0)
            axes[0].text(np.log10(20) + 0.15, axes[0].get_ylim()[1] * 0.95,
                         "20 nM threshold", fontsize=7, color="#D62728", va="top", ha="left")
            axes[0].spines[["top", "right"]].set_visible(False)
            axes[0].tick_params(labelsize=7)

            axes[1].boxplot(
                [np.log10(values)], labels=["All Peptides"], widths=0.5, patch_artist=True,
                boxprops=dict(facecolor="#3B5998", alpha=0.7, linewidth=0.5),
                medianprops=dict(color="black", linewidth=1.0),
                whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5),
                flierprops=dict(marker="o", markersize=2, alpha=0.5),
            )
            axes[1].set_ylabel("log$_{10}$(IC$_{50}$ [nM])", fontsize=8)
            axes[1].set_title("B", fontsize=9, fontweight="bold", loc="left")
            axes[1].axhline(np.log10(20), color="#D62728", linestyle="--", linewidth=1.0)
            axes[1].spines[["top", "right"]].set_visible(False)
            axes[1].tick_params(labelsize=7)

            axes[2].hist(values[values <= 200], bins=40, edgecolor="black", alpha=0.8, color="#2CA02C", linewidth=0.5)
            axes[2].set_xlabel("IC$_{50}$ (nM)", fontsize=8)
            axes[2].set_ylabel("Count", fontsize=8)
            axes[2].set_title("C", fontsize=9, fontweight="bold", loc="left")
            axes[2].axvline(20, color="#D62728", linestyle="--", linewidth=1.0)
            axes[2].text(22, axes[2].get_ylim()[1] * 0.95,
                         "20 nM threshold", fontsize=7, color="#D62728", va="top", ha="left")
            axes[2].spines[["top", "right"]].set_visible(False)
            axes[2].tick_params(labelsize=7)

            plt.tight_layout()
            plt.savefig("ic50_distribution_analysis.png", dpi=600, bbox_inches="tight")
            plt.savefig("ic50_distribution_analysis.pdf", bbox_inches="tight")
            plt.close()
            plt.rcParams.update(plt.rcParamsDefault)
        except Exception as e:
            print(f"Plot generation failed: {e}")

    return ultra_potent


def augment_training_data(df, config):
    conservative_groups = {
        "I": "LVM", "L": "IVM", "V": "ILM", "M": "ILV",
        "F": "WY", "W": "FY", "Y": "FW",
        "K": "RH", "R": "KH", "H": "KR",
        "D": "E", "E": "D",
        "S": "T", "T": "S",
        "N": "Q", "Q": "N",
    }

    target_peptides = df[df["IC50_consensus_nM"] < config["augment_ic50_threshold"]].copy()
    augmented = []

    for _, row in target_peptides.iterrows():
        seq = row["Sequence"]
        ic50 = row["IC50_consensus_nM"]

        for _ in range(config["augment_variants_per_peptide"]):
            pos = np.random.randint(0, len(seq))
            original_aa = seq[pos]
            if original_aa in conservative_groups:
                new_aa = np.random.choice(list(conservative_groups[original_aa]))
                new_seq = seq[:pos] + new_aa + seq[pos + 1:]
                new_ic50 = ic50 * np.random.uniform(0.85, 1.15)
                augmented.append({
                    "Name": f"{row['Name']}_aug_{original_aa}{pos + 1}{new_aa}",
                    "Sequence": new_seq,
                    "Length": len(new_seq),
                    "IC50_cellfusion_nM": new_ic50,
                    "IC50_pseudovirus_nM": np.nan,
                    "IC50_consensus_nM": new_ic50,
                    "Data_Quality": "augmented",
                    "Source": "augmented",
                    "Virus": row.get("Virus", "Unknown"),
                })

    df_augmented = pd.DataFrame(augmented)
    print(f"Generated {len(df_augmented)} augmented peptides from {len(target_peptides)} parents")
    return df_augmented


def analyze_sequences(df):
    lengths = df["Sequence"].str.len()
    print(f"Length: min={lengths.min()}, max={lengths.max()}, mean={lengths.mean():.1f}, median={lengths.median():.0f}")

    all_seqs = "".join(df["Sequence"])
    aa_counts = Counter(all_seqs)
    total_aa = sum(aa_counts.values())
    top_aa = ", ".join(f"{aa}:{100 * c / total_aa:.1f}%" for aa, c in aa_counts.most_common(5))
    print(f"Top residues: {top_aa}")


def main():
    df = load_data(CONFIG["input_file"])
    df = standardize_columns(df)
    df_clean = clean_peptide_data(df, CONFIG)
    ultra_potent_count = analyze_ic50_distribution(df_clean, CONFIG)

    if CONFIG["augmentation_enabled"] and ultra_potent_count < 30:
        df_augmented = augment_training_data(df_clean, CONFIG)
        df_combined = pd.concat([df_clean, df_augmented], ignore_index=True)
    else:
        df_combined = df_clean

    analyze_sequences(df_combined)

    df_combined["IC50_cellfusion_nM"] = df_combined["IC50_cellfusion_nM"].fillna(df_combined["IC50_consensus_nM"])
    df_final = df_combined[df_combined["IC50_cellfusion_nM"].notna()].copy()

    data = {
        "names": df_final["Name"].tolist(),
        "sequences": df_final["Sequence"].tolist(),
        "ic50_cellfusion": df_final["IC50_cellfusion_nM"].tolist(),
        "ic50_pseudovirus": df_final["IC50_pseudovirus_nM"].tolist(),
        "data_quality": df_final["Data_Quality"].tolist(),
    }

    with open("peptides_data.pkl", "wb") as f:
        pickle.dump(data, f)
    df_final.to_csv("peptides_data_cleaned.csv", index=False)

    print(f"Saved peptides_data.pkl and peptides_data_cleaned.csv (n={len(df_final)})")


if __name__ == "__main__":
    main()