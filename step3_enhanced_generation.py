#!/usr/bin/env python3
"""Structure-guided variant generation, screening, and diversity-based selection."""

import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import EsmModel, EsmTokenizer

warnings.filterwarnings("ignore")

CONFIG = {
    "target_ic50_range": (10, 100),
    "n_target_peptides": 8,
    "use_real_parents_only": True,
    "max_variants_per_peptide": 600,
    "generate_double_mutations": True,
    "generate_triple_mutations": False,
    "diversity_threshold": 0.92,
    "variants_per_parent": 6,
    "top_k_diverse": 30,
    "respect_structure": True,
    "allow_hotspot_mutations": False,
    "mechanistic_filtering": True,
    "preserve_salt_bridges": True,
    "solubility_filters": True,
    "prioritize_improvements": True,
    "min_fold_improvement": 0.85,
    "max_prediction_std": 10.0,
    "verbose": True,
    "save_all_screened": True,
}

EK1_SEQUENCE = "SLDQINVTFLDLEYEMKKLEEAIKKLEESYIDLKEL"

BINDING_HOTSPOTS = {
    "critical": [5, 7, 9, 10, 14, 15, 16, 18, 21, 26, 27, 29, 30, 33, 34, 35, 36, 37],
    "pan_cov_essential": [7, 15, 16, 21, 29, 30],
    "electrostatic": [15, 18, 21],
    "hydrophobic_core": [5, 7, 9, 10, 12, 16, 19, 22, 23, 26, 31, 33, 36],
    "interface_A": [16, 18, 29, 32, 33, 35, 36, 37],
    "interface_B": [11, 13, 14, 16, 18, 21, 24, 25, 28, 31, 32, 34, 35, 38, 39],
}

try:
    with open("trained_models.pkl", "rb") as f:
        model_data = pickle.load(f)
except FileNotFoundError:
    print("Error: trained_models.pkl not found. Run step2_train_predictor.py first.")
    sys.exit(1)

pca = model_data["pca"]
scaler_emb = model_data["scaler_embeddings"]
scaler_features = model_data["scaler_features"]
cell_models = model_data["cell_fusion_models"]

with open("peptides_data.pkl", "rb") as f:
    data = pickle.load(f)

df = pd.DataFrame({
    "Name": data["names"],
    "Sequence": data["sequences"],
    "IC50_cellfusion_nM": data["ic50_cellfusion"],
    "Data_Quality": data.get("data_quality", ["high"] * len(data["names"])),
})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
esm_model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D").to(device)
esm_model.eval()
print(f"Loaded {len(cell_models)} models and ESM-2 on {device}")


def get_esm_embedding(sequence):
    with torch.no_grad():
        inputs = tokenizer(sequence, return_tensors="pt", padding=True).to(device)
        outputs = esm_model(**inputs)
        return outputs.last_hidden_state[:, 1:-1, :].mean(dim=1).cpu().numpy().flatten()


def map_to_ek1_structure(sequence):
    try:
        from Bio import pairwise2
        alignments = pairwise2.align.globalxx(sequence, EK1_SEQUENCE)
        if not alignments:
            return None
        seq_aligned, ek1_aligned = alignments[0][0], alignments[0][1]
        mapping = []
        seq_pos = ek1_pos = 0
        for s_aa, e_aa in zip(seq_aligned, ek1_aligned):
            if s_aa != "-":
                seq_pos += 1
            if e_aa != "-":
                ek1_pos += 1
            if s_aa != "-" and e_aa != "-":
                mapping.append((seq_pos, ek1_pos))
        return mapping
    except ImportError:
        return None


def get_mutation_priority(position, ek1_mapping):
    if ek1_mapping is None:
        return 4
    for pep_pos, ek1_pos in ek1_mapping:
        if pep_pos != position:
            continue
        if ek1_pos in BINDING_HOTSPOTS["electrostatic"]:
            return 0
        if ek1_pos in BINDING_HOTSPOTS["pan_cov_essential"]:
            return 1
        if ek1_pos in BINDING_HOTSPOTS["critical"]:
            return 2
        if ek1_pos in BINDING_HOTSPOTS["hydrophobic_core"]:
            return 3
        if ek1_pos in BINDING_HOTSPOTS["interface_A"] or ek1_pos in BINDING_HOTSPOTS["interface_B"]:
            return 4
        return 5
    return 4


def is_conservative_substitution(aa1, aa2):
    groups = [
        set("ILVM"), set("FWY"), set("KRH"), set("DE"),
        set("STNQ"), set("AG"), set("P"), set("C"),
    ]
    return any(aa1 in g and aa2 in g for g in groups)


def calculate_features(seq):
    aa_props = {
        "A": [1.8, 0, 89.09], "R": [-4.5, 1, 174.20], "N": [-3.5, 0, 132.12],
        "D": [-3.5, -1, 133.10], "C": [2.5, 0, 121.15], "Q": [-3.5, 0, 146.15],
        "E": [-3.5, -1, 147.13], "G": [-0.4, 0, 75.07], "H": [-3.2, 0.5, 155.16],
        "I": [4.5, 0, 131.17], "L": [3.8, 0, 131.17], "K": [-3.9, 1, 146.19],
        "M": [1.9, 0, 149.21], "F": [2.8, 0, 165.19], "P": [-1.6, 0, 115.13],
        "S": [-0.8, 0, 105.09], "T": [-0.7, 0, 119.12], "W": [-0.9, 0, 204.23],
        "Y": [-1.3, 0, 181.19], "V": [4.2, 0, 117.15],
    }
    hydro = np.mean([aa_props.get(aa, [0, 0, 0])[0] for aa in seq])
    charge = np.sum([aa_props.get(aa, [0, 0, 0])[1] for aa in seq])
    mw = np.sum([aa_props.get(aa, [0, 0, 0])[2] for aa in seq])
    length = len(seq)
    return np.array([
        hydro, charge, mw, length,
        sum(1 for aa in seq if aa in "FWY") / length,
        sum(1 for aa in seq if aa in "RKDE") / length,
        sum(1 for aa in seq if aa in "STNQ") / length,
        sum(1 for aa in seq if aa in "AILMFVWY") / length,
        sum(1 for aa in seq if aa in "ASGC") / length,
        sum(1 for aa in seq if aa in "ASGCVTPDN") / length,
        sum(1 for aa in seq if aa in "ILV") / length,
    ])


def calculate_structural_features(seq, ek1_mapping=None):
    ek1_critical = {7, 15, 16, 21, 29, 30}
    ek1_match = sum(1 for _, e in ek1_mapping if e in ek1_critical) / len(ek1_critical) if ek1_mapping else 0.0
    positive = seq.count("K") + seq.count("R") + seq.count("H")
    negative = seq.count("D") + seq.count("E")
    salt_bridge = min(positive, negative) / len(seq)
    helix_props = {
        "A": 1.42, "E": 1.51, "L": 1.21, "M": 1.45, "Q": 1.11,
        "K": 1.16, "R": 0.98, "H": 1.00, "V": 1.06, "I": 1.08,
        "F": 1.13, "Y": 0.69, "W": 1.08, "C": 0.70, "D": 1.01,
        "N": 0.67, "S": 0.77, "T": 0.83, "G": 0.57, "P": 0.57,
    }
    helix = np.mean([helix_props.get(aa, 0.8) for aa in seq])
    heptad_pos = [i for i in range(len(seq)) if i % 7 in (0, 3)]
    heptad = sum(1 for i in heptad_pos if seq[i] in "ILVAFW") / max(len(heptad_pos), 1)
    charge_cluster = sum(
        1 for i in range(len(seq) - 2) if sum(1 for aa in seq[i:i + 3] if aa in "RKDE") >= 2
    ) / max(len(seq) - 2, 1)
    aromatic = sum(
        1 for i in range(len(seq) - 1) if seq[i] in "FWY" and seq[i + 1] in "FWY"
    ) / max(len(seq) - 1, 1)
    return np.array([ek1_match, salt_bridge, helix, heptad, charge_cluster, aromatic])


def combine_features(seq):
    return np.concatenate([calculate_features(seq), calculate_structural_features(seq, map_to_ek1_structure(seq))])


def predict_ic50_with_confidence(sequence):
    emb = get_esm_embedding(sequence)
    phys = combine_features(sequence)
    emb_pca = pca.transform(scaler_emb.transform(emb.reshape(1, -1)))
    features_scaled = scaler_features.transform(np.hstack([emb_pca, phys.reshape(1, -1)]))
    predictions = [np.clip(10 ** m.predict(features_scaled) - 1, 0, 10000)[0] for m in cell_models.values()]
    return np.mean(predictions), np.std(predictions)


def calculate_enhanced_features(seq):
    aa_props = {
        "A": {"hydro": 1.8, "charge": 0, "mw": 89.09, "pI": 6.00},
        "R": {"hydro": -4.5, "charge": 1, "mw": 174.20, "pI": 10.76},
        "N": {"hydro": -3.5, "charge": 0, "mw": 132.12, "pI": 5.41},
        "D": {"hydro": -3.5, "charge": -1, "mw": 133.10, "pI": 2.77},
        "C": {"hydro": 2.5, "charge": 0, "mw": 121.15, "pI": 5.07},
        "Q": {"hydro": -3.5, "charge": 0, "mw": 146.15, "pI": 5.65},
        "E": {"hydro": -3.5, "charge": -1, "mw": 147.13, "pI": 3.22},
        "G": {"hydro": -0.4, "charge": 0, "mw": 75.07, "pI": 5.97},
        "H": {"hydro": -3.2, "charge": 0.5, "mw": 155.16, "pI": 7.59},
        "I": {"hydro": 4.5, "charge": 0, "mw": 131.17, "pI": 6.02},
        "L": {"hydro": 3.8, "charge": 0, "mw": 131.17, "pI": 5.98},
        "K": {"hydro": -3.9, "charge": 1, "mw": 146.19, "pI": 9.74},
        "M": {"hydro": 1.9, "charge": 0, "mw": 149.21, "pI": 5.74},
        "F": {"hydro": 2.8, "charge": 0, "mw": 165.19, "pI": 5.48},
        "P": {"hydro": -1.6, "charge": 0, "mw": 115.13, "pI": 6.30},
        "S": {"hydro": -0.8, "charge": 0, "mw": 105.09, "pI": 5.68},
        "T": {"hydro": -0.7, "charge": 0, "mw": 119.12, "pI": 5.60},
        "W": {"hydro": -0.9, "charge": 0, "mw": 204.23, "pI": 5.89},
        "Y": {"hydro": -1.3, "charge": 0, "mw": 181.19, "pI": 5.66},
        "V": {"hydro": 4.2, "charge": 0, "mw": 117.15, "pI": 5.96},
    }
    length = len(seq)
    charge = np.sum([aa_props.get(aa, {}).get("charge", 0) for aa in seq])
    pI = np.mean([aa_props.get(aa, {}).get("pI", 6.0) for aa in seq])
    mw = np.sum([aa_props.get(aa, {}).get("mw", 0) for aa in seq])
    hydrophobic_aa = set("AILMFVWY")
    max_stretch = current = 0
    for aa in seq:
        current = current + 1 if aa in hydrophobic_aa else 0
        max_stretch = max(max_stretch, current)
    stability_penalty = abs(charge) * 10 + abs(pI - 7) * 5
    return {
        "Net_Charge": charge,
        "pI": pI,
        "Molecular_Weight": mw,
        "Length": length,
        "Instability_Index": stability_penalty,
        "Max_Hydrophobic_Stretch": max_stretch,
    }


def passes_solubility_filters(props):
    if not CONFIG["solubility_filters"]:
        return True
    return not (
        abs(props["Net_Charge"]) > 4
        or props["Max_Hydrophobic_Stretch"] > 5
        or props["Instability_Index"] > 40
    )


def calculate_composite_score(row):
    ic50_score = 1 / (1 + np.log10(row["Predicted_IC50_nM"] + 1))
    improvement = min(row["Fold_Improvement"], 2.0)
    stability = 1 / (1 + abs(row["Net_Charge"]) / 10 + abs(row["pI"] - 7) / 5)
    confidence = 1 / (1 + row["Prediction_Std"] / 100)
    return 0.40 * ic50_score + 0.35 * improvement + 0.15 * stability + 0.10 * confidence


def generate_mechanistic_variants(name, seq, ic50, amino_acids, ek1_mapping):
    variants = []
    for pos, original_aa in enumerate(seq):
        position = pos + 1
        priority = get_mutation_priority(position, ek1_mapping)
        if CONFIG["respect_structure"] and priority in (0, 1):
            continue
        for new_aa in amino_acids:
            if new_aa == original_aa:
                continue
            if CONFIG["mechanistic_filtering"] and priority <= 2 and not is_conservative_substitution(original_aa, new_aa):
                continue
            variants.append({
                "name": f"{name}_{original_aa}{position}{new_aa}",
                "seq": seq[:pos] + new_aa + seq[pos + 1:],
                "mutation": f"{original_aa}{position}{new_aa}",
                "type": "single",
                "parent_ic50": ic50,
                "priority": priority,
                "position": position,
                "original_aa": original_aa,
                "new_aa": new_aa,
            })
    return variants


def generate_double_mutations(name, seq, ic50, top_singles):
    safe = [
        v for v in top_singles
        if v.get("priority", 3) > 2 and v.get("fold_improvement", 0) > CONFIG["min_fold_improvement"]
    ]
    if len(safe) < 2:
        return []

    safe_sorted = sorted(safe, key=lambda x: (x["pred_ic50"], x["name"]))
    variants = []
    for i, v1 in enumerate(safe_sorted[:15]):
        for v2 in safe_sorted[i + 1:15]:
            if abs(v1["position"] - v2["position"]) < 2:
                continue
            variant_seq = list(seq)
            variant_seq[v1["position"] - 1] = v1["new_aa"]
            variant_seq[v2["position"] - 1] = v2["new_aa"]
            variants.append({
                "name": f"{name}_{v1['mutation']}_{v2['mutation']}",
                "seq": "".join(variant_seq),
                "mutation": f"{v1['mutation']}_{v2['mutation']}",
                "type": "double",
                "parent_ic50": ic50,
            })
    return variants


def select_diverse_stratified(vdf, k=30, per_parent=6, threshold=0.92):
    selected = []
    for parent in sorted(vdf["Parent"].unique()):
        pv = vdf[vdf["Parent"] == parent].sort_values("Composite_Score", ascending=False).copy()
        pv["ESM_Embedding"] = pv["Sequence"].apply(get_esm_embedding)
        parent_sel, embeddings = [], []
        for idx, row in pv.iterrows():
            if len(parent_sel) >= per_parent:
                break
            emb = row["ESM_Embedding"]
            if not parent_sel or np.max(cosine_similarity([emb], embeddings)[0]) < threshold:
                parent_sel.append(idx)
                embeddings.append(emb)
        selected.extend(parent_sel)
    print(f"Selected {len(selected)} diverse variants across {vdf.loc[selected, 'Parent'].nunique()} parents")
    return vdf.loc[selected]


df_filtered = df[df["Data_Quality"] != "augmented"].copy() if CONFIG["use_real_parents_only"] else df.copy()
target = df_filtered[
    (df_filtered["IC50_cellfusion_nM"] >= CONFIG["target_ic50_range"][0])
    & (df_filtered["IC50_cellfusion_nM"] <= CONFIG["target_ic50_range"][1])
].nsmallest(CONFIG["n_target_peptides"], "IC50_cellfusion_nM")

amino_acids = "ACDEFGHIKLMNPQRSTVWY"
all_variants = []

for _, row in target.iterrows():
    name, seq, ic50 = row["Name"], row["Sequence"], row["IC50_cellfusion_nM"]
    print(f"Screening {name} (IC50={ic50:.2f} nM)...")

    ek1_mapping = map_to_ek1_structure(seq)
    singles = generate_mechanistic_variants(name, seq, ic50, amino_acids, ek1_mapping)

    screened = []
    for v in singles[:CONFIG["max_variants_per_peptide"]]:
        pred, std = predict_ic50_with_confidence(v["seq"])
        if std > CONFIG["max_prediction_std"] or not pred:
            continue
        v["pred_ic50"] = pred
        v["pred_std"] = std
        v["fold_improvement"] = ic50 / pred if pred > 0 else 0
        screened.append(v)

    screened.sort(key=lambda x: x["pred_ic50"])

    for v in screened:
        props = calculate_enhanced_features(v["seq"])
        if not passes_solubility_filters(props):
            continue
        vd = {
            "Parent": name, "Variant_Name": v["name"], "Sequence": v["seq"],
            "Mutation": v["mutation"], "Mutation_Type": v["type"],
            "Parent_IC50_nM": v["parent_ic50"], "Predicted_IC50_nM": v["pred_ic50"],
            "Prediction_Std": v["pred_std"], "Fold_Improvement": v["fold_improvement"],
            "Mutation_Priority": v.get("priority", 3),
        }
        vd.update(props)
        all_variants.append(vd)

    if CONFIG["generate_double_mutations"] and len(screened) >= 2:
        doubles = generate_double_mutations(name, seq, ic50, screened[:20])
        for v in doubles:
            pred, std = predict_ic50_with_confidence(v["seq"])
            if not pred or std > CONFIG["max_prediction_std"]:
                continue
            props = calculate_enhanced_features(v["seq"])
            if not passes_solubility_filters(props):
                continue
            vd = {
                "Parent": name, "Variant_Name": v["name"], "Sequence": v["seq"],
                "Mutation": v["mutation"], "Mutation_Type": v["type"],
                "Parent_IC50_nM": ic50, "Predicted_IC50_nM": pred,
                "Prediction_Std": std, "Fold_Improvement": ic50 / pred if pred > 0 else 0,
                "Mutation_Priority": 3,
            }
            vd.update(props)
            all_variants.append(vd)

vdf = pd.DataFrame(all_variants)
vdf["Composite_Score"] = vdf.apply(calculate_composite_score, axis=1)

if CONFIG["prioritize_improvements"]:
    improved = vdf[vdf["Fold_Improvement"] > CONFIG["min_fold_improvement"]]
    if len(improved) < CONFIG["top_k_diverse"]:
        improved = vdf[vdf["Fold_Improvement"] > 0.8]
    if len(improved) < CONFIG["top_k_diverse"]:
        improved = vdf
    vdf = improved

diverse = select_diverse_stratified(
    vdf, CONFIG["top_k_diverse"], CONFIG["variants_per_parent"], CONFIG["diversity_threshold"]
)

cols = [
    "Parent", "Variant_Name", "Sequence", "Mutation", "Mutation_Type",
    "Predicted_IC50_nM", "Parent_IC50_nM", "Fold_Improvement", "Composite_Score",
    "Mutation_Priority", "Prediction_Std", "Net_Charge", "pI",
    "Instability_Index", "Max_Hydrophobic_Stretch",
]
diverse[cols].to_csv("top30_enhanced_variants.csv", index=False)

if CONFIG["save_all_screened"]:
    vdf.drop(columns=["ESM_Embedding"], errors="ignore").to_csv("all_variants_enhanced.csv", index=False)

summary = {
    "Total_Variants": len(all_variants),
    "Filtered_Variants": len(vdf),
    "Improved_Variants": len(vdf[vdf["Fold_Improvement"] > 1.0]),
    "Mean_Fold": vdf["Fold_Improvement"].mean(),
    "Best_IC50": vdf["Predicted_IC50_nM"].min(),
    "Max_Fold": vdf["Fold_Improvement"].max(),
    "Real_Parents_Only": CONFIG["use_real_parents_only"],
    "N_Parents": CONFIG["n_target_peptides"],
    "Diversity_Threshold": CONFIG["diversity_threshold"],
}
pd.DataFrame([summary]).to_csv("generation_summary_enhanced.csv", index=False)
print("Saved top30_enhanced_variants.csv, all_variants_enhanced.csv, and generation_summary_enhanced.csv")