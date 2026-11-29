#!/usr/bin/env python3
"""Feature extraction, ensemble regression training, and pooled OOF cross-validation."""

import pickle
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import EsmModel, EsmTokenizer

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not installed; skipping XGBRegressor.")

CONFIG = {
    "pca_components": 50,
    "cv_folds": 5,
    "random_state": 42,
    "use_sample_weights": True,
    "sequence_aware_cv": True,
    "create_plots": True,
}

EK1_SEQUENCE = "SLDQINVTFLDLEYEMKKLEEAIKKLEESYIDLKEL"
EK1_CRITICAL_POSITIONS = {7, 15, 16, 21, 29, 30}

try:
    with open("peptides_data.pkl", "rb") as f:
        data = pickle.load(f)
except FileNotFoundError:
    print("Error: peptides_data.pkl not found. Run step1_generate_embeddings.py first.")
    sys.exit(1)

df = pd.DataFrame({
    "Name": data["names"],
    "Sequence": data["sequences"],
    "IC50_cellfusion_nM": data["ic50_cellfusion"],
    "IC50_pseudovirus_nM": data["ic50_pseudovirus"],
    "Data_Quality": data.get("data_quality", ["high"] * len(data["names"])),
})
df = df.sort_values(["IC50_cellfusion_nM", "Name"]).reset_index(drop=True)
print(f"Loaded {len(df)} peptides (real={(df['Data_Quality'] != 'augmented').sum()}, "
      f"augmented={(df['Data_Quality'] == 'augmented').sum()})")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
esm_model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D").to(device)
esm_model.eval()
print(f"Loaded ESM-2 (650M) on {device}")


def get_esm_embedding(sequence):
    with torch.no_grad():
        inputs = tokenizer(sequence, return_tensors="pt", padding=True).to(device)
        outputs = esm_model(**inputs)
        embedding = outputs.last_hidden_state[:, 1:-1, :].mean(dim=1).cpu().numpy()
    return embedding.flatten()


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


def calculate_basic_features(seq):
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
    if ek1_mapping:
        critical_match = sum(1 for _, e in ek1_mapping if e in EK1_CRITICAL_POSITIONS) / len(EK1_CRITICAL_POSITIONS)
    else:
        critical_match = 0.0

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

    heptad_positions = [i for i in range(len(seq)) if i % 7 in (0, 3)]
    heptad_hydro = sum(1 for i in heptad_positions if seq[i] in "ILVAFW") / max(len(heptad_positions), 1)

    charge_cluster = sum(
        1 for i in range(len(seq) - 2) if sum(1 for aa in seq[i:i + 3] if aa in "RKDE") >= 2
    ) / max(len(seq) - 2, 1)

    aromatic_pairs = sum(
        1 for i in range(len(seq) - 1) if seq[i] in "FWY" and seq[i + 1] in "FWY"
    ) / max(len(seq) - 1, 1)

    return np.array([critical_match, salt_bridge, helix, heptad_hydro, charge_cluster, aromatic_pairs])


def combine_features(seq):
    basic = calculate_basic_features(seq)
    structural = calculate_structural_features(seq, map_to_ek1_structure(seq))
    return np.concatenate([basic, structural])


def calculate_sample_weights(ic50_values, data_quality):
    weights = np.ones(len(ic50_values))
    weights[ic50_values < 20] = 3.0
    weights[ic50_values < 10] = 5.0
    weights[data_quality == "augmented"] *= 0.7
    return weights


print("Extracting ESM-2 embeddings and physicochemical/structural features...")
embeddings = np.array([get_esm_embedding(seq) for seq in df["Sequence"]])
phys_features = np.array([combine_features(seq) for seq in df["Sequence"]])

scaler_emb = StandardScaler()
embeddings_scaled = scaler_emb.fit_transform(embeddings)

pca = PCA(n_components=CONFIG["pca_components"], random_state=CONFIG["random_state"])
embeddings_pca = pca.fit_transform(embeddings_scaled)
print(f"PCA explained variance ({CONFIG['pca_components']} components): {pca.explained_variance_ratio_.sum():.3f}")

X = np.hstack([embeddings_pca, phys_features])
scaler_features = StandardScaler()
X_scaled = scaler_features.fit_transform(X)

y = df["IC50_cellfusion_nM"].values
y_log = np.log10(y + 1)
sample_weights = calculate_sample_weights(y, df["Data_Quality"].values) if CONFIG["use_sample_weights"] else np.ones(len(y))

cv_groups = None
if CONFIG["sequence_aware_cv"]:
    try:
        similarity_matrix = cosine_similarity(embeddings)
        clustering = AgglomerativeClustering(
            n_clusters=min(CONFIG["cv_folds"], len(df) // 5),
            linkage="average",
            metric="precomputed",
        )
        cv_groups = clustering.fit_predict(1 - similarity_matrix)
    except Exception:
        cv_groups = None

if cv_groups is not None:
    cv_splits = list(GroupKFold(n_splits=CONFIG["cv_folds"]).split(embeddings, y_log, groups=cv_groups))
else:
    cv_splits = list(KFold(n_splits=CONFIG["cv_folds"], shuffle=True, random_state=CONFIG["random_state"]).split(embeddings, y_log))

cv_fold_data = []
for train_idx, test_idx in cv_splits:
    sc_emb_cv = StandardScaler()
    emb_tr = sc_emb_cv.fit_transform(embeddings[train_idx])
    emb_te = sc_emb_cv.transform(embeddings[test_idx])

    n_comp = min(CONFIG["pca_components"], len(train_idx))
    pca_cv = PCA(n_components=n_comp, random_state=CONFIG["random_state"])
    emb_tr_pca = pca_cv.fit_transform(emb_tr)
    emb_te_pca = pca_cv.transform(emb_te)

    X_tr_cv = np.hstack([emb_tr_pca, phys_features[train_idx]])
    X_te_cv = np.hstack([emb_te_pca, phys_features[test_idx]])

    sc_feat_cv = StandardScaler()
    cv_fold_data.append((train_idx, test_idx, sc_feat_cv.fit_transform(X_tr_cv), sc_feat_cv.transform(X_te_cv)))

models = {
    "ridge": Ridge(alpha=1.0, random_state=CONFIG["random_state"]),
    "elasticnet": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=CONFIG["random_state"], max_iter=2000),
    "rf": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=CONFIG["random_state"], n_jobs=-1),
    "gbr": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=CONFIG["random_state"]),
    "svr": SVR(kernel="rbf", C=1.0, epsilon=0.1),
    "krr": KernelRidge(alpha=1.0, kernel="rbf"),
    "mlp": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=CONFIG["random_state"], early_stopping=False),
}
if HAS_XGB:
    models["xgb"] = XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=CONFIG["random_state"], n_jobs=1
    )

cell_fusion_models = {}
oof_predictions_log = {}
results = []

for name, model in models.items():
    try:
        supports_weights = "sample_weight" in model.fit.__code__.co_varnames
        if CONFIG["use_sample_weights"] and supports_weights:
            model.fit(X_scaled, y_log, sample_weight=sample_weights)
        else:
            model.fit(X_scaled, y_log)

        oof_log = np.zeros(len(y_log))
        for train_idx, test_idx, X_tr_cv_s, X_te_cv_s in cv_fold_data:
            model_cv = type(model)(**model.get_params())
            if CONFIG["use_sample_weights"] and supports_weights:
                model_cv.fit(X_tr_cv_s, y_log[train_idx], sample_weight=sample_weights[train_idx])
            else:
                model_cv.fit(X_tr_cv_s, y_log[train_idx])
            oof_log[test_idx] = model_cv.predict(X_te_cv_s)

        oof_nM = np.clip(10 ** oof_log - 1, 0, 10000)
        y_pred_log = model.predict(X_scaled)
        y_pred = np.clip(10 ** y_pred_log - 1, 0, 10000)

        row = {
            "Model": name,
            "R2_train": r2_score(y_log, y_pred_log),
            "RMSE_log_train": np.sqrt(mean_squared_error(y_log, y_pred_log)),
            "MAE_nM_train": mean_absolute_error(y, y_pred),
            "Spearman_train": spearmanr(y, y_pred)[0],
            "R2_CV_OOF": r2_score(y_log, oof_log),
            "RMSE_log_CV_OOF": np.sqrt(mean_squared_error(y_log, oof_log)),
            "MAE_nM_CV_OOF": mean_absolute_error(y, oof_nM),
            "Spearman_CV_OOF": spearmanr(y, oof_nM)[0],
        }
        print(f"{name.upper():<10} | Train R2={row['R2_train']:.3f}, MAE={row['MAE_nM_train']:.2f} nM | "
              f"CV R2={row['R2_CV_OOF']:.3f}, RMSE_log={row['RMSE_log_CV_OOF']:.3f}")

        cell_fusion_models[name] = model
        oof_predictions_log[name] = oof_log
        results.append(row)
    except Exception as e:
        print(f"{name.upper()} failed: {e}")

ensemble_predictions_log = np.array([m.predict(X_scaled) for m in cell_fusion_models.values()])
y_ensemble_log = ensemble_predictions_log.mean(axis=0)
y_ensemble_std_log = ensemble_predictions_log.std(axis=0)
y_ensemble = np.clip(10 ** y_ensemble_log - 1, 0, 10000)
y_ensemble_std = 10 ** y_ensemble_std_log

oof_ensemble_log = np.mean(list(oof_predictions_log.values()), axis=0)
oof_ensemble_nM = np.clip(10 ** oof_ensemble_log - 1, 0, 10000)

ensemble_r2 = r2_score(y_log, y_ensemble_log)
ensemble_rmse = np.sqrt(mean_squared_error(y_log, y_ensemble_log))
ensemble_mae = mean_absolute_error(y, y_ensemble)
ensemble_spearman = spearmanr(y, y_ensemble)[0]

ensemble_r2_cv = r2_score(y_log, oof_ensemble_log)
ensemble_rmse_cv = np.sqrt(mean_squared_error(y_log, oof_ensemble_log))
ensemble_mae_cv = mean_absolute_error(y, oof_ensemble_nM)
ensemble_spearman_cv = spearmanr(y, oof_ensemble_nM)[0]

results.append({
    "Model": "ensemble",
    "R2_train": ensemble_r2,
    "RMSE_log_train": ensemble_rmse,
    "MAE_nM_train": ensemble_mae,
    "Spearman_train": ensemble_spearman,
    "R2_CV_OOF": ensemble_r2_cv,
    "RMSE_log_CV_OOF": ensemble_rmse_cv,
    "MAE_nM_CV_OOF": ensemble_mae_cv,
    "Spearman_CV_OOF": ensemble_spearman_cv,
})

print(f"\nEnsemble Train | R2={ensemble_r2:.3f}, RMSE_log={ensemble_rmse:.3f}, "
      f"MAE={ensemble_mae:.2f} nM, Spearman={ensemble_spearman:.3f}")
print(f"Ensemble CV    | R2={ensemble_r2_cv:.3f}, RMSE_log={ensemble_rmse_cv:.3f}, "
      f"MAE={ensemble_mae_cv:.2f} nM, Spearman={ensemble_spearman_cv:.3f}")

model_data = {
    "pca": pca,
    "scaler_embeddings": scaler_emb,
    "scaler_features": scaler_features,
    "cell_fusion_models": cell_fusion_models,
    "training_stats": {
        "n_samples": len(df),
        "n_features": X.shape[1],
        "ic50_range": (y.min(), y.max()),
        "ultra_potent_count": (y < 20).sum(),
        "ensemble_r2": ensemble_r2,
        "ensemble_mae": ensemble_mae,
        "ensemble_r2_cv_oof": ensemble_r2_cv,
        "ensemble_mae_cv_oof": ensemble_mae_cv,
        "model_count": len(cell_fusion_models),
    },
}

with open("trained_models.pkl", "wb") as f:
    pickle.dump(model_data, f)

results_df = df.copy()
results_df["Predicted_IC50_nM"] = y_ensemble
results_df["Prediction_Std_nM"] = y_ensemble_std
results_df["Residual_nM"] = y - y_ensemble
results_df["CV_OOF_Predicted_IC50_nM"] = oof_ensemble_nM
results_df.to_csv("training_predictions.csv", index=False)
pd.DataFrame(results).to_csv("model_comparison.csv", index=False)

if CONFIG["create_plots"]:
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

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

        axes[0].scatter(y, y_ensemble, alpha=0.6, s=20, color="#3B5998", edgecolors="none")
        axes[0].plot([y.min(), y.max()], [y.min(), y.max()], color="#D62728", linestyle="--", lw=1.0, label="Perfect prediction")
        axes[0].set_xlabel("Actual IC$_{50}$ (nM)", fontsize=8)
        axes[0].set_ylabel("Predicted IC$_{50}$ (nM)", fontsize=8)
        axes[0].set_title("A", fontsize=9, fontweight="bold", loc="left")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].legend(frameon=False, fontsize=7, loc="upper left")
        axes[0].spines[["top", "right"]].set_visible(False)
        axes[0].tick_params(labelsize=7)
        axes[0].text(0.95, 0.05, f"R² = {ensemble_r2:.3f}\nMAE = {ensemble_mae:.1f} nM",
                     transform=axes[0].transAxes, fontsize=7, va="bottom", ha="right",
                     bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"))

        axes[1].scatter(y_ensemble, y - y_ensemble, alpha=0.6, s=20, color="#2CA02C", edgecolors="none")
        axes[1].axhline(0, color="#D62728", linestyle="--", lw=1.0, label="Zero error")
        axes[1].set_xlabel("Predicted IC$_{50}$ (nM)", fontsize=8)
        axes[1].set_ylabel("Residual (nM)", fontsize=8)
        axes[1].set_title("B", fontsize=9, fontweight="bold", loc="left")
        axes[1].set_xscale("log")
        axes[1].legend(frameon=False, fontsize=7, loc="upper right")
        axes[1].spines[["top", "right"]].set_visible(False)
        axes[1].tick_params(labelsize=7)

        plt.tight_layout()
        plt.savefig("training_performance.png", dpi=600, bbox_inches="tight")
        plt.savefig("training_performance.pdf", bbox_inches="tight")
        plt.close()
        plt.rcParams.update(plt.rcParamsDefault)
    except Exception as e:
        print(f"Plot generation failed: {e}")

print("Saved trained_models.pkl, training_predictions.csv, and model_comparison.csv")