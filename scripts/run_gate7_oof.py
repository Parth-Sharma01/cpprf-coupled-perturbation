r"""CPPRF Gate 7 — Controlled Out-of-Fold Predictive Evaluation (M0–M4).

Strictly leak-free:
  - Fixed n=162 complete-pair cohort (32 active groups; 2 dropped families explicitly accounted).
  - Scheme A: UniProt-grouped 5-fold CV (0 UniProt leakage; scaffold overlap audited).
  - Scheme B: Joint UniProt + Bemis-Murcko scaffold connected-component CV
              (0 UniProt leakage AND 0 scaffold leakage).
  - StandardScaler & estimator fit strictly inside each training fold.
  - Primary metrics computed strictly from concatenated OOF predictions only.
  - Paired complex-clustered & 32-group-clustered bootstrap 95% CIs for delta vs M0.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"C:\CPPRF_JCAMD")
PROD = ROOT / "08_gate5_production"
G6 = ROOT / "09_gate6_analysis"
OUT = ROOT / "10_gate7_modeling"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_feature_table() -> tuple[pd.DataFrame, dict]:
    man = pd.read_csv(PROD / "frozen_170_manifest.csv", keep_default_na=False)
    ext = pd.read_csv(G6 / "gate6_extracted_5100.csv")
    man["group_34"] = man.apply(lambda r: r["family"] if str(r["family"]).strip() else f"Unassigned_{r['uniprot_id']}", axis=1)

    d = ext[ext["mode1_rmsd_A"].notna()].copy()
    d["y_bin"] = d["mode1_le_2_0"].astype(float)

    # Compute exact complex-level features from docking scores ONLY (zero target leakage)
    piv_sc = d.pivot_table(index="pdb_id", columns=["rec_label", "lig_state"], values="mode1_score", aggfunc="mean")
    piv_sd = d.pivot_table(index="pdb_id", columns=["rec_label", "lig_state"], values="mode1_score", aggfunc="std")
    y_r0l0 = d[(d["rec_label"] == "R0") & (d["lig_state"] == "L0")].groupby("pdb_id")["y_bin"].mean()
    rmsd_r0l0 = d[(d["rec_label"] == "R0") & (d["lig_state"] == "L0")].groupby("pdb_id")["mode1_rmsd_A"].mean()
    sd_all = d.groupby("pdb_id")["mode1_score"].std()

    need = [("R0", "L0"), ("R0", "L1"), ("R1", "L0"), ("R1", "L1"), ("R2", "L0"), ("R2", "L1")]
    complete = piv_sc[need].dropna().index.intersection(y_r0l0.index)

    rows = []
    for pid in sorted(complete):
        mr = man[man["pdb_id"] == pid].iloc[0]
        s_r0_l0 = float(piv_sc.loc[pid, ("R0", "L0")])
        s_r0_l1 = float(piv_sc.loc[pid, ("R0", "L1")])
        s_cr_l0 = 0.5 * (float(piv_sc.loc[pid, ("R1", "L0")]) + float(piv_sc.loc[pid, ("R2", "L0")]))
        s_cr_l1 = 0.5 * (float(piv_sc.loc[pid, ("R1", "L1")]) + float(piv_sc.loc[pid, ("R2", "L1")]))
        dL_self = s_r0_l1 - s_r0_l0
        dR_l0 = s_cr_l0 - s_r0_l0
        dLR = (s_cr_l1 - s_cr_l0) - dL_self
        sd_self = float(np.nanmean([piv_sd.loc[pid, ("R0", "L0")], piv_sd.loc[pid, ("R0", "L1")]]))
        sd_r12 = float(np.nanmean([piv_sd.loc[pid, ("R1", "L0")], piv_sd.loc[pid, ("R2", "L0")]]))
        rows.append({
            "pdb_id": pid,
            "uniprot_id": str(mr["uniprot_id"]),
            "group_32": str(mr["group_34"]),
            "lig_scaffold": str(mr["lig_scaffold"]) if str(mr["lig_scaffold"]).strip() else f"NO_SCAF_{pid}",
            "y_r0l0_prop": float(y_r0l0.loc[pid]),
            "y_target": int(y_r0l0.loc[pid] >= 0.5),
            "mean_rmsd_r0l0": float(rmsd_r0l0.loc[pid]),
            "score_self_L0": s_r0_l0,
            "dScore_L": dL_self,
            "dScore_R": dR_l0,
            "dScore_LR": dLR,
            "score_sd_self": sd_self,
            "score_sd_R12": sd_r12,
            "score_sd_all": float(sd_all.loc[pid]),
        })
    feat_df = pd.DataFrame(rows)

    all_groups = set(man["group_34"].unique())
    kept_groups = set(feat_df["group_32"].unique())
    dropped_groups = sorted(all_groups - kept_groups)
    acct = {
        "n_cohort_170_groups": len(all_groups),
        "n_cohort_162_groups": len(kept_groups),
        "dropped_groups": dropped_groups,
        "n_complexes": len(feat_df),
        "n_positive_y": int(feat_df["y_target"].sum()),
        "prevalence": round(float(feat_df["y_target"].mean()), 4),
        "n_uniprots": int(feat_df["uniprot_id"].nunique()),
        "n_scaffolds": int(feat_df["lig_scaffold"].nunique()),
    }
    return feat_df, acct


def greedy_assign_folds(items: list[tuple[str, int]], k: int) -> dict[str, int]:
    """Assign weighted groups to k folds minimizing max fold size (deterministic)."""
    loads = [0] * k
    assign = {}
    for g, sz in sorted(items, key=lambda x: (-x[1], x[0])):
        f = int(np.argmin(loads))
        assign[g] = f
        loads[f] += sz
    return assign


def build_splits(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    # Scheme A: UniProt-grouped 5-fold CV
    uni_counts = df.groupby("uniprot_id").size().to_dict()
    uni_map = greedy_assign_folds(list(uni_counts.items()), k=5)
    folds_uni = df["uniprot_id"].map(uni_map).to_numpy(dtype=int)

    # Audit leakage in Scheme A
    uni_ov_a = sum(len(set(df[folds_uni == i]["uniprot_id"]) & set(df[folds_uni == j]["uniprot_id"])) for i in range(5) for j in range(i + 1, 5))
    sc_sets_a = [set(df[folds_uni == i]["lig_scaffold"]) for i in range(5)]
    sc_ov_a = len({s for s in df["lig_scaffold"] if sum(s in st for st in sc_sets_a) > 1})

    # Scheme B: Joint UniProt + Bemis-Murcko scaffold connected components
    parent = {i: i for i in range(len(df))}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_uni = defaultdict(list)
    by_sc = defaultdict(list)
    for i, r in df.iterrows():
        by_uni[r["uniprot_id"]].append(i)
        by_sc[r["lig_scaffold"]].append(i)
    for idxs in list(by_uni.values()) + list(by_sc.values()):
        for j in idxs[1:]:
            union(idxs[0], j)

    comps = defaultdict(list)
    for i in range(len(df)):
        comps[find(i)].append(i)
    comp_sizes = sorted([len(v) for v in comps.values()], reverse=True)
    # Use k=3 folds to respect large transitive connected components without breaking them!
    k_joint = 3
    comp_map = greedy_assign_folds([(str(cid), len(v)) for cid, v in comps.items()], k=k_joint)
    folds_joint = np.array([comp_map[str(find(i))] for i in range(len(df))], dtype=int)

    uni_ov_b = sum(len(set(df[folds_joint == i]["uniprot_id"]) & set(df[folds_joint == j]["uniprot_id"])) for i in range(k_joint) for j in range(i + 1, k_joint))
    sc_ov_b = sum(len(set(df[folds_joint == i]["lig_scaffold"]) & set(df[folds_joint == j]["lig_scaffold"])) for i in range(k_joint) for j in range(i + 1, k_joint))

    split_info = {
        "scheme_A_uniprot_5fold": {
            "n_folds": 5,
            "fold_sizes": [int((folds_uni == f).sum()) for f in range(5)],
            "fold_pos_rates": [round(float(df.loc[folds_uni == f, "y_target"].mean()), 3) for f in range(5)],
            "uniprot_overlap": uni_ov_a,
            "scaffold_overlap_count": sc_ov_a,
        },
        "scheme_B_joint_uniprot_scaffold_3fold": {
            "n_folds": k_joint,
            "n_connected_components": len(comps),
            "largest_component_size": comp_sizes[0],
            "largest_component_pct": round(100.0 * comp_sizes[0] / len(df), 1),
            "top_5_component_sizes": comp_sizes[:5],
            "fold_sizes": [int((folds_joint == f).sum()) for f in range(k_joint)],
            "fold_pos_rates": [round(float(df.loc[folds_joint == f, "y_target"].mean()), 3) for f in range(k_joint)],
            "uniprot_overlap": uni_ov_b,
            "scaffold_overlap": sc_ov_b,
        },
    }
    return folds_uni, folds_joint, split_info


def calc_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> float:
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    bins[0], bins[-1] = 0.0, 1.0
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / len(y)) * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def calc_calib_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    logit = np.log(pc / (1 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logit, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def run_cv_suite(df: pd.DataFrame, folds: np.ndarray, scheme_name: str, feature_sets: dict, est_name: str) -> tuple[pd.DataFrame, dict]:
    y = df["y_target"].to_numpy(dtype=int)
    groups = df["group_32"].to_numpy()
    uniq_g = np.unique(groups)
    n = len(df)
    uniq_folds = sorted(np.unique(folds).tolist())

    oof_preds: dict[str, np.ndarray] = {}
    for mname, cols in feature_sets.items():
        X = df[cols].to_numpy(dtype=float)
        p_oof = np.empty(n, dtype=float)
        for f in uniq_folds:
            tr = folds != f
            te = folds == f
            if est_name == "LogReg_L2":
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))])
            else:
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42))])
            pipe.fit(X[tr], y[tr])
            p_oof[te] = pipe.predict_proba(X[te])[:, 1]
        oof_preds[mname] = p_oof

    p0 = oof_preds["M0"]
    auc0 = float(roc_auc_score(y, p0))
    brier0 = float(brier_score_loss(y, p0))

    rows = []
    rng_c = np.random.default_rng(2026)
    rng_g = np.random.default_rng(2026)
    g_map = {g: np.where(groups == g)[0] for g in uniq_g}

    for mname, cols in feature_sets.items():
        pm = oof_preds[mname]
        auc = float(roc_auc_score(y, pm))
        pr_auc = float(average_precision_score(y, pm))
        brier = float(brier_score_loss(y, pm))
        ece = calc_ece(y, pm, n_bins=5)
        slope, intercept = calc_calib_slope_intercept(y, pm)

        # Paired complex-clustered bootstrap for delta vs M0
        d_auc_c, d_brier_c = [], []
        for _ in range(3000):
            idx = rng_c.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            d_auc_c.append(roc_auc_score(y[idx], pm[idx]) - roc_auc_score(y[idx], p0[idx]))
            d_brier_c.append(brier_score_loss(y[idx], pm[idx]) - brier_score_loss(y[idx], p0[idx]))
        # Paired 32-group-clustered bootstrap
        d_auc_g, d_brier_g = [], []
        for _ in range(3000):
            idx = np.concatenate([g_map[g] for g in rng_g.choice(uniq_g, size=len(uniq_g), replace=True)])
            if len(np.unique(y[idx])) < 2:
                continue
            d_auc_g.append(roc_auc_score(y[idx], pm[idx]) - roc_auc_score(y[idx], p0[idx]))
            d_brier_g.append(brier_score_loss(y[idx], pm[idx]) - brier_score_loss(y[idx], p0[idx]))

        rows.append({
            "cv_scheme": scheme_name, "estimator": est_name, "model": mname, "n_features": len(cols),
            "roc_auc": round(auc, 4), "pr_auc": round(pr_auc, 4), "brier": round(brier, 4),
            "ece_5bin": round(ece, 4), "calib_slope": round(slope, 3), "calib_intercept": round(intercept, 3),
            "delta_auc_vs_M0": round(auc - auc0, 4),
            "delta_auc_c_ci_low": round(float(np.percentile(d_auc_c, 2.5)), 4) if mname != "M0" else 0.0,
            "delta_auc_c_ci_high": round(float(np.percentile(d_auc_c, 97.5)), 4) if mname != "M0" else 0.0,
            "delta_auc_g_ci_low": round(float(np.percentile(d_auc_g, 2.5)), 4) if mname != "M0" else 0.0,
            "delta_auc_g_ci_high": round(float(np.percentile(d_auc_g, 97.5)), 4) if mname != "M0" else 0.0,
            "delta_brier_vs_M0": round(brier - brier0, 4),
            "delta_brier_g_ci_low": round(float(np.percentile(d_brier_g, 2.5)), 4) if mname != "M0" else 0.0,
            "delta_brier_g_ci_high": round(float(np.percentile(d_brier_g, 97.5)), 4) if mname != "M0" else 0.0,
        })
    return pd.DataFrame(rows), oof_preds


def make_figure(res_df: pd.DataFrame, y: np.ndarray, oof_joint_lr: dict[str, np.ndarray]):
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 200})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    models = ["M0", "M1", "M2", "M3", "M4"]
    x = np.arange(len(models))
    lr = res_df[res_df["estimator"] == "LogReg_L2"]

    for scheme, offset, col, lbl in [
        ("UniProt_5fold", -0.18, "#2b6cb0", "UniProt 5-fold"),
        ("Joint_UniProt_Scaffold_3fold", 0.18, "#c53030", "Joint UniProt+Scaffold 3-fold"),
    ]:
        sub = lr[lr["cv_scheme"] == scheme].set_index("model").loc[models]
        axes[0].bar(x + offset, sub["roc_auc"], width=0.34, color=col, alpha=0.88, edgecolor="#1a202c", label=lbl)
        lo = sub["delta_auc_vs_M0"] - sub["delta_auc_g_ci_low"]
        hi = sub["delta_auc_g_ci_high"] - sub["delta_auc_vs_M0"]
        axes[1].errorbar(x + offset, sub["delta_auc_vs_M0"], yerr=[lo, hi], fmt="o", color=col, capsize=3.5, lw=1.6, label=lbl)

    axes[0].axhline(0.5, color="#718096", ls="--", lw=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0.45, 0.85)
    axes[0].set_ylabel("Out-of-Fold ROC-AUC")
    axes[0].set_title("A. OOF ROC-AUC (LogReg L2)\nn = 162 complexes, 32 groups")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")

    axes[1].axhline(0.0, color="#2d3748", ls="--", lw=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylabel("ΔROC-AUC vs M0 (32-Group Boot 95% CI)")
    axes[1].set_title("B. Paired Incremental Value vs M0")
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")

    # Panel C: Calibration curves on Joint 3-fold OOF
    axes[2].plot([0, 1], [0, 1], color="#718096", ls="--", lw=1, label="Perfect")
    for mn, col in [("M0", "#1a365d"), ("M3", "#2b6cb0"), ("M4", "#c53030")]:
        pt, pp = calibration_curve(y, oof_joint_lr[mn], n_bins=5, strategy="quantile")
        axes[2].plot(pp, pt, marker="o", color=col, lw=1.6, label=f"{mn} (Joint OOF)")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Fraction (Mode 1 ≤ 2 Å)")
    axes[2].set_title("C. OOF Calibration (Joint 3-Fold)")
    axes[2].legend(fontsize=8, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_gate7_oof_comparison.png", dpi=250)
    plt.close(fig)


def main() -> None:
    feat_df, acct = build_feature_table()
    feat_df.to_csv(OUT / "gate7_features_162.csv", index=False)

    folds_uni, folds_joint, split_info = build_splits(feat_df)
    split_df = feat_df[["pdb_id", "uniprot_id", "group_32", "lig_scaffold", "y_target"]].copy()
    split_df["fold_uniprot_5fold"] = folds_uni
    split_df["fold_joint_3fold"] = folds_joint
    split_df.to_csv(OUT / "gate7_cv_splits_162.csv", index=False)

    feature_sets = {
        "M0": ["score_self_L0"],
        "M1": ["score_self_L0", "dScore_L", "score_sd_self"],
        "M2": ["score_self_L0", "dScore_R", "score_sd_R12"],
        "M3": ["score_self_L0", "dScore_LR"],
        "M4": ["score_self_L0", "dScore_L", "dScore_R", "dScore_LR", "score_sd_all"],
    }

    all_res = []
    oof_save = feat_df[["pdb_id", "y_target"]].copy()
    oof_joint_lr = {}
    for scheme_name, folds in [("UniProt_5fold", folds_uni), ("Joint_UniProt_Scaffold_3fold", folds_joint)]:
        for est in ["LogReg_L2", "RF_shallow"]:
            rdf, oofs = run_cv_suite(feat_df, folds, scheme_name, feature_sets, est)
            all_res.append(rdf)
            for mn, p in oofs.items():
                oof_save[f"{scheme_name}__{est}__{mn}"] = np.round(p, 5)
            if scheme_name == "Joint_UniProt_Scaffold_3fold" and est == "LogReg_L2":
                oof_joint_lr = oofs

    res_df = pd.concat(all_res, ignore_index=True)
    res_df.to_csv(OUT / "gate7_oof_results.csv", index=False)
    oof_save.to_csv(OUT / "gate7_oof_predictions_162.csv", index=False)

    meta = {"cohort_accounting": acct, "split_audit": split_info, "feature_sets": feature_sets}
    (OUT / "gate7_meta_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    make_figure(res_df, feat_df["y_target"].to_numpy(dtype=int), oof_joint_lr)

    print("=== 1. COHORT & SPLIT AUDIT ===")
    print(json.dumps(meta, indent=2))
    print("\n=== 2. PRIMARY LOGREG_L2 OUT-OF-FOLD RESULTS ===")
    print(res_df[res_df["estimator"] == "LogReg_L2"][["cv_scheme", "model", "roc_auc", "pr_auc", "brier", "ece_5bin", "delta_auc_vs_M0", "delta_auc_g_ci_low", "delta_auc_g_ci_high", "delta_brier_vs_M0"]].to_string(index=False))
    print("\n=== 3. SECONDARY RF_SHALLOW OUT-OF-FOLD RESULTS ===")
    print(res_df[res_df["estimator"] == "RF_shallow"][["cv_scheme", "model", "roc_auc", "pr_auc", "brier", "delta_auc_vs_M0", "delta_auc_g_ci_low", "delta_auc_g_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
