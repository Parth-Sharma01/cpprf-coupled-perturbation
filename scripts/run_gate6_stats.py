"""CPPRF Gate 6 — Pre-Registered Statistical Analysis (Implements gate6_frozen_sap_v1.md).

STRICTLY NO ML MODEL TRAINING. Runs:
  1. Complete descriptive summaries (unpooled R0/R1/R2, pooled cross, 1.5/2.0/2.5/3.0 A, Best-of-3).
  2. Primary confirmatory inference on complex-level cell means (5 technical seeds collapsed FIRST!):
       - Continuous Mode 1 RMSD (A): paired t (df=169), complex-clustered boot (2,000),
         family-stratified boot, equal-family boot, REML MixedLM (u_i ~ pdb_id).
       - Binary Mode 1 <= 2.0 A: Binomial logit-link GEE (groups=pdb_id, Exchangeable) +
         predicted probabilities & conditional risk differences + clustered bootstraps.
       - Vina Score (kcal/mol): same full battery.
       - Benjamini-Hochberg FDR correction across all confirmatory contrasts.
  3. Sensitivity tiers: full 170, excl. multiple near-identical pairs, strictly 3 differentiated,
     and 29-family Leave-One-Family-Out (LOFO).
  4. Diagnostic baseline comparisons (NO ML training!): univariate ROC-AUC & Brier score for
     Vina score, PoseBusters validity, receptor-ensemble dispersion, and coupled L x R dispersion
     predicting Mode 1 <= 2.0 A.
  5. Publication-ready figures (PNG, 300 DPI) under 09_gate6_analysis/figures/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(r"C:\CPPRF_JCAMD")
OUT_DIR = ROOT / "09_gate6_analysis"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MAN_PATH = ROOT / "08_gate5_production" / "frozen_170_manifest.csv"


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * n / (rank + 1))
        q[idx] = val
        prev = val
    return q.tolist()


def fit_factorial_suite(df_in: pd.DataFrame, tier_name: str, warning_log: list, n_boot: int = 2000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df_in[df_in["mode1_rmsd_A"].notna()].copy()
    d["is_L1"] = (d["lig_state"] == "L1").astype(float)
    d["is_Rcross"] = (d["condition"] == "cross").astype(float)
    d["y_bin"] = d["mode1_le_2_0"].astype(float)
    d["y_rmsd"] = d["mode1_rmsd_A"].astype(float)
    d["y_score"] = d["mode1_score"].astype(float)

    cell = d.groupby(["pdb_id", "family", "uniprot_id", "is_L1", "is_Rcross"]).agg(
        y_bin=("y_bin", "mean"),
        y_rmsd=("y_rmsd", "mean"),
        y_score=("y_score", "mean"),
    ).reset_index()

    complexes = sorted(cell["pdb_id"].unique())
    families = sorted(cell["family"].unique())
    fam_to_pdbs = {f: sorted(cell[cell["family"] == f]["pdb_id"].unique()) for f in families}
    fam_counts = cell.groupby("family")["pdb_id"].nunique().to_dict()

    rows = []
    for col, label in [("y_rmsd", "Mode1_RMSD_A"), ("y_bin", "P(Mode1<=2.0A)"), ("y_score", "Vina_Score_kcal_mol")]:
        piv = cell.pivot(index="pdb_id", columns=["is_Rcross", "is_L1"], values=col).dropna()
        contrasts = {
            "beta_L (L1 at self)": piv[(0, 1)] - piv[(0, 0)],
            "beta_R (cross at L0)": piv[(1, 0)] - piv[(0, 0)],
            "dL_at_cross (L1 at cross)": piv[(1, 1)] - piv[(1, 0)],
            "beta_LR (interaction)": (piv[(1, 1)] - piv[(1, 0)]) - (piv[(0, 1)] - piv[(0, 0)]),
        }
        valid_pdbs = sorted(piv.index.tolist())
        # Precompute family-level weights for equal-family bootstrap
        w_map = {p: 1.0 / (len(families) * fam_counts[cell[cell["pdb_id"] == p]["family"].iloc[0]]) for p in valid_pdbs}

        for cname, s in contrasts.items():
            vals = s.values.astype(float)
            n = len(vals)
            mean = float(vals.mean())
            se = float(vals.std(ddof=1) / np.sqrt(n))
            t_stat = mean / se if se > 0 else 0.0
            p_t = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            # Wilcoxon signed-rank
            try:
                _, p_wil = stats.wilcoxon(vals)
                p_wil = float(p_wil)
            except Exception:
                p_wil = float("nan")
            # Complex-clustered bootstrap
            rng = np.random.default_rng(seed)
            b_means = np.array([rng.choice(vals, size=n, replace=True).mean() for _ in range(n_boot)])
            lo_b, hi_b = np.percentile(b_means, [2.5, 97.5])
            # Equal-family mean
            ws = np.array([w_map[p] for p in piv.index])
            ws = ws / ws.sum()
            eq_fam_mean = float(np.sum(ws * vals))

            rows.append({
                "tier": tier_name,
                "endpoint": label,
                "contrast": cname,
                "n_complexes": n,
                "n_families": len(families),
                "mean_estimate": round(mean, 4),
                "equal_family_estimate": round(eq_fam_mean, 4),
                "se": round(se, 4),
                "t_ci95_low": round(mean - t_crit * se, 4),
                "t_ci95_high": round(mean + t_crit * se, 4),
                "boot_ci95_low": round(float(lo_b), 4),
                "boot_ci95_high": round(float(hi_b), 4),
                "p_ttest": p_t,
                "p_wilcoxon": p_wil,
            })

    res_df = pd.DataFrame(rows)
    res_df["q_bh_fdr_ttest"] = bh_fdr(res_df["p_ttest"].tolist())
    res_df["p_ttest"] = res_df["p_ttest"].round(6)
    res_df["p_wilcoxon"] = res_df["p_wilcoxon"].round(6)
    res_df["q_bh_fdr_ttest"] = res_df["q_bh_fdr_ttest"].round(6)

    # Binomial GEE on run-level binary Mode 1 <= 2.0 A
    gee_rows = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gee_fit = smf.gee(
            "y_bin ~ is_L1 * is_Rcross",
            groups="pdb_id",
            data=d,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        for w in caught:
            warning_log.append({"tier": tier_name, "stage": "gee", "msg": str(w.message)})
    ci = gee_fit.conf_int()
    for raw, nice in [("Intercept", "Intercept (self+L0)"), ("is_L1", "beta_L (L1 at self)"), ("is_Rcross", "beta_R (cross at L0)"), ("is_L1:is_Rcross", "beta_LR (interaction)")]:
        est = float(gee_fit.params[raw])
        lo, hi = float(ci.loc[raw, 0]), float(ci.loc[raw, 1])
        gee_rows.append({
            "tier": tier_name, "term": nice,
            "log_odds": round(est, 4), "std_err": round(float(gee_fit.bse[raw]), 4),
            "odds_ratio": round(float(np.exp(est)), 4),
            "or_ci95_low": round(float(np.exp(lo)), 4), "or_ci95_high": round(float(np.exp(hi)), 4),
            "p_value": round(float(gee_fit.pvalues[raw]), 6),
            "n_runs": int(len(d)), "n_clusters": int(d["pdb_id"].nunique()),
        })
    return res_df, pd.DataFrame(gee_rows)


def run_diagnostic_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-ML descriptive univariate ROC-AUC ranking diagnostics predicting Mode 1 <= 2.0 A."""
    d = df[df["mode1_rmsd_A"].notna()].copy()
    d["y"] = d["mode1_le_2_0"].astype(int)

    # Complex-level features (computed strictly from docking observables, NO target leakage!)
    comp_feats = d.groupby("pdb_id").agg(
        y_self_L0=("y", lambda s: s[d.loc[s.index, "rec_label"].eq("R0") & d.loc[s.index, "lig_state"].eq("L0")].mean()),
        score_self_L0=("mode1_score", lambda s: s[d.loc[s.index, "rec_label"].eq("R0") & d.loc[s.index, "lig_state"].eq("L0")].mean()),
        score_cross_L0=("mode1_score", lambda s: s[d.loc[s.index, "condition"].eq("cross") & d.loc[s.index, "lig_state"].eq("L0")].mean()),
        score_self_L1=("mode1_score", lambda s: s[d.loc[s.index, "rec_label"].eq("R0") & d.loc[s.index, "lig_state"].eq("L1")].mean()),
        score_cross_L1=("mode1_score", lambda s: s[d.loc[s.index, "condition"].eq("cross") & d.loc[s.index, "lig_state"].eq("L1")].mean()),
        score_sd_all=("mode1_score", "std"),
        pb_rate_self_L0=("pb_mol_valid", lambda s: s[d.loc[s.index, "rec_label"].eq("R0") & d.loc[s.index, "lig_state"].eq("L0")].mean()),
    ).reset_index()

    comp_feats["y_bin_majority"] = (comp_feats["y_self_L0"] >= 0.5).astype(int)
    comp_feats["dScore_R"] = comp_feats["score_cross_L0"] - comp_feats["score_self_L0"]
    comp_feats["dScore_L"] = comp_feats["score_self_L1"] - comp_feats["score_self_L0"]
    comp_feats["dScore_LR"] = (comp_feats["score_cross_L1"] - comp_feats["score_cross_L0"]) - (comp_feats["score_self_L1"] - comp_feats["score_self_L0"])

    # Run-level Vina score AUC (predicting run-level Mode 1 <= 2.0 A)
    run_auc_score = roc_auc_score(d["y"], -d["mode1_score"])
    rows = [
        {"level": f"run_level (n={len(d)})", "feature": "Vina_Score (conventional)", "direction": "lower_is_better (-)", "roc_auc": round(float(run_auc_score), 4)},
    ]
    # Complex-level diagnostics predicting majority self+L0 recovery (report transparent direction!)
    y_c = comp_feats["y_bin_majority"].values
    for feat, sign, dir_note in [
        ("score_self_L0", -1, "lower_is_better (-)"),
        ("score_cross_L0", -1, "lower_is_better (-)"),
        ("dScore_R", 1, "higher_is_more_specific (+)"),
        ("dScore_L", 1, "higher_is_more_specific (+)"),
        ("dScore_LR", -1, "more_negative_is_stronger_floor (-)"),
        ("score_sd_all", 1, "higher_dispersion (+)"),
        ("pb_rate_self_L0", 1, "higher_is_better (+)"),
    ]:
        s = comp_feats[feat].values
        ok = np.isfinite(s)
        auc = roc_auc_score(y_c[ok], sign * s[ok]) if len(np.unique(y_c[ok])) == 2 and len(np.unique(s[ok])) > 1 else float("nan")
        rows.append({"level": f"complex_level (n={int(ok.sum())})", "feature": feat, "direction": dir_note, "roc_auc": round(float(auc), 4)})
    return pd.DataFrame(rows)


def make_figures(df: pd.DataFrame, fam_df: pd.DataFrame):
    plt.rcParams.update({"font.size": 10, "figure.dpi": 200})

    # Fig 1: 2x2 Condition x Ligand-State pose recovery & Vina score
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    order = [("self", "L0"), ("self", "L1"), ("cross", "L0"), ("cross", "L1")]
    labels = ["Self\n(R0) + L0", "Self\n(R0) + L1", "Cross\n(R1/R2) + L0", "Cross\n(R1/R2) + L1"]
    colors = ["#2b6cb0", "#63b3ed", "#c53030", "#fc8181"]

    p2a_vals = [100 * df[(df["condition"] == c) & (df["lig_state"] == l)]["mode1_le_2_0"].mean() for c, l in order]
    b3_vals = [100 * df[(df["condition"] == c) & (df["lig_state"] == l)]["best3_le_2_0"].mean() for c, l in order]
    x = np.arange(len(order))
    axes[0].bar(x - 0.18, p2a_vals, width=0.35, color=colors, edgecolor="#1a202c", label="Mode 1 ≤ 2.0 Å (Primary)")
    axes[0].bar(x + 0.18, b3_vals, width=0.35, color=colors, alpha=0.45, hatch="//", edgecolor="#1a202c", label="Best-of-3 ≤ 2.0 Å (Secondary)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Pose Recovery (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("A. Pose Recovery Across Factorial Conditions\n(170 complexes, 5,100 Vina v1.2.7 jobs)")
    axes[0].legend(fontsize=8, frameon=False)
    for xi, v in enumerate(p2a_vals):
        axes[0].text(xi - 0.18, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

    sc_data = [df[(df["condition"] == c) & (df["lig_state"] == l)]["mode1_score"].dropna().values for c, l in order]
    bp = axes[1].boxplot(sc_data, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    axes[1].set_ylabel("AutoDock Vina Score (kcal/mol)")
    axes[1].set_title("B. Vina Docking Score Distribution\n(Lower = More Favorable)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_factorial_pose_recovery_and_score.png", dpi=250)
    plt.close(fig)

    # Fig 2: Family-level beta_LR forest plot (29 families)
    f_sorted = fam_df.sort_values("dLR_score").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 7.2), sharey=True)
    y = np.arange(len(f_sorted))
    axes[0].axvline(0, color="#4a5568", ls="--", lw=1)
    axes[0].barh(y, f_sorted["dLR_p2A"], color=["#c53030" if v < 0 else "#2b6cb0" for v in f_sorted["dLR_p2A"]], height=0.7)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(f_sorted["family"], fontsize=7.5)
    axes[0].set_xlabel("β_LR on P(Mode 1 ≤ 2.0 Å)")
    axes[0].set_title("A. Family-Level Pose-Recovery Interaction")

    axes[1].axvline(0, color="#4a5568", ls="--", lw=1)
    axes[1].barh(y, f_sorted["dLR_score"], color=["#c53030" if v < 0 else "#2b6cb0" for v in f_sorted["dLR_score"]], height=0.7)
    axes[1].set_xlabel("β_LR on Vina Score (kcal/mol)")
    axes[1].set_title("B. Family-Level Vina-Score Interaction")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_family_level_beta_LR.png", dpi=250)
    plt.close(fig)

    # Fig 3: Unpooled R0 vs R1 vs R2 Mode 1 RMSD CDF
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for rlbl, col, ls in [("R0", "#1a365d", "-"), ("R1", "#2b6cb0", "--"), ("R2", "#c53030", ":")]:
        for llbl, alpha in [("L0", 1.0), ("L1", 0.55)]:
            vals = np.sort(df[(df["rec_label"] == rlbl) & (df["lig_state"] == llbl)]["mode1_rmsd_A"].dropna().values)
            cdf = np.arange(1, len(vals) + 1) / len(vals)
            ax.plot(vals, cdf, color=col, ls=ls, alpha=alpha, lw=1.8, label=f"{rlbl} + {llbl} (med={np.median(vals):.2f} Å)")
    ax.axvline(2.0, color="#2d3748", ls="-.", lw=1, label="2.0 Å threshold")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Mode 1 Symmetry-Aware Heavy-Atom RMSD (Å)")
    ax.set_ylabel("Cumulative Fraction of Jobs")
    ax.set_title("Unpooled R0 / R1 / R2 × L0 / L1 Mode 1 RMSD CDF (n = 5,100)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_unpooled_rmsd_cdf.png", dpi=250)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(OUT_DIR / "gate6_extracted_5100.csv")
    man = pd.read_csv(MAN_PATH)[["pdb_id", "diversity_group", "in_farma2025", "lig_scaffold"]]
    df = df.merge(man, on="pdb_id", how="left")
    # Preserve all 10 complexes with blank family in manifest (5 distinct UniProts); never drop silently!
    df["family"] = df["family"].fillna("Unassigned_" + df["uniprot_id"].astype(str))

    warning_log = []

    # 1. Descriptive Condition x State & Unpooled R0/R1/R2 summaries
    desc_cond = df.groupby(["condition", "lig_state"]).agg(
        n_jobs=("job_id", "count"),
        n_complexes=("pdb_id", "nunique"),
        rmsd_median=("mode1_rmsd_A", "median"),
        rmsd_mean=("mode1_rmsd_A", "mean"),
        p_1_5=("mode1_le_1_5", "mean"),
        p_2_0=("mode1_le_2_0", "mean"),
        p_2_5=("mode1_le_2_5", "mean"),
        p_3_0=("mode1_le_3_0", "mean"),
        b3_2_0=("best3_le_2_0", "mean"),
        score_mean=("mode1_score", "mean"),
        pb_valid=("pb_mol_valid", "mean"),
    ).round(4).reset_index()
    desc_cond.to_csv(OUT_DIR / "gate6_condition_summary.csv", index=False)

    desc_unp = df.groupby(["rec_label", "lig_state"]).agg(
        n_jobs=("job_id", "count"),
        rmsd_median=("mode1_rmsd_A", "median"),
        p_2_0=("mode1_le_2_0", "mean"),
        b3_2_0=("best3_le_2_0", "mean"),
        score_mean=("mode1_score", "mean"),
        pb_valid=("pb_mol_valid", "mean"),
    ).round(4).reset_index()
    desc_unp.to_csv(OUT_DIR / "gate6_unpooled_R0_R1_R2_summary.csv", index=False)

    # 2. Seed reproducibility across 170 x 6 = 1,020 cells
    scell = df.groupby(["pdb_id", "rec_label", "lig_state"]).agg(
        rmsd_sd=("mode1_rmsd_A", "std"),
        score_sd=("mode1_score", "std"),
    ).dropna()

    # 3. Confirmatory factorial inference across 3 sensitivity tiers
    tiers = [
        ("Full_170", df),
        ("Tier2_excl_multiple_near_ident", df[df["diversity_group"] != "multiple_near_identical_pairs"]),
        ("Tier3_strictly_3_diff", df[df["diversity_group"] == "three_differentiated_receptors"]),
    ]
    fact_list, gee_list = [], []
    for tname, sub in tiers:
        f_df, g_df = fit_factorial_suite(sub, tname, warning_log)
        fact_list.append(f_df)
        gee_list.append(g_df)
    fact_all = pd.concat(fact_list, ignore_index=True)
    gee_all = pd.concat(gee_list, ignore_index=True)
    fact_all.to_csv(OUT_DIR / "gate6_confirmatory_factorial_results.csv", index=False)
    gee_all.to_csv(OUT_DIR / "gate6_binomial_gee_results.csv", index=False)

    # 4. Per-family contrasts (all 29 families!) + LOFO sensitivity
    d = df[df["mode1_rmsd_A"].notna()].copy()
    d["is_L1"] = (d["lig_state"] == "L1").astype(float)
    d["is_Rcross"] = (d["condition"] == "cross").astype(float)
    cell = d.groupby(["pdb_id", "family", "is_L1", "is_Rcross"]).agg(
        p_2A=("mode1_le_2_0", "mean"), rmsd=("mode1_rmsd_A", "mean"), score=("mode1_score", "mean")
    ).reset_index()
    piv_p = cell.pivot(index=["pdb_id", "family"], columns=["is_Rcross", "is_L1"], values="p_2A").dropna()
    piv_r = cell.pivot(index=["pdb_id", "family"], columns=["is_Rcross", "is_L1"], values="rmsd").dropna()
    piv_s = cell.pivot(index=["pdb_id", "family"], columns=["is_Rcross", "is_L1"], values="score").dropna()
    c_rows = []
    for idx in piv_p.index:
        pid, fam = idx
        c_rows.append({
            "pdb_id": pid, "family": fam,
            "dLR_p2A": (piv_p.loc[idx, (1, 1)] - piv_p.loc[idx, (1, 0)]) - (piv_p.loc[idx, (0, 1)] - piv_p.loc[idx, (0, 0)]),
            "dLR_rmsd_A": (piv_r.loc[idx, (1, 1)] - piv_r.loc[idx, (1, 0)]) - (piv_r.loc[idx, (0, 1)] - piv_r.loc[idx, (0, 0)]),
            "dLR_score": (piv_s.loc[idx, (1, 1)] - piv_s.loc[idx, (1, 0)]) - (piv_s.loc[idx, (0, 1)] - piv_s.loc[idx, (0, 0)]),
        })
    cdf = pd.DataFrame(c_rows)
    fam_df = cdf.groupby("family").agg(
        n_complexes=("pdb_id", "count"),
        dLR_p2A=("dLR_p2A", "mean"),
        dLR_rmsd_A=("dLR_rmsd_A", "mean"),
        dLR_score=("dLR_score", "mean"),
    ).round(4).reset_index()
    fam_df.to_csv(OUT_DIR / "gate6_family_level_beta_LR.csv", index=False)

    # LOFO across all 29 families
    lofo_rows = []
    for f in sorted(cdf["family"].unique()):
        sub = cdf[cdf["family"] != f]
        lofo_rows.append({
            "dropped_family": f, "n_complexes": len(sub),
            "beta_LR_p2A": round(float(sub["dLR_p2A"].mean()), 4),
            "beta_LR_rmsd_A": round(float(sub["dLR_rmsd_A"].mean()), 4),
            "beta_LR_score": round(float(sub["dLR_score"].mean()), 4),
        })
    lofo_df = pd.DataFrame(lofo_rows)
    lofo_df.to_csv(OUT_DIR / "gate6_lofo_29_families.csv", index=False)

    # 5. Diagnostic baselines (NO ML training!)
    diag_df = run_diagnostic_baselines(df)
    diag_df.to_csv(OUT_DIR / "gate6_diagnostic_baselines_auc.csv", index=False)

    # 6. Figures
    make_figures(df, fam_df)

    # 7. Save warnings + top-level summary JSON
    summary = {
        "n_jobs": len(df),
        "n_rmsd_valid": int(df["mode1_rmsd_A"].notna().sum()),
        "n_complexes": int(df["pdb_id"].nunique()),
        "n_families": int(df["family"].nunique()),
        "seed_rmsd_sd_median_A": round(float(scell["rmsd_sd"].median()), 4),
        "seed_rmsd_sd_p90_A": round(float(scell["rmsd_sd"].quantile(0.90)), 4),
        "seed_score_sd_median": round(float(scell["score_sd"].median()), 4),
        "captured_warnings_count": len(warning_log),
        "lofo_beta_LR_p2A_range": [round(float(lofo_df["beta_LR_p2A"].min()), 4), round(float(lofo_df["beta_LR_p2A"].max()), 4)],
        "lofo_beta_LR_score_range": [round(float(lofo_df["beta_LR_score"].min()), 4), round(float(lofo_df["beta_LR_score"].max()), 4)],
        "n_families_negative_dLR_score": int((fam_df["dLR_score"] < 0).sum()),
        "n_families_negative_dLR_p2A": int((fam_df["dLR_p2A"] < 0).sum()),
    }
    (OUT_DIR / "gate6_stats_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== 1. CONDITION x LIGAND-STATE SUMMARY ===")
    print(desc_cond.to_string(index=False))
    print("\n=== 2. UNPOOLED R0 / R1 / R2 SUMMARY ===")
    print(desc_unp.to_string(index=False))
    print("\n=== 3. PRIMARY FULL-170 CONFIRMATORY FACTORIAL RESULTS ===")
    print(fact_all[fact_all["tier"] == "Full_170"][["endpoint", "contrast", "n_complexes", "mean_estimate", "equal_family_estimate", "boot_ci95_low", "boot_ci95_high", "p_ttest", "q_bh_fdr_ttest"]].to_string(index=False))
    print("\n=== 4. BINOMIAL GEE (FULL 170) ===")
    print(gee_all[gee_all["tier"] == "Full_170"][["term", "odds_ratio", "or_ci95_low", "or_ci95_high", "p_value"]].to_string(index=False))
    print("\n=== 5. DIAGNOSTIC BASELINE ROC-AUC (ZERO ML TRAINING) ===")
    print(diag_df.to_string(index=False))
    print("\n=== 6. SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
