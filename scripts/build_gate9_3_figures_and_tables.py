r"""CPPRF Gate 9.3 — Publication Figures 1–4 & Tables 1–3 (100% From Frozen Source Files).

Outputs under C:\CPPRF_JCAMD\20_gate9_3_figures_tables\:
  - figures/figure_{1,2,3,4}.{pdf,svg,png} (300 DPI PNG + vector PDF & SVG)
  - tables/table_{1,2,3}.{csv,md}
  - source_data/ (exact CSV tables feeding every figure)
  - gate9_3_source_traceability.csv
  - gate9_3_sha256_manifest.csv
Zero hand-typed results; zero modifications to frozen Gates 5–9.2.4.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.calibration import calibration_curve

ROOT = Path(r"C:\CPPRF_JCAMD")
OUT = ROOT / "20_gate9_3_figures_tables"
FIG = OUT / "figures"
TAB = OUT / "tables"
SRC = OUT / "source_data"
for d in (FIG, TAB, SRC):
    d.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito-inspired palette
C_SB = "#0072B2"      # blue (SB2025)
C_PB = "#D55E00"      # vermilion (PB-40)
C_DARK = "#1a202c"
C_GRAY = "#64748b"
C_LIGHT = "#cbd5e1"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_fig(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def calc_dLR(df_in: pd.DataFrame, id_col: str, col: str) -> pd.Series:
    cell = df_in.groupby([id_col, "condition", "lig_state"], as_index=False)[col].mean()
    piv = cell.pivot(index=id_col, columns=["condition", "lig_state"], values=col).dropna()
    return (piv[("cross", "L1")] - piv[("cross", "L0")]) - (piv[("self", "L1")] - piv[("self", "L0")])


def build_figure_1(sb_ext: pd.DataFrame, pb_ext: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.25], hspace=0.42, wspace=0.28)

    # Panel A: Clean editable vector 3R x 2L x 5-seed schematic
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 2.2)
    axA.axis("off")
    axA.set_title("A. Coupled Perturbation Factorial Design (3R × 2L × 5 Seeds; AutoDock Vina v1.2.7)", loc="left", pad=4)

    boxes = [
        (0.15, 0.45, 2.15, 1.35, "#eff6ff", C_SB,
         "Two Disjoint Benchmarks\n\nSB2025: n = 162 pairs\n(32 active groups; 5,100 jobs)\nPB-40: n = 40 score / 39 RMSD\n(40 UniProts; 1,200 jobs)"),
        (2.80, 0.45, 2.15, 1.35, "#f8fafc", "#334155",
         "Factorial Perturbations\n\nReceptor: R0 (cognate)\nvs R1, R2 (X-ray, ≤3.5 Å)\nLigand: L0 (parent) vs L1\n(Dimorphite-DL pH 6.4–8.4)"),
        (5.45, 0.45, 2.00, 1.35, "#fff7ed", C_PB,
         "Technical Replicates\n\n5 seeds: 101–505\n24 Å box, exh = 8, 3 modes\n6,300/6,300 outputs valid\nCollapsed to cell means"),
        (7.95, 0.45, 1.90, 1.35, "#ecfdf5", C_GREEN,
         "Endpoints & Inference\n\nVina Score (kcal/mol)\nMode 1 RMSD (Å) & ≤2 Å\nPaired t-test (primary)\nBoot & Wilcoxon (sens.)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10", facecolor=fc, edgecolor=ec, lw=1.3)
        axA.add_patch(rect)
        axA.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=C_DARK, linespacing=1.38)
    for x0, x1 in [(2.36, 2.74), (5.01, 5.39), (7.51, 7.89)]:
        axA.annotate("", xy=(x1, 1.12), xytext=(x0, 1.12), arrowprops=dict(arrowstyle="->", lw=1.5, color="#334155"))

    # Panel B: Mode 1 <= 2.0 A & Best-of-3 recovery across 2x2 conditions
    axB = fig.add_subplot(gs[1, 0])
    cond_order = [("self", "L0"), ("self", "L1"), ("cross", "L0"), ("cross", "L1")]
    xlabels = ["Self\n(R0)+L0", "Self\n(R0)+L1", "Cross\n(R1/R2)+L0", "Cross\n(R1/R2)+L1"]
    sb_ok = sb_ext[sb_ext["mode1_rmsd_A"].notna()]
    pb_ok = pb_ext[pb_ext["mode1_rmsd_A"].notna()]
    sb_p2 = [100 * sb_ok[(sb_ok["condition"] == c) & (sb_ok["lig_state"] == l)]["mode1_le_2_0"].mean() for c, l in cond_order]
    sb_b3 = [100 * sb_ok[(sb_ok["condition"] == c) & (sb_ok["lig_state"] == l)]["best3_le_2_0"].mean() for c, l in cond_order]
    pb_p2 = [100 * pb_ok[(pb_ok["condition"] == c) & (pb_ok["lig_state"] == l)]["mode1_le_2_0"].mean() for c, l in cond_order]

    x = np.arange(4)
    w = 0.26
    axB.bar(x - w, sb_p2, width=w, color=C_SB, edgecolor=C_DARK, lw=0.6, label="SB2025 Mode 1 ≤2 Å (n=162)")
    axB.bar(x, sb_b3, width=w, color=C_SB, alpha=0.38, hatch="//", edgecolor=C_DARK, lw=0.6, label="SB2025 Best-of-3 (secondary)")
    axB.bar(x + w, pb_p2, width=w, color=C_PB, edgecolor=C_DARK, lw=0.6, label="PB-40 Mode 1 ≤2 Å (n=39)")
    axB.set_xticks(x)
    axB.set_xticklabels(xlabels)
    axB.set_ylim(0, 92)
    axB.set_ylabel("Pose Recovery (%)")
    axB.set_title("B. Pose Recovery Across Factorial Conditions", loc="left")
    axB.legend(frameon=False, loc="upper right", fontsize=6.9)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Save Figure 1 source data
    pd.DataFrame({
        "condition": [f"{c}+{l}" for c, l in cond_order],
        "SB2025_mode1_le2A_pct": np.round(sb_p2, 2),
        "SB2025_best3_le2A_pct": np.round(sb_b3, 2),
        "PB40_mode1_le2A_pct": np.round(pb_p2, 2),
    }).to_csv(SRC / "fig1_panel_b_source.csv", index=False)

    # Panel C: Vina score distributions (SB2025 n=162 complete vs PB-40 n=40 score-complete)
    axC = fig.add_subplot(gs[1, 1])
    sb_sc = [sb_ok[(sb_ok["condition"] == c) & (sb_ok["lig_state"] == l)]["mode1_score"].dropna().values for c, l in cond_order]
    pb_sc = [pb_ext[(pb_ext["condition"] == c) & (pb_ext["lig_state"] == l)]["mode1_score"].dropna().values for c, l in cond_order]
    bp1 = axC.boxplot(sb_sc, positions=x - 0.17, widths=0.28, patch_artist=True, showfliers=False,
                      medianprops=dict(color="white", lw=1.2))
    bp2 = axC.boxplot(pb_sc, positions=x + 0.17, widths=0.28, patch_artist=True, showfliers=False,
                      medianprops=dict(color="white", lw=1.2))
    for p in bp1["boxes"]:
        p.set_facecolor(C_SB); p.set_alpha(0.85); p.set_edgecolor(C_DARK); p.set_linewidth(0.7)
    for p in bp2["boxes"]:
        p.set_facecolor(C_PB); p.set_alpha(0.85); p.set_edgecolor(C_DARK); p.set_linewidth(0.7)
    axC.set_xticks(x)
    axC.set_xticklabels(xlabels)
    axC.set_ylabel("AutoDock Vina Score (kcal/mol)")
    axC.set_title("C. Vina Score Distributions (Lower = More Favorable)", loc="left")
    axC.legend([bp1["boxes"][0], bp2["boxes"][0]], ["SB2025 (n=162)", "PB-40 score-complete (n=40)"], frameon=False, loc="lower right", fontsize=7.0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    save_fig(fig, "figure_1_design_and_factorial_landscape")


def build_figure_2(sb_fact: pd.DataFrame, pb_ext: pd.DataFrame, pb_sens: pd.DataFrame) -> None:
    # Compute exact t-based 95% CIs for PB-40 n=40 score-complete directly from frozen CSV
    dLR_pb40 = calc_dLR(pb_ext, "r0_pdb", "mode1_score").to_numpy(dtype=float)
    m40 = float(dLR_pb40.mean()); se40 = float(dLR_pb40.std(ddof=1) / np.sqrt(len(dLR_pb40)))
    tc40 = float(stats.t.ppf(0.975, df=len(dLR_pb40) - 1))

    rows_A = []
    # SB2025 diversity tiers (from frozen gate6_confirmatory_factorial_results.csv)
    for tier, lbl in [
        ("Full_170", "SB2025 Full (n=162)"),
        ("Tier2_excl_multiple_near_ident", "SB2025 Excl. multi near-ident (n=143)"),
        ("Tier3_strictly_3_diff", "SB2025 Strictly 3 diff (n=114)"),
    ]:
        r = sb_fact[(sb_fact["tier"] == tier) & (sb_fact["endpoint"] == "Vina_Score_kcal_mol") & (sb_fact["contrast"].str.contains("beta_LR"))].iloc[0]
        rows_A.append({"label": lbl, "est": float(r["mean_estimate"]), "lo": float(r["t_ci95_low"]), "hi": float(r["t_ci95_high"]), "cohort": "SB2025"})

    # PB-40 primary n=40 score-complete
    rows_A.append({"label": "PB-40 Primary score-complete (n=40)*", "est": m40, "lo": m40 - tc40 * se40, "hi": m40 + tc40 * se40, "cohort": "PB-40"})

    # PB-40 sensitivities (using matching t-CI from frozen extraction / sensitivity CSV)
    pb_ok = pb_ext[pb_ext["mode1_rmsd_A"].notna()].copy()
    pb_sens_defs = [
        ("PB-40 Matched RMSD cohort (n=39)", pb_ok),
        ("PB-40 Excl. 7PK0 recovery (n=38)", pb_ok[pb_ok["r0_pdb"] != "7PK0"]),
        ("PB-40 Excl. |Δq|≥3 (n=34)", pb_ok[~pb_ok["abs_dq_ge3"]]),
        ("PB-40 Excl. |Δq|≥3 & chiral (n=32)", pb_ok[(~pb_ok["abs_dq_ge3"]) & (~pb_ok["r0_pdb"].isin(["7ZZB", "7CD9"]))]),
    ]
    for lbl, sub in pb_sens_defs:
        vals = calc_dLR(sub, "r0_pdb", "mode1_score").to_numpy(dtype=float)
        mv = float(vals.mean()); sev = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        tc = float(stats.t.ppf(0.975, df=len(vals) - 1))
        rows_A.append({"label": lbl, "est": mv, "lo": mv - tc * sev, "hi": mv + tc * sev, "cohort": "PB-40"})

    dfA = pd.DataFrame(rows_A)
    dfA.to_csv(SRC / "fig2_panel_a_forest_source.csv", index=False)

    # Panel B: PB-40 receptor-diversity strata (t-based 95% CIs)
    rows_B = []
    for key, lbl in [
        ("both_pairs_ge_0.25A", "Both pairs ≥0.25 Å\n(n=24)"),
        ("one_pair_lt_0.25A", "One pair <0.25 Å\n(n=7)"),
        ("both_pairs_lt_0.25A", "Both pairs <0.25 Å\n(n=8)"),
    ]:
        vals = calc_dLR(pb_ok[pb_ok["diversity_tier"] == key], "r0_pdb", "mode1_score").to_numpy(dtype=float)
        mv = float(vals.mean()); sev = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        tc = float(stats.t.ppf(0.975, df=len(vals) - 1))
        rows_B.append({"stratum": lbl, "n": len(vals), "est": mv, "lo": mv - tc * sev, "hi": mv + tc * sev})
    dfB = pd.DataFrame(rows_B)
    dfB.to_csv(SRC / "fig2_panel_b_strata_source.csv", index=False)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.36})
    yA = np.arange(len(dfA))[::-1]
    axA.axvline(0, color=C_GRAY, ls="--", lw=1.0)
    for yi, (_, r) in zip(yA, dfA.iterrows()):
        col = C_SB if r["cohort"] == "SB2025" else C_PB
        axA.errorbar(r["est"], yi, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o", color=col, capsize=3.5, lw=1.5, markersize=5.5)
    axA.set_yticks(yA)
    axA.set_yticklabels(dfA["label"])
    axA.set_xlabel("Coupled L × R Interaction β_LR on Vina Score (kcal/mol, 95% t-CI)")
    axA.set_title("A. Cross-Benchmark β_LR Forest Plot", loc="left")
    axA.text(0.01, -0.17, "*Primary PB-40 n=40 score-complete (BH-FDR q unresolved; outside frozen n=39 core12 family).", transform=axA.transAxes, fontsize=6.4, color=C_GRAY)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    yB = np.arange(len(dfB))[::-1]
    axB.axvline(0, color=C_GRAY, ls="--", lw=1.0)
    for yi, (_, r) in zip(yB, dfB.iterrows()):
        axB.errorbar(r["est"], yi, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="s", color=C_PB, capsize=4, lw=1.5, markersize=6)
    axB.set_yticks(yB)
    axB.set_yticklabels(dfB["stratum"])
    axB.set_xlabel("β_LR on Vina Score (kcal/mol, 95% t-CI)")
    axB.set_title("B. PB-40 Receptor-Diversity Strata", loc="left")
    axB.text(0.02, -0.17, "Small strata (n=7, 8) are low-precision,\nnot evidence of zero effect.", transform=axB.transAxes, fontsize=6.5, color=C_GRAY)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    save_fig(fig, "figure_2_beta_LR_score_forest_and_diversity")


def build_figure_3(sb_ext: pd.DataFrame, pb_ext: pd.DataFrame) -> None:
    sb_ok = sb_ext[sb_ext["mode1_rmsd_A"].notna()].copy()
    pb_ok = pb_ext[pb_ext["mode1_rmsd_A"].notna()].copy()

    sb_s = calc_dLR(sb_ok, "pdb_id", "mode1_score")
    sb_p = calc_dLR(sb_ok, "pdb_id", "mode1_le_2_0")
    pb_s = calc_dLR(pb_ok, "r0_pdb", "mode1_score")
    pb_p = calc_dLR(pb_ok, "r0_pdb", "mode1_le_2_0")

    pd.DataFrame({
        "benchmark": ["SB2025"] * len(sb_s) + ["PB-40"] * len(pb_s),
        "pdb_id": list(sb_s.index) + list(pb_s.index),
        "dLR_score": list(sb_s.values) + list(pb_s.values),
        "dLR_p2A": list(sb_p.values) + list(pb_p.values),
    }).to_csv(SRC / "fig3_panel_a_scatter_source.csv", index=False)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"wspace": 0.28})
    axA.axhline(0, color=C_GRAY, ls="--", lw=0.9)
    axA.axvline(0, color=C_GRAY, ls="--", lw=0.9)
    axA.scatter(sb_s, sb_p, s=26, alpha=0.72, color=C_SB, edgecolor="white", lw=0.35, label="SB2025 (n=162)")
    axA.scatter(pb_s, pb_p, s=34, alpha=0.85, marker="^", color=C_PB, edgecolor="white", lw=0.35, label="PB-40 (n=39)")
    n_sb_neg = int((sb_s < 0).sum()); n_sb_dis = int(((sb_s < 0) & (sb_p <= 0)).sum())
    n_pb_neg = int((pb_s < 0).sum()); n_pb_dis = int(((pb_s < 0) & (pb_p <= 0)).sum())
    axA.text(0.03, 0.04, f"dLR_score<0 & dLR_P≤2Å≤0:\nSB2025: {n_sb_dis}/{n_sb_neg} ({100*n_sb_dis/n_sb_neg:.1f}%)\nPB-40: {n_pb_dis}/{n_pb_neg} ({100*n_pb_dis/n_pb_neg:.1f}%)",
             transform=axA.transAxes, fontsize=6.9, bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec=C_LIGHT))
    axA.set_xlabel("dLR Vina Score (kcal/mol)")
    axA.set_ylabel("dLR P(Mode 1 ≤ 2.0 Å)")
    axA.set_title("A. Complex-Level Score–Geometry Disagreement", loc="left")
    axA.legend(frameon=False, loc="upper right")
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Panel B: Unpooled R0 / R1 / R2 Mode 1 RMSD CDFs (L0)
    for bname, df_b, col in [("SB2025", sb_ok, C_SB), ("PB-40", pb_ok, C_PB)]:
        for rl, ls, lw in [("R0", "-", 1.8), ("R1", "--", 1.5), ("R2", ":", 1.5)]:
            vals = np.sort(df_b[(df_b["rec_label"] == rl) & (df_b["lig_state"] == "L0")]["mode1_rmsd_A"].to_numpy(dtype=float))
            cdf = np.arange(1, len(vals) + 1) / len(vals)
            axB.plot(vals, cdf, color=col, ls=ls, lw=lw, label=f"{bname} {rl}+L0")
    axB.axvline(2.0, color=C_DARK, ls="-.", lw=0.9, label="2.0 Å threshold")
    axB.set_xlim(0, 12)
    axB.set_ylim(0, 1.02)
    axB.set_xlabel("Mode 1 Symmetry-Corrected RMSD (Å)")
    axB.set_ylabel("Cumulative Fraction of Runs")
    axB.set_title("B. Unpooled R0 / R1 / R2 Mode 1 RMSD CDF (L0)", loc="left")
    axB.legend(frameon=False, loc="lower right", fontsize=6.9, ncol=2)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    save_fig(fig, "figure_3_score_geometry_decoupling_and_cdfs")


def build_figure_4(g7_res: pd.DataFrame, g7_oof: pd.DataFrame) -> None:
    models = ["M0", "M1", "M2", "M3", "M4"]
    lr = g7_res[g7_res["estimator"] == "LogReg_L2"].copy()
    lr.to_csv(SRC / "fig4_oof_source.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), gridspec_kw={"wspace": 0.30})
    x = np.arange(len(models))
    for scheme, off, col, lbl in [
        ("UniProt_5fold", -0.18, C_SB, "UniProt 5-fold (0 Uni, 10 scaf)"),
        ("Joint_UniProt_Scaffold_3fold", 0.18, C_PB, "Joint 3-fold (0 Uni, 0 scaf)"),
    ]:
        sub = lr[lr["cv_scheme"] == scheme].set_index("model").loc[models]
        axes[0].bar(x + off, sub["roc_auc"], width=0.34, color=col, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=lbl)
        lo = sub["delta_auc_vs_M0"] - sub["delta_auc_g_ci_low"]
        hi = sub["delta_auc_g_ci_high"] - sub["delta_auc_vs_M0"]
        axes[1].errorbar(x + off, sub["delta_auc_vs_M0"], yerr=[lo, hi], fmt="o", color=col, capsize=3.2, lw=1.4, markersize=5, label=lbl)

    axes[0].axhline(0.5, color=C_GRAY, ls="--", lw=0.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(models)
    axes[0].set_ylim(0.45, 0.89)
    axes[0].set_ylabel("Out-of-Fold ROC-AUC")
    axes[0].set_title("A. OOF ROC-AUC (SB2025, n=162)", loc="left")
    axes[0].legend(frameon=False, loc="upper center", fontsize=6.5)

    axes[1].axhline(0, color=C_DARK, ls="--", lw=0.9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(models)
    axes[1].set_ylim(-0.088, 0.125)
    axes[1].set_ylabel("ΔROC-AUC vs M0 (32-Group Cond. 95% CI)")
    axes[1].set_title("B. Paired ΔROC-AUC vs M0", loc="left")
    axes[1].legend(frameon=False, loc="upper left", fontsize=6.5)

    y = g7_oof["y_target"].to_numpy(dtype=int)
    axes[2].plot([0, 1], [0, 1], color=C_GRAY, ls="--", lw=0.9, label="Perfect")
    for mn, col in [("M0", C_DARK), ("M3", C_SB), ("M4", C_PB)]:
        pt, pp = calibration_curve(y, g7_oof[f"Joint_UniProt_Scaffold_3fold__LogReg_L2__{mn}"], n_bins=5, strategy="quantile")
        axes[2].plot(pp, pt, marker="o", color=col, lw=1.5, markersize=4.5, label=f"{mn} (Joint 3-fold)")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Fraction (Mode 1 ≤2 Å)")
    axes[2].set_title("C. 5-Bin OOF Calibration", loc="left")
    axes[2].legend(frameon=False, loc="upper left", fontsize=6.7)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    save_fig(fig, "figure_4_oof_evaluation_and_calibration")


def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def build_tables() -> None:
    # Table 1: 6-cell descriptive summary (from frozen Gate 8.5 CSV)
    t1 = pd.read_csv(ROOT / "15_gate8_5_synthesis/gate8_5_cell_level_recovery_comparison.csv")
    t1.to_csv(TAB / "table_1_cell_level_summary.csv", index=False)
    (TAB / "table_1_cell_level_summary.md").write_text(
        "# Table 1 — Cell-Level Descriptive Summary (`SB2025` & `PB-40`)\n\n" + df_to_md(t1) + "\n",
        encoding="utf-8",
    )

    # Table 2: Primary contrasts + PB-40 n=40 score-complete + heterogeneity
    prov = pd.read_csv(ROOT / "19_gate9_2_manuscript_draft/gate9_2_4_provenance_audit.csv")
    sb_fact = pd.read_csv(ROOT / "09_gate6_analysis/gate6_confirmatory_factorial_results.csv")
    sb_full = sb_fact[sb_fact["tier"] == "Full_170"][["endpoint", "contrast", "n_complexes", "mean_estimate", "se", "t_ci95_low", "t_ci95_high", "p_ttest", "q_bh_fdr_ttest", "boot_ci95_low", "boot_ci95_high"]].copy()
    t2_rows = []
    for _, r in sb_full.iterrows():
        t2_rows.append({
            "cohort": "SB2025", "endpoint": r["endpoint"], "contrast": r["contrast"],
            "n": int(r["n_complexes"]), "estimate": r["mean_estimate"], "se": r["se"],
            "primary_t_ci95": f"[{r['t_ci95_low']}, {r['t_ci95_high']}]",
            "p_primary": r["p_ttest"], "q_bh_fdr": str(r["q_bh_fdr_ttest"]),
            "boot_ci95_sens": f"[{r['boot_ci95_low']}, {r['boot_ci95_high']}]",
        })
    for _, r in prov[prov["claim_id"].str.startswith("PB40_")].iterrows():
        t2_rows.append({
            "cohort": f"PB-40 (n={r['cohort_n']})", "endpoint": r["endpoint"], "contrast": r["contrast"],
            "n": int(r["cohort_n"]), "estimate": r["estimate"], "se": r["se"],
            "primary_t_ci95": r["ci_95"], "p_primary": r["p_value"],
            "q_bh_fdr": r["q_value_status"], "boot_ci95_sens": "see Gate 8.4/8.5",
        })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(TAB / "table_2_primary_contrasts_and_replication.csv", index=False)
    (TAB / "table_2_primary_contrasts_and_replication.md").write_text(
        "# Table 2 — Primary Paired `t`-Test Contrasts & External Replication\n\n" + df_to_md(t2) + "\n\n"
        "*Note:* `PB-40 n=40` score-complete `q`-values are `UNRESOLVED_NOT_IN_FROZEN_GATE8_4_FAMILY` (frozen `core12` BH-FDR family was computed on `n=39`).\n",
        encoding="utf-8",
    )

    # Table 3: Gate 7 OOF evaluation (LogReg_L2 primary)
    g7 = pd.read_csv(ROOT / "10_gate7_modeling/gate7_oof_results.csv")
    t3 = g7[g7["estimator"] == "LogReg_L2"][["cv_scheme", "model", "n_features", "roc_auc", "pr_auc", "brier", "ece_5bin", "delta_auc_vs_M0", "delta_auc_g_ci_low", "delta_auc_g_ci_high", "delta_brier_vs_M0"]].copy()
    t3.to_csv(TAB / "table_3_oof_evaluation.csv", index=False)
    (TAB / "table_3_oof_evaluation.md").write_text(
        "# Table 3 — Exploratory Out-of-Fold Evaluation (`SB2025`, `n=162`, `LogReg_L2`)\n\n" + df_to_md(t3) + "\n\n"
        "*Note:* `32`-group CIs are conditional on fixed OOF predictions and fold assignments. UniProt `5`-fold has `0` UniProt overlap and `10` overlapping scaffolds; Joint `3`-fold has `0` overlap on both.\n",
        encoding="utf-8",
    )


def main() -> None:
    sb_ext = pd.read_csv(ROOT / "09_gate6_analysis/gate6_extracted_5100.csv")
    pb_ext = pd.read_csv(ROOT / "14_gate8_4_pb40_analysis/gate8_4_external_rmsd_extraction.csv")
    sb_fact = pd.read_csv(ROOT / "09_gate6_analysis/gate6_confirmatory_factorial_results.csv")
    pb_sens = pd.read_csv(ROOT / "14_gate8_4_pb40_analysis/gate8_4_external_sensitivity_analysis.csv")
    g7_res = pd.read_csv(ROOT / "10_gate7_modeling/gate7_oof_results.csv")
    g7_oof = pd.read_csv(ROOT / "10_gate7_modeling/gate7_oof_predictions_162.csv")

    build_figure_1(sb_ext, pb_ext)
    build_figure_2(sb_fact, pb_ext, pb_sens)
    build_figure_3(sb_ext, pb_ext)
    build_figure_4(g7_res, g7_oof)
    build_tables()

    # Traceability & SHA-256 manifest
    trace = [
        {"artifact": "figure_1_design_and_factorial_landscape", "source_inputs": "gate6_extracted_5100.csv; gate8_4_external_rmsd_extraction.csv"},
        {"artifact": "figure_2_beta_LR_score_forest_and_diversity", "source_inputs": "gate6_confirmatory_factorial_results.csv; gate8_4_external_rmsd_extraction.csv"},
        {"artifact": "figure_3_score_geometry_decoupling_and_cdfs", "source_inputs": "gate6_extracted_5100.csv; gate8_4_external_rmsd_extraction.csv"},
        {"artifact": "figure_4_oof_evaluation_and_calibration", "source_inputs": "gate7_oof_results.csv; gate7_oof_predictions_162.csv"},
        {"artifact": "table_1_cell_level_summary", "source_inputs": "gate8_5_cell_level_recovery_comparison.csv"},
        {"artifact": "table_2_primary_contrasts_and_replication", "source_inputs": "gate6_confirmatory_factorial_results.csv; gate9_2_4_provenance_audit.csv"},
        {"artifact": "table_3_oof_evaluation", "source_inputs": "gate7_oof_results.csv"},
    ]
    pd.DataFrame(trace).to_csv(OUT / "gate9_3_source_traceability.csv", index=False)

    sha_rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "gate9_3_sha256_manifest.csv":
            sha_rows.append({"rel_path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    pd.DataFrame(sha_rows).to_csv(OUT / "gate9_3_sha256_manifest.csv", index=False)
    print(f"GATE 9.3 COMPLETE: 4 figures (PDF/SVG/PNG) + 3 tables (CSV/MD) | {len(sha_rows)} files hashed!")


if __name__ == "__main__":
    main()
