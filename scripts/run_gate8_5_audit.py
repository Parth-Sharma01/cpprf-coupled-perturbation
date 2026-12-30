r"""CPPRF Gate 8.5 — Independent Cross-Benchmark Synthesis & Statistical Consistency Audit.

Strictly read-only on all previous gates. ZERO new docking, ZERO ML training,
ZERO automatic pooling, ZERO manuscript drafting.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

ROOT = Path(r"C:\CPPRF_JCAMD")
G6 = ROOT / "09_gate6_analysis"
G84 = ROOT / "14_gate8_4_pb40_analysis"
OUT = ROOT / "15_gate8_5_synthesis"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_manifest(csv_path: Path) -> tuple[int, int]:
    df = pd.read_csv(csv_path)
    ok = sum(1 for _, r in df.iterrows() if (ROOT / r["rel_path"]).exists() and sha256_file(ROOT / r["rel_path"]) == r["sha256"])
    return ok, len(df)


def main() -> None:
    # === 1. INTEGRITY PREFLIGHT ===
    m_g84_ok, m_g84_tot = verify_manifest(G84 / "gate8_4_sha256_manifest.csv")
    m_g6_ok, m_g6_tot = verify_manifest(G6 / "gate6_sha256_manifest.csv")
    assert m_g84_ok == m_g84_tot and m_g6_ok == m_g6_tot, "Manifest hash check failed!"
    print(f"PREFLIGHT PASS: Gate 6 {m_g6_ok}/{m_g6_tot} exact | Gate 8.4 {m_g84_ok}/{m_g84_tot} exact", flush=True)

    sb_ext = pd.read_csv(G6 / "gate6_extracted_5100.csv")
    pb_ext = pd.read_csv(G84 / "gate8_4_external_rmsd_extraction.csv")

    # === 2. RESOLVE PB-40 VINA SCORE beta_LR CI vs p-VALUE DISCREPANCY ===
    # Compare exact paired t-test CI (parametric) vs percentile bootstrap CI (4,000 draws) vs Wilcoxon
    # Also check PB-40 INCLUDING 7ZHP on Vina Score ONLY (since all 30 Vina scores exist for 7ZHP!)
    def get_beta_lr_stats(df_in: pd.DataFrame, id_col: str, metric: str):
        cell = df_in.groupby([id_col, "condition", "lig_state"], as_index=False)[metric].mean()
        piv = cell.pivot(index=id_col, columns=["condition", "lig_state"], values=metric).dropna()
        vals = ((piv[("cross", "L1")] - piv[("cross", "L0")]) - (piv[("self", "L1")] - piv[("self", "L0")])).to_numpy(dtype=float)
        n = len(vals)
        mean = float(vals.mean())
        se = float(vals.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        t_stat = mean / se
        p_t = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
        p_w = float(stats.wilcoxon(vals).pvalue)
        rng = np.random.default_rng(2026)
        boots = np.array([rng.choice(vals, size=n, replace=True).mean() for _ in range(4000)])
        lo_b, hi_b = np.percentile(boots, [2.5, 97.5])
        p_b = float(2 * min(np.mean(boots >= 0), np.mean(boots <= 0)))
        return {
            "n": n, "mean": round(mean, 5), "se": round(se, 5),
            "t_stat": round(t_stat, 4), "df": n - 1,
            "t_ci_low": round(mean - t_crit * se, 5), "t_ci_high": round(mean + t_crit * se, 5),
            "p_ttest": round(p_t, 6),
            "boot_ci_low": round(float(lo_b), 5), "boot_ci_high": round(float(hi_b), 5),
            "p_boot_2sided": round(p_b, 6),
            "p_wilcoxon": round(p_w, 6),
        }

    pb_ok = pb_ext[pb_ext["mode1_rmsd_A"].notna()].copy()
    discrep = {
        "PB40_n39_excl_7ZHP_Vina_Score": get_beta_lr_stats(pb_ok, "r0_pdb", "mode1_score"),
        "PB40_n40_incl_7ZHP_Vina_Score_ONLY": get_beta_lr_stats(pb_ext, "r0_pdb", "mode1_score"),
        "SB2025_n162_Vina_Score": get_beta_lr_stats(sb_ext[sb_ext["mode1_rmsd_A"].notna()], "pdb_id", "mode1_score"),
    }
    print("\n=== INFERENCE CONSISTENCY CHECK (Vina Score beta_LR) ===")
    print(json.dumps(discrep, indent=2))

    # === 3. RECONCILE ALL 9 PRIMARY CONTRASTS DIRECTLY FROM SOURCE TABLES ===
    sb_res = pd.read_csv(G6 / "gate6_confirmatory_factorial_results.csv")
    sb_res = sb_res[sb_res["tier"] == "Full_170"]
    pb_res = pd.read_csv(G84 / "gate8_4_external_interaction_analysis.csv")
    cmp_rows, het_rows = [], []
    for ep in ["Vina_Score_kcal_mol", "Mode1_RMSD_A", "P(Mode1<=2.0A)"]:
        for cn_sb, cn_pb in [("beta_L (L1 at self)", "beta_L"), ("beta_R (cross at L0)", "beta_R"), ("beta_LR (interaction)", "beta_LR")]:
            s = sb_res[(sb_res["endpoint"] == ep) & (sb_res["contrast"] == cn_sb)].iloc[0]
            p = pb_res[(pb_res["endpoint"] == ep) & (pb_res["contrast"] == cn_pb)].iloc[0]
            sign_ok = bool(np.sign(float(s["mean_estimate"])) == np.sign(float(p["mean"])))
            diff = float(p["mean"]) - float(s["mean_estimate"])
            se_diff = float(np.sqrt(float(s["se"]) ** 2 + float(p["se"]) ** 2))
            z = diff / se_diff
            p_het = float(2 * stats.norm.sf(abs(z)))
            cmp_rows.append({
                "endpoint": ep, "contrast": cn_pb,
                "SB2025_n": int(s["n_complexes"]), "SB2025_est": float(s["mean_estimate"]),
                "SB2025_boot_ci95": f"[{s['boot_ci95_low']}, {s['boot_ci95_high']}]",
                "SB2025_t_ci95": f"[{s['t_ci95_low']}, {s['t_ci95_high']}]",
                "SB2025_p_ttest": float(s["p_ttest"]), "SB2025_q_bh": float(s["q_bh_fdr_ttest"]),
                "PB40_n": int(p["n"]), "PB40_est": float(p["mean"]),
                "PB40_boot_ci95": f"[{p['ci_low']}, {p['ci_high']}]",
                "PB40_p_ttest": float(p["p_ttest"]), "PB40_q_bh": float(p["q_bh_fdr_core12"]),
                "sign_agreement": sign_ok,
                "method_note": "Paired cell-mean t-test (p) & percentile bootstrap (CI)",
            })
            het_rows.append({
                "endpoint": ep, "contrast": cn_pb,
                "diff_PB_minus_SB": round(diff, 5), "se_diff": round(se_diff, 5),
                "ci95_diff_low": round(diff - 1.96 * se_diff, 5),
                "ci95_diff_high": round(diff + 1.96 * se_diff, 5),
                "z_stat": round(z, 4), "p_heterogeneity": round(p_het, 6),
                "interpretation": "HETEROGENEOUS_p<0.05" if p_het < 0.05 else "NO_STAT_HETERO_NOT_PROOF_OF_EQUIVALENCE",
            })
    cmp_df = pd.DataFrame(cmp_rows)
    het_df = pd.DataFrame(het_rows)
    cmp_df.to_csv(OUT / "gate8_5_primary_contrasts_reconciliation.csv", index=False)
    het_df.to_csv(OUT / "gate8_5_cross_benchmark_heterogeneity.csv", index=False)

    # === 4. CELL-LEVEL RECOVERY COMPARISON (ALL 6 R0/R1/R2 x L0/L1 CELLS IN BOTH BENCHMARKS) ===
    cell_rows = []
    for bname, df_b, id_col in [("SB2025", sb_ext[sb_ext["mode1_rmsd_A"].notna()], "pdb_id"), ("PB40", pb_ok, "r0_pdb")]:
        for (rl, ll), g in df_b.groupby(["rec_label", "lig_state"]):
            cell_rows.append({
                "benchmark": bname, "rec_label": rl, "lig_state": ll,
                "n_jobs": int(len(g)), "n_complexes": int(g[id_col].nunique()),
                "rmsd_median_A": round(float(g["mode1_rmsd_A"].median()), 4),
                "rmsd_mean_A": round(float(g["mode1_rmsd_A"].mean()), 4),
                "p_le_1_5A": round(float(g["mode1_le_1_5"].mean()), 4),
                "p_le_2_0A": round(float(g["mode1_le_2_0"].mean()), 4),
                "p_le_2_5A": round(float(g["mode1_le_2_5"].mean()), 4),
                "p_le_3_0A": round(float(g["mode1_le_3_0"].mean()), 4),
                "score_mean": round(float(g["mode1_score"].mean()), 4),
            })
    cell_df = pd.DataFrame(cell_rows)
    cell_df.to_csv(OUT / "gate8_5_cell_level_recovery_comparison.csv", index=False)

    (OUT / "gate8_5_inference_discrepancy.json").write_text(json.dumps(discrep, indent=2), encoding="utf-8")

    print(f"\n=== 9/9 SIGN AGREEMENT CHECK: {int(cmp_df['sign_agreement'].sum())}/{len(cmp_df)} ===")
    print(cmp_df[["endpoint", "contrast", "SB2025_est", "PB40_est", "SB2025_p_ttest", "PB40_p_ttest", "sign_agreement"]].to_string(index=False))
    print("\n=== CROSS-BENCHMARK HETEROGENEITY ===")
    print(het_df[["endpoint", "contrast", "diff_PB_minus_SB", "ci95_diff_low", "ci95_diff_high", "p_heterogeneity", "interpretation"]].to_string(index=False))
    print("\n=== 6-CELL LEVEL COMPARISON (BOTH BENCHMARKS) ===")
    print(cell_df[["benchmark", "rec_label", "lig_state", "n_complexes", "rmsd_median_A", "p_le_1_5A", "p_le_2_0A", "p_le_2_5A", "p_le_3_0A", "score_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
