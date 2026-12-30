import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestPower

OUT = Path(r"C:\CPPRF_JCAMD\37_major_upgrade_vinardo_and_cases")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Load frozen extracted outputs (read-only)
sb = pd.read_csv(r"C:\CPPRF_JCAMD\09_gate6_analysis\gate6_extracted_5100.csv")
pb = pd.read_csv(r"C:\CPPRF_JCAMD\14_gate8_4_pb40_analysis\gate8_4_external_rmsd_extraction.csv")

def cell_table(df, id_col):
    # Collapse 5 seeds per (complex, rec_label, lig_state)
    c = (
        df.groupby([id_col, "rec_label", "lig_state"], as_index=False)
        .agg(
            score=("mode1_score", "mean"),
            rmsd=("mode1_rmsd_A", "mean"),
            p2a=("mode1_le_2_0", "mean"),
        )
    )
    piv_s = c.pivot(index=id_col, columns=["rec_label", "lig_state"], values="score")
    piv_r = c.pivot(index=id_col, columns=["rec_label", "lig_state"], values="rmsd")
    piv_p = c.pivot(index=id_col, columns=["rec_label", "lig_state"], values="p2a")
    res = pd.DataFrame(index=piv_s.index)
    for tag, piv in [("score", piv_s), ("rmsd", piv_r), ("p2a", piv_p)]:
        r0l0 = piv[("R0", "L0")]
        r0l1 = piv[("R0", "L1")]
        crl0 = 0.5 * (piv[("R1", "L0")] + piv[("R2", "L0")])
        crl1 = 0.5 * (piv[("R1", "L1")] + piv[("R2", "L1")])
        res[f"{tag}_R0_L0"] = r0l0
        res[f"{tag}_R0_L1"] = r0l1
        res[f"{tag}_cross_L0"] = crl0
        res[f"{tag}_cross_L1"] = crl1
        res[f"dL_self_{tag}"] = r0l1 - r0l0
        res[f"dL_cross_{tag}"] = crl1 - crl0
        res[f"dLR_{tag}"] = (crl1 - crl0) - (r0l1 - r0l0)
    return res

sb_ct = cell_table(sb, "pdb_id")
pb_ct = cell_table(pb, "r0_pdb")

# Matched RMSD-complete cohorts
sb_m = sb_ct.dropna(subset=["dLR_rmsd", "dLR_p2a", "dLR_score"]).copy()
pb_m = pb_ct.dropna(subset=["dLR_rmsd", "dLR_p2a", "dLR_score"]).copy()
pb_s = pb_ct.dropna(subset=["dLR_score"]).copy()

# 2. Formal PB-40 Statistical Power Calculation
power_calc = TTestPower()
sd_pb40_score = float(pb_s["dLR_score"].std(ddof=1))
sd_pb39_score = float(pb_m["dLR_score"].std(ddof=1))
sd_pb39_p2a = float(pb_m["dLR_p2a"].std(ddof=1))
sd_pb39_rmsd = float(pb_m["dLR_rmsd"].std(ddof=1))

# SB2025 observed effect sizes (for cross-benchmark power check)
sb_eff_score = float(sb_m["dLR_score"].mean())
sb_eff_p2a = float(sb_m["dLR_p2a"].mean())
sb_eff_rmsd = float(sb_m["dLR_rmsd"].mean())

power_summary = {
    "PB40_n40_score_sd": round(sd_pb40_score, 4),
    "PB40_n40_score_MDE_80pct_kcal_mol": round(float(power_calc.solve_power(nobs=40, power=0.80, alpha=0.05) * sd_pb40_score), 4),
    "PB40_n40_power_for_SB2025_effect": round(float(power_calc.power(effect_size=abs(sb_eff_score) / sd_pb40_score, nobs=40, alpha=0.05)), 4),
    "PB40_n39_score_sd": round(sd_pb39_score, 4),
    "PB40_n39_score_MDE_80pct_kcal_mol": round(float(power_calc.solve_power(nobs=39, power=0.80, alpha=0.05) * sd_pb39_score), 4),
    "PB40_n39_power_for_SB2025_effect": round(float(power_calc.power(effect_size=abs(sb_eff_score) / sd_pb39_score, nobs=39, alpha=0.05)), 4),
    "PB40_n39_p2a_MDE_80pct": round(float(power_calc.solve_power(nobs=39, power=0.80, alpha=0.05) * sd_pb39_p2a), 4),
    "PB40_n39_power_for_SB2025_p2a_effect": round(float(power_calc.power(effect_size=abs(sb_eff_p2a) / sd_pb39_p2a, nobs=39, alpha=0.05)), 4),
    "PB40_n39_rmsd_MDE_80pct_A": round(float(power_calc.solve_power(nobs=39, power=0.80, alpha=0.05) * sd_pb39_rmsd), 4),
    "PB40_n39_power_for_SB2025_rmsd_effect": round(float(power_calc.power(effect_size=abs(sb_eff_rmsd) / sd_pb39_rmsd, nobs=39, alpha=0.05)), 4),
    "SB2025_n162_observed_dLR_score": round(sb_eff_score, 4),
    "SB2025_n162_observed_dLR_p2a": round(sb_eff_p2a, 4),
    "SB2025_n162_observed_dLR_rmsd": round(sb_eff_rmsd, 4),
}
(OUT / "pb40_power_analysis.json").write_text(json.dumps(power_summary, indent=2), encoding="utf-8")

# 3. Select 3 concrete, compelling structural case studies (dLR_score < -0.5, dLR_p2a <= 0, dLR_rmsd > 0)
sb_meta = sb[["pdb_id", "uniprot_id", "family"]].drop_duplicates().set_index("pdb_id")
sb_cases = sb_m[(sb_m["dLR_score"] < -0.5) & (sb_m["dLR_p2a"] <= 0.0) & (sb_m["dLR_rmsd"] > 0.5)].copy()
sb_cases = sb_cases.join(sb_meta).sort_values("dLR_score").head(2)
sb_cases["benchmark"] = "SB2025"

pb_cases = pb_m[(pb_m["dLR_score"] < -0.3) & (pb_m["dLR_p2a"] <= 0.0) & (pb_m["dLR_rmsd"] > 0.5)].copy()
pb_cases = pb_cases.sort_values("dLR_score").head(1)
pb_cases["benchmark"] = "PB-40"
pb_cases["family"] = "External PoseBusters"
pb_cases["uniprot_id"] = pb[["r0_pdb", "uniprot_id"]].drop_duplicates().set_index("r0_pdb").loc[pb_cases.index, "uniprot_id"].values

cases = pd.concat([sb_cases, pb_cases])
cases.to_csv(OUT / "score_geometry_case_studies.csv")

print("=== PB-40 POWER ANALYSIS ===")
print(json.dumps(power_summary, indent=2))
print("\n=== TOP 3 CASE STUDIES (dLR_score < 0, dLR_p2a <= 0, dLR_rmsd > 0.5 A) ===")
cols = ["benchmark", "family", "score_R0_L0", "score_R0_L1", "score_cross_L0", "score_cross_L1", "dLR_score", "rmsd_R0_L0", "rmsd_R0_L1", "rmsd_cross_L0", "rmsd_cross_L1", "dLR_rmsd", "dLR_p2a"]
print(cases[cols].round(3).to_string())
