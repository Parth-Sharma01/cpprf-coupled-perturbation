r"""CPPRF Gate 8.4 — External PoseBusters-40 Replication Analysis.

1. Integrity preflight: verifies frozen PB-40 manifest/jobs SHA-256 & ALL 1,200 output hashes.
2. Graph-aware symmetry-corrected heavy-atom RMSD (zero Hungarian fallback; strips Meeko
   macrocycle closure pseudo-atoms G0/CG0 cleanly before matching).
3. Exact factorial estimands (beta_L, beta_R, dL_at_cross, beta_LR) for Vina Score, LE,
   Mode 1 RMSD, Best-of-3 RMSD, and 1.5/2.0/2.5/3.0 A thresholds.
4. Prespecified sensitivities: full PB-40, excl. |dq|>=3 (n=35), excl. 7PK0 (n=39),
   excl. 7ZZB/7CD9 (n=33), R1-only, R2-only, seed-median, and receptor-diversity strata.
5. Side-by-side comparison vs SB2025 (zero automatic pooling) + Welch/heterogeneity check.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, r"C:\CPPRF_JCAMD\04_pilot")
import cpprf_core as core

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(r"C:\CPPRF_JCAMD")
G82 = ROOT / "12_gate8_2_pb_external"
PREP = G82 / "prepared_inputs"
PROD = ROOT / "13_gate8_3_pb40_production"
G6 = ROOT / "09_gate6_analysis"
G62 = ROOT / "09_gate6_2_robustness"
OUT = ROOT / "14_gate8_4_pb40_analysis"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_MAN_SHA = "5623d748de1d48fe0fb08ccb05383954160e2afc9e71fd531a58a3009973ba15"
EXPECTED_JOB_SHA = "e267d69cff3d875b725830b3a64255cdf56f73d723ad7d8527325862db167870"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_models_real_heavy(txt: str):
    scores = [float(l.split()[3]) for l in txt.splitlines() if l.startswith("REMARK VINA RESULT:")]
    models, cur = [], None
    for l in txt.splitlines():
        if l.startswith("MODEL "):
            cur = []
        elif l.startswith("ENDMDL") and cur is not None:
            models.append(cur)
            cur = None
        elif cur is not None and l.startswith(("ATOM", "HETATM")):
            at = l[77:79].strip().upper()
            aname = l[12:16].strip().upper()
            # Skip hydrogens AND Meeko macrocycle closure pseudo-atoms (G0 / CG0)
            if at in {"H", "HD"} or at.startswith("G") or aname.startswith(("G0", "CG0")):
                continue
            el = {"NA": "N", "OA": "O", "SA": "S", "A": "C", "CL": "Cl", "BR": "Br"}.get(at, at.capitalize())
            cur.append((el, float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return scores, models


def build_mol(atoms: list, tmpl: Chem.Mol) -> tuple[Chem.Mol | None, str]:
    if len(atoms) != tmpl.GetNumAtoms():
        return None, f"heavy_mismatch({len(atoms)}!={tmpl.GetNumAtoms()})"
    lines = [
        f"HETATM{i:5d} {e:>2s}{i:<2d} LIG A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {e:>2s}"
        for i, (e, x, y, z) in enumerate(atoms, 1)
    ] + ["END"]
    raw = Chem.MolFromPDBBlock("\n".join(lines), sanitize=False, removeHs=True, proximityBonding=True)
    if raw is None:
        return None, "pdb_block_failed"
    try:
        rb = AllChem.AssignBondOrdersFromTemplate(tmpl, raw)
        Chem.SanitizeMol(rb)
        return rb, "template_exact"
    except Exception:
        try:
            tk = Chem.Mol(tmpl)
            Chem.Kekulize(tk, clearAromaticFlags=True)
            rb = AllChem.AssignBondOrdersFromTemplate(tk, raw)
            Chem.SanitizeMol(rb)
            return rb, "template_kekule"
        except Exception:
            return raw, "raw_unsanitized"


def boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    draws = np.array([rng.choice(vals, size=n, replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    m = len(arr)
    order = np.argsort(arr)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        prev = min(prev, arr[idx] * m / (r + 1))
        q[idx] = prev
    return q.tolist()


def calc_contrasts(df_sub: pd.DataFrame, metric: str, agg: str = "mean", r_alt: str = "cross") -> pd.DataFrame:
    if agg == "mean":
        cell = df_sub.groupby(["r0_pdb", "rec_label", "lig_state"], as_index=False)[metric].mean()
    else:
        cell = df_sub.groupby(["r0_pdb", "rec_label", "lig_state"], as_index=False)[metric].median()
    piv = cell.pivot(index="r0_pdb", columns=["rec_label", "lig_state"], values=metric).dropna()
    if r_alt == "cross":
        y_l0_a = 0.5 * (piv[("R1", "L0")] + piv[("R2", "L0")])
        y_l1_a = 0.5 * (piv[("R1", "L1")] + piv[("R2", "L1")])
    else:
        y_l0_a = piv[(r_alt, "L0")]
        y_l1_a = piv[(r_alt, "L1")]
    y_l0_0, y_l1_0 = piv[("R0", "L0")], piv[("R0", "L1")]
    return pd.DataFrame({
        "r0_pdb": piv.index,
        "beta_L": (y_l1_0 - y_l0_0).values,
        "beta_R": (y_l0_a - y_l0_0).values,
        "dL_at_cross": (y_l1_a - y_l0_a).values,
        "beta_LR": ((y_l1_a - y_l0_a) - (y_l1_0 - y_l0_0)).values,
    })


def summarize_contrast(vals: np.ndarray) -> dict:
    n = len(vals)
    mean = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(n))
    t_stat = mean / se if se > 0 else 0.0
    p_t = float(2 * stats.t.sf(abs(t_stat), df=n - 1)) if se > 0 else 1.0
    try:
        p_w = float(stats.wilcoxon(vals).pvalue)
    except Exception:
        p_w = float("nan")
    lo, hi = boot_ci(vals)
    return {"n": n, "mean": mean, "se": se, "ci_low": lo, "ci_high": hi, "p_ttest": p_t, "p_wilcoxon": p_w}


def main() -> None:
    # === 1. INTEGRITY PREFLIGHT ===
    man_p = G82 / "frozen_pb40_manifest.csv"
    job_p = G82 / "frozen_pb40_jobs.csv"
    assert sha256_file(man_p) == EXPECTED_MAN_SHA, "PB-40 manifest hash mismatch!"
    assert sha256_file(job_p) == EXPECTED_JOB_SHA, "PB-40 jobs hash mismatch!"

    man = pd.read_csv(man_p, keep_default_na=False)
    jobs = pd.read_csv(job_p, keep_default_na=False)
    final_out_man = pd.read_csv(PROD / "gate8_3_1_final_output_manifest.csv")
    assert len(man) == 40 and len(jobs) == 1200 and len(final_out_man) == 1200
    assert final_out_man["job_id"].nunique() == 1200

    n_hash_ok = 0
    for _, fr in final_out_man.iterrows():
        fp = ROOT / fr["rel_path"]
        if fp.exists() and sha256_file(fp) == fr["sha256"]:
            n_hash_ok += 1
    assert n_hash_ok == 1200, f"Output hash check failed: {n_hash_ok}/1200"
    print(f"PREFLIGHT PASS: manifest+jobs exact | {n_hash_ok}/1,200 output SHA-256 EXACT MATCH", flush=True)

    # Load metadata flags (charge delta & diversity tier)
    div = pd.read_csv(G82 / "gate8_2_3_receptor_diversity.csv")[["r0_pdb", "diversity_tier"]]
    man = man.merge(div, on="r0_pdb", how="left")
    man["delta_q"] = man["l1_charge"].astype(int) - man["l0_charge"].astype(int)
    man["abs_dq_ge3"] = man["delta_q"].abs() >= 3

    # Load ligand templates
    ref_mols, l1_tmpls = {}, {}
    for _, mr in man.iterrows():
        pid = mr["r0_pdb"]
        ref_mols[pid] = Chem.RemoveHs(Chem.SDMolSupplier(str(PREP / pid / "L0_ref.sdf"), removeHs=True)[0])
        l1_tmpls[pid] = Chem.RemoveHs(Chem.SDMolSupplier(str(PREP / pid / "L1_state.sdf"), removeHs=True)[0])

    # === 2. RMSD EXTRACTION (1,200 outputs) ===
    out_map = dict(zip(final_out_man["job_id"], final_out_man["rel_path"]))
    rows = []
    for _, jr in jobs.iterrows():
        jid = jr["job_id"]
        pid = jr["r0_pdb"]
        rlbl = jr["rec_label"]
        llbl = jr["lig_state"]
        seed = int(jr["seed"])
        txt = (ROOT / out_map[jid]).read_text(encoding="utf-8", errors="ignore")
        scores, models = parse_models_real_heavy(txt)
        ref = ref_mols[pid]
        tmpl = ref if llbl == "L0" else l1_tmpls[pid]
        base = {
            "job_id": jid, "r0_pdb": pid, "uniprot_id": jr["uniprot_id"],
            "rec_label": rlbl, "rec_pdb": jr["rec_pdb"], "condition": jr["condition"],
            "lig_state": llbl, "seed": seed, "expected_heavy": ref.GetNumAtoms(),
            "mode1_score": scores[0] if scores else None,
            "n_modes": len(scores), "mode1_rmsd_A": np.nan, "best3_rmsd_A": np.nan,
            "rmsd_method": "none", "recon_method": "none",
            "mode1_le_1_5": np.nan, "mode1_le_2_0": np.nan, "mode1_le_2_5": np.nan, "mode1_le_3_0": np.nan,
            "best3_le_2_0": np.nan, "qc_error": "",
        }
        if not scores or not models:
            base["qc_error"] = "no_models"
            rows.append(base)
            continue
        rmsds, meths, recon0 = [], [], "none"
        for mi, ma in enumerate(models):
            pm, rmeth = build_mol(ma, tmpl)
            if mi == 0:
                recon0 = rmeth
            if pm is not None:
                rv, meth = core.compute_graph_rmsd(ref, pm)
                rmsds.append(rv)
                meths.append(meth)
            else:
                rmsds.append(None)
                meths.append(rmeth)
        if not rmsds or rmsds[0] is None:
            base["recon_method"] = recon0
            base["qc_error"] = meths[0] if meths else "rmsd_none"
            rows.append(base)
            continue
        m1_r = float(rmsds[0])
        b3_r = min(float(x) for x in rmsds if x is not None)
        base.update({
            "mode1_rmsd_A": round(m1_r, 4), "best3_rmsd_A": round(b3_r, 4),
            "rmsd_method": meths[0], "recon_method": recon0,
            "mode1_le_1_5": float(m1_r <= 1.5), "mode1_le_2_0": float(m1_r <= 2.0),
            "mode1_le_2_5": float(m1_r <= 2.5), "mode1_le_3_0": float(m1_r <= 3.0),
            "best3_le_2_0": float(b3_r <= 2.0), "qc_error": "OK",
        })
        rows.append(base)

    ext = pd.DataFrame(rows).merge(man[["r0_pdb", "delta_q", "abs_dq_ge3", "diversity_tier"]], on="r0_pdb", how="left")
    ext["LE_kcal_mol_HA"] = ext["mode1_score"].astype(float) / ext["expected_heavy"].astype(float)
    ext.to_csv(OUT / "gate8_4_external_rmsd_extraction.csv", index=False)

    val_sum = {
        "total_jobs": len(ext),
        "rmsd_valid": int(ext["mode1_rmsd_A"].notna().sum()),
        "rmsd_missing": int(ext["mode1_rmsd_A"].isna().sum()),
        "rmsd_methods": ext["rmsd_method"].value_counts().to_dict(),
        "recon_methods": ext["recon_method"].value_counts().to_dict(),
        "qc_errors": ext["qc_error"].value_counts().to_dict(),
    }
    pd.DataFrame([{"metric": k, "value": json.dumps(v) if isinstance(v, dict) else v} for k, v in val_sum.items()]).to_csv(
        OUT / "gate8_4_external_extraction_validation.csv", index=False
    )
    print(f"RMSD EXTRACTION DONE: {val_sum['rmsd_valid']}/1,200 valid | methods={val_sum['rmsd_methods']} | errors={val_sum['qc_errors']}", flush=True)

    # Missingness report
    miss = ext[ext["mode1_rmsd_A"].isna()].groupby(["r0_pdb", "lig_state", "qc_error"], as_index=False).size().rename(columns={"size": "n_missing_jobs"})
    miss.to_csv(OUT / "gate8_4_missingness_report.csv", index=False)

    # Complex-level summary
    comp_sum = ext.groupby(["r0_pdb", "uniprot_id", "condition", "lig_state"], as_index=False).agg(
        n_jobs=("job_id", "count"), rmsd_mean=("mode1_rmsd_A", "mean"),
        p_2_0=("mode1_le_2_0", "mean"), score_mean=("mode1_score", "mean"),
    ).round(4)
    comp_sum.to_csv(OUT / "gate8_4_external_complex_summary.csv", index=False)

    # === 3 & 4. INTERACTION ANALYSIS (PB-40 COMPLETE PAIRS) ===
    d_ok = ext[ext["mode1_rmsd_A"].notna()].copy()
    int_rows, boot_rows = [], []
    endpoints = [
        ("Vina_Score_kcal_mol", "mode1_score", "mean"),
        ("LE_kcal_mol_HA", "LE_kcal_mol_HA", "mean"),
        ("Mode1_RMSD_A", "mode1_rmsd_A", "mean"),
        ("Best3_RMSD_A", "best3_rmsd_A", "mean"),
        ("P(Mode1<=1.5A)", "mode1_le_1_5", "mean"),
        ("P(Mode1<=2.0A)", "mode1_le_2_0", "mean"),
        ("P(Mode1<=2.5A)", "mode1_le_2_5", "mean"),
        ("P(Mode1<=3.0A)", "mode1_le_3_0", "mean"),
        ("P(Best3<=2.0A)", "best3_le_2_0", "mean"),
    ]
    for label, col, agg in endpoints:
        cdf = calc_contrasts(d_ok, col, agg=agg, r_alt="cross")
        for cname in ["beta_L", "beta_R", "dL_at_cross", "beta_LR"]:
            s = summarize_contrast(cdf[cname].to_numpy(dtype=float))
            int_rows.append({"endpoint": label, "contrast": cname, **{k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()}})
            if cname == "beta_LR":
                boot_rows.append({"endpoint": label, "n_complexes": s["n"], "beta_LR_mean": round(s["mean"], 5), "boot_ci95_low": round(s["ci_low"], 5), "boot_ci95_high": round(s["ci_high"], 5), "p_ttest": round(s["p_ttest"], 6)})
    int_df = pd.DataFrame(int_rows)
    # BH-FDR across the 3 primary confirmatory beta_LR endpoints (plus show all)
    core_mask = int_df["endpoint"].isin(["Vina_Score_kcal_mol", "Mode1_RMSD_A", "P(Mode1<=2.0A)"])
    int_df["q_bh_fdr_core12"] = np.nan
    int_df.loc[core_mask, "q_bh_fdr_core12"] = [round(x, 6) for x in bh_fdr(int_df.loc[core_mask, "p_ttest"].tolist())]
    int_df.to_csv(OUT / "gate8_4_external_interaction_analysis.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "gate8_4_external_bootstrap_results.csv", index=False)

    # === 5. PRESPECIFIED SENSITIVITY ANALYSES ===
    sens_specs = [
        ("Full_PB40", d_ok, "cross", "mean"),
        ("Excl_7PK0_operational", d_ok[d_ok["r0_pdb"] != "7PK0"], "cross", "mean"),
        ("Excl_high_dq_ge3 (n<=35)", d_ok[~d_ok["abs_dq_ge3"]], "cross", "mean"),
        ("Excl_high_dq_and_chiral", d_ok[(~d_ok["abs_dq_ge3"]) & (~d_ok["r0_pdb"].isin(["7ZZB", "7CD9"]))], "cross", "mean"),
        ("R1_only", d_ok, "R1", "mean"),
        ("R2_only", d_ok, "R2", "mean"),
        ("Seed_median", d_ok, "cross", "median"),
        ("Div_both_ge_0.25A", d_ok[d_ok["diversity_tier"] == "both_pairs_ge_0.25A"], "cross", "mean"),
        ("Div_one_lt_0.25A", d_ok[d_ok["diversity_tier"] == "one_pair_lt_0.25A"], "cross", "mean"),
        ("Div_both_lt_0.25A", d_ok[d_ok["diversity_tier"] == "both_pairs_lt_0.25A"], "cross", "mean"),
    ]
    s_rows = []
    for sname, sub, ralt, agg in sens_specs:
        for label, col in [("Vina_Score_kcal_mol", "mode1_score"), ("Mode1_RMSD_A", "mode1_rmsd_A"), ("P(Mode1<=2.0A)", "mode1_le_2_0")]:
            cdf = calc_contrasts(sub, col, agg=agg, r_alt=ralt)
            if len(cdf) < 3:
                continue
            s = summarize_contrast(cdf["beta_LR"].to_numpy(dtype=float))
            s_rows.append({"sensitivity": sname, "endpoint": label, "n": s["n"], "beta_LR": round(s["mean"], 5), "ci95_low": round(s["ci_low"], 5), "ci95_high": round(s["ci_high"], 5), "p_ttest": round(s["p_ttest"], 6)})
    sens_df = pd.DataFrame(s_rows)
    sens_df.to_csv(OUT / "gate8_4_external_sensitivity_analysis.csv", index=False)

    # === 6. SCORE-GEOMETRY DISAGREEMENT IN PB-40 ===
    sc_c = calc_contrasts(d_ok, "mode1_score", "mean", "cross")
    p2_c = calc_contrasts(d_ok, "mode1_le_2_0", "mean", "cross")
    rm_c = calc_contrasts(d_ok, "mode1_rmsd_A", "mean", "cross")
    neg_s = sc_c["beta_LR"] < 0
    dis_stats = {
        "n_complete_pairs": len(sc_c),
        "n_dLR_score_neg": int(neg_s.sum()),
        "n_dLR_score_neg_and_p2A_nonpos": int((neg_s & (p2_c["beta_LR"] <= 0)).sum()),
        "frac_dLR_score_neg_and_p2A_nonpos": round(float((p2_c["beta_LR"][neg_s] <= 0).mean()), 4) if neg_s.any() else None,
        "n_dLR_score_neg_and_rmsd_nonneg": int((neg_s & (rm_c["beta_LR"] >= 0)).sum()),
        "spearman_dLR_score_vs_rmsd": round(float(stats.spearmanr(sc_c["beta_LR"], rm_c["beta_LR"]).statistic), 4),
        "spearman_dLR_score_vs_p2A": round(float(stats.spearmanr(sc_c["beta_LR"], p2_c["beta_LR"]).statistic), 4),
    }

    # === 7. SIDE-BY-SIDE SB2025 vs PB-40 COMPARISON (NO AUTOMATIC POOLING) ===
    sb_res = pd.read_csv(G6 / "gate6_confirmatory_factorial_results.csv")
    sb_full = sb_res[sb_res["tier"] == "Full_170"]
    cmp_rows = []
    for ep in ["Vina_Score_kcal_mol", "Mode1_RMSD_A", "P(Mode1<=2.0A)"]:
        for cn_sb, cn_pb in [("beta_L (L1 at self)", "beta_L"), ("beta_R (cross at L0)", "beta_R"), ("beta_LR (interaction)", "beta_LR")]:
            sbr = sb_full[(sb_full["endpoint"] == ep) & (sb_full["contrast"] == cn_sb)].iloc[0]
            pbr = int_df[(int_df["endpoint"] == ep) & (int_df["contrast"] == cn_pb)].iloc[0]
            # Welch's z-test for heterogeneity between independent cohorts
            se_sb = float(sbr["se"])
            se_pb = float(pbr["se"])
            diff = float(pbr["mean"]) - float(sbr["mean_estimate"])
            z_het = diff / np.sqrt(se_sb ** 2 + se_pb ** 2) if (se_sb + se_pb) > 0 else 0.0
            p_het = float(2 * stats.norm.sf(abs(z_het)))
            cmp_rows.append({
                "endpoint": ep, "contrast": cn_pb,
                "SB2025_n": int(sbr["n_complexes"]), "SB2025_est": float(sbr["mean_estimate"]),
                "SB2025_ci": f"[{sbr['boot_ci95_low']}, {sbr['boot_ci95_high']}]",
                "PB40_n": int(pbr["n"]), "PB40_est": float(pbr["mean"]),
                "PB40_ci": f"[{pbr['ci_low']}, {pbr['ci_high']}]",
                "PB40_p_ttest": float(pbr["p_ttest"]),
                "same_sign": (np.sign(float(sbr["mean_estimate"])) == np.sign(float(pbr["mean"]))),
                "heterogeneity_diff_PB_minus_SB": round(diff, 5),
                "heterogeneity_p": round(p_het, 5),
            })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(OUT / "gate8_4_sb2025_vs_pb40_comparison.csv", index=False)

    # Save top-level JSON summary
    (OUT / "gate8_4_summary.json").write_text(json.dumps({"extraction": val_sum, "disagreement": dis_stats}, indent=2), encoding="utf-8")

    print("\n=== PRIMARY PB-40 DESCRIPTIVE CELLS ===")
    print(d_ok.groupby(["condition", "lig_state"]).agg(n_jobs=("job_id", "count"), rmsd_med=("mode1_rmsd_A", "median"), p2A=("mode1_le_2_0", "mean"), score=("mode1_score", "mean")).round(4).to_string())
    print("\n=== SB2025 vs PB-40 SIDE-BY-SIDE COMPARISON ===")
    print(cmp_df.to_string(index=False))
    print("\n=== KEY PB-40 SENSITIVITIES (beta_LR) ===")
    print(sens_df[sens_df["endpoint"] == "Vina_Score_kcal_mol"][["sensitivity", "n", "beta_LR", "ci95_low", "ci95_high", "p_ttest"]].to_string(index=False))
    print("\n=== SCORE-GEOMETRY DISAGREEMENT (PB-40) ===")
    print(json.dumps(dis_stats, indent=2))


if __name__ == "__main__":
    main()
