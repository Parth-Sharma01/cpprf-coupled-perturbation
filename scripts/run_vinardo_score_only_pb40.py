import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"C:\CPPRF_JCAMD")
VINA = ROOT / "tools" / "vina.exe"
PB_JOBS = ROOT / "12_gate8_2_pb_external" / "frozen_pb40_jobs.csv"
PB_REC_DIR = ROOT / "12_gate8_2_pb_external" / "gate8_2_2_receptor_pdbqt"
PB_OUT_DIR = ROOT / "13_gate8_3_pb40_production" / "outputs"
OUT_DIR = ROOT / "37_major_upgrade_vinardo_and_cases"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df_jobs = pd.read_csv(PB_JOBS)
assert len(df_jobs) == 1200

def extract_mode1(pdbqt_path: Path) -> str:
    txt = pdbqt_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"MODEL\s+1\b(.*?)ENDMDL", txt, re.S)
    if not m:
        raise ValueError(f"MODEL 1 not found in {pdbqt_path}")
    # Strip MODEL/ENDMDL wrappers so Vina --score_only parses cleanly as single pose
    lines = [
        ln for ln in m.group(1).splitlines()
        if not ln.startswith("REMARK VINA RESULT") and not ln.startswith("MODEL") and not ln.startswith("ENDMDL")
    ]
    return "\n".join(lines) + "\n"

rows = []
t0 = time.time()
with tempfile.TemporaryDirectory() as td:
    tmp_lig = Path(td) / "mode1.pdbqt"
    for idx, r in df_jobs.iterrows():
        r0 = r["r0_pdb"]
        rlbl = r["rec_label"]
        rpdb = r["rec_pdb"]
        llbl = r["lig_state"]
        seed = int(r["seed"])
        rec_p = PB_REC_DIR / f"{r0}_{rlbl}_{rpdb}.pdbqt"
        lig_p = PB_OUT_DIR / r0 / f"dock_{rlbl}_{llbl}_s{seed}.pdbqt"
        tmp_lig.write_text(extract_mode1(lig_p), encoding="utf-8")
        cmd = [
            str(VINA),
            "--receptor", str(rec_p),
            "--ligand", str(tmp_lig),
            "--center_x", str(r["box_cx"]),
            "--center_y", str(r["box_cy"]),
            "--center_z", str(r["box_cz"]),
            "--size_x", "24", "--size_y", "24", "--size_z", "24",
            "--scoring", "vinardo",
            "--score_only",
            "--cpu", "1",
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        # Parse "Estimated Free Energy of Binding : -8.123 (kcal/mol)"
        m = re.search(r"Estimated Free Energy of Binding\s*:\s*([+-]?\d+\.\d+)", cp.stdout)
        vscore = float(m.group(1)) if m else np.nan
        if idx == 0:
            assert m is not None and cp.returncode == 0, f"Pose #1 failed!\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"
            print(f"  Pose #1 VERIFIED OK: vinardo={vscore:.3f} kcal/mol", flush=True)
        rows.append({
            "job_id": r["job_id"],
            "r0_pdb": r0,
            "rec_label": rlbl,
            "lig_state": llbl,
            "seed": seed,
            "vinardo_score": vscore,
            "ok": bool(m is not None and cp.returncode == 0),
        })
        if (idx + 1) % 300 == 0:
            print(f"  Rescored {idx+1}/1200 in {time.time()-t0:.1f}s (ok={sum(x['ok'] for x in rows)})", flush=True)

res = pd.DataFrame(rows)
out_csv = OUT_DIR / "pb40_vinardo_score_only_1200.csv"
res.to_csv(out_csv, index=False)
print(f"DONE: {res['ok'].sum()}/1200 valid Vinardo scores in {time.time()-t0:.1f}s")

# Compute exact paired t-test contrasts matching our frozen primary procedure!
pb_ext = pd.read_csv(ROOT / "14_gate8_4_pb40_analysis" / "gate8_4_external_rmsd_extraction.csv")
merged = pb_ext.merge(res[["job_id", "vinardo_score"]], on="job_id", how="left")

def summarize_contrasts(df_in, col, label):
    c = df_in.groupby(["r0_pdb", "rec_label", "lig_state"], as_index=False)[col].mean()
    p = c.pivot(index="r0_pdb", columns=["rec_label", "lig_state"], values=col)
    r0l0, r0l1 = p[("R0", "L0")], p[("R0", "L1")]
    crl0 = 0.5 * (p[("R1", "L0")] + p[("R2", "L0")])
    crl1 = 0.5 * (p[("R1", "L1")] + p[("R2", "L1")])
    print(f"\n=== {label} ({col}, n={len(p.dropna())}) ===")
    for name, vec in [
        ("beta_L", (r0l1 - r0l0).dropna()),
        ("beta_R", (crl0 - r0l0).dropna()),
        ("dL_at_cross", (crl1 - crl0).dropna()),
        ("beta_LR", ((crl1 - crl0) - (r0l1 - r0l0)).dropna()),
    ]:
        t_stat, p_val = stats.ttest_1samp(vec, 0.0)
        se = vec.std(ddof=1) / np.sqrt(len(vec))
        lo, hi = stats.t.interval(0.95, df=len(vec)-1, loc=vec.mean(), scale=se)
        print(f"  {name:12s}: mean={vec.mean():+.4f} kcal/mol  SE={se:.4f}  95% t-CI=[{lo:+.4f}, {hi:+.4f}]  p_t={p_val:.6f}")

summarize_contrasts(merged, "vinardo_score", "PB-40 score-complete (Vinardo)")
summarize_contrasts(merged[merged["r0_pdb"] != "7ZHP"], "vinardo_score", "PB-40 matched n=39 (Vinardo)")
summarize_contrasts(merged, "mode1_score", "PB-40 score-complete (Vina check)")

# Score-geometry disagreement under Vinardo!
c = merged[merged["r0_pdb"] != "7ZHP"].groupby(["r0_pdb", "rec_label", "lig_state"], as_index=False).agg(
    vinardo=("vinardo_score", "mean"), p2a=("mode1_le_2_0", "mean")
)
pv = c.pivot(index="r0_pdb", columns=["rec_label", "lig_state"], values="vinardo")
pp = c.pivot(index="r0_pdb", columns=["rec_label", "lig_state"], values="p2a")
dlr_v = (0.5*(pv[("R1","L1")]+pv[("R2","L1")]) - 0.5*(pv[("R1","L0")]+pv[("R2","L0")])) - (pv[("R0","L1")] - pv[("R0","L0")])
dlr_p = (0.5*(pp[("R1","L1")]+pp[("R2","L1")]) - 0.5*(pp[("R1","L0")]+pp[("R2","L0")])) - (pp[("R0","L1")] - pp[("R0","L0")])
neg = dlr_v < 0
dis = (dlr_v < 0) & (dlr_p <= 0)
print(f"\nVinardo PB-40 (n=39) disagreement: {dis.sum()}/{neg.sum()} ({100*dis.sum()/neg.sum():.1f}%) negative dLR_vinardo have dLR_p2A <= 0")
rho, prho = stats.spearmanr(dlr_v, dlr_p)
print(f"Spearman rho(dLR_vinardo, dLR_p2A) = {rho:.4f} (p={prho:.4f})")
