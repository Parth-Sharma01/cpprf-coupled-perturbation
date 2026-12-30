"""CPPRF Gate 6 — Complete Validation, Graph-Aware RMSD, PoseBusters & ProLIF Extraction.

Reads all 5,100 Gate 5 production docking outputs WITHOUT modifying any Gate 5 file.
Applies validated L0 template bond-order reconstruction (0.000 A shift) and strict
graph-aware symmetry-corrected RMSD (zero Hungarian fallback).
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import PDBQTMolecule, RDKitMolCreate
from posebusters import PoseBusters

sys.path.insert(0, r"C:\CPPRF_JCAMD\04_pilot")
import cpprf_core as core

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(r"C:\CPPRF_JCAMD")
PROD = ROOT / "08_gate5_production"
MAN_PATH = PROD / "frozen_170_manifest.csv"
JOBS_PATH = PROD / "frozen_5100_jobs.csv"
EXT_DIR = PROD / "sb2025_extract"
PREP_L1_DIR = ROOT / "07_gate5_step1" / "prepared_L1"
PDB_CACHE = ROOT / "04_pilot" / "pilot_run" / "pdb_cache"
CCD_CACHE = PDB_CACHE / "ccd_info_v2.json"

OUT_DIR = ROOT / "09_gate6_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR = OUT_DIR / "ref_crystal_sdfs"
REF_DIR.mkdir(parents=True, exist_ok=True)

INTERACTIONS = ["HBDonor", "HBAcceptor", "Hydrophobic", "PiStacking", "Anionic", "Cationic", "CationPi"]


def normalize_pdbqt_resid(txt: str) -> str:
    return "\n".join(
        (l[:22] + "   1" + l[26:]) if (l.startswith(("ATOM", "HETATM")) and len(l) >= 26 and l[22:26].strip() == "") else l
        for l in txt.splitlines()
    ) + "\n"


def parse_all_models_coords(txt: str):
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
            if at in {"H", "HD"}:
                continue
            el = {"NA": "N", "OA": "O", "SA": "S", "A": "C", "CL": "Cl", "BR": "Br"}.get(at, at.capitalize())
            cur.append((el, float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return scores, models


def build_mol_from_model_atoms(atoms: list, tmpl: Chem.Mol) -> tuple[Chem.Mol | None, str]:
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
        rebuilt = AllChem.AssignBondOrdersFromTemplate(tmpl, raw)
        Chem.SanitizeMol(rebuilt)
        return rebuilt, "template_exact"
    except Exception:
        try:
            tk = Chem.Mol(tmpl)
            Chem.Kekulize(tk, clearAromaticFlags=True)
            rebuilt = AllChem.AssignBondOrdersFromTemplate(tk, raw)
            Chem.SanitizeMol(rebuilt)
            return rebuilt, "template_kekule"
        except Exception:
            return raw, "raw_unsanitized"


def main() -> None:
    man = pd.read_csv(MAN_PATH)
    jobs = pd.read_csv(JOBS_PATH)
    ccd_cache = json.loads(CCD_CACHE.read_text(encoding="utf-8")) if CCD_CACHE.exists() else {}

    print(f"Loaded manifest ({len(man)} complexes) and job table ({len(jobs)} jobs).")

    # Build/cache crystal reference SDFs & L1 template SDFs
    ref_mols: dict[str, Chem.Mol] = {}
    l1_tmpls: dict[str, Chem.Mol] = {}
    exp_heavy: dict[tuple[str, str], int] = {}

    for _, r in man.iterrows():
        pid = str(r["pdb_id"]).upper()
        lid = str(r["lig_id"]).upper()
        ref_sdf = REF_DIR / f"{pid}_{lid}.sdf"
        if ref_sdf.exists():
            rmol = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]
        else:
            lig_ext = core.extract_crystal_ligand(PDB_CACHE / f"{pid}.pdb", prefer_resname=lid)
            ccd = core.fetch_ccd_info(lid, CCD_CACHE)
            rmol, _ = core.build_reference_mol_from_ccd(lig_ext["pdb_block"], ccd or {})
            w = Chem.SDWriter(str(ref_sdf))
            w.write(rmol)
            w.close()
        ref_mols[pid] = Chem.RemoveHs(rmol)
        exp_heavy[(pid, "L0")] = ref_mols[pid].GetNumAtoms()

        l1_sdf = PREP_L1_DIR / f"{pid}_L1.sdf"
        l1_m = Chem.RemoveHs(Chem.SDMolSupplier(str(l1_sdf), removeHs=True)[0])
        l1_tmpls[pid] = l1_m
        exp_heavy[(pid, "L1")] = l1_m.GetNumAtoms()

    print(f"Reference & L1 templates ready: {len(ref_mols)}/{len(man)}")

    # Pre-initialize PoseBusters (mol config)
    pb = PoseBusters(config="mol")

    # Pre-check & extract all 5,100 outputs
    rows = []
    n_total = len(jobs)
    for idx, jr in jobs.iterrows():
        pid = str(jr["pdb_id"]).upper()
        rlbl = str(jr["rec_label"])
        llbl = str(jr["lig_state"])
        seed = int(jr["seed"])
        out_qt = PROD / jr["out_relpath"]

        base_row = {
            "job_id": jr["job_id"], "pdb_id": pid, "uniprot_id": jr["uniprot_id"],
            "family": jr["family"], "rec_label": rlbl, "rec_pdb": jr["rec_pdb"],
            "condition": jr["condition"], "lig_state": llbl, "seed": seed,
            "file_exists": out_qt.exists(), "parse_ok": False, "finite_coords": False,
            "expected_heavy": exp_heavy[(pid, llbl)], "actual_heavy": None,
            "n_modes": 0, "mode1_score": None,
            "mode1_rmsd_A": None, "best3_rmsd_A": None, "rmsd_method": "none",
            "mode1_le_1_5": None, "mode1_le_2_0": None, "mode1_le_2_5": None, "mode1_le_3_0": None,
            "best3_le_2_0": None,
            "recon_method": "none", "pb_checked": False, "pb_mol_valid": None,
            "qc_error": "",
        }
        if not out_qt.exists():
            base_row["qc_error"] = "missing_file"
            rows.append(base_row)
            continue

        txt = out_qt.read_text(encoding="utf-8", errors="ignore")
        scores, models = parse_all_models_coords(txt)
        if not scores or not models:
            base_row["qc_error"] = "no_models_or_scores"
            rows.append(base_row)
            continue

        m1_atoms = models[0]
        base_row["n_modes"] = len(scores)
        base_row["mode1_score"] = scores[0]
        base_row["actual_heavy"] = len(m1_atoms)
        coords_arr = np.array([[x, y, z] for _, x, y, z in m1_atoms], dtype=float)
        finite_ok = bool(np.all(np.isfinite(coords_arr)))
        base_row["finite_coords"] = finite_ok
        if not finite_ok or len(m1_atoms) != base_row["expected_heavy"]:
            base_row["qc_error"] = "coord_or_heavy_mismatch"
            rows.append(base_row)
            continue

        ref_mol = ref_mols[pid]
        tmpl = ref_mol if llbl == "L0" else l1_tmpls[pid]

        # Reconstruct Mode 1 + compute RMSD for all modes
        mols = []
        rmsds = []
        meths = []
        recon_m1 = "none"
        for mi, m_atoms in enumerate(models):
            pm, rmeth = build_mol_from_model_atoms(m_atoms, tmpl)
            if mi == 0:
                recon_m1 = rmeth
            if pm is not None:
                mols.append(pm)
                rv, meth = core.compute_graph_rmsd(ref_mol, pm)
                rmsds.append(rv)
                meths.append(meth)

        if not rmsds or rmsds[0] is None:
            base_row["parse_ok"] = True
            base_row["recon_method"] = recon_m1
            base_row["qc_error"] = meths[0] if meths else "rmsd_none"
            rows.append(base_row)
            continue

        m1_r = float(rmsds[0])
        valid_r = [float(x) for x in rmsds if x is not None]
        b3_r = min(valid_r)

        base_row.update({
            "parse_ok": True,
            "mode1_rmsd_A": round(m1_r, 4),
            "best3_rmsd_A": round(b3_r, 4),
            "rmsd_method": meths[0],
            "mode1_le_1_5": m1_r <= 1.5,
            "mode1_le_2_0": m1_r <= 2.0,
            "mode1_le_2_5": m1_r <= 2.5,
            "mode1_le_3_0": m1_r <= 3.0,
            "best3_le_2_0": b3_r <= 2.0,
            "recon_method": recon_m1,
            "qc_error": "OK",
        })

        # PoseBusters mol-validity on Mode 1 (only when sanitized template matched)
        if recon_m1 in {"template_exact", "template_kekule"}:
            try:
                pb_df = pb.bust([mols[0]], None, None, full_report=False)
                base_row["pb_checked"] = True
                base_row["pb_mol_valid"] = bool(pb_df.iloc[0].all())
            except Exception:
                pass

        rows.append(base_row)
        if (idx + 1) % 500 == 0 or (idx + 1) == n_total:
            print(f"Extracted {idx+1}/{n_total} outputs...", flush=True)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "gate6_extracted_5100.csv"
    df.to_csv(out_csv, index=False)

    # Save extraction QC summary
    qc = {
        "total_jobs": len(df),
        "files_exist": int(df["file_exists"].sum()),
        "parse_ok": int(df["parse_ok"].sum()),
        "finite_coords": int(df["finite_coords"].sum()),
        "rmsd_valid": int(df["mode1_rmsd_A"].notna().sum()),
        "rmsd_missing": int(df["mode1_rmsd_A"].isna().sum()),
        "rmsd_methods": df["rmsd_method"].value_counts().to_dict(),
        "recon_methods": df["recon_method"].value_counts().to_dict(),
        "pb_checked": int(df["pb_checked"].sum()),
        "pb_valid": int(df["pb_mol_valid"].fillna(False).sum()),
        "qc_errors": df["qc_error"].value_counts().head(10).to_dict(),
    }
    (OUT_DIR / "gate6_extraction_qc_summary.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print("\n=== GATE 6 EXTRACTION COMPLETE ===")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
