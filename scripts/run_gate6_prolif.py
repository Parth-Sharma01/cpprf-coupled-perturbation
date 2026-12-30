"""CPPRF Gate 6 — ProLIF Interaction Extraction on All R0 Self-Docking Runs (170 x 2L x 5 seeds = 1,700).

Uses the validated crystal-frozen OpenMM (amber14-all.xml) + PDBFixer + RDKit receptor recipe.
Keeps docking and interaction-analysis receptor representations strictly separate.
Does NOT zero-impute missing fingerprints: failures record NaN, prolif_missing=1, and exact error reason.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pandas as pd
import prolif as plf
from Bio.PDB import PDBIO, PDBParser, Select
from pdbfixer import PDBFixer
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(r"C:\CPPRF_JCAMD")
PROD = ROOT / "08_gate5_production"
MAN_PATH = PROD / "frozen_170_manifest.csv"
JOBS_PATH = PROD / "frozen_5100_jobs.csv"
PDB_CACHE = ROOT / "04_pilot" / "pilot_run" / "pdb_cache"
PREP_L1_DIR = ROOT / "07_gate5_step1" / "prepared_L1"

OUT_DIR = ROOT / "09_gate6_analysis"
REF_DIR = OUT_DIR / "ref_crystal_sdfs"
PLF_DIR = OUT_DIR / "prolif_receptors"
PLF_DIR.mkdir(parents=True, exist_ok=True)

INTERACTIONS = ["HBDonor", "HBAcceptor", "Hydrophobic", "PiStacking", "Anionic", "Cationic", "CationPi"]


class PocketChainsSelect(Select):
    def __init__(self, keep_chains: set[str]):
        self.keep_chains = keep_chains

    def accept_chain(self, chain):
        return chain.id in self.keep_chains

    def accept_residue(self, residue):
        return residue.id[0] == " "


def find_pocket_chains(src_pdb: Path, ref_mol: Chem.Mol, cutoff_A: float = 12.0) -> set[str]:
    conf = ref_mol.GetConformer()
    lig_xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(ref_mol.GetNumAtoms())], dtype=float)
    s = PDBParser(QUIET=True).get_structure("rec", str(src_pdb))
    chains = set()
    for ch in s[0]:
        for res in ch:
            if res.id[0] != " ":
                continue
            for atom in res:
                if atom.element == "H":
                    continue
                d2 = np.sum((lig_xyz - atom.get_coord()) ** 2, axis=1)
                if float(np.min(d2)) <= cutoff_A ** 2:
                    chains.add(ch.id)
                    break
            if ch.id in chains:
                break
    return chains if chains else {"A"}


def parse_mode1_atoms(txt: str) -> list[tuple[str, float, float, float]]:
    atoms, in_m1 = [], False
    for l in txt.splitlines():
        if l.startswith("MODEL 1"):
            in_m1 = True
        elif l.startswith("ENDMDL") and in_m1:
            break
        elif in_m1 and l.startswith(("ATOM", "HETATM")):
            at = l[77:79].strip().upper()
            if at in {"H", "HD"}:
                continue
            el = {"NA": "N", "OA": "O", "SA": "S", "A": "C", "CL": "Cl", "BR": "Br"}.get(at, at.capitalize())
            atoms.append((el, float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return atoms


def build_clean_lig_mol(atoms: list, tmpl: Chem.Mol) -> tuple[Chem.Mol | None, str]:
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
        except Exception as e:
            return None, f"recon_failed:{type(e).__name__}"


def prepare_crystal_frozen_receptor(pid: str, src_pdb: Path, keep_chains: set[str], out_pdb: Path) -> dict:
    clean_pdb = PLF_DIR / f"clean_{pid}_pocket.pdb"
    s = PDBParser(QUIET=True).get_structure(pid, str(src_pdb))
    io = PDBIO()
    io.set_structure(s)
    io.save(str(clean_pdb), PocketChainsSelect(keep_chains))

    orig_heavy = {}
    for l in clean_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if l.startswith("ATOM") and l[76:78].strip().upper() != "H":
            key = (l[21:22], l[22:26].strip(), l[12:16].strip())
            orig_heavy[key] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])

    fixer = PDBFixer(filename=str(clean_pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    n_miss = sum(len(v) for v in fixer.missingAtoms.values())
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    frozen_idx = set()
    for i, a in enumerate(fixer.topology.atoms()):
        if a.element.symbol == "H":
            continue
        key = (a.residue.chain.id, str(a.residue.id).strip(), a.name.strip())
        if key in orig_heavy:
            frozen_idx.add(i)

    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(fixer.topology, nonbondedMethod=app.NoCutoff, constraints=None)
    for i in frozen_idx:
        system.setParticleMass(i, 0.0 * unit.dalton)

    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    sim = app.Simulation(fixer.topology, system, integrator, openmm.Platform.getPlatformByName("CPU"))
    sim.context.setPositions(fixer.positions)
    sim.minimizeEnergy(maxIterations=150)
    post_pos = sim.context.getState(getPositions=True).getPositions()

    disp_sq = []
    for i, (a, p) in enumerate(zip(fixer.topology.atoms(), post_pos)):
        if i in frozen_idx:
            key = (a.residue.chain.id, str(a.residue.id).strip(), a.name.strip())
            c_post = np.array([p.x * 10.0, p.y * 10.0, p.z * 10.0])
            disp_sq.append(float(np.sum((c_post - orig_heavy[key]) ** 2)))
    crys_rmsd = float(np.sqrt(np.mean(disp_sq))) if disp_sq else float("nan")

    with open(out_pdb, "w", encoding="utf-8") as f:
        app.PDBFile.writeFile(fixer.topology, post_pos, f, keepIds=True)

    return {
        "chains_kept": ",".join(sorted(keep_chains)),
        "n_crystal_heavy_frozen": len(frozen_idx),
        "n_missing_heavy_relaxed": n_miss,
        "crystal_heavy_disp_rmsd_A": round(crys_rmsd, 6) if np.isfinite(crys_rmsd) else None,
    }


def score_prolif(pmol, lig_mol: Chem.Mol) -> dict:
    lig_clean = Chem.Mol(lig_mol)
    for a in lig_clean.GetAtoms():
        a.SetMonomerInfo(None)
    lig_h = Chem.AddHs(lig_clean, addCoords=True)
    lmol = plf.Molecule.from_rdkit(lig_h)
    fp = plf.Fingerprint(INTERACTIONS)
    fp.run_from_iterable([lmol], pmol, progress=False, n_jobs=1)
    df = fp.to_dataframe()
    if df is None or df.empty:
        return {
            "prolif_missing": 0, "prolif_error": "OK",
            "n_total": 0, "n_hbond": 0, "n_hydrophobic": 0,
            "n_salt_bridge": 0, "n_pi": 0, "n_residues": 0,
        }
    row = df.iloc[0]
    active = [(str(c[1]), str(c[2])) for c, v in zip(df.columns, row.values) if bool(v)]
    return {
        "prolif_missing": 0, "prolif_error": "OK",
        "n_total": len(active),
        "n_hbond": sum(1 for _, it in active if it in {"HBDonor", "HBAcceptor"}),
        "n_hydrophobic": sum(1 for _, it in active if it == "Hydrophobic"),
        "n_salt_bridge": sum(1 for _, it in active if it in {"Anionic", "Cationic"}),
        "n_pi": sum(1 for _, it in active if it in {"PiStacking", "CationPi"}),
        "n_residues": len({r for r, _ in active}),
    }


def main() -> None:
    man = pd.read_csv(MAN_PATH)
    jobs = pd.read_csv(JOBS_PATH)
    r0_jobs = jobs[jobs["rec_label"] == "R0"].copy()
    print(f"Running Gate 6 ProLIF extraction on {len(man)} R0 receptors / {len(r0_jobs)} R0 Mode-1 poses...", flush=True)

    rec_rows = []
    pose_rows = []

    for ci, (_, mr) in enumerate(man.iterrows(), 1):
        pid = str(mr["pdb_id"]).upper()
        lid = str(mr["lig_id"]).upper()
        fam = str(mr["family"])
        src_pdb = PDB_CACHE / f"{pid}.pdb"
        ref_sdf = REF_DIR / f"{pid}_{lid}.sdf"
        l1_sdf = PREP_L1_DIR / f"{pid}_L1.sdf"

        ref_mol = Chem.RemoveHs(Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0])
        l1_tmpl = Chem.RemoveHs(Chem.SDMolSupplier(str(l1_sdf), removeHs=True)[0])
        sub_jobs = r0_jobs[r0_jobs["pdb_id"].str.upper() == pid]

        out_pdb = PLF_DIR / f"crys_frozen_{pid}_pH74.pdb"
        rec_info = {
            "pdb_id": pid, "family": fam, "chains_kept": "",
            "n_crystal_heavy_frozen": None, "n_missing_heavy_relaxed": None,
            "crystal_heavy_disp_rmsd_A": None, "rec_parse_ok": False, "rec_parse_error": "",
        }
        pmol = None
        try:
            keep_chains = find_pocket_chains(src_pdb, ref_mol, cutoff_A=12.0)
            if not out_pdb.exists():
                pinfo = prepare_crystal_frozen_receptor(pid, src_pdb, keep_chains, out_pdb)
                rec_info.update(pinfo)
            else:
                rec_info["chains_kept"] = ",".join(sorted(keep_chains))
            rd_prot = Chem.MolFromPDBFile(str(out_pdb), removeHs=False, sanitize=True, proximityBonding=True)
            if rd_prot is None:
                rec_info["rec_parse_error"] = "rdkit_sanitize_failed"
            else:
                pmol = plf.Molecule.from_rdkit(rd_prot)
                rec_info["rec_parse_ok"] = True
                rec_info["rec_parse_error"] = "OK"
        except Exception as e:
            rec_info["rec_parse_error"] = f"{type(e).__name__}:{str(e)[:140]}"

        rec_rows.append(rec_info)

        # Evaluate all 10 R0 jobs (5x L0, 5x L1)
        for _, jr in sub_jobs.iterrows():
            llbl = str(jr["lig_state"])
            base = {
                "job_id": jr["job_id"], "pdb_id": pid, "family": fam,
                "rec_label": "R0", "lig_state": llbl, "seed": int(jr["seed"]),
                "rec_parse_ok": rec_info["rec_parse_ok"],
                "prolif_missing": 1, "prolif_error": rec_info["rec_parse_error"],
                "n_total": np.nan, "n_hbond": np.nan, "n_hydrophobic": np.nan,
                "n_salt_bridge": np.nan, "n_pi": np.nan, "n_residues": np.nan,
            }
            if not rec_info["rec_parse_ok"]:
                pose_rows.append(base)
                continue

            txt = (PROD / jr["out_relpath"]).read_text(encoding="utf-8", errors="ignore")
            m1_atoms = parse_mode1_atoms(txt)
            tmpl = ref_mol if llbl == "L0" else l1_tmpl
            lig_mol, recon_err = build_clean_lig_mol(m1_atoms, tmpl)
            if lig_mol is None:
                base["prolif_error"] = recon_err
                pose_rows.append(base)
                continue

            try:
                res = score_prolif(pmol, lig_mol)
                base.update(res)
            except Exception as e:
                base["prolif_error"] = f"fp_err:{type(e).__name__}:{str(e)[:120]}"
            pose_rows.append(base)

        if ci % 20 == 0 or ci == len(man):
            ok_r = sum(1 for r in rec_rows if r["rec_parse_ok"])
            ok_p = sum(1 for p in pose_rows if p["prolif_missing"] == 0)
            print(f"[{ci:3d}/{len(man)}] receptors_ok={ok_r}/{ci} | poses_ok={ok_p}/{len(pose_rows)}", flush=True)

    rec_df = pd.DataFrame(rec_rows)
    pose_df = pd.DataFrame(pose_rows)
    rec_df.to_csv(OUT_DIR / "gate6_prolif_receptors.csv", index=False)
    pose_df.to_csv(OUT_DIR / "gate6_prolif_R0_1700.csv", index=False)

    summary = {
        "n_receptors_total": len(rec_df),
        "n_receptors_ok": int(rec_df["rec_parse_ok"].sum()),
        "n_receptors_failed": int((~rec_df["rec_parse_ok"]).sum()),
        "failed_receptors": rec_df[~rec_df["rec_parse_ok"]][["pdb_id", "family", "rec_parse_error"]].to_dict("records"),
        "n_poses_total": len(pose_df),
        "n_poses_ok": int((pose_df["prolif_missing"] == 0).sum()),
        "n_poses_missing": int((pose_df["prolif_missing"] == 1).sum()),
        "missing_by_lig_state": pose_df.groupby("lig_state")["prolif_missing"].agg(["count", "sum", "mean"]).round(4).to_dict("index"),
        "mean_interactions_ok_L0": round(float(pose_df[(pose_df["prolif_missing"] == 0) & (pose_df["lig_state"] == "L0")]["n_total"].mean()), 3),
        "mean_interactions_ok_L1": round(float(pose_df[(pose_df["prolif_missing"] == 0) & (pose_df["lig_state"] == "L1")]["n_total"].mean()), 3),
    }
    (OUT_DIR / "gate6_prolif_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GATE 6 PROLIF EXTRACTION COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
