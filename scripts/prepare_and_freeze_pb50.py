r"""CPPRF Gate 8.2 — Download, Screen, Prepare & Freeze External PB-50 Cohort.

STRICTLY ZERO AutoDock Vina docking. Original SB2025 cohort untouched.
Uses deterministic resolution-sorted selection (no docking-score bias),
1 complex per unique UniProt, strictly disjoint from SB2025 PDB/UniProt/scaffold.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select, Superimposer
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1
from dimorphite_dl import protonate_smiles
from meeko import MoleculePreparation, PDBQTWriterLegacy, PolymerCreationError
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\CPPRF_JCAMD")
OUT = ROOT / "12_gate8_2_pb_external"
PB_DIR = ROOT / "02_datasets" / "raw" / "posebusters_extracted" / "posebusters_benchmark_set"
PDB_DIR = OUT / "rcsb_pdbs"
PREP_DIR = OUT / "prepared_inputs"
for d in (PDB_DIR, PREP_DIR):
    d.mkdir(parents=True, exist_ok=True)


def fetch_pdb(pdb_id: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CPPRF-JCAMD-Research"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) > 1000 and b"ATOM" in data:
            dest.write_bytes(data)
            return True
    except Exception:
        pass
    return False


def best_chain_seq_and_ca(pdb_path: Path, lig_xyz: np.ndarray | None = None):
    s = PDBParser(QUIET=True).get_structure("x", str(pdb_path))
    model = s[0]
    best = None
    for ch in model:
        res_list = [r for r in ch if r.id[0] == " " and "CA" in r]
        if len(res_list) < 30:
            continue
        seq = "".join(seq1(r.resname, custom_map={"MSE": "M"}) for r in res_list)
        cas = np.array([r["CA"].get_coord() for r in res_list], dtype=float)
        if lig_xyz is not None:
            d2 = np.min(np.sum((cas[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=2), axis=1)
            score = int(np.sum(d2 <= 100.0))  # contacts within 10 A
        else:
            score = len(res_list)
        if best is None or score > best[0]:
            best = (score, ch.id, res_list, seq, cas)
    return best


def align_and_screen_pair(r0_res, r0_seq, r0_cas, alt_res, alt_seq, pocket_idx: list[int]):
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    aln = aligner.align(r0_seq, alt_seq)[0]
    # Build index map r0_i -> alt_j
    idx_map = {}
    n_match = 0
    for (r_s, r_e), (a_s, a_e) in zip(*aln.aligned):
        for k in range(r_e - r_s):
            ri, ai = r_s + k, a_s + k
            idx_map[ri] = ai
            if r0_seq[ri] == alt_seq[ai]:
                n_match += 1
    seq_id = n_match / max(1, min(len(r0_seq), len(alt_seq)))
    p_pairs = [(ri, idx_map[ri]) for ri in pocket_idx if ri in idx_map]
    cov = len(p_pairs) / max(1, len(pocket_idx))
    if cov < 0.80 or seq_id < 0.95 or len(p_pairs) < 8:
        return None
    # Superimpose on ALL aligned CA? No: superimpose on pocket CA to measure pocket RMSD directly (and check global)
    fixed_atoms = [r0_res[ri]["CA"] for ri, _ in p_pairs]
    moving_atoms = [alt_res[ai]["CA"] for _, ai in p_pairs]
    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    bs_rmsd = float(sup.rms)
    if bs_rmsd > 3.5:
        return None
    # Count exact sequence mismatches in pocket
    n_mut = sum(1 for ri, ai in p_pairs if r0_seq[ri] != alt_seq[ai])
    if n_mut > 0:
        return None
    return {
        "seq_id": round(seq_id, 4),
        "pocket_cov": round(cov, 4),
        "pocket_rmsd_A": round(bs_rmsd, 4),
        "n_pocket_mut": n_mut,
        "rotran": sup.rotran,
    }


def write_l0_l1_sdfs(entry_id: str, out_dir: Path) -> dict | None:
    src_sdf = PB_DIR / entry_id / f"{entry_id}_ligand.sdf"
    m0 = Chem.SDMolSupplier(str(src_sdf), removeHs=True)[0]
    if m0 is None:
        return None
    n_heavy = m0.GetNumAtoms()
    smi0 = Chem.MolToSmiles(m0, isomericSmiles=True)
    # Generate L1 via Dimorphite-DL pH 6.4-8.4
    vars_smi = protonate_smiles(smi0, ph_min=6.4, ph_max=8.4, precision=1.0, max_variants=8)
    l1_smi = None
    for vs in vars_smi:
        vm = Chem.MolFromSmiles(vs)
        if vm is None:
            continue
        vm_noH = Chem.RemoveHs(vm)
        if vm_noH.GetNumAtoms() != n_heavy:
            continue
        if Chem.MolToSmiles(vm_noH, isomericSmiles=True) != smi0:
            l1_smi = vs
            break
    if l1_smi is None:
        return None

    # Validate Meeko prep for both L0 & L1
    prep = MoleculePreparation()
    # L0 with preserved crystal coordinates
    m0_h = Chem.AddHs(m0, addCoords=True)
    setups0 = prep.prepare(m0_h)
    if not setups0:
        return None
    qt0, ok0, _ = PDBQTWriterLegacy.write_string(setups0[0])
    if not ok0:
        return None

    # L1 embedded & MMFF-minimized aligned to L0 via MCS
    m1_raw = Chem.MolFromSmiles(l1_smi)
    m1_h = Chem.AddHs(m1_raw)
    if AllChem.EmbedMolecule(m1_h, AllChem.ETKDGv3()) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m1_h, maxIters=200)
    except Exception:
        pass
    setups1 = prep.prepare(m1_h)
    if not setups1:
        return None
    qt1, ok1, _ = PDBQTWriterLegacy.write_string(setups1[0])
    if not ok1:
        return None

    # Write SDFs & PDBQTs
    out_dir.mkdir(parents=True, exist_ok=True)
    w0 = Chem.SDWriter(str(out_dir / "L0_ref.sdf"))
    w0.write(m0)
    w0.close()
    w1 = Chem.SDWriter(str(out_dir / "L1_state.sdf"))
    w1.write(Chem.RemoveHs(m1_h))
    w1.close()
    (out_dir / "L0.pdbqt").write_text(qt0, encoding="utf-8")
    (out_dir / "L1.pdbqt").write_text(qt1, encoding="utf-8")

    # Compute crystal ligand centroid for 24 A box
    conf = m0.GetConformer()
    xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(n_heavy)], dtype=float)
    cx, cy, cz = xyz.mean(axis=0)
    return {
        "heavy_atoms": n_heavy,
        "l0_smiles": smi0,
        "l1_smiles": l1_smi,
        "l0_charge": int(Chem.GetFormalCharge(m0)),
        "l1_charge": int(Chem.GetFormalCharge(m1_raw)),
        "box_cx": round(float(cx), 3),
        "box_cy": round(float(cy), 3),
        "box_cz": round(float(cz), 3),
    }


def main() -> None:
    disc = pd.read_csv(OUT / "gate8_2_pb_rcsb_alt_discovery.csv")
    elig = disc[disc["n_rcsb_alts_res28"] >= 2].sort_values(["r0_resolution", "entry_id"]).reset_index(drop=True)
    print(f"Screening {len(elig)} unique-UniProt candidates (target: freeze 40–50 verified 3R x 2L complexes)...", flush=True)

    TARGET_N = 45
    frozen_rows = []
    excl_rows = []

    for i, r in elig.iterrows():
        if len(frozen_rows) >= TARGET_N:
            break
        eid = str(r["entry_id"])
        r0 = str(r["r0_pdb"]).upper()
        uni = str(r["uniprot_id"])
        alts = [a.strip() for a in str(r["cand_alts_csv"]).split(";") if a.strip()]

        # 1. Validate L0/L1 chemical prep first
        cdir = PREP_DIR / r0
        linfo = write_l0_l1_sdfs(eid, cdir)
        if linfo is None:
            excl_rows.append({"r0_pdb": r0, "uniprot_id": uni, "reason": "L0_or_L1_meeko_prep_failed"})
            continue

        # 2. Extract R0 pocket chain & binding-site residue indices (within 6.5 A of crystal ligand)
        r0_pdb = PB_DIR / eid / f"{eid}_protein.pdb"
        m0 = Chem.SDMolSupplier(str(cdir / "L0_ref.sdf"), removeHs=True)[0]
        conf = m0.GetConformer()
        lig_xyz = np.array([list(conf.GetAtomPosition(k)) for k in range(m0.GetNumAtoms())], dtype=float)
        r0_info = best_chain_seq_and_ca(r0_pdb, lig_xyz=lig_xyz)
        if r0_info is None:
            excl_rows.append({"r0_pdb": r0, "uniprot_id": uni, "reason": "R0_chain_extract_failed"})
            continue
        _, r0_ch, r0_res, r0_seq, r0_cas = r0_info
        d2 = np.min(np.sum((r0_cas[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=2), axis=1)
        pocket_idx = [int(k) for k in np.where(d2 <= 6.5 ** 2)[0]]
        if len(pocket_idx) < 8:
            pocket_idx = [int(k) for k in np.argsort(d2)[:12]]

        # 3. Download & screen candidate alternative PDBs (need 2 valid R1/R2)
        valid_alts = []
        for alt in alts[:6]:
            if len(valid_alts) >= 2:
                break
            apdb = PDB_DIR / f"{alt}.pdb"
            if not fetch_pdb(alt, apdb):
                continue
            try:
                ai = best_chain_seq_and_ca(apdb, lig_xyz=None)
                if ai is None:
                    continue
                _, alt_ch, alt_res, alt_seq, _ = ai
                sc = align_and_screen_pair(r0_res, r0_seq, r0_cas, alt_res, alt_seq, pocket_idx)
                if sc is not None:
                    # Save aligned alt chain PDB into prepared_inputs/r0/
                    s_alt = PDBParser(QUIET=True).get_structure(alt, str(apdb))
                    rot, tran = sc["rotran"]
                    for atom in s_alt[0][alt_ch].get_atoms():
                        atom.transform(rot, tran)
                    class ChOnly(Select):
                        def accept_chain(self, ch): return ch.id == alt_ch
                        def accept_residue(self, res): return res.id[0] == " "
                    io = PDBIO()
                    io.set_structure(s_alt)
                    out_alt = cdir / f"alt_{alt}_ch{alt_ch}_aligned.pdb"
                    io.save(str(out_alt), ChOnly())
                    valid_alts.append({"pdb": alt, "chain": alt_ch, "seq_id": sc["seq_id"], "pocket_cov": sc["pocket_cov"], "pocket_rmsd_A": sc["pocket_rmsd_A"], "aligned_pdb": str(out_alt.relative_to(ROOT))})
            except Exception:
                continue
            time.sleep(0.05)

        if len(valid_alts) < 2:
            excl_rows.append({"r0_pdb": r0, "uniprot_id": uni, "reason": f"insufficient_valid_alts({len(valid_alts)})"})
            continue

        # Save R0 protein chain cleanly too
        s_r0 = PDBParser(QUIET=True).get_structure(r0, str(r0_pdb))
        class R0Only(Select):
            def accept_chain(self, ch): return ch.id == r0_ch
            def accept_residue(self, res): return res.id[0] == " "
        io = PDBIO()
        io.set_structure(s_r0)
        io.save(str(cdir / f"R0_{r0}_ch{r0_ch}.pdb"), R0Only())

        row = {
            "entry_id": eid, "r0_pdb": r0, "r0_chain": r0_ch, "lig_code": r["lig_code"],
            "uniprot_id": uni, "scaffold": r["scaffold"], "r0_resolution": r["r0_resolution"],
            "n_pocket_res": len(pocket_idx),
            "r1_pdb": valid_alts[0]["pdb"], "r1_seq_id": valid_alts[0]["seq_id"], "r1_cov": valid_alts[0]["pocket_cov"], "r1_pocket_rmsd_A": valid_alts[0]["pocket_rmsd_A"],
            "r2_pdb": valid_alts[1]["pdb"], "r2_seq_id": valid_alts[1]["seq_id"], "r2_cov": valid_alts[1]["pocket_cov"], "r2_pocket_rmsd_A": valid_alts[1]["pocket_rmsd_A"],
        }
        row.update(linfo)
        frozen_rows.append(row)
        print(f"[{len(frozen_rows):2d}/{TARGET_N}] FREEZE {r0} ({uni}) | R1={valid_alts[0]['pdb']} ({valid_alts[0]['pocket_rmsd_A']}A) | R2={valid_alts[1]['pdb']} ({valid_alts[1]['pocket_rmsd_A']}A) | q={linfo['l0_charge']}->{linfo['l1_charge']}", flush=True)

    man_df = pd.DataFrame(frozen_rows)
    man_df.to_csv(OUT / "frozen_pb_external_manifest.csv", index=False)
    pd.DataFrame(excl_rows).to_csv(OUT / "pb_external_exclusions.csv", index=False)

    # Generate exact N x 30 job table (3R x 2L x 5 seeds)
    SEEDS = [101, 202, 303, 404, 505]
    jobs = []
    for _, mr in man_df.iterrows():
        for rlbl, rpdb, cond in [("R0", mr["r0_pdb"], "self"), ("R1", mr["r1_pdb"], "cross"), ("R2", mr["r2_pdb"], "cross")]:
            for llbl in ["L0", "L1"]:
                for seed in SEEDS:
                    jobs.append({
                        "job_id": f"PBEXT_{mr['r0_pdb']}_{rlbl}_{llbl}_s{seed}",
                        "r0_pdb": mr["r0_pdb"], "uniprot_id": mr["uniprot_id"],
                        "rec_label": rlbl, "rec_pdb": rpdb, "condition": cond,
                        "lig_state": llbl, "seed": seed,
                        "box_cx": mr["box_cx"], "box_cy": mr["box_cy"], "box_cz": mr["box_cz"],
                    })
    job_df = pd.DataFrame(jobs)
    job_df.to_csv(OUT / "frozen_pb_external_jobs.csv", index=False)
    print(f"\n=== GATE 8.2 COHORT FROZEN ===")
    print(f"Complexes: {len(man_df)} | Unique UniProts: {man_df['uniprot_id'].nunique()} | Excluded: {len(excl_rows)} | Jobs (3Rx2Lx5): {len(job_df)}")


if __name__ == "__main__":
    main()
