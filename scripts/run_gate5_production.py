"""CPPRF Gate 5 Production Runner — Frozen 170-Complex Cohort (5,100 AutoDock Vina v1.2.7 Jobs).

DO NOT RUN WITHOUT EXPLICIT AUTHORIZATION:
    "I authorise Gate 5 production docking on the frozen 170-complex cohort (5,100 jobs)."

Enforces BOTH final safeguards:
  1. Strict resume validation: an existing output PDBQT is skipped ONLY if it contains
     MODEL 1, REMARK VINA RESULT:, ENDMDL, exact expected heavy-atom count, and valid
     finite XYZ coordinates (never just size > 200 bytes). Uses atomic .tmp -> rename writes.
  2. Complete SHA-256 input provenance logging: hashes execution script, config, manifest,
     job table, all R0/R1/R2 receptor PDBQTs, all L0 ligand PDBQTs, and all L1 ligand PDBQTs.
  3. Zero model training or cohort modifications during docking.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer

sys.path.insert(0, r"C:\CPPRF_JCAMD\04_pilot")
import cpprf_core as core

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\CPPRF_JCAMD")
PROD_DIR = ROOT / "08_gate5_production"
MAN_PATH = PROD_DIR / "frozen_170_manifest.csv"
JOBS_PATH = PROD_DIR / "frozen_5100_jobs.csv"
CFG_PATH = PROD_DIR / "production_execution_config.json"
PREP_L1_DIR = ROOT / "07_gate5_step1" / "prepared_L1"
PDB_CACHE = ROOT / "04_pilot" / "pilot_run" / "pdb_cache"
TAR_PATH = ROOT / "02_datasets" / "raw" / "SB2025_v1_AutoDock_full.tar.gz"
VINA_EXE = ROOT / "tools" / "vina.exe"

EXT_DIR = PROD_DIR / "sb2025_extract"
REC_DIR = PROD_DIR / "aligned_receptors"
OUT_ROOT = PROD_DIR / "outputs"
LOG_DIR = PROD_DIR / "logs"

for d in [EXT_DIR, REC_DIR, OUT_ROOT, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_heavy_atoms_pdbqt(path: Path, model1_only: bool = False) -> int:
    cnt = 0
    in_m1 = not model1_only
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if model1_only and line.startswith("MODEL 1"):
            in_m1 = True
            continue
        if model1_only and line.startswith("ENDMDL") and in_m1:
            break
        if in_m1 and line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            at = line[77:79].strip().upper()
            if at not in {"H", "HD"}:
                cnt += 1
    return cnt


def is_valid_completed_output(out_qt: Path, expected_heavy: int) -> tuple[bool, str]:
    """Strict resume validator: MODEL 1, REMARK VINA RESULT:, ENDMDL, exact heavy count, finite XYZ."""
    if not out_qt.exists():
        return False, "missing"
    try:
        txt = out_qt.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return False, f"read_err:{e}"
    if "MODEL 1" not in txt or "REMARK VINA RESULT:" not in txt or "ENDMDL" not in txt:
        return False, "missing_pose_markers"
    n_heavy = 0
    in_m1 = False
    for line in txt.splitlines():
        if line.startswith("MODEL 1"):
            in_m1 = True
            continue
        if line.startswith("ENDMDL") and in_m1:
            break
        if in_m1 and line.startswith(("ATOM", "HETATM")):
            if len(line) < 54:
                return False, "truncated_atom_line"
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                    return False, "non_finite_coord"
            except ValueError:
                return False, "unparseable_coord"
            if line[77:79].strip().upper() not in {"H", "HD"}:
                n_heavy += 1
    if n_heavy != expected_heavy:
        return False, f"heavy_count_mismatch({n_heavy}!={expected_heavy})"
    return True, "ok"


def apply_rotran_to_pdbqt(src_qt: Path, dst_qt: Path, rot: np.ndarray, tran: np.ndarray) -> None:
    lines = []
    for line in src_qt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            nxyz = np.dot(xyz, rot) + tran
            line = f"{line[:30]}{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}{line[54:]}"
        lines.append(line)
    tmp = dst_qt.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(dst_qt)


def extract_needed_sb2025(pdbs: set[str]) -> None:
    need = {p for p in pdbs if not ((EXT_DIR / p / f"{p}.rec.clean.pdbqt").exists() and (EXT_DIR / p / f"{p}.lig.gast.pdbqt").exists())}
    if not need:
        return
    print(f"Extracting {len(need)} PDBQT folders from SB2025 archive (read-only)...")
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if len(parts) >= 3 and parts[2].upper() in need and m.name.endswith(".pdbqt"):
                pid = parts[2].upper()
                dst = EXT_DIR / pid / Path(m.name).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, open(dst, "wb") as out:
                    out.write(src.read())


def get_ligand_centroid(lig_qt: Path) -> np.ndarray:
    coords = [
        [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        for l in lig_qt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if l.startswith(("ATOM", "HETATM")) and l[77:79].strip().upper() not in {"H", "HD"}
    ]
    return np.array(coords, dtype=float).mean(axis=0)


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    man = pd.read_csv(MAN_PATH)
    jdf = pd.read_csv(JOBS_PATH)
    assert len(man) == 170 and len(jdf) == 5100

    # 1. Extract SB2025 PDBQTs for all R0, R1, R2
    all_pdbs = set(man["R0"].str.upper()) | set(man["R1"].str.upper()) | set(man["R2"].str.upper())
    extract_needed_sb2025(all_pdbs)

    # 2. Align R1 & R2 SB2025 .rec.clean.pdbqt onto each complex's R0 pocket C-alpha frame
    parser = PDBParser(QUIET=True)
    prov_rows = [
        {"role": "execution_script", "path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
        {"role": "config", "path": str(CFG_PATH), "sha256": sha256_file(CFG_PATH)},
        {"role": "manifest_170", "path": str(MAN_PATH), "sha256": sha256_file(MAN_PATH)},
        {"role": "jobs_5100", "path": str(JOBS_PATH), "sha256": sha256_file(JOBS_PATH)},
    ]

    centers = {}
    rec_paths = {}
    lig_paths = {}
    lig_heavy = {}

    for _, r in man.iterrows():
        pid = str(r["pdb_id"]).upper()
        r1 = str(r["R1"]).upper()
        r2 = str(r["R2"]).upper()
        lid = str(r["lig_id"]).upper()

        r0_qt = EXT_DIR / pid / f"{pid}.rec.clean.pdbqt"
        l0_qt = EXT_DIR / pid / f"{pid}.lig.gast.pdbqt"
        l1_qt = PREP_L1_DIR / f"{pid}_L1.pdbqt"
        centers[pid] = get_ligand_centroid(l0_qt)
        rec_paths[(pid, "R0")] = r0_qt
        lig_paths[(pid, "L0")] = l0_qt
        lig_paths[(pid, "L1")] = l1_qt
        lig_heavy[(pid, "L0")] = count_heavy_atoms_pdbqt(l0_qt)
        lig_heavy[(pid, "L1")] = count_heavy_atoms_pdbqt(l1_qt)

        prov_rows.append({"role": f"{pid}_R0", "path": str(r0_qt), "sha256": sha256_file(r0_qt)})
        prov_rows.append({"role": f"{pid}_L0", "path": str(l0_qt), "sha256": sha256_file(l0_qt)})
        prov_rows.append({"role": f"{pid}_L1", "path": str(l1_qt), "sha256": sha256_file(l1_qt)})

        lig_ext = core.extract_crystal_ligand(PDB_CACHE / f"{pid}.pdb", prefer_resname=lid)
        rm = parser.get_structure(pid, str(PDB_CACHE / f"{pid}.pdb"))[0]
        r0_seq, r0_rl, _ = core.res_to_seq_and_list(rm, lig_ext["chain_id"])
        bs_idx = [
            ri for ri, res in enumerate(r0_rl)
            if any(float(np.min(np.linalg.norm(lig_ext["coords"] - a.coord, axis=1))) <= 8.0 for a in res.get_atoms() if (a.element or a.name[0]).strip().upper() != "H")
        ]

        for rlbl, apid in [("R1", r1), ("R2", r2)]:
            dst_qt = REC_DIR / f"{pid}_{rlbl}_{apid}_aligned.pdbqt"
            if not dst_qt.exists():
                am = parser.get_structure(apid, str(PDB_CACHE / f"{apid}.pdb"))[0]
                best_sid, best_map, best_rl = -1.0, {}, []
                for ch in am:
                    rl = [x for x in ch if x.id[0] == " " and x.resname.strip().upper() in core.AA3_TO_1 and "CA" in x]
                    if len(rl) < 30:
                        continue
                    sm = "".join(core.AA3_TO_1[x.resname.strip().upper()] for x in rl)
                    sid, imap = core.align_sequences_and_map(r0_seq, sm)
                    if sid > best_sid:
                        best_sid, best_map, best_rl = sid, imap, rl
                mp = [(ri, best_map[ri]) for ri in bs_idx if ri in best_map]
                sup = Superimposer()
                sup.set_atoms([r0_rl[ri]["CA"] for ri, _ in mp], [best_rl[mi]["CA"] for _, mi in mp])
                apply_rotran_to_pdbqt(EXT_DIR / apid / f"{apid}.rec.clean.pdbqt", dst_qt, sup.rotran[0], sup.rotran[1])
            rec_paths[(pid, rlbl)] = dst_qt
            prov_rows.append({"role": f"{pid}_{rlbl}", "path": str(dst_qt), "sha256": sha256_file(dst_qt)})

    pd.DataFrame(prov_rows).to_csv(LOG_DIR / "input_provenance_sha256.csv", index=False)
    print(f"Complete input provenance SHA-256 recorded: {len(prov_rows)} files -> logs/input_provenance_sha256.csv")

    # 3. Execute 5,100 Vina jobs with strict resume validation, atomic writes, and 1 retry on timeout
    log_path = LOG_DIR / "execution_log.jsonl"
    box = float(cfg["box_size_A"])
    exh = int(cfg["exhaustiveness"])
    n_modes = int(cfg["num_modes"])
    cpu_job = int(cfg["vina_cpu_per_job"])
    max_workers = int(cfg["max_workers"])

    def _run_job(row: dict) -> dict:
        pid, rlbl, llbl, seed = row["pdb_id"], row["rec_label"], row["lig_state"], int(row["seed"])
        out_qt = PROD_DIR / row["out_relpath"]
        out_qt.parent.mkdir(parents=True, exist_ok=True)
        exp_h = lig_heavy[(pid, llbl)]

        valid, vmsg = is_valid_completed_output(out_qt, exp_h)
        if valid:
            return {"job_id": row["job_id"], "status": "resumed_valid", "exit_code": 0, "wall_sec": 0.0, "validator": vmsg, "ts": datetime.datetime.utcnow().isoformat() + "Z"}

        c = centers[pid]
        tmp_qt = out_qt.with_suffix(".tmp.pdbqt")
        cmd = [
            str(VINA_EXE),
            "--receptor", str(rec_paths[(pid, rlbl)]),
            "--ligand", str(lig_paths[(pid, llbl)]),
            "--center_x", f"{c[0]:.3f}", "--center_y", f"{c[1]:.3f}", "--center_z", f"{c[2]:.3f}",
            "--size_x", f"{box:.1f}", "--size_y", f"{box:.1f}", "--size_z", f"{box:.1f}",
            "--exhaustiveness", str(exh), "--num_modes", str(n_modes),
            "--cpu", str(cpu_job), "--seed", str(seed), "--out", str(tmp_qt),
        ]
        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                el = round(time.perf_counter() - t0, 3)
                if cp.returncode == 0:
                    ok, msg = is_valid_completed_output(tmp_qt, exp_h)
                    if ok:
                        tmp_qt.replace(out_qt)
                        return {"job_id": row["job_id"], "status": "completed", "exit_code": 0, "attempt": attempt, "wall_sec": el, "validator": msg, "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}
                    return {"job_id": row["job_id"], "status": "invalid_output", "exit_code": 0, "attempt": attempt, "wall_sec": el, "validator": msg, "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}
                if attempt == 2:
                    return {"job_id": row["job_id"], "status": "failed", "exit_code": cp.returncode, "attempt": attempt, "wall_sec": el, "err": (cp.stderr or cp.stdout)[:200], "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}
            except subprocess.TimeoutExpired:
                if attempt == 2:
                    return {"job_id": row["job_id"], "status": "timeout", "exit_code": -1, "attempt": attempt, "wall_sec": 240.0, "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}

    records = jdf.to_dict(orient="records")
    counts = {"completed": 0, "resumed_valid": 0, "failed": 0, "timeout": 0, "invalid_output": 0}
    with open(log_path, "a", encoding="utf-8") as lf, concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_run_job, records):
            lf.write(json.dumps(res) + "\n")
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            tot = sum(counts.values())
            if tot % 100 == 0 or tot == len(records):
                print(f"Progress {tot}/{len(records)}: {counts}", flush=True)

    (LOG_DIR / "production_run_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("GATE 5 PRODUCTION FINISHED:", counts)


if __name__ == "__main__":
    main()
