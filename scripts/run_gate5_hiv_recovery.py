"""CPPRF Gate 5 — Targeted HIV_Protease Timeout Recovery (226 Jobs Only, 600s Timeout).

Preserves ALL 4,874 completed outputs, frozen cohort, parameters, seeds, and original logs untouched.
Logs retries separately to logs/hiv_recovery_log.jsonl.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\CPPRF_JCAMD")
PROD = ROOT / "08_gate5_production"
REG_PATH = PROD / "logs" / "timeout_and_missing_register.csv"
PROV_PATH = PROD / "logs" / "input_provenance_sha256.csv"
JOBS_PATH = PROD / "frozen_5100_jobs.csv"
CFG_PATH = PROD / "production_execution_config.json"
EXT_DIR = PROD / "sb2025_extract"
REC_DIR = PROD / "aligned_receptors"
PREP_L1_DIR = ROOT / "07_gate5_step1" / "prepared_L1"
VINA_EXE = ROOT / "tools" / "vina.exe"
OUT_LOG = PROD / "logs" / "hiv_recovery_log.jsonl"
OUT_SUM = PROD / "logs" / "hiv_recovery_summary.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_heavy_atoms_pdbqt(path: Path) -> int:
    return sum(
        1 for l in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if l.startswith(("ATOM", "HETATM")) and l[77:79].strip().upper() not in {"H", "HD"}
    )


def get_ligand_centroid(lig_qt: Path) -> np.ndarray:
    coords = [
        [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        for l in lig_qt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if l.startswith(("ATOM", "HETATM")) and l[77:79].strip().upper() not in {"H", "HD"}
    ]
    return np.array(coords, dtype=float).mean(axis=0)


def is_valid_completed_output(out_qt: Path, expected_heavy: int) -> tuple[bool, str]:
    if not out_qt.exists():
        return False, "missing"
    txt = out_qt.read_text(encoding="utf-8", errors="ignore")
    if "MODEL 1" not in txt or "REMARK VINA RESULT:" not in txt or "ENDMDL" not in txt:
        return False, "missing_pose_markers"
    n_heavy, in_m1 = 0, False
    for line in txt.splitlines():
        if line.startswith("MODEL 1"):
            in_m1 = True
            continue
        if line.startswith("ENDMDL") and in_m1:
            break
        if in_m1 and line.startswith(("ATOM", "HETATM")):
            if len(line) < 54:
                return False, "truncated_atom_line"
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                return False, "non_finite_coord"
            if line[77:79].strip().upper() not in {"H", "HD"}:
                n_heavy += 1
    if n_heavy != expected_heavy:
        return False, f"heavy_count_mismatch({n_heavy}!={expected_heavy})"
    return True, "ok"


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    reg = pd.read_csv(REG_PATH)
    prov = pd.read_csv(PROV_PATH)
    prov_map = dict(zip(prov["role"], prov["sha256"]))
    jobs = pd.read_csv(JOBS_PATH)

    # 1. Strict pre-retry verification
    assert len(reg) == 226, f"Expected 226, got {len(reg)}"
    assert (reg["family"] == "HIV_Protease").all(), "Non-HIV_Protease job found in register!"
    assert reg["job_id"].nunique() == 226

    # Verify exact match to frozen_5100_jobs.csv
    j_sub = jobs[jobs["job_id"].isin(set(reg["job_id"]))].copy()
    assert len(j_sub) == 226

    # Verify input SHA-256 hashes for all unique complexes/receptors/ligands in the 226 jobs
    checked_hashes = 0
    for pid in sorted(reg["pdb_id"].str.upper().unique()):
        r0_qt = EXT_DIR / pid / f"{pid}.rec.clean.pdbqt"
        l0_qt = EXT_DIR / pid / f"{pid}.lig.gast.pdbqt"
        l1_qt = PREP_L1_DIR / f"{pid}_L1.pdbqt"
        for role, p in [(f"{pid}_R0", r0_qt), (f"{pid}_L0", l0_qt), (f"{pid}_L1", l1_qt)]:
            assert sha256_file(p) == prov_map[role], f"Hash mismatch for {role}"
            checked_hashes += 1
        for rlbl in ["R1", "R2"]:
            matches = list(REC_DIR.glob(f"{pid}_{rlbl}_*_aligned.pdbqt"))
            assert len(matches) == 1
            assert sha256_file(matches[0]) == prov_map[f"{pid}_{rlbl}"], f"Hash mismatch for {pid}_{rlbl}"
            checked_hashes += 1

    print(f"PRE-RETRY CHECKS PASSED: 226/226 HIV_Protease jobs verified, {checked_hashes} input SHA-256 hashes MATCHED!")

    # Prepare lookup tables
    centers = {}
    lig_heavy = {}
    rec_paths = {}
    lig_paths = {}
    for pid in sorted(reg["pdb_id"].str.upper().unique()):
        l0_qt = EXT_DIR / pid / f"{pid}.lig.gast.pdbqt"
        l1_qt = PREP_L1_DIR / f"{pid}_L1.pdbqt"
        centers[pid] = get_ligand_centroid(l0_qt)
        lig_paths[(pid, "L0")] = l0_qt
        lig_paths[(pid, "L1")] = l1_qt
        lig_heavy[(pid, "L0")] = count_heavy_atoms_pdbqt(l0_qt)
        lig_heavy[(pid, "L1")] = count_heavy_atoms_pdbqt(l1_qt)
        rec_paths[(pid, "R0")] = EXT_DIR / pid / f"{pid}.rec.clean.pdbqt"
        for rlbl in ["R1", "R2"]:
            rec_paths[(pid, rlbl)] = list(REC_DIR.glob(f"{pid}_{rlbl}_*_aligned.pdbqt"))[0]

    # 2. Run targeted 600s recovery (exact same Vina 1.2.7, exh=8, box=24 A, num_modes=3, cpu=4, seeds!)
    def _retry(row: dict) -> dict:
        pid, rlbl, llbl, seed = row["pdb_id"], row["rec_label"], row["lig_state"], int(row["seed"])
        out_qt = PROD / row["out_relpath"]
        out_qt.parent.mkdir(parents=True, exist_ok=True)
        exp_h = lig_heavy[(pid, llbl)]

        valid, _ = is_valid_completed_output(out_qt, exp_h)
        if valid:
            return {"job_id": row["job_id"], "status": "already_valid", "exit_code": 0, "wall_sec": 0.0, "ts": datetime.datetime.utcnow().isoformat() + "Z"}

        c = centers[pid]
        tmp_qt = out_qt.with_suffix(".recovery_tmp.pdbqt")
        cmd = [
            str(VINA_EXE),
            "--receptor", str(rec_paths[(pid, rlbl)]),
            "--ligand", str(lig_paths[(pid, llbl)]),
            "--center_x", f"{c[0]:.3f}", "--center_y", f"{c[1]:.3f}", "--center_z", f"{c[2]:.3f}",
            "--size_x", "24.0", "--size_y", "24.0", "--size_z", "24.0",
            "--exhaustiveness", "8", "--num_modes", "3",
            "--cpu", "4", "--seed", str(seed), "--out", str(tmp_qt),
        ]
        t0 = time.perf_counter()
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            el = round(time.perf_counter() - t0, 3)
            if cp.returncode == 0:
                ok, msg = is_valid_completed_output(tmp_qt, exp_h)
                if ok:
                    tmp_qt.replace(out_qt)
                    return {"job_id": row["job_id"], "status": "recovered", "exit_code": 0, "wall_sec": el, "validator": msg, "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}
                return {"job_id": row["job_id"], "status": "invalid_output", "exit_code": 0, "wall_sec": el, "validator": msg, "cmd": " ".join(cmd), "ts": datetime.datetime.utcnow().isoformat() + "Z"}
            return {"job_id": row["job_id"], "status": "failed", "exit_code": cp.returncode, "wall_sec": el, "err": (cp.stderr or cp.stdout)[:200], "ts": datetime.datetime.utcnow().isoformat() + "Z"}
        except subprocess.TimeoutExpired:
            if tmp_qt.exists():
                tmp_qt.unlink(missing_ok=True)
            return {"job_id": row["job_id"], "status": "timeout_600s", "exit_code": -1, "wall_sec": 600.0, "ts": datetime.datetime.utcnow().isoformat() + "Z"}

    counts = {"recovered": 0, "already_valid": 0, "timeout_600s": 0, "invalid_output": 0, "failed": 0}
    times = []
    # Use 2 workers x 4 CPUs (8/16 CPUs) so each flexible HIV_Protease ligand gets clean uncontended bandwidth!
    with open(OUT_LOG, "w", encoding="utf-8") as lf, concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(_retry, reg.to_dict(orient="records")):
            lf.write(json.dumps(res) + "\n")
            lf.flush()
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            if res["status"] == "recovered":
                times.append(res["wall_sec"])
            tot = sum(counts.values())
            if tot % 25 == 0 or tot == 226:
                print(f"Recovery {tot}/226: {counts}", flush=True)

    # Final completeness across ALL 5,100 jobs on disk
    jobs["exists_now"] = jobs["out_relpath"].apply(lambda rel: (PROD / rel).exists())
    total_on_disk = int(jobs["exists_now"].sum())
    by_fam = jobs.groupby("family")["exists_now"].agg(["count", "sum"]).reset_index()
    by_fam["pct"] = (100.0 * by_fam["sum"] / by_fam["count"]).round(2)
    incomplete_fams = by_fam[by_fam["sum"] < by_fam["count"]].to_dict(orient="records")

    summary = {
        "targeted_jobs": 226,
        "input_hashes_verified": checked_hashes,
        "counts": counts,
        "runtime_recovered_sec": {
            "mean": round(float(np.mean(times)), 2) if times else None,
            "median": round(float(np.median(times)), 2) if times else None,
            "p95": round(float(np.percentile(times, 95)), 2) if times else None,
            "max": round(float(np.max(times)), 2) if times else None,
        },
        "total_completed_on_disk_of_5100": total_on_disk,
        "overall_pct_complete": round(100.0 * total_on_disk / 5100, 2),
        "incomplete_families": incomplete_fams,
    }
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== HIV_PROTEASE RECOVERY COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
