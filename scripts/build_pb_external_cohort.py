r"""CPPRF Gate 8.2 — Build & Screen External PoseBusters (1-per-UniProt) Cohort.

ZERO AutoDock Vina docking. Original SB2025 cohort untouched.
Queries RCSB Search API v2 for alternative X-ray crystal structures (R1, R2)
matching each selected PB-213 UniProt ID, strictly disjoint from SB2025 PDBs.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\CPPRF_JCAMD")
G81 = ROOT / "11_gate8_1_external_and_lit"
OUT = ROOT / "12_gate8_2_pb_external"
OUT.mkdir(parents=True, exist_ok=True)
PDB_DIR = OUT / "rcsb_pdbs"
PDB_DIR.mkdir(parents=True, exist_ok=True)


def query_rcsb_by_uniprot(uniprot_id: str, exclude_pdbs: set[str], max_res: float = 2.8, rows: int = 20) -> list[str]:
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    payload = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                        "operator": "exact_match",
                        "value": uniprot_id,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "exptl.method",
                        "operator": "exact_match",
                        "value": "X-RAY DIFFRACTION",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_res,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": rows},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "CPPRF-JCAMD-Research"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hits = [r["identifier"].upper() for r in data.get("result_set", [])]
        return [h for h in hits if h not in exclude_pdbs]
    except Exception:
        return []


def main() -> None:
    pb = pd.read_csv(G81 / "gate8_1_posebusters_213_feasibility.csv")
    sb_jobs = pd.read_csv(ROOT / "08_gate5_production" / "frozen_5100_jobs.csv", usecols=["pdb_id", "rec_pdb"])
    sb_pdbs = set(sb_jobs["pdb_id"].str.upper()) | set(sb_jobs["rec_pdb"].str.upper())

    # Strictly non-metal, valid SDF, protein exists, >=2 Dimorphite-DL states, mapped UniProt
    cand = pb[
        (~pb["has_metal"])
        & pb["sdf_ok"]
        & pb["protein_exists"]
        & pb["has_L1_variant"]
        & (pb["uniprot_ids"].notna())
        & (pb["uniprot_ids"] != "UNMAPPED")
        & (~pb["uniprot_ids"].astype(str).str.contains(";"))
    ].copy()
    # Deterministic selection: best resolution, then entry_id, 1 complex per unique UniProt
    cand = cand.sort_values(["resolution", "entry_id"]).drop_duplicates(subset=["uniprot_ids"], keep="first").reset_index(drop=True)
    print(f"Unique single-UniProt feasible non-metal L1-ready PB-213 candidates: {len(cand)}", flush=True)

    rows = []
    for i, r in cand.iterrows():
        uni = str(r["uniprot_ids"]).strip()
        r0 = str(r["pdb_id"]).upper()
        alts = query_rcsb_by_uniprot(uni, exclude_pdbs=sb_pdbs | {r0}, max_res=2.8, rows=12)
        rows.append({
            "entry_id": r["entry_id"],
            "r0_pdb": r0,
            "lig_code": r["lig_code"],
            "uniprot_id": uni,
            "scaffold": r["scaffold"],
            "r0_resolution": r["resolution"],
            "heavy_atoms": r["heavy_atoms"],
            "n_rcsb_alts_res28": len(alts),
            "cand_alts_csv": ";".join(alts[:10]),
        })
        if (i + 1) % 15 == 0 or (i + 1) == len(cand):
            ge2 = sum(1 for x in rows if x["n_rcsb_alts_res28"] >= 2)
            print(f"[{i+1:2d}/{len(cand)}] targets_with_>=2_RCSB_alts={ge2}", flush=True)
        time.sleep(0.08)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "gate8_2_pb_rcsb_alt_discovery.csv", index=False)
    n_ge2 = int((out_df["n_rcsb_alts_res28"] >= 2).sum())
    print(f"\nDONE: {n_ge2}/{len(out_df)} unique UniProts have >=2 distinct X-ray (<=2.8 A) RCSB alternatives!")


if __name__ == "__main__":
    main()
