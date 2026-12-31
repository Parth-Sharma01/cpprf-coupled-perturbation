# When Docking Scores and Pose Recovery Disagree: A Coupled Perturbation Analysis of Ligand Chemical States and Receptor Conformations

Companion reproducibility repository for the *Journal of Computer-Aided Molecular Design* (*JCAMD*) manuscript by **Parth Sharma** and **Vandana Guleria** (School of Bioengineering and Food Technology, Shoolini University, Solan, Himachal Pradesh, India).

![Coupled perturbation factorial design and key results](figures/figure_1_design_and_factorial_landscape.png)

## Overview
This repository provides the analysis scripts, derived summary tables, publication figures, and SHA-256 provenance manifests for a pre-specified (internally frozen statistical analysis plan) `3R × 2L × 5-seed` factorial audit using **AutoDock Vina v1.2.7** across two dataset-disjoint benchmarks:

- **`SB2025` (Primary):** `170` frozen complexes (`n = 162` complete-pair primary cohort across `32` active groups; `5,100` verified docking outputs).
- **`PB-40` (External Replication):** Curated `PoseBusters` subset with RCSB X-ray receptor alternatives (`n = 40` score-complete, `n = 39` RMSD-complete excluding `7ZHP`; `1,200` verified docking outputs; zero overlap with `SB2025`).

## Headline Findings

| Finding | `SB2025` (`n = 162`) | `PB-40` (`n = 40` score / `n = 39` RMSD) |
| :--- | :--- | :--- |
| Primary contrast sign agreement | **`9 / 9`** match | **`9 / 9`** match (`n = 39`) |
| Coupled `L × R` Vina-score interaction (`β_LR`) | **`−0.2668 kcal/mol`** (`p = 2×10⁻⁶`, `q = 5×10⁻⁶`) | `n=40`: **`−0.1602`** (`p_t = 0.0416`, `q` unresolved); `n=39`: `−0.1535` (`p_t = 0.0556`, `q = 0.0668`) |
| Coupled `L × R` `P(Mode 1 ≤ 2.0 Å)` interaction | `+4.8 pp` (`p_t = 0.1332`, `q = 0.1453`) | `+17.2 pp` (`p_t = 0.0079`, `q = 0.0162`) |
| Cross-benchmark heterogeneity (`β_LR`) | `RMSD p = 0.0962`; `P ≤ 2.0 Å p = 0.0733` | *Non-significant (neither proves equivalence)* |
| Complexes with negative coupled score change & non-positive recovery gain | **`69 / 105` (`65.7%`)** | **`13 / 24` (`54.2%`)** |

## Repository Structure

```text
cpprf-coupled-perturbation/
├── LICENSE                         # MIT License (code & scripts only)
├── README.md                       # Study overview, data access & license notes
├── scripts/
│   ├── run_gate8_5_audit.py        # Cross-benchmark reconciliation & heterogeneity checks
│   └── build_gate9_3_figures_and_tables.py  # Reproducible Figures 1–4 & Tables 1–3 builder
├── derived_tables/
│   ├── table_1_cell_level_summary_v2.csv
│   ├── table_2_primary_contrasts_and_replication_v2.csv
│   ├── table_3_oof_evaluation.csv
│   ├── gate8_5_primary_contrasts_reconciliation.csv
│   └── gate8_5_cross_benchmark_heterogeneity.csv
├── figures/
│   ├── figure_1_design_and_factorial_landscape.{pdf,svg,png}
│   ├── figure_2_beta_LR_score_forest_and_diversity.{pdf,svg,png}
│   ├── figure_3_score_geometry_decoupling_and_cdfs.{pdf,svg,png}
│   └── figure_4_oof_evaluation_and_calibration.{pdf,svg,png}
└── manifests/
    ├── gate9_3_1_sha256_manifest.csv
    └── gate9_6_8_citation_to_claim_map.csv
```

## Third-Party Data Notice (No Raw `SB2025` Redistributed)
Raw third-party structural benchmark archives are **not** redistributed in this repository:

- **`SB2025` / `FARMA2025`:** Obtain directly from the official release cited in Corbo, C. P.; Laverty, S. R.; Rizzo, R. C. *J. Chem. Inf. Model.* **2026**, *66*(19), 12816–12838 (`https://doi.org/10.1021/acs.jcim.6c01375`). Pinned archive SHA-256: `d50d5d26cc81156cc069135d8c127c7d7e8f0764edf2237f69c70ea47c2396ff`.
- **`PoseBusters` (`PB-40`):** Obtain from Buttenschoen, M.; Morris, G. M.; Deane, C. M. *Chem. Sci.* **2024**, *15*(9), 3130–3139 (`https://doi.org/10.1039/D3SC04185A`) and public RCSB PDB entries.

## Software Environment
`Python 3.12.16` · `AutoDock Vina v1.2.7` · `RDKit 2026.9.3` · `Meeko 0.9.0` · `ProLIF 2.2.3` · `PoseBusters 0.7.1` · `spyrmsd 0.9.0` · `OpenMM 8.6.1` · `scikit-learn 1.10.0` · `statsmodels 0.15.0` · `BioPython 1.89`

## License
Original analysis scripts and plotting code in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). The MIT License applies **only to original code in this repository** and does **not** grant redistribution rights to third-party benchmark datasets (`SB2025`, `PoseBusters`, RCSB PDB).

## Citation
If you use this code or derived summary tables, please cite the accompanying manuscript:

> Sharma, P.; Guleria, V. *When Docking Scores and Pose Recovery Disagree: A Coupled Perturbation Analysis of Ligand Chemical States and Receptor Conformations.* Manuscript prepared for *Journal of Computer-Aided Molecular Design* (*JCAMD*). Code: https://github.com/Parth-Sharma01/cpprf-coupled-perturbation
