# When Docking Scores and Pose Recovery Disagree: A Coupled Perturbation Analysis of Ligand Chemical States and Receptor Conformations

Companion reproducibility repository for the *Journal of Computer-Aided Molecular Design* (*JCAMD*) manuscript by **Parth Sharma** and **Vandana Guleria** (Shoolini University, Solan, Himachal Pradesh, India).

## Contents
- `scripts/`: Analysis, reconciliation, and publication-figure plotting scripts (`run_gate8_5_audit.py`, `build_gate9_3_figures_and_tables.py`).
- `derived_tables/`: Derived CSV summary tables (`table_1_cell_level_summary_v2.csv`, `table_2_primary_contrasts_and_replication_v2.csv`, `table_3_oof_evaluation.csv`, `gate8_5_primary_contrasts_reconciliation.csv`, `gate8_5_cross_benchmark_heterogeneity.csv`).
- `figures/`: Publication-ready Figures 1–4 (`PDF`, `SVG`, `300 DPI PNG`).
- `manifests/`: SHA-256 checksum manifests and citation-to-claim mapping.

## Third-Party Data Notice (No Raw `SB2025` Redistributed)
Raw third-party structural benchmark archives are **NOT** redistributed in this repository:
- **SB2025 / FARMA2025:** Obtain directly from the official release cited in Corbo, C. P.; Laverty, S. R.; Rizzo, R. C. *J. Chem. Inf. Model.* **2026**, *66*(19), 12816–12838 (`https://doi.org/10.1021/acs.jcim.6c01375`). Pinned archive SHA-256: `d50d5d26cc81156cc069135d8c127c7d7e8f0764edf2237f69c70ea47c2396ff`.
- **PoseBusters (`PB-40`):** Obtain from Buttenschoen, M.; Morris, G. M.; Deane, C. M. *Chem. Sci.* **2024**, *15*(9), 3130–3139 (`https://doi.org/10.1039/D3SC04185A`) and public RCSB PDB entries.

## Software Versions
`Python 3.12.16`, `AutoDock Vina v1.2.7`, `RDKit 2026.9.3`, `Meeko 0.9.0`, `ProLIF 2.2.3`, `PoseBusters 0.7.1`, `spyrmsd 0.9.0`, `OpenMM 8.6.1`, `scikit-learn 1.10.0`, `statsmodels 0.15.0`.

## License
Code and scripts are released under the **MIT License** (`LICENSE`).
