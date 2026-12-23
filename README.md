# DRAM MIM Stack Next-Generation Ultra High-κ Material Discovery System

End-to-end, reproducible discovery pipeline combining **open materials databases**, **multi-property ensemble ML**, **semiconductor MIM leakage physics**, **combinatorial doping inverse design**, and **universal MLFF (CHGNet) atomistic & phonon validation**.

## Pipeline Architecture

1. **Stage 1 — Public DB Ingestion & Quality Audit (`src/data_pipeline.py`)**
   - **NIST JARVIS-DFT 3D (2025-09-24)**: 93,902 inorganic 3D crystals (25,194 oxides; DFPT static/electronic/ionic dielectric tensors; mBJ band gaps; bulk/shear moduli; IR frequencies; effective masses).
   - **NIST JARVIS-DFT 3D (2022-12-12)**: Cross-merged verified `ehull` (caught a systematic reference-energy offset bug in the 2025 snapshot where `SiO2` had `ehull=1.385 eV/atom`).
   - **Materials Project Matbench (`matbench_dielectric`)**: 4,764 electronic refractive-index entries for cross-DB sanity checks.
   - **Artifact Cleaning**: Filtered unconverged DFPT entries (e.g., `LuTaO4` with `dfpt_elec=275.6` despite `Eg_mBJ=5.36 eV`).
2. **Stage 2 — Multi-Property ML Ensemble (`src/train_models.py`)**
   - LightGBM + ExtraTrees + HistGBR ensembles with **5-fold GroupKFold** by `reduced_formula` AND strict out-of-distribution **chemical-system GroupKFold**.
   - Separate predictors for ionic dielectric (`eps_ion_dft`, `eps_ion_comp`), direct total static dielectric (`eps_total_dft`), mBJ band-gap calibration (`eg_mbj_dft`, `eg_mbj_comp`), and electronic dielectric (`eps_elec_comp`).
3. **Stage 3 — DRAM MIM Physics Screening & Doping Inverse Design (`src/screening.py`, `src/physics_models.py`)**
   - Butler–Ginley / Mönch charge-neutrality band alignment against 5 electrodes (`TiN`, `W`, `Mo`, `Ru`, `RuO2`).
   - Ideal trap-free leakage current (`Schottky` with optical `eps_inf` + `Fowler-Nordheim` + `Direct WKB`) at 300 K & 358 K (85 °C), `V_op = 0.8 V`, `J <= 1e-7 A/cm^2`.
   - Fab-clean filters (excludes toxic, radioactive, noble gases, mobile ions `Li/Na/K/Rb/Cs/Cu/Ag/Au`, precious metals, and ferromagnetic phases).
   - Enumerated 564 delta-calibrated doped solid solutions around `TiO2`, `SrTiO3`, `ZrO2`, `HfO2`, `CaTiO3`, `Ta2O5`.
4. **Stage 4 — Universal MLFF Validation (`src/mlff_validation.py`)**
   - **CHGNet (`v0.3.0` weights via `chgnet 0.4.2`, CPU)**: `FrechetCellFilter + BFGS` relaxation, 3-point bulk modulus `K0`, Gamma-point finite-displacement dynamical matrix & optical soft-mode stability, and relaxed CIF export (`outputs/structures/`).
5. **Stage 5 — Visualization & Dashboard (`src/visualize.py`)**
   - 6 publication-grade PNG figures (`outputs/figures/`) and JSON payload (`outputs/dashboard_data.json`).

## Reproducing the Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python numpy scipy pandas scikit-learn lightgbm matplotlib ase pymatgen chgnet requests joblib pyarrow

.venv/bin/python run_pipeline.py --stage all --n-mlff 16
```

## Key Outputs

- `outputs/dram_tier_a_candidates.csv` — 139 unique fab-clean Tier-A candidates
- `outputs/dram_dfpt_verified_candidates.csv` — 48 DFPT-verified Tier-A candidates
- `outputs/doped_solid_solutions.csv` — 564 delta-calibrated doped compositions
- `outputs/mlff_validation_results.csv` — CHGNet relaxation, `K0`, and Γ-phonon results (20 structures)
- `outputs/structures/*.cif` — Relaxed crystal structures (20 CIF files)
- `outputs/figures/*.png` — 10 summary plots (v1 screening, closed-loop defects/interfaces, and v2 funnel/scorecard/matrix)
- `outputs/ml_metrics.json` — Full CV metrics across all 7 models
- `outputs/closed_loop_vacancies.csv`, `outputs/closed_loop_interfaces.csv`, `outputs/closed_loop_results.json` — v1 Closed-loop CHGNet validation (`src/closed_loop_validation.py`)
- `outputs/v2_strict_tier_a_candidates.csv`, `outputs/v2_reasoning_ranking.csv`, `outputs/v2_final_scorecard.csv`, `outputs/v2_closed_loop_results.json` — v2 Full 4-stage closed-loop pipeline outputs (`src/v2_closed_loop.py`)
- `outputs/reports/gemini_handoff_context.md` — Gemini handoff summary (updated with v2 results)
- `outputs/reports/dram_highk_dashboard.html` — Standalone interactive dashboard
- `conversation1.md` — Full session conversation log

## Closed-Loop Validation (v1 & v2)

```bash
# v1 Top-4 closed-loop validation
.venv/bin/python -m src.closed_loop_validation

# v2 Full 4-stage closed-loop pipeline (Radar -> Reasoning Gate -> Precision CHGNet -> Scorecard)
.venv/bin/python -m src.v2_closed_loop
```
