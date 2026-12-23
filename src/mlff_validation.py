"""Stage 4: Real Machine Learning Force Field (CHGNet) validation of top DRAM high-k candidates.

Performs on-CPU atomistic calculations using pretrained CHGNet (MPtrj):
  1. Full cell + atomic position relaxation (FrechetCellFilter + BFGS)
  2. Structural drift check (volume strain %, max residual force eV/A)
  3. Equation-of-state / Birch-Murnaghan Bulk Modulus K0 [GPa]
  4. Gamma-point finite-displacement Phonon Dynamical Matrix -> lowest optical frequency & dynamical stability
  5. Soft-mode polarizability indicator (1 / omega_min^2) correlated with ionic high-k physics
  6. Exports relaxed CIF files for the top validated candidates!
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from chgnet.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter

from src.config import DATA_PROCESSED, OUTPUTS_DIR, STRUCTURES_DIR

# Convert eigenvalue of mass-weighted Hessian [eV / (A^2 * amu)] -> frequency [cm^-1]
EV_A2_AMU_TO_CM1 = 521.47083  # sqrt(eV / (A^2 * amu)) / (2*pi*c)


def _jarvis_atoms_to_pmg(atoms_dict: dict) -> Structure:
    return Structure(
        lattice=atoms_dict["lattice_mat"],
        species=atoms_dict["elements"],
        coords=atoms_dict["coords"],
        coords_are_cartesian=atoms_dict.get("cartesian", False),
    )


def _compute_gamma_phonons(atoms: Atoms, delta_a: float = 0.015) -> Dict[str, object]:
    """Compute Gamma-point vibrational frequencies via central finite differences of CHGNet forces."""
    n_at = len(atoms)
    masses = atoms.get_masses()
    base_pos = atoms.get_positions().copy()
    hess = np.zeros((3 * n_at, 3 * n_at), dtype=float)

    for i in range(n_at):
        for alpha in range(3):
            idx = 3 * i + alpha
            # +delta
            p_plus = base_pos.copy()
            p_plus[i, alpha] += delta_a
            atoms.set_positions(p_plus)
            f_plus = atoms.get_forces().reshape(-1)
            # -delta
            p_minus = base_pos.copy()
            p_minus[i, alpha] -= delta_a
            atoms.set_positions(p_minus)
            f_minus = atoms.get_forces().reshape(-1)
            # Hessian H_{jk} = -dF_j / dx_k
            hess[:, idx] = -(f_plus - f_minus) / (2.0 * delta_a)

    # Restore exact positions
    atoms.set_positions(base_pos)

    # Symmetrize Hessian and mass-weight
    hess = 0.5 * (hess + hess.T)
    m_vec = np.repeat(np.sqrt(masses), 3)
    dyn_mat = hess / np.outer(m_vec, m_vec)
    evals = np.linalg.eigvalsh(dyn_mat)

    # Signed frequencies in cm^-1 (negative denotes imaginary / unstable mode!)
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * EV_A2_AMU_TO_CM1
    freqs_sorted = np.sort(freqs_cm1)

    # Acoustic modes are the 3 modes closest to zero; separate them out cleanly
    acoustic_idx = np.argsort(np.abs(freqs_sorted))[:3]
    optical = np.delete(freqs_sorted, acoustic_idx)

    n_imag_modes = int(np.sum(optical < -15.0))  # tolerate tiny numerical noise down to -15 cm^-1
    n_severe_imag = int(np.sum(optical < -40.0))
    min_all = float(np.min(freqs_sorted))
    min_opt = float(np.min(optical)) if len(optical) else 0.0
    pos_opt = optical[optical > 20.0]
    lowest_real_opt = float(np.min(pos_opt)) if len(pos_opt) else 0.0
    max_opt = float(np.max(optical)) if len(optical) else 0.0

    status = "STABLE" if n_imag_modes == 0 else ("SOFT_MODE_MARGINAL" if n_severe_imag == 0 else "UNSTABLE_SOFT_MODE")
    return {
        "phonon_status": status,
        "n_imag_optical_modes": n_imag_modes,
        "n_severe_imag_modes": n_severe_imag,
        "min_freq_all_cm1": min_all,
        "min_optical_freq_cm1": min_opt,
        "lowest_real_optical_cm1": lowest_real_opt,
        "max_optical_freq_cm1": max_opt,
        "soft_mode_inv_w2_proxy": float(10000.0 / max(lowest_real_opt ** 2, 100.0)) if lowest_real_opt > 0 else 0.0,
        "optical_freqs_cm1": [round(float(x), 1) for x in optical.tolist()],
    }


def _compute_bulk_modulus_gpa(atoms_relaxed: Atoms, strains=(-0.015, 0.0, 0.015)) -> float:
    """Fast 3-point volumetric strain curve for Bulk Modulus K0 [GPa] via parabolic E(V) fit."""
    base_cell = atoms_relaxed.get_cell().copy()
    base_vol = atoms_relaxed.get_volume()
    vols, engs = [], []
    for s in strains:
        a_tmp = atoms_relaxed.copy()
        a_tmp.calc = atoms_relaxed.calc
        a_tmp.set_cell(base_cell * (1.0 + s), scale_atoms=True)
        vols.append(a_tmp.get_volume())
        engs.append(a_tmp.get_potential_energy())
    coeffs = np.polyfit(vols, engs, 2)
    # K0 = V0 * d^2E/dV^2 [eV/A^3] -> 1 eV/A^3 = 160.21766 GPa
    d2e_dv2 = 2.0 * coeffs[0]
    k0_gpa = max(0.0, base_vol * d2e_dv2 * 160.21766)
    return float(k0_gpa)


def validate_one_structure(
    calc: CHGNetCalculator,
    jid: str,
    atoms_dict: dict,
    max_steps: int = 80,
    fmax: float = 0.03,
) -> Dict[str, object]:
    t0 = time.time()
    pmg_init = _jarvis_atoms_to_pmg(atoms_dict)
    n_at = len(pmg_init)
    vol_init = float(pmg_init.volume)

    atoms = AseAtomsAdaptor.get_atoms(pmg_init)
    atoms.calc = calc

    # Initial energy/force
    e_init_pa = float(atoms.get_potential_energy()) / n_at
    f_init_max = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))

    # Cell + position relaxation
    fcf = FrechetCellFilter(atoms)
    opt = BFGS(fcf, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)

    e_rel_pa = float(atoms.get_potential_energy()) / n_at
    f_rel_max = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    vol_rel = float(atoms.get_volume())
    vol_strain_pct = 100.0 * (vol_rel - vol_init) / max(vol_init, 1e-6)
    n_steps = int(opt.nsteps)

    # 3-point bulk modulus
    k0_gpa = _compute_bulk_modulus_gpa(atoms)

    # Gamma-point phonon dynamical matrix (only for <= 20 atoms to stay super fast on CPU)
    if n_at <= 20:
        ph = _compute_gamma_phonons(atoms, delta_a=0.015)
    else:
        ph = {
            "phonon_status": "SKIPPED_LARGE_CELL",
            "n_imag_optical_modes": -1,
            "n_severe_imag_modes": -1,
            "min_freq_all_cm1": float("nan"),
            "min_optical_freq_cm1": float("nan"),
            "lowest_real_optical_cm1": float("nan"),
            "max_optical_freq_cm1": float("nan"),
            "soft_mode_inv_w2_proxy": float("nan"),
            "optical_freqs_cm1": [],
        }

    # Export relaxed CIF
    pmg_rel = AseAtomsAdaptor.get_structure(atoms)
    cif_path = STRUCTURES_DIR / f"{jid}_{pmg_rel.composition.reduced_formula}.cif"
    CifWriter(pmg_rel, symprec=0.05).write_file(str(cif_path))

    elapsed = time.time() - t0
    return {
        "jid": jid,
        "nat_cell": n_at,
        "mlff_model": "CHGNet-0.4.2 (MPtrj)",
        "e_init_ev_atom": e_init_pa,
        "e_relaxed_ev_atom": e_rel_pa,
        "delta_e_mev_atom": (e_rel_pa - e_init_pa) * 1000.0,
        "f_init_max_ev_a": f_init_max,
        "f_relaxed_max_ev_a": f_rel_max,
        "relax_steps": n_steps,
        "vol_init_a3": vol_init,
        "vol_relaxed_a3": vol_rel,
        "vol_strain_pct": vol_strain_pct,
        "mlff_bulk_k_gpa": k0_gpa,
        "cif_file": cif_path.name,
        "elapsed_s": round(elapsed, 2),
        **ph,
    }


def select_validation_panel(
    screened_all: pd.DataFrame,
    structures: Dict[str, dict],
    n_candidates: int = 16,
) -> pd.DataFrame:
    """Pick a diverse, high-impact validation panel: 4 reference DRAM anchors + 12+ top novel candidates."""
    # Reference anchors (known DRAM oxides) from JARVIS-DFT
    anchor_formulas = ["ZrO2", "TiO2", "SrTiO3", "HfO2"]
    chosen_jids = set()
    rows = []

    for af in anchor_formulas:
        sub = screened_all[
            (screened_all["reduced_formula"] == af)
            & (screened_all["jid"].isin(structures))
            & (screened_all["nat"] <= 16)
        ].sort_values(["ehull", "k_static_used"], ascending=[True, False])
        if len(sub) > 0:
            r = sub.iloc[0].to_dict()
            r["panel_role"] = "Benchmark Anchor"
            chosen_jids.add(r["jid"])
            rows.append(r)

    # Tier-A fab-clean, diverse across chemical families, nat <= 16 for crisp phonon calculation
    tier_a = screened_all[
        screened_all["is_tier_a"]
        & (screened_all["jid"].isin(structures))
        & (screened_all["nat"] <= 16)
        & (~screened_all["jid"].isin(chosen_jids))
        & (~screened_all["reduced_formula"].isin(anchor_formulas))
    ].drop_duplicates(subset=["reduced_formula"])

    # First pick top 2 DFPT-verified ultra-high-k from distinct families
    dfpt_sub = tier_a[tier_a["k_source"] == "DFPT"].sort_values("dram_fom", ascending=False)
    fam_count: Dict[str, int] = {}
    for _, r in dfpt_sub.iterrows():
        if len(rows) >= 4 + 5:
            break
        fam = r["chem_family"]
        if fam_count.get(fam, 0) >= 2:
            continue
        d = r.to_dict()
        d["panel_role"] = "Top DFPT-Verified"
        chosen_jids.add(d["jid"])
        fam_count[fam] = fam_count.get(fam, 0) + 1
        rows.append(d)

    # Then pick top ML-discovered candidates (no DFPT yet!) across distinct families!
    ml_sub = tier_a[tier_a["k_source"] == "ML-Ensemble"].sort_values("dram_fom", ascending=False)
    for _, r in ml_sub.iterrows():
        if len(rows) >= 4 + n_candidates:
            break
        fam = r["chem_family"]
        if fam_count.get(fam, 0) >= 3:
            continue
        if r["jid"] in chosen_jids:
            continue
        d = r.to_dict()
        d["panel_role"] = "Novel ML-Discovered"
        chosen_jids.add(d["jid"])
        fam_count[fam] = fam_count.get(fam, 0) + 1
        rows.append(d)

    return pd.DataFrame(rows)


def run_mlff_validation(n_candidates: int = 16) -> None:
    print("[Stage 4] Loading screened candidates and structure lookup ...")
    screened = pd.read_parquet(DATA_PROCESSED / "dram_screened_all.parquet")
    with open(DATA_PROCESSED / "structures_lookup.json") as f:
        structures = json.load(f)

    panel = select_validation_panel(screened, structures, n_candidates=n_candidates)
    print(f"[Stage 4] Selected {len(panel)} structures for CHGNet MLFF relaxation + bulk modulus + Gamma phonons:")
    print(panel[["panel_role", "jid", "reduced_formula", "chem_family", "nat", "k_static_used", "k_source", "eg_used", "eot_min_rt_nm"]].to_string(index=False))

    print("\n[Stage 4] Loading pretrained CHGNet universal MLFF (CPU) ...")
    chgnet = CHGNet.load()
    calc = CHGNetCalculator(model=chgnet, use_device="cpu")

    results = []
    for i, row in panel.iterrows():
        jid = row["jid"]
        rf = row["reduced_formula"]
        print(f"  [{i+1}/{len(panel)}] Validating {jid} ({rf}, {row['panel_role']}, nat={row['nat']}) ...", flush=True)
        try:
            mlff_res = validate_one_structure(calc, jid, structures[jid])
            merged = {
                "panel_role": row["panel_role"],
                "jid": jid,
                "reduced_formula": rf,
                "chem_family": row["chem_family"],
                "spg_symbol": row["spg_symbol"],
                "k_static_used": float(row["k_static_used"]),
                "k_source": row["k_source"],
                "eps_inf_used": float(row["eps_inf_used"]),
                "eg_used": float(row["eg_used"]),
                "eg_source": row["eg_source"],
                "ehull": float(row["ehull"]),
                "dft_bulk_k_gpa": float(row["bulk_modulus_kv"]) if pd.notna(row["bulk_modulus_kv"]) else float("nan"),
                "dft_min_ir_cm1": float(row["min_ir_mode"]) if pd.notna(row["min_ir_mode"]) else float("nan"),
                "best_electrode": row["best_electrode"],
                "phi_barrier_ev": float(row["phi_barrier_ev"]),
                "eot_min_rt_nm": float(row["eot_min_rt_nm"]),
                "eot_min_85c_nm": float(row["eot_min_85c_nm"]),
                "dram_fom": float(row["dram_fom"]),
                **mlff_res,
            }
            print(
                f"     -> ΔE={mlff_res['delta_e_mev_atom']:+.1f} meV/at, "
                f"ΔV={mlff_res['vol_strain_pct']:+.2f}%, "
                f"Fmax={mlff_res['f_relaxed_max_ev_a']:.4f} eV/Å, "
                f"K0={mlff_res['mlff_bulk_k_gpa']:.1f} GPa (DFT: {merged['dft_bulk_k_gpa']:.1f}), "
                f"minOpt={mlff_res['min_optical_freq_cm1']:.1f} cm⁻¹ [{mlff_res['phonon_status']}] ({mlff_res['elapsed_s']}s)",
                flush=True,
            )
            results.append(merged)
        except Exception as e:
            print(f"     -> FAILED on {jid} ({rf}): {e}", flush=True)

    df_out = pd.DataFrame(results)
    df_out.drop(columns=["optical_freqs_cm1"], errors="ignore").to_csv(OUTPUTS_DIR / "mlff_validation_results.csv", index=False)
    with open(OUTPUTS_DIR / "mlff_validation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Stage 4] Completed MLFF validation for {len(df_out)}/{len(panel)} structures.")
    cols = ["panel_role", "reduced_formula", "k_static_used", "eg_used", "eot_min_rt_nm", "vol_strain_pct", "mlff_bulk_k_gpa", "dft_bulk_k_gpa", "min_optical_freq_cm1", "phonon_status"]
    print(df_out[cols].to_string(index=False))


if __name__ == "__main__":
    run_mlff_validation(n_candidates=16)
