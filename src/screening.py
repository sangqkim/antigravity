"""Stage 3: High-throughput DRAM MIM ultra-high-k screening + combinatorial doping exploration."""

from __future__ import annotations

import json
import math
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Composition

from src.config import (
    ALD_MATURE_CATIONS,
    BENCHMARK_MATERIALS,
    DATA_PROCESSED,
    DRAM_SPECS,
    HYGROSCOPIC_RISK,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from src.featurizer import featurize_composition
from src.physics_models import (
    compute_dram_fom,
    compute_eot_nm,
    compute_min_eot_at_leakage,
    estimate_band_alignment,
    evaluate_stack_matrix,
)
from src.train_models import predict_with_bundle


def _ald_readiness_score(elements_str: str) -> float:
    els = [e for e in str(elements_str).split(",") if e not in {"O", "N", "F", "S", "Se", "Te"}]
    if not els:
        return 0.0
    mature = sum(1 for e in els if e in ALD_MATURE_CATIONS)
    return float(mature / len(els))


def _chemical_family(elements_str: str, mat_class: str) -> str:
    els = set(str(elements_str).split(","))
    if mat_class == "oxynitride":
        return "Oxynitride"
    if mat_class == "oxyfluoride":
        return "Oxyfluoride"
    if mat_class == "nitride":
        return "Nitride"
    if mat_class == "fluoride":
        return "Fluoride"
    if "Ti" in els and (els & {"Ba", "Sr", "Ca"}):
        return "Titanate (AE)"
    if "Ti" in els and (els & {"La", "Y", "Gd", "Nd", "Sm", "Ce", "Sc"}):
        return "Titanate (RE)"
    if "Ti" in els:
        return "Ti-Oxide"
    if "Ta" in els or "Nb" in els:
        return "Ta/Nb-Oxide"
    if "Zr" in els or "Hf" in els:
        return "Zr/Hf-Oxide"
    if "Bi" in els or "Sb" in els:
        return "Bi/Sb-Oxide"
    if "W" in els or "Mo" in els:
        return "W/Mo-Oxide"
    if "Sn" in els or "Zn" in els or "In" in els or "Ga" in els:
        return "p/d10-Oxide"
    if els & {"La", "Y", "Gd", "Lu", "Er", "Yb", "Dy", "Sc", "Ce", "Nd", "Sm"}:
        return "RE-Oxide"
    return "Other-Oxide"


def screen_jarvis_candidates() -> pd.DataFrame:
    print("[Stage 3] Loading curated JARVIS-DFT dataset and trained ML bundles ...")
    df = pd.read_parquet(DATA_PROCESSED / "jarvis_curated.parquet")
    feat = pd.read_parquet(DATA_PROCESSED / "features.parquet")

    b_ion_dft = joblib.load(MODELS_DIR / "eps_ion_dft.joblib")
    b_tot_dft = joblib.load(MODELS_DIR / "eps_total_dft.joblib")
    b_gap_dft = joblib.load(MODELS_DIR / "eg_mbj_dft.joblib")
    b_elec_comp = joblib.load(MODELS_DIR / "eps_elec_comp.joblib")

    dft_aux = pd.DataFrame({
        "dft_eg_opt": df["eg_opt"].fillna(0.0),
        "dft_eps_opt": np.log10(np.clip(df["eps_opt"].fillna(1.0), 1.0, 1e4)),
        "dft_eform": df["formation_energy_peratom"].fillna(0.0),
        "dft_ehull": df["ehull"].fillna(0.0),
        "dft_bulk_k": df["bulk_modulus_kv"].fillna(df["bulk_modulus_kv"].median()),
        "dft_shear_g": df["shear_modulus_gv"].fillna(df["shear_modulus_gv"].median()),
        "dft_has_bulk": df["bulk_modulus_kv"].notna().astype(float),
        "dft_min_ir": df["min_ir_mode"].fillna(0.0),
        "dft_has_ir": df["min_ir_mode"].notna().astype(float),
        "dft_magmom": np.abs(df["magmom"].fillna(0.0)),
    }, index=df.index)
    feat_dft = pd.concat([feat, dft_aux], axis=1)
    feat_gap = pd.concat([feat, dft_aux.drop(columns=["dft_min_ir", "dft_has_ir"])], axis=1)

    # Filter to candidate dielectric families (oxides, oxynitrides, oxyfluorides, nitrides, fluorides)
    # and insulators/wide-gap semiconductors (eg_opt >= 0.4 eV to skip clear metals fast)
    cand_mask = (
        df["mat_class"].isin({"oxide", "oxynitride", "oxyfluoride", "nitride", "fluoride"})
        & (df["eg_opt"] >= 0.4)
        & (df["ehull"] <= 0.18)
    )
    dfc = df.loc[cand_mask].copy().reset_index(drop=True)
    Xc = feat_dft.loc[cand_mask].reset_index(drop=True)
    Xg = feat_gap.loc[cand_mask].reset_index(drop=True)
    Xpure = feat.loc[cand_mask].reset_index(drop=True)
    print(f"[Stage 3] Pre-filtered insulating candidate crystals (Eg_opt>=0.4, Ehull<=0.18): {len(dfc):,}")

    # Batch ML predictions
    print("[Stage 3] Running ensemble predictions (eps_ion, eps_total, eg_mbj, eps_elec) ...")
    pred_ion, std_ion_log = predict_with_bundle(b_ion_dft, Xc)
    pred_tot, std_tot_log = predict_with_bundle(b_tot_dft, Xc)
    pred_gap, std_gap = predict_with_bundle(b_gap_dft, Xg)
    pred_elec_comp, _ = predict_with_bundle(b_elec_comp, Xpure)

    dfc["ml_eps_ion"] = pred_ion
    dfc["ml_eps_ion_std_log"] = std_ion_log
    dfc["ml_eps_total_direct"] = pred_tot
    dfc["ml_eps_total_std_log"] = std_tot_log
    dfc["ml_eg_mbj"] = np.clip(pred_gap, 0.0, 14.0)
    dfc["ml_eg_std"] = std_gap

    # Resolve best electronic dielectric eps_inf (mBJ > OptB88 > DFPT_elec > ML_elec)
    eps_inf = np.where(
        dfc["eps_mbj"].notna() & (dfc["eps_mbj"] > 1.0) & (dfc["eps_mbj"] < 40.0),
        dfc["eps_mbj"],
        np.where(
            dfc["eps_opt"].notna() & (dfc["eps_opt"] > 1.0) & (dfc["eps_opt"] < 40.0),
            dfc["eps_opt"],
            np.where(
                dfc["dfpt_elec"].notna() & (dfc["dfpt_elec"] > 1.0) & (dfc["dfpt_elec"] < 40.0),
                dfc["dfpt_elec"],
                np.clip(pred_elec_comp, 1.5, 20.0),
            ),
        ),
    )
    dfc["eps_inf_used"] = eps_inf

    # Resolve best static dielectric constant k_static
    has_dfpt_clean = dfc["dfpt_total"].notna() & (dfc["dfpt_total"] > 1.0) & (dfc["dfpt_total"] <= 500.0)
    k_ml_additive = dfc["eps_inf_used"] + dfc["ml_eps_ion"]
    k_ml_blend = 0.60 * k_ml_additive + 0.40 * dfc["ml_eps_total_direct"]

    dfc["k_static_ml"] = k_ml_blend
    dfc["k_static_used"] = np.where(has_dfpt_clean, dfc["dfpt_total"], k_ml_blend)
    dfc["k_source"] = np.where(has_dfpt_clean, "DFPT", "ML-Ensemble")
    dfc["k_uncert_log10"] = np.where(has_dfpt_clean, 0.0, 0.5 * (std_ion_log + std_tot_log))

    # Resolve best band gap (HSE > mBJ > ML-mBJ)
    has_hse = dfc["eg_hse"].notna() & (dfc["eg_hse"] > 0.1)
    has_mbj = dfc["eg_mbj"].notna() & (dfc["eg_mbj"] > 0.1)
    dfc["eg_used"] = np.where(has_hse, dfc["eg_hse"], np.where(has_mbj, dfc["eg_mbj"], dfc["ml_eg_mbj"]))
    dfc["eg_source"] = np.where(has_hse, "HSE", np.where(has_mbj, "mBJ", "ML-mBJ"))

    # Effective mass for tunneling (use DFT avg_elec_mass if reasonable, else 0.5)
    m_eff = np.where(
        dfc["avg_elec_mass"].notna() & (dfc["avg_elec_mass"] >= 0.15) & (dfc["avg_elec_mass"] <= 3.0),
        dfc["avg_elec_mass"],
        0.5,
    )
    dfc["m_eff_used"] = m_eff

    # Isotropy from optical tensor (fallback 0.85 for cubic, 0.70 otherwise)
    iso = np.where(
        dfc["eps_mbj_iso"].notna(),
        dfc["eps_mbj_iso"],
        np.where(dfc["eps_opt_iso"].notna(), dfc["eps_opt_iso"], np.where(dfc["spg_number"] >= 195, 1.0, 0.75)),
    )
    dfc["isotropy"] = np.clip(iso, 0.1, 1.0)
    dfc["ald_score"] = dfc["elements"].map(_ald_readiness_score)
    dfc["chem_family"] = [
        _chemical_family(el, mc) for el, mc in zip(dfc["elements"], dfc["mat_class"])
    ]
    dfc["magmom_per_atom"] = np.abs(dfc["magmom"].fillna(0.0)) / np.maximum(dfc["nat"], 1.0)

    # Evaluate DRAM stack physics (electrode matrix, Schottky/FN/DT leakage, EOT_min, redox margin)
    # Run detailed electrode evaluation for all candidates with k >= 18 and Eg >= 1.8 (fast & covers all relevant)
    eval_mask = (dfc["k_static_used"] >= 18.0) & (dfc["eg_used"] >= 1.8)
    print(f"[Stage 3] Running DRAM MIM stack physics (5 electrodes) on {eval_mask.sum():,} candidates ...")

    dfe = dfc.loc[eval_mask].copy().reset_index(drop=True)
    best_elecs, eot_min_rt, eot_min_85c, t_min_rt, phi_b_best, j_6nm_best, mech_best, redox_best = [], [], [], [], [], [], [], []
    eot_tin, eot_ru, eot_ruo2 = [], [], []
    eot_6nm = []

    for row in dfe.itertuples(index=False):
        eform = row.formation_energy_peratom if pd.notna(row.formation_energy_peratom) else -2.0
        res = evaluate_stack_matrix(
            formula=row.reduced_formula,
            k_static=float(row.k_static_used),
            eps_inf=float(row.eps_inf_used),
            eg_ev=float(row.eg_used),
            m_eff_ratio=float(row.m_eff_used),
            formation_energy_per_atom=float(eform),
        )
        be = res["best_electrode"]
        ed = res["electrodes"][be]
        best_elecs.append(be)
        eot_min_rt.append(ed["eot_min_rt_nm"])
        eot_min_85c.append(ed["eot_min_85c_nm"])
        t_min_rt.append(ed["t_min_rt_nm"])
        phi_b_best.append(ed["phi_barrier_ev"])
        j_6nm_best.append(ed["j_6nm_rt_a_cm2"])
        mech_best.append(ed["mech_rt"])
        redox_best.append(ed["redox_margin_ev_per_o"])
        eot_tin.append(res["electrodes"]["TiN"]["eot_min_rt_nm"])
        eot_ru.append(res["electrodes"]["Ru"]["eot_min_rt_nm"])
        eot_ruo2.append(res["electrodes"]["RuO2"]["eot_min_rt_nm"])
        eot_6nm.append(compute_eot_nm(float(row.k_static_used), DRAM_SPECS["t_phys_ref_nm"]))

    dfe["best_electrode"] = best_elecs
    dfe["eot_min_rt_nm"] = eot_min_rt
    dfe["eot_min_85c_nm"] = eot_min_85c
    dfe["t_min_rt_nm"] = t_min_rt
    dfe["phi_barrier_ev"] = phi_b_best
    dfe["j_6nm_rt_a_cm2"] = j_6nm_best
    dfe["leakage_mech"] = mech_best
    dfe["redox_margin_ev_per_o"] = redox_best
    dfe["eot_tin_nm"] = eot_tin
    dfe["eot_ru_nm"] = eot_ru
    dfe["eot_ruo2_nm"] = eot_ruo2
    dfe["eot_at_6nm_nm"] = eot_6nm

    # Fab penalties
    fab_pen = (
        dfe["has_toxic"].astype(float) * 35.0
        + dfe["has_mobile_ion"].astype(float) * 18.0
        + dfe["has_precious"].astype(float) * 10.0
        + (dfe["magmom_per_atom"] > 0.15).astype(float) * 12.0
    )
    dfe["fab_penalty"] = fab_pen

    dfe["dram_fom"] = [
        compute_dram_fom(
            k_static=float(k),
            eg_ev=float(eg),
            ehull_ev=float(eh) if pd.notna(eh) else 0.1,
            eot_min_nm=float(eot),
            isotropy=float(iso_v),
            fab_penalty=float(fp),
            ald_bonus=float(ald),
        )
        for k, eg, eh, eot, iso_v, fp, ald in zip(
            dfe["k_static_used"], dfe["eg_used"], dfe["ehull"],
            dfe["eot_min_rt_nm"], dfe["isotropy"], dfe["fab_penalty"], dfe["ald_score"]
        )
    ]

    # Mark strict CMOS/DRAM-fab-clean Tier-A candidates
    dfe["is_fab_clean"] = (
        (~dfe["has_toxic"])
        & (~dfe["has_mobile_ion"])
        & (~dfe["has_precious"])
        & (dfe["magmom_per_atom"] <= 0.15)
    )
    dfe["is_tier_a"] = (
        dfe["is_fab_clean"]
        & (dfe["k_static_used"] >= 35.0)
        & (dfe["eg_used"] >= 2.5)
        & (dfe["ehull"] <= 0.10)
        & (dfe["eot_min_rt_nm"] <= 1.2)
    )
    dfe["is_ultra_high_k"] = dfe["is_tier_a"] & (dfe["k_static_used"] >= 50.0) & (dfe["eot_min_rt_nm"] <= 0.65)
    dfe["has_hygroscopic_el"] = dfe["elements"].map(
        lambda s: len(set(s.split(",")) & HYGROSCOPIC_RISK) > 0
    )

    dfe = dfe.sort_values("dram_fom", ascending=False).reset_index(drop=True)
    dfe.to_parquet(DATA_PROCESSED / "dram_screened_all.parquet", index=False)

    # Deduplicate by reduced_formula (keep highest-FOM polymorph) for clean shortlist
    clean_df = dfe[dfe["is_tier_a"]].drop_duplicates(subset=["reduced_formula"]).reset_index(drop=True)
    clean_df.to_csv(OUTPUTS_DIR / "dram_tier_a_candidates.csv", index=False)

    print(f"[Stage 3] Total evaluated (k>=18, Eg>=1.8): {len(dfe):,}")
    print(f"[Stage 3] Tier-A fab-clean (k>=35, Eg>=2.5, Ehull<=0.10, EOT<=1.2nm): {len(clean_df):,} unique formulas")
    print(f"[Stage 3] Ultra-high-k Tier-A (k>=50, EOT<=0.65nm): {clean_df['is_ultra_high_k'].sum():,} unique formulas")
    print("\n[Stage 3] === TOP 20 FAB-CLEAN DRAM MIM ULTRA-HIGH-K CANDIDATES ===")
    show_cols = [
        "jid", "reduced_formula", "chem_family", "spg_symbol",
        "k_static_used", "k_source", "eg_used", "eg_source",
        "ehull", "best_electrode", "eot_min_rt_nm", "eot_min_85c_nm", "dram_fom"
    ]
    print(clean_df[show_cols].head(20).to_string(index=False))

    # Also print top DFPT-verified fab-clean candidates separately!
    dfpt_clean = clean_df[clean_df["k_source"] == "DFPT"].reset_index(drop=True)
    dfpt_clean.to_csv(OUTPUTS_DIR / "dram_dfpt_verified_candidates.csv", index=False)
    print(f"\n[Stage 3] === TOP 15 DFPT-VERIFIED FAB-CLEAN CANDIDATES (total={len(dfpt_clean)}) ===")
    print(dfpt_clean[show_cols].head(15).to_string(index=False))

    # Also evaluate reference experimental benchmarks under exact same leakage physics
    bench_rows = []
    for b in BENCHMARK_MATERIALS:
        res = evaluate_stack_matrix(b["formula"], b["k_exp"], b["eps_inf_exp"], b["eg_exp"])
        be = res["best_electrode"]
        ed = res["electrodes"][be]
        bench_rows.append({
            "formula": b["formula"],
            "label": b["label"],
            "k_exp": b["k_exp"],
            "eps_inf_exp": b["eps_inf_exp"],
            "eg_exp": b["eg_exp"],
            "best_electrode": be,
            "phi_barrier_ev": ed["phi_barrier_ev"],
            "eot_min_rt_nm": ed["eot_min_rt_nm"],
            "eot_min_85c_nm": ed["eot_min_85c_nm"],
            "eot_tin_nm": res["electrodes"]["TiN"]["eot_min_rt_nm"],
            "eot_ru_nm": res["electrodes"]["Ru"]["eot_min_rt_nm"],
            "eot_ruo2_nm": res["electrodes"]["RuO2"]["eot_min_rt_nm"],
            "notes": b["notes"],
        })
    pd.DataFrame(bench_rows).to_csv(OUTPUTS_DIR / "benchmark_reference_stacks.csv", index=False)
    print("\n[Stage 3] === REFERENCE BENCHMARK MIM STACKS (Physics Leakage Model) ===")
    print(pd.DataFrame(bench_rows)[["label", "k_exp", "eg_exp", "best_electrode", "phi_barrier_ev", "eot_min_rt_nm", "eot_min_85c_nm"]].to_string(index=False))

    return dfe


def explore_doped_solid_solutions(screened_df: pd.DataFrame) -> pd.DataFrame:
    """Inverse-design combinatorial doping sweep around top parent hosts using pure comp+geom ML models."""
    print("\n[Stage 3B] Exploring doped / solid-solution next-gen high-k compositions ...")
    b_ion_comp = joblib.load(MODELS_DIR / "eps_ion_comp.joblib")
    b_elec_comp = joblib.load(MODELS_DIR / "eps_elec_comp.joblib")
    b_gap_comp = joblib.load(MODELS_DIR / "eg_mbj_comp.joblib")

    # Select canonical parent hosts + top novel discovered hosts
    # Map host -> typical crystal geometry descriptor defaults (cubic/tetragonal high-k)
    hosts = [
        {"name": "TiO2", "comp": {"Ti": 1.0, "O": 2.0}, "spg": 136, "vol": 10.4, "dens": 4.23, "k_ref": 105.0, "eg_ref": 3.05, "site": "Ti", "ox_map": {"Mg": 2, "Al": 3, "Zr": 4, "Hf": 4, "Nb": 5, "Ta": 5, "Sc": 3, "Y": 3, "La": 3, "Ga": 3, "Sn": 4, "Ge": 4, "Si": 4, "Ca": 2, "Sr": 2, "Zn": 2}},
        {"name": "SrTiO3", "comp": {"Sr": 1.0, "Ti": 1.0, "O": 3.0}, "spg": 221, "vol": 11.9, "dens": 5.12, "k_ref": 95.0, "eg_ref": 3.25, "site": "Ti", "ox_map": {"Zr": 4, "Hf": 4, "Nb": 5, "Ta": 5, "Al": 3, "Mg": 2, "Sn": 4, "Sc": 3, "Y": 3, "Ga": 3}},
        {"name": "SrTiO3(A)", "comp": {"Sr": 1.0, "Ti": 1.0, "O": 3.0}, "spg": 221, "vol": 11.9, "dens": 5.12, "k_ref": 95.0, "eg_ref": 3.25, "site": "Sr", "ox_map": {"Ba": 2, "Ca": 2, "La": 3, "Y": 3, "Gd": 3, "Nd": 3, "Bi": 3}},
        {"name": "ZrO2", "comp": {"Zr": 1.0, "O": 2.0}, "spg": 137, "vol": 11.1, "dens": 6.10, "k_ref": 38.0, "eg_ref": 5.40, "site": "Zr", "ox_map": {"Ti": 4, "Hf": 4, "Y": 3, "La": 3, "Al": 3, "Gd": 3, "Sc": 3, "Nb": 5, "Ta": 5, "Sr": 2, "Ba": 2, "Ca": 2, "Ce": 4, "Si": 4}},
        {"name": "HfO2", "comp": {"Hf": 1.0, "O": 2.0}, "spg": 137, "vol": 11.0, "dens": 9.68, "k_ref": 28.0, "eg_ref": 5.60, "site": "Hf", "ox_map": {"Zr": 4, "Ti": 4, "Y": 3, "La": 3, "Al": 3, "Gd": 3, "Sc": 3, "Sr": 2, "Ba": 2, "Si": 4, "Ta": 5, "Nb": 5}},
        {"name": "CaTiO3", "comp": {"Ca": 1.0, "Ti": 1.0, "O": 3.0}, "spg": 62, "vol": 11.2, "dens": 4.04, "k_ref": 120.0, "eg_ref": 3.50, "site": "Ti", "ox_map": {"Zr": 4, "Hf": 4, "Nb": 5, "Ta": 5, "Al": 3, "Mg": 2, "Sn": 4, "Sc": 3}},
        {"name": "Ta2O5", "comp": {"Ta": 2.0, "O": 5.0}, "spg": 141, "vol": 12.6, "dens": 8.20, "k_ref": 26.0, "eg_ref": 4.40, "site": "Ta", "ox_map": {"Ti": 4, "Nb": 5, "Zr": 4, "Hf": 4, "Al": 3, "Y": 3, "La": 3, "W": 6, "Si": 4}},
    ]
    # Also add oxynitride / oxyfluoride partial substitution on TiO2, SrTiO3, ZrO2, Ta2O5
    anion_swaps = [
        ("TiO2", {"Ti": 1.0, "O": 2.0}, 136, 10.4, 4.23, 105.0, 3.05),
        ("SrTiO3", {"Sr": 1.0, "Ti": 1.0, "O": 3.0}, 221, 11.9, 5.12, 95.0, 3.25),
        ("ZrO2", {"Zr": 1.0, "O": 2.0}, 137, 11.1, 6.10, 38.0, 5.40),
        ("Ta2O5", {"Ta": 2.0, "O": 5.0}, 141, 12.6, 8.20, 26.0, 4.40),
    ]

    dope_levels = [0.03, 0.06, 0.10, 0.15, 0.25, 0.35, 0.50]
    records = []

    def _geom_row(spg, vol, dens, n_at=10.0):
        return {
            "spg_number": float(spg),
            "is_cubic": 1.0 if 195 <= spg <= 230 else 0.0,
            "is_tetragonal": 1.0 if 75 <= spg <= 142 else 0.0,
            "is_hex_trig": 1.0 if 143 <= spg <= 194 else 0.0,
            "is_orthorhombic": 1.0 if 16 <= spg <= 74 else 0.0,
            "is_low_sym": 1.0 if spg <= 15 else 0.0,
            "density": float(dens),
            "vol_per_atom": float(vol),
            "n_atoms_cell": float(n_at),
            "packing_density": 0.65,
            "lat_a": 4.2, "lat_b": 4.2, "lat_c": 4.5, "lat_aniso": 1.07,
            "angle_mean": 90.0, "angle_dev": 0.0,
            "atom_mass_density_proxy": float(dens / max(vol, 1.0)),
        }

    # First evaluate undoped baselines with comp model for delta-learning (reduces systematic bias!)
    for h in hosts:
        base_f = Composition(h["comp"]).formula
        base_feat = {**featurize_composition(base_f), **_geom_row(h["spg"], h["vol"], h["dens"])}
        X_base = pd.DataFrame([base_feat])
        ion_b, _ = predict_with_bundle(b_ion_comp, X_base)
        el_b, _ = predict_with_bundle(b_elec_comp, X_base)
        eg_b, _ = predict_with_bundle(b_gap_comp, X_base)
        h["_base_k_ml"] = float(ion_b[0] + el_b[0])
        h["_base_el_ml"] = float(el_b[0])
        h["_base_eg_ml"] = float(eg_b[0])

    for h in hosts:
        site = h["site"]
        for dop, ox in h["ox_map"].items():
            for x in dope_levels:
                comp_d = dict(h["comp"])
                comp_d[site] = comp_d[site] * (1.0 - x)
                comp_d[dop] = comp_d.get(dop, 0.0) + h["comp"][site] * x
                # Maintain nominal charge balance via oxygen tweak (bounded)
                host_ox = {"Ti": 4, "Zr": 4, "Hf": 4, "Sr": 2, "Ca": 2, "Ta": 5}[site]
                delta_o = 0.5 * (ox - host_ox) * h["comp"][site] * x
                comp_d["O"] = max(0.5, comp_d["O"] + delta_o)
                c = Composition({k: v for k, v in comp_d.items() if v > 1e-4})
                formula_str = f"{h['name'].split('(')[0]}:{dop}({int(round(x*100))}%)"
                records.append({
                    "label": formula_str,
                    "host": h["name"].split("(")[0],
                    "site": site,
                    "dopant": dop,
                    "x_frac": x,
                    "formula": c.reduced_formula,
                    "k_host_ref": h["k_ref"],
                    "eg_host_ref": h["eg_ref"],
                    "base_k_ml": h["_base_k_ml"],
                    "base_el_ml": h["_base_el_ml"],
                    "base_eg_ml": h["_base_eg_ml"],
                    "_feat": {**featurize_composition(c.reduced_formula), **_geom_row(h["spg"], h["vol"], h["dens"])},
                })

    # Anion substitutions (N, F)
    for name, cdict, spg, vol, dens, k_ref, eg_ref in anion_swaps:
        base_f = Composition(cdict).formula
        Xb = pd.DataFrame([{**featurize_composition(base_f), **_geom_row(spg, vol, dens)}])
        bi, _ = predict_with_bundle(b_ion_comp, Xb)
        be, _ = predict_with_bundle(b_elec_comp, Xb)
        bg, _ = predict_with_bundle(b_gap_comp, Xb)
        for an in ["F", "N"]:
            for x in [0.03, 0.06, 0.10, 0.15]:
                cd = dict(cdict)
                cd[an] = cd["O"] * x
                cd["O"] = cd["O"] * (1.0 - x)
                c = Composition(cd)
                records.append({
                    "label": f"{name}:{an}({int(round(x*100))}%)",
                    "host": name,
                    "site": "O",
                    "dopant": an,
                    "x_frac": x,
                    "formula": c.reduced_formula,
                    "k_host_ref": k_ref,
                    "eg_host_ref": eg_ref,
                    "base_k_ml": float(bi[0] + be[0]),
                    "base_el_ml": float(be[0]),
                    "base_eg_ml": float(bg[0]),
                    "_feat": {**featurize_composition(c.reduced_formula), **_geom_row(spg, vol, dens)},
                })

    X_dop = pd.DataFrame([r["_feat"] for r in records])
    ion_d, std_ion = predict_with_bundle(b_ion_comp, X_dop)
    el_d, _ = predict_with_bundle(b_elec_comp, X_dop)
    eg_d, std_eg = predict_with_bundle(b_gap_comp, X_dop)

    dfd = pd.DataFrame([{k: v for k, v in r.items() if k != "_feat"} for r in records])
    dfd["ml_k_raw"] = ion_d + el_d
    dfd["ml_eps_inf"] = np.clip(el_d, 1.5, 20.0)
    dfd["ml_eg_raw"] = np.clip(eg_d, 0.0, 14.0)
    dfd["ml_k_std_log"] = std_ion

    # Delta-calibrated estimates anchored to experimental parent host values (prevents composition-model offset)
    dfd["delta_k_ratio"] = np.clip(dfd["ml_k_raw"] / np.maximum(dfd["base_k_ml"], 1.0), 0.3, 3.0)
    dfd["k_est_delta"] = np.clip(dfd["k_host_ref"] * dfd["delta_k_ratio"], 5.0, 220.0)
    dfd["delta_eg_ev"] = dfd["ml_eg_raw"] - dfd["base_eg_ml"]
    dfd["eg_est_delta"] = np.clip(dfd["eg_host_ref"] + dfd["delta_eg_ev"], 1.0, 9.5)

    # Evaluate best-electrode EOT_min for doped vs parent
    parent_eots = {}
    for _, r in dfd[["host", "k_host_ref", "eg_host_ref"]].drop_duplicates().iterrows():
        pm = evaluate_stack_matrix(r["host"], float(r["k_host_ref"]), 5.2, float(r["eg_host_ref"]))
        parent_eots[r["host"]] = pm["best_eot_min_rt_nm"]

    eots, elecs, phis, deots = [], [], [], []
    for r in dfd.itertuples(index=False):
        sm = evaluate_stack_matrix(r.formula, float(r.k_est_delta), float(r.ml_eps_inf), float(r.eg_est_delta))
        be = sm["best_electrode"]
        eot_val = sm["electrodes"][be]["eot_min_rt_nm"]
        eots.append(eot_val)
        elecs.append(be)
        phis.append(sm["electrodes"][be]["phi_barrier_ev"])
        deots.append(eot_val - parent_eots[r.host])

    dfd["best_electrode"] = elecs
    dfd["phi_barrier_ev"] = phis
    dfd["eot_min_rt_nm"] = eots
    dfd["delta_eot_vs_host_nm"] = deots
    dfd["doping_fom"] = [
        compute_dram_fom(float(k), float(eg), 0.03, float(eot), 0.85, 0.0, 0.9)
        for k, eg, eot in zip(dfd["k_est_delta"], dfd["eg_est_delta"], dfd["eot_min_rt_nm"])
    ]
    dfd = dfd.sort_values(["delta_eot_vs_host_nm", "doping_fom"], ascending=[True, False]).reset_index(drop=True)
    dfd.to_csv(OUTPUTS_DIR / "doped_solid_solutions.csv", index=False)

    print(f"[Stage 3B] Enumerated & scored {len(dfd):,} doped solid-solution compositions")
    print("[Stage 3B] === TOP 15 DOPING RECIPES (LARGEST PREDICTED EOT IMPROVEMENT vs HOST) ===")
    cols = ["label", "host", "k_est_delta", "eg_est_delta", "delta_eg_ev", "best_electrode", "eot_min_rt_nm", "delta_eot_vs_host_nm"]
    print(dfd[cols].head(15).to_string(index=False))
    return dfd


def run_screening() -> None:
    screened = screen_jarvis_candidates()
    explore_doped_solid_solutions(screened)


if __name__ == "__main__":
    run_screening()
