"""Stage 1: Ingest and curate public JARVIS-DFT 3D (2025) and Matbench dielectric datasets."""

from __future__ import annotations

import gzip
import json
import math
import zipfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pymatgen.core import Composition

from src.config import (
    DATA_PROCESSED,
    JARVIS_2022_ZIP,
    JARVIS_ZIP,
    MATBENCH_DIELEC_GZ,
    MOBILE_ION_RISK,
    NOBLE_GASES,
    PRECIOUS_SCARCE,
    TOXIC_RADIOACTIVE,
)
from src.featurizer import extract_structure_geometry_features, featurize_composition


def _is_valid_num(v) -> bool:
    if v in (None, "na", "", "None", []):
        return False
    try:
        fv = float(v)
        return math.isfinite(fv)
    except (TypeError, ValueError):
        return False


def _mean_positive(vals: List) -> float:
    good = [float(x) for x in vals if _is_valid_num(x) and float(x) > 0.0]
    return float(np.mean(good)) if good else float("nan")


def _isotropy_ratio(vals: List) -> float:
    good = [float(x) for x in vals if _is_valid_num(x) and float(x) > 0.0]
    if len(good) < 2:
        return 1.0
    return float(min(good) / max(good))


def _check_fab_flags(elements: List[str]) -> Dict[str, object]:
    el_set = set(elements)
    toxic = sorted(el_set & TOXIC_RADIOACTIVE)
    noble = sorted(el_set & NOBLE_GASES)
    mobile = sorted(el_set & MOBILE_ION_RISK)
    precious = sorted(el_set & PRECIOUS_SCARCE)
    return {
        "has_toxic": len(toxic) > 0 or len(noble) > 0,
        "has_mobile_ion": len(mobile) > 0,
        "has_precious": len(precious) > 0,
        "flag_details": ",".join(toxic + mobile + precious),
    }


def _infer_non_oxide_anion(el_set: set) -> str:
    if "O" in el_set and "N" in el_set:
        return "oxynitride"
    if "O" in el_set and "F" in el_set:
        return "oxyfluoride"
    if "O" in el_set and ("S" in el_set or "Se" in el_set or "Te" in el_set):
        return "oxychalcogenide"
    if "O" in el_set:
        return "oxide"
    if "N" in el_set:
        return "nitride"
    if "F" in el_set:
        return "fluoride"
    return "other"


def load_and_curate_jarvis() -> tuple[pd.DataFrame, Dict[str, dict]]:
    """Parse JARVIS-DFT 3D 2025 dataset into clean tabular metadata + structure lookup."""
    print(f"[Stage 1] Loading {JARVIS_ZIP.name} ...")
    with zipfile.ZipFile(JARVIS_ZIP) as zf:
        inner = zf.namelist()[0]
        with zf.open(inner) as f:
            raw = json.load(f)

    # Verified ehull map from JARVIS-DFT 12-12-2022 (the 2025 snapshot has a systematic O/Ta ref offset bug in ehull!)
    ehull_2022: Dict[str, float] = {}
    if JARVIS_2022_ZIP.exists():
        print(f"[Stage 1] Loading verified ehull references from {JARVIS_2022_ZIP.name} ...")
        with zipfile.ZipFile(JARVIS_2022_ZIP) as zf22:
            with zf22.open(zf22.namelist()[0]) as f22:
                raw22 = json.load(f22)
        for r22 in raw22:
            if _is_valid_num(r22.get("ehull")):
                ehull_2022[r22["jid"]] = float(r22["ehull"])
        print(f"[Stage 1] Loaded {len(ehull_2022):,} verified 2022 ehull entries")

    print(f"[Stage 1] Raw JARVIS-DFT 3D entries: {len(raw):,}")
    rows = []
    structures: Dict[str, dict] = {}
    dfpt_artifacts_dropped = 0

    for rec in raw:
        jid = rec.get("jid", "")
        formula = rec.get("formula", "")
        atoms = rec.get("atoms", {})
        elements = atoms.get("elements", [])
        if not jid or not formula or not elements:
            continue

        el_set = set(elements)
        # Keep DFPT-labeled materials of ALL chemistries (for broader ML training)
        # AND ALL oxides / oxynitrides / oxyfluorides / nitrides / fluorides for screening!
        has_dfpt = _is_valid_num(rec.get("dfpt_piezo_max_dielectric")) and float(rec["dfpt_piezo_max_dielectric"]) > 0
        mat_class = _infer_non_oxide_anion(el_set)
        is_candidate_family = mat_class in {"oxide", "oxynitride", "oxyfluoride", "oxychalcogenide", "nitride", "fluoride"}
        if not has_dfpt and not is_candidate_family:
            continue

        try:
            comp = Composition(formula)
            reduced_formula = comp.reduced_formula
        except Exception:
            continue

        eps_opt_vals = [rec.get("epsx"), rec.get("epsy"), rec.get("epsz")]
        eps_mbj_vals = [rec.get("mepsx"), rec.get("mepsy"), rec.get("mepsz")]
        eps_opt = _mean_positive(eps_opt_vals)
        eps_mbj = _mean_positive(eps_mbj_vals)
        eps_opt_iso = _isotropy_ratio(eps_opt_vals)
        eps_mbj_iso = _isotropy_ratio(eps_mbj_vals)

        dfpt_total = float(rec["dfpt_piezo_max_dielectric"]) if has_dfpt else float("nan")
        dfpt_elec = (
            float(rec["dfpt_piezo_max_dielectric_electronic"])
            if _is_valid_num(rec.get("dfpt_piezo_max_dielectric_electronic"))
            else float("nan")
        )
        dfpt_ion = (
            float(rec["dfpt_piezo_max_dielectric_ionic"])
            if _is_valid_num(rec.get("dfpt_piezo_max_dielectric_ionic"))
            else float("nan")
        )

        eg_opt = float(rec["optb88vdw_bandgap"]) if _is_valid_num(rec.get("optb88vdw_bandgap")) else float("nan")
        eg_mbj = float(rec["mbj_bandgap"]) if _is_valid_num(rec.get("mbj_bandgap")) else float("nan")
        eg_hse = float(rec["hse_gap"]) if _is_valid_num(rec.get("hse_gap")) else float("nan")

        # Rigorous DFPT artifact filtering (catches unconverged runs like LuTaO4 dfpt_elec=275.6, etc.)
        dfpt_total_clean = float("nan")
        dfpt_ion_clean = dfpt_ion
        if math.isfinite(dfpt_total):
            ok_range = (1.0 < dfpt_total <= 500.0)
            ok_elec = (not math.isfinite(dfpt_elec)) or (1.0 <= dfpt_elec <= 30.0)
            ok_ion = (not math.isfinite(dfpt_ion)) or (0.0 <= dfpt_ion <= 500.0)
            ok_sum = True
            if math.isfinite(dfpt_elec) and math.isfinite(dfpt_ion):
                # Allow directional max vs sum tolerance, reject wildly broken tensors
                s_ei = dfpt_elec + dfpt_ion
                ok_sum = (dfpt_total >= 0.75 * dfpt_elec) and (dfpt_total <= 1.6 * max(s_ei, 1.0))
            ok_vs_opt = True
            if math.isfinite(dfpt_elec) and math.isfinite(eps_opt) and eps_opt > 1.0 and math.isfinite(eg_opt) and eg_opt >= 1.0:
                ratio = dfpt_elec / eps_opt
                ok_vs_opt = (0.35 <= ratio <= 2.5)
            # Exclude extreme unphysical giant ionic response in wide-gap simple rock-salt (e.g. BeO numerical bug > 50 for Eg>7)
            ok_widegap = not (math.isfinite(eg_opt) and eg_opt >= 6.5 and dfpt_total > 45.0)
            if ok_range and ok_elec and ok_ion and ok_sum and ok_vs_opt and ok_widegap:
                dfpt_total_clean = dfpt_total
            else:
                dfpt_ion_clean = float("nan")
                dfpt_artifacts_dropped += 1

        # Prefer verified 2022 ehull; fall back to NaN (do NOT use corrupted 2025 ehull!)
        ehull = ehull_2022.get(jid, float("nan"))
        ehull_2025_raw = float(rec["ehull"]) if _is_valid_num(rec.get("ehull")) else float("nan")
        eform = float(rec["formation_energy_peratom"]) if _is_valid_num(rec.get("formation_energy_peratom")) else float("nan")
        dfpt_ion = dfpt_ion_clean
        bulk_k = float(rec["bulk_modulus_kv"]) if _is_valid_num(rec.get("bulk_modulus_kv")) else float("nan")
        shear_g = float(rec["shear_modulus_gv"]) if _is_valid_num(rec.get("shear_modulus_gv")) else float("nan")
        magmom = float(rec["magmom_oszicar"]) if _is_valid_num(rec.get("magmom_oszicar")) else float("nan")
        m_elec = float(rec["avg_elec_mass"]) if _is_valid_num(rec.get("avg_elec_mass")) else float("nan")
        m_hole = float(rec["avg_hole_mass"]) if _is_valid_num(rec.get("avg_hole_mass")) else float("nan")
        min_ir = float(rec["min_ir_mode"]) if _is_valid_num(rec.get("min_ir_mode")) else float("nan")
        max_ir = float(rec["max_ir_mode"]) if _is_valid_num(rec.get("max_ir_mode")) else float("nan")
        density = float(rec["density"]) if _is_valid_num(rec.get("density")) else float("nan")
        spg_num = float(rec["spg_number"]) if _is_valid_num(rec.get("spg_number")) else 1.0
        nat = len(elements)

        # Save structure dict only for oxides/oxynitrides/oxyfluorides/nitrides/fluorides <= 40 atoms
        if is_candidate_family and nat <= 40:
            structures[jid] = atoms

        flags = _check_fab_flags(list(el_set))
        rows.append({
            "jid": jid,
            "formula": formula,
            "reduced_formula": reduced_formula,
            "mat_class": mat_class,
            "n_elements": len(el_set),
            "nat": nat,
            "elements": ",".join(sorted(el_set)),
            "spg_number": spg_num,
            "spg_symbol": rec.get("spg_symbol", ""),
            "crys": rec.get("crys", ""),
            "icsd": str(rec.get("icsd", "")),
            "density": density,
            "ehull": ehull,
            "formation_energy_peratom": eform,
            "eg_opt": eg_opt,
            "eg_mbj": eg_mbj,
            "eg_hse": eg_hse,
            "eps_opt": eps_opt,
            "eps_mbj": eps_mbj,
            "eps_opt_iso": eps_opt_iso,
            "eps_mbj_iso": eps_mbj_iso,
            "dfpt_total_raw": dfpt_total,
            "dfpt_total": dfpt_total_clean,
            "dfpt_elec": dfpt_elec,
            "dfpt_ion": dfpt_ion,
            "bulk_modulus_kv": bulk_k,
            "shear_modulus_gv": shear_g,
            "magmom": magmom,
            "avg_elec_mass": m_elec,
            "avg_hole_mass": m_hole,
            "min_ir_mode": min_ir,
            "max_ir_mode": max_ir,
            "has_toxic": flags["has_toxic"],
            "has_mobile_ion": flags["has_mobile_ion"],
            "has_precious": flags["has_precious"],
            "flag_details": flags["flag_details"],
            "reference": str(rec.get("reference", "")),
            # Geometry summary stored directly so featurization doesn't need full atoms pickle
            "_geom_json": json.dumps(extract_structure_geometry_features(atoms, spg_num, density)),
        })

    df = pd.DataFrame(rows)
    print(f"[Stage 1] Curated subset rows: {len(df):,}")
    print(f"[Stage 1] Class breakdown:\n{df['mat_class'].value_counts().to_string()}")
    print(f"[Stage 1] Clean DFPT total dielectric entries: {df['dfpt_total'].notna().sum():,} (dropped {dfpt_artifacts_dropped:,} artifacts)")
    print(f"[Stage 1] Clean DFPT oxide entries: {((df['dfpt_total'].notna()) & (df['mat_class'].str.startswith('ox'))).sum():,}")
    print(f"[Stage 1] mBJ bandgap entries: {df['eg_mbj'].notna().sum():,}")
    return df, structures


def load_matbench_dielectric_summary() -> pd.DataFrame:
    """Load Materials Project Matbench electronic refractive index (eps_inf = n^2) dataset."""
    print(f"[Stage 1] Loading {MATBENCH_DIELEC_GZ.name} ...")
    with gzip.open(MATBENCH_DIELEC_GZ, "rt") as f:
        mb = json.load(f)
    rows = []
    for idx, (s_dict, n_val) in enumerate(zip(mb["index"], [r[1] for r in mb["data"]])):
        pass
    # Actually mb['data'][i] is [structure_dict, n]
    rows = []
    for idx, row in enumerate(mb["data"]):
        s_dict, n_val = row[0], float(row[1])
        # Build reduced formula from sites
        species_counts: Dict[str, int] = {}
        for site in s_dict.get("sites", []):
            el = site["species"][0]["element"]
            species_counts[el] = species_counts.get(el, 0) + 1
        try:
            comp = Composition(species_counts)
            rf = comp.reduced_formula
        except Exception:
            continue
        rows.append({
            "mb_id": f"mb_{idx}",
            "reduced_formula": rf,
            "n_mp": n_val,
            "eps_inf_mp": n_val ** 2,
            "is_oxide_mp": "O" in species_counts,
        })
    df_mb = pd.DataFrame(rows)
    print(f"[Stage 1] Matbench MP dielectric entries: {len(df_mb):,} (oxides: {df_mb['is_oxide_mp'].sum():,})")
    return df_mb


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build combined composition + crystal-geometry feature matrix for all rows."""
    print(f"[Stage 1] Featurizing {len(df):,} materials (cached by reduced_formula) ...")
    unique_formulas = df["reduced_formula"].unique()
    comp_cache = {}
    for rf in unique_formulas:
        try:
            comp_cache[rf] = featurize_composition(rf)
        except Exception:
            comp_cache[rf] = {}

    comp_df = pd.DataFrame([comp_cache[rf] for rf in df["reduced_formula"]], index=df.index)
    geom_df = pd.DataFrame([json.loads(s) for s in df["_geom_json"]], index=df.index)
    feat_df = pd.concat([comp_df, geom_df], axis=1)
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"[Stage 1] Feature matrix shape: {feat_df.shape}")
    return feat_df


def run_data_pipeline() -> None:
    df, structures = load_and_curate_jarvis()
    df_mb = load_matbench_dielectric_summary()

    # Merge median MP electronic dielectric constant (eps_inf_mp) as cross-DB verification feature
    mp_agg = df_mb.groupby("reduced_formula")["eps_inf_mp"].median().reset_index()
    df = df.merge(mp_agg, on="reduced_formula", how="left")

    # Drop temp geometry json after expanding features
    feat_df = build_feature_matrix(df)
    df_clean = df.drop(columns=["_geom_json"])

    # Save outputs
    df_clean.to_parquet(DATA_PROCESSED / "jarvis_curated.parquet", index=False)
    feat_df.to_parquet(DATA_PROCESSED / "features.parquet", index=False)
    df_mb.to_parquet(DATA_PROCESSED / "matbench_dielectric_summary.parquet", index=False)
    with open(DATA_PROCESSED / "structures_lookup.json", "w") as f:
        json.dump(structures, f)

    print("[Stage 1] Saved processed datasets to data/processed/")
    # Quick diagnostic of high-k oxides already known in DFPT
    ox_hk = df_clean[(df_clean["mat_class"].str.startswith("ox")) & (df_clean["dfpt_total"] >= 40) & (df_clean["eg_opt"] >= 1.5)]
    print(f"[Stage 1] Known DFPT oxides with k>=40 and Eg_opt>=1.5 eV: {len(ox_hk)}")
    cols = ["jid", "reduced_formula", "dfpt_total", "dfpt_elec", "dfpt_ion", "eg_opt", "eg_mbj", "ehull", "spg_symbol"]
    print(ox_hk.sort_values("dfpt_total", ascending=False)[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    run_data_pipeline()
