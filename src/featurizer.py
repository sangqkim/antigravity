"""Fast composition and crystal-structure featurizer tailored for dielectric/band-gap ML."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
from pymatgen.core import Composition, Element

from src.config import MULLIKEN_CHI_EV, SHANNON_RADIUS_A

# Pre-cache elemental properties for speed
_EL_CACHE: Dict[str, Dict[str, float]] = {}

D0_METALS = {"Sc", "Y", "La", "Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W", "Lu"}
LONE_PAIR_NS2 = {"Bi", "Sb", "Sn", "Ge", "Te", "Se", "Tl", "Pb", "As"}
ALKALINE_EARTH = {"Mg", "Ca", "Sr", "Ba", "Be"}
LANTHANIDES = {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
TRANSITION_METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}


def _get_el_props(symbol: str) -> Dict[str, float]:
    if symbol in _EL_CACHE:
        return _EL_CACHE[symbol]
    el = Element(symbol)
    try:
        molar_vol = float(el.molar_volume) if el.molar_volume else 15.0
    except Exception:
        molar_vol = 15.0
    try:
        x_p = float(el.X) if el.X and not math.isnan(el.X) else 1.8
    except Exception:
        x_p = 1.8
    try:
        r_a = float(el.atomic_radius) if el.atomic_radius else 1.4
    except Exception:
        r_a = 1.4
    try:
        mass = float(el.atomic_mass)
    except Exception:
        mass = 30.0
    try:
        ie = float(el.ionization_energy) if el.ionization_energy else 7.5
    except Exception:
        ie = 7.5
    try:
        ea = float(el.electron_affinity) if el.electron_affinity else 0.5
    except Exception:
        ea = 0.5

    props = {
        "Z": float(el.Z),
        "row": float(el.row),
        "group": float(el.group),
        "mass": mass,
        "X": x_p,
        "chi_m": MULLIKEN_CHI_EV.get(symbol, 4.0),
        "r_atomic": r_a,
        "r_ion": SHANNON_RADIUS_A.get(symbol, r_a * 0.75),
        "molar_vol": molar_vol,
        "ie": ie,
        "ea": ea,
        "is_metal": 1.0 if el.is_metal else 0.0,
        "is_d0": 1.0 if symbol in D0_METALS else 0.0,
        "is_lone_pair": 1.0 if symbol in LONE_PAIR_NS2 else 0.0,
        "is_ae": 1.0 if symbol in ALKALINE_EARTH else 0.0,
        "is_ln": 1.0 if symbol in LANTHANIDES else 0.0,
        "is_tm": 1.0 if symbol in TRANSITION_METALS else 0.0,
        "is_O": 1.0 if symbol == "O" else 0.0,
        "is_N": 1.0 if symbol == "N" else 0.0,
        "is_F": 1.0 if symbol == "F" else 0.0,
        "is_chalcogen": 1.0 if symbol in {"S", "Se", "Te"} else 0.0,
        "valence_proxy": float(el.group if el.group <= 12 else el.group - 10),
    }
    _EL_CACHE[symbol] = props
    return props


def _weighted_stats(vals: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    mean = float(np.sum(w * vals))
    var = float(np.sum(w * (vals - mean) ** 2))
    std = math.sqrt(max(var, 0.0))
    return {
        "mean": mean,
        "std": std,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "range": float(np.max(vals) - np.min(vals)),
    }


COMP_STAT_PROPS = ["Z", "row", "group", "mass", "X", "chi_m", "r_atomic", "r_ion", "molar_vol", "ie", "ea"]


def featurize_composition(formula: str) -> Dict[str, float]:
    """Compute Magpie-style + dielectric-physics elemental descriptors from a formula."""
    comp = Composition(formula)
    el_amt = comp.get_el_amt_dict()
    total = sum(el_amt.values())
    symbols = list(el_amt.keys())
    weights = np.array([el_amt[s] / total for s in symbols], dtype=float)
    props_list = [_get_el_props(s) for s in symbols]

    feats: Dict[str, float] = {}
    feats["n_elements"] = float(len(symbols))
    feats["comp_entropy"] = float(-np.sum(weights * np.log(np.clip(weights, 1e-12, 1.0))))
    feats["max_frac"] = float(np.max(weights))
    feats["min_frac"] = float(np.min(weights))

    for p in COMP_STAT_PROPS:
        arr = np.array([d[p] for d in props_list], dtype=float)
        st = _weighted_stats(arr, weights)
        for k, v in st.items():
            feats[f"{p}_{k}"] = v

    # Chemical family fractions (key for soft optical phonon modes & polarizability!)
    for flag in ["is_metal", "is_d0", "is_lone_pair", "is_ae", "is_ln", "is_tm", "is_O", "is_N", "is_F", "is_chalcogen"]:
        feats[f"frac_{flag[3:]}"] = float(np.sum(weights * np.array([d[flag] for d in props_list])))

    # Cation-only descriptors (critical for oxide dielectric constant: Born Z* & polarizability!)
    anion_set = {"O", "N", "F", "Cl", "Br", "I", "S", "Se", "Te"}
    cat_syms = [s for s in symbols if s not in anion_set]
    if cat_syms:
        cat_w = np.array([el_amt[s] for s in cat_syms], dtype=float)
        cat_w /= cat_w.sum()
        cat_p = [_get_el_props(s) for s in cat_syms]
        for p in ["Z", "mass", "X", "r_ion", "molar_vol", "ie", "row"]:
            arr = np.array([d[p] for d in cat_p], dtype=float)
            feats[f"cat_{p}_mean"] = float(np.sum(cat_w * arr))
            feats[f"cat_{p}_std"] = float(math.sqrt(max(float(np.sum(cat_w * (arr - feats[f"cat_{p}_mean"]) ** 2)), 0.0)))
            feats[f"cat_{p}_max"] = float(np.max(arr))
            feats[f"cat_{p}_min"] = float(np.min(arr))
        feats["o_to_cat_ratio"] = float(el_amt.get("O", 0.0) / sum(el_amt[s] for s in cat_syms))
        feats["cat_d0_frac"] = float(np.sum(cat_w * np.array([d["is_d0"] for d in cat_p])))
        feats["cat_lp_frac"] = float(np.sum(cat_w * np.array([d["is_lone_pair"] for d in cat_p])))
        feats["cat_ae_frac"] = float(np.sum(cat_w * np.array([d["is_ae"] for d in cat_p])))
        feats["cat_ln_frac"] = float(np.sum(cat_w * np.array([d["is_ln"] for d in cat_p])))
        feats["cat_r_ratio"] = float(
            feats["cat_r_ion_max"] / max(feats["cat_r_ion_min"], 0.1)
        )
        # Approximate Goldschmidt-like ratio vs O (1.40 A)
        feats["cat_max_o_ratio"] = float((feats["cat_r_ion_max"] + 1.40) / (math.sqrt(2.0) * (feats["cat_r_ion_min"] + 1.40)))
        # Electronegativity contrast (ionicity proxy -> Born effective charge Z*!)
        feats["x_diff_cat_anion"] = float(feats["X_max"] - feats["cat_X_mean"])
        feats["pauling_ionicity"] = float(1.0 - math.exp(-0.25 * feats["x_diff_cat_anion"] ** 2))
    else:
        for p in ["Z", "mass", "X", "r_ion", "molar_vol", "ie", "row"]:
            feats[f"cat_{p}_mean"] = 0.0
            feats[f"cat_{p}_std"] = 0.0
            feats[f"cat_{p}_max"] = 0.0
            feats[f"cat_{p}_min"] = 0.0
        feats["o_to_cat_ratio"] = 0.0
        feats["cat_d0_frac"] = 0.0
        feats["cat_lp_frac"] = 0.0
        feats["cat_ae_frac"] = 0.0
        feats["cat_ln_frac"] = 0.0
        feats["cat_r_ratio"] = 1.0
        feats["cat_max_o_ratio"] = 0.7
        feats["x_diff_cat_anion"] = 0.0
        feats["pauling_ionicity"] = 0.0

    # Presence of key high-k building blocks
    for el in ["Ti", "Zr", "Hf", "Ta", "Nb", "Ba", "Sr", "Ca", "Mg", "La", "Y", "Al", "Si", "Bi", "Sn", "Zn", "W", "Mo", "V", "Ga", "In", "Ge", "Sc", "Gd", "Ce"]:
        feats[f"el_{el}"] = float(el_amt.get(el, 0.0) / total)

    return feats


def extract_structure_geometry_features(atoms_dict: Optional[dict], spg_num: float = 1.0, density: float = 0.0) -> Dict[str, float]:
    """Fast lattice & packing features from JARVIS atoms dict (no expensive neighbor lists)."""
    feats: Dict[str, float] = {
        "spg_number": float(spg_num) if spg_num and not math.isnan(spg_num) else 1.0,
        "is_cubic": 1.0 if 195 <= spg_num <= 230 else 0.0,
        "is_tetragonal": 1.0 if 75 <= spg_num <= 142 else 0.0,
        "is_hex_trig": 1.0 if 143 <= spg_num <= 194 else 0.0,
        "is_orthorhombic": 1.0 if 16 <= spg_num <= 74 else 0.0,
        "is_low_sym": 1.0 if spg_num <= 15 else 0.0,
        "density": float(density) if density and not math.isnan(density) else 0.0,
    }
    if not atoms_dict or "lattice_mat" not in atoms_dict:
        feats.update({
            "vol_per_atom": 15.0, "n_atoms_cell": 10.0, "packing_density": 0.5,
            "lat_a": 5.0, "lat_b": 5.0, "lat_c": 5.0, "lat_aniso": 1.0,
            "angle_mean": 90.0, "angle_dev": 0.0,
            "atom_mass_density_proxy": 0.3,
        })
        return feats

    lat = np.array(atoms_dict["lattice_mat"], dtype=float)
    vol = abs(float(np.linalg.det(lat)))
    n_at = max(len(atoms_dict.get("elements", [])), 1)
    lens = np.linalg.norm(lat, axis=1)
    lens_sorted = np.sort(np.clip(lens, 1e-3, None))
    # Angles
    def _ang(u, v):
        c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
        return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))
    angs = np.array([_ang(lat[1], lat[2]), _ang(lat[0], lat[2]), _ang(lat[0], lat[1])])

    # Atomic packing fraction proxy using atomic radii
    r_vol = 0.0
    for s in atoms_dict.get("elements", []):
        r = _get_el_props(s)["r_ion"]
        r_vol += (4.0 / 3.0) * math.pi * (r ** 3)
    packing = float(r_vol / max(vol, 1.0))

    feats.update({
        "vol_per_atom": float(vol / n_at),
        "n_atoms_cell": float(n_at),
        "packing_density": float(np.clip(packing, 0.0, 2.0)),
        "lat_a": float(lens_sorted[0]),
        "lat_b": float(lens_sorted[1]),
        "lat_c": float(lens_sorted[2]),
        "lat_aniso": float(lens_sorted[2] / lens_sorted[0]),
        "angle_mean": float(np.mean(angs)),
        "angle_dev": float(np.mean(np.abs(angs - 90.0))),
        "atom_mass_density_proxy": float(feats["density"] / max(vol / n_at, 1.0)),
    })
    return feats
