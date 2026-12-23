"""Closed-Loop CHGNet MLFF Validation for LLM-Recommended Top 4 DRAM MIM Candidates.

Covers:
  1. Bulk cell relaxation + MgTa2O6 / r-TiO2 Gamma-point phonon dynamical stability & K0
  2. Supercell neutral oxygen vacancy (V_O^0) formation energies under O2 and RuO2/Ru & MoO2/Mo buffers
     (including inequivalent O sites: apical vs planar in Sr2HfO4, Mg-bonded vs Ta-only in MgTa2O6, O vs N in HfTaNO3)
  3. Charge-neutral defect compensation in rutile TiO2 (2x2x3, 72 atoms):
     MgO -> [Mg_Ti'' + V_O..]^0 vs Al2O3 -> [2 Al_Ti' + V_O..]^0
     (completely independent of O2 chemical potential error!) + V_O binding energy & local lattice distortion
  4. Zur-McGill (ZSLGenerator) electrode-dielectric interface lattice mismatch matrix
     across {MoO2, RuO2, SnO2, Ru, TiN, Mo} x {r-TiO2, Sr2HfO4, MgTa2O6, HfTaNO3}
"""

from __future__ import annotations

import json
import math
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from chgnet.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator
from pymatgen.analysis.interfaces.zsl import ZSLGenerator
from pymatgen.core import Lattice, Structure
from pymatgen.core.surface import SlabGenerator
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from src.config import FIGURES_DIR, JARVIS_ZIP, OUTPUTS_DIR
from src.mlff_validation import _compute_bulk_modulus_gpa, _compute_gamma_phonons, _jarvis_atoms_to_pmg

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_selected_jarvis_structures() -> Dict[str, Tuple[str, Structure]]:
    """Load exact crystal structures by jid / (formula, spg_symbol) from JARVIS-DFT 2025."""
    print("[ClosedLoop] Loading JARVIS-DFT 3D structures ...")
    with zipfile.ZipFile(JARVIS_ZIP) as zf:
        data = json.load(zf.open(zf.namelist()[0]))

    by_jid = {r["jid"]: r for r in data}

    def pick_by_formula_spg(formula: str, spgs: List[str], max_nat: int = 24) -> dict:
        cands = [
            r for r in data
            if r.get("formula") == formula
            and r.get("spg_symbol") in spgs
            and len(r.get("atoms", {}).get("elements", [])) <= max_nat
        ]
        if not cands:
            raise ValueError(f"Could not find {formula} in spgs={spgs}")
        cands.sort(key=lambda x: float(x.get("formation_energy_peratom", 0.0)))
        return cands[0]

    picks = {
        "r-TiO2": pick_by_formula_spg("TiO2", ["P4_2/mnm"], max_nat=12),
        "Sr2HfO4": by_jid["JVASP-46005"],
        "MgTa2O6": by_jid["JVASP-10533"],
        "HfTaNO3": by_jid["JVASP-133145"],
        "RuO2": by_jid["JVASP-149592"],
        "MoO2": pick_by_formula_spg("MoO2", ["P2_1/c", "P4_2/mnm"], max_nat=18),
        "SnO2": by_jid["JVASP-149190"],
        "Ru": by_jid["JVASP-14664"],
        "TiN": by_jid["JVASP-14741"],
        "Mo": by_jid["JVASP-14610"],
        "MgO": by_jid["JVASP-116"],
        "Al2O3": by_jid["JVASP-32"],
    }
    out = {}
    for name, rec in picks.items():
        s = _jarvis_atoms_to_pmg(rec["atoms"])
        out[name] = (rec["jid"], s)
        print(f"  {name:8s} -> {rec['jid']:12s} | {rec.get('spg_symbol'):10s} | nat={len(s):2d} | a,b,c={[round(x,3) for x in s.lattice.abc]}")
    return out


def relax_bulk(calc: CHGNetCalculator, struct: Structure, fmax: float = 0.025, max_steps: int = 80) -> Tuple[Structure, float, float]:
    atoms = AseAtomsAdaptor.get_atoms(struct)
    atoms.calc = calc
    fcf = FrechetCellFilter(atoms)
    opt = BFGS(fcf, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    e_tot = float(atoms.get_potential_energy())
    f_max = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    return AseAtomsAdaptor.get_structure(atoms), e_tot, f_max


def relax_fixed_cell(calc: CHGNetCalculator, struct: Structure, fmax: float = 0.03, max_steps: int = 65) -> Tuple[Structure, float, float]:
    atoms = AseAtomsAdaptor.get_atoms(struct)
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    e_tot = float(atoms.get_potential_energy())
    f_max = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    return AseAtomsAdaptor.get_structure(atoms), e_tot, f_max


def compute_o2_reference(calc: CHGNetCalculator) -> float:
    """Relax isolated O2 dimer in 15 A cubic box to obtain raw CHGNet mu_O(O2) = E(O2)/2."""
    o2 = Atoms("O2", positions=[[7.5, 7.5, 7.5], [7.5, 7.5, 8.71]], cell=[15.0, 15.0, 15.0], pbc=True)
    o2.calc = calc
    opt = BFGS(o2, logfile=None)
    opt.run(fmax=0.01, steps=40)
    return float(o2.get_potential_energy()) / 2.0


def _local_distortion_rmsd(host_s: Structure, defect_s: Structure, center_frac: np.ndarray, remove_idx: Optional[int] = None, cutoff: float = 4.5) -> float:
    """Compute RMS displacement [A] of neighboring atoms around defect site."""
    dists = []
    # Map host atoms to defect atoms
    def_idx = 0
    for i, site in enumerate(host_s):
        if remove_idx is not None and i == remove_idx:
            continue
        d_center = host_s.lattice.get_distance_and_image(site.frac_coords, center_frac)[0]
        if 0.05 < d_center <= cutoff and def_idx < len(defect_s):
            disp = host_s.lattice.get_distance_and_image(site.frac_coords, defect_s[def_idx].frac_coords)[0]
            dists.append(disp)
        def_idx += 1
    if not dists:
        return 0.0
    return float(math.sqrt(np.mean(np.square(dists))))


def _site_env_label(struct: Structure, idx: int, cutoff: float = 2.65) -> str:
    nbrs = struct.get_neighbors(struct[idx], cutoff)
    counts: Dict[str, int] = {}
    for nb in nbrs:
        el = nb.specie.symbol
        if el not in {"O", "N"}:
            counts[el] = counts.get(el, 0) + 1
    if not counts:
        return "isolated"
    return "-".join(f"{k}{v}" for k, v in sorted(counts.items()))


def run_vacancy_study(
    calc: CHGNetCalculator,
    relaxed_bulks: Dict[str, Structure],
    mu_o_dict: Dict[str, float],
) -> List[Dict[str, object]]:
    """Compute neutral V_O^0 (and V_N^0 for HfTaNO3) formation energies across Top 4 supercells."""
    print("\n[ClosedLoop] === PART 2: Supercell Oxygen Vacancy (V_O^0) Formation Energies ===")
    configs = [
        # (name, scaling_matrix, use_conv, max_sites, include_N)
        ("r-TiO2", [2, 2, 3], True, 1, False),      # 72 atoms, ~9.2 x 9.2 x 8.9 A
        ("Sr2HfO4", [2, 2, 1], True, 2, False),     # 56 atoms, ~8.2 x 8.2 x 12.6 A (apical vs planar!)
        ("MgTa2O6", [2, 2, 1], True, 3, False),     # 72 atoms, ~9.5 x 9.5 x 9.3 A
        ("HfTaNO3", [2, 2, 1], False, 2, True),     # 48 atoms, ~10.2 x 10.1 x 5.3 A (or 2x2x2=96)
    ]

    results = []
    for name, sc_mat, use_conv, max_sites, inc_n in configs:
        t0 = time.time()
        bulk = relaxed_bulks[name]
        if use_conv:
            sga = SpacegroupAnalyzer(bulk, symprec=0.05)
            base_cell = sga.get_conventional_standard_structure()
        else:
            base_cell = bulk.copy()
        sc = base_cell.copy()
        sc.make_supercell(sc_mat)

        # Relax pristine supercell (usually ~0 steps since bulk is relaxed, confirms exact baseline E_host)
        sc_rel, e_host, f_host = relax_fixed_cell(calc, sc, fmax=0.025, max_steps=15)
        abc = [round(float(x), 2) for x in sc_rel.lattice.abc]
        print(f"\n  [{name}] supercell={sc_mat}, nat={len(sc_rel)}, abc={abc} A, E_host={e_host:.4f} eV")

        # Identify distinct oxygen coordination environments
        o_envs: Dict[str, int] = {}
        for i, site in enumerate(sc_rel):
            if site.specie.symbol == "O":
                lbl = _site_env_label(sc_rel, i, cutoff=2.65)
                if lbl not in o_envs:
                    o_envs[lbl] = i

        # Pick up to max_sites distinct O environments
        selected_sites = [(lbl, idx, "O") for lbl, idx in list(o_envs.items())[:max_sites]]
        if inc_n:
            for i, site in enumerate(sc_rel):
                if site.specie.symbol == "N":
                    lbl = _site_env_label(sc_rel, i, cutoff=2.65)
                    selected_sites.append((f"N:{lbl}", i, "N"))
                    break

        for lbl, idx, specie in selected_sites:
            t1 = time.time()
            center = sc_rel[idx].frac_coords.copy()
            s_def = sc_rel.copy()
            s_def.remove_sites([idx])
            s_def_rel, e_def, f_def = relax_fixed_cell(calc, s_def, fmax=0.03, max_steps=60)
            rmsd = _local_distortion_rmsd(sc_rel, s_def_rel, center, remove_idx=idx, cutoff=4.2)

            if specie == "O":
                ef_o2 = e_def + mu_o_dict["O2_gas"] - e_host
                ef_ruo2 = e_def + mu_o_dict["RuO2/Ru"] - e_host
                ef_moo2 = e_def + mu_o_dict["MoO2/Mo"] - e_host
                site_type = f"V_O ({lbl})"
            else:
                # For V_N just report raw energy diff vs host (no N2 gas baseline computed)
                ef_o2 = float("nan")
                ef_ruo2 = float("nan")
                ef_moo2 = float("nan")
                site_type = f"V_N ({lbl})"

            rec = {
                "material": name,
                "supercell_nat": len(sc_rel),
                "supercell_abc_a": str(abc),
                "defect": site_type,
                "env_label": lbl,
                "specie": specie,
                "e_host_ev": round(e_host, 4),
                "e_defect_ev": round(e_def, 4),
                "f_max_ev_a": round(f_def, 4),
                "local_rmsd_a": round(rmsd, 4),
                "ef_o_rich_ev": round(ef_o2, 3) if math.isfinite(ef_o2) else None,
                "ef_ruo2_ru_ev": round(ef_ruo2, 3) if math.isfinite(ef_ruo2) else None,
                "ef_moo2_mo_ev": round(ef_moo2, 3) if math.isfinite(ef_moo2) else None,
                "raw_e_diff_ev": round(e_def - e_host, 4),
                "elapsed_s": round(time.time() - t1, 1),
            }
            results.append(rec)
            if specie == "O":
                print(
                    f"    -> {site_type:22s}: Ef(O2)={ef_o2:+.3f} eV | Ef(RuO2/Ru)={ef_ruo2:+.3f} eV | "
                    f"Ef(MoO2/Mo)={ef_moo2:+.3f} eV | RMSD={rmsd:.3f} A ({rec['elapsed_s']}s)",
                    flush=True,
                )
            else:
                print(
                    f"    -> {site_type:22s}: ΔE_raw={e_def - e_host:+.3f} eV | RMSD={rmsd:.3f} A ({rec['elapsed_s']}s)",
                    flush=True,
                )

    return results


def run_mg_vs_al_compensation(
    calc: CHGNetCalculator,
    bulk_energies: Dict[str, float],
    relaxed_bulks: Dict[str, Structure],
) -> Dict[str, object]:
    """Compare charge-neutral [Mg_Ti'' + V_O..]^0 vs [2 Al_Ti' + V_O..]^0 in rutile TiO2 (2x2x3, 72 atoms).

    Reactions (strictly charge-neutral AND independent of mu_O!):
      MgO   -> Mg_Ti'' + V_O.. + TiO2
      Al2O3 -> 2 Al_Ti' + V_O.. + 2 TiO2
    """
    print("\n[ClosedLoop] === PART 3: Mg2+ vs Al3+ Charge-Neutral Defect Compensation in r-TiO2 ===")
    sga = SpacegroupAnalyzer(relaxed_bulks["r-TiO2"], symprec=0.05)
    conv_tio2 = sga.get_conventional_standard_structure()
    sc = conv_tio2.copy()
    sc.make_supercell([2, 2, 3])  # 24 Ti + 48 O = 72 atoms
    sc_rel, e_host, _ = relax_fixed_cell(calc, sc, fmax=0.025, max_steps=15)

    # Formula unit energies from relaxed bulk references
    e_fu_tio2 = bulk_energies["r-TiO2"] / (len(relaxed_bulks["r-TiO2"]) / 3.0)
    e_fu_mgo = bulk_energies["MgO"] / (len(relaxed_bulks["MgO"]) / 2.0)
    e_fu_al2o3 = bulk_energies["Al2O3"] / (len(relaxed_bulks["Al2O3"]) / 5.0)
    print(f"  Refs (eV/fu): TiO2={e_fu_tio2:.4f}, MgO={e_fu_mgo:.4f}, Al2O3={e_fu_al2o3:.4f}")

    # Pick central oxygen site & classify Ti neighbors by distance (nearest vs farthest)
    o_indices = [i for i, s in enumerate(sc_rel) if s.specie.symbol == "O"]
    o_idx = o_indices[len(o_indices) // 2]
    o_frac = sc_rel[o_idx].frac_coords.copy()

    ti_dists = []
    for i, s in enumerate(sc_rel):
        if s.specie.symbol == "Ti":
            d = sc_rel.lattice.get_distance_and_image(s.frac_coords, o_frac)[0]
            ti_dists.append((d, i))
    ti_dists.sort(key=lambda x: x[0])
    ti_nn1 = ti_dists[0][1]
    ti_nn2 = ti_dists[1][1]
    ti_far = ti_dists[-1][1]
    print(f"  Selected V_O idx={o_idx}; NN Ti dists={ti_dists[0][0]:.3f}, {ti_dists[1][0]:.3f} A; Far Ti dist={ti_dists[-1][0]:.3f} A")

    cases = []

    def eval_case(label: str, dop_map: Dict[int, str], remove_o: bool, rxn_ref: float, n_dop: int, group: str):
        t0 = time.time()
        s_tmp = sc_rel.copy()
        for ti_i, el in dop_map.items():
            s_tmp.replace(ti_i, el)
        if remove_o:
            s_tmp.remove_sites([o_idx])
        s_rel_d, e_d, f_d = relax_fixed_cell(calc, s_tmp, fmax=0.03, max_steps=65)
        rmsd = _local_distortion_rmsd(sc_rel, s_rel_d, o_frac, remove_idx=(o_idx if remove_o else None), cutoff=4.5)
        # Measure dopant-O mean bond length around the substituted site(s)
        dop_bonds = []
        for si in s_rel_d:
            if si.specie.symbol in {"Mg", "Al"}:
                nbrs = s_rel_d.get_neighbors(si, 2.55)
                ob = [n.nn_distance for n in nbrs if n.specie.symbol == "O"]
                if ob:
                    dop_bonds.extend(ob)
        e_rxn = e_d + rxn_ref - e_host
        rec = {
            "label": label,
            "group": group,
            "n_dopants": n_dop,
            "e_supercell_ev": round(e_d, 4),
            "e_rxn_per_vo_ev": round(e_rxn, 3),
            "e_rxn_per_dopant_ev": round(e_rxn / max(n_dop, 1), 3),
            "mean_dopant_o_bond_a": round(float(np.mean(dop_bonds)), 3) if dop_bonds else None,
            "local_rmsd_a": round(rmsd, 4),
            "f_max_ev_a": round(f_d, 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        cases.append(rec)
        print(
            f"    -> {label:28s}: E_rxn/V_O={e_rxn:+.3f} eV | E_rxn/dop={rec['e_rxn_per_dopant_ev']:+.3f} eV | "
            f"RMSD={rmsd:.3f} A | d(M-O)={rec['mean_dopant_o_bond_a']} A ({rec['elapsed_s']}s)",
            flush=True,
        )
        return e_d

    # MgO + Ti24O48 -> Ti23MgO47 + TiO2  => E_rxn = E(def) + E_TiO2 - E_MgO - E_host
    e_mg_nn = eval_case("Mg: [Mg_Ti'' + V_O..]_NN", {ti_nn1: "Mg"}, True, e_fu_tio2 - e_fu_mgo, 1, "Mg")
    e_mg_far = eval_case("Mg: [Mg_Ti'' + V_O..]_far", {ti_far: "Mg"}, True, e_fu_tio2 - e_fu_mgo, 1, "Mg")

    # Al2O3 + Ti24O48 -> Ti22Al2O47 + 2 TiO2 => E_rxn = E(def) + 2*E_TiO2 - E_Al2O3 - E_host
    e_al_nn = eval_case("Al: [2Al_Ti' + V_O..]_NN", {ti_nn1: "Al", ti_nn2: "Al"}, True, 2.0 * e_fu_tio2 - e_fu_al2o3, 2, "Al")
    e_al_far = eval_case("Al: [2Al_Ti' + V_O..]_far", {ti_nn1: "Al", ti_far: "Al"}, True, 2.0 * e_fu_tio2 - e_fu_al2o3, 2, "Al")

    # Also measure pure Ti-O bond baseline
    ti_o_bonds = [n.nn_distance for n in sc_rel.get_neighbors(sc_rel[ti_nn1], 2.4) if n.specie.symbol == "O"]
    eb_mg = e_mg_far - e_mg_nn
    eb_al = e_al_far - e_al_nn
    print(f"  >> V_O Trapping / Binding Energy (E_far - E_NN): Mg = {eb_mg:+.3f} eV | Al (2nd Al sep) = {eb_al:+.3f} eV")
    print(f"  >> Undoped Ti-O mean bond = {np.mean(ti_o_bonds):.3f} A")

    return {
        "supercell": "r-TiO2 2x2x3 (Ti24O48, 72 atoms)",
        "dopant_conc_mg_at_pct": round(100.0 / 24.0, 2),
        "dopant_conc_al_at_pct": round(200.0 / 24.0, 2),
        "ref_energies_ev_fu": {
            "TiO2": round(e_fu_tio2, 4),
            "MgO": round(e_fu_mgo, 4),
            "Al2O3": round(e_fu_al2o3, 4),
        },
        "undoped_ti_o_bond_a": round(float(np.mean(ti_o_bonds)), 3),
        "binding_energy_mg_ev": round(float(eb_mg), 3),
        "binding_energy_al_ev": round(float(eb_al), 3),
        "cases": cases,
    }


def _slab_2d_vectors(struct: Structure, miller: Tuple[int, int, int]) -> List[np.ndarray]:
    """Extract primitive 2D in-plane surface lattice vectors [2x3] for a given Miller plane."""
    sgen = SlabGenerator(struct, miller, min_slab_size=6.0, min_vacuum_size=6.0, primitive=True, lll_reduce=True)
    slab = sgen.get_slab()
    lat = slab.lattice.matrix
    return [lat[0], lat[1]]


def _best_zsl_match(film_s: Structure, film_hkl: Tuple[int, int, int], sub_s: Structure, sub_hkl: Tuple[int, int, int]) -> Optional[Dict[str, object]]:
    """Run Zur-McGill CSL lattice match via pymatgen ZSLGenerator."""
    zsl = ZSLGenerator(max_area_ratio_tol=0.10, max_area=220.0, max_length_tol=0.08, max_angle_tol=0.04)
    fv = _slab_2d_vectors(film_s, film_hkl)
    sv = _slab_2d_vectors(sub_s, sub_hkl)
    matches = list(zsl(fv, sv, lowest=False))
    if not matches:
        return None

    best = None
    best_score = 1e9
    for m in matches:
        u = m.film_sl_vectors
        v = m.substrate_sl_vectors
        lu = np.linalg.norm(u, axis=1)
        lv = np.linalg.norm(v, axis=1)
        eps1 = abs(lu[0] - lv[0]) / max(lv[0], 1e-6)
        eps2 = abs(lu[1] - lv[1]) / max(lv[1], 1e-6)
        mean_strain = 0.5 * (eps1 + eps2) * 100.0
        max_strain = max(eps1, eps2) * 100.0
        area = float(m.match_area)
        # Compute angle mismatch in degrees
        ang_u = math.degrees(math.acos(np.clip(np.dot(u[0], u[1]) / (lu[0] * lu[1]), -1, 1)))
        ang_v = math.degrees(math.acos(np.clip(np.dot(v[0], v[1]) / (lv[0] * lv[1]), -1, 1)))
        ang_err = abs(ang_u - ang_v)
        # Rank balancing low strain AND small coherent unit area (Zur-McGill practicality)
        score = max_strain + 0.015 * area + 0.5 * ang_err
        if score < best_score:
            best_score = score
            best = {
                "film_hkl": f"({''.join(map(str, film_hkl))})",
                "sub_hkl": f"({''.join(map(str, sub_hkl))})",
                "mean_strain_pct": round(float(mean_strain), 2),
                "max_strain_pct": round(float(max_strain), 2),
                "angle_err_deg": round(float(ang_err), 2),
                "csl_area_a2": round(area, 1),
                "epitaxy_score": round(float(score), 2),
            }
    return best


def run_interface_mismatch(relaxed_bulks: Dict[str, Structure]) -> pd.DataFrame:
    print("\n[ClosedLoop] === PART 4: Zur-McGill Electrode-Dielectric Lattice Mismatch Matrix ===")
    electrodes = {
        "MoO2": [(1, 1, 0), (1, 0, 0), (0, 1, 1)],
        "RuO2": [(1, 1, 0), (1, 0, 0), (1, 0, 1)],
        "SnO2": [(1, 1, 0), (1, 0, 0)],
        "Ru": [(0, 0, 1), (1, 0, 0)],
        "TiN": [(1, 0, 0), (1, 1, 1)],
        "Mo": [(1, 1, 0), (1, 0, 0)],
    }
    dielectrics = {
        "r-TiO2": [(1, 1, 0), (1, 0, 0), (0, 0, 1)],
        "Sr2HfO4": [(0, 0, 1), (1, 0, 0), (1, 1, 0)],
        "MgTa2O6": [(1, 1, 0), (1, 0, 0), (0, 0, 1)],
        "HfTaNO3": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    }

    rows = []
    for d_name, d_hkls in dielectrics.items():
        ds = SpacegroupAnalyzer(relaxed_bulks[d_name], symprec=0.05).get_conventional_standard_structure()
        for e_name, e_hkls in electrodes.items():
            es = SpacegroupAnalyzer(relaxed_bulks[e_name], symprec=0.05).get_conventional_standard_structure()
            best_pair = None
            for dh in d_hkls:
                for eh in e_hkls:
                    try:
                        m = _best_zsl_match(ds, dh, es, eh)
                    except Exception:
                        m = None
                    if m and (best_pair is None or m["epitaxy_score"] < best_pair["epitaxy_score"]):
                        best_pair = m
            if best_pair:
                row = {"dielectric": d_name, "electrode": e_name, **best_pair}
            else:
                row = {
                    "dielectric": d_name, "electrode": e_name,
                    "film_hkl": "-", "sub_hkl": "-",
                    "mean_strain_pct": 9.9, "max_strain_pct": 9.9, "angle_err_deg": 9.9,
                    "csl_area_a2": 999.0, "epitaxy_score": 99.0,
                }
            rows.append(row)
            print(
                f"  {d_name:8s} {row['film_hkl']:5s} // {e_name:4s} {row['sub_hkl']:5s} : "
                f"strain={row['mean_strain_pct']:.2f}% (max {row['max_strain_pct']:.2f}%), "
                f"area={row['csl_area_a2']:.1f} A², Δθ={row['angle_err_deg']:.2f}°"
            )

    return pd.DataFrame(rows)


def plot_closed_loop_figures(vac_df: pd.DataFrame, comp_res: Dict[str, object], iface_df: pd.DataFrame) -> None:
    # 1. Oxygen Vacancy Formation Energy comparison (RuO2/Ru vs MoO2/Mo vs O2)
    vo = vac_df[vac_df["specie"] == "O"].copy().reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    y = np.arange(len(vo))
    h = 0.27
    labels = [f"{r.material}\n{r.defect.replace('V_O ', '')}" for r in vo.itertuples()]
    axes[0].barh(y - h, vo["ef_o_rich_ev"], height=h, color="#0284c7", label="O₂-rich limit (raw CHGNet)")
    axes[0].barh(y, vo["ef_ruo2_ru_ev"], height=h, color="#059669", label="RuO₂/Ru buffer")
    axes[0].barh(y + h, vo["ef_moo2_mo_ev"], height=h, color="#f97316", label="MoO₂/Mo buffer")
    axes[0].axvline(0, color="#0f172a", lw=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("Neutral Vacancy Formation Energy $E_f(V_O^0)$ [eV]")
    axes[0].set_title("Supercell Oxygen Vacancy Stability (CHGNet)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")

    # 2. Mg vs Al charge-neutral defect compensation in r-TiO2
    cdf = pd.DataFrame(comp_res["cases"])
    x = np.arange(len(cdf))
    w = 0.36
    axes[1].bar(x - w/2, cdf["e_rxn_per_vo_ev"], width=w, color="#0284c7", label="$E_{\\mathrm{rxn}}$ per $V_O$ [eV]")
    axes[1].bar(x + w/2, cdf["e_rxn_per_dopant_ev"], width=w, color="#7c3aed", label="$E_{\\mathrm{rxn}}$ per dopant atom [eV]")
    axes[1].axhline(0, color="#0f172a", lw=1.0)
    short_lbl = ["Mg-NN\n(4.2 at%)", "Mg-Far\n(4.2 at%)", "2Al-NN\n(8.3 at%)", "2Al-Far\n(8.3 at%)"]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_lbl, fontsize=9)
    for i, r in cdf.iterrows():
        axes[1].text(i - w/2, r["e_rxn_per_vo_ev"] + (0.03 if r["e_rxn_per_vo_ev"] >= 0 else -0.10), f"{r['e_rxn_per_vo_ev']:+.2f}", ha="center", fontsize=8)
        axes[1].text(i + w/2, r["e_rxn_per_dopant_ev"] + (0.03 if r["e_rxn_per_dopant_ev"] >= 0 else -0.10), f"{r['e_rxn_per_dopant_ev']:+.2f}", ha="center", fontsize=8)
    axes[1].set_ylim(0.0, 1.48)
    axes[1].set_ylabel("Reaction Energy [eV] ($\\mu_O$-independent)")
    axes[1].set_title(
        f"r-TiO₂ Charge-Neutral Compensation: Mg²⁺ vs Al³⁺\n"
        f"($V_O$ binding: Mg={comp_res['binding_energy_mg_ev']:+.2f} eV, Al={comp_res['binding_energy_al_ev']:+.2f} eV)",
        fontweight="bold", fontsize=10,
    )
    axes[1].legend(fontsize=8)

    fig.suptitle("Closed-Loop CHGNet Defect Thermodynamics Validation (Top 4 DRAM Candidates)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / "07_closed_loop_defects.png")
    plt.close(fig)

    # 3. Interface Lattice Mismatch Heatmap
    piv = iface_df.pivot(index="dielectric", columns="electrode", values="mean_strain_pct")
    area_piv = iface_df.pivot(index="dielectric", columns="electrode", values="csl_area_a2")
    ori_piv = iface_df.pivot(index="dielectric", columns="electrode", values="film_hkl")
    sub_piv = iface_df.pivot(index="dielectric", columns="electrode", values="sub_hkl")

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn_r", vmin=0.0, vmax=6.0, aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontweight="bold")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontweight="bold")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            st = piv.iloc[i, j]
            ar = area_piv.iloc[i, j]
            txt = f"{st:.2f}%\n{ori_piv.iloc[i,j]}/{sub_piv.iloc[i,j]}\n{ar:.0f} Å²"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="black" if 1.2 < st < 4.5 else "white")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Zur–McGill Mean Linear Lattice Mismatch [%]")
    ax.set_title("Electrode–Dielectric Coherent Local Epitaxy Matrix (CHGNet-Relaxed, ZSL)", fontweight="bold")
    fig.savefig(FIGURES_DIR / "08_interface_mismatch_heatmap.png")
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    raw_structs = load_selected_jarvis_structures()

    print("\n[ClosedLoop] Loading CHGNet universal MLFF (CPU) ...")
    chgnet = CHGNet.load()
    calc = CHGNetCalculator(model=chgnet, use_device="cpu")

    # Part 1: Relax all bulk phases + MgTa2O6 / r-TiO2 Gamma phonons
    print("\n[ClosedLoop] === PART 1: Bulk Cell Relaxation & Missing Phonon Checks ===")
    relaxed_bulks: Dict[str, Structure] = {}
    bulk_energies: Dict[str, float] = {}
    bulk_summary = []

    for name, (jid, s) in raw_structs.items():
        rs, e_tot, f_max = relax_bulk(calc, s, fmax=0.025, max_steps=80)
        relaxed_bulks[name] = rs
        bulk_energies[name] = e_tot
        row = {
            "name": name, "jid": jid, "nat": len(rs),
            "e_per_atom_ev": round(e_tot / len(rs), 4),
            "f_max_ev_a": round(f_max, 4),
            "abc_a": [round(float(x), 3) for x in rs.lattice.abc],
        }
        if name in {"r-TiO2", "MgTa2O6"}:
            atoms_r = AseAtomsAdaptor.get_atoms(rs)
            atoms_r.calc = calc
            k0 = _compute_bulk_modulus_gpa(atoms_r)
            ph = _compute_gamma_phonons(atoms_r, delta_a=0.015)
            row["mlff_bulk_k_gpa"] = round(k0, 1)
            row["min_optical_freq_cm1"] = round(ph["min_optical_freq_cm1"], 1)
            row["phonon_status"] = ph["phonon_status"]
            print(f"  {name:8s}: E={row['e_per_atom_ev']:.4f} eV/at | K0={k0:.1f} GPa | ω_min={ph['min_optical_freq_cm1']:.1f} cm⁻¹ [{ph['phonon_status']}]")
        else:
            print(f"  {name:8s}: E={row['e_per_atom_ev']:.4f} eV/at | Fmax={f_max:.4f} eV/Å | abc={row['abc_a']}")
        bulk_summary.append(row)

    # Oxygen chemical potentials
    mu_o_o2 = compute_o2_reference(calc)
    # RuO2 (6 atoms = 2 fu) - Ru (2 atoms = 2 fu) => per fu diff / 2
    e_fu_ruo2 = bulk_energies["RuO2"] / (len(relaxed_bulks["RuO2"]) / 3.0)
    e_fu_ru = bulk_energies["Ru"] / len(relaxed_bulks["Ru"])
    mu_o_ruo2 = 0.5 * (e_fu_ruo2 - e_fu_ru)

    e_fu_moo2 = bulk_energies["MoO2"] / (len(relaxed_bulks["MoO2"]) / 3.0)
    e_fu_mo = bulk_energies["Mo"] / len(relaxed_bulks["Mo"])
    mu_o_moo2 = 0.5 * (e_fu_moo2 - e_fu_mo)

    mu_o_dict = {"O2_gas": mu_o_o2, "RuO2/Ru": mu_o_ruo2, "MoO2/Mo": mu_o_moo2}
    print(f"\n[ClosedLoop] Oxygen Chemical Potentials (CHGNet raw):")
    print(f"  mu_O(O2 gas)  = {mu_o_o2:.4f} eV/O")
    print(f"  mu_O(RuO2/Ru) = {mu_o_ruo2:.4f} eV/O  (Δ = {mu_o_ruo2 - mu_o_o2:+.3f} eV vs O2)")
    print(f"  mu_O(MoO2/Mo) = {mu_o_moo2:.4f} eV/O  (Δ = {mu_o_moo2 - mu_o_o2:+.3f} eV vs O2)")

    # Part 2: Supercell V_O^0
    vac_results = run_vacancy_study(calc, relaxed_bulks, mu_o_dict)
    vac_df = pd.DataFrame(vac_results)
    vac_df.to_csv(OUTPUTS_DIR / "closed_loop_vacancies.csv", index=False)

    # Part 3: Mg2+ vs Al3+ compensation in r-TiO2
    comp_res = run_mg_vs_al_compensation(calc, bulk_energies, relaxed_bulks)

    # Part 4: Zur-McGill interface mismatch
    iface_df = run_interface_mismatch(relaxed_bulks)
    iface_df.to_csv(OUTPUTS_DIR / "closed_loop_interfaces.csv", index=False)

    # Save full JSON
    full_out = {
        "bulk_summary": bulk_summary,
        "mu_o_ev": {k: round(v, 4) for k, v in mu_o_dict.items()},
        "vacancies": vac_results,
        "mg_vs_al_compensation": comp_res,
        "interfaces": iface_df.to_dict(orient="records"),
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    with open(OUTPUTS_DIR / "closed_loop_results.json", "w") as f:
        json.dump(full_out, f, indent=2)

    plot_closed_loop_figures(vac_df, comp_res, iface_df)
    print(f"\n[ClosedLoop] DONE in {full_out['total_elapsed_s']}s! Saved CSV/JSON/PNG outputs.")


if __name__ == "__main__":
    main()
