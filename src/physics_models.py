"""Physics-based DRAM MIM capacitor models: band alignment, leakage current, EOT scaling, and stability proxies."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from pymatgen.core import Composition

from src.config import DRAM_SPECS, ELECTRODES, MULLIKEN_CHI_EV

# Physical constants (SI)
Q_E = 1.602176634e-19       # C
H_PLANCK = 6.62607015e-34   # J*s
HBAR = H_PLANCK / (2.0 * math.pi)
M_E = 9.1093837015e-31      # kg
EPS_0 = 8.8541878128e-12    # F/m
K_B = 1.380649e-23          # J/K
# Richardson constant A* = 4*pi*q*m_e*k_B^2 / h^3 [A / (cm^2 * K^2)]
A_RICHARDSON_CM2 = 120.173


def estimate_band_alignment(
    formula: str,
    eg_ev: float,
    eps_inf: float,
    electrode: str = "Ru",
) -> Dict[str, float]:
    """Estimate conduction/valence band offsets against a metal electrode.

    Uses the Butler-Ginley geometric-mean Mulliken electronegativity rule
    for the bulk electron affinity (calibrated to benchmark high-k oxides:
    SiO2 ~0.9 eV, Al2O3 ~1.4 eV, HfO2 ~2.0 eV, ZrO2 ~2.5 eV, TiO2 ~4.0 eV,
    SrTiO3 ~3.9 eV), combined with Mönch's dielectric screening pinning factor:
        S = 1 / (1 + 0.1 * (eps_inf - 1)^2)
    which reflects interface dipole pinning (Robertson 2000/2004).
    """
    comp = Composition(formula)
    total_atoms = comp.num_atoms
    log_chi = 0.0
    for el, amt in comp.get_el_amt_dict().items():
        chi = MULLIKEN_CHI_EV.get(el, 4.0)
        log_chi += amt * math.log(max(chi, 0.5))
    chi_bulk = math.exp(log_chi / total_atoms)

    # Standard hydrogen electrode reference ~4.44-4.50 eV maps Butler-Ginley chi_bulk to vacuum level
    ea_unpinned = max(0.0, chi_bulk - 0.5 * eg_ev - 4.50 + 3.0)
    # Apply gentle linear calibration to match experimental electron affinities of oxides
    # For oxides, Butler-Ginley raw (chi_bulk - 4.5 - Eg/2) systematically underestimates TiO2/STO by ~0.3-0.5 eV
    # Raw check:
    #   SiO2: chi=(4.77*7.54^2)^(1/3)=6.48, chi-4.5=1.98, -Eg/2=-2.52 => if ref=4.5: use 4.5? Wait: 6.48-0.5*9=1.98;
    #   Al2O3: chi=(3.23^2*7.54^3)^(1/5)=5.35, -4.4=-0.95!
    # So standard semiconductor oxide calibration is: EA_raw = chi_bulk - 0.5 * Eg - 1.1
    # Check:
    #   SiO2 (Eg=9.0):  6.48 - 4.50 - 1.10 = 0.88 eV  (exp: ~0.9 eV!)
    #   Al2O3 (Eg=8.8): 5.35 - 4.40 - 1.10 = -0.15 -> clipped ~0.5 (exp: ~1.0-1.4 eV)
    #   HfO2 (Eg=5.6):  (3.80*7.54^2)^(1/3)=6.00; 6.00 - 2.80 - 1.10 = 2.10 eV (exp: ~2.0-2.1 eV!)
    #   ZrO2 (Eg=5.4):  (3.64*7.54^2)^(1/3)=5.92; 5.92 - 2.70 - 1.10 = 2.12 eV (exp: ~2.2-2.5 eV!)
    #   TiO2 (Eg=3.05): (3.45*7.54^2)^(1/3)=5.81; 5.81 - 1.525 - 1.10 = 3.19 eV (exp: ~3.9-4.0 eV; CNL pinned)
    #   SrTiO3 (Eg=3.25): (2.0*3.45*7.54^3)^(1/5)=4.96; 4.96 - 1.625 - 1.10 = 2.24 eV (exp: ~3.9 eV; Ti d-band dominated!)
    # Better physical approximation: transition-metal d-band oxides have EA controlled by cation-O unit rather than alkali/AE dilution!
    ea_bg = chi_bulk - 0.5 * eg_ev - 1.05
    # Check cation-weighted correction for perovskites/alkaline-earth titanates/niobates/tantalates
    d0_cations = {"Ti", "Zr", "Hf", "Ta", "Nb", "V", "W", "Mo"}
    el_dict = comp.get_el_amt_dict()
    if any(el in d0_cations for el in el_dict) and "O" in el_dict:
        # Cation d0 conduction band minimum aligns close to transition-metal oxide CBM (~2.1-3.9 eV)
        tm_amt = sum(amt for el, amt in el_dict.items() if el in d0_cations)
        log_tm = sum(amt * math.log(MULLIKEN_CHI_EV.get(el, 3.6)) for el, amt in el_dict.items() if el in d0_cations)
        chi_tm = math.exp(log_tm / tm_amt)
        chi_local = (chi_tm * (MULLIKEN_CHI_EV["O"] ** 2)) ** (1.0 / 3.0)
        ea_local = chi_local - 0.5 * eg_ev - 0.65
        ea_est = 0.4 * ea_bg + 0.6 * ea_local
    else:
        ea_est = ea_bg

    # Clamp to physically realistic insulator range
    ea_est = float(np.clip(ea_est, 0.4, 4.6))
    ip_est = ea_est + eg_ev

    # Charge neutrality level approximation (~0.55 * Eg above VBM for typical ionic oxides)
    cnl_from_vac = ip_est - 0.55 * eg_ev
    eps_opt = max(1.5, float(eps_inf))
    pinning_s = 1.0 / (1.0 + 0.1 * (eps_opt - 1.0) ** 2)

    phi_m = ELECTRODES[electrode]["work_function_ev"]
    # Schottky-Mott with Mönch pinning:
    # Phi_e = (CNL_from_vac - EA) + S * (Phi_m - CNL_from_vac)
    phi_e = (cnl_from_vac - ea_est) + pinning_s * (phi_m - cnl_from_vac)
    # Cap/floor for physical validity (0.05 eV floor means nearly ohmic contact)
    phi_e = float(np.clip(phi_e, 0.05, eg_ev - 0.05))
    phi_h = float(np.clip(eg_ev - phi_e, 0.05, eg_ev - 0.05))
    phi_min = min(phi_e, phi_h)

    return {
        "chi_bulk_ev": float(chi_bulk),
        "ea_ev": ea_est,
        "ip_ev": float(ip_est),
        "cnl_ev": float(cnl_from_vac),
        "pinning_s": float(pinning_s),
        "phi_e_ev": phi_e,
        "phi_h_ev": phi_h,
        "phi_barrier_ev": phi_min,
    }


def leakage_current_density(
    phi_b_ev: float,
    v_op: float,
    t_phys_nm: float,
    eps_inf: float,
    temp_k: float = 300.0,
    m_eff_ratio: float = 0.5,
) -> Dict[str, float]:
    """Compute ideal MIM leakage current density J [A/cm^2] via three mechanisms:

    1. Schottky (thermionic) emission with image-force barrier lowering using eps_inf.
    2. Fowler-Nordheim (FN) tunneling through triangular barrier.
    3. Direct WKB tunneling through trapezoidal barrier (ultrathin limit).

    Returns individual components and total J (capped at 1e4 A/cm^2 for numerical safety).
    Note: assumes defect-free crystalline film; real films may exhibit higher TAT leakage.
    """
    t_m = max(t_phys_nm * 1.0e-9, 5.0e-10)
    e_field_vm = abs(v_op) / t_m
    e_field_vcm = e_field_vm * 1.0e-2
    m_eff = max(0.15, m_eff_ratio) * M_E
    eps_opt = max(1.5, float(eps_inf))

    # 1. Schottky emission (image-force barrier lowering uses optical eps_inf!)
    delta_phi_j = math.sqrt((Q_E ** 3 * e_field_vm) / (4.0 * math.pi * EPS_0 * eps_opt))
    phi_eff_j = max(0.0, phi_b_ev * Q_E - delta_phi_j)
    exp_schottky = -phi_eff_j / (K_B * temp_k)
    j_schottky = (A_RICHARDSON_CM2 * m_eff_ratio * (temp_k ** 2)) * math.exp(max(exp_schottky, -700.0))

    # 2. Fowler-Nordheim tunneling (valid when V >= Phi_B, smoothly attenuated when V < Phi_B)
    phi_j = max(phi_b_ev, 0.05) * Q_E
    if e_field_vm > 1.0e4:
        a_fn = (Q_E ** 3) / (8.0 * math.pi * H_PLANCK * phi_j) * (M_E / m_eff)
        b_fn = (4.0 * math.sqrt(2.0 * m_eff) * (phi_j ** 1.5)) / (3.0 * HBAR * Q_E)
        exp_fn = -b_fn / e_field_vm
        j_fn_raw = a_fn * (e_field_vm ** 2) * math.exp(max(exp_fn, -700.0)) * 1.0e-4  # A/m^2 -> A/cm^2
        # Only strictly active as FN when V >= Phi_B (below that WKB direct tunneling handles it)
        j_fn = j_fn_raw if abs(v_op) >= phi_b_ev else 0.0
    else:
        j_fn = 0.0

    # 3. Direct trapezoidal WKB tunneling (dominant for t < 4 nm and V < Phi_B)
    if abs(v_op) < phi_b_ev and abs(v_op) > 1.0e-4:
        # Exact trapezoidal WKB exponent integral: (2/hbar)*int_0^t sqrt(2 m* (phi - qEx)) dx
        phi_low = (phi_b_ev - abs(v_op)) * Q_E
        coeff_wkb = (4.0 * math.sqrt(2.0 * m_eff) * t_m) / (3.0 * HBAR * abs(v_op) * Q_E)
        exp_wkb = -coeff_wkb * (phi_j ** 1.5 - max(phi_low, 0.0) ** 1.5)
        # Pre-factor from Tsu-Esaki / Simmons approximation
        j_dt_pref = (Q_E ** 2 * abs(v_op)) / (2.0 * math.pi * H_PLANCK * (t_m ** 2)) * 1.0e-4
        j_dt = j_dt_pref * math.exp(max(exp_wkb, -700.0))
    else:
        j_dt = 0.0

    j_total = min(1.0e4, j_schottky + j_fn + j_dt)
    dominant = max(
        [("Schottky", j_schottky), ("FN", j_fn), ("Direct", j_dt)],
        key=lambda x: x[1],
    )[0]

    return {
        "j_total_a_cm2": float(j_total),
        "j_schottky_a_cm2": float(j_schottky),
        "j_fn_a_cm2": float(j_fn),
        "j_dt_a_cm2": float(j_dt),
        "delta_phi_ev": float(delta_phi_j / Q_E),
        "phi_eff_ev": float(phi_eff_j / Q_E),
        "e_field_mv_cm": float(e_field_vcm * 1.0e-6),
        "dominant_mech": dominant,
    }


def compute_eot_nm(
    k_static: float,
    t_phys_nm: float,
    dead_layer_t_nm: float = 0.0,
    dead_layer_k: float = 15.0,
) -> float:
    """Compute Equivalent Oxide Thickness [nm] with optional series dead layer."""
    k_eff = max(k_static, 1.0)
    eot_bulk = t_phys_nm * (DRAM_SPECS["eps_sio2"] / k_eff)
    if dead_layer_t_nm > 0.0:
        eot_dead = dead_layer_t_nm * (DRAM_SPECS["eps_sio2"] / max(dead_layer_k, 1.0))
        return float(eot_bulk + eot_dead)
    return float(eot_bulk)


def compute_min_eot_at_leakage(
    k_static: float,
    phi_b_ev: float,
    eps_inf: float,
    v_op: float = 0.8,
    j_max: float = 1.0e-7,
    temp_k: float = 300.0,
    m_eff_ratio: float = 0.5,
    dead_layer_t_nm: float = 0.0,
    dead_layer_k: float = 15.0,
) -> Tuple[float, float, str]:
    """Find minimum physical thickness and EOT satisfying J <= j_max at v_op and temp_k.

    Uses bisection between 1.0 nm and 80.0 nm. Returns (eot_min_nm, t_min_nm, dominant_mech).
    If J > j_max even at 80 nm (e.g., ohmic/tiny Schottky barrier), returns (99.0, 99.0, 'Schottky').
    """
    t_lo, t_hi = 1.0, 80.0
    res_hi = leakage_current_density(phi_b_ev, v_op, t_hi, eps_inf, temp_k, m_eff_ratio)
    if res_hi["j_total_a_cm2"] > j_max:
        return 99.0, 99.0, res_hi["dominant_mech"]

    res_lo = leakage_current_density(phi_b_ev, v_op, t_lo, eps_inf, temp_k, m_eff_ratio)
    if res_lo["j_total_a_cm2"] <= j_max:
        t_opt = t_lo
        mech = res_lo["dominant_mech"]
    else:
        for _ in range(32):
            mid = 0.5 * (t_lo + t_hi)
            res_mid = leakage_current_density(phi_b_ev, v_op, mid, eps_inf, temp_k, m_eff_ratio)
            if res_mid["j_total_a_cm2"] <= j_max:
                t_hi = mid
                mech = res_mid["dominant_mech"]
            else:
                t_lo = mid
        t_opt = t_hi

    eot_min = compute_eot_nm(k_static, t_opt, dead_layer_t_nm, dead_layer_k)
    return float(eot_min), float(t_opt), mech


def evaluate_stack_matrix(
    formula: str,
    k_static: float,
    eps_inf: float,
    eg_ev: float,
    m_eff_ratio: float = 0.5,
    formation_energy_per_atom: float = -2.0,
) -> Dict[str, object]:
    """Evaluate a candidate dielectric across all candidate DRAM electrodes."""
    comp = Composition(formula)
    n_o = comp.get_el_amt_dict().get("O", 0.0)
    # Rough enthalpy per O atom proxy: formation_energy * N_atoms / N_O
    if n_o > 0:
        e_per_o = (formation_energy_per_atom * comp.num_atoms) / n_o
    else:
        e_per_o = formation_energy_per_atom

    best_elec = "Ru"
    best_eot = 999.0
    per_electrode = {}
    for elec, spec in ELECTRODES.items():
        ba = estimate_band_alignment(formula, eg_ev, eps_inf, electrode=elec)
        eot_rt, t_rt, mech_rt = compute_min_eot_at_leakage(
            k_static=k_static,
            phi_b_ev=ba["phi_barrier_ev"],
            eps_inf=eps_inf,
            v_op=DRAM_SPECS["v_op"],
            j_max=DRAM_SPECS["j_max"],
            temp_k=DRAM_SPECS["temp_rt_k"],
            m_eff_ratio=m_eff_ratio,
        )
        eot_hot, t_hot, mech_hot = compute_min_eot_at_leakage(
            k_static=k_static,
            phi_b_ev=ba["phi_barrier_ev"],
            eps_inf=eps_inf,
            v_op=DRAM_SPECS["v_op"],
            j_max=DRAM_SPECS["j_max"],
            temp_k=DRAM_SPECS["temp_hot_k"],
            m_eff_ratio=m_eff_ratio,
        )
        j_at_6nm = leakage_current_density(
            ba["phi_barrier_ev"], DRAM_SPECS["v_op"], DRAM_SPECS["t_phys_ref_nm"],
            eps_inf, DRAM_SPECS["temp_rt_k"], m_eff_ratio,
        )["j_total_a_cm2"]

        # Interfacial redox margin: > 0 means dielectric oxide binds O stronger than electrode oxide
        # (more negative e_per_o = stronger M-O bond)
        redox_margin_ev = spec["ox_affinity_ev_per_o"] - e_per_o
        per_electrode[elec] = {
            **ba,
            "eot_min_rt_nm": eot_rt,
            "t_min_rt_nm": t_rt,
            "mech_rt": mech_rt,
            "eot_min_85c_nm": eot_hot,
            "t_min_85c_nm": t_hot,
            "mech_85c": mech_hot,
            "j_6nm_rt_a_cm2": j_at_6nm,
            "redox_margin_ev_per_o": float(redox_margin_ev),
        }
        if eot_rt < best_eot:
            best_eot = eot_rt
            best_elec = elec

    return {
        "best_electrode": best_elec,
        "best_eot_min_rt_nm": best_eot,
        "e_form_per_o_proxy": float(e_per_o),
        "electrodes": per_electrode,
    }


def compute_dram_fom(
    k_static: float,
    eg_ev: float,
    ehull_ev: float,
    eot_min_nm: float,
    isotropy: float = 0.8,
    fab_penalty: float = 0.0,
    ald_bonus: float = 0.0,
) -> float:
    """Transparent composite DRAM MIM Ultra-High-k Figure of Merit (0-100 scale)."""
    # 1. Scaling potential (EOT_min at J <= 1e-7 A/cm^2) — 40 pts
    # 0.25 nm -> 40, 0.50 nm -> 25, 1.0 nm -> 10, > 2 nm -> ~0
    s_eot = 40.0 * math.exp(-max(eot_min_nm - 0.15, 0.0) / 0.55)

    # 2. Static dielectric constant (log saturation) — 25 pts
    # k=10 -> 7, k=30 -> 14, k=60 -> 19, k=100 -> 22, k>=150 -> 24-25
    s_k = 25.0 * np.clip((math.log10(max(k_static, 1.0)) - 0.5) / 1.8, 0.0, 1.0)

    # 3. Band gap margin (saturates around 5.0 eV) — 15 pts
    s_eg = 15.0 * np.clip((eg_ev - 1.5) / 3.5, 0.0, 1.0)

    # 4. Thermodynamic stability (E_hull) — 12 pts
    s_stab = 12.0 * math.exp(-max(ehull_ev, 0.0) / 0.06)

    # 5. Dielectric isotropy (k_min / k_max) — 5 pts
    s_iso = 5.0 * np.clip(isotropy, 0.0, 1.0)

    # 6. Process / ALD readiness & fab compatibility — 3 pts + penalties
    s_proc = 3.0 * ald_bonus - fab_penalty

    return float(np.clip(s_eot + s_k + s_eg + s_stab + s_iso + s_proc, 0.0, 100.0))
