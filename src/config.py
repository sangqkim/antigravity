"""Configuration constants for the DRAM MIM ultra-high-k discovery pipeline."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
STRUCTURES_DIR = OUTPUTS_DIR / "structures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

for d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, STRUCTURES_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

JARVIS_ZIP = DATA_RAW / "jdft_3d-9-24-2025.json.zip"
JARVIS_2022_ZIP = DATA_RAW / "jdft_3d-12-12-2022.json.zip"
MATBENCH_DIELEC_GZ = DATA_RAW / "matbench_dielectric.json.gz"

# DRAM MIM Stack Operating Specifications (IRDS / 2025-2026 advanced node targets)
DRAM_SPECS = {
    "v_op": 0.8,                 # Operating stress voltage [V]
    "j_max": 1.0e-7,             # Target max leakage current density [A/cm^2]
    "t_phys_ref_nm": 6.0,        # Reference physical thickness [nm]
    "t_min_nm": 2.0,             # Min thickness sweep [nm]
    "t_max_nm": 25.0,            # Max thickness sweep [nm]
    "temp_rt_k": 300.0,          # Room temperature [K]
    "temp_hot_k": 358.15,        # 85 C DRAM refresh spec [K]
    "eps_sio2": 3.9,             # SiO2 dielectric constant for EOT conversion
    "dead_layer_t_nm": 0.0,      # Optional interfacial dead layer (set >0 in sensitivity study)
    "dead_layer_k": 15.0,        # Interfacial dead layer permittivity
    "min_k_high": 30.0,          # High-k threshold
    "min_k_ultra": 50.0,         # Ultra-high-k threshold
    "min_eg_ev": 2.5,            # Minimum usable band gap [eV] (mBJ / corrected scale)
    "ideal_eg_ev": 3.5,          # Ideal band gap for leakage suppression [eV]
    "max_ehull_ev": 0.10,        # Max energy above convex hull [eV/atom]
    "ideal_ehull_ev": 0.03,      # Ideal thermodynamic stability [eV/atom]
}

# Electrode work functions [eV] and oxygen scavenging proxy enthalpy [eV per O atom]
# (More negative = stronger oxygen affinity / higher tendency to reduce dielectric)
ELECTRODES = {
    "TiN": {"work_function_ev": 4.50, "ox_affinity_ev_per_o": -4.90, "desc": "Industry standard ALD electrode"},
    "W": {"work_function_ev": 4.55, "ox_affinity_ev_per_o": -3.05, "desc": "Low-R metal electrode"},
    "Mo": {"work_function_ev": 4.60, "ox_affinity_ev_per_o": -3.06, "desc": "Next-gen Ru alternative"},
    "Ru": {"work_function_ev": 4.70, "ox_affinity_ev_per_o": -1.58, "desc": "Noble metal (TiO2/STO compatible)"},
    "RuO2": {"work_function_ev": 5.10, "ox_affinity_ev_per_o": -0.20, "desc": "Ultra-high-WF conductive oxide"},
}

# Element classification for semiconductor fab compatibility
TOXIC_RADIOACTIVE = {
    "Pb", "Cd", "Hg", "Tl", "As", "Be", "U", "Th", "Po", "Ra",
    "Ac", "Pa", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Tc", "Pm", "Rn", "Fr", "At",
}
NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe"}
HALOGENS_EXCLUDED_OXIDE_SCREEN = {"I", "Br", "Cl"}  # Allowed in separate checks, penalized for oxide stability
MOBILE_ION_RISK = {"Li", "Na", "K", "Rb", "Cs", "Cu", "Ag", "Au"}
PRECIOUS_SCARCE = {"Pt", "Pd", "Ir", "Rh", "Au", "Ag", "Os", "Re", "Ru"}
HYGROSCOPIC_RISK = {"La", "Ce", "Pr", "Nd", "Sm", "Gd", "Ba", "Sr", "Ca", "Mg"}  # Moderate risk note

# ALD-mature / DRAM-fab-friendly cations (high precursor readiness)
ALD_MATURE_CATIONS = {
    "Si", "Al", "Hf", "Zr", "Ti", "Ta", "Nb", "Y", "La", "Sr", "Ba",
    "Ca", "Mg", "Sc", "Gd", "Lu", "Er", "Yb", "Dy", "Sm", "Nd", "Ce",
    "Zn", "Ga", "In", "Sn", "W", "Mo", "V", "Ge", "B", "Bi", "Sb", "Cr",
}

# Experimental reference benchmark materials for validation & Pareto charts
BENCHMARK_MATERIALS = [
    {"formula": "SiO2", "label": "SiO2 (ref)", "k_exp": 3.9, "eps_inf_exp": 2.13, "eg_exp": 9.0, "notes": "Standard gate/EOT ref"},
    {"formula": "Al2O3", "label": "Al2O3", "k_exp": 9.0, "eps_inf_exp": 3.1, "eg_exp": 8.8, "notes": "Leakage barrier in ZAZ"},
    {"formula": "HfO2", "label": "m/t-HfO2", "k_exp": 25.0, "eps_inf_exp": 4.2, "eg_exp": 5.6, "notes": "Legacy high-k"},
    {"formula": "Ta2O5", "label": "Ta2O5", "k_exp": 25.0, "eps_inf_exp": 4.8, "eg_exp": 4.4, "notes": "Early DRAM high-k"},
    {"formula": "ZrO2", "label": "t-ZrO2", "k_exp": 38.0, "eps_inf_exp": 4.8, "eg_exp": 5.4, "notes": "Current DRAM ZAZ workhorse"},
    {"formula": "TiO2", "label": "r-TiO2", "k_exp": 110.0, "eps_inf_exp": 6.8, "eg_exp": 3.05, "notes": "Rutile (high k, Schottky limited)"},
    {"formula": "SrTiO3", "label": "SrTiO3", "k_exp": 95.0, "eps_inf_exp": 5.4, "eg_exp": 3.25, "notes": "Thin-film STO (~80-120)"},
]

# Pauling / Mulliken electronegativity [eV] for Butler-Ginley band edge estimate
MULLIKEN_CHI_EV = {
    "H": 7.17, "Li": 3.01, "Be": 4.90, "B": 4.29, "C": 6.27, "N": 7.30, "O": 7.54, "F": 10.41,
    "Na": 2.85, "Mg": 3.75, "Al": 3.23, "Si": 4.77, "P": 5.62, "S": 6.22, "Cl": 8.30,
    "K": 2.42, "Ca": 2.20, "Sc": 3.34, "Ti": 3.45, "V": 3.60, "Cr": 3.72, "Mn": 3.72, "Fe": 4.06,
    "Co": 4.30, "Ni": 4.40, "Cu": 4.48, "Zn": 4.45, "Ga": 3.20, "Ge": 4.60, "As": 5.30, "Se": 5.89,
    "Br": 7.59, "Rb": 2.34, "Sr": 2.00, "Y": 3.19, "Zr": 3.64, "Nb": 4.00, "Mo": 3.90, "Ru": 4.50,
    "Rh": 4.30, "Pd": 4.45, "Ag": 4.44, "Cd": 4.33, "In": 3.10, "Sn": 4.30, "Sb": 4.85, "Te": 5.49,
    "I": 6.76, "Cs": 2.18, "Ba": 2.40, "La": 3.10, "Ce": 3.16, "Pr": 3.13, "Nd": 3.14, "Sm": 3.15,
    "Eu": 3.12, "Gd": 3.15, "Tb": 3.16, "Dy": 3.17, "Ho": 3.18, "Er": 3.19, "Tm": 3.20, "Yb": 3.21,
    "Lu": 3.22, "Hf": 3.80, "Ta": 4.11, "W": 4.40, "Re": 4.02, "Os": 4.90, "Ir": 5.40, "Pt": 5.60,
    "Au": 5.77, "Hg": 4.91, "Tl": 3.20, "Pb": 3.90, "Bi": 4.69,
}

# Shannon effective ionic radii [A] (6-coord typical oxidation states) for tolerance / polarizability features
SHANNON_RADIUS_A = {
    "Li": 0.76, "Be": 0.45, "B": 0.27, "C": 0.16, "N": 1.46, "O": 1.40, "F": 1.33,
    "Na": 1.02, "Mg": 0.72, "Al": 0.535, "Si": 0.40, "P": 0.38, "S": 1.84, "Cl": 1.81,
    "K": 1.38, "Ca": 1.00, "Sc": 0.745, "Ti": 0.605, "V": 0.54, "Cr": 0.615, "Mn": 0.645,
    "Fe": 0.645, "Co": 0.61, "Ni": 0.69, "Cu": 0.73, "Zn": 0.74, "Ga": 0.62, "Ge": 0.53,
    "As": 0.46, "Se": 1.98, "Br": 1.96, "Rb": 1.52, "Sr": 1.18, "Y": 0.90, "Zr": 0.72,
    "Nb": 0.64, "Mo": 0.59, "Ru": 0.62, "Rh": 0.665, "Pd": 0.86, "Ag": 1.15, "Cd": 0.95,
    "In": 0.80, "Sn": 0.69, "Sb": 0.60, "Te": 2.21, "I": 2.20, "Cs": 1.67, "Ba": 1.35,
    "La": 1.032, "Ce": 0.87, "Pr": 0.99, "Nd": 0.983, "Sm": 0.958, "Eu": 0.947, "Gd": 0.938,
    "Tb": 0.923, "Dy": 0.912, "Ho": 0.901, "Er": 0.89, "Tm": 0.88, "Yb": 0.868, "Lu": 0.861,
    "Hf": 0.71, "Ta": 0.64, "W": 0.60, "Re": 0.55, "Os": 0.63, "Ir": 0.625, "Pt": 0.625,
    "Au": 0.85, "Bi": 1.03,
}
