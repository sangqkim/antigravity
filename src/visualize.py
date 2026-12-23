"""Stage 5: Generate publication-grade matplotlib figures and dashboard JSON bundle."""

from __future__ import annotations

import json
import math
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES_DIR, OUTPUTS_DIR, REPORTS_DIR


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def plot_k_vs_eg_pareto(screened: pd.DataFrame, bench: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    # Background: all screened insulating oxides/dielectrics
    bg = screened[screened["eg_used"] <= 11.0]
    ax.scatter(
        bg["eg_used"], bg["k_static_used"],
        s=10, alpha=0.18, c="#94a3b8", label=f"Screened candidates (n={len(bg):,})", rasterized=True
    )

    # Highlight fab-clean Tier-A
    tier_a = bg[bg["is_tier_a"] & (bg["k_source"] == "ML-Ensemble")]
    dfpt_a = bg[bg["is_tier_a"] & (bg["k_source"] == "DFPT")]
    ax.scatter(
        tier_a["eg_used"], tier_a["k_static_used"],
        s=26, alpha=0.72, c="#0284c7", edgecolors="none",
        label=f"Tier-A fab-clean (ML-predicted, n={len(tier_a):,})"
    )
    ax.scatter(
        dfpt_a["eg_used"], dfpt_a["k_static_used"],
        s=46, alpha=0.92, c="#059669", marker="D", edgecolors="white", linewidths=0.4,
        label=f"Tier-A fab-clean (DFPT-verified, n={len(dfpt_a):,})"
    )

    # Plot classic empirical inverse trade-off trendline k ~ C / Eg^2.5 (Robertson guide)
    eg_line = np.linspace(2.0, 9.5, 100)
    k_guide = 1200.0 / (eg_line ** 2.3)
    ax.plot(eg_line, k_guide, "--", color="#f59e0b", linewidth=1.4, alpha=0.85, label="Empirical κ–Eg trade-off guide")

    # Target ultra-high-k window
    ax.axhline(50, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.75)
    ax.axvline(3.0, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.75)
    ax.fill_between([3.0, 10.5], 50, 450, color="#10b981", alpha=0.07, label="Target Ultra-High-κ window (κ≥50, Eg≥3 eV)")

    # Reference benchmarks
    ax.scatter(bench["eg_exp"], bench["k_exp"], s=110, c="#dc2626", marker="*", zorder=6, label="Experimental benchmarks")
    for _, r in bench.iterrows():
        ax.annotate(
            r["label"], (r["eg_exp"], r["k_exp"]),
            xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#7f1d1d"
        )

    # Label top 8 unique Tier-A candidates
    top_lbl = bg[bg["is_tier_a"]].drop_duplicates("reduced_formula").sort_values("dram_fom", ascending=False).head(8)
    for _, r in top_lbl.iterrows():
        ax.annotate(
            r["reduced_formula"], (r["eg_used"], r["k_static_used"]),
            xytext=(4, -10), textcoords="offset points", fontsize=7.5, color="#0f172a"
        )

    ax.set_yscale("log")
    ax.set_xlim(1.7, 10.2)
    ax.set_ylim(15, 450)
    ax.set_xlabel("Band Gap $E_g$ [eV]  (HSE > mBJ > ML-mBJ)")
    ax.set_ylabel("Static Dielectric Constant $\\kappa_{\\text{static}}$  (log scale)")
    ax.set_title("DRAM MIM Dielectric Design Space: $\\kappa_{\\text{static}}$ vs. Band Gap Trade-off", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    fig.savefig(FIGURES_DIR / "01_k_vs_eg_pareto.png")
    plt.close(fig)


def plot_ml_parity(parity: dict, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # 1. eps_ion_dft
    p1 = parity["eps_ion_dft"]
    y_t, y_p = np.array(p1["y_true_log"]), np.array(p1["y_pred_log"])
    is_ox = np.array(p1["is_oxide"])
    axes[0].scatter(y_t[~is_ox], y_p[~is_ox], s=8, alpha=0.25, c="#94a3b8", label="Other", rasterized=True)
    axes[0].scatter(y_t[is_ox], y_p[is_ox], s=10, alpha=0.5, c="#0284c7", label="Oxides", rasterized=True)
    lims = [0, max(y_t.max(), y_p.max()) * 1.03]
    axes[0].plot(lims, lims, "r--", lw=1.2)
    m = metrics["eps_ion_dft"]["metrics_log"]["ensemble"]
    axes[0].set_title(f"Ionic $\\varepsilon_{{\\mathrm{{ion}}}}$ (DFPT, n={len(y_t):,})\nR²={m['r2']:.3f} | ρ={m['spearman']:.3f} | MAE={m['mae']:.3f}", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("True $\\log_{10}(1+\\varepsilon_{\\mathrm{ion}})$")
    axes[0].set_ylabel("Predicted $\\log_{10}(1+\\varepsilon_{\\mathrm{ion}})$")
    axes[0].legend(fontsize=8)

    # 2. eps_total_dft
    p2 = parity["eps_total_dft"]
    y_t2, y_p2 = np.array(p2["y_true_log"]), np.array(p2["y_pred_log"])
    is_ox2 = np.array(p2["is_oxide"])
    axes[1].scatter(y_t2[~is_ox2], y_p2[~is_ox2], s=8, alpha=0.25, c="#94a3b8", label="Other", rasterized=True)
    axes[1].scatter(y_t2[is_ox2], y_p2[is_ox2], s=10, alpha=0.5, c="#059669", label="Oxides", rasterized=True)
    lims2 = [0.2, max(y_t2.max(), y_p2.max()) * 1.03]
    axes[1].plot(lims2, lims2, "r--", lw=1.2)
    m2 = metrics["eps_total_dft"]["metrics_log"]["ensemble"]
    axes[1].set_title(f"Total $\\varepsilon_{{\\mathrm{{static}}}}$ (DFPT, n={len(y_t2):,})\nR²={m2['r2']:.3f} | ρ={m2['spearman']:.3f} | MAE={m2['mae']:.3f}", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("True $\\log_{10}(1+\\varepsilon_{\\mathrm{total}})$")
    axes[1].set_ylabel("Predicted $\\log_{10}(1+\\varepsilon_{\\mathrm{total}})$")
    axes[1].legend(fontsize=8)

    # 3. eg_mbj_dft
    p3 = parity["eg_mbj_dft"]
    y_t3, y_p3 = np.array(p3["y_true"]), np.array(p3["y_pred"])
    is_ox3 = np.array(p3["is_oxide"])
    axes[2].scatter(y_t3[~is_ox3], y_p3[~is_ox3], s=8, alpha=0.25, c="#94a3b8", label="Other", rasterized=True)
    axes[2].scatter(y_t3[is_ox3], y_p3[is_ox3], s=10, alpha=0.5, c="#7c3aed", label="Oxides", rasterized=True)
    lims3 = [0, 13.5]
    axes[2].plot(lims3, lims3, "r--", lw=1.2)
    m3 = metrics["eg_mbj_dft"]["metrics_phys"]
    axes[2].set_title(f"mBJ Band Gap $E_g$ (n={metrics['eg_mbj_dft']['n_samples']:,})\nR²={m3['r2']:.3f} | ρ={m3['spearman']:.3f} | MAE={m3['mae']:.3f} eV", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("True $E_g^{\\mathrm{mBJ}}$ [eV]")
    axes[2].set_ylabel("Predicted $E_g^{\\mathrm{mBJ}}$ [eV]")
    axes[2].legend(fontsize=8)

    fig.suptitle("5-Fold GroupKFold (by formula) Ensemble CV Parity Plots", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / "02_ml_parity_plots.png")
    plt.close(fig)


def plot_feature_importance(metrics: dict) -> None:
    top_feats = metrics["eps_ion_dft"]["top_features"][:12][::-1]
    names = [x[0] for x in top_feats]
    vals = [x[1] for x in top_feats]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    colors = ["#0284c7" if n.startswith("dft_") else "#059669" for n in names]
    ax.barh(names, vals, color=colors, alpha=0.88)
    ax.set_xlabel("LightGBM Split Importance (5-fold average)")
    ax.set_title("Top Drivers of Ionic Dielectric Constant ($\\varepsilon_{\\mathrm{ion}}$)", fontweight="bold")
    fig.savefig(FIGURES_DIR / "03_feature_importance_eps_ion.png")
    plt.close(fig)


def plot_mlff_validation(mlff: pd.DataFrame) -> None:
    if mlff.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # 1. CHGNet K0 vs DFT K0 parity
    sub = mlff.dropna(subset=["dft_bulk_k_gpa", "mlff_bulk_k_gpa"])
    if len(sub) > 0:
        role_colors = {
            "Benchmark Anchor": "#dc2626",
            "Top DFPT-Verified": "#059669",
            "Novel ML-Discovered": "#0284c7",
        }
        for role, g in sub.groupby("panel_role"):
            axes[0].scatter(g["dft_bulk_k_gpa"], g["mlff_bulk_k_gpa"], s=75, c=role_colors.get(role, "#64748b"), label=role, edgecolors="white", lw=0.6)
            for _, r in g.iterrows():
                axes[0].annotate(r["reduced_formula"], (r["dft_bulk_k_gpa"], r["mlff_bulk_k_gpa"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
        mx = max(sub["dft_bulk_k_gpa"].max(), sub["mlff_bulk_k_gpa"].max()) * 1.12
        axes[0].plot([0, mx], [0, mx], "k--", lw=1.0, alpha=0.6)
        axes[0].set_xlabel("JARVIS-DFT Bulk Modulus $K_V$ [GPa]")
        axes[0].set_ylabel("CHGNet MLFF Bulk Modulus $K_0$ [GPa]")
        axes[0].set_title("MLFF vs. DFT Elastic Stiffness ($K_0$)", fontweight="bold")
        axes[0].legend(fontsize=8)

    # 2. Gamma-point lowest optical phonon frequency & stability
    sub_p = mlff.dropna(subset=["min_optical_freq_cm1"]).sort_values("min_optical_freq_cm1")
    y_pos = np.arange(len(sub_p))
    bar_colors = [
        "#059669" if s == "STABLE" else ("#f59e0b" if s == "SOFT_MODE_MARGINAL" else "#ef4444")
        for s in sub_p["phonon_status"]
    ]
    axes[1].barh(y_pos, sub_p["min_optical_freq_cm1"], color=bar_colors, alpha=0.88)
    axes[1].axvline(0, color="#0f172a", lw=1.0)
    axes[1].axvline(-15, color="#f59e0b", ls="--", lw=0.9, label="Numerical tol (-15 cm⁻¹)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{r.reduced_formula} (κ={r.k_static_used:.0f})" for r in sub_p.itertuples()], fontsize=8)
    axes[1].set_xlabel("Lowest Optical Γ-Phonon Frequency [cm⁻¹]")
    axes[1].set_title("CHGNet Dynamical Stability & Soft-Mode Screen", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle("CHGNet-0.4.2 Universal MLFF Atomistic Validation Panel", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / "04_mlff_validation.png")
    plt.close(fig)


def plot_doping_heatmap(doped: pd.DataFrame) -> None:
    # Show TiO2 & SrTiO3 & ZrO2 dopant response at x=0.10 (classic DRAM doping level)
    for host_name, fname in [("TiO2", "05_doping_tio2.png")]:
        sub = doped[(doped["host"] == host_name) & (doped["site"] == "Ti")]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="dopant", columns="x_frac", values="eot_min_rt_nm", aggfunc="min")
        piv = piv.clip(upper=1.5)
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis_r", vmin=0.15, vmax=0.90)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{int(round(c*100))}%" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iloc[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v < 0.45 else "black")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Predicted $\\mathrm{EOT}_{\\min}$ [nm] at $J \\leq 10^{-7}$ A/cm²")
        ax.set_xlabel("Dopant Concentration $x$ (cation mol%)")
        ax.set_ylabel("Dopant Element")
        ax.set_title(f"{host_name}-Based Solid Solution Scaling Map (Delta-Calibrated ML)", fontweight="bold")
        fig.savefig(FIGURES_DIR / fname)
        plt.close(fig)


def plot_eot_comparison(screened: pd.DataFrame, bench: pd.DataFrame) -> None:
    top_dfpt = screened[screened["is_tier_a"] & (screened["k_source"] == "DFPT")].drop_duplicates("reduced_formula").head(6)
    top_ml = screened[screened["is_tier_a"] & (screened["k_source"] == "ML-Ensemble")].drop_duplicates("reduced_formula").head(6)

    rows = []
    for _, r in bench[bench["formula"].isin(["HfO2", "ZrO2", "TiO2", "SrTiO3"])].iterrows():
        rows.append({"name": f"{r['label']} [Ref]", "rt": r["eot_min_rt_nm"], "hot": r["eot_min_85c_nm"], "grp": "Ref"})
    for _, r in top_dfpt.iterrows():
        rows.append({"name": f"{r['reduced_formula']} ({r['best_electrode']}) [DFPT]", "rt": r["eot_min_rt_nm"], "hot": r["eot_min_85c_nm"], "grp": "DFPT"})
    for _, r in top_ml.iterrows():
        rows.append({"name": f"{r['reduced_formula']} ({r['best_electrode']}) [ML]", "rt": r["eot_min_rt_nm"], "hot": r["eot_min_85c_nm"], "grp": "ML"})

    dfp = pd.DataFrame(rows)
    dfp = dfp[dfp["rt"] < 5.0].sort_values("rt", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    y = np.arange(len(dfp))
    h = 0.36
    ax.barh(y - h / 2, dfp["rt"], height=h, color="#0284c7", label="EOT_min @ 300 K (RT)")
    ax.barh(y + h / 2, dfp["hot"], height=h, color="#f97316", alpha=0.85, label="EOT_min @ 358 K (85 °C)")
    ax.axvline(0.50, color="#16a34a", ls="--", lw=1.1, label="Next-gen DRAM target (0.50 nm)")
    ax.axvline(0.35, color="#dc2626", ls=":", lw=1.1, label="Sub-0.35 nm stretch target")
    ax.set_yticks(y)
    ax.set_yticklabels(dfp["name"], fontsize=8.5)
    ax.set_xlabel("Minimum Achievable $\\mathrm{EOT}_{\\min}$ [nm] ($V_{\\mathrm{op}}=0.8$ V, $J \\leq 10^{-7}$ A/cm²)")
    ax.set_title("DRAM MIM Stack Scaling Comparison: Ideal EOT_min (RT vs. 85 °C)", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(FIGURES_DIR / "06_eot_scaling_comparison.png")
    plt.close(fig)


def build_summary_bundle() -> None:
    print("[Stage 5] Generating figures and structured JSON summary ...")
    screened = pd.read_parquet(DATA_PROCESSED / "dram_screened_all.parquet")
    bench = pd.read_csv(OUTPUTS_DIR / "benchmark_reference_stacks.csv")
    doped = pd.read_csv(OUTPUTS_DIR / "doped_solid_solutions.csv")
    with open(OUTPUTS_DIR / "ml_metrics.json") as f:
        metrics = json.load(f)
    with open(OUTPUTS_DIR / "ml_parity.json") as f:
        parity = json.load(f)

    mlff_path = OUTPUTS_DIR / "mlff_validation_results.csv"
    mlff = pd.read_csv(mlff_path) if mlff_path.exists() else pd.DataFrame()

    plot_k_vs_eg_pareto(screened, bench)
    plot_ml_parity(parity, metrics)
    plot_feature_importance(metrics)
    plot_mlff_validation(mlff)
    plot_doping_heatmap(doped)
    plot_eot_comparison(screened, bench)

    # Compact JSON summary for interactive web UI artifact
    tier_a = screened[screened["is_tier_a"]].drop_duplicates("reduced_formula").reset_index(drop=True)
    bundle = {
        "counts": {
            "jarvis_total_raw": 93902,
            "screened_insulators_evaluated": int(len(screened)),
            "tier_a_unique": int(len(tier_a)),
            "ultra_high_k_tier_a": int(tier_a["is_ultra_high_k"].sum()),
            "dfpt_verified_tier_a": int((tier_a["k_source"] == "DFPT").sum()),
            "doped_explored": int(len(doped)),
            "mlff_validated": int(len(mlff)),
            "mlff_stable": int((mlff["phonon_status"] == "STABLE").sum()) if not mlff.empty else 0,
        },
        "ml_metrics": {
            k: {
                "n_samples": v.get("n_samples"),
                "cv_scheme": v.get("cv_scheme"),
                "log_r2": v.get("metrics_log", {}).get("ensemble", {}).get("r2"),
                "log_spearman": v.get("metrics_log", {}).get("ensemble", {}).get("spearman"),
                "log_mae": v.get("metrics_log", {}).get("ensemble", {}).get("mae"),
                "phys_r2": v.get("metrics_phys", {}).get("r2"),
                "phys_mae": v.get("metrics_phys", {}).get("mae"),
                "phys_spearman": v.get("metrics_phys", {}).get("spearman"),
            }
            for k, v in metrics.items()
        },
        "benchmarks": bench.to_dict(orient="records"),
        "top_candidates": tier_a.head(40)[[
            "jid", "reduced_formula", "chem_family", "mat_class", "spg_symbol",
            "k_static_used", "k_source", "eps_inf_used", "eg_used", "eg_source",
            "ehull", "best_electrode", "phi_barrier_ev", "eot_min_rt_nm",
            "eot_min_85c_nm", "eot_tin_nm", "eot_ru_nm", "eot_ruo2_nm",
            "isotropy", "redox_margin_ev_per_o", "dram_fom", "has_hygroscopic_el",
            "k_uncert_log10", "j_6nm_rt_a_cm2"
        ]].round(4).to_dict(orient="records"),
        "scatter_points": pd.concat([
            tier_a.head(220),
            screened[~screened["is_tier_a"]].sample(min(400, len(screened[~screened["is_tier_a"]])), random_state=42),
        ])[["reduced_formula", "k_static_used", "eg_used", "eot_min_rt_nm", "is_tier_a", "k_source", "chem_family", "dram_fom"]].round(3).to_dict(orient="records"),
        "mlff_results": mlff.drop(columns=["optical_freqs_cm1"], errors="ignore").round(4).to_dict(orient="records") if not mlff.empty else [],
        "top_doped": doped.head(35)[[
            "label", "host", "site", "dopant", "x_frac", "formula",
            "k_est_delta", "eg_est_delta", "delta_eg_ev", "best_electrode",
            "eot_min_rt_nm", "delta_eot_vs_host_nm", "doping_fom"
        ]].round(4).to_dict(orient="records"),
        "feature_importance": metrics["eps_ion_dft"]["top_features"][:12],
    }

    with open(OUTPUTS_DIR / "dashboard_data.json", "w") as f:
        json.dump(bundle, f)
    print(f"[Stage 5] Saved 6 PNG figures to {FIGURES_DIR} and dashboard_data.json")


if __name__ == "__main__":
    build_summary_bundle()
