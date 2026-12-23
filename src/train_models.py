"""Stage 2: Train multi-property ML models with grouped CV, ensemble uncertainty, and physics features."""

from __future__ import annotations

import json
import math
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from src.config import DATA_PROCESSED, MODELS_DIR, OUTPUTS_DIR


def _chemsys(elements_str: str) -> str:
    return "-".join(sorted(str(elements_str).split(",")))


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic)
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": rho}


def train_ensemble_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    task_name: str,
    n_splits: int = 5,
    log_transform: bool = False,
) -> Dict[str, object]:
    """Train LightGBM + ExtraTrees + HistGBR 5-fold GroupKFold ensemble."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_lgb = np.zeros(len(y))
    oof_et = np.zeros(len(y))
    oof_hgb = np.zeros(len(y))
    lgb_models = []
    et_models = []
    hgb_models = []

    X_np = X.to_numpy(dtype=np.float32)
    y_target = np.log10(np.clip(y, 1e-6, None) + 1.0) if log_transform else y.copy()

    importances = np.zeros(X.shape[1])

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_np, y_target, groups)):
        X_tr, y_tr = X_np[tr_idx], y_target[tr_idx]
        X_va, y_va = X_np[va_idx], y_target[va_idx]

        # 1. LightGBM
        m_lgb = lgb.LGBMRegressor(
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_samples=12,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42 + fold,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_lgb[va_idx] = m_lgb.predict(X_va)
        lgb_models.append(m_lgb)
        importances += m_lgb.feature_importances_ / n_splits

        # 2. ExtraTrees (strong variance reduction & smooth uncertainty)
        m_et = ExtraTreesRegressor(
            n_estimators=180,
            max_features=0.5,
            min_samples_leaf=2,
            random_state=100 + fold,
            n_jobs=4,
        )
        m_et.fit(X_tr, y_tr)
        oof_et[va_idx] = m_et.predict(X_va)
        et_models.append(m_et)

        # 3. HistGradientBoosting
        m_hgb = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=200 + fold,
        )
        m_hgb.fit(X_tr, y_tr)
        oof_hgb[va_idx] = m_hgb.predict(X_va)
        hgb_models.append(m_hgb)

    oof_ens = 0.50 * oof_lgb + 0.25 * oof_et + 0.25 * oof_hgb
    oof_std = np.std(np.vstack([oof_lgb, oof_et, oof_hgb]), axis=0)

    metrics_log = {
        "lgb": _eval_metrics(y_target, oof_lgb),
        "et": _eval_metrics(y_target, oof_et),
        "hgb": _eval_metrics(y_target, oof_hgb),
        "ensemble": _eval_metrics(y_target, oof_ens),
    }

    if log_transform:
        y_pred_phys = np.clip(10.0 ** oof_ens - 1.0, 0.0, None)
        metrics_phys = _eval_metrics(y, y_pred_phys)
        # Also compute oxide-subset metrics later in caller
    else:
        y_pred_phys = oof_ens
        metrics_phys = metrics_log["ensemble"]

    top_imp = sorted(
        zip(X.columns.tolist(), importances.tolist()),
        key=lambda t: t[1],
        reverse=True,
    )[:20]

    print(f"\n[Stage 2] === {task_name} (n={len(y):,}, 5-fold GroupKFold) ===")
    for k, m in metrics_log.items():
        tag = "log10(1+y)" if log_transform else "raw"
        print(f"  {k:10s} ({tag}): MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}, R2={m['r2']:.4f}, Spearman={m['spearman']:.4f}")
    if log_transform:
        print(f"  ensemble   (linear):     MAE={metrics_phys['mae']:.2f}, RMSE={metrics_phys['rmse']:.2f}, R2={metrics_phys['r2']:.4f}, Spearman={metrics_phys['spearman']:.4f}")
    print(f"  Top 6 features: {', '.join(f'{n}({v:.0f})' for n, v in top_imp[:6])}")

    bundle = {
        "task_name": task_name,
        "feature_cols": X.columns.tolist(),
        "log_transform": log_transform,
        "lgb_models": lgb_models,
        "et_models": et_models,
        "hgb_models": hgb_models,
        "metrics_log": metrics_log,
        "metrics_phys": metrics_phys,
        "top_features": top_imp,
    }
    joblib.dump(bundle, MODELS_DIR / f"{task_name}.joblib", compress=3)

    return {
        "bundle": bundle,
        "oof_pred_target": oof_ens,
        "oof_pred_phys": y_pred_phys,
        "oof_std_target": oof_std,
        "y_true_target": y_target,
        "y_true_phys": y,
    }


def predict_with_bundle(bundle: dict, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Predict mean (in physical space) and uncertainty std (in model target space)."""
    X_np = X[bundle["feature_cols"]].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    p_lgb = np.mean([m.predict(X_np) for m in bundle["lgb_models"]], axis=0)
    p_et = np.mean([m.predict(X_np) for m in bundle["et_models"]], axis=0)
    p_hgb = np.mean([m.predict(X_np) for m in bundle["hgb_models"]], axis=0)
    mean_t = 0.50 * p_lgb + 0.25 * p_et + 0.25 * p_hgb
    std_t = np.std(np.vstack([p_lgb, p_et, p_hgb]), axis=0)
    if bundle["log_transform"]:
        mean_phys = np.clip(10.0 ** mean_t - 1.0, 0.0, None)
    else:
        mean_phys = mean_t
    return mean_phys, std_t


def run_training() -> None:
    df = pd.read_parquet(DATA_PROCESSED / "jarvis_curated.parquet")
    feat = pd.read_parquet(DATA_PROCESSED / "features.parquet")

    # Add DFT-derived auxiliary features for Tier-1 models (strictly avoiding target leakage!)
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

    # Also build DFT feature set WITHOUT eps_opt for electronic dielectric prediction if needed
    groups_formula = df["reduced_formula"].to_numpy()
    groups_chemsys = df["elements"].map(_chemsys).to_numpy()

    summary_metrics = {}
    parity_records = {}

    # 1. Model A: Ionic Dielectric Constant (DFPT eps_ion) — Tier 1 (with DFT electronic/elastic/IR features)
    # Exclude metals/unphysical tiny-gap divergences (eg_opt > 0.05 eV and 0 <= eps_ion <= 500)
    mask_ion = (
        df["dfpt_total"].notna()
        & df["dfpt_ion"].notna()
        & (df["dfpt_ion"] >= 0.0)
        & (df["dfpt_ion"] <= 500.0)
        & (df["eg_opt"] >= 0.05)
        & (df["eps_opt"].notna())
    )
    res_ion = train_ensemble_cv(
        feat_dft.loc[mask_ion],
        df.loc[mask_ion, "dfpt_ion"].to_numpy(dtype=float),
        groups_formula[mask_ion],
        task_name="eps_ion_dft",
        log_transform=True,
    )
    # Stricter oxide subset evaluation
    is_ox_ion = df.loc[mask_ion, "mat_class"].str.startswith("ox").to_numpy()
    ox_m_ion = _eval_metrics(res_ion["y_true_target"][is_ox_ion], res_ion["oof_pred_target"][is_ox_ion])
    print(f"  [Oxide subset n={is_ox_ion.sum()}] log10(1+eps_ion): MAE={ox_m_ion['mae']:.4f}, R2={ox_m_ion['r2']:.4f}, Spearman={ox_m_ion['spearman']:.4f}")
    summary_metrics["eps_ion_dft"] = {
        "n_samples": int(mask_ion.sum()),
        "n_oxides": int(is_ox_ion.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_log": res_ion["bundle"]["metrics_log"],
        "metrics_phys": res_ion["bundle"]["metrics_phys"],
        "oxide_subset_log": ox_m_ion,
        "top_features": res_ion["bundle"]["top_features"][:15],
    }
    parity_records["eps_ion_dft"] = {
        "formula": df.loc[mask_ion, "reduced_formula"].tolist(),
        "is_oxide": is_ox_ion.tolist(),
        "y_true": res_ion["y_true_phys"].tolist(),
        "y_pred": res_ion["oof_pred_phys"].tolist(),
        "y_true_log": res_ion["y_true_target"].tolist(),
        "y_pred_log": res_ion["oof_pred_target"].tolist(),
    }

    # 1b. Strict chemical-system grouped CV check for eps_ion (honest OOD generalization!)
    res_ion_cs = train_ensemble_cv(
        feat_dft.loc[mask_ion],
        df.loc[mask_ion, "dfpt_ion"].to_numpy(dtype=float),
        groups_chemsys[mask_ion],
        task_name="eps_ion_dft_chemsys_cv",
        log_transform=True,
    )
    summary_metrics["eps_ion_dft_chemsys_cv"] = {
        "n_samples": int(mask_ion.sum()),
        "cv_scheme": "5-fold GroupKFold (chemical_system - strict OOD)",
        "metrics_log": res_ion_cs["bundle"]["metrics_log"],
        "metrics_phys": res_ion_cs["bundle"]["metrics_phys"],
    }

    # 2. Model B: Pure Composition+Geometry Ionic Dielectric (for novel doped/alloy screening without DFT)
    res_ion_comp = train_ensemble_cv(
        feat.loc[mask_ion],
        df.loc[mask_ion, "dfpt_ion"].to_numpy(dtype=float),
        groups_formula[mask_ion],
        task_name="eps_ion_comp",
        log_transform=True,
    )
    summary_metrics["eps_ion_comp"] = {
        "n_samples": int(mask_ion.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_log": res_ion_comp["bundle"]["metrics_log"],
        "metrics_phys": res_ion_comp["bundle"]["metrics_phys"],
        "top_features": res_ion_comp["bundle"]["top_features"][:15],
    }

    # 3. Model C: Direct Total Static Dielectric Constant (DFPT eps_total)
    mask_tot = (
        df["dfpt_total"].notna()
        & (df["dfpt_total"] > 1.0)
        & (df["dfpt_total"] <= 500.0)
        & (df["eg_opt"] >= 0.05)
        & (df["eps_opt"].notna())
    )
    res_tot = train_ensemble_cv(
        feat_dft.loc[mask_tot],
        df.loc[mask_tot, "dfpt_total"].to_numpy(dtype=float),
        groups_formula[mask_tot],
        task_name="eps_total_dft",
        log_transform=True,
    )
    is_ox_tot = df.loc[mask_tot, "mat_class"].str.startswith("ox").to_numpy()
    ox_m_tot = _eval_metrics(res_tot["y_true_target"][is_ox_tot], res_tot["oof_pred_target"][is_ox_tot])
    summary_metrics["eps_total_dft"] = {
        "n_samples": int(mask_tot.sum()),
        "n_oxides": int(is_ox_tot.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_log": res_tot["bundle"]["metrics_log"],
        "metrics_phys": res_tot["bundle"]["metrics_phys"],
        "oxide_subset_log": ox_m_tot,
        "top_features": res_tot["bundle"]["top_features"][:15],
    }
    parity_records["eps_total_dft"] = {
        "formula": df.loc[mask_tot, "reduced_formula"].tolist(),
        "is_oxide": is_ox_tot.tolist(),
        "y_true": res_tot["y_true_phys"].tolist(),
        "y_pred": res_tot["oof_pred_phys"].tolist(),
        "y_true_log": res_tot["y_true_target"].tolist(),
        "y_pred_log": res_tot["oof_pred_target"].tolist(),
    }

    # 4. Model D: mBJ Band Gap calibration model (predicts eg_mbj from eg_opt + eps_opt + comp + geom)
    mask_gap = df["eg_mbj"].notna() & (df["eg_mbj"] >= 0.0) & (df["eg_mbj"] <= 15.0) & df["eg_opt"].notna()
    gap_aux = dft_aux.drop(columns=["dft_min_ir", "dft_has_ir"])  # IR modes sparse; keep dense features
    feat_gap = pd.concat([feat, gap_aux], axis=1)
    res_gap = train_ensemble_cv(
        feat_gap.loc[mask_gap],
        df.loc[mask_gap, "eg_mbj"].to_numpy(dtype=float),
        groups_formula[mask_gap],
        task_name="eg_mbj_dft",
        log_transform=False,
    )
    is_ox_gap = df.loc[mask_gap, "mat_class"].str.startswith("ox").to_numpy()
    ox_m_gap = _eval_metrics(res_gap["y_true_phys"][is_ox_gap], res_gap["oof_pred_phys"][is_ox_gap])
    summary_metrics["eg_mbj_dft"] = {
        "n_samples": int(mask_gap.sum()),
        "n_oxides": int(is_ox_gap.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_phys": res_gap["bundle"]["metrics_phys"],
        "oxide_subset": ox_m_gap,
        "top_features": res_gap["bundle"]["top_features"][:15],
    }
    # Sample max 2500 for compact parity JSON
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(res_gap["y_true_phys"]), size=min(2500, len(res_gap["y_true_phys"])), replace=False)
    parity_records["eg_mbj_dft"] = {
        "formula": df.loc[mask_gap, "reduced_formula"].iloc[idx_sub].tolist(),
        "is_oxide": is_ox_gap[idx_sub].tolist(),
        "y_true": res_gap["y_true_phys"][idx_sub].tolist(),
        "y_pred": res_gap["oof_pred_phys"][idx_sub].tolist(),
    }

    # 5. Model E: Pure Comp+Geom mBJ Band Gap (for hypothetical doped/alloy screening without DFT)
    res_gap_comp = train_ensemble_cv(
        feat.loc[mask_gap],
        df.loc[mask_gap, "eg_mbj"].to_numpy(dtype=float),
        groups_formula[mask_gap],
        task_name="eg_mbj_comp",
        log_transform=False,
    )
    summary_metrics["eg_mbj_comp"] = {
        "n_samples": int(mask_gap.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_phys": res_gap_comp["bundle"]["metrics_phys"],
    }

    # 6. Model F: Pure Comp+Geom Electronic Dielectric (DFPT eps_elec)
    mask_elec = df["eps_opt"].notna() & (df["eps_opt"] >= 1.0) & (df["eps_opt"] <= 60.0) & (df["eg_opt"] >= 0.2)
    res_elec_comp = train_ensemble_cv(
        feat.loc[mask_elec],
        df.loc[mask_elec, "eps_opt"].to_numpy(dtype=float),
        groups_formula[mask_elec],
        task_name="eps_elec_comp",
        log_transform=True,
    )
    summary_metrics["eps_elec_comp"] = {
        "n_samples": int(mask_elec.sum()),
        "cv_scheme": "5-fold GroupKFold (reduced_formula)",
        "metrics_log": res_elec_comp["bundle"]["metrics_log"],
        "metrics_phys": res_elec_comp["bundle"]["metrics_phys"],
    }

    with open(OUTPUTS_DIR / "ml_metrics.json", "w") as f:
        json.dump(summary_metrics, f, indent=2)
    with open(OUTPUTS_DIR / "ml_parity.json", "w") as f:
        json.dump(parity_records, f)
    print("\n[Stage 2] Saved models and evaluation metrics to models/ and outputs/ml_metrics.json")


if __name__ == "__main__":
    run_training()
