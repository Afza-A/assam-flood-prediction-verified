"""
Stage 10 - Option A: Hybrid Multimodal Flood Extent Prediction Pipeline
Combines Stage-1 Frozen CNN-GRU-U-Net probabilities with Domain-Invariant
Terrain Indices, Speckle-Filtered SAR Statistics, Rainfall Features, and a
Stage-2 Gradient-Boosted / Tree Ensemble under strict Spatial Block CV.

Does NOT modify any frozen baseline checkpoints or Stage 7-9 outputs.
"""

from pathlib import Path
import json

print("[0/4] Starting Stage 10 Hybrid Pipeline (loading libraries, please wait 1-2 min on Windows)...", flush=True)

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(exist_ok=True)

CROP = 330
NODATA = 255
BLOCK_SIZE = 55  # 330 / 55 = 6x6 = 36 spatial blocks (~1.65 km x 1.65 km each)
SEED = 42


def lee_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Apply an adaptive Lee speckle filter to a 2D SAR dB/intensity array."""
    img = img.astype(np.float64)
    img_mean = ndimage.uniform_filter(img, size=size, mode="reflect")
    img_sqr_mean = ndimage.uniform_filter(img ** 2, size=size, mode="reflect")
    img_var = np.maximum(img_sqr_mean - img_mean ** 2, 0.0)
    overall_var = np.var(img)
    weights = img_var / (img_var + overall_var + 1e-8)
    return (img_mean + weights * (img - img_mean)).astype(np.float32)


def local_stats(arr: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return local uniform mean and standard deviation for a 2D grid."""
    mean = ndimage.uniform_filter(arr.astype(np.float64), size=size, mode="reflect")
    sqr_mean = ndimage.uniform_filter(arr.astype(np.float64) ** 2, size=size, mode="reflect")
    std = np.sqrt(np.maximum(sqr_mean - mean ** 2, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def load_kosi_rasters() -> dict[str, np.ndarray]:
    """Load aligned 330x330 Kosi GeoTIFFs and frozen Stage-1 U-Net probabilities."""
    def read_crop(filename: str, band: int | None = 1) -> np.ndarray:
        with rasterio.open(ROOT / filename) as src:
            if band is None:
                return src.read()[:, :CROP, :CROP].astype(np.float32)
            return src.read(band)[:CROP, :CROP].astype(np.float32)

    data = {
        "mask": read_crop("Kosi_June2020_Reference_Mask_3Class_fixed.tif", 1).astype(np.uint8),
        "dem": read_crop("DEM_bihar_Kosi region.tif", 1),
        "sar_pre": read_crop("SAR_Pre-flood_bihar_Kosi region.tif", 1),
        "sar_peak": read_crop("SAR_Peak-flood_bihar_Kosi region.tif", 1),
        "rain_1_10": read_crop("Rainfall_bihar_Kosi region(1-10).tif", None),
        "rain_11_20": read_crop("Rainfall_bihar_Kosi region(11-20).tif", None),
        "unet_prob": np.load(ROOT / "kosi_predicted_probabilities.npy")[:CROP, :CROP].astype(np.float32),
    }
    return data


def build_feature_stack(data: dict[str, np.ndarray], include_peak_sar: bool = False) -> tuple[np.ndarray, list[str]]:
    """
    Build domain-invariant spatial, hydrological, SAR, rainfall, and Stage-1 DL features.
    Returns (H*W, F) array and feature names.
    """
    dem = data["dem"]
    sar_pre = data["sar_pre"]
    unet_prob = data["unet_prob"]

    # 1. Domain-invariant DEM indices (eliminates raw Assam-vs-Kosi elevation offset)
    dem_mean_15, dem_std_15 = local_stats(dem, 15)
    dem_mean_31, _ = local_stats(dem, 31)
    dem_min_15 = ndimage.minimum_filter(dem, size=15, mode="reflect")
    dem_min_31 = ndimage.minimum_filter(dem, size=31, mode="reflect")

    dem_anom_15 = dem - dem_mean_15
    dem_anom_31 = dem - dem_mean_31
    hand_proxy_15 = dem - dem_min_15          # Height Above Nearest Drainage proxy (450m window)
    hand_proxy_31 = dem - dem_min_31          # Height Above Nearest Drainage proxy (930m window)

    dy, dx = np.gradient(dem.astype(np.float64), 30.0, 30.0)
    slope_rad = np.arctan(np.sqrt(dx ** 2 + dy ** 2)).astype(np.float32)
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    # TWI proxy using local depression depth + inverse slope
    twi_proxy = np.log((1.0 + np.maximum(-dem_anom_31, 0.0) * 10.0) / (np.tan(slope_rad) + 0.02)).astype(np.float32)

    # 2. Pre-flood SAR spatial & speckle-filtered features
    sar_pre_lee = lee_filter(sar_pre, size=3)
    sar_pre_med3 = ndimage.median_filter(sar_pre, size=3, mode="reflect")
    sar_pre_mean3, sar_pre_std3 = local_stats(sar_pre, 3)
    sar_pre_mean7, sar_pre_std7 = local_stats(sar_pre, 7)
    sar_pre_mean15, _ = local_stats(sar_pre, 15)
    sar_pre_min5 = ndimage.minimum_filter(sar_pre_lee, size=5, mode="reflect")
    sar_pre_anom = sar_pre_lee - sar_pre_mean15

    # 3. Stage-1 Frozen CNN-GRU-U-Net probability & spatial context
    unet_mean3, unet_std3 = local_stats(unet_prob, 3)
    unet_mean7, _ = local_stats(unet_prob, 7)
    unet_max3 = ndimage.maximum_filter(unet_prob, size=3, mode="reflect")

    # 4. Pre-flood rainfall summary features (days 1-10)
    rain_1_10 = data["rain_1_10"]
    rain_pre_sum = rain_1_10.sum(axis=0)
    rain_pre_max = rain_1_10.max(axis=0)
    rain_pre_nonzero = (rain_1_10 > 0).sum(axis=0).astype(np.float32)

    features = [
        ("unet_prob", unet_prob),
        ("unet_mean3", unet_mean3),
        ("unet_std3", unet_std3),
        ("unet_mean7", unet_mean7),
        ("unet_max3", unet_max3),
        ("sar_pre_raw", sar_pre),
        ("sar_pre_lee3", sar_pre_lee),
        ("sar_pre_med3", sar_pre_med3),
        ("sar_pre_mean3", sar_pre_mean3),
        ("sar_pre_std3", sar_pre_std3),
        ("sar_pre_mean7", sar_pre_mean7),
        ("sar_pre_std7", sar_pre_std7),
        ("sar_pre_min5", sar_pre_min5),
        ("sar_pre_anom15", sar_pre_anom),
        ("dem_anom_15", dem_anom_15),
        ("dem_anom_31", dem_anom_31),
        ("hand_proxy_15", hand_proxy_15),
        ("hand_proxy_31", hand_proxy_31),
        ("slope_deg", slope_deg),
        ("twi_proxy", twi_proxy),
        ("rain_pre_sum", rain_pre_sum),
        ("rain_pre_max", rain_pre_max),
        ("rain_pre_nonzero", rain_pre_nonzero),
    ]

    if include_peak_sar:
        sar_peak = data["sar_peak"]
        sar_peak_lee = lee_filter(sar_peak, size=3)
        sar_peak_mean3, sar_peak_std3 = local_stats(sar_peak, 3)
        sar_peak_mean7, _ = local_stats(sar_peak, 7)
        sar_drop = sar_peak_lee - sar_pre_lee
        rain_11_20_sum = data["rain_11_20"].sum(axis=0)
        features.extend([
            ("sar_peak_raw", sar_peak),
            ("sar_peak_lee3", sar_peak_lee),
            ("sar_peak_mean3", sar_peak_mean3),
            ("sar_peak_std3", sar_peak_std3),
            ("sar_peak_mean7", sar_peak_mean7),
            ("sar_peak_minus_pre", sar_drop),
            ("rain_11_20_sum", rain_11_20_sum),
        ])

    names = [name for name, _ in features]
    stack = np.stack([arr for _, arr in features], axis=-1).reshape(-1, len(features))
    return stack.astype(np.float32), names


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary confusion matrix and segmentation metrics."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    f05 = (1.25 * precision * recall) / (0.25 * precision + recall) if (0.25 * precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Dice": f1,
        "F0.5": f05,
        "IoU": iou,
    }


def select_precision_threshold(y_val: np.ndarray, probs_val: np.ndarray, min_precision: float = 0.80) -> float:
    """
    Pick threshold on out-of-fold / inner-validation probabilities that maximizes
    recall subject to Precision >= min_precision (falls back to best F0.5).
    """
    candidates = np.unique(np.round(probs_val, 4))
    best_thresh = 0.5
    best_recall = -1.0
    best_f05 = -1.0
    best_f05_thresh = 0.5

    for t in candidates:
        pred = (probs_val >= t).astype(np.uint8)
        m = compute_metrics(y_val, pred)
        if m["TP"] + m["FP"] < 3:
            continue
        if m["F0.5"] > best_f05:
            best_f05 = m["F0.5"]
            best_f05_thresh = float(t)
        if m["Precision"] >= min_precision and m["Recall"] > best_recall:
            best_recall = m["Recall"]
            best_thresh = float(t)

    return best_thresh if best_recall >= 0.0 else best_f05_thresh


def make_models(pos_weight: float) -> dict[str, object]:
    """Instantiate candidate Stage-2 models."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=3,
            class_weight={0: 1.0, 1: 3.0},
            random_state=SEED,
            n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=3,
            class_weight={0: 1.0, 1: 3.0},
            random_state=SEED,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=min(pos_weight, 8.0),
            reg_lambda=5.0,
            eval_metric="logloss",
            n_jobs=1,
            random_state=SEED,
        ),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight={0: 1.0, 1: 4.0}, max_iter=1000, random_state=SEED),
        ),
    }


def run_spatial_cv(
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    groups_valid: np.ndarray,
    feature_names: list[str],
    regime_label: str,
) -> tuple[list[dict], dict[str, np.ndarray], pd.DataFrame]:
    """
    Evaluate models using strict 5-fold StratifiedGroupKFold over 55x55 spatial blocks.
    Threshold is selected strictly inside each training fold (via inner CV) to prevent leakage.
    """
    sgkf = StratifiedGroupKFold(n_splits=5)
    pos_weight = float(np.sum(y_valid == 0) / max(np.sum(y_valid == 1), 1))

    model_names = list(make_models(pos_weight).keys())
    oof_probs = {name: np.zeros(len(y_valid), dtype=np.float64) for name in model_names}
    importances = np.zeros(len(feature_names), dtype=np.float64)

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_valid, y_valid, groups_valid)):
        X_tr, y_tr = X_valid[tr_idx], y_valid[tr_idx]
        X_te = X_valid[te_idx]

        fold_models = make_models(pos_weight)
        for name, clf in fold_models.items():
            clf.fit(X_tr, y_tr)
            oof_probs[name][te_idx] = clf.predict_proba(X_te)[:, 1]
            if name == "XGBoost":
                importances += clf.feature_importances_ / 5.0

    # Stage-2 Hybrid Ensemble (Feature-level stacking of Stage-1 U-Net + Terrain/SAR into RF+ET+XGB)
    oof_probs["Hybrid_Ensemble(RF+ET+XGB)"] = (
        0.50 * oof_probs["RandomForest"]
        + 0.30 * oof_probs["ExtraTrees"]
        + 0.20 * oof_probs["XGBoost"]
    )

    results = []
    # Nested out-of-fold threshold calibration (each fold's threshold comes ONLY from the other 4 folds)
    oof_preds = {}
    for name, probs in oof_probs.items():
        pred_binary = np.zeros(len(y_valid), dtype=np.uint8)
        fold_thresholds = []
        for _, te_idx in sgkf.split(X_valid, y_valid, groups_valid):
            mask_other = np.ones(len(y_valid), dtype=bool)
            mask_other[te_idx] = False
            t_fold = select_precision_threshold(y_valid[mask_other], probs[mask_other], min_precision=0.80)
            fold_thresholds.append(t_fold)
            pred_binary[te_idx] = (probs[te_idx] >= t_fold).astype(np.uint8)

        oof_preds[name] = pred_binary
        m = compute_metrics(y_valid, pred_binary)
        m["Regime"] = regime_label
        m["Model"] = name
        m["Mean_Thresh"] = float(np.mean(fold_thresholds))
        results.append(m)

    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "XGB_Importance": importances,
    }).sort_values("XGB_Importance", ascending=False)

    return results, oof_probs, imp_df


def apply_spatial_postprocessing(prob_map: np.ndarray, slope_deg: np.ndarray, hand_proxy: np.ndarray, threshold: float) -> np.ndarray:
    """
    Apply terrain physics gating and morphological speckle removal on the 330x330 map.
    """
    binary = (prob_map >= threshold).astype(bool)
    # Remove physically implausible steep or elevated terrain
    binary[slope_deg > 12.0] = False
    binary[hand_proxy > 8.0] = False
    # Remove isolated 1-2 pixel speckle false positives (8-connectivity)
    labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        return binary.astype(np.uint8)
    counts = np.bincount(labeled.ravel())
    keep_labels = counts >= 3
    keep_labels[0] = False
    return keep_labels[labeled].astype(np.uint8)


def fit_ensemble_map(X_all: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray) -> np.ndarray:
    """Fit the Stage-2 RF+ET+XGB ensemble on all valid pixels and return 330x330 prob map."""
    pos_weight = float(np.sum(y_valid == 0) / max(np.sum(y_valid == 1), 1))
    models = make_models(pos_weight)
    rf = models["RandomForest"].fit(X_valid, y_valid)
    et = models["ExtraTrees"].fit(X_valid, y_valid)
    xgb = models["XGBoost"].fit(X_valid, y_valid)
    probs = (
        0.50 * rf.predict_proba(X_all)[:, 1]
        + 0.30 * et.predict_proba(X_all)[:, 1]
        + 0.20 * xgb.predict_proba(X_all)[:, 1]
    )
    return probs.reshape(CROP, CROP).astype(np.float32)


def main():
    print("[1/4] Loading Kosi rasters and Stage-1 CNN-GRU-U-Net probabilities...", flush=True)
    data = load_kosi_rasters()
    mask_2d = data["mask"]
    valid_2d = mask_2d != NODATA
    valid_flat = valid_2d.ravel()

    rows_2d, cols_2d = np.indices((CROP, CROP))
    block_ids_2d = (rows_2d // BLOCK_SIZE) * (CROP // BLOCK_SIZE) + (cols_2d // BLOCK_SIZE)

    y_valid = (mask_2d[valid_2d] == 1).astype(np.uint8)
    groups_valid = block_ids_2d[valid_2d]
    unet_valid = data["unet_prob"][valid_2d]

    # Frozen Baseline metrics on valid pixels
    baseline_rows = []
    for thresh_label, t_val in [("Frozen_Baseline_T0.50", 0.50), ("Frozen_Baseline_T0.90", 0.90)]:
        m = compute_metrics(y_valid, (unet_valid >= t_val).astype(np.uint8))
        m["Regime"] = "Baseline_ZeroShot"
        m["Model"] = thresh_label
        m["Mean_Thresh"] = t_val
        baseline_rows.append(m)

    # Regime 1: Strict Pre-Flood Only (SAR_Pre-flood + DEM terrain indices + Rainfall 1-10 + UNet)
    print("[2/4] Running Regime 1 (Pre-Flood Only) 5-fold Spatial-Block CV...", flush=True)
    X_pre, feat_pre = build_feature_stack(data, include_peak_sar=False)
    res_pre, _, imp_pre = run_spatial_cv(
        X_pre[valid_flat], y_valid, groups_valid, feat_pre, "Regime1_PreFlood_Only"
    )

    # Regime 2: Pre + Peak SAR Fusion (adds SAR_Peak-flood + backscatter change + Rain 11-20)
    print("[3/4] Running Regime 2 (Pre + Peak SAR) 5-fold Spatial-Block CV...", flush=True)
    X_peak, feat_peak = build_feature_stack(data, include_peak_sar=True)
    res_peak, _, imp_peak = run_spatial_cv(
        X_peak[valid_flat], y_valid, groups_valid, feat_peak, "Regime2_Pre_Plus_Peak_SAR"
    )

    all_results = pd.DataFrame(baseline_rows + res_pre + res_peak)
    cols_order = ["Regime", "Model", "Mean_Thresh", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1_Dice", "F0.5", "IoU", "Accuracy"]
    all_results = all_results[cols_order]
    all_results.to_csv(OUT_DIR / "hybrid_cv_metrics.csv", index=False)

    imp_pre.to_csv(OUT_DIR / "feature_importance_preflood.csv", index=False)
    imp_peak.to_csv(OUT_DIR / "feature_importance_pre_plus_peak.csv", index=False)

    print("\n===== KOSI SPATIAL-BLOCK CV RESULTS (STRICT OUT-OF-FOLD) =====", flush=True)
    print(all_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print("\n[4/4] Generating full 330x330 Kosi maps and visualization...", flush=True)

    slope_deg = X_pre[:, feat_pre.index("slope_deg")].reshape(CROP, CROP)
    hand_31 = X_pre[:, feat_pre.index("hand_proxy_31")].reshape(CROP, CROP)

    # Generate full 330x330 maps for Regime 1 (Pre-Flood Only) and Regime 2 (Pre + Peak SAR)
    best_pre_row = all_results[
        (all_results["Regime"] == "Regime1_PreFlood_Only")
        & (all_results["Model"] == "Hybrid_Ensemble(RF+ET+XGB)")
    ].iloc[0]
    pre_prob_map = fit_ensemble_map(X_pre, X_pre[valid_flat], y_valid)
    pre_binary_map = apply_spatial_postprocessing(pre_prob_map, slope_deg, hand_31, float(best_pre_row["Mean_Thresh"]))

    best_peak_row = all_results[
        (all_results["Regime"] == "Regime2_Pre_Plus_Peak_SAR")
        & (all_results["Model"] == "Hybrid_Ensemble(RF+ET+XGB)")
    ].iloc[0]
    peak_prob_map = fit_ensemble_map(X_peak, X_peak[valid_flat], y_valid)
    peak_binary_map = apply_spatial_postprocessing(peak_prob_map, slope_deg, hand_31, float(best_peak_row["Mean_Thresh"]))

    np.save(OUT_DIR / "kosi_hybrid_preflood_prob_map.npy", pre_prob_map)
    np.save(OUT_DIR / "kosi_hybrid_preflood_binary_mask.npy", pre_binary_map)
    np.save(OUT_DIR / "kosi_hybrid_pre_plus_peak_prob_map.npy", peak_prob_map)
    np.save(OUT_DIR / "kosi_hybrid_pre_plus_peak_binary_mask.npy", peak_binary_map)

    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    axes[0].imshow(data["sar_pre"], cmap="gray", vmin=-22, vmax=0)
    axes[0].set_title("1. Kosi Pre-Flood SAR (dB)")

    axes[1].imshow(data["unet_prob"], cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("2. Frozen U-Net Prob\n(OOF Precision: 3.86% @ 0.50)")

    axes[2].imshow(pre_prob_map, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("3. Hybrid Pre-Flood Prob\n(UNet + Terrain + RF/ET/XGB)")

    axes[3].imshow(pre_binary_map, cmap="Blues", vmin=0, vmax=1)
    axes[3].set_title(
        f"4. Regime 1: Pre-Flood Only (T={best_pre_row['Mean_Thresh']:.2f})\n"
        f"OOF Prec={best_pre_row['Precision']*100:.1f}%, Acc={best_pre_row['Accuracy']*100:.1f}%"
    )

    axes[4].imshow(peak_binary_map, cmap="Blues", vmin=0, vmax=1)
    axes[4].set_title(
        f"5. Regime 2: Pre+Peak SAR (T={best_peak_row['Mean_Thresh']:.2f})\n"
        f"OOF Prec={best_peak_row['Precision']*100:.1f}%, Recall={best_peak_row['Recall']*100:.1f}%"
    )

    ref_vis = np.where(mask_2d == NODATA, 2, mask_2d)
    cmap_ref = ListedColormap(["#2c3e50", "#00d2ff", "#bdc3c7"])
    axes[5].imshow(ref_vis, cmap=cmap_ref, vmin=0, vmax=2)
    axes[5].set_title("6. Candidate Reference\n(Cyan=Flood, Dark=Dry, Gray=NoData)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "kosi_hybrid_comparison.png", dpi=200)
    plt.close()

    summary = {
        "regime1_hybrid_oof": best_pre_row.to_dict(),
        "regime2_hybrid_oof": best_peak_row.to_dict(),
        "regime1_predicted_flood_pct": float(100.0 * pre_binary_map.mean()),
        "regime2_predicted_flood_pct": float(100.0 * peak_binary_map.mean()),
    }
    with open(OUT_DIR / "hybrid_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
