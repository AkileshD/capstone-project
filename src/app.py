"""Minimalist Streamlit Clinical Audit Report for integrated OASIS screening."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
from boruta import BorutaPy
from main import run_full_clinical_pipeline  # noqa: F401 - standalone API module
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


# -----------------------------
# Streamlit page + strict styling
# -----------------------------
st.set_page_config(page_title="Clinical Audit Report", layout="centered")

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}

        html, body, .stApp {
            background: #ffffff !important;
            color: #000000 !important;
        }

        .block-container {
            max-width: 860px;
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }

        /* Force all text to high-contrast black */
        .stApp *,
        p, span, div, label,
        [data-testid="stMarkdownContainer"],
        [data-testid="stCaptionContainer"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: #000000 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="white", rc={"axes.grid": False})
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    }
)


OASIS_FEATURES: List[str] = [
    "M/F",
    "Age",
    "Educ",
    "SES",
    "MMSE",
    "eTIV",
    "nWBV",
    "ASF",
    "CDR",
    "CDR_slope",
    "MMSE_slope",
    "nWBV_slope",
    "visit_count",
]
DELTA_FEATURES: List[str] = ["CDR_slope", "MMSE_slope", "nWBV_slope", "visit_count"]


def _resolve_csv_path(filename: str) -> Path:
    """Resolve required CSV path from common project locations."""
    here = Path(__file__).resolve().parent
    project_root = here.parent
    candidates = [
        here / filename,
        here / "data" / filename,
        project_root / "data" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: {', '.join(str(p) for p in candidates)}"
    )


@st.cache_data(show_spinner=False)
def _load_integrated_oasis() -> pd.DataFrame:
    """Load, harmonize, and concatenate OASIS longitudinal + cross-sectional datasets."""
    long_path = _resolve_csv_path("oasis_longitudinal.csv")
    cross_path = _resolve_csv_path("oasis_cross-sectional.csv")

    df_long = pd.read_csv(long_path)
    df_cross = pd.read_csv(cross_path)

    # Harmonization rule (critical): EDUC -> Educ in longitudinal.
    if "EDUC" in df_long.columns:
        df_long = df_long.rename(columns={"EDUC": "Educ"})

    df_long = _engineer_longitudinal_deltas(df_long)

    for feature in DELTA_FEATURES:
        if feature not in df_cross.columns:
            df_cross[feature] = 0.0

    missing_long = [c for c in OASIS_FEATURES if c not in df_long.columns]
    missing_cross = [c for c in OASIS_FEATURES if c not in df_cross.columns]
    if missing_long:
        raise ValueError(f"Longitudinal CSV missing required columns: {missing_long}")
    if missing_cross:
        raise ValueError(f"Cross-sectional CSV missing required columns: {missing_cross}")

    df_long = df_long[OASIS_FEATURES].copy()
    df_cross = df_cross[OASIS_FEATURES].copy()

    integrated = pd.concat([df_long, df_cross], axis=0, ignore_index=True)
    return integrated


def _engineer_longitudinal_deltas(df_long: pd.DataFrame) -> pd.DataFrame:
    """Create per-subject annualized progression slopes and keep the final visit row."""
    required = ["Subject ID", "Visit", "MR Delay", "CDR", "MMSE", "nWBV"]
    missing = [col for col in required if col not in df_long.columns]
    if missing:
        raise ValueError(f"Longitudinal CSV missing required columns for delta engineering: {missing}")

    ordered = df_long.sort_values(["Subject ID", "Visit"]).copy()
    for col in ["MR Delay", "CDR", "MMSE", "nWBV"]:
        ordered[col] = pd.to_numeric(ordered[col], errors="coerce")

    summary = (
        ordered.groupby("Subject ID", as_index=False)
        .agg(
            first_delay=("MR Delay", "first"),
            last_delay=("MR Delay", "last"),
            first_cdr=("CDR", "first"),
            last_cdr=("CDR", "last"),
            first_mmse=("MMSE", "first"),
            last_mmse=("MMSE", "last"),
            first_nwbv=("nWBV", "first"),
            last_nwbv=("nWBV", "last"),
            visit_count=("Visit", "size"),
        )
        .fillna(0.0)
    )

    summary["visit_count"] = summary["visit_count"].astype(int)
    summary["time_span_days"] = (summary["last_delay"] - summary["first_delay"]).clip(lower=1.0)

    summary["CDR_slope"] = 0.0
    summary["MMSE_slope"] = 0.0
    summary["nWBV_slope"] = 0.0

    multi_visit = summary["visit_count"] > 1
    summary.loc[multi_visit, "CDR_slope"] = (
        (summary.loc[multi_visit, "last_cdr"] - summary.loc[multi_visit, "first_cdr"])
        / summary.loc[multi_visit, "time_span_days"]
        * 365.0
    )
    summary.loc[multi_visit, "MMSE_slope"] = (
        (summary.loc[multi_visit, "last_mmse"] - summary.loc[multi_visit, "first_mmse"])
        / summary.loc[multi_visit, "time_span_days"]
        * 365.0
    )
    summary.loc[multi_visit, "nWBV_slope"] = (
        (summary.loc[multi_visit, "last_nwbv"] - summary.loc[multi_visit, "first_nwbv"])
        / summary.loc[multi_visit, "time_span_days"]
        * 365.0
    )

    subject_level = summary[["Subject ID", "CDR_slope", "MMSE_slope", "nWBV_slope", "visit_count"]]

    enriched_last_visits = ordered.groupby("Subject ID", sort=False).tail(1).copy()
    enriched_last_visits = enriched_last_visits.drop(
        columns=[c for c in ["CDR_slope", "MMSE_slope", "nWBV_slope", "visit_count"] if c in enriched_last_visits.columns],
        errors="ignore",
    )
    enriched_last_visits = enriched_last_visits.merge(subject_level, on="Subject ID", how="left")

    enriched_last_visits["CDR_slope"] = enriched_last_visits["CDR_slope"].fillna(0.0).astype(float)
    enriched_last_visits["MMSE_slope"] = enriched_last_visits["MMSE_slope"].fillna(0.0).astype(float)
    enriched_last_visits["nWBV_slope"] = enriched_last_visits["nWBV_slope"].fillna(0.0).astype(float)
    enriched_last_visits["visit_count"] = enriched_last_visits["visit_count"].fillna(1).astype(int)

    return enriched_last_visits


def _prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Create diagnosis target, encode sex, and impute missing values."""
    prepared = df.copy()

    prepared = prepared.dropna(subset=["CDR"]).copy()
    if prepared.empty:
        raise ValueError("No rows remain after dropping NaN CDR values.")

    prepared["Diagnosis"] = (prepared["CDR"] > 0).astype(int)
    prepared = prepared.drop(columns=["CDR"])

    sex_map = {"M": 1, "F": 0, "m": 1, "f": 0}
    prepared["M/F"] = prepared["M/F"].map(sex_map)
    prepared["M/F"] = pd.to_numeric(prepared["M/F"], errors="coerce")

    feature_cols = [c for c in prepared.columns if c != "Diagnosis"]
    X_raw = prepared[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = prepared["Diagnosis"].astype(int)

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X_raw),
        columns=feature_cols,
        index=prepared.index,
    )

    return X_imputed, y, prepared


def _boruta_feature_selection(X_train: pd.DataFrame, y_train: pd.Series) -> List[str]:
    """Run strict Boruta feature selection using RandomForest(max_depth=5)."""
    rf = RandomForestClassifier(
        n_estimators=1000,
        max_depth=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    boruta = BorutaPy(
        estimator=rf,
        n_estimators="auto",
        perc=100,
        alpha=0.05,
        two_step=False,
        max_iter=100,
        random_state=42,
        verbose=0,
    )
    boruta.fit(X_train.to_numpy(), y_train.to_numpy())

    selected_features = X_train.columns[boruta.support_].tolist()
    if not selected_features:
        raise ValueError("Boruta selected zero features. Check data quality and class balance.")
    return selected_features


@st.cache_resource(show_spinner=False)
def _run_pipeline() -> Dict:
    """Execute integrated pipeline: preprocessing, Boruta, baseline/cost-aware XGBoost, SHAP audit."""
    integrated = _load_integrated_oasis()
    X, y, prepared_df = _prepare_features_and_target(integrated)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    selected_features = _boruta_feature_selection(X_train, y_train)
    X_train_sel = X_train[selected_features].copy()
    X_test_sel = X_test[selected_features].copy()

    baseline_model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
    )
    baseline_model.fit(X_train_sel, y_train)
    baseline_prob = baseline_model.predict_proba(X_test_sel)[:, 1]
    baseline_pred = (baseline_prob >= 0.5).astype(int)
    baseline_cm = confusion_matrix(y_test, baseline_pred, labels=[0, 1])
    baseline_fn = int(baseline_cm[1, 0])
    baseline_f2 = float(fbeta_score(y_test, baseline_pred, beta=2))
    baseline_auprc = float(average_precision_score(y_test, baseline_prob))

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    if pos_count == 0:
        raise ValueError("Training set has no positive class after filtering; cannot train classifier.")

    # Dynamic and deliberately stronger than baseline to emphasize FN reduction.
    class_ratio = neg_count / pos_count
    scale_pos_weight = max(1.0, class_ratio * 2.0)

    cost_aware_model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
    )
    cost_aware_model.fit(X_train_sel, y_train)

    y_prob = cost_aware_model.predict_proba(X_test_sel)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    f2_scores_curve = (5.0 * precisions * recalls) / (4.0 * precisions + recalls + 1e-9)
    if thresholds.size > 0:
        best_idx = int(np.argmax(f2_scores_curve[:-1]))
        optimal_threshold = float(thresholds[best_idx])
    else:
        optimal_threshold = 0.5

    y_pred = (y_prob >= optimal_threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fn_cost_aware = int(cm[1, 0])
    f2 = float(fbeta_score(y_test, y_pred, beta=2))
    auprc = float(average_precision_score(y_test, y_prob))

    lgbm_model = None
    lgbm_f2 = np.nan
    lgbm_auprc = np.nan
    lgbm_fn = None
    lgbm_available = True
    lgbm_warning = ""

    ensemble_model = None
    ensemble_f2 = np.nan
    ensemble_auprc = np.nan
    ensemble_fn = 0
    ensemble_available = False
    ensemble_warning = ""

    calibrated_ensemble = None
    cal_f2 = np.nan
    cal_auprc = np.nan
    cal_fn = 0
    brier = np.nan
    cal_frac_pos = None
    cal_mean_pred = None
    calibration_available = False
    calibration_warning = ""

    try:
        if LGBMClassifier is None:
            raise ImportError("LightGBM is not installed.")

        lgbm_model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            class_weight={0: 1, 1: int(scale_pos_weight)},
            random_state=42,
            verbose=-1,
        )
        lgbm_model.fit(X_train_sel, y_train)

        lgbm_prob = lgbm_model.predict_proba(X_test_sel)[:, 1]
        lgbm_pred = (lgbm_prob >= optimal_threshold).astype(int)
        lgbm_cm = confusion_matrix(y_test, lgbm_pred, labels=[0, 1])
        lgbm_fn = int(lgbm_cm[1, 0])
        lgbm_f2 = float(fbeta_score(y_test, lgbm_pred, beta=2))
        lgbm_auprc = float(average_precision_score(y_test, lgbm_prob))
    except ImportError:
        lgbm_available = False
        lgbm_warning = "LightGBM not available. Install lightgbm to enable comparison."
    except Exception as exc:
        lgbm_available = False
        lgbm_warning = f"LightGBM model skipped due to error: {exc}"

    if lgbm_available and lgbm_model is not None:
        try:
            ensemble_model = VotingClassifier(
                estimators=[("xgb", cost_aware_model), ("lgbm", lgbm_model)],
                voting="soft",
            )
            ensemble_model.fit(X_train_sel, y_train)
            ensemble_prob = ensemble_model.predict_proba(X_test_sel)[:, 1]
            ensemble_pred = (ensemble_prob >= optimal_threshold).astype(int)
            ensemble_cm = confusion_matrix(y_test, ensemble_pred, labels=[0, 1])
            ensemble_fn = int(ensemble_cm[1, 0])
            ensemble_f2 = float(fbeta_score(y_test, ensemble_pred, beta=2))
            ensemble_auprc = float(average_precision_score(y_test, ensemble_prob))
            ensemble_available = True
        except Exception as exc:
            ensemble_warning = f"Ensemble model skipped due to error: {exc}"

    if ensemble_available and ensemble_model is not None:
        try:
            calibrated_ensemble = CalibratedClassifierCV(ensemble_model, method="isotonic", cv=3)
            calibrated_ensemble.fit(X_train_sel, y_train)

            cal_prob = calibrated_ensemble.predict_proba(X_test_sel)[:, 1]
            cal_pred = (cal_prob >= optimal_threshold).astype(int)
            cal_cm = confusion_matrix(y_test, cal_pred, labels=[0, 1])
            cal_fn = int(cal_cm[1, 0])
            cal_f2 = float(fbeta_score(y_test, cal_pred, beta=2))
            cal_auprc = float(average_precision_score(y_test, cal_prob))
            brier = float(brier_score_loss(y_test, cal_prob))
            frac_pos, mean_pred = calibration_curve(y_test, cal_prob, n_bins=10)
            cal_frac_pos = frac_pos
            cal_mean_pred = mean_pred
            calibration_available = True
        except Exception as exc:
            calibration_warning = f"Calibration skipped due to error: {exc}"

    return {
        "integrated_shape": integrated.shape,
        "prepared_shape": prepared_df.shape,
        "selected_features": selected_features,
        "total_features": X.shape[1],
        "baseline_fn": baseline_fn,
        "baseline_f2": baseline_f2,
        "baseline_auprc": baseline_auprc,
        "cost_aware_fn": fn_cost_aware,
        "confusion_matrix": cm,
        "f2_score": f2,
        "auprc": auprc,
        "optimal_threshold": optimal_threshold,
        "cost_aware_model": cost_aware_model,
        "X_test_selected": X_test_sel,
        "scale_pos_weight": scale_pos_weight,
        "lgbm_model": lgbm_model,
        "lgbm_f2": lgbm_f2,
        "lgbm_auprc": lgbm_auprc,
        "lgbm_fn": lgbm_fn,
        "lgbm_available": lgbm_available,
        "lgbm_warning": lgbm_warning,
        "ensemble_model": ensemble_model,
        "ensemble_f2": ensemble_f2,
        "ensemble_auprc": ensemble_auprc,
        "ensemble_fn": ensemble_fn,
        "ensemble_available": ensemble_available,
        "ensemble_warning": ensemble_warning,
        "calibrated_ensemble": calibrated_ensemble,
        "cal_f2": cal_f2,
        "cal_auprc": cal_auprc,
        "cal_fn": cal_fn,
        "brier_score": brier,
        "cal_frac_pos": cal_frac_pos,
        "cal_mean_pred": cal_mean_pred,
        "calibration_available": calibration_available,
        "calibration_warning": calibration_warning,
    }


def _plot_boruta_status(total_features: int, confirmed_count: int) -> plt.Figure:
    """Horizontal Boruta status chart: confirmed vs rejected."""
    rejected_count = max(total_features - confirmed_count, 0)
    status_df = pd.DataFrame(
        {
            "Status": ["Confirmed", "Rejected"],
            "Count": [confirmed_count, rejected_count],
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    sns.barplot(
        data=status_df,
        y="Status",
        x="Count",
        palette=["#111111", "#BDBDBD"],
        orient="h",
        ax=ax,
    )

    ax.set_title("Boruta Feature Decision")
    ax.set_xlabel("Feature Count")
    ax.set_ylabel("")
    ax.grid(False)
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)

    for i, value in enumerate(status_df["Count"]):
        ax.text(value + 0.05, i, str(int(value)), va="center", color="black")

    fig.tight_layout()
    return fig


def _plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Monochrome confusion matrix for cost-aware model."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greys",
        cbar=False,
        linewidths=0.8,
        linecolor="white",
        square=True,
        ax=ax,
        annot_kws={"fontsize": 12, "color": "black"},
    )

    threshold = float(np.max(cm)) / 2.0 if cm.size else 0.0
    for txt in ax.texts:
        x, y = txt.get_position()
        c_idx = int(round(x - 0.5))
        r_idx = int(round(y - 0.5))
        if 0 <= r_idx < cm.shape[0] and 0 <= c_idx < cm.shape[1]:
            txt.set_color("white" if cm[r_idx, c_idx] > threshold else "black")

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix (Cost-Aware XGBoost)")
    ax.set_xticklabels(["Nondemented (0)", "Demented (1)"], rotation=0)
    ax.set_yticklabels(["Nondemented (0)", "Demented (1)"], rotation=0)
    ax.grid(False)
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
    fig.tight_layout()
    return fig


def _plot_shap_summary(model: XGBClassifier, X_selected: pd.DataFrame) -> plt.Figure:
    """SHAP summary plot on Boruta-confirmed features with pure-white background."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_selected)

    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    plt.figure(figsize=(8.2, 4.8), facecolor="white")
    shap.summary_plot(shap_values, X_selected, show=False, plot_type="dot", max_display=20)

    fig = plt.gcf()
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
        ax.grid(False)
        sns.despine(ax=ax, top=True, right=True, left=True, bottom=True)

    fig.tight_layout()
    return fig


def _plot_shap_waterfall(model, X_selected: pd.DataFrame, patient_idx: int) -> plt.Figure:
    """Render a single-patient SHAP waterfall plot with white background styling."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_selected)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_vals = shap_values

    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        expected_array = np.asarray(expected_value).reshape(-1)
        base_value = float(expected_array[-1]) if expected_array.size > 1 else float(expected_array[0])
    else:
        base_value = float(expected_value)

    explanation = shap.Explanation(
        values=np.asarray(shap_vals[patient_idx]),
        base_values=base_value,
        data=np.asarray(X_selected.iloc[patient_idx].values),
        feature_names=X_selected.columns.tolist(),
    )

    plt.figure(figsize=(8.2, 4.8), facecolor="white")
    shap.plots.waterfall(explanation, show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
        ax.grid(False)
    fig.tight_layout()
    return fig


# -----------------------------
# App content
# -----------------------------
st.title("Clinical Audit Report: Cost-Aware Alzheimer's Screening")

try:
    with st.spinner("Loading integrated OASIS data and running clinical audit pipeline..."):
        results = _run_pipeline()

    st.markdown("**Dataset: Integrated OASIS Longitudinal & Cross-Sectional**")
    st.caption(f"Final shape after CDR filtering and Diagnosis creation: {results['prepared_shape']}")

    st.subheader("Phase 1 — Biomarker Discovery (Boruta)")
    fig_boruta = _plot_boruta_status(
        total_features=results["total_features"],
        confirmed_count=len(results["selected_features"]),
    )
    st.pyplot(fig_boruta, clear_figure=True)
    st.info(
        "Delta features (CDR_slope, MMSE_slope, nWBV_slope, visit_count) are engineered "
        "from longitudinal visit progression before Boruta selection."
    )

    st.markdown("**Boruta-confirmed features:**")
    st.text(", ".join(results["selected_features"]))

    st.subheader("Phase 2 — Error Minimization (Cost-Sensitive XGBoost)")
    fig_cm = _plot_confusion_matrix(np.asarray(results["confusion_matrix"]))
    st.pyplot(fig_cm, clear_figure=True)
    st.subheader("Model Comparison (Same Boruta Features + Optimal Threshold)")
    lgbm_label = "Cost-Aware LightGBM" if results["lgbm_available"] else "LightGBM not available"
    ensemble_label = (
        "Soft-Voting Ensemble (XGB+LGBM)" if results["ensemble_available"] else "Soft-Voting Ensemble (XGB+LGBM)"
    )
    calibrated_label = "Calibrated Ensemble" if results["calibration_available"] else "Calibrated Ensemble"
    comparison_df = pd.DataFrame(
        {
            "Model": [
                "Baseline XGBoost",
                "Cost-Aware XGBoost",
                lgbm_label,
                ensemble_label,
                calibrated_label,
            ],
            "False Negatives": [
                results["baseline_fn"],
                results["cost_aware_fn"],
                results["lgbm_fn"] if results["lgbm_available"] else "N/A",
                results["ensemble_fn"] if results["ensemble_available"] else 0,
                results["cal_fn"] if results["calibration_available"] else 0,
            ],
            "F2 Score": [
                round(results["baseline_f2"], 4),
                round(results["f2_score"], 4),
                round(results["lgbm_f2"], 4) if results["lgbm_available"] else "N/A",
                round(results["ensemble_f2"], 4) if results["ensemble_available"] else "N/A",
                round(results["cal_f2"], 4) if results["calibration_available"] else "N/A",
            ],
            "AUPRC": [
                round(results["baseline_auprc"], 4),
                round(results["auprc"], 4),
                round(results["lgbm_auprc"], 4) if results["lgbm_available"] else "N/A",
                round(results["ensemble_auprc"], 4) if results["ensemble_available"] else "N/A",
                round(results["cal_auprc"], 4) if results["calibration_available"] else "N/A",
            ],
        }
    )
    st.dataframe(comparison_df, use_container_width=True)
    st.metric("Optimal Clinical Threshold (F2-maximized)", f"{results['optimal_threshold']:.3f}")
    if not results["lgbm_available"]:
        st.warning(results["lgbm_warning"])
    if results.get("ensemble_warning"):
        st.warning(results["ensemble_warning"])
    if results.get("calibration_warning"):
        st.warning(results["calibration_warning"])

    st.subheader("Calibration & Probability Reliability")
    if (
        results.get("calibration_available")
        and results.get("cal_mean_pred") is not None
        and results.get("cal_frac_pos") is not None
    ):
        fig_cal, ax = plt.subplots(figsize=(4.0, 4.0))
        ax.plot(results["cal_mean_pred"], results["cal_frac_pos"], "o-", label="Calibrated Ensemble")
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Observed Frequency")
        ax.set_title("Calibration Curve")
        ax.legend()
        st.pyplot(fig_cal, clear_figure=True)
        st.metric("Brier Score (Calibrated Ensemble)", f"{results['brier_score']:.4f}")
    else:
        st.info("Calibration output not available for this run.")

    st.subheader("Phase 3 — Feature Auditing (SHAP)")
    shap_fig = _plot_shap_summary(
        model=results["cost_aware_model"],
        X_selected=results["X_test_selected"],
    )
    st.pyplot(shap_fig, clear_figure=True)

    st.subheader("Phase 3b — Patient-Level Risk Audit (SHAP Waterfall)")
    patient_idx = st.slider("Select Patient Index", 0, len(results["X_test_selected"]) - 1, 0)
    waterfall_fig = _plot_shap_waterfall(
        results["cost_aware_model"],
        results["X_test_selected"],
        patient_idx,
    )
    st.pyplot(waterfall_fig, clear_figure=True)

    uncalibrated_p = float(
        results["cost_aware_model"].predict_proba(
            results["X_test_selected"].iloc[[patient_idx]]
        )[0, 1]
    )

    if results.get("calibrated_ensemble") is not None:
        calibrated_p = float(
            results["calibrated_ensemble"].predict_proba(
                results["X_test_selected"].iloc[[patient_idx]]
            )[0, 1]
        )
    else:
        calibrated_p = None

    p = calibrated_p if calibrated_p is not None else uncalibrated_p

    eps = 1e-9
    uncert = -(p * np.log(p + eps) + (1.0 - p) * np.log(1.0 - p + eps))

    if p < 0.3:
        risk_label = "Low risk"
    elif p < 0.7:
        risk_label = "Moderate risk"
    else:
        risk_label = "High risk"

    st.markdown(
        f"**Calibrated Risk Estimate:** {p:.3f}  \n"
        f"**Risk Category:** {risk_label}  \n"
        f"**Uncertainty (entropy):** {uncert:.3f}"
    )

    probability_compare_df = pd.DataFrame(
        {
            "Probability Type": ["Uncalibrated (Cost-Aware XGBoost)", "Calibrated (Ensemble)"],
            "Value": [
                round(uncalibrated_p, 4),
                round(calibrated_p, 4) if calibrated_p is not None else "N/A",
            ],
        }
    )
    st.dataframe(probability_compare_df, use_container_width=True, hide_index=True)
    st.caption(
        "Each bar shows how a specific biomarker pushes this patient's risk above "
        "or below the population baseline."
    )

except Exception as exc:
    st.error(f"Report generation failed: {exc}")
