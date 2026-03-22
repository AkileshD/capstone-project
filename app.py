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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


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


OASIS_FEATURES: List[str] = ["M/F", "Age", "Educ", "SES", "MMSE", "eTIV", "nWBV", "ASF", "CDR"]


def _resolve_csv_path(filename: str) -> Path:
    """Resolve required CSV path from common project locations."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / filename,
        here / "data" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {filename}. Expected in either '{here}' or '{here / 'data'}'."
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
    baseline_pred = baseline_model.predict(X_test_sel)
    baseline_cm = confusion_matrix(y_test, baseline_pred, labels=[0, 1])
    baseline_fn = int(baseline_cm[1, 0])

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

    y_pred = cost_aware_model.predict(X_test_sel)
    y_prob = cost_aware_model.predict_proba(X_test_sel)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fn_cost_aware = int(cm[1, 0])
    f2 = float(fbeta_score(y_test, y_pred, beta=2))
    auprc = float(average_precision_score(y_test, y_prob))

    return {
        "integrated_shape": integrated.shape,
        "prepared_shape": prepared_df.shape,
        "selected_features": selected_features,
        "total_features": X.shape[1],
        "baseline_fn": baseline_fn,
        "cost_aware_fn": fn_cost_aware,
        "confusion_matrix": cm,
        "f2_score": f2,
        "auprc": auprc,
        "cost_aware_model": cost_aware_model,
        "X_test_selected": X_test_sel,
        "scale_pos_weight": scale_pos_weight,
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

    st.markdown("**Boruta-confirmed features:**")
    st.text(", ".join(results["selected_features"]))

    st.subheader("Phase 2 — Error Minimization (Cost-Sensitive XGBoost)")
    fig_cm = _plot_confusion_matrix(np.asarray(results["confusion_matrix"]))
    st.pyplot(fig_cm, clear_figure=True)

    st.markdown(
        f"""
        <div style="font-size: 1.25rem; font-weight: 700; color: #000000; line-height: 1.6;">
            Baseline XGBoost False Negatives: {results['baseline_fn']}<br/>
            Cost-Aware XGBoost False Negatives: {results['cost_aware_fn']}<br/>
            F<sub>2</sub> Score: {results['f2_score']:.4f} | AUPRC: {results['auprc']:.4f}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Phase 3 — Feature Auditing (SHAP)")
    shap_fig = _plot_shap_summary(
        model=results["cost_aware_model"],
        X_selected=results["X_test_selected"],
    )
    st.pyplot(shap_fig, clear_figure=True)

except Exception as exc:
    st.error(f"Report generation failed: {exc}")
