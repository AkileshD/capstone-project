"""
Clinical Tabular Classification Pipeline (Alzheimer's Disease)
==============================================================

Objective:
- Minimize Type II error (false negatives) aggressively.
- Discover statistically supported biomarkers using Boruta.
- Train/evaluate a cost-sensitive XGBoost classifier.
- Audit model behavior with SHAP on Boruta-confirmed features.

Expected runtime inputs:
- X: pandas DataFrame (features)
- y: pandas Series/array-like binary labels where 1 = Alzheimer's positive.

Required libraries:
- pandas, numpy, scikit-learn, xgboost, boruta, shap
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd

from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class BorutaConfig:
	"""Configuration for Phase 1 (statistical biomarker discovery)."""

	n_estimators: int = 1000
	max_depth: int = 6
	alpha: float = 0.05
	perc: int = 100
	max_iter: int = 200
	random_state: int = 42
	n_jobs: int = -1


@dataclass(frozen=True)
class CostSensitiveXGBConfig:
	"""Configuration for Phase 2 (cost-sensitive classification)."""

	fn_penalty_multiplier: float = 3.0
	decision_threshold: float = 0.35
	n_splits: int = 5
	random_state: int = 42

	# Core XGBoost settings
	n_estimators: int = 500
	learning_rate: float = 0.03
	max_depth: int = 4
	min_child_weight: int = 2
	subsample: float = 0.9
	colsample_bytree: float = 0.9
	reg_alpha: float = 0.0
	reg_lambda: float = 1.0
	gamma: float = 0.0


def validate_binary_inputs(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
	"""Validate and standardize X/y for a robust clinical training pipeline."""
	if not isinstance(X, pd.DataFrame):
		raise TypeError("X must be a pandas DataFrame.")
	if X.empty:
		raise ValueError("X is empty.")

	y = pd.Series(y)
	if len(X) != len(y):
		raise ValueError("X and y must have the same number of rows.")

	# Reset index for safe alignment during CV operations.
	X = X.reset_index(drop=True)
	y = y.reset_index(drop=True)

	unique_labels = np.sort(y.unique())
	if len(unique_labels) != 2:
		raise ValueError(f"Expected binary target; found labels: {unique_labels.tolist()}")

	# Normalize to {0, 1} if needed. Highest label maps to 1 (positive class).
	if set(unique_labels) != {0, 1}:
		mapping = {unique_labels[0]: 0, unique_labels[1]: 1}
		y = y.map(mapping)
		print(f"[INFO] Normalized labels to binary mapping: {mapping}")

	return X, y


# -----------------------------
# Phase 1: Boruta biomarker discovery
# -----------------------------
def run_boruta_discovery(
	X: pd.DataFrame,
	y: pd.Series,
	cfg: BorutaConfig = BorutaConfig(),
) -> Tuple[pd.DataFrame, List[str], BorutaPy]:
	"""
	Run BorutaPy with a RandomForest estimator.
	Boruta compares each real feature to randomized shadow features and
	confirms features that are statistically superior under strict alpha.
	"""
	rf = RandomForestClassifier(
		n_estimators=cfg.n_estimators,
		max_depth=cfg.max_depth,
		class_weight="balanced_subsample",
		random_state=cfg.random_state,
		n_jobs=cfg.n_jobs,
	)

	selector = BorutaPy(
		estimator=rf,
		n_estimators="auto",
		alpha=cfg.alpha,
		perc=cfg.perc,
		max_iter=cfg.max_iter,
		random_state=cfg.random_state,
		verbose=0,
	)

	selector.fit(X.values, y.values)

	confirmed_mask = selector.support_
	confirmed_features = X.columns[confirmed_mask].tolist()

	if not confirmed_features:
		raise RuntimeError(
			"Boruta confirmed zero features. Increase max_iter or relax strictness slightly."
		)

	X_filtered = X[confirmed_features].copy()

	print("\n[Phase 1] Boruta complete")
	print(f"- Confirmed features: {len(confirmed_features)} / {X.shape[1]}")
	print(f"- Strict params: alpha={cfg.alpha}, perc={cfg.perc}, max_iter={cfg.max_iter}")

	return X_filtered, confirmed_features, selector


# -----------------------------
# Phase 2: Cost-sensitive XGBoost
# -----------------------------
def compute_dynamic_scale_pos_weight(
	y: pd.Series,
	fn_penalty_multiplier: float,
) -> float:
	"""
	Dynamically compute class weight emphasizing positives.

	scale_pos_weight = (N_negative / N_positive) * fn_penalty_multiplier

	Higher values penalize missed positives more strongly during training.
	"""
	y_arr = np.asarray(y)
	n_pos = int((y_arr == 1).sum())
	n_neg = int((y_arr == 0).sum())

	if n_pos == 0 or n_neg == 0:
		raise ValueError("Both classes must be present in y to compute class weights.")

	return float(max(1.0, (n_neg / n_pos) * fn_penalty_multiplier))


def build_cost_sensitive_xgb(
	scale_pos_weight: float,
	cfg: CostSensitiveXGBConfig = CostSensitiveXGBConfig(),
) -> XGBClassifier:
	"""Construct XGBoost model with cost-sensitive positive weighting."""
	return XGBClassifier(
		objective="binary:logistic",
		eval_metric="logloss",
		n_estimators=cfg.n_estimators,
		learning_rate=cfg.learning_rate,
		max_depth=cfg.max_depth,
		min_child_weight=cfg.min_child_weight,
		subsample=cfg.subsample,
		colsample_bytree=cfg.colsample_bytree,
		reg_alpha=cfg.reg_alpha,
		reg_lambda=cfg.reg_lambda,
		gamma=cfg.gamma,
		scale_pos_weight=scale_pos_weight,
		random_state=cfg.random_state,
		n_jobs=-1,
		tree_method="hist",
	)


def evaluate_cost_sensitive_model_cv(
	model: XGBClassifier,
	X: pd.DataFrame,
	y: pd.Series,
	decision_threshold: float,
	n_splits: int,
	random_state: int,
) -> Dict[str, Any]:
	"""
	Cross-validated clinical evaluation focused on asymmetric metrics only:
	- F2 score (recall-weighted)
	- AUPRC
	- Confusion matrix

	Accuracy is intentionally not reported.
	"""
	cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

	# Out-of-fold probabilities for robust evaluation without leakage.
	y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
	y_pred = (y_prob >= decision_threshold).astype(int)

	f2 = fbeta_score(y, y_pred, beta=2, pos_label=1)
	auprc = average_precision_score(y, y_prob)
	cm = confusion_matrix(y, y_pred, labels=[0, 1])
	tn, fp, fn, tp = cm.ravel()

	results = {
		"F2_score": float(f2),
		"AUPRC": float(auprc),
		"confusion_matrix": cm,
		"TN": int(tn),
		"FP": int(fp),
		"FN": int(fn),
		"TP": int(tp),
		"decision_threshold": float(decision_threshold),
	}

	print("\n[Phase 2] Cost-sensitive CV evaluation")
	print(f"- F2 Score: {results['F2_score']:.4f}")
	print(f"- AUPRC: {results['AUPRC']:.4f}")
	print(f"- Decision threshold: {results['decision_threshold']:.2f}")
	print("- Confusion matrix [[TN, FP], [FN, TP]]:")
	print(results["confusion_matrix"])

	return results


def train_final_cost_sensitive_model(
	X: pd.DataFrame,
	y: pd.Series,
	cfg: CostSensitiveXGBConfig = CostSensitiveXGBConfig(),
) -> Tuple[XGBClassifier, float]:
	"""Train final model on all Boruta-filtered data."""
	spw = compute_dynamic_scale_pos_weight(y, cfg.fn_penalty_multiplier)
	model = build_cost_sensitive_xgb(scale_pos_weight=spw, cfg=cfg)
	model.fit(X, y)

	print("\n[Phase 2] Final model fitted")
	print(f"- scale_pos_weight: {spw:.4f}")
	print(f"- fn_penalty_multiplier: {cfg.fn_penalty_multiplier:.2f}")

	return model, spw


# -----------------------------
# Phase 3: SHAP feature auditing
# -----------------------------
def run_shap_audit(
	trained_model: XGBClassifier,
	X_boruta_filtered: pd.DataFrame,
	max_display: int = 20,
) -> None:
	"""
	Build TreeExplainer and generate SHAP summary plot to audit feature impact.
	The plotted features are exactly the Boruta-confirmed features passed in.
	"""
	explainer = shap.TreeExplainer(trained_model)
	shap_values = explainer.shap_values(X_boruta_filtered)

	# SHAP API compatibility handling across versions.
	if isinstance(shap_values, list):
		shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

	print("\n[Phase 3] Rendering SHAP summary plot")
	plt.figure(figsize=(10, 6))
	shap.summary_plot(
		shap_values,
		X_boruta_filtered,
		plot_type="dot",
		max_display=max_display,
		show=True,
	)


def run_full_clinical_pipeline(
	X: pd.DataFrame,
	y: pd.Series,
	boruta_cfg: BorutaConfig = BorutaConfig(),
	xgb_cfg: CostSensitiveXGBConfig = CostSensitiveXGBConfig(),
) -> Dict[str, Any]:
	"""
	Orchestrate all three phases.

	Returns a dictionary with:
	- X_boruta_filtered
	- selected_features
	- boruta_selector
	- cv_metrics
	- final_model
	- final_scale_pos_weight
	"""
	X, y = validate_binary_inputs(X, y)

	# Phase 1: Statistical biomarker discovery
	X_boruta, selected_features, boruta_selector = run_boruta_discovery(X, y, boruta_cfg)

	# Phase 2: Cost-sensitive model + strict CV metrics
	dynamic_spw = compute_dynamic_scale_pos_weight(y, xgb_cfg.fn_penalty_multiplier)
	cv_model = build_cost_sensitive_xgb(scale_pos_weight=dynamic_spw, cfg=xgb_cfg)
	cv_metrics = evaluate_cost_sensitive_model_cv(
		model=cv_model,
		X=X_boruta,
		y=y,
		decision_threshold=xgb_cfg.decision_threshold,
		n_splits=xgb_cfg.n_splits,
		random_state=xgb_cfg.random_state,
	)

	# Final training for downstream interpretation/deployment
	final_model, final_spw = train_final_cost_sensitive_model(X_boruta, y, xgb_cfg)

	# Phase 3: SHAP audit of Boruta-confirmed feature space
	run_shap_audit(final_model, X_boruta)

	return {
		"X_boruta_filtered": X_boruta,
		"selected_features": selected_features,
		"boruta_selector": boruta_selector,
		"cv_metrics": cv_metrics,
		"final_model": final_model,
		"final_scale_pos_weight": final_spw,
	}


if __name__ == "__main__":
	# Example usage (adapt to your own DataFrame):
	# y = df["target"]
	# X = df.drop(columns=["target"])
	# results = run_full_clinical_pipeline(X, y)
	# print(results["selected_features"])
	pass

