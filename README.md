# Alzheimer's Disease Clinical Screening Pipeline

**Unique contribution:** Longitudinal delta feature engineering (CDR_slope, MMSE_slope, nWBV_slope, visit_count) from OASIS-2 visits + Boruta all-relevant biomarker selection + cost-sensitive XGBoost/LightGBM + soft-voting ensemble + isotonic probability calibration + PR-curve optimal threshold + patient-level SHAP and uncertainty-aware risk reporting.

## Architecture
1. Phase 1 - Longitudinal Delta Engineering: extract CDR progression rate, MMSE slope, and brain volume atrophy rate from multi-visit OASIS longitudinal data.
2. Phase 2 - Boruta Biomarker Discovery: statistically confirm all-relevant features using BorutaPy with balanced Random Forest.
3. Phase 3 - Cost-Sensitive Training: baseline XGBoost, cost-aware XGBoost, cost-aware LightGBM, and soft-voting ensemble evaluated at a PR-curve F2-optimal threshold.
4. Phase 4 - Calibration and Safety: isotonic calibration of ensemble probabilities, calibration curve/Brier score monitoring, and patient-level uncertainty estimation using entropy.
5. Phase 5 - SHAP Audit: global beeswarm + patient-level waterfall plots for clinical transparency.

## Run
pip install -r requirements.txt
streamlit run src/app.py

## Quick Alternative
cd src
streamlit run app.py

## Files
- src/app.py - Streamlit Clinical Audit UI (full pipeline)
- src/main.py - Standalone pipeline module (importable API)
- data/oasis_longitudinal.csv - OASIS-2 multi-visit longitudinal data
- data/oasis_cross-sectional.csv - OASIS-1 cross-sectional data
- requirements.txt - Python dependencies for quick setup
