# Credit Risk Scoring & Loan Default Analysis

This project develops an interpretable, regulatory-compliant credit risk scoring model for Axlero's fintech clients to predict loan defaults across a four-week lifecycle: data auditing and KNN imputation (Week 1), Weight of Evidence / Information Value encoding (Week 2), gradient-boosted modeling with threshold optimization (Week 3), and SHAP explainability with an executive report (Week 4), all wrapped in Scikit-Learn Pipelines.

## Directory Structure

- `data/raw/` — Immutable raw input datasets (excluded from version control).
- `data/interim/` — Cleaned and imputed intermediate datasets (excluded from version control).
- `data/processed/` — Final model-ready feature matrices (excluded from version control).
- `notebooks/` — Exploratory analysis and auditing Jupyter notebooks (`01_data_audit.ipynb`).
- `src/` — Modular Python source code for feature engineering (`features.py`), Scikit-Learn pipelines (`pipeline.py`), training (`train.py`), and evaluation (`evaluate.py`).
- `reports/figures/` — Generated statistical reports and visualizations.
- `tests/` — Automated unit and pipeline validation tests.

## Project Constraints

- Feature selection will use statistical tests (Chi-Square for categorical, ANOVA for continuous).
- Git commits must remain atomic.
