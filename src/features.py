"""Statistical feature selection helpers for credit risk modeling."""

from __future__ import annotations

import pandas as pd
from scipy.stats import chi2_contingency, f_oneway


def get_statistical_test_results(
    df: pd.DataFrame,
    target_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run Chi-Square and one-way ANOVA tests for all features against a binary target.

    Categorical features (object, category, string, or bool dtypes) are tested using
    Pearson's Chi-Square test of independence (`scipy.stats.chi2_contingency`).
    Numerical features are tested across the two target classes using one-way ANOVA
    (`scipy.stats.f_oneway`) after dropping missing values per feature.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset containing feature columns and the binary target column.
    target_col : str
        Name of the binary target column (e.g., ``"loan_status"``).
    alpha : float, default=0.05
        Significance threshold used to compute ``significant_at_0.05``.

    Returns
    -------
    pd.DataFrame
        Combined test summary sorted by ``p_value`` ascending, with columns:
        ``["feature", "test_type", "statistic", "p_value", "significant_at_0.05"]``.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    target_values = df[target_col].dropna().unique()
    if len(target_values) != 2:
        raise ValueError(
            f"Target column '{target_col}' must be binary; found {len(target_values)} classes."
        )

    feature_cols = [col for col in df.columns if col != target_col]
    results: list[dict[str, object]] = []

    for col in feature_cols:
        series = df[col]
        is_categorical = (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        )

        valid = df[[col, target_col]].dropna()
        if is_categorical:
            contingency = pd.crosstab(valid[col], valid[target_col])
            chi2_stat, p_val, _, _ = chi2_contingency(contingency)
            results.append(
                {
                    "feature": col,
                    "test_type": "Chi-Square",
                    "statistic": float(chi2_stat),
                    "p_value": float(p_val),
                    "significant_at_0.05": bool(p_val < alpha),
                }
            )
        else:
            groups = [
                valid.loc[valid[target_col] == cls, col].to_numpy()
                for cls in sorted(target_values)
            ]
            f_stat, p_val = f_oneway(*groups)
            results.append(
                {
                    "feature": col,
                    "test_type": "ANOVA",
                    "statistic": float(f_stat),
                    "p_value": float(p_val),
                    "significant_at_0.05": bool(p_val < alpha),
                }
            )

    result_df = pd.DataFrame(results).sort_values("p_value", ascending=True).reset_index(drop=True)
    return result_df
