"""Statistical feature selection and WoE/IV transformers for credit risk modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted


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


def classify_iv_strength(iv: float) -> str:
    """Classify Information Value (IV) predictive strength using standard credit risk thresholds."""
    if iv < 0.02:
        return "none"
    if iv < 0.1:
        return "weak"
    if iv <= 0.3:
        return "medium"
    return "strong"


def _to_dataframe(X: pd.DataFrame | np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """Convert array-like input to a DataFrame while preserving column names when available."""
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if columns is None:
        columns = [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=columns)


def _compute_woe_table(
    categories: pd.Series,
    y: np.ndarray,
    laplace_smoothing: float = 0.5,
) -> tuple[pd.DataFrame, dict[object, float], float]:
    """Compute per-category/bin WoE and overall IV with conditional Laplace smoothing."""
    tmp = pd.DataFrame({"category": categories, "target": y})
    grouped = (
        tmp.groupby("category", observed=False)["target"]
        .agg(total="count", bad="sum")
        .reset_index()
    )
    grouped["good"] = grouped["total"] - grouped["bad"]

    needs_smoothing = bool((grouped["good"] == 0).any() or (grouped["bad"] == 0).any())
    if needs_smoothing:
        good_adj = grouped["good"].astype(float) + laplace_smoothing
        bad_adj = grouped["bad"].astype(float) + laplace_smoothing
    else:
        good_adj = grouped["good"].astype(float)
        bad_adj = grouped["bad"].astype(float)

    dist_good = good_adj / good_adj.sum()
    dist_bad = bad_adj / bad_adj.sum()
    woe = np.log(dist_good / dist_bad)
    iv_contrib = (dist_good - dist_bad) * woe

    grouped["dist_good"] = dist_good
    grouped["dist_bad"] = dist_bad
    grouped["woe"] = woe
    grouped["iv_component"] = iv_contrib
    grouped["sample_share"] = grouped["total"] / grouped["total"].sum()
    grouped["default_rate"] = grouped["bad"] / grouped["total"].replace(0, np.nan)
    grouped["laplace_smoothed"] = needs_smoothing

    woe_map = dict(zip(grouped["category"], grouped["woe"].astype(float)))
    total_iv = float(iv_contrib.sum())
    return grouped, woe_map, total_iv


class WoEEncoder(BaseEstimator, TransformerMixin):
    """Scikit-Learn transformer that encodes categorical features using Weight of Evidence (WoE).

    Unseen categories encountered during ``transform`` are mapped to ``unseen_value``
    (default ``0.0``, neutral WoE).
    """

    def __init__(self, laplace_smoothing: float = 0.5, unseen_value: float = 0.0) -> None:
        self.laplace_smoothing = laplace_smoothing
        self.unseen_value = unseen_value

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "WoEEncoder":
        """Learn per-category WoE mappings from training data only."""
        X_df = _to_dataframe(X)
        y_arr = np.asarray(y, dtype=int)
        if len(X_df) != len(y_arr):
            raise ValueError("X and y must have the same number of rows.")

        self.feature_names_in_ = np.array(X_df.columns, dtype=object)
        self.n_features_in_ = X_df.shape[1]
        self.woe_maps_: dict[str, dict[object, float]] = {}
        self.iv_scores_: dict[str, float] = {}
        self.woe_tables_: dict[str, pd.DataFrame] = {}

        for col in X_df.columns:
            series = X_df[col].astype("object").fillna("__MISSING__")
            table, woe_map, total_iv = _compute_woe_table(
                series, y_arr, laplace_smoothing=self.laplace_smoothing
            )
            self.woe_maps_[col] = woe_map
            self.iv_scores_[col] = total_iv
            self.woe_tables_[col] = table

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Replace categorical values with learned WoE scores (unseen -> neutral 0.0)."""
        check_is_fitted(self, ["woe_maps_", "feature_names_in_"])
        X_df = _to_dataframe(X, columns=list(self.feature_names_in_))
        out = pd.DataFrame(index=X_df.index)
        for col in self.feature_names_in_:
            series = X_df[col].astype("object").fillna("__MISSING__")
            out[col] = series.map(self.woe_maps_[col]).fillna(self.unseen_value).astype(float)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names for Scikit-Learn Pipeline compatibility."""
        check_is_fitted(self, ["feature_names_in_"])
        return self.feature_names_in_.copy()


class ContinuousBinner(BaseEstimator, TransformerMixin):
    """Supervised decision-tree binner + WoE encoder for continuous credit risk features.

    Uses ``DecisionTreeClassifier(max_leaf_nodes=..., min_samples_leaf=...)`` to learn
    supervised bin edges on training data, enforces a minimum bin sample share (>= 5%),
    optionally merges adjacent bins to achieve monotonic default rates, and maps each
    bin to its training WoE value.
    """

    def __init__(
        self,
        max_leaf_nodes: int = 5,
        min_samples_leaf: float = 0.05,
        laplace_smoothing: float = 0.5,
        enforce_monotonic: bool = True,
        random_state: int = 42,
        unseen_value: float = 0.0,
    ) -> None:
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.laplace_smoothing = laplace_smoothing
        self.enforce_monotonic = enforce_monotonic
        self.random_state = random_state
        self.unseen_value = unseen_value

    def _fit_single_column_edges(self, s: pd.Series, y_arr: np.ndarray) -> list[float]:
        """Learn supervised bin edges for one continuous series using DecisionTreeClassifier."""
        tree = DecisionTreeClassifier(
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        tree.fit(s.to_numpy().reshape(-1, 1), y_arr)
        thresholds = sorted(
            set(
                float(t)
                for feat, t in zip(tree.tree_.feature, tree.tree_.threshold)
                if feat >= 0
            )
        )
        edges = [-np.inf] + thresholds + [np.inf]

        # Enforce minimum sample share per bin by merging undersized bins
        edges = self._merge_small_bins(s, edges, min_share=self.min_samples_leaf)

        # Enforce monotonic default rate across bins if requested
        if self.enforce_monotonic:
            edges = self._merge_non_monotonic_bins(s, y_arr, edges)

        return edges

    @staticmethod
    def _merge_small_bins(s: pd.Series, edges: list[float], min_share: float) -> list[float]:
        """Merge any bin whose sample share is below ``min_share`` into an adjacent bin."""
        edges = list(edges)
        while len(edges) > 3:
            binned = pd.cut(s, bins=edges, include_lowest=True)
            shares = binned.value_counts(sort=False, normalize=True).to_numpy()
            if (shares >= min_share).all():
                break
            min_idx = int(np.argmin(shares))
            # Remove inner boundary separating min_idx from its smaller neighbor
            if min_idx == 0:
                edges.pop(1)
            elif min_idx == len(shares) - 1:
                edges.pop(-2)
            elif shares[min_idx - 1] <= shares[min_idx + 1]:
                edges.pop(min_idx)
            else:
                edges.pop(min_idx + 1)
        return edges

    @staticmethod
    def _is_monotonic(rates: np.ndarray) -> bool:
        diffs = np.diff(rates)
        return bool(np.all(diffs >= -1e-12) or np.all(diffs <= 1e-12))

    def _merge_non_monotonic_bins(
        self, s: pd.Series, y_arr: np.ndarray, edges: list[float]
    ) -> list[float]:
        """Iteratively merge adjacent bins with smallest rate difference until monotonic."""
        edges = list(edges)
        while len(edges) > 3:
            binned = pd.cut(s, bins=edges, include_lowest=True)
            rates = (
                pd.DataFrame({"bin": binned, "y": y_arr})
                .groupby("bin", observed=False)["y"]
                .mean()
                .to_numpy()
            )
            if self._is_monotonic(rates):
                break
            # Merge the adjacent pair with the smallest absolute difference in default rate
            pair_diffs = np.abs(np.diff(rates))
            merge_idx = int(np.argmin(pair_diffs))
            edges.pop(merge_idx + 1)
        return edges

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "ContinuousBinner":
        """Learn supervised bin edges and WoE mappings from training data only."""
        X_df = _to_dataframe(X)
        y_arr = np.asarray(y, dtype=int)
        if len(X_df) != len(y_arr):
            raise ValueError("X and y must have the same number of rows.")

        self.feature_names_in_ = np.array(X_df.columns, dtype=object)
        self.n_features_in_ = X_df.shape[1]
        self.bin_edges_: dict[str, list[float]] = {}
        self.woe_maps_: dict[str, dict[object, float]] = {}
        self.iv_scores_: dict[str, float] = {}
        self.bin_tables_: dict[str, pd.DataFrame] = {}

        for col in X_df.columns:
            s = X_df[col].astype(float)
            edges = self._fit_single_column_edges(s, y_arr)
            binned = pd.cut(s, bins=edges, include_lowest=True)
            table, woe_map, total_iv = _compute_woe_table(
                binned, y_arr, laplace_smoothing=self.laplace_smoothing
            )
            self.bin_edges_[col] = edges
            self.woe_maps_[col] = woe_map
            self.iv_scores_[col] = total_iv
            self.bin_tables_[col] = table

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Apply learned bin edges and map bins to their training WoE values."""
        check_is_fitted(self, ["bin_edges_", "woe_maps_", "feature_names_in_"])
        X_df = _to_dataframe(X, columns=list(self.feature_names_in_))
        out = pd.DataFrame(index=X_df.index)
        for col in self.feature_names_in_:
            s = X_df[col].astype(float)
            binned = pd.cut(s, bins=self.bin_edges_[col], include_lowest=True)
            out[col] = binned.map(self.woe_maps_[col]).astype(float).fillna(self.unseen_value)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names for Scikit-Learn Pipeline compatibility."""
        check_is_fitted(self, ["feature_names_in_"])
        return self.feature_names_in_.copy()
