"""Scikit-Learn Pipeline assembly for credit risk WoE feature transformation."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.features import ContinuousBinner, WoEEncoder

CONTINUOUS_FEATURES = ["int_rate", "dti", "inq_last_6mths"]
CATEGORICAL_FEATURES = ["grade"]


def build_credit_risk_pipeline(
    continuous_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    max_leaf_nodes: int = 5,
    min_samples_leaf: float = 0.05,
    enforce_monotonic: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Build the Week 2 credit risk preprocessing Pipeline.

    Note: KNNImputer is intentionally NOT included in this Pipeline because missing
    values were already imputed in Week 1 (fit strictly on the training split) and
    persisted in ``data/interim/loans_imputed.parquet``.
    """
    cont_cols = continuous_cols if continuous_cols is not None else CONTINUOUS_FEATURES
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "continuous_woe",
                ContinuousBinner(
                    max_leaf_nodes=max_leaf_nodes,
                    min_samples_leaf=min_samples_leaf,
                    enforce_monotonic=enforce_monotonic,
                    random_state=random_state,
                ),
                cont_cols,
            ),
            (
                "categorical_woe",
                WoEEncoder(laplace_smoothing=0.5, unseen_value=0.0),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")

    pipeline = Pipeline(steps=[("woe_transformer", preprocessor)])
    return pipeline


credit_risk_pipeline = build_credit_risk_pipeline()
