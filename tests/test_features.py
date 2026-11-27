"""Unit tests for Week 2 WoE/IV transformers and credit risk Pipeline."""

import numpy as np
import pandas as pd

from src.features import ContinuousBinner, WoEEncoder
from src.pipeline import build_credit_risk_pipeline


def test_woe_encoder_unseen_categories_and_laplace():
    X_train = pd.DataFrame(
        {
            "grade": ["A", "A", "A", "B", "B", "C", "C", "C"],
            "purpose": ["car", "car", "home", "home", "car", "home", "car", "home"],
        }
    )
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 0])

    encoder = WoEEncoder(laplace_smoothing=0.5, unseen_value=0.0)
    transformed_train = encoder.fit_transform(X_train, y_train)
    assert transformed_train.shape == X_train.shape
    assert not transformed_train.isna().any().any()

    # Unseen category 'Z' and 'medical' must map to neutral 0.0 without error
    X_test = pd.DataFrame({"grade": ["A", "Z"], "purpose": ["car", "medical"]})
    transformed_test = encoder.transform(X_test)
    assert transformed_test.loc[1, "grade"] == 0.0
    assert transformed_test.loc[1, "purpose"] == 0.0


def test_continuous_binner_and_pipeline():
    rng = np.random.default_rng(42)
    n = 400
    int_rate = rng.uniform(5, 25, size=n)
    dti = rng.uniform(0, 45, size=n)
    inq = rng.integers(0, 10, size=n)
    grade = rng.choice(["A", "B", "C", "D"], size=n)
    y = (0.15 * int_rate + 0.05 * dti + rng.normal(0, 1.5, size=n) > 3.2).astype(int)

    df = pd.DataFrame(
        {
            "int_rate": int_rate,
            "dti": dti,
            "inq_last_6mths": inq,
            "grade": grade,
        }
    )

    binner = ContinuousBinner(max_leaf_nodes=5, min_samples_leaf=0.05, random_state=42)
    binner.fit(df[["int_rate", "dti", "inq_last_6mths"]], y)
    assert set(binner.bin_edges_.keys()) == {"int_rate", "dti", "inq_last_6mths"}
    assert set(binner.woe_maps_.keys()) == {"int_rate", "dti", "inq_last_6mths"}

    pipe = build_credit_risk_pipeline()
    X_train, X_test = df.iloc[:300], df.iloc[300:]
    y_train = y[:300]
    pipe.fit(X_train, y_train)
    out_test = pipe.transform(X_test)
    assert out_test.shape == (100, 4)
    assert not out_test.isna().any().any()
