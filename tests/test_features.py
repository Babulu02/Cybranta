"""Pytest suite for src/features.py (circularity, hour encoding, rare-value grouping)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    FULL_MODEL_COLS,
    LABEL_RULE_INPUT_COLS,
    RareFrequencyEncoder,
    encode_hour_cyclical,
)


def test_zero_label_feature_circularity() -> None:
    """Assert intersection of label-rule inputs and model-feature columns is empty."""
    overlap = set(FULL_MODEL_COLS) & set(LABEL_RULE_INPUT_COLS)
    assert overlap == set(), f"Circularity found: {overlap}"


def test_hour_cyclical_encoding() -> None:
    ts = pd.Series([
        "2026-10-01T00:00:00Z",
        "2026-10-01T06:00:00Z",
        "2026-10-01T12:00:00Z",
        "2026-10-01T18:00:00Z",
        "2026-10-01T23:59:00Z",
    ])
    sin_h, cos_h = encode_hour_cyclical(ts)
    np.testing.assert_allclose(sin_h**2 + cos_h**2, np.ones(5), atol=1e-5)
    assert abs(float(sin_h[0]) - 0.0) < 1e-5
    assert abs(float(cos_h[0]) - 1.0) < 1e-5
    assert np.hypot(sin_h[4] - sin_h[0], cos_h[4] - cos_h[0]) < 0.01


def test_rare_value_grouping() -> None:
    fit_df = pd.DataFrame({
        "source_asn": ["100"] * 25 + ["200"] * 19 + [None] * 5,
        "hassh": ["h1"] * 20 + ["h2"] * 5 + ["h3"] * 24,
    })
    enc = RareFrequencyEncoder(cols=["source_asn", "hassh"], min_freq=20).fit(fit_df)
    test_df = pd.DataFrame({
        "source_asn": ["100", "200", None, "999_unseen"],
        "hassh": ["h1", "h2", "h3", "h_unseen"],
    })
    out = enc.transform(test_df)
    assert out["source_asn_grouped"].tolist() == ["100", "other", "__MISSING__", "other"]
    assert out["hassh_grouped"].tolist() == ["h1", "other", "h3", "other"]
