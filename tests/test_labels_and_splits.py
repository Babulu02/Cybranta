"""Pytest suite for src/labels.py and src/splits.py."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.labels import compile_command_rules, load_rules, match_line_first_or_priority
from src.splits import compute_source_balanced_weights, make_rolling_origin_folds


def test_label_rules_cover_known_patterns() -> None:
    rules = load_rules()
    compiled = compile_command_rules(rules)
    pr = {t: i for i, t in enumerate(rules["priority_order"])}

    _, lbl1, _ = match_line_first_or_priority('echo -e "\\x6F\\x6B"', compiled, pr)
    assert lbl1 == "EXEC_CHECK"

    _, lbl2, sub2 = match_line_first_or_priority("/bin/./uname -s -v -n -r -m", compiled, pr)
    assert lbl2 == "DISCOVERY" and sub2 == "T1082"

    _, lbl3, _ = match_line_first_or_priority("User-Agent: curl/7.64.1", compiled, pr)
    assert lbl3 == "RECON_PROTOCOL_PROBE"

    _, lbl4, _ = match_line_first_or_priority("Call-ID: 50000", compiled, pr)
    assert lbl4 == "RECON_PROTOCOL_PROBE"


def test_rolling_origin_no_leakage() -> None:
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "session_id": [f"s{i}" for i in range(n)],
        "start_time": pd.date_range("2026-10-01", periods=n, freq="h", tz="UTC"),
        "source_id": [f"SRC_{i // 5}" for i in range(n)],
        "label": rng.choice(["EXEC_CHECK", "DISCOVERY", "T1098_T1136"], size=n),
    })
    folds = make_rolling_origin_folds(df, n_blocks=5)
    assert len(folds) == 4
    for _, tr, va, te, _ in folds:
        assert set(tr["source_id"]).isdisjoint(set(te["source_id"]))
        assert set(va["source_id"]).isdisjoint(set(te["source_id"]))
        assert set(tr["source_id"]).isdisjoint(set(va["source_id"]))
        assert max(tr["start_time"].max(), va["start_time"].max()) <= te["start_time"].min()


def test_source_balanced_weights_sum() -> None:
    df = pd.DataFrame({"source_id": ["A", "A", "A", "B"]})
    w = compute_source_balanced_weights(df)
    np.testing.assert_allclose(w, [1 / 3, 1 / 3, 1 / 3, 1.0])
