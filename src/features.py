"""Zero-circularity feature engineering for PHANTOMGRID 2026 v1.1 (commands > 0 ML scope).

Strictly excludes every column read by the label rules (commands, command, seq,
files_written, tunnel_requests, tun_distinct_*, login_attempts, login_successes,
distinct_usernames, authenticated, password_reuse_count, username, password_digest)
as well as src_train_sessions / src_train_active_days (which are identically 0 for
unseen test source_ids under source-grouped splits).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


DATA_DIR = Path("AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data")
OUT_FEATURES = Path("results/features.parquet")

# Explicit set of all columns used by label rules (must be disjoint from model features)
LABEL_RULE_INPUT_COLS = {
    "command",
    "seq",
    "commands",
    "files_written",
    "tunnel_requests",
    "tun_distinct_dst",
    "tun_distinct_ports",
    "login_attempts",
    "login_successes",
    "distinct_usernames",
    "authenticated",
    "password_reuse_count",
    "password_digest",
    "username",
    "first_username",
    "username_diversity",
    "username_entropy",
    "mean_password_length",
    "pw_has_lower",
    "pw_has_upper",
    "pw_has_digit",
    "pw_has_symbol",
}

MODEL_BEHAVIOURAL_COLS = [
    "duration_s",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "mean_inter_event_gap_s",
    "min_inter_event_gap_s",
    "has_kex",
    "has_session_params",
    "data_source",
]

MODEL_FINGERPRINT_COLS = [
    "hassh",
    "client_version",
    "protocol",
    "source_asn",
    "source_country",
]

FULL_MODEL_COLS = MODEL_BEHAVIOURAL_COLS + MODEL_FINGERPRINT_COLS

assert set(FULL_MODEL_COLS).isdisjoint(LABEL_RULE_INPUT_COLS), "Circularity detected!"

# Handshake/session-lifecycle events only (no command, login, or tunnel events)
HANDSHAKE_EVENT_TYPES = {
    "cowrie.session.connect",
    "cowrie.client.version",
    "cowrie.client.kex",
    "cowrie.session.params",
    "cowrie.session.closed",
    "cowrie.log.closed",
}


def encode_hour_cyclical(timestamps: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Encode timestamp hour onto the unit circle."""
    ts = pd.to_datetime(timestamps, utc=True)
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    angle = 2.0 * np.pi * hour_frac / 24.0
    return np.sin(angle).to_numpy(dtype=np.float32), np.cos(angle).to_numpy(dtype=np.float32)


class RareFrequencyEncoder:
    """Groups rare values (< min_freq in fit_df) into 'other' and computes frequency encoding."""

    def __init__(self, cols: List[str], min_freq: int = 20) -> None:
        self.cols = list(cols)
        self.min_freq = int(min_freq)
        self.kept_values_: Dict[str, set[str]] = {}
        self.freq_maps_: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _clean(s: pd.Series) -> pd.Series:
        return s.fillna("__MISSING__").astype(str)

    def fit(self, fit_df: pd.DataFrame) -> "RareFrequencyEncoder":
        n = max(len(fit_df), 1)
        self.kept_values_ = {}
        self.freq_maps_ = {}
        for col in self.cols:
            s = self._clean(fit_df[col])
            vc = s.value_counts()
            kept = set(vc[vc >= self.min_freq].index.tolist())
            kept.add("__MISSING__")
            self.kept_values_[col] = kept
            grouped = s.where(s.isin(kept), "other")
            gvc = grouped.value_counts()
            self.freq_maps_[col] = {k: float(v / n) for k, v in gvc.items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.cols:
            s = self._clean(df[col])
            grouped = s.where(s.isin(self.kept_values_[col]), "other")
            out[f"{col}_grouped"] = grouped
            fmap = self.freq_maps_[col]
            other_freq = fmap.get("other", 0.0)
            out[f"{col}_freq"] = grouped.map(fmap).fillna(other_freq).astype(np.float32)
        return out


def build_feature_matrices(
    train_df: pd.DataFrame,
    other_df: pd.DataFrame,
    feature_set: str = "full",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build leak-free numeric/encoded matrices fit strictly on train_df.

    feature_set: 'full' | 'behaviour_only' | 'fingerprint_only'
    """
    assert feature_set in {"full", "behaviour_only", "fingerprint_only"}
    parts_tr: List[np.ndarray] = []
    parts_ot: List[np.ndarray] = []
    names: List[str] = []

    if feature_set in {"full", "behaviour_only"}:
        num_cols = [
            "duration_s",
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "mean_inter_event_gap_s",
            "min_inter_event_gap_s",
            "has_kex",
            "has_session_params",
        ]
        parts_tr.append(train_df[num_cols].astype(np.float32).fillna(0.0).to_numpy())
        parts_ot.append(other_df[num_cols].astype(np.float32).fillna(0.0).to_numpy())
        names.extend(num_cols)

        ds_tr = pd.get_dummies(train_df["data_source"].astype(str), prefix="data_source", dtype=np.float32)
        ds_ot = pd.get_dummies(other_df["data_source"].astype(str), prefix="data_source", dtype=np.float32).reindex(
            columns=ds_tr.columns, fill_value=0.0
        )
        parts_tr.append(ds_tr.to_numpy())
        parts_ot.append(ds_ot.to_numpy())
        names.extend(list(ds_tr.columns))

    if feature_set in {"full", "fingerprint_only"}:
        hc_cols = ["source_asn", "hassh", "client_version"]
        enc = RareFrequencyEncoder(cols=hc_cols, min_freq=20).fit(train_df)
        tr_hc = enc.transform(train_df)[[f"{c}_freq" for c in hc_cols]]
        ot_hc = enc.transform(other_df)[[f"{c}_freq" for c in hc_cols]]
        parts_tr.append(tr_hc.to_numpy())
        parts_ot.append(ot_hc.to_numpy())
        names.extend(list(tr_hc.columns))

        top_countries = set(train_df["source_country"].value_counts().head(25).index)
        tr_c = train_df["source_country"].where(train_df["source_country"].isin(top_countries), "other")
        ot_c = other_df["source_country"].where(other_df["source_country"].isin(top_countries), "other")

        cat_tr = pd.get_dummies(
            pd.DataFrame({"protocol": train_df["protocol"].astype(str), "source_country": tr_c.astype(str)}),
            dtype=np.float32,
        )
        cat_ot = pd.get_dummies(
            pd.DataFrame({"protocol": other_df["protocol"].astype(str), "source_country": ot_c.astype(str)}),
            dtype=np.float32,
        ).reindex(columns=cat_tr.columns, fill_value=0.0)
        parts_tr.append(cat_tr.to_numpy())
        parts_ot.append(cat_ot.to_numpy())
        names.extend(list(cat_tr.columns))

    return np.hstack(parts_tr).astype(np.float32), np.hstack(parts_ot).astype(np.float32), names


def build_session_features(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Build one row per session (metadata + strictly non-circular handshake/network features)."""
    sessions = pd.read_csv(
        data_dir / "sessions.csv.gz",
        usecols=[
            "session_id",
            "start_time",
            "source_id",
            "source_asn",
            "source_country",
            "auth_regime",
            "shell_available",
            "data_source",
            "duration_s",
            "protocol",
            "hassh",
            "client_version",
        ],
        parse_dates=["start_time"],
        low_memory=False,
    )

    events = pd.read_csv(
        data_dir / "events.csv.gz",
        usecols=["event_time", "session_id", "event_type"],
        parse_dates=["event_time"],
        low_memory=False,
    )
    events = events[events["event_type"].isin(HANDSHAKE_EVENT_TYPES)].sort_values(["session_id", "event_time"])
    events["gap_s"] = events.groupby("session_id")["event_time"].diff().dt.total_seconds()
    gap_agg = events.groupby("session_id")["gap_s"].agg(
        mean_inter_event_gap_s="mean",
        min_inter_event_gap_s="min",
    )
    has_kex = (events["event_type"] == "cowrie.client.kex").groupby(events["session_id"]).any().rename("has_kex")
    has_params = (events["event_type"] == "cowrie.session.params").groupby(events["session_id"]).any().rename("has_session_params")

    feat = sessions.copy()
    feat["hassh"] = feat["hassh"].fillna("__MISSING__").astype(str)
    feat["client_version"] = feat["client_version"].fillna("__MISSING__").astype(str)
    feat["source_asn"] = feat["source_asn"].fillna(-1).astype(np.int64).astype(str).replace("-1", "__MISSING__")
    feat["source_country"] = feat["source_country"].fillna("__MISSING__").astype(str)

    hour_sin, hour_cos = encode_hour_cyclical(feat["start_time"])
    feat["hour_sin"] = hour_sin
    feat["hour_cos"] = hour_cos
    feat["day_of_week"] = feat["start_time"].dt.day_of_week.astype(np.int8)

    feat = feat.merge(gap_agg, on="session_id", how="left")
    feat = feat.merge(has_kex, on="session_id", how="left")
    feat = feat.merge(has_params, on="session_id", how="left")

    feat["mean_inter_event_gap_s"] = feat["mean_inter_event_gap_s"].fillna(0.0).astype(np.float32)
    feat["min_inter_event_gap_s"] = feat["min_inter_event_gap_s"].fillna(0.0).astype(np.float32)
    feat["has_kex"] = feat["has_kex"].fillna(False).astype(np.int8)
    feat["has_session_params"] = feat["has_session_params"].fillna(False).astype(np.int8)

    return feat


def main() -> None:
    OUT_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    df = build_session_features()
    df.to_parquet(OUT_FEATURES, index=False)
    print(f"Saved zero-circularity features to {OUT_FEATURES}: shape={df.shape}")
    print("Model feature columns:", FULL_MODEL_COLS)


if __name__ == "__main__":
    main()
