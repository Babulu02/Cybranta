"""Data loading, weak-label construction, non-leaking feature extraction, and grouped-temporal splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


FORBIDDEN_FEATURE_COLUMNS = {
    "session_id",
    "start_time",
    "end_time",
    "source_id",
    "source_net24_id",
    "source_as_name",
    "commands",
    "files_written",
    "command",
    "cmd_sig",
    "label",
    "auth_regime",
    "sensor_identity",
    "shell_available",
}

NON_COMMAND_EVENT_TYPES = {
    "cowrie.session.connect",
    "cowrie.client.version",
    "cowrie.client.kex",
    "cowrie.login.success",
    "cowrie.login.failed",
    "cowrie.session.params",
    "cowrie.direct-tcpip.request",
    "cowrie.direct-tcpip.data",
    "cowrie.direct-tcpip.ja4",
    "cowrie.direct-tcpip.ja4h",
}


def derive_weak_label(cmd_sig: str, authenticated: bool) -> str:
    """Derive weak session intent label strictly from command text and auth status."""
    if cmd_sig == "":
        return "auth_no_cmd" if authenticated else "auth_failed"
    cl = cmd_sig.lower()
    if any(
        k in cl
        for k in (
            "ssh-rsa",
            "ssh-ed25519",
            "chpasswd",
            "passwd",
            "authorized_keys",
            "chattr -ia .ssh",
        )
    ):
        return "persistence_hijack"
    if any(k in cl for k in ("\\x6f\\x6b", "echo ok", "echo xsec", "echo test")):
        return "liveness_probe"
    if any(k in cl for k in ("uname", "cpuinfo", "lscpu", "whoami", "free -m", "df -h")):
        return "system_recon"
    return "other_rare"


def _extract_event_features(data_dir: Path, session_ids: set[str]) -> pd.DataFrame:
    """Aggregate strictly non-command event features per session_id."""
    events = pd.read_csv(
        data_dir / "events.csv.gz",
        usecols=[
            "event_time",
            "session_id",
            "event_type",
            "username",
            "password_length",
            "password_classes",
        ],
        parse_dates=["event_time"],
        low_memory=False,
    )
    events = events[
        events["session_id"].isin(session_ids)
        & events["event_type"].isin(NON_COMMAND_EVENT_TYPES)
    ].copy()

    # Session connect time and presence flags
    has_kex = (
        events[events["event_type"] == "cowrie.client.kex"]
        .groupby("session_id")
        .size()
        .rename("has_kex")
    )
    has_params = (
        events[events["event_type"] == "cowrie.session.params"]
        .groupby("session_id")
        .size()
        .rename("has_session_params")
    )
    connect_time = (
        events[events["event_type"] == "cowrie.session.connect"]
        .groupby("session_id")["event_time"]
        .min()
        .rename("connect_time")
    )

    login_ev = events[
        events["event_type"].isin(["cowrie.login.success", "cowrie.login.failed"])
    ].copy()

    login_ev["pw_len"] = pd.to_numeric(login_ev["password_length"], errors="coerce")
    pw_cls = login_ev["password_classes"].fillna("")
    login_ev["pw_has_l"] = pw_cls.str.contains("l", regex=False).astype(np.int8)
    login_ev["pw_has_u"] = pw_cls.str.contains("u", regex=False).astype(np.int8)
    login_ev["pw_has_d"] = pw_cls.str.contains("d", regex=False).astype(np.int8)
    login_ev["pw_has_s"] = pw_cls.str.contains("s", regex=False).astype(np.int8)
    uname = login_ev["username"].fillna("").astype(str)
    login_ev["is_root_user"] = (uname == "root").astype(np.int8)
    login_ev["is_admin_user"] = (uname == "admin").astype(np.int8)

    login_ev = login_ev.sort_values("event_time")
    login_agg = login_ev.groupby("session_id").agg(
        ev_n_login_failed=("event_type", lambda s: int((s == "cowrie.login.failed").sum())),
        ev_n_login_success=("event_type", lambda s: int((s == "cowrie.login.success").sum())),
        ev_mean_pw_len=("pw_len", "mean"),
        ev_max_pw_len=("pw_len", "max"),
        ev_min_pw_len=("pw_len", "min"),
        ev_pw_has_lower=("pw_has_l", "max"),
        ev_pw_has_upper=("pw_has_u", "max"),
        ev_pw_has_digit=("pw_has_d", "max"),
        ev_pw_has_symbol=("pw_has_s", "max"),
        ev_tried_root=("is_root_user", "max"),
        ev_tried_admin=("is_admin_user", "max"),
        ev_first_username=("username", "first"),
        first_login_time=("event_time", "min"),
    )

    out = pd.DataFrame(index=pd.Index(sorted(session_ids), name="session_id"))
    out = out.join(has_kex).join(has_params).join(connect_time).join(login_agg)
    out["has_kex"] = (out["has_kex"].fillna(0) > 0).astype(np.int8)
    out["has_session_params"] = (out["has_session_params"].fillna(0) > 0).astype(np.int8)
    out["time_to_first_login_s"] = (
        (out["first_login_time"] - out["connect_time"]).dt.total_seconds()
    )
    out = out.drop(columns=["connect_time", "first_login_time"])
    return out.reset_index()


def _extract_tunnel_features(data_dir: Path, session_ids: set[str]) -> pd.DataFrame:
    """Aggregate network tunnel request metadata per session_id."""
    tunnels = pd.read_csv(
        data_dir / "tunnels.csv.gz",
        usecols=["session_id", "dst_port", "tls_sni", "ja4", "ja4h"],
        low_memory=False,
    )
    tunnels = tunnels[tunnels["session_id"].isin(session_ids)].copy()
    tunnels["has_sni"] = tunnels["tls_sni"].notna().astype(np.int8)
    tunnels["has_ja4"] = tunnels["ja4"].notna().astype(np.int8)
    tunnels["has_ja4h"] = tunnels["ja4h"].notna().astype(np.int8)

    agg = tunnels.groupby("session_id").agg(
        tun_n_events=("dst_port", "count"),
        tun_n_dst_ports=("dst_port", "nunique"),
        tun_has_sni=("has_sni", "max"),
        tun_has_ja4=("has_ja4", "max"),
        tun_has_ja4h=("has_ja4h", "max"),
        tun_min_port=("dst_port", "min"),
        tun_max_port=("dst_port", "max"),
    )
    return agg.reset_index()


def load_regime_dataset(
    data_dir: str | Path,
    auth_regime: str,
    shell_available: bool = True,
) -> pd.DataFrame:
    """Load sessions for a single regime, attach non-leaking features and weak labels."""
    data_path = Path(data_dir)
    sessions = pd.read_csv(
        data_path / "sessions.csv.gz",
        parse_dates=["start_time", "end_time"],
        low_memory=False,
    )
    df = sessions[
        (sessions["auth_regime"] == auth_regime)
        & (sessions["shell_available"] == shell_available)
    ].copy()

    session_ids = set(df["session_id"])

    # Weak labels from commands.csv.gz (never used as features!)
    commands = pd.read_csv(
        data_path / "commands.csv.gz",
        usecols=["session_id", "seq", "command"],
        low_memory=False,
    )
    commands = commands[commands["session_id"].isin(session_ids)].copy()
    commands["command"] = commands["command"].fillna("")
    sess_cmds = (
        commands.sort_values("seq")
        .groupby("session_id")["command"]
        .apply(lambda s: " || ".join(s))
        .rename("cmd_sig")
    )
    df = df.merge(sess_cmds, on="session_id", how="left")
    df["cmd_sig"] = df["cmd_sig"].fillna("")
    df["label"] = [
        derive_weak_label(cmd, bool(auth))
        for cmd, auth in zip(df["cmd_sig"], df["authenticated"])
    ]

    # Non-leaking event & tunnel features
    ev_feats = _extract_event_features(data_path, session_ids)
    tun_feats = _extract_tunnel_features(data_path, session_ids)
    df = df.merge(ev_feats, on="session_id", how="left")
    df = df.merge(tun_feats, on="session_id", how="left")

    # Fill tunnel counts to 0 for sessions without tunnels
    for col in [
        "tun_n_events",
        "tun_n_dst_ports",
        "tun_has_sni",
        "tun_has_ja4",
        "tun_has_ja4h",
    ]:
        df[col] = df[col].fillna(0).astype(np.int32)

    # Derived non-leaking behavioural ratios & cyclical time
    df["client_version_missing"] = df["client_version"].isna().astype(np.int8)
    df["hassh_missing"] = df["hassh"].isna().astype(np.int8)
    df["client_version_len"] = df["client_version"].fillna("").str.len().astype(np.int16)
    df["authenticated_int"] = df["authenticated"].astype(np.int8)
    df["login_success_rate"] = df["login_successes"] / np.maximum(df["login_attempts"], 1)
    df["attempts_per_username"] = df["login_attempts"] / np.maximum(df["distinct_usernames"], 1)
    df["attempts_per_sec"] = df["login_attempts"] / np.maximum(df["duration_s"].fillna(0.0), 0.1)

    hour = df["start_time"].dt.hour + df["start_time"].dt.minute / 60.0
    dow = df["start_time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # Drop forbidden command/count columns immediately so they cannot leak downstream
    drop_cols = [c for c in ["commands", "files_written", "cmd_sig"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df.sort_values("start_time").reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return (numeric_cols, categorical_cols) strictly excluding forbidden columns."""
    categorical_cols = [
        "source_asn",
        "source_country",
        "protocol",
        "client_version",
        "hassh",
        "data_source",
        "ev_first_username",
    ]
    numeric_cols = [
        c
        for c in df.columns
        if c not in FORBIDDEN_FEATURE_COLUMNS and c not in categorical_cols
    ]
    for c in numeric_cols + categorical_cols:
        assert c not in FORBIDDEN_FEATURE_COLUMNS, f"Leakage risk: {c}"
    return numeric_cols, categorical_cols


def grouped_temporal_split(
    df: pd.DataFrame,
    test_quantile: float = 0.70,
    val_quantile: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Strict grouped-by-source_id and temporal split.

    1. Test set: all sessions with start_time > t_test_cut (100% untouched).
    2. Train-pool: sessions with start_time <= t_test_cut, excluding any source_id
       that appears in test_df (zero source overlap).
    3. Inside train-pool, split temporally at val_quantile into train_df and val_df,
       excluding any source_id from train_df that appears in val_df.
    """
    df_sorted = df.sort_values("start_time").reset_index(drop=True)
    t_test_cut = df_sorted["start_time"].quantile(test_quantile)

    test_df = df_sorted[df_sorted["start_time"] > t_test_cut].copy()
    test_sources = set(test_df["source_id"])

    train_pool_raw = df_sorted[df_sorted["start_time"] <= t_test_cut]
    train_pool = train_pool_raw[~train_pool_raw["source_id"].isin(test_sources)].copy()

    t_val_cut = train_pool["start_time"].quantile(val_quantile)
    val_df = train_pool[train_pool["start_time"] > t_val_cut].copy()
    val_sources = set(val_df["source_id"])

    train_raw = train_pool[train_pool["start_time"] <= t_val_cut]
    train_df = train_raw[~train_raw["source_id"].isin(val_sources)].copy()

    # Hard Rule 2 assertions
    assert set(train_df["source_id"]).isdisjoint(set(test_df["source_id"]))
    assert set(val_df["source_id"]).isdisjoint(set(test_df["source_id"]))
    assert set(train_df["source_id"]).isdisjoint(set(val_df["source_id"]))
    assert train_df["start_time"].max() <= val_df["start_time"].min()
    assert val_df["start_time"].max() <= test_df["start_time"].min()

    meta = {
        "t_val_cut": str(t_val_cut),
        "t_test_cut": str(t_test_cut),
        "n_total": int(len(df_sorted)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_dropped_test_overlap": int(len(train_pool_raw) - len(train_pool)),
        "n_dropped_val_overlap": int(len(train_raw) - len(train_df)),
        "n_sources_train": int(train_df["source_id"].nunique()),
        "n_sources_val": int(val_df["source_id"].nunique()),
        "n_sources_test": int(test_df["source_id"].nunique()),
    }
    return train_df, val_df, test_df, meta
