"""Exploratory Data Analysis for PHANTOMGRID SSH Honeypot Dataset 2026 v1.1."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

DATA_DIR = Path("AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data")
OUT_PATH = Path("results/eda_summary.json")


def main() -> None:
    sessions = pd.read_csv(
        DATA_DIR / "sessions.csv.gz",
        parse_dates=["start_time", "end_time"],
        low_memory=False,
    )
    commands = pd.read_csv(
        DATA_DIR / "commands.csv.gz",
        parse_dates=["event_time"],
        low_memory=False,
    )
    tunnels = pd.read_csv(
        DATA_DIR / "tunnels.csv.gz",
        parse_dates=["event_time"],
        low_memory=False,
    )
    keys = pd.read_csv(
        DATA_DIR / "injected_ssh_keys.csv.gz",
        parse_dates=["event_time"],
        low_memory=False,
    )

    # Events is 1.39M rows; read only needed columns first for summary
    events = pd.read_csv(
        DATA_DIR / "events.csv.gz",
        usecols=["event_time", "session_id", "event_type", "username", "password_length", "data_source"],
        low_memory=False,
    )

    summary = {
        "shapes": {
            "sessions": list(sessions.shape),
            "events": list(events.shape),
            "commands": list(commands.shape),
            "tunnels": list(tunnels.shape),
            "injected_ssh_keys": list(keys.shape),
        },
        "sessions_columns": list(sessions.columns),
        "sessions_nulls": sessions.isna().sum().to_dict(),
        "regime_breakdown": (
            sessions.groupby(["auth_regime", "shell_available", "sensor_identity"], dropna=False)
            .agg(
                n_sessions=("session_id", "count"),
                n_sources=("source_id", "nunique"),
                n_auth=("authenticated", "sum"),
                n_with_cmds=("commands", lambda s: int((s > 0).sum())),
                total_cmds=("commands", "sum"),
                n_with_tunnels=("tunnel_requests", lambda s: int((s > 0).sum())),
                n_with_files=("files_written", lambda s: int((s > 0).sum())),
                min_start=("start_time", "min"),
                max_start=("start_time", "max"),
            )
            .reset_index()
            .astype(str)
            .to_dict(orient="records")
        ),
        "top_10_sources": (
            sessions.groupby("source_id")
            .agg(
                n_sessions=("session_id", "count"),
                n_with_cmds=("commands", lambda s: int((s > 0).sum())),
                regimes=("auth_regime", lambda s: ",".join(sorted(s.unique()))),
            )
            .sort_values("n_sessions", ascending=False)
            .head(10)
            .reset_index()
            .to_dict(orient="records")
        ),
        "event_types": events["event_type"].value_counts().to_dict(),
        "top_30_commands": commands["command"].fillna("<EMPTY>").value_counts().head(30).to_dict(),
        "protocol_counts": sessions["protocol"].value_counts(dropna=False).to_dict(),
        "data_source_counts": sessions["data_source"].value_counts(dropna=False).to_dict(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== SHAPES ===")
    for k, v in summary["shapes"].items():
        print(f"  {k}: {v}")
    print("\n=== REGIME BREAKDOWN ===")
    for r in summary["regime_breakdown"]:
        print(
            f"  {r['auth_regime']} | shell={r['shell_available']} | id={r['sensor_identity']}: "
            f"sessions={r['n_sessions']}, sources={r['n_sources']}, auth={r['n_auth']}, "
            f"with_cmds={r['n_with_cmds']}, total_cmds={r['total_cmds']}, "
            f"tunnels={r['n_with_tunnels']}, files={r['n_with_files']} "
            f"[{r['min_start']} .. {r['max_start']}]"
        )
    print("\n=== TOP 10 SOURCES ===")
    for s in summary["top_10_sources"]:
        print(f"  {s['source_id']}: sessions={s['n_sessions']}, with_cmds={s['n_with_cmds']}, regimes={s['regimes']}")
    print("\n=== EVENT TYPES ===")
    for k, v in summary["event_types"].items():
        print(f"  {k}: {v}")
    print("\n=== TOP 20 COMMANDS ===")
    for i, (k, v) in enumerate(list(summary["top_30_commands"].items())[:20], 1):
        print(f"  {i:2d}. ({v:6d}) {k[:100]}")


if __name__ == "__main__":
    main()
