"""Comprehensive read-only data audit for PHANTOMGRID SSH Honeypot Dataset 2026 v1.1."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


DATA_DIR = Path("AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data")
OUT_DIR = Path("results/audit")

README_ROW_COUNTS = {
    "sessions": 201112,
    "events": 1394981,
    "commands": 125314,
    "tunnels": 24594,
    "injected_ssh_keys": 6002,
    "policy_decisions": 1327406,
    "regimes": 7,
}

README_REGIME_STATS = {
    ("random_after_failures", True): {"sessions": 32758, "authenticated": 752, "with_commands": 138},
    ("transition", True): {"sessions": 2830, "authenticated": 331, "with_commands": 4},
    ("root_only_fallback", True): {"sessions": 91693, "authenticated": 65651, "with_commands": 54654},
    ("accept_any", False): {"sessions": 6010, "authenticated": 5051, "with_commands": 0},
    ("accept_any", True): {"sessions": 67821, "authenticated": 64338, "with_commands": 60456},
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load all tables read-only
    tables = {
        "sessions": pd.read_csv(DATA_DIR / "sessions.csv.gz", parse_dates=["start_time", "end_time"], low_memory=False),
        "events": pd.read_csv(DATA_DIR / "events.csv.gz", low_memory=False),
        "commands": pd.read_csv(DATA_DIR / "commands.csv.gz", low_memory=False),
        "tunnels": pd.read_csv(DATA_DIR / "tunnels.csv.gz", low_memory=False),
        "injected_ssh_keys": pd.read_csv(DATA_DIR / "injected_ssh_keys.csv.gz", low_memory=False),
        "policy_decisions": pd.read_csv(DATA_DIR / "policy_decisions.csv.gz", low_memory=False),
        "regimes": pd.read_csv(DATA_DIR / "regimes.csv", low_memory=False),
    }

    sessions = tables["sessions"]

    # 2. Row counts vs README
    rc_rows = []
    mismatches = []
    for name, df in tables.items():
        actual = int(len(df))
        expected = README_ROW_COUNTS[name]
        diff = actual - expected
        rc_rows.append({
            "table": name,
            "actual_rows": actual,
            "readme_rows": expected,
            "diff": diff,
            "matches_readme": diff == 0,
        })
        if diff != 0:
            mismatches.append(f"Table {name}: actual={actual} vs README={expected} (diff={diff})")
    df_rc = pd.DataFrame(rc_rows)
    df_rc.to_csv(OUT_DIR / "row_counts_vs_readme.csv", index=False)

    # 3. Sessions per day & regime
    sessions["date"] = sessions["start_time"].dt.date
    sessions["regime_label"] = (
        sessions["auth_regime"].astype(str)
        + " (shell="
        + sessions["shell_available"].astype(str)
        + ")"
    )
    spd = (
        sessions.groupby(["date", "regime_label"])
        .size()
        .reset_index(name="sessions")
        .sort_values(["date", "regime_label"])
    )
    spd.to_csv(OUT_DIR / "sessions_per_day.csv", index=False)

    # Plot sessions per day colored by regime
    pivot_spd = spd.pivot(index="date", columns="regime_label", values="sessions").fillna(0)
    fig, ax = plt.subplots(figsize=(13, 5))
    pivot_spd.plot(kind="bar", stacked=True, width=0.85, ax=ax, colormap="tab10")
    ax.set_title("PHANTOMGRID 2026 v1.1: Sessions per Day Colored by Auth Regime")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Sessions")
    # Thin out x-axis ticks for readability
    tick_idx = list(range(0, len(pivot_spd.index), 5))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([str(pivot_spd.index[i]) for i in tick_idx], rotation=35, ha="right")
    ax.legend(title="Regime", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sessions_per_day_by_regime.png", dpi=300)
    plt.close(fig)

    # 4. Sessions per auth_regime & share with commands > 0
    reg_df = (
        sessions.groupby(["auth_regime", "shell_available"], dropna=False)
        .agg(
            sessions=("session_id", "count"),
            authenticated=("authenticated", "sum"),
            with_commands=("commands", lambda s: int((s > 0).sum())),
            distinct_sources=("source_id", "nunique"),
        )
        .reset_index()
    )
    reg_df["share_with_commands_gt_0"] = reg_df["with_commands"] / reg_df["sessions"]

    for _, r in reg_df.iterrows():
        key = (r["auth_regime"], bool(r["shell_available"]))
        if key in README_REGIME_STATS:
            exp = README_REGIME_STATS[key]
            for field in ("sessions", "authenticated", "with_commands"):
                if int(r[field]) != exp[field]:
                    mismatches.append(
                        f"Regime {key} {field}: actual={int(r[field])} vs README={exp[field]}"
                    )
        else:
            mismatches.append(f"Unexpected regime {key} not in README Section 4")
    reg_df.to_csv(OUT_DIR / "sessions_per_regime.csv", index=False)

    # 5. Missingness per column across all tables
    miss_rows = []
    for tname, df in tables.items():
        n = len(df)
        for col in df.columns:
            n_miss = int(df[col].isna().sum())
            miss_rows.append({
                "table": tname,
                "column": col,
                "dtype": str(df[col].dtype),
                "n_missing": n_miss,
                "missing_rate": float(n_miss / n) if n > 0 else 0.0,
            })
    df_miss = pd.DataFrame(miss_rows)
    df_miss.to_csv(OUT_DIR / "missingness_per_column.csv", index=False)

    # 6. Top-20 source_id share of sessions
    total_sessions = len(sessions)
    top20 = (
        sessions.groupby("source_id")
        .agg(
            sessions=("session_id", "count"),
            with_commands=("commands", lambda s: int((s > 0).sum())),
            regimes=("auth_regime", lambda s: ",".join(sorted(s.unique()))),
        )
        .sort_values("sessions", ascending=False)
        .head(20)
        .reset_index()
    )
    top20["session_share"] = top20["sessions"] / total_sessions
    top20["cumulative_share"] = top20["session_share"].cumsum()
    top20.to_csv(OUT_DIR / "top20_sources.csv", index=False)

    # 7. hassh / client_version missing rate by data_source
    ds_miss = (
        sessions.groupby("data_source", dropna=False)
        .agg(
            sessions=("session_id", "count"),
            hassh_missing=("hassh", lambda s: int(s.isna().sum())),
            hassh_missing_rate=("hassh", lambda s: float(s.isna().mean())),
            client_version_missing=("client_version", lambda s: int(s.isna().sum())),
            client_version_missing_rate=("client_version", lambda s: float(s.isna().mean())),
        )
        .reset_index()
    )
    ds_miss.to_csv(OUT_DIR / "hassh_client_version_missing_by_data_source.csv", index=False)

    # 8. source_country distribution and source_asn cardinality
    country_dist = (
        sessions["source_country"]
        .fillna("<MISSING>")
        .value_counts()
        .rename_axis("source_country")
        .reset_index(name="sessions")
    )
    country_dist["share"] = country_dist["sessions"] / total_sessions
    country_dist.to_csv(OUT_DIR / "source_country_distribution.csv", index=False)

    asn_stats = {
        "n_distinct_source_id": int(sessions["source_id"].nunique()),
        "n_distinct_source_net24_id": int(sessions["source_net24_id"].nunique()),
        "n_distinct_source_asn": int(sessions["source_asn"].nunique(dropna=True)),
        "n_missing_source_asn": int(sessions["source_asn"].isna().sum()),
        "n_distinct_source_country": int(sessions["source_country"].nunique(dropna=True)),
        "n_missing_source_country": int(sessions["source_country"].isna().sum()),
        "top_10_asn_counts": sessions["source_asn"].value_counts(dropna=False).head(10).to_dict(),
    }

    # Check README summary counts
    summary_checks = {
        "distinct_sources": (int(sessions["source_id"].nunique()), 5827),
        "distinct_net24": (int(sessions["source_net24_id"].nunique()), 4455),
        "distinct_asns": (int(sessions["source_asn"].nunique(dropna=True)), 1043),
        "distinct_countries": (int(sessions["source_country"].nunique(dropna=True)), 119),
        "authenticated_sessions": (int(sessions["authenticated"].sum()), 136123),
        "sessions_with_commands": (int((sessions["commands"] > 0).sum()), 115252),
        "sessions_with_tunnels": (int((sessions["tunnel_requests"] > 0).sum()), 8280),
        "cowrie_sessions": (int((sessions["data_source"] == "cowrie").sum()), 93374),
        "research_sessions": (int((sessions["data_source"] == "research").sum()), 107738),
    }
    for k, (actual, expected) in summary_checks.items():
        if actual != expected:
            mismatches.append(f"Summary {k}: actual={actual} vs README={expected} (diff={actual - expected})")

    audit_json = {
        "row_counts": rc_rows,
        "summary_checks": {k: {"actual": v[0], "readme": v[1], "diff": v[0] - v[1]} for k, v in summary_checks.items()},
        "asn_and_country_cardinality": asn_stats,
        "mismatches_with_readme": mismatches,
    }
    with open(OUT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2, default=str)

    # Print report
    print("=== ROW COUNTS VS README ===")
    print(df_rc.to_string(index=False))

    print("\n=== SESSIONS PER AUTH REGIME & COMMAND SHARE ===")
    print(reg_df.to_string(index=False))

    print("\n=== HASSH & CLIENT_VERSION MISSING RATE BY DATA_SOURCE ===")
    print(ds_miss.to_string(index=False))

    print("\n=== TOP-20 SOURCE_ID SHARE OF SESSIONS ===")
    print(top20.to_string(index=False))

    print("\n=== SOURCE_COUNTRY TOP 15 & CARDINALITY ===")
    print(f"Distinct source_country (non-null): {asn_stats['n_distinct_source_country']} | Missing: {asn_stats['n_missing_source_asn']} ASN / {asn_stats['n_missing_source_country']} country")
    print(f"Distinct source_asn (non-null): {asn_stats['n_distinct_source_asn']} | Distinct source_id: {asn_stats['n_distinct_source_id']}")
    print(country_dist.head(15).to_string(index=False))

    print("\n=== NON-ZERO MISSINGNESS COLUMNS ===")
    non_zero_miss = df_miss[df_miss["n_missing"] > 0]
    print(non_zero_miss.to_string(index=False))

    print("\n=== MISMATCHES WITH README ===")
    if mismatches:
        for m in mismatches:
            print("  MISMATCH:", m)
    else:
        print("  NONE: All row counts, regime breakdowns, and summary statistics match the README.")


if __name__ == "__main__":
    main()
