"""Versioned MITRE ATT&CK weak-labelling pipeline (v2.0.0).

Restricts ML classification strictly to command-bearing sessions (commands > 0)
with labels derived exclusively from command text. No-command sessions (commands == 0)
are handled by explicit deterministic rules outside the classifier and reported separately.
Classes with < 3 distinct source_id values are flagged as `campaign-specific` and excluded
from closed-set ML metrics.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import yaml


RULES_PATH = Path("rules/mitre_attack_rules.yaml")
DATA_DIR = Path("AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data")
OUT_DIR = Path("results/labels")

# Explicit documentation of every column read by the label rules (for circularity tests)
LABEL_RULE_INPUT_COLUMNS = {
    "commands.csv.gz": ["command", "seq"],
    "sessions.csv.gz": [
        "commands",
        "files_written",
        "tunnel_requests",
        "login_attempts",
        "login_successes",
        "distinct_usernames",
        "authenticated",
    ],
    "events.csv.gz": ["password_digest", "username"],
}


def load_rules(path: Path = RULES_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compile_command_rules(rules: dict) -> List[Tuple[str, str, str, List[re.Pattern]]]:
    compiled = []
    for entry in rules["command_rules"]:
        pats = [re.compile(p, re.IGNORECASE) for p in entry["patterns"]]
        compiled.append((entry["id"], entry["label"], entry.get("sub_label", entry["label"]), pats))
    return compiled


def match_line_first_or_priority(
    cmd: str,
    compiled_rules: List[Tuple[str, str, str, List[re.Pattern]]],
    priority_rank: Dict[str, int],
) -> Tuple[str, str, str]:
    """Match a command line; R_PROTO_PROBE takes precedence over substring rules."""
    hits: List[Tuple[str, str, str]] = []
    for rid, rlbl, rsub, pats in compiled_rules:
        if any(p.search(cmd) for p in pats):
            if rid == "R_PROTO_PROBE":
                return (rid, rlbl, rsub)
            hits.append((rid, rlbl, rsub))
    if not hits:
        return "R_JUNK_INPUT", "JUNK_INPUT", "JUNK_INPUT"
    # Exclude R_JUNK_INPUT catch-all if any specific rule matched
    specific = [h for h in hits if h[0] != "R_JUNK_INPUT"]
    pool = specific if specific else hits
    best = min(pool, key=lambda h: priority_rank.get(h[1], 999))
    return best


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    compiled_rules = compile_command_rules(rules)
    priority_rank: Dict[str, int] = {t: i for i, t in enumerate(rules["priority_order"])}

    sessions = pd.read_csv(
        DATA_DIR / "sessions.csv.gz",
        usecols=[
            "session_id",
            "source_id",
            "auth_regime",
            "shell_available",
            "commands",
            "login_attempts",
            "login_successes",
            "distinct_usernames",
            "authenticated",
            "tunnel_requests",
        ],
        low_memory=False,
    )

    raw_cmds = pd.read_csv(
        DATA_DIR / "commands.csv.gz",
        usecols=["session_id", "seq", "command"],
        low_memory=False,
    ).sort_values(["session_id", "seq"]).reset_index(drop=True)
    raw_cmds["cmd_clean"] = raw_cmds["command"].fillna("")

    # Match each command line
    line_labels: List[str] = []
    line_subs: List[str] = []
    sess_hits: Dict[str, List[Tuple[str, str]]] = {}
    for r in raw_cmds.itertuples(index=False):
        _, lbl, sub = match_line_first_or_priority(r.cmd_clean, compiled_rules, priority_rank)
        line_labels.append(lbl)
        line_subs.append(sub)
        sess_hits.setdefault(r.session_id, []).append((lbl, sub))

    raw_cmds["line_label"] = line_labels
    raw_cmds["line_sub_label"] = line_subs

    # Cross-session password reuse (used ONLY for no-command sessions outside ML)
    ev_pw = pd.read_csv(
        DATA_DIR / "events.csv.gz",
        usecols=["session_id", "password_digest"],
        low_memory=False,
    ).dropna(subset=["password_digest"])
    pw_cnt = ev_pw.groupby("password_digest")["session_id"].nunique()
    reused_digests = set(pw_cnt[pw_cnt > 1].index)
    sess_pw_reuse = set(ev_pw.loc[ev_pw["password_digest"].isin(reused_digests), "session_id"].unique())
    cs_min_users = int(rules["no_command_rules"]["credential_stuffing_min_usernames"])

    # Assign labels: command-bearing (ML scope) vs no-command (rule-handled outside ML)
    cmd_rows = []
    nocmd_rows = []
    for r in sessions.itertuples(index=False):
        if r.commands > 0:
            hits = sess_hits.get(r.session_id, [("JUNK_INPUT", "JUNK_INPUT")])
            best_lbl, best_sub = min(hits, key=lambda h: priority_rank.get(h[0], 999))
            cmd_rows.append({
                "session_id": r.session_id,
                "source_id": r.source_id,
                "auth_regime": r.auth_regime,
                "shell_available": r.shell_available,
                "num_commands": int(r.commands),
                "label": best_lbl,
                "sub_label": best_sub,
            })
        else:
            if r.tunnel_requests > 0:
                nc_lbl = "T1572_T1090_TUNNEL_ONLY"
            elif r.login_attempts == 0:
                nc_lbl = "SCAN_ONLY"
            elif (r.distinct_usernames >= cs_min_users or r.session_id in sess_pw_reuse) and r.login_successes == 0:
                nc_lbl = "CREDENTIAL_STUFFING"
            elif r.login_attempts > 0 and r.login_successes == 0:
                nc_lbl = "BRUTE_FORCE"
            else:
                nc_lbl = "AUTH_NO_CMD"
            nocmd_rows.append({
                "session_id": r.session_id,
                "source_id": r.source_id,
                "auth_regime": r.auth_regime,
                "shell_available": r.shell_available,
                "label": nc_lbl,
            })

    df_cmd_lbls = pd.DataFrame(cmd_rows)
    df_nocmd_lbls = pd.DataFrame(nocmd_rows)

    # Class-source concentration for command-bearing ML sessions
    conc = (
        df_cmd_lbls.groupby("label")
        .agg(sessions=("session_id", "count"), distinct_sources=("source_id", "nunique"))
        .reset_index()
    )
    top1 = (
        df_cmd_lbls.groupby(["label", "source_id"])
        .size()
        .groupby("label")
        .max()
        .rename("top1_source_sessions")
    )
    conc = conc.merge(top1, on="label")
    conc["top1_share"] = conc["top1_source_sessions"] / conc["sessions"]
    conc["share_of_cmd_sessions"] = conc["sessions"] / len(df_cmd_lbls)
    conc["campaign_specific"] = conc["distinct_sources"] < 3
    conc = conc.sort_values("sessions", ascending=False).reset_index(drop=True)
    conc.to_csv(OUT_DIR / "class_source_concentration.csv", index=False)

    campaign_specific_set = set(conc.loc[conc["campaign_specific"], "label"])
    df_cmd_lbls["campaign_specific"] = df_cmd_lbls["label"].isin(campaign_specific_set)
    df_cmd_lbls.to_parquet(OUT_DIR / "session_labels.parquet", index=False)
    df_nocmd_lbls.to_parquet(OUT_DIR / "no_command_labels.parquet", index=False)

    # Separate no-command summary
    nc_sum = (
        df_nocmd_lbls.groupby(["label", "auth_regime", "shell_available"])
        .size()
        .reset_index(name="sessions")
    )
    nc_sum.to_csv(OUT_DIR / "no_command_summary.csv", index=False)

    # Coverage by auth_regime (command-bearing ML sessions)
    cov = (
        df_cmd_lbls.groupby(["auth_regime", "shell_available", "label"], dropna=False)
        .size()
        .reset_index(name="sessions")
    )
    cov.to_csv(OUT_DIR / "coverage_by_auth_regime.csv", index=False)

    summary = {
        "rules_version": rules["version"],
        "total_sessions": int(len(sessions)),
        "command_sessions_ml_scope": int(len(df_cmd_lbls)),
        "no_command_sessions_outside_ml": int(len(df_nocmd_lbls)),
        "campaign_specific_classes_lt3_sources": sorted(campaign_specific_set),
        "closed_set_eligible_classes": sorted(set(conc["label"]) - campaign_specific_set),
        "unmatched_cmd_class_present": False,
    }
    with open(OUT_DIR / "label_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== COMMAND-BEARING ML SCOPE: CLASS-SOURCE CONCENTRATION ===")
    print(conc.to_string(index=False))
    print("\n=== NO-COMMAND SESSIONS (OUTSIDE ML CLASSIFIER) ===")
    print(df_nocmd_lbls["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
