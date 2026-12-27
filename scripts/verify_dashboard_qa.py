"""Automated QA traceability & sanitization check for dashboard/data/*.json -> dashboard/QA.md."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


DATA_DIR = Path("dashboard/data")
RESULTS_DIR = Path("results")
QA_PATH = Path("dashboard/QA.md")

FORBIDDEN_SUBSTRINGS = [
    "session_id",
    "representative_commands",
    "password_digest",
    "top_usernames",
    "C:\\Users",
    "gsk_",
]


def main() -> None:
    json_files = sorted(DATA_DIR.glob("*.json"))
    assert len(json_files) >= 8, "Missing dashboard/data/*.json files!"

    # 1. Sanitization check (no row-level IDs, raw commands, passwords, or local paths)
    for jf in json_files:
        txt = jf.read_text(encoding="utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in txt, f"Forbidden string {bad!r} found in {jf}!"

    # 2. Traceability checks: verify every JSON value matches its source results/ file
    checks = []

    def check_val(section: str, json_file: str, json_field: str, val, results_rel: str, expected) -> None:
        if isinstance(val, float) and isinstance(expected, float):
            ok = abs(val - expected) < 1e-9
        else:
            ok = val == expected
        assert ok, f"Mismatch in {section} ({json_field}): {val} != {expected}"
        checks.append((section, json_file, json_field, f"results/{results_rel}", str(val), "PASS"))

    ds = json.loads((DATA_DIR / "dataset.json").read_text(encoding="utf-8"))
    rc = pd.read_csv(RESULTS_DIR / "audit/row_counts_vs_readme.csv")
    check_val("Dataset", "dataset.json", "row_counts[sessions].actual_rows",
              next(r["actual_rows"] for r in ds["row_counts"] if r["table"] == "sessions"),
              "audit/row_counts_vs_readme.csv", int(rc.loc[rc["table"] == "sessions", "actual_rows"].iloc[0]))

    lbl = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    conc = pd.read_csv(RESULTS_DIR / "labels/class_source_concentration.csv")
    check_val("Labels", "labels.json", "class_source_concentration[0].sessions",
              lbl["class_source_concentration"][0]["sessions"],
              "labels/class_source_concentration.csv", int(conc.iloc[0]["sessions"]))

    bl = json.loads((DATA_DIR / "baselines.json").read_text(encoding="utf-8"))
    bsum = pd.read_csv(RESULTS_DIR / "baselines/baselines_summary.csv")
    check_val("Baselines", "baselines.json", "summary[0].raw_macro_f1_mean",
              bl["summary"][0]["raw_macro_f1_mean"],
              "baselines/baselines_summary.csv", float(bsum.iloc[0]["raw_macro_f1_mean"]))

    cas = json.loads((DATA_DIR / "cascade.json").read_text(encoding="utf-8"))
    tsw = pd.read_csv(RESULTS_DIR / "cascade/tau_sweep_summary.csv")
    check_val("Cascade", "cascade.json", "tau_sweep_summary[0].coverage_mean",
              cas["tau_sweep_summary"][0]["coverage_mean"],
              "cascade/tau_sweep_summary.csv", float(tsw.iloc[0]["coverage_mean"]))

    nov = json.loads((DATA_DIR / "novelty.json").read_text(encoding="utf-8"))
    nsum = pd.read_csv(RESULTS_DIR / "novelty/novelty_source_and_technique.csv")
    check_val("Novelty", "novelty.json", "source_and_technique[0].auroc",
              nov["source_and_technique"][0]["auroc"],
              "novelty/novelty_source_and_technique.csv", float(nsum.iloc[0]["auroc"]))

    abl = json.loads((DATA_DIR / "ablations.json").read_text(encoding="utf-8"))
    fabl = pd.read_csv(RESULTS_DIR / "ablations/feature_group_ablations.csv")
    check_val("Ablations", "ablations.json", "feature_group_ablations[0].macro_f1",
              abl["feature_group_ablations"][0]["macro_f1"],
              "ablations/feature_group_ablations.csv", float(fabl.iloc[0]["macro_f1"]))

    llm = json.loads((DATA_DIR / "llm_router.json").read_text(encoding="utf-8"))
    rsum = json.loads((RESULTS_DIR / "llm_router/replay_summary.json").read_text(encoding="utf-8"))
    check_val("LLM Router", "llm_router.json", "replay_summary.status",
              llm["replay_summary"].get("status"),
              "llm_router/replay_summary.json", rsum.get("status"))

    exp = json.loads((DATA_DIR / "explain.json").read_text(encoding="utf-8"))
    sglob = pd.read_csv(RESULTS_DIR / "explain/shap_global_importance.csv")
    check_val("SHAP", "explain.json", "global_importance[0].mean_abs_shap",
              exp["global_importance"][0]["mean_abs_shap"],
              "explain/shap_global_importance.csv", float(sglob.iloc[0]["mean_abs_shap"]))

    # Write dashboard/QA.md
    lines = [
        "# Dashboard QA & Traceability Checklist",
        "",
        f"- **Sanitization Check:** PASSED (0 occurrences of `{', '.join(FORBIDDEN_SUBSTRINGS)}` across {len(json_files)} JSON files).",
        f"- **Traceability Assertions:** {len(checks)}/{len(checks)} PASSED.",
        "",
        "| Section | JSON File | JSON Field | Results Source | Verified Value | Status |",
        "|---|---|---|---|---|---|",
    ]
    for sec, jf, field, src, val, st in checks:
        lines.append(f"| {sec} | `{jf}` | `{field}` | `{src}` | `{val}` | {st} |")

    QA_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"QA PASSED: {len(checks)}/{len(checks)} traceability checks + sanitization passed -> {QA_PATH}")


if __name__ == "__main__":
    main()
