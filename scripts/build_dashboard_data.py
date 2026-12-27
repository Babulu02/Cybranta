"""Build static JSON data files for dashboard/ strictly from results/ and RESULTS_MANIFEST.md."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import pandas as pd


RESULTS_DIR = Path("results")
OUT_DIR = Path("dashboard/data")


def _git_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip() or "UNAVAILABLE"
    except Exception:
        return "UNAVAILABLE"


def _read_csv(rel_path: str) -> tuple[list[dict] | None, str]:
    p = RESULTS_DIR / rel_path
    if not p.exists():
        return None, f"results/{rel_path} (MISSING)"
    df = pd.read_csv(p)
    df = df.where(pd.notna(df), None)
    return df.to_dict(orient="records"), f"results/{rel_path}"


def _read_json(rel_path: str) -> tuple[dict | None, str]:
    p = RESULTS_DIR / rel_path
    if not p.exists():
        return None, f"results/{rel_path} (MISSING)"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), f"results/{rel_path}"


def _write_json(name: str, payload: dict) -> None:
    with open(OUT_DIR / name, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Meta
    _write_json("meta.json", {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": _git_hash(),
        "manifest_present": Path("RESULTS_MANIFEST.md").exists(),
        "dataset": {
            "name": "PHANTOMGRID SSH Honeypot Dataset 2026 (v1.1)",
            "authors": "Sohrab Farooq, Sadaf Hina, Sadaqat Rehman",
            "institution": "University of Salford, Manchester, United Kingdom",
            "licence": "CC BY 4.0",
            "doi": "DOI pending assignment (IEEE DataPort)",
        },
        "base_paper": "AlJuhaiman et al., Electronics 2026, 15, 2900",
    })

    # 2. Dataset
    audit_sum, src_audit = _read_json("audit/audit_summary.json")
    regimes, src_reg = _read_csv("audit/sessions_per_regime.csv")
    spd, src_spd = _read_csv("audit/sessions_per_day.csv")
    top20, src_top20 = _read_csv("audit/top20_sources.csv")
    row_counts, src_rc = _read_csv("audit/row_counts_vs_readme.csv")
    _write_json("dataset.json", {
        "sources": [src_audit, src_reg, src_spd, src_top20, src_rc],
        "summary_checks": audit_sum.get("summary_checks") if audit_sum else None,
        "row_counts": row_counts,
        "regimes": regimes,
        "sessions_per_day": spd,
        "top20_sources": top20,
    })

    # 3. Labels
    conc, src_conc = _read_csv("labels/class_source_concentration.csv")
    nocmd, src_nc = _read_csv("labels/no_command_summary.csv")
    lbl_sum, src_lsum = _read_json("labels/label_audit_summary.json")
    _write_json("labels.json", {
        "sources": [src_conc, src_nc, src_lsum],
        "summary": lbl_sum,
        "class_source_concentration": conc,
        "no_command_summary": nocmd,
    })

    # 4. Baselines
    bsum, src_bsum = _read_csv("baselines/baselines_summary.csv")
    bdiff, src_bdiff = _read_csv("baselines/baselines_model_diff_cis.csv")
    _write_json("baselines.json", {
        "sources": [src_bsum, src_bdiff],
        "summary": bsum,
        "model_diff_cis": bdiff,
        "capped_variant_available": False,
        "returning_sources_slice_available": False,
    })

    # 5. Cascade
    calsum, src_cal = _read_csv("cascade/calibration_summary.csv")
    tsweep, src_tsw = _read_csv("cascade/tau_sweep_summary.csv")
    ops, src_ops = _read_csv("cascade/operating_points_summary.csv")
    wl, src_wl = _read_csv("cascade/cascade_vs_parallel_workload.csv")
    _write_json("cascade.json", {
        "sources": [src_cal, src_tsw, src_ops, src_wl],
        "calibration_summary": calsum,
        "tau_sweep_summary": tsweep,
        "operating_points_summary": ops,
        "workload_comparison": wl,
    })

    # 6. Novelty (strictly aggregate; strip raw commands and usernames from cluster_profiles)
    nov, src_nov = _read_csv("novelty/novelty_source_and_technique.csv")
    loto, src_loto = _read_csv("novelty/loto_novelty_detection.csv")
    rcomp, src_rcomp = _read_csv("novelty/residual_clustering_comparison.csv")
    cprof_raw, src_cprof = _read_csv("novelty/cluster_profiles.csv")
    cprof_safe = None
    if cprof_raw:
        cprof_safe = [
            {
                "heldout_technique": r["heldout_technique"],
                "cluster_id": r["cluster_id"],
                "size": r["size"],
                "heldout_fraction": r["heldout_fraction"],
                "top_asns": json.loads(r["top_asns"]) if isinstance(r["top_asns"], str) else r["top_asns"],
                "top_countries": json.loads(r["top_countries"]) if isinstance(r["top_countries"], str) else r["top_countries"],
                "top_hassh": json.loads(r["top_hassh"]) if isinstance(r["top_hassh"], str) else r["top_hassh"],
                "top_hours_utc": json.loads(r["top_hours_utc"]) if isinstance(r["top_hours_utc"], str) else r["top_hours_utc"],
                "example_label": r["heldout_technique"],
            }
            for r in cprof_raw
            if r.get("cluster_id") != -1
        ][:12]
    _write_json("novelty.json", {
        "sources": [src_nov, src_loto, src_rcomp, src_cprof],
        "source_and_technique": nov,
        "loto_detection": loto,
        "clustering_comparison": rcomp,
        "cluster_profile_cards": cprof_safe,
    })

    # 7. Ablations
    fabl, src_fabl = _read_csv("ablations/feature_group_ablations.csv")
    geo, src_geo = _read_csv("ablations/geo_sensitivity.csv")
    agree, src_agree = _read_json("ablations/asn_country_agreement.json")
    rshift, src_rshift = _read_csv("ablations/regime_shift.csv")
    _write_json("ablations.json", {
        "sources": [src_fabl, src_geo, src_agree, src_rshift],
        "feature_group_ablations": fabl,
        "geo_sensitivity": geo,
        "asn_country_agreement": agree,
        "regime_shift": rshift,
    })

    # 8. LLM Router
    lsum, src_llms = _read_json("llm_router/replay_summary.json")
    tsens, src_tsens = _read_csv("llm_router/theta_sensitivity.csv")
    cons, src_cons = _read_csv("llm_router/consistency_checks.csv")
    _write_json("llm_router.json", {
        "sources": [src_llms, src_tsens, src_cons],
        "replay_summary": lsum,
        "theta_sensitivity": tsens,
        "consistency_checks": cons,
    })

    # 9. SHAP Explainability
    sglob, src_sglob = _read_csv("explain/shap_global_importance.csv")
    stop10, src_stop10 = _read_csv("explain/shap_top10_per_class.csv")
    _write_json("explain.json", {
        "sources": [src_sglob, src_stop10],
        "global_importance": sglob,
        "top10_per_class": stop10,
    })

    # 10. STIX 2.1 Export
    stix_dir = RESULTS_DIR / "stix"
    cluster_bundles = sorted(p.name for p in stix_dir.glob("cluster_*.json")) if stix_dir.exists() else []
    has_summary = (stix_dir / "summary_bundle.json").exists() if stix_dir.exists() else False
    _write_json("stix.json", {
        "sources": ["results/stix/summary_bundle.json", "results/stix/README.md"],
        "n_cluster_bundles": len(cluster_bundles),
        "has_summary_bundle": has_summary,
        "tlp_marking": "TLP:WHITE (TLP:CLEAR, CC BY 4.0)",
        "sample_bundle_names": cluster_bundles[:10],
    })

    print(f"Built dashboard/data/*.json successfully (git={_git_hash()}).")


if __name__ == "__main__":
    main()
