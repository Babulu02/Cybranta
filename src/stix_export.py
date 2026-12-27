"""STIX 2.1 bundle exporter for PHANTOMGRID Stage 2 HDBSCAN clusters.

Exports one Bundle per cluster (top 20 non-noise clusters by size) plus one
summary_bundle.json, strictly validated with stix2-validator.
Never exports raw commands, usernames, password digests, session_ids, or key fingerprints.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List
import pandas as pd
from stix2 import (
    TLP_WHITE,
    AttackPattern,
    Bundle,
    Grouping,
    Identity,
    Indicator,
    Relationship,
)
from stix2validator import validate_instance


PROFILES_PATH = Path("results/novelty/cluster_profiles.csv")
OUT_DIR = Path("results/stix")
CREATED_TS = datetime(2026, 12, 19, 17, 30, 0, tzinfo=timezone.utc)

MITRE_MAP = {
    "T1059": ("Command and Scripting Interpreter", "https://attack.mitre.org/techniques/T1059/"),
    "T1082_T1083_T1087": ("System Information Discovery", "https://attack.mitre.org/techniques/T1082/"),
    "T1082": ("System Information Discovery", "https://attack.mitre.org/techniques/T1082/"),
}


def validate_bundle_or_fail(bundle: Bundle, name: str) -> None:
    """Validate STIX 2.1 Bundle with stix2-validator and raise on any error."""
    raw = json.loads(bundle.serialize())
    res = validate_instance(raw)
    if not res.is_valid:
        errs = [str(e) for e in res.errors]
        raise RuntimeError(f"STIX 2.1 validation failed for {name}: {errs}")


def build_project_identity() -> Identity:
    return Identity(
        name="PHANTOMGRID Cascaded Triage Project",
        identity_class="organization",
        description=(
            "Research project analyzing PHANTOMGRID SSH Honeypot Dataset 2026 v1.1 (CC BY 4.0). "
            "Source IPs are keyed pseudonyms and omitted from STIX exports."
        ),
        created=CREATED_TS,
        modified=CREATED_TS,
        confidence=100,
        object_marking_refs=[TLP_WHITE.id],
    )


def export_clusters_to_stix(
    profiles_path: Path = PROFILES_PATH,
    out_dir: Path = OUT_DIR,
    top_n_clusters: int = 20,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(profiles_path)
    # Exclude noise (-1) and sort by cluster size descending; never read command/username columns
    df = df[df["cluster_id"] != -1].sort_values("size", ascending=False).head(top_n_clusters).copy()

    identity = build_project_identity()
    summary_objects: List[object] = [TLP_WHITE, identity]
    attack_cache: Dict[str, AttackPattern] = {}
    bundle_files: List[str] = []

    for row in df.itertuples(index=False):
        tech = str(row.heldout_technique)
        cid = int(row.cluster_id)
        size = int(row.size)
        conf = int(round(min(max(float(row.heldout_fraction), 0.0), 1.0) * 100))

        top_asns = json.loads(row.top_asns)
        top_countries = json.loads(row.top_countries)
        top_hassh = json.loads(row.top_hassh)
        top_hours = json.loads(row.top_hours_utc)

        if tech not in attack_cache:
            t_name, t_url = MITRE_MAP.get(tech, (tech, "https://attack.mitre.org/"))
            ext_id = "T1082" if tech == "T1082_T1083_T1087" else tech
            ap = AttackPattern(
                name=f"MITRE ATT&CK {ext_id}: {t_name}",
                external_references=[{"source_name": "mitre-attack", "external_id": ext_id, "url": t_url}],
                created=CREATED_TS,
                modified=CREATED_TS,
                confidence=conf,
                object_marking_refs=[TLP_WHITE.id],
            )
            attack_cache[tech] = ap
            summary_objects.append(ap)
        else:
            ap = attack_cache[tech]

        cluster_objs: List[object] = [TLP_WHITE, identity, ap]
        grp_refs: List[str] = [ap.id]

        # Valid STIX pattern for top non-missing ASN
        valid_asns = [k for k in top_asns.keys() if k != "__MISSING__" and str(k).isdigit()]
        if valid_asns:
            asn_num = int(valid_asns[0])
            ind = Indicator(
                name=f"Cluster {cid} ({tech}) Top ASN {asn_num}",
                pattern=f"[autonomous-system:number = {asn_num}]",
                pattern_type="stix",
                valid_from=CREATED_TS,
                created=CREATED_TS,
                modified=CREATED_TS,
                created_by_ref=identity.id,
                confidence=conf,
                object_marking_refs=[TLP_WHITE.id],
                x_phantomgrid_hassh=list(top_hassh.keys()),
                x_phantomgrid_top_countries=top_countries,
                x_phantomgrid_top_hours_utc=top_hours,
                x_phantomgrid_cluster_size=size,
                x_phantomgrid_note="Keyed pseudonymised dataset; source IPs omitted; AS country from iptoasn.com.",
                allow_custom=True,
            )
            rel = Relationship(
                relationship_type="indicates",
                source_ref=ind.id,
                target_ref=ap.id,
                created=CREATED_TS,
                modified=CREATED_TS,
                created_by_ref=identity.id,
                confidence=conf,
                object_marking_refs=[TLP_WHITE.id],
            )
            cluster_objs.extend([ind, rel])
            grp_refs.extend([ind.id, rel.id])
            summary_objects.extend([ind, rel])

        grp = Grouping(
            name=f"PHANTOMGRID Residual Cluster {cid} ({tech}, n={size})",
            context="suspicious-activity",
            object_refs=grp_refs,
            created=CREATED_TS,
            modified=CREATED_TS,
            created_by_ref=identity.id,
            confidence=conf,
            object_marking_refs=[TLP_WHITE.id],
            x_phantomgrid_cluster_size=size,
            x_phantomgrid_hassh=list(top_hassh.keys()),
            allow_custom=True,
        )
        cluster_objs.append(grp)
        summary_objects.append(grp)

        bundle = Bundle(objects=cluster_objs, allow_custom=True)
        validate_bundle_or_fail(bundle, f"cluster_{tech}_{cid}")
        fname = f"cluster_{tech}_{cid}.json"
        (out_dir / fname).write_text(bundle.serialize(pretty=True), encoding="utf-8")
        bundle_files.append(fname)

    summary_bundle = Bundle(objects=summary_objects, allow_custom=True)
    validate_bundle_or_fail(summary_bundle, "summary_bundle")
    (out_dir / "summary_bundle.json").write_text(summary_bundle.serialize(pretty=True), encoding="utf-8")

    readme = """# PHANTOMGRID STIX 2.1 Bundles

## Marking & Confidence Rule
- **TLP Marking:** `TLP:WHITE` (`TLP_WHITE`, equivalent to TLP:CLEAR) matching the public CC BY 4.0 dataset licence.
- **Confidence Rule:** `round(heldout_fraction * 100)` for cluster objects (`0..100`); `100` for the project `Identity`.
- **Custom Properties (`x_phantomgrid_*`):** `x_phantomgrid_hassh`, `x_phantomgrid_top_countries`, `x_phantomgrid_top_hours_utc`, `x_phantomgrid_cluster_size`, `x_phantomgrid_note`.

## What an Analyst CAN Do
- Ingest validated STIX 2.1 `Bundle` files into TIPs (e.g., MISP, OpenCTI) to track autonomous-system (`[autonomous-system:number = N]`) and HASSH fingerprint patterns (`x_phantomgrid_hassh`) associated with residual honeypot clusters.
- Correlate cluster timing (`x_phantomgrid_top_hours_utc`) and MITRE ATT&CK `AttackPattern` references (`T1059`, `T1082`).

## What an Analyst CANNOT Do
- **Cannot block specific source IPs:** Source IPv4 addresses are HMAC-SHA256 pseudonymised in PHANTOMGRID and intentionally omitted.
- **Cannot treat ASN-level indicators as blocklists:** A single cloud/ISP ASN hosts benign traffic alongside bots.
- **Cannot inspect raw payloads:** Raw commands, usernames, password digests, `session_id`s, and SSH key fingerprints are never exported.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return {"n_cluster_bundles": len(bundle_files), "summary_bundle": "summary_bundle.json"}


def main() -> None:
    res = export_clusters_to_stix()
    print(f"Exported and validated {res['n_cluster_bundles']} cluster STIX 2.1 bundles + {res['summary_bundle']} in {OUT_DIR}/")


if __name__ == "__main__":
    main()
