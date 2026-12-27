"""Pytest suite for STIX 2.1 export validation, sanitization, and round-trip parsing."""

from __future__ import annotations

import json
from pathlib import Path
from stix2 import parse as stix_parse
from stix2validator import validate_instance


STIX_DIR = Path("results/stix")
FORBIDDEN = [
    "echo -e",
    "ssh-rsa",
    "PW_",
    "SRC_",
    "session_id",
    "password_digest",
    "top_usernames",
    "representative_commands",
]


def test_stix_bundles_validate_and_roundtrip() -> None:
    bundles = sorted(STIX_DIR.glob("*.json"))
    assert len(bundles) >= 2, "Expected cluster bundles + summary_bundle.json"

    for bf in bundles:
        raw_txt = bf.read_text(encoding="utf-8")
        for bad in FORBIDDEN:
            assert bad not in raw_txt, f"Forbidden string {bad!r} found in {bf}"

        raw_json = json.loads(raw_txt)
        res = validate_instance(raw_json)
        assert res.is_valid, f"STIX validation failed for {bf}: {res.errors}"

        parsed = stix_parse(raw_txt, allow_custom=True)
        assert parsed.type == "bundle"
        assert len(parsed.objects) > 0
