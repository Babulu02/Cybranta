# PHANTOMGRID STIX 2.1 Bundles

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
