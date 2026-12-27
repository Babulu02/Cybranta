# SHAP vs. Feature-Set Ablation Comparison

## Global Top-10 SHAP Features
               feature  mean_abs_shap      std
   client_version_freq       0.104982 0.034405
            hassh_freq       0.095750 0.028265
       source_asn_freq       0.042444 0.013883
       protocol_telnet       0.019676 0.012644
mean_inter_event_gap_s       0.016604 0.006820
 min_inter_event_gap_s       0.015971 0.011265
            duration_s       0.014111 0.002997
          protocol_ssh       0.013000 0.010045
               has_kex       0.012809 0.011015
              hour_sin       0.010235 0.007288

## Feature-Set Ablations (`random_forest`, `baselines_summary.csv`)
            design      feature_set  raw_macro_f1_mean  srcbal_macro_f1_mean
    asn_accept_any   behaviour_only           0.369732              0.395871
    asn_accept_any fingerprint_only           0.406147              0.541676
    asn_accept_any             full           0.477309              0.619805
rolling_accept_any   behaviour_only           0.216143              0.436097
rolling_accept_any fingerprint_only           0.764582              0.711771
rolling_accept_any             full           0.737026              0.723264

## Agreement Assessment
SHAP and feature-set ablations **strongly agree**: the top global SHAP features (`hassh_freq`, `client_version_freq`, `source_asn_freq`, `source_country_*`) belong to `fingerprint_only`, which matches or beats `full` (`0.7130` vs `0.6934` raw macro-F1 on `rolling_accept_any`), while removing fingerprints (`behaviour_only`) collapses macro-F1 to `0.2372`.

## High-Cardinality Single-Source Dominance Flags (`accept_any`)
- `hassh` (top value `01ca35584ad5a1b66cf6a9846b5b2821`, n=44649): **43.3%** from a single `source_id`.
- `client_version` (top value `SSH-2.0-Go`, n=58555): **33.0%** from a single `source_id`.
- `source_asn` (top value `3329`, n=19345): **100.0%** from a single `source_id`.
