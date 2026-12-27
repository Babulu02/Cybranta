# Project Handoff Appendix: Verbatim Configs, Rule Tables, and Results

## A. `config.yaml` (Verbatim)
```yaml
# Configuration for Cascaded Open-Set Triage on PHANTOMGRID SSH Honeypot Dataset 2026 v1.1

data:
  dir: "AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data"
  regimes:
    root_only_fallback:
      auth_regime: "root_only_fallback"
      shell_available: true
      test_temporal_quantile: 0.70
      val_temporal_quantile: 0.80  # within train
    accept_any:
      auth_regime: "accept_any"
      shell_available: true
      test_temporal_quantile: 0.60
      val_temporal_quantile: 0.80  # within train

seeds: [42, 101, 202, 303, 404]

features:
  top_k_asn: 30
  top_k_country: 25
  top_k_client_version: 20
  top_k_hassh: 25
  top_k_username: 20

stage1:
  models:
    - "lightgbm"
    - "xgboost"
    - "hist_gb"
    - "random_forest"
    - "logreg"
  primary_model: "lightgbm"
  calibration: "isotonic"  # fit on train-val split only
  imbalance_strategy: "class_weight"  # none | class_weight | cap_per_source_train_only
  max_train_sessions_per_source: 500  # used only in train-only source-cap ablation
  confidence_thresholds: [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
  default_tau: 0.80

open_set:
  # Natural open-set: 'other_rare' is excluded from Stage 1 training and treated as unseen novelty
  natural_novel_class: "other_rare"
  # Leave-One-Class-Out (LOCO) open-set benchmarks: hold out a full attack family from Stage 1
  loco_held_out_classes:
    - "system_recon"
    - "persistence_hijack"

stage2:
  umap:
    n_neighbors: 15
    min_dist: 0.05
    n_components: 5
    metric: "euclidean"
  hdbscan:
    min_cluster_size: 15
    min_samples: 5
    metric: "euclidean"
  max_fit_samples: 15000  # cap on train-only residual/reference fit if needed for CPU speed

output:
  results_dir: "results"
```

## B. `rules/mitre_attack_rules.yaml` (Verbatim)
```yaml
# Versioned MITRE ATT&CK & Auth-Behaviour Weak-Labelling Rule Table
version: "1.1.0"
description: >
  Deterministic, regex/keyword-based weak-labelling rules for PHANTOMGRID SSH Honeypot
  sessions. Command-line rules map to MITRE ATT&CK techniques or low-priority noise/probe
  labels; no-command sessions are labelled by tunnelling or authentication behaviour.

priority_order:
  - T1496
  - T1098_T1136
  - T1098
  - T1105
  - T1053
  - T1070
  - T1572_T1090
  - T1082_T1083_T1087
  - T1082
  - T1057
  - T1016
  - T1059
  - RECON_PROTOCOL_PROBE
  - FILE_WRITE_TEST
  - NOOP
  - JUNK_INPUT
  - UNMATCHED_CMD
  - CREDENTIAL_STUFFING
  - BRUTE_FORCE
  - AUTH_NO_CMD
  - SCAN_ONLY

command_rules:
  - id: R_T1496_MINING
    label: T1496
    name: "Resource Hijacking"
    patterns:
      - "\\bxmrig\\b"
      - "\\bminerd\\b"
      - "\\bcpuminer\\b"
      - "stratum\\+tcp"
      - "\\bcryptonight\\b"
      - "\\bmonero\\b"
      - "\\bhashrate\\b"
  - id: R_T1098_T1136_ACCOUNT
    label: T1098_T1136
    name: "Account Manipulation / Creation"
    patterns:
      - "\\buseradd\\b"
      - "\\badduser\\b"
      - "\\busermod\\b"
      - "\\bchpasswd\\b"
      - "\\bpasswd\\b"
      - "authorized_keys"
      - "ssh-rsa\\b"
      - "ssh-ed25519\\b"
      - "ecdsa-sha2-"
      - "\\.ssh\\b"
  - id: R_PASSWD_PROMPT
    label: T1098
    name: "Interactive Password Prompt"
    patterns:
      - "^(Enter|Retype) new UNIX .*:\\s*$"
  - id: R_T1105_TRANSFER
    label: T1105
    name: "Ingress Tool Transfer"
    patterns:
      - "\\bwget\\b"
      - "\\bcurl\\b"
      - "\\btftp\\b"
      - "\\bscp\\b"
      - "\\bsftp\\b"
      - "\\bftpget\\b"
  - id: R_STAGE_STDIN
    label: T1105
    name: "Binary Staged via Stdin Redirection"
    patterns:
      - "^head -c \\d+ > /tmp/\\S+"
  - id: R_T1053_CRON
    label: T1053
    name: "Scheduled Task / Persistence"
    patterns:
      - "\\bcrontab\\b"
      - "/etc/cron"
      - "systemctl\\s+enable"
  - id: R_T1070_EVASION
    label: T1070
    name: "Defense Evasion"
    patterns:
      - "rm\\s+-rf"
      - "history\\s+-c"
      - "unset\\s+histfile"
      - "chattr\\s+-ia"
      - "pkill\\s+-9"
      - "/etc/hosts\\.deny"
  - id: R_T1082_DISCOVERY
    label: T1082_T1083_T1087
    name: "System / File / Account Discovery"
    patterns:
      - "\\buname\\b"
      - "/proc/cpuinfo"
      - "/proc/meminfo"
      - "\\blscpu\\b"
      - "\\bwhoami\\b"
      - "\\bid\\b"
      - "\\bls\\b"
      - "/etc/passwd"
      - "\\bdf\\s+-h"
      - "\\bfree\\s+-m"
      - "\\bw\\b"
      - "\\btop\\b"
  - id: R_ARCH_CHECK
    label: T1082
    name: "Architecture / Binary Echo Check"
    patterns:
      - "^echo 1 > /dev/null && cat /bin/echo"
  - id: R_PROC_DISCOVERY
    label: T1057
    name: "Process Discovery"
    patterns:
      - "^ps(\\s|$)"
  - id: R_NET_DISCOVERY
    label: T1016
    name: "System Network Configuration Discovery"
    patterns:
      - "^(ip (a|addr|add|address)|ifconfig)(\\s|$)"
  - id: R_OS_DISCOVERY
    label: T1082
    name: "OS Release Discovery"
    patterns:
      - "^cat /etc/(issue|os-release|lsb-release)"
  - id: R_T1059_EXEC
    label: T1059
    name: "Command & Scripting Interpreter"
    patterns:
      - "chmod\\s+\\+x"
      - "\\./"
      - "\\bbash\\b"
      - "\\bsh\\b"
      - "\\becho\\s+-e\\b"
      - "\\becho\\s+ok\\b"
      - "\\becho\\s+xsec\\b"
      - "\\becho\\s+test\\b"
      - "\\becho\\s+'sshole"
      - "apt-get\\b"
      - "\\bsudo\\b"
  - id: R_PROTO_PROBE
    label: RECON_PROTOCOL_PROBE
    name: "HTTP / SIP Protocol Probe over SSH"
    patterns:
      - "^(User-Agent|Accept(-Language|-Encoding)?|Host|Connection|Content-(Length|Type)|Max-Forwards|CSeq|Via|From|To|Call-ID|Contact|Allow|Referer|Cookie):"
      - "^(GET|POST|HEAD|OPTIONS|REGISTER|INVITE) \\S+ (HTTP|SIP)/"
  - id: R_WRITE_TEST
    label: FILE_WRITE_TEST
    name: "File Write Test"
    patterns:
      - "^touch \\S+$"
  - id: R_NOOP
    label: NOOP
    name: "No-op / Navigation / Empty Line"
    patterns:
      - "^\\s*$"
      - "^(exit|logout|clear|nano)\\s*$"
      - "^cd(\\s.*)?$"
  - id: R_JUNK
    label: JUNK_INPUT
    name: "Junk / Short Non-Command Input"
    patterns:
      - "^(admin|root|user|test)$"
      - "^[^\\w\\s]{1,10}$"
      - "^.{1,6}$"

no_command_rules:
  credential_stuffing_min_usernames: 2
  brute_force_min_attempts: 1
```

## C. Verbatim Key Results CSVs

### `results/baselines/baselines_summary.csv`
```csv
model,imbalance_mode,macro_f1_mean,macro_f1_std,macro_f1_ci95_lo,macro_f1_ci95_hi,mcc_mean,mcc_std,mcc_ci95_lo,mcc_ci95_hi,balanced_accuracy_mean,balanced_accuracy_std,balanced_accuracy_ci95_lo,balanced_accuracy_ci95_hi,pr_auc_macro_mean,pr_auc_macro_std,pr_auc_macro_ci95_lo,pr_auc_macro_ci95_hi,accuracy_mean,accuracy_std
catboost,class_weight,0.8015868098815563,0.0690951312281937,0.49608258393592164,0.7815559801289164,0.514098614059115,0.35620081091852784,0.1169506686647349,0.1355933921818242,0.8977845653311493,0.05692187690892829,0.7164117513818175,0.8996077624727062,0.9760480397896425,0.0002581714407358114,0.9092030852497451,1.0,0.7047248274641656,0.3935409277851512
catboost,train_undersample,0.7892619469491974,0.04543131504385145,0.6955639473637224,0.8571428571428571,0.9736828103611387,0.03228583295997707,0.9827316975424388,1.0,0.7975439674197439,0.00012930735917059152,0.7130357142857143,1.0,0.9404617193639926,0.037803240352657676,0.9093187519291255,1.0,0.9993039580015337,0.0008939926239407108
lightgbm,class_weight,0.9577860235003092,0.015491143040550132,0.7118049484175555,0.9881070797967806,0.9942108866492905,0.001321016424118107,0.9840168800715183,1.0,0.9646258503401361,0.013041013273932601,0.8762117346938776,1.0,0.9695322406495741,0.0013456151549744299,0.8928424568556416,1.0,0.9998584321359052,3.230829690942635e-05
lightgbm,train_undersample,0.899259160778325,0.11943414724338666,0.7693636171520787,1.0,0.891083119459443,0.22873499775260933,0.9876396379619833,1.0,0.9221768707482992,0.07289925864671525,0.9075378787878788,1.0,0.9639516123923135,0.022682954986623365,0.8973053279498358,1.0,0.8023122751135492,0.44168047811819927
random_forest,class_weight,0.9859998157870498,1.2412670766236366e-16,0.7914889071785625,1.0,0.9975878588561408,0.0,0.9920220337342465,1.0,0.9761904761904763,0.0,0.9092857142857144,1.0,0.9761702578292489,6.158710408449997e-09,0.9093068198998236,1.0,0.9999410133899606,1.2412670766236366e-16
random_forest,train_undersample,0.8207506778935351,0.0,0.6955639473637224,0.8571428571428571,0.9927638595893477,1.2412670766236366e-16,0.9827316975424388,1.0,0.7976190476190477,0.0,0.7130357142857143,1.0,0.9404837907127381,2.671759001187441e-05,0.8333536181715053,1.0,0.9998230401698814,0.0
xgboost,class_weight,0.9857991823357546,0.00044863003565640116,0.7914889071785625,1.0,0.9971082956008749,0.001072336038285592,0.9920220337342465,1.0,0.9761887698223102,3.815555213840249e-06,0.9092857142857144,1.0,0.9889921060064779,0.006382567473006357,0.9642413147182731,1.0,0.9999292160679525,2.6379613962094783e-05
xgboost,train_undersample,0.7919787819318472,0.03732639656901108,0.6561523934030394,0.7980850275522285,0.7902805380661112,0.054182835689071784,0.7589479940276249,0.8223203939323561,0.8608365754328489,0.06358387466885292,0.7846520065546263,0.9989154421716704,0.9757419002567709,0.0021322382257577496,0.9093712552145006,1.0,0.9925087005249807,0.0027217063634895127
```

### `results/baselines/baselines_stat_tests.csv`
```csv
model_a,model_b,mean_diff_f1,wilcoxon_stat,p_raw,p_holm
random_forest,lightgbm,0.028213792286740723,0.0,0.0625,0.375
random_forest,xgboost,0.00020063345129517351,5.0,1.0,1.0
random_forest,catboost,0.18441300590549362,0.0,0.0625,0.375
lightgbm,xgboost,-0.02801315883544555,0.0,0.0625,0.375
lightgbm,catboost,0.15619921361875289,0.0,0.0625,0.375
xgboost,catboost,0.18421237245419844,0.0,0.0625,0.375
```

### `results/cascade/calibration_comparison.csv`
```csv
method,val_ece,val_brier,test_ece,test_brier,test_acc
raw,0.12245494800313085,0.08488599855393042,0.4676560425916662,0.315908717542815,0.9999410133899604
temperature,0.051483316145513526,0.04356312446830247,0.3099603397605189,0.1456446790842352,0.9999410133899604
isotonic,0.001186382632558985,0.025726463586451965,0.9578595098965867,1.8624030589069032,0.012269214888220374
platt,0.0043735191707873836,0.02487373190788469,0.9855643770529822,1.9710098135373444,0.012151241668141332
```

### `results/cascade/cascade_operating_points.csv`
```csv
target_precision,tau,coverage_all_test,auto_handled_all_test,residual_all_test,auto_accuracy_known,auto_macro_f1_known
0.9,0.3,1.0,16955,0,0.9999410133899604,0.9859998157870499
0.95,0.3,1.0,16955,0,0.9999410133899604,0.9859998157870499
0.99,0.875,0.012208787968150989,207,16748,0.9951690821256038,0.9803793328973185
```

### `results/cascade/cascade_vs_parallel_workload.csv`
```csv
architecture,events_to_stage1,events_to_hdbscan,hdbscan_reduction_pct,stage1_pred_s,stage2_umap_hdbscan_s,total_inference_s,hdbscan_clusters,hdbscan_noise,analyst_queue_size
"Cascade (tau=0.300, prec>=0.90)",16955,0,100.0,0.2576015000231564,3.520003519952297e-05,0.2576367000583559,0,0,0
"Cascade (tau=0.300, prec>=0.95)",16955,0,100.0,0.2576015000231564,2.550007775425911e-05,0.25762700010091066,0,0,0
"Cascade (tau=0.875, prec>=0.99)",16955,16748,1.2208787968150947,0.2576015000231564,51.139264500001445,51.3968660000246,527,1145,1672
Parallel Baseline (all data),16955,16955,0.0,0.2576015000231564,43.1342297999654,43.39183129998855,533,885,1418
```

### `results/novelty/loto_novelty_detection.csv`
```csv
heldout_technique,n_test_T,n_test_known,tau_val_p98,n_test_residual,novelty_recall_T,known_false_residual,auroc_unseen_vs_known
AUTH_NO_CMD,70,16883,0.3,0,0.0,0.0,0.04283937350335502
SCAN_ONLY,93,16860,0.3,0,0.0,0.0,0.00656727126621513
T1059,16744,209,0.64,4341,0.25895843287147635,0.014354066985645933,0.9858589598520099
T1082_T1083_T1087,6,16947,0.64,16749,0.16666666666666666,0.9881394937157019,0.011860506284298107
T1098_T1136,35,16918,0.3,0,0.0,0.0,0.0082257527907723
```

### `results/novelty/residual_clustering_comparison.csv`
```csv
heldout_technique,method,n_residual,dbcv,bootstrap_ari_mean,bootstrap_ari_std,n_clusters,coverage,noise_ratio,silhouette_non_noise,purity_vs_heldout
T1059,UMAP+HDBSCAN,4341,0.33784673884645887,0.9411863879367856,0.01365934824854308,89,0.9083160562082469,0.09168394379175306,0.8261997103691101,0.9997463860005072
T1059,UMAP+KMeans,4341,,,89,1.0,0.0,0.4651287794113159,0.9997696383321815
T1059,UMAP+DBSCAN,4341,,,8,0.9933195116332642,0.006680488366735775,0.7618368864059448,0.9997680890538033
T1059,UMAP+IsolationForest,4341,,,2,1.0,0.0,0.20014835894107819,0.9988481916609076
T1082_T1083_T1087,UMAP+HDBSCAN,16749,0.48048102032993637,0.7598497248573222,0.039907105579497885,256,0.7858976655322706,0.2141023344677294,0.8386159539222717,0.9999240325153835
T1082_T1083_T1087,UMAP+KMeans,16749,,,256,1.0,0.0,0.6151535511016846,0.9999402949429817
T1082_T1083_T1087,UMAP+DBSCAN,16749,,,44,0.9983879634605051,0.0016120365394948952,0.9736887812614441,0.9999401985402461
T1082_T1083_T1087,UMAP+IsolationForest,16749,,,2,1.0,0.0,0.04499848559498787,0.9999402949429817
```

### `results/ablations/feature_group_ablations.csv` & `geo_sensitivity.csv` & `regime_shift.csv`
```csv
variant,n_features,macro_f1,mcc,balanced_accuracy,pr_auc_macro,accuracy,tau_p95,coverage,n_residual,auto_accuracy,delta_macro_f1
full_model,57,0.9859998157870499,0.9975878588561408,0.9761904761904763,0.976170254614407,0.9999410133899604,0.3,1.0,0,0.9999410133899604,0.0
drop_network,28,0.9859998157870499,0.9975878588561408,0.9761904761904763,0.976153381845692,0.9999410133899604,0.3,1.0,0,0.9999410133899604,0.0
drop_fingerprint,52,0.49098229050544166,0.3875961820714492,0.7142857142857143,0.8075580778791843,0.012269214888220374,0.615,0.0501976051436324,16102,0.16568742655699178,-0.49501752528160824
drop_temporal,54,0.9859998157870499,0.9975878588561408,0.9761904761904763,0.976170254614407,0.9999410133899604,0.3,1.0,0,0.9999410133899604,0.0
drop_credential,44,0.8390775231072647,0.9903516724722133,0.829251700680272,0.9755858506021164,0.9997640535598419,0.58,0.9994101338996048,10,0.999881964232993,-0.1469222926797852
drop_behavioural,50,0.6320523285615916,0.9758821255377813,0.6744897959183673,0.9384439773551295,0.9994101338996048,0.605,0.00572170117383354,16856,1.0,-0.3539474872254583
drop_single_files_written,56,0.9799614492427858,0.992764192882275,0.972108843537415,0.976113148422284,0.9998230401698814,0.3,1.0,0,0.9998230401698814,-0.006038366544264069
drop_single_authenticated,56,0.9859998157870499,0.9975878588561408,0.9761904761904763,0.976170254614407,0.9999410133899604,0.3,1.0,0,0.9999410133899604,0.0
drop_single_login_successes,56,0.9859998157870499,0.9975878588561408,0.9761904761904763,0.976170254614407,0.9999410133899604,0.3,1.0,0,0.9999410133899604,0.0
```
