/* Static dashboard loader: all numbers loaded strictly from dashboard/data/*.json */

async function loadJSON(path) {
  try {
    const res = await fetch(path);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

function fmt(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "Not available";
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(digits);
  return String(v);
}

function renderTable(elId, rows, cols) {
  const el = document.getElementById(elId);
  if (!el) return;
  if (!rows || rows.length === 0) {
    el.innerHTML = "<p style='padding:0.75rem'>Not available</p>";
    return;
  }
  const thead = `<thead><tr>${cols.map(c => `<th>${c.label}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows.map(r => `<tr>${cols.map(c => `<td>${c.render ? c.render(r) : fmt(r[c.key], c.digits ?? 4)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  el.innerHTML = `<table>${thead}${tbody}</table>`;
}

function renderKPIs(elId, items) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.innerHTML = items.map(it => `
    <div class="kpi-card" title="Source: ${it.source || 'results/'}">
      <div class="kpi-label">${it.label}</div>
      <div class="kpi-val">${it.value}</div>
    </div>
  `).join("");
}

function drawBarChart(elId, items, labelKey, valKey, titleText) {
  const el = document.getElementById(elId);
  if (!el || !items || items.length === 0) {
    if (el) el.innerHTML = "<p>Not available</p>";
    return;
  }
  const W = 760, H = 220, padL = 130, padR = 40, padT = 25, padB = 25;
  const maxVal = Math.max(...items.map(d => Number(d[valKey]) || 0), 1);
  const barH = Math.max(6, Math.floor((H - padT - padB) / items.length) - 2);
  const bars = items.map((d, i) => {
    const val = Number(d[valKey]) || 0;
    const w = ((W - padL - padR) * val) / maxVal;
    const y = padT + i * (barH + 2);
    return `
      <text x="${padL - 6}" y="${y + barH * 0.8}" text-anchor="end" font-size="9" fill="var(--text)">${String(d[labelKey]).slice(0, 18)}</text>
      <rect x="${padL}" y="${y}" width="${w.toFixed(1)}" height="${barH}" fill="var(--c1)" rx="2">
        <title>${d[labelKey]}: ${val.toLocaleString()}</title>
      </rect>
      <text x="${(padL + w + 4).toFixed(1)}" y="${y + barH * 0.8}" font-size="9" fill="var(--text-muted)">${val.toLocaleString()}</text>
    `;
  }).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${Math.max(H, padT + padB + items.length * (barH + 2))}" role="img" aria-label="${titleText}"><title>${titleText}</title>${bars}</svg>`;
}

function drawSessionsPerDay(elId, rows) {
  const el = document.getElementById(elId);
  if (!el || !rows || rows.length === 0) {
    if (el) el.innerHTML = "<p>Not available</p>";
    return;
  }
  const dates = [...new Set(rows.map(r => r.date))].sort();
  const regimes = [...new Set(rows.map(r => r.regime_label))];
  const colors = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)"];
  const byDate = {};
  for (const r of rows) {
    byDate[r.date] = byDate[r.date] || {};
    byDate[r.date][r.regime_label] = (byDate[r.date][r.regime_label] || 0) + Number(r.sessions || 0);
  }
  const totals = dates.map(d => Object.values(byDate[d]).reduce((a, b) => a + b, 0));
  const maxTot = Math.max(...totals, 1);
  const W = 820, H = 220, padL = 55, padR = 20, padT = 30, padB = 35;
  const bw = Math.max(3, (W - padL - padR) / dates.length - 1);

  const rects = dates.map((d, i) => {
    let yAcc = H - padB;
    const x = padL + i * (bw + 1);
    return regimes.map((reg, ri) => {
      const v = byDate[d][reg] || 0;
      if (v <= 0) return "";
      const bh = ((H - padT - padB) * v) / maxTot;
      yAcc -= bh;
      return `<rect x="${x.toFixed(1)}" y="${yAcc.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${colors[ri % colors.length]}"><title>${d} | ${reg}: ${v.toLocaleString()}</title></rect>`;
    }).join("");
  }).join("");

  const legend = regimes.map((reg, ri) => {
    const lx = padL + (ri % 3) * 250;
    const ly = 12 + Math.floor(ri / 3) * 14;
    return `<rect x="${lx}" y="${ly - 8}" width="10" height="10" fill="${colors[ri % colors.length]}"/><text x="${lx + 14}" y="${ly}" font-size="9" fill="var(--text)">${reg}</text>`;
  }).join("");

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Sessions per day by auth regime"><title>Sessions per day by auth regime</title>${legend}${rects}<text x="${padL}" y="${H - 8}" font-size="9" fill="var(--text-muted)">${dates[0]} .. ${dates[dates.length - 1]} (max ${maxTot.toLocaleString()}/day)</text></svg>`;
}

function drawRiskCoverage(elId, sweepRows) {
  const el = document.getElementById(elId);
  if (!el || !sweepRows || sweepRows.length === 0) {
    if (el) el.innerHTML = "<p>Not available</p>";
    return;
  }
  const W = 740, H = 220, padL = 55, padR = 25, padT = 20, padB = 35;
  const pts = sweepRows
    .filter(r => r.sel_acc_srcbal_mean !== null)
    .sort((a, b) => a.coverage_mean - b.coverage_mean);
  const coords = pts.map(p => {
    const x = padL + p.coverage_mean * (W - padL - padR);
    const y = H - padB - p.sel_acc_srcbal_mean * (H - padT - padB);
    return { x, y, p };
  });
  const poly = coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const dots = coords.map(c => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="var(--c1)"><title>tau=${c.p.tau}: cov=${fmt(c.p.coverage_mean, 3)}, sel_acc_srcbal=${fmt(c.p.sel_acc_srcbal_mean, 4)}</title></circle>`).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Coverage vs Source-Balanced Selective Accuracy"><title>Coverage vs Selective Accuracy</title><line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border)"/><line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border)"/><polyline fill="none" stroke="var(--c1)" stroke-width="2" points="${poly}"/>${dots}<text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="var(--text-muted)">Coverage (0 to 1)</text><text x="14" y="${H / 2}" transform="rotate(-90 14 ${H / 2})" text-anchor="middle" font-size="10" fill="var(--text-muted)">Src-Bal Accuracy</text></svg>`;
}

async function init() {
  const [meta, ds, lbl, bl, cas, nov, abl, llm, exp, stx] = await Promise.all([
    loadJSON("data/meta.json"),
    loadJSON("data/dataset.json"),
    loadJSON("data/labels.json"),
    loadJSON("data/baselines.json"),
    loadJSON("data/cascade.json"),
    loadJSON("data/novelty.json"),
    loadJSON("data/ablations.json"),
    loadJSON("data/llm_router.json"),
    loadJSON("data/explain.json"),
    loadJSON("data/stix.json"),
  ]);

  if (meta) {
    document.getElementById("credit-dataset").textContent = `${meta.dataset.name} — ${meta.dataset.authors} (${meta.dataset.institution}), Licence: ${meta.dataset.licence}, ${meta.dataset.doi}.`;
    document.getElementById("credit-base").textContent = meta.base_paper;
    document.getElementById("footer-meta").textContent = `Generated: ${meta.generated_utc} | Git commit: ${meta.git_commit} | All metrics loaded from dashboard/data/*.json`;
  }

  if (ds) {
    const sc = ds.summary_checks || {};
    renderKPIs("dataset-kpis", [
      { label: "Total Sessions", value: fmt(ds.row_counts?.find(r => r.table === "sessions")?.actual_rows, 0), source: "row_counts_vs_readme.csv" },
      { label: "Total Commands", value: fmt(ds.row_counts?.find(r => r.table === "commands")?.actual_rows, 0), source: "row_counts_vs_readme.csv" },
      { label: "Distinct Sources", value: fmt(sc.distinct_sources?.actual, 0), source: "audit_summary.json" },
      { label: "Distinct ASNs", value: fmt(sc.distinct_asns?.actual, 0), source: "audit_summary.json" },
      { label: "AS Countries", value: fmt(sc.distinct_countries?.actual, 0), source: "audit_summary.json" },
    ]);
    renderTable("dataset-regimes", ds.regimes, [
      { key: "auth_regime", label: "Auth Regime" },
      { key: "shell_available", label: "Shell" },
      { key: "sessions", label: "Sessions", digits: 0 },
      { key: "authenticated", label: "Authenticated", digits: 0 },
      { key: "with_commands", label: "With Commands", digits: 0 },
      { key: "share_with_commands_gt_0", label: "Cmd Share" },
      { key: "distinct_sources", label: "Sources", digits: 0 },
    ]);
    drawSessionsPerDay("chart-spd", ds.sessions_per_day);
    drawBarChart("chart-top20", ds.top20_sources, "source_id", "sessions", "Top-20 Sources by Session Count");
    document.getElementById("dataset-sources").textContent = `Sources: ${(ds.sources || []).join(", ")}`;
  }

  if (lbl) {
    renderTable("labels-conc", lbl.class_source_concentration, [
      { key: "label", label: "Label" },
      { key: "sessions", label: "Sessions", digits: 0 },
      { key: "distinct_sources", label: "Sources", digits: 0 },
      { key: "top1_share", label: "Top-1 Source Share" },
      { key: "share_of_cmd_sessions", label: "Share of Cmd Sessions" },
      { key: "campaign_specific", label: "Campaign-Specific (<3 src)" },
    ]);
    renderTable("labels-nocmd", lbl.no_command_summary, [
      { key: "label", label: "No-Cmd Label" },
      { key: "auth_regime", label: "Auth Regime" },
      { key: "shell_available", label: "Shell" },
      { key: "sessions", label: "Sessions", digits: 0 },
    ]);
    document.getElementById("labels-sources").textContent = `Sources: ${(lbl.sources || []).join(", ")}`;
  }

  if (bl) {
    const updateBaselines = () => {
      const design = document.getElementById("bl-design").value;
      const wmode = document.getElementById("bl-weight").value;
      const slice = document.getElementById("bl-slice").value;
      if (slice !== "uncapped") {
        document.getElementById("baselines-table").innerHTML = "<p style='padding:0.75rem'><strong>Not available:</strong> This slice was not generated in the zero-circularity baseline run.</p>";
        return;
      }
      const rows = (bl.summary || []).filter(r => r.design === design);
      const pfx = wmode === "srcbal" ? "srcbal" : "raw";
      renderTable("baselines-table", rows, [
        { key: "feature_set", label: "Feature Set" },
        { key: "model", label: "Model" },
        { key: "n_folds", label: "Folds", digits: 0 },
        { key: `${pfx}_macro_f1_mean`, label: "Macro-F1 (mean ± std)", render: r => `${fmt(r[`${pfx}_macro_f1_mean`])} ± ${fmt(r[`${pfx}_macro_f1_std`])}` },
        { key: `${pfx}_f1_ci95_lo`, label: "95% Group-Boot CI", render: r => `[${fmt(r[`${pfx}_f1_ci95_lo`])}, ${fmt(r[`${pfx}_f1_ci95_hi`])}]` },
        { key: `${pfx}_mcc_mean`, label: "MCC" },
        { key: `${pfx}_pr_auc_mean`, label: "PR-AUC" },
      ]);
      const diffRows = (bl.model_diff_cis || []).filter(r => r.design === design);
      renderTable("baselines-diff-table", diffRows, [
        { key: "model_a", label: "Model A" },
        { key: "model_b", label: "Model B" },
        { key: "raw_diff_ci95_lo", label: "Raw Diff 95% CI", render: r => `[${fmt(r.raw_diff_ci95_lo)}, ${fmt(r.raw_diff_ci95_hi)}]` },
        { key: "srcbal_diff_ci95_lo", label: "Src-Bal Diff 95% CI", render: r => `[${fmt(r.srcbal_diff_ci95_lo)}, ${fmt(r.srcbal_diff_ci95_hi)}]` },
      ]);
    };
    ["bl-design", "bl-weight", "bl-slice"].forEach(id => document.getElementById(id).addEventListener("change", updateBaselines));
    updateBaselines();
    document.getElementById("baselines-sources").textContent = `Sources: ${(bl.sources || []).join(", ")}`;
  }

  if (cas) {
    const taus = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95];
    const updateCascade = () => {
      const design = document.getElementById("cas-design").value;
      const tauIdx = Number(document.getElementById("cas-tau").value);
      const tauVal = taus[tauIdx];
      document.getElementById("cas-tau-val").textContent = tauVal.toFixed(2);
      const sweep = (cas.tau_sweep_summary || []).filter(r => r.design === design);
      const pt = sweep.find(r => Math.abs(r.tau - tauVal) < 1e-6);
      if (pt) {
        renderKPIs("cascade-kpis", [
          { label: "Coverage (Auto-Handled)", value: `${fmt(pt.coverage_mean * 100, 2)}% ± ${fmt(pt.coverage_std * 100, 2)}%`, source: "tau_sweep_summary.csv" },
          { label: "Selective Acc (Raw)", value: `${fmt(pt.sel_acc_raw_mean)} ± ${fmt(pt.sel_acc_raw_std)}`, source: "tau_sweep_summary.csv" },
          { label: "Selective Acc (Src-Bal)", value: `${fmt(pt.sel_acc_srcbal_mean)} ± ${fmt(pt.sel_acc_srcbal_std)}`, source: "tau_sweep_summary.csv" },
          { label: "Events to HDBSCAN", value: `${fmt(pt.events_to_hdbscan_mean, 1)} ± ${fmt(pt.events_to_hdbscan_std, 1)}`, source: "tau_sweep_summary.csv" },
        ]);
      }
      drawRiskCoverage("chart-risk-cov", sweep);
      const cals = (cas.calibration_summary || []).filter(r => r.design === design);
      renderTable("cascade-cal-table", cals, [
        { key: "method", label: "Calibrator" },
        { key: "val_brier_mean", label: "Val Brier" },
        { key: "test_ece_mean", label: "Test ECE" },
        { key: "test_brier_mean", label: "Test Brier" },
        { key: "test_acc_raw_mean", label: "Test Acc (Raw)" },
        { key: "test_acc_srcbal_mean", label: "Test Acc (Src-Bal)" },
      ]);
    };
    document.getElementById("cas-design").addEventListener("change", updateCascade);
    document.getElementById("cas-tau").addEventListener("input", updateCascade);
    updateCascade();
    renderTable("cascade-wl-table", cas.workload_comparison, [
      { key: "architecture", label: "Architecture" },
      { key: "events_to_hdbscan", label: "Events to HDBSCAN", digits: 0 },
      { key: "hdbscan_reduction_pct", label: "Reduction %", digits: 2 },
      { key: "total_inference_s", label: "Total Time (s)", digits: 3 },
      { key: "analyst_queue_size", label: "Analyst Queue", digits: 0 },
    ]);
    document.getElementById("cascade-sources").textContent = `Sources: ${(cas.sources || []).join(", ")}`;
  }

  if (nov) {
    renderTable("novelty-main-table", nov.source_and_technique, [
      { key: "experiment", label: "Holdout Experiment" },
      { key: "n_heldout_test", label: "Held-out Test", digits: 0 },
      { key: "auroc", label: "AUROC" },
      { key: "novelty_recall", label: "Novelty Recall" },
      { key: "n_clusters", label: "Clusters", digits: 0 },
      { key: "coverage", label: "Coverage" },
      { key: "dbcv", label: "DBCV" },
      { key: "silhouette_non_noise", label: "Silhouette" },
      { key: "bootstrap_ari", label: "Boot ARI (20x)" },
      { key: "purity_vs_source_id", label: "Purity vs source_id" },
      { key: "purity_vs_hassh", label: "Purity vs hassh" },
    ]);
    const cardsEl = document.getElementById("novelty-cards");
    if (nov.cluster_profile_cards) {
      cardsEl.innerHTML = nov.cluster_profile_cards.map(c => `
        <div class="profile-card">
          <strong>${c.heldout_technique} — Cluster ${c.cluster_id}</strong> (n=${c.size})<br>
          Top ASNs: <code>${JSON.stringify(c.top_asns)}</code><br>
          Top HASSH: <code>${JSON.stringify(c.top_hassh)}</code><br>
          Hours UTC: <code>${JSON.stringify(c.top_hours_utc)}</code><br>
          Example Label: <code>${c.example_label}</code>
        </div>
      `).join("");
    }
    document.getElementById("novelty-sources").textContent = `Sources: ${(nov.sources || []).join(", ")}`;
  }

  if (abl) {
    renderTable("ablations-table", abl.feature_group_ablations, [
      { key: "variant", label: "Variant" },
      { key: "n_features", label: "Features", digits: 0 },
      { key: "macro_f1", label: "Macro-F1" },
      { key: "delta_macro_f1", label: "Delta F1" },
      { key: "mcc", label: "MCC" },
    ]);
    renderTable("ablations-geo", abl.geo_sensitivity, [
      { key: "variant", label: "Geo Variant" },
      { key: "macro_f1", label: "Macro-F1" },
      { key: "mcc", label: "MCC" },
      { key: "auto_accuracy", label: "Auto Acc" },
    ]);
    renderTable("ablations-rshift", abl.regime_shift, [
      { key: "variant", label: "Regime Shift" },
      { key: "macro_f1", label: "Macro-F1" },
      { key: "coverage", label: "Coverage" },
      { key: "n_residual", label: "Residual", digits: 0 },
      { key: "auto_accuracy", label: "Auto Acc" },
    ]);
    document.getElementById("ablations-sources").textContent = `Sources: ${(abl.sources || []).join(", ")}`;
  }

  if (exp) {
    renderTable("shap-table", (exp.global_importance || []).slice(0, 10), [
      { key: "feature", label: "Feature" },
      { key: "mean_abs_shap", label: "Mean |SHAP|" },
      { key: "std", label: "Std Across Folds" },
    ]);
  }

  if (stx) {
    renderKPIs("stix-kpis", [
      { label: "Cluster STIX Bundles", value: fmt(stx.n_cluster_bundles, 0), source: "results/stix/" },
      { label: "Summary Bundle", value: stx.has_summary_bundle ? "Validated (summary_bundle.json)" : "Not available", source: "results/stix/" },
      { label: "TLP Marking", value: stx.tlp_marking, source: "results/stix/README.md" },
    ]);
    document.getElementById("explain-sources").textContent = `Sources: ${((exp?.sources || []).concat(stx?.sources || [])).join(", ")}`;
  }

  if (llm && llm.replay_summary) {
    const rs = llm.replay_summary;
    const status = rs.status || rs.llm_evaluation_status || "NOT_EVALUATED";
    if (status === "NOT_EVALUATED" || status === "NOT_EVALUATED_NO_API_KEY") {
      document.getElementById("llm-status").innerHTML = `<strong>LLM Router Status:</strong> <code>${status}</code> (${rs.reason || "GROQ_API_KEY environment variable not set"}).`;
      renderKPIs("llm-kpis", [
        { label: "Evaluation Status", value: status, source: "replay_summary.json" },
      ]);
      document.getElementById("llm-theta-table").innerHTML = "<p style='padding:0.75rem'>Not evaluated (GROQ_API_KEY environment variable not set).</p>";
    } else {
      document.getElementById("llm-status").innerHTML = `<strong>LLM Router Status:</strong> <code>${status}</code> | Model: <code>${rs.model}</code> | API Date: <code>${rs.api_date_utc}</code>`;
      renderKPIs("llm-kpis", [
        { label: "Unique Commands", value: fmt(rs.n_unique_commands, 0), source: "replay_summary.json" },
        { label: "Unique Rule-Hit Rate", value: `${fmt(rs.unique_rule_hit_rate * 100, 2)}%`, source: "replay_summary.json" },
        { label: "Session-Weighted Rule-Hit", value: `${fmt(rs.session_weighted_rule_hit_rate * 100, 2)}%`, source: "replay_summary.json" },
        { label: "Latency p50 / p95", value: `${fmt(rs.latency_p50_ms, 2)} / ${fmt(rs.latency_p95_ms, 2)} ms`, source: "replay_summary.json" },
      ]);
      renderTable("llm-theta-table", llm.theta_sensitivity, [
        { key: "theta", label: "Theta" },
        { key: "total_commands", label: "Commands", digits: 0 },
        { key: "rule_hits", label: "Rule Hits", digits: 0 },
        { key: "rule_hit_rate", label: "Rule-Hit Rate" },
        { key: "llm_fallbacks", label: "LLM Fallbacks", digits: 0 },
      ]);
    }
    document.getElementById("llm-sources").textContent = `Sources: ${(llm.sources || []).join(", ")}`;
  }
}

init();
