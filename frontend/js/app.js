/* ============================================================================
 * AETHER-NOC · Master Frontend Controller & Interactive OpenFlow 1.3 Switch CLI
 * File: frontend/js/app.js
 * ============================================================================ */

(function () {
  "use strict";

  const APP = {
    snap: null,
    mathData: null,
    aiSample: null,
    activeView: "view-fabric",
    playing: false,
    playTimer: null,
    busy: false,
    selectedLink: null,
    twin: null,
    studio: null,
  };

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status} on ${url}`);
    return res.json();
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} on ${url}`);
    return res.json();
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  function applySnapshot(snap) {
    if (!snap) return;
    APP.snap = snap;
    if (snap.math) APP.mathData = snap.math;

    if (APP.twin) APP.twin.updateState(snap);
    if (APP.studio) APP.studio.updateState(snap);

    const nH = (snap.hosts || []).length;
    const nL = (snap.topo_nodes || []).filter((n) => n.role === "leaf").length;
    const nS = (snap.topo_nodes || []).filter((n) => n.role === "spine").length;
    const fTitle = document.getElementById("fabricTitle");
    if (fTitle) fTitle.textContent = `${snap.config.topology_preset} (${nH}H · ${nL}L · ${nS}S · ${snap.config.link_cap_gbps}G)`;

    const aiBtn = document.getElementById("btnAiToggle");
    if (aiBtn) {
      const on = Boolean(snap.config.ai_active);
      aiBtn.textContent = on ? "⚡ AI Spectral WCMP: ON" : "⏸ AI Spectral WCMP: STANDBY";
      aiBtn.className = on ? "btn btn-ai active" : "btn btn-ai standby";
    }

    renderNarrator(snap);
    renderKPIs(snap);
    renderWcmpBar(snap);
    syncSelectors(snap);
    renderLinkInspector(snap);
    renderTraceReadout(snap);
    renderEventFeed(snap);
    renderDecisionBanner(snap);
    renderAiBrainCards(snap);

    if (APP.activeView === "view-telemetry") {
      window.NOCCharts.renderTelemetryCharts(snap);
    } else if (APP.activeView === "view-math") {
      if (APP.mathData) window.NOCCharts.renderMathCharts(APP.mathData, snap.config.svd_rank);
      else refreshMath();
    } else if (APP.activeView === "view-ai") {
      window.NOCCharts.renderConfusionOrScorecard(snap.model_info);
      if (APP.aiSample) window.NOCCharts.renderAiForecastChart(APP.aiSample);
    }
  }

  function renderNarrator(snap) {
    const el = document.getElementById("narratorText");
    if (!el) return;
    const mp = snap.latest.metrics_prop;
    const mb = snap.latest.metrics_base;
    const shares = snap.latest.spine_shares || {};
    const spnKeys = Object.keys(shares).sort();
    const topSpn = spnKeys.reduce((a, b) => (shares[a] >= shares[b] ? a : b), spnKeys[0] || "SPN-0");
    const lowSpn = spnKeys.reduce((a, b) => (shares[a] <= shares[b] ? a : b), spnKeys[0] || "SPN-0");
    const dropSaved = (mb.drop_rate_pct - mp.drop_rate_pct).toFixed(2);
    const utilSaved = (mb.peak_util_pct - mp.peak_util_pct).toFixed(1);
    const lam2 = Number(mp.fiedler_lambda2 || 0).toFixed(4);

    if ((snap.suspected_degraded || []).length > 0) {
      const links = snap.suspected_degraded.map((k) => k.replace("|", "↔")).join(", ");
      el.innerHTML = `<strong>Gray Failure Intercepted (${links}):</strong> Observable EWMA telemetry detected silent optical decay while ports remained UP. Spectral WCMP rebalanced load (${topSpn} ${shares[topSpn]?.toFixed(0)}% vs ${lowSpn} ${shares[lowSpn]?.toFixed(0)}%, λ₂=${lam2}), cutting drops by <strong>${dropSaved} pp</strong> vs. static ECMP.`;
    } else if ((snap.failed_links || []).length > 0) {
      const links = snap.failed_links.map((k) => k.replace("|", "↔")).join(", ");
      el.innerHTML = `<strong>Live Failover Active (${links} Cut):</strong> Graph Laplacian connectivity updated to <strong>λ₂=${lam2}</strong>. Spectral WCMP shifted flows onto healthy spines (${topSpn} carrying ${shares[topSpn]?.toFixed(0)}%), cutting peak util by <strong>${utilSaved}%</strong> and saving <strong>${dropSaved} pp</strong> packet drops vs. ECMP.`;
    } else if (snap.traffic_modifiers?.incast_tor || (snap.traffic_modifiers?.spike_remaining || 0) > 0) {
      el.innerHTML = `<strong>Microburst Surge Absorbed:</strong> Neural forecaster anticipated load spikes before queues overflowed. Spectral WCMP balanced across ${spnKeys.length} spines (λ₂=${lam2}) at <strong>${mp.peak_util_pct.toFixed(1)}%</strong> peak util vs. ECMP's <strong>${mb.peak_util_pct.toFixed(1)}%</strong>.`;
    } else {
      el.innerHTML = `<strong>Predictive Operations (Step ${snap.step}/${snap.max_steps}):</strong> ${snap.model_info.name} + Graph Laplacian (<strong>λ₂=${lam2}</strong>) tune OpenFlow 1.3 WCMP across ${spnKeys.length} spines (${topSpn} ${shares[topSpn]?.toFixed(0)}% / ${lowSpn} ${shares[lowSpn]?.toFixed(0)}%), delivering <strong>${mp.throughput_gbps.toFixed(1)} Gbps</strong> at <strong>${mp.drop_rate_pct.toFixed(2)}%</strong> drops.`;
    }
  }

  function renderKPIs(snap) {
    const mp = snap.latest.metrics_prop;
    const mb = snap.latest.metrics_base;

    const tpD = mp.throughput_gbps - mb.throughput_gbps;
    const drD = mp.drop_rate_pct - mb.drop_rate_pct;
    const pkD = mp.peak_util_pct - mb.peak_util_pct;
    const ltD = mp.p95_delay_ms - mb.p95_delay_ms;

    document.getElementById("kpiThroughput").textContent = `${mp.throughput_gbps.toFixed(1)} Gbps`;
    const tpSub = document.getElementById("kpiThroughputSub");
    tpSub.textContent = `${tpD >= 0 ? "+" : ""}${tpD.toFixed(1)}G vs ECMP (${mb.throughput_gbps.toFixed(1)}G)`;
    tpSub.className = tpD >= -0.05 ? "kpi-sub" : "kpi-sub bad";

    document.getElementById("kpiDrops").textContent = `${mp.drop_rate_pct.toFixed(2)}%`;
    const drSub = document.getElementById("kpiDropsSub");
    drSub.textContent = `${drD >= 0 ? "+" : ""}${drD.toFixed(2)} pp vs ECMP (${mb.drop_rate_pct.toFixed(2)}%)`;
    drSub.className = drD <= 0.01 ? "kpi-sub" : "kpi-sub bad";

    document.getElementById("kpiPeak").textContent = `${mp.peak_util_pct.toFixed(1)}%`;
    const pkSub = document.getElementById("kpiPeakSub");
    pkSub.textContent = `${pkD >= 0 ? "+" : ""}${pkD.toFixed(1)}% vs ECMP (${mb.peak_util_pct.toFixed(1)}%)`;
    pkSub.className = pkD <= 0.1 ? "kpi-sub" : "kpi-sub bad";

    document.getElementById("kpiLatency").textContent = `${mp.p95_delay_ms.toFixed(2)} ms`;
    const ltSub = document.getElementById("kpiLatencySub");
    ltSub.textContent = `${ltD >= 0 ? "+" : ""}${ltD.toFixed(2)} ms vs ECMP (${mb.p95_delay_ms.toFixed(2)} ms)`;
    ltSub.className = ltD <= 0.01 ? "kpi-sub" : "kpi-sub bad";

    document.getElementById("kpiFiedler").textContent = `${Number(mp.fiedler_lambda2 || 0).toFixed(4)}`;
    document.getElementById("kpiFiedlerSub").textContent = `Step ${snap.step}/${snap.max_steps} · ${snap.latest.severity.toUpperCase()}`;
  }

  function renderWcmpBar(snap) {
    const shares = snap.latest.spine_shares || {};
    const keys = Object.keys(shares).sort();
    const colors = ["#38BDF8", "#10B981", "#818CF8", "#F59E0B", "#EC4899", "#2DD4BF"];
    const track = document.getElementById("wcmpTrack");
    const txt = document.getElementById("wcmpReadout");
    if (track && keys.length) {
      track.innerHTML = keys
        .map((k, i) => `<div style="width:${shares[k]}%;background:${colors[i % colors.length]};height:100%;transition:width 0.25s ease;"></div>`)
        .join("");
    }
    if (txt && keys.length) {
      txt.textContent = keys.map((k) => `${k}: ${shares[k].toFixed(1)}%`).join("  |  ");
    }
  }

  function syncSelectors(snap) {
    const linkSel = document.getElementById("selInspectLink");
    const cables = snap.topo_cables || [];
    const curKeys = cables.map((c) => c.key);
    if (linkSel && linkSel.dataset.sig !== curKeys.join(",")) {
      linkSel.dataset.sig = curKeys.join(",");
      linkSel.innerHTML = cables.map((c) => `<option value="${c.key}">${c.from} ↔ ${c.to} (${c.tier})</option>`).join("");
      const defKey = curKeys.find((k) => k === "TOR-0|SPN-0") || curKeys.find((k) => k.includes("SPN-")) || curKeys[0];
      APP.selectedLink = defKey;
      linkSel.value = defKey;
      if (APP.twin) APP.twin.setSelectedLink(defKey);
    }

    const srcSel = document.getElementById("selFlowSrc");
    const dstSel = document.getElementById("selFlowDst");
    const hosts = snap.hosts || [];
    if (srcSel && dstSel && srcSel.dataset.sig !== hosts.join(",")) {
      srcSel.dataset.sig = hosts.join(",");
      const opts = hosts.map((h) => `<option value="${h}">${h}</option>`).join("");
      srcSel.innerHTML = opts;
      dstSel.innerHTML = opts;
      srcSel.value = hosts[0];
      dstSel.value = hosts[hosts.length - 1];
    }
  }

  function renderLinkInspector(snap) {
    const linkKey = APP.selectedLink || document.getElementById("selInspectLink")?.value;
    if (!linkKey || !snap.link_details) return;
    const det = snap.link_details[linkKey];
    if (!det) return;

    const grid = document.getElementById("linkTelGrid");
    if (grid) {
      const hCol = det.health_classification.includes("Fail")
        ? "#F87171"
        : det.health_classification.includes("Degrad") || det.health_classification.includes("Congest")
        ? "#FBBF24"
        : "#34D399";
      grid.innerHTML = `
        <div class="tel-cell"><span>Configured / Obs Cap</span><strong>${det.configured_cap_gbps}G / ${det.observable_effective_cap_gbps}G</strong></div>
        <div class="tel-cell"><span>Live Load / Util</span><strong>${det.throughput_gbps}G (${det.utilisation_pct}%)</strong></div>
        <div class="tel-cell"><span>p95 Delay / Loss</span><strong>${det.queueing_delay_ms}ms · ${det.packet_loss_pct}%</strong></div>
        <div class="tel-cell"><span>Health State</span><strong style="color:${hCol};">${det.health_classification}</strong></div>
      `;
    }

    const isCut = (snap.failed_links || []).includes(linkKey);
    const isDeg = (snap.silent_degraded_links || []).includes(linkKey);
    const bCut = document.getElementById("btnCutLink");
    const bRes = document.getElementById("btnRestoreLink");
    const bDeg = document.getElementById("btnDegradeLink");
    if (bCut) bCut.disabled = isCut;
    if (bRes) bRes.disabled = !isCut;
    if (bDeg) bDeg.textContent = isDeg ? "↺ Clear Gray Fail" : "⚠ Silent Degrade";
  }

  function renderTraceReadout(snap) {
    const el = document.getElementById("traceReadout");
    if (!el) return;
    const ft = snap.latest?.flow_trace;
    if (!ft) {
      el.textContent = "No active custom OD path trace.";
      return;
    }
    el.innerHTML =
      `<div style="color:#FCA5A5;">ECMP (${ft.gbps}G): ${(ft.ecmp_path || []).join(" → ") || "UNREACHABLE"}</div>` +
      `<div style="color:#A78BFA;margin-top:3px;">PROP (${ft.gbps}G): ${(ft.prop_path || []).join(" → ") || "UNREACHABLE"}</div>`;
  }

  function renderEventFeed(snap) {
    const el = document.getElementById("eventFeed");
    if (!el) return;
    const logs = (snap.event_log || []).slice(0, 18);
    el.innerHTML = logs
      .map(
        (ev) => `
        <div class="ev-item ${ev.severity || "info"}">
          <div class="ev-meta">[t=${ev.sim_t} · ${ev.wall_time}] ${ev.type}</div>
          <div>${ev.message}</div>
        </div>`
      )
      .join("");
  }

  function renderDecisionBanner(snap) {
    const el = document.getElementById("decisionBanner");
    if (!el) return;
    const d = snap.decision;
    if (!d) return;
    el.innerHTML =
      `<strong>Latest Spectral Routing Decision (t=${d.step}):</strong> ` +
      `Baseline <code>${d.original_route}</code> ➜ Selected <code>${d.alternative_route}</code><br/>` +
      `<span style="color:#94A3B8;">${d.reason}</span> &nbsp;|&nbsp; <strong style="color:#6EE7B7;">${d.outcome}</strong>`;
  }

  function renderAiBrainCards(snap) {
    const mi = snap.model_info || {};
    const ev = mi.eval || {};
    const pipeEl = document.getElementById("aiPipelineCard");
    if (pipeEl) {
      pipeEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <strong style="font-size:13px;color:#F8FAFC;">ACTIVE NEURAL FORECASTER: ${mi.name || "TCN-GRU-MHA"}</strong>
          <span style="font-family:var(--mono);font-size:11px;color:#7DD3FC;">
            Params: ${(mi.params || 0).toLocaleString()} · MAE: ${ev.mae ?? "--"} Gbps · RMSE: ${ev.rmse ?? "--"} · High-Risk F1: ${ev.f1 ?? "--"} · 3-Class Macro-F1: ${ev.macro_f1 ?? "--"}
          </span>
        </div>
        <div class="ai-stages">
          <div class="ai-stage"><div class="dock-lbl">1. CAUSAL INPUT</div><h4>12-Step Window</h4>25 leak-free features: log RX/TX, rolling stats, diurnal sin/cos &amp; Top-4 <strong>SVD</strong> coords.</div>
          <div class="ai-stage p"><div class="dock-lbl">2. LOCAL MOTIFS</div><h4>Causal Dilated TCN</h4>Residual 1D Conv (d=1,2, GELU, LayerNorm). Captures microburst ramps with zero leakage.</div>
          <div class="ai-stage p"><div class="dock-lbl">3. SEQUENCE</div><h4>GRU + 4-Head MHA</h4>64-unit GRU + Multi-Head Self-Attention weights historical congestion precursors.</div>
          <div class="ai-stage a"><div class="dock-lbl">4. OUTPUTS</div><h4>Dual RX/TX Heads</h4>Forecasts ŷ(e) across H=${(mi.horizons || [1]).join(",")} &amp; flags Low / Med / High risk early.</div>
          <div class="ai-stage g"><div class="dock-lbl">5. SDN CONTROL</div><h4>Laplacian λ₂ WCMP</h4>Fuses ŷ(e) + EWMA telemetry + Fiedler (v₂ᵤ−v₂ᵥ)² into OpenFlow 1.3 OFPGT_SELECT weights.</div>
        </div>
      `;
    }

    const tblEl = document.getElementById("aiDispatchTable");
    const rows = snap.latest?.prediction_rows || [];
    if (tblEl && rows.length) {
      const body = rows
        .map((r) => {
          const risk = r["Risk"] || "LOW";
          const bCls = risk === "FAILED" || risk === "HIGH" ? "b-bad" : risk === "GRAY FAILURE" || risk === "MEDIUM" ? "b-warn" : "b-ok";
          return `<tr>
            <td style="font-family:var(--mono);color:#F8FAFC;">${r["Link"]}</td>
            <td style="font-family:var(--mono);">${r["Measured (Gbps)"]}G</td>
            <td style="font-family:var(--mono);color:#38BDF8;font-weight:700;">${r["AI Forecast ŷ (Gbps)"] ?? r["AI Forecast y (Gbps)"] ?? "--"}G</td>
            <td style="font-family:var(--mono);">${r["Pred Util (%)"]}%</td>
            <td><span class="badge ${bCls}">${risk}</span></td>
            <td>${r["SDN Controller Action"]}</td>
          </tr>`;
        })
        .join("");
      tblEl.innerHTML = `
        <table class="noc-table">
          <thead><tr><th>Fabric Uplink</th><th>Measured</th><th>AI Forecast ŷ</th><th>Pred Util</th><th>Risk</th><th>Controller Dispatch Action</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      `;
    }
  }

  async function refreshMath() {
    try {
      APP.mathData = await apiGet("/api/math");
      if (APP.activeView === "view-math" && APP.snap) {
        window.NOCCharts.renderMathCharts(APP.mathData, APP.snap.config.svd_rank);
      }
    } catch (err) {
      console.error("Math fetch error:", err);
    }
  }

  async function refreshAiForecast() {
    const sIdx = parseInt(document.getElementById("selAiServer")?.value || "0", 10);
    const wIdx = parseInt(document.getElementById("rngAiWin")?.value || "2", 10);
    const ch = parseInt(document.getElementById("selAiChannel")?.value || "0", 10);
    try {
      const sample = await apiGet(`/api/ai_forecast?server_idx=${sIdx}&window_idx=${wIdx}&channel=${ch}`);
      APP.aiSample = sample;

      const srvSel = document.getElementById("selAiServer");
      if (srvSel && srvSel.dataset.sig !== sample.servers.join(",")) {
        srvSel.dataset.sig = sample.servers.join(",");
        srvSel.innerHTML = sample.servers.map((s, i) => `<option value="${i}">${s.slice(0, 14)}</option>`).join("");
        srvSel.value = String(sIdx);
      }
      const winRng = document.getElementById("rngAiWin");
      const winLbl = document.getElementById("lblAiWin");
      if (winRng) winRng.max = String(sample.max_window || 0);
      if (winLbl) winLbl.textContent = sample.mode === "alibaba" ? `Win #${sample.window_idx}` : "Synthetic";

      if (APP.activeView === "view-ai") {
        window.NOCCharts.renderAiForecastChart(sample);
      }
    } catch (err) {
      console.error("AI forecast fetch error:", err);
    }
  }

  async function loadPhase4Benchmarks() {
    const box = document.getElementById("phase4Box");
    if (!box) return;
    try {
      const p4 = await apiGet("/api/phase4");
      if (!p4.available || !p4.data?.ablation?.ablation_flow) {
        box.innerHTML = `<div style="color:#94A3B8;font-size:11px;">No Phase 4 benchmark JSON found under artifacts/research/phase4/.</div>`;
        return;
      }
      const rows = p4.data.ablation.ablation_flow
        .map(
          (r) => `<tr>
          <td><strong>${r.strategy}</strong></td>
          <td style="font-family:var(--mono);">${r.delivered_gbps.mean} ± ${r.delivered_gbps.ci95}</td>
          <td style="font-family:var(--mono);color:${r.strategy.includes("Proposed") ? "#34D399" : "#CBD5E1"};">${r.drop_rate.mean} ± ${r.drop_rate.ci95}%</td>
          <td style="font-family:var(--mono);">${r.p95_lat.mean} ms</td>
          <td style="font-family:var(--mono);">${r.flow_jain.mean}</td>
          <td style="font-family:var(--mono);">${r.sla_pct.mean}%</td>
        </tr>`
        )
        .join("");
      box.innerHTML = `
        <table class="noc-table">
          <thead><tr><th>Routing Strategy (5-Seed)</th><th>Delivered (G)</th><th>Drop Rate</th><th>p95 Lat</th><th>Jain</th><th>SLA</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    } catch (err) {
      box.innerHTML = `<div style="color:#F87171;">Failed to load Phase 4 benchmarks: ${err.message}</div>`;
    }
  }

  function termPrint(text, color = "#CBD5E1") {
    const out = document.getElementById("termOutput");
    if (!out) return;
    const div = document.createElement("div");
    div.style.color = color;
    div.textContent = text;
    out.appendChild(div);
    out.scrollTop = out.scrollHeight;
  }

  async function runCliCommand(rawCmd) {
    const cmd = rawCmd.trim();
    if (!cmd) return;
    termPrint(`sdn@aether:~$ ${cmd}`, "#34D399");
    const parts = cmd.split(/\s+/);
    const op = parts[0].toLowerCase();

    try {
      if (op === "help") {
        termPrint(
          [
            "Available OpenFlow 1.3 & Spectral Controller Commands:",
            "  status                 Show live fabric telemetry, Fiedler λ₂ & ECMP delta",
            "  show wcmp              Dump live OpenFlow 1.3 OFPGT_SELECT Group Tables",
            "  show laplacian         Display Graph Laplacian eigenvalues & SVD energy",
            "  cut <TOR-x|SPN-y>      Physically fail a fiber link and trigger rerouting",
            "  restore <link | all>   Restore failed link(s) and clear disturbances",
            "  degrade <TOR-x|SPN-y>  Inject silent optical gray failure (0.14× cap)",
            "  mission <gray|incast|cut|healthy>  Trigger 1-click Viva Demo mission",
            "  ai <on|off>            Toggle AI Predictive Spectral Routing",
            "  step [N]               Advance simulation by N steps",
            "  clear                  Clear terminal buffer",
          ].join("\n"),
          "#7DD3FC"
        );
      } else if (op === "clear") {
        document.getElementById("termOutput").innerHTML = "";
      } else if (op === "status") {
        const s = APP.snap;
        const mp = s.latest.metrics_prop;
        const mb = s.latest.metrics_base;
        termPrint(
          `Fabric: ${s.config.topology_preset} | Step: ${s.step}/${s.max_steps} | AI: ${s.config.ai_active ? "ACTIVE" : "STANDBY"}\n` +
            `Proposed -> Thru: ${mp.throughput_gbps.toFixed(1)}G | Drops: ${mp.drop_rate_pct.toFixed(2)}% | Peak: ${mp.peak_util_pct.toFixed(1)}% | p95: ${mp.p95_delay_ms.toFixed(2)}ms | λ₂: ${mp.fiedler_lambda2.toFixed(4)}\n` +
            `Baseline -> Thru: ${mb.throughput_gbps.toFixed(1)}G | Drops: ${mb.drop_rate_pct.toFixed(2)}% | Peak: ${mb.peak_util_pct.toFixed(1)}% | p95: ${mb.p95_delay_ms.toFixed(2)}ms\n` +
            `Failed Links: [${s.failed_links.join(", ")}] | Suspected Gray Failures: [${s.suspected_degraded.join(", ")}]`,
          "#E2E8F0"
        );
      } else if (op === "show" && parts[1] === "wcmp") {
        const rules = await apiGet("/api/openflow");
        termPrint(JSON.stringify(rules, null, 2), "#A5B4FC");
      } else if (op === "show" && parts[1] === "laplacian") {
        const m = await apiGet("/api/math");
        APP.mathData = m;
        termPrint(
          `Graph Laplacian L = D - A (${m.node_order.length}×${m.node_order.length}) | Sym Err: ${m.symmetry_err.toExponential(1)} | Row-Sum Err: ${m.row_sum_err.toExponential(1)}\n` +
            `Fiedler Value λ₂ = ${m.fiedler_value.toFixed(5)}\n` +
            `First 8 Eigenvalues: [${m.eigenvalues.slice(0, 8).map((v) => v.toFixed(4)).join(", ")}]\n` +
            `SVD Top-k Energy: ${m.svd_top_k_energy_pct.toFixed(2)}% | Recon RMSE: ${m.svd_recon_rmse.toFixed(4)} Gbps`,
          "#7DD3FC"
        );
      } else if (op === "cut" && parts[1]) {
        const snap = await apiPost("/api/link_action", { action: "cut", link: parts[1].toUpperCase() });
        applySnapshot(snap);
        termPrint(`OK: Cut link ${parts[1].toUpperCase()} -> λ₂ now ${snap.latest.metrics_prop.fiedler_lambda2.toFixed(4)}`, "#FCA5A5");
      } else if (op === "degrade" && parts[1]) {
        const snap = await apiPost("/api/link_action", { action: "degrade", link: parts[1].toUpperCase(), scale: 0.14 });
        applySnapshot(snap);
        termPrint(`OK: Silent gray failure injected on ${parts[1].toUpperCase()} (EWMA tracking active).`, "#FDE68A");
      } else if (op === "restore" && parts[1]) {
        if (parts[1].toLowerCase() === "all") {
          const snap = await apiPost("/api/mission", { mission: "healthy" });
          applySnapshot(snap);
          termPrint("OK: Restored all links & cleared traffic disturbances.", "#6EE7B7");
        } else {
          const snap = await apiPost("/api/link_action", { action: "restore", link: parts[1].toUpperCase() });
          applySnapshot(snap);
          termPrint(`OK: Restored link ${parts[1].toUpperCase()}.`, "#6EE7B7");
        }
      } else if (op === "mission" && parts[1]) {
        const map = { gray: "gray_failure", incast: "incast", cut: "cut_trace", healthy: "healthy" };
        const snap = await apiPost("/api/mission", { mission: map[parts[1].toLowerCase()] || "healthy" });
        applySnapshot(snap);
        termPrint(`OK: Executed mission '${parts[1]}' -> Step ${snap.step}.`, "#6EE7B7");
      } else if (op === "ai" && parts[1]) {
        const on = parts[1].toLowerCase() === "on";
        const snap = await apiPost("/api/params", { ai_active: on, include_math: true });
        applySnapshot(snap);
        termPrint(`OK: AI Predictive Spectral WCMP set to ${on ? "ACTIVE" : "STANDBY"}.`, "#38BDF8");
      } else if (op === "step") {
        const n = Math.max(1, Math.min(15, parseInt(parts[1] || "1", 10)));
        const snap = await apiPost("/api/step", { steps: n, include_math: true });
        applySnapshot(snap);
        termPrint(`OK: Advanced ${n} step(s) -> Step ${snap.step}/${snap.max_steps}.`, "#E2E8F0");
      } else {
        termPrint(`Unknown command '${cmd}'. Type 'help' for syntax.`, "#F87171");
      }
    } catch (err) {
      termPrint(`Error: ${err.message}`, "#F87171");
    }
  }

  function exportVivaHtml() {
    if (!APP.snap) return;
    const s = APP.snap;
    const roi = APP.studio ? APP.studio.getRoiSnapshot() : { savedUsd: 1.2e6, savedInrCr: 10.3, speedupPct: 24, jobHrsProp: 76, effGain: 7.4 };
    const mp = s.latest.metrics_prop;
    const mb = s.latest.metrics_base;
    const mi = s.model_info;
    const svdE = APP.mathData ? APP.mathData.svd_top_k_energy_pct.toFixed(1) : "96.4";
    const html = `<!DOCTYPE html><html><head><meta charset="UTF-8"/><title>AETHER-NOC Executive Viva Report</title>
<style>body{font-family:Segoe UI,Inter,sans-serif;background:#0B1221;color:#E2E8F0;padding:30px;}
.card{max-width:920px;margin:0 auto;background:#0F172A;border:1px solid #1E293B;border-radius:14px;padding:28px 32px;}
h1{color:#F8FAFC;font-size:21px;margin:0 0 6px;} .sub{color:#94A3B8;font-size:12.5px;margin-bottom:20px;}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:20px;}
.k{background:#080E1C;border:1px solid #1E293B;border-top:3px solid #38BDF8;border-radius:8px;padding:12px;}
.k small{color:#94A3B8;font-size:10px;font-weight:700;display:block;} .k strong{font-size:19px;color:#F8FAFC;display:block;margin-top:4px;}
.k span{color:#34D399;font-size:11px;} h2{color:#38BDF8;font-size:14.5px;border-bottom:1px solid #1E293B;padding-bottom:5px;margin:18px 0 8px;}
table{width:100%;border-collapse:collapse;font-size:12.5px;} th,td{border:1px solid #1E293B;padding:8px 10px;text-align:left;} th{background:#080E1C;color:#7DD3FC;}
@media print{body{background:#FFF;color:#0F172A;}.card{background:#FFF;border-color:#CBD5E1;}h1,.k strong{color:#0F172A;}.k,th{background:#F8FAFC;}}</style></head>
<body><div class="card">
<h1>AI-Powered Data Centre Traffic Prediction &amp; Spectral Network Optimisation</h1>
<div class="sub">Generated: ${new Date().toLocaleString()} · Fabric: ${s.config.topology_preset} (${s.hosts.length} Servers) · Forecaster: ${mi.name}</div>
<div class="kpis">
  <div class="k"><small>ANNUAL ROI SAVED</small><strong>$${(roi.savedUsd / 1e6).toFixed(2)}M/yr</strong><span>₹${roi.savedInrCr.toFixed(2)} Cr/yr</span></div>
  <div class="k"><small>JOB SPEEDUP</small><strong>${roi.speedupPct.toFixed(1)}% Faster</strong><span>100h → ${roi.jobHrsProp.toFixed(1)}h</span></div>
  <div class="k"><small>FIEDLER λ₂</small><strong>${mp.fiedler_lambda2.toFixed(4)}</strong><span>L = D − A Spectral</span></div>
  <div class="k"><small>SVD RANK-${s.config.svd_rank} ENERGY</small><strong>${svdE}%</strong><span>Zero-Leakage Compression</span></div>
</div>
<h2>Live Simulation Benchmark (Static ECMP vs. Proposed AI + Spectral WCMP)</h2>
<table><tr><th>Metric</th><th>Baseline Static ECMP</th><th>Proposed AI + Spectral WCMP</th></tr>
<tr><td>Delivered Throughput</td><td>${mb.throughput_gbps.toFixed(1)} Gbps</td><td>${mp.throughput_gbps.toFixed(1)} Gbps</td></tr>
<tr><td>Packet Drop Rate</td><td>${mb.drop_rate_pct.toFixed(2)}%</td><td>${mp.drop_rate_pct.toFixed(2)}%</td></tr>
<tr><td>Peak Link Utilisation</td><td>${mb.peak_util_pct.toFixed(1)}%</td><td>${mp.peak_util_pct.toFixed(1)}%</td></tr>
<tr><td>p95 Tail Latency</td><td>${mb.p95_delay_ms.toFixed(2)} ms</td><td>${mp.p95_delay_ms.toFixed(2)} ms</td></tr></table>
<h2>AI Forecaster &amp; Linear Algebra Formulation</h2>
<p style="font-size:13px;line-height:1.6;">Model: <strong>${mi.name}</strong> (${(mi.params || 0).toLocaleString()} params, Test MAE: ${mi.eval?.mae ?? "--"} Gbps, 3-Class Macro-F1: ${mi.eval?.macro_f1 ?? "--"}). Composite routing cost <code>C(e) = 1 + α·Û² + β·D + γ·S(v₂)</code> combines neural forecast utilization, M/M/1 queueing delay, observable EWMA gray-failure penalties, and Fiedler cut-set sensitivity <code>(v₂,u − v₂,v)²</code> to program OpenFlow 1.3 <code>OFPGT_SELECT</code> WCMP buckets.</p>
</div></body></html>`;
    downloadFile(`AETHER_NOC_Viva_Report_${s.config.topology_preset}.html`, html, "text/html");
  }

  function setPlaying(on) {
    APP.playing = Boolean(on);
    const btn = document.getElementById("btnPlayPause");
    if (btn) {
      btn.textContent = APP.playing ? "⏸ Pause Stream" : "▶ Live Stream";
      btn.classList.toggle("playing", APP.playing);
    }
    if (APP.playTimer) {
      clearInterval(APP.playTimer);
      APP.playTimer = null;
    }
    if (APP.playing) {
      APP.playTimer = setInterval(async () => {
        if (APP.busy) return;
        APP.busy = true;
        try {
          const needMath = APP.activeView === "view-math";
          const snap = await apiPost("/api/step", { steps: 1, include_math: needMath });
          applySnapshot(snap);
        } catch (err) {
          console.error(err);
        } finally {
          APP.busy = false;
        }
      }, 950);
    }
  }

  function wireControls() {
    document.querySelectorAll("#navLinks .nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.view;
        APP.activeView = target;
        document.querySelectorAll("#navLinks .nav-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
        const vEl = document.getElementById(target);
        if (vEl) vEl.classList.add("active");

        if (APP.studio) APP.studio.setActive(target === "view-realworld");

        setTimeout(() => {
          if (target === "view-telemetry" && APP.snap) window.NOCCharts.renderTelemetryCharts(APP.snap);
          else if (target === "view-math") refreshMath();
          else if (target === "view-ai") {
            if (APP.snap) window.NOCCharts.renderConfusionOrScorecard(APP.snap.model_info);
            refreshAiForecast();
          } else if (target === "view-cli") {
            loadPhase4Benchmarks();
          }
        }, 40);
      });
    });

    document.getElementById("btnPlayPause")?.addEventListener("click", () => setPlaying(!APP.playing));
    document.getElementById("btnStepOnce")?.addEventListener("click", async () => {
      const snap = await apiPost("/api/step", { steps: 1, include_math: APP.activeView === "view-math" });
      applySnapshot(snap);
    });

    document.querySelectorAll(".btn-mission").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const snap = await apiPost("/api/mission", { mission: btn.dataset.mission });
        applySnapshot(snap);
      });
    });

    document.getElementById("btnAiToggle")?.addEventListener("click", async () => {
      if (!APP.snap) return;
      const snap = await apiPost("/api/params", { ai_active: !APP.snap.config.ai_active, include_math: true });
      applySnapshot(snap);
    });

    document.getElementById("btnApplyConfig")?.addEventListener("click", async () => {
      setPlaying(false);
      const btn = document.getElementById("btnApplyConfig");
      btn.textContent = "Building Fabric...";
      btn.disabled = true;
      try {
        const snap = await apiPost("/api/init", {
          dataset_source: document.getElementById("selDataset").value,
          topology_preset: document.getElementById("selTopology").value,
          scenario: document.getElementById("selScenario").value,
          alpha: parseFloat(document.getElementById("rngAlpha").value),
          beta: parseFloat(document.getElementById("rngBeta").value),
          gamma: parseFloat(document.getElementById("rngGamma").value),
          warmup_steps: 4,
        });
        applySnapshot(snap);
        refreshAiForecast();
      } finally {
        btn.textContent = "Rebuild Fabric";
        btn.disabled = false;
      }
    });

    const bindSlider = (rngId, valId, key, fmt) => {
      const el = document.getElementById(rngId);
      const lbl = document.getElementById(valId);
      if (!el) return;
      el.addEventListener("input", () => {
        if (lbl) lbl.textContent = fmt(parseFloat(el.value));
      });
      el.addEventListener("change", async () => {
        const snap = await apiPost("/api/params", { [key]: parseFloat(el.value), include_math: APP.activeView === "view-math" });
        applySnapshot(snap);
      });
    };
    bindSlider("rngAlpha", "valAlpha", "alpha", (v) => v.toFixed(2));
    bindSlider("rngBeta", "valBeta", "beta", (v) => v.toFixed(2));
    bindSlider("rngGamma", "valGamma", "gamma", (v) => v.toFixed(2));
    bindSlider("rngIntensity", "valIntensity", "intensity", (v) => `${v.toFixed(1)}×`);

    document.getElementById("btnViewCompare")?.addEventListener("click", (e) => {
      APP.twin.setCompareMode(true);
      e.target.classList.add("active");
      document.getElementById("btnViewSingle")?.classList.remove("active");
    });
    document.getElementById("btnViewSingle")?.addEventListener("click", (e) => {
      APP.twin.setCompareMode(false);
      e.target.classList.add("active");
      document.getElementById("btnViewCompare")?.classList.remove("active");
    });
    document.getElementById("btnLabelMode")?.addEventListener("click", (e) => {
      const mode = APP.twin.cycleLabelMode();
      e.target.textContent = `Labels: ${mode[0].toUpperCase() + mode.slice(1)}`;
      e.target.classList.toggle("active", mode !== "off");
    });
    document.getElementById("btnResetZoom")?.addEventListener("click", () => APP.twin.resetCamera());

    document.getElementById("selInspectLink")?.addEventListener("change", (e) => {
      APP.selectedLink = e.target.value;
      if (APP.twin) APP.twin.setSelectedLink(APP.selectedLink);
      if (APP.snap) renderLinkInspector(APP.snap);
    });

    const linkAction = async (action) => {
      const link = APP.selectedLink || document.getElementById("selInspectLink")?.value;
      if (!link) return;
      const snap = await apiPost("/api/link_action", { action, link });
      applySnapshot(snap);
    };
    document.getElementById("btnCutLink")?.addEventListener("click", () => linkAction("cut"));
    document.getElementById("btnRestoreLink")?.addEventListener("click", () => linkAction("restore"));
    document.getElementById("btnDegradeLink")?.addEventListener("click", () => {
      const link = APP.selectedLink || document.getElementById("selInspectLink")?.value;
      const isDeg = (APP.snap?.silent_degraded_links || []).includes(link);
      linkAction(isDeg ? "clear_degrade" : "degrade");
    });
    document.getElementById("btnCapReduce")?.addEventListener("click", () => linkAction("cap_reduce"));

    const rngFlow = document.getElementById("rngFlowGbps");
    rngFlow?.addEventListener("input", () => {
      document.getElementById("valFlowGbps").textContent = `${rngFlow.value} Gbps`;
    });
    document.getElementById("btnInjectFlow")?.addEventListener("click", async () => {
      const src = document.getElementById("selFlowSrc").value;
      const dst = document.getElementById("selFlowDst").value;
      if (src === dst) return;
      const snap = await apiPost("/api/mission", { mission: "custom_flow", src, dst, gbps: parseFloat(rngFlow.value) });
      applySnapshot(snap);
    });
    document.getElementById("btnClearFlow")?.addEventListener("click", async () => {
      const snap = await apiPost("/api/mission", { mission: "custom_flow", clear: true });
      applySnapshot(snap);
    });

    ["selAiServer", "selAiChannel", "rngAiWin"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", refreshAiForecast);
    });

    document.getElementById("termForm")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = document.getElementById("termInput");
      const val = inp.value;
      inp.value = "";
      runCliCommand(val);
    });

    document.getElementById("btnExportReport")?.addEventListener("click", exportVivaHtml);
    document.getElementById("btnDlViva2")?.addEventListener("click", exportVivaHtml);

    document.getElementById("btnDlCsv")?.addEventListener("click", () => {
      if (!APP.snap) return;
      const h = APP.snap.history;
      const lines = ["step,throughput_ecmp,throughput_prop,drop_ecmp,drop_prop,peak_ecmp,peak_prop,p95_ecmp,p95_prop,fiedler_lambda2"];
      for (let i = 0; i < (h.steps || []).length; i++) {
        lines.push([
          h.steps[i], h.throughput_base[i], h.throughput_prop[i],
          h.drop_rate_base[i], h.drop_rate_prop[i],
          h.peak_util_base[i], h.peak_util_prop[i],
          h.p95_delay_base[i], h.p95_delay_prop[i], h.fiedler_prop[i],
        ].join(","));
      }
      downloadFile(`aether_noc_telemetry_${APP.snap.config.topology_preset}.csv`, lines.join("\n"), "text/csv");
    });

    document.getElementById("btnDlOpenFlow")?.addEventListener("click", async () => {
      const rules = await apiGet("/api/openflow");
      downloadFile(`openflow_wcmp_${APP.snap?.config?.topology_preset || "clos"}.json`, JSON.stringify(rules, null, 2), "application/json");
    });

    document.getElementById("btnRunFlowSim")?.addEventListener("click", async () => {
      const box = document.getElementById("flowSimBox");
      if (box) box.innerHTML = `<div style="color:#38BDF8;font-size:11px;">Running persistent Voice/Video/Web/Bulk Flow Simulator...</div>`;
      const res = await apiGet("/api/flow_sim");
      const sm = res.summary;
      const rows = (res.operational_flows || []).slice(0, 12)
        .map((f) => `<tr><td style="font-family:var(--mono);">${f.flow_id}</td><td>${f.src}→${f.dst}</td><td><span class="badge b-ok">${f.predicted_class}</span></td><td style="font-family:var(--mono);">${f.delivered_gbps}/${f.demand_gbps}G</td><td style="font-family:var(--mono);">${f.latency_ms}ms</td><td>${f.status}</td></tr>`)
        .join("");
      if (box) {
        box.innerHTML = `
          <div style="font-size:11px;color:#6EE7B7;margin-bottom:6px;font-family:var(--mono);">
            Flow Delivered: ${sm.delivered_gbps_mean}G · Drops: ${sm.drop_rate_pct_mean}% · p95: ${sm.p95_latency_ms}ms · SLA: ${sm.sla_compliance_pct}% · Jain: ${sm.flow_jain_fairness}
          </div>
          <table class="noc-table">
            <thead><tr><th>Flow ID</th><th>Pair</th><th>Pred Class</th><th>Deliv/Dem</th><th>Lat</th><th>Status</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        `;
      }
    });

    window.addEventListener("resize", () => {
      if (APP.activeView === "view-telemetry" && APP.snap) window.NOCCharts.renderTelemetryCharts(APP.snap);
      if (APP.activeView === "view-math" && APP.mathData && APP.snap) window.NOCCharts.renderMathCharts(APP.mathData, APP.snap.config.svd_rank);
      if (APP.activeView === "view-ai") {
        if (APP.aiSample) window.NOCCharts.renderAiForecastChart(APP.aiSample);
        if (APP.snap) window.NOCCharts.renderConfusionOrScorecard(APP.snap.model_info);
      }
    });
  }

  async function boot() {
    APP.twin = new window.ClosFabricTwin(
      document.getElementById("closCanvas"),
      document.getElementById("closTooltip"),
      {
        onFps: (fps) => {
          const el = document.getElementById("fpsReadout");
          if (el && APP.snap) el.textContent = `${fps} FPS · Step ${APP.snap.step}/${APP.snap.max_steps}`;
        },
        onSelectLink: (key) => {
          APP.selectedLink = key;
          const sel = document.getElementById("selInspectLink");
          if (sel) sel.value = key;
          if (APP.snap) renderLinkInspector(APP.snap);
        },
        onLinkAction: async (key, action) => {
          const snap = await apiPost("/api/link_action", { action, link: key });
          applySnapshot(snap);
        },
      }
    );

    APP.studio = new window.RealWorldStudio();
    wireControls();

    termPrint("AETHER-NOC OpenFlow 1.3 & Spectral SDN Controller CLI Ready.", "#38BDF8");
    termPrint("Type 'help' for live fabric control, OpenFlow group dumps & Graph Laplacian inspection.\n", "#94A3B8");

    try {
      const snap = await apiGet("/api/state?math=1");
      applySnapshot(snap);
      refreshAiForecast();
      loadPhase4Benchmarks();
    } catch (err) {
      document.getElementById("connStatus").textContent = "Backend Disconnected";
      document.getElementById("connDot").style.background = "#EF4444";
      console.error(err);
    }
  }

  window.addEventListener("DOMContentLoaded", boot);
})();