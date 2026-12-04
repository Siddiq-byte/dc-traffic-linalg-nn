import json


def build_simulation_html(payload: dict) -> str:
    """
    Render a light-theme, dual-pane or single-pane engineering HTML5 Canvas
    hybrid network topology schematic driven strictly by Python simulation state.
    Supports Side-by-Side ECMP vs. Proposed comparison, custom OD flow path
    tracing, reroute path highlighting, and congestion drop sparks.
    """
    data_json = json.dumps(payload)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    user-select: none;
  }
  body {
    background: #F8FAFC;
    color: #0F172A;
    overflow: hidden;
  }
  .schematic-shell {
    width: 100%;
    height: 532px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
  }
  .schem-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 14px;
    background: #F1F5F9;
    border-bottom: 1px solid #CBD5E1;
    font-size: 12px;
    flex-wrap: wrap;
    gap: 8px;
  }
  .schem-title {
    font-weight: 700;
    color: #0F172A;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .status-pill {
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    border: 1px solid;
  }
  .st-normal { background: #DCFCE7; color: #15803D; border-color: #86EFAC; }
  .st-warn { background: #FEF3C7; color: #B45309; border-color: #FCD34D; }
  .st-crit { background: #FEE2E2; color: #DC2626; border-color: #FCA5A5; }
  .st-reroute { background: #DBEAFE; color: #1D4ED8; border-color: #93C5FD; }
  .schem-meta {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 11px;
    color: #334155;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .panes-row {
    flex: 1;
    min-height: 0;
    display: flex;
    width: 100%;
    background: #FFFFFF;
  }
  .pane-box {
    position: relative;
    flex: 1;
    min-width: 0;
    height: 100%;
    border-right: 1px solid #CBD5E1;
  }
  .pane-box:last-child { border-right: none; }
  .pane-box.hidden { display: none; }
  .pane-hdr {
    position: absolute;
    top: 8px;
    left: 10px;
    right: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    z-index: 4;
  }
  .pane-tag {
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 700;
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid #CBD5E1;
    color: #0F172A;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  }
  .pane-tag.base { border-color: #FCA5A5; color: #B91C1C; background: #FEF2F2; }
  .pane-tag.prop { border-color: #86EFAC; color: #15803D; background: #F0FDF4; }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .wcmp-strip {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 5px 14px;
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    font-size: 11px;
    color: #334155;
    font-weight: 600;
  }
  .wcmp-bar {
    flex: 1;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
  }
  .legend-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 14px;
    background: #F1F5F9;
    border-top: 1px solid #E2E8F0;
    font-size: 10.5px;
    color: #475569;
    flex-wrap: wrap;
    gap: 8px;
  }
  .leg-group {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-weight: 600;
  }
  .leg-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
  }
  .hover-tip {
    position: absolute;
    pointer-events: none;
    background: #0F172A;
    color: #F8FAFC;
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 11px;
    line-height: 1.4;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.25);
    display: none;
    z-index: 10;
    white-space: nowrap;
  }
</style>
</head>
<body>
<div class="schematic-shell">
  <div class="schem-hdr">
    <div class="schem-title">
      <span>Hybrid Clos Network Topology</span>
      <span class="status-pill st-normal" id="hdrStatus">READY</span>
      <span class="status-pill st-reroute" id="hdrReroute" style="display:none;">ADAPTIVE REROUTE</span>
      <span class="status-pill st-warn" id="hdrSurge" style="display:none;">TRAFFIC SURGE</span>
      <span class="status-pill st-reroute" id="hdrFlow" style="display:none;">FLOW TRACE</span>
    </div>
    <div class="schem-meta">
      <span id="hdrTp">Throughput: -- Gbps</span>
      <span>|</span>
      <span id="hdrDrop">Drops: --%</span>
      <span>|</span>
      <span id="hdrLambda">λ₂: --</span>
      <span>|</span>
      <span id="hdrPeak">Peak Util: --%</span>
    </div>
  </div>

  <div class="panes-row">
    <div class="pane-box" id="paneLeft">
      <div class="pane-hdr">
        <span class="pane-tag base" id="badgeLeft">BASELINE: ECMP (Static Hash)</span>
        <span class="pane-tag" id="statLeft">--</span>
      </div>
      <canvas id="cvsLeft"></canvas>
      <div class="hover-tip" id="tipLeft"></div>
    </div>
    <div class="pane-box" id="paneRight">
      <div class="pane-hdr">
        <span class="pane-tag prop" id="badgeRight">PROPOSED: Predictive + Spectral (WCMP)</span>
        <span class="pane-tag" id="statRight">--</span>
      </div>
      <canvas id="cvsRight"></canvas>
      <div class="hover-tip" id="tipRight"></div>
    </div>
  </div>

  <div class="wcmp-strip">
    <span>Proposed Spine WCMP Split:</span>
    <div class="wcmp-bar" id="wcmpBar"></div>
    <span id="wcmpText" style="font-family:monospace;">--</span>
  </div>
  <div class="legend-bar">
    <div class="leg-group">
      <span class="leg-item"><span class="leg-dot" style="background:#15803D;"></span>Healthy (&lt;55%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#0284C7;"></span>Active Flow (55–75%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#1D4ED8;"></span>Rerouted / Traced Flow</span>
      <span class="leg-item"><span class="leg-dot" style="background:#D97706;"></span>Warning (75–90%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#DC2626;"></span>Critical / Drops / Failed</span>
    </div>
    <div>Ribbon thickness, chevrons &amp; drop sparks reflect live Python routing</div>
  </div>
</div>

<script>
const P = __PAYLOAD_JSON__;
const COMPARE = Boolean(P.compare_mode);
const NODES = {};
const CABLES = P.topo_cables || [];
const FAILED = new Set(P.failed_links || []);
const SPINE_SHARES = P.spine_shares || {};
const FLOW_TRACE = P.flow_trace || null;
const SEL_LINK = P.selected_link || null;
const SEL_NODE = P.selected_node || null;

const torsWithFailedUplink = new Set();
FAILED.forEach(k => {
  const [a, b] = k.split("|");
  if (a.startsWith("TOR-") && b.startsWith("SPN-")) torsWithFailedUplink.add(a);
  if (b.startsWith("TOR-") && a.startsWith("SPN-")) torsWithFailedUplink.add(b);
});

const hosts = (P.topo_nodes || []).filter(n => n.role === "host");
const leaves = (P.topo_nodes || []).filter(n => n.role === "leaf");
const spines = (P.topo_nodes || []).filter(n => n.role === "spine");

hosts.forEach((n, i) => {
  const y = 52 + (i / Math.max(hosts.length - 1, 1)) * 300;
  NODES[n.id] = { id: n.id, role: "host", x: 96, y, w: hosts.length > 12 ? 54 : 72, h: hosts.length > 12 ? 13 : 26 };
});
leaves.forEach((n, j) => {
  const y = 70 + (j / Math.max(leaves.length - 1, 1)) * 264;
  NODES[n.id] = { id: n.id, role: "leaf", x: 350, y, w: 108, h: leaves.length > 4 ? 25 : 42 };
});
spines.forEach((n, s) => {
  const y = 100 + (s / Math.max(spines.length - 1, 1)) * 204;
  NODES[n.id] = { id: n.id, role: "spine", x: 640, y, w: 118, h: spines.length > 2 ? 46 : 88 };
});

// Header pills
const hdrStatus = document.getElementById("hdrStatus");
const sev = P.severity || "Ready";
hdrStatus.textContent = sev.toUpperCase() + (P.step !== undefined ? ` · t=${P.step}` : "");
hdrStatus.className = "status-pill " + (sev === "Critical" ? "st-crit" : (sev === "Warning" || sev === "Congested" ? "st-warn" : "st-normal"));

if (torsWithFailedUplink.size > 0) {
  const hr = document.getElementById("hdrReroute");
  hr.style.display = "inline-block";
  hr.textContent = `REROUTED (${Array.from(torsWithFailedUplink).join(", ")})`;
}
if (P.spike_active || P.incast_tor || (P.intensity && P.intensity > 1.05)) {
  const hs = document.getElementById("hdrSurge");
  hs.style.display = "inline-block";
  const tags = [];
  if (P.intensity && P.intensity > 1.05) tags.push(`${P.intensity.toFixed(1)}×`);
  if (P.spike_active) tags.push("SPIKE");
  if (P.incast_tor) tags.push(`INCAST:${P.incast_tor}`);
  hs.textContent = `SURGE (${tags.join(" · ")})`;
}
if (FLOW_TRACE) {
  const hf = document.getElementById("hdrFlow");
  hf.style.display = "inline-block";
  hf.textContent = `TRACE: ${FLOW_TRACE.src} → ${FLOW_TRACE.dst} (${FLOW_TRACE.gbps.toFixed(0)}G)`;
}

document.getElementById("hdrTp").textContent = `Throughput: ${P.throughput_gbps !== undefined ? P.throughput_gbps.toFixed(1) + " Gbps" : "--"}`;
document.getElementById("hdrDrop").textContent = `Drops: ${P.drop_rate_pct !== undefined ? P.drop_rate_pct.toFixed(2) + "%" : "--"}`;
document.getElementById("hdrLambda").textContent = `λ₂: ${P.fiedler !== undefined ? P.fiedler.toFixed(4) : "--"}`;
document.getElementById("hdrPeak").textContent = `Peak Util: ${P.peak_util !== undefined ? P.peak_util.toFixed(1) + "%" : "--"}`;

// WCMP Split Bar
const wcmpBar = document.getElementById("wcmpBar");
const wcmpText = document.getElementById("wcmpText");
const spnColors = ["#1D4ED8", "#15803D", "#0284C7", "#D97706"];
const spnKeys = Object.keys(SPINE_SHARES).sort();
if (spnKeys.length > 0) {
  wcmpBar.innerHTML = spnKeys.map((k, i) => `<div style="width:${SPINE_SHARES[k]}%;background:${spnColors[i % spnColors.length]};height:100%;"></div>`).join("");
  wcmpText.textContent = spnKeys.map(k => `${k}: ${SPINE_SHARES[k].toFixed(1)}%`).join(" | ");
}

// Pane setup
const paneLeft = document.getElementById("paneLeft");
const paneRight = document.getElementById("paneRight");
const cvsLeft = document.getElementById("cvsLeft");
const cvsRight = document.getElementById("cvsRight");

if (!COMPARE) {
  paneLeft.classList.add("hidden");
  document.getElementById("statRight").textContent = `Peak ${P.peak_util.toFixed(1)}% | Drops ${P.drop_rate_pct.toFixed(2)}%`;
} else {
  document.getElementById("statLeft").textContent = `Peak ${(P.peak_util_base || 0).toFixed(1)}% | Drops ${(P.drop_rate_base || 0).toFixed(2)}%`;
  document.getElementById("statRight").textContent = `Peak ${P.peak_util.toFixed(1)}% | Drops ${P.drop_rate_pct.toFixed(2)}%`;
}

function resizePane(cvs, box) {
  if (box.classList.contains("hidden")) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const r = box.getBoundingClientRect();
  cvs.width = Math.max(300, Math.floor(r.width * dpr));
  cvs.height = Math.max(220, Math.floor(r.height * dpr));
}
function resizeAll() {
  resizePane(cvsLeft, paneLeft);
  resizePane(cvsRight, paneRight);
}
window.addEventListener("resize", resizeAll);
resizeAll();

function pathToEdgeSet(pathArr) {
  const s = new Set();
  if (!pathArr || pathArr.length < 2) return s;
  for (let i = 0; i < pathArr.length - 1; i++) {
    s.add(`${pathArr[i]}|${pathArr[i + 1]}`);
    s.add(`${pathArr[i + 1]}|${pathArr[i]}`);
  }
  return s;
}
const ECMP_TRACE_EDGES = FLOW_TRACE ? pathToEdgeSet(FLOW_TRACE.ecmp_path) : new Set();
const PROP_TRACE_EDGES = FLOW_TRACE ? pathToEdgeSet(FLOW_TRACE.prop_path) : new Set();

function linkColor(u, isCut, highlightBlue) {
  if (isCut) return "#DC2626";
  if (u >= 0.90) return "#DC2626";
  if (u >= 0.75) return "#D97706";
  if (highlightBlue) return "#1D4ED8";
  if (u >= 0.55) return "#0284C7";
  return "#15803D";
}

function bezPt(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
  const m = 1 - t;
  return {
    x: m*m*m*x0 + 3*m*m*t*cx1 + 3*m*t*t*cx2 + t*t*t*x1,
    y: m*m*m*y0 + 3*m*m*t*cy1 + 3*m*t*t*cy2 + t*t*t*y1,
  };
}

function buildParticles(utilMap, isProp) {
  const pts = [];
  const traceSet = isProp ? PROP_TRACE_EDGES : ECMP_TRACE_EDGES;
  CABLES.forEach((c, idx) => {
    const u = utilMap[c.key] || 0;
    const isTraced = traceSet.has(c.key);
    const isReroute = isProp && c.tier === "leaf-spine" && !FAILED.has(c.key) && torsWithFailedUplink.has(c.from);
    if (!FAILED.has(c.key) && (u > 0.02 || isTraced)) {
      const count = isTraced ? 5 : (isReroute ? 4 : (u > 0.60 ? 3 : 2));
      const spd = 0.28 + Math.min(u, 1.4) * 0.45 + (isTraced ? 0.15 : 0);
      for (let k = 0; k < count; k++) {
        pts.push({ c, phase: (idx * 0.17 + k / count) % 1.0, speed: spd, highlight: isReroute || isTraced, traced: isTraced });
      }
    }
  });
  return pts;
}

const PARTICLES_LEFT = buildParticles(P.cable_util_base || {}, false);
const PARTICLES_RIGHT = buildParticles(P.cable_util || {}, true);

// Drop sparks for overloaded links (>= 95%)
const DROP_SPARKS = Array.from({ length: 36 }, (_, i) => ({
  seed: i * 1.73, phase: (i * 0.11) % 1.0, speed: 0.7 + (i % 4) * 0.2
}));

function drawPane(cvs, utilMap, gbpsMap, particles, isProp, dt) {
  const ctx = cvs.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = cvs.width / dpr, H = cvs.height / dpr;
  const sx = W / 760, sy = H / 380;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx < W; gx += 36) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 0; gy < H; gy += 36) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  ctx.fillStyle = "#64748B";
  ctx.font = "700 9.5px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("HOSTS", 96 * sx, 36);
  ctx.fillText("LEAF / ToR", 350 * sx, 36);
  ctx.fillText("SPINE", 640 * sx, 36);

  const nodeLoad = {};
  Object.keys(NODES).forEach(k => nodeLoad[k] = 0.0);
  const traceSet = isProp ? PROP_TRACE_EDGES : ECMP_TRACE_EDGES;
  const overloadedMids = [];

  for (const c of CABLES) {
    const a = NODES[c.from], b = NODES[c.to];
    if (!a || !b) continue;
    const isCut = FAILED.has(c.key);
    const isTraced = traceSet.has(c.key);
    const isReroute = isProp && c.tier === "leaf-spine" && !isCut && torsWithFailedUplink.has(c.from);
    const u = isCut ? 0.0 : (utilMap[c.key] || 0.0);
    nodeLoad[c.from] = Math.max(nodeLoad[c.from], u);
    nodeLoad[c.to] = Math.max(nodeLoad[c.to], u);

    const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy;
    const x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;
    const col = linkColor(u, isCut, isReroute || isTraced);
    const isSelected = SEL_LINK === c.key;

    const bwWidth = isCut ? 2.2 : Math.min(6.0, 1.5 + u * 3.8 + (isReroute || isTraced ? 1.6 : 0));

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1);
    ctx.strokeStyle = col;
    ctx.lineWidth = isSelected ? bwWidth + 1.5 : bwWidth;
    ctx.globalAlpha = isCut ? 0.85 : (isTraced || isReroute ? 0.95 : (u > 0.02 ? 0.72 : 0.25));
    if (isCut) ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();

    const mid = bezPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, 0.5);
    if (!isCut && u >= 0.95) overloadedMids.push(mid);

    if (c.tier === "leaf-spine" && Object.keys(NODES).length <= 20) {
      if (isCut) {
        ctx.fillStyle = "#FEE2E2"; ctx.strokeStyle = "#DC2626"; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(mid.x, mid.y, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#DC2626"; ctx.font = "800 9.5px Inter, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("✕", mid.x, mid.y + 0.5);
      } else if (u >= 0.04 || isReroute || isTraced) {
        const lbl = isTraced ? `FLOW ${Math.round(u * 100)}%` : (isReroute ? `REROUTE ${Math.round(u * 100)}%` : `${Math.round(u * 100)}%`);
        const bw = (isTraced || isReroute) ? 62 : 28;
        ctx.fillStyle = (isTraced || isReroute) ? "#DBEAFE" : "#FFFFFF";
        ctx.strokeStyle = (isTraced || isReroute) ? "#1D4ED8" : "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.fillRect(mid.x - bw / 2, mid.y - 7, bw, 14);
        ctx.strokeRect(mid.x - bw / 2, mid.y - 7, bw, 14);
        ctx.fillStyle = col;
        ctx.font = "700 8px JetBrains Mono, monospace";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(lbl, mid.x, mid.y);
      }
    }
  }

  for (const p of particles) {
    p.phase = (p.phase + dt * p.speed) % 1.0;
    const c = p.c;
    const a = NODES[c.from], b = NODES[c.to];
    if (!a || !b) continue;
    const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy, x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;
    const pt = bezPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, p.phase);
    const u = utilMap[c.key] || 0;
    ctx.fillStyle = linkColor(u, false, p.highlight);
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, p.traced ? 4.2 : (p.highlight ? 3.6 : (u > 0.65 ? 3.3 : 2.5)), 0, Math.PI * 2);
    ctx.fill();
  }

  // Drop sparks when any link >= 95%
  if (overloadedMids.length > 0) {
    DROP_SPARKS.forEach((sp, i) => {
      sp.phase = (sp.phase + dt * sp.speed) % 1.0;
      const m = overloadedMids[i % overloadedMids.length];
      const ang = (sp.seed % 6.28);
      const sxp = m.x + Math.cos(ang) * sp.phase * 18;
      const syp = m.y + Math.sin(ang) * sp.phase * 14 + sp.phase * sp.phase * 12;
      ctx.fillStyle = `rgba(220, 38, 38, ${1.0 - sp.phase})`;
      ctx.beginPath(); ctx.arc(sxp, syp, 2.2, 0, Math.PI * 2); ctx.fill();
    });
  }

  let topSpine = null, topShare = -1;
  Object.entries(SPINE_SHARES).forEach(([s, sh]) => { if (sh > topShare) { topShare = sh; topSpine = s; } });

  const compact = Object.keys(NODES).length > 20;
  for (const n of Object.values(NODES)) {
    const cx = n.x * sx, cy = n.y * sy, nw = n.w * sx, nh = n.h * sy;
    const u = nodeLoad[n.id] || 0.0;
    const borderCol = SEL_NODE === n.id ? "#1D4ED8" : (u >= 0.90 ? "#DC2626" : (u >= 0.75 ? "#D97706" : "#334155"));

    ctx.save();
    ctx.shadowColor = "rgba(15, 23, 42, 0.08)";
    ctx.shadowBlur = 5;
    ctx.shadowOffsetY = 2;
    ctx.fillStyle = SEL_NODE === n.id ? "#EFF6FF" : "#F8FAFC";
    ctx.beginPath(); ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6); ctx.fill();
    ctx.restore();

    ctx.strokeStyle = borderCol;
    ctx.lineWidth = SEL_NODE === n.id ? 2.2 : 1.4;
    ctx.beginPath(); ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6); ctx.stroke();

    if ((n.role === "leaf" || n.role === "spine") && !compact) {
      const barW = nw - 14, barH = 4, bx = cx - barW / 2, by = cy + nh / 2 - 7;
      ctx.fillStyle = "#E2E8F0"; ctx.fillRect(bx, by, barW, barH);
      ctx.fillStyle = linkColor(u, false, false);
      ctx.fillRect(bx, by, Math.min(1.0, u) * barW, barH);
    }

    ctx.fillStyle = "#0F172A";
    ctx.font = compact ? "700 8px Inter, sans-serif" : "700 9.5px Inter, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    if (n.role === "host") {
      ctx.fillText(n.id, cx, cy);
    } else if (n.role === "leaf") {
      ctx.fillText(`${n.id} (${Math.round(u * 100)}%)`, cx, cy - 3);
    } else {
      const sh = SPINE_SHARES[n.id];
      ctx.fillText(n.id, cx, cy - 11);
      ctx.fillStyle = u >= 0.75 ? borderCol : "#1D4ED8";
      ctx.font = "700 9px JetBrains Mono, monospace";
      ctx.fillText(isProp && sh !== undefined ? `WCMP ${sh.toFixed(0)}%` : `${Math.round(u * 100)}%`, cx, cy + 4);
      if (isProp && n.id === topSpine && topShare > 0) {
        ctx.fillStyle = "#15803D"; ctx.font = "800 11px Inter, sans-serif";
        ctx.fillText("★", cx + nw / 2 - 11, cy - nh / 2 + 11);
      }
    }
  }
  ctx.restore();
}

let lastT = performance.now();
function loop(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
  lastT = now;
  if (COMPARE) drawPane(cvsLeft, P.cable_util_base || {}, P.cable_gbps_base || {}, PARTICLES_LEFT, false, dt);
  drawPane(cvsRight, P.cable_util || {}, P.cable_gbps || {}, PARTICLES_RIGHT, true, dt);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    return html.replace("__PAYLOAD_JSON__", data_json)
