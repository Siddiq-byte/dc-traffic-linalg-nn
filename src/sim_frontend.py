import json


def build_simulation_html(payload: dict) -> str:
    """
    Render an enterprise dark-mode 60 FPS Hyperscale NOC Digital Twin HTML5 Canvas.
    Supports Pod-8H, Pod-16H (16H / 8L / 4S), and Cluster-32H with rack-aligned
    geometry, glowing comet-tail packet telemetry, interactive hover tooltips on
    every switch/host/fiber cable, gray-failure pulsing, drop sparks, and HUD controls.
    """
    data_json = json.dumps(payload)
    left_pane_class = "pane-box" if payload.get("compare_mode", True) else "pane-box hidden"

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
    background: #060B16;
    color: #E2E8F0;
    overflow: hidden;
  }
  .noc-shell {
    width: 100%;
    height: 626px;
    background: linear-gradient(180deg, #0B1221 0%, #070D19 100%);
    border: 1px solid #1E293B;
    border-radius: 14px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 12px 36px rgba(2, 6, 23, 0.65), inset 0 1px 0 rgba(148, 163, 184, 0.1);
  }
  .noc-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    background: rgba(15, 23, 42, 0.92);
    border-bottom: 1px solid #1E293B;
    font-size: 12px;
    flex-wrap: wrap;
    gap: 8px;
  }
  .noc-title {
    font-weight: 700;
    color: #F8FAFC;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    letter-spacing: 0.01em;
  }
  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 10px #10B981;
    display: inline-block;
    animation: pulseDot 1.8s infinite;
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.85); }
  }
  .pill {
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    border: 1px solid;
  }
  .st-normal { background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(52, 211, 153, 0.4); }
  .st-warn { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border-color: rgba(251, 191, 36, 0.45); }
  .st-crit { background: rgba(239, 68, 68, 0.18); color: #F87171; border-color: rgba(248, 113, 113, 0.5); }
  .st-reroute { background: rgba(56, 189, 248, 0.15); color: #38BDF8; border-color: rgba(56, 189, 248, 0.45); }
  .st-topo { background: rgba(99, 102, 241, 0.16); color: #A5B4FC; border-color: rgba(129, 140, 248, 0.4); }

  .noc-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .noc-meta {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 11px;
    color: #CBD5E1;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .meta-val { color: #38BDF8; font-family: 'JetBrains Mono', 'Consolas', monospace; }
  .hud-btn {
    background: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .hud-btn:hover { background: #334155; border-color: #38BDF8; color: #FFFFFF; }
  .hud-btn.active { background: rgba(56, 189, 248, 0.2); border-color: #38BDF8; color: #7DD3FC; }

  .panes-row {
    flex: 1;
    min-height: 0;
    display: flex;
    width: 100%;
    background: radial-gradient(circle at 50% 45%, #0F1A30 0%, #070D19 72%);
  }
  .pane-box {
    position: relative;
    flex: 1;
    min-width: 0;
    height: 100%;
    border-right: 1px solid #1E293B;
  }
  .pane-box:last-child { border-right: none; }
  .pane-box.hidden { display: none; }
  .pane-hdr {
    position: absolute;
    top: 9px;
    left: 11px;
    right: 11px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    z-index: 4;
    gap: 8px;
  }
  .pane-tag {
    padding: 4px 10px;
    border-radius: 7px;
    font-size: 10.5px;
    font-weight: 700;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid #334155;
    color: #E2E8F0;
    backdrop-filter: blur(6px);
    font-variant-numeric: tabular-nums;
  }
  .pane-tag.base { border-color: rgba(248, 113, 113, 0.5); color: #FCA5A5; background: rgba(69, 10, 10, 0.65); }
  .pane-tag.prop { border-color: rgba(52, 211, 153, 0.5); color: #6EE7B7; background: rgba(6, 78, 59, 0.55); }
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
    padding: 6px 14px;
    background: #0B1324;
    border-top: 1px solid #1E293B;
    font-size: 11px;
    color: #CBD5E1;
    font-weight: 600;
  }
  .wcmp-bar {
    flex: 1;
    height: 9px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.6);
  }
  .legend-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 14px;
    background: #080E1C;
    border-top: 1px solid #1E293B;
    font-size: 10.5px;
    color: #94A3B8;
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
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .hover-tip {
    position: absolute;
    pointer-events: none;
    background: rgba(9, 14, 28, 0.96);
    color: #F8FAFC;
    border: 1px solid #38BDF8;
    padding: 8px 11px;
    border-radius: 8px;
    font-size: 11px;
    line-height: 1.48;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.8), 0 0 12px rgba(56, 189, 248, 0.2);
    display: none;
    z-index: 20;
    white-space: nowrap;
  }
  .tip-title {
    font-weight: 700;
    color: #38BDF8;
    margin-bottom: 3px;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 3px;
  }
  .tip-k { color: #94A3B8; }
  .tip-v { color: #F8FAFC; font-family: 'JetBrains Mono', 'Consolas', monospace; font-weight: 600; }
</style>
</head>
<body>
<div class="noc-shell">
  <div class="noc-hdr">
    <div class="noc-title">
      <span class="live-dot" id="liveDot"></span>
      <span>Hyperscale Clos Digital Twin</span>
      <span class="pill st-topo" id="hdrTopo">--</span>
      <span class="pill st-normal" id="hdrStatus">READY</span>
      <span class="pill st-reroute" id="hdrReroute" style="display:none;">ADAPTIVE REROUTE</span>
      <span class="pill st-warn" id="hdrGray" style="display:none;">GRAY FAILURE</span>
      <span class="pill st-warn" id="hdrSurge" style="display:none;">SURGE</span>
      <span class="pill st-reroute" id="hdrFlow" style="display:none;">FLOW TRACE</span>
    </div>
    <div class="noc-right">
      <div class="noc-meta">
        <span>Thru <span class="meta-val" id="hdrTp">--</span></span>
        <span>·</span>
        <span>Drops <span class="meta-val" id="hdrDrop">--</span></span>
        <span>·</span>
        <span>λ₂ <span class="meta-val" id="hdrLambda">--</span></span>
        <span>·</span>
        <span>Peak <span class="meta-val" id="hdrPeak">--</span></span>
      </div>
      <button class="hud-btn active" id="btnLabels" title="Toggle link % badges">Labels: Smart</button>
      <button class="hud-btn" id="btnPause" title="Pause or resume packet motion">Pause</button>
    </div>
  </div>

  <div class="panes-row">
    <div class="__LEFT_PANE_CLASS__" id="paneLeft">
      <div class="pane-hdr">
        <span class="pane-tag base">BASELINE · Static Hash ECMP</span>
        <span class="pane-tag" id="statLeft">--</span>
      </div>
      <canvas id="cvsLeft"></canvas>
      <div class="hover-tip" id="tipLeft"></div>
    </div>
    <div class="pane-box" id="paneRight">
      <div class="pane-hdr">
        <span class="pane-tag prop">PROPOSED · Predictive AI + Spectral WCMP</span>
        <span class="pane-tag" id="statRight">--</span>
      </div>
      <canvas id="cvsRight"></canvas>
      <div class="hover-tip" id="tipRight"></div>
    </div>
  </div>

  <div class="wcmp-strip">
    <span>Live Spine WCMP Split:</span>
    <div class="wcmp-bar" id="wcmpBar"></div>
    <span id="wcmpText" style="font-family:'JetBrains Mono',monospace;color:#7DD3FC;">--</span>
  </div>

  <div class="legend-bar">
    <div class="leg-group">
      <span class="leg-item"><span class="leg-dot" style="background:#10B981;box-shadow:0 0 6px #10B981;"></span>Healthy (&lt;55%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#38BDF8;box-shadow:0 0 6px #38BDF8;"></span>Active (55–75%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#818CF8;box-shadow:0 0 6px #818CF8;"></span>Rerouted / Traced</span>
      <span class="leg-item"><span class="leg-dot" style="background:#F59E0B;box-shadow:0 0 6px #F59E0B;"></span>Warning / Gray Failure</span>
      <span class="leg-item"><span class="leg-dot" style="background:#EF4444;box-shadow:0 0 6px #EF4444;"></span>Critical / Drops / Cut</span>
    </div>
    <div>Hover any server, switch, or fiber link for live telemetry</div>
  </div>
</div>

<script>
const P = __PAYLOAD_JSON__;
const COMPARE = Boolean(P.compare_mode);
const NODES = {};
const CABLES = P.topo_cables || [];
const FAILED = new Set(P.failed_links || []);
const SUSPECTED = new Set(P.suspected_degraded || []);
const SPINE_SHARES = P.spine_shares || {};
const FLOW_TRACE = P.flow_trace || null;
const SEL_LINK = P.selected_link || null;
const SEL_NODE = P.selected_node || null;

let labelMode = "smart";
let isPaused = false;

const torsWithFailedUplink = new Set();
FAILED.forEach(k => {
  const [a, b] = k.split("|");
  if (a.startsWith("TOR-") && b.startsWith("SPN-")) torsWithFailedUplink.add(a);
  if (b.startsWith("TOR-") && a.startsWith("SPN-")) torsWithFailedUplink.add(b);
});
SUSPECTED.forEach(k => {
  const [a, b] = k.split("|");
  if (a.startsWith("TOR-") && b.startsWith("SPN-")) torsWithFailedUplink.add(a);
  if (b.startsWith("TOR-") && a.startsWith("SPN-")) torsWithFailedUplink.add(b);
});

const hosts = (P.topo_nodes || []).filter(n => n.role === "host");
const leaves = (P.topo_nodes || []).filter(n => n.role === "leaf");
const spines = (P.topo_nodes || []).filter(n => n.role === "spine");

const VW = 820, VH = 510;
const nH = hosts.length, nL = leaves.length, nS = spines.length;

document.getElementById("hdrTopo").textContent = `${nH}H · ${nL}L · ${nS}S`;

const hostYMap = {};
const hostTop = nH > 20 ? 52 : 62;
const hostSpan = nH > 20 ? 434 : 412;
const hostH = nH > 20 ? 11.5 : (nH > 10 ? 21 : 34);
const hostW = nH > 20 ? 58 : (nH > 10 ? 78 : 88);

hosts.forEach((n, i) => {
  const y = hostTop + (i / Math.max(nH - 1, 1)) * hostSpan;
  hostYMap[n.id] = y;
  NODES[n.id] = { id: n.id, role: "host", leaf: n.leaf || null, x: 96, y, w: hostW, h: hostH };
});

const leafH = nL > 6 ? 38 : 50;
const leafW = nL > 6 ? 124 : 132;
leaves.forEach((n, j) => {
  const attached = hosts.filter(h => h.leaf === n.id);
  let y = 78 + (j / Math.max(nL - 1, 1)) * 378;
  if (attached.length > 0) {
    y = attached.reduce((acc, h) => acc + hostYMap[h.id], 0) / attached.length;
  }
  NODES[n.id] = { id: n.id, role: "leaf", x: 372, y, w: leafW, h: leafH };
});

const spineH = nS > 2 ? 74 : 96;
const spineW = 138;
spines.forEach((n, s) => {
  const topS = nS > 2 ? 104 : 152;
  const spanS = nS > 2 ? 326 : 226;
  const y = topS + (s / Math.max(nS - 1, 1)) * spanS;
  NODES[n.id] = { id: n.id, role: "spine", x: 696, y, w: spineW, h: spineH };
});

const hdrStatus = document.getElementById("hdrStatus");
const sev = P.severity || "Ready";
hdrStatus.textContent = sev.toUpperCase() + (P.step !== undefined ? ` · t=${P.step}` : "");
hdrStatus.className = "pill " + (sev === "Critical" ? "st-crit" : (sev === "Warning" || sev === "Congested" ? "st-warn" : "st-normal"));

if (FAILED.size > 0) {
  const hr = document.getElementById("hdrReroute");
  hr.style.display = "inline-block";
  hr.textContent = `FAILOVER · ${FAILED.size} CUT`;
}
if (SUSPECTED.size > 0) {
  const hg = document.getElementById("hdrGray");
  hg.style.display = "inline-block";
  hg.textContent = `GRAY FAILURE (${SUSPECTED.size})`;
}
if (P.spike_active || P.incast_tor || (P.intensity && P.intensity > 1.05)) {
  const hs = document.getElementById("hdrSurge");
  hs.style.display = "inline-block";
  const tags = [];
  if (P.intensity && P.intensity > 1.05) tags.push(`${P.intensity.toFixed(1)}×`);
  if (P.spike_active) tags.push("SPIKE");
  if (P.incast_tor) tags.push(`INCAST:${P.incast_tor}`);
  hs.textContent = `SURGE · ${tags.join(" ")}`;
}
if (FLOW_TRACE) {
  const hf = document.getElementById("hdrFlow");
  hf.style.display = "inline-block";
  hf.textContent = `TRACE ${FLOW_TRACE.src}→${FLOW_TRACE.dst} (${FLOW_TRACE.gbps.toFixed(0)}G)`;
}

document.getElementById("hdrTp").textContent = P.throughput_gbps !== undefined ? `${P.throughput_gbps.toFixed(1)}G` : "--";
document.getElementById("hdrDrop").textContent = P.drop_rate_pct !== undefined ? `${P.drop_rate_pct.toFixed(2)}%` : "--";
document.getElementById("hdrLambda").textContent = P.fiedler !== undefined ? P.fiedler.toFixed(4) : "--";
document.getElementById("hdrPeak").textContent = P.peak_util !== undefined ? `${P.peak_util.toFixed(1)}%` : "--";

const btnLabels = document.getElementById("btnLabels");
btnLabels.addEventListener("click", () => {
  if (labelMode === "smart") { labelMode = "all"; btnLabels.textContent = "Labels: All"; btnLabels.classList.add("active"); }
  else if (labelMode === "all") { labelMode = "off"; btnLabels.textContent = "Labels: Off"; btnLabels.classList.remove("active"); }
  else { labelMode = "smart"; btnLabels.textContent = "Labels: Smart"; btnLabels.classList.add("active"); }
});

const btnPause = document.getElementById("btnPause");
btnPause.addEventListener("click", () => {
  isPaused = !isPaused;
  btnPause.textContent = isPaused ? "Resume" : "Pause";
  btnPause.classList.toggle("active", isPaused);
  document.getElementById("liveDot").style.background = isPaused ? "#F59E0B" : "#10B981";
});

const wcmpBar = document.getElementById("wcmpBar");
const wcmpText = document.getElementById("wcmpText");
const spnColors = ["#38BDF8", "#10B981", "#818CF8", "#F59E0B", "#EC4899", "#2DD4BF", "#A78BFA", "#FB923C"];
const spnKeys = Object.keys(SPINE_SHARES).sort();
if (spnKeys.length > 0) {
  wcmpBar.innerHTML = spnKeys.map((k, i) =>
    `<div style="width:${SPINE_SHARES[k]}%;background:${spnColors[i % spnColors.length]};height:100%;transition:width 0.3s ease;"></div>`
  ).join("");
  wcmpText.textContent = spnKeys.map(k => `${k}: ${SPINE_SHARES[k].toFixed(1)}%`).join("  |  ");
}

const paneLeft = document.getElementById("paneLeft");
const paneRight = document.getElementById("paneRight");
const cvsLeft = document.getElementById("cvsLeft");
const cvsRight = document.getElementById("cvsRight");
const tipLeft = document.getElementById("tipLeft");
const tipRight = document.getElementById("tipRight");

if (!COMPARE) {
  paneLeft.classList.add("hidden");
  document.getElementById("statRight").textContent = `Peak ${(P.peak_util || 0).toFixed(1)}%  ·  Drops ${(P.drop_rate_pct || 0).toFixed(2)}%`;
} else {
  document.getElementById("statLeft").textContent = `Peak ${(P.peak_util_base || 0).toFixed(1)}%  ·  Drops ${(P.drop_rate_base || 0).toFixed(2)}%`;
  document.getElementById("statRight").textContent = `Peak ${(P.peak_util || 0).toFixed(1)}%  ·  Drops ${(P.drop_rate_pct || 0).toFixed(2)}%`;
}

function resizePane(cvs, box) {
  if (box.classList.contains("hidden")) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const r = box.getBoundingClientRect();
  cvs.width = Math.max(320, Math.floor(r.width * dpr));
  cvs.height = Math.max(260, Math.floor(r.height * dpr));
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

function linkColor(u, isCut, isGray, highlightBlue) {
  if (isCut) return "#EF4444";
  if (isGray) return "#F59E0B";
  if (u >= 0.90) return "#EF4444";
  if (u >= 0.75) return "#F59E0B";
  if (highlightBlue) return "#818CF8";
  if (u >= 0.55) return "#38BDF8";
  return "#10B981";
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
  const denseScale = CABLES.length > 36 ? 0.75 : 1.0;
  CABLES.forEach((c, idx) => {
    const u = utilMap[c.key] || 0;
    const isTraced = traceSet.has(c.key);
    const isReroute = isProp && c.tier === "leaf-spine" && !FAILED.has(c.key) && !SUSPECTED.has(c.key) && torsWithFailedUplink.has(c.from);
    if (!FAILED.has(c.key) && (u > 0.02 || isTraced)) {
      const baseCnt = isTraced ? 5 : (isReroute ? 3 : (u > 0.60 ? 3 : 2));
      const count = Math.max(1, Math.round(baseCnt * denseScale));
      const spd = 0.24 + Math.min(u, 1.4) * 0.44 + (isTraced ? 0.16 : 0);
      for (let k = 0; k < count; k++) {
        pts.push({ c, phase: (idx * 0.13 + k / count) % 1.0, speed: spd, highlight: isReroute || isTraced, traced: isTraced });
      }
    }
  });
  return pts;
}

const PARTICLES_LEFT = buildParticles(P.cable_util_base || {}, false);
const PARTICLES_RIGHT = buildParticles(P.cable_util || {}, true);

const DROP_SPARKS = Array.from({ length: 42 }, (_, i) => ({
  seed: i * 1.91, phase: (i * 0.09) % 1.0, speed: 0.75 + (i % 4) * 0.22
}));

const HOVER = { left: { node: null, link: null }, right: { node: null, link: null } };

function attachHover(cvs, tip, utilMap, gbpsMap, isProp, hoverKey) {
  cvs.addEventListener("mousemove", (e) => {
    const rect = cvs.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const sx = rect.width / VW;
    const sy = rect.height / VH;

    let hitNode = null;
    for (const n of Object.values(NODES)) {
      const cx = n.x * sx, cy = n.y * sy, nw = n.w * sx, nh = n.h * sy;
      if (mx >= cx - nw / 2 - 4 && mx <= cx + nw / 2 + 4 && my >= cy - nh / 2 - 4 && my <= cy + nh / 2 + 4) {
        hitNode = n;
        break;
      }
    }

    let hitCable = null;
    if (!hitNode) {
      let bestDist = 10.5;
      for (const c of CABLES) {
        const a = NODES[c.from], b = NODES[c.to];
        if (!a || !b) continue;
        const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy;
        const x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
        const dx = x1 - x0;
        for (let s = 1; s <= 9; s++) {
          const pt = bezPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, s / 10);
          const d = Math.hypot(mx - pt.x, my - pt.y);
          if (d < bestDist) { bestDist = d; hitCable = c; }
        }
      }
    }

    HOVER[hoverKey].node = hitNode ? hitNode.id : null;
    HOVER[hoverKey].link = hitCable ? hitCable.key : null;

    if (hitNode) {
      const conn = CABLES.filter(c => c.from === hitNode.id || c.to === hitNode.id);
      const peakU = Math.max(0, ...conn.map(c => FAILED.has(c.key) ? 0 : (utilMap[c.key] || 0)));
      const totG = conn.reduce((acc, c) => acc + (FAILED.has(c.key) ? 0 : (gbpsMap[c.key] || 0)), 0);
      let extra = "";
      if (hitNode.role === "spine" && isProp && SPINE_SHARES[hitNode.id] !== undefined) {
        extra = `<div><span class="tip-k">WCMP Share: </span><span class="tip-v" style="color:#34D399;">${SPINE_SHARES[hitNode.id].toFixed(1)}%</span></div>`;
      } else if (hitNode.role === "host" && hitNode.leaf) {
        extra = `<div><span class="tip-k">Rack ToR: </span><span class="tip-v">${hitNode.leaf}</span></div>`;
      }
      tip.innerHTML = `
        <div class="tip-title">${hitNode.id} · ${hitNode.role.toUpperCase()}</div>
        <div><span class="tip-k">Peak Port Util: </span><span class="tip-v">${(peakU * 100).toFixed(1)}%</span></div>
        <div><span class="tip-k">Aggregate Flow: </span><span class="tip-v">${totG.toFixed(1)} Gbps</span></div>
        <div><span class="tip-k">Active Links: </span><span class="tip-v">${conn.filter(c => !FAILED.has(c.key)).length} / ${conn.length}</span></div>
        ${extra}
      `;
      tip.style.display = "block";
    } else if (hitCable) {
      const isCut = FAILED.has(hitCable.key);
      const isGray = isProp && SUSPECTED.has(hitCable.key);
      const u = isCut ? 0 : (utilMap[hitCable.key] || 0);
      const g = isCut ? 0 : (gbpsMap[hitCable.key] || 0);
      const statusTxt = isCut ? "PHYSICALLY FAILED" : (isGray ? "SUSPECTED GRAY FAILURE" : (u >= 0.9 ? "CRITICAL / DROPS" : (u >= 0.75 ? "WARNING" : "HEALTHY")));
      const statusCol = isCut || u >= 0.9 ? "#F87171" : (isGray || u >= 0.75 ? "#FBBF24" : "#34D399");
      tip.innerHTML = `
        <div class="tip-title">${hitCable.from} ↔ ${hitCable.to}</div>
        <div><span class="tip-k">Load / Cap: </span><span class="tip-v">${g.toFixed(1)} / ${(hitCable.capacity || 100).toFixed(0)} Gbps</span></div>
        <div><span class="tip-k">Utilisation: </span><span class="tip-v">${(u * 100).toFixed(1)}%</span></div>
        <div><span class="tip-k">Status: </span><span class="tip-v" style="color:${statusCol};">${statusTxt}</span></div>
      `;
      tip.style.display = "block";
    } else {
      tip.style.display = "none";
      return;
    }

    const tw = tip.offsetWidth || 180;
    const th = tip.offsetHeight || 86;
    const lx = Math.min(rect.width - tw - 12, Math.max(10, mx + 14));
    const ly = Math.min(rect.height - th - 12, Math.max(42, my - th / 2));
    tip.style.left = `${lx}px`;
    tip.style.top = `${ly}px`;
  });

  cvs.addEventListener("mouseleave", () => {
    HOVER[hoverKey].node = null;
    HOVER[hoverKey].link = null;
    tip.style.display = "none";
  });
}

attachHover(cvsLeft, tipLeft, P.cable_util_base || {}, P.cable_gbps_base || {}, false, "left");
attachHover(cvsRight, tipRight, P.cable_util || {}, P.cable_gbps || {}, true, "right");

function drawPane(cvs, utilMap, gbpsMap, particles, isProp, hoverKey, dt, timeSec) {
  const ctx = cvs.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = cvs.width / dpr, H = cvs.height / dpr;
  const sx = W / VW, sy = H / VH;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(56, 189, 248, 0.05)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx < W; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 0; gy < H; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  ctx.fillStyle = "#64748B";
  ctx.font = "700 9.5px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`SERVERS (${nH})`, 96 * sx, 42);
  ctx.fillText(`LEAF / ToR (${nL})`, 372 * sx, 42);
  ctx.fillText(`SPINE CORE (${nS})`, 696 * sx, 42);

  const nodeLoad = {};
  Object.keys(NODES).forEach(k => nodeLoad[k] = 0.0);
  const traceSet = isProp ? PROP_TRACE_EDGES : ECMP_TRACE_EDGES;
  const overloadedMids = [];
  const hoveredLink = HOVER[hoverKey].link;
  const hoveredNode = HOVER[hoverKey].node;
  const pulseWave = 0.5 + 0.5 * Math.sin(timeSec * 5.0);

  for (const c of CABLES) {
    const a = NODES[c.from], b = NODES[c.to];
    if (!a || !b) continue;
    const isCut = FAILED.has(c.key);
    const isGray = isProp && SUSPECTED.has(c.key);
    const isTraced = traceSet.has(c.key);
    const isReroute = isProp && c.tier === "leaf-spine" && !isCut && !isGray && torsWithFailedUplink.has(c.from);
    const u = isCut ? 0.0 : (utilMap[c.key] || 0.0);
    nodeLoad[c.from] = Math.max(nodeLoad[c.from], u);
    nodeLoad[c.to] = Math.max(nodeLoad[c.to], u);

    const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy;
    const x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;
    const col = linkColor(u, isCut, isGray, isReroute || isTraced);
    const isSelected = SEL_LINK === c.key || hoveredLink === c.key || (hoveredNode && (c.from === hoveredNode || c.to === hoveredNode));
    const dimOthers = (hoveredLink && hoveredLink !== c.key) || (hoveredNode && c.from !== hoveredNode && c.to !== hoveredNode);

    const baseWidth = c.tier === "host-leaf" ? 1.3 : 1.45;
    const bwWidth = isCut ? 2.2 : Math.min(5.5, baseWidth + u * 3.4 + (isReroute || isTraced ? 1.5 : 0));

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1);
    ctx.strokeStyle = col;
    ctx.lineWidth = isSelected ? bwWidth + 1.8 : bwWidth;
    let alpha = isCut ? 0.85 : (isTraced || isReroute || isGray ? 0.94 : (u > 0.03 ? (CABLES.length > 36 ? 0.48 : 0.68) : 0.16));
    if (isSelected) alpha = 1.0;
    else if (dimOthers) alpha *= 0.22;
    ctx.globalAlpha = alpha;
    if (isCut) ctx.setLineDash([7, 5]);
    else if (isGray) ctx.setLineDash([10, 4]);
    if (isSelected || isTraced || isReroute || u >= 0.78 || isGray) {
      ctx.shadowColor = col;
      ctx.shadowBlur = isSelected ? 14 : (isGray ? 8 + 8 * pulseWave : 9);
    }
    ctx.stroke();
    ctx.restore();

    const mid = bezPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, 0.5);
    if (!isCut && u >= 0.92) overloadedMids.push(mid);

    const showBadge =
      c.tier === "leaf-spine" &&
      labelMode !== "off" &&
      (isCut || isGray || isTraced || isSelected ||
       (labelMode === "all" && nL <= 8) ||
       (labelMode === "smart" && (nL <= 4 ? (u >= 0.05 || isReroute) : (u >= 0.55 || isReroute))));

    if (showBadge) {
      if (isCut) {
        ctx.save();
        ctx.fillStyle = "#450A0A"; ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 1.6;
        ctx.shadowColor = "#EF4444"; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.arc(mid.x, mid.y, 8.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#FCA5A5"; ctx.font = "800 9.5px Inter, sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("✕", mid.x, mid.y + 0.5);
        ctx.restore();
      } else {
        const lbl = isGray ? `GRAY ${Math.round(u * 100)}%` : (isTraced ? `FLOW ${Math.round(u * 100)}%` : (isReroute ? `ALT ${Math.round(u * 100)}%` : `${Math.round(u * 100)}%`));
        const bw = (isGray || isTraced || isReroute) ? 58 : 32;
        ctx.save();
        ctx.fillStyle = "rgba(9, 14, 28, 0.92)";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.roundRect(mid.x - bw / 2, mid.y - 7.5, bw, 15, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = "700 8px JetBrains Mono, monospace";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(lbl, mid.x, mid.y + 0.5);
        ctx.restore();
      }
    }
  }

  for (const p of particles) {
    if (!isPaused) p.phase = (p.phase + dt * p.speed) % 1.0;
    const c = p.c;
    const a = NODES[c.from], b = NODES[c.to];
    if (!a || !b) continue;
    const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy, x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;
    const u = utilMap[c.key] || 0;
    const col = linkColor(u, false, isProp && SUSPECTED.has(c.key), p.highlight);
    const dim = (hoveredLink && hoveredLink !== c.key) || (hoveredNode && c.from !== hoveredNode && c.to !== hoveredNode);

    const tailSteps = 3;
    for (let ts = tailSteps; ts >= 0; ts--) {
      const ph = p.phase - ts * 0.022;
      if (ph < 0 || ph > 1) continue;
      const pt = bezPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, ph);
      const rad = (p.traced ? 3.8 : (p.highlight ? 3.2 : (u > 0.65 ? 2.9 : 2.2))) * (1 - ts * 0.22);
      ctx.save();
      ctx.globalAlpha = (dim ? 0.18 : 1.0) * (1 - ts * 0.26);
      ctx.fillStyle = ts === 0 ? "#FFFFFF" : col;
      if (ts === 0) { ctx.shadowColor = col; ctx.shadowBlur = 9; }
      ctx.beginPath(); ctx.arc(pt.x, pt.y, Math.max(0.9, rad), 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }

  if (overloadedMids.length > 0) {
    DROP_SPARKS.forEach((sp, i) => {
      if (!isPaused) sp.phase = (sp.phase + dt * sp.speed) % 1.0;
      const m = overloadedMids[i % overloadedMids.length];
      const ang = (sp.seed % 6.28);
      const sxp = m.x + Math.cos(ang) * sp.phase * 22;
      const syp = m.y + Math.sin(ang) * sp.phase * 16 + sp.phase * sp.phase * 14;
      ctx.save();
      ctx.fillStyle = `rgba(248, 113, 113, ${1.0 - sp.phase})`;
      ctx.shadowColor = "#EF4444"; ctx.shadowBlur = 6;
      ctx.beginPath(); ctx.arc(sxp, syp, 2.3, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    });
  }

  let topSpine = null, topShare = -1;
  Object.entries(SPINE_SHARES).forEach(([s, sh]) => { if (sh > topShare) { topShare = sh; topSpine = s; } });

  const compactHost = nH > 20;
  for (const n of Object.values(NODES)) {
    const cx = n.x * sx, cy = n.y * sy, nw = n.w * sx, nh = n.h * sy;
    const u = nodeLoad[n.id] || 0.0;
    const isHotNode = SEL_NODE === n.id || hoveredNode === n.id;
    const statusCol = linkColor(u, false, false, false);
    const borderCol = isHotNode ? "#38BDF8" : (u >= 0.90 ? "#EF4444" : (u >= 0.75 ? "#F59E0B" : (n.role === "spine" ? "#475569" : "#334155")));

    ctx.save();
    ctx.shadowColor = isHotNode ? "rgba(56, 189, 248, 0.35)" : "rgba(2, 6, 23, 0.7)";
    ctx.shadowBlur = isHotNode ? 14 : 8;
    ctx.fillStyle = isHotNode ? "#13233F" : (n.role === "spine" ? "#111C33" : "#0E172A");
    ctx.beginPath(); ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6); ctx.fill();
    ctx.restore();

    ctx.strokeStyle = borderCol;
    ctx.lineWidth = isHotNode ? 2.0 : 1.25;
    ctx.beginPath(); ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6); ctx.stroke();

    if (!compactHost || n.role !== "host") {
      ctx.save();
      ctx.fillStyle = statusCol;
      ctx.shadowColor = statusCol; ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.arc(cx - nw / 2 + 8, cy - (n.role === "host" ? 0 : nh / 2 - 9), n.role === "host" ? 2.3 : 3.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    if (n.role === "leaf" || n.role === "spine") {
      const barW = nw - 16, barH = 4, bx = cx - barW / 2, by = cy + nh / 2 - 8;
      ctx.fillStyle = "#1E293B";
      ctx.beginPath(); ctx.roundRect(bx, by, barW, barH, 2); ctx.fill();
      ctx.fillStyle = statusCol;
      ctx.beginPath(); ctx.roundRect(bx, by, Math.min(1.0, u) * barW, barH, 2); ctx.fill();
    }

    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    if (n.role === "host") {
      ctx.fillStyle = "#E2E8F0";
      ctx.font = compactHost ? "700 7.5px JetBrains Mono, monospace" : "700 9px JetBrains Mono, monospace";
      ctx.fillText(n.id, cx + (compactHost ? 0 : 4), cy + 0.5);
    } else if (n.role === "leaf") {
      ctx.fillStyle = "#F8FAFC";
      ctx.font = "700 9.5px Inter, sans-serif";
      ctx.fillText(n.id, cx + 2, cy - 6);
      ctx.fillStyle = statusCol;
      ctx.font = "700 8.5px JetBrains Mono, monospace";
      ctx.fillText(`${Math.round(u * 100)}% load`, cx + 2, cy + 5);
    } else {
      const sh = SPINE_SHARES[n.id];
      ctx.fillStyle = "#F8FAFC";
      ctx.font = "700 10.5px Inter, sans-serif";
      ctx.fillText(n.id, cx, cy - 16);
      ctx.fillStyle = isProp ? "#38BDF8" : "#CBD5E1";
      ctx.font = "700 9.5px JetBrains Mono, monospace";
      ctx.fillText(isProp && sh !== undefined ? `WCMP ${sh.toFixed(0)}%` : `ECMP ${Math.round(u * 100)}%`, cx, cy - 1);
      ctx.fillStyle = "#94A3B8";
      ctx.font = "600 8px JetBrains Mono, monospace";
      ctx.fillText(`Peak ${Math.round(u * 100)}%`, cx, cy + 12);
      if (isProp && n.id === topSpine && topShare > 0) {
        ctx.fillStyle = "#34D399"; ctx.font = "800 11px Inter, sans-serif";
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
  const timeSec = now / 1000;
  if (COMPARE) drawPane(cvsLeft, P.cable_util_base || {}, P.cable_gbps_base || {}, PARTICLES_LEFT, false, "left", dt, timeSec);
  drawPane(cvsRight, P.cable_util || {}, P.cable_gbps || {}, PARTICLES_RIGHT, true, "right", dt, timeSec);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    return html.replace("__PAYLOAD_JSON__", data_json).replace("__LEFT_PANE_CLASS__", left_pane_class)