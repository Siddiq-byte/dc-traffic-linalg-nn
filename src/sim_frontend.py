import json


def build_simulation_html(payload: dict) -> str:
    """
    Build a clean, serious 60 FPS HiDPI HTML5 Canvas engineering schematic
    for Data Centre Traffic Prediction & Spectral SDN Routing inside Streamlit.
    Supports Pod-8H & Cluster-32H topologies, live link-cut fault injection,
    ECMP vs. Proposed comparison mode, and real-time JS Jacobi Laplacian solving.
    """
    data_json = json.dumps(payload)
    scenario_upper = str(payload.get("scenario", "LIVE")).upper()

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
    background: #040814;
    color: #e2e8f0;
    overflow: hidden;
  }
  .stage-shell {
    width: 100%;
    height: 845px;
    background: radial-gradient(circle at 52% 26%, #0d1834 0%, #060b1a 60%, #03060f 100%);
    border: 1px solid #1b2c52;
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
    position: relative;
  }

  .top-bar {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 9px 14px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.16);
    background: rgba(6, 11, 26, 0.94);
    flex-shrink: 0;
  }
  .top-row-1, .top-row-2 {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .brand-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-dot-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
    border-radius: 999px; border: 1px solid #34d399; color: #6ee7b7;
    font-size: 10px; font-weight: 700; letter-spacing: 0.05em; background: rgba(16, 185, 129, 0.10);
  }
  .live-dot {
    width: 6px; height: 6px; border-radius: 50%; background: #34d399;
    animation: pulseDot 1.6s infinite ease-in-out;
  }
  @keyframes pulseDot { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
  .pill-title {
    padding: 3px 10px; border-radius: 999px; border: 1px solid rgba(56, 189, 248, 0.38);
    color: #f8fafc; font-size: 10px; font-weight: 700;
    background: rgba(15, 25, 52, 0.85);
    font-variant-numeric: tabular-nums;
  }
  .fps-tag {
    padding: 3px 7px; border-radius: 6px; background: rgba(15, 25, 52, 0.9);
    border: 1px solid #243866; color: #94a3b8; font-size: 10px; font-weight: 700;
  }

  .top-right-controls { display: flex; align-items: center; gap: 8px; }
  .strategy-bar { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .strat-btn, .mode-btn, .ctrl-btn {
    background: rgba(15, 25, 52, 0.85); border: 1px solid #243866; color: #94a3b8;
    padding: 4px 10px; border-radius: 6px; font-size: 10.5px; font-weight: 600; cursor: pointer;
  }
  .strat-btn:hover, .mode-btn:hover, .ctrl-btn:hover { border-color: #38bdf8; color: #e2e8f0; }
  .strat-btn.active {
    background: linear-gradient(135deg, #0ea5e9, #2563eb); border-color: #7dd3fc;
    color: #ffffff;
  }
  .strat-btn.proposed.active {
    background: linear-gradient(135deg, #059669, #0ea5e9); border-color: #6ee7b7;
  }
  .mode-btn.active {
    background: rgba(245, 158, 11, 0.16); border-color: #fbbf24; color: #fde68a;
  }
  .ctrl-btn.active {
    background: rgba(56, 189, 248, 0.16); border-color: #38bdf8; color: #e0f2fe;
  }

  /* Compact KPI Strip */
  .kpi-strip {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 5px 14px; background: rgba(8, 15, 34, 0.88);
    border-bottom: 1px solid rgba(56, 189, 248, 0.12); flex-shrink: 0;
  }
  .kpi-cards { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .kpi-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px;
    border-radius: 6px; background: rgba(12, 22, 46, 0.9); border: 1px solid #1e315c;
    font-size: 10px; font-variant-numeric: tabular-nums;
  }
  .kpi-lbl { color: #64748b; font-weight: 700; letter-spacing: 0.04em; }
  .kpi-val { color: #f8fafc; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
  .kpi-trend-up { color: #34d399; font-weight: 800; }
  .kpi-trend-dn { color: #ff5a5f; font-weight: 800; }
  .sim-mini-controls { display: flex; align-items: center; gap: 6px; }
  .heatmap-lbl {
    display: inline-flex; align-items: center; gap: 5px; font-size: 10px;
    font-weight: 600; color: #94a3b8; cursor: pointer;
    padding: 3px 8px; border-radius: 6px; border: 1px solid #243866; background: rgba(15, 25, 52, 0.7);
  }
  .heatmap-lbl input { accent-color: #38bdf8; cursor: pointer; }

  /* Main Fabric Canvas */
  .canvas-stage {
    position: relative;
    flex: 1;
    width: 100%;
    min-height: 0;
    display: flex;
    overflow: hidden;
  }
  .canvas-pane {
    position: relative; flex: 1; height: 100%; min-width: 0;
    border-right: 1px solid rgba(56, 189, 248, 0.18);
  }
  .canvas-pane:last-child { border-right: none; }
  .canvas-pane.hidden { display: none; }
  canvas.sim-cvs { width: 100%; height: 100%; display: block; cursor: pointer; }
  .pane-badge {
    position: absolute; top: 8px; left: 10px; z-index: 6;
    padding: 3px 9px; border-radius: 6px; font-size: 10px; font-weight: 700;
    background: rgba(6, 12, 28, 0.90); border: 1px solid #243866; color: #e2e8f0;
    pointer-events: none;
  }
  .status-banner {
    position: absolute; top: 8px; left: 50%; transform: translateX(-50%);
    padding: 3px 12px; border-radius: 999px; font-size: 10px; font-weight: 700;
    letter-spacing: 0.03em; z-index: 5; pointer-events: none; white-space: nowrap;
  }
  .status-ok { background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(52, 211, 153, 0.55); color: #6ee7b7; }
  .status-crit { background: rgba(239, 68, 68, 0.16); border: 1px solid rgba(255, 90, 95, 0.75); color: #fca5a5; }
  .vs-delta-pill {
    position: absolute; top: 8px; left: 50%; transform: translateX(-50%); z-index: 9;
    padding: 4px 12px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
    background: rgba(6, 14, 34, 0.94); border: 1px solid #34d399; color: #6ee7b7;
    display: none; pointer-events: none; white-space: nowrap;
  }
  .interact-hint {
    position: absolute; bottom: 8px; left: 12px;
    background: rgba(8, 15, 34, 0.85); border: 1px solid #213462;
    padding: 3px 9px; border-radius: 6px; font-size: 9.5px; color: #94a3b8;
    pointer-events: none; z-index: 4;
  }
  .canvas-legend {
    position: absolute; bottom: 8px; right: 12px; display: flex; gap: 10px;
    background: rgba(8, 15, 34, 0.88); border: 1px solid #213462;
    padding: 3px 10px; border-radius: 6px; font-size: 9.5px; color: #cbd5e1;
    pointer-events: none; z-index: 4;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  .leg-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

  /* Bottom 3 Analytical Cards */
  .math-deck {
    height: 220px;
    display: grid;
    grid-template-columns: 1.15fr 1.15fr 1fr;
    gap: 10px;
    padding: 10px 14px 12px 14px;
    background: rgba(5, 10, 22, 0.96);
    border-top: 1px solid rgba(56, 189, 248, 0.16);
    flex-shrink: 0;
  }
  .math-card {
    background: linear-gradient(180deg, rgba(13, 22, 48, 0.88), rgba(8, 14, 32, 0.94));
    border: 1px solid #1f3361; border-radius: 9px; padding: 9px 11px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; gap: 6px; }
  .card-title { font-size: 10.5px; font-weight: 700; color: #7dd3fc; letter-spacing: 0.03em; text-transform: uppercase; }
  .card-sub { font-size: 9.5px; color: #94a3b8; font-family: 'JetBrains Mono', monospace; white-space: nowrap; }
  .slider-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 7px; margin-bottom: 6px; }
  .slider-cell { background: rgba(6, 12, 28, 0.78); border: 1px solid #1b2d56; border-radius: 6px; padding: 3px 6px; }
  .slider-cell label { display: flex; justify-content: space-between; font-size: 9px; color: #cbd5e1; font-weight: 700; margin-bottom: 1px; }
  .slider-cell input[type="range"] { width: 100%; accent-color: #38bdf8; height: 4px; cursor: pointer; }
  .spine-eq-row {
    background: rgba(6, 12, 28, 0.78); border: 1px solid #1e315c; border-radius: 6px;
    padding: 4px 8px; margin-bottom: 4px; font-family: 'JetBrains Mono', monospace; font-size: 9.5px;
  }
  .spine-eq-row.winner { border-color: #34d399; background: rgba(16, 185, 129, 0.09); }
  .spine-eq-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1px; }
  .spn-name { font-weight: 700; color: #e2e8f0; }
  .spn-cost { font-weight: 700; color: #38bdf8; }
  .spine-eq-row.winner .spn-cost { color: #34d399; }
  .spn-math { color: #94a3b8; font-size: 9px; }
  .split-wrap { margin-top: auto; }
  .split-labels { display: flex; justify-content: space-between; font-size: 9.5px; font-weight: 700; margin-bottom: 3px; }
  .split-bar { height: 7px; border-radius: 999px; background: #0a1226; overflow: hidden; display: flex; border: 1px solid #243b6b; }
  .split-s0 { height: 100%; background: linear-gradient(90deg, #38bdf8, #818cf8); }
  .split-s1 { height: 100%; background: linear-gradient(90deg, #10b981, #34d399); }
  .mini-canvas-box { flex: 1; width: 100%; min-height: 0; position: relative; }
  .eig-strip { display: flex; justify-content: space-between; gap: 4px; margin-top: 4px; padding-top: 4px; border-top: 1px solid rgba(56, 189, 248, 0.14); }
  .eig-chip { flex: 1; text-align: center; background: rgba(6, 12, 28, 0.85); border: 1px solid #1e315c; border-radius: 5px; padding: 2px; font-family: 'JetBrains Mono', monospace; font-size: 9px; color: #94a3b8; }
  .eig-chip.fiedler { border-color: #34d399; color: #6ee7b7; background: rgba(16, 185, 129, 0.14); font-weight: 700; }
</style>
</head>
<body>
<div class="stage-shell">
  <div class="top-bar">
    <div class="top-row-1">
      <div class="brand-pills">
        <span class="live-dot-pill"><span class="live-dot"></span>SDN FABRIC · __SCENARIO_UPPER__</span>
        <span class="pill-title" id="reqBanner">100GbE CLOS FABRIC · REAL-TIME TELEMETRY</span>
        <span class="fps-tag" id="fpsBadge">60 FPS</span>
      </div>
      <div class="top-right-controls">
        <button class="mode-btn" id="btnCompare">Compare: ECMP vs Proposed</button>
      </div>
    </div>
    <div class="top-row-2">
      <div class="strategy-bar" id="strategyBar"></div>
      <div class="pill-title" id="deltaBadge" style="border-color:rgba(52,211,153,0.45);color:#6ee7b7;">vs SP: --</div>
    </div>
  </div>

  <div class="kpi-strip">
    <div class="kpi-cards">
      <div class="kpi-chip"><span class="kpi-lbl">PEAK UTIL</span><span class="kpi-val" id="valPeak">--%</span><span id="trPeak"></span></div>
      <div class="kpi-chip"><span class="kpi-lbl">DROPS</span><span class="kpi-val" id="valDrop">--%</span><span id="trDrop"></span></div>
      <div class="kpi-chip"><span class="kpi-lbl">p95 DELAY</span><span class="kpi-val" id="valDelay">-- ms</span><span id="trDelay"></span></div>
      <div class="kpi-chip"><span class="kpi-lbl">FCT</span><span class="kpi-val" id="valFct">-- ms</span></div>
      <div class="kpi-chip"><span class="kpi-lbl">λ₂ CONNECTIVITY</span><span class="kpi-val" id="valFiedler">--</span><span id="trFiedler"></span></div>
    </div>
    <div class="sim-mini-controls">
      <button class="ctrl-btn" id="btnPlayPause">⏸ Pause</button>
      <label class="heatmap-lbl"><input type="checkbox" id="chkHeatmap" /> Spectral Fiedler Heatmap</label>
      <button class="ctrl-btn" id="btnRestore">↺ Restore Links</button>
    </div>
  </div>

  <div class="canvas-stage" id="canvasStage">
    <div class="status-banner status-ok" id="statusBanner">INITIALIZING FABRIC...</div>
    <div class="vs-delta-pill" id="vsDeltaPill">MLU: --% | Drops: --% | Headroom: -- Gbps</div>
    <div class="interact-hint">Click any Leaf↔Spine fiber to inject or heal a physical link fault</div>
    <div class="canvas-legend">
      <span class="leg-item"><span class="leg-dot" style="background:#38bdf8;"></span>Nominal (&lt;58%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#fbbf24;"></span>Medium (58–85%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#ff5a5f;"></span>Critical (&gt;85%)</span>
      <span class="leg-item"><span style="color:#34d399;">★</span>Primary Spine</span>
    </div>

    <div class="canvas-pane" id="paneLeft">
      <div class="pane-badge" id="leftBadge" style="display:none;border-color:#ff5a5f;color:#fca5a5;">ECMP (5-TUPLE HASH)</div>
      <canvas class="sim-cvs" id="simCanvasLeft"></canvas>
    </div>
    <div class="canvas-pane hidden" id="paneRight">
      <div class="pane-badge" style="border-color:#34d399;color:#6ee7b7;">PREDICTIVE + SPECTRAL (PROPOSED)</div>
      <canvas class="sim-cvs" id="simCanvasRight"></canvas>
    </div>
  </div>

  <div class="math-deck">
    <div class="math-card">
      <div class="card-head"><span class="card-title">Live Path Cost C(p) = α·Û + β·D + γ·S</span><span class="card-sub" id="costModeLbl">ADAPTIVE WCMP</span></div>
      <div class="slider-row">
        <div class="slider-cell"><label><span>α Util</span><span id="lblAlpha">0.55</span></label><input type="range" id="rngAlpha" min="0.05" max="1.00" step="0.05" value="0.55" /></div>
        <div class="slider-cell"><label><span>β Delay</span><span id="lblBeta">0.30</span></label><input type="range" id="rngBeta" min="0.05" max="1.00" step="0.05" value="0.30" /></div>
        <div class="slider-cell"><label><span>γ Spec λ₂</span><span id="lblGamma">0.20</span></label><input type="range" id="rngGamma" min="0.00" max="0.80" step="0.05" value="0.20" /></div>
      </div>
      <div class="spine-eq-row" id="rowSpn0">
        <div class="spine-eq-top"><span class="spn-name">PATH → SPN-0 (100GbE)</span><span class="spn-cost" id="costSpn0">C = 0.000</span></div>
        <div class="spn-math" id="mathSpn0">0.55(0.00) + 0.30(0.00) + 0.20(0.00)</div>
      </div>
      <div class="spine-eq-row" id="rowSpn1">
        <div class="spine-eq-top"><span class="spn-name">PATH → SPN-1 (100GbE)</span><span class="spn-cost" id="costSpn1">C = 0.000</span></div>
        <div class="spn-math" id="mathSpn1">0.55(0.00) + 0.30(0.00) + 0.20(0.00)</div>
      </div>
      <div class="split-wrap">
        <div class="split-labels"><span id="splitLbl0" style="color:#7dd3fc;">SPN-0 WCMP: 50.0%</span><span id="splitLbl1" style="color:#6ee7b7;">SPN-1 WCMP: 50.0%</span></div>
        <div class="split-bar"><div class="split-s0" id="splitBar0" style="width:50%;"></div><div class="split-s1" id="splitBar1" style="width:50%;"></div></div>
      </div>
    </div>

    <div class="math-card">
      <div class="card-head"><span class="card-title" id="scopeTitle">Live Forecast Oscilloscope (Gbps)</span><span class="card-sub" id="scopeErr">|y - ŷ| = 0.0G</span></div>
      <div class="mini-canvas-box" id="scopeWrap"><canvas id="scopeCanvas"></canvas></div>
    </div>

    <div class="math-card">
      <div class="card-head"><span class="card-title">Live SVD (T ≈ UₖΣₖVₖᵀ) & L = D - A</span><span class="card-sub" id="svdEnergyLbl">Top-k: 93.2%</span></div>
      <div class="mini-canvas-box" id="specWrap"><canvas id="specCanvas"></canvas></div>
      <div class="eig-strip">
        <div class="eig-chip" id="eig0">λ₁ 0.00</div>
        <div class="eig-chip fiedler" id="eig1">λ₂ 0.00</div>
        <div class="eig-chip" id="eig2">λ₃ 0.00</div>
        <div class="eig-chip" id="eig3">λ₄ 0.00</div>
        <div class="eig-chip" id="eig4">λ₅ 0.00</div>
      </div>
    </div>
  </div>
</div>

<script>
const SIM = __PAYLOAD_JSON__;
const STRATEGIES = SIM.strategy_names;
const SVD_RANK = SIM.svd_rank;
const MAX_T = Math.max(1, SIM.num_steps - 1);
const MIN_LOOP_T = Math.min(14, Math.max(0, MAX_T - 2));
const LINK_CAP_GBPS = SIM.link_cap_gbps || 100.0;
let liveFiedlerVec = Object.assign({}, SIM.fiedler_vec || {});

let activeStrat = SIM.default_strategy;
let liveAlpha = SIM.alpha, liveBeta = SIM.beta, liveGamma = SIM.gamma;
let frameFloat = Math.max(0, Math.min(MAX_T, SIM.start_step || 0));
let isPlaying = true, compareMode = false, spectralHeatmap = false;

const backendDegraded = new Set(SIM.timelines[activeStrat][0]?.degraded_keys || []);
const cutCables = new Set(backendDegraded);

// Data-driven Topology Builder (Pod-8H & Cluster-32H)
const NODES = {};
const CABLES = [];
if (SIM.topo_nodes && SIM.topo_cables) {
  const hosts = SIM.topo_nodes.filter(n => n.role === "host");
  const leaves = SIM.topo_nodes.filter(n => n.role === "leaf");
  const spines = SIM.topo_nodes.filter(n => n.role === "spine");
  hosts.forEach((n, i) => {
    const y = 38 + (i / Math.max(hosts.length - 1, 1)) * 424;
    NODES[n.id] = { id: n.id, role: "host", x: 95, y, w: hosts.length > 12 ? 52 : 70, h: hosts.length > 12 ? 12 : 30 };
  });
  leaves.forEach((n, j) => {
    const y = 60 + (j / Math.max(leaves.length - 1, 1)) * 380;
    NODES[n.id] = { id: n.id, role: "leaf", x: 355, y, w: 96, h: leaves.length > 4 ? 26 : 42 };
  });
  spines.forEach((n, s) => {
    const y = 95 + (s / Math.max(spines.length - 1, 1)) * 310;
    NODES[n.id] = { id: n.id, role: "spine", x: 665, y, w: 112, h: spines.length > 2 ? 54 : 110 };
  });
  NODES["DC-CLUSTER"] = { id: "DC-CLUSTER", role: "db", x: 1020, y: 345, w: 126, h: 114 };
  SIM.topo_cables.forEach(c => CABLES.push(c));
} else {
  for (let i = 0; i < 8; i++) NODES[`H-${i}`] = { id: `H-${i}`, role: "host", x: 95, y: 56 + i * 54, w: 70, h: 30 };
  for (let j = 0; j < 4; j++) NODES[`TOR-${j}`] = { id: `TOR-${j}`, role: "leaf", x: 355, y: 86 + j * 108, w: 104, h: 42 };
  NODES["SPN-0"] = { id: "SPN-0", role: "spine", x: 665, y: 158, w: 118, h: 112 };
  NODES["SPN-1"] = { id: "SPN-1", role: "spine", x: 665, y: 342, w: 118, h: 112 };
  NODES["DC-CLUSTER"] = { id: "DC-CLUSTER", role: "db", x: 1020, y: 345, w: 126, h: 114 };
  for (let i = 0; i < 8; i++) CABLES.push({ from: `H-${i}`, to: `TOR-${Math.floor(i / 2)}`, tier: "host-leaf", key: `H-${i}|TOR-${Math.floor(i / 2)}` });
  for (let j = 0; j < 4; j++) for (let s = 0; s < 2; s++) CABLES.push({ from: `TOR-${j}`, to: `SPN-${s}`, tier: "leaf-spine", key: `TOR-${j}|SPN-${s}` });
  CABLES.push({ from: "SPN-0", to: "DC-CLUSTER", tier: "trunk", key: "SPN-0|DC" });
  CABLES.push({ from: "SPN-1", to: "DC-CLUSTER", tier: "trunk", key: "SPN-1|DC" });
}

// Real-time Jacobi Symmetric Eigensolver for L = D - A (Computes live λ2 & v2)
function solveLaplacianJacobi(fd) {
  const ids = Object.keys(NODES).filter(id => id !== "DC-CLUSTER");
  const n = ids.length;
  if (n < 3) return { lambda2: fd.fiedler, vec: liveFiedlerVec };
  const idxMap = Object.fromEntries(ids.map((id, i) => [id, i]));
  const L = Array.from({ length: n }, () => new Float64Array(n));
  const V = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1.0; return r; });
  for (const c of CABLES) {
    if (c.tier === "trunk") continue;
    const i = idxMap[c.from], j = idxMap[c.to];
    if (i === undefined || j === undefined) continue;
    const isCut = cutCables.has(c.key);
    const u = fd.cable_util[c.key] || 0.25;
    const w = isCut ? 0.001 : Math.max(1.0 - Math.min(u, 0.96), 0.04);
    L[i][j] -= w; L[j][i] -= w; L[i][i] += w; L[j][j] += w;
  }
  for (let iter = 0; iter < 55; iter++) {
    let p = 0, q = 1, maxOff = 0.0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const av = Math.abs(L[i][j]);
      if (av > maxOff) { maxOff = av; p = i; q = j; }
    }
    if (maxOff < 1e-6) break;
    const app = L[p][p], aqq = L[q][q], apq = L[p][q];
    const tau = (aqq - app) / (2.0 * apq);
    const t = tau >= 0 ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau)) : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
    const c = 1.0 / Math.sqrt(1.0 + t * t), s = t * c;
    L[p][p] = app - t * apq; L[q][q] = aqq + t * apq; L[p][q] = 0.0; L[q][p] = 0.0;
    for (let r = 0; r < n; r++) {
      if (r !== p && r !== q) {
        const lrp = L[r][p], lrq = L[r][q];
        L[r][p] = L[p][r] = c * lrp - s * lrq;
        L[r][q] = L[q][r] = s * lrp + c * lrq;
      }
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq; V[r][q] = s * vrp + c * vrq;
    }
  }
  const pairs = ids.map((_, i) => ({ val: Math.max(0, L[i][i]), col: i })).sort((a, b) => a.val - b.val);
  const fCol = pairs[1].col;
  const newVec = {};
  ids.forEach((id, r) => { newVec[id] = V[r][fCol]; });
  return { lambda2: pairs[1].val, vec: newVec, eigs: pairs.slice(0, 5).map(x => x.val) };
}

// Strategy Buttons
const strategyBar = document.getElementById("strategyBar");
function shortLabel(name) {
  if (name.includes("ECMP")) return "ECMP";
  if (name.includes("HULA")) return "HULA";
  if (name.includes("Proposed")) return "Predictive + Spectral ★";
  if (name.includes("Predictive")) return "Predictive";
  if (name.includes("Spectral")) return "Spectral-Only";
  return name;
}
const stratBtns = {};
STRATEGIES.forEach(name => {
  const b = document.createElement("button");
  b.className = "strat-btn" + (name.includes("Proposed") ? " proposed" : "") + (name === activeStrat ? " active" : "");
  b.textContent = shortLabel(name);
  b.onclick = () => {
    activeStrat = name;
    Object.entries(stratBtns).forEach(([k, btn]) => btn.classList.toggle("active", k === activeStrat));
  };
  strategyBar.appendChild(b);
  stratBtns[name] = b;
});

// UI Controls
const btnCompare = document.getElementById("btnCompare");
const paneLeft = document.getElementById("paneLeft"), paneRight = document.getElementById("paneRight");
const leftBadge = document.getElementById("leftBadge"), vsDeltaPill = document.getElementById("vsDeltaPill");
btnCompare.onclick = () => {
  compareMode = !compareMode;
  btnCompare.classList.toggle("active", compareMode);
  paneRight.classList.toggle("hidden", !compareMode);
  leftBadge.style.display = compareMode ? "block" : "none";
  vsDeltaPill.style.display = compareMode ? "block" : "none";
  document.getElementById("statusBanner").style.display = compareMode ? "none" : "block";
  setTimeout(resize, 20);
};

const btnPlayPause = document.getElementById("btnPlayPause");
btnPlayPause.onclick = () => {
  isPlaying = !isPlaying;
  btnPlayPause.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
  btnPlayPause.classList.toggle("active", !isPlaying);
};
document.getElementById("chkHeatmap").onchange = (e) => { spectralHeatmap = e.target.checked; };
document.getElementById("btnRestore").onclick = () => { cutCables.clear(); };

const rngAlpha = document.getElementById("rngAlpha"), rngBeta = document.getElementById("rngBeta"), rngGamma = document.getElementById("rngGamma");
const lblAlpha = document.getElementById("lblAlpha"), lblBeta = document.getElementById("lblBeta"), lblGamma = document.getElementById("lblGamma");
lblAlpha.textContent = liveAlpha.toFixed(2); rngAlpha.value = liveAlpha;
lblBeta.textContent = liveBeta.toFixed(2); rngBeta.value = liveBeta;
lblGamma.textContent = liveGamma.toFixed(2); rngGamma.value = liveGamma;
rngAlpha.oninput = () => { liveAlpha = parseFloat(rngAlpha.value); lblAlpha.textContent = liveAlpha.toFixed(2); };
rngBeta.oninput = () => { liveBeta = parseFloat(rngBeta.value); lblBeta.textContent = liveBeta.toFixed(2); };
rngGamma.oninput = () => { liveGamma = parseFloat(rngGamma.value); lblGamma.textContent = liveGamma.toFixed(2); };

const cvsLeft = document.getElementById("simCanvasLeft"), ctxLeft = cvsLeft.getContext("2d");
const cvsRight = document.getElementById("simCanvasRight"), ctxRight = cvsRight.getContext("2d");
const scopeCanvas = document.getElementById("scopeCanvas"), scopeCtx = scopeCanvas.getContext("2d");
const specCanvas = document.getElementById("specCanvas"), specCtx = specCanvas.getContext("2d");

let logicalW = 1120, logicalH = 490;
function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  [ [cvsLeft, paneLeft], [cvsRight, paneRight] ].forEach(([c, p]) => {
    if (p.classList.contains("hidden")) return;
    const r = p.getBoundingClientRect();
    c.width = Math.max(300, Math.floor(r.width * dpr));
    c.height = Math.max(240, Math.floor(r.height * dpr));
  });
  const rL = paneLeft.getBoundingClientRect();
  logicalW = Math.max(300, rL.width); logicalH = Math.max(240, rL.height);
  const sw = document.getElementById("scopeWrap").getBoundingClientRect();
  scopeCanvas.width = Math.max(200, Math.floor(sw.width * dpr)); scopeCanvas.height = Math.max(90, Math.floor(sw.height * dpr));
  const spw = document.getElementById("specWrap").getBoundingClientRect();
  specCanvas.width = Math.max(200, Math.floor(spw.width * dpr)); specCanvas.height = Math.max(80, Math.floor(spw.height * dpr));
}
window.addEventListener("resize", resize);

function lerp(a, b, t) { return a + (b - a) * t; }
function getBaseFrame(stratName, fIdx) {
  const arr = SIM.timelines[stratName] || SIM.timelines[SIM.default_strategy];
  const i0 = Math.max(0, Math.min(arr.length - 1, Math.floor(fIdx)));
  const i1 = Math.min(arr.length - 1, i0 + 1);
  const f = Math.max(0, Math.min(1, fIdx - i0));
  const a = arr[i0], b = arr[i1];
  const cu = {}, cg = {};
  for (const c of CABLES) {
    cu[c.key] = lerp((a.cable_util && a.cable_util[c.key]) || 0, (b.cable_util && b.cable_util[c.key]) || 0, f);
    cg[c.key] = lerp((a.cable_gbps && a.cable_gbps[c.key]) || 0, (b.cable_gbps && b.cable_gbps[c.key]) || 0, f);
  }
  return {
    peak_util: lerp(a.peak_util, b.peak_util, f), p95_delay: lerp(a.p95_delay, b.p95_delay, f),
    fct_ms: lerp(a.fct_ms, b.fct_ms, f), drop_rate: lerp(a.drop_rate, b.drop_rate, f),
    fiedler: lerp(a.fiedler, b.fiedler, f), eigs: a.eigs.map((v, k) => lerp(v, b.eigs[k], f)),
    total_gbps: lerp(a.total_gbps, b.total_gbps, f),
    spn0_u: lerp(a.spn0_u, b.spn0_u, f), spn0_d: lerp(a.spn0_d, b.spn0_d, f), spn0_s: lerp(a.spn0_s, b.spn0_s, f),
    spn1_u: lerp(a.spn1_u, b.spn1_u, f), spn1_d: lerp(a.spn1_d, b.spn1_d, f), spn1_s: lerp(a.spn1_s, b.spn1_s, f),
    offered_peak: lerp(a.offered_peak, b.offered_peak, f), pred_peak: lerp(a.pred_peak, b.pred_peak, f),
    active_peak: lerp(a.active_peak, b.active_peak, f), cable_util: cu, cable_gbps: cg,
  };
}

function computeLiveState(stratName, fIdx, solveSpectrum = false) {
  const fd = getBaseFrame(stratName, fIdx);
  const leaves = Object.values(NODES).filter(n => n.role === "leaf").map(n => n.id);
  const spines = Object.values(NODES).filter(n => n.role === "spine").map(n => n.id);

  const gUsed = stratName.includes("Spectral") ? liveGamma : 0.0;
  fd.spn0_cost = liveAlpha * fd.spn0_u + liveBeta * fd.spn0_d + gUsed * fd.spn0_s;
  fd.spn1_cost = liveAlpha * fd.spn1_u + liveBeta * fd.spn1_d + gUsed * fd.spn1_s;

  const isStaticSP = stratName === "Shortest-Path";
  const isEcmp = stratName.includes("ECMP");

  let s0Cut = 0, s1Cut = 0;
  leaves.forEach(t => { if (cutCables.has(`${t}|SPN-0`)) s0Cut++; if (cutCables.has(`${t}|SPN-1`)) s1Cut++; });

  if (isStaticSP) { fd.spn0_share = s0Cut >= 4 ? 0.0 : 100.0; fd.spn1_share = 100.0 - fd.spn0_share; }
  else if (isEcmp) { fd.spn0_share = 50.0; fd.spn1_share = 50.0; }
  else {
    const k = stratName.includes("Proposed") ? 3.2 : 2.3;
    const w0 = s0Cut >= leaves.length ? 0.001 : Math.exp(-k * fd.spn0_cost) * Math.max(0.1, 1.0 - s0Cut / Math.max(leaves.length, 1));
    const w1 = s1Cut >= leaves.length ? 0.001 : Math.exp(-k * fd.spn1_cost) * Math.max(0.1, 1.0 - s1Cut / Math.max(leaves.length, 1));
    fd.spn0_share = (w0 / (w0 + w1)) * 100.0; fd.spn1_share = 100.0 - fd.spn0_share;
  }

  for (const tor of leaves) {
    let demandTor = 0.0;
    spines.forEach(spn => { demandTor += (fd.cable_gbps[`${tor}|${spn}`] || 0); });
    const cutList = spines.map(spn => cutCables.has(`${tor}|${spn}`));
    const liveSpines = spines.filter((_, i) => !cutList[i]);
    if (liveSpines.length > 0 && liveSpines.length < spines.length) {
      spines.forEach((spn, i) => {
        const key = `${tor}|${spn}`;
        if (cutList[i]) { fd.cable_gbps[key] = 0.0; fd.cable_util[key] = 0.0; }
        else if (!isEcmp) {
          const g = demandTor / liveSpines.length;
          fd.cable_gbps[key] = g; fd.cable_util[key] = g / LINK_CAP_GBPS;
        }
      });
    } else if (cutList.some(Boolean) && isEcmp) {
      spines.forEach((spn, i) => { if (cutList[i]) { fd.cable_gbps[`${tor}|${spn}`] = 0.0; fd.cable_util[`${tor}|${spn}`] = 0.0; } });
    }
  }

  let peakU = 0.0, spnEgress = { "SPN-0": 0.0, "SPN-1": 0.0 }, dropSum = 0.0;
  for (const c of CABLES) {
    if (c.tier === "trunk") continue;
    const u = fd.cable_util[c.key] || 0.0;
    if (u > peakU) peakU = u;
    if (u > 1.0) dropSum += (u - 1.0) * 18.0;
    if (c.tier === "leaf-spine" && spnEgress[c.to] !== undefined) spnEgress[c.to] += (fd.cable_gbps[c.key] || 0.0) * 0.5;
  }
  spines.forEach(s => {
    if (spnEgress[s] !== undefined) { fd.cable_gbps[`${s}|DC`] = spnEgress[s]; fd.cable_util[`${s}|DC`] = spnEgress[s] / 400.0; }
  });
  fd.peak_util = Math.max(fd.peak_util, peakU * 100.0);
  fd.active_peak = Math.max(fd.active_peak, peakU * LINK_CAP_GBPS);
  if (dropSum > 0) fd.drop_rate = Math.min(48.0, fd.drop_rate + dropSum * 0.65);

  if (solveSpectrum) {
    const eig = solveLaplacianJacobi(fd);
    fd.fiedler = eig.lambda2;
    if (eig.eigs) fd.eigs = eig.eigs;
    liveFiedlerVec = eig.vec;
  }
  return fd;
}

function utilColor(u) { return u >= 0.85 ? "#ff5a5f" : (u >= 0.58 ? "#fbbf24" : "#38bdf8"); }
function bezPt(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
  const m = 1 - t;
  return { x: m*m*m*x0 + 3*m*m*t*cx1 + 3*m*t*t*cx2 + t*t*t*x1, y: m*m*m*y0 + 3*m*m*t*cy1 + 3*m*t*t*cy2 + t*t*t*y1 };
}
function cableHitTest(x, y, canvasW, canvasH) {
  const sx = canvasW / 1120, sy = canvasH / 490;
  let best = null, bestDist = 14;
  for (const c of CABLES) {
    if (c.tier !== "leaf-spine") continue;
    const a = NODES[c.from], b = NODES[c.to];
    const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy, x1 = (b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;
    for (let s = 0; s <= 16; s++) {
      const p = bezPt(x0, y0, x0 + dx * 0.48, y0, x1 - dx * 0.48, y1, x1, y1, s / 16);
      const d = Math.hypot(x - p.x, y - p.y);
      if (d < bestDist) { bestDist = d; best = c; }
    }
  }
  return best;
}

function handleCanvasClick(cvs, e) {
  const r = cvs.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  const hitCable = cableHitTest(x, y, r.width, r.height);
  if (hitCable) {
    if (cutCables.has(hitCable.key)) cutCables.delete(hitCable.key);
    else cutCables.add(hitCable.key);
  }
}
cvsLeft.addEventListener("click", e => handleCanvasClick(cvsLeft, e));
cvsRight.addEventListener("click", e => handleCanvasClick(cvsRight, e));

const PARTICLES = Array.from({ length: 160 }, (_, i) => ({
  cIdx: i % CABLES.length, phase: (i * 0.137) % 1.0,
  speed: 0.24 + (i % 7) * 0.045, isElephant: i % 9 === 0,
}));

function drawFabricPane(ctx, cvs, fd, stratName, dtSec, timeSec) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = cvs.width / dpr, H = cvs.height / dpr;
  const sx = W / 1120, sy = H / 490;
  ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(56, 189, 248, 0.045)"; ctx.lineWidth = 1;
  for (let gx = 0; gx < W; gx += 38) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 0; gy < H; gy += 38) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  const drawTierLbl = (t, x) => { ctx.fillStyle = "rgba(148,163,184,0.72)"; ctx.font = "700 9.5px Inter,sans-serif"; ctx.textAlign = "center"; ctx.fillText(t, x * sx, 22); };
  drawTierLbl("COMPUTE HOSTS", 95); drawTierLbl("LEAF ToR SWITCHES", 355); drawTierLbl("SPINE SWITCHES", 665); drawTierLbl("DATA CENTRE", 1020);

  const nodeLoad = {}; Object.keys(NODES).forEach(k => nodeLoad[k] = 0.0);

  for (const c of CABLES) {
    const a = NODES[c.from], b = NODES[c.to];
    if (!a || !b) continue;
    const isCut = cutCables.has(c.key), u = isCut ? 0.0 : (fd.cable_util[c.key] || 0.0);
    nodeLoad[c.from] = Math.max(nodeLoad[c.from], u); nodeLoad[c.to] = Math.max(nodeLoad[c.to], u);

    const x0 = (c.tier === "trunk" ? a.x + a.w / 2 : a.x + a.w / 2) * sx, y0 = a.y * sy;
    const x1 = (c.tier === "trunk" ? b.x - 52 : b.x - b.w / 2) * sx, y1 = b.y * sy;
    const dx = x1 - x0;

    let col = isCut ? "#ff3b5c" : utilColor(u);
    if (spectralHeatmap && !isCut && c.tier === "leaf-spine") {
      const vDiff = Math.abs((liveFiedlerVec[c.from] || 0) - (liveFiedlerVec[c.to] || 0));
      col = vDiff > 0.28 ? "#d946ef" : (vDiff > 0.14 ? "#8b5cf6" : "#1e3a8a");
    }

    ctx.save();
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(x0 + dx * 0.48, y0, x1 - dx * 0.48, y1, x1, y1);
    ctx.strokeStyle = col; ctx.globalAlpha = spectralHeatmap ? 0.90 : (isCut ? 0.65 : (u >= 0.85 ? 0.88 : 0.50));
    ctx.lineWidth = c.tier === "trunk" ? 3.8 : (u >= 0.85 ? 2.6 : 1.7);
    if (isCut) ctx.setLineDash([5, 5]);
    ctx.stroke(); ctx.restore();

    if (c.tier === "leaf-spine" && !spectralHeatmap && Object.keys(NODES).length < 24) {
      const mid = bezPt(x0, y0, x0 + dx * 0.48, y0, x1 - dx * 0.48, y1, x1, y1, 0.5);
      if (isCut) {
        ctx.fillStyle = "#190812"; ctx.strokeStyle = "#ff4d6d"; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(mid.x, mid.y, 7.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.strokeStyle = "#fff"; ctx.beginPath(); ctx.moveTo(mid.x - 3, mid.y - 3); ctx.lineTo(mid.x + 3, mid.y + 3);
        ctx.moveTo(mid.x + 3, mid.y - 3); ctx.lineTo(mid.x - 3, mid.y + 3); ctx.stroke();
      } else if (u >= 0.05) {
        ctx.fillStyle = "rgba(6,12,28,0.88)"; ctx.fillRect(mid.x - 14, mid.y - 6.5, 28, 13);
        ctx.fillStyle = col; ctx.font = "700 8.5px JetBrains Mono,monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(`${Math.round(u * 100)}%`, mid.x, mid.y);
      }
    }
  }

  if (!spectralHeatmap) {
    for (const p of PARTICLES) {
      const c = CABLES[p.cIdx % CABLES.length];
      if (!c || cutCables.has(c.key)) continue;
      const u = fd.cable_util[c.key] || 0.0;
      if (u < 0.03) continue;
      p.phase = (p.phase + dtSec * (p.speed * (0.65 + u * 0.95))) % 1.0;
      const a = NODES[c.from], b = NODES[c.to];
      const x0 = (a.x + a.w / 2) * sx, y0 = a.y * sy, x1 = (c.tier === "trunk" ? b.x - 52 : b.x - b.w / 2) * sx, y1 = b.y * sy;
      const dx = x1 - x0;
      const pt = bezPt(x0, y0, x0 + dx * 0.48, y0, x1 - dx * 0.48, y1, x1, y1, p.phase);
      const col = p.isElephant && u > 0.4 ? "#fbbf24" : utilColor(u);
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(pt.x, pt.y, p.isElephant ? 3.2 : 2.2, 0, Math.PI * 2); ctx.fill();
    }
  }

  const winnerSpn = fd.spn0_cost <= fd.spn1_cost ? "SPN-0" : "SPN-1";
  const compact = Object.keys(NODES).length > 20;
  for (const n of Object.values(NODES)) {
    const cx = n.x * sx, cy = n.y * sy, nw = n.w * sx, nh = n.h * sy;
    const u = nodeLoad[n.id] || 0.0;
    let col = u >= 0.85 ? "#ff5a5f" : (u >= 0.58 ? "#fbbf24" : "#38bdf8");
    if (spectralHeatmap && n.id !== "DC-CLUSTER") {
      const fv = Math.abs(liveFiedlerVec[n.id] || 0.0);
      col = fv > 0.35 ? "#d946ef" : (fv > 0.15 ? "#8b5cf6" : "#38bdf8");
    }
    if (n.role === "db") {
      ctx.save(); ctx.strokeStyle = "#38bdf8"; ctx.fillStyle = "rgba(8,24,52,0.92)"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.ellipse(cx, cy - 30 * sy, 46 * sx, 13 * sy, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillRect(cx - 46 * sx, cy - 30 * sy, 92 * sx, 60 * sy);
      ctx.beginPath(); ctx.moveTo(cx - 46 * sx, cy - 30 * sy); ctx.lineTo(cx - 46 * sx, cy + 30 * sy);
      ctx.moveTo(cx + 46 * sx, cy - 30 * sy); ctx.lineTo(cx + 46 * sx, cy + 30 * sy); ctx.stroke();
      ctx.beginPath(); ctx.ellipse(cx, cy + 30 * sy, 46 * sx, 13 * sy, 0, 0, Math.PI); ctx.stroke();
      ctx.fillStyle = "#7dd3fc"; ctx.font = "700 10px Inter,sans-serif"; ctx.textAlign = "center";
      ctx.fillText("DATA CENTRE", cx, cy + 52 * sy);
      ctx.restore(); continue;
    }

    ctx.save();
    ctx.fillStyle = "rgba(10,18,38,0.94)"; ctx.strokeStyle = col; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6); ctx.fill(); ctx.stroke();

    ctx.fillStyle = "#f1f5f9"; ctx.font = compact ? "700 8px Inter,sans-serif" : "700 10px Inter,sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    if (n.role === "host") {
      ctx.fillText(n.id, cx, cy);
    } else if (n.role === "leaf") {
      ctx.fillText(`${n.id} · ${Math.round(u * 100)}%`, cx, cy);
    } else {
      ctx.fillText(n.id, cx, cy - 8);
      ctx.fillStyle = col; ctx.font = "700 10px JetBrains Mono,monospace";
      ctx.fillText(`${Math.round(u * 100)}%`, cx, cy + 8);
      if (n.id === winnerSpn && stratName.includes("Proposed")) {
        ctx.fillStyle = "#34d399"; ctx.font = "800 11px Inter,sans-serif"; ctx.fillText("★", cx + nw / 2 - 12, cy - nh / 2 + 12);
      }
    }
    ctx.restore();
  }

  // Top-right Fabric Load Radial Gauge
  const gx = 1020 * sx, gy = 112 * sy, gr = 42 * Math.min(sx, sy);
  const gVal = Math.min(1.5, Math.max(0.05, fd.peak_util / 100.0)), gCol = utilColor(gVal);
  ctx.save(); ctx.lineWidth = 8; ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(30,49,92,0.55)"; ctx.beginPath(); ctx.arc(gx, gy, gr, 0.75 * Math.PI, 2.25 * Math.PI); ctx.stroke();
  ctx.strokeStyle = gCol; ctx.beginPath(); ctx.arc(gx, gy, gr, 0.75 * Math.PI, (0.75 + 1.5 * Math.min(gVal, 1.0)) * Math.PI); ctx.stroke();
  ctx.fillStyle = "#f8fafc"; ctx.font = "800 17px JetBrains Mono,monospace"; ctx.textAlign = "center"; ctx.fillText(`${Math.round(fd.peak_util)}%`, gx, gy + 4);
  ctx.fillStyle = "#94a3b8"; ctx.font = "700 8.5px Inter,sans-serif"; ctx.fillText("PEAK FABRIC LOAD", gx, gy + 24);
  ctx.restore();
  ctx.restore();
}

const elScopeTitle = document.getElementById("scopeTitle"), elScopeErr = document.getElementById("scopeErr");
function drawOscilloscope(fd) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = scopeCanvas.width / dpr, H = scopeCanvas.height / dpr;
  scopeCtx.save(); scopeCtx.scale(dpr, dpr); scopeCtx.clearRect(0, 0, W, H);
  const padL = 32, padR = 8, padT = 22, padB = 10, gw = W - padL - padR, gh = H - padT - padB;
  const maxY = Math.max(125, SIM.max_peak_gbps || 150), arr = SIM.timelines[activeStrat];
  const win = Math.min(52, arr.length), endI = Math.max(1, Math.min(arr.length - 1, Math.floor(frameFloat))), startI = Math.max(0, endI - win + 1);
  const y100 = padT + gh * (1.0 - 100.0 / maxY);
  scopeCtx.strokeStyle = "rgba(255,90,95,0.45)"; scopeCtx.setLineDash([4, 4]);
  scopeCtx.beginPath(); scopeCtx.moveTo(padL, y100); scopeCtx.lineTo(padL + gw, y100); scopeCtx.stroke(); scopeCtx.setLineDash([]);
  scopeCtx.fillStyle = "#64748b"; scopeCtx.font = "600 8.5px JetBrains Mono,monospace"; scopeCtx.textAlign = "right";
  scopeCtx.fillText(`${Math.round(maxY)}G`, padL - 4, padT + 6); scopeCtx.fillText("100G", padL - 4, y100 + 3);
  const plotLine = (key, col, dash) => {
    scopeCtx.save(); scopeCtx.strokeStyle = col; scopeCtx.lineWidth = 1.8; if (dash) scopeCtx.setLineDash([4, 3]);
    scopeCtx.beginPath();
    for (let k = startI; k <= endI; k++) {
      const px = padL + ((k - startI) / Math.max(1, endI - startI)) * gw;
      const py = padT + gh * (1.0 - Math.min(maxY, arr[k][key]) / maxY);
      if (k === startI) scopeCtx.moveTo(px, py); else scopeCtx.lineTo(px, py);
    }
    scopeCtx.stroke(); scopeCtx.restore();
  };
  plotLine("offered_peak", "#38bdf8", false); plotLine("pred_peak", "#fbbf24", true); plotLine("active_peak", "#34d399", false);
  scopeCtx.font = "700 9px Inter,sans-serif"; scopeCtx.textAlign = "left";
  scopeCtx.fillStyle = "#38bdf8"; scopeCtx.fillText(`Demand:${Math.round(fd.offered_peak)}G`, padL + 4, 11);
  scopeCtx.fillStyle = "#fbbf24"; scopeCtx.fillText(`AI:${Math.round(fd.pred_peak)}G`, padL + 84, 11);
  scopeCtx.fillStyle = "#34d399"; scopeCtx.fillText(`Routed:${Math.round(fd.active_peak)}G`, padL + 140, 11);
  elScopeTitle.textContent = `Live ${SIM.forecaster.replace(" (.keras)", "")} Oscilloscope (Gbps)`;
  elScopeErr.textContent = `|y - ŷ| = ${Math.abs(fd.offered_peak - fd.pred_peak).toFixed(1)}G`;
  scopeCtx.restore();
}

const elSvdEnergyLbl = document.getElementById("svdEnergyLbl");
function drawSvdCanvas(sFrame) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = specCanvas.width / dpr, H = specCanvas.height / dpr;
  specCtx.save(); specCtx.scale(dpr, dpr); specCtx.clearRect(0, 0, W, H);
  const sv = sFrame.sv || [1, 0, 0, 0, 0], maxSv = Math.max(5.0, SIM.max_svd_val || 20), padL = 8, padR = 8, padT = 14, padB = 14;
  const slotW = (W - padL - padR) / 5, barW = Math.min(34, slotW * 0.62), maxBh = H - padT - padB;
  for (let i = 0; i < 5; i++) {
    const val = sv[i] || 0.0, bh = Math.max(3, (val / maxSv) * maxBh), bx = padL + i * slotW + (slotW - barW) / 2, by = H - padB - bh;
    specCtx.fillStyle = i < SVD_RANK ? "#22d3ee" : "rgba(100,116,139,0.45)";
    specCtx.beginPath(); specCtx.roundRect(bx, by, barW, bh, [4, 4, 0, 0]); specCtx.fill();
    specCtx.fillStyle = "#cbd5e1"; specCtx.font = "700 8.5px JetBrains Mono,monospace"; specCtx.textAlign = "center";
    specCtx.fillText(val.toFixed(1), bx + barW / 2, by - 4);
    specCtx.fillStyle = i < SVD_RANK ? "#7dd3fc" : "#64748b"; specCtx.fillText(`σ${i + 1}`, bx + barW / 2, H - 3);
  }
  elSvdEnergyLbl.textContent = `Rank-${SVD_RANK}: ${sFrame.energy_pct.toFixed(1)}% · RMSE ${sFrame.rmse.toFixed(2)}`;
  specCtx.restore();
}

const elFps = document.getElementById("fpsBadge"), elReqBanner = document.getElementById("reqBanner"), elDeltaBadge = document.getElementById("deltaBadge");
const elValPeak = document.getElementById("valPeak"), elValDelay = document.getElementById("valDelay"), elValFct = document.getElementById("valFct"), elValDrop = document.getElementById("valDrop"), elValFiedler = document.getElementById("valFiedler");
const elTrPeak = document.getElementById("trPeak"), elTrDrop = document.getElementById("trDrop"), elTrDelay = document.getElementById("trDelay"), elTrFiedler = document.getElementById("trFiedler");
const elCostModeLbl = document.getElementById("costModeLbl"), elCostSpn0 = document.getElementById("costSpn0"), elCostSpn1 = document.getElementById("costSpn1");
const elMathSpn0 = document.getElementById("mathSpn0"), elMathSpn1 = document.getElementById("mathSpn1"), elRowSpn0 = document.getElementById("rowSpn0"), elRowSpn1 = document.getElementById("rowSpn1");
const elSplitLbl0 = document.getElementById("splitLbl0"), elSplitLbl1 = document.getElementById("splitLbl1"), elSplitBar0 = document.getElementById("splitBar0"), elSplitBar1 = document.getElementById("splitBar1");
const elStatusBanner = document.getElementById("statusBanner"), elEigs = [0,1,2,3,4].map(i => document.getElementById(`eig${i}`));

let lastTime = performance.now(), fpsFrames = 0, fpsLast = lastTime;
function animate(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000)); lastTime = now;
  fpsFrames++; if (now - fpsLast >= 500) { elFps.textContent = `${Math.round((fpsFrames * 1000) / (now - fpsLast))} FPS`; fpsFrames = 0; fpsLast = now; }
  if (isPlaying) { frameFloat += dt * 4.5; if (frameFloat >= MAX_T) frameFloat = MIN_LOOP_T; }

  const curI = Math.max(0, Math.min(SIM.svd_timeline.length - 1, Math.floor(frameFloat)));
  const s0 = SIM.svd_timeline[curI];
  const mainStrat = compareMode ? "ECMP (5-Tuple Hash)" : activeStrat;
  const fd = computeLiveState(mainStrat, frameFloat, true);
  const spFd = computeLiveState("Shortest-Path", frameFloat, false);
  const ecmpFd = computeLiveState("ECMP (5-Tuple Hash)", frameFloat, false);
  const propFd = computeLiveState("Predictive + Spectral (Proposed)", frameFloat, false);

  drawFabricPane(ctxLeft, cvsLeft, fd, mainStrat, dt, now / 1000);
  if (compareMode) {
    drawFabricPane(ctxRight, cvsRight, propFd, "Predictive + Spectral (Proposed)", dt, now / 1000);
    const mluSave = ecmpFd.peak_util > 0 ? ((ecmpFd.peak_util - propFd.peak_util) / ecmpFd.peak_util * 100) : 0;
    const dropSave = ecmpFd.drop_rate - propFd.drop_rate;
    const head = Math.max(0, ecmpFd.active_peak - propFd.active_peak);
    vsDeltaPill.textContent = `MLU: ${mluSave >= 0 ? "-" : "+"}${Math.abs(mluSave).toFixed(0)}% | Drops: ${dropSave >= 0 ? "-" : "+"}${Math.abs(dropSave).toFixed(1)}% | Headroom: +${head.toFixed(0)} Gbps`;
  }

  const gDisp = mainStrat.includes("Spectral") ? liveGamma : 0.0;
  elCostModeLbl.textContent = mainStrat === "Shortest-Path" ? "STATIC 1-PATH" : (mainStrat.includes("ECMP") ? "50/50 HASH" : "ADAPTIVE WCMP");
  elCostSpn0.textContent = `C = ${fd.spn0_cost.toFixed(3)}`; elCostSpn1.textContent = `C = ${fd.spn1_cost.toFixed(3)}`;
  elMathSpn0.textContent = `${liveAlpha.toFixed(2)}(${fd.spn0_u.toFixed(2)}) + ${liveBeta.toFixed(2)}(${fd.spn0_d.toFixed(2)}) + ${gDisp.toFixed(2)}(${fd.spn0_s.toFixed(2)})`;
  elMathSpn1.textContent = `${liveAlpha.toFixed(2)}(${fd.spn1_u.toFixed(2)}) + ${liveBeta.toFixed(2)}(${fd.spn1_d.toFixed(2)}) + ${gDisp.toFixed(2)}(${fd.spn1_s.toFixed(2)})`;
  elRowSpn0.classList.toggle("winner", fd.spn0_cost <= fd.spn1_cost); elRowSpn1.classList.toggle("winner", fd.spn1_cost < fd.spn0_cost);
  elSplitLbl0.textContent = `SPN-0 WCMP: ${fd.spn0_share.toFixed(1)}%`; elSplitLbl1.textContent = `SPN-1 WCMP: ${fd.spn1_share.toFixed(1)}%`;
  elSplitBar0.style.width = `${fd.spn0_share.toFixed(1)}%`; elSplitBar1.style.width = `${fd.spn1_share.toFixed(1)}%`;

  drawOscilloscope(fd); drawSvdCanvas({ sv: s0.sv, energy_pct: s0.energy_pct, rmse: s0.rmse });
  const eigSyms = ["λ₁", "λ₂", "λ₃", "λ₄", "λ₅"];
  fd.eigs.forEach((ev, idx) => { if (elEigs[idx]) elEigs[idx].textContent = `${eigSyms[idx]} ${ev.toFixed(2)}`; });

  elReqBanner.textContent = `${fd.total_gbps.toFixed(0)} Gbps OFFERED · ${SIM.forecaster.replace(" (.keras)", "")} + λ₂`;
  elValPeak.textContent = `${fd.peak_util.toFixed(1)}%`; elValDelay.textContent = `${fd.p95_delay.toFixed(2)} ms`;
  elValFct.textContent = `${fd.fct_ms.toFixed(2)} ms`; elValDrop.textContent = `${fd.drop_rate.toFixed(1)}%`; elValFiedler.textContent = fd.fiedler.toFixed(4);
  elTrPeak.className = fd.peak_util <= spFd.peak_util ? "kpi-trend-up" : "kpi-trend-dn"; elTrPeak.textContent = fd.peak_util <= spFd.peak_util ? "▼" : "▲";
  elTrDrop.className = fd.drop_rate <= spFd.drop_rate ? "kpi-trend-up" : "kpi-trend-dn"; elTrDrop.textContent = fd.drop_rate <= spFd.drop_rate ? "▼" : "▲";
  elTrDelay.className = fd.p95_delay <= spFd.p95_delay ? "kpi-trend-up" : "kpi-trend-dn"; elTrDelay.textContent = fd.p95_delay <= spFd.p95_delay ? "▼" : "▲";
  elTrFiedler.className = fd.fiedler >= ecmpFd.fiedler ? "kpi-trend-up" : "kpi-trend-dn"; elTrFiedler.textContent = fd.fiedler >= ecmpFd.fiedler ? "▲" : "▼";

  const dropDiff = spFd.drop_rate - fd.drop_rate, fctDiff = spFd.fct_ms - fd.fct_ms;
  elDeltaBadge.textContent = mainStrat === "Shortest-Path" ? "Baseline (Static)" : `vs SP: ${dropDiff >= 0 ? "-" : "+"}${Math.abs(dropDiff).toFixed(1)}% Drops | ${fctDiff >= 0 ? "-" : "+"}${Math.abs(fctDiff).toFixed(2)}ms`;

  if (!compareMode) {
    if (fd.drop_rate > 2.5) { elStatusBanner.className = "status-banner status-crit"; elStatusBanner.textContent = `⚠ LINK SATURATION (${fd.drop_rate.toFixed(1)}% DROPPED)`; }
    else if (cutCables.size > 0 && mainStrat.includes("Proposed")) { elStatusBanner.className = "status-banner status-ok"; elStatusBanner.textContent = `✦ FAULT BYPASS ACTIVE (${cutCables.size} CUT) — WCMP ${fd.spn0_share.toFixed(0)}% / ${fd.spn1_share.toFixed(0)}%`; }
    else { elStatusBanner.className = "status-banner status-ok"; elStatusBanner.textContent = `● 100GbE FABRIC HEALTHY · ALGEBRAIC CONNECTIVITY λ₂ = ${fd.fiedler.toFixed(4)}`; }
  }
  requestAnimationFrame(animate);
}
resize(); requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    return html.replace("__PAYLOAD_JSON__", data_json).replace("__SCENARIO_UPPER__", scenario_upper)
