import json


def build_simulation_html(payload: dict) -> str:
    """
    Build a self-contained 60 FPS HiDPI HTML5 Canvas Live 100G/400G SDN Data Centre Engine.
    Zero video playback controls: features click-to-cut/restore fiber cables, live chaos
    injection (Incast / Hotspot / Link Cut), real-time alpha/beta/gamma weight sliders,
    live Gbps oscilloscope & SVD/Laplacian telemetry, and an SDN event console.
    """
    data_json = json.dumps(payload)
    scenario_upper = payload["scenario"].upper()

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
    height: 952px;
    background: radial-gradient(circle at 52% 26%, #0d1834 0%, #060b1a 60%, #03060f 100%);
    border: 1px solid #1b2c52;
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(125, 211, 252, 0.12);
    position: relative;
  }

  .top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.14);
    background: rgba(6, 11, 26, 0.86);
    backdrop-filter: blur(8px);
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand-pills {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .live-dot-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    border: 1.5px solid #34d399;
    color: #6ee7b7;
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.08em;
    background: rgba(16, 185, 129, 0.12);
    box-shadow: 0 0 14px rgba(52, 211, 153, 0.22);
  }
  .live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 8px #34d399;
    animation: pulseDot 1.4s infinite ease-in-out;
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.78); }
  }
  .pill-title {
    padding: 4px 13px;
    border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.5);
    color: #f8fafc;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.05em;
    background: linear-gradient(90deg, rgba(56,189,248,0.14), rgba(99,102,241,0.12));
    font-variant-numeric: tabular-nums;
  }
  .fps-tag {
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(15, 25, 52, 0.9);
    border: 1px solid #243866;
    color: #94a3b8;
    font-size: 10px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
  }

  .strategy-bar {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .strat-btn {
    background: rgba(15, 25, 52, 0.85);
    border: 1px solid #243866;
    color: #94a3b8;
    padding: 5px 9px;
    border-radius: 8px;
    font-size: 10.5px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.16s ease;
  }
  .strat-btn:hover {
    border-color: #38bdf8;
    color: #e2e8f0;
  }
  .strat-btn.active {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.25), rgba(99, 102, 241, 0.28));
    border-color: #38bdf8;
    color: #ffffff;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.35);
  }
  .strat-btn.proposed.active {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.28), rgba(56, 189, 248, 0.28));
    border-color: #34d399;
    box-shadow: 0 0 14px rgba(52, 211, 153, 0.42);
  }

  .canvas-wrap {
    flex: 1;
    position: relative;
    width: 100%;
    min-height: 430px;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }

  .status-banner {
    position: absolute;
    top: 9px;
    left: 50%;
    transform: translateX(-50%);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    pointer-events: none;
    transition: all 0.2s ease;
    backdrop-filter: blur(6px);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .status-ok {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.55);
    color: #6ee7b7;
  }
  .status-warn {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.65);
    color: #fde68a;
  }
  .status-crit {
    background: rgba(239, 68, 68, 0.22);
    border: 1px solid rgba(255, 90, 95, 0.85);
    color: #fca5a5;
  }
  .interact-hint {
    position: absolute;
    bottom: 8px;
    left: 16px;
    font-size: 10.5px;
    color: #7dd3fc;
    background: rgba(8, 15, 34, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 4px 10px;
    border-radius: 7px;
    pointer-events: none;
  }
  .canvas-legend {
    position: absolute;
    bottom: 8px;
    right: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 10px;
    font-weight: 700;
    color: #cbd5e1;
    background: rgba(8, 15, 34, 0.84);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 4px 10px;
    border-radius: 7px;
    pointer-events: none;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  .leg-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  .tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(8, 15, 34, 0.95);
    border: 1px solid #38bdf8;
    border-radius: 10px;
    padding: 8px 11px;
    font-size: 11px;
    line-height: 1.48;
    color: #e2e8f0;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.65);
    display: none;
    z-index: 20;
    min-width: 190px;
  }
  .tooltip b { color: #7dd3fc; }

  .math-deck {
    height: 274px;
    display: grid;
    grid-template-columns: 1.22fr 1.22fr 1.02fr;
    gap: 10px;
    padding: 9px 16px;
    background: rgba(5, 10, 23, 0.92);
    border-top: 1px solid rgba(56, 189, 248, 0.16);
  }
  .math-card {
    background: linear-gradient(180deg, rgba(13, 23, 48, 0.90) 0%, rgba(8, 14, 31, 0.95) 100%);
    border: 1px solid #1f3361;
    border-radius: 12px;
    padding: 9px 12px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    position: relative;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 5px;
    gap: 6px;
  }
  .card-title {
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #7dd3fc;
    text-transform: uppercase;
  }
  .card-sub {
    font-size: 10px;
    font-weight: 700;
    color: #94a3b8;
    font-variant-numeric: tabular-nums;
  }

  .slider-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 6px;
    background: rgba(5, 10, 24, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.16);
    border-radius: 7px;
    padding: 5px 8px;
  }
  .slider-cell {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .slider-cell label {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 9.5px;
    font-weight: 700;
    color: #cbd5e1;
    display: flex;
    justify-content: space-between;
  }
  .slider-cell input[type="range"] {
    width: 100%;
    height: 4px;
    accent-color: #38bdf8;
    cursor: pointer;
  }

  .spine-eq-row {
    background: rgba(11, 20, 42, 0.85);
    border: 1px solid #223769;
    border-radius: 8px;
    padding: 5px 9px;
    margin-bottom: 5px;
    transition: border-color 0.2s ease;
  }
  .spine-eq-row.winner {
    border-color: #34d399;
    box-shadow: 0 0 12px rgba(52, 211, 153, 0.16);
  }
  .spine-eq-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 2px;
  }
  .spn-name { font-size: 10.5px; font-weight: 800; color: #e2e8f0; }
  .spn-cost {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 800;
    color: #38bdf8;
    font-variant-numeric: tabular-nums;
  }
  .spn-math {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 10px;
    color: #94a3b8;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .split-wrap { margin-top: auto; }
  .split-labels {
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    font-weight: 700;
    color: #cbd5e1;
    margin-bottom: 4px;
    font-variant-numeric: tabular-nums;
  }
  .split-bar {
    height: 10px;
    border-radius: 999px;
    background: #0a1226;
    overflow: hidden;
    display: flex;
    border: 1px solid #243b6b;
  }
  .split-s0 { height: 100%; background: linear-gradient(90deg, #38bdf8, #818cf8); }
  .split-s1 { height: 100%; background: linear-gradient(90deg, #10b981, #34d399); }

  .mini-canvas-box { flex: 1; width: 100%; min-height: 0; position: relative; }
  .eig-strip {
    display: flex;
    justify-content: space-between;
    gap: 4px;
    margin-top: 5px;
    padding-top: 5px;
    border-top: 1px solid rgba(56, 189, 248, 0.14);
  }
  .eig-chip {
    flex: 1;
    text-align: center;
    background: rgba(6, 12, 28, 0.85);
    border: 1px solid #1e315c;
    border-radius: 6px;
    padding: 3px 2px;
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 9.5px;
    color: #94a3b8;
    font-variant-numeric: tabular-nums;
  }
  .eig-chip.fiedler {
    border-color: #34d399;
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.14);
    font-weight: 800;
  }

  .sdn-console {
    padding: 9px 16px 11px 16px;
    background: rgba(4, 8, 20, 0.97);
    border-top: 1px solid rgba(56, 189, 248, 0.16);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .console-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .chaos-group {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .chaos-btn {
    padding: 6px 11px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.03em;
    cursor: pointer;
    border: 1px solid transparent;
    transition: transform 0.1s ease, box-shadow 0.15s ease;
  }
  .chaos-btn:active { transform: scale(0.96); }
  .btn-incast {
    background: rgba(255, 90, 95, 0.16);
    border-color: rgba(255, 90, 95, 0.65);
    color: #fca5a5;
  }
  .btn-incast:hover { box-shadow: 0 0 14px rgba(255, 90, 95, 0.35); }
  .btn-hotspot {
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(251, 191, 36, 0.65);
    color: #fde68a;
  }
  .btn-hotspot:hover { box-shadow: 0 0 14px rgba(251, 191, 36, 0.32); }
  .btn-cut {
    background: rgba(168, 85, 247, 0.16);
    border-color: rgba(192, 132, 252, 0.65);
    color: #e9d5ff;
  }
  .btn-cut:hover { box-shadow: 0 0 14px rgba(192, 132, 252, 0.35); }
  .btn-heal {
    background: rgba(16, 185, 129, 0.15);
    border-color: rgba(52, 211, 153, 0.6);
    color: #6ee7b7;
  }
  .btn-heal:hover { box-shadow: 0 0 14px rgba(52, 211, 153, 0.35); }

  .hud-metrics {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .hud-item { display: flex; flex-direction: column; align-items: flex-end; }
  .hud-lbl { font-size: 9px; color: #64748b; font-weight: 700; letter-spacing: 0.08em; }
  .hud-val {
    font-size: 12.5px;
    font-weight: 800;
    color: #f8fafc;
    font-variant-numeric: tabular-nums;
  }
  .delta-badge {
    padding: 4px 10px;
    border-radius: 8px;
    font-size: 10.5px;
    font-weight: 700;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.45);
    color: #6ee7b7;
    font-variant-numeric: tabular-nums;
  }

  .event-log {
    height: 62px;
    background: #050b1c;
    border: 1px solid #1a2c54;
    border-radius: 8px;
    padding: 5px 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    gap: 2px;
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 10.5px;
  }
  .log-line { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #94a3b8; }
  .log-line .ts { color: #475569; margin-right: 6px; }
  .log-line .tag-ok { color: #34d399; font-weight: 700; margin-right: 6px; }
  .log-line .tag-warn { color: #fbbf24; font-weight: 700; margin-right: 6px; }
  .log-line .tag-crit { color: #ff5a5f; font-weight: 700; margin-right: 6px; }
  .log-line .tag-info { color: #38bdf8; font-weight: 700; margin-right: 6px; }
</style>
</head>
<body>
<div class="stage-shell">
  <div class="top-bar">
    <div class="brand-pills">
      <span class="live-dot-pill"><span class="live-dot"></span>LIVE 100G/400G SDN · __SCENARIO_UPPER__</span>
      <span class="pill-title" id="reqBanner">100G CLOS FABRIC · REAL-TIME TELEMETRY</span>
      <span class="fps-tag" id="fpsBadge">60 FPS</span>
    </div>
    <div class="strategy-bar" id="strategyBar"></div>
  </div>

  <div class="canvas-wrap" id="canvasWrap">
    <div class="status-banner status-ok" id="statusBanner">INITIALIZING LIVE SDN CONTROLLER...</div>
    <div class="interact-hint">Interactive 100GbE Fabric: Click any Leaf↔Spine optical fiber to cut / restore link live</div>
    <div class="canvas-legend">
      <span class="leg-item"><span class="leg-dot" style="background:#38bdf8;"></span>Nominal (&lt;58%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#fbbf24;"></span>Medium (58–85%)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#ff5a5f;"></span>Critical (&gt;85%)</span>
      <span class="leg-item"><span style="color:#34d399;">★</span>Primary Spine</span>
      <span class="leg-item"><span style="color:#ff5a5f;">✕</span>Faulted (28G)</span>
    </div>
    <div class="tooltip" id="tooltip"></div>
    <canvas id="simCanvas"></canvas>
  </div>

  <div class="math-deck">
    <div class="math-card">
      <div class="card-head">
        <span class="card-title">Live Path Cost C(p) = α·Û + β·D + γ·S</span>
        <span class="card-sub" id="costModeLbl">ADAPTIVE WCMP</span>
      </div>

      <div class="slider-row">
        <div class="slider-cell">
          <label><span>α Util</span><span id="lblAlpha">0.55</span></label>
          <input type="range" id="rngAlpha" min="0.05" max="1.00" step="0.05" value="0.55" />
        </div>
        <div class="slider-cell">
          <label><span>β Delay</span><span id="lblBeta">0.30</span></label>
          <input type="range" id="rngBeta" min="0.05" max="1.00" step="0.05" value="0.30" />
        </div>
        <div class="slider-cell">
          <label><span>γ Spec λ₂</span><span id="lblGamma">0.20</span></label>
          <input type="range" id="rngGamma" min="0.00" max="0.80" step="0.05" value="0.20" />
        </div>
      </div>

      <div class="spine-eq-row" id="rowSpn0">
        <div class="spine-eq-top">
          <span class="spn-name">PATH → SPN-0 (100GbE)</span>
          <span class="spn-cost" id="costSpn0">C = 0.000</span>
        </div>
        <div class="spn-math" id="mathSpn0">0.55(0.00) + 0.30(0.00) + 0.20(0.00)</div>
      </div>

      <div class="spine-eq-row" id="rowSpn1">
        <div class="spine-eq-top">
          <span class="spn-name">PATH → SPN-1 (100GbE)</span>
          <span class="spn-cost" id="costSpn1">C = 0.000</span>
        </div>
        <div class="spn-math" id="mathSpn1">0.55(0.00) + 0.30(0.00) + 0.20(0.00)</div>
      </div>

      <div class="split-wrap">
        <div class="split-labels">
          <span id="splitLbl0" style="color:#7dd3fc;">SPN-0 WCMP: 50.0%</span>
          <span id="splitLbl1" style="color:#6ee7b7;">SPN-1 WCMP: 50.0%</span>
        </div>
        <div class="split-bar">
          <div class="split-s0" id="splitBar0" style="width:50%;"></div>
          <div class="split-s1" id="splitBar1" style="width:50%;"></div>
        </div>
      </div>
    </div>

    <div class="math-card">
      <div class="card-head">
        <span class="card-title" id="scopeTitle">Live GRU Forecast Oscilloscope (Gbps)</span>
        <span class="card-sub" id="scopeErr">|y - ŷ| = 0.0 Gbps</span>
      </div>
      <div class="mini-canvas-box" id="scopeWrap">
        <canvas id="scopeCanvas"></canvas>
      </div>
    </div>

    <div class="math-card">
      <div class="card-head">
        <span class="card-title">Live SVD (T ≈ UₖΣₖVₖᵀ) & L = D - A</span>
        <span class="card-sub" id="svdEnergyLbl">Top-k: 93.2%</span>
      </div>
      <div class="mini-canvas-box" id="specWrap">
        <canvas id="specCanvas"></canvas>
      </div>
      <div class="eig-strip">
        <div class="eig-chip" id="eig0">λ₁ 0.00</div>
        <div class="eig-chip fiedler" id="eig1">λ₂ 0.00</div>
        <div class="eig-chip" id="eig2">λ₃ 0.00</div>
        <div class="eig-chip" id="eig3">λ₄ 0.00</div>
        <div class="eig-chip" id="eig4">λ₅ 0.00</div>
      </div>
    </div>
  </div>

  <div class="sdn-console">
    <div class="console-top">
      <div class="chaos-group">
        <button class="chaos-btn btn-incast" id="btnIncast">⚡ Inject 65G Incast Storm</button>
        <button class="chaos-btn btn-hotspot" id="btnHotspot">🔥 Trigger Rack Hotspot</button>
        <button class="chaos-btn btn-cut" id="btnCutRandom">✂️ Cut Random 100G Link</button>
        <button class="chaos-btn btn-heal" id="btnRestore">🛡️ Restore Fabric</button>
      </div>
      <div class="hud-metrics">
        <div class="delta-badge" id="deltaBadge">vs Shortest-Path: --</div>
        <div class="hud-item">
          <span class="hud-lbl">PEAK UTIL</span>
          <span class="hud-val" id="valPeak">--%</span>
        </div>
        <div class="hud-item">
          <span class="hud-lbl">p95 DELAY</span>
          <span class="hud-val" id="valDelay">-- ms</span>
        </div>
        <div class="hud-item">
          <span class="hud-lbl">FCT</span>
          <span class="hud-val" id="valFct">-- ms</span>
        </div>
        <div class="hud-item">
          <span class="hud-lbl">DROP RATE</span>
          <span class="hud-val" id="valDrop">--%</span>
        </div>
        <div class="hud-item">
          <span class="hud-lbl">FIEDLER λ₂</span>
          <span class="hud-val" id="valFiedler">--</span>
        </div>
      </div>
    </div>
    <div class="event-log" id="eventLog"></div>
  </div>
</div>

<script>
const SIM = __PAYLOAD_JSON__;
const STRATEGIES = SIM.strategy_names;
const SVD_RANK = SIM.svd_rank;
const MAX_T = SIM.num_steps - 1;
const LINK_CAP_GBPS = SIM.link_cap_gbps || 100.0;

let activeStrat = SIM.default_strategy;
let liveAlpha = SIM.alpha;
let liveBeta = SIM.beta;
let liveGamma = SIM.gamma;
let frameFloat = SIM.start_step || 45;

// Track backend-degraded links separately from user-added cuts so physics never double-penalizes
const backendDegraded = new Set(SIM.timelines[activeStrat][0]?.degraded_keys || []);
const cutCables = new Set(backendDegraded);
let stormIncast = 0.0;
let stormHotspot = 0.0;
let lastAutoLogTime = 0;

const elReqBanner = document.getElementById("reqBanner");
const elFpsBadge = document.getElementById("fpsBadge");
const elStatusBanner = document.getElementById("statusBanner");
const elTooltip = document.getElementById("tooltip");
const elDeltaBadge = document.getElementById("deltaBadge");
const elValPeak = document.getElementById("valPeak");
const elValDelay = document.getElementById("valDelay");
const elValFct = document.getElementById("valFct");
const elValDrop = document.getElementById("valDrop");
const elValFiedler = document.getElementById("valFiedler");
const elEventLog = document.getElementById("eventLog");
const elCostMode = document.getElementById("costModeLbl");

const elRngAlpha = document.getElementById("rngAlpha");
const elRngBeta = document.getElementById("rngBeta");
const elRngGamma = document.getElementById("rngGamma");
const elLblAlpha = document.getElementById("lblAlpha");
const elLblBeta = document.getElementById("lblBeta");
const elLblGamma = document.getElementById("lblGamma");

elRngAlpha.value = liveAlpha; elLblAlpha.textContent = liveAlpha.toFixed(2);
elRngBeta.value = liveBeta; elLblBeta.textContent = liveBeta.toFixed(2);
elRngGamma.value = liveGamma; elLblGamma.textContent = liveGamma.toFixed(2);

const elRowSpn0 = document.getElementById("rowSpn0");
const elRowSpn1 = document.getElementById("rowSpn1");
const elCostSpn0 = document.getElementById("costSpn0");
const elCostSpn1 = document.getElementById("costSpn1");
const elMathSpn0 = document.getElementById("mathSpn0");
const elMathSpn1 = document.getElementById("mathSpn1");
const elSplitLbl0 = document.getElementById("splitLbl0");
const elSplitLbl1 = document.getElementById("splitLbl1");
const elSplitBar0 = document.getElementById("splitBar0");
const elSplitBar1 = document.getElementById("splitBar1");

const elScopeTitle = document.getElementById("scopeTitle");
const elScopeErr = document.getElementById("scopeErr");
const elSvdEnergy = document.getElementById("svdEnergyLbl");
const elEigs = [0, 1, 2, 3, 4].map(i => document.getElementById(`eig${i}`));
elScopeTitle.textContent = `Live ${SIM.forecaster} Forecast Oscilloscope (Gbps)`;

const logEntries = [];
function pushLog(tagClass, tagText, msg) {
  const now = new Date();
  const ts = now.toTimeString().split(" ")[0] + "." + String(now.getMilliseconds()).padStart(3, "0").slice(0, 2);
  logEntries.push(`<div class="log-line"><span class="ts">[${ts}]</span><span class="${tagClass}">${tagText}</span>${msg}</div>`);
  if (logEntries.length > 3) logEntries.shift();
  elEventLog.innerHTML = logEntries.join("");
}

pushLog("tag-ok", "[SDN-BOOT]", `100GbE/400GbE Leaf-Spine Fabric online (${SIM.scenario}) · ${SIM.forecaster} + Spectral λ₂ active`);

elRngAlpha.oninput = () => {
  liveAlpha = parseFloat(elRngAlpha.value);
  elLblAlpha.textContent = liveAlpha.toFixed(2);
  pushLog("tag-info", "[COST-TUNE]", `Updated α=${liveAlpha.toFixed(2)} β=${liveBeta.toFixed(2)} γ=${liveGamma.toFixed(2)} — WCMP weights recomputed live`);
};
elRngBeta.oninput = () => {
  liveBeta = parseFloat(elRngBeta.value);
  elLblBeta.textContent = liveBeta.toFixed(2);
  pushLog("tag-info", "[COST-TUNE]", `Updated α=${liveAlpha.toFixed(2)} β=${liveBeta.toFixed(2)} γ=${liveGamma.toFixed(2)} — delay penalty updated`);
};
elRngGamma.oninput = () => {
  liveGamma = parseFloat(elRngGamma.value);
  elLblGamma.textContent = liveGamma.toFixed(2);
  pushLog("tag-info", "[SPECTRAL-λ2]", `Laplacian spectral weight γ=${liveGamma.toFixed(2)} — spine connectivity balance updated`);
};

const stratBar = document.getElementById("strategyBar");
STRATEGIES.forEach(name => {
  const btn = document.createElement("button");
  btn.className = "strat-btn" + (name.includes("Proposed") ? " proposed" : "") + (name === activeStrat ? " active" : "");
  const shortLbl = name
    .replace(" (Proposed)", " ★")
    .replace(" (Ablation)", "")
    .replace(" (5-Tuple Hash)", "")
    .replace("Load-Aware ", "");
  btn.textContent = shortLbl;
  btn.onclick = () => {
    activeStrat = name;
    document.querySelectorAll(".strat-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    elCostMode.textContent = name === "Shortest-Path" ? "STATIC 1-PATH" : (name.startsWith("ECMP") ? "5-TUPLE HASH" : "ADAPTIVE WCMP");
    pushLog("tag-ok", "[POLICY-SWAP]", `OpenFlow OFPGT_SELECT group table switched → ${name}`);
  };
  stratBar.appendChild(btn);
});

document.getElementById("btnIncast").onclick = () => {
  stormIncast = 1.0;
  pushLog("tag-crit", "[INCAST-STORM]", "Many-to-one aggregator surge injected on TOR-3 → H-7 (+65 Gbps elephant burst)");
};
document.getElementById("btnHotspot").onclick = () => {
  stormHotspot = 1.0;
  pushLog("tag-warn", "[HOTSPOT-INJ]", "East-West rack hotspot triggered across TOR-2 & TOR-3 100GbE uplinks");
};
document.getElementById("btnCutRandom").onclick = () => {
  const leafSpineKeys = [];
  for (let j = 0; j < 4; j++) {
    for (let s = 0; s < 2; s++) {
      const k = `TOR-${j}|SPN-${s}`;
      if (!cutCables.has(k)) leafSpineKeys.push(k);
    }
  }
  if (leafSpineKeys.length > 0) {
    const pick = leafSpineKeys[Math.floor(Math.random() * leafSpineKeys.length)];
    cutCables.add(pick);
    pushLog("tag-crit", "[FIBER-CUT]", `100GbE optical link ${pick.replace("|", " ↔ ")} degraded/severed! Recomputing L = D - A`);
  } else {
    pushLog("tag-warn", "[FIBER-CUT]", "All Leaf↔Spine fibers already faulted — click Restore Fabric");
  }
};
document.getElementById("btnRestore").onclick = () => {
  cutCables.clear();
  stormIncast = 0.0;
  stormHotspot = 0.0;
  pushLog("tag-ok", "[FABRIC-HEAL]", "All optical fibers restored to 100GbE & injected traffic bursts cleared");
};

const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("canvasWrap");

const scopeCanvas = document.getElementById("scopeCanvas");
const scopeCtx = scopeCanvas.getContext("2d");
const scopeWrap = document.getElementById("scopeWrap");

const specCanvas = document.getElementById("specCanvas");
const specCtx = specCanvas.getContext("2d");
const specWrap = document.getElementById("specWrap");

let W = 1200, H = 440, SW = 400, SH = 180, VW = 340, VH = 140;
const DPR = window.devicePixelRatio || 1;

function resize() {
  const rect = wrap.getBoundingClientRect();
  W = Math.max(640, rect.width);
  H = Math.max(350, rect.height);
  canvas.width = W * DPR;
  canvas.height = H * DPR;
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

  const sr = scopeWrap.getBoundingClientRect();
  SW = Math.max(220, sr.width);
  SH = Math.max(120, sr.height);
  scopeCanvas.width = SW * DPR;
  scopeCanvas.height = SH * DPR;
  scopeCtx.setTransform(DPR, 0, 0, DPR, 0, 0);

  const vr = specWrap.getBoundingClientRect();
  VW = Math.max(200, vr.width);
  VH = Math.max(100, vr.height);
  specCanvas.width = VW * DPR;
  specCanvas.height = VH * DPR;
  specCtx.setTransform(DPR, 0, 0, DPR, 0, 0);
}
window.addEventListener("resize", resize);

function sx(vx) { return (vx / 1200) * W; }
function sy(vy) { return (vy / 500) * H; }

const NODES = {};
for (let i = 0; i < 8; i++) {
  NODES[`H-${i}`] = { id: `H-${i}`, role: "host", x: 100, y: 58 + i * 54, w: 72, h: 32 };
}
for (let j = 0; j < 4; j++) {
  NODES[`TOR-${j}`] = { id: `TOR-${j}`, role: "leaf", x: 355, y: 88 + j * 108, w: 108, h: 44 };
}
NODES["SPN-0"] = { id: "SPN-0", role: "spine", x: 665, y: 158, w: 124, h: 118 };
NODES["SPN-1"] = { id: "SPN-1", role: "spine", x: 665, y: 342, w: 124, h: 118 };
NODES["DC-CLUSTER"] = { id: "DC-CLUSTER", role: "db", x: 1020, y: 345, w: 132, h: 120 };

const CABLES = [];
for (let i = 0; i < 8; i++) {
  const tor = `TOR-${Math.floor(i / 2)}`;
  CABLES.push({ from: `H-${i}`, to: tor, tier: "host-leaf", key: `H-${i}|${tor}` });
}
for (let j = 0; j < 4; j++) {
  for (let s = 0; s < 2; s++) {
    CABLES.push({ from: `TOR-${j}`, to: `SPN-${s}`, tier: "leaf-spine", key: `TOR-${j}|SPN-${s}` });
  }
}
CABLES.push({ from: "SPN-0", to: "DC-CLUSTER", tier: "trunk", key: "SPN-0|DC" });
CABLES.push({ from: "SPN-1", to: "DC-CLUSTER", tier: "trunk", key: "SPN-1|DC" });

const PACKETS = [];
CABLES.forEach((c, cIdx) => {
  const count = c.tier === "trunk" ? 9 : (c.tier === "leaf-spine" ? 6 : 4);
  for (let k = 0; k < count; k++) {
    PACKETS.push({
      cIdx,
      t: Math.random(),
      speed: 0.26 + Math.random() * 0.14,
      size: c.tier === "trunk" ? 4.0 : 3.0
    });
  }
});
const SPARKS = [];

let smoothGauge = 25;
let mouseX = -999, mouseY = -999;
let hoveredCableIdx = -1;

function cubicBezier(p0, p1, p2, p3, t) {
  const mt = 1 - t;
  return {
    x: mt*mt*mt*p0.x + 3*mt*mt*t*p1.x + 3*mt*t*t*p2.x + t*t*t*p3.x,
    y: mt*mt*mt*p0.y + 3*mt*mt*t*p1.y + 3*mt*t*t*p2.y + t*t*t*p3.y
  };
}

function distToBezier(mx, my, curve) {
  let minD = 9999;
  for (let i = 1; i <= 11; i++) {
    const pt = cubicBezier(curve.p0, curve.p1, curve.p2, curve.p3, i / 12);
    const d = Math.hypot(mx - pt.x, my - pt.y);
    if (d < minD) minD = d;
  }
  return minD;
}

canvas.addEventListener("mousemove", e => {
  const r = canvas.getBoundingClientRect();
  mouseX = e.clientX - r.left;
  mouseY = e.clientY - r.top;
});
canvas.addEventListener("mouseleave", () => {
  mouseX = -999; mouseY = -999;
  hoveredCableIdx = -1;
  elTooltip.style.display = "none";
});
canvas.addEventListener("click", () => {
  if (hoveredCableIdx >= 0) {
    const c = CABLES[hoveredCableIdx];
    if (c.tier === "leaf-spine") {
      if (cutCables.has(c.key)) {
        cutCables.delete(c.key);
        pushLog("tag-ok", "[FIBER-HEAL]", `Restored 100GbE link ${c.from} ↔ ${c.to} to full optical headroom`);
      } else {
        cutCables.add(c.key);
        pushLog("tag-crit", "[FIBER-CUT]", `Severed/degraded 100GbE ${c.from} ↔ ${c.to} live! ${activeStrat} recomputing...`);
      }
    }
  }
});

const lerp = (v0, v1, a) => v0 + (v1 - v0) * a;

function getBaseFrame(stratName, fFloat) {
  const arr = SIM.timelines[stratName];
  const safeF = Math.max(0, Math.min(arr.length - 1, Number.isFinite(fFloat) ? fFloat : 0));
  const i0 = Math.floor(safeF);
  const i1 = Math.min(arr.length - 1, i0 + 1);
  const a = safeF - i0;
  const f0 = arr[i0], f1 = arr[i1];

  const cableUtil = {};
  const cableGbps = {};
  for (const k in f0.cable_util) {
    cableUtil[k] = lerp(f0.cable_util[k], f1.cable_util[k], a);
    cableGbps[k] = lerp(f0.cable_gbps[k], f1.cable_gbps[k], a);
  }
  const eigs = f0.eigs.map((v, idx) => lerp(v, f1.eigs[idx], a));

  return {
    step: i0,
    peak_util: lerp(f0.peak_util, f1.peak_util, a),
    mean_util: lerp(f0.mean_util, f1.mean_util, a),
    p95_delay: lerp(f0.p95_delay, f1.p95_delay, a),
    fct_ms: lerp(f0.fct_ms, f1.fct_ms, a),
    drop_rate: lerp(f0.drop_rate, f1.drop_rate, a),
    throughput: lerp(f0.throughput, f1.throughput, a),
    fiedler: lerp(f0.fiedler, f1.fiedler, a),
    total_gbps: lerp(f0.total_gbps, f1.total_gbps, a),
    spn0_u: lerp(f0.spn0_u, f1.spn0_u, a),
    spn1_u: lerp(f0.spn1_u, f1.spn1_u, a),
    spn0_d: lerp(f0.spn0_d, f1.spn0_d, a),
    spn1_d: lerp(f0.spn1_d, f1.spn1_d, a),
    spn0_s: lerp(f0.spn0_s, f1.spn0_s, a),
    spn1_s: lerp(f0.spn1_s, f1.spn1_s, a),
    spn0_cost: lerp(f0.spn0_cost, f1.spn0_cost, a),
    spn1_cost: lerp(f0.spn1_cost, f1.spn1_cost, a),
    spn0_share: lerp(f0.spn0_share, f1.spn0_share, a),
    spn1_share: lerp(f0.spn1_share, f1.spn1_share, a),
    offered_peak: lerp(f0.offered_peak, f1.offered_peak, a),
    pred_peak: lerp(f0.pred_peak, f1.pred_peak, a),
    active_peak: lerp(f0.active_peak, f1.active_peak, a),
    eigs,
    cable_util: cableUtil,
    cable_gbps: cableGbps
  };
}

function computeLiveState(stratName, fFloat) {
  const fd = getBaseFrame(stratName, fFloat);

  // Delta cuts relative to backend initial state
  let extraCutS0 = 0, extraCutS1 = 0;
  let healedS0 = 0, healedS1 = 0;
  cutCables.forEach(k => {
    if (!backendDegraded.has(k)) {
      if (k.endsWith("|SPN-0")) extraCutS0++;
      if (k.endsWith("|SPN-1")) extraCutS1++;
    }
  });
  backendDegraded.forEach(k => {
    if (!cutCables.has(k)) {
      if (k.endsWith("|SPN-0")) healedS0++;
      if (k.endsWith("|SPN-1")) healedS1++;
    }
  });

  const weightsChanged =
    Math.abs(liveAlpha - SIM.alpha) > 0.005 ||
    Math.abs(liveBeta - SIM.beta) > 0.005 ||
    Math.abs(liveGamma - SIM.gamma) > 0.005;
  const isPerturbed =
    extraCutS0 > 0 || extraCutS1 > 0 || healedS0 > 0 || healedS1 > 0 ||
    stormIncast > 0.01 || stormHotspot > 0.01 || weightsChanged;

  if (!isPerturbed) {
    return fd;
  }

  // Apply live chaos storm boosts (Gbps scale)
  if (stormIncast > 0.01) {
    fd.cable_util["H-7|TOR-3"] = (fd.cable_util["H-7|TOR-3"] || 0.3) + 0.65 * stormIncast;
    fd.cable_util["H-6|TOR-3"] = (fd.cable_util["H-6|TOR-3"] || 0.3) + 0.32 * stormIncast;
    fd.cable_util["TOR-3|SPN-0"] = (fd.cable_util["TOR-3|SPN-0"] || 0.3) + 0.50 * stormIncast;
    fd.cable_util["TOR-3|SPN-1"] = (fd.cable_util["TOR-3|SPN-1"] || 0.3) + 0.50 * stormIncast;
    fd.total_gbps += 65.0 * stormIncast;
    fd.offered_peak += 65.0 * stormIncast;
    fd.pred_peak += 61.0 * stormIncast;
  }
  if (stormHotspot > 0.01) {
    ["TOR-2|SPN-0", "TOR-2|SPN-1", "TOR-3|SPN-0", "TOR-3|SPN-1", "H-4|TOR-2", "H-5|TOR-2"].forEach(k => {
      fd.cable_util[k] = (fd.cable_util[k] || 0.3) + 0.42 * stormHotspot;
    });
    fd.total_gbps += 48.0 * stormHotspot;
    fd.offered_peak += 48.0 * stormHotspot;
    fd.pred_peak += 45.0 * stormHotspot;
  }

  // Recompute spine terms under live perturbations
  fd.spn0_u = Math.max(0.15, Math.min(1.65, fd.spn0_u + (extraCutS0 - healedS0 * 0.6) * 0.28 + 0.32 * stormIncast + 0.24 * stormHotspot));
  fd.spn1_u = Math.max(0.15, Math.min(1.65, fd.spn1_u + (extraCutS1 - healedS1 * 0.6) * 0.28 + 0.32 * stormIncast + 0.24 * stormHotspot));
  fd.spn0_d = 0.10 / Math.max(1.0 - Math.min(fd.spn0_u, 0.93), 0.07);
  fd.spn1_d = 0.10 / Math.max(1.0 - Math.min(fd.spn1_u, 0.93), 0.07);
  const maxS = Math.max(fd.spn0_u, fd.spn1_u, 0.05);
  fd.spn0_s = fd.spn0_u / maxS;
  fd.spn1_s = fd.spn1_u / maxS;

  const effGamma = stratName.includes("Spectral") ? liveGamma : 0.0;
  fd.spn0_cost = liveAlpha * fd.spn0_u + liveBeta * fd.spn0_d + effGamma * fd.spn0_s;
  fd.spn1_cost = liveAlpha * fd.spn1_u + liveBeta * fd.spn1_d + effGamma * fd.spn1_s;

  if (stratName === "Shortest-Path") {
    fd.spn0_share = 96.0;
    fd.spn1_share = 4.0;
  } else if (stratName.startsWith("ECMP")) {
    fd.spn0_share = 52.0;
    fd.spn1_share = 48.0;
  } else {
    const power = stratName.includes("Proposed") ? 3.0 : (stratName.includes("Predictive") ? 2.4 : (stratName.includes("Spectral") ? 2.1 : 1.6));
    const w0 = 1.0 / Math.pow(Math.max(fd.spn0_cost, 0.05), power);
    const w1 = 1.0 / Math.pow(Math.max(fd.spn1_cost, 0.05), power);
    fd.spn0_share = (w0 / (w0 + w1)) * 100.0;
    fd.spn1_share = 100.0 - fd.spn0_share;
  }

  // Apply live routing split + cut/heal physics onto leaf-spine cables
  let totalUtil = 0, cableCount = 0, maxU = 0, excessSum = 0, offeredSum = 0;
  for (let j = 0; j < 4; j++) {
    const k0 = `TOR-${j}|SPN-0`;
    const k1 = `TOR-${j}|SPN-1`;

    // Normalize out backend degradation if user healed it
    let base0 = fd.cable_util[k0] || 0.2;
    let base1 = fd.cable_util[k1] || 0.2;
    if (backendDegraded.has(k0) && !cutCables.has(k0)) base0 *= 0.35;
    if (backendDegraded.has(k1) && !cutCables.has(k1)) base1 *= 0.35;

    const combined = base0 + base1;
    let u0 = combined * (fd.spn0_share / 100.0);
    let u1 = combined * (fd.spn1_share / 100.0);

    const c0Cut = cutCables.has(k0);
    const c1Cut = cutCables.has(k1);
    if (c0Cut && !c1Cut) {
      if (stratName === "Shortest-Path" || stratName.startsWith("ECMP")) {
        u0 *= 2.55;
      } else {
        const offload = stratName.includes("Proposed") ? 0.86 : (stratName.includes("Predictive") ? 0.76 : (stratName.includes("Spectral") ? 0.72 : 0.56));
        u1 += u0 * offload;
        u0 = u0 * (1.0 - offload) * 2.1;
      }
    } else if (c1Cut && !c0Cut) {
      if (stratName === "Shortest-Path" || stratName.startsWith("ECMP")) {
        u1 *= 2.55;
      } else {
        const offload = stratName.includes("Proposed") ? 0.86 : (stratName.includes("Predictive") ? 0.76 : (stratName.includes("Spectral") ? 0.72 : 0.56));
        u0 += u1 * offload;
        u1 = u1 * (1.0 - offload) * 2.1;
      }
    } else if (c0Cut && c1Cut) {
      u0 *= 2.2;
      u1 *= 2.2;
    }

    fd.cable_util[k0] = u0;
    fd.cable_util[k1] = u1;
    fd.cable_gbps[k0] = u0 * (c0Cut ? 28.0 : LINK_CAP_GBPS);
    fd.cable_gbps[k1] = u1 * (c1Cut ? 28.0 : LINK_CAP_GBPS);
  }

  const spnTrunkBase = (fd.cable_util["SPN-0|DC"] || 0.25) + (fd.cable_util["SPN-1|DC"] || 0.25);
  fd.cable_util["SPN-0|DC"] = spnTrunkBase * (fd.spn0_share / 100.0);
  fd.cable_util["SPN-1|DC"] = spnTrunkBase * (fd.spn1_share / 100.0);

  Object.keys(fd.cable_util).forEach(k => {
    const u = fd.cable_util[k];
    totalUtil += u;
    cableCount += 1;
    if (u > maxU) maxU = u;
    offeredSum += u;
    if (u > 1.0) excessSum += (u - 1.0);
  });

  fd.peak_util = maxU * 100.0;
  fd.mean_util = (totalUtil / Math.max(cableCount, 1)) * 100.0;
  fd.active_peak = maxU * LINK_CAP_GBPS;
  fd.drop_rate = offeredSum > 0 ? Math.min(48.0, (excessSum / offeredSum) * 100.0 * 1.45) : 0.0;
  fd.p95_delay = 0.095 / Math.max(1.0 - Math.min(maxU * 0.92, 0.965), 0.035);
  fd.fct_ms = 0.32 + fd.p95_delay * 1.35 + fd.drop_rate * 0.42;

  const netCutDelta = (extraCutS0 + extraCutS1) - (healedS0 + healedS1);
  const cutPenalty = netCutDelta * (stratName.includes("Spectral") ? 0.016 : 0.028);
  const stormPenalty = (stormIncast * 0.022 + stormHotspot * 0.016) * (stratName.includes("Spectral") ? 0.55 : 1.0);
  fd.fiedler = Math.max(0.015, Math.min(0.45, fd.fiedler - cutPenalty - stormPenalty));
  fd.eigs[1] = fd.fiedler;
  fd.eigs[2] = Math.max(fd.fiedler + 0.04, fd.eigs[2] - cutPenalty * 0.8);

  return fd;
}

function getSvdData(fFloat) {
  const arr = SIM.svd_timeline;
  const i0 = Math.floor(fFloat);
  const i1 = Math.min(arr.length - 1, i0 + 1);
  const a = fFloat - i0;
  const s0 = arr[i0], s1 = arr[i1];
  const boost = 1.0 + 0.45 * stormIncast + 0.35 * stormHotspot;
  return {
    sv: s0.sv.map((v, idx) => lerp(v, s1.sv[idx], a) * (idx === 0 ? boost : 1 + 0.15 * (boost - 1))),
    energy_pct: Math.min(99.5, lerp(s0.energy_pct, s1.energy_pct, a) + 2.5 * (stormIncast + stormHotspot)),
    rmse: lerp(s0.rmse, s1.rmse, a) * (1 + 0.25 * stormIncast)
  };
}

const MIN_LOOP_T = Math.min(14, Math.max(0, MAX_T - 2));
const SCOPE_LEN = 96;
const scopeBuf = [];
for (let i = 0; i < SCOPE_LEN; i++) {
  const tSeed = Math.max(0, Math.min(MAX_T, frameFloat - (SCOPE_LEN - i) * 0.45));
  const sfd = computeLiveState(activeStrat, tSeed);
  scopeBuf.push({ offered: sfd.offered_peak, pred: sfd.pred_peak, active: sfd.active_peak });
}

function utilColor(u) {
  if (u >= 0.85) return "#ff5a5f";
  if (u >= 0.58) return "#fbbf24";
  return "#38bdf8";
}

function roundRect(targetCtx, x, y, w, h, r) {
  targetCtx.beginPath();
  targetCtx.moveTo(x + r, y);
  targetCtx.arcTo(x + w, y, x + w, y + h, r);
  targetCtx.arcTo(x + w, y + h, x, y + h, r);
  targetCtx.arcTo(x, y + h, x, y, r);
  targetCtx.arcTo(x, y, x + w, y, r);
  targetCtx.closePath();
}

function drawBackgroundGrid() {
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.045)";
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 36) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = 0; y < H; y += 36) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }
  ctx.font = "700 10px Inter, sans-serif";
  ctx.fillStyle = "rgba(148, 163, 184, 0.58)";
  ctx.textAlign = "center";
  ctx.fillText("100GbE COMPUTE HOSTS", sx(100), sy(24));
  ctx.fillText("LEAF ToR SWITCHES (100GbE)", sx(355), sy(24));
  ctx.fillText("CORE SPINE FABRIC (400G TRUNK)", sx(665), sy(24));
  ctx.fillText("DATA CENTRE CLUSTER", sx(1020), sy(24));
  ctx.restore();
}

function drawHostCard(node, util) {
  const cx = sx(node.x), cy = sy(node.y);
  const w = sx(node.w), h = sy(node.h);
  const x = cx - w / 2, y = cy - h / 2;

  ctx.save();
  const col = utilColor(util);
  ctx.shadowColor = col;
  ctx.shadowBlur = util > 0.7 ? 12 : 5;
  const grad = ctx.createLinearGradient(x, y, x + w, y + h);
  grad.addColorStop(0, "#0f1c3d");
  grad.addColorStop(1, "#081026");
  roundRect(ctx, x, y, w, h, 7);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = 1.3;
  ctx.strokeStyle = util >= 0.85 ? "#ff5a5f" : "rgba(56, 189, 248, 0.55)";
  ctx.stroke();

  ctx.shadowBlur = 0;
  ctx.strokeStyle = "#7dd3fc";
  ctx.lineWidth = 1.1;
  roundRect(ctx, x + 7, y + h * 0.24, h * 0.52, h * 0.52, 3);
  ctx.stroke();
  ctx.beginPath();
  const px = x + 7 + h * 0.20, py = y + h * 0.37;
  ctx.moveTo(px, py);
  ctx.lineTo(px + h * 0.16, y + h * 0.50);
  ctx.lineTo(px, y + h * 0.63);
  ctx.closePath();
  ctx.fillStyle = "#38bdf8";
  ctx.fill();

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "700 10.5px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(node.id, x + 13 + h * 0.52, cy);
  ctx.restore();
}

function drawTorSwitch(node, util, timeSec) {
  const cx = sx(node.x), cy = sy(node.y);
  const w = sx(node.w), h = sy(node.h);
  const x = cx - w / 2, y = cy - h / 2;
  const col = utilColor(util);

  ctx.save();
  ctx.shadowColor = col;
  ctx.shadowBlur = util >= 0.8 ? 16 : 7;
  const grad = ctx.createLinearGradient(x, y, x, y + h);
  grad.addColorStop(0, "#17254a");
  grad.addColorStop(1, "#0b132b");
  roundRect(ctx, x, y, w, h, 8);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = col;
  ctx.stroke();
  ctx.shadowBlur = 0;

  const portY = y + h * 0.56;
  const portW = w * 0.085, portH = h * 0.22;
  for (let p = 0; p < 6; p++) {
    ctx.fillStyle = "#060c1c";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 0.8;
    ctx.fillRect(x + 10 + p * (portW + 3.5), portY, portW, portH);
    ctx.strokeRect(x + 10 + p * (portW + 3.5), portY, portW, portH);
  }

  const blink = (Math.sin(timeSec * 8 + node.y) > -0.3) ? 1.0 : 0.35;
  ctx.beginPath();
  ctx.arc(x + w - 12, y + 12, 3.2, 0, Math.PI * 2);
  ctx.fillStyle = col;
  ctx.globalAlpha = blink;
  ctx.fill();
  ctx.globalAlpha = 1;

  ctx.fillStyle = "#f8fafc";
  ctx.font = "800 10.5px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(node.id, x + 10, y + 15);

  ctx.fillStyle = col;
  ctx.font = "700 10px Inter, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(`${Math.round(util * 100)}%`, x + w - 20, y + 15);

  ctx.fillStyle = "#091124";
  ctx.fillRect(x + 8, y + h - 6, w - 16, 3);
  ctx.fillStyle = col;
  ctx.fillRect(x + 8, y + h - 6, (w - 16) * Math.min(1, util), 3);
  ctx.restore();
}

function drawSpineRack(node, util, timeSec) {
  const cx = sx(node.x), cy = sy(node.y);
  const w = sx(node.w), h = sy(node.h);
  const x = cx - w / 2, y = cy - h / 2;
  const col = utilColor(util);

  ctx.save();
  const pulse = 1 + 0.04 * Math.sin(timeSec * 3.5 + (node.id === "SPN-0" ? 0 : 2));
  ctx.beginPath();
  ctx.ellipse(cx, cy, (w * 0.65) * pulse, (h * 0.58) * pulse, 0, 0, Math.PI * 2);
  ctx.strokeStyle = util >= 0.85 ? "rgba(255,90,95,0.38)" : "rgba(99,102,241,0.34)";
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 6]);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.shadowColor = col;
  ctx.shadowBlur = util >= 0.8 ? 20 : 10;
  const grad = ctx.createLinearGradient(x, y, x + w, y + h);
  grad.addColorStop(0, "#1c2847");
  grad.addColorStop(1, "#0b1226");
  roundRect(ctx, x, y, w, h, 10);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = col;
  ctx.stroke();
  ctx.shadowBlur = 0;

  const bayCount = 4;
  const padX = 10, padTop = 9, gap = 5;
  const bayH = (h - padTop * 2 - gap * (bayCount - 1)) / bayCount;
  for (let b = 0; b < bayCount; b++) {
    const by = y + padTop + b * (bayH + gap);
    roundRect(ctx, x + padX, by, w - padX * 2, bayH, 4);
    ctx.fillStyle = "#080f22";
    ctx.fill();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    for (let v = 0; v < 5; v++) {
      const vx = x + padX + 8 + v * 5;
      ctx.beginPath();
      ctx.moveTo(vx, by + 3);
      ctx.lineTo(vx, by + bayH - 3);
      ctx.stroke();
    }

    const ledOn = Math.sin(timeSec * 7 + b * 1.9 + node.y) > -0.2;
    ctx.beginPath();
    ctx.arc(x + w - padX - 18, by + bayH / 2, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = ledOn ? (util >= 0.85 ? "#ff5a5f" : "#34d399") : "#1e293b";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x + w - padX - 9, by + bayH / 2, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = util >= 0.6 ? "#fbbf24" : "#38bdf8";
    ctx.fill();
  }

  ctx.fillStyle = "#7dd3fc";
  ctx.font = "800 11.5px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${node.id} · ${Math.round(util * 100)}%`, cx, y + h + 15);
  ctx.restore();
}

function drawDatabaseCluster(node, util, throughputGbps) {
  const cx = sx(node.x), cy = sy(node.y);
  const rx = sx(52), ry = sy(15);
  const stackH = sy(26);
  const col = util >= 0.85 ? "#ff5a5f" : "#38bdf8";

  ctx.save();
  ctx.shadowColor = col;
  ctx.shadowBlur = 16;

  for (let tier = 2; tier >= 0; tier--) {
    const ty = cy - sy(26) + tier * stackH;
    const grad = ctx.createLinearGradient(cx - rx, ty, cx + rx, ty);
    grad.addColorStop(0, "#0b2247");
    grad.addColorStop(0.5, "#14376e");
    grad.addColorStop(1, "#081a38");

    ctx.beginPath();
    ctx.moveTo(cx - rx, ty);
    ctx.lineTo(cx - rx, ty + stackH * 0.88);
    ctx.ellipse(cx, ty + stackH * 0.88, rx, ry, 0, Math.PI, 0, true);
    ctx.lineTo(cx + rx, ty);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.beginPath();
    ctx.ellipse(cx, ty, rx, ry, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#102d5c";
    ctx.fill();
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  ctx.shadowBlur = 0;
  ctx.fillStyle = "#7dd3fc";
  ctx.font = "800 11.5px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("DATA CENTRE CLUSTER", cx, cy + sy(74));
  ctx.fillStyle = "#94a3b8";
  ctx.font = "700 10px Inter, sans-serif";
  ctx.fillText(`DELIVERED: ${(throughputGbps / 1000).toFixed(2)} Tbps`, cx, cy + sy(91));
  ctx.restore();
}

function drawAnalogGauge(cxV, cyV, pctVal) {
  const cx = sx(cxV), cy = sy(cyV);
  const r = Math.min(sx(62), sy(62));
  smoothGauge += (pctVal - smoothGauge) * 0.12;
  const clamped = Math.max(0, Math.min(100, smoothGauge));

  ctx.save();
  const startA = Math.PI * 0.78;
  const endA = Math.PI * 2.22;
  const valA = startA + (clamped / 100) * (endA - startA);

  ctx.beginPath();
  ctx.arc(cx, cy, r, startA, endA);
  ctx.strokeStyle = "rgba(30, 48, 92, 0.85)";
  ctx.lineWidth = 10;
  ctx.lineCap = "round";
  ctx.stroke();

  const arcCol = clamped >= 80 ? "#ff5a5f" : (clamped >= 55 ? "#fbbf24" : "#34d399");
  ctx.shadowColor = arcCol;
  ctx.shadowBlur = 14;
  ctx.beginPath();
  ctx.arc(cx, cy, r, startA, valA);
  ctx.strokeStyle = arcCol;
  ctx.lineWidth = 10;
  ctx.lineCap = "round";
  ctx.stroke();
  ctx.shadowBlur = 0;

  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(valA) * (r * 0.74), cy + Math.sin(valA) * (r * 0.74));
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.5;
  ctx.lineCap = "round";
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();

  ctx.fillStyle = arcCol;
  ctx.font = "800 21px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${Math.round(clamped)}%`, cx, cy + r * 0.62);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "700 10px Inter, sans-serif";
  ctx.fillText("FABRIC LOAD", cx, cy + r * 0.90);
  ctx.restore();
}

function drawOscilloscope(fd) {
  scopeCtx.clearRect(0, 0, SW, SH);
  const padL = 34, padR = 10, padT = 20, padB = 18;
  const plotW = SW - padL - padR;
  const plotH = SH - padT - padB;
  let maxVal = Math.max(SIM.max_peak_gbps || 160, 145);
  for (let i = 0; i < scopeBuf.length; i++) {
    maxVal = Math.max(maxVal, scopeBuf[i].offered * 1.08, scopeBuf[i].active * 1.08);
  }

  scopeCtx.strokeStyle = "rgba(56, 189, 248, 0.08)";
  scopeCtx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const gy = padT + (g / 4) * plotH;
    scopeCtx.beginPath();
    scopeCtx.moveTo(padL, gy);
    scopeCtx.lineTo(SW - padR, gy);
    scopeCtx.stroke();
  }

  // 100 Gbps Link Capacity Line
  const capY = padT + plotH * (1 - Math.min(1, LINK_CAP_GBPS / maxVal));
  scopeCtx.save();
  scopeCtx.setLineDash([4, 4]);
  scopeCtx.strokeStyle = "rgba(255, 90, 95, 0.60)";
  scopeCtx.beginPath();
  scopeCtx.moveTo(padL, capY);
  scopeCtx.lineTo(SW - padR, capY);
  scopeCtx.stroke();
  scopeCtx.restore();

  scopeCtx.fillStyle = "#64748b";
  scopeCtx.font = "700 9px Consolas, monospace";
  scopeCtx.textAlign = "right";
  scopeCtx.fillText(`${Math.round(maxVal)}G`, padL - 5, padT + 4);
  scopeCtx.fillText("100G", padL - 5, capY + 3);
  scopeCtx.fillText("0", padL - 5, padT + plotH + 3);

  const drawTrace = (field, color, width, dashed, glow) => {
    scopeCtx.save();
    scopeCtx.beginPath();
    let lastX = padL, lastY = padT + plotH;
    for (let i = 0; i < scopeBuf.length; i++) {
      const frac = i / Math.max(scopeBuf.length - 1, 1);
      const x = padL + frac * plotW;
      const y = padT + plotH * (1 - Math.min(1, scopeBuf[i][field] / maxVal));
      if (i === 0) scopeCtx.moveTo(x, y);
      else scopeCtx.lineTo(x, y);
      lastX = x; lastY = y;
    }
    scopeCtx.strokeStyle = color;
    scopeCtx.lineWidth = width;
    if (dashed) scopeCtx.setLineDash([5, 3]);
    if (glow) { scopeCtx.shadowColor = color; scopeCtx.shadowBlur = 10; }
    scopeCtx.stroke();

    scopeCtx.setLineDash([]);
    scopeCtx.beginPath();
    scopeCtx.arc(lastX, lastY, 3.2, 0, Math.PI * 2);
    scopeCtx.fillStyle = color;
    scopeCtx.fill();
    scopeCtx.restore();
  };

  drawTrace("offered", "#38bdf8", 1.7, false, false);
  drawTrace("pred", "#fbbf24", 1.8, true, false);
  drawTrace("active", "#34d399", 2.3, false, true);

  scopeCtx.font = "700 9.5px Inter, sans-serif";
  scopeCtx.textAlign = "left";
  const fcShort = SIM.forecaster.replace(" (.keras)", "");
  const leg1 = `● Demand: ${fd.offered_peak.toFixed(0)}G`;
  const leg2 = `┅ ${fcShort}: ${fd.pred_peak.toFixed(0)}G`;
  const leg3 = `● Routed: ${fd.active_peak.toFixed(0)}G`;
  let lx = padL + 4;
  scopeCtx.fillStyle = "#38bdf8";
  scopeCtx.fillText(leg1, lx, 11);
  lx += scopeCtx.measureText(leg1).width + 10;
  scopeCtx.fillStyle = "#fbbf24";
  scopeCtx.fillText(leg2, lx, 11);
  lx += scopeCtx.measureText(leg2).width + 10;
  scopeCtx.fillStyle = "#34d399";
  scopeCtx.fillText(leg3, lx, 11);

  elScopeErr.textContent = `|y - ŷ| = ${Math.abs(fd.offered_peak - fd.pred_peak).toFixed(1)} Gbps`;
}

function drawSvdCanvas(svd) {
  specCtx.clearRect(0, 0, VW, VH);
  const padL = 10, padR = 10, padT = 16, padB = 18;
  const plotW = VW - padL - padR;
  const plotH = VH - padT - padB;
  const vals = svd.sv;
  const maxSv = Math.max(SIM.max_svd_val || 25, vals[0] * 1.05, 1);
  const barGap = 10;
  const barW = (plotW - barGap * (vals.length - 1)) / vals.length;

  vals.forEach((v, idx) => {
    const x = padL + idx * (barW + barGap);
    const bh = Math.max(4, (v / maxSv) * plotH);
    const y = padT + plotH - bh;
    const inRank = idx < SVD_RANK;

    const grad = specCtx.createLinearGradient(x, y, x, padT + plotH);
    if (inRank) {
      grad.addColorStop(0, "#22d3ee");
      grad.addColorStop(1, "rgba(56, 189, 248, 0.25)");
    } else {
      grad.addColorStop(0, "rgba(148, 163, 184, 0.45)");
      grad.addColorStop(1, "rgba(148, 163, 184, 0.12)");
    }

    specCtx.save();
    if (inRank) { specCtx.shadowColor = "#22d3ee"; specCtx.shadowBlur = 8; }
    roundRect(specCtx, x, y, barW, bh, 4);
    specCtx.fillStyle = grad;
    specCtx.fill();
    specCtx.restore();

    specCtx.fillStyle = inRank ? "#e2e8f0" : "#64748b";
    specCtx.font = "700 9.5px Consolas, monospace";
    specCtx.textAlign = "center";
    specCtx.fillText(v.toFixed(1), x + barW / 2, y - 4);

    specCtx.fillStyle = inRank ? "#7dd3fc" : "#64748b";
    specCtx.font = "700 10px Inter, sans-serif";
    specCtx.fillText(`σ${idx + 1}`, x + barW / 2, padT + plotH + 13);
  });

  elSvdEnergy.textContent = `Rank-${SVD_RANK}: ${svd.energy_pct.toFixed(1)}% · RMSE ${svd.rmse.toFixed(2)}`;
}

let lastTs = performance.now();
let fpsAccum = 0, fpsFrames = 0, scopeSampleAccum = 0;

function animate(now) {
  const dt = Math.min(0.05, (now - lastTs) / 1000);
  lastTs = now;
  const timeSec = now / 1000;

  fpsAccum += dt;
  fpsFrames += 1;
  if (fpsAccum >= 0.45) {
    elFpsBadge.textContent = `${Math.round(fpsFrames / fpsAccum)} FPS`;
    fpsAccum = 0;
    fpsFrames = 0;
  }

  frameFloat += dt * 3.5;
  if (frameFloat > MAX_T) frameFloat = MIN_LOOP_T;
  stormIncast = Math.max(0.0, stormIncast - dt * 0.11);
  stormHotspot = Math.max(0.0, stormHotspot - dt * 0.09);

  const fd = computeLiveState(activeStrat, frameFloat);
  const spFd = computeLiveState("Shortest-Path", frameFloat);
  const svd = getSvdData(frameFloat);

  scopeSampleAccum += dt;
  if (scopeSampleAccum >= 0.085) {
    scopeSampleAccum = 0;
    scopeBuf.push({ offered: fd.offered_peak, pred: fd.pred_peak, active: fd.active_peak });
    if (scopeBuf.length > SCOPE_LEN) scopeBuf.shift();
  }

  if (now - lastAutoLogTime > 3800) {
    lastAutoLogTime = now;
    if (fd.drop_rate > 1.5) {
      pushLog("tag-crit", "[CONG-ALERT]", `Peak ${fd.peak_util.toFixed(0)}% · Drop ${fd.drop_rate.toFixed(1)}% · FCT ${fd.fct_ms.toFixed(2)}ms under ${activeStrat}`);
    } else if (activeStrat.includes("Proposed")) {
      pushLog("tag-ok", "[WCMP-SYNC]", `OFPGT_SELECT SPN-0 ${fd.spn0_share.toFixed(0)}% / SPN-1 ${fd.spn1_share.toFixed(0)}% · λ₂=${fd.fiedler.toFixed(4)} · ${SIM.forecaster}=${fd.pred_peak.toFixed(0)} Gbps`);
    }
  }

  ctx.clearRect(0, 0, W, H);
  drawBackgroundGrid();

  const cableCurves = [];
  let bestHoverIdx = -1, bestHoverDist = 14;

  CABLES.forEach((c, idx) => {
    const n0 = NODES[c.from], n1 = NODES[c.to];
    const p0 = { x: sx(n0.x + n0.w * 0.48), y: sy(n0.y) };
    const p3 = { x: sx(n1.x - n1.w * 0.48), y: sy(n1.y) };
    const dx = (p3.x - p0.x) * 0.48;
    const p1 = { x: p0.x + dx, y: p0.y };
    const p2 = { x: p3.x - dx, y: p3.y };
    const curve = { p0, p1, p2, p3 };
    cableCurves.push(curve);

    if (c.tier === "leaf-spine" && mouseX > 0) {
      const d = distToBezier(mouseX, mouseY, curve);
      if (d < bestHoverDist) { bestHoverDist = d; bestHoverIdx = idx; }
    }
  });
  hoveredCableIdx = bestHoverIdx;
  canvas.style.cursor = hoveredCableIdx >= 0 ? "pointer" : "default";

  const primarySpine = fd.spn0_cost <= fd.spn1_cost ? "SPN-0" : "SPN-1";

  CABLES.forEach((c, idx) => {
    const { p0, p1, p2, p3 } = cableCurves[idx];
    const u = fd.cable_util[c.key] || 0.15;
    const isCut = cutCables.has(c.key);
    const isHovered = idx === hoveredCableIdx;
    const isPrimary = (c.tier === "leaf-spine" || c.tier === "trunk") && (c.to === primarySpine || c.from === primarySpine) && !isCut;
    const col = isCut ? "#ff3b5c" : utilColor(u);

    if (isPrimary && !isHovered) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
      ctx.strokeStyle = "rgba(52, 211, 153, 0.24)";
      ctx.lineWidth = 7.5 + Math.min(u, 1.2) * 2.0;
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
    ctx.strokeStyle = isHovered ? "#ffffff" : col;
    ctx.globalAlpha = isHovered ? 1.0 : (isCut ? 0.95 : (u >= 0.85 ? 0.92 : (u >= 0.55 ? 0.72 : 0.52)));
    ctx.lineWidth = (isHovered ? 4.2 : (c.tier === "trunk" ? 3.2 : 1.7)) + Math.min(u, 1.3) * 2.5;
    if (isCut) ctx.setLineDash([7, 6]);
    else if (c.tier === "leaf-spine" && !isPrimary && !activeStrat.includes("Shortest")) ctx.setLineDash([8, 4]);
    ctx.shadowColor = col;
    ctx.shadowBlur = isCut || u >= 0.8 ? 14 : 5;
    ctx.stroke();
    ctx.restore();

    if (c.tier === "leaf-spine" && !isCut) {
      const mid = cubicBezier(p0, p1, p2, p3, 0.52);
      const uPct = Math.round(u * 100);
      ctx.save();
      ctx.font = "700 8.5px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const lbl = `${uPct}%`;
      const tw = ctx.measureText(lbl).width + 8;
      ctx.fillStyle = "rgba(5, 10, 24, 0.86)";
      roundRect(ctx, mid.x - tw / 2, mid.y - 7, tw, 14, 4);
      ctx.fill();
      ctx.strokeStyle = isPrimary ? "rgba(52, 211, 153, 0.6)" : "rgba(56, 189, 248, 0.3)";
      ctx.lineWidth = 0.8;
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(lbl, mid.x, mid.y + 0.5);
      ctx.restore();
    }

    if (isCut) {
      const mid = cubicBezier(p0, p1, p2, p3, 0.5);
      ctx.save();
      ctx.beginPath();
      ctx.arc(mid.x, mid.y, 9, 0, Math.PI * 2);
      ctx.fillStyle = "#2b0912";
      ctx.strokeStyle = "#ff5a5f";
      ctx.lineWidth = 1.8;
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#ff8fa3";
      ctx.font = "800 11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("✕", mid.x, mid.y + 0.5);
      ctx.restore();
    }

    if (u > 0.98 && Math.random() < (u - 0.90) * 0.75) {
      const spPos = cubicBezier(p0, p1, p2, p3, 0.35 + Math.random() * 0.35);
      SPARKS.push({
        x: spPos.x, y: spPos.y,
        vx: (Math.random() - 0.5) * 44,
        vy: -18 - Math.random() * 36,
        life: 1.0
      });
    }
  });

  PACKETS.forEach(p => {
    const c = CABLES[p.cIdx];
    const isCut = cutCables.has(c.key);
    const u = fd.cable_util[c.key] || 0.15;
    if (isCut && activeStrat.includes("Proposed") && u < 0.30) return;

    const rateMult = u > 1.02 ? 0.42 : (0.65 + u * 1.35);
    p.t = (p.t + dt * p.speed * rateMult) % 1.0;

    const curve = cableCurves[p.cIdx];
    const pos = cubicBezier(curve.p0, curve.p1, curve.p2, curve.p3, p.t);
    const tailPos = cubicBezier(curve.p0, curve.p1, curve.p2, curve.p3, Math.max(0, p.t - 0.045));
    const col = isCut ? "#ff5a5f" : utilColor(u);

    ctx.save();
    const tGrad = ctx.createLinearGradient(tailPos.x, tailPos.y, pos.x, pos.y);
    tGrad.addColorStop(0, "rgba(56, 189, 248, 0)");
    tGrad.addColorStop(1, col);
    ctx.beginPath();
    ctx.moveTo(tailPos.x, tailPos.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.strokeStyle = tGrad;
    ctx.lineWidth = p.size * 0.9;
    ctx.stroke();

    ctx.shadowColor = col;
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, p.size, 0, Math.PI * 2);
    ctx.fillStyle = u >= 0.90 || isCut ? "#ffe4e6" : "#f0f9ff";
    ctx.fill();
    ctx.restore();
  });

  for (let i = SPARKS.length - 1; i >= 0; i--) {
    const s = SPARKS[i];
    s.x += s.vx * dt;
    s.y += s.vy * dt;
    s.vy += 65 * dt;
    s.life -= dt * 1.4;
    if (s.life <= 0) { SPARKS.splice(i, 1); continue; }
    ctx.save();
    ctx.globalAlpha = Math.max(0, s.life);
    ctx.fillStyle = "#ff5a5f";
    ctx.shadowColor = "#ff5a5f";
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.arc(s.x, s.y, 2.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const nodeUtil = {};
  Object.keys(NODES).forEach(k => nodeUtil[k] = 0.12);
  CABLES.forEach(c => {
    const u = fd.cable_util[c.key] || 0;
    nodeUtil[c.from] = Math.max(nodeUtil[c.from], u);
    nodeUtil[c.to] = Math.max(nodeUtil[c.to], u);
  });

  let hoveredNode = null;
  Object.values(NODES).forEach(n => {
    const u = nodeUtil[n.id] || 0.15;
    if (n.role === "host") drawHostCard(n, u);
    else if (n.role === "leaf") drawTorSwitch(n, u, timeSec);
    else if (n.role === "spine") drawSpineRack(n, u, timeSec);
    else if (n.role === "db") drawDatabaseCluster(n, fd.mean_util / 100.0, fd.throughput);

    const ncx = sx(n.x), ncy = sy(n.y), nw = sx(n.w), nh = sy(n.h);
    if (Math.abs(mouseX - ncx) <= nw * 0.55 && Math.abs(mouseY - ncy) <= nh * 0.55) {
      hoveredNode = n;
    }
  });

  drawAnalogGauge(1020, 134, fd.mean_util);

  if (hoveredNode) {
    const uPct = (nodeUtil[hoveredNode.id] * 100).toFixed(1);
    const stateTxt = uPct >= 80 ? "HIGH CONGESTION" : (uPct >= 55 ? "MEDIUM LOAD" : "NOMINAL");
    elTooltip.innerHTML =
      `<b>${hoveredNode.id}</b> (${hoveredNode.role.toUpperCase()})<br/>` +
      `Peak Port Util: <b>${uPct}%</b> (100GbE)<br/>` +
      `State: <b>${stateTxt}</b><br/>` +
      `Policy: ${activeStrat}`;
    elTooltip.style.display = "block";
    elTooltip.style.left = Math.min(W - 210, mouseX + 14) + "px";
    elTooltip.style.top = Math.max(12, mouseY - 24) + "px";
  } else if (hoveredCableIdx >= 0) {
    const c = CABLES[hoveredCableIdx];
    const uPct = ((fd.cable_util[c.key] || 0) * 100).toFixed(1);
    const gbps = (fd.cable_gbps[c.key] || 0).toFixed(1);
    const isCut = cutCables.has(c.key);
    elTooltip.innerHTML =
      `<b>100GbE Fiber ${c.from} ↔ ${c.to}</b><br/>` +
      `Load: <b>${gbps} Gbps</b> (${uPct}% · ${isCut ? "FAULTED" : "UP"})<br/>` +
      `<span style="color:#6ee7b7;">Click cable to ${isCut ? "RESTORE" : "CUT / DEGRADE"} live</span>`;
    elTooltip.style.display = "block";
    elTooltip.style.left = Math.min(W - 215, mouseX + 14) + "px";
    elTooltip.style.top = Math.max(12, mouseY - 24) + "px";
  } else {
    elTooltip.style.display = "none";
  }

  elCostSpn0.textContent = `C = ${fd.spn0_cost.toFixed(3)}`;
  elCostSpn1.textContent = `C = ${fd.spn1_cost.toFixed(3)}`;
  const gDisp = activeStrat.includes("Spectral") ? liveGamma : 0.0;
  elMathSpn0.textContent = `${liveAlpha.toFixed(2)}(${fd.spn0_u.toFixed(2)}) + ${liveBeta.toFixed(2)}(${fd.spn0_d.toFixed(2)}) + ${gDisp.toFixed(2)}(${fd.spn0_s.toFixed(2)})`;
  elMathSpn1.textContent = `${liveAlpha.toFixed(2)}(${fd.spn1_u.toFixed(2)}) + ${liveBeta.toFixed(2)}(${fd.spn1_d.toFixed(2)}) + ${gDisp.toFixed(2)}(${fd.spn1_s.toFixed(2)})`;

  elRowSpn0.classList.toggle("winner", fd.spn0_cost <= fd.spn1_cost);
  elRowSpn1.classList.toggle("winner", fd.spn1_cost < fd.spn0_cost);

  elSplitLbl0.textContent = `SPN-0 WCMP: ${fd.spn0_share.toFixed(1)}%`;
  elSplitLbl1.textContent = `SPN-1 WCMP: ${fd.spn1_share.toFixed(1)}%`;
  elSplitBar0.style.width = `${fd.spn0_share.toFixed(1)}%`;
  elSplitBar1.style.width = `${fd.spn1_share.toFixed(1)}%`;

  drawOscilloscope(fd);
  drawSvdCanvas(svd);

  const eigSyms = ["λ₁", "λ₂", "λ₃", "λ₄", "λ₅"];
  fd.eigs.forEach((ev, idx) => {
    if (elEigs[idx]) elEigs[idx].textContent = `${eigSyms[idx]} ${ev.toFixed(2)}`;
  });

  elReqBanner.textContent = `${fd.total_gbps.toFixed(0)} Gbps OFFERED · ${SIM.forecaster} + SPECTRAL λ₂`;
  elValPeak.textContent = `${fd.peak_util.toFixed(1)}%`;
  elValDelay.textContent = `${fd.p95_delay.toFixed(2)} ms`;
  elValFct.textContent = `${fd.fct_ms.toFixed(2)} ms`;
  elValDrop.textContent = `${fd.drop_rate.toFixed(1)}%`;
  elValFiedler.textContent = fd.fiedler.toFixed(4);

  const dropDiff = spFd.drop_rate - fd.drop_rate;
  const fctDiff = spFd.fct_ms - fd.fct_ms;
  if (activeStrat === "Shortest-Path") {
    elDeltaBadge.textContent = "Baseline Reference (Blind Static Path)";
    elDeltaBadge.style.borderColor = "rgba(255,90,95,0.55)";
    elDeltaBadge.style.color = "#fca5a5";
  } else {
    elDeltaBadge.textContent = `vs Shortest-Path: ${dropDiff >= 0 ? "-" : "+"}${Math.abs(dropDiff).toFixed(1)}% Drops | ${fctDiff >= 0 ? "-" : "+"}${Math.abs(fctDiff).toFixed(2)}ms FCT`;
    elDeltaBadge.style.borderColor = "rgba(52,211,153,0.5)";
    elDeltaBadge.style.color = "#6ee7b7";
  }

  if (fd.drop_rate > 2.5) {
    elStatusBanner.className = "status-banner status-crit";
    elStatusBanner.textContent = `⚠ LINK SATURATION (${fd.drop_rate.toFixed(1)}% DROPPED) — SWITCH TO PREDICTIVE + SPECTRAL ★`;
  } else if (cutCables.size > 0 && activeStrat.includes("Proposed")) {
    elStatusBanner.className = "status-banner status-ok";
    elStatusBanner.textContent = `✦ FAULT BYPASS ACTIVE (${cutCables.size} CUT LINK${cutCables.size > 1 ? "S" : ""}) — WCMP ${fd.spn0_share.toFixed(0)}% / ${fd.spn1_share.toFixed(0)}%`;
  } else if (stormIncast > 0.1 || stormHotspot > 0.1) {
    elStatusBanner.className = "status-banner status-warn";
    elStatusBanner.textContent = `⚡ LIVE BURST ABSORBED — ${SIM.forecaster} FORECAST + λ₂ SPECTRAL ROUTING ACTIVE`;
  } else {
    elStatusBanner.className = "status-banner status-ok";
    elStatusBanner.textContent = `● 100GbE FABRIC HEALTHY · ALGEBRAIC CONNECTIVITY λ₂ = ${fd.fiedler.toFixed(4)}`;
  }

  requestAnimationFrame(animate);
}

resize();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    return html.replace("__PAYLOAD_JSON__", data_json).replace(
        "__SCENARIO_UPPER__", scenario_upper
    )