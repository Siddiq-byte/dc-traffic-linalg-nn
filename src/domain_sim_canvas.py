from __future__ import annotations

import json


def build_multidomain_canvas_html(payload: dict) -> str:
    """
    Interactive 60 FPS Multi-Domain Real-World Analogy Simulator + Live Oscilloscope.
    Runs 5 animated worlds (Highway/Waze, Wi-Fi 7 MLO, AI GPU Cluster,
    5G Backhaul, Cloud Gaming/HFT) with instant in-canvas Fault & Surge toggles.
    """
    data_json = json.dumps(payload)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', 'Segoe UI', sans-serif; user-select: none; }
  body { background: #060B16; color: #E2E8F0; overflow: hidden; }
  .shell {
    width: 100%; height: 540px;
    background: linear-gradient(180deg, #0B1221 0%, #070D19 100%);
    border: 1px solid #1E293B; border-radius: 14px;
    display: flex; flex-direction: column; overflow: hidden;
    box-shadow: 0 12px 36px rgba(2, 6, 23, 0.7);
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 14px; background: rgba(15, 23, 42, 0.95);
    border-bottom: 1px solid #1E293B; flex-wrap: wrap; gap: 8px;
  }
  .title-grp { display: flex; align-items: center; gap: 9px; font-weight: 800; font-size: 12.5px; color: #F8FAFC; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #10B981; box-shadow: 0 0 10px #10B981; }
  .controls { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .btn {
    background: #1E293B; color: #E2E8F0; border: 1px solid #334155;
    border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;
    cursor: pointer; transition: all 0.15s ease;
  }
  .btn:hover { border-color: #38BDF8; color: #FFFFFF; }
  .btn.fault-on { background: rgba(239, 68, 68, 0.22); border-color: #EF4444; color: #FCA5A5; box-shadow: 0 0 10px rgba(239,68,68,0.3); }
  .btn.surge-on { background: rgba(245, 158, 11, 0.22); border-color: #F59E0B; color: #FDE68A; box-shadow: 0 0 10px rgba(245,158,11,0.28); }
  .stage { flex: 1; display: flex; min-height: 0; position: relative; }
  .pane { flex: 1; position: relative; border-right: 1px solid #1E293B; min-width: 0; }
  .pane:last-child { border-right: none; }
  canvas { width: 100%; height: 100%; display: block; }
  .osc-wrap {
    height: 108px; background: #060C18; border-top: 1px solid #1E293B;
    position: relative; display: flex; flex-direction: column;
  }
  .osc-hdr {
    display: flex; justify-content: space-between; align-items: center;
    padding: 4px 14px; font-size: 10.5px; font-weight: 700; color: #94A3B8;
    border-bottom: 1px solid rgba(30, 41, 59, 0.7);
  }
  .osc-canvas-box { flex: 1; min-height: 0; position: relative; }
  .badge-red { color: #F87171; }
  .badge-grn { color: #34D399; }
  .badge-cyn { color: #38BDF8; }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="title-grp">
      <span class="dot"></span>
      <span id="worldTitle">REAL-WORLD LIVE ANALOGY SIMULATOR</span>
    </div>
    <div class="controls">
      <button class="btn fault-on" id="btnFault">Inject Bottleneck / Gray Failure: ON</button>
      <button class="btn" id="btnSurge">Rush-Hour Surge: OFF</button>
      <button class="btn" id="btnPause">Pause</button>
    </div>
  </div>

  <div class="stage">
    <div class="pane"><canvas id="cLeft"></canvas></div>
    <div class="pane"><canvas id="cRight"></canvas></div>
  </div>

  <div class="osc-wrap">
    <div class="osc-hdr">
      <span>LIVE 60 FPS TELEMETRY OSCILLOSCOPE · TAIL LATENCY &amp; QUEUE DEPTH WAVEFORM</span>
      <span id="oscStats">
        <span class="badge-red">■ Static ECMP: -- ms</span> &nbsp;|&nbsp;
        <span class="badge-grn">■ AI + Spectral WCMP: -- ms</span> &nbsp;|&nbsp;
        <span class="badge-cyn">Live Gain: --</span>
      </span>
    </div>
    <div class="osc-canvas-box"><canvas id="cOsc"></canvas></div>
  </div>
</div>

<script>
const CFG = __DATA__;
const MODE = CFG.mode || "highway";
let faultOn = CFG.has_fault !== undefined ? Boolean(CFG.has_fault) : true;
let surgeOn = false;
let paused = false;

const TITLES = {
  highway: "ANALOGY 1 · SMART HIGHWAY BRIDGES (PAINTED SIGNS vs. PREDICTIVE WAZE)",
  wifi: "ANALOGY 2 · WI-FI 7 CAMPUS MESH (STATIC ROAMING vs. PREDICTIVE MLO STEERING)",
  gpu: "ANALOGY 3 · AI / LLM GPU CLUSTER (ALLREDUCE STRAGGLERS vs. SPECTRAL WCMP)",
  "5g": "ANALOGY 4 · 5G TELECOM BACKHAUL (STATIC RING vs. SELF-HEALING SRv6/WCMP)",
  gaming: "ANALOGY 5 · CLOUD GAMING & FINTECH HFT (TAIL-LATENCY SPIKES vs. SLA WCMP)"
};
const FAULT_LABELS = {
  highway: "Bridge A Pothole / Lane Block",
  wifi: "5 GHz RF Interference Storm",
  gpu: "Silent Optical Decay (ToR→Spine-0)",
  "5g": "Metro Fiber Trench Cut",
  gaming: "Switch Buffer Micro-Drop"
};

document.getElementById("worldTitle").textContent = TITLES[MODE] || TITLES.highway;

const btnFault = document.getElementById("btnFault");
const btnSurge = document.getElementById("btnSurge");
const btnPause = document.getElementById("btnPause");

function syncButtons() {
  btnFault.textContent = `${FAULT_LABELS[MODE] || "Gray Failure"}: ${faultOn ? "ON" : "OFF"}`;
  btnFault.classList.toggle("fault-on", faultOn);
  btnSurge.textContent = `Rush-Hour Surge: ${surgeOn ? "ON (1.6×)" : "OFF"}`;
  btnSurge.classList.toggle("surge-on", surgeOn);
  btnPause.textContent = paused ? "Resume" : "Pause";
}
syncButtons();

btnFault.addEventListener("click", () => { faultOn = !faultOn; syncButtons(); });
btnSurge.addEventListener("click", () => { surgeOn = !surgeOn; syncButtons(); });
btnPause.addEventListener("click", () => { paused = !paused; syncButtons(); });

const cLeft = document.getElementById("cLeft");
const cRight = document.getElementById("cRight");
const cOsc = document.getElementById("cOsc");

function fitCanvas(c) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const r = c.parentElement.getBoundingClientRect();
  c.width = Math.max(260, Math.floor(r.width * dpr));
  c.height = Math.max(70, Math.floor(r.height * dpr));
}
function resizeAll() { fitCanvas(cLeft); fitCanvas(cRight); fitCanvas(cOsc); }
window.addEventListener("resize", resizeAll);
resizeAll();

const ENTITIES_L = Array.from({ length: 34 }, (_, i) => ({
  id: i, path: i % 2, p: (i * 0.083) % 1.0, lane: (i % 3) - 1, spd: 0.16 + (i % 5) * 0.025, prio: i % 4 === 0
}));
const ENTITIES_R = Array.from({ length: 34 }, (_, i) => ({
  id: i, path: i % 2, p: (i * 0.083) % 1.0, lane: (i % 3) - 1, spd: 0.16 + (i % 5) * 0.025, prio: i % 4 === 0
}));

const OSC_LEN = 180;
const oscBase = new Array(OSC_LEN).fill(1.2);
const oscProp = new Array(OSC_LEN).fill(0.7);
let oscTimer = 0;

function bez(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
  const m = 1 - t;
  return {
    x: m*m*m*x0 + 3*m*m*t*cx1 + 3*m*t*t*cx2 + t*t*t*x1,
    y: m*m*m*y0 + 3*m*m*t*cy1 + 3*m*t*t*cy2 + t*t*t*y1,
  };
}

function drawWorldHeader(ctx, W, isProp, subtitle, metricStr) {
  ctx.fillStyle = isProp ? "#34D399" : "#F87171";
  ctx.font = "800 11.5px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(isProp ? "PROPOSED · AI PREDICTIVE + SPECTRAL WCMP" : "BASELINE · STATIC HASH ECMP (NO AI)", 14, 22);
  ctx.fillStyle = "#94A3B8";
  ctx.font = "600 10px Inter, sans-serif";
  ctx.fillText(subtitle, 14, 37);

  ctx.fillStyle = isProp ? "rgba(6, 78, 59, 0.55)" : "rgba(69, 10, 10, 0.6)";
  ctx.strokeStyle = isProp ? "rgba(52, 211, 153, 0.45)" : "rgba(248, 113, 113, 0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.roundRect(W - 186, 10, 172, 24, 6); ctx.fill(); ctx.stroke();
  ctx.fillStyle = isProp ? "#6EE7B7" : "#FCA5A5";
  ctx.font = "700 10px JetBrains Mono, monospace";
  ctx.textAlign = "center";
  ctx.fillText(metricStr, W - 100, 25.5);
}

function drawHighway(ctx, W, H, entities, isProp, dt, timeSec) {
  const topY = H * 0.37, botY = H * 0.74, midY = H * 0.55;
  const xStart = 36, xSplit = W * 0.25, xMerge = W * 0.77, xEnd = W - 32;
  const splitTop = isProp ? (faultOn ? 18 : 50) : 50;
  const splitBot = 100 - splitTop;

  const jamLevel = (!isProp && faultOn) ? (surgeOn ? 94 : 78) : (surgeOn ? 48 : 26);
  drawWorldHeader(
    ctx, W, isProp,
    isProp ? `Predictive Waze Gantry: Bridge A ${splitTop}% · Bridge B ${splitBot}%` : "Painted Static Highway Sign: Forced 50% / 50% Split",
    isProp ? `Flow Speed: ${surgeOn ? "84" : "96"} km/h` : `Bridge A Jam: ${jamLevel}%`
  );

  function road(x0, y0, cx1, cy1, cx2, cy2, x1, y1, congested) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(cx1, cy1, cx2, cy2, x1, y1);
    ctx.strokeStyle = congested ? "#3B151B" : "#1B253B";
    ctx.lineWidth = 34; ctx.stroke();
    ctx.strokeStyle = congested ? "#EF4444" : "#334155";
    ctx.lineWidth = 36; ctx.globalAlpha = 0.35; ctx.stroke();
    ctx.globalAlpha = 1.0;
    ctx.setLineDash([10, 10]); ctx.strokeStyle = "#64748B"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.restore();
  }

  road(xStart, midY, xStart + 40, midY, xSplit - 20, midY, xSplit, midY, false);
  road(xSplit, midY, xSplit + 45, topY, xMerge - 45, topY, xMerge, midY, !isProp && faultOn);
  road(xSplit, midY, xSplit + 45, botY, xMerge - 45, botY, xMerge, midY, false);
  road(xMerge, midY, xMerge + 25, midY, xEnd - 25, midY, xEnd, midY, false);

  ctx.fillStyle = "#0F172A"; ctx.strokeStyle = isProp ? "#38BDF8" : "#F87171"; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.roundRect(xSplit - 46, midY - 46, 92, 24, 5); ctx.fill(); ctx.stroke();
  ctx.fillStyle = isProp ? "#7DD3FC" : "#FCA5A5"; ctx.font = "700 8.5px JetBrains Mono, monospace"; ctx.textAlign = "center";
  ctx.fillText(isProp ? `AI: ${splitTop}% / ${splitBot}%` : "FIXED 50 / 50", xSplit, midY - 31);

  const brMidX = (xSplit + xMerge) / 2;
  ctx.fillStyle = "#CBD5E1"; ctx.font = "700 9.5px Inter, sans-serif";
  ctx.fillText("BRIDGE A (SPN-0 LINK)", brMidX, topY - 26);
  ctx.fillText("BRIDGE B (SPN-1 LINK)", brMidX, botY + 34);

  if (faultOn) {
    const pulse = 0.65 + 0.35 * Math.sin(timeSec * 6);
    ctx.save();
    ctx.fillStyle = `rgba(245, 158, 11, ${0.22 * pulse})`;
    ctx.strokeStyle = "#F59E0B"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.roundRect(brMidX - 46, topY - 14, 92, 28, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#FDE68A"; ctx.font = "800 8.5px Inter, sans-serif";
    ctx.fillText("⚠ GRAY FAILURE", brMidX, topY - 1);
    ctx.font = "700 7.5px JetBrains Mono, monospace";
    ctx.fillText("25% SPEED CAP", brMidX, topY + 9);
    ctx.restore();
  }

  const speedMult = surgeOn ? 1.45 : 1.0;
  entities.forEach((e, idx) => {
    const useTop = isProp ? (faultOn ? (idx % 6 === 0) : (idx % 2 === 0)) : (idx % 2 === 0);
    let effSpd = e.spd * speedMult;
    if (useTop && faultOn && e.p > 0.25 && e.p < 0.72) {
      effSpd *= isProp ? 0.45 : 0.14;
    }
    if (!paused) e.p = (e.p + dt * effSpd) % 1.0;

    let pt;
    const laneOff = e.lane * 5.5;
    if (e.p < 0.2) {
      const u = e.p / 0.2;
      pt = { x: xStart + u * (xSplit - xStart), y: midY + laneOff };
    } else if (e.p < 0.8) {
      const u = (e.p - 0.2) / 0.6;
      const ty = useTop ? topY : botY;
      pt = bez(xSplit, midY + laneOff, xSplit + 45, ty + laneOff, xMerge - 45, ty + laneOff, xMerge, midY + laneOff, u);
    } else {
      const u = (e.p - 0.8) / 0.2;
      pt = { x: xMerge + u * (xEnd - xMerge), y: midY + laneOff };
    }

    const braking = useTop && faultOn && e.p > 0.22 && e.p < 0.70;
    ctx.save();
    ctx.fillStyle = braking ? "#EF4444" : (isProp ? "#38BDF8" : "#CBD5E1");
    ctx.shadowColor = braking ? "#EF4444" : (isProp ? "#38BDF8" : "#94A3B8");
    ctx.shadowBlur = braking ? 8 : 4;
    ctx.beginPath(); ctx.roundRect(pt.x - 5.5, pt.y - 2.6, 11, 5.2, 2); ctx.fill();
    ctx.fillStyle = "#FEF08A"; ctx.fillRect(pt.x + 4.5, pt.y - 1.8, 1.5, 3.6);
    ctx.restore();
  });
}

function drawGenericClosDomain(ctx, W, H, entities, isProp, dt, timeSec, labels) {
  const peak = (!isProp && faultOn) ? (surgeOn ? 97 : 88) : (surgeOn ? 68 : 48);
  const drops = (!isProp && faultOn) ? (surgeOn ? 9.4 : 4.2) : (surgeOn ? 0.5 : 0.08);
  drawWorldHeader(
    ctx, W, isProp,
    isProp ? labels.propSub : labels.baseSub,
    `Peak ${peak}% · Loss ${drops.toFixed(2)}%`
  );

  const leftX = W * 0.16, midX = W * 0.49, rightX = W * 0.83;
  const ysL = [H * 0.28, H * 0.45, H * 0.62, H * 0.79];
  const ysM = [H * 0.36, H * 0.68];
  const ysR = [H * 0.34, H * 0.70];

  ysL.forEach((y1, i) => {
    const mIdx = i < 2 ? 0 : 1;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)"; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(leftX + 34, y1); ctx.lineTo(midX - 42, ysM[mIdx]); ctx.stroke();
  });

  ysM.forEach((y1, mIdx) => {
    ysR.forEach((y2, rIdx) => {
      const bad = faultOn && mIdx === 0 && rIdx === 0;
      const hot = !isProp && rIdx === 0 && (faultOn || surgeOn);
      const reroute = isProp && mIdx === 0 && rIdx === 1 && faultOn;
      const col = bad ? "#EF4444" : (reroute ? "#818CF8" : (hot ? "#F59E0B" : "#10B981"));
      ctx.save();
      ctx.beginPath(); ctx.moveTo(midX + 42, y1);
      ctx.bezierCurveTo(midX + 95, y1, rightX - 95, y2, rightX - 48, y2);
      ctx.strokeStyle = col;
      ctx.lineWidth = reroute ? 3.8 : (bad ? 2.4 : (hot ? 3.2 : 2.0));
      ctx.globalAlpha = bad ? 0.9 : 0.72;
      if (bad) ctx.setLineDash([7, 5]);
      if (reroute || bad) { ctx.shadowColor = col; ctx.shadowBlur = 10; }
      ctx.stroke();
      ctx.restore();

      if (bad) {
        const mx = (midX + rightX) / 2, my = (y1 + y2) / 2;
        ctx.fillStyle = "#450A0A"; ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.roundRect(mx - 42, my - 10, 84, 20, 5); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#FCA5A5"; ctx.font = "800 8px JetBrains Mono, monospace"; ctx.textAlign = "center";
        ctx.fillText(labels.faultShort, mx, my + 3);
      }
    });
  });

  const spdM = surgeOn ? 1.55 : 1.0;
  entities.forEach((e, idx) => {
    const srcIdx = idx % 4;
    const mIdx = srcIdx < 2 ? 0 : 1;
    let rIdx = idx % 2;
    if (isProp && mIdx === 0 && faultOn) rIdx = 1;
    if (!paused) e.p = (e.p + dt * e.spd * spdM * (isProp ? 1.15 : 0.85)) % 1.0;

    let pt;
    if (e.p < 0.4) {
      const u = e.p / 0.4;
      pt = { x: leftX + 34 + u * (midX - 42 - (leftX + 34)), y: ysL[srcIdx] + u * (ysM[mIdx] - ysL[srcIdx]) };
    } else {
      const u = (e.p - 0.4) / 0.6;
      pt = bez(midX + 42, ysM[mIdx], midX + 95, ysM[mIdx], rightX - 95, ysR[rIdx], rightX - 48, ysR[rIdx], u);
    }

    const stuck = !isProp && mIdx === 0 && rIdx === 0 && faultOn;
    const col = stuck ? "#EF4444" : (e.prio && MODE === "gaming" ? "#FBBF24" : (isProp ? "#34D399" : "#38BDF8"));
    ctx.save();
    ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 7;
    ctx.beginPath(); ctx.arc(pt.x, pt.y, e.prio ? 3.5 : 2.6, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  });

  function box(cx, cy, w, h, title, sub, border) {
    ctx.fillStyle = "#0F172A"; ctx.strokeStyle = border; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.roundRect(cx - w/2, cy - h/2, w, h, 7); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#F8FAFC"; ctx.font = "700 9px Inter, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(title, cx, cy - 3);
    ctx.fillStyle = "#94A3B8"; ctx.font = "600 7.5px JetBrains Mono, monospace";
    ctx.fillText(sub, cx, cy + 9);
  }

  ysL.forEach((y, i) => box(leftX, y, 76, 30, `${labels.leftNode}-${i}`, labels.leftSub, "#334155"));
  ysM.forEach((y, i) => box(midX, y, 86, 40, `${labels.midNode}-${i}`, isProp ? "AI WCMP" : "STATIC HASH", isProp ? "#38BDF8" : "#475569"));
  ysR.forEach((y, i) => {
    const sh = isProp ? (faultOn ? (i === 0 ? 22 : 78) : 50) : 50;
    const hot = !isProp && i === 0 && faultOn;
    box(rightX, y, 96, 48, `${labels.rightNode}-${i}`, `Share ${sh}%`, hot ? "#EF4444" : (isProp ? "#10B981" : "#64748B"));
  });

  if (MODE === "gpu") {
    const prog = ((timeSec * (isProp ? 0.34 : (faultOn ? 0.14 : 0.26))) % 1.0);
    ctx.fillStyle = "#94A3B8"; ctx.font = "700 9px Inter, sans-serif"; ctx.textAlign = "left";
    ctx.fillText(isProp ? "AllReduce Step Sync (Zero Stragglers):" : "AllReduce Step Sync (Stalled on SPN-0):", 16, H - 16);
    const bx = 215, bw = W - 235;
    ctx.fillStyle = "#1E293B"; ctx.beginPath(); ctx.roundRect(bx, H - 23, bw, 9, 4); ctx.fill();
    ctx.fillStyle = isProp ? "#10B981" : (faultOn ? "#EF4444" : "#F59E0B");
    ctx.beginPath(); ctx.roundRect(bx, H - 23, bw * prog, 9, 4); ctx.fill();
  }
}

const DOMAIN_LABELS = {
  wifi: { leftNode: "CLIENT", leftSub: "Laptop/VR", midNode: "WiFi7-AP", rightNode: "MLO-BAND", baseSub: "Static 5 GHz Association (Congested)", propSub: "AI Predictive MLO Steering (5 GHz + 6 GHz)", faultShort: "RF NOISE" },
  gpu: { leftNode: "HGX-GPU", leftSub: "8×H100", midNode: "LEAF-ToR", rightNode: "SPINE", baseSub: "Static ECMP → AllReduce GPU Stall", propSub: "Predictive + Spectral λ₂ → Full GPU Util", faultShort: "OPTIC DECAY" },
  "5g": { leftNode: "gNodeB", leftSub: "5G Tower", midNode: "METRO-AGG", rightNode: "DWDM-CORE", baseSub: "Static Ring Hash → Evening Buffering", propSub: "AI Forecast + SRv6 WCMP Self-Healing", faultShort: "FIBER CUT" },
  gaming: { leftNode: "PLAYER", leftSub: "Live SLA", midNode: "EDGE-ToR", rightNode: "EXCHANGE", baseSub: "Shared Queue → Frame Stutter / p99 Spike", propSub: "Priority + Spectral Clean-Path Pinning", faultShort: "MICRO-DROP" },
};

function drawOscilloscope(dt, timeSec) {
  oscTimer += dt;
  if (!paused && oscTimer >= 0.05) {
    oscTimer = 0;
    const baseTarget = (faultOn ? 2.45 : 0.95) * (surgeOn ? 1.42 : 1.0) + Math.sin(timeSec * 4.5) * 0.22 + (Math.random() - 0.5) * 0.25;
    const propTarget = (faultOn ? 0.88 : 0.58) * (surgeOn ? 1.18 : 1.0) + Math.sin(timeSec * 3.1) * 0.08 + (Math.random() - 0.5) * 0.08;
    oscBase.push(Math.max(0.25, baseTarget)); oscBase.shift();
    oscProp.push(Math.max(0.20, propTarget)); oscProp.shift();

    const bVal = oscBase[oscBase.length - 1];
    const pVal = oscProp[oscProp.length - 1];
    const gain = ((bVal - pVal) / Math.max(bVal, 0.01) * 100);
    document.getElementById("oscStats").innerHTML =
      `<span class="badge-red">■ Static ECMP: ${bVal.toFixed(2)} ms</span> &nbsp;|&nbsp; ` +
      `<span class="badge-grn">■ AI + Spectral WCMP: ${pVal.toFixed(2)} ms</span> &nbsp;|&nbsp; ` +
      `<span class="badge-cyn">Latency Cut: -${gain.toFixed(0)}%</span>`;
  }

  const ctx = cOsc.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = cOsc.width / dpr, H = cOsc.height / dpr;
  ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(56, 189, 248, 0.08)"; ctx.lineWidth = 1;
  for (let y = 16; y < H; y += 22) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  const maxV = 4.2;
  function trace(arr, col, fillCol) {
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = (i / (OSC_LEN - 1)) * W;
      const y = H - 6 - Math.min(1, v / maxV) * (H - 14);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = col; ctx.lineWidth = 2.0;
    ctx.shadowColor = col; ctx.shadowBlur = 6; ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath();
    ctx.fillStyle = fillCol; ctx.fill();
  }

  trace(oscBase, "#EF4444", "rgba(239, 68, 68, 0.12)");
  trace(oscProp, "#10B981", "rgba(16, 185, 129, 0.14)");
  ctx.restore();
}

let lastT = performance.now();
function loop(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
  lastT = now;
  const timeSec = now / 1000;

  [
    { cvs: cLeft, ents: ENTITIES_L, isProp: false },
    { cvs: cRight, ents: ENTITIES_R, isProp: true }
  ].forEach(({ cvs, ents, isProp }) => {
    const ctx = cvs.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = cvs.width / dpr, H = cvs.height / dpr;
    ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
    if (MODE === "highway") drawHighway(ctx, W, H, ents, isProp, dt, timeSec);
    else drawGenericClosDomain(ctx, W, H, ents, isProp, dt, timeSec, DOMAIN_LABELS[MODE] || DOMAIN_LABELS.gpu);
    ctx.restore();
  });

  drawOscilloscope(dt, timeSec);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    return html.replace("__DATA__", data_json)