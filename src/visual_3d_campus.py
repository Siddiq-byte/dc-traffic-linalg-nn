"""
Live 3D Isometric Physical Data Center & Smart Campus Wi-Fi Simulator
=====================================================================
100% real-time, interactive 60fps HTML5 Canvas 3D Isometric rendering
(NOT a pre-recorded video; zero external CDN/library dependencies).

Contains two drop-in Streamlit tabs:
  1. render_3d_datacenter_tab() — 3D physical server racks, blinking blades,
     under-floor fiber conduits, heat sparks, Cloud Dome & AI Brain Core.
  2. render_campus_wifi_tab()   — 3D campus buildings (Lecture Hall, Labs,
     Library), rooftop Wi-Fi AP domes, Dual-ISP gateways & Faculty Roadmap.

Standalone run: python -m streamlit run src/visual_3d_campus.py
"""

from __future__ import annotations

import json
import streamlit as st
import streamlit.components.v1 as components


# =============================================================================
# 1. LIVE 3D ISOMETRIC CLOUD DATA CENTER CANVAS (PHYSICAL RACKS & AI CORE)
# =============================================================================

ISOMETRIC_DC_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #050a14;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    user-select: none;
    overflow: hidden;
  }
  .shell {
    background: radial-gradient(circle at 50% 15%, #0f1f3d 0%, #050a14 75%);
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 8px 12px;
  }
  .group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .btn {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: #64748b; background: #293548; }
  .btn-trad.active { background: #dc2626; border-color: #f87171; color: #fff; box-shadow: 0 0 14px rgba(239,68,68,0.45); }
  .btn-ai.active { background: linear-gradient(135deg, #059669, #06b6d4); border-color: #34d399; color: #031318; box-shadow: 0 0 14px rgba(16,185,129,0.45); }
  .btn-chaos { background: rgba(239, 68, 68, 0.14); border-color: #ef4444; color: #fca5a5; }
  .btn-chaos.active { background: #b91c1c; color: #fff; }

  .stage-wrap {
    position: relative;
    width: 100%;
    height: 555px;
    border-radius: 12px;
    border: 1px solid #1e293b;
    overflow: hidden;
    background: radial-gradient(circle at 50% 42%, #10203d 0%, #050a14 82%);
  }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }

  .hud-left, .hud-right {
    position: absolute;
    top: 12px;
    background: rgba(7, 13, 26, 0.88);
    backdrop-filter: blur(6px);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 11.5px;
    pointer-events: none;
  }
  .hud-left { left: 12px; width: 220px; }
  .hud-right { right: 12px; width: 215px; }
  .hud-title { font-size: 10px; font-weight: 800; letter-spacing: 0.06em; color: #38bdf8; text-transform: uppercase; margin-bottom: 6px; }
  .hud-row { display: flex; justify-content: space-between; margin-bottom: 4px; }
  .hud-k { color: #94a3b8; }
  .hud-v { font-family: "JetBrains Mono", Consolas, monospace; font-weight: 800; }

  .hud-bottom {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(7, 13, 26, 0.90);
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
    pointer-events: none;
  }

  #tip {
    position: fixed;
    display: none;
    pointer-events: none;
    background: rgba(2, 6, 23, 0.96);
    border: 1px solid #38bdf8;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 11px;
    z-index: 999;
    min-width: 185px;
    line-height: 1.45;
    box-shadow: 0 10px 26px rgba(0,0,0,0.65);
  }
  #tip .t-h { font-weight: 800; font-size: 12px; color: #38bdf8; margin-bottom: 3px; }
  #tip .t-r { display: flex; justify-content: space-between; gap: 10px; }
  #tip .t-k { color: #94a3b8; }
  #tip .t-v { font-family: "JetBrains Mono", Consolas, monospace; font-weight: 700; }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="group">
      <button id="btnTrad" class="btn btn-trad">❌ Traditional Static Routing</button>
      <button id="btnAi" class="btn btn-ai active">✅ Our AI + SDN Solution</button>
    </div>
    <div class="group">
      <button id="btnSurge" class="btn btn-chaos">⚡ Flash Sale Surge</button>
      <button id="btnCut" class="btn btn-chaos">✂️ Kill Spine-1 Cabinet</button>
      <button id="btnReset" class="btn">↺ Reset Normal</button>
    </div>
  </div>

  <div class="stage-wrap">
    <canvas id="isoCanvas"></canvas>

    <div class="hud-left">
      <div class="hud-title">Live Data Center Hall Telemetry</div>
      <div class="hud-row"><span class="hud-k">Routing Engine</span><span id="hMode" class="hud-v" style="color:#34d399;">AI + SDN</span></div>
      <div class="hud-row"><span class="hud-k">Peak Rack Load</span><span id="hPeak" class="hud-v">58%</span></div>
      <div class="hud-row"><span class="hud-k">Hottest Cabinet</span><span id="hTemp" class="hud-v">39 °C</span></div>
      <div class="hud-row"><span class="hud-k">Avg Latency</span><span id="hLat" class="hud-v">14 ms</span></div>
      <div class="hud-row"><span class="hud-k">Packet Drops</span><span id="hDrop" class="hud-v">0.0%</span></div>
      <div class="hud-row"><span class="hud-k">Cooling Power Saved</span><span id="hPue" class="hud-v" style="color:#38bdf8;">+18%</span></div>
    </div>

    <div class="hud-right">
      <div class="hud-title">Interactive Guide</div>
      <div style="color:#cbd5e1; line-height:1.45;">
        • <b>Hover</b> any 3D server rack or switch to inspect blades &amp; temp.<br/>
        • Toggle <b>Traditional vs AI+SDN</b> live to watch hot racks cool down.<br/>
        • Trigger <b>Surge</b> or <b>Cut Spine-1</b> to test live failover!
      </div>
    </div>

    <div id="hudBanner" class="hud-bottom">✅ AI Neural Core balancing fiber trunks across all 3 Spine Cabinets</div>
  </div>
</div>
<div id="tip"></div>

<script>
(() => {
  const canvas = document.getElementById("isoCanvas");
  const ctx = canvas.getContext("2d");
  const tip = document.getElementById("tip");

  let aiMode = true;
  let surgeOn = false;
  let cutOn = false;
  let lastTs = null;
  let elapsed = 0;

  // Interactive buttons
  const btnTrad = document.getElementById("btnTrad");
  const btnAi = document.getElementById("btnAi");
  const btnSurge = document.getElementById("btnSurge");
  const btnCut = document.getElementById("btnCut");
  const btnReset = document.getElementById("btnReset");

  function updateButtons() {
    btnTrad.classList.toggle("active", !aiMode);
    btnAi.classList.toggle("active", aiMode);
    btnSurge.classList.toggle("active", surgeOn);
    btnCut.classList.toggle("active", cutOn);
  }
  btnTrad.onclick = () => { aiMode = false; updateButtons(); };
  btnAi.onclick = () => { aiMode = true; updateButtons(); };
  btnSurge.onclick = () => { surgeOn = !surgeOn; updateButtons(); };
  btnCut.onclick = () => { cutOn = !cutOn; updateButtons(); };
  btnReset.onclick = () => { surgeOn = false; cutOn = false; updateButtons(); };

  // Physical Data Center Rack Objects on 9x7 Raised Floor
  const racks = [
    { id: "cloud", kind: "cloud", gx: 0.9, gy: 0.4, w: 0.9, d: 0.9, h: 32, name: "Cloud Ingress Dome", role: "External Internet & CDN Edge", load: 55, temp: 34 },
    { id: "web1",  kind: "rack",  gx: 0.9, gy: 2.2, w: 0.85, d: 0.85, h: 64, name: "Web-Front-Rack-1", role: "E-Commerce & API Ingress", load: 54, temp: 36 },
    { id: "web2",  kind: "rack",  gx: 0.9, gy: 4.1, w: 0.85, d: 0.85, h: 64, name: "Web-Front-Rack-2", role: "Mobile & Gateway Servers", load: 58, temp: 37 },
    { id: "gpu1",  kind: "rack",  gx: 0.9, gy: 6.0, w: 0.85, d: 0.85, h: 70, name: "GPU-Compute-Rack", role: "AI / LLM Training Nodes", load: 62, temp: 41 },

    { id: "sp1",   kind: "spine", gx: 4.2, gy: 1.9, w: 0.95, d: 0.95, h: 74, name: "Spine-Core-1", role: "Primary 400G Optical Spine", load: 60, temp: 40 },
    { id: "sp2",   kind: "spine", gx: 4.2, gy: 3.9, w: 0.95, d: 0.95, h: 74, name: "Spine-Core-2", role: "Secondary 400G Optical Spine", load: 56, temp: 38 },
    { id: "sp3",   kind: "spine", gx: 4.2, gy: 5.9, w: 0.95, d: 0.95, h: 74, name: "Spine-Core-3", role: "Tertiary 400G Optical Spine", load: 55, temp: 37 },

    { id: "db1",   kind: "vault", gx: 7.4, gy: 1.9, w: 0.88, d: 0.88, h: 66, name: "Checkout-DB-Rack", role: "Primary SQL Transaction Vault", load: 58, temp: 38 },
    { id: "db2",   kind: "vault", gx: 7.4, gy: 3.9, w: 0.88, d: 0.88, h: 66, name: "Payment-Cluster", role: "Real-Time Settlement Nodes", load: 52, temp: 36 },
    { id: "nvme",  kind: "vault", gx: 7.4, gy: 5.9, w: 0.88, d: 0.88, h: 66, name: "NVMe-Storage-Array", role: "High-Speed Checkpoint & Cache", load: 50, temp: 35 },

    { id: "ai",    kind: "ai",    gx: 5.1, gy: -0.6, w: 0.8, d: 0.8, h: 48, name: "AI + SDN Neural Core", role: "SVD Denoiser + Keras Forecaster + WCMP", load: 18, temp: 31 },
  ];

  const byId = Object.fromEntries(racks.map(r => [r.id, r]));

  // Under-floor optical fiber links
  const fibers = [
    ["cloud", "web1"], ["cloud", "web2"],
    ["web1", "sp1"], ["web1", "sp2"], ["web2", "sp1"], ["web2", "sp2"], ["web2", "sp3"],
    ["gpu1", "sp2"], ["gpu1", "sp3"], ["gpu1", "sp1"],
    ["sp1", "db1"], ["sp1", "db2"], ["sp2", "db1"], ["sp2", "db2"], ["sp2", "nvme"],
    ["sp3", "db2"], ["sp3", "nvme"],
  ];

  // Packet & Heat Spark Particles
  const packets = [];
  const sparks = [];
  let screenBoxes = [];

  // Projection helpers
  function makeProj(W, H) {
    const scale = Math.min(W / 1060, H / 540);
    const tw = 49 * scale;
    const th = 24.5 * scale;
    const ox = W * 0.44;
    const oy = H * 0.16;
    return {
      scale, tw, th, ox, oy,
      toScreen(gx, gy, gz = 0) {
        return {
          x: ox + (gx - gy) * tw,
          y: oy + (gx + gy) * th - gz * scale,
        };
      },
    };
  }

  function poly(pts, fill, stroke = null, lw = 1) {
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }

  function drawIsoBox(P, gx, gy, gz, w, d, h, topCol, leftCol, rightCol, strokeCol) {
    const p000 = P.toScreen(gx, gy, gz);
    const p100 = P.toScreen(gx + w, gy, gz);
    const p110 = P.toScreen(gx + w, gy + d, gz);
    const p010 = P.toScreen(gx, gy + d, gz);

    const p001 = P.toScreen(gx, gy, gz + h);
    const p101 = P.toScreen(gx + w, gy, gz + h);
    const p111 = P.toScreen(gx + w, gy + d, gz + h);
    const p011 = P.toScreen(gx, gy + d, gz + h);

    // Left face (gy+d front-left)
    poly([p010, p110, p111, p011], leftCol, strokeCol, 0.8);
    // Right face (gx+w front-right)
    poly([p100, p110, p111, p101], rightCol, strokeCol, 0.8);
    // Top face
    poly([p001, p101, p111, p011], topCol, strokeCol, 0.9);

    return { p000, p100, p110, p010, p001, p101, p111, p011 };
  }

  function statusColor(load, isDown) {
    if (isDown) return "#ef4444";
    if (load >= 88) return "#ef4444";
    if (load >= 74) return "#f59e0b";
    return aiMode ? "#10b981" : "#38bdf8";
  }

  function updatePhysics(dt) {
    const wave = Math.sin(elapsed * 1.4) * 4.5;
    const baseDemand = surgeOn ? 94 : 62;

    let targetLoads = {};
    if (!aiMode) {
      // Traditional ECMP: heavy hash collision onto Spine-1; if Spine-1 cut, slams Spine-2!
      targetLoads = {
        cloud: Math.min(98, baseDemand + wave),
        web1: Math.min(96, baseDemand + 6 + wave),
        web2: Math.min(95, baseDemand + 3 - wave * 0.5),
        gpu1: Math.min(98, baseDemand + 8 + wave * 0.7),
        sp1: cutOn ? 0 : Math.min(118, (surgeOn ? 112 : 84) + wave),
        sp2: cutOn ? Math.min(120, (surgeOn ? 116 : 98) + wave) : (surgeOn ? 46 : 34) + wave * 0.4,
        sp3: cutOn ? 42 : 28 + wave * 0.3,
        db1: Math.min(99, baseDemand + 10 + wave),
        db2: Math.min(96, baseDemand + 4),
        nvme: Math.min(88, baseDemand - 4),
        ai: 0,
      };
    } else {
      // Proactive AI + SDN: balanced evenly across healthy spines
      const spLoad = cutOn ? (surgeOn ? 77 : 64) : (surgeOn ? 71 : 50);
      targetLoads = {
        cloud: Math.min(86, baseDemand * 0.85 + wave * 0.6),
        web1: Math.min(76, baseDemand * 0.74 + wave * 0.5),
        web2: Math.min(75, baseDemand * 0.73 - wave * 0.4),
        gpu1: Math.min(78, baseDemand * 0.76 + wave * 0.5),
        sp1: cutOn ? 0 : spLoad + wave * 0.35,
        sp2: spLoad + 1 - wave * 0.25,
        sp3: spLoad - 1 + wave * 0.2,
        db1: Math.min(76, baseDemand * 0.75 + wave * 0.4),
        db2: Math.min(74, baseDemand * 0.72),
        nvme: Math.min(70, baseDemand * 0.68),
        ai: surgeOn || cutOn ? 44 : 22,
      };
    }

    racks.forEach(r => {
      const tgt = targetLoads[r.id] ?? 40;
      r.load += (tgt - r.load) * Math.min(1, dt * 4.5);
      const tgtTemp = (r.id === "sp1" && cutOn) ? 24 : (27 + r.load * 0.44);
      r.temp += (tgtTemp - r.temp) * Math.min(1, dt * 3.0);
    });

    // Compute live HUD numbers
    const spPeak = Math.max(byId.sp1.load, byId.sp2.load, byId.sp3.load);
    const maxTemp = Math.max(...racks.map(r => r.temp));
    const drops = !aiMode ? Math.max(0, (spPeak - 86) * 0.48 + (cutOn ? 6.5 : 0)) : 0.0;
    const lat = !aiMode
      ? 14 + Math.pow(Math.max(0, spPeak - 70), 1.48) * 0.68 + (cutOn ? 85 : 0)
      : 11 + Math.max(0, spPeak - 52) * 0.32;

    document.getElementById("hMode").textContent = aiMode ? "AI + SDN" : "Static ECMP";
    document.getElementById("hMode").style.color = aiMode ? "#34d399" : "#f87171";
    document.getElementById("hPeak").textContent = `${spPeak.toFixed(0)}%`;
    document.getElementById("hPeak").style.color = spPeak >= 88 ? "#f87171" : (spPeak >= 74 ? "#fbbf24" : "#34d399");
    document.getElementById("hTemp").textContent = `${maxTemp.toFixed(0)} °C`;
    document.getElementById("hTemp").style.color = maxTemp >= 65 ? "#f87171" : "#38bdf8";
    document.getElementById("hLat").textContent = `${lat.toFixed(0)} ms`;
    document.getElementById("hLat").style.color = lat >= 50 ? "#f87171" : "#34d399";
    document.getElementById("hDrop").textContent = `${drops.toFixed(1)}%`;
    document.getElementById("hDrop").style.color = drops > 0.5 ? "#f87171" : "#34d399";
    document.getElementById("hPue").textContent = aiMode ? "+22% Cooler" : "Thermal Hotspot!";
    document.getElementById("hPue").style.color = aiMode ? "#38bdf8" : "#fbbf24";

    const banner = document.getElementById("hudBanner");
    if (!aiMode && (cutOn || surgeOn || spPeak >= 88)) {
      banner.style.borderColor = "#ef4444";
      banner.style.color = "#fca5a5";
      banner.textContent = cutOn
        ? "💥 SPINE-1 OFFLINE — Traffic crashing into Spine-2 (thermal hotspot & packet drops!)"
        : "🔥 STATIC ECMP COLLISION — Spine-1 overheating while Spine-3 sits nearly idle!";
    } else if (aiMode && cutOn) {
      banner.style.borderColor = "#10b981";
      banner.style.color = "#6ee7b7";
      banner.textContent = "🛡️ SPINE-1 CUT — AI+SDN instantly evacuated flows onto Spine-2 & Spine-3 (0% drops!)";
    } else if (aiMode && surgeOn) {
      banner.style.borderColor = "#06b6d4";
      banner.style.color = "#67e8f9";
      banner.textContent = "🧠 FLASH SURGE PREDICTED — AI Core actively balancing load across all 3 Spine Cabinets!";
    } else {
      banner.style.borderColor = "#334155";
      banner.style.color = "#cbd5e1";
      banner.textContent = aiMode
        ? "✅ AI + SDN Active — Cool racks, balanced fiber trunks, zero queue buildup"
        : "⚠️ Traditional Static Routing — Uneven load on Spine-1 (click Flash Surge to test!)";
    }
  }

  function render(now) {
    if (lastTs === null) lastTs = now;
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;
    elapsed += dt;

    updatePhysics(dt);

    const rect = canvas.getBoundingClientRect();
    const W = Math.max(360, rect.width);
    const H = Math.max(360, rect.height);
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const P = makeProj(W, H);

    // 1. Raised Data Center Floor Slab + Isometric Tile Grid
    const f0 = P.toScreen(0, 0, 0);
    const f1 = P.toScreen(9.0, 0, 0);
    const f2 = P.toScreen(9.0, 7.4, 0);
    const f3 = P.toScreen(0, 7.4, 0);
    // Floor slab thickness
    const f1b = P.toScreen(9.0, 0, -14);
    const f2b = P.toScreen(9.0, 7.4, -14);
    const f3b = P.toScreen(0, 7.4, -14);
    poly([f3, f2, f2b, f3b], "#0a1326", "#1e293b", 1);
    poly([f1, f2, f2b, f1b], "#070e1d", "#1e293b", 1);
    poly([f0, f1, f2, f3], "#0c172e", "#1e3a5f", 1.4);

    // Raised floor grid lines
    ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= 9; x += 1) {
      const a = P.toScreen(x, 0, 0), b = P.toScreen(x, 7.4, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (let y = 0; y <= 7; y += 1) {
      const a = P.toScreen(0, y, 0), b = P.toScreen(9.0, y, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }

    // 2. Under-Floor Fiber Conduits (Orthogonal Isometric Routing)
    fibers.forEach(([aId, bId]) => {
      const a = byId[aId], b = byId[bId];
      const spDead = cutOn && (aId === "sp1" || bId === "sp1");
      const maxU = Math.max(a.load, b.load);
      const col = statusColor(maxU, spDead);

      const pA = P.toScreen(a.gx + a.w * 0.5, a.gy + a.d * 0.5, 2);
      const pMid = P.toScreen((a.gx + b.gx) * 0.5 + 0.4, b.gy + b.d * 0.5, 2);
      const pB = P.toScreen(b.gx + b.w * 0.5, b.gy + b.d * 0.5, 2);

      ctx.beginPath();
      ctx.moveTo(pA.x, pA.y);
      ctx.lineTo(pMid.x, pMid.y);
      ctx.lineTo(pB.x, pB.y);
      if (spDead) {
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = "rgba(239, 68, 68, 0.35)";
        ctx.lineWidth = 1.5;
      } else {
        ctx.setLineDash([]);
        ctx.strokeStyle = col + (maxU >= 88 ? "cc" : "55");
        ctx.lineWidth = maxU >= 88 ? 3.2 : 1.9;
      }
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // Spawn & Step Glowing Packets along Fiber Trunks
    if (packets.length < 48 && Math.random() < 0.72) {
      const fIdx = Math.floor(Math.random() * fibers.length);
      const [aId, bId] = fibers[fIdx];
      const spDead = cutOn && (aId === "sp1" || bId === "sp1");
      if (!(spDead && aiMode)) {
        // Traditional mode biases heavily into sp1 (or sp2 if cut)
        const skip = !aiMode && !cutOn && (aId === "sp3" || bId === "sp3") && Math.random() < 0.65;
        if (!skip) {
          const maxU = Math.max(byId[aId].load, byId[bId].load);
          const hot = maxU >= 88 || spDead;
          packets.push({
            aId, bId, prog: 0,
            spd: (hot ? 0.36 : 0.72) + Math.random() * 0.25,
            col: hot ? "#f87171" : (aiMode ? "#22d3ee" : "#60a5fa"),
            drop: !aiMode && hot && Math.random() < (spDead ? 0.85 : 0.35),
          });
        }
      }
    }

    for (let i = packets.length - 1; i >= 0; i--) {
      const pk = packets[i];
      pk.prog += pk.spd * dt;
      const a = byId[pk.aId], b = byId[pk.bId];
      const pA = P.toScreen(a.gx + a.w * 0.5, a.gy + a.d * 0.5, 4);
      const pMid = P.toScreen((a.gx + b.gx) * 0.5 + 0.4, b.gy + b.d * 0.5, 4);
      const pB = P.toScreen(b.gx + b.w * 0.5, b.gy + b.d * 0.5, 4);

      const seg = pk.prog < 0.5 ? pk.prog * 2 : (pk.prog - 0.5) * 2;
      const x = pk.prog < 0.5 ? pA.x + (pMid.x - pA.x) * seg : pMid.x + (pB.x - pMid.x) * seg;
      const y = pk.prog < 0.5 ? pA.y + (pMid.y - pA.y) * seg : pMid.y + (pB.y - pMid.y) * seg;

      if (pk.drop && pk.prog >= 0.58) {
        for (let k = 0; k < 6; k++) {
          const ang = Math.random() * Math.PI * 2;
          sparks.push({ x, y, vx: Math.cos(ang) * 35, vy: Math.sin(ang) * 35 - 12, life: 1.0, col: "#ef4444" });
        }
        packets.splice(i, 1);
      } else if (pk.prog >= 1) {
        packets.splice(i, 1);
      } else {
        ctx.beginPath();
        ctx.arc(x, y, 3.2 * P.scale, 0, Math.PI * 2);
        ctx.fillStyle = pk.col;
        ctx.shadowColor = pk.col;
        ctx.shadowBlur = 9;
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    }

    // 3. Draw Physical 3D Objects sorted back-to-front (Painter's Algorithm)
    const sorted = [...racks].sort((a, b) => (a.gx + a.gy) - (b.gx + b.gy));
    screenBoxes = [];

    sorted.forEach(r => {
      const isDown = cutOn && r.id === "sp1";
      const col = statusColor(r.load, isDown);

      if (r.kind === "cloud") {
        // Floating glowing Cloud Gateway Dome above pedestal
        drawIsoBox(P, r.gx, r.gy, 0, r.w, r.d, 10, "#1e3a5f", "#0f172a", "#172554", "#38bdf8");
        const bob = Math.sin(elapsed * 2.2) * 4;
        const c = P.toScreen(r.gx + r.w * 0.5, r.gy + r.d * 0.5, 34 + bob);
        const sc = P.scale;

        ctx.save();
        ctx.shadowColor = "#38bdf8";
        ctx.shadowBlur = 18;
        ctx.fillStyle = "rgba(56, 189, 248, 0.25)";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(c.x - 16 * sc, c.y + 4 * sc, 13 * sc, 0, Math.PI * 2);
        ctx.arc(c.x, c.y - 6 * sc, 18 * sc, 0, Math.PI * 2);
        ctx.arc(c.x + 17 * sc, c.y + 4 * sc, 13 * sc, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        ctx.font = `800 ${Math.round(10 * sc)}px system-ui, sans-serif`;
        ctx.fillStyle = "#e0f2fe";
        ctx.textAlign = "center";
        ctx.fillText("☁️ CLOUD GATEWAY", c.x, c.y - 28 * sc);
        screenBoxes.push({ r, cx: c.x, cy: c.y, rx: 32 * sc, ry: 28 * sc });
        return;
      }

      if (r.kind === "ai") {
        // Floating AI + SDN Holographic Brain Cube
        const active = aiMode;
        const bob = active ? Math.sin(elapsed * 2.6) * 6 : 0;
        const cBase = P.toScreen(r.gx + 0.4, r.gy + 0.4, 0);

        // Floor holographic projection pad
        ctx.beginPath();
        ctx.ellipse(cBase.x, cBase.y, 28 * P.scale, 14 * P.scale, 0, 0, Math.PI * 2);
        ctx.fillStyle = active ? "rgba(6, 182, 212, 0.22)" : "rgba(71, 85, 105, 0.15)";
        ctx.fill();
        ctx.strokeStyle = active ? "#06b6d4" : "#334155";
        ctx.stroke();

        // Draw AI Hologram Beams to Spine Cabinets when active!
        if (active) {
          ["sp1", "sp2", "sp3"].forEach(spId => {
            if (cutOn && spId === "sp1") return;
            const sp = byId[spId];
            const pAi = P.toScreen(r.gx + 0.4, r.gy + 0.4, 28 + bob);
            const pSp = P.toScreen(sp.gx + sp.w * 0.5, sp.gy + sp.d * 0.5, sp.h + 4);
            ctx.beginPath();
            ctx.moveTo(pAi.x, pAi.y);
            ctx.lineTo(pSp.x, pSp.y);
            ctx.setLineDash([5, 5]);
            ctx.strokeStyle = "rgba(34, 211, 238, 0.48)";
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.setLineDash([]);
          });
        }

        const topC = active ? "#22d3ee" : "#334155";
        const leftC = active ? "#6d28d9" : "#1e293b";
        const rightC = active ? "#0284c7" : "#0f172a";
        const box = drawIsoBox(P, r.gx, r.gy, 18 + bob, 0.72, 0.72, 34, topC, leftC, rightC, active ? "#a5f3fc" : "#475569");
        const topPt = P.toScreen(r.gx + 0.36, r.gy + 0.36, 62 + bob);

        ctx.font = `800 ${Math.round(10.5 * P.scale)}px system-ui, sans-serif`;
        ctx.fillStyle = active ? "#67e8f9" : "#64748b";
        ctx.textAlign = "center";
        ctx.fillText(active ? "🧠 AI + SDN CORE (ACTIVE)" : "🧠 AI CORE (OFFLINE)", topPt.x, topPt.y);
        screenBoxes.push({ r, cx: topPt.x, cy: topPt.y + 24 * P.scale, rx: 32 * P.scale, ry: 30 * P.scale });
        return;
      }

      // Physical 3D Server Rack / Spine Cabinet / Storage Vault
      const padCol = isDown ? "rgba(239,68,68,0.28)" : (r.load >= 88 ? "rgba(239,68,68,0.22)" : "rgba(16,185,129,0.12)");
      const p0 = P.toScreen(r.gx - 0.1, r.gy - 0.1, 0.5);
      const p1 = P.toScreen(r.gx + r.w + 0.1, r.gy - 0.1, 0.5);
      const p2 = P.toScreen(r.gx + r.w + 0.1, r.gy + r.d + 0.1, 0.5);
      const p3 = P.toScreen(r.gx - 0.1, r.gy + r.d + 0.1, 0.5);
      poly([p0, p1, p2, p3], padCol, null);

      const topC = isDown ? "#450a0a" : (r.kind === "spine" ? "#1e293b" : "#172554");
      const leftC = isDown ? "#2a0808" : "#0f172a";
      const rightC = isDown ? "#3b0a0a" : "#0b1325";
      const edgeC = isDown ? "#ef4444" : (r.load >= 88 ? "#ef4444" : "#334155");

      drawIsoBox(P, r.gx, r.gy, 0, r.w, r.d, r.h, topC, leftC, rightC, edgeC);

      // Draw 6 Physical Server Blades + Blinking LEDs on front-left & front-right faces
      const nBlades = 6;
      for (let b = 0; b < nBlades; b++) {
        const bz = 7 + b * ((r.h - 14) / nBlades);
        const a1 = P.toScreen(r.gx + 0.08, r.gy + r.d, bz);
        const a2 = P.toScreen(r.gx + r.w - 0.08, r.gy + r.d, bz);
        ctx.strokeStyle = isDown ? "#7f1d1d" : "#1e3a5f";
        ctx.lineWidth = 2.2 * P.scale;
        ctx.beginPath(); ctx.moveTo(a1.x, a1.y); ctx.lineTo(a2.x, a2.y); ctx.stroke();

        // Blinking Blade LED
        const blink = Math.sin(elapsed * (r.load >= 88 ? 14 : 5) + b * 1.9 + r.gx) > -0.2;
        if (!isDown && blink) {
          const led = P.toScreen(r.gx + 0.16, r.gy + r.d, bz);
          ctx.beginPath();
          ctx.arc(led.x, led.y, 1.9 * P.scale, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
        }
      }

      // Glowing Vertical Neon Corner Strip on Front Edge
      const vBot = P.toScreen(r.gx + r.w, r.gy + r.d, 4);
      const vTop = P.toScreen(r.gx + r.w, r.gy + r.d, r.h - 4);
      ctx.beginPath(); ctx.moveTo(vBot.x, vBot.y); ctx.lineTo(vTop.x, vTop.y);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.4 * P.scale;
      ctx.stroke();

      // Rising Thermal Heat Sparks when Overloaded!
      if (!isDown && r.load >= 88 && Math.random() < 0.25) {
        const tp = P.toScreen(r.gx + r.w * 0.5, r.gy + r.d * 0.5, r.h + 2);
        sparks.push({ x: tp.x + (Math.random() - 0.5) * 16, y: tp.y, vx: (Math.random() - 0.5) * 10, vy: -28 - Math.random() * 18, life: 1.0, col: "#f97316" });
      }

      // Floating Rack Telemetry Label
      const topCenter = P.toScreen(r.gx + r.w * 0.5, r.gy + r.d * 0.5, r.h + 12);
      const badgeTxt = isDown ? "OFFLINE" : `${r.load.toFixed(0)}% • ${r.temp.toFixed(0)}°C`;
      ctx.font = `700 ${Math.round(9.5 * P.scale)}px "JetBrains Mono", monospace`;
      const bw = ctx.measureText(badgeTxt).width + 10;
      ctx.fillStyle = "rgba(2, 6, 23, 0.85)";
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(topCenter.x - bw / 2, topCenter.y - 12 * P.scale, bw, 15 * P.scale, 5);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = isDown ? "#fca5a5" : "#f8fafc";
      ctx.textAlign = "center";
      ctx.fillText(badgeTxt, topCenter.x, topCenter.y - 1.5 * P.scale);

      ctx.font = `700 ${Math.round(9.5 * P.scale)}px system-ui, sans-serif`;
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(r.name, topCenter.x, topCenter.y - 17 * P.scale);

      screenBoxes.push({ r, cx: topCenter.x, cy: topCenter.y + 30 * P.scale, rx: 28 * P.scale, ry: 38 * P.scale });
    });

    // 4. Render Drop/Thermal Sparks
    for (let i = sparks.length - 1; i >= 0; i--) {
      const s = sparks[i];
      s.x += s.vx * dt; s.y += s.vy * dt; s.life -= dt * 1.9;
      if (s.life <= 0) { sparks.splice(i, 1); continue; }
      ctx.globalAlpha = Math.max(0, s.life);
      ctx.fillStyle = s.col;
      ctx.fillRect(s.x - 1.8, s.y - 1.8, 3.6, 3.6);
      ctx.globalAlpha = 1;
    }

    requestAnimationFrame(render);
  }

  // Hover Inspector
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let hit = null;
    for (let i = screenBoxes.length - 1; i >= 0; i--) {
      const b = screenBoxes[i];
      if (Math.abs(mx - b.cx) <= b.rx && Math.abs(my - b.cy) <= b.ry) { hit = b.r; break; }
    }
    if (!hit) { tip.style.display = "none"; return; }
    const isDown = cutOn && hit.id === "sp1";
    tip.innerHTML = `
      <div class="t-h">${hit.name}</div>
      <div class="t-r"><span class="t-k">Role</span><span class="t-v">${hit.role}</span></div>
      <div class="t-r"><span class="t-k">Status</span><span class="t-v" style="color:${isDown ? '#f87171' : '#34d399'}">${isDown ? 'LINK CUT' : 'ONLINE'}</span></div>
      <div class="t-r"><span class="t-k">Utilization</span><span class="t-v">${hit.load.toFixed(1)}%</span></div>
      <div class="t-r"><span class="t-k">Cabinet Temp</span><span class="t-v">${hit.temp.toFixed(1)} °C</span></div>
    `;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 215, e.clientX + 14) + "px";
    tip.style.top = Math.min(window.innerHeight - 120, e.clientY + 14) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  requestAnimationFrame(render);
})();
</script>
</body>
</html>
"""


# =============================================================================
# 2. LIVE 3D ISOMETRIC INSTITUTE CAMPUS WI-FI SIMULATOR (FACULTY DEMO)
# =============================================================================

CAMPUS_WIFI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #050a14;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    user-select: none;
    overflow: hidden;
  }
  .shell {
    background: radial-gradient(circle at 50% 15%, #0e2438 0%, #050a14 78%);
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 8px 12px;
  }
  .group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .btn {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: #64748b; }
  .btn-trad.active { background: #dc2626; border-color: #f87171; color: #fff; }
  .btn-ai.active { background: linear-gradient(135deg, #059669, #06b6d4); border-color: #34d399; color: #031318; }
  .btn-scen.active { background: #0284c7; border-color: #38bdf8; color: #fff; }

  .stage-wrap {
    position: relative;
    width: 100%;
    height: 545px;
    border-radius: 12px;
    border: 1px solid #1e293b;
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #0e2236 0%, #050a14 82%);
  }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }

  .hud-left {
    position: absolute;
    top: 12px; left: 12px; width: 245px;
    background: rgba(7, 13, 26, 0.90);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 11.5px;
    pointer-events: none;
  }
  .hud-title { font-size: 10px; font-weight: 800; letter-spacing: 0.06em; color: #38bdf8; text-transform: uppercase; margin-bottom: 6px; }
  .hud-row { display: flex; justify-content: space-between; margin-bottom: 4px; }
  .hud-k { color: #94a3b8; }
  .hud-v { font-family: "JetBrains Mono", Consolas, monospace; font-weight: 800; }

  .hud-bottom {
    position: absolute;
    bottom: 12px; left: 50%; transform: translateX(-50%);
    background: rgba(7, 13, 26, 0.92);
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
    pointer-events: none;
  }

  #ctip {
    position: fixed;
    display: none;
    pointer-events: none;
    background: rgba(2, 6, 23, 0.96);
    border: 1px solid #38bdf8;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 11px;
    z-index: 999;
    min-width: 195px;
    line-height: 1.45;
  }
  #ctip .t-h { font-weight: 800; font-size: 12px; color: #38bdf8; margin-bottom: 3px; }
  #ctip .t-r { display: flex; justify-content: space-between; gap: 10px; }
  #ctip .t-k { color: #94a3b8; }
  #ctip .t-v { font-family: "JetBrains Mono", Consolas, monospace; font-weight: 700; }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="group">
      <button id="cTrad" class="btn btn-trad">❌ Current Campus Wi-Fi</button>
      <button id="cAi" class="btn btn-ai active">✅ With Our AI + SDN-WLC Upgrade</button>
    </div>
    <div class="group">
      <span style="font-size:11px;color:#94a3b8;font-weight:700;">CAMPUS EVENT:</span>
      <button class="btn btn-scen active" data-ev="lecture">🔔 10:00 AM Lecture Rush</button>
      <button class="btn btn-scen" data-ev="exam">📝 Online Exam / Lab Upload</button>
      <button class="btn btn-scen" data-ev="lunch">🍔 Lunch Break Video Surge</button>
    </div>
  </div>

  <div class="stage-wrap">
    <canvas id="campusCanvas"></canvas>

    <div class="hud-left">
      <div class="hud-title">Live Campus Wi-Fi Experience</div>
      <div class="hud-row"><span class="hud-k">Student Experience</span><span id="cExp" class="hud-v" style="color:#34d399;">Smooth HD</span></div>
      <div class="hud-row"><span class="hud-k">Busiest AP Load</span><span id="cAp" class="hud-v">64%</span></div>
      <div class="hud-row"><span class="hud-k">Avg Student Speed</span><span id="cMbps" class="hud-v">78 Mbps</span></div>
      <div class="hud-row"><span class="hud-k">Wi-Fi Latency (Ping)</span><span id="cPing" class="hud-v">19 ms</span></div>
      <div class="hud-row"><span class="hud-k">ISP-1 / ISP-2 Split</span><span id="cIsp" class="hud-v">52% / 48%</span></div>
      <div class="hud-row"><span class="hud-k">Clients Steered (802.11v)</span><span id="cSteer" class="hud-v" style="color:#38bdf8;">42 devices</span></div>
    </div>

    <div id="cBanner" class="hud-bottom">✅ AI predicted 10:00 AM class bell — SDN-WLC steered clients &amp; balanced Dual-ISP!</div>
  </div>
</div>
<div id="ctip"></div>

<script>
(() => {
  const canvas = document.getElementById("campusCanvas");
  const ctx = canvas.getContext("2d");
  const tip = document.getElementById("ctip");

  let aiMode = true;
  let evKey = "lecture";
  let lastTs = null;
  let elapsed = 0;

  const btnTrad = document.getElementById("cTrad");
  const btnAi = document.getElementById("cAi");
  btnTrad.onclick = () => { aiMode = false; syncBtns(); };
  btnAi.onclick = () => { aiMode = true; syncBtns(); };
  document.querySelectorAll(".btn-scen").forEach(b => {
    b.onclick = () => { evKey = b.dataset.ev; syncBtns(); };
  });
  function syncBtns() {
    btnTrad.classList.toggle("active", !aiMode);
    btnAi.classList.toggle("active", aiMode);
    document.querySelectorAll(".btn-scen").forEach(b => b.classList.toggle("active", b.dataset.ev === evKey));
  }

  // 3D Isometric Campus Buildings & Network Core
  const nodes = [
    { id: "hall", kind: "bldg", gx: 0.9, gy: 1.5, w: 1.35, d: 1.15, h: 56, name: "Main Lecture Hall", role: "AP-Hall-01 (High-Density)", users: 140, load: 64 },
    { id: "labs", kind: "bldg", gx: 0.9, gy: 3.7, w: 1.35, d: 1.15, h: 64, name: "CSE / ECE Lab Block", role: "AP-Labs-02 (Exam & Coding)", users: 95,  load: 60 },
    { id: "lib",  kind: "bldg", gx: 0.9, gy: 5.9, w: 1.35, d: 1.15, h: 50, name: "Central Library", role: "AP-Lib-03 (Overflow Neighbor)", users: 45,  load: 48 },

    { id: "sw1",  kind: "sw",   gx: 4.3, gy: 2.3, w: 0.9, d: 0.9, h: 42, name: "Campus Core Sw-1", role: "Primary Wired Backhaul", load: 55 },
    { id: "sw2",  kind: "sw",   gx: 4.3, gy: 4.9, w: 0.9, d: 0.9, h: 42, name: "Campus Core Sw-2", role: "Secondary Wired Backhaul", load: 52 },

    { id: "isp1", kind: "isp",  gx: 7.5, gy: 1.7, w: 0.95, d: 0.95, h: 36, name: "ISP-1 Primary (10G)", role: "Main Campus Internet Pipe", load: 56 },
    { id: "lms",  kind: "lms",  gx: 7.5, gy: 3.8, w: 0.9, d: 0.9, h: 48, name: "Campus Exam / LMS", role: "Local Portal & Moodle Server", load: 48 },
    { id: "isp2", kind: "isp",  gx: 7.5, gy: 5.8, w: 0.95, d: 0.95, h: 36, name: "ISP-2 Backup (10G)", role: "Secondary Internet Pipe", load: 50 },

    { id: "wlc",  kind: "ai",   gx: 4.9, gy: -0.5, w: 0.8, d: 0.8, h: 42, name: "AI + SDN-WLC Brain", role: "Traffic Forecaster + AP Utility Steering", load: 24 },
  ];
  const byId = Object.fromEntries(nodes.map(n => [n.id, n]));

  const links = [
    ["hall", "sw1"], ["hall", "sw2"],
    ["labs", "sw1"], ["labs", "sw2"],
    ["lib",  "sw2"], ["lib",  "sw1"],
    ["sw1",  "isp1"], ["sw1", "lms"], ["sw1", "isp2"],
    ["sw2",  "isp2"], ["sw2", "lms"], ["sw2", "isp1"],
  ];

  const packets = [];
  let hitBoxes = [];

  function makeProj(W, H) {
    const scale = Math.min(W / 1060, H / 535);
    const tw = 48 * scale, th = 24 * scale;
    const ox = W * 0.44, oy = H * 0.16;
    return {
      scale, tw, th, ox, oy,
      toScreen(gx, gy, gz = 0) {
        return { x: ox + (gx - gy) * tw, y: oy + (gx + gy) * th - gz * scale };
      },
    };
  }

  function poly(pts, fill, stroke = null, lw = 1) {
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }

  function drawIsoBox(P, gx, gy, gz, w, d, h, topC, leftC, rightC, edgeC) {
    const p000 = P.toScreen(gx, gy, gz), p100 = P.toScreen(gx + w, gy, gz);
    const p110 = P.toScreen(gx + w, gy + d, gz), p010 = P.toScreen(gx, gy + d, gz);
    const p001 = P.toScreen(gx, gy, gz + h), p101 = P.toScreen(gx + w, gy, gz + h);
    const p111 = P.toScreen(gx + w, gy + d, gz + h), p011 = P.toScreen(gx, gy + d, gz + h);
    poly([p010, p110, p111, p011], leftC, edgeC, 0.9);
    poly([p100, p110, p111, p101], rightC, edgeC, 0.9);
    poly([p001, p101, p111, p011], topC, edgeC, 1.0);
  }

  function colFor(load) {
    if (load >= 88) return "#ef4444";
    if (load >= 74) return "#f59e0b";
    return aiMode ? "#10b981" : "#38bdf8";
  }

  function stepState(dt) {
    const w = Math.sin(elapsed * 1.5) * 3.5;
    let tgt = {};
    if (evKey === "lecture") {
      tgt = !aiMode
        ? { hall: 104 + w, labs: 58, lib: 26, sw1: 98 + w, sw2: 34, isp1: 96 + w, isp2: 18, lms: 68, uHall: 156, uLabs: 64, uLib: 24, steered: 0 }
        : { hall: 68 + w * 0.4, labs: 64, lib: 56, sw1: 62, sw2: 60, isp1: 58, isp2: 56, lms: 52, uHall: 102, uLabs: 82, uLib: 60, steered: 54 };
    } else if (evKey === "exam") {
      tgt = !aiMode
        ? { hall: 62, labs: 108 + w, lib: 32, sw1: 102 + w, sw2: 36, isp1: 88, isp2: 15, lms: 104 + w, uHall: 55, uLabs: 148, uLib: 30, steered: 0 }
        : { hall: 58, labs: 71 + w * 0.4, lib: 60, sw1: 66, sw2: 64, isp1: 54, isp2: 52, lms: 68, uHall: 68, uLabs: 106, uLib: 59, steered: 42 };
    } else { // lunch
      tgt = !aiMode
        ? { hall: 96 + w, labs: 74, lib: 92 + w, sw1: 99 + w, sw2: 41, isp1: 105 + w, isp2: 20, lms: 42, uHall: 128, uLabs: 78, uLib: 118, steered: 0 }
        : { hall: 69, labs: 67, lib: 68, sw1: 65, sw2: 64, isp1: 64, isp2: 62, lms: 36, uHall: 106, uLabs: 108, uLib: 110, steered: 38 };
    }

    ["hall", "labs", "lib", "sw1", "sw2", "isp1", "isp2", "lms"].forEach(k => {
      byId[k].load += (tgt[k] - byId[k].load) * Math.min(1, dt * 4.2);
    });
    byId.hall.users = tgt.uHall; byId.labs.users = tgt.uLabs; byId.lib.users = tgt.uLib;

    const maxAp = Math.max(byId.hall.load, byId.labs.load, byId.lib.load);
    const mbps = aiMode ? Math.round(92 - maxAp * 0.25) : Math.max(4, Math.round(45 - (maxAp - 65) * 0.95));
    const ping = aiMode ? Math.round(14 + maxAp * 0.12) : Math.round(35 + Math.pow(Math.max(0, maxAp - 65), 1.45) * 1.15);

    document.getElementById("cExp").textContent = aiMode ? "Smooth HD & Exams" : "Buffering / Timeouts!";
    document.getElementById("cExp").style.color = aiMode ? "#34d399" : "#f87171";
    document.getElementById("cAp").textContent = `${maxAp.toFixed(0)}%`;
    document.getElementById("cAp").style.color = maxAp >= 88 ? "#f87171" : "#34d399";
    document.getElementById("cMbps").textContent = `${mbps} Mbps`;
    document.getElementById("cMbps").style.color = mbps < 20 ? "#f87171" : "#34d399";
    document.getElementById("cPing").textContent = `${ping} ms`;
    document.getElementById("cPing").style.color = ping > 70 ? "#f87171" : "#34d399";
    document.getElementById("cIsp").textContent = `${byId.isp1.load.toFixed(0)}% / ${byId.isp2.load.toFixed(0)}%`;
    document.getElementById("cSteer").textContent = aiMode ? `${tgt.steered} devices` : "0 (Static AP)";

    const b = document.getElementById("cBanner");
    if (!aiMode) {
      b.style.borderColor = "#ef4444"; b.style.color = "#fca5a5";
      b.textContent = evKey === "exam"
        ? "❌ EXAM CONGESTION: Lab AP & ISP-1 choked (>100%) — Moodle submissions timing out!"
        : "❌ WI-FI CHOKED: Students stuck on overloaded AP while Library AP & ISP-2 sit almost idle!";
    } else {
      b.style.borderColor = "#10b981"; b.style.color = "#6ee7b7";
      b.textContent = "✅ AI predicted campus surge early — SDN-WLC steered devices to neighbor APs & split Dual-ISP!";
    }
  }

  function render(now) {
    if (lastTs === null) lastTs = now;
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;
    elapsed += dt;
    stepState(dt);

    const rect = canvas.getBoundingClientRect();
    const W = Math.max(360, rect.width), H = Math.max(360, rect.height);
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const P = makeProj(W, H);

    // Campus Ground Baseplate
    const g0 = P.toScreen(0, 0, 0), g1 = P.toScreen(9.2, 0, 0), g2 = P.toScreen(9.2, 7.6, 0), g3 = P.toScreen(0, 7.6, 0);
    const g1b = P.toScreen(9.2, 0, -12), g2b = P.toScreen(9.2, 7.6, -12), g3b = P.toScreen(0, 7.6, -12);
    poly([g3, g2, g2b, g3b], "#0a1a2a", "#1e293b", 1);
    poly([g1, g2, g2b, g1b], "#071320", "#1e293b", 1);
    poly([g0, g1, g2, g3], "#0c1d2e", "#1e3a5f", 1.3);

    // Subtle campus lawn & pathway markings
    ctx.strokeStyle = "rgba(56, 189, 248, 0.07)";
    for (let x = 0; x <= 9; x++) {
      const a = P.toScreen(x, 0, 0), b = P.toScreen(x, 7.6, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (let y = 0; y <= 7; y++) {
      const a = P.toScreen(0, y, 0), b = P.toScreen(9.2, y, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }

    // Underground Campus Fiber Links
    links.forEach(([aId, bId]) => {
      const a = byId[aId], b = byId[bId];
      const maxU = Math.max(a.load, b.load);
      const col = colFor(maxU);
      const pA = P.toScreen(a.gx + a.w * 0.5, a.gy + a.d * 0.5, 2);
      const pB = P.toScreen(b.gx + b.w * 0.5, b.gy + b.d * 0.5, 2);
      ctx.beginPath(); ctx.moveTo(pA.x, pA.y); ctx.lineTo(pB.x, pB.y);
      ctx.strokeStyle = col + (maxU >= 88 ? "bb" : "44");
      ctx.lineWidth = maxU >= 88 ? 3.0 : 1.7;
      ctx.stroke();
    });

    // Wireless Client Handover Arcs between adjacent buildings when AI+SDN-WLC is active!
    if (aiMode) {
      [["hall", "labs"], ["labs", "lib"]].forEach(([aId, bId]) => {
        const a = byId[aId], b = byId[bId];
        const pA = P.toScreen(a.gx + a.w * 0.5, a.gy + a.d * 0.5, a.h + 10);
        const pB = P.toScreen(b.gx + b.w * 0.5, b.gy + b.d * 0.5, b.h + 10);
        ctx.beginPath();
        ctx.moveTo(pA.x, pA.y);
        ctx.quadraticCurveTo((pA.x + pB.x) / 2 - 22, (pA.y + pB.y) / 2 - 24, pB.x, pB.y);
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // Animated Campus Data Packets
    if (packets.length < 44 && Math.random() < 0.7) {
      const [aId, bId] = links[Math.floor(Math.random() * links.length)];
      if (!aiMode && (bId === "isp2" || aId === "sw2") && Math.random() < 0.75) {
        // ISP-2 & Switch-2 underused in static mode
      } else {
        const hot = Math.max(byId[aId].load, byId[bId].load) >= 88;
        packets.push({ aId, bId, prog: 0, spd: hot ? 0.35 : 0.75, col: hot ? "#f87171" : "#22d3ee" });
      }
    }
    for (let i = packets.length - 1; i >= 0; i--) {
      const pk = packets[i];
      pk.prog += pk.spd * dt;
      if (pk.prog >= 1) { packets.splice(i, 1); continue; }
      const a = byId[pk.aId], b = byId[pk.bId];
      const pA = P.toScreen(a.gx + a.w * 0.5, a.gy + a.d * 0.5, 4);
      const pB = P.toScreen(b.gx + b.w * 0.5, b.gy + b.d * 0.5, 4);
      const x = pA.x + (pB.x - pA.x) * pk.prog, y = pA.y + (pB.y - pA.y) * pk.prog;
      ctx.beginPath(); ctx.arc(x, y, 3 * P.scale, 0, Math.PI * 2);
      ctx.fillStyle = pk.col; ctx.shadowColor = pk.col; ctx.shadowBlur = 7; ctx.fill(); ctx.shadowBlur = 0;
    }

    // Draw 3D Campus Buildings, Core Switches, Dual-ISPs & AI-WLC
    const sorted = [...nodes].sort((a, b) => (a.gx + a.gy) - (b.gx + b.gy));
    hitBoxes = [];

    sorted.forEach(n => {
      const col = colFor(n.load);
      if (n.kind === "ai") {
        const bob = aiMode ? Math.sin(elapsed * 2.4) * 5 : 0;
        drawIsoBox(P, n.gx, n.gy, 16 + bob, 0.72, 0.72, 32,
          aiMode ? "#22d3ee" : "#334155", aiMode ? "#6d28d9" : "#1e293b", aiMode ? "#0284c7" : "#0f172a",
          aiMode ? "#a5f3fc" : "#475569");
        const top = P.toScreen(n.gx + 0.36, n.gy + 0.36, 56 + bob);
        ctx.font = `800 ${Math.round(10 * P.scale)}px system-ui, sans-serif`;
        ctx.fillStyle = aiMode ? "#67e8f9" : "#64748b";
        ctx.textAlign = "center";
        ctx.fillText(aiMode ? "🧠 AI + SDN-WLC (ACTIVE)" : "🧠 AI-WLC (NOT DEPLOYED)", top.x, top.y);
        hitBoxes.push({ n, cx: top.x, cy: top.y + 22 * P.scale, rx: 32 * P.scale, ry: 28 * P.scale });
        return;
      }

      if (n.kind === "bldg") {
        // 3D Isometric Campus Building with Lit Glass Windows + Rooftop Wi-Fi Signal Rings!
        drawIsoBox(P, n.gx, n.gy, 0, n.w, n.d, n.h, "#1e293b", "#132238", "#0d1829", col);

        // Glowing windows on front-left wall
        for (let row = 0; row < 3; row++) {
          for (let colW = 0; colW < 3; colW++) {
            const wPt = P.toScreen(n.gx + 0.2 + colW * 0.36, n.gy + n.d, 12 + row * 14);
            ctx.fillStyle = n.load >= 88 ? "rgba(248,113,113,0.75)" : "rgba(56,189,248,0.65)";
            ctx.fillRect(wPt.x - 4 * P.scale, wPt.y - 3 * P.scale, 8 * P.scale, 5 * P.scale);
          }
        }

        // Rooftop Expanding Wi-Fi Signal Rings
        const roof = P.toScreen(n.gx + n.w * 0.5, n.gy + n.d * 0.5, n.h + 4);
        for (let ring = 0; ring < 2; ring++) {
          const ph = (elapsed * 0.8 + ring * 0.5) % 1.0;
          ctx.beginPath();
          ctx.ellipse(roof.x, roof.y, (10 + ph * 34) * P.scale, (5 + ph * 17) * P.scale, 0, 0, Math.PI * 2);
          ctx.strokeStyle = col;
          ctx.globalAlpha = (1 - ph) * 0.7;
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        const badge = `${n.load.toFixed(0)}% AP • ${n.users} users`;
        ctx.font = `700 ${Math.round(9.5 * P.scale)}px "JetBrains Mono", monospace`;
        const bw = ctx.measureText(badge).width + 10;
        ctx.fillStyle = "rgba(2, 6, 23, 0.88)"; ctx.strokeStyle = col;
        ctx.beginPath(); ctx.roundRect(roof.x - bw / 2, roof.y - 26 * P.scale, bw, 15 * P.scale, 5); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#f8fafc"; ctx.textAlign = "center";
        ctx.fillText(badge, roof.x, roof.y - 15 * P.scale);
        ctx.font = `800 ${Math.round(10 * P.scale)}px system-ui, sans-serif`;
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(`🏫 ${n.name}`, roof.x, roof.y - 31 * P.scale);

        hitBoxes.push({ n, cx: roof.x, cy: roof.y + 24 * P.scale, rx: 38 * P.scale, ry: 38 * P.scale });
        return;
      }

      // Core Switches, Campus LMS Server, Dual-ISP Gateways
      const topC = n.kind === "isp" ? "#1e3a5f" : (n.kind === "lms" ? "#2e1065" : "#1e293b");
      drawIsoBox(P, n.gx, n.gy, 0, n.w, n.d, n.h, topC, "#0f172a", "#0b1325", col);
      const tc = P.toScreen(n.gx + n.w * 0.5, n.gy + n.d * 0.5, n.h + 10);
      const badge = `${n.load.toFixed(0)}% load`;
      ctx.font = `700 ${Math.round(9.5 * P.scale)}px "JetBrains Mono", monospace`;
      const bw = ctx.measureText(badge).width + 10;
      ctx.fillStyle = "rgba(2, 6, 23, 0.88)"; ctx.strokeStyle = col;
      ctx.beginPath(); ctx.roundRect(tc.x - bw / 2, tc.y - 12 * P.scale, bw, 15 * P.scale, 5); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#f8fafc"; ctx.textAlign = "center";
      ctx.fillText(badge, tc.x, tc.y - 1.5 * P.scale);
      ctx.font = `700 ${Math.round(9.5 * P.scale)}px system-ui, sans-serif`;
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(n.name, tc.x, tc.y - 17 * P.scale);

      hitBoxes.push({ n, cx: tc.x, cy: tc.y + 22 * P.scale, rx: 30 * P.scale, ry: 30 * P.scale });
    });

    requestAnimationFrame(render);
  }

  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let hit = null;
    for (let i = hitBoxes.length - 1; i >= 0; i--) {
      const b = hitBoxes[i];
      if (Math.abs(mx - b.cx) <= b.rx && Math.abs(my - b.cy) <= b.ry) { hit = b.n; break; }
    }
    if (!hit) { tip.style.display = "none"; return; }
    let extra = hit.users !== undefined
      ? `<div class="t-r"><span class="t-k">Connected Devices</span><span class="t-v">${hit.users} students</span></div>`
      : "";
    tip.innerHTML = `
      <div class="t-h">${hit.name}</div>
      <div class="t-r"><span class="t-k">Role</span><span class="t-v">${hit.role}</span></div>
      ${extra}
      <div class="t-r"><span class="t-k">Live Utilization</span><span class="t-v">${hit.load.toFixed(1)}%</span></div>
    `;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 220, e.clientX + 14) + "px";
    tip.style.top = Math.min(window.innerHeight - 115, e.clientY + 14) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  requestAnimationFrame(render);
})();
</script>
</body>
</html>
"""


# =============================================================================
# 3. STREAMLIT TAB RENDERERS
# =============================================================================

def render_3d_datacenter_tab() -> None:
    """Tab showing physical 3D isometric server racks, fiber trunks & AI Brain Core."""
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,#091428,#112647);border:1px solid #1e3a5f;border-radius:12px;padding:16px 20px;margin-bottom:12px;color:#f8fafc;">
          <h3 style="margin:0 0 4px 0;color:#f8fafc;">🏢 3D Isometric Physical Cloud Data Center (Interactive Live Simulation)</h3>
          <p style="margin:0;font-size:13.5px;color:#cbd5e1;">
            Real-time 60fps physical server hall visualization — <b>not a pre-recorded video</b>. Toggle between
            <b>Traditional Static Routing</b> and <b>Our AI + SDN Core</b>, trigger a live Flash Surge or Cabinet Failure,
            and hover over any physical server rack to inspect blade temperature and utilization.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    components.html(ISOMETRIC_DC_HTML, height=645, scrolling=False)


def render_campus_wifi_tab() -> None:
    """Faculty-ready Institute Campus Wi-Fi Congestion Demo + Future Upgrade Roadmap."""
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,#082032,#0d324d);border:1px solid #1e4b6e;border-radius:12px;padding:16px 20px;margin-bottom:12px;color:#f8fafc;">
          <h3 style="margin:0 0 4px 0;color:#f8fafc;">📶 Institute Smart Campus Wi-Fi Congestion Demo (Faculty Extension)</h3>
          <p style="margin:0;font-size:13.5px;color:#cbd5e1;">
            Demonstrates how our <b>SVD + AI Traffic Forecaster + SDN Controller</b> eliminates college Wi-Fi slowdowns
            during class-change rushes, online lab exams, and lunch breaks—balancing both <b>campus wired backhaul / Dual-ISPs</b>
            today and <b>Access Point client steering</b> as a Phase-2 SDN-WLC upgrade.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(CAMPUS_WIFI_HTML, height=635, scrolling=False)

    st.markdown("### How It Solves Institute Wi-Fi Congestion (Current Scope vs. Phase-2 Upgrade)")
    c1, c2 = st.columns(2)
    with c1:
        st.success(
            "**✅ Ready Today — Wired Campus Backhaul & Dual-ISP Balancing**\n\n"
            "* **Predicts Timetable Surges:** Learns recurring 10:00 AM lecture, exam submission, and hostel evening spikes.\n"
            "* **Eliminates Core & ISP Bottlenecks:** Our existing SVD + Neural Forecaster + WCMP engine steers building uplinks across Campus Core Switches and splits load across Primary/Backup ISP pipes automatically.\n"
            "* **Zero Hardware Replacement:** Runs on existing campus switches via standard SDN / SNMP telemetry."
        )
    with c2:
        st.info(
            "**🚀 Phase-2 Future Upgrade — Wireless RF & AP Steering (SDN-WLC)**\n\n"
            "* **Smart AP Utility Scoring:** Integrates with an SDN Wireless LAN Controller (e.g., OpenWiFi / Aruba / Cisco WLC) scoring each AP by load, signal strength (RSSI), delay, and packet loss.\n"
            "* **Proactive 802.11k/v Client Steering:** Smoothly hands off student laptops/phones from a saturated Lecture Hall AP to an adjacent corridor or Library AP before buffering starts.\n"
            "* **QoS Prioritization:** Reserves guaranteed bandwidth for Exam Portals / LMS over background streaming."
        )


if __name__ == "__main__":
    st.set_page_config(page_title="3D Data Center & Campus Wi-Fi Demo", page_icon="🏢", layout="wide")
    t1, t2 = st.tabs(["🏢 3D Isometric Data Center", "📶 Campus Wi-Fi Demo"])
    with t1:
        render_3d_datacenter_tab()
    with t2:
        render_campus_wifi_tab()