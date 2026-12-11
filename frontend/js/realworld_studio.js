/* ============================================================================
 * AETHER-NOC · 60 FPS Real-World Analogy Studio, GPU Rack Twin & ROI Engine
 * File: frontend/js/realworld_studio.js
 * Features:
 *   - 5 Live Animated Real-World Domains (Highway/Waze, Wi-Fi 7 MLO,
 *     AI/LLM GPU Racks, 5G Telecom Core, Cloud Gaming & FinTech HFT)
 *   - 60 FPS Dual-Trace Tail-Latency Oscilloscope with live % reduction HUD
 *   - 2026 Cloud Hardware Cost & Speed ROI Calculator (USD + INR Crore)
 *   - Dynamic Architecture Translation Tables (Data Centre -> Target Industry)
 * ============================================================================ */

(function (global) {
  "use strict";

  const FONT_SANS = "Inter, Segoe UI, system-ui, sans-serif";
  const FONT_MONO = "JetBrains Mono, Cascadia Code, Consolas, monospace";

  const DOMAIN_SPECS = {
    highway: {
      title: "SMART HIGHWAY BRIDGES · PAINTED SIGNS vs. PREDICTIVE WAZE",
      faultLabel: "Bridge A Pothole / Lane Block",
      problem:
        "Static ECMP behaves like painted highway signs permanently forcing 50% of cars onto Bridge A and 50% onto Bridge B. When Bridge A hits a hidden lane narrowing (gray failure), static signs blindly keep pouring traffic into gridlock.",
      solution:
        "TCN-GRU-MHA acts like predictive Waze anticipating rush-hour waves before ramps saturate; Graph Laplacian λ₂ scores structural bridge health; OpenFlow WCMP shifts overhead gantry splits (18% / 82%) smoothly in real time.",
      mapping: [
        ["Compute Servers (H-0..H-15)", "City Districts & EV Hubs", "Generate origin-destination commuter flows"],
        ["Leaf / ToR Switches", "Smart Highway Interchanges", "Measure queue lengths & split highway lanes"],
        ["Spine Core & Fiber Links", "Expressway Bridges (Bridge A & B)", "Carry cross-city trunk capacity"],
        ["Silent Optical Degradation", "Unreported Pothole / Lane Narrowing", "Detected when speed drops at normal car count"],
        ["OpenFlow WCMP Weights", "Dynamic Overhead Gantry Split (18%/82%)", "Drains queues before standstill gridlock"],
        ["SVD Rank-k Compression", "City Commute Eigen-Patterns", "Separates weekday rhythm from sudden accidents"],
      ],
    },
    wifi: {
      title: "WI-FI 7 CAMPUS MESH · STATIC 5 GHz vs. PREDICTIVE MLO STEERING",
      faultLabel: "5 GHz RF Interference Storm",
      problem:
        "In stadiums, lecture halls, and factories, hundreds of devices crowd one Wi-Fi Access Point or hit hidden RF interference (wireless gray failure). Legacy roaming waits until video calls freeze before switching bands.",
      solution:
        "Neural forecasting predicts crowd bandwidth surges 1–6 intervals ahead, Graph Laplacian λ₂ spots weak mesh relays, and weighted steering balances clients cleanly across 5 GHz & 6 GHz Multi-Link Operation (MLO) channels.",
      mapping: [
        ["Compute Servers (H-0..H-15)", "Laptops, Phones, IoT & AR/VR Clients", "Generate bursty upload/download flows"],
        ["Leaf / ToR Switches", "Wi-Fi 7 Access Points (APs)", "Aggregate wireless clients per room/zone"],
        ["Spine Core & Fiber Links", "Multi-Band MLO Backhaul (5/6 GHz)", "Carry aggregated traffic to campus gateway"],
        ["Silent Optical Degradation", "Hidden RF Interference / Channel Noise", "Caught by observable EWMA latency/loss"],
        ["OpenFlow WCMP Weights", "MLO Band-Steering & Airtime Split", "Shifts flows dynamically onto clean 6 GHz"],
        ["SVD Rank-k Compression", "Campus Client-Mobility Matrix", "Keeps WLAN controller real-time at scale"],
      ],
    },
    gpu: {
      title: "AI / LLM GPU TRAINING RACKS · ALLREDUCE STRAGGLERS vs. SPECTRAL WCMP",
      faultLabel: "Silent Optical Decay (ToR→Spine-0)",
      problem:
        "During distributed LLM training (AllReduce gradient sync), thousands of GPUs wait for the slowest tail packet. One congested spine or dirty optical transceiver stalls millions of dollars of idle GPU compute.",
      solution:
        "Neural forecasting anticipates collective burst waves before switch buffers overflow; Graph Laplacian λ₂ penalizes fragile cut-set uplinks; EWMA telemetry catches silent optical decay to keep GPU blades green and active.",
      mapping: [
        ["Compute Servers (H-0..H-15)", "8× NVIDIA H100 / B200 GPU Blades", "Synchronize multi-GB gradient tensors"],
        ["Leaf / ToR Switches", "400G / 800G Rail-Optimised ToR Switches", "Connect GPUs inside a compute rack"],
        ["Spine Core & Fiber Links", "Non-Blocking 800G RoCEv2 Spine Core", "Provide full bisection bandwidth across racks"],
        ["Silent Optical Degradation", "Dirty Optical Transceiver / High BER", "Silent drops while switch port stays UP"],
        ["OpenFlow WCMP Weights", "Adaptive ECMP / Packet-Spraying Split", "Prevents RoCEv2 PFC pause-frame storms"],
        ["SVD Rank-k Compression", "Distributed Job Traffic Matrix", "Retains >95% collective variance in low rank"],
      ],
    },
    "5g": {
      title: "5G TELECOM BACKHAUL CORE · STATIC RING vs. SELF-HEALING SRv6 WCMP",
      faultLabel: "Metro Fiber Trench Cut",
      problem:
        "Mobile carriers (Jio, Airtel, Verizon) face synchronized evening OTT / live sports traffic surges plus sudden fiber trench cuts that overload backup regional metro rings.",
      solution:
        "Multi-horizon forecasting predicts cell-sector traffic ramps hours ahead; spectral λ₂ tracks ring algebraic connectivity; SDN WCMP pre-shifts backhaul flows across redundant DWDM optical spines.",
      mapping: [
        ["Compute Servers (H-0..H-15)", "5G gNodeB Cell Towers & Edge MEC", "Ingest mobile video & user traffic"],
        ["Leaf / ToR Switches", "Metro Aggregation Routers", "Concentrate regional cell-tower backhaul"],
        ["Spine Core & Fiber Links", "National DWDM Optical Spines", "Interconnect cities & core data centres"],
        ["Silent Optical Degradation", "Fiber Bending Loss / Rain Fade", "Detected via EWMA jitter & packet loss"],
        ["OpenFlow WCMP Weights", "Segment Routing (SRv6) / MPLS-TE Split", "Balances flows across redundant fiber rings"],
        ["SVD Rank-k Compression", "City-to-City Diurnal Demand Matrix", "Separates daily trend from flash crowds"],
      ],
    },
    gaming: {
      title: "CLOUD GAMING & FINTECH HFT · TAIL-LATENCY SPIKES vs. SLA WCMP",
      faultLabel: "Switch Buffer Micro-Drop",
      problem:
        "In cloud gaming and high-frequency financial trading, average bandwidth is irrelevant—a single 40 ms p99 tail-latency spike causes frame stutter or missed order execution.",
      solution:
        "Flow-aware priority scheduling (Real-Time > Video > Bulk) paired with proactive spectral load balancing pins latency-critical streams onto clean, low-queue spines before microbursts form.",
      mapping: [
        ["Compute Servers (H-0..H-15)", "Matching Engines / Cloud Render Blades", "Emit strict SLA real-time streams"],
        ["Leaf / ToR Switches", "Ultra-Low-Latency Cut-Through ToRs", "Enforce priority queues & telemetry probes"],
        ["Spine Core & Fiber Links", "Redundant Exchange / Edge Spines", "Guarantee deterministic sub-ms hops"],
        ["Silent Optical Degradation", "Micro-Drop Buffer / Bad SFP Optic", "Flags rising p95 latency immediately"],
        ["OpenFlow WCMP Weights", "SLA-Aware Multipath Flow Placement", "Pins critical flows to cleanest spine"],
        ["SVD Rank-k Compression", "Burst Anomaly Isolation (T = Lₖ + S)", "Sparse residual S flags sudden market bursts"],
      ],
    },
  };

  const DOMAIN_LABELS = {
    wifi: { leftNode: "CLIENT", leftSub: "Laptop/VR", midNode: "WiFi7-AP", rightNode: "MLO-BAND", baseSub: "Static 5 GHz Lock (Congested)", propSub: "AI Predictive MLO Steering (5/6 GHz)", faultShort: "RF NOISE" },
    "5g": { leftNode: "gNodeB", leftSub: "5G Tower", midNode: "METRO-AGG", rightNode: "DWDM-CORE", baseSub: "Static Ring Hash → Evening Buffering", propSub: "AI Forecast + SRv6 WCMP Self-Healing", faultShort: "FIBER CUT" },
    gaming: { leftNode: "STREAM", leftSub: "SLA Prio", midNode: "EDGE-ToR", rightNode: "EXCHANGE", baseSub: "Shared Queue → Frame Stutter / p99", propSub: "Priority + Spectral Clean-Path Pinning", faultShort: "MICRO-DROP" },
  };

  function cubicPt(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
    const m = 1 - t;
    return {
      x: m * m * m * x0 + 3 * m * m * t * cx1 + 3 * m * t * t * cx2 + t * t * t * x1,
      y: m * m * m * y0 + 3 * m * m * t * cy1 + 3 * m * t * t * cy2 + t * t * t * y1,
    };
  }

  class RealWorldStudio {
    constructor() {
      this.mainCanvas = document.getElementById("rwMainCanvas");
      this.oscCanvas = document.getElementById("rwOscCanvas");
      this.oscReadout = document.getElementById("rwOscReadout");

      this.domain = "highway";
      this.faultOn = true;
      this.surgeOn = false;
      this.active = false;
      this.snap = null;

      this.entsL = Array.from({ length: 34 }, (_, i) => ({
        id: i, p: (i * 0.083) % 1.0, lane: (i % 3) - 1, spd: 0.16 + (i % 5) * 0.025, prio: i % 4 === 0, rack: i % 4, spine: i % 2,
      }));
      this.entsR = Array.from({ length: 34 }, (_, i) => ({
        id: i, p: (i * 0.083) % 1.0, lane: (i % 3) - 1, spd: 0.16 + (i % 5) * 0.025, prio: i % 4 === 0, rack: i % 4, spine: i % 2,
      }));

      this.oscLen = 190;
      this.oscBase = new Array(this.oscLen).fill(1.4);
      this.oscProp = new Array(this.oscLen).fill(0.65);
      this.oscTimer = 0;

      this._lastT = performance.now();
      this._bindUI();
      this._renderDomainInfo();
      this.updateROI();
      this._startLoop();
    }

    setActive(isActive) {
      this.active = Boolean(isActive);
      if (this.active) {
        this._resize();
        this.updateROI();
      }
    }

    updateState(snap) {
      this.snap = snap;
      if (this.active) this.updateROI();
    }

    getRoiSnapshot() {
      const tierRaw = (document.getElementById("selRoiTier")?.value || "3.50|0.70|H100 SXM").split("|");
      const hrRate = parseFloat(tierRaw[0]) || 3.5;
      const kwUnit = parseFloat(tierRaw[1]) || 0.7;
      const tierName = tierRaw[2] || "H100 SXM";
      const units = parseInt(document.getElementById("rngRoiUnits")?.value || "512", 10);
      const hrsDay = parseInt(document.getElementById("rngRoiHrs")?.value || "20", 10);

      const h = this.snap?.history;
      const hasLive = Boolean(h && h.steps && h.steps.length > 0);
      const avg = (arr, def) => (arr && arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : def);

      const peakBase = hasLive ? avg(h.peak_util_base, 88) : 88.4;
      const peakProp = hasLive ? avg(h.peak_util_prop, 62) : 61.8;
      const dropBase = hasLive ? avg(h.drop_rate_base, 3.8) : 3.85;
      const dropProp = hasLive ? avg(h.drop_rate_prop, 0.25) : 0.24;
      const latBase = hasLive ? avg(h.p95_delay_base, 1.9) : 1.92;
      const latProp = hasLive ? avg(h.p95_delay_prop, 0.74) : 0.74;
      const fctBase = hasLive ? avg(h.fct_base, 5.4) : 5.45;
      const fctProp = hasLive ? avg(h.fct_prop, 2.7) : 2.68;

      const ecmpStall = Math.min(28, 4.2 + dropBase * 3.1 + Math.max(0, latBase - 0.6) * 2.2);
      const propStall = Math.min(18, 1.8 + dropProp * 2.6 + Math.max(0, latProp - 0.6) * 1.6);
      const ecmpGpuEff = Math.max(62, 96 - ecmpStall);
      const propGpuEff = Math.max(ecmpGpuEff + 2.8, Math.min(97.5, 96 - propStall));
      const effGain = Math.max(1.8, propGpuEff - ecmpGpuEff);
      const speedupPct = fctBase > fctProp ? Math.max(6, ((fctBase - fctProp) / Math.max(fctBase, 1e-6)) * 100) : 15.2;

      const annualSpendUsd = units * hrRate * hrsDay * 365;
      const savedUsd = annualSpendUsd * (effGain / 100);
      const savedInrCr = (savedUsd * 86) / 1e7;
      const jobHrsProp = 100 * (1 - Math.min(0.45, speedupPct / 100));
      const switchesSaved = Math.max(1, Math.round((units / 32) * Math.min(0.35, Math.max(0.12, (peakBase - peakProp) / 100))));
      const capexUsd = switchesSaved * 18000;
      const mwhSaved = (units * kwUnit * hrsDay * 365 * (effGain / 100) * 0.45) / 1000;

      return {
        tierName, hrRate, units, hrsDay,
        peakBase, peakProp, dropBase, dropProp, latBase, latProp,
        ecmpGpuEff, propGpuEff, effGain, speedupPct,
        savedUsd, savedInrCr, jobHrsProp, capexUsd, mwhSaved,
      };
    }

    updateROI() {
      const r = this.getRoiSnapshot();
      const uEl = document.getElementById("valRoiUnits");
      const hEl = document.getElementById("valRoiHrs");
      if (uEl) uEl.textContent = `${r.units} Units`;
      if (hEl) hEl.textContent = `${r.hrsDay} hrs/day`;

      const grid = document.getElementById("roiKpiGrid");
      if (grid) {
        grid.innerHTML = `
          <div class="roi-box">
            <span>ANNUAL COST SAVED</span>
            <strong>$${(r.savedUsd / 1e6).toFixed(2)}M / yr</strong>
            <small>₹${r.savedInrCr.toFixed(2)} Cr / yr saved</small>
          </div>
          <div class="roi-box" style="border-left-color:#38BDF8;">
            <span>DISTRIBUTED JOB SPEEDUP</span>
            <strong>${r.speedupPct.toFixed(1)}% Faster</strong>
            <small>100h job → ${r.jobHrsProp.toFixed(1)}h</small>
          </div>
          <div class="roi-box" style="border-left-color:#818CF8;">
            <span>COMPUTE UTIL RECOVERED</span>
            <strong>+${r.effGain.toFixed(1)}%</strong>
            <small>${Math.round((r.units * r.effGain) / 100)} units freed from stall</small>
          </div>
          <div class="roi-box" style="border-left-color:#F59E0B;">
            <span>SWITCH CAPEX &amp; POWER</span>
            <strong>$${(r.capexUsd / 1e3).toFixed(0)}K CAPEX</strong>
            <small>${r.mwhSaved.toFixed(0)} MWh / yr energy saved</small>
          </div>
        `;
      }

      const scales = [64, 128, 256, 512, 1024, 2048, 4096];
      const savingsM = scales.map((s) => (s * r.hrRate * r.hrsDay * 365 * (r.effGain / 100)) / 1e6);
      if (global.NOCCharts) {
        global.NOCCharts.renderRoiScaleChart(scales, savingsM, r.units);
      }
    }

    _bindUI() {
      const bar = document.getElementById("rwDomainBar");
      if (bar) {
        bar.querySelectorAll(".dom-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            bar.querySelectorAll(".dom-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            this.domain = btn.dataset.dom || "highway";
            this._renderDomainInfo();
            this._syncToggleButtons();
          });
        });
      }

      const btnFault = document.getElementById("btnRwFault");
      const btnSurge = document.getElementById("btnRwSurge");
      if (btnFault) {
        btnFault.addEventListener("click", () => {
          this.faultOn = !this.faultOn;
          this._syncToggleButtons();
        });
      }
      if (btnSurge) {
        btnSurge.addEventListener("click", () => {
          this.surgeOn = !this.surgeOn;
          this._syncToggleButtons();
        });
      }

      ["selRoiTier", "rngRoiUnits", "rngRoiHrs"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener("input", () => this.updateROI());
      });

      window.addEventListener("resize", () => {
        if (this.active) {
          this._resize();
          this.updateROI();
        }
      });
      this._syncToggleButtons();
    }

    _syncToggleButtons() {
      const spec = DOMAIN_SPECS[this.domain] || DOMAIN_SPECS.highway;
      const btnFault = document.getElementById("btnRwFault");
      const btnSurge = document.getElementById("btnRwSurge");
      if (btnFault) {
        btnFault.textContent = `⚠ ${spec.faultLabel}: ${this.faultOn ? "ON" : "OFF"}`;
        btnFault.className = this.faultOn ? "btn btn-danger" : "btn btn-ghost";
      }
      if (btnSurge) {
        btnSurge.textContent = `⚡ Rush-Hour Surge: ${this.surgeOn ? "ON (1.6×)" : "OFF"}`;
        btnSurge.className = this.surgeOn ? "btn btn-amber" : "btn btn-ghost";
      }
    }

    _renderDomainInfo() {
      const spec = DOMAIN_SPECS[this.domain] || DOMAIN_SPECS.highway;
      const titleEl = document.getElementById("rwMapTitle");
      const expEl = document.getElementById("rwExplainBox");
      const tblEl = document.getElementById("rwMappingTable");

      if (titleEl) titleEl.textContent = `ARCHITECTURE TRANSLATION · ${spec.title}`;
      if (expEl) {
        expEl.innerHTML = `
          <div><strong style="color:#FCA5A5;">Bottleneck:</strong> ${spec.problem}</div>
          <div style="margin-top:6px;"><strong style="color:#6EE7B7;">How Our Math + AI Solves It:</strong> ${spec.solution}</div>
        `;
      }
      if (tblEl) {
        const rows = spec.mapping
          .map(([dc, rw, role]) => `<tr><td><strong>${dc}</strong></td><td style="color:#7DD3FC;">${rw}</td><td>${role}</td></tr>`)
          .join("");
        tblEl.innerHTML = `
          <table class="noc-table">
            <thead><tr><th>Data Centre Layer</th><th>Real-World Equivalent</th><th>Operational Role</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        `;
      }
    }

    _resize() {
      [this.mainCanvas, this.oscCanvas].forEach((c) => {
        if (!c) return;
        const r = c.getBoundingClientRect();
        if (r.width < 20 || r.height < 20) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        c.width = Math.floor(r.width * dpr);
        c.height = Math.floor(r.height * dpr);
      });
    }

    _startLoop() {
      const frame = (now) => {
        const dt = Math.min(0.05, Math.max(0.001, (now - this._lastT) / 1000));
        this._lastT = now;
        if (this.active) {
          this._renderMain(dt, now / 1000);
          this._renderOsc(dt, now / 1000);
        }
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    }

    _renderMain(dt, timeSec) {
      const c = this.mainCanvas;
      if (!c) return;
      const r = c.getBoundingClientRect();
      if (r.width < 40 || r.height < 40) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (c.width !== Math.floor(r.width * dpr) || c.height !== Math.floor(r.height * dpr)) {
        c.width = Math.floor(r.width * dpr);
        c.height = Math.floor(r.height * dpr);
      }

      const ctx = c.getContext("2d");
      const W = r.width;
      const H = r.height;
      const half = Math.floor(W / 2);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const panes = [
        { x: 0, w: half, isProp: false, ents: this.entsL },
        { x: half, w: W - half, isProp: true, ents: this.entsR },
      ];

      for (const pane of panes) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(pane.x, 0, pane.w, H);
        ctx.clip();
        ctx.translate(pane.x, 0);

        if (this.domain === "highway") this._drawHighway(ctx, pane.w, H, pane.ents, pane.isProp, dt, timeSec);
        else if (this.domain === "gpu") this._drawGpuRackTwin(ctx, pane.w, H, pane.ents, pane.isProp, dt, timeSec);
        else this._drawDomainTopology(ctx, pane.w, H, pane.ents, pane.isProp, dt, timeSec, DOMAIN_LABELS[this.domain] || DOMAIN_LABELS.wifi);

        ctx.restore();
      }

      // Split divider
      ctx.strokeStyle = "#1E293B";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(half, 0);
      ctx.lineTo(half, H);
      ctx.stroke();
    }

    _drawPaneHeader(ctx, W, isProp, subtitle, pillText) {
      ctx.fillStyle = isProp ? "#34D399" : "#F87171";
      ctx.font = `800 11px ${FONT_SANS}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(isProp ? "PROPOSED · AI PREDICTIVE + SPECTRAL WCMP" : "BASELINE · STATIC HASH ECMP (NO AI)", 14, 21);
      ctx.fillStyle = "#94A3B8";
      ctx.font = `600 9.5px ${FONT_SANS}`;
      ctx.fillText(subtitle, 14, 35);

      ctx.fillStyle = isProp ? "rgba(6, 78, 59, 0.65)" : "rgba(69, 10, 10, 0.68)";
      ctx.strokeStyle = isProp ? "rgba(52, 211, 153, 0.5)" : "rgba(248, 113, 113, 0.5)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(W - 182, 9, 168, 24, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = isProp ? "#6EE7B7" : "#FCA5A5";
      ctx.font = `700 9.5px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.fillText(pillText, W - 98, 24.5);
    }

    _drawHighway(ctx, W, H, ents, isProp, dt, timeSec) {
      const topY = H * 0.37, botY = H * 0.75, midY = H * 0.56;
      const xStart = 30, xSplit = W * 0.25, xMerge = W * 0.77, xEnd = W - 28;
      const splitTop = isProp ? (this.faultOn ? 18 : 50) : 50;
      const splitBot = 100 - splitTop;
      const jamPct = !isProp && this.faultOn ? (this.surgeOn ? 94 : 79) : this.surgeOn ? 46 : 24;

      this._drawPaneHeader(
        ctx, W, isProp,
        isProp ? `Predictive Waze Gantry: Bridge A ${splitTop}% · Bridge B ${splitBot}%` : "Static Painted Highway Sign: Fixed 50% / 50%",
        isProp ? `Flow Speed: ${this.surgeOn ? 85 : 96} km/h` : `Bridge A Jam: ${jamPct}%`
      );

      const road = (x0, y0, cx1, cy1, cx2, cy2, x1, y1, congested) => {
        ctx.save();
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(cx1, cy1, cx2, cy2, x1, y1);
        ctx.strokeStyle = congested ? "#3B151B" : "#182338";
        ctx.lineWidth = 34; ctx.stroke();
        ctx.strokeStyle = congested ? "#EF4444" : "#334155";
        ctx.lineWidth = 36; ctx.globalAlpha = 0.35; ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.setLineDash([10, 10]); ctx.strokeStyle = "#64748B"; ctx.lineWidth = 1.4; ctx.stroke();
        ctx.restore();
      };

      road(xStart, midY, xStart + 35, midY, xSplit - 18, midY, xSplit, midY, false);
      road(xSplit, midY, xSplit + 48, topY, xMerge - 48, topY, xMerge, midY, !isProp && this.faultOn);
      road(xSplit, midY, xSplit + 48, botY, xMerge - 48, botY, xMerge, midY, false);
      road(xMerge, midY, xMerge + 22, midY, xEnd - 22, midY, xEnd, midY, false);

      // Gantry
      ctx.fillStyle = "#0F172A"; ctx.strokeStyle = isProp ? "#38BDF8" : "#F87171"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.roundRect(xSplit - 46, midY - 46, 92, 24, 5); ctx.fill(); ctx.stroke();
      ctx.fillStyle = isProp ? "#7DD3FC" : "#FCA5A5"; ctx.font = `700 8.5px ${FONT_MONO}`; ctx.textAlign = "center";
      ctx.fillText(isProp ? `AI: ${splitTop}% / ${splitBot}%` : "FIXED 50 / 50", xSplit, midY - 31);

      const brMidX = (xSplit + xMerge) / 2;
      ctx.fillStyle = "#CBD5E1"; ctx.font = `700 9.5px ${FONT_SANS}`;
      ctx.fillText("BRIDGE A (SPN-0 LINK)", brMidX, topY - 25);
      ctx.fillText("BRIDGE B (SPN-1 LINK)", brMidX, botY + 32);

      if (this.faultOn) {
        const pulse = 0.65 + 0.35 * Math.sin(timeSec * 6);
        ctx.save();
        ctx.fillStyle = `rgba(245, 158, 11, ${0.22 * pulse})`;
        ctx.strokeStyle = "#F59E0B"; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.roundRect(brMidX - 48, topY - 14, 96, 28, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#FDE68A"; ctx.font = `800 8.5px ${FONT_SANS}`;
        ctx.fillText("⚠ GRAY FAILURE", brMidX, topY - 1);
        ctx.font = `700 7.5px ${FONT_MONO}`;
        ctx.fillText("25% SPEED CAP", brMidX, topY + 9);
        ctx.restore();
      }

      const spdMult = this.surgeOn ? 1.48 : 1.0;
      ents.forEach((e, idx) => {
        const useTop = isProp ? (this.faultOn ? idx % 6 === 0 : idx % 2 === 0) : idx % 2 === 0;
        let effSpd = e.spd * spdMult;
        if (useTop && this.faultOn && e.p > 0.24 && e.p < 0.72) effSpd *= isProp ? 0.45 : 0.13;
        e.p = (e.p + dt * effSpd) % 1.0;

        let pt;
        const laneOff = e.lane * 5.5;
        if (e.p < 0.2) {
          const u = e.p / 0.2;
          pt = { x: xStart + u * (xSplit - xStart), y: midY + laneOff };
        } else if (e.p < 0.8) {
          const u = (e.p - 0.2) / 0.6;
          const ty = useTop ? topY : botY;
          pt = cubicPt(xSplit, midY + laneOff, xSplit + 48, ty + laneOff, xMerge - 48, ty + laneOff, xMerge, midY + laneOff, u);
        } else {
          const u = (e.p - 0.8) / 0.2;
          pt = { x: xMerge + u * (xEnd - xMerge), y: midY + laneOff };
        }

        const braking = useTop && this.faultOn && e.p > 0.22 && e.p < 0.70;
        ctx.save();
        ctx.fillStyle = braking ? "#EF4444" : isProp ? "#38BDF8" : "#CBD5E1";
        ctx.shadowColor = braking ? "#EF4444" : isProp ? "#38BDF8" : "#94A3B8";
        ctx.shadowBlur = braking ? 8 : 4;
        ctx.beginPath(); ctx.roundRect(pt.x - 5.5, pt.y - 2.6, 11, 5.2, 2); ctx.fill();
        ctx.fillStyle = "#FEF08A"; ctx.fillRect(pt.x + 4.5, pt.y - 1.8, 1.5, 3.6);
        ctx.restore();
      });
    }

    _drawGpuRackTwin(ctx, W, H, ents, isProp, dt, timeSec) {
      const r = this.getRoiSnapshot();
      const eff = isProp ? r.propGpuEff : (this.faultOn ? Math.min(r.ecmpGpuEff, 74) : r.ecmpGpuEff);
      this._drawPaneHeader(
        ctx, W, isProp,
        isProp ? "AI Forecast + Spectral λ₂ → Zero AllReduce Stragglers" : "Static ECMP → Optical Queue Build-Up & GPU Stall",
        `GPU Active: ${eff.toFixed(1)}%`
      );

      // Spines at top
      const spnY = 66, spnW = 114, spnH = 34;
      const spnX = [W * 0.30, W * 0.70];
      spnX.forEach((sx, idx) => {
        const sh = isProp ? (this.faultOn ? (idx === 0 ? 22 : 78) : 50) : 50;
        const hot = !isProp && idx === 0 && (this.faultOn || this.surgeOn);
        ctx.fillStyle = "#111C33"; ctx.strokeStyle = hot ? "#EF4444" : isProp ? "#38BDF8" : "#64748B"; ctx.lineWidth = hot ? 2 : 1.3;
        ctx.beginPath(); ctx.roundRect(sx - spnW / 2, spnY - spnH / 2, spnW, spnH, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#F8FAFC"; ctx.font = `700 9.5px ${FONT_SANS}`; ctx.textAlign = "center";
        ctx.fillText(`SPINE-${idx} (${sh}%)`, sx, spnY - 2);
        ctx.fillStyle = hot ? "#FCA5A5" : "#7DD3FC"; ctx.font = `700 8px ${FONT_MONO}`;
        ctx.fillText(hot ? "CONGESTED QUEUE" : "BALANCED 800G", sx, spnY + 10);
      });

      // 4 Physical GPU Racks
      const rackW = Math.min(92, (W - 60) / 4 - 10);
      const rackH = 140;
      const rackY = H - rackH - 36;
      const startX = (W - (rackW * 4 + 36)) / 2;

      for (let rk = 0; rk < 4; rk++) {
        const rx = startX + rk * (rackW + 12);
        const rcx = rx + rackW / 2;

        spnX.forEach((sx, sIdx) => {
          const bad = rk === 0 && sIdx === 0 && this.faultOn;
          const hot = !isProp && sIdx === 0 && (this.faultOn || this.surgeOn);
          const lCol = bad ? "#EF4444" : hot ? "#F59E0B" : isProp ? "#10B981" : "#38BDF8";
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(rcx, rackY);
          ctx.bezierCurveTo(rcx, rackY - 28, sx, spnY + 28, sx, spnY + spnH / 2);
          ctx.strokeStyle = lCol;
          ctx.lineWidth = bad ? 2.2 : hot ? 2.8 : 1.7;
          ctx.globalAlpha = bad ? 0.9 : 0.65;
          if (bad) ctx.setLineDash([6, 4]);
          ctx.stroke();
          ctx.restore();
        });

        ctx.fillStyle = "#0E172A"; ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.roundRect(rx, rackY, rackW, rackH, 6); ctx.fill(); ctx.stroke();

        ctx.fillStyle = "#1E293B"; ctx.fillRect(rx + 4, rackY + 4, rackW - 8, 15);
        ctx.fillStyle = "#38BDF8"; ctx.font = `700 8px ${FONT_MONO}`; ctx.textAlign = "center";
        ctx.fillText(`ToR-${rk}`, rcx, rackY + 14.5);

        const stalledCnt = !isProp && this.faultOn ? (this.surgeOn ? 3 : 2) : 0;
        for (let b = 0; b < 5; b++) {
          const by = rackY + 24 + b * 22;
          const isStalled = b < stalledCnt;
          const bCol = isStalled ? "#EF4444" : !isProp && this.surgeOn ? "#F59E0B" : "#10B981";
          ctx.fillStyle = "#070D19"; ctx.strokeStyle = isStalled ? "rgba(239,68,68,0.65)" : "#1E293B";
          ctx.beginPath(); ctx.roundRect(rx + 6, by, rackW - 12, 17, 3); ctx.fill(); ctx.stroke();

          const blink = 0.55 + 0.45 * Math.sin(timeSec * (isStalled ? 9 : 4) + rk * 2 + b);
          ctx.fillStyle = bCol; ctx.globalAlpha = blink;
          ctx.beginPath(); ctx.arc(rx + 12, by + 8.5, 2.5, 0, Math.PI * 2); ctx.fill();
          ctx.globalAlpha = 1;

          const bw = rackW - 28;
          ctx.fillStyle = "#1E293B"; ctx.fillRect(rx + 19, by + 6, bw, 5);
          ctx.fillStyle = bCol; ctx.fillRect(rx + 19, by + 6, bw * (isStalled ? 0.22 : isProp ? 0.90 : 0.64), 5);
        }

        ctx.fillStyle = "#94A3B8"; ctx.font = `700 8.5px ${FONT_SANS}`; ctx.textAlign = "center";
        ctx.fillText(`HGX-RACK-${String.fromCharCode(65 + rk)}`, rcx, rackY + rackH + 11);
      }

      // Animated gradient packets
      ents.slice(0, 24).forEach((e) => {
        const rcx = startX + e.rack * (rackW + 12) + rackW / 2;
        let sIdx = e.spine;
        if (isProp && e.rack === 0 && this.faultOn) sIdx = 1;
        const sx = spnX[sIdx];
        e.p = (e.p + dt * e.spd * (this.surgeOn ? 1.45 : 1.0) * (isProp ? 1.25 : 0.78)) % 1.0;
        const pt = cubicPt(rcx, rackY, rcx, rackY - 28, sx, spnY + 28, sx, spnY + spnH / 2, e.p);
        const blocked = !isProp && e.rack === 0 && sIdx === 0 && this.faultOn;
        ctx.save();
        ctx.fillStyle = blocked ? "#EF4444" : isProp ? "#34D399" : "#FBBF24";
        ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 7;
        ctx.beginPath(); ctx.arc(pt.x, pt.y, 2.7, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      });

      // AllReduce Synchronization Progress Bar
      const prog = (timeSec * (isProp ? 0.34 : this.faultOn ? 0.13 : 0.25)) % 1.0;
      ctx.fillStyle = "#94A3B8"; ctx.font = `700 9px ${FONT_SANS}`; ctx.textAlign = "left";
      ctx.fillText(isProp ? "AllReduce Barrier (Synced):" : "AllReduce Barrier (Straggler Stall):", 16, H - 10);
      const bx = 198, bw = Math.max(80, W - 216);
      ctx.fillStyle = "#1E293B"; ctx.beginPath(); ctx.roundRect(bx, H - 17, bw, 8, 4); ctx.fill();
      ctx.fillStyle = isProp ? "#10B981" : this.faultOn ? "#EF4444" : "#F59E0B";
      ctx.beginPath(); ctx.roundRect(bx, H - 17, bw * prog, 8, 4); ctx.fill();
    }

    _drawDomainTopology(ctx, W, H, ents, isProp, dt, timeSec, labels) {
      const peak = !isProp && this.faultOn ? (this.surgeOn ? 97 : 88) : this.surgeOn ? 67 : 46;
      const drops = !isProp && this.faultOn ? (this.surgeOn ? 9.2 : 4.1) : this.surgeOn ? 0.45 : 0.06;
      this._drawPaneHeader(ctx, W, isProp, isProp ? labels.propSub : labels.baseSub, `Peak ${peak}% · Loss ${drops.toFixed(2)}%`);

      const leftX = W * 0.16, midX = W * 0.49, rightX = W * 0.83;
      const ysL = [H * 0.27, H * 0.45, H * 0.63, H * 0.81];
      const ysM = [H * 0.36, H * 0.70];
      const ysR = [H * 0.34, H * 0.72];

      ysL.forEach((y1, i) => {
        const mIdx = i < 2 ? 0 : 1;
        ctx.strokeStyle = "rgba(56, 189, 248, 0.35)"; ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.moveTo(leftX + 36, y1); ctx.lineTo(midX - 44, ysM[mIdx]); ctx.stroke();
      });

      ysM.forEach((y1, mIdx) => {
        ysR.forEach((y2, rIdx) => {
          const bad = this.faultOn && mIdx === 0 && rIdx === 0;
          const hot = !isProp && rIdx === 0 && (this.faultOn || this.surgeOn);
          const reroute = isProp && mIdx === 0 && rIdx === 1 && this.faultOn;
          const col = bad ? "#EF4444" : reroute ? "#818CF8" : hot ? "#F59E0B" : "#10B981";
          ctx.save();
          ctx.beginPath(); ctx.moveTo(midX + 44, y1);
          ctx.bezierCurveTo(midX + 95, y1, rightX - 95, y2, rightX - 48, y2);
          ctx.strokeStyle = col;
          ctx.lineWidth = reroute ? 3.8 : bad ? 2.4 : hot ? 3.2 : 2.0;
          ctx.globalAlpha = bad ? 0.92 : 0.74;
          if (bad) ctx.setLineDash([7, 5]);
          if (reroute || bad) { ctx.shadowColor = col; ctx.shadowBlur = 10; }
          ctx.stroke();
          ctx.restore();

          if (bad) {
            const mx = (midX + rightX) / 2, my = (y1 + y2) / 2;
            ctx.fillStyle = "#450A0A"; ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 1.3;
            ctx.beginPath(); ctx.roundRect(mx - 40, my - 10, 80, 20, 5); ctx.fill(); ctx.stroke();
            ctx.fillStyle = "#FCA5A5"; ctx.font = `800 8px ${FONT_MONO}`; ctx.textAlign = "center";
            ctx.fillText(labels.faultShort, mx, my + 3);
          }
        });
      });

      const spdM = this.surgeOn ? 1.55 : 1.0;
      ents.forEach((e, idx) => {
        const srcIdx = idx % 4;
        const mIdx = srcIdx < 2 ? 0 : 1;
        let rIdx = idx % 2;
        if (isProp && mIdx === 0 && this.faultOn) rIdx = 1;
        e.p = (e.p + dt * e.spd * spdM * (isProp ? 1.2 : 0.85)) % 1.0;

        let pt;
        if (e.p < 0.4) {
          const u = e.p / 0.4;
          pt = { x: leftX + 36 + u * (midX - 44 - (leftX + 36)), y: ysL[srcIdx] + u * (ysM[mIdx] - ysL[srcIdx]) };
        } else {
          const u = (e.p - 0.4) / 0.6;
          pt = cubicPt(midX + 44, ysM[mIdx], midX + 95, ysM[mIdx], rightX - 95, ysR[rIdx], rightX - 48, ysR[rIdx], u);
        }

        const stuck = !isProp && mIdx === 0 && rIdx === 0 && this.faultOn;
        const col = stuck ? "#EF4444" : e.prio && this.domain === "gaming" ? "#FBBF24" : isProp ? "#34D399" : "#38BDF8";
        ctx.save();
        ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 7;
        ctx.beginPath(); ctx.arc(pt.x, pt.y, e.prio ? 3.5 : 2.6, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      });

      const box = (cx, cy, w, h, title, sub, border) => {
        ctx.fillStyle = "#0F172A"; ctx.strokeStyle = border; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.roundRect(cx - w / 2, cy - h / 2, w, h, 7); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#F8FAFC"; ctx.font = `700 9px ${FONT_SANS}`; ctx.textAlign = "center";
        ctx.fillText(title, cx, cy - 3);
        ctx.fillStyle = "#94A3B8"; ctx.font = `600 7.5px ${FONT_MONO}`;
        ctx.fillText(sub, cx, cy + 9);
      };

      ysL.forEach((y, i) => box(leftX, y, 76, 30, `${labels.leftNode}-${i}`, labels.leftSub, "#334155"));
      ysM.forEach((y, i) => box(midX, y, 88, 40, `${labels.midNode}-${i}`, isProp ? "AI WCMP" : "STATIC HASH", isProp ? "#38BDF8" : "#475569"));
      ysR.forEach((y, i) => {
        const sh = isProp ? (this.faultOn ? (i === 0 ? 22 : 78) : 50) : 50;
        const hot = !isProp && i === 0 && this.faultOn;
        box(rightX, y, 96, 48, `${labels.rightNode}-${i}`, `Share ${sh}%`, hot ? "#EF4444" : isProp ? "#10B981" : "#64748B");
      });
    }

    _renderOsc(dt, timeSec) {
      this.oscTimer += dt;
      if (this.oscTimer >= 0.045) {
        this.oscTimer = 0;
        const bTgt = (this.faultOn ? 2.55 : 0.98) * (this.surgeOn ? 1.42 : 1.0) + Math.sin(timeSec * 4.6) * 0.24 + (Math.random() - 0.5) * 0.22;
        const pTgt = (this.faultOn ? 0.86 : 0.56) * (this.surgeOn ? 1.18 : 1.0) + Math.sin(timeSec * 3.0) * 0.07 + (Math.random() - 0.5) * 0.08;
        this.oscBase.push(Math.max(0.25, bTgt)); this.oscBase.shift();
        this.oscProp.push(Math.max(0.20, pTgt)); this.oscProp.shift();

        const bV = this.oscBase[this.oscBase.length - 1];
        const pV = this.oscProp[this.oscProp.length - 1];
        const cutPct = ((bV - pV) / Math.max(bV, 0.01)) * 100;
        if (this.oscReadout) {
          this.oscReadout.innerHTML =
            `<span style="color:#F87171;">■ ECMP: ${bV.toFixed(2)} ms</span> &nbsp;|&nbsp; ` +
            `<span style="color:#34D399;">■ AI-WCMP: ${pV.toFixed(2)} ms</span> &nbsp;|&nbsp; ` +
            `<span style="color:#38BDF8;">Latency Cut: -${cutPct.toFixed(0)}%</span>`;
        }
      }

      const c = this.oscCanvas;
      if (!c) return;
      const r = c.getBoundingClientRect();
      if (r.width < 40 || r.height < 20) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (c.width !== Math.floor(r.width * dpr) || c.height !== Math.floor(r.height * dpr)) {
        c.width = Math.floor(r.width * dpr);
        c.height = Math.floor(r.height * dpr);
      }
      const ctx = c.getContext("2d");
      const W = r.width, H = r.height;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
      ctx.lineWidth = 1;
      for (let y = 14; y < H; y += 20) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

      const drawTrace = (arr, col, fill) => {
        ctx.beginPath();
        arr.forEach((v, i) => {
          const x = (i / (this.oscLen - 1)) * W;
          const y = H - 5 - Math.min(1, v / 4.2) * (H - 12);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.shadowColor = col; ctx.shadowBlur = 6; ctx.stroke();
        ctx.shadowBlur = 0; ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill();
      };
      drawTrace(this.oscBase, "#EF4444", "rgba(239, 68, 68, 0.12)");
      drawTrace(this.oscProp, "#10B981", "rgba(16, 185, 129, 0.14)");
    }
  }

  global.RealWorldStudio = RealWorldStudio;
})(window);