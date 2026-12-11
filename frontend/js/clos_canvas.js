/* ============================================================================
 * AETHER-NOC · 60 FPS Interactive Clos Network Digital Twin Engine
 * File: frontend/js/clos_canvas.js
 * Features:
 *   - Split-Screen (Baseline Static ECMP vs. Proposed AI+Spectral WCMP) & Full View
 *   - Rack-aligned geometry auto-scaling across Pod-8H, Pod-16H & Cluster-32H
 *   - Direct canvas click on fiber links (Click = Cut/Restore, Shift+Click = Silent Degrade)
 *   - Interactive Zoom (scroll wheel) & Pan (drag background / Alt+drag)
 *   - Glowing comet-tail packets, directional flow-trace chevrons, shockwave ripples
 *   - Gray-failure pulsing radar rings & gravity-driven crimson packet-drop sparks
 * ============================================================================ */

(function (global) {
  "use strict";

  const VIRTUAL_W = 860;
  const VIRTUAL_H = 560;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function cubicPt(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
    const m = 1 - t;
    const m2 = m * m;
    const t2 = t * t;
    return {
      x: m2 * m * x0 + 3 * m2 * t * cx1 + 3 * m * t2 * cx2 + t2 * t * x1,
      y: m2 * m * y0 + 3 * m2 * t * cy1 + 3 * m * t2 * cy2 + t2 * t * y1,
    };
  }

  function cubicTangent(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
    const m = 1 - t;
    const dx =
      3 * m * m * (cx1 - x0) +
      6 * m * t * (cx2 - cx1) +
      3 * t * t * (x1 - cx2);
    const dy =
      3 * m * m * (cy1 - y0) +
      6 * m * t * (cy2 - cy1) +
      3 * t * t * (y1 - cy2);
    return Math.atan2(dy, dx);
  }

  function pathToEdgeSet(pathArr) {
    const set = new Set();
    if (!Array.isArray(pathArr) || pathArr.length < 2) return set;
    for (let i = 0; i < pathArr.length - 1; i++) {
      set.add(`${pathArr[i]}|${pathArr[i + 1]}`);
      set.add(`${pathArr[i + 1]}|${pathArr[i]}`);
    }
    return set;
  }

  function utilColor(u, isCut, isGray, isTraced, isReroute) {
    if (isCut) return "#EF4444";
    if (isGray) return "#F59E0B";
    if (u >= 0.90) return "#EF4444";
    if (u >= 0.75) return "#F59E0B";
    if (isTraced) return "#A78BFA";
    if (isReroute) return "#38BDF8";
    if (u >= 0.55) return "#38BDF8";
    return "#10B981";
  }

  class ClosFabricTwin {
    constructor(canvasEl, tooltipEl, callbacks = {}) {
      this.canvas = canvasEl;
      this.ctx = canvasEl.getContext("2d");
      this.tooltip = tooltipEl;
      this.cb = callbacks;

      // Display options
      this.compareMode = true;
      this.labelMode = "smart"; // smart | all | off
      this.selectedLink = null;
      this.selectedNode = null;

      // Camera transform (shared per-pane zoom/pan)
      this.cam = { scale: 1.0, tx: 0, ty: 0 };
      this.drag = { active: false, moved: false, startX: 0, startY: 0, origTx: 0, origTy: 0 };

      // Live Python state mirror
      this.state = null;
      this.nodes = {};
      this.hosts = [];
      this.leaves = [];
      this.spines = [];
      this.cables = [];
      this.rackGroups = [];
      this.failedSet = new Set();
      this.suspectedSet = new Set();
      this.silentRawSet = new Set();
      this.torsWithImpairedUplink = new Set();
      this.ecmpTraceSet = new Set();
      this.propTraceSet = new Set();

      // Animation pools
      this.particlesLeft = [];
      this.particlesRight = [];
      this.ripples = [];
      this.dropSparks = Array.from({ length: 56 }, (_, i) => ({
        seed: i * 2.13,
        phase: (i * 0.071) % 1.0,
        speed: 0.72 + (i % 5) * 0.19,
        vx: Math.cos(i * 1.9) * 20,
        vy: Math.sin(i * 1.3) * 14 - 8,
      }));

      // Hover tracking
      this.hover = { pane: null, nodeId: null, cableKey: null, mx: 0, my: 0 };

      // Timing / FPS
      this._rafId = null;
      this._lastTime = performance.now();
      this._fpsFrames = 0;
      this._fpsLast = performance.now();
      this.fps = 60;
      this.cssW = 900;
      this.cssH = 560;

      this._bindEvents();
      this._resize();
      this.start();
    }

    setCompareMode(enabled) {
      this.compareMode = Boolean(enabled);
      this.resetCamera();
    }

    cycleLabelMode() {
      if (this.labelMode === "smart") this.labelMode = "all";
      else if (this.labelMode === "all") this.labelMode = "off";
      else this.labelMode = "smart";
      return this.labelMode;
    }

    setSelectedLink(key) {
      this.selectedLink = key || null;
    }

    resetCamera() {
      this.cam = { scale: 1.0, tx: 0, ty: 0 };
    }

    spawnRipple(paneIdx, vx, vy, color) {
      this.ripples.push({ paneIdx, vx, vy, color, age: 0, maxAge: 0.65 });
    }

    updateState(snap) {
      if (!snap) return;
      const prevTopoSig = this.state
        ? `${this.state.config.topology_preset}|${this.cables.length}`
        : "";
      const nextTopoSig = `${snap.config.topology_preset}|${(snap.topo_cables || []).length}`;

      this.state = snap;
      this.cables = snap.topo_cables || [];
      this.failedSet = new Set(snap.failed_links || []);
      this.suspectedSet = new Set(snap.suspected_degraded || []);
      this.silentRawSet = new Set(snap.silent_degraded_links || []);

      this.torsWithImpairedUplink = new Set();
      const markTor = (k) => {
        const [a, b] = k.split("|");
        if (a && b) {
          if (a.startsWith("TOR-") && b.startsWith("SPN-")) this.torsWithImpairedUplink.add(a);
          if (b.startsWith("TOR-") && a.startsWith("SPN-")) this.torsWithImpairedUplink.add(b);
        }
      };
      this.failedSet.forEach(markTor);
      this.suspectedSet.forEach(markTor);

      const ft = snap.latest ? snap.latest.flow_trace : null;
      this.ecmpTraceSet = ft ? pathToEdgeSet(ft.ecmp_path) : new Set();
      this.propTraceSet = ft ? pathToEdgeSet(ft.prop_path) : new Set();

      if (prevTopoSig !== nextTopoSig) {
        this._computeLayout(snap.topo_nodes || []);
        this.particlesLeft = this._buildParticles(snap.latest?.cable_util_base || {}, false);
        this.particlesRight = this._buildParticles(snap.latest?.cable_util || {}, true);
      } else {
        this._refreshParticleSpeeds(this.particlesLeft, snap.latest?.cable_util_base || {}, false);
        this._refreshParticleSpeeds(this.particlesRight, snap.latest?.cable_util || {}, true);
      }
    }

    _computeLayout(topoNodes) {
      this.nodes = {};
      this.hosts = topoNodes.filter((n) => n.role === "host");
      this.leaves = topoNodes.filter((n) => n.role === "leaf");
      this.spines = topoNodes.filter((n) => n.role === "spine");
      this.rackGroups = [];

      const nH = this.hosts.length;
      const nL = this.leaves.length;
      const nS = this.spines.length;

      const hostTop = nH > 20 ? 64 : 74;
      const hostSpan = nH > 20 ? 452 : 428;
      const hostH = nH > 20 ? 11.5 : nH > 10 ? 22 : 36;
      const hostW = nH > 20 ? 66 : nH > 10 ? 84 : 96;

      const hostY = {};
      this.hosts.forEach((n, i) => {
        const y = hostTop + (i / Math.max(nH - 1, 1)) * hostSpan;
        hostY[n.id] = y;
        this.nodes[n.id] = {
          id: n.id,
          role: "host",
          leaf: n.leaf || null,
          x: 112,
          y,
          w: hostW,
          h: hostH,
        };
      });

      const leafH = nL > 6 ? 40 : 54;
      const leafW = nL > 6 ? 132 : 142;
      this.leaves.forEach((n, j) => {
        const attached = this.hosts.filter((h) => h.leaf === n.id);
        let y = 92 + (j / Math.max(nL - 1, 1)) * 392;
        if (attached.length > 0) {
          const ys = attached.map((h) => hostY[h.id]);
          y = ys.reduce((a, b) => a + b, 0) / ys.length;
          this.rackGroups.push({
            leafId: n.id,
            yMin: Math.min(...ys) - hostH / 2 - 4,
            yMax: Math.max(...ys) + hostH / 2 + 4,
            hostX: 112,
            hostW,
          });
        }
        this.nodes[n.id] = {
          id: n.id,
          role: "leaf",
          x: 392,
          y,
          w: leafW,
          h: leafH,
        };
      });

      const spineH = nS > 2 ? 78 : 104;
      const spineW = 148;
      const spTop = nS > 2 ? 118 : 172;
      const spSpan = nS > 2 ? 344 : 230;
      this.spines.forEach((n, s) => {
        const y = spTop + (s / Math.max(nS - 1, 1)) * spSpan;
        this.nodes[n.id] = {
          id: n.id,
          role: "spine",
          x: 726,
          y,
          w: spineW,
          h: spineH,
        };
      });
    }

    _buildParticles(utilMap, isProp) {
      const pts = [];
      const traceSet = isProp ? this.propTraceSet : this.ecmpTraceSet;
      const dense = this.cables.length > 38 ? 0.72 : 1.0;

      this.cables.forEach((c, idx) => {
        const u = utilMap[c.key] || 0.08;
        const isTraced = traceSet.has(c.key);
        const isReroute =
          isProp &&
          c.tier === "leaf-spine" &&
          !this.failedSet.has(c.key) &&
          !this.suspectedSet.has(c.key) &&
          this.torsWithImpairedUplink.has(c.from);
        const baseCount = isTraced ? 5 : isReroute ? 4 : u > 0.6 ? 3 : 2;
        const count = Math.max(1, Math.round(baseCount * dense));
        const spd = 0.22 + clamp(u, 0, 1.4) * 0.44 + (isTraced ? 0.16 : 0);
        for (let k = 0; k < count; k++) {
          pts.push({
            cable: c,
            phase: (idx * 0.137 + k / count) % 1.0,
            speed: spd,
            traced: isTraced,
            reroute: isReroute,
          });
        }
      });
      return pts;
    }

    _refreshParticleSpeeds(pts, utilMap, isProp) {
      const traceSet = isProp ? this.propTraceSet : this.ecmpTraceSet;
      for (const p of pts) {
        const u = utilMap[p.cable.key] || 0;
        p.traced = traceSet.has(p.cable.key);
        p.reroute =
          isProp &&
          p.cable.tier === "leaf-spine" &&
          !this.failedSet.has(p.cable.key) &&
          !this.suspectedSet.has(p.cable.key) &&
          this.torsWithImpairedUplink.has(p.cable.from);
        p.speed = 0.20 + clamp(u, 0, 1.5) * 0.48 + (p.traced ? 0.18 : 0);
      }
    }

    _bindEvents() {
      const ro = new ResizeObserver(() => this._resize());
      ro.observe(this.canvas.parentElement);
      window.addEventListener("resize", () => this._resize());

      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        const nextScale = clamp(this.cam.scale * factor, 0.72, 2.35);
        this.cam.scale = nextScale;
      }, { passive: false });

      this.canvas.addEventListener("mousedown", (e) => {
        this.drag.active = true;
        this.drag.moved = false;
        this.drag.startX = e.clientX;
        this.drag.startY = e.clientY;
        this.drag.origTx = this.cam.tx;
        this.drag.origTy = this.cam.ty;
      });

      window.addEventListener("mousemove", (e) => {
        if (!this.drag.active) return;
        const dx = e.clientX - this.drag.startX;
        const dy = e.clientY - this.drag.startY;
        if (Math.hypot(dx, dy) > 5) {
          this.drag.moved = true;
          this.cam.tx = clamp(this.drag.origTx + dx, -260, 260);
          this.cam.ty = clamp(this.drag.origTy + dy, -220, 220);
        }
      });

      window.addEventListener("mouseup", () => {
        this.drag.active = false;
      });

      this.canvas.addEventListener("mousemove", (e) => this._handleHover(e));
      this.canvas.addEventListener("mouseleave", () => {
        this.hover = { pane: null, nodeId: null, cableKey: null, mx: 0, my: 0 };
        if (this.tooltip) this.tooltip.style.display = "none";
      });

      this.canvas.addEventListener("click", (e) => {
        if (this.drag.moved || !this.state) return;
        const hit = this._hitTest(e);
        if (!hit) return;

        if (hit.cable) {
          this.selectedLink = hit.cable.key;
          const action = e.shiftKey
            ? (this.silentRawSet.has(hit.cable.key) ? "clear_degrade" : "degrade")
            : "toggle_cut";
          this.spawnRipple(hit.paneIdx, hit.vx, hit.vy, e.shiftKey ? "#F59E0B" : "#EF4444");
          if (this.cb.onSelectLink) this.cb.onSelectLink(hit.cable.key);
          if (this.cb.onLinkAction) this.cb.onLinkAction(hit.cable.key, action);
        } else if (hit.node) {
          this.selectedNode = this.selectedNode === hit.node.id ? null : hit.node.id;
          this.spawnRipple(hit.paneIdx, hit.node.x, hit.node.y, "#38BDF8");
          const incident = this.cables.find((c) => c.from === hit.node.id || c.to === hit.node.id);
          if (incident && this.cb.onSelectLink) {
            this.selectedLink = incident.key;
            this.cb.onSelectLink(incident.key);
          }
        }
      });
    }

    _resize() {
      const parent = this.canvas.parentElement;
      if (!parent) return;
      const r = parent.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.cssW = Math.max(320, Math.floor(r.width));
      this.cssH = Math.max(260, Math.floor(r.height));
      this.canvas.width = Math.floor(this.cssW * dpr);
      this.canvas.height = Math.floor(this.cssH * dpr);
    }

    _getPaneRects() {
      if (!this.compareMode) {
        return [{ idx: 1, isProp: true, x: 0, y: 0, w: this.cssW, h: this.cssH }];
      }
      const half = Math.floor(this.cssW / 2);
      return [
        { idx: 0, isProp: false, x: 0, y: 0, w: half, h: this.cssH },
        { idx: 1, isProp: true, x: half, y: 0, w: this.cssW - half, h: this.cssH },
      ];
    }

    _screenToVirtual(mx, my, pane) {
      const localX = mx - pane.x;
      const localY = my - pane.y;
      const cx = pane.w / 2;
      const cy = pane.h / 2;
      const unpanX = (localX - cx - this.cam.tx) / this.cam.scale + cx;
      const unpanY = (localY - cy - this.cam.ty) / this.cam.scale + cy;
      return {
        vx: (unpanX / pane.w) * VIRTUAL_W,
        vy: (unpanY / pane.h) * VIRTUAL_H,
      };
    }

    _hitTest(e) {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const panes = this._getPaneRects();
      const pane = panes.find((p) => mx >= p.x && mx <= p.x + p.w) || panes[0];
      const { vx, vy } = this._screenToVirtual(mx, my, pane);

      // 1. Check nodes
      for (const n of Object.values(this.nodes)) {
        if (
          vx >= n.x - n.w / 2 - 6 &&
          vx <= n.x + n.w / 2 + 6 &&
          vy >= n.y - n.h / 2 - 5 &&
          vy <= n.y + n.h / 2 + 5
        ) {
          return { paneIdx: pane.idx, isProp: pane.isProp, node: n, cable: null, vx, vy, mx, my };
        }
      }

      // 2. Check Bezier cables
      let bestDist = 14 / this.cam.scale;
      let hitCable = null;
      for (const c of this.cables) {
        const a = this.nodes[c.from];
        const b = this.nodes[c.to];
        if (!a || !b) continue;
        const x0 = a.x + a.w / 2;
        const y0 = a.y;
        const x1 = b.x - b.w / 2;
        const y1 = b.y;
        const dx = x1 - x0;
        for (let s = 1; s <= 11; s++) {
          const pt = cubicPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, s / 12);
          const d = Math.hypot(vx - pt.x, vy - pt.y);
          if (d < bestDist) {
            bestDist = d;
            hitCable = c;
          }
        }
      }

      return { paneIdx: pane.idx, isProp: pane.isProp, node: null, cable: hitCable, vx, vy, mx, my };
    }

    _handleHover(e) {
      if (!this.state) return;
      const hit = this._hitTest(e);
      if (!hit) return;

      this.hover = {
        pane: hit.paneIdx,
        nodeId: hit.node ? hit.node.id : null,
        cableKey: hit.cable ? hit.cable.key : null,
        mx: hit.mx,
        my: hit.my,
      };
      this.canvas.style.cursor = hit.cable || hit.node ? "pointer" : (this.drag.active ? "grabbing" : "crosshair");

      if (!this.tooltip) return;
      const utilMap = hit.isProp ? this.state.latest.cable_util : this.state.latest.cable_util_base;
      const gbpsMap = hit.isProp ? this.state.latest.cable_gbps : this.state.latest.cable_gbps_base;
      const shares = this.state.latest.spine_shares || {};
      const terms = this.state.latest.spine_terms || {};

      if (hit.node) {
        const n = hit.node;
        const conn = this.cables.filter((c) => c.from === n.id || c.to === n.id);
        const peakU = Math.max(0, ...conn.map((c) => (this.failedSet.has(c.key) ? 0 : utilMap[c.key] || 0)));
        const totG = conn.reduce((acc, c) => acc + (this.failedSet.has(c.key) ? 0 : gbpsMap[c.key] || 0), 0);
        const upCnt = conn.filter((c) => !this.failedSet.has(c.key)).length;
        let extra = "";
        if (n.role === "spine" && hit.isProp && shares[n.id] !== undefined) {
          const tInfo = terms[n.id];
          extra = `
            <div><span style="color:#94A3B8">WCMP Traffic Share:</span> <strong style="color:#34D399">${shares[n.id].toFixed(1)}%</strong></div>
            ${tInfo ? `<div><span style="color:#94A3B8">Spectral Cost C(e):</span> <strong style="color:#38BDF8">${tInfo.cost.toFixed(3)}</strong></div>` : ""}
          `;
        } else if (n.role === "host" && n.leaf) {
          extra = `<div><span style="color:#94A3B8">Parent Rack ToR:</span> <strong style="color:#38BDF8">${n.leaf}</strong></div>`;
        }
        this.tooltip.innerHTML = `
          <div style="font-weight:800;color:#38BDF8;border-bottom:1px solid #1E293B;padding-bottom:3px;margin-bottom:4px;">
            ${n.id} · ${n.role.toUpperCase()} (${hit.isProp ? "PROPOSED" : "ECMP"})
          </div>
          <div><span style="color:#94A3B8">Peak Port Util:</span> <strong>${(peakU * 100).toFixed(1)}%</strong></div>
          <div><span style="color:#94A3B8">Aggregate Flow:</span> <strong>${totG.toFixed(1)} Gbps</strong></div>
          <div><span style="color:#94A3B8">Active Ports:</span> <strong>${upCnt} / ${conn.length}</strong></div>
          ${extra}
          <div style="margin-top:4px;font-size:9.5px;color:#64748B;">Click node to lock &amp; highlight incident fibers</div>
        `;
        this.tooltip.style.display = "block";
      } else if (hit.cable) {
        const c = hit.cable;
        const isCut = this.failedSet.has(c.key);
        const isGray = hit.isProp && this.suspectedSet.has(c.key);
        const u = isCut ? 0 : utilMap[c.key] || 0;
        const g = isCut ? 0 : gbpsMap[c.key] || 0;
        const det = this.state.link_details ? this.state.link_details[c.key] : null;
        const statusStr = isCut
          ? "PHYSICALLY FAILED (PORT DOWN)"
          : isGray
          ? "SUSPECTED GRAY FAILURE (EWMA)"
          : u >= 0.9
          ? "CRITICAL / DROPS ACTIVE"
          : u >= 0.75
          ? "WARNING (HIGH UTIL)"
          : "HEALTHY";
        const stCol = isCut || u >= 0.9 ? "#F87171" : isGray || u >= 0.75 ? "#FBBF24" : "#34D399";
        this.tooltip.innerHTML = `
          <div style="font-weight:800;color:#38BDF8;border-bottom:1px solid #1E293B;padding-bottom:3px;margin-bottom:4px;">
            FIBER ${c.from} ↔ ${c.to} (${c.tier.toUpperCase()})
          </div>
          <div><span style="color:#94A3B8">Live Flow / Cap:</span> <strong>${g.toFixed(1)} / ${(c.capacity || 100).toFixed(0)} Gbps (${(u * 100).toFixed(1)}%)</strong></div>
          ${det ? `<div><span style="color:#94A3B8">Obs p95 Delay / Loss:</span> <strong>${det.queueing_delay_ms} ms · ${det.packet_loss_pct}%</strong></div>` : ""}
          <div><span style="color:#94A3B8">Health:</span> <strong style="color:${stCol}">${statusStr}</strong></div>
          <div style="margin-top:4px;font-size:9.5px;color:#7DD3FC;">Click: ${isCut ? "Restore Link" : "Cut Link"} · Shift+Click: Silent Degrade</div>
        `;
        this.tooltip.style.display = "block";
      } else {
        this.tooltip.style.display = "none";
        return;
      }

      const tw = this.tooltip.offsetWidth || 220;
      const th = this.tooltip.offsetHeight || 96;
      const lx = clamp(hit.mx + 16, 10, this.cssW - tw - 12);
      const ly = clamp(hit.my - th / 2, 42, this.cssH - th - 12);
      this.tooltip.style.left = `${lx}px`;
      this.tooltip.style.top = `${ly}px`;
    }

    start() {
      if (this._rafId) cancelAnimationFrame(this._rafId);
      const tick = (now) => {
        const dt = clamp((now - this._lastTime) / 1000, 0.001, 0.05);
        this._lastTime = now;
        this._fpsFrames++;
        if (now - this._fpsLast >= 600) {
          this.fps = Math.round((this._fpsFrames * 1000) / (now - this._fpsLast));
          this._fpsFrames = 0;
          this._fpsLast = now;
          if (this.cb.onFps) this.cb.onFps(this.fps);
        }
        this._render(dt, now / 1000);
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _render(dt, timeSec) {
      const ctx = this.ctx;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, this.cssW, this.cssH);

      if (!this.state) {
        ctx.fillStyle = "#64748B";
        ctx.font = "700 13px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Initializing Python Clos Digital Twin...", this.cssW / 2, this.cssH / 2);
        ctx.restore();
        return;
      }

      const panes = this._getPaneRects();
      for (const pane of panes) {
        const utilMap = pane.isProp ? this.state.latest.cable_util : this.state.latest.cable_util_base;
        const particles = pane.isProp ? this.particlesRight : this.particlesLeft;
        this._drawPane(ctx, pane, utilMap, particles, dt, timeSec);
      }

      // Split divider glow
      if (this.compareMode) {
        const midX = Math.floor(this.cssW / 2);
        const grad = ctx.createLinearGradient(0, 0, 0, this.cssH);
        grad.addColorStop(0, "rgba(56, 189, 248, 0.08)");
        grad.addColorStop(0.5, "rgba(56, 189, 248, 0.45)");
        grad.addColorStop(1, "rgba(56, 189, 248, 0.08)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(midX, 0);
        ctx.lineTo(midX, this.cssH);
        ctx.stroke();
      }

      // Advance ripples
      for (let i = this.ripples.length - 1; i >= 0; i--) {
        this.ripples[i].age += dt;
        if (this.ripples[i].age >= this.ripples[i].maxAge) this.ripples.splice(i, 1);
      }

      ctx.restore();
    }

    _drawPane(ctx, pane, utilMap, particles, dt, timeSec) {
      const isProp = pane.isProp;
      const sx = pane.w / VIRTUAL_W;
      const sy = pane.h / VIRTUAL_H;
      const pulse = 0.5 + 0.5 * Math.sin(timeSec * 5.2);

      ctx.save();
      ctx.beginPath();
      ctx.rect(pane.x, pane.y, pane.w, pane.h);
      ctx.clip();
      ctx.translate(pane.x, pane.y);

      // Subtle NOC technical grid (screen space)
      ctx.strokeStyle = "rgba(56, 189, 248, 0.045)";
      ctx.lineWidth = 1;
      for (let gx = 0; gx < pane.w; gx += 42) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, pane.h); ctx.stroke();
      }
      for (let gy = 0; gy < pane.h; gy += 42) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(pane.w, gy); ctx.stroke();
      }

      // Apply interactive camera zoom/pan
      ctx.save();
      ctx.translate(pane.w / 2 + this.cam.tx, pane.h / 2 + this.cam.ty);
      ctx.scale(this.cam.scale, this.cam.scale);
      ctx.translate(-pane.w / 2, -pane.h / 2);

      // Tier column labels
      ctx.fillStyle = "#64748B";
      ctx.font = "800 9.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`SERVERS (${this.hosts.length})`, 112 * sx, 48 * sy);
      ctx.fillText(`LEAF / ToR (${this.leaves.length})`, 392 * sx, 48 * sy);
      ctx.fillText(`SPINE CORE (${this.spines.length})`, 726 * sx, 48 * sy);

      // Subtle Rack Enclosure Brackets grouping hosts per ToR
      for (const rg of this.rackGroups) {
        const bx = (rg.hostX - rg.hostW / 2 - 9) * sx;
        const bw = (rg.hostW + 18) * sx;
        const by = rg.yMin * sy;
        const bh = (rg.yMax - rg.yMin) * sy;
        ctx.fillStyle = "rgba(15, 23, 42, 0.42)";
        ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 6);
        ctx.fill();
        ctx.stroke();
      }

      const nodeLoad = {};
      for (const id of Object.keys(this.nodes)) nodeLoad[id] = 0.0;

      const traceSet = isProp ? this.propTraceSet : this.ecmpTraceSet;
      const focusNode = this.hover.nodeId || this.selectedNode;
      const focusLink = this.hover.cableKey;
      const overloadedMids = [];

      // 1. Draw Fiber Optic Links
      for (const c of this.cables) {
        const a = this.nodes[c.from];
        const b = this.nodes[c.to];
        if (!a || !b) continue;

        const isCut = this.failedSet.has(c.key);
        const isGray = isProp && this.suspectedSet.has(c.key);
        const isTraced = traceSet.has(c.key);
        const isReroute =
          isProp &&
          c.tier === "leaf-spine" &&
          !isCut &&
          !isGray &&
          this.torsWithImpairedUplink.has(c.from);
        const u = isCut ? 0.0 : utilMap[c.key] || 0.0;

        nodeLoad[c.from] = Math.max(nodeLoad[c.from], u);
        nodeLoad[c.to] = Math.max(nodeLoad[c.to], u);

        const x0 = (a.x + a.w / 2) * sx;
        const y0 = a.y * sy;
        const x1 = (b.x - b.w / 2) * sx;
        const y1 = b.y * sy;
        const dx = x1 - x0;
        const col = utilColor(u, isCut, isGray, isTraced, isReroute);

        const isFocused =
          this.selectedLink === c.key ||
          focusLink === c.key ||
          (focusNode && (c.from === focusNode || c.to === focusNode));
        const dim =
          (focusLink && focusLink !== c.key) ||
          (focusNode && c.from !== focusNode && c.to !== focusNode);

        const baseW = c.tier === "host-leaf" ? 1.25 : 1.45;
        const width = isCut
          ? 2.2
          : Math.min(5.8, baseW + u * 3.5 + (isTraced ? 2.0 : isReroute ? 1.3 : 0));

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.bezierCurveTo(x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1);
        ctx.strokeStyle = col;
        ctx.lineWidth = isFocused ? width + 1.8 : width;

        let alpha = isCut
          ? 0.88
          : isTraced || isReroute || isGray
          ? 0.96
          : u > 0.03
          ? this.cables.length > 38
            ? 0.48
            : 0.72
          : 0.16;
        if (isFocused) alpha = 1.0;
        else if (dim) alpha *= 0.18;

        ctx.globalAlpha = alpha;
        if (isCut) ctx.setLineDash([7, 5]);
        else if (isGray) ctx.setLineDash([11, 5]);

        if (isFocused || isTraced || isReroute || isGray || u >= 0.78) {
          ctx.shadowColor = col;
          ctx.shadowBlur = isFocused ? 16 : isGray ? 8 + 10 * pulse : 10;
        }
        ctx.stroke();
        ctx.restore();

        const mid = cubicPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, 0.5);
        if (!isCut && u >= 0.90) overloadedMids.push(mid);

        // Animated directional chevron on traced / rerouted links
        if (!isCut && (isTraced || isReroute)) {
          const chPhase = (timeSec * 0.55) % 1.0;
          const cpt = cubicPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, chPhase);
          const ang = cubicTangent(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, chPhase);
          ctx.save();
          ctx.translate(cpt.x, cpt.y);
          ctx.rotate(ang);
          ctx.fillStyle = "#FFFFFF";
          ctx.shadowColor = col;
          ctx.shadowBlur = 8;
          ctx.beginPath();
          ctx.moveTo(6, 0);
          ctx.lineTo(-4, -4);
          ctx.lineTo(-2, 0);
          ctx.lineTo(-4, 4);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }

        // Gray-failure radar pulse ring
        if (isGray) {
          const rRad = 6 + ((timeSec * 18) % 18);
          const rAlpha = 1 - ((timeSec * 18) % 18) / 18;
          ctx.save();
          ctx.strokeStyle = `rgba(245, 158, 11, ${rAlpha * 0.8})`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(mid.x, mid.y, rRad, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // Smart / All Badges
        const showBadge =
          c.tier === "leaf-spine" &&
          this.labelMode !== "off" &&
          (isCut ||
            isGray ||
            isTraced ||
            isFocused ||
            (this.labelMode === "all" && this.leaves.length <= 8) ||
            (this.labelMode === "smart" &&
              (this.leaves.length <= 4 ? u >= 0.05 || isReroute : u >= 0.55 || isReroute)));

        if (showBadge) {
          if (isCut) {
            ctx.save();
            ctx.fillStyle = "#450A0A";
            ctx.strokeStyle = "#EF4444";
            ctx.lineWidth = 1.6;
            ctx.shadowColor = "#EF4444";
            ctx.shadowBlur = 10;
            ctx.beginPath();
            ctx.arc(mid.x, mid.y, 9, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = "#FCA5A5";
            ctx.font = "800 9.5px Inter, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("✕", mid.x, mid.y + 0.5);
            ctx.restore();
          } else {
            const lbl = isGray
              ? `GRAY ${Math.round(u * 100)}%`
              : isTraced
              ? `FLOW ${Math.round(u * 100)}%`
              : isReroute
              ? `ALT ${Math.round(u * 100)}%`
              : `${Math.round(u * 100)}%`;
            const bw = isGray || isTraced || isReroute ? 60 : 34;
            ctx.save();
            ctx.fillStyle = "rgba(7, 13, 25, 0.94)";
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.roundRect(mid.x - bw / 2, mid.y - 8, bw, 16, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = col;
            ctx.font = "700 8px JetBrains Mono, monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(lbl, mid.x, mid.y + 0.5);
            ctx.restore();
          }
        }
      }

      // 2. Comet-Tail Glowing Telemetry Packets
      for (const p of particles) {
        const c = p.cable;
        if (this.failedSet.has(c.key)) continue;
        p.phase = (p.phase + dt * p.speed) % 1.0;

        const a = this.nodes[c.from];
        const b = this.nodes[c.to];
        if (!a || !b) continue;

        const u = utilMap[c.key] || 0;
        if (u <= 0.01 && !p.traced) continue;

        const x0 = (a.x + a.w / 2) * sx;
        const y0 = a.y * sy;
        const x1 = (b.x - b.w / 2) * sx;
        const y1 = b.y * sy;
        const dx = x1 - x0;
        const col = utilColor(u, false, isProp && this.suspectedSet.has(c.key), p.traced, p.reroute);
        const dim =
          (focusLink && focusLink !== c.key) ||
          (focusNode && c.from !== focusNode && c.to !== focusNode);

        for (let ts = 3; ts >= 0; ts--) {
          const ph = p.phase - ts * 0.022;
          if (ph < 0 || ph > 1) continue;
          const pt = cubicPt(x0, y0, x0 + dx * 0.45, y0, x1 - dx * 0.45, y1, x1, y1, ph);
          const rad = (p.traced ? 4.0 : p.reroute ? 3.3 : u > 0.65 ? 2.9 : 2.2) * (1 - ts * 0.22);
          ctx.save();
          ctx.globalAlpha = (dim ? 0.14 : 1.0) * (1 - ts * 0.25);
          ctx.fillStyle = ts === 0 ? "#FFFFFF" : col;
          if (ts === 0) {
            ctx.shadowColor = col;
            ctx.shadowBlur = 10;
          }
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, Math.max(0.85, rad), 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // 3. Physics-Driven Packet Drop Sparks on Saturated Links
      if (overloadedMids.length > 0) {
        this.dropSparks.forEach((sp, i) => {
          sp.phase = (sp.phase + dt * sp.speed) % 1.0;
          const m = overloadedMids[i % overloadedMids.length];
          const px = m.x + sp.vx * sp.phase;
          const py = m.y + sp.vy * sp.phase + 26 * sp.phase * sp.phase;
          ctx.save();
          ctx.fillStyle = `rgba(248, 113, 113, ${1.0 - sp.phase})`;
          ctx.shadowColor = "#EF4444";
          ctx.shadowBlur = 7;
          ctx.beginPath();
          ctx.arc(px, py, 2.3, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        });
      }

      // 4. Interactive Click Shockwave Ripples
      for (const rp of this.ripples) {
        if (rp.paneIdx !== pane.idx) continue;
        const prog = rp.age / rp.maxAge;
        ctx.save();
        ctx.strokeStyle = rp.color;
        ctx.globalAlpha = 1 - prog;
        ctx.lineWidth = 2.2 * (1 - prog * 0.5);
        ctx.beginPath();
        ctx.arc(rp.vx * sx, rp.vy * sy, 8 + prog * 48, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // 5. Draw Hardware Switch & Server Chassis Nodes
      const shares = this.state.latest.spine_shares || {};
      let topSpine = null;
      let topShare = -1;
      for (const [s, sh] of Object.entries(shares)) {
        if (sh > topShare) {
          topShare = sh;
          topSpine = s;
        }
      }

      const incastTor = this.state.traffic_modifiers?.incast_tor;
      const compactHost = this.hosts.length > 20;

      for (const n of Object.values(this.nodes)) {
        const cx = n.x * sx;
        const cy = n.y * sy;
        const nw = n.w * sx;
        const nh = n.h * sy;
        const u = nodeLoad[n.id] || 0;
        const isHot = focusNode === n.id;
        const isIncast = n.id === incastTor;
        const stCol = utilColor(u, false, false, false, false);
        const borderCol = isHot
          ? "#38BDF8"
          : isIncast
          ? "#F59E0B"
          : u >= 0.90
          ? "#EF4444"
          : u >= 0.75
          ? "#F59E0B"
          : n.role === "spine"
          ? "#475569"
          : "#334155";

        // Pulsing amber halo on Incast target ToR
        if (isIncast) {
          ctx.save();
          ctx.strokeStyle = `rgba(245, 158, 11, ${0.4 + 0.5 * pulse})`;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.roundRect(cx - nw / 2 - 4, cy - nh / 2 - 4, nw + 8, nh + 8, 9);
          ctx.stroke();
          ctx.restore();
        }

        // Chassis body
        ctx.save();
        ctx.shadowColor = isHot ? "rgba(56, 189, 248, 0.45)" : "rgba(2, 6, 23, 0.75)";
        ctx.shadowBlur = isHot ? 16 : 8;
        ctx.fillStyle = isHot ? "#15294A" : n.role === "spine" ? "#111D36" : "#0E172A";
        ctx.beginPath();
        ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6);
        ctx.fill();
        ctx.restore();

        ctx.strokeStyle = borderCol;
        ctx.lineWidth = isHot || isIncast ? 2.1 : 1.25;
        ctx.beginPath();
        ctx.roundRect(cx - nw / 2, cy - nh / 2, nw, nh, 6);
        ctx.stroke();

        // Hardware LED dot
        if (!compactHost || n.role !== "host") {
          ctx.save();
          ctx.fillStyle = stCol;
          ctx.shadowColor = stCol;
          ctx.shadowBlur = 7;
          ctx.beginPath();
          ctx.arc(
            cx - nw / 2 + 8,
            cy - (n.role === "host" ? 0 : nh / 2 - 9),
            n.role === "host" ? 2.4 : 3.1,
            0,
            Math.PI * 2
          );
          ctx.fill();
          ctx.restore();
        }

        // Internal port utilization bar on switches
        if (n.role === "leaf" || n.role === "spine") {
          const barW = nw - 16;
          const barH = 4;
          const bx = cx - barW / 2;
          const by = cy + nh / 2 - 8;
          ctx.fillStyle = "#1E293B";
          ctx.beginPath(); ctx.roundRect(bx, by, barW, barH, 2); ctx.fill();
          ctx.fillStyle = stCol;
          ctx.beginPath(); ctx.roundRect(bx, by, Math.min(1.0, u) * barW, barH, 2); ctx.fill();
        }

        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        if (n.role === "host") {
          ctx.fillStyle = "#E2E8F0";
          ctx.font = compactHost ? "700 7.5px JetBrains Mono, monospace" : "700 9px JetBrains Mono, monospace";
          ctx.fillText(n.id, cx + (compactHost ? 0 : 4), cy + 0.5);
        } else if (n.role === "leaf") {
          ctx.fillStyle = "#F8FAFC";
          ctx.font = "700 10px Inter, sans-serif";
          ctx.fillText(n.id, cx + 2, cy - 6);
          ctx.fillStyle = stCol;
          ctx.font = "700 8.5px JetBrains Mono, monospace";
          ctx.fillText(`${Math.round(u * 100)}% load`, cx + 2, cy + 6);
        } else {
          const sh = shares[n.id];
          ctx.fillStyle = "#F8FAFC";
          ctx.font = "800 11px Inter, sans-serif";
          ctx.fillText(n.id, cx, cy - 17);
          ctx.fillStyle = isProp ? "#38BDF8" : "#CBD5E1";
          ctx.font = "700 9.5px JetBrains Mono, monospace";
          ctx.fillText(
            isProp && sh !== undefined ? `WCMP ${sh.toFixed(0)}%` : `ECMP ${Math.round(u * 100)}%`,
            cx,
            cy - 2
          );
          ctx.fillStyle = "#94A3B8";
          ctx.font = "600 8px JetBrains Mono, monospace";
          ctx.fillText(`Peak ${Math.round(u * 100)}%`, cx, cy + 12);
          if (isProp && n.id === topSpine && topShare > 0) {
            ctx.fillStyle = "#34D399";
            ctx.font = "800 11px Inter, sans-serif";
            ctx.fillText("★", cx + nw / 2 - 12, cy - nh / 2 + 12);
          }
        }
      }

      ctx.restore(); // End camera transform

      // Fixed Screen-Space HUD Overlay per Pane
      const met = isProp ? this.state.latest.metrics_prop : this.state.latest.metrics_base;
      const tagTxt = isProp ? "PROPOSED · AI + SPECTRAL WCMP" : "BASELINE · STATIC HASH ECMP";
      const statTxt = `Peak ${(met.peak_util_pct || 0).toFixed(1)}% · Drops ${(met.drop_rate_pct || 0).toFixed(2)}% · p95 ${(met.p95_delay_ms || 0).toFixed(2)}ms`;

      ctx.fillStyle = isProp ? "rgba(6, 78, 59, 0.72)" : "rgba(69, 10, 10, 0.75)";
      ctx.strokeStyle = isProp ? "rgba(52, 211, 153, 0.55)" : "rgba(248, 113, 113, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(12, 10, 210, 24, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = isProp ? "#6EE7B7" : "#FCA5A5";
      ctx.font = "800 10px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(tagTxt, 21, 22);

      const statW = Math.min(256, pane.w - 238);
      if (statW > 130) {
        ctx.fillStyle = "rgba(11, 18, 33, 0.88)";
        ctx.strokeStyle = "#334155";
        ctx.beginPath(); ctx.roundRect(pane.w - statW - 12, 10, statW, 24, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#E2E8F0";
        ctx.font = "700 9.5px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(statTxt, pane.w - statW / 2 - 12, 22);
      }

      // Bottom mini-legend on the right pane
      if (isProp) {
        const items = [
          ["#10B981", "Healthy"],
          ["#38BDF8", "Active / Reroute"],
          ["#A78BFA", "Flow Trace"],
          ["#F59E0B", "Warn / Gray Fail"],
          ["#EF4444", "Critical / Cut"],
        ];
        let lx = 14;
        const ly = pane.h - 14;
        ctx.font = "600 9.5px Inter, sans-serif";
        ctx.textAlign = "left";
        for (const [col, lbl] of items) {
          ctx.fillStyle = col;
          ctx.beginPath(); ctx.arc(lx, ly, 3.5, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = "#94A3B8";
          ctx.fillText(lbl, lx + 8, ly + 0.5);
          lx += ctx.measureText(lbl).width + 24;
        }
      }

      ctx.restore();
    }
  }

  global.ClosFabricTwin = ClosFabricTwin;
})(window);