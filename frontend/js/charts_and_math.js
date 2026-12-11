/* ============================================================================
 * AETHER-NOC · Zero-Dependency HiDPI Telemetry, Linear Algebra & AI Chart Engine
 * File: frontend/js/charts_and_math.js
 * Renders:
 *   - 6 Live Streaming Telemetry Charts (Line, Dual-Axis, Severity Bar, Area)
 *   - Interactive Matrix Heatmaps for Adjacency A, Degree D & Laplacian L = D - A
 *   - Laplacian Eigenvalue Spectrum (λ₂ highlighted) & Signed Fiedler Vector v₂
 *   - SVD Singular-Value Spectrum + Cumulative Variance Energy Curve
 *   - AI Multi-Horizon Forecast Explorer (Past 12h → Future H=1..6 + Threshold)
 *   - 3×3 Congestion Risk Confusion Matrix & ROI Scaling Area Curve
 * ============================================================================ */

(function (global) {
  "use strict";

  const FONT_SANS = "Inter, Segoe UI, system-ui, sans-serif";
  const FONT_MONO = "JetBrains Mono, Cascadia Code, Consolas, monospace";

  function prepCanvas(canvas) {
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function fmtNum(v) {
    if (!Number.isFinite(v)) return "0";
    const a = Math.abs(v);
    if (a >= 1000) return `${(v / 1000).toFixed(1)}k`;
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function drawEmptyState(ctx, w, h, msg) {
    ctx.fillStyle = "#080E1C";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#1E293B";
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.fillStyle = "#64748B";
    ctx.font = `600 11.5px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(msg || "Awaiting live Python telemetry stream...", w / 2, h / 2);
  }

  function drawLegend(ctx, items, startX, y, maxW) {
    let x = startX;
    ctx.font = `700 9.5px ${FONT_SANS}`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    for (const item of items) {
      const labelW = ctx.measureText(item.name).width;
      if (x + labelW + 22 > maxW) break;
      ctx.save();
      ctx.strokeStyle = item.color;
      ctx.fillStyle = item.color;
      ctx.lineWidth = 2.2;
      if (item.dash) ctx.setLineDash(item.dash);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + 12, y);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#CBD5E1";
      ctx.fillText(item.name, x + 16, y + 0.5);
      x += labelW + 28;
    }
  }

  /* -------------------------------------------------------------------------
   * 1. MULTI-SERIES LINE / AREA / DUAL-AXIS CHART ENGINE
   * ------------------------------------------------------------------------- */
  function drawLineChart(canvas, opts) {
    const p = prepCanvas(canvas);
    if (!p) return;
    const { ctx, w, h } = p;
    const xs = opts.xs || [];
    const series = opts.series || [];
    const rightSeries = opts.rightSeries || [];

    if (xs.length === 0 || (series.length === 0 && rightSeries.length === 0)) {
      drawEmptyState(ctx, w, h, opts.emptyText);
      return;
    }

    const padL = 46;
    const padR = rightSeries.length > 0 ? 44 : 14;
    const padT = 24;
    const padB = 26;
    const pw = Math.max(40, w - padL - padR);
    const ph = Math.max(40, h - padT - padB);

    // Plot area background
    ctx.fillStyle = "#080E1C";
    ctx.fillRect(padL, padT, pw, ph);

    // Compute Y bounds (left axis)
    let yMin = opts.yMin !== undefined ? opts.yMin : Infinity;
    let yMax = opts.yMax !== undefined ? opts.yMax : -Infinity;
    for (const s of series) {
      for (const v of s.data || []) {
        if (Number.isFinite(v)) {
          if (opts.yMin === undefined) yMin = Math.min(yMin, v);
          if (opts.yMax === undefined) yMax = Math.max(yMax, v);
        }
      }
    }
    if (opts.hLine && Number.isFinite(opts.hLine.value)) {
      yMax = Math.max(yMax, opts.hLine.value * 1.05);
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 10;
    }
    if (yMin > 0 && opts.zeroBase !== false) yMin = 0;
    if (Math.abs(yMax - yMin) < 1e-6) yMax = yMin + 1;
    else yMax = yMax + (yMax - yMin) * 0.1;

    // Right axis bounds
    let rMin = 0;
    let rMax = 1;
    if (rightSeries.length > 0) {
      rMin = opts.rMin !== undefined ? opts.rMin : 0;
      rMax = opts.rMax !== undefined ? opts.rMax : -Infinity;
      for (const s of rightSeries) {
        for (const v of s.data || []) {
          if (Number.isFinite(v) && opts.rMax === undefined) rMax = Math.max(rMax, v);
        }
      }
      if (!Number.isFinite(rMax) || rMax <= rMin) rMax = rMin + 1;
      else if (opts.rMax === undefined) rMax *= 1.15;
    }

    const xToPx = (idx) =>
      xs.length <= 1 ? padL + pw / 2 : padL + (idx / (xs.length - 1)) * pw;
    const yToPx = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;
    const rToPx = (v) => padT + ph - ((v - rMin) / (rMax - rMin)) * ph;

    // Gridlines + Y ticks
    const yTicks = 4;
    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.textBaseline = "middle";
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const py = padT + ph - frac * ph;
      const val = yMin + frac * (yMax - yMin);
      ctx.strokeStyle = "rgba(30, 41, 59, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();

      ctx.fillStyle = "#94A3B8";
      ctx.textAlign = "right";
      ctx.fillText(fmtNum(val), padL - 6, py);

      if (rightSeries.length > 0) {
        const rVal = rMin + frac * (rMax - rMin);
        ctx.fillStyle = "#38BDF8";
        ctx.textAlign = "left";
        ctx.fillText(fmtNum(rVal), padL + pw + 6, py);
      }
    }

    // X ticks
    const maxXTicks = Math.min(6, xs.length);
    ctx.fillStyle = "#94A3B8";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let k = 0; k < maxXTicks; k++) {
      const idx =
        maxXTicks <= 1 ? 0 : Math.round((k / (maxXTicks - 1)) * (xs.length - 1));
      const px = xToPx(idx);
      ctx.fillText(String(xs[idx]), px, padT + ph + 6);
    }

    // Optional Vertical Reference Line
    if (opts.vLine && opts.vLine.index !== undefined) {
      const vx = xToPx(opts.vLine.index);
      ctx.save();
      ctx.strokeStyle = opts.vLine.color || "#818CF8";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(vx, padT);
      ctx.lineTo(vx, padT + ph);
      ctx.stroke();
      if (opts.vLine.label) {
        ctx.fillStyle = opts.vLine.color || "#A5B4FC";
        ctx.font = `700 8.5px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.fillText(opts.vLine.label, Math.min(vx + 5, padL + pw - 78), padT + 6);
      }
      ctx.restore();
    }

    // Optional Horizontal Threshold Line
    if (opts.hLine && Number.isFinite(opts.hLine.value)) {
      const hy = yToPx(opts.hLine.value);
      if (hy >= padT && hy <= padT + ph) {
        ctx.save();
        ctx.strokeStyle = opts.hLine.color || "#EF4444";
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(padL, hy);
        ctx.lineTo(padL + pw, hy);
        ctx.stroke();
        if (opts.hLine.label) {
          ctx.fillStyle = opts.hLine.color || "#FCA5A5";
          ctx.font = `700 8.5px ${FONT_MONO}`;
          ctx.textAlign = "right";
          ctx.fillText(opts.hLine.label, padL + pw - 4, Math.max(padT + 9, hy - 9));
        }
        ctx.restore();
      }
    }

    // Draw series helper
    const plotSeries = (arr, mapY) => {
      for (const s of arr) {
        const data = s.data || [];
        const pts = [];
        for (let i = 0; i < data.length; i++) {
          if (data[i] !== null && data[i] !== undefined && Number.isFinite(data[i])) {
            pts.push({ x: xToPx(i), y: mapY(data[i]), v: data[i] });
          }
        }
        if (pts.length === 0) continue;

        if (s.fill) {
          ctx.save();
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            if (idx === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
          });
          ctx.lineTo(pts[pts.length - 1].x, padT + ph);
          ctx.lineTo(pts[0].x, padT + ph);
          ctx.closePath();
          ctx.fillStyle = s.fill;
          ctx.fill();
          ctx.restore();
        }

        ctx.save();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 2.2;
        if (s.dash) ctx.setLineDash(s.dash);
        ctx.shadowColor = s.color;
        ctx.shadowBlur = s.dash ? 0 : 6;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        });
        ctx.stroke();
        ctx.restore();

        if (s.markers || pts.length <= 14) {
          ctx.fillStyle = s.color;
          for (const pt of pts) {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2.7, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    };

    plotSeries(series, yToPx);
    plotSeries(rightSeries, rToPx);

    // Axis border
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, pw, ph);

    // Legend
    drawLegend(ctx, [...series, ...rightSeries], padL, 11, w - 8);
  }

  /* -------------------------------------------------------------------------
   * 2. BAR CHART (SUPPORTS SIGNED VALUES, PER-BAR COLORS & DUAL OVERLAY LINE)
   * ------------------------------------------------------------------------- */
  function drawBarChart(canvas, opts) {
    const p = prepCanvas(canvas);
    if (!p) return;
    const { ctx, w, h } = p;
    const labels = opts.labels || [];
    const values = opts.values || [];
    const lineData = opts.lineData || null;

    if (values.length === 0) {
      drawEmptyState(ctx, w, h, opts.emptyText);
      return;
    }

    const padL = 44;
    const padR = lineData ? 42 : 12;
    const padT = 22;
    const padB = 30;
    const pw = Math.max(40, w - padL - padR);
    const ph = Math.max(40, h - padT - padB);

    ctx.fillStyle = "#080E1C";
    ctx.fillRect(padL, padT, pw, ph);

    let yMin = opts.signed ? Math.min(0, ...values) : 0;
    let yMax = Math.max(0, ...values);
    if (Math.abs(yMax - yMin) < 1e-6) yMax = yMin + 1;
    else {
      yMax += (yMax - yMin) * 0.12;
      if (opts.signed && yMin < 0) yMin -= (yMax - yMin) * 0.12;
    }

    const yToPx = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;
    const zeroY = yToPx(0);

    // Grid & Y labels
    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const py = padT + ph - frac * ph;
      const val = yMin + frac * (yMax - yMin);
      ctx.strokeStyle = "rgba(30, 41, 59, 0.85)";
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
      ctx.fillStyle = "#94A3B8";
      ctx.textAlign = "right";
      ctx.fillText(fmtNum(val), padL - 5, py);

      if (lineData) {
        ctx.fillStyle = "#10B981";
        ctx.textAlign = "left";
        ctx.fillText(`${Math.round(frac * 100)}%`, padL + pw + 5, py);
      }
    }

    const stepW = pw / values.length;
    const barW = Math.max(3, Math.min(26, stepW * 0.68));
    const skipStep = Math.max(1, Math.ceil(values.length / 10));

    values.forEach((v, i) => {
      const cx = padL + (i + 0.5) * stepW;
      const py = yToPx(v);
      const top = Math.min(py, zeroY);
      const bh = Math.max(1.5, Math.abs(zeroY - py));
      const col = Array.isArray(opts.colors)
        ? opts.colors[i % opts.colors.length]
        : typeof opts.colorFn === "function"
        ? opts.colorFn(v, i)
        : "#38BDF8";

      ctx.save();
      ctx.fillStyle = col;
      if (opts.highlightIdx === i) {
        ctx.shadowColor = col;
        ctx.shadowBlur = 10;
      }
      ctx.beginPath();
      ctx.roundRect(cx - barW / 2, top, barW, bh, 2);
      ctx.fill();
      ctx.restore();

      if (i % skipStep === 0 || i === values.length - 1) {
        ctx.fillStyle = "#94A3B8";
        ctx.font = `600 8.5px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(String(labels[i] ?? i).slice(0, 6), cx, padT + ph + 6);
      }
    });

    // Zero baseline for signed charts
    if (opts.signed) {
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(padL, zeroY); ctx.lineTo(padL + pw, zeroY); ctx.stroke();
    }

    // Optional Dual-Axis Overlay Line (e.g., SVD Cumulative Energy 0..100%)
    if (lineData && lineData.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#10B981";
      ctx.lineWidth = 2.3;
      ctx.shadowColor = "#10B981";
      ctx.shadowBlur = 6;
      ctx.beginPath();
      lineData.forEach((val, i) => {
        const cx = padL + (i + 0.5) * stepW;
        const py = padT + ph - (Math.max(0, Math.min(105, val)) / 105) * ph;
        if (i === 0) ctx.moveTo(cx, py);
        else ctx.lineTo(cx, py);
      });
      ctx.stroke();
      ctx.fillStyle = "#34D399";
      lineData.forEach((val, i) => {
        const cx = padL + (i + 0.5) * stepW;
        const py = padT + ph - (Math.max(0, Math.min(105, val)) / 105) * ph;
        ctx.beginPath(); ctx.arc(cx, py, 2.8, 0, Math.PI * 2); ctx.fill();
      });
      ctx.restore();
    }

    ctx.strokeStyle = "#334155";
    ctx.strokeRect(padL + 0.5, padT + 0.5, pw, ph);

    if (opts.legend) drawLegend(ctx, opts.legend, padL, 10, w - 8);
  }

  /* -------------------------------------------------------------------------
   * 3. MATRIX HEATMAP ENGINE (A, D, L = D - A & 3×3 CONFUSION MATRIX)
   * ------------------------------------------------------------------------- */
  function heatColor(val, minV, maxV, palette) {
    const span = Math.max(maxV - minV, 1e-6);
    if (palette === "rdbu") {
      // Diverging: negative -> cyan/blue, zero -> dark slate, positive -> crimson/amber
      const maxAbs = Math.max(Math.abs(minV), Math.abs(maxV), 1e-6);
      const t = Math.max(-1, Math.min(1, val / maxAbs));
      if (t >= 0) {
        const r = Math.round(15 + t * 224);
        const g = Math.round(23 + t * 88);
        const b = Math.round(42 + (1 - t) * 20);
        return `rgb(${r},${g},${b})`;
      } else {
        const s = -t;
        const r = Math.round(15 + s * 20);
        const g = Math.round(23 + s * 155);
        const b = Math.round(42 + s * 206);
        return `rgb(${r},${g},${b})`;
      }
    }
    const norm = Math.max(0, Math.min(1, (val - minV) / span));
    if (palette === "teal") {
      const r = Math.round(8 + norm * 16);
      const g = Math.round(18 + norm * 178);
      const b = Math.round(32 + norm * 135);
      return `rgb(${r},${g},${b})`;
    }
    // Default "blues"
    const r = Math.round(10 + norm * 46);
    const g = Math.round(19 + norm * 155);
    const b = Math.round(38 + norm * 210);
    return `rgb(${r},${g},${b})`;
  }

  function drawMatrixHeatmap(canvas, matrix, labels, opts = {}) {
    const p = prepCanvas(canvas);
    if (!p) return;
    const { ctx, w, h } = p;

    if (!Array.isArray(matrix) || matrix.length === 0) {
      drawEmptyState(ctx, w, h, "Matrix data pending...");
      return;
    }

    const nR = matrix.length;
    const nC = matrix[0].length;
    const showNums = opts.showNumbers || nR <= 4;
    const padL = nR <= 4 ? 64 : 38;
    const padB = nC <= 4 ? 32 : 26;
    const padT = 12;
    const padR = 12;
    const gridW = Math.max(40, w - padL - padR);
    const gridH = Math.max(40, h - padT - padB);
    const cellW = gridW / nC;
    const cellH = gridH / nR;

    let minV = Infinity;
    let maxV = -Infinity;
    for (let r = 0; r < nR; r++) {
      for (let c = 0; c < nC; c++) {
        const v = Number(matrix[r][c]) || 0;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }

    const palette = opts.palette || "blues";
    for (let r = 0; r < nR; r++) {
      for (let c = 0; c < nC; c++) {
        const v = Number(matrix[r][c]) || 0;
        const x = padL + c * cellW;
        const y = padT + r * cellH;
        ctx.fillStyle = heatColor(v, minV, maxV, palette);
        ctx.fillRect(x, y, cellW - (nC > 18 ? 0.2 : 1), cellH - (nR > 18 ? 0.2 : 1));

        if (showNums) {
          ctx.fillStyle = "#F8FAFC";
          ctx.font = `800 ${nR <= 4 ? 13 : 9}px ${FONT_MONO}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(nR <= 4 ? String(Math.round(v)) : fmtNum(v), x + cellW / 2, y + cellH / 2);
        }
      }
    }

    ctx.strokeStyle = "#334155";
    ctx.strokeRect(padL + 0.5, padT + 0.5, gridW, gridH);

    // Axis Labels
    const rowLabels = opts.rowLabels || labels || [];
    const colLabels = opts.colLabels || labels || [];
    const stepR = Math.max(1, Math.ceil(nR / 10));
    const stepC = Math.max(1, Math.ceil(nC / 8));

    ctx.fillStyle = "#94A3B8";
    ctx.font = `600 ${nR <= 4 ? 10 : 8}px ${FONT_MONO}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let r = 0; r < nR; r += stepR) {
      ctx.fillText(String(rowLabels[r] ?? r).slice(0, 8), padL - 5, padT + (r + 0.5) * cellH);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let c = 0; c < nC; c += stepC) {
      ctx.fillText(String(colLabels[c] ?? c).slice(0, 8), padL + (c + 0.5) * cellW, padT + gridH + 5);
    }
  }

  /* -------------------------------------------------------------------------
   * 4. HIGH-LEVEL VIEW RENDERERS (CALLED BY app.js ON EVERY SNAPSHOT)
   * ------------------------------------------------------------------------- */
  function renderTelemetryCharts(snap) {
    if (!snap || !snap.history) return;
    const h = snap.history;
    const xs = h.steps || [];

    // 1. Actual vs Predicted RX & TX
    drawLineChart(document.getElementById("chTraffic"), {
      xs,
      series: [
        { name: `Actual RX (${snap.rx_unit})`, data: h.actual_rx, color: "#38BDF8", width: 2.3 },
        { name: "Pred RX", data: h.pred_rx, color: "#818CF8", width: 1.9, dash: [5, 4] },
        { name: "Actual TX", data: h.actual_tx, color: "#10B981", width: 2.0 },
        { name: "Pred TX", data: h.pred_tx, color: "#F59E0B", width: 1.7, dash: [3, 3] },
      ],
    });

    // 2. Peak Link Utilisation
    drawLineChart(document.getElementById("chPeakUtil"), {
      xs,
      hLine: { value: 100, color: "#EF4444", label: "100% Cap" },
      series: [
        { name: "ECMP Peak %", data: h.peak_util_base, color: "#F87171", width: 2.1, dash: [5, 4] },
        { name: "Proposed Peak %", data: h.peak_util_prop, color: "#38BDF8", width: 2.5, fill: "rgba(56,189,248,0.12)" },
      ],
    });

    // 3. Congestion Severity Event Count
    const sevColors = (h.congestion_severity_prop || []).map((s) =>
      s === "Critical" ? "#EF4444" : s === "Warning" || s === "Congested" ? "#F59E0B" : "#10B981"
    );
    drawBarChart(document.getElementById("chCongestion"), {
      labels: xs,
      values: h.congestion_count_prop || [],
      colors: sevColors,
      legend: [
        { name: "Normal", color: "#10B981" },
        { name: "Warning/Cong.", color: "#F59E0B" },
        { name: "Critical", color: "#EF4444" },
      ],
    });

    // 4. Delivered Throughput
    drawLineChart(document.getElementById("chThroughput"), {
      xs,
      series: [
        { name: "ECMP (Gbps)", data: h.throughput_base, color: "#94A3B8", width: 2.0, dash: [5, 4] },
        { name: "Proposed (Gbps)", data: h.throughput_prop, color: "#10B981", width: 2.5, fill: "rgba(16,185,129,0.14)" },
      ],
    });

    // 5. Packet Drops (%) & p95 Delay (ms)
    drawLineChart(document.getElementById("chDropsLat"), {
      xs,
      series: [
        { name: "ECMP Drops %", data: h.drop_rate_base, color: "#EF4444", width: 2.2 },
        { name: "Proposed Drops %", data: h.drop_rate_prop, color: "#10B981", width: 2.3 },
      ],
      rightSeries: [
        { name: "Prop p95 (ms)", data: h.p95_delay_prop, color: "#38BDF8", width: 1.9, dash: [3, 3] },
      ],
    });

    // 6. Spine WCMP Shares
    const sharesArr = h.path_shares || [];
    const spnPalette = ["#38BDF8", "#10B981", "#818CF8", "#F59E0B", "#EC4899", "#2DD4BF"];
    const spnKeys = sharesArr.length > 0 ? Object.keys(sharesArr[0]).sort() : [];
    drawLineChart(document.getElementById("chWcmpShare"), {
      xs,
      yMin: 0,
      yMax: 105,
      series: spnKeys.map((spn, idx) => ({
        name: `${spn} %`,
        data: sharesArr.map((row) => row[spn] ?? 0),
        color: spnPalette[idx % spnPalette.length],
        width: 2.2,
      })),
    });
  }

  function renderMathCharts(mathData, svdRank) {
    if (!mathData) return;

    const orderEl = document.getElementById("mOrder");
    const lamEl = document.getElementById("mLambda2");
    const errEl = document.getElementById("mErr");
    const svdEEl = document.getElementById("mSvdEnergy");
    const svdREl = document.getElementById("mSvdRmse");

    const nNodes = (mathData.node_order || []).length;
    if (orderEl) orderEl.textContent = `${nNodes} × ${nNodes}`;
    if (lamEl) lamEl.textContent = Number(mathData.fiedler_value || 0).toFixed(4);
    if (errEl)
      errEl.textContent = `${Number(mathData.symmetry_err || 0).toExponential(1)} / ${Number(
        mathData.row_sum_err || 0
      ).toExponential(1)}`;
    if (svdEEl) svdEEl.textContent = `${Number(mathData.svd_top_k_energy_pct || 0).toFixed(1)}% (k=${svdRank || 3})`;
    if (svdREl) svdREl.textContent = `${Number(mathData.svd_recon_rmse || 0).toFixed(3)} Gbps`;

    drawMatrixHeatmap(document.getElementById("mHeatA"), mathData.adjacency, mathData.node_order, { palette: "blues" });
    drawMatrixHeatmap(document.getElementById("mHeatD"), mathData.degree, mathData.node_order, { palette: "teal" });
    drawMatrixHeatmap(document.getElementById("mHeatL"), mathData.laplacian, mathData.node_order, { palette: "rdbu" });

    const eigs = mathData.eigenvalues || [];
    drawBarChart(document.getElementById("mEigBars"), {
      labels: eigs.map((_, i) => `λ${i + 1}`),
      values: eigs,
      highlightIdx: 1,
      colorFn: (_, i) => (i === 1 ? "#10B981" : "#38BDF8"),
      legend: [
        { name: "λ₂ Fiedler Value", color: "#10B981" },
        { name: "Other λᵢ", color: "#38BDF8" },
      ],
    });

    const v2 = mathData.fiedler_vector || [];
    drawBarChart(document.getElementById("mFiedlerVec"), {
      labels: mathData.node_order || [],
      values: v2,
      signed: true,
      colorFn: (v) => (v >= 0 ? "#F59E0B" : "#818CF8"),
      legend: [
        { name: "Cut Side (+)", color: "#F59E0B" },
        { name: "Cut Side (−)", color: "#818CF8" },
      ],
    });

    const sVals = mathData.svd_singular_values || [];
    const cumE = mathData.svd_cumulative_energy || [];
    drawBarChart(document.getElementById("mSvdChart"), {
      labels: sVals.map((_, i) => `σ${i + 1}`),
      values: sVals,
      lineData: cumE,
      colorFn: (_, i) => (i < (svdRank || 3) ? "#38BDF8" : "#334155"),
      legend: [
        { name: "Retained σᵢ", color: "#38BDF8" },
        { name: "Cum. Energy %", color: "#10B981" },
      ],
    });
  }

  function renderAiForecastChart(sample) {
    if (!sample) return;
    const past = sample.past || [];
    const tFut = sample.true_future || [];
    const pFut = sample.pred_future || [];
    const nP = past.length;
    const nF = tFut.length;
    const xs = [];
    for (let i = 0; i < nP; i++) xs.push(`-${nP - 1 - i}`);
    for (let j = 0; j < nF; j++) xs.push(`+${j + 1}`);

    const pastFull = [...past, ...new Array(nF).fill(null)];
    const trueFull = [...new Array(Math.max(0, nP - 1)).fill(null), past[nP - 1], ...tFut];
    const predFull = [...new Array(Math.max(0, nP - 1)).fill(null), past[nP - 1], ...pFut];

    drawLineChart(document.getElementById("chAiHorizon"), {
      xs,
      vLine: { index: nP - 1, color: "#818CF8", label: "Forecast Origin t=0" },
      hLine: { value: sample.threshold, color: "#EF4444", label: `High Risk (${sample.threshold} ${sample.unit})` },
      series: [
        { name: `Past Causal (${sample.unit})`, data: pastFull, color: "#94A3B8", width: 2.1 },
        { name: "Actual Future", data: trueFull, color: "#10B981", width: 2.5, markers: true },
        { name: `AI Forecast (MAE ${Number(sample.window_mae || 0).toFixed(3)})`, data: predFull, color: "#38BDF8", width: 2.5, dash: [5, 4], markers: true },
      ],
    });
  }

  function renderConfusionOrScorecard(modelInfo) {
    const cvs = document.getElementById("chConfusion");
    if (!cvs || !modelInfo) return;
    if (Array.isArray(modelInfo.confusion_matrix) && modelInfo.confusion_matrix.length === 3) {
      drawMatrixHeatmap(cvs, modelInfo.confusion_matrix, ["Low", "Med", "High"], {
        palette: "blues",
        showNumbers: true,
        rowLabels: ["True Low", "True Med", "True High"],
        colLabels: ["Pred Low", "Pred Med", "Pred High"],
      });
    } else {
      const ev = modelInfo.eval || {};
      drawBarChart(cvs, {
        labels: ["MAE (G)", "RMSE (G)", "High F1%", "Macro F1%"],
        values: [ev.mae || 0, ev.rmse || 0, (ev.f1 || 0) * 100, (ev.macro_f1 || 0) * 100],
        colors: ["#38BDF8", "#818CF8", "#10B981", "#F59E0B"],
      });
    }
  }

  function renderRoiScaleChart(scales, savingsM, selectedUnits) {
    const selIdx = scales.indexOf(selectedUnits);
    drawLineChart(document.getElementById("chRoiScale"), {
      xs: scales.map((s) => `${s}u`),
      vLine: selIdx >= 0 ? { index: selIdx, color: "#F59E0B", label: `${selectedUnits} units` } : null,
      series: [
        {
          name: "Annual Savings ($M/yr)",
          data: savingsM,
          color: "#10B981",
          width: 2.6,
          fill: "rgba(16, 185, 129, 0.16)",
          markers: true,
        },
      ],
    });
  }

  global.NOCCharts = {
    drawLineChart,
    drawBarChart,
    drawMatrixHeatmap,
    renderTelemetryCharts,
    renderMathCharts,
    renderAiForecastChart,
    renderConfusionOrScorecard,
    renderRoiScaleChart,
  };
})(window);