/* PINN in Action — frontend logic (vanilla JS, no build step) */
(() => {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const VIRIDIS = [
    [68, 1, 84],
    [72, 40, 120],
    [62, 74, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [109, 205, 89],
    [180, 222, 44],
    [253, 231, 37],
  ];
  const COLORS = {
    total: "#8b5cf6",
    pde: "#22d3ee",
    ic: "#f472b6",
    bc: "#fbbf24",
    pinn: "#34d399",
    exact: "#94a3b8",
  };
  const STATUS_TEXT = {
    idle: "Idle",
    starting: "Starting",
    running: "Training",
    done: "Done",
    stopped: "Stopped",
    error: "Error",
  };

  const els = {
    statusPill: $("statusPill"),
    statusText: $("statusText"),
    deviceChip: $("deviceChip"),
    themeToggle: $("themeToggle"),
    alpha: $("alpha"),
    alphaOut: $("alphaOut"),
    epochs: $("epochs"),
    epochsOut: $("epochsOut"),
    lr: $("lr"),
    lrOut: $("lrOut"),
    width: $("width"),
    widthOut: $("widthOut"),
    trainBtn: $("trainBtn"),
    trainLabel: $("trainLabel"),
    stopBtn: $("stopBtn"),
    epochLabel: $("epochLabel"),
    timeLabel: $("timeLabel"),
    progressFill: $("progressFill"),
    hint: $("hint"),
    heatmap: $("heatmap"),
    heatTooltip: $("heatTooltip"),
    lossChart: $("lossChart"),
    sliceChart: $("sliceChart"),
    lossLegend: $("lossLegend"),
    sliceSlider: $("sliceSlider"),
    sliceT: $("sliceT"),
    colorbarTrack: $("colorbarTrack"),
    mTotal: $("mTotal"),
    mPde: $("mPde"),
    mL2: $("mL2"),
    mMax: $("mMax"),
  };

  // ------------------------------------------------------------------ state
  let jobId = null;
  let pollToken = 0;
  let lastHistory = [];
  let field = null;
  let hmGeom = null;
  let statusState = "idle";

  // ------------------------------------------------------------------ formatting
  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fmtSci(v) {
    if (v === null || v === undefined || !isFinite(v)) return "—";
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 1e-3 && a < 1e5) return v.toPrecision(4);
    const e = Math.floor(Math.log10(a));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(2)}e${e}`;
  }

  function axTick(v) {
    if (v === 0 || v === 1) return String(v);
    return v.toFixed(2).replace(/0$/, "");
  }

  function viridis(t) {
    const x = clamp(t, 0, 1) * (VIRIDIS.length - 1);
    const i = Math.floor(x);
    const f = x - i;
    const a = VIRIDIS[i];
    const b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f),
    ];
  }

  // ------------------------------------------------------------------ theme
  const THEME_KEY = "pinn-theme";

  function canvasColors() {
    const s = getComputedStyle(document.documentElement);
    const v = (n) => s.getPropertyValue(n).trim();
    return {
      grid: v("--canvas-grid"),
      frame: v("--canvas-frame"),
      text: v("--canvas-text"),
      muted: v("--canvas-muted"),
      legendBg: v("--legend-bg"),
    };
  }

  function currentTheme() {
    return document.documentElement.dataset.theme === "light" ? "light" : "dark";
  }

  function applyTheme(theme, persist) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    if (persist) {
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (e) {
        /* storage may be unavailable */
      }
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", next === "light" ? "#eef1f8" : "#06080f");
    if (typeof redrawAll === "function") redrawAll();
  }

  function initTheme() {
    // The inline <head> script already applied the initial theme before paint.
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", currentTheme() === "light" ? "#eef1f8" : "#06080f");
    }
    if (els.themeToggle) {
      els.themeToggle.addEventListener("click", () => {
        applyTheme(currentTheme() === "light" ? "dark" : "light", true);
      });
    }
    // Follow the OS only while the user has not made an explicit choice.
    const mq = window.matchMedia
      ? window.matchMedia("(prefers-color-scheme: light)")
      : null;
    if (mq && mq.addEventListener) {
      mq.addEventListener("change", (e) => {
        let saved = null;
        try {
          saved = localStorage.getItem(THEME_KEY);
        } catch (err) {
          /* ignore */
        }
        if (!saved) applyTheme(e.matches ? "light" : "dark", false);
      });
    }
  }

  // ------------------------------------------------------------------ canvas
  function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawEmpty(ctx, w, h, msg) {
    ctx.save();
    ctx.fillStyle = canvasColors().text;
    ctx.globalAlpha = 0.75;
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(msg, w / 2, h / 2);
    ctx.restore();
  }

  function drawFrame(ctx, m, pw, ph) {
    ctx.strokeStyle = canvasColors().frame;
    ctx.lineWidth = 1;
    ctx.strokeRect(m.l + 0.5, m.t + 0.5, pw - 1, ph - 1);
  }

  // ------------------------------------------------------------------ heatmap
  function drawHeatmap() {
    const { ctx, w, h } = fitCanvas(els.heatmap);
    ctx.clearRect(0, 0, w, h);

    if (!field) {
      hmGeom = null;
      drawEmpty(ctx, w, h, "Waiting for training data…");
      return;
    }

    const { x, t, u } = field;
    const nx = x.length;
    const nt = t.length;
    const m = { l: 40, r: 10, t: 10, b: 28 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;

    // Render the field to an offscreen image, then scale it up smoothly.
    const off = document.createElement("canvas");
    off.width = nx;
    off.height = nt;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nx, nt);
    for (let i = 0; i < nt; i++) {
      const row = nt - 1 - i; // t = 0 at the bottom
      for (let j = 0; j < nx; j++) {
        const [r, g, b] = viridis(u[i][j]);
        const p = (row * nx + j) * 4;
        img.data[p] = r;
        img.data[p + 1] = g;
        img.data[p + 2] = b;
        img.data[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, m.l, m.t, pw, ph);

    // Axes
    const tc = canvasColors();
    ctx.save();
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillStyle = tc.text;
    ctx.strokeStyle = tc.frame;
    const ticks = [0, 0.25, 0.5, 0.75, 1];
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ticks.forEach((v) => {
      const px = m.l + v * pw;
      ctx.beginPath();
      ctx.moveTo(px, m.t + ph);
      ctx.lineTo(px, m.t + ph + 4);
      ctx.stroke();
      ctx.fillText(axTick(v), px, m.t + ph + 7);
    });
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ticks.forEach((v) => {
      const py = m.t + (1 - v) * ph;
      ctx.beginPath();
      ctx.moveTo(m.l - 4, py);
      ctx.lineTo(m.l, py);
      ctx.stroke();
      ctx.fillText(axTick(v), m.l - 7, py);
    });
    ctx.restore();

    drawFrame(ctx, m, pw, ph);
    hmGeom = { m, pw, ph, nx, nt };
  }

  // ------------------------------------------------------------------ loss chart
  function drawLoss(history) {
    const { ctx, w, h } = fitCanvas(els.lossChart);
    ctx.clearRect(0, 0, w, h);

    if (!history || history.length < 2) {
      drawEmpty(ctx, w, h, "Loss curves appear as the network trains…");
      return;
    }

    const m = { l: 52, r: 14, t: 14, b: 26 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const keys = [
      ["total", COLORS.total],
      ["pde", COLORS.pde],
      ["ic", COLORS.ic],
      ["bc", COLORS.bc],
    ];

    const logs = [];
    history.forEach((row) =>
      keys.forEach(([k]) => {
        const v = row[k];
        if (v > 0) logs.push(Math.log10(v));
      })
    );
    if (!logs.length) return;

    let ymin = Math.min(...logs);
    let ymax = Math.max(...logs);
    if (ymax - ymin < 0.8) {
      ymax += 0.4;
      ymin -= 0.4;
    }
    const pad = (ymax - ymin) * 0.08;
    ymin -= pad;
    ymax += pad;

    const emin = history[0].epoch;
    const emax = history[history.length - 1].epoch;
    const span = Math.max(1, emax - emin);
    const X = (e) => m.l + ((e - emin) / span) * pw;
    const Y = (v) => m.t + ((ymax - Math.log10(Math.max(v, 1e-12))) / (ymax - ymin)) * ph;

    // Horizontal gridlines + y labels (powers of ten).
    ctx.save();
    const tc = canvasColors();
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillStyle = tc.text;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let n = Math.ceil(ymin); n <= Math.floor(ymax); n++) {
      const py = Y(Math.pow(10, n));
      ctx.strokeStyle = tc.grid;
      ctx.beginPath();
      ctx.moveTo(m.l, py);
      ctx.lineTo(m.l + pw, py);
      ctx.stroke();
      ctx.fillText(`1e${n}`, m.l - 8, py);
    }

    // X labels.
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const e = Math.round(emin + (span * i) / 4);
      ctx.fillText(fmtInt(e), X(e), m.t + ph + 7);
    }
    ctx.restore();

    // Series.
    keys.forEach(([k, color]) => {
      ctx.beginPath();
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.strokeStyle = color;
      history.forEach((row, i) => {
        const px = X(row.epoch);
        const py = Y(row[k]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });

    drawFrame(ctx, m, pw, ph);
  }

  // ------------------------------------------------------------------ slice
  function drawSlice() {
    const { ctx, w, h } = fitCanvas(els.sliceChart);
    ctx.clearRect(0, 0, w, h);

    if (!field) {
      drawEmpty(ctx, w, h, "Drag the time slider once training begins…");
      return;
    }

    const nt = field.t.length;
    const idx = clamp(parseInt(els.sliceSlider.value, 10) || 0, 0, nt - 1);
    els.sliceSlider.max = String(nt - 1);
    els.sliceT.textContent = `t = ${field.t[idx].toFixed(2)}`;

    const xs = field.x;
    const up = field.u[idx];
    const ut = field.true[idx];

    const m = { l: 44, r: 14, t: 16, b: 26 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;

    let lo = 0;
    let hi = 1;
    for (const v of up) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    for (const v of ut) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    lo = Math.min(lo, 0) - 0.05;
    hi = Math.max(hi, 0) + 0.05;

    const x0 = xs[0];
    const xspan = Math.max(1e-9, xs[xs.length - 1] - x0);
    const X = (x) => m.l + ((x - x0) / xspan) * pw;
    const Y = (v) => m.t + ((hi - v) / (hi - lo)) * ph;

    // Horizontal gridlines + u labels.
    ctx.save();
    const tc = canvasColors();
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillStyle = tc.text;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4;
      const py = Y(v);
      ctx.strokeStyle = tc.grid;
      ctx.beginPath();
      ctx.moveTo(m.l, py);
      ctx.lineTo(m.l + pw, py);
      ctx.stroke();
      ctx.fillText(v.toFixed(2), m.l - 8, py);
    }

    // X labels.
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const v = x0 + (xspan * i) / 4;
      ctx.fillText(v.toFixed(2), X(v), m.t + ph + 7);
    }
    ctx.restore();

    // Shaded area under the PINN curve.
    const fillGrad = ctx.createLinearGradient(0, m.t, 0, m.t + ph);
    fillGrad.addColorStop(0, "rgba(52,211,153,0.20)");
    fillGrad.addColorStop(1, "rgba(52,211,153,0.01)");
    ctx.beginPath();
    ctx.moveTo(X(xs[0]), Y(0));
    for (let i = 0; i < xs.length; i++) ctx.lineTo(X(xs[i]), Y(up[i]));
    ctx.lineTo(X(xs[xs.length - 1]), Y(0));
    ctx.closePath();
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Exact solution (dashed).
    ctx.beginPath();
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = COLORS.exact;
    for (let i = 0; i < xs.length; i++) {
      const px = X(xs[i]);
      const py = Y(ut[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // PINN prediction (gradient stroke).
    const strokeGrad = ctx.createLinearGradient(m.l, 0, m.l + pw, 0);
    strokeGrad.addColorStop(0, "#34d399");
    strokeGrad.addColorStop(0.6, "#22d3ee");
    strokeGrad.addColorStop(1, "#8b5cf6");
    ctx.beginPath();
    ctx.lineWidth = 2.4;
    ctx.lineJoin = "round";
    ctx.strokeStyle = strokeGrad;
    for (let i = 0; i < xs.length; i++) {
      const px = X(xs[i]);
      const py = Y(up[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Legend (top-right, with a subtle backing plate).
    ctx.save();
    const legendW = 128;
    const lx = m.l + pw - legendW - 6;
    const ly = m.t + 4;
    ctx.fillStyle = tc.legendBg;
    ctx.fillRect(lx - 6, ly - 4, legendW + 12, 20);
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";

    ctx.strokeStyle = COLORS.pinn;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(lx, ly + 5);
    ctx.lineTo(lx + 16, ly + 5);
    ctx.stroke();
    ctx.fillStyle = tc.muted;
    ctx.fillText("PINN", lx + 22, ly + 6);

    ctx.strokeStyle = COLORS.exact;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(lx + 62, ly + 5);
    ctx.lineTo(lx + 78, ly + 5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = tc.muted;
    ctx.fillText("exact", lx + 84, ly + 6);
    ctx.restore();

    drawFrame(ctx, m, pw, ph);
  }

  function redrawAll() {
    drawHeatmap();
    drawSlice();
    drawLoss(lastHistory);
  }

  // ------------------------------------------------------------------ legend
  function buildLegend() {
    const items = [
      ["Total", COLORS.total],
      ["PDE", COLORS.pde],
      ["IC", COLORS.ic],
      ["BC", COLORS.bc],
    ];
    els.lossLegend.innerHTML = items
      .map(
        ([label, color]) =>
          `<span class="item"><span class="dot" style="background:${color}"></span>${label}</span>`
      )
      .join("");
  }

  // ------------------------------------------------------------------ status UI
  function setStatus(state) {
    statusState = state;
    els.statusPill.dataset.state = state;
    els.statusText.textContent = STATUS_TEXT[state] || state;
  }

  function isTerminal(state) {
    return state === "done" || state === "stopped" || state === "error";
  }

  function resetMetrics() {
    els.mTotal.textContent = "—";
    els.mPde.textContent = "—";
    els.mL2.textContent = "—";
    els.mMax.textContent = "—";
  }

  function renderStatus(s) {
    const total = s.total_epochs || 0;
    const epoch = s.epoch || 0;
    els.epochLabel.textContent = `Epoch ${fmtInt(epoch)} / ${fmtInt(total)}`;
    els.timeLabel.textContent = `${(s.elapsed || 0).toFixed(1)} s`;
    els.progressFill.style.width = total ? `${((epoch / total) * 100).toFixed(1)}%` : "0%";

    if (s.losses) {
      els.mTotal.textContent = fmtSci(s.losses.total);
      els.mPde.textContent = fmtSci(s.losses.pde);
    }
    if (s.history && s.history.length) {
      lastHistory = s.history;
      drawLoss(lastHistory);
    }

    setStatus(s.status);
    if (s.status === "error") {
      els.hint.textContent = s.error || "Training failed.";
      els.hint.classList.add("error");
    }
  }

  function renderField() {
    if (!field) return;
    els.mL2.textContent = `${(field.metrics.rel_l2 * 100).toFixed(3)}%`;
    els.mMax.textContent = fmtSci(field.metrics.max_abs);

    const nt = field.t.length;
    els.sliceSlider.max = String(nt - 1);
    if (parseInt(els.sliceSlider.value, 10) > nt - 1) {
      els.sliceSlider.value = String(nt - 1);
    }
    drawHeatmap();
    drawSlice();
  }

  // ------------------------------------------------------------------ API + polling
  async function api(path, options) {
    const res = await fetch(path, options);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  }

  function stopPolling() {
    pollToken++;
  }

  async function startTraining() {
    stopPolling();
    setStatus("starting");
    resetMetrics();
    field = null;
    lastHistory = [];
    drawHeatmap();
    drawLoss([]);
    drawSlice();

    const payload = {
      alpha: parseFloat(els.alpha.value),
      epochs: parseInt(els.epochs.value, 10),
      lr: Math.pow(10, parseFloat(els.lr.value)),
      width: parseInt(els.width.value, 10),
      depth: 4,
      n_col: 2000,
      seed: Math.floor(Math.random() * 100000),
    };

    els.trainLabel.textContent = "Starting…";
    els.trainBtn.disabled = true;
    els.hint.classList.remove("error");
    els.hint.textContent = "Spinning up the network…";

    try {
      const res = await api("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      jobId = res.job_id;
      els.trainBtn.disabled = false;
      els.trainLabel.textContent = "Restart training";
      els.stopBtn.disabled = false;
      els.hint.textContent = "Training live — the field, loss curves and metrics update in real time.";
      const token = ++pollToken;
      poll(token);
    } catch (err) {
      console.error(err);
      setStatus("error");
      els.trainBtn.disabled = false;
      els.trainLabel.textContent = "Retry training";
      els.hint.textContent =
        "Could not reach the backend. Start it with `python app.py` and reload this page.";
      els.hint.classList.add("error");
    }
  }

  async function poll(token) {
    let tick = 0;
    while (token === pollToken && jobId) {
      let s;
      try {
        s = await api(`/api/jobs/${jobId}`);
      } catch (err) {
        await sleep(800);
        tick++;
        continue;
      }

      renderStatus(s);

      if (tick % 3 === 0 || isTerminal(s.status)) {
        try {
          const f = await api(`/api/jobs/${jobId}/field`);
          if (token === pollToken) {
            field = f;
            renderField();
          }
        } catch (err) {
          /* transient — try again next tick */
        }
      }

      if (isTerminal(s.status)) {
        finish(s);
        break;
      }

      tick++;
      await sleep(450);
    }
  }

  function finish(s) {
    els.trainBtn.disabled = false;
    els.stopBtn.disabled = true;

    if (s.status === "done") {
      els.trainLabel.textContent = "Train again";
      els.hint.innerHTML =
        "Converged. Drag the time slider to inspect any slice, or retrain with new parameters.";
      els.hint.classList.remove("error");
    } else if (s.status === "stopped") {
      els.trainLabel.textContent = "Train again";
      els.hint.textContent = "Training stopped. Start again to continue exploring.";
      els.hint.classList.remove("error");
    }
    setStatus(s.status);
  }

  async function stopTraining() {
    if (!jobId) return;
    els.stopBtn.disabled = true;
    try {
      await api(`/api/jobs/${jobId}/stop`, { method: "POST" });
    } catch (err) {
      console.error(err);
    }
  }

  // ------------------------------------------------------------------ heatmap hover
  function hideTooltip() {
    els.heatTooltip.hidden = true;
  }

  els.heatmap.addEventListener("mousemove", (e) => {
    if (!field || !hmGeom) {
      hideTooltip();
      return;
    }
    const rect = els.heatmap.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { m, pw, ph, nx, nt } = hmGeom;

    if (mx < m.l || mx > m.l + pw || my < m.t || my > m.t + ph) {
      hideTooltip();
      return;
    }

    const j = clamp(Math.floor(((mx - m.l) / pw) * nx), 0, nx - 1);
    const i = clamp(Math.floor((1 - (my - m.t) / ph) * nt), 0, nt - 1);
    const value = field.u[i][j];

    els.heatTooltip.innerHTML = `<b>${value.toFixed(3)}</b> &nbsp;x=${field.x[j].toFixed(
      2
    )} · t=${field.t[i].toFixed(2)}`;
    els.heatTooltip.hidden = false;
    els.heatTooltip.style.left = `${mx}px`;
    els.heatTooltip.style.top = `${my}px`;
  });
  els.heatmap.addEventListener("mouseleave", hideTooltip);

  // ------------------------------------------------------------------ wiring
  function bindControls() {
    const updateLabels = () => {
      els.alphaOut.textContent = parseFloat(els.alpha.value).toFixed(2);
      els.epochsOut.textContent = fmtInt(parseInt(els.epochs.value, 10));
      els.lrOut.textContent = Math.pow(10, parseFloat(els.lr.value)).toFixed(4);
      els.widthOut.textContent = els.width.value;
    };
    [els.alpha, els.epochs, els.lr, els.width].forEach((el) =>
      el.addEventListener("input", updateLabels)
    );
    updateLabels();

    els.trainBtn.addEventListener("click", startTraining);
    els.stopBtn.addEventListener("click", stopTraining);
    els.sliceSlider.addEventListener("input", drawSlice);
    window.addEventListener("resize", redrawAll);

    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => redrawAll());
      [els.heatmap, els.lossChart, els.sliceChart].forEach((c) => ro.observe(c));
    }
  }

  // ------------------------------------------------------------------ init
  function init() {
    buildLegend();
    const stops = VIRIDIS.map(
      (c, i) => `rgb(${c.join(",")}) ${((i / (VIRIDIS.length - 1)) * 100).toFixed(1)}%`
    ).join(", ");
    els.colorbarTrack.style.background = `linear-gradient(90deg, ${stops})`;
    els.deviceChip.textContent = "PyTorch · CPU";

    initTheme();
    bindControls();
    drawHeatmap();
    drawLoss([]);
    drawSlice();
    setStatus("idle");

    // Kick off a demo run automatically.
    startTraining();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
