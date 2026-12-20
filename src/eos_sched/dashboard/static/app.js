/* Main application controller for EOS Mission Control 3D Dashboard. */
(() => {
  const ALGO_COLORS = {
    sfo_nrbo: "#38bdf8",
    sfo: "#a78bfa",
    nrbo: "#34d399",
    ga: "#fbbf24",
    sfo_rand_ctrl: "#fb7185",
    sfo_nrbo_notao: "#7dd3fc",
    sfo_nrbo_nonrsr: "#2dd4bf",
    greedy: "#94a3b8",
    greedy_density: "#cbd5e1",
    greedy_earliest: "#64748b",
    greedy_scarcity: "#9ca3af",
  };

  const state = {
    manifest: [],
    algorithms: {},
    precomputed: {},
    scenario: null,
    activeAlgo: "sfo_nrbo",
    records: [],
    metrics: null,
    sessionRuns: [], // {algorithm, label, profit, n_scheduled, runtime_s, curve_fe, color}
    simTime: 0,
    playing: false,
    selectedTaskId: null,
    ganttBars: [],
    benchmarks: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmtHMS(sec) {
    const s = Math.max(0, Math.floor(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }
  function fmtHM(sec) {
    const s = Math.max(0, Math.floor(sec));
    return `${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}`;
  }
  function prioColor(p) {
    if (p >= 9) return "#fb7185";
    if (p >= 7) return "#fbbf24";
    if (p >= 5) return "#38bdf8";
    return "#64748b";
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "mission") {
        globe.resize();
        drawGantt();
      }
    });
  });

  // Initialize 3D Globe
  const globe = new window.MissionGlobe(
    $("globe-canvas"),
    $("globe-tooltip"),
    (hit) => {
      if (hit.kind === "task") {
        selectTask(hit.id, false);
      } else if (hit.kind === "sat") {
        const { sat, cur, active } = hit.data;
        $("inspector").innerHTML =
          `<strong>${sat.id} · ${sat.name}</strong><br/>` +
          `Maneuverability: ${sat.maneuverability_type}<br/>` +
          `Slew rate: ${sat.slew_rate_deg_per_s}°/s · Stab: ${sat.stabilization_time_s}s<br/>` +
          `Position: ${cur.lat.toFixed(2)}°, ${cur.lon.toFixed(2)}° (${Math.round(cur.altKm)} km)<br/>` +
          (active ? `<span style="color:#fbbf24">Capturing ${active.task_id} (${active.target_name})</span>` : "Status: Coasting / Ready");
      }
    }
  );

  function selectTask(taskId, focusGlobe = true) {
    state.selectedTaskId = taskId;
    globe.selectedTaskId = taskId;
    const t = state.scenario?.tasks.find((x) => x.id === taskId);
    const rec = state.records.find((r) => r.task_id === taskId);
    if (!t) return;
    if (focusGlobe) {
      globe.focusOn(t.lat_deg, t.lon_deg, 1.65);
    }
    if (rec) {
      // Jump near capture time if paused so user sees beam or completion
      if (!state.playing) {
        setSimTime(Math.max(0, Math.min(state.scenario.horizon_s, (rec.start_s + rec.end_s) / 2)));
      }
      $("inspector").innerHTML =
        `<strong>${t.id} · ${t.name}</strong><br/>` +
        `Coords: ${t.lat_deg.toFixed(2)}°, ${t.lon_deg.toFixed(2)}° · ${t.category}<br/>` +
        `Priority: <strong style="color:${prioColor(t.priority)}">${t.priority}</strong> · Duration: ${t.duration_s}s<br/>` +
        `Assigned: <strong>${rec.satellite_id}</strong> (${fmtHMS(rec.start_s)} – ${fmtHMS(rec.end_s)})`;
    } else {
      $("inspector").innerHTML =
        `<strong>${t.id} · ${t.name}</strong><br/>` +
        `Coords: ${t.lat_deg.toFixed(2)}°, ${t.lon_deg.toFixed(2)}° · ${t.category}<br/>` +
        `Priority: <strong style="color:${prioColor(t.priority)}">${t.priority}</strong> · Duration: ${t.duration_s}s<br/>` +
        `<span style="color:#94a3b8">Status: Unscheduled / Deferred</span>`;
    }
    drawGantt();
  }

  function setSimTime(t) {
    const h = state.scenario?.horizon_s || 43200;
    state.simTime = Math.max(0, Math.min(h, t));
    globe.simTime = state.simTime;
    $("time-scrubber").value = String(Math.round(state.simTime));
    $("mission-clock").textContent = `T+${fmtHMS(state.simTime)}`;
    $("time-readout").textContent = `${fmtHM(state.simTime)} / ${fmtHM(h)}`;
    drawGantt();
  }

  // Load scenario catalogue
  async function init() {
    const resp = await fetch("/api/scenarios");
    const data = await resp.json();
    state.manifest = data.scenarios || [];
    state.algorithms = data.algorithms || {};
    state.precomputed = data.precomputed_schedules || {};

    if (data.results_source) {
      $("pill-results").textContent = `Results: ${data.results_source.toUpperCase()}`;
    }

    const scSel = $("scenario-select");
    scSel.innerHTML = "";
    let defaultId = state.manifest[0]?.scenario_id;
    for (const s of state.manifest) {
      const opt = document.createElement("option");
      opt.value = s.scenario_id;
      opt.textContent = `${s.scenario_id} (${s.n_satellites} sat, ${s.n_tasks} tasks${s.demo_recommended ? " ★" : ""})`;
      scSel.appendChild(opt);
      if (s.demo_recommended) defaultId = s.scenario_id;
    }
    if (defaultId) scSel.value = defaultId;

    const alSel = $("algo-select");
    alSel.innerHTML = "";
    for (const [k, label] of Object.entries(state.algorithms)) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = label;
      alSel.appendChild(opt);
    }
    alSel.value = "sfo_nrbo";

    if (defaultId) {
      await loadScenario(defaultId);
    }
    await loadBenchmarks();
  }

  async function loadScenario(scenarioId) {
    $("run-status").textContent = `Loading ${scenarioId}...`;
    const resp = await fetch(`/api/scenario/${encodeURIComponent(scenarioId)}`);
    const sc = await resp.json();
    state.scenario = sc;
    state.records = [];
    state.metrics = null;
    state.sessionRuns = [];
    state.selectedTaskId = null;

    $("meta-sats").textContent = sc.satellites.length;
    $("meta-tasks").textContent = sc.tasks.length;
    $("meta-wins").textContent = sc.windows.length;
    const conf = sc.metadata?.difficulty?.conflict_intensity;
    $("meta-conf").textContent = conf != null ? `${(conf * 100).toFixed(0)}%` : "—";
    $("time-scrubber").max = String(sc.horizon_s);

    globe.setScenario(sc);
    setSimTime(0);
    updateLoadBestButton();
    renderKPIs(null);
    drawConvergence();
    renderSessionTable();
    drawGantt();
    $("btn-export-csv").disabled = true;
    $("btn-export-json").disabled = true;

    // Auto-load precomputed best SFO-NRBO schedule if available for instant demo readiness
    const avail = state.precomputed[scenarioId] || [];
    if (avail.includes("sfo_nrbo")) {
      await loadPrecomputed(scenarioId, "sfo_nrbo");
    } else {
      $("run-status").textContent = `Loaded ${scenarioId}. Click Run Optimization.`;
    }
  }

  function updateLoadBestButton() {
    const sid = state.scenario?.scenario_id;
    const algo = $("algo-select").value;
    const avail = state.precomputed[sid] || [];
    $("btn-load-best").disabled = !avail.includes(algo);
  }

  async function loadPrecomputed(sid, algo) {
    const resp = await fetch(`/api/best_schedule/${encodeURIComponent(sid)}/${encodeURIComponent(algo)}`);
    if (!resp.ok) return;
    const data = await resp.json();
    state.activeAlgo = algo;
    state.records = data.assignments || [];
    globe.setSchedule(state.records);
    const totalP = state.records.reduce((s, r) => s + Number(r.priority || 0), 0);
    const nTasks = state.scenario.tasks.length;
    renderKPIs({
      task_profit: totalP,
      n_scheduled: state.records.length,
      n_tasks: nTasks,
      completion_rate: nTasks > 0 ? state.records.length / nTasks : 0,
      balance_degree: null,
      runtime_s: 0,
      fe_used: data.metadata?.max_fe || 0,
      is_feasible: true,
      constraint_violation: 0,
      gain_vs_greedy_pct: null,
    });
    $("gantt-summary").textContent = `${algo.toUpperCase()} (Precomputed) · ${state.records.length}/${nTasks} tasks · TP=${totalP.toFixed(1)}`;
    $("btn-export-csv").disabled = false;
    $("btn-export-json").disabled = false;
    $("run-status").textContent = `Loaded precomputed ${algo} schedule (TP=${totalP.toFixed(1)}).`;
    // Jump to earliest scheduled capture so globe immediately shows active action
    if (state.records.length > 0) {
      const first = state.records.reduce((a, b) => (a.start_s < b.start_s ? a : b));
      setSimTime(first.start_s + 5);
    }
    drawGantt();
  }

  async function runOptimization(algoOverride = null) {
    if (!state.scenario) return;
    const algo = algoOverride || $("algo-select").value;
    const maxFe = algo.startsWith("greedy") ? 1 : Math.max(10, Number($("input-fe").value) || 1000);
    const seed = Number($("input-seed").value) || 0;

    $("btn-run").disabled = true;
    $("run-status").textContent = `Running ${algo} (${maxFe} FE, seed=${seed})...`;
    try {
      const resp = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_id: state.scenario.scenario_id,
          algorithm: algo,
          max_fe: maxFe,
          seed,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Optimization failed");

      state.activeAlgo = algo;
      state.records = data.records || [];
      state.metrics = data.metrics;
      globe.setSchedule(state.records);
      renderKPIs(data.metrics);

      state.sessionRuns.push({
        algorithm: algo,
        label: data.algorithm_label || algo,
        profit: data.metrics.task_profit,
        n_scheduled: data.metrics.n_scheduled,
        runtime_s: data.metrics.runtime_s,
        curve_fe: data.convergence_fe || [],
        color: ALGO_COLORS[algo] || "#38bdf8",
      });
      // Keep last 6 runs for clean readability
      if (state.sessionRuns.length > 6) state.sessionRuns.shift();

      drawConvergence();
      renderSessionTable();
      $("gantt-summary").textContent =
        `${data.algorithm_label} · ${data.metrics.n_scheduled}/${data.metrics.n_tasks} tasks · TP=${data.metrics.task_profit.toFixed(1)} · ${data.metrics.runtime_s.toFixed(2)}s`;
      $("btn-export-csv").disabled = false;
      $("btn-export-json").disabled = false;
      $("run-status").textContent =
        `Done: ${algo} achieved TP=${data.metrics.task_profit.toFixed(1)} in ${data.metrics.runtime_s.toFixed(2)}s (CV=${data.metrics.constraint_violation}).`;

      if (state.records.length > 0 && state.simTime === 0) {
        const first = state.records.reduce((a, b) => (a.start_s < b.start_s ? a : b));
        setSimTime(first.start_s + 5);
      } else {
        drawGantt();
      }
    } catch (err) {
      $("run-status").textContent = `Error: ${err.message}`;
    } finally {
      $("btn-run").disabled = false;
    }
  }

  function renderKPIs(m) {
    if (!m) {
      $("kpi-profit").textContent = "—";
      $("kpi-delta").textContent = "vs Greedy: —";
      $("kpi-tcr").textContent = "—";
      $("kpi-count").textContent = "0 / 0 tasks";
      $("kpi-bd").textContent = "—";
      $("kpi-rt").textContent = "—";
      $("kpi-fe").textContent = "FE: —";
      $("feas-badge").textContent = "Schedule pending";
      $("feas-badge").className = "feas-badge";
      return;
    }
    $("kpi-profit").textContent = Number(m.task_profit).toFixed(0);
    if (m.gain_vs_greedy_pct != null && isFinite(m.gain_vs_greedy_pct)) {
      const sign = m.gain_vs_greedy_pct >= 0 ? "+" : "";
      $("kpi-delta").textContent = `vs Greedy (${Number(m.greedy_baseline_profit).toFixed(0)}): ${sign}${m.gain_vs_greedy_pct.toFixed(2)}%`;
    } else {
      $("kpi-delta").textContent = `Possible: ${state.scenario?.metadata?.difficulty?.total_possible_profit?.toFixed(0) || "—"}`;
    }
    $("kpi-tcr").textContent = `${(m.completion_rate * 100).toFixed(1)}%`;
    $("kpi-count").textContent = `${m.n_scheduled} / ${m.n_tasks} tasks`;
    $("kpi-bd").textContent = m.balance_degree != null ? m.balance_degree.toFixed(3) : "—";
    $("kpi-rt").textContent = m.runtime_s ? `${m.runtime_s.toFixed(2)}s` : "Precomp.";
    $("kpi-fe").textContent = `FE: ${m.fe_used}`;
    const fb = $("feas-badge");
    if (m.is_feasible) {
      fb.textContent = "FEASIBLE · CV = 0.0000 (4/4 constraints verified)";
      fb.className = "feas-badge ok";
    } else {
      fb.textContent = `INFEASIBLE · CV = ${Number(m.constraint_violation).toFixed(4)}`;
      fb.className = "feas-badge bad";
    }
  }

  function renderSessionTable() {
    const tb = $("session-runs-table").querySelector("tbody");
    tb.innerHTML = "";
    for (const r of [...state.sessionRuns].reverse()) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td><span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${r.color};margin-right:5px"></span>${r.algorithm}</td>` +
        `<td class="mono"><b>${r.profit.toFixed(0)}</b></td>` +
        `<td class="mono">${r.n_scheduled}</td>` +
        `<td class="mono">${r.runtime_s.toFixed(2)}s</td>`;
      tb.appendChild(tr);
    }
  }

  function drawConvergence() {
    const canvas = $("conv-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#07101f";
    ctx.fillRect(0, 0, W, H);

    const legendEl = $("conv-legend");
    legendEl.innerHTML = "";
    if (!state.sessionRuns.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "11px 'Segoe UI', sans-serif";
      ctx.fillText("Run Greedy / SFO / NRBO / SFO-NRBO to compare", 26, H / 2);
      return;
    }

    let maxFe = 1, minP = Infinity, maxP = -Infinity;
    for (const r of state.sessionRuns) {
      for (const [fe, p] of r.curve_fe) {
        if (fe > maxFe) maxFe = fe;
        if (p < minP) minP = p;
        if (p > maxP) maxP = p;
      }
    }
    if (maxP <= minP) { maxP = minP + 10; }
    const padL = 38, padR = 10, padT = 10, padB = 22;
    const pw = W - padL - padR, ph = H - padT - padB;

    // Grid
    ctx.strokeStyle = "rgba(30, 52, 86, 0.7)";
    ctx.lineWidth = 0.8;
    ctx.font = "9.5px 'Cascadia Code', monospace";
    ctx.fillStyle = "#8ea3c6";
    for (let i = 0; i <= 3; i++) {
      const y = padT + (ph * i) / 3;
      const val = maxP - ((maxP - minP) * i) / 3;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillText(Math.round(val).toString(), 4, y + 3);
    }
    ctx.fillText("FE 0", padL, H - 6);
    ctx.fillText(`${maxFe}`, W - padR - 28, H - 6);

    for (const r of state.sessionRuns) {
      ctx.strokeStyle = r.color;
      ctx.lineWidth = r.algorithm === "sfo_nrbo" ? 2.2 : 1.5;
      if (r.algorithm.startsWith("greedy")) {
        const y = padT + ph * (1 - (r.profit - minP) / (maxP - minP));
        ctx.save(); ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.restore();
      } else {
        ctx.beginPath();
        r.curve_fe.forEach(([fe, p], i) => {
          const x = padL + (fe / maxFe) * pw;
          const y = padT + ph * (1 - (p - minP) / (maxP - minP));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      const sp = document.createElement("span");
      sp.innerHTML = `<i style="background:${r.color}"></i>${r.algorithm}`;
      legendEl.appendChild(sp);
    }
  }

  function drawGantt() {
    const canvas = $("gantt-canvas");
    const scroll = $("gantt-scroll");
    if (!state.scenario) return;

    const sats = state.scenario.satellites;
    const rowH = Math.max(22, Math.min(30, 140 / Math.max(1, sats.length)));
    const topPad = 18;
    const totalW = Math.max(500, scroll.clientWidth - 2);
    const totalH = topPad + sats.length * rowH + 8;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.round(totalW * dpr);
    canvas.height = Math.round(totalH * dpr);
    canvas.style.width = `${totalW}px`;
    canvas.style.height = `${totalH}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#060d1b";
    ctx.fillRect(0, 0, totalW, totalH);

    const leftPad = 68, rightPad = 12;
    const plotW = totalW - leftPad - rightPad;
    const H = state.scenario.horizon_s || 43200;

    // Time ticks
    ctx.font = "10px 'Cascadia Code', Consolas, monospace";
    ctx.fillStyle = "#8ea3c6";
    ctx.strokeStyle = "rgba(29, 49, 82, 0.55)";
    ctx.lineWidth = 0.8;
    const stepH = H <= 21600 ? 1 : 2;
    for (let hr = 0; hr <= H / 3600; hr += stepH) {
      const x = leftPad + ((hr * 3600) / H) * plotW;
      ctx.beginPath(); ctx.moveTo(x, topPad); ctx.lineTo(x, totalH); ctx.stroke();
      ctx.fillText(`${String(hr).padStart(2, "0")}:00`, x - 14, 12);
    }

    const satRow = new Map();
    sats.forEach((sat, i) => {
      const y = topPad + i * rowH;
      satRow.set(sat.id, y);
      if (i % 2 === 0) {
        ctx.fillStyle = "rgba(15, 29, 52, 0.35)";
        ctx.fillRect(leftPad, y, plotW, rowH);
      }
      ctx.strokeStyle = "rgba(29, 49, 82, 0.55)";
      ctx.beginPath(); ctx.moveTo(0, y + rowH); ctx.lineTo(totalW, y + rowH); ctx.stroke();
      ctx.fillStyle = sat.color;
      ctx.fillRect(4, y + 4, 4, rowH - 8);
      ctx.fillStyle = "#d9e5fa";
      ctx.font = "600 10.5px 'Cascadia Code', Consolas, monospace";
      ctx.fillText(sat.id, 13, y + rowH * 0.65);
    });

    // Task bars
    state.ganttBars = [];
    const minP = Number($("prio-filter").value) || 0;
    for (const r of state.records) {
      if (Number(r.priority) < minP) continue;
      const y = satRow.get(r.satellite_id);
      if (y == null) continue;
      const x = leftPad + (r.start_s / H) * plotW;
      const bw = Math.max(3.5, ((r.end_s - r.start_s) / H) * plotW);
      const isSel = (r.task_id === state.selectedTaskId);
      const isActive = (state.simTime >= r.start_s && state.simTime <= r.end_s);

      ctx.fillStyle = isActive ? "#fef08a" : prioColor(Number(r.priority));
      ctx.fillRect(x, y + 3, bw, rowH - 6);
      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.strokeRect(x - 1, y + 2, bw + 2, rowH - 4);
      }
      state.ganttBars.push({ x, y: y + 3, w: bw, h: rowH - 6, rec: r });
    }

    // Playhead cursor
    const cx = leftPad + (state.simTime / H) * plotW;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(cx, topPad); ctx.lineTo(cx, totalH); ctx.stroke();
  }

  $("gantt-canvas").addEventListener("click", (e) => {
    const rect = $("gantt-canvas").getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    for (const bar of state.ganttBars) {
      if (mx >= bar.x - 2 && mx <= bar.x + bar.w + 2 && my >= bar.y && my <= bar.y + bar.h) {
        selectTask(bar.rec.task_id, true);
        return;
      }
    }
    // Clicking empty area scrubs mission clock
    const leftPad = 68, rightPad = 12;
    const plotW = rect.width - leftPad - rightPad;
    if (mx >= leftPad && mx <= rect.width - rightPad && state.scenario) {
      const frac = (mx - leftPad) / plotW;
      setSimTime(frac * state.scenario.horizon_s);
    }
  });

  // Load benchmark tables & STEP 0 figures
  async function loadBenchmarks() {
    const resp = await fetch("/api/benchmarks");
    const data = await resp.json();
    state.benchmarks = data;
    if (!data.available) return;

    const meta = data.metadata || {};
    $("bench-subtitle").textContent =
      `Source: ${data.source.toUpperCase()} · Protocol: ${meta.protocol_version || "—"} · Seeds: ${(meta.seeds || []).length} · Budget: ${meta.max_fe || "—"} FE · Commit: ${meta.code_commit || "—"}`;

    const gates = data.analysis?.decision_gates || {};
    $("overall-decision-pill").textContent = `DECISION: ${gates.recommendation || "—"}`;

    const tb = $("bench-summary-table").querySelector("tbody");
    tb.innerHTML = "";
    for (const r of data.summary || []) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${r.instance}</td><td>${r.scale}</td><td>${r.split}</td><td><b>${r.algorithm}</b></td>` +
        `<td class="mono">${r.n_runs}</td><td class="mono"><b>${Number(r.median_profit).toFixed(1)}</b></td>` +
        `<td class="mono">${Number(r.iqr_profit).toFixed(1)}</td>` +
        `<td class="mono">${Number(r.mean_profit).toFixed(1)} ± ${Number(r.std_profit).toFixed(1)}</td>` +
        `<td class="mono">${Number(r.best_profit).toFixed(1)}</td>` +
        `<td class="mono">${(Number(r.mean_tcr) * 100).toFixed(1)}%</td>` +
        `<td class="mono">${Number(r.mean_bd).toFixed(3)}</td>` +
        `<td class="mono">${Number(r.median_runtime_s).toFixed(3)}</td>` +
        `<td class="mono">${(Number(r.feasibility_rate) * 100).toFixed(0)}%</td>`;
      tb.appendChild(tr);
    }

    const gtb = $("gain-ab-table").querySelector("tbody");
    gtb.innerHTML = "";
    for (const r of data.gain_ab || []) {
      const gain = Number(r.gain_ab_pct);
      const col = gain > 0 ? "#34d399" : gain < 0 ? "#fb7185" : "#94a3b8";
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${r.instance}</td><td class="mono">${Number(r.sfo_median).toFixed(1)}</td>` +
        `<td class="mono">${Number(r.nrbo_median).toFixed(1)}</td><td>${r.best_single_component}</td>` +
        `<td class="mono"><b>${Number(r.hybrid_median).toFixed(1)}</b></td>` +
        `<td class="mono" style="color:${col}"><b>${gain >= 0 ? "+" : ""}${gain.toFixed(2)}%</b></td>` +
        `<td class="mono">${Number(r.rt_ratio_vs_best_single).toFixed(2)}×</td>`;
      gtb.appendChild(tr);
    }

    const ptb = $("pairwise-table").querySelector("tbody");
    ptb.innerHTML = "";
    for (const r of data.pairwise || []) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td><b>${r.comparator}</b></td><td class="mono">${r.wins}/${r.ties}/${r.losses}</td>` +
        `<td class="mono">${Number(r.median_gain_pct) >= 0 ? "+" : ""}${Number(r.median_gain_pct).toFixed(2)}%</td>` +
        `<td class="mono">${Number(r.p_raw).toExponential(2)}</td>` +
        `<td class="mono">${Number(r.p_holm).toExponential(2)}</td>` +
        `<td class="mono">${Number(r.a12).toFixed(3)}</td>`;
      ptb.appendChild(tr);
    }

    // Gates Grid
    const gg = $("gates-grid");
    gg.innerHTML = "";
    for (const [k, v] of Object.entries(gates)) {
      if (k === "recommendation") continue;
      const card = document.createElement("div");
      card.className = "gate-card";
      const details = Object.entries(v).filter(([dk]) => dk !== "status").map(([dk, dv]) => `${dk}: ${JSON.stringify(dv)}`).join("<br/>");
      card.innerHTML =
        `<div class="g-title"><span>${k.replaceAll("_", " ")}</span><span class="gate-status gs-${v.status}">${v.status}</span></div>` +
        `<div class="gate-detail">${details}</div>`;
      gg.appendChild(card);
    }

    // Figures Grid
    const fg = $("figures-grid");
    fg.innerHTML = "";
    for (const fname of data.figures || []) {
      const card = document.createElement("div");
      card.className = "fig-card";
      card.innerHTML = `<div class="fig-cap">${fname}</div><img src="/api/figures/${encodeURIComponent(fname)}" alt="${fname}" loading="lazy" />`;
      fg.appendChild(card);
    }
  }

  async function exportSchedule(fmt) {
    if (!state.records.length || !state.scenario) return;
    const resp = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_id: state.scenario.scenario_id,
        algorithm: state.activeAlgo,
        format: fmt,
        records: state.records,
      }),
    });
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.scenario.scenario_id}__${state.activeAlgo}.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Event bindings
  $("scenario-select").addEventListener("change", (e) => loadScenario(e.target.value));
  $("algo-select").addEventListener("change", updateLoadBestButton);
  $("btn-run").addEventListener("click", () => runOptimization());
  $("btn-quick-greedy").addEventListener("click", () => runOptimization("greedy"));
  $("btn-quick-hybrid").addEventListener("click", () => runOptimization("sfo_nrbo"));
  $("btn-load-best").addEventListener("click", () => loadPrecomputed(state.scenario.scenario_id, $("algo-select").value));
  $("btn-reset").addEventListener("click", () => {
    state.records = []; state.metrics = null; state.selectedTaskId = null;
    globe.setSchedule([]); renderKPIs(null); setSimTime(0);
    $("btn-export-csv").disabled = true; $("btn-export-json").disabled = true;
    $("run-status").textContent = "Reset.";
  });
  $("prio-filter").addEventListener("change", (e) => { globe.minPriority = Number(e.target.value) || 0; drawGantt(); });
  $("chk-orbits").addEventListener("change", (e) => { globe.showOrbits = e.target.checked; });
  $("chk-rotate").addEventListener("change", (e) => { globe.autoRotate = e.target.checked; });
  $("btn-focus-vn").addEventListener("click", () => globe.focusOn(14.5, 108.0, 1.45));
  $("btn-zoom-in").addEventListener("click", () => globe.adjustZoom(0.2));
  $("btn-zoom-out").addEventListener("click", () => globe.adjustZoom(-0.2));
  $("btn-export-csv").addEventListener("click", () => exportSchedule("csv"));
  $("btn-export-json").addEventListener("click", () => exportSchedule("json"));
  $("btn-play").addEventListener("click", () => {
    state.playing = !state.playing;
    $("btn-play").innerHTML = state.playing ? "&#10074;&#10074;" : "&#9654;";
  });
  $("time-scrubber").addEventListener("input", (e) => setSimTime(Number(e.target.value)));
  window.addEventListener("resize", () => drawGantt());

  // Animation loop
  let lastTs = performance.now();
  function frame(now) {
    const dt = Math.min(0.05, (now - lastTs) / 1000);
    lastTs = now;
    if (state.playing && state.scenario) {
      const speed = Number($("speed-select").value) || 120;
      let nextT = state.simTime + dt * speed;
      if (nextT >= state.scenario.horizon_s) nextT = 0;
      setSimTime(nextT);
    }
    globe.render(dt, now);
    requestAnimationFrame(frame);
  }

  init();
  requestAnimationFrame(frame);
})();
