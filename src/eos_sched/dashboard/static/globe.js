/* Offline 3D Earth Globe renderer with J2-perturbed Keplerian orbits & sensor footprint beams. */
(() => {
  const R_EARTH_KM = 6378.137;
  const MU_EARTH = 398600.4418;
  const OMEGA_EARTH = 7.2921159e-5;
  const J2 = 1.08262668e-3;
  const DEG = Math.PI / 180;

  function solveKepler(M, e) {
    let E = M;
    for (let i = 0; i < 4; i++) {
      E = E - (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
    }
    return E;
  }

  function propagateSatLatLonAlt(orbit, tSec) {
    const a = orbit.semi_major_axis_km;
    const e = orbit.eccentricity;
    const inc = orbit.inclination_deg * DEG;
    const raan0 = orbit.raan_deg * DEG;
    const argp0 = orbit.arg_perigee_deg * DEG;
    const m0 = orbit.mean_anomaly_deg * DEG;

    const n = Math.sqrt(MU_EARTH / (a * a * a));
    const p = a * (1 - e * e);
    const j2f = 1.5 * J2 * Math.pow(R_EARTH_KM / p, 2) * n;
    const raan = raan0 - j2f * Math.cos(inc) * tSec;
    const argp = argp0 + 0.5 * j2f * (5 * Math.cos(inc) * Math.cos(inc) - 1) * tSec;

    let M = (m0 + n * tSec) % (2 * Math.PI);
    if (M < 0) M += 2 * Math.PI;
    const E = solveKepler(M, e);
    const cosE = Math.cos(E), sinE = Math.sin(E);
    const r = a * (1 - e * cosE);
    const nu = Math.atan2(Math.sqrt(1 - e * e) * sinE, cosE - e);

    const xp = r * Math.cos(nu), yp = r * Math.sin(nu);
    const cO = Math.cos(raan), sO = Math.sin(raan);
    const cW = Math.cos(argp), sW = Math.sin(argp);
    const cI = Math.cos(inc), sI = Math.sin(inc);

    const xEci = (cO * cW - sO * sW * cI) * xp + (-cO * sW - sO * cW * cI) * yp;
    const yEci = (sO * cW + cO * sW * cI) * xp + (-sO * sW + cO * cW * cI) * yp;
    const zEci = (sW * sI) * xp + (cW * sI) * yp;

    const gmst = OMEGA_EARTH * tSec;
    const cg = Math.cos(gmst), sg = Math.sin(gmst);
    const x = cg * xEci + sg * yEci;
    const y = -sg * xEci + cg * yEci;
    const z = zEci;

    const lat = Math.asin(Math.max(-1, Math.min(1, z / r))) / DEG;
    const lon = Math.atan2(y, x) / DEG;
    return { lat, lon, altKm: r - R_EARTH_KM };
  }

  function priorityColor(p) {
    if (p >= 9) return "#fb7185";
    if (p >= 7) return "#fbbf24";
    if (p >= 5) return "#38bdf8";
    return "#94a3b8";
  }

  class MissionGlobe {
    constructor(canvas, tooltipEl, onSelectEntity) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.tooltipEl = tooltipEl;
      this.onSelectEntity = onSelectEntity;

      // Default view centered over Vietnam / East Asia
      this.centerLon = 107;
      this.centerLat = 16;
      this.targetLon = 107;
      this.targetLat = 16;
      this.zoom = 1.05;
      this.targetZoom = 1.05;

      this.scenario = null;
      this.records = [];
      this.schedByTask = new Map();
      this.simTime = 0;
      this.minPriority = 0;
      this.showOrbits = true;
      this.autoRotate = false;
      this.selectedTaskId = null;

      this.stars = Array.from({ length: 140 }, (_, i) => ({
        x: Math.sin(i * 12.9898) * 43758.5453 % 1,
        y: Math.sin(i * 78.233) * 19341.123 % 1,
        r: (i % 5 === 0) ? 1.5 : 0.8,
        a: 0.25 + ((i * 37) % 60) / 100,
      })).map(s => ({ x: Math.abs(s.x), y: Math.abs(s.y), r: s.r, a: s.a }));

      this.landRings = window.WORLD_LAND_RINGS || [];
      this.screenTargets = [];
      this.dragging = false;
      this.dragMoved = false;
      this.lastX = 0;
      this.lastY = 0;

      this._bindEvents();
      this.resize();
      window.addEventListener("resize", () => this.resize());
    }

    resize() {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.w = Math.max(200, rect.width);
      this.h = Math.max(200, rect.height);
      this.canvas.width = Math.round(this.w * dpr);
      this.canvas.height = Math.round(this.h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.radius = Math.min(this.w, this.h) * 0.42 * this.zoom;
    }

    setScenario(sc) {
      this.scenario = sc;
      this.records = [];
      this.schedByTask = new Map();
      this.selectedTaskId = null;
    }

    setSchedule(records) {
      this.records = records || [];
      this.schedByTask = new Map();
      for (const r of this.records) {
        this.schedByTask.set(r.task_id, r);
      }
    }

    focusOn(lat, lon, zoom = 1.45) {
      this.targetLat = Math.max(-78, Math.min(78, lat));
      this.targetLon = lon;
      this.targetZoom = Math.max(0.75, Math.min(3.2, zoom));
    }

    adjustZoom(delta) {
      this.targetZoom = Math.max(0.75, Math.min(3.2, this.targetZoom + delta));
    }

    _project(latDeg, lonDeg, altScale = 1.0) {
      const lat = latDeg * DEG;
      const lon = lonDeg * DEG;
      const cLat = this.centerLat * DEG;
      const cLon = this.centerLon * DEG;
      const dLon = lon - cLon;

      const cosC = Math.sin(cLat) * Math.sin(lat) + Math.cos(cLat) * Math.cos(lat) * Math.cos(dLon);
      const R = this.radius * altScale;
      const x = this.w / 2 + R * Math.cos(lat) * Math.sin(dLon);
      const y = this.h / 2 - 14 - R * (Math.cos(cLat) * Math.sin(lat) - Math.sin(cLat) * Math.cos(lat) * Math.cos(dLon));
      return { x, y, cosC, visible: cosC >= 0 };
    }

    _bindEvents() {
      this.canvas.addEventListener("pointerdown", (e) => {
        this.dragging = true;
        this.dragMoved = false;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.canvas.setPointerCapture(e.pointerId);
      });

      this.canvas.addEventListener("pointermove", (e) => {
        if (this.dragging) {
          const dx = e.clientX - this.lastX;
          const dy = e.clientY - this.lastY;
          if (Math.hypot(dx, dy) > 2) this.dragMoved = true;
          const sens = 0.28 / Math.max(0.6, this.zoom);
          this.centerLon -= dx * sens;
          this.centerLat = Math.max(-78, Math.min(78, this.centerLat + dy * sens));
          this.targetLon = this.centerLon;
          this.targetLat = this.centerLat;
          this.lastX = e.clientX;
          this.lastY = e.clientY;
          this.tooltipEl.classList.add("hidden");
          return;
        }
        this._handleHover(e);
      });

      this.canvas.addEventListener("pointerup", (e) => {
        if (!this.dragMoved) {
          this._handleClick(e);
        }
        this.dragging = false;
      });

      this.canvas.addEventListener("pointerleave", () => {
        this.tooltipEl.classList.add("hidden");
      });

      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.adjustZoom(e.deltaY < 0 ? 0.14 : -0.14);
      }, { passive: false });
    }

    _hitTest(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      let best = null;
      let bestD = 12;
      for (const item of this.screenTargets) {
        const d = Math.hypot(mx - item.x, my - item.y);
        if (d < bestD) {
          bestD = d;
          best = item;
        }
      }
      return best;
    }

    _handleHover(e) {
      const hit = this._hitTest(e.clientX, e.clientY);
      if (!hit) {
        this.tooltipEl.classList.add("hidden");
        return;
      }
      const rect = this.canvas.getBoundingClientRect();
      this.tooltipEl.style.left = `${Math.min(this.w - 190, e.clientX - rect.left + 12)}px`;
      this.tooltipEl.style.top = `${Math.max(46, e.clientY - rect.top - 10)}px`;
      this.tooltipEl.innerHTML = hit.html;
      this.tooltipEl.classList.remove("hidden");
    }

    _handleClick(e) {
      const hit = this._hitTest(e.clientX, e.clientY);
      if (hit && this.onSelectEntity) {
        if (hit.kind === "task") {
          this.selectedTaskId = hit.id;
        }
        this.onSelectEntity(hit);
      }
    }

    render(dtSec, nowMs) {
      // Smooth camera interpolation
      if (this.autoRotate && !this.dragging) {
        this.targetLon += dtSec * 8;
      }
      let dLon = ((this.targetLon - this.centerLon + 540) % 360) - 180;
      this.centerLon += dLon * Math.min(1, dtSec * 6.5);
      this.centerLat += (this.targetLat - this.centerLat) * Math.min(1, dtSec * 6.5);
      this.zoom += (this.targetZoom - this.zoom) * Math.min(1, dtSec * 7.5);
      this.radius = Math.min(this.w, this.h) * 0.42 * this.zoom;

      const ctx = this.ctx;
      const cx = this.w / 2;
      const cy = this.h / 2 - 14;
      const R = this.radius;

      ctx.clearRect(0, 0, this.w, this.h);

      // Background starfield
      for (const s of this.stars) {
        ctx.fillStyle = `rgba(210, 230, 255, ${s.a})`;
        ctx.beginPath();
        ctx.arc(s.x * this.w, s.y * this.h, s.r, 0, Math.PI * 2);
        ctx.fill();
      }

      // Outer atmospheric glow
      const halo = ctx.createRadialGradient(cx, cy, R * 0.92, cx, cy, R * 1.18);
      halo.addColorStop(0, "rgba(56, 189, 248, 0.28)");
      halo.addColorStop(0.55, "rgba(14, 165, 233, 0.08)");
      halo.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.18, 0, Math.PI * 2);
      ctx.fill();

      // Earth ocean sphere
      const ocean = ctx.createRadialGradient(cx - R * 0.3, cy - R * 0.3, R * 0.1, cx, cy, R);
      ocean.addColorStop(0, "#12325b");
      ocean.addColorStop(0.55, "#0b203f");
      ocean.addColorStop(1, "#051024");
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fillStyle = ocean;
      ctx.fill();
      ctx.clip();

      // Graticule grid
      ctx.strokeStyle = "rgba(86, 140, 200, 0.14)";
      ctx.lineWidth = 0.7;
      for (let lat = -60; lat <= 60; lat += 30) {
        ctx.beginPath();
        let started = false;
        for (let lon = -180; lon <= 180; lon += 6) {
          const p = this._project(lat, lon);
          if (p.visible) {
            if (!started) { ctx.moveTo(p.x, p.y); started = true; }
            else ctx.lineTo(p.x, p.y);
          } else started = false;
        }
        ctx.stroke();
      }
      for (let lon = -180; lon < 180; lon += 30) {
        ctx.beginPath();
        let started = false;
        for (let lat = -84; lat <= 84; lat += 6) {
          const p = this._project(lat, lon);
          if (p.visible) {
            if (!started) { ctx.moveTo(p.x, p.y); started = true; }
            else ctx.lineTo(p.x, p.y);
          } else started = false;
        }
        ctx.stroke();
      }

      // World continents (CC0 Natural Earth 110m simplified)
      ctx.fillStyle = "#16304c";
      ctx.strokeStyle = "#31608f";
      ctx.lineWidth = 0.9;
      for (const ring of this.landRings) {
        ctx.beginPath();
        let penDown = false;
        for (const pt of ring) {
          const pr = this._project(pt[1], pt[0]);
          if (pr.cosC > -0.02) {
            // Clamp slightly back-facing boundary vertices to the limb
            let px = pr.x, py = pr.y;
            if (pr.cosC < 0) {
              const dx = px - cx, dy = py - cy;
              const d = Math.hypot(dx, dy) || 1;
              px = cx + (dx / d) * R;
              py = cy + (dy / d) * R;
            }
            if (!penDown) { ctx.moveTo(px, py); penDown = true; }
            else ctx.lineTo(px, py);
          } else {
            penDown = false;
          }
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      // Subtle rim specular highlight
      const rim = ctx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R);
      rim.addColorStop(0, "rgba(0,0,0,0)");
      rim.addColorStop(1, "rgba(56, 189, 248, 0.22)");
      ctx.fillStyle = rim;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Earth limb border
      ctx.strokeStyle = "rgba(96, 180, 255, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.stroke();

      this.screenTargets = [];
      if (!this.scenario) return;

      // Active capture lookup at simTime
      const activeBySat = new Map();
      for (const r of this.records) {
        if (this.simTime >= r.start_s && this.simTime <= r.end_s) {
          activeBySat.set(r.satellite_id, r);
        }
      }

      // Draw targets
      for (const t of this.scenario.tasks) {
        if (t.priority < this.minPriority) continue;
        const p = this._project(t.lat_deg, t.lon_deg, 1.0);
        if (!p.visible) continue;

        const rec = this.schedByTask.get(t.id);
        let state = "waiting";
        if (rec) {
          if (this.simTime >= rec.start_s && this.simTime <= rec.end_s) state = "capturing";
          else if (this.simTime > rec.end_s) state = "completed";
          else state = "scheduled";
        }

        const pCol = priorityColor(t.priority);
        const isSel = (t.id === this.selectedTaskId);
        const baseR = 2.6 + (t.priority / 10) * 2.8;

        if (state === "capturing") {
          const pulse = 8 + 5 * Math.sin(nowMs * 0.012);
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(p.x, p.y, pulse, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = "#fef08a";
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR + 1.5, 0, Math.PI * 2);
          ctx.fill();
        } else if (state === "completed") {
          ctx.fillStyle = "#34d399";
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "rgba(52, 211, 153, 0.45)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR + 3, 0, Math.PI * 2);
          ctx.stroke();
        } else if (state === "scheduled") {
          ctx.fillStyle = pCol;
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.strokeStyle = pCol;
          ctx.globalAlpha = 0.42;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR - 0.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.globalAlpha = 1.0;
        }

        if (isSel) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(p.x, p.y, baseR + 6, 0, Math.PI * 2);
          ctx.stroke();
        }

        this.screenTargets.push({
          kind: "task",
          id: t.id,
          x: p.x,
          y: p.y,
          data: { task: t, assignment: rec || null, state },
          html: `<strong>${t.id} · ${t.name}</strong><br/>Priority: <b>${t.priority}</b> · Dur: ${t.duration_s}s<br/>Status: <b style="color:${state === 'completed' ? '#34d399' : state === 'capturing' ? '#fbbf24' : state === 'scheduled' ? '#38bdf8' : '#94a3b8'}">${state.toUpperCase()}</b>${rec ? `<br/>${rec.satellite_id} @ ${Math.round(rec.start_s)}s` : ""}`,
        });
      }

      // Draw orbits, satellites, and active sensor footprint beams
      for (const sat of this.scenario.satellites) {
        if (!sat.orbit) continue;
        const altScale = 1.0 + sat.orbit.semi_major_axis_km / R_EARTH_KM * 0.085 - 0.025;

        if (this.showOrbits) {
          ctx.save();
          ctx.strokeStyle = sat.color;
          ctx.globalAlpha = 0.3;
          ctx.lineWidth = 1.1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          let started = false;
          for (let dt = -1800; dt <= 2400; dt += 120) {
            const pos = propagateSatLatLonAlt(sat.orbit, this.simTime + dt);
            const pr = this._project(pos.lat, pos.lon, altScale);
            if (pr.cosC > -0.1) {
              if (!started) { ctx.moveTo(pr.x, pr.y); started = true; }
              else ctx.lineTo(pr.x, pr.y);
            } else {
              started = false;
            }
          }
          ctx.stroke();
          ctx.restore();
        }

        const cur = propagateSatLatLonAlt(sat.orbit, this.simTime);
        const sp = this._project(cur.lat, cur.lon, altScale);
        const nadir = this._project(cur.lat, cur.lon, 1.0);

        // Active capture imaging beam cone & swath footprint
        const active = activeBySat.get(sat.id);
        if (active && sp.cosC > -0.12) {
          const tp = this._project(active.lat_deg, active.lon_deg, 1.0);
          if (tp.visible) {
            ctx.save();
            const grad = ctx.createLinearGradient(sp.x, sp.y, tp.x, tp.y);
            grad.addColorStop(0, sat.color);
            grad.addColorStop(1, "rgba(251, 191, 36, 0.55)");
            ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 1.4;
            // Sensor cone triangle
            ctx.beginPath();
            ctx.moveTo(sp.x, sp.y);
            ctx.lineTo(tp.x - 10, tp.y + 4);
            ctx.lineTo(tp.x + 10, tp.y - 4);
            ctx.closePath();
            ctx.fill();
            ctx.beginPath();
            ctx.moveTo(sp.x, sp.y);
            ctx.lineTo(tp.x, tp.y);
            ctx.stroke();
            // Footprint ellipse
            ctx.strokeStyle = "#fde047";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.ellipse(tp.x, tp.y, 13, 8, 0, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
          }
        }

        if (sp.cosC > -0.12) {
          // Nadir drop line
          if (nadir.visible) {
            ctx.strokeStyle = sat.color;
            ctx.globalAlpha = 0.25;
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(sp.x, sp.y);
            ctx.lineTo(nadir.x, nadir.y);
            ctx.stroke();
            ctx.globalAlpha = 1.0;
          }

          // Satellite beacon
          ctx.fillStyle = sat.color;
          ctx.shadowColor = sat.color;
          ctx.shadowBlur = 10;
          ctx.beginPath();
          ctx.moveTo(sp.x, sp.y - 5.5);
          ctx.lineTo(sp.x + 5.5, sp.y);
          ctx.lineTo(sp.x, sp.y + 5.5);
          ctx.lineTo(sp.x - 5.5, sp.y);
          ctx.closePath();
          ctx.fill();
          ctx.shadowBlur = 0;

          ctx.fillStyle = "#e6eefc";
          ctx.font = "600 10px 'Cascadia Code', Consolas, monospace";
          ctx.fillText(sat.id, sp.x + 8, sp.y + 3);

          this.screenTargets.push({
            kind: "sat",
            id: sat.id,
            x: sp.x,
            y: sp.y,
            data: { sat, cur, active: active || null },
            html: `<strong>${sat.id} · ${sat.name}</strong><br/>Alt: ${Math.round(cur.altKm)} km · Slew: ${sat.slew_rate_deg_per_s}°/s<br/>Lat/Lon: ${cur.lat.toFixed(1)}°, ${cur.lon.toFixed(1)}°${active ? `<br/><b style="color:#fbbf24">Capturing ${active.task_id}</b>` : ""}`,
          });
        }
      }
    }
  }

  window.MissionGlobe = MissionGlobe;
})();
