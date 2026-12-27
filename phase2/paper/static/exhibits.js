/* Five deterministic, offline mathematical exhibits for the interactive paper.
   All computations run locally in the browser; no exhibit is fitted to Phase 2 data. */
(function () {
  "use strict";

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };
  var charts = window.AtlasCharts;
  var reduceMotion = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };

  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function setText(el, text) { if (el) el.textContent = text; }
  function setHTML(el, html) { if (el) el.innerHTML = html; }
  function setRangeFill(input) {
    if (!input) return;
    var min = parseFloat(input.min), max = parseFloat(input.max), val = parseFloat(input.value);
    var pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    input.style.setProperty("--fill", pct.toFixed(2) + "%");
  }
  function bindRangeFills(inputs) {
    inputs.forEach(function (inp) {
      setRangeFill(inp);
      inp.addEventListener("input", function () { setRangeFill(inp); });
    });
  }
  function fmtInt(n) { return Math.round(n).toLocaleString("en-US"); }
  function fmtFlops(n) {
    if (!isFinite(n)) return "—";
    var a = Math.abs(n);
    if (a >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (a >= 1e6) {
      var v = n / 1e6;
      return v.toFixed(v >= 10 ? 2 : 3) + "M";
    }
    if (a >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(Math.round(n));
  }
  function fmtPct(x, d) { return (100 * x).toFixed(d === undefined ? 1 : d) + "%"; }
  function fmtNum(x, d) {
    if (x === null || x === undefined || !isFinite(x)) return "—";
    var ax = Math.abs(x);
    if (ax !== 0 && (ax < 0.001 || ax >= 100000)) return x.toExponential(2);
    return x.toFixed(d === undefined ? 4 : d).replace(/\.?0+$/, function (m) { return m.indexOf(".") === 0 ? "" : m; });
  }
  function signed(x) { return x > 0 ? "+" + x : x < 0 ? "−" + Math.abs(x) : "0"; }
  function sweet(n) { return (Math.abs(n) < 5e-13 ? 0 : n); }

  /* ======================================================================
     EXHIBIT 1 — Unrolling and compute calculator
     ====================================================================== */
  function initUnroll() {
    var root = $("#exhibit-unroll");
    if (!root) return;
    var inputs = {};
    $$("[data-unroll]", root).forEach(function (inp) { inputs[inp.getAttribute("data-unroll")] = inp; });
    var out = {};
    $$("[data-unroll-out]", root).forEach(function (o) { out[o.getAttribute("data-unroll-out")] = o; });
    var paramsEl = $("#unroll-params-chart");
    var flopsEl = $("#unroll-flops-chart");
    var warnEl = $("#unroll-warning");
    var last = null;

    var PRESETS = {
      geometry: { R: 8, d_model: 64, n_heads: 4, d_ff: 128, vocab: 131, smax: 24, P: 14, G: 3, T: 4 },
      coloring: { R: 8, d_model: 64, n_heads: 4, d_ff: 128, vocab: 29, smax: 96, P: 17, G: 6, T: 16 }
    };
    var DEFAULTS = PRESETS.geometry;

    function val(name) { return parseFloat(inputs[name].value); }
    function setVal(name, v) { inputs[name].value = v; setRangeFill(inputs[name]); }

    function normalizeHeads() {
      var d = val("d_model");
      var h = Math.round(val("n_heads"));
      var allowed = [8, 4, 2, 1].filter(function (x) { return d % x === 0; });
      var snapped = allowed.find(function (x) { return x <= h; }) || 1;
      if (snapped !== h) setVal("n_heads", snapped);
      return snapped;
    }

    function blockParams(d, ff) {
      return 4 * d * d + 2 * d * ff + 9 * d + ff;
    }
    function baseParams(V, Smax, d) {
      return d * (2 * V + Smax + 2); // token emb + pos emb + final LN (2d) + untied head
    }
    function findStdP(target, V, Smax) {
      var best = null;
      [48, 56, 64, 72, 80, 96].forEach(function (dm) {
        if (dm % 4 !== 0) return;
        for (var ff = 64; ff <= 384; ff += 16) {
          if (ff < dm) continue;
          var p = baseParams(V, Smax, dm) + blockParams(dm, ff);
          var diff = Math.abs(p - target);
          if (!best || diff < best.diff || (diff === best.diff && p < best.params)) {
            best = { d: dm, ff: ff, params: p, diff: diff };
          }
        }
      });
      return best;
    }

    function compute() {
      var R = Math.round(val("R"));
      var d = val("d_model");
      var heads = normalizeHeads();
      var ff = val("d_ff");
      var V = Math.round(val("vocab"));
      var Smax = Math.round(val("smax"));
      var P = Math.round(val("P"));
      var G = Math.round(val("G"));
      var T = Math.round(val("T"));

      var base = baseParams(V, Smax, d);
      var B = blockParams(d, ff);
      var looped = base + B + R * d;
      var stdc = base + R * B;
      var stdp = findStdP(looped, V, Smax);
      var stdpPct = (stdp.diff / looped) * 100;

      function fwd(S, L, dm, dff) {
        return L * (8 * S * dm * dm + 4 * S * S * dm + 4 * S * dm * dff) + 2 * S * dm * V;
      }
      function inc(S, L, dm, dff) {
        // One new token attends to a KV cache of total length S (optimistic: no cache overhead).
        return L * (8 * dm * dm + 4 * S * dm + 4 * dm * dff) + 2 * dm * V;
      }
      function directCost(L, dm, dff) {
        var nc = 0;
        for (var i = 0; i < G; i++) nc += fwd(P + i, L, dm, dff);
        var kv = fwd(P, L, dm, dff);
        for (var j = 1; j < G; j++) kv += inc(P + j, L, dm, dff);
        return { nc: nc, kv: kv };
      }
      function cotCost(L, dm, dff) {
        var nc = 0, kv = fwd(P, L, dm, dff), i, j;
        for (i = 0; i < T; i++) nc += fwd(P + i, L, dm, dff);
        for (j = 0; j < G; j++) nc += fwd(P + T + 1 + j, L, dm, dff);
        for (i = 1; i < T; i++) kv += inc(P + i, L, dm, dff);
        for (j = 1; j <= G; j++) kv += inc(P + T + j, L, dm, dff);
        return { nc: nc, kv: kv };
      }

      var cLooped = directCost(R, d, ff);
      var cStdc = directCost(R, d, ff);
      var cStdp = directCost(1, stdp.d, stdp.ff);
      var cCot = cotCost(R, d, ff);

      var warnings = [];
      if (P + G > Smax) warnings.push("Direct decoding needs " + (P + G) + " positions (P + G), exceeding S_max = " + Smax + ".");
      if (P + T + 1 + G > Smax) warnings.push("CoT decoding needs " + (P + T + 1 + G) + " positions (P + T + marker + G), exceeding S_max = " + Smax + ".");

      return {
        R: R, d: d, heads: heads, ff: ff, V: V, Smax: Smax, P: P, G: G, T: T,
        base: base, B: B, looped: looped, stdc: stdc, stdp: stdp, stdpPct: stdpPct,
        costs: { looped: cLooped, stdc: cStdc, stdp: cStdp, cot: cCot },
        warnings: warnings
      };
    }

    function drawParams() {
      if (!last) return;
      var c = charts.palette();
      var labels = ["Looped-R", "Std_c-R", "Std_p"];
      var vals = [last.looped, last.stdc, last.stdp.params];
      var cols = [c.looped, c.std_c, c.std_p];
      var cats = labels.slice().reverse();
      var v = vals.slice().reverse();
      var col = cols.slice().reverse();
      var text = v.map(function (x) { return fmtInt(x); });
      var data = [{
        type: "bar",
        orientation: "h",
        x: v,
        y: cats,
        marker: { color: col, line: { color: c.card, width: 1 } },
        text: text,
        textposition: "outside",
        cliponaxis: false,
        textfont: { family: charts.SANS, size: 11.5, color: c.ink2 },
        customdata: v.map(function (x, i) { return [fmtInt(x), (x / vals[0] * 100).toFixed(1) + "% of Looped-R"]; }),
        hovertemplate: "<b>%{y}</b><br>%{customdata[0]} parameters<br>%{customdata[1]}<extra></extra>"
      }];
      var xmax = Math.max.apply(null, vals);
      var layout = {
        height: 270,
        margin: { l: 78, r: 86, t: 6, b: 38 },
        bargap: 0.42,
        showlegend: false,
        xaxis: {
          title: { text: "Parameter count", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [0, xmax * 1.28],
          gridcolor: c.grid,
          zerolinecolor: "rgba(0,0,0,0)",
          linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted },
          tickformat: "~s",
          automargin: true
        },
        yaxis: {
          type: "category",
          gridcolor: "rgba(0,0,0,0)",
          linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 11.5, color: c.ink2 },
          automargin: true
        },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: charts.SANS, size: 12, color: c.ink } }
      };
      charts.drawThemed(paramsEl, data, layout);
    }

    function drawFlops() {
      if (!last) return;
      var c = charts.palette();
      var cats = ["Looped-R", "Std_c-R", "Std_p", "CoT"];
      var roles = ["looped", "std_c", "std_p", "cot"];
      var solid = roles.map(function (r) { return c[r]; });
      var faded = roles.map(function (r) { return charts.withAlpha(c[r], 0.34); });
      var nc = [last.costs.looped.nc, last.costs.stdc.nc, last.costs.stdp.nc, last.costs.cot.nc];
      var kv = [last.costs.looped.kv, last.costs.stdc.kv, last.costs.stdp.kv, last.costs.cot.kv];
      var data = [
        {
          type: "bar", x: cats, y: nc, name: "No KV cache",
          marker: { color: solid, line: { color: c.card, width: 1 } },
          text: nc.map(fmtFlops), textposition: "outside", cliponaxis: false,
          textfont: { family: charts.SANS, size: 10.5, color: c.ink2 },
          customdata: nc.map(function (x) { return [fmtInt(x), fmtFlops(x)]; }),
          hovertemplate: "<b>%{x} · no KV cache</b><br>%{customdata[0]} FLOPs (%{customdata[1]})<extra></extra>"
        },
        {
          type: "bar", x: cats, y: kv, name: "Optimistic KV cache",
          marker: { color: faded, line: { color: solid, width: 1.2 } },
          text: kv.map(fmtFlops), textposition: "outside", cliponaxis: false,
          textfont: { family: charts.SANS, size: 10.5, color: c.muted },
          customdata: kv.map(function (x) { return [fmtInt(x), fmtFlops(x)]; }),
          hovertemplate: "<b>%{x} · optimistic KV cache</b><br>%{customdata[0]} FLOPs (%{customdata[1]})<extra></extra>"
        }
      ];
      var layout = {
        height: 280,
        margin: { l: 64, r: 20, t: 8, b: 78 },
        barmode: "group",
        bargap: 0.30,
        bargroupgap: 0.08,
        legend: { orientation: "h", x: 0, y: -0.23, xanchor: "left", yanchor: "top", font: { family: charts.SANS, size: 10.5, color: c.ink2 }, bgcolor: "rgba(0,0,0,0)" },
        xaxis: {
          type: "category", gridcolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 11.5, color: c.ink2 }, automargin: true
        },
        yaxis: {
          title: { text: "Analytic inference FLOPs", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [0, Math.max.apply(null, nc.concat(kv)) * 1.24],
          gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, tickformat: "~s", automargin: true
        },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: charts.SANS, size: 12, color: c.ink } }
      };
      charts.drawThemed(flopsEl, data, layout);
    }

    function render() {
      var r = compute();
      last = r;
      var outputs = { R: String(r.R), d_model: String(r.d), n_heads: String(r.heads), d_ff: String(r.ff), vocab: String(r.V), smax: String(r.Smax), P: String(r.P), G: String(r.G), T: String(r.T) };
      Object.keys(outputs).forEach(function (k) { setText(out[k], outputs[k]); });

      setText($("#unroll-stat-loop-params"), fmtInt(r.looped));
      setText($("#unroll-stat-stdc-params"), fmtInt(r.stdc));
      setText($("#unroll-stat-stdp"), fmtInt(r.stdp.params));
      setText($("#unroll-stdp-diff"), "d=" + r.stdp.d + ", d_ff=" + r.stdp.ff + " · " + (r.stdp.params >= r.looped ? "+" : "−") + r.stdpPct.toFixed(2) + "% vs Looped-R");
      setText($("#unroll-stat-cot"), fmtFlops(r.costs.cot.nc));

      setHTML($("#unroll-formula-looped"),
        '<span class="fl-eq">base + B + R·d = ' + fmtInt(r.base) + ' + ' + fmtInt(r.B) + ' + ' + r.R + '·' + r.d + ' = ' + fmtInt(r.looped) + '</span>');
      setHTML($("#unroll-formula-stdc"),
        '<span class="fl-eq">base + R·B = ' + fmtInt(r.base) + ' + ' + r.R + '·' + fmtInt(r.B) + ' = ' + fmtInt(r.stdc) + '</span>');
      setHTML($("#unroll-formula-stdp"),
        '<span class="fl-eq">d′=' + r.stdp.d + ', d_ff′=' + r.stdp.ff + ' → ' + fmtInt(r.stdp.params) + ' (' + (r.stdp.params >= r.looped ? "+" : "−") + r.stdpPct.toFixed(2) + '% vs Looped-R)</span>');
      setHTML($("#unroll-formula-cot"),
        '<span class="fl-eq">R=' + r.R + ' untied layers · T=' + r.T + ' trace + forced marker + G=' + r.G + ' answer tokens · no-cache ' + fmtFlops(r.costs.cot.nc) + ' / KV ' + fmtFlops(r.costs.cot.kv) + '</span>');

      if (warnEl) {
        if (r.warnings.length) {
          warnEl.classList.add("is-visible");
          warnEl.textContent = r.warnings.join(" ");
        } else {
          warnEl.classList.remove("is-visible");
          warnEl.textContent = "";
        }
      }

      var rows = [
        ["Looped-R (shared block × R)", fmtInt(r.looped), fmtInt(r.costs.looped.nc), fmtFlops(r.costs.looped.nc), fmtFlops(r.costs.looped.kv), (100 * (1 - r.costs.looped.kv / r.costs.looped.nc)).toFixed(1) + "%"],
        ["Std_c-R (R untied blocks)", fmtInt(r.stdc), fmtInt(r.costs.stdc.nc), fmtFlops(r.costs.stdc.nc), fmtFlops(r.costs.stdc.kv), (100 * (1 - r.costs.stdc.kv / r.costs.stdc.nc)).toFixed(1) + "%"],
        ["Std_p (single wide block, d′=" + r.stdp.d + ", d_ff′=" + r.stdp.ff + ")", fmtInt(r.stdp.params), fmtInt(r.costs.stdp.nc), fmtFlops(r.costs.stdp.nc), fmtFlops(r.costs.stdp.kv), (100 * (1 - r.costs.stdp.kv / r.costs.stdp.nc)).toFixed(1) + "%"],
        ["CoT (untied R-layer base + forced marker + T trace tokens)", fmtInt(r.stdc), fmtInt(r.costs.cot.nc), fmtFlops(r.costs.cot.nc), fmtFlops(r.costs.cot.kv), (100 * (1 - r.costs.cot.kv / r.costs.cot.nc)).toFixed(1) + "%"]
      ];
      setHTML($("#unroll-table-body"), rows.map(function (row) {
        return "<tr>" + row.map(function (cell, i) { return "<td" + (i === 0 ? ' class="left"' : "") + ">" + cell + "</td>"; }).join("") + "</tr>";
      }).join(""));

      drawParams();
      drawFlops();
    }

    Object.keys(inputs).forEach(function (name) {
      var inp = inputs[name];
      setRangeFill(inp);
      inp.addEventListener("input", function () {
        if (name === "n_heads" || name === "d_model") normalizeHeads();
        Object.keys(inputs).forEach(function (k) { setRangeFill(inputs[k]); });
        render();
      });
    });

    $$("[data-unroll-preset]", root).forEach(function (btn) {
      btn.addEventListener("click", function () {
        var preset = PRESETS[btn.getAttribute("data-unroll-preset")];
        Object.keys(preset).forEach(function (k) { setVal(k, preset[k]); });
        normalizeHeads();
        Object.keys(inputs).forEach(function (k) { setRangeFill(inputs[k]); });
        render();
      });
    });

    charts.register("ex1-params", drawParams);
    charts.register("ex1-flops", drawFlops);
    render();
  }

  /* ======================================================================
     EXHIBIT 2 — D4 geometry explorer
     ====================================================================== */
  function initD4() {
    var root = $("#exhibit-d4");
    if (!root) return;

    // Matrices act on centred grid coordinates (x = row - 2, y = col - 2).
    // Order matches Phase 1 src/tasks_geometry.py D4_MATS exactly.
    var MATS = [
      [[1, 0], [0, 1]],
      [[0, -1], [1, 0]],
      [[-1, 0], [0, -1]],
      [[0, 1], [-1, 0]],
      [[1, 0], [0, -1]],
      [[-1, 0], [0, 1]],
      [[0, 1], [1, 0]],
      [[0, -1], [-1, 0]]
    ];
    var SHORT = ["I", "R90", "R180", "R270", "F↔", "F↕", "F╲", "F╱"];
    var LONG = [
      "Identity", "Rotate 90°", "Rotate 180°", "Rotate 270°",
      "Reflect ↔ (left–right)", "Reflect ↕ (up–down)",
      "Reflect ╲ (main diagonal)", "Reflect ╱ (anti-diagonal)"
    ];
    var PRESETS = {
      triangle: {
        label: "Wing triangle",
        A: [[1, 1], [1, 3], [3, 2]],
        C: [[2, 1], [1, 2], [3, 3]]
      },
      corner: {
        label: "Skewed corner",
        A: [[1, 1], [1, 2], [3, 1]],
        C: [[3, 3], [2, 3], [2, 1]]
      }
    };

    function matKey(m) { return m[0][0] + "," + m[0][1] + "," + m[1][0] + "," + m[1][1]; }
    function matMul(a, b) {
      return [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]]
      ];
    }
    var INDEX = {};
    MATS.forEach(function (m, i) { INDEX[matKey(m)] = i; });
    function compose(g, h) { return INDEX[matKey(matMul(MATS[g], MATS[h]))]; }

    function linPoint(p, g) {
      var x = p[0] - 2, y = p[1] - 2, M = MATS[g];
      return [M[0][0] * x + M[0][1] * y + 2, M[1][0] * x + M[1][1] * y + 2];
    }
    function fullPoint(p, g, dr, dc) {
      var q = linPoint(p, g);
      return [q[0] + dr, q[1] + dc];
    }
    function pointAt(p, g, dr, dc, stage) {
      var q = linPoint(p, g);
      if (stage <= 1) {
        var t = clamp(stage, 0, 1);
        return [lerp(p[0], q[0], t), lerp(p[1], q[1], t)];
      }
      var t2 = clamp(stage - 1, 0, 1);
      return [lerp(q[0], q[0] + dr, t2), lerp(q[1], q[1] + dc, t2)];
    }

    var state = { preset: "triangle", d4: 1, dr: 1, dc: -1, stage: 2, playing: false };
    var animId = null;
    var panelsHost = $("#d4-panels");
    var cayleyHost = $("#d4-cayley");
    var stageChip = $("#d4-stage-chip");
    var stepBtn = $("#d4-step");
    var playBtn = $("#d4-play");
    var panelEls = {};

    // Static SVG shell for each panel.
    function gridMarkup() {
      var s = "";
      // subtle 5x5 board
      for (var r = 0; r < 5; r++) {
        for (var c = 0; c < 5; c++) {
          s += '<rect class="d4-cell" x="' + (10 + c * 40) + '" y="' + (10 + r * 40) + '" width="40" height="40"></rect>';
        }
      }
      s += '<rect class="d4-board-frame" x="10" y="10" width="200" height="200"></rect>';
      for (var i = 0; i <= 5; i++) {
        s += '<line class="d4-grid-line" x1="' + (10 + i * 40) + '" y1="10" x2="' + (10 + i * 40) + '" y2="210"></line>';
        s += '<line class="d4-grid-line" x1="10" y1="' + (10 + i * 40) + '" x2="210" y2="' + (10 + i * 40) + '"></line>';
      }
      for (var k = 0; k < 3; k++) {
        s += '<g class="d4-point d4-c' + k + '"><title>Colour ' + k + '</title><circle r="11.5"></circle><text class="d4-point-text" text-anchor="middle" dominant-baseline="central">' + k + '</text></g>';
      }
      return s;
    }

    function buildPanels() {
      var defs = [
        { id: "A", letter: "A", role: "given panel", cls: "" },
        { id: "B", letter: "B", role: "target: B = g(A)", cls: " is-target" },
        { id: "C", letter: "C", role: "query panel", cls: " is-query" },
        { id: "D", letter: "D", role: "answer: D = g(C)", cls: " is-target" }
      ];
      panelsHost.innerHTML = "";
      defs.forEach(function (d) {
        var fig = document.createElement("figure");
        fig.className = "grid-panel" + d.cls;
        fig.setAttribute("data-panel", d.id);
        fig.innerHTML =
          '<figcaption class="grid-panel-head"><span class="gp-letter">' + d.letter + '</span><span class="gp-role">' + d.role + '</span></figcaption>' +
          '<div class="gp-svg"><svg viewBox="0 0 220 220" role="img" aria-label="Panel ' + d.letter + '"></svg></div>' +
          '<div class="gp-foot"><span>' + (d.id === "B" ? "g(A)" : d.id === "D" ? "g(C)" : d.id === "A" ? "source" : "query") + '</span><span class="gp-stage">complete</span></div>';
        panelsHost.appendChild(fig);
        var svg = $("svg", fig);
        svg.innerHTML = gridMarkup();
        panelEls[d.id] = {
          fig: fig,
          svg: svg,
          points: $$(".d4-point", svg),
          stage: $(".gp-stage", fig)
        };
      });
    }

    function placePoints(panelId, coords, labels) {
      var pe = panelEls[panelId];
      if (!pe) return;
      pe.points.forEach(function (g, i) {
        var r = coords[i][0], c = coords[i][1];
        var cx = 10 + (c + 0.5) * 40;
        var cy = 10 + (r + 0.5) * 40;
        g.setAttribute("transform", "translate(" + cx.toFixed(2) + " " + cy.toFixed(2) + ")");
        var title = $("title", g);
        if (title) title.textContent = labels ? labels[i] : ("Colour " + i);
      });
      pe.svg.setAttribute("aria-label", labels ? (panelId + ": " + labels.join("; ")) : ("Panel " + panelId));
    }

    function buildCayley() {
      var html = '<table class="cayley" aria-label="Cayley table of the dihedral group D4; rows are g, columns are h, cells are g composed with h">';
      html += '<thead><tr><th class="corner" scope="col">g ∘ h</th>';
      for (var h = 0; h < 8; h++) html += '<th scope="col" title="' + LONG[h] + '">' + SHORT[h] + '</th>';
      html += "</tr></thead><tbody>";
      for (var g = 0; g < 8; g++) {
        html += '<tr data-row-g="' + g + '"><th scope="row" class="row-head" title="' + LONG[g] + '">' + SHORT[g] + "</th>";
        for (var c = 0; c < 8; c++) {
          var res = compose(g, c);
          html += '<td data-g="' + g + '" data-h="' + c + '" data-res="' + res + '">' +
            '<button type="button" class="cayley-cell" data-g="' + g + '" data-h="' + c + '" data-res="' + res + '" aria-label="Compose ' + LONG[g] + ' after ' + LONG[c] + ' equals ' + LONG[res] + '">' + SHORT[res] + '</button></td>';
        }
        html += "</tr>";
      }
      html += "</tbody></table>";
      cayleyHost.innerHTML = html;

      $$(".cayley-cell", cayleyHost).forEach(function (btn) {
        var g = parseInt(btn.getAttribute("data-g"), 10);
        var h = parseInt(btn.getAttribute("data-h"), 10);
        btn.addEventListener("mouseenter", function () { highlightCayley(g, h); });
        btn.addEventListener("focus", function () { highlightCayley(g, h); });
        btn.addEventListener("mouseleave", function () { highlightCayley(state.d4, 0); });
        btn.addEventListener("blur", function () { highlightCayley(state.d4, 0); });
        btn.addEventListener("click", function () {
          stopD4Animation();
          state.d4 = compose(g, h);
          state.stage = 2;
          renderD4();
          // Keep the clicked operands highlighted briefly so the readout explains the composition.
          highlightCayley(g, h);
        });
      });
    }

    function highlightCayley(rowG, colH) {
      if (!cayleyHost) return;
      $$(".cayley tr", cayleyHost).forEach(function (tr) {
        tr.classList.toggle("row-hi", parseInt(tr.getAttribute("data-row-g"), 10) === rowG);
      });
      $$(".cayley td", cayleyHost).forEach(function (td) {
        td.classList.toggle("col-hi", parseInt(td.getAttribute("data-h"), 10) === colH);
        td.classList.toggle("is-selected", parseInt(td.getAttribute("data-g"), 10) === rowG && parseInt(td.getAttribute("data-h"), 10) === colH);
      });
      var res = compose(rowG, colH);
      var readout = $("#d4-compose-readout");
      if (readout) {
        readout.innerHTML = "<strong>" + SHORT[rowG] + " ∘ " + SHORT[colH] + " = " + SHORT[res] + "</strong> · " + LONG[rowG] + " after " + LONG[colH] + ". Click any cell to set g ← g ∘ h.";
      }
    }

    function stageText(stage) {
      if (stage >= 1.999) return "complete";
      if (Math.abs(stage - 1) < 0.001) return "linear part M";
      if (stage <= 0.001) return "original";
      return stage < 1 ? "applying M…" : "applying translation…";
    }

    function renderD4() {
      var preset = PRESETS[state.preset];
      var g = state.d4, dr = state.dr, dc = state.dc, stage = state.stage;
      var isFinal = stage >= 1.999;

      var A = preset.A, C = preset.C;
      var Bcoords = A.map(function (p) { return pointAt(p, g, dr, dc, stage); });
      var Dcoords = C.map(function (p) { return pointAt(p, g, dr, dc, stage); });
      var fullB = A.map(function (p) { return fullPoint(p, g, dr, dc); });
      var fullD = C.map(function (p) { return fullPoint(p, g, dr, dc); });

      function cellLabel(prefix, arr, i, final) {
        if (final) return "colour " + i + " at cell (" + arr[i][0] + "," + arr[i][1] + ")";
        return prefix + " colour " + i;
      }
      placePoints("A", A, A.map(function (p, i) { return "colour " + i + " at cell (" + p[0] + "," + p[1] + ")"; }));
      placePoints("C", C, C.map(function (p, i) { return "colour " + i + " at cell (" + p[0] + "," + p[1] + ")"; }));
      placePoints("B", Bcoords, A.map(function (p, i) { return cellLabel("B", fullB, i, isFinal); }));
      placePoints("D", Dcoords, C.map(function (p, i) { return cellLabel("D", fullD, i, isFinal); }));
      ["A", "B", "C", "D"].forEach(function (id) {
        var label = id === "A" || id === "C" ? "given" : stageText(stage);
        setText(panelEls[id].stage, label);
      });

      setText(stageChip, stageText(stage));

      var tLabel = "t(" + signed(dr) + ", " + signed(dc) + ")";
      setHTML($("#d4-g-formula"),
        '<span class="fl-eq">g = ' + tLabel + ' ∘ ' + SHORT[g] + ' &nbsp;·&nbsp; 5×5 grid, 0-based (row, col) cells</span>');
      var bTxt = fullB.map(function (p, i) { return '<span class="pt-key"><span class="pt-swatch" style="background:var(--d4-c' + i + ')">' + i + '</span>(' + p[0] + ',' + p[1] + ')</span>'; }).join("");
      var dTxt = fullD.map(function (p, i) { return '<span class="pt-key"><span class="pt-swatch" style="background:var(--d4-c' + i + ')">' + i + '</span>(' + p[0] + ',' + p[1] + ')</span>'; }).join("");
      setHTML($("#d4-cells-readout"),
        '<div class="d4-readout-row"><span class="d4-readout-label">B = g(A)</span><span class="d4-legend">' + bTxt + '</span></div>' +
        '<div class="d4-readout-row"><span class="d4-readout-label">D = g(C)</span><span class="d4-legend">' + dTxt + '</span></div>');
      $$('input[name="d4-element"]', root).forEach(function (r) {
        r.checked = parseInt(r.value, 10) === g;
      });
      highlightCayley(g, 0);
    }

    function stopD4Animation() {
      if (animId !== null) {
        cancelAnimationFrame(animId);
        animId = null;
      }
      state.playing = false;
      if (playBtn) {
        playBtn.disabled = false;
        playBtn.textContent = "Play A→B";
      }
      if (stepBtn) stepBtn.disabled = false;
    }

    function playD4() {
      stopD4Animation();
      if (reduceMotion.matches) {
        state.stage = 2;
        renderD4();
        return;
      }
      state.playing = true;
      state.stage = 0;
      if (playBtn) { playBtn.disabled = true; playBtn.textContent = "Playing…"; }
      if (stepBtn) stepBtn.disabled = true;
      renderD4();
      var t0 = performance.now();
      var duration = 1500;
      function ease(x) { return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; }
      function frame(now) {
        var t = clamp((now - t0) / duration, 0, 1);
        if (t < 0.5) state.stage = ease(t / 0.5);
        else state.stage = 1 + ease((t - 0.5) / 0.5);
        renderD4();
        if (t < 1) {
          animId = requestAnimationFrame(frame);
        } else {
          animId = null;
          state.playing = false;
          state.stage = 2;
          if (playBtn) { playBtn.disabled = false; playBtn.textContent = "Play A→B"; }
          if (stepBtn) stepBtn.disabled = false;
          renderD4();
        }
      }
      animId = requestAnimationFrame(frame);
    }

    // Controls
    var presetSel = $("#d4-preset");
    presetSel.addEventListener("change", function () {
      stopD4Animation();
      state.preset = presetSel.value;
      state.stage = 2;
      renderD4();
    });
    $$('input[name="d4-element"]', root).forEach(function (radio) {
      radio.addEventListener("change", function () {
        if (!radio.checked) return;
        stopD4Animation();
        state.d4 = parseInt(radio.value, 10);
        state.stage = 2;
        renderD4();
      });
    });
    var drInput = $("#d4-dr"), dcInput = $("#d4-dc");
    function onTranslate() {
      stopD4Animation();
      state.dr = parseInt(drInput.value, 10);
      state.dc = parseInt(dcInput.value, 10);
      state.stage = 2;
      setText($("#d4-dr-out"), signed(state.dr));
      setText($("#d4-dc-out"), signed(state.dc));
      setRangeFill(drInput);
      setRangeFill(dcInput);
      renderD4();
    }
    drInput.addEventListener("input", onTranslate);
    dcInput.addEventListener("input", onTranslate);
    stepBtn.addEventListener("click", function () {
      stopD4Animation();
      if (state.stage >= 1.999) state.stage = 0;
      else state.stage = Math.min(2, Math.floor(state.stage + 1e-6) + 1);
      renderD4();
    });
    playBtn.addEventListener("click", playD4);

    buildPanels();
    buildCayley();
    bindRangeFills([drInput, dcInput]);
    setText($("#d4-dr-out"), signed(state.dr));
    setText($("#d4-dc-out"), signed(state.dc));
    renderD4();
  }

  /* ======================================================================
     EXHIBIT 3 — Finite-function / pointer-chasing lab
     ====================================================================== */
  function initPointer() {
    var root = $("#exhibit-pointer");
    if (!root) return;
    var M = 6;
    var state = { f: [1, 2, 0, 1, 5, 4], perm: false, s: 3, k: 5, reveal: 5 };
    var timer = null;

    var graphEl = $("#pf-graph");
    var orbitEl = $("#pf-orbit-chips");
    var startPicker = $("#pf-start-picker");
    var editorHost = $("#pf-editor");
    var kInput = $("#pf-k");
    var kOut = $("#pf-k-out");
    var permInput = $("#pf-perm");
    var playBtn = $("#pf-play");
    var stepBtn = $("#pf-step");

    var NODES = [];
    for (var i = 0; i < M; i++) {
      var ang = -Math.PI / 2 + (i * 2 * Math.PI) / M;
      NODES.push({ x: 210 + 128 * Math.cos(ang), y: 195 + 128 * Math.sin(ang) });
    }

    function orbitTo(f, s, k) {
      var arr = [s];
      for (var t = 0; t < k; t++) arr.push(f[arr[arr.length - 1]]);
      return arr;
    }

    function orbitDecomp(f, s) {
      var seen = new Map();
      var seq = [];
      var x = s;
      while (!seen.has(x)) {
        seen.set(x, seq.length);
        seq.push(x);
        x = f[x];
      }
      var mu = seen.get(x);
      var lam = seq.length - mu;
      return { seq: seq, mu: mu, lam: lam, cycle: seq.slice(mu) };
    }

    function globalCycles(f) {
      var visited = new Array(M).fill(false);
      var cycles = [];
      for (var i = 0; i < M; i++) {
        if (visited[i]) continue;
        var path = [], pos = new Map(), cur = i;
        while (!visited[cur] && !pos.has(cur)) {
          pos.set(cur, path.length);
          path.push(cur);
          cur = f[cur];
        }
        if (pos.has(cur)) cycles.push(path.slice(pos.get(cur)));
        // mark all nodes on this walk as visited (nodes before cycle never cycle)
        path.forEach(function (n) { visited[n] = true; });
      }
      return cycles;
    }

    function makePermutation(f) {
      var used = new Set();
      var out = f.slice();
      for (var i = 0; i < M; i++) {
        if (used.has(out[i])) out[i] = -1;
        else used.add(out[i]);
      }
      var free = [];
      for (var t = 0; t < M; t++) if (!used.has(t)) free.push(t);
      for (var j = 0; j < M; j++) if (out[j] === -1) out[j] = free.shift();
      return out;
    }

    function stopPlayback() {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      if (playBtn) {
        playBtn.disabled = false;
        playBtn.textContent = "Play orbit";
      }
    }

    function edgePath(i, j) {
      var p1 = NODES[i], p2 = NODES[j];
      if (i === j) {
        return "M " + (p1.x - 12).toFixed(1) + " " + (p1.y - 20).toFixed(1) +
          " C " + (p1.x - 36).toFixed(1) + " " + (p1.y - 60).toFixed(1) + ", " +
          (p1.x + 36).toFixed(1) + " " + (p1.y - 60).toFixed(1) + ", " +
          (p1.x + 12).toFixed(1) + " " + (p1.y - 20).toFixed(1);
      }
      var dx = p2.x - p1.x, dy = p2.y - p1.y;
      var len = Math.hypot(dx, dy) || 1;
      var ux = dx / len, uy = dy / len;
      var sx = p1.x + ux * 25, sy = p1.y + uy * 25;
      var ex = p2.x - ux * 28, ey = p2.y - uy * 28;
      if (state.f[j] === i) {
        var bend = 17;
        var mx = (sx + ex) / 2 + (-uy) * bend;
        var my = (sy + ey) / 2 + ux * bend;
        return "M " + sx.toFixed(1) + " " + sy.toFixed(1) + " Q " + mx.toFixed(1) + " " + my.toFixed(1) + " " + ex.toFixed(1) + " " + ey.toFixed(1);
      }
      return "M " + sx.toFixed(1) + " " + sy.toFixed(1) + " L " + ex.toFixed(1) + " " + ey.toFixed(1);
    }

    function renderGraph(orbitK, orbitSet, currentEdge) {
      var visited = new Set(orbitK.slice(0, state.reveal + 1));
      var current = orbitK[state.reveal];
      var html = '<defs>' +
        '<marker id="pf-arrow-base" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z"></path></marker>' +
        '<marker id="pf-arrow-active" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z"></path></marker>' +
        '<marker id="pf-arrow-current" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z"></path></marker>' +
        '</defs>';
      // edges
      for (var i = 0; i < M; i++) {
        var j = state.f[i];
        var key = i + ">" + j;
        var cls = "pf-edge";
        if (orbitSet.has(key)) cls += " is-orbit";
        if (currentEdge === key) cls += " is-current";
        html += '<path class="' + cls + '" d="' + edgePath(i, j) + '"></path>';
      }
      // nodes
      for (var n = 0; n < M; n++) {
        var clsN = "pf-node";
        if (visited.has(n)) clsN += " is-visited";
        if (n === current) clsN += " is-current";
        html += '<g class="' + clsN + '" transform="translate(' + NODES[n].x.toFixed(1) + ' ' + NODES[n].y.toFixed(1) + ')">' +
          '<circle r="22"></circle><text>' + n + '</text></g>';
      }
      graphEl.innerHTML = html;
      graphEl.setAttribute("aria-label",
        "Functional graph on six nodes. " + Array.from({ length: M }, function (_, n) { return "f(" + n + ")=" + state.f[n]; }).join(", ") +
        ". Revealed orbit from " + state.s + ": " + orbitK.slice(0, state.reveal + 1).join(" → ") + ".");
    }

    function renderOrbitChips(orbitK, mu) {
      var html = "";
      for (var t = 0; t <= state.k; t++) {
        var pending = t > state.reveal;
        var cur = t === state.reveal;
        var cyclic = t >= mu;
        html += '<span class="pf-orbit-term' + (pending ? " is-pending" : "") + '">';
        html += '<span class="pf-orbit-chip' + (cur ? " is-current" : "") + (cyclic ? " is-cycle" : "") + '" title="x_' + t + ' = ' + orbitK[t] + '">' +
          '<span class="oc-t">x' + t + '</span><span class="oc-v">' + orbitK[t] + '</span></span>';
        if (t < state.k) html += '<span class="pf-orbit-arrow" aria-hidden="true">→</span>';
        html += "</span>";
      }
      orbitEl.innerHTML = html;
    }

    function renderStartPicker() {
      var html = "";
      for (var n = 0; n < M; n++) {
        html += '<button type="button" class="pf-chip-btn" data-start="' + n + '" aria-pressed="' + (n === state.s ? "true" : "false") + '" aria-label="Start at node ' + n + '">' + n + '</button>';
      }
      startPicker.innerHTML = html;
      $$("button", startPicker).forEach(function (btn) {
        btn.addEventListener("click", function () {
          stopPlayback();
          state.s = parseInt(btn.getAttribute("data-start"), 10);
          state.reveal = state.k;
          renderPointer();
        });
      });
    }

    function renderEditor(orbitSet) {
      // orbit edge targets are highlighted with a subtle teal underline on selected target cells
      var html = '<table class="pf-editor" aria-label="Edit the function by choosing f(i) for each node i"><thead><tr><th class="row-label" scope="col">map</th>';
      for (var j = 0; j < M; j++) html += '<th scope="col">→ ' + j + '</th>';
      html += "</tr></thead><tbody>";
      for (var i = 0; i < M; i++) {
        html += '<tr><th class="row-label" scope="row">f(' + i + ')</th>';
        for (var t = 0; t < M; t++) {
          var active = state.f[i] === t;
          var onOrbit = active && orbitSet.has(i + ">" + t);
          html += '<td><button type="button" class="pf-edit-cell' + (active ? " is-active" : "") + (onOrbit ? " is-orbit-target" : "") +
            '" data-edit-i="' + i + '" data-edit-j="' + t + '" aria-pressed="' + active + '" aria-label="Set f(' + i + ') equal to ' + t + '">' + t + '</button></td>';
        }
        html += "</tr>";
      }
      html += "</tbody></table>";
      editorHost.innerHTML = html;
      $$(".pf-edit-cell", editorHost).forEach(function (btn) {
        btn.addEventListener("click", function () {
          var i = parseInt(btn.getAttribute("data-edit-i"), 10);
          var j = parseInt(btn.getAttribute("data-edit-j"), 10);
          stopPlayback();
          if (state.perm) {
            var k = state.f.indexOf(j);
            if (k !== i) {
              var old = state.f[i];
              state.f[k] = old;
            }
          }
          state.f[i] = j;
          state.reveal = state.k;
          renderPointer();
          var again = editorHost.querySelector('[data-edit-i="' + i + '"][data-edit-j="' + j + '"]');
          if (again) again.focus();
        });
      });
    }

    function renderPointer() {
      if (kInput && parseInt(kInput.value, 10) !== state.k) kInput.value = state.k;
      setRangeFill(kInput);
      setText(kOut, "k = " + state.k);
      if (permInput) permInput.checked = state.perm;

      var orbitK = orbitTo(state.f, state.s, state.k);
      var orbitSet = new Set();
      for (var t = 0; t < state.reveal; t++) orbitSet.add(orbitK[t] + ">" + orbitK[t + 1]);
      var currentEdge = state.reveal > 0 ? orbitK[state.reveal - 1] + ">" + orbitK[state.reveal] : null;

      renderStartPicker();
      renderEditor(orbitSet);
      renderGraph(orbitK, orbitSet, currentEdge);
      var decomp = orbitDecomp(state.f, state.s);
      renderOrbitChips(orbitK, decomp.mu);

      var mu = decomp.mu, lam = decomp.lam, s = state.s, k = state.k, res = orbitK[k];
      setText($("#pf-result-expr"), "f^" + k + "(" + s + ") = " + res);
      setText($("#pf-result-note"), "k = " + k + (k < mu ? " < μ = " + mu + " (tail)" : " ≥ μ = " + mu + " (cycle)"));

      var subst;
      if (k < mu) {
        subst = "f^" + k + "(" + s + ") = x_" + k + " = " + res + "  (k < μ; still in the tail)";
      } else {
        var idx = mu + ((k - mu) % lam);
        subst = "f^" + k + "(" + s + ") = x_{" + mu + " + ((" + k + " − " + mu + ") mod " + lam + ")} = x_" + idx + " = " + res;
      }
      setText($("#pf-cf-math"), subst);

      setText($("#pf-mu"), String(mu));
      setText($("#pf-mu-sub"), mu === 0 ? "starts on a cycle" : mu + " transient step" + (mu === 1 ? "" : "s") + " before the cycle");
      setText($("#pf-lam"), String(lam));
      setText($("#pf-lam-sub"), "cycle: " + decomp.cycle.join(" → ") + " → " + decomp.cycle[0]);

      var cycles = globalCycles(state.f);
      var lengths = cycles.map(function (c) { return c.length; }).sort(function (a, b) { return b - a; });
      var cycleNodes = lengths.reduce(function (a, b) { return a + b; }, 0);
      if (state.perm) {
        setText($("#pf-cycle-k"), "Cycle type");
        setText($("#pf-cycle-v"), lengths.join(" + "));
        var notation = cycles.slice().sort(function (a, b) { return b.length - a.length || a[0] - b[0]; }).map(function (c) { return "(" + c.join(" ") + ")"; }).join("");
        setText($("#pf-cycle-sub"), notation);
      } else {
        setText($("#pf-cycle-k"), "Cycles in map");
        setText($("#pf-cycle-v"), lengths.length ? lengths.join(" + ") : "none");
        setText($("#pf-cycle-sub"), cycleNodes + " of " + M + " nodes lie on cycles; " + (M - cycleNodes) + " feed into them");
      }
    }

    function setTarget(i, j) {
      if (state.perm) {
        var k = state.f.indexOf(j);
        if (k !== i) state.f[k] = state.f[i];
      }
      state.f[i] = j;
      state.reveal = state.k;
      renderPointer();
    }

    // Controls
    kInput.addEventListener("input", function () {
      stopPlayback();
      state.k = parseInt(kInput.value, 10);
      state.reveal = state.k;
      renderPointer();
    });
    permInput.addEventListener("change", function () {
      stopPlayback();
      state.perm = permInput.checked;
      if (state.perm) state.f = makePermutation(state.f);
      state.reveal = state.k;
      renderPointer();
    });
    stepBtn.addEventListener("click", function () {
      stopPlayback();
      state.reveal = state.reveal >= state.k ? 0 : state.reveal + 1;
      renderPointer();
    });
    playBtn.addEventListener("click", function () {
      stopPlayback();
      if (state.k === 0) { state.reveal = 0; renderPointer(); return; }
      if (reduceMotion.matches) {
        state.reveal = state.k;
        renderPointer();
        return;
      }
      state.reveal = 0;
      renderPointer();
      playBtn.disabled = true;
      playBtn.textContent = "Playing…";
      timer = setInterval(function () {
        state.reveal += 1;
        if (state.reveal >= state.k) {
          state.reveal = state.k;
          stopPlayback();
        }
        renderPointer();
      }, 420);
    });
    $$("[data-pf-action]", root).forEach(function (btn) {
      btn.addEventListener("click", function () {
        var action = btn.getAttribute("data-pf-action");
        stopPlayback();
        if (action === "random-map") {
          state.perm = false;
          state.f = Array.from({ length: M }, function () { return Math.floor(Math.random() * M); });
        } else if (action === "random-perm") {
          state.perm = true;
          var arr = [0, 1, 2, 3, 4, 5];
          for (var q = arr.length - 1; q > 0; q--) {
            var r = Math.floor(Math.random() * (q + 1));
            var tmp = arr[q]; arr[q] = arr[r]; arr[r] = tmp;
          }
          state.f = arr;
        } else if (action === "reset") {
          state.perm = false;
          state.f = [1, 2, 0, 1, 5, 4];
          state.s = 3;
          state.k = 5;
        }
        state.reveal = state.k;
        renderPointer();
      });
    });

    bindRangeFills([kInput]);
    renderPointer();
  }

  /* ======================================================================
     EXHIBIT 4 — Contraction / fixed-point lab
     ====================================================================== */
  function initContraction() {
    var root = $("#exhibit-contraction");
    if (!root) return;
    var inputs = {
      a: $("#cf-a"), b: $("#cf-b"), x0: $("#cf-x0"), T: $("#cf-T")
    };
    var outs = {};
    $$("[data-cf-out]", root).forEach(function (o) { outs[o.getAttribute("data-cf-out")] = o; });
    var cobwebEl = $("#cf-cobweb");
    var errorEl = $("#cf-error");
    var statusEl = $("#cf-status");
    var warnEl = $("#cf-warning");
    var tableBody = $("#cf-table-body");
    var playBtn = $("#cf-play");
    var stepBtn = $("#cf-step");
    var showBtn = $("#cf-show");
    var timer = null;

    var PRESETS = {
      contractive: { a: 0.6, b: 0.8, x0: -1.5, T: 10 },
      slow: { a: 0.95, b: 0.2, x0: 0.0, T: 16 },
      expansive: { a: 1.05, b: 0.4, x0: 0.5, T: 12 }
    };
    var state = { reveal: 10 };

    function val(name) { return parseFloat(inputs[name].value); }
    function setVal(name, v) { inputs[name].value = v; setRangeFill(inputs[name]); }

    function compute() {
      var a = val("a"), b = val("b"), x0 = val("x0"), T = Math.round(val("T"));
      var absA = Math.abs(a);
      var xs = [x0];
      for (var t = 1; t <= T; t++) xs.push(a * xs[t - 1] + b);

      var aEq1 = Math.abs(a - 1) < 1e-9;
      var hasUnique = !aEq1; // a != 1 -> unique finite fixed point x* = b/(1-a)
      var xstar = hasUnique ? b / (1 - a) : null;
      var everyPointFixed = aEq1 && Math.abs(b) < 1e-9 && Math.abs(a - 1) < 1e-9;
      var contraction = absA < 1 - 1e-9;
      var slow = contraction && absA >= 0.95 - 1e-9;
      var neutralUnit = Math.abs(absA - 1) < 1e-9;
      var expansive = absA > 1 + 1e-9;

      var errs = hasUnique ? xs.map(function (x) { return Math.abs(x - xstar); }) : null;
      var bounds = null;
      if (contraction && T >= 1) {
        var x1 = xs[1];
        var c0 = Math.abs(x1 - x0) / (1 - absA);
        bounds = [];
        for (var u = 0; u <= T; u++) bounds.push(Math.pow(absA, u) * c0);
      }

      var statusText, statusClass, warningText = "", warnClass = "";
      if (contraction) {
        if (slow) {
          statusText = "Slow contraction · 0.95 ≤ |a| < 1"; statusClass = "is-slow";
          warningText = "Slow contraction: L = " + absA.toFixed(2) + " is close to 1. The fixed point is still unique and attracting, but error shrinks only like L^t; the bound needs many iterations to become small.";
          warnClass = "";
        } else {
          statusText = "Contraction · |a| < 0.95"; statusClass = "";
        }
      } else if (neutralUnit) {
        if (everyPointFixed) {
          statusText = "Neutral · f(x) = x (every point fixed)"; statusClass = "is-neutral";
          warningText = "|a| = 1, b = 0: f is the identity. There is no unique fixed point or contraction bound; every x is fixed.";
        } else if (aEq1) {
          statusText = "No fixed point · translation"; statusClass = "is-danger";
          warningText = "|a| = 1 with b ≠ 0: f(x) = x + b has no fixed point. Iterates drift linearly and no fixed-point error bound exists.";
          warnClass = "danger";
        } else {
          statusText = "Not a contraction · |a| = 1 (oscillatory)"; statusClass = "is-slow";
          warningText = "|a| = 1 with a < 0: the unique fixed point exists, but iterates alternate around it without converging. The contraction bound requires |a| < 1.";
          warnClass = "";
        }
      } else if (expansive) {
        statusText = "Not a contraction · |a| > 1 (repelling)"; statusClass = "is-danger";
        warningText = "Not a contraction: |a| = " + absA.toFixed(2) + " > 1. The fixed point x* = b/(1−a) still exists, but it is repelling: except from x* itself, iterates move away from it, so the geometric error bound does not apply.";
        warnClass = "danger";
      } else {
        statusText = "Not a contraction"; statusClass = "is-danger";
      }

      return {
        a: a, b: b, x0: x0, T: T, xs: xs, errs: errs, bounds: bounds,
        hasUnique: hasUnique, xstar: xstar, everyPointFixed: everyPointFixed,
        contraction: contraction, slow: slow, absA: absA,
        statusText: statusText, statusClass: statusClass, warningText: warningText, warnClass: warnClass
      };
    }

    var last = null;

    function axisRangeFor(st) {
      var vals = st.xs.slice();
      if (st.hasUnique && isFinite(st.xstar)) vals.push(st.xstar);
      vals.push(st.x0);
      var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
      if (!isFinite(lo) || !isFinite(hi)) { lo = -2; hi = 2; }
      var span = hi - lo;
      if (span < 1.5) { var mid = (lo + hi) / 2; lo = mid - 0.75; hi = mid + 0.75; span = 1.5; }
      var pad = span * 0.12;
      return [lo - pad, hi + pad];
    }

    function drawCobweb() {
      if (!last) return;
      var st = last, c = charts.palette();
      var range = axisRangeFor(st);
      var lo = range[0], hi = range[1];
      var lineX = [], lineY = [];
      for (var i = 0; i <= 100; i++) {
        var x = lerp(lo, hi, i / 100);
        lineX.push(x); lineY.push(st.a * x + st.b);
      }
      var data = [];
      data.push({
        x: [lo, hi], y: [lo, hi], mode: "lines", name: "y = x",
        line: { color: c.muted, width: 1.2, dash: "dash" }, hoverinfo: "skip"
      });
      data.push({
        x: lineX, y: lineY, mode: "lines", name: "f(x) = " + st.a.toFixed(2) + "x + " + st.b.toFixed(1),
        line: { color: c.accent, width: 2.2 }, hoverinfo: "skip"
      });

      var r = clamp(state.reveal, 0, st.T);
      var px = [], py = [];
      for (var t = 0; t <= r; t++) {
        var xt = st.xs[t];
        if (t === 0) { px.push(xt); py.push(xt); }
        else {
          var xp = st.xs[t - 1];
          px.push(xp); py.push(xt); // vertical
          px.push(xt); py.push(xt); // horizontal
        }
      }
      data.push({
        x: px, y: py, mode: "lines", name: "cobweb", showlegend: false, hoverinfo: "skip",
        line: { color: c.teal, width: 1.9 }
      });
      var dotX = [], dotY = [];
      for (var u = 0; u <= r; u++) { dotX.push(st.xs[u]); dotY.push(st.xs[u]); }
      data.push({
        x: dotX, y: dotY, mode: "markers", name: "iterates", showlegend: false,
        marker: { size: 5.5, color: c.teal, line: { color: c.card, width: 1 } },
        hovertemplate: "t=%{customdata}<br>x = %{x:.4f}<extra></extra>",
        customdata: dotX.map(function (_, idx) { return idx; })
      });
      // emphasise current iterate
      data.push({
        x: [st.xs[r]], y: [st.xs[r]], mode: "markers", name: "x_" + r, showlegend: false,
        marker: { size: 10, color: c.teal, line: { color: c.card, width: 2 } },
        hovertemplate: "<b>x_" + r + " = %{x:.4f}</b><extra></extra>"
      });
      if (st.hasUnique && isFinite(st.xstar)) {
        data.push({
          x: [st.xstar], y: [st.xstar], mode: "markers", name: "fixed point x*",
          marker: { size: 12, symbol: "star", color: c.amber, line: { color: c.card, width: 1.2 } },
          hovertemplate: "<b>fixed point x* = %{x:.4f}</b><extra></extra>"
        });
      }
      var layout = {
        height: 405,
        margin: { l: 54, r: 16, t: 20, b: 64 },
        showlegend: true,
        legend: { orientation: "h", x: 0, y: -0.20, xanchor: "left", yanchor: "top", font: { family: charts.SANS, size: 10.5, color: c.ink2 }, bgcolor: "rgba(0,0,0,0)" },
        xaxis: {
          title: { text: "x", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [lo, hi], gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, automargin: true
        },
        yaxis: {
          title: { text: "y", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [lo, hi], gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, scaleanchor: "x", scaleratio: 1, automargin: true
        },
        hovermode: "closest",
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: charts.SANS, size: 12, color: c.ink } }
      };
      charts.drawThemed(cobwebEl, data, layout);
    }

    function drawError() {
      if (!last) return;
      var st = last, c = charts.palette();
      var r = clamp(state.reveal, 0, st.T);
      var data = [];
      var annotations = [];
      var yRange = [-4, 1];

      if (!st.hasUnique) {
        annotations.push({
          text: st.everyPointFixed
            ? "f(x) = x: every point is fixed; there is no error relative to a unique x*."
            : "No fixed point exists (a = 1, b ≠ 0); error relative to x* is undefined.",
          xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false, align: "center",
          font: { family: charts.SANS, size: 12, color: c.muted }
        });
      } else {
        var ts = [], actual = [], actualText = [], bound = [], boundText = [];
        var positives = [];
        for (var t = 0; t <= r; t++) {
          ts.push(t);
          var e = st.errs[t];
          actual.push(e > 0 ? e : null);
          actualText.push(e === 0 ? "0 (exact)" : e.toPrecision(4));
          if (e > 0) positives.push(e);
          if (st.bounds) {
            var bd = st.bounds[t];
            bound.push(bd > 0 ? bd : null);
            boundText.push(bd === 0 ? "0" : bd.toPrecision(4));
            if (bd > 0) positives.push(bd);
          }
        }
        if (st.bounds) {
          var allPos = [];
          for (var u = 0; u <= st.T; u++) {
            if (st.errs[u] > 0) allPos.push(st.errs[u]);
            if (st.bounds[u] > 0) allPos.push(st.bounds[u]);
          }
          var maxV = Math.max.apply(null, allPos.concat([1]));
          var minV = Math.min.apply(null, allPos.concat([1e-2]));
          yRange = [Math.floor(Math.log10(minV) - 0.35), Math.ceil(Math.log10(maxV) + 0.2)];
          data.push({
            x: ts, y: bound, mode: "lines", name: "bound  L^t/(1−L)·|x₁−x₀|",
            line: { color: c.amber, width: 3.2, dash: "dash" },
            customdata: boundText,
            hovertemplate: "<b>a priori bound at t=%{x}</b><br>%{customdata}<extra></extra>"
          });
        } else {
          var allErr = [];
          for (var v = 0; v <= st.T; v++) if (st.errs[v] > 0) allErr.push(st.errs[v]);
          var maxE = Math.max.apply(null, allErr.concat([1]));
          var minE = Math.min.apply(null, allErr.concat([1e-2]));
          yRange = [Math.floor(Math.log10(minE) - 0.35), Math.ceil(Math.log10(maxE) + 0.2)];
          annotations.push({
            text: "No geometric bound: |a| ≥ 1 is not a contraction",
            xref: "paper", yref: "paper", x: 0.02, y: 0.97, xanchor: "left", yanchor: "top", showarrow: false,
            font: { family: charts.SANS, size: 11, color: c.amber }
          });
        }
        data.push({
          x: ts, y: actual, mode: "lines+markers", name: "actual |x_t − x*|",
          line: { color: c.looped, width: 1.8 }, marker: { size: 5.6, color: c.looped, line: { color: c.card, width: 1.2 } },
          customdata: actualText,
          hovertemplate: "<b>t = %{x}</b><br>|x_t − x*| = %{customdata}<extra></extra>"
        });
        if (actual.every(function (x) { return x === null; })) {
          annotations.push({
            text: "Error is 0 at every plotted iterate (exact convergence).",
            xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false,
            font: { family: charts.SANS, size: 12, color: c.muted }
          });
        }
      }

      var layout = {
        height: 405,
        margin: { l: 64, r: 18, t: 20, b: 64 },
        showlegend: data.length > 0,
        legend: { orientation: "h", x: 0, y: -0.20, xanchor: "left", yanchor: "top", font: { family: charts.SANS, size: 10.5, color: c.ink2 }, bgcolor: "rgba(0,0,0,0)" },
        xaxis: {
          title: { text: "iteration t", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [-0.2, st.T + 0.2], dtick: st.T <= 12 ? 1 : 2,
          gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, automargin: true
        },
        yaxis: {
          title: { text: "distance to fixed point (log scale)", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          type: "log", range: yRange, gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, automargin: true
        },
        annotations: annotations,
        hovermode: "closest",
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: charts.SANS, size: 12, color: c.ink } }
      };
      charts.drawThemed(errorEl, data, layout);
    }

    function stopTimer() {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      if (playBtn) {
        playBtn.disabled = false;
        playBtn.textContent = "Play iterates";
      }
      if (stepBtn) stepBtn.disabled = false;
      if (showBtn) showBtn.disabled = false;
    }

    function renderCF() {
      var st = compute();
      last = st;
      var r = clamp(Math.round(state.reveal), 0, st.T);
      state.reveal = r;

      setText(outs.a, st.a.toFixed(2));
      setText(outs.b, st.b.toFixed(1));
      setText(outs.x0, st.x0.toFixed(1));
      setText(outs.T, String(st.T));

      if (statusEl) {
        statusEl.textContent = st.statusText;
        statusEl.className = "cf-status " + st.statusClass;
      }
      if (warnEl) {
        if (st.warningText) {
          warnEl.className = "warning-line is-visible " + st.warnClass;
          warnEl.textContent = st.warningText;
        } else {
          warnEl.className = "warning-line";
          warnEl.textContent = "";
        }
      }

      var xr = st.xs[r];
      var fixedTxt = !st.hasUnique ? (st.everyPointFixed ? "every x" : "none") : fmtNum(st.xstar, 4);
      setText($("#cf-stat-fixed"), fixedTxt);
      setText($("#cf-stat-xr"), fmtNum(xr, 4));
      setText($("#cf-stat-xr-sub"), "x_" + r + " at iteration t = " + r);
      setText($("#cf-stat-err"), st.hasUnique ? (st.errs[r] === 0 ? "0" : st.errs[r].toPrecision(3)) : "—");
      setText($("#cf-stat-err-sub"), st.hasUnique ? "|x_" + r + " − x*|" : "no unique fixed point");
      if (st.bounds) {
        setText($("#cf-stat-bound"), st.bounds[r] === 0 ? "0" : st.bounds[r].toPrecision(3));
        setText($("#cf-stat-bound-sub"), "B(" + r + ") = " + st.absA.toFixed(2) + "^" + r + " / " + (1 - st.absA).toFixed(2) + " · |x₁−x₀|");
      } else {
        setText($("#cf-stat-bound"), "—");
        setText($("#cf-stat-bound-sub"), st.contraction ? "contraction bound unavailable" : "bound requires |a| < 1");
      }

      if ($("#cf-ineq")) {
        if (st.contraction) {
          var x1 = st.xs[1];
          var diff = Math.abs(x1 - st.x0);
          var bT = st.bounds[st.T];
          var eT = st.errs[st.T];
          setHTML($("#cf-ineq"),
            '<span class="eq-inline">L = ' + st.absA.toFixed(2) + '</span> · <span class="eq-inline">x* = b/(1−a) = ' + fmtNum(st.xstar, 4) + '</span> · ' +
            '<span class="eq-inline">|x₁−x₀| = ' + fmtNum(diff, 4) + '</span><br>' +
            'For every t: <span class="eq-inline">|x_t − x*| ≤ L^t/(1−L) · |x₁−x₀|</span>. At t = ' + st.T + ': bound = <b>' + bT.toPrecision(4) + '</b>, actual error = <b>' + eT.toPrecision(4) + '</b>' +
            (st.T >= 1
              ? (st.a >= 0
                ? ' (ratio ' + (eT / bT).toFixed(3) + '; the bound is tight for 0 ≤ a < 1).'
                : ' (ratio ' + (eT / bT).toFixed(3) + '; for a < 0 the bound is valid but looser than the actual error).')
              : '.'));
        } else if (st.hasUnique) {
          setHTML($("#cf-ineq"),
            'A finite fixed point exists: <span class="eq-inline">x* = b/(1−a) = ' + fmtNum(st.xstar, 4) + '</span>, but <span class="eq-inline">|a| = ' + st.absA.toFixed(2) + ' ≥ 1</span> is not a contraction, so the geometric error bound does not apply.');
        } else {
          setHTML($("#cf-ineq"), st.everyPointFixed
            ? 'When <span class="eq-inline">a = 1</span> and <span class="eq-inline">b = 0</span>, every point is a fixed point; the contraction theorem is not applicable.'
            : 'When <span class="eq-inline">a = 1</span> and <span class="eq-inline">b ≠ 0</span>, no fixed point exists; the error relative to x* is undefined.');
        }
      }

      // iteration table
      var rows = "";
      for (var t = 0; t <= st.T; t++) {
        var errTxt = st.hasUnique ? (st.errs[t] === 0 ? "0" : st.errs[t].toPrecision(4)) : "—";
        var bTxt = st.bounds ? (st.bounds[t] === 0 ? "0" : st.bounds[t].toPrecision(4)) : "—";
        rows += "<tr" + (t === r ? ' class="is-current-row"' : "") + "><td class=\"left\">" + t + "</td><td>" + fmtNum(st.xs[t], 5) + "</td><td>" + errTxt + "</td><td>" + bTxt + "</td></tr>";
      }
      setHTML(tableBody, rows);

      drawCobweb();
      drawError();
    }

    function restartTimer() {
      stopTimer();
      var T = Math.round(val("T"));
      if (reduceMotion.matches) {
        state.reveal = T;
        renderCF();
        return;
      }
      state.reveal = 0;
      renderCF();
      playBtn.disabled = true;
      playBtn.textContent = "Playing…";
      stepBtn.disabled = true;
      showBtn.disabled = true;
      timer = setInterval(function () {
        state.reveal += 1;
        if (state.reveal >= T) {
          state.reveal = T;
          stopTimer();
        }
        renderCF();
      }, 300);
    }

    Object.keys(inputs).forEach(function (name) {
      var inp = inputs[name];
      setRangeFill(inp);
      inp.addEventListener("input", function () {
        stopTimer();
        setRangeFill(inp);
        state.reveal = Math.round(val("T"));
        renderCF();
      });
    });

    $$("[data-cf-preset]", root).forEach(function (btn) {
      btn.addEventListener("click", function () {
        stopTimer();
        var p = PRESETS[btn.getAttribute("data-cf-preset")];
        Object.keys(p).forEach(function (k) { setVal(k, p[k]); });
        Object.keys(inputs).forEach(function (k) { setRangeFill(inputs[k]); });
        state.reveal = Math.round(val("T"));
        renderCF();
      });
    });

    playBtn.addEventListener("click", restartTimer);
    stepBtn.addEventListener("click", function () {
      stopTimer();
      var T = Math.round(val("T"));
      state.reveal = state.reveal >= T ? 0 : state.reveal + 1;
      renderCF();
      if (state.reveal === T) {
        /* no-op: Stop button already reset */
      }
    });
    showBtn.addEventListener("click", function () {
      stopTimer();
      state.reveal = Math.round(val("T"));
      renderCF();
    });

    charts.register("ex4-cobweb", drawCobweb);
    charts.register("ex4-error", drawError);
    state.reveal = Math.round(val("T"));
    Object.keys(inputs).forEach(function (k) { setRangeFill(inputs[k]); });
    renderCF();
  }

  /* ======================================================================
     EXHIBIT 5 — Conditional-diversity simulator
     ====================================================================== */
  function initDiversity() {
    var root = $("#exhibit-diversity");
    if (!root) return;
    var REPLICATIONS = 1500;
    var inputs = {
      n: $("#div-n"), m: $("#div-m"), k: $("#div-k"), tau: $("#div-tau"),
      pa: $("#div-pa"), pb: $("#div-pb")
    };
    var distSel = $("#div-dist");
    var outs = {};
    $$("[data-div-out]", root).forEach(function (o) { outs[o.getAttribute("data-div-out")] = o; });
    var barsEl = $("#div-bars-chart");
    var qBars = $("#div-qbars");
    var qDesc = $("#div-qdesc");
    var verdictEl = $("#div-verdict");
    var tableBody = $("#div-table-body");
    var state = { seed: 20261226, last: null };
    var pendingFrame = null;

    function val(name) { return parseFloat(inputs[name].value); }

    function mulberry32(a) {
      return function () {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        var t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    var LOG_FACT = [0];
    for (var lf = 1; lf <= 140; lf++) LOG_FACT.push(LOG_FACT[lf - 1] + Math.log(lf));
    function logComb(n, k) { return LOG_FACT[n] - LOG_FACT[k] - LOG_FACT[n - k]; }
    function exactReachK(M, K, p) {
      if (K <= 0) return 1;
      if (K > M) return 0;
      var fail = 0;
      for (var v = 0; v < K; v++) {
        var lp = logComb(M, v);
        if (v > 0) lp += v * Math.log(p);
        if (M - v > 0) lp += (M - v) * Math.log(1 - p);
        fail += Math.exp(lp);
      }
      return clamp(1 - fail, 0, 1);
    }

    function buildQ(N, tau, dist) {
      var w = [], sum = 0;
      for (var i = 0; i < N; i++) {
        var wi = dist === "uniform" ? 1 : Math.exp(-((i / (N - 1)) / tau));
        w.push(wi); sum += wi;
      }
      return w.map(function (x) { return x / sum; });
    }

    function simulateModel(p, q, M, K, reps, seed) {
      var N = q.length;
      var cdf = [], acc = 0;
      q.forEach(function (v) { acc += v; cdf.push(acc); });
      cdf[N - 1] = 1;
      var rnd = mulberry32(seed);
      var counts = new Int32Array(N);
      var cCount = 0, sumCollected = 0;
      var sU = 0, sU2 = 0, sC = 0, sC2 = 0, sE = 0, sE2 = 0;
      var denom = Math.log(Math.min(K, N));

      for (var r = 0; r < reps; r++) {
        var V = 0;
        for (var j = 0; j < M; j++) { if (rnd() < p) V++; }
        var C = Math.min(V, K);
        sumCollected += C;
        if (C === 0) continue;
        counts.fill(0);
        for (var s = 0; s < C; s++) {
          var u = rnd();
          var lo = 0, hi = N - 1;
          while (lo < hi) {
            var mid = (lo + hi) >> 1;
            if (cdf[mid] < u) lo = mid + 1;
            else hi = mid;
          }
          counts[lo]++;
        }
        var uniq = 0, H = 0;
        for (var i = 0; i < N; i++) {
          var cnt = counts[i];
          if (cnt > 0) {
            uniq++;
            var pr = cnt / C;
            H -= pr * Math.log(pr);
          }
        }
        var cov = uniq / N;
        var hn = denom > 1e-12 ? H / denom : 0;
        cCount++;
        sU += uniq; sU2 += uniq * uniq;
        sC += cov; sC2 += cov * cov;
        sE += hn; sE2 += hn * hn;
      }

      function mean(s) { return cCount ? s / cCount : 0; }
      function se(s, s2) {
        if (cCount < 2) return 0;
        var m = s / cCount;
        var v = Math.max(0, (s2 - cCount * m * m) / (cCount - 1));
        return Math.sqrt(v / cCount);
      }
      return {
        rawExact: p,
        reachKExact: exactReachK(M, K, p),
        collectedMean: sumCollected / reps,
        condN: cCount,
        unique: mean(sU), uniqueSE: se(sU, sU2),
        coverage: mean(sC), coverageSE: se(sC, sC2),
        entropy: mean(sE), entropySE: se(sE, sE2)
      };
    }

    function compute() {
      var N = Math.round(val("n")), M = Math.round(val("m")), K = Math.min(Math.round(val("k")), M);
      var tau = val("tau"), dist = distSel.value;
      var pA = val("pa"), pB = val("pb");
      var q = buildQ(N, tau, dist);
      var A = simulateModel(pA, q, M, K, REPLICATIONS, state.seed);
      var B = simulateModel(pB, q, M, K, REPLICATIONS, state.seed);
      return { N: N, M: M, K: K, tau: tau, dist: dist, pA: pA, pB: pB, q: q, A: A, B: B };
    }

    function drawBars() {
      var d = state.last;
      if (!d) return;
      var c = charts.palette();
      var cats = ["Raw validity (exact)", "Reach K (exact)", "Coverage | ≥1 valid", "Norm. entropy | ≥1 valid"];
      var a = [d.A.rawExact, d.A.reachKExact, d.A.coverage, d.A.entropy];
      var b = [d.B.rawExact, d.B.reachKExact, d.B.coverage, d.B.entropy];
      var data = [
        {
          type: "bar", x: cats, y: a, name: "Model A (p = " + d.pA.toFixed(2) + ")",
          marker: { color: c.looped, line: { color: c.card, width: 1 } },
          text: a.map(function (x) { return x.toFixed(2); }), textposition: "outside", cliponaxis: false,
          textfont: { family: charts.SANS, size: 10.5, color: c.looped },
          hovertemplate: "<b>Model A · %{x}</b><br>%{y:.3f}<extra></extra>"
        },
        {
          type: "bar", x: cats, y: b, name: "Model B (p = " + d.pB.toFixed(2) + ")",
          marker: { color: c.cot, line: { color: c.card, width: 1 } },
          text: b.map(function (x) { return x.toFixed(2); }), textposition: "outside", cliponaxis: false,
          textfont: { family: charts.SANS, size: 10.5, color: c.cot },
          hovertemplate: "<b>Model B · %{x}</b><br>%{y:.3f}<extra></extra>"
        }
      ];
      var layout = {
        height: 330,
        margin: { l: 48, r: 16, t: 8, b: 72 },
        barmode: "group", bargap: 0.34, bargroupgap: 0.08,
        legend: { orientation: "h", x: 0, y: -0.24, xanchor: "left", yanchor: "top", font: { family: charts.SANS, size: 10.5, color: c.ink2 }, bgcolor: "rgba(0,0,0,0)" },
        xaxis: {
          type: "category", gridcolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10.3, color: c.ink2 }, automargin: true
        },
        yaxis: {
          title: { text: "Metric value (all on 0–1 scale)", font: { family: charts.SANS, size: 11, color: c.ink2 } },
          range: [0, 1.16], dtick: 0.2, gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong,
          tickfont: { family: charts.SANS, size: 10, color: c.muted }, automargin: true
        },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: charts.SANS, size: 12, color: c.ink } }
      };
      charts.drawThemed(barsEl, data, layout);
    }

    function fillStat(model, key, value, se) {
      var vEl = root.querySelector('[data-div-stat="' + model + "." + key + '"]');
      if (vEl) vEl.textContent = value;
      var seEl = root.querySelector('[data-div-se="' + model + "." + key + '"]');
      if (seEl) seEl.textContent = se === null || se === undefined ? "" : "± " + se.toFixed(3);
    }

    function renderDiv() {
      var N = Math.round(val("n")), M = Math.round(val("m")), K = Math.min(Math.round(val("k")), M);
      var tau = val("tau"), dist = distSel.value, pA = val("pa"), pB = val("pb");
      setText(outs.n, String(N));
      setText(outs.m, String(M));
      setText(outs.k, String(Math.round(val("k"))));
      setText(outs.tau, tau.toFixed(1));
      setText(outs.pa, pA.toFixed(2));
      setText(outs.pb, pB.toFixed(2));
      if (inputs.tau) inputs.tau.disabled = dist === "uniform";
      var tauControl = inputs.tau ? inputs.tau.closest(".control") : null;
      if (tauControl) tauControl.style.opacity = dist === "uniform" ? "0.5" : "";

      var d = compute();
      state.last = d;

      // q preview bars
      var maxQ = Math.max.apply(null, d.q);
      var qHtml = "";
      d.q.forEach(function (v, i) {
        var h = Math.max(3, (v / maxQ) * 100);
        qHtml += '<div class="q-bar" style="height:' + h.toFixed(1) + '%" title="q_' + (i + 1) + ' = ' + v.toFixed(3) + '"></div>';
      });
      qBars.innerHTML = qHtml;
      qBars.setAttribute("aria-label", d.dist === "uniform" ? "Uniform conditional distribution over " + N + " valid states" : "Skewed conditional distribution over " + N + " valid states at temperature " + tau.toFixed(1));
      setHTML($("#div-qscale"), '<span>state 1 (most likely)</span><span>state ' + N + '</span>');
      qDesc.innerHTML = (d.dist === "uniform" ? "Uniform q" : "Skewed q, τ = " + tau.toFixed(1)) + " on " + N + " valid states, shared by both models. Invalid mass 1 − p: <strong>A " + (100 * (1 - pA)).toFixed(0) + "%, B " + (100 * (1 - pB)).toFixed(0) + "%</strong>.";

      // cards
      var aRole = pA > pB + 0.005 ? "higher validity" : pA < pB - 0.005 ? "lower validity" : "matched validity";
      var bRole = pB > pA + 0.005 ? "higher validity" : pB < pA - 0.005 ? "lower validity" : "matched validity";
      setText($("#div-model-a-name"), "Model A · " + aRole);
      setText($("#div-model-b-name"), "Model B · " + bRole);
      setText($("#div-model-a-sub"), "p_valid = " + pA.toFixed(2) + " · same q as B");
      setText($("#div-model-b-sub"), "p_valid = " + pB.toFixed(2) + " · same q as A");
      fillStat("A", "raw", fmtPct(d.A.rawExact), null);
      fillStat("B", "raw", fmtPct(d.B.rawExact), null);
      fillStat("A", "reach", fmtPct(d.A.reachKExact), null);
      fillStat("B", "reach", fmtPct(d.B.reachKExact), null);
      setText($('[data-div-stat="A.collected"]', root), d.A.collectedMean.toFixed(1) + " / " + d.K);
      setText($('[data-div-stat="B.collected"]', root), d.B.collectedMean.toFixed(1) + " / " + d.K);
      fillStat("A", "unique", d.A.unique.toFixed(2), d.A.uniqueSE);
      fillStat("B", "unique", d.B.unique.toFixed(2), d.B.uniqueSE);
      fillStat("A", "coverage", d.A.coverage.toFixed(3), d.A.coverageSE);
      fillStat("B", "coverage", d.B.coverage.toFixed(3), d.B.coverageSE);
      fillStat("A", "entropy", d.A.entropy.toFixed(3), d.A.entropySE);
      fillStat("B", "entropy", d.B.entropy.toFixed(3), d.B.entropySE);

      // MC note in panel heads
      setText($("#div-mc-note"),
        "Monte Carlo: " + fmtInt(REPLICATIONS) + " simulated graphs per model (common seed " + state.seed + "); raw validity and reach-K are exact. Conditional columns average over trials with ≥1 valid sample (A: " + fmtInt(d.A.condN) + ", B: " + fmtInt(d.B.condN) + ").");

      // verdict
      var delta = Math.abs(pA - pB);
      if (delta > 0.015) {
        verdictEl.className = "div-verdict";
        setHTML(verdictEl,
          "<strong>Same conditional law q, different validity (Δp = " + delta.toFixed(2) + ").</strong> The lower-validity model fills fewer than K valid samples before the M-draw budget runs out, so its conditional unique count, coverage and entropy are computed over fewer collected samples and can look worse for that reason alone. Read raw validity and reach-K before comparing the conditional columns — exactly the caveat attached to Phase 1 Table 6.");
      } else {
        verdictEl.className = "div-verdict is-matched";
        setHTML(verdictEl,
          "<strong>Validity is matched (Δp = " + delta.toFixed(2) + ").</strong> Both models collect valid samples at the same rate, so the conditional columns now compare the shared law q on roughly equal footing; remaining differences are finite-sample conditioning noise (Reach-K = " + fmtPct(d.A.reachKExact, 1) + ").");
      }

      // fallback table
      var rows = [
        ["Raw validity (exact)", fmtPct(d.A.rawExact), fmtPct(d.B.rawExact)],
        ["Reach K = " + d.K + " valid samples (exact)", fmtPct(d.A.reachKExact), fmtPct(d.B.reachKExact)],
        ["Valid samples collected, mean of " + d.K + " (sim)", d.A.collectedMean.toFixed(2), d.B.collectedMean.toFixed(2)],
        ["Unique valid states, given ≥1 valid (sim)", d.A.unique.toFixed(3) + " ± " + d.A.uniqueSE.toFixed(3), d.B.unique.toFixed(3) + " ± " + d.B.uniqueSE.toFixed(3)],
        ["Coverage = unique / N, given ≥1 valid (sim)", d.A.coverage.toFixed(3) + " ± " + d.A.coverageSE.toFixed(3), d.B.coverage.toFixed(3) + " ± " + d.B.coverageSE.toFixed(3)],
        ["Normalised entropy, given ≥1 valid (sim)", d.A.entropy.toFixed(3) + " ± " + d.A.entropySE.toFixed(3), d.B.entropy.toFixed(3) + " ± " + d.B.entropySE.toFixed(3)],
        ["Graphs with ≥1 valid sample (of " + fmtInt(REPLICATIONS) + ")", fmtInt(d.A.condN), fmtInt(d.B.condN)]
      ];
      setHTML(tableBody, rows.map(function (r) {
        return '<tr><td class="left">' + r[0] + '</td><td>' + r[1] + '</td><td>' + r[2] + '</td></tr>';
      }).join(""));

      drawBars();
    }

    function schedule() {
      if (pendingFrame !== null) return;
      pendingFrame = requestAnimationFrame(function () {
        pendingFrame = null;
        renderDiv();
      });
    }

    Object.keys(inputs).forEach(function (name) {
      var inp = inputs[name];
      setRangeFill(inp);
      inp.addEventListener("input", function () {
        setRangeFill(inp);
        if (name === "k" && inputs.m) {
          // keep K <= M; M is stepped by 8 and K max 16, M min 16, so always valid
        }
        schedule();
      });
    });
    distSel.addEventListener("change", function () { schedule(); });
    var resample = $("#div-resample");
    if (resample) {
      resample.addEventListener("click", function () {
        state.seed += 1;
        renderDiv();
      });
    }

    charts.register("ex5-bars", drawBars);
    renderDiv();
  }

  function initAllExhibits() {
    if (!window.AtlasCharts || !window.Plotly) {
      if (window.console && console.error) console.error("[atlas] Plotly/AtlasCharts missing; exhibits not initialised.");
      return;
    }
    initUnroll();
    initD4();
    initPointer();
    initContraction();
    initDiversity();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAllExhibits);
  } else {
    initAllExhibits();
  }
})();
