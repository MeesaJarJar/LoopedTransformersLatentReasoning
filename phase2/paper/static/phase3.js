/* Phase 3 interactive widgets: real-cost lab, causal patching explorer, official halting explorer.
   All values are read from JSON payloads derived from the Phase 3 artifact files. */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function num(x) { return x === null || x === undefined || isNaN(Number(x)) ? null : Number(x); }
  function fmtPct(x, d) { var v = num(x); return v === null ? "—" : (v * 100).toFixed(d === undefined ? 1 : d) + "%"; }
  function fmtNum(x, d) { var v = num(x); return v === null ? "—" : v.toFixed(d === undefined ? 2 : d); }
  function fmtSigned(x, d) { return x > 0 ? "+" : ""; }
  function fmtMs(x) { var v = num(x); return v === null ? "—" : v.toFixed(3) + " ms"; }
  function fmtOps(x) {
    var v = num(x);
    if (v === null) return "—";
    if (v >= 1e9) return (v / 1e9).toFixed(3) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(3) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return v.toFixed(0);
  }
  function fmtRatio(x, d) { var v = num(x); return v === null ? "—" : v.toFixed(d === undefined ? 2 : d) + "×"; }
  function tr(cells, opts) {
    var row = document.createElement("tr");
    if (opts && opts.cls) row.className = opts.cls;
    cells.forEach(function (c) {
      var td = document.createElement("td");
      if (c && typeof c === "object") {
        td.className = c.cls || "";
        td.textContent = c.text;
      } else {
        td.textContent = c === null || c === undefined ? "—" : String(c);
      }
      row.appendChild(td);
    });
    return row;
  }
  function clear(node) { if (!node) return; while (node.firstChild) node.removeChild(node.firstChild); }
  function readJson(id) {
    var el = $(id);
    if (!el) return null;
    try { return JSON.parse(el.textContent || "null"); } catch (err) { return null; }
  }

  var SPLIT_LABEL = { iid: "IID", ood_mid: "OOD_MID", ood_long: "OOD_LONG" };

  /* ---------------------------------------------------------------------
     Real-cost explorer (CoT L2 measured latency vs analytic FLOPs)
     --------------------------------------------------------------------- */
  function initCostExplorer() {
    var payload = readJson("p3-cost-data");
    var root = $("p3-cost-explorer");
    if (!payload || !root || !payload.rows || !payload.rows.length) return;
    var splitSel = $("p3-cost-split");
    var budgetSel = $("p3-cost-budget");
    var viewSel = $("p3-cost-view");
    var thresholdSel = $("p3-cost-threshold");
    var stateNote = $("p3-cost-state");
    var liveEl = $("p3-cost-live");
    var costPlot = $("p3-cost-plot");
    var speedPlot = $("p3-cost-speedup-plot");
    var readoutBody = $("p3-cost-readout-body");
    var matchedBody = $("p3-cost-matched-body");
    var matchedNote = $("p3-cost-matched-note");

    var timingSeed = payload.meta && payload.meta.timing_seed !== undefined && payload.meta.timing_seed !== null ? payload.meta.timing_seed : payload.rows[0].seed;
    var seedRows = payload.rows.filter(function (r) { return r.seed === timingSeed; });
    if (!seedRows.length) seedRows = payload.rows.slice();
    var rowByKey = {};
    seedRows.forEach(function (r) { rowByKey[r.split + "|" + r.budget] = r; });
    var budgets = [];
    seedRows.forEach(function (r) { if (budgets.indexOf(r.budget) < 0) budgets.push(r.budget); });
    budgets.sort(function (a, b) { return a - b; });
    var matched = payload.matched || [];

    function state() {
      return {
        split: splitSel ? splitSel.value : "iid",
        budget: Number(budgetSel ? budgetSel.value : 8),
        view: viewSel ? viewSel.value : "measured",
        threshold: thresholdSel ? Number(thresholdSel.value) : 0.5
      };
    }
    function currentRow(st) { return rowByKey[st.split + "|" + st.budget] || rowByKey[st.split + "|" + budgets[0]] || null; }
    function rowsForSplit(split) {
      return budgets.map(function (b) { return rowByKey[split + "|" + b]; }).filter(Boolean);
    }

    function drawCostChart() {
      if (!costPlot || !window.AtlasCharts || !window.Plotly) return;
      var st = state();
      var rows = rowsForSplit(st.split);
      var c = window.AtlasCharts.palette();
      var xs = rows.map(function (r) { return "T=" + r.budget; });
      var measured = st.view === "measured";
      var y0 = rows.map(function (r) { return measured ? r.ms_no_cache_mean : r.analytic_no_cache_flops; });
      var y1 = rows.map(function (r) { return measured ? r.ms_cached_mean : r.analytic_kv_cache_flops; });
      var custom = rows.map(function (r) {
        return [
          "T=" + r.budget + " · " + SPLIT_LABEL[st.split],
          (measured ? "No-cache: " + fmtMs(r.ms_no_cache_mean) : "No-cache: " + fmtOps(r.analytic_no_cache_flops) + " FLOPs") +
            "<br>" + (measured ? "Real KV-cached: " + fmtMs(r.ms_cached_mean) : "Optimistic KV: " + fmtOps(r.analytic_kv_cache_flops) + " FLOPs") +
            "<br>Measured speedup: " + fmtRatio(r.measured_speedup_mean) + " · Analytic speedup: " + fmtRatio(r.analytic_speedup_flops) +
            (r.overflow_excluded ? "<br>Overflow excluded: " + r.overflow_excluded : "")
        ];
      });
      var traces = [
        {
          x: xs, y: y0, type: "scatter", mode: "lines+markers", name: measured ? "No-cache latency" : "Analytic no-cache FLOPs",
          line: { color: c.looped, width: 2 }, marker: { size: 6, color: c.looped },
          customdata: custom, hovertemplate: "%{customdata[0]}<br>%{customdata[1]}<extra></extra>"
        },
        {
          x: xs, y: y1, type: "scatter", mode: "lines+markers", name: measured ? "Real KV-cached latency" : "Optimistic KV FLOPs",
          line: { color: c.std_c, width: 2 }, marker: { size: 6, color: c.std_c },
          customdata: custom, hovertemplate: "%{customdata[0]}<br>%{customdata[1]}<extra></extra>"
        }
      ];
      var idx = -1;
      for (var i = 0; i < rows.length; i++) if (rows[i].budget === st.budget) idx = i;
      if (idx >= 0) {
        traces.push({
          x: [xs[idx]], y: [y0[idx]], type: "scatter", mode: "markers", name: "Selected T",
          marker: { size: 12, symbol: "circle-open", color: c.ink, line: { width: 2 } },
          showlegend: false, hoverinfo: "skip"
        });
        traces.push({
          x: [xs[idx]], y: [y1[idx]], type: "scatter", mode: "markers", name: "Selected T",
          marker: { size: 12, symbol: "circle-open", color: c.ink, line: { width: 2 } },
          showlegend: false, hoverinfo: "skip"
        });
      }
      var layout = {
        height: 360,
        margin: { l: 68, r: 18, t: 36, b: 54 },
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        legend: { orientation: "h", y: 1.12, x: 0 },
        xaxis: { title: { text: "CoT budget T", size: 11 }, gridcolor: c.grid, linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted } },
        yaxis: {
          title: { text: measured ? "Milliseconds per example (CPU, single stream)" : "Analytic matmul FLOPs per example", size: 11 },
          gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted }
        }
      };
      window.AtlasCharts.drawThemed(costPlot, traces, layout, { displayModeBar: false, responsive: true });
      costPlot.setAttribute("aria-label",
        "CoT cost across budgets for " + SPLIT_LABEL[st.split] + ", " + (measured ? "measured CPU latency in milliseconds, no-cache versus real KV-cached" : "analytic FLOPs, no-cache versus optimistic KV") + "; selected T=" + st.budget + " highlighted.");
    }

    function drawSpeedupChart() {
      if (!speedPlot || !window.AtlasCharts || !window.Plotly) return;
      var st = state();
      var rows = rowsForSplit(st.split);
      var c = window.AtlasCharts.palette();
      var xs = rows.map(function (r) { return "T=" + r.budget; });
      var meas = rows.map(function (r) { return r.measured_speedup_mean; });
      var analytic = rows.map(function (r) { return r.analytic_speedup_flops; });
      var custom = rows.map(function (r) {
        return [
          "T=" + r.budget + " · " + SPLIT_LABEL[st.split],
          "Measured speedup (no-cache / real cached): " + fmtRatio(r.measured_speedup_mean) +
            "<br>Analytic speedup (no-cache / optimistic KV FLOPs): " + fmtRatio(r.analytic_speedup_flops) +
            "<br>Measured / analytic speedup: " + fmtRatio(r.measured_speedup_over_analytic_speedup)
        ];
      });
      var traces = [
        {
          x: xs, y: meas, type: "bar", name: "Measured latency speedup", marker: { color: c.looped },
          customdata: custom, hovertemplate: "%{customdata[0]}<br>%{customdata[1]}<extra></extra>"
        },
        {
          x: xs, y: analytic, type: "bar", name: "Analytic FLOP speedup", marker: { color: c.std_p },
          customdata: custom, hovertemplate: "%{customdata[0]}<br>%{customdata[2]}<extra></extra>"
        }
      ];
      var layout = {
        height: 360,
        barmode: "group",
        margin: { l: 58, r: 18, t: 36, b: 54 },
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        legend: { orientation: "h", y: 1.12, x: 0 },
        xaxis: { title: { text: "CoT budget T", size: 11 }, gridcolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted } },
        yaxis: { title: { text: "Speedup = no-cache / cached (×)", size: 11 }, gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted } },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 1, y1: 1, line: { color: c.muted, width: 1, dash: "dot" } }]
      };
      window.AtlasCharts.drawThemed(speedPlot, traces, layout, { displayModeBar: false, responsive: true });
      speedPlot.setAttribute("aria-label", "Grouped bars of measured CPU latency speedup versus analytic FLOP speedup across CoT budgets for " + SPLIT_LABEL[st.split] + "; dotted line marks speedup 1.");
    }

    function renderReadoutFixed() {
      var st = state();
      var r = currentRow(st);
      if (!readoutBody) return;
      clear(readoutBody);
      if (!r) { readoutBody.appendChild(tr(["No data for the selected split/budget."])); return; }
      var rows = [
        ["Split / budget / seed", SPLIT_LABEL[st.split] + " · T=" + r.budget + " · timing seed " + r.seed],
        ["Context guard", r.strict_context_guard ? "strict Phase 2 guard (T≤16)" : (r.relaxed_context ? "dynamic context guard (T=32/64); completed " + r.n_completed + "/" + r.n_examples + ", overflow excluded " + r.overflow_excluded : "—")],
        ["Measured no-cache latency", fmtMs(r.ms_no_cache_mean) + " (median " + fmtMs(r.ms_no_cache_median) + ")"],
        ["Measured real KV-cached latency", fmtMs(r.ms_cached_mean) + " (median " + fmtMs(r.ms_cached_median) + ")"],
        ["Measured speedup (no-cache / cached)", fmtRatio(r.measured_speedup_mean)],
        ["Wall ms saved per example", r.wall_ms_saved_per_example_mean.toFixed(3) + " ms"],
        ["Analytic no-cache FLOPs", fmtOps(r.analytic_no_cache_flops)],
        ["Analytic optimistic-KV FLOPs", fmtOps(r.analytic_kv_cache_flops)],
        ["Analytic FLOP speedup", fmtRatio(r.analytic_speedup_flops)],
        ["Measured / analytic speedup", fmtRatio(r.measured_speedup_over_analytic_speedup)],
        ["Subset final accuracy", fmtPct(r.subset_final_accuracy)],
        ["Measured output prediction match", (r.measured_prediction_match_all ? "all " : "") + r.measured_prediction_match_n + " / " + r.n_examples]
      ];
      rows.forEach(function (pair) {
        var row = document.createElement("tr");
        var td1 = document.createElement("td");
        td1.className = "left";
        td1.textContent = pair[0];
        var td2 = document.createElement("td");
        td2.className = "left";
        td2.textContent = pair[1];
        row.appendChild(td1); row.appendChild(td2);
        readoutBody.appendChild(row);
      });
    }

    function ratioCell(x) {
      if (!x) return "—";
      if (x.status === "ok" && x.ratio_cot_over_direct !== null && x.ratio_cot_over_direct !== undefined) return fmtRatio(x.ratio_cot_over_direct);
      if (x.status === "direct_not_reached") return "n/r (direct)";
      if (x.status === "neither_reached") return "n/r";
      return "n/r (" + x.status + ")";
    }

    function renderMatched() {
      if (!matchedBody) return;
      var st = state();
      clear(matchedBody);
      var pairs = [];
      matched.forEach(function (x) { if (x.threshold === st.threshold && pairs.indexOf(x.pair_id) < 0) pairs.push(x.pair_id); });
      var basisOrder = ["measured_no_cache_ms", "measured_implemented_ms"];
      function find(pair, basis) {
        for (var i = 0; i < matched.length; i++) {
          var x = matched[i];
          if (x.threshold === st.threshold && x.split === st.split && x.pair_id === pair && x.cost_basis === basis) return x;
        }
        return null;
      }
      var anyOk = false;
      pairs.forEach(function (pair) {
        var cells = [{ text: pair.replace(/_vs_/g, " vs "), cls: "left" }];
        basisOrder.forEach(function (basis) {
          var x = find(pair, basis);
          if (x && x.status === "ok") anyOk = true;
          cells.push(ratioCell(x));
        });
        matchedBody.appendChild(tr(cells, { cls: "p3-matched-row" }));
      });
      if (matchedNote) {
        var pctLabel = Math.round(st.threshold * 100) + "%";
        if (st.threshold === 0.5) {
          matchedNote.textContent = "Selected split " + SPLIT_LABEL[st.split] + " at 50% validity. Primary run " + (payload.meta && payload.meta.primary_run_label ? payload.meta.primary_run_label : "quiet") + "; measured CoT/direct ratios: no-cache ms " +
            (payload.meta && payload.meta.r50_nc_range ? payload.meta.r50_nc_range : "see table") + ", implemented ms " +
            (payload.meta && payload.meta.r50_impl_range ? payload.meta.r50_impl_range : "see table") +
            ". Values <1 mean CoT is cheaper and >1 mean CoT costs more than direct; 80% is n/r because direct models do not reach 80% (" +
            (payload.meta && payload.meta.r80_status ? payload.meta.r80_status : "direct_not_reached") + ").";
        } else {
          matchedNote.textContent = "Selected split " + SPLIT_LABEL[st.split] + " at 80% validity (primary run " + (payload.meta && payload.meta.primary_run_label ? payload.meta.primary_run_label : "quiet") + "): no measured or analytic row reached 80% in this evaluation (" +
            (payload.meta && payload.meta.r80_status ? payload.meta.r80_status : "n/r") + "); cells show n/r rather than extrapolated ratios.";
        }
      }
    }

    function renderState() {
      var st = state();
      var r = currentRow(st);
      if (!r) return;
      var note = "Showing " + SPLIT_LABEL[st.split] + " · T=" + r.budget + " · " + (st.view === "measured" ? "measured CPU latency" : "analytic matmul FLOPs") +
        " (timing seed " + r.seed + "). Measured no-cache " + fmtMs(r.ms_no_cache_mean) + " vs real KV-cached " + fmtMs(r.ms_cached_mean) +
        " = " + fmtRatio(r.measured_speedup_mean) + "; analytic FLOPs " + fmtOps(r.analytic_no_cache_flops) + " vs " + fmtOps(r.analytic_kv_cache_flops) +
        " = " + fmtRatio(r.analytic_speedup_flops) + ". T=32/64 conditional on fitting context (overflow excluded " + r.overflow_excluded + "); single-stream CPU batch=1; primary run " + (payload.meta && payload.meta.primary_run_label ? payload.meta.primary_run_label : "quiet") + "; robustness runs retained (quiet CPU primary run).";
      if (stateNote) stateNote.textContent = note;
      if (liveEl) liveEl.textContent = "Real-cost explorer updated. " + note;
      if (costPlot) costPlot.setAttribute("data-selected-split", st.split);
      if (speedPlot) speedPlot.setAttribute("data-selected-budget", String(st.budget));
    }

    function render() {
      renderReadoutFixed();
      renderMatched();
      renderState();
      drawCostChart();
      drawSpeedupChart();
    }

    [splitSel, budgetSel, viewSel, thresholdSel].forEach(function (el) { if (el) el.addEventListener("change", render); });
    if (window.AtlasCharts) {
      window.AtlasCharts.register("phase3:cost", drawCostChart);
      window.AtlasCharts.register("phase3:speedup", drawSpeedupChart);
    }
    render();
    root.classList.add("is-ready");
  }

  /* ---------------------------------------------------------------------
     Causal patching explorer + seed-0 pair inspector
     --------------------------------------------------------------------- */
  function initPatchExplorer() {
    var payload = readJson("p3-monitoring-data");
    var root = $("p3-patch-explorer");
    if (!payload || !root || !payload.patch || !payload.patch.length) return;
    var modelSel = $("p3-patch-model");
    var tSel = $("p3-patch-t");
    var seedSel = $("p3-patch-seed");
    var stateNote = $("p3-patch-state");
    var liveEl = $("p3-patch-live");
    var plotEl = $("p3-patch-plot");
    var readoutBody = $("p3-patch-readout-body");
    var pairModelSel = $("p3-pair-model");
    var pairTsel = $("p3-pair-t");
    var pairSel = $("p3-pair-select");
    var pairDetail = $("p3-pair-detail");

    function state() {
      return {
        model: modelSel ? modelSel.value : "looped_adaptive_aux",
        t: Number(tSel ? tSel.value : 1),
        seed: seedSel ? seedSel.value : "mean"
      };
    }
    function findAgg(model, t) {
      for (var i = 0; i < payload.patch.length; i++) {
        if (payload.patch[i].model === model && Number(payload.patch[i].t) === Number(t)) return payload.patch[i];
      }
      return null;
    }
    function stat(agg, name, seedMode) {
      var m = agg.metrics[name];
      if (!m) return null;
      if (seedMode === "mean") return { mean: m.mean, std: m.std, values: m.values, isMean: true };
      var idx = agg.seed_indices.indexOf(Number(seedMode));
      if (idx < 0 || !m.values || idx >= m.values.length) return { mean: m.mean, std: m.std, values: m.values, isMean: true };
      return { mean: m.values[idx], std: null, values: m.values, isMean: false };
    }
    function pctOrVal(agg, name, seedMode) {
      var s = stat(agg, name, seedMode);
      if (!s || s.mean === null || s.mean === undefined) return "—";
      if (s.isMean) return fmtPct(s.mean, 1) + (s.std !== null && s.std !== undefined ? " ± " + fmtPct(s.std, 1) : "");
      return fmtPct(s.mean, 1);
    }

    function drawChart() {
      if (!plotEl || !window.AtlasCharts || !window.Plotly) return;
      var st = state();
      var agg = findAgg(st.model, st.t);
      if (!agg) return;
      var c = window.AtlasCharts.palette();
      var names = ["target", "retention", "other", "donor_clean", "donor_cont"];
      var labels = ["Target (partition)", "Retention (partition)", "Other (partition)", "Donor-clean (marginal†)", "Donor continuation (marginal†)"];
      var short = ["Target", "Retention", "Other", "Donor-clean†", "Donor-cont.†"];
      var colors = [c.looped, c.std_c, c.neutral, c.std_p, c.cot];
      var vals = [], errs = [], custom = [];
      names.forEach(function (name, i) {
        var s = stat(agg, name, st.seed);
        var val = s && s.mean !== null && s.mean !== undefined ? s.mean * 100 : 0;
        vals.push(val);
        errs.push(s && s.isMean && s.std !== null && s.std !== undefined ? s.std * 100 : 0);
        var label = st.seed === "mean" ? "3-seed mean ± SD" : "seed " + st.seed;
        custom.push([labels[i], fmtPct((s ? s.mean : null), 1), (s && s.isMean && s.std !== null ? " ± " + fmtPct(s.std, 1) : ""), label + " · " + agg.model_label + " t=" + agg.t]);
      });
      var trace = {
        x: short,
        y: vals,
        type: "bar",
        marker: { color: colors, opacity: [1, 1, 1, 0.55, 0.55], line: { color: c.card, width: 1 } },
        error_y: st.seed === "mean" ? { type: "data", array: errs, visible: true, color: c.muted, thickness: 1, width: 3 } : { type: "data", array: errs, visible: false },
        customdata: custom,
        hovertemplate: "%{customdata[0]}<br>%{customdata[1]}%{customdata[2]}<br>%{customdata[3]}<extra></extra>"
      };
      var layout = {
        height: 360,
        margin: { l: 58, r: 18, t: 34, b: 64 },
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        xaxis: { gridcolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickangle: -12, tickfont: { size: 10.5, color: c.muted } },
        yaxis: { title: { text: "Rate on informative pairs (%)", size: 11 }, range: [0, 100], gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted }, ticksuffix: "%" }
      };
      window.AtlasCharts.drawThemed(plotEl, [trace], layout, { displayModeBar: false, responsive: true });
      plotEl.setAttribute("aria-label", "Latent patching outcome rates for " + agg.model_label + " at loop t=" + agg.t + ", " + (st.seed === "mean" ? "3-seed mean with SD error bars" : "seed " + st.seed) + ": target, retention and other partition; donor-clean and donor-continuation are non-exclusive marginals.");
    }

    function renderReadout() {
      if (!readoutBody) return;
      var st = state();
      var agg = findAgg(st.model, st.t);
      clear(readoutBody);
      if (!agg) return;
      var rows = [
        ["Selection", agg.model_label + " · t=" + agg.t + " (T rule " + agg.T_rule + ") · " + (st.seed === "mean" ? "3-seed mean ± SD" : "seed " + st.seed)],
        ["Informative pairs", "mean " + Math.round(agg.n_informative.mean) + " (range " + Math.round(agg.n_informative.min) + "–" + Math.round(agg.n_informative.max) + ")"],
        ["Target (patched_target, partition)", pctOrVal(agg, "target", st.seed)],
        ["Retention (clean recipient, partition)", pctOrVal(agg, "retention", st.seed)],
        ["Other (partition)", pctOrVal(agg, "other", st.seed)],
        ["Donor-clean (non-exclusive marginal†)", pctOrVal(agg, "donor_clean", st.seed)],
        ["Donor continuation (non-exclusive marginal†)", pctOrVal(agg, "donor_cont", st.seed)],
        ["Changed vs clean recipient", pctOrVal(agg, "changed", st.seed)],
        ["Self-patch exact", pctOrVal(agg, "self_exact", st.seed)],
        ["Zero-patch target / changed", pctOrVal(agg, "zero_target", st.seed) + " / " + pctOrVal(agg, "zero_changed", st.seed)],
        ["Noise-patch target / changed", pctOrVal(agg, "noise_target", st.seed) + " / " + pctOrVal(agg, "noise_changed", st.seed)],
        ["Shift control: shifted target / retention", pctOrVal(agg, "shift_shifted_target", st.seed) + " / " + pctOrVal(agg, "shift_retention", st.seed)]
      ];
      rows.forEach(function (pair) {
        var row = document.createElement("tr");
        var td1 = document.createElement("td"); td1.className = "left"; td1.textContent = pair[0];
        var td2 = document.createElement("td"); td2.className = "left"; td2.textContent = pair[1];
        row.appendChild(td1); row.appendChild(td2); readoutBody.appendChild(row);
      });
    }

    function renderState() {
      var st = state();
      var agg = findAgg(st.model, st.t);
      if (!agg) return;
      var note = "Showing " + agg.model_label + " · loop t=" + agg.t + " (T rule " + agg.T_rule + ") · " +
        (st.seed === "mean" ? "3-seed mean ± SD" : "seed " + st.seed) +
        " on the primary informative subset (" + Math.round(agg.n_informative.mean) + " pairs on average). Target + retention + other are an exact partition; donor-clean and donor-continuation are non-exclusive marginals. Patched state is donor-contextual; seed 1 is included separately and not averaged away.";
      if (stateNote) stateNote.textContent = note;
      if (liveEl) liveEl.textContent = "Patching explorer updated. " + note;
      if (plotEl) plotEl.setAttribute("data-selected-model", st.model);
    }

    function render() {
      renderReadout();
      renderState();
      drawChart();
    }

    [modelSel, tSel, seedSel].forEach(function (el) { if (el) el.addEventListener("change", render); });
    if (window.AtlasCharts) window.AtlasCharts.register("phase3:patch", drawChart);

    /* -------- Pair inspector (seed 0, informative pairs) -------- */
    var pairFields = (payload.pairs && payload.pairs.fields) || [];
    var pairGroups = (payload.pairs && payload.pairs.groups) || {};
    function pairGroupKey() { return (pairModelSel ? pairModelSel.value : "looped_adaptive_aux") + "|" + (pairTsel ? Number(pairTsel.value) : 1); }
    function pairRows() { return pairGroups[pairGroupKey()] || []; }
    function rowObject(row) {
      var o = {};
      pairFields.forEach(function (f, i) { o[f] = row[i]; });
      return o;
    }
    function fillPairs(keepIndex) {
      if (!pairSel) return;
      var rows = pairRows();
      clear(pairSel);
      rows.forEach(function (row, i) {
        var o = rowObject(row);
        var opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = "pair " + o.pair_id + " · k=" + o.k + " · rec table " + o.rec_table_id + " → donor " + o.don_table_id;
        pairSel.appendChild(opt);
      });
      if (rows.length) {
        var idx = typeof keepIndex === "number" ? keepIndex : 0;
        if (idx < 0 || idx >= rows.length) idx = 0;
        pairSel.value = String(idx);
      }
      renderPair();
    }
    function outcomeFlags(o) {
      var target = !!o.target_hit, retention = !!o.retention, other = !target && !retention;
      return { target: target, retention: retention, other: other };
    }
    function renderPair() {
      if (!pairDetail) return;
      var rows = pairRows();
      var idx = pairSel ? Number(pairSel.value) || 0 : 0;
      clear(pairDetail);
      if (!rows.length || idx < 0 || idx >= rows.length) {
        pairDetail.appendChild(document.createTextNode("No informative pair for this model/t."));
        return;
      }
      var o = rowObject(rows[idx]);
      var oc = outcomeFlags(o);
      var title = document.createElement("p");
      title.className = "p3-pair-title";
      title.textContent = "Seed " + payload.pairs.seed + " · " + (payload.model_labels[o.model || ""] || (pairModelSel ? pairModelSel.options[pairModelSel.selectedIndex].text : "")) +
        " · t=" + (pairTsel ? pairTsel.value : "") + " · pair " + o.pair_id + " · k=" + o.k + " (informative)";
      pairDetail.appendChild(title);
      var table = document.createElement("table");
      table.className = "data p3-pair-table";
      table.setAttribute("aria-label", "Selected seed-0 informative pair details");
      var tbody = document.createElement("tbody");
      function addRow(label, value, cls) {
        var trEl = document.createElement("tr");
        var td1 = document.createElement("td"); td1.className = "left p3-pair-label"; td1.textContent = label;
        var td2 = document.createElement("td"); td2.className = "left" + (cls ? " " + cls : ""); td2.textContent = value;
        trEl.appendChild(td1); trEl.appendChild(td2); tbody.appendChild(trEl);
      }
      addRow("Recipient table / start", "table " + o.rec_table_id + " · start " + o.rec_start + " (pair index " + o.rec_index + ")");
      addRow("Donor table / start", "table " + o.don_table_id + " · start " + o.don_start + " (pair index " + o.don_index + ")");
      addRow("Recipient x_t^R / donor x_t^D", "x_t^R = " + o.x_t_R + " · x_t^D = " + o.x_t_D);
      addRow("Ideal target f_B^{T−t}(x_t^D)", String(o.ideal_target) + " · shifted ideal target " + String(o.ideal_target_shift));
      addRow("Donor continuation f_D^{T−t}(x_t^D) / donor x_{t+1}^D", String(o.donor_cont) + " / " + String(o.x_t1_D));
      addRow("Clean recipient prediction / clean donor prediction", String(o.clean_R) + " / " + String(o.clean_D));
      addRow("Donor oracle answer / recipient oracle answer", String(o.donor_oracle) + " / " + String(o.recipient_oracle));
      addRow("Donor logit-lens top / correct", String(o.donor_ll_top) + " / " + (o.donor_ll_correct ? "yes" : "no"));
      addRow("Patched recipient prediction", String(o.patched));
      addRow("Outcome", "target=" + (oc.target ? "yes" : "no") + " · retention=" + (oc.retention ? "yes" : "no") + " · other=" + (oc.other ? "yes" : "no") +
        " · donor-clean=" + (o.donor_clean_hit ? "yes" : "no") + " · donor-continuation=" + (o.donor_cont_hit ? "yes" : "no") +
        " · recipient-oracle=" + (o.recipient_oracle_hit ? "yes" : "no") + " · xdiff=" + (o.xdiff ? "yes" : "no"));
      addRow("Controls", "zero-patch pred=" + o.zero_pred + " · noise-patch pred=" + o.noise_pred + " · shift-patch pred=" + o.shift_pred +
        " · self-patch exact=" + (o.self_exact ? "yes" : "no"));
      addRow("Category caveat", "target/retention/other are mutually exclusive; donor-clean and donor-continuation can overlap any of them. Donor state is donor-contextual.");
      table.appendChild(tbody);
      pairDetail.appendChild(table);
    }
    [pairModelSel, pairTsel].forEach(function (el) {
      if (el) el.addEventListener("change", function () { fillPairs(0); });
    });
    if (pairSel) pairSel.addEventListener("change", renderPair);

    fillPairs(0);
    render();
    root.classList.add("is-ready");
  }

  /* ---------------------------------------------------------------------
     Official clean-split halting explorer (rendered only when official summary loads)
     --------------------------------------------------------------------- */
  function initHaltingExplorer() {
    var payload = readJson("p3-halting-data");
    var root = $("p3-halting-explorer");
    if (!payload || !root || !payload.halting || !payload.halting.length) return;
    var splitSel = $("p3-halting-split");
    var metricSel = $("p3-halting-metric");
    var stateNote = $("p3-halting-state");
    var liveEl = $("p3-halting-live");
    var plotEl = $("p3-halting-plot");
    var body = $("p3-halting-table-body");

    function state() { return { split: splitSel ? splitSel.value : "iid", metric: metricSel ? metricSel.value : "accuracy" }; }
    var METRIC = {
      accuracy: { key: "accuracy_mean", std: "accuracy_std", scale: 100, pct: true, label: "Raw accuracy (%)" },
      nonc: { key: "noncoincident_accuracy_mean", std: "noncoincident_accuracy_std", scale: 100, pct: true, label: "Non-coincident accuracy (%)" },
      mixture: { key: "mixture_accuracy_mean", std: "mixture_accuracy_std", scale: 100, pct: true, label: "Mixture accuracy (%) — Ponder-style only" },
      expected: { key: "expected_loops_mean", std: null, scale: 1, pct: false, label: "Expected loops E[t]" },
      tstar: { key: "mean_t_star_mean", std: null, scale: 1, pct: false, label: "Mean halt loop t*" },
      meank: { key: "mean_k_mean", std: null, scale: 1, pct: false, label: "Mean needed loop k" },
      mae: { key: "mean_abs_t_star_minus_k_mean", std: null, scale: 1, pct: false, label: "MAE |t*−k|" },
      saved: { key: "loops_saved_vs_tmax_mean", std: null, scale: 100, pct: true, label: "Loops saved vs T=16 (%)" },
      flops: { key: "mean_no_cache_flops_mean", std: null, scale: 1, pct: false, label: "No-cache FLOPs / example" },
      kvflops: { key: "mean_kv_cache_flops_mean", std: null, scale: 1, pct: false, label: "KV FLOPs / example (hypothetical)" }
    };
    function rowsForSplit(split, metric) {
      var rows = payload.halting.filter(function (r) { return r.split === split; });
      if (metric === "mixture") rows = rows.filter(function (r) { return r.mixture_accuracy_mean !== null && r.mixture_accuracy_mean !== undefined; });
      return rows;
    }
    function metricVal(r, m) {
      var spec = METRIC[m];
      var v = r[spec.key];
      return v === null || v === undefined ? null : v * spec.scale;
    }
    function fmtMetric(r, m) {
      var spec = METRIC[m];
      var v = r[spec.key];
      if (v === null || v === undefined) return "—";
      if (spec.pct) return fmtPct(v, 1);
      if (m === "flops" || m === "kvflops") return fmtOps(v);
      return fmtNum(v, 2);
    }
    function drawChart() {
      if (!plotEl || !window.AtlasCharts || !window.Plotly) return;
      var st = state();
      var rows = rowsForSplit(st.split, st.metric);
      var spec = METRIC[st.metric];
      var c = window.AtlasCharts.palette();
      var xs = rows.map(function (r) { return r.label; });
      var ys = rows.map(function (r) { var v = metricVal(r, st.metric); return v === null ? 0 : v; });
      var errs = rows.map(function (r) { var v = spec.std && r[spec.std] !== null && r[spec.std] !== undefined ? r[spec.std] : null; return v === null ? 0 : v * spec.scale; });
      var custom = rows.map(function (r) { return [r.label, fmtMetric(r, st.metric), (r.n_seeds || payload.meta.n_seeds) + " seeds · " + (r.scheme || "")]; });
      var colors = rows.map(function (r) { return r.scheme === "bce" ? c.std_p : c.looped; });
      var trace = {
        x: xs, y: ys, type: "bar", marker: { color: colors, line: { color: c.card, width: 1 } },
        error_y: (spec.std && st.metric !== "flops" && st.metric !== "kvflops") ? { type: "data", array: errs, visible: true, color: c.muted, thickness: 1, width: 3 } : { type: "data", array: errs, visible: false },
        customdata: custom, hovertemplate: "%{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<extra></extra>"
      };
      var layout = {
        height: 380, margin: { l: 64, r: 18, t: 30, b: 74 },
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        xaxis: { gridcolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickangle: -10, tickfont: { size: 10, color: c.muted } },
        yaxis: { title: { text: spec.label + " · " + SPLIT_LABEL[st.split], size: 10.5 }, gridcolor: c.grid, zerolinecolor: "rgba(0,0,0,0)", linecolor: c.ruleStrong, tickfont: { size: 10.5, color: c.muted } }
      };
      window.AtlasCharts.drawThemed(plotEl, [trace], layout, { displayModeBar: false, responsive: true });
      plotEl.setAttribute("aria-label", "Official Phase 3 halting explorer bar chart for " + SPLIT_LABEL[st.split] + ", " + spec.label + ". Costs are analytic as-if-hard-halted and mixture accuracy is uncharged; see caveats.");
    }
    function addRow(label, value, cls) {
      var tr = document.createElement("tr");
      var td1 = document.createElement("td"); td1.className = "left"; td1.textContent = label;
      var td2 = document.createElement("td"); td2.className = "left" + (cls ? " " + cls : ""); td2.textContent = value;
      tr.appendChild(td1); tr.appendChild(td2); body.appendChild(tr);
    }
    function renderTable() {
      if (!body) return;
      var st = state();
      var rows = rowsForSplit(st.split);
      clear(body);
      rows.forEach(function (r) {
        addRow(r.label + " · " + r.scheme + " · " + (r.n_seeds || payload.meta.n_seeds) + " seeds", r.settings || "", "p3-halting-row-head");
        addRow("Raw / non-coincident accuracy", fmtPct(r.accuracy_mean, 2) + " ± " + fmtPct(r.accuracy_std, 2) + " / " + fmtPct(r.noncoincident_accuracy_mean, 2) + " ± " + fmtPct(r.noncoincident_accuracy_std, 2));
        addRow("Mixture accuracy (all 16 loops, uncharged)", r.mixture_accuracy_mean !== null && r.mixture_accuracy_mean !== undefined ? fmtPct(r.mixture_accuracy_mean, 2) + " ± " + fmtPct(r.mixture_accuracy_std, 2) : "— (not defined for HALT-BCE)");
        addRow("Mean t* / mean k / MAE", fmtNum(r.mean_t_star_mean, 2) + " / " + fmtNum(r.mean_k_mean, 2) + " / " + fmtNum(r.mean_abs_t_star_minus_k_mean, 2));
        addRow("Under / exact / over halt", fmtPct(r.under_halt_rate_mean, 1) + " / " + fmtPct(r.exact_halt_rate_mean, 1) + " / " + fmtPct(r.over_halt_rate_mean, 1));
        addRow("E[t] / loops saved vs T=16", fmtNum(r.expected_loops_mean, 2) + " / " + fmtPct(r.loops_saved_vs_tmax_mean, 1));
        addRow("No-cache FLOPs (analytic as-if-hard-halted)", fmtOps(r.mean_no_cache_flops_mean) + " (KV hyp. " + fmtOps(r.mean_kv_cache_flops_mean) + ")");
      });
      if (!rows.length) addRow("No rows", "—");
    }
    function renderState() {
      var st = state();
      var spec = METRIC[st.metric];
      var note = "Showing official clean-split halting conditions for " + SPLIT_LABEL[st.split] + " · " + spec.label + " (3-seed mean ± SD where applicable). Ponder-style arm is not canonical PonderNet and has no halting supervision; hard accuracy uses z_t* and mixture integrates all 16 loops (uncharged). Costs are analytic as-if-hard-halted at t*; actual forward_loops runs all 16 loops, so loop savings are not measured runtime/energy. HALT-BCE uses the distinct raw-hazard rule and does not establish a general halting solution.";
      if (stateNote) stateNote.textContent = note;
      if (liveEl) liveEl.textContent = "Halting explorer updated. " + note;
    }
    function render() { drawChart(); renderTable(); renderState(); }
    [splitSel, metricSel].forEach(function (el) { if (el) el.addEventListener("change", function () { render(); }); });
    if (window.AtlasCharts) window.AtlasCharts.register("phase3:halting", drawChart);
    render();
    root.classList.add("is-ready");
  }

  function initAll() {
    initCostExplorer();
    initPatchExplorer();
    initHaltingExplorer();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
