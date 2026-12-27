/* Phase 2 comparison explorer: split × cost-basis × metric live scatter + readout table.
   Reads the pruned #p2-comparison-data payload built from summary.json; no hardcoded results. */
(function () {
  "use strict";

  function $(id) {
    return document.getElementById(id);
  }

  function pct(x, digits) {
    if (x === null || x === undefined || isNaN(Number(x))) return "—";
    return (Number(x) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function flops(x) {
    if (x === null || x === undefined || isNaN(Number(x))) return "—";
    var v = Number(x);
    if (v >= 1e9) return (v / 1e9).toFixed(3) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(3) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return String(Math.round(v));
  }

  function paramsText(n) {
    if (n === null || n === undefined) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function init() {
    var dataEl = $("p2-comparison-data");
    var root = $("comparison-explorer");
    if (!dataEl || !root) return;
    var payload;
    try {
      payload = JSON.parse(dataEl.textContent || "{}");
    } catch (err) {
      root.classList.add("is-error");
      return;
    }
    var rows = (payload && payload.rows) || [];
    if (!rows.length) return;

    var splitSel = $("p2-compare-split");
    var costSel = $("p2-compare-cost");
    var metricSel = $("p2-compare-metric");
    var tableBody = $("p2-compare-table-body");
    var stateNote = $("p2-compare-state");
    var plotEl = $("p2-compare-plot");
    var liveEl = $("p2-compare-live");

    var SPLIT_LABELS = {
      iid: "IID (k = 1–8)",
      ood_mid: "OOD_MID (k = 9–12)",
      ood_long: "OOD_LONG (k = 13–16)"
    };
    var COST_LABELS = {
      nc: "No-cache (implemented accounting)",
      kv: "Optimistic KV cache (analytic hypothetical)"
    };
    var COST_SHORT = { nc: "no cache", kv: "optimistic KV cache" };
    var METRIC_LABELS = { nonc: "Non-coincident", raw: "Raw" };

    function state() {
      return {
        split: splitSel.value || "iid",
        cost: costSel.value || "nc",
        metric: metricSel.value || "nonc"
      };
    }

    function statFor(row, split, metric) {
      var sp = row.splits[split];
      if (row.kind === "cot") return sp.final;
      return metric === "raw" ? sp.raw : sp.nonc;
    }

    function costFor(row, split, cost) {
      return row.splits[split][cost];
    }

    function drawChart() {
      if (!window.Plotly || !window.AtlasCharts || !plotEl) return;
      var st = state();
      var c = window.AtlasCharts.palette();
      var xs = [];
      var ys = [];
      var errs = [];
      var roles = [];
      var custom = [];
      rows.forEach(function (row) {
        var stat = statFor(row, st.split, st.metric);
        var cost = costFor(row, st.split, st.cost);
        xs.push(cost);
        ys.push(stat.mean * 100);
        errs.push(stat.sd * 100);
        roles.push(row.role);
        custom.push([
          row.label,
          pct(stat.mean) + " ± " + pct(stat.sd),
          "[" + pct(stat.min) + ", " + pct(stat.max) + "]",
          flops(cost),
          paramsText(row.params),
          row.badge,
          row.kind === "cot" ? "Final accuracy reference (metric toggle does not apply)" : METRIC_LABELS[st.metric] + " accuracy"
        ]);
      });
      var maxY = 0;
      for (var i = 0; i < ys.length; i++) maxY = Math.max(maxY, ys[i] + errs[i]);
      var trace = {
        x: xs,
        y: ys,
        mode: "markers",
        type: "scatter",
        meta: { point_roles: roles },
        marker: { size: 10, line: { width: 1.3, color: c.card } },
        error_y: { type: "data", array: errs, visible: true, color: c.muted, thickness: 1, width: 3 },
        customdata: custom,
        hovertemplate:
          "<b>%{customdata[0]}</b><br>Accuracy: %{customdata[1]} %{customdata[2]}<br>" +
          "Mean FLOPs: %{customdata[3]} · Params: %{customdata[4]}<br>" +
          "%{customdata[5]} · %{customdata[6]}<extra></extra>",
        showlegend: false
      };
      var layout = {
        height: 430,
        margin: { l: 58, r: 20, t: 30, b: 68 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        xaxis: {
          type: "log",
          title: { text: "Mean inference FLOPs per example (log scale · " + COST_SHORT[st.cost] + ")", font: { size: 11, color: c.ink2 } },
          gridcolor: c.grid,
          zerolinecolor: "rgba(0,0,0,0)",
          linecolor: c.ruleStrong,
          tickfont: { size: 10.5, color: c.muted }
        },
        yaxis: {
          title: { text: "Accuracy (%) · " + SPLIT_LABELS[st.split] + " · " + METRIC_LABELS[st.metric], font: { size: 11, color: c.ink2 } },
          range: [0, Math.min(110, Math.ceil((maxY + 7) / 5) * 5)],
          gridcolor: c.grid,
          zerolinecolor: "rgba(0,0,0,0)",
          linecolor: c.ruleStrong,
          tickfont: { size: 10.5, color: c.muted },
          ticksuffix: "%"
        }
      };
      window.AtlasCharts.drawThemed(plotEl, [trace], layout, { displayModeBar: false, responsive: true });
      plotEl.setAttribute(
        "aria-label",
        "Scatter plot of " + SPLIT_LABELS[st.split] + " " + METRIC_LABELS[st.metric].toLowerCase() +
          " accuracy versus mean " + COST_LABELS[st.cost] + " FLOPs on a log scale for seven direct conditions plus a CoT L2 T=8 final-accuracy reference, with error bars of plus or minus one sample SD across three seeds."
      );
    }

    function renderTable(st) {
      if (!tableBody) return;
      tableBody.innerHTML = "";
      rows.forEach(function (row) {
        var stat = statFor(row, st.split, st.metric);
        var cost = costFor(row, st.split, st.cost);
        var tr = document.createElement("tr");
        tr.dataset.condition = row.id;
        if (row.kind === "cot") tr.classList.add("cmp-row-cot");

        var tdName = document.createElement("td");
        tdName.className = "left";
        var name = document.createElement("strong");
        name.textContent = row.label;
        tdName.appendChild(name);
        tr.appendChild(tdName);

        var tdProto = document.createElement("td");
        tdProto.className = "left";
        var badge = document.createElement("span");
        badge.className = "cmp-badge";
        badge.textContent = row.badge;
        badge.title = row.protocol;
        tdProto.appendChild(badge);
        tdProto.title = row.protocol;
        tr.appendChild(tdProto);

        var tdAcc = document.createElement("td");
        tdAcc.textContent = pct(stat.mean) + " ± " + pct(stat.sd);
        var sub = document.createElement("span");
        sub.className = "cell-sub";
        sub.textContent = "[" + pct(stat.min) + ", " + pct(stat.max) + "]" +
          (row.kind === "cot" ? " · final accuracy (metric toggle n/a)" : "");
        tdAcc.appendChild(sub);
        tr.appendChild(tdAcc);

        var tdCost = document.createElement("td");
        tdCost.textContent = flops(cost);
        tr.appendChild(tdCost);

        var tdParams = document.createElement("td");
        tdParams.textContent = paramsText(row.params);
        tr.appendChild(tdParams);

        tableBody.appendChild(tr);
      });
    }

    function renderState(st) {
      var note =
        "Showing " + SPLIT_LABELS[st.split] + " · " + COST_LABELS[st.cost] + " · " + METRIC_LABELS[st.metric] + " accuracy for direct rows.";
      if (st.metric === "raw") {
        note += " Raw fixed-t rows at t < k can be inflated by cycle coincidence (see HRT and fixed-depth rows); k-conditioned rows have t = k, and CoT L2 T=8 remains final accuracy.";
      } else {
        note += " Non-coincident restricts to k ≤ t or f^t(s) ≠ f^k(s); k-conditioned rows have t = k, and CoT L2 T=8 remains final accuracy.";
      }
      if (stateNote) stateNote.textContent = note;
      if (liveEl) liveEl.textContent = "Comparison explorer updated. " + note;
    }

    function render() {
      var st = state();
      renderTable(st);
      renderState(st);
      drawChart();
    }

    [splitSel, costSel, metricSel].forEach(function (el) {
      if (el) el.addEventListener("change", render);
    });
    if (window.AtlasCharts) {
      window.AtlasCharts.register("comparison:plot", drawChart);
    }
    render();
    root.classList.add("is-ready");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
