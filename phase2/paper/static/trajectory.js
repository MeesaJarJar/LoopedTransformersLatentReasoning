/* Phase 2 interactive trajectory explorer.
   Reads the pruned #p2-trajectory-data payload (generated from seed-0 diagnostics)
   and renders loop-by-loop readouts, attention bars and a PCA trajectory chart.
   No network requests; theme-aware via AtlasCharts. */
(function () {
  "use strict";

  var ROLE_BY_TARGET = {
    looped_adaptive_aux: "cot",
    looped_adaptive: "std_c",
    looped_r8: "looped",
    looped_r8_aux: "olive",
    hrt: "neutral"
  };

  function $(id) {
    return document.getElementById(id);
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function pct(x, digits) {
    if (x === null || x === undefined || isNaN(Number(x))) return "—";
    return (Number(x) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function fixed(x, digits) {
    if (x === null || x === undefined || isNaN(Number(x))) return "—";
    return Number(x).toFixed(digits);
  }

  function iterate(table, start, n) {
    var cur = start;
    for (var i = 0; i < n; i++) cur = table[cur];
    return cur;
  }

  function valueName(v) {
    if (v === null || v === undefined) return "—";
    return "VALUE(" + v + ")";
  }

  function exampleLabel(ex) {
    var cyc = ex.cycle || {};
    var kind = cyc.on_cycle ? "on cycle" : "tail " + cyc.tail_len;
    return ex.uid + " · " + String(ex.split).toUpperCase() + " · k=" + ex.k + " · " + kind;
  }

  function init() {
    var el = $("p2-trajectory-data");
    var root = $("traj-explorer");
    if (!el || !root) return;
    var payload;
    try {
      payload = JSON.parse(el.textContent || "{}");
    } catch (err) {
      root.classList.add("is-error");
      return;
    }
    if (!payload || !payload.targets || !payload.target_order || !payload.target_order.length) return;

    var state = {
      target: payload.target_order.indexOf("looped_adaptive_aux") >= 0 ? "looped_adaptive_aux" : payload.target_order[0],
      exampleIdx: 0,
      loop: 1,
      playing: false,
      timer: null
    };

    var targetSel = $("traj-target-select");
    var exampleSel = $("traj-example-select");
    var slider = $("traj-loop-slider");
    var loopOut = $("traj-loop-out");
    var loopBadge = $("traj-loop-badge");
    var prevBtn = $("traj-prev");
    var nextBtn = $("traj-next");
    var playBtn = $("traj-play");
    var resetBtn = $("traj-reset");
    var live = $("traj-live");

    function targetData() {
      return payload.targets[state.target];
    }

    function currentExample() {
      var td = targetData();
      return td.examples[clamp(state.exampleIdx, 0, td.examples.length - 1)];
    }

    function currentLoop() {
      var ex = currentExample();
      var idx = clamp(state.loop, 1, ex.loops.length) - 1;
      return ex.loops[idx];
    }

    function fillTargets() {
      targetSel.innerHTML = "";
      payload.target_order.forEach(function (tid) {
        var opt = document.createElement("option");
        opt.value = tid;
        opt.textContent = payload.targets[tid].label;
        targetSel.appendChild(opt);
      });
      targetSel.value = state.target;
    }

    function fillExamples() {
      var td = targetData();
      exampleSel.innerHTML = "";
      td.examples.forEach(function (ex, idx) {
        var opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = exampleLabel(ex);
        exampleSel.appendChild(opt);
      });
      exampleSel.value = String(state.exampleIdx);
    }

    function stopPlay() {
      state.playing = false;
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
      if (playBtn) {
        playBtn.textContent = "Play";
        playBtn.setAttribute("aria-pressed", "false");
      }
    }

    function startPlay() {
      var tMax = targetData().t_max;
      if (state.loop >= tMax) state.loop = 1;
      state.playing = true;
      if (playBtn) {
        playBtn.textContent = "Pause";
        playBtn.setAttribute("aria-pressed", "true");
      }
      render();
      state.timer = setInterval(function () {
        var max = targetData().t_max;
        if (state.loop >= max) {
          stopPlay();
          return;
        }
        state.loop += 1;
        render();
      }, 650);
    }

    function renderContext(td, ex) {
      var meta = $("traj-meta");
      if (meta) {
        meta.textContent =
          "Example " + ex.uid + " · split " + String(ex.split).toUpperCase() + " · index " + ex.index +
          " · start s = " + ex.start + " · k = " + ex.k;
      }
      var head = $("traj-table-head");
      var row = $("traj-table-row");
      if (head && row) {
        head.innerHTML = "";
        row.innerHTML = "";
        var th0 = document.createElement("th");
        th0.scope = "col";
        th0.textContent = "x";
        head.appendChild(th0);
        var td0 = document.createElement("th");
        td0.scope = "row";
        td0.textContent = "f(x)";
        row.appendChild(td0);
        for (var x = 0; x < 6; x++) {
          var th = document.createElement("th");
          th.scope = "col";
          th.textContent = String(x);
          head.appendChild(th);
          var cell = document.createElement("td");
          cell.textContent = String(ex.table[x]);
          cell.dataset.x = String(x);
          row.appendChild(cell);
        }
      }
      var cyc = ex.cycle || {};
      var targetVal = iterate(ex.table, ex.start, ex.k);
      var cycNote = $("traj-cycle-note");
      if (cycNote) {
        cycNote.textContent =
          "Orbit: tail " + cyc.tail_len + ", cycle length " + cyc.cycle_len +
          " (" + (cyc.on_cycle ? "start lies on the cycle" : "start lies in the tail") +
          "); target f^k(s) = " + valueName(targetVal) + ".";
      }
      var strip = $("traj-trajectory-strip");
      if (strip) {
        strip.innerHTML = "";
        var lim = Math.min(ex.trajectory.length - 1, td.t_max);
        for (var t = 0; t <= lim; t++) {
          var step = document.createElement("span");
          step.className = "traj-step";
          step.setAttribute("role", "listitem");
          if (t === state.loop) step.classList.add("is-current");
          if (t === ex.k) step.classList.add("is-target");
          if (t > ex.k) step.classList.add("is-beyond-k");
          step.dataset.t = String(t);
          step.title = "x_" + t + " = f^" + t + "(s) = VALUE(" + ex.trajectory[t] + ")";
          var lab = document.createElement("span");
          lab.className = "traj-step-t";
          lab.textContent = "x" + t;
          var val = document.createElement("span");
          val.className = "traj-step-v";
          val.textContent = String(ex.trajectory[t]);
          step.appendChild(lab);
          step.appendChild(val);
          if (t === ex.k) {
            var mark = document.createElement("span");
            mark.className = "traj-step-k";
            mark.textContent = "k";
            step.appendChild(mark);
          }
          strip.appendChild(step);
          if (t < lim) {
            var arrow = document.createElement("span");
            arrow.className = "traj-step-arrow";
            arrow.setAttribute("aria-hidden", "true");
            arrow.textContent = "→";
            strip.appendChild(arrow);
          }
        }
      }
      var tnote = $("traj-target-note");
      if (tnote) {
        tnote.textContent =
          "Trajectory shows x_0 through x_" + td.t_max + ". Target is x_k with k = " + ex.k +
          (ex.k > td.t_max ? " (beyond the extracted loop horizon)." : ".");
      }
    }

    function renderReadout(td, ex, lp) {
      var t = lp.t;
      var tMax = td.t_max;
      if (loopOut) loopOut.textContent = "t = " + t + " / " + tMax;
      if (loopBadge) {
        loopBadge.textContent = "t = " + t + (lp.within_k ? " · within k" : " · beyond k");
        loopBadge.classList.toggle("is-beyond", !lp.within_k);
      }
      if (slider) slider.value = String(t);

      var predEl = $("traj-stat-pred");
      var truthEl = $("traj-stat-truth");
      if (predEl) {
        predEl.textContent = valueName(lp.pred);
        predEl.classList.toggle("is-correct", !!lp.correct);
        predEl.classList.toggle("is-wrong", !lp.correct);
      }
      if (truthEl) {
        truthEl.textContent = "true x_" + t + " = " + valueName(lp.x_t) + " · " + (lp.correct ? "correct" : "incorrect");
      }
      var probEl = $("traj-stat-prob");
      if (probEl) probEl.textContent = pct(lp.value_prob) + " / " + pct(lp.full_prob);

      var pointerEl = $("traj-stat-pointer");
      var alignedEl = $("traj-stat-aligned");
      if (pointerEl) pointerEl.textContent = "x=" + lp.pointer + " → f(x)=" + ex.table[lp.pointer];
      if (alignedEl) {
        var nAl = (lp.aligned || []).filter(Boolean).length;
        var argmaxTxt = (lp.attn_argmax || []).map(function (v) { return "x" + v; }).join(", ");
        alignedEl.textContent = "aligned heads " + nAl + "/" + (lp.aligned || []).length + " · argmax " + argmaxTxt;
      }
      var normEl = $("traj-stat-norm");
      var cosEl = $("traj-stat-cos");
      if (normEl) normEl.textContent = "‖h‖=" + fixed(lp.hidden_norm, 2) + " · Δ=" + fixed(lp.delta_norm, 2) + " (rel " + fixed(lp.delta_rel_norm, 2) + ")";
      if (cosEl) cosEl.textContent = lp.cos_prev === null || lp.cos_prev === undefined ? "t=1: baseline embedding state" : "cos(h_" + t + ", h_" + (t - 1) + ") = " + fixed(lp.cos_prev, 3);

      var ref = $("traj-mean-ref");
      if (ref) {
        var ll = (td.mean_ll || []).filter(function (r) { return r.t === t; })[0];
        var pr = (td.mean_probe || []).filter(function (r) { return r.t === t; })[0];
        var at = (td.mean_attn || []).filter(function (r) { return r.t === t; })[0];
        var parts = [];
        parts.push("Target mean at this loop:");
        if (ll && ll.acc !== null && ll.n > 0) parts.push("logit lens " + pct(ll.acc) + " (n=" + ll.n + ", k≥t)");
        else parts.push("logit lens n=0 (no IID k≥t)");
        if (pr && pr.test !== null && pr.status === "ok") parts.push("probe " + pct(pr.test) + " (n_test=" + (pr.n_test !== null && pr.n_test !== undefined ? pr.n_test : pr.n) + ")");
        else parts.push("probe skipped");
        if (at && at.mean !== null) parts.push("mean-head pointer alignment " + pct(at.mean) + (at.any !== null ? " (any head " + pct(at.any) + ")" : ""));
        ref.textContent = parts.join(" · ");
      }

      var meta = $("traj-meta");
      if (meta) {
        // Keep context; no-op hook for possible extension.
      }

      // Highlight the pointer column in the function table.
      var row = $("traj-table-row");
      if (row) {
        Array.prototype.forEach.call(row.querySelectorAll("td[data-x]"), function (cell) {
          cell.classList.toggle("is-pointer", Number(cell.dataset.x) === lp.pointer);
        });
      }
    }

    function renderAttention(td, ex, lp) {
      var wrap = $("traj-attention-bars");
      if (!wrap) return;
      wrap.innerHTML = "";
      var headRow = document.createElement("div");
      headRow.className = "traj-attn-row traj-attn-row--head";
      var h0 = document.createElement("span");
      h0.className = "traj-attn-headlabel";
      h0.textContent = "head";
      headRow.appendChild(h0);
      for (var x = 0; x < 6; x++) {
        var lab = document.createElement("span");
        lab.className = "traj-attn-col";
        lab.textContent = "x=" + x;
        if (x === lp.pointer) lab.classList.add("is-pointer");
        headRow.appendChild(lab);
      }
      wrap.appendChild(headRow);

      var masses = lp.attn_table_mass || [];
      for (var h = 0; h < masses.length; h++) {
        var row = document.createElement("div");
        row.className = "traj-attn-row";
        row.dataset.head = String(h);
        var hl = document.createElement("span");
        hl.className = "traj-attn-headlabel";
        var aligned = !!(lp.aligned && lp.aligned[h]);
        hl.textContent = "H" + h;
        hl.title = aligned ? "Head " + h + " argmax matches the pointer" : "Head " + h + " argmax does not match the pointer";
        if (aligned) hl.classList.add("is-aligned");
        row.appendChild(hl);
        for (var pos = 0; pos < 6; pos++) {
          var v = Number(masses[h][pos] || 0);
          var cell = document.createElement("span");
          cell.className = "traj-attn-cell";
          cell.dataset.pos = String(pos);
          cell.title = "Head " + h + ", table x=" + pos + ": " + pct(v, 1);
          cell.setAttribute("aria-label", "Head " + h + " table input " + pos + " attention " + pct(v, 1));
          if (pos === lp.pointer) cell.classList.add("is-pointer");
          if (lp.attn_argmax && lp.attn_argmax[h] === pos) cell.classList.add("is-argmax");
          var bar = document.createElement("span");
          bar.className = "traj-attn-bar";
          var fill = document.createElement("i");
          fill.style.height = Math.max(2, Math.min(100, v * 100)) + "%";
          bar.appendChild(fill);
          cell.appendChild(bar);
          var num = document.createElement("span");
          num.className = "traj-attn-num";
          num.textContent = v >= 0.1 ? v.toFixed(2) : v > 0.001 ? v.toFixed(3) : "0";
          cell.appendChild(num);
          row.appendChild(cell);
        }
        wrap.appendChild(row);
      }
    }

    function drawPca() {
      var elPlot = $("traj-pca-plot");
      if (!elPlot || !window.Plotly || !window.AtlasCharts) return;
      var td = targetData();
      var ex = currentExample();
      var lp = currentLoop();
      var c = window.AtlasCharts.palette();
      var role = ROLE_BY_TARGET[state.target] || "neutral";
      var mainColor = c[role] || c.ink;
      var bgColor = window.AtlasCharts.withAlpha(c.neutral, 0.22);
      var traces = [];

      // Background trajectories: all selected examples for the active target.
      var bgX = [];
      var bgY = [];
      td.examples.forEach(function (e) {
        if (!e.pca || !e.pca.length) return;
        // Build a continuous polyline with null separators instead of extra traces.
        e.pca.forEach(function (pt, idx) {
          bgX.push(pt[0]);
          bgY.push(pt[1]);
          if (idx < e.pca.length - 1) { bgX.push(null); bgY.push(null); }
        });
        bgX.push(null); bgY.push(null);
      });
      traces.push({
        x: bgX,
        y: bgY,
        mode: "lines",
        type: "scatter",
        hoverinfo: "skip",
        line: { color: bgColor, width: 1.1 },
        showlegend: false
      });

      // Selected example trajectory.
      var sx = ex.pca.map(function (pt) { return pt[0]; });
      var sy = ex.pca.map(function (pt) { return pt[1]; });
      var custom = ex.pca.map(function (pt, idx) {
        var t = idx + 1;
        return [ex.uid, t, valueName(ex.trajectory[t]), ex.trajectory[t], ex.loops[idx] ? ex.loops[idx].correct : null];
      });
      traces.push({
        x: sx,
        y: sy,
        mode: "lines+markers",
        type: "scatter",
        name: "selected trajectory",
        line: { color: mainColor, width: 2.4 },
        marker: { color: mainColor, size: 6, line: { color: c.card, width: 1 } },
        customdata: custom,
        hovertemplate: "<b>%{customdata[0]} · t=%{customdata[1]}</b><br>true x_t = %{customdata[2]}<br>logit lens correct: %{customdata[4]}<extra></extra>",
        showlegend: false
      });

      // Current loop marker.
      var cidx = lp.t - 1;
      if (cidx >= 0 && cidx < ex.pca.length) {
        traces.push({
          x: [ex.pca[cidx][0]],
          y: [ex.pca[cidx][1]],
          mode: "markers+text",
          type: "scatter",
          text: ["t=" + lp.t],
          textposition: "top center",
          textfont: { size: 10, color: c.ink, family: window.AtlasCharts.SANS },
          marker: { color: mainColor, size: 13, symbol: "diamond", line: { color: c.card, width: 1.5 } },
          hoverinfo: "skip",
          showlegend: false
        });
      }

      var layout = {
        height: 330,
        margin: { l: 48, r: 14, t: 22, b: 44 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: window.AtlasCharts.SANS, size: 11, color: c.ink },
        hoverlabel: { bgcolor: c.card, bordercolor: c.ruleStrong, font: { family: window.AtlasCharts.SANS, size: 12, color: c.ink } },
        showlegend: false,
        xaxis: {
          title: { text: "PC1 (" + pct(td.pca_evr[0], 1) + " var)", font: { size: 11, color: c.ink2 } },
          gridcolor: c.grid, zerolinecolor: c.grid, linecolor: c.ruleStrong,
          tickfont: { size: 10, color: c.muted }
        },
        yaxis: {
          title: { text: "PC2 (" + pct(td.pca_evr[1], 1) + " var)", font: { size: 11, color: c.ink2 } },
          gridcolor: c.grid, zerolinecolor: c.grid, linecolor: c.ruleStrong,
          tickfont: { size: 10, color: c.muted }
        }
      };
      window.AtlasCharts.drawThemed(elPlot, traces, layout, { displayModeBar: false, responsive: true });
      var pcaNote = $("traj-pca-note");
      if (pcaNote) {
        pcaNote.textContent =
          td.label + " · PCA of QUERY residual states after loops 1–" + td.t_max +
          " · PC1+PC2 explain " + pct(td.pca_evr[0] + td.pca_evr[1], 1) +
          " (EV " + fixed(td.pca_evr[0], 3) + ", " + fixed(td.pca_evr[1], 3) + ") · grey = all " + td.examples.length + " selected examples.";
      }
    }

    function render() {
      var td = targetData();
      state.exampleIdx = clamp(state.exampleIdx, 0, td.examples.length - 1);
      state.loop = clamp(state.loop, 1, td.t_max);
      var ex = currentExample();
      var lp = currentLoop();
      if (slider) {
        slider.max = String(td.t_max);
        slider.value = String(state.loop);
      }
      if (exampleSel) exampleSel.value = String(state.exampleIdx);
      renderContext(td, ex);
      renderReadout(td, ex, lp);
      renderAttention(td, ex, lp);
      drawPca();
      if (live) {
        live.textContent =
          "Target " + td.short + "; example " + ex.uid + " (k=" + ex.k + "); loop t=" + state.loop +
          "/" + td.t_max + "; logit lens " + valueName(lp.pred) + " vs true " + valueName(lp.x_t) +
          " (" + (lp.correct ? "correct" : "incorrect") + ").";
      }
    }

    // Events
    targetSel.addEventListener("change", function () {
      stopPlay();
      state.target = targetSel.value;
      state.exampleIdx = 0;
      state.loop = 1;
      fillExamples();
      render();
    });
    exampleSel.addEventListener("change", function () {
      stopPlay();
      state.exampleIdx = Number(exampleSel.value) || 0;
      state.loop = 1;
      render();
    });
    slider.addEventListener("input", function () {
      stopPlay();
      state.loop = Number(slider.value) || 1;
      render();
    });
    prevBtn.addEventListener("click", function () {
      stopPlay();
      state.loop = clamp(state.loop - 1, 1, targetData().t_max);
      render();
    });
    nextBtn.addEventListener("click", function () {
      stopPlay();
      state.loop = clamp(state.loop + 1, 1, targetData().t_max);
      render();
    });
    playBtn.addEventListener("click", function () {
      if (state.playing) stopPlay();
      else startPlay();
    });
    resetBtn.addEventListener("click", function () {
      stopPlay();
      state.loop = 1;
      state.exampleIdx = 0;
      if (exampleSel) exampleSel.value = "0";
      render();
    });

    // Theme redraw for the explorer chart.
    if (window.AtlasCharts) {
      window.AtlasCharts.register("explorer:pca", drawPca);
    }

    fillTargets();
    fillExamples();
    render();
    root.classList.add("is-ready");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
