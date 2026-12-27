/* Shared Plotly styling + lifecycle for the interactive paper.
   All charts are rendered from inlined data with the inlined local Plotly bundle.
   No network requests, no modebar clutter, dark-mode aware. */
(function () {
  "use strict";

  var SANS = '"Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif';

  var THEMES = {
    light: {
      ink: "#1d2427",
      ink2: "#363e41",
      muted: "#68645c",
      faint: "#8c877c",
      card: "#fbf8f1",
      paper: "#f5f0e6",
      card2: "#f1ebde",
      rule: "#d9d0bf",
      ruleStrong: "#b8ad98",
      grid: "#e6ded0",
      looped: "#3d5a98",
      std_c: "#117873",
      std_p: "#b4761c",
      cot: "#9f4c3c",
      neutral: "#7c776e",
      olive: "#6f7d3f",
      accent: "#35528f",
      accentInk: "#263d6e",
      teal: "#0f7772",
      tealSoft: "#deefec",
      amber: "#a96a12",
      rust: "#9d493a",
      rustSoft: "#f4e2dc",
      accentSoft: "#e4e9f4"
    },
    dark: {
      ink: "#ece6d9",
      ink2: "#cfc9bc",
      muted: "#a19b8f",
      faint: "#7e7a72",
      card: "#1c2226",
      paper: "#15191c",
      card2: "#242a2f",
      rule: "#343b3f",
      ruleStrong: "#50585c",
      grid: "#2a3135",
      looped: "#9bb3ea",
      std_c: "#67c4ba",
      std_p: "#e1ad5d",
      cot: "#e08e7c",
      neutral: "#a19b8f",
      olive: "#b3c47a",
      accent: "#9bb3ea",
      accentInk: "#c5d4f6",
      teal: "#67c4ba",
      tealSoft: "#13302e",
      amber: "#e1ad5d",
      rust: "#e08e7c",
      rustSoft: "#38211c",
      accentSoft: "#1f2a41"
    }
  };

  var PLOT_CONFIG = {
    displayModeBar: false,
    displaylogo: false,
    responsive: true,
    scrollZoom: false,
    doubleClick: false,
    showTips: false
  };

  var registry = Object.create(null);

  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function palette() {
    return THEMES[currentTheme()];
  }

  function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function withThemeAlpha(hex, alpha) {
    var h = String(hex || "").replace("#", "");
    if (h.length === 3) {
      h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    }
    if (!/^[0-9a-fA-F]{6}$/.test(h)) return hex;
    var r = parseInt(h.slice(0, 2), 16);
    var g = parseInt(h.slice(2, 4), 16);
    var b = parseInt(h.slice(4, 6), 16);
    return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
  }

  function themeFigure(fig) {
    var c = palette();
    var out = clone(fig);
    var layout = out.layout || {};
    layout.paper_bgcolor = "rgba(0,0,0,0)";
    layout.plot_bgcolor = "rgba(0,0,0,0)";
    layout.font = Object.assign({}, layout.font || {}, {
      family: SANS,
      color: c.ink
    });
    layout.hoverlabel = Object.assign({}, layout.hoverlabel || {}, {
      bgcolor: c.card,
      bordercolor: c.ruleStrong,
      font: { family: SANS, size: 12, color: c.ink }
    });
    if (layout.legend) {
      var lg = Array.isArray(layout.legend) ? layout.legend : [layout.legend];
      lg.forEach(function (l) {
        l.bgcolor = "rgba(0,0,0,0)";
        l.font = Object.assign({}, l.font || {}, { color: c.ink2 });
      });
    }
    ["xaxis", "yaxis", "xaxis2", "yaxis2"].forEach(function (key) {
      var ax = layout[key];
      if (!ax) return;
      var originalGrid = ax.gridcolor;
      if (originalGrid !== "rgba(0,0,0,0)") ax.gridcolor = c.grid;
      else ax.gridcolor = "rgba(0,0,0,0)";
      if (ax.zerolinecolor && ax.zerolinecolor !== "rgba(0,0,0,0)") ax.zerolinecolor = c.grid;
      if (ax.linecolor) ax.linecolor = c.ruleStrong;
      ax.tickfont = Object.assign({}, ax.tickfont || {}, { color: c.muted });
      if (ax.title && typeof ax.title === "object") {
        ax.title.font = Object.assign({}, ax.title.font || {}, { color: c.ink2 });
      }
    });
    if (Array.isArray(layout.annotations)) {
      layout.annotations.forEach(function (a) {
        if (!a.font) a.font = {};
        a.font.color = c.muted;
        if (a.arrowcolor) a.arrowcolor = c.muted;
      });
    }
    if (Array.isArray(layout.shapes)) {
      layout.shapes.forEach(function (s) {
        if (s.line) {
          s.line.color = c.ruleStrong;
        }
      });
    }
    (out.data || []).forEach(function (tr) {
      var meta = tr.meta || {};
      if (Array.isArray(meta.point_roles)) {
        tr.marker = tr.marker || {};
        tr.marker.color = meta.point_roles.map(function (role) {
          return c[role] || c.ink;
        });
        if (tr.marker.line) {
          tr.marker.line.color = c.card;
        }
      } else if (meta.role) {
        var col = c[meta.role] || meta.role;
        tr.marker = tr.marker || {};
        tr.marker.color = col;
        if (tr.marker.line) tr.marker.line.color = c.card;
        if (tr.line) tr.line.color = col;
      }
      if (tr.textfont) {
        tr.textfont = Object.assign({}, tr.textfont, { color: c.muted });
      }
    });
    out.layout = layout;
    return out;
  }

  function drawThemed(el, data, layout, config) {
    if (!el || !window.Plotly) return;
    var fig = themeFigure({ data: data, layout: layout });
    Plotly.react(el, fig.data, fig.layout, Object.assign({}, PLOT_CONFIG, config || {}));
  }

  function register(id, drawFn) {
    registry[id] = drawFn;
  }

  function redrawAll() {
    Object.keys(registry).forEach(function (id) {
      try {
        registry[id]();
      } catch (err) {
        // A single chart failure should never stall the rest of the paper.
        if (window.console && console.error) console.error("[atlas] chart redraw failed:", id, err);
      }
    });
  }

  function initStaticCharts() {
    var figures = window.ATLAS_FIGURES || {};
    var nodes = document.querySelectorAll("[data-figure]");
    Array.prototype.forEach.call(nodes, function (el) {
      var key = el.getAttribute("data-figure");
      var fig = figures[key];
      if (!fig) return;
      register("static:" + key, function () {
        drawThemed(el, fig.data, fig.layout, PLOT_CONFIG);
      });
      registry["static:" + key]();
    });
  }

  window.addEventListener("atlas:theme", function () {
    redrawAll();
  });

  window.AtlasCharts = {
    SANS: SANS,
    PLOT_CONFIG: PLOT_CONFIG,
    palette: palette,
    currentTheme: currentTheme,
    withAlpha: withThemeAlpha,
    themeFigure: themeFigure,
    drawThemed: drawThemed,
    register: register,
    redrawAll: redrawAll
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initStaticCharts);
  } else {
    initStaticCharts();
  }
})();
