/* Paper-level interactions: theme toggle, reading/TOC progress, tooltips,
   tabs, sortable tables, print preparation. Vanilla JS, no dependencies. */
(function () {
  "use strict";

  function $(sel, root) {
    return (root || document).querySelector(sel);
  }

  function $$(sel, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(sel));
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  var reducedMotion = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : { matches: false };

  /* ---------------------------------------------------------------------
     Theme
     --------------------------------------------------------------------- */
  function storedTheme() {
    try {
      var t = localStorage.getItem("atlas-theme");
      return t === "dark" || t === "light" ? t : null;
    } catch (e) {
      return null;
    }
  }

  function applyTheme(theme, persist) {
    var next = theme === "dark" ? "dark" : "light";
    var current = document.documentElement.getAttribute("data-theme") || "light";
    document.documentElement.setAttribute("data-theme", next);
    var btn = $("#theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", next === "dark" ? "true" : "false");
      btn.setAttribute("aria-label", next === "dark" ? "Switch to light theme" : "Switch to dark theme");
    }
    if (persist) {
      try {
        localStorage.setItem("atlas-theme", next);
      } catch (e) {
        /* private mode or file restrictions: theme still applies for this page */
      }
    }
    if (next !== current || !btn || !btn.dataset.initialized) {
      window.dispatchEvent(new CustomEvent("atlas:theme", { detail: { theme: next } }));
      if (btn) btn.dataset.initialized = "1";
    }
  }

  function initTheme() {
    var initial = document.documentElement.getAttribute("data-theme") || storedTheme() || "light";
    document.documentElement.setAttribute("data-theme", initial);
    var btn = $("#theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", initial === "dark" ? "true" : "false");
      btn.setAttribute("aria-label", initial === "dark" ? "Switch to light theme" : "Switch to dark theme");
      btn.addEventListener("click", function () {
        var cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
        applyTheme(cur === "dark" ? "light" : "dark", true);
      });
    }
    var printBtn = $("#print-button");
    if (printBtn) {
      printBtn.addEventListener("click", function () {
        window.print();
      });
    }
  }

  /* ---------------------------------------------------------------------
     Reading progress + table of contents progress
     --------------------------------------------------------------------- */
  function initProgress() {
    var bar = $("#read-progress-bar");
    var wrap = $("#read-progress");
    var tocPercent = $("#toc-percent");
    var mobilePercent = $("#mobile-toc-percent");
    var tocLinks = $$("[data-toc-target]");
    var mobileLinks = $$(".mobile-toc-link");
    var sections = $$("[data-toc-section]");
    var exhibitLinks = $$(".toc-sub-link");

    var activeId = null;
    var activeExhibit = null;
    var ticking = false;

    function update() {
      ticking = false;
      var doc = document.documentElement;
      var vh = window.innerHeight || doc.clientHeight;
      var y = window.scrollY || doc.scrollTop || 0;
      var max = Math.max(1, doc.scrollHeight - vh);
      var pct = clamp(y / max, 0, 1);
      if (bar) bar.style.width = (pct * 100).toFixed(2) + "%";
      if (wrap) wrap.setAttribute("aria-valuenow", String(Math.round(pct * 100)));
      var pctLabel = Math.round(pct * 100) + "%";
      if (tocPercent) tocPercent.textContent = pctLabel;
      if (mobilePercent) mobilePercent.textContent = pctLabel;

      // Active top-level section: last heading that has crossed 32% of the viewport.
      var nextActive = sections.length ? sections[0].id : null;
      var threshold = vh * 0.32;
      sections.forEach(function (sec) {
        var r = sec.getBoundingClientRect();
        if (r.top <= threshold) nextActive = sec.id;
      });
      if (y + vh >= doc.scrollHeight - 4 && sections.length) {
        nextActive = sections[sections.length - 1].id;
      }
      if (nextActive !== activeId) {
        activeId = nextActive;
        tocLinks.forEach(function (a) {
          var on = a.getAttribute("data-toc-target") === activeId;
          a.classList.toggle("is-active", on);
          if (on) a.setAttribute("aria-current", "location");
          else a.removeAttribute("aria-current");
        });
        mobileLinks.forEach(function (a) {
          if (a.classList.contains("mobile-toc-link") && !a.classList.contains("mobile-toc-sub")) {
            var on = a.getAttribute("href") === "#" + activeId;
            a.classList.toggle("is-active", on);
            if (on) a.setAttribute("aria-current", "location");
            else a.removeAttribute("aria-current");
          }
        });
      }

      // Per-section mini progress bars in the desktop TOC.
      sections.forEach(function (sec) {
        var fill = document.querySelector('[data-toc-progress="' + sec.id + '"]');
        if (!fill) return;
        var r = sec.getBoundingClientRect();
        var local = clamp((vh - r.top) / Math.max(1, r.height + vh * 0.15), 0, 1);
        fill.style.width = (local * 100).toFixed(1) + "%";
      });

      // Active exhibit sub-link.
      var exhibits = $$("[data-exhibit]");
      var nextExhibit = null;
      exhibits.forEach(function (ex) {
        var r = ex.getBoundingClientRect();
        if (r.top <= vh * 0.32) nextExhibit = ex.id;
      });
      if (nextExhibit !== activeExhibit) {
        activeExhibit = nextExhibit;
        exhibitLinks.forEach(function (a) {
          var on = a.getAttribute("href") === "#" + activeExhibit;
          a.classList.toggle("is-active", on);
          if (on) a.setAttribute("aria-current", "location");
          else a.removeAttribute("aria-current");
        });
      }
    }

    function requestUpdate() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(update);
    }

    window.addEventListener("scroll", requestUpdate, { passive: true });
    window.addEventListener("resize", requestUpdate);
    window.addEventListener("load", requestUpdate);
    update();

    // Close the mobile TOC after choosing a destination.
    var mobile = $("#mobile-toc");
    if (mobile) {
      $$("a", mobile).forEach(function (a) {
        a.addEventListener("click", function () {
          mobile.removeAttribute("open");
        });
      });
    }
  }

  /* ---------------------------------------------------------------------
     Tooltips (reusable, hover/focus/click, pinned on click for .term)
     --------------------------------------------------------------------- */
  function initTooltips() {
    var triggers = $$("[data-tip]");
    if (!triggers.length) return;
    var pop = document.createElement("div");
    pop.className = "tooltip-pop";
    pop.id = "atlas-tooltip";
    pop.setAttribute("role", "tooltip");
    document.body.appendChild(pop);

    var current = null;
    var pinned = false;
    var hideTimer = null;

    function position(el) {
      pop.style.left = "0px";
      pop.style.top = "0px";
      var r = el.getBoundingClientRect();
      var pr = pop.getBoundingClientRect();
      var left = r.left + r.width / 2 - pr.width / 2;
      left = clamp(left, 8, Math.max(8, window.innerWidth - pr.width - 8));
      var top = r.bottom + 8;
      if (top + pr.height > window.innerHeight - 8) {
        top = r.top - pr.height - 8;
      }
      pop.style.left = Math.round(left) + "px";
      pop.style.top = Math.round(Math.max(8, top)) + "px";
    }

    function show(el) {
      var text = el.getAttribute("data-tip");
      if (!text) return;
      clearTimeout(hideTimer);
      current = el;
      pop.textContent = text;
      pop.classList.add("is-open");
      el.setAttribute("aria-describedby", pop.id);
      if (el.classList.contains("term")) el.setAttribute("aria-expanded", "true");
      position(el);
    }

    function hide() {
      if (!current) return;
      pop.classList.remove("is-open");
      var el = current;
      current = null;
      if (el.classList.contains("term")) el.setAttribute("aria-expanded", "false");
    }

    triggers.forEach(function (el) {
      if (el.classList.contains("term")) {
        if (!el.getAttribute("type")) el.setAttribute("type", "button");
        el.setAttribute("aria-expanded", "false");
      }
      el.addEventListener("pointerenter", function () {
        clearTimeout(hideTimer);
        show(el);
      });
      el.addEventListener("pointerleave", function () {
        if (pinned && current === el) return;
        hideTimer = setTimeout(function () {
          if (!pinned) hide();
        }, 100);
      });
      el.addEventListener("focus", function () {
        show(el);
      });
      el.addEventListener("blur", function () {
        if (!pinned) hide();
      });
      el.addEventListener("click", function (e) {
        if (el.classList.contains("term")) {
          e.preventDefault();
          if (pinned && current === el) {
            pinned = false;
            hide();
          } else {
            pinned = true;
            show(el);
          }
        } else {
          // Citation/profile links still navigate; hide the transient tooltip.
          pinned = false;
          hide();
        }
      });
      el.addEventListener("keydown", function (e) {
        if (e.key === "Escape") {
          pinned = false;
          hide();
          if (el.blur) el.blur();
        }
      });
    });

    document.addEventListener("click", function (e) {
      if (!e.target.closest("[data-tip]") && !e.target.closest(".tooltip-pop")) {
        pinned = false;
        hide();
      }
    });

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && current) {
        pinned = false;
        hide();
      }
    });

    window.addEventListener("scroll", function () {
      if (current) position(current);
    }, { passive: true });
    window.addEventListener("resize", function () {
      if (current) position(current);
    });
  }

  /* ---------------------------------------------------------------------
     Tabs (WAI-ARIA tab pattern: click + arrow keys)
     --------------------------------------------------------------------- */
  function initTabs() {
    $$("[data-tabs]").forEach(function (root) {
      var tabs = $$('[role="tab"]', root);
      if (!tabs.length) return;
      function activate(tab, focus) {
        tabs.forEach(function (t) {
          var selected = t === tab;
          t.setAttribute("aria-selected", selected ? "true" : "false");
          t.setAttribute("tabindex", selected ? "0" : "-1");
          var panel = document.getElementById(t.getAttribute("aria-controls"));
          if (panel) panel.hidden = !selected;
        });
        if (focus) tab.focus();
      }
      tabs.forEach(function (tab, idx) {
        tab.addEventListener("click", function () {
          activate(tab, false);
        });
        tab.addEventListener("keydown", function (e) {
          var next = null;
          if (e.key === "ArrowRight" || e.key === "ArrowDown") next = tabs[(idx + 1) % tabs.length];
          else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = tabs[(idx - 1 + tabs.length) % tabs.length];
          else if (e.key === "Home") next = tabs[0];
          else if (e.key === "End") next = tabs[tabs.length - 1];
          if (next) {
            e.preventDefault();
            activate(next, true);
          }
        });
      });
      // Normalize initial state (first tab selected unless template already set one).
      var initial = tabs.filter(function (t) {
        return t.getAttribute("aria-selected") === "true";
      })[0] || tabs[0];
      activate(initial, false);
    });
  }

  /* ---------------------------------------------------------------------
     Sortable tables (optional enhancement; headers are real buttons)
     --------------------------------------------------------------------- */
  function initSortableTables() {
    $$("table[data-sortable]").forEach(function (table) {
      var tbody = table.tBodies[0];
      if (!tbody) return;
      var headers = $$("thead th[data-sort-key]", table);
      headers.forEach(function (th) {
        var btn = $("button", th);
        if (!btn) return;
        btn.addEventListener("click", function () {
          var col = th.cellIndex;
          var type = th.getAttribute("data-sort-type") || "text";
          var current = th.getAttribute("aria-sort");
          var dir = current === "ascending" ? "descending" : "ascending";
          headers.forEach(function (other) {
            if (other !== th) other.removeAttribute("aria-sort");
          });
          th.setAttribute("aria-sort", dir);

          var rows = $$("tbody tr", table).map(function (tr, index) {
            return { tr: tr, index: index };
          });
          rows.sort(function (a, b) {
            var ca = a.tr.cells[col];
            var cb = b.tr.cells[col];
            var va = ca ? (ca.getAttribute("data-sort") !== null ? ca.getAttribute("data-sort") : ca.textContent.trim()) : "";
            var vb = cb ? (cb.getAttribute("data-sort") !== null ? cb.getAttribute("data-sort") : cb.textContent.trim()) : "";
            var cmp = 0;
            if (type === "number") {
              var na = parseFloat(va);
              var nb = parseFloat(vb);
              if (isNaN(na)) na = -Infinity;
              if (isNaN(nb)) nb = -Infinity;
              cmp = na === nb ? 0 : na < nb ? -1 : 1;
            } else {
              cmp = String(va).localeCompare(String(vb), undefined, { numeric: true, sensitivity: "base" });
            }
            if (cmp === 0) return a.index - b.index; // stable tie-break: keep original order in both directions
            return dir === "ascending" ? cmp : -cmp;
          });
          rows.forEach(function (r) {
            tbody.appendChild(r.tr);
          });
        });
      });
    });
  }

  /* ---------------------------------------------------------------------
     Print: open collapsibles, then restore after printing
     --------------------------------------------------------------------- */
  function initPrint() {
    var opened = [];
    window.addEventListener("beforeprint", function () {
      opened = [];
      $$("details").forEach(function (d) {
        if (!d.open) {
          d.open = true;
          opened.push(d);
        }
      });
    });
    window.addEventListener("afterprint", function () {
      opened.forEach(function (d) {
        d.open = false;
      });
      opened = [];
    });
  }

  function init() {
    initTheme();
    initProgress();
    initTooltips();
    initTabs();
    initSortableTables();
    initPrint();
    // Expose a tiny API for the exhibits (and the validation harness).
    window.AtlasPaper = {
      reducedMotion: reducedMotion,
      clamp: clamp
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
