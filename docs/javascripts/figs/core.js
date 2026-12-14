/* LLM Deep Dive · figure framework
 * ----------------------------------------------------------------------------
 * In Markdown:   <div class="fig" data-fig="dot-product"></div>
 * Optional:      data-title="…" (overrides the spec title), data-height="360"
 *
 * In a figure module (docs/javascripts/figs/<topic>.js):
 *
 *   Figs.define("dot-product", {
 *     title: "The dot product as a projection",
 *     libs: ["jsxgraph"],                  // any of: plotly, jsxgraph, d3
 *     hint: "Drag the tips of a and b.",
 *     render: function (F) { ... }         // F = the helper API below
 *   });
 *
 * Libraries are pinned and loaded lazily from jsDelivr, only on pages that use
 * them. Figures mount when scrolled near the viewport and are re-rendered from
 * scratch when the reader switches light/dark mode, so render() must build
 * everything from F (never cache colors).                                     */
(function () {
  "use strict";

  var LIBS = {
    plotly: {
      js: "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.3/plotly.min.js",
      global: "Plotly"
    },
    jsxgraph: {
      js: "https://cdn.jsdelivr.net/npm/jsxgraph@1.14.4/distrib/jsxgraphcore.js",
      css: "https://cdn.jsdelivr.net/npm/jsxgraph@1.14.4/distrib/jsxgraph.css",
      global: "JXG"
    },
    d3: {
      js: "https://cdn.jsdelivr.net/npm/d3@7.9.2/dist/d3.min.js",
      global: "d3"
    }
  };

  var REG = {};
  var LOADING = {};
  var MOUNTED = [];
  var uid = 0;

  /* ---------------------------------------------------------------- loading */
  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = src; s.async = true; s.crossOrigin = "anonymous";
      s.onload = resolve;
      s.onerror = function () { reject(new Error("could not load " + src)); };
      document.head.appendChild(s);
    });
  }
  function loadCss(href) {
    if (document.querySelector('link[href="' + href + '"]')) return;
    var l = document.createElement("link");
    l.rel = "stylesheet"; l.href = href;
    // Insert before our own stylesheet so extra.css overrides library defaults.
    var ours = document.querySelector('link[href*="stylesheets/extra"]');
    document.head.insertBefore(l, ours || null);
  }
  function loadLib(name) {
    var lib = LIBS[name];
    if (!lib) return Promise.reject(new Error("unknown library: " + name));
    if (window[lib.global]) return Promise.resolve(window[lib.global]);
    if (!LOADING[name]) {
      if (lib.css) loadCss(lib.css);
      LOADING[name] = loadScript(lib.js).then(function () {
        if (name === "jsxgraph" && window.JXG) {
          // Quiet, consistent defaults for every board.
          JXG.Options.text.useMathJax = false;
          JXG.Options.text.fontSize = 13;
          JXG.Options.board.showCopyright = false;
          JXG.Options.board.showNavigation = false;
          JXG.Options.label.fontSize = 13;
        }
        return window[lib.global];
      });
    }
    return LOADING[name];
  }

  /* ------------------------------------------------------------------ theme */
  function isDark() { return document.body.getAttribute("data-md-color-scheme") === "slate"; }
  function theme() {
    var d = isDark();
    var cs = getComputedStyle(document.body);
    var bg = (cs.getPropertyValue("--md-default-bg-color") || "").trim() || (d ? "#1e2129" : "#ffffff");
    // Colour-blind-friendly series palette (Okabe–Ito inspired), tuned per scheme.
    var c = d ? {
      blue: "#6ea8ff", orange: "#ff9a52", green: "#3fcf9c", red: "#ff6b8b", purple: "#b48cff",
      teal: "#4fd1e0", yellow: "#f2c94c", gray: "#9aa3b5"
    } : {
      blue: "#2f6fde", orange: "#e8590c", green: "#12a37f", red: "#d6336c", purple: "#8a4fd8",
      teal: "#1098ad", yellow: "#c99700", gray: "#868e96"
    };
    return {
      dark: d,
      bg: bg,
      fg: d ? "#e3e6ee" : "#1f2430",
      muted: d ? "#9aa3b5" : "#5c6475",
      grid: d ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.07)",
      axis: d ? "rgba(255,255,255,0.55)" : "rgba(0,0,0,0.55)",
      faint: d ? "rgba(255,255,255,0.22)" : "rgba(0,0,0,0.16)",
      panel: d ? "rgba(255,255,255,0.04)" : "rgba(0,0,0,0.025)",
      c: c,
      series: [c.blue, c.orange, c.green, c.red, c.purple, c.teal, c.yellow, c.gray],
      // Sequential and diverging colour scales for heatmaps (Plotly format).
      seq: d ? "Viridis" : "Blues",
      div: [[0, c.blue], [0.5, d ? "#2a2f3a" : "#f4f5f7"], [1, c.red]],
      font: "Inter, system-ui, -apple-system, Segoe UI, sans-serif",
      mono: "JetBrains Mono, ui-monospace, Consolas, monospace"
    };
  }
  function alpha(color, a) {
    if (color[0] === "#") {
      var h = color.slice(1);
      if (h.length === 3 || h.length === 4) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];   // #fff → #ffffff
      var n = parseInt(h.slice(0, 6), 16);
      return "rgba(" + (n >> 16 & 255) + "," + (n >> 8 & 255) + "," + (n & 255) + "," + a + ")";
    }
    var m = color.match(/[\d.]+/g);
    return m && m.length >= 3 ? "rgba(" + m[0] + "," + m[1] + "," + m[2] + "," + a + ")" : color;
  }

  /* -------------------------------------------------------------- utilities */
  function el(tag, cls, text, parent) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function isObj(v) { return v && typeof v === "object" && !Array.isArray(v); }
  function merge(base, extra) {
    var out = {}, k;
    for (k in base) out[k] = base[k];
    for (k in extra) out[k] = isObj(base[k]) && isObj(extra[k]) ? merge(base[k], extra[k]) : extra[k];
    return out;
  }
  function fmt(v, d) {
    if (typeof v !== "number") return String(v);
    if (!isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
    d = d == null ? 3 : d;
    var a = Math.abs(v);
    if (a !== 0 && (a >= 1e6 || a < Math.pow(10, -d))) return v.toExponential(2).replace("-", "−");
    var s = v.toFixed(d);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s.replace("-", "−");
  }
  function rng(seed) {
    var a = (seed == null ? 42 : seed) >>> 0;
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function randn(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function linspace(a, b, n) { var o = []; for (var i = 0; i < n; i++) o.push(a + (b - a) * i / (n - 1)); return o; }
  function softmax(z, T) {
    T = T == null ? 1 : T;
    var m = Math.max.apply(null, z.map(function (v) { return v / T; }));
    var e = z.map(function (v) { return Math.exp(v / T - m); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }

  /* -------------------------------------------------- the per-figure API (F) */
  function makeApi(root, body, spec, node) {
    var cleanups = [];
    var t = theme();
    var F = {
      root: root, body: body, node: node, spec: spec,
      theme: t, t: t, alpha: alpha, fmt: fmt, rng: rng, randn: randn, linspace: linspace, softmax: softmax,
      el: el,
      data: function (key, dflt) { var v = node.getAttribute("data-" + key); return v == null ? dflt : v; },
      onCleanup: function (fn) { cleanups.push(fn); },
      _cleanup: function () { cleanups.splice(0).forEach(function (fn) { try { fn(); } catch (e) { /* ignore */ } }); },

      /* A drawing area. height in px; width always fills the figure. */
      stage: function (height, cls) {
        var s = el("div", "fig-stage" + (cls ? " " + cls : ""), null, body);
        s.id = "fig-" + (++uid);
        var h = parseInt(node.getAttribute("data-height") || height || 360, 10);
        s.style.height = h + "px";
        return s;
      },
      /* A row of controls under (or above) the stage. */
      controls: function () { return el("div", "fig-controls", null, body); },
      slider: function (parent, label, o, onInput) {
        var lab = el("label", null, null, parent);
        el("span", "fig-label", label, lab);
        var inp = el("input", null, null, lab);
        inp.type = "range"; inp.min = o.min; inp.max = o.max; inp.step = o.step || (o.max - o.min) / 100; inp.value = o.value;
        var out = el("span", "fig-val", null, lab);
        var f = o.format || function (v) { return fmt(v, 2); };
        function upd() { out.textContent = f(parseFloat(inp.value)); }
        inp.addEventListener("input", function () { upd(); onInput(parseFloat(inp.value)); });
        upd();
        return { get: function () { return parseFloat(inp.value); }, set: function (v) { inp.value = v; upd(); }, input: inp };
      },
      select: function (parent, label, options, value, onChange) {
        var lab = el("label", null, null, parent);
        if (label) el("span", "fig-label", label, lab);
        var s = el("select", null, null, lab);
        options.forEach(function (o) {
          var op = el("option", null, Array.isArray(o) ? o[1] : o, s);
          op.value = Array.isArray(o) ? o[0] : o;
        });
        if (value != null) s.value = value;
        s.addEventListener("change", function () { onChange(s.value); });
        return s;
      },
      button: function (parent, label, onClick) {
        var b = el("button", null, label, parent);
        b.type = "button";
        b.addEventListener("click", onClick);
        return b;
      },
      toggle: function (parent, label, checked, onChange) {
        var lab = el("label", null, null, parent);
        var inp = el("input", null, null, lab);
        inp.type = "checkbox"; inp.checked = !!checked;
        el("span", null, label, lab);
        inp.addEventListener("change", function () { onChange(inp.checked); });
        return inp;
      },
      /* A text line for live numbers. readout.set("…") or readout.html("…") */
      readout: function (parent) {
        var r = el("div", "fig-readout", null, parent || body);
        return {
          node: r,
          set: function (s) { r.textContent = s; },
          html: function (s) { r.innerHTML = s; },
          tex: function (s) { r.innerHTML = s; F.typeset(r); }
        };
      },
      /* Run MathJax on a node that contains \( … \) TeX. */
      typeset: function (n) {
        if (window.MathJax && MathJax.typesetPromise) {
          try { MathJax.typesetClear && MathJax.typesetClear([n]); } catch (e) { /* ignore */ }
          MathJax.typesetPromise([n]).catch(function () { /* ignore */ });
        }
      },
      /* requestAnimationFrame loop that stops on cleanup. step(dtSeconds) returns false to stop. */
      animate: function (step) {
        var id = null, last = null, running = false;
        function frame(ts) {
          if (!running) return;
          var dt = last == null ? 0 : Math.min(0.05, (ts - last) / 1000);
          last = ts;
          if (step(dt) === false) { running = false; return; }
          id = requestAnimationFrame(frame);
        }
        var a = {
          start: function () { if (running) return; running = true; last = null; id = requestAnimationFrame(frame); },
          stop: function () { running = false; if (id) cancelAnimationFrame(id); },
          get running() { return running; }
        };
        cleanups.push(a.stop);
        return a;
      },

      /* ---- Plotly: draw with theme-aware defaults merged under your layout. */
      plot: function (div, traces, layout, config) {
        var P = window.Plotly;
        var axis = {
          gridcolor: t.grid, zerolinecolor: t.faint, linecolor: t.faint,
          tickfont: { color: t.muted, size: 11 }, title: { font: { color: t.muted, size: 12 } },
          automargin: true
        };
        var scene3 = {
          xaxis: merge(axis, { backgroundcolor: "rgba(0,0,0,0)", showbackground: false }),
          yaxis: merge(axis, { backgroundcolor: "rgba(0,0,0,0)", showbackground: false }),
          zaxis: merge(axis, { backgroundcolor: "rgba(0,0,0,0)", showbackground: false })
        };
        var base = {
          paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
          font: { family: t.font, color: t.fg, size: 12 },
          colorway: t.series,
          margin: { l: 52, r: 18, t: 18, b: 44 },
          xaxis: axis, yaxis: axis,
          legend: { bgcolor: "rgba(0,0,0,0)", font: { color: t.fg } },
          hoverlabel: { font: { family: t.font } },
          showlegend: false
        };
        if (layout && layout.scene) base.scene = scene3;
        var lay = merge(base, layout || {});
        // Apply the axis theme to extra axes (xaxis2, yaxis3, …) the caller declared.
        Object.keys(layout || {}).forEach(function (k) {
          if (/^[xy]axis\d+$/.test(k)) lay[k] = merge(axis, layout[k]);
        });
        var cfg = merge({ responsive: true, displaylogo: false, displayModeBar: false }, config || {});
        var p = P.react(div, traces, lay, cfg);
        if (!div.__figPurge) {
          div.__figPurge = true;
          cleanups.push(function () { div.__figPurge = false; try { P.purge(div); } catch (e) { /* ignore */ } });
        }
        return p;
      },

      /* ---- JSXGraph: a board with theme-aware axes. opts are JSXGraph board attributes. */
      board: function (div, opts) {
        opts = opts || {};
        var J = window.JXG;
        // Text and point labels default to black: theme them (applies to elements created after this).
        J.Options.text.strokeColor = t.fg; J.Options.text.highlightStrokeColor = t.fg;
        J.Options.label.strokeColor = t.fg; J.Options.label.highlightStrokeColor = t.fg;
        var axisStyle = {
          strokeColor: t.axis, highlightStrokeColor: t.axis,
          ticks: { strokeColor: t.faint, label: { strokeColor: t.muted, fontSize: 11, highlight: false } },
          highlight: false
        };
        var attrs = merge({
          boundingbox: [-5, 5, 5, -5],
          axis: true,
          grid: false,
          keepaspectratio: true,
          showCopyright: false,
          showNavigation: false,
          pan: { enabled: false },
          zoom: { enabled: false },
          resize: { enabled: true, throttle: 100 },
          defaultAxes: { x: axisStyle, y: axisStyle }
        }, opts);
        var b = J.JSXGraph.initBoard(div.id, attrs);
        cleanups.push(function () { try { J.JSXGraph.freeBoard(b); } catch (e) { /* ignore */ } });
        return b;
      },

      /* ---- D3: a responsive SVG with a fixed viewBox (it scales with the page). */
      svg: function (div, w, h) {
        var s = window.d3.select(div).append("svg")
          .attr("viewBox", "0 0 " + w + " " + h)
          .attr("preserveAspectRatio", "xMidYMid meet")
          .attr("class", "fig-svg")
          .style("width", "100%").style("height", "100%")
          .style("font-family", t.font).style("color", t.fg);
        return s;
      }
    };
    return F;
  }

  /* ------------------------------------------------------------- mounting */
  function frame(node, spec) {
    node.innerHTML = "";
    node.classList.add("fig-ready-frame");
    var title = node.getAttribute("data-title") || spec.title;
    if (title) {
      var head = el("div", "fig-title", null, node);
      el("span", "fig-kicker", spec.static ? "Figure" : "Interactive", head);
      el("span", null, title, head);
    }
    var body = el("div", "fig-body", null, node);
    var hint = node.getAttribute("data-hint") || spec.hint;
    if (hint) el("div", "fig-hint", hint, node);
    return body;
  }

  function showError(node, name, err) {
    node.setAttribute("data-fig-state", "error");
    var box = el("div", "fig-error", null, node);
    box.textContent = "This figure (" + name + ") failed to load: " + (err && err.message ? err.message : err) +
      ". Reload the page; if it persists, the CDN may be blocked on this network.";
    if (window.console) console.error("[figs] " + name + ":", err);
  }

  function render(node) {
    var name = node.getAttribute("data-fig");
    var spec = REG[name];
    if (!spec) {
      // Its module may still be loading: retry once the page has fully loaded.
      if (document.readyState !== "complete" && !node.__figRetry) {
        node.__figRetry = true;
        window.addEventListener("load", function () { render(node); }, { once: true });
        return;
      }
      showError(node, name, new Error("unknown figure")); return;
    }
    node.setAttribute("data-fig-state", "loading");
    var libs = spec.libs || [];
    Promise.all(libs.map(loadLib)).then(function () {
      var entry = node.__fig;
      if (entry && entry.api) entry.api._cleanup();
      var body = frame(node, spec);
      var api = makeApi(node, body, spec, node);
      node.__fig = { api: api, spec: spec };
      try {
        var r = spec.render(api);
        var done = function () { node.setAttribute("data-fig-state", "ready"); };
        if (r && typeof r.then === "function") r.then(done, function (e) { showError(node, name, e); });
        else done();
      } catch (e) { showError(node, name, e); }
    }, function (e) { showError(node, name, e); });
  }

  var io = ("IntersectionObserver" in window) ? new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (en.isIntersecting) { io.unobserve(en.target); render(en.target); }
    });
  }, { rootMargin: "400px 0px" }) : null;

  function scan() {
    document.querySelectorAll(".fig[data-fig]").forEach(function (node) {
      if (node.__figSeen) return;
      node.__figSeen = true;
      MOUNTED.push(node);
      node.setAttribute("data-fig-state", "pending");
      if (io) io.observe(node); else render(node);
    });
  }

  /* Render every figure now (used by the smoke test and the print view). */
  function mountAll() {
    document.querySelectorAll(".fig[data-fig]").forEach(function (node) {
      if (!node.__figSeen) { node.__figSeen = true; MOUNTED.push(node); }
      var st = node.getAttribute("data-fig-state");
      if (!st || st === "pending") { if (io) io.unobserve(node); render(node); }
    });
  }

  // Re-render on light/dark switch so every colour comes from the new theme.
  new MutationObserver(function () {
    MOUNTED.forEach(function (node) {
      var st = node.getAttribute("data-fig-state");
      if (st === "ready" || st === "error") render(node);
    });
  }).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });

  window.Figs = {
    define: function (name, spec) {
      if (REG[name] && window.console) console.warn("[figs] figure defined twice: " + name);
      REG[name] = spec;
    },
    has: function (name) { return !!REG[name]; },
    names: function () { return Object.keys(REG); },
    theme: theme,
    loadLib: loadLib,
    mountAll: mountAll,
    _scan: scan
  };

  function start() {
    // Drop figures from a previous page (instant navigation) and look for new ones.
    for (var i = MOUNTED.length - 1; i >= 0; i--) {
      if (!document.body.contains(MOUNTED[i])) {
        var f = MOUNTED[i].__fig;
        if (f && f.api) f.api._cleanup();
        MOUNTED.splice(i, 1);
      }
    }
    scan();
  }
  // Modules register with Figs.define() as they load; scan once everything has loaded.
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(function () { setTimeout(start, 0); });
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { setTimeout(start, 0); });
  else setTimeout(start, 0);
})();
