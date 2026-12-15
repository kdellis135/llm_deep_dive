/* Figures for Math in Depth, part A (foundations, calculus, linear algebra, multivariable).
 * See AUTHORING.md §5.
 *
 *   Foundations    mid-fd-function-types  D3        injective / surjective / bijective as arrow diagrams
 *   Calculus       mid-calc-squeeze       JSXGraph  sin x / x squeezed between cos x and 1 (three nested areas)
 *                  mid-calc-zoom-linear   Plotly    zoom in: a differentiable curve becomes its tangent line
 *                  mid-calc-mvt           JSXGraph  mean value theorem: a tangent parallel to the chord
 *                  mid-calc-ftc           Plotly    fundamental theorem: area grows at the rate f(x)
 *   Lin. algebra   mid-la-row-column      JSXGraph  Ax = b: row picture (lines meet) and column picture (combine columns)
 *                  mid-la-rank-collapse   JSXGraph  rank–nullity: a rank-1 matrix crushes a line, keeps a line
 *                  mid-la-eigen-powers    JSXGraph  Aᵏx swings toward the dominant eigenvector (power iteration)
 *                  mid-la-quadratic-form  Plotly    xᵀAx: eigenvectors are the axes, eigenvalue signs give the shape
 *                  mid-la-svd-lowrank     Plotly    Eckart–Young: an image rebuilt from its top k singular values
 *   Multivariable  mid-mv-hessian-saddle  Plotly    near a critical point f is a bowl, dome or saddle: the Hessian decides
 *                  mid-mv-polar-jacobian  JSXGraph  dx dy = r dr dθ: a polar cell's area                                  */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ------------------------------------------------------------ helpers */
  var UID = 0;
  function extend(a, b) { var o = {}, k; for (k in a) o[k] = a[k]; for (k in b) o[k] = b[k]; return o; }
  // Point style: solid, no info box, same colour when highlighted.
  function dot(color, more) {
    return extend({ name: "", size: 4, fillColor: color, strokeColor: color, highlightFillColor: color,
      highlightStrokeColor: color, showInfobox: false }, more || {});
  }
  // A fixed, non-interactive line style.
  function ink(color, width, more) {
    return extend({ strokeColor: color, highlightStrokeColor: color, strokeWidth: width || 2, highlight: false, fixed: true }, more || {});
  }
  function arrowInk(color, width, more) {
    return ink(color, width || 3, extend({ lastArrow: { type: 2, size: 5 } }, more || {}));
  }
  // A filled region drawn by a curve whose points come from fn() -> [[x...], [y...]].
  function region(b, color, opacity, fn, more) {
    var c = b.create("curve", [[0], [0]], extend({ strokeColor: color, strokeWidth: 1.5, fillColor: color, fillOpacity: opacity,
      highlight: false, fixed: true, highlightFillColor: color, highlightFillOpacity: opacity, highlightStrokeColor: color }, more || {}));
    c.updateDataArray = function () { var d = fn(); this.dataX = d[0]; this.dataY = d[1]; };
    return c;
  }
  function label(b, x, y, txt, color, more) {
    return b.create("text", [x, y, txt], extend({ fontSize: 13, strokeColor: color, highlightStrokeColor: color,
      fixed: true, highlight: false, anchorX: "middle", anchorY: "middle" }, more || {}));
  }
  // A stage for one board with equal axis units: centred, capped in width.
  function squareStage(F, h, maxW) {
    var s = F.stage(h);
    s.style.maxWidth = (maxW || 560) + "px";
    s.style.margin = "0 auto";
    return s;
  }
  // Two stages side by side (they wrap under each other on narrow screens).
  function twoStages(F, h) {
    var row = F.el("div", "fig-row", null, F.body);
    var out = [0, 1].map(function () {
      var s = F.el("div", "fig-stage", null, row);
      s.style.height = h + "px";
      s.id = "fig-mida-" + (++UID);
      return s;
    });
    return out;
  }
  // A stage for a D3 viewBox: keeps the aspect ratio, optionally capped in width.
  function boxStage(F, w, h, maxW) {
    var s = F.el("div", "fig-stage", null, F.body);
    s.style.height = "auto";
    s.style.aspectRatio = w + " / " + h;
    if (maxW) { s.style.maxWidth = maxW + "px"; s.style.margin = "0 auto"; }
    return s;
  }
  function head(g, x1, y1, x2, y2, color, size) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = size || 9;
    var p = [[x2, y2], [x2 - s * Math.cos(a - 0.42), y2 - s * Math.sin(a - 0.42)], [x2 - s * Math.cos(a + 0.42), y2 - s * Math.sin(a + 0.42)]];
    return g.append("path").attr("d", "M" + p.map(function (q) { return q[0].toFixed(1) + "," + q[1].toFixed(1); }).join("L") + "Z").attr("fill", color);
  }
  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  // Scientific notation that reads well: 2.5×10⁻⁵. Plain numbers between 0.001 and 10,000.
  function sci(F, x, d) {
    if (x === 0) return "0";
    var a = Math.abs(x);
    if (a >= 1e-3 && a < 1e4) return F.fmt(x, a < 0.01 ? 5 : a < 1 ? 4 : 3);
    var e = Math.floor(Math.log10(a)), m = x / Math.pow(10, e);
    if (Math.abs(m) >= 9.95) { m /= 10; e += 1; }
    return m.toFixed(d == null ? 1 : d).replace("-", "−") + "×10" + String(e).split("").map(function (c) { return SUP[c]; }).join("");
  }
  function vec(F, v, d) { return "(" + F.fmt(v[0], d == null ? 2 : d) + ", " + F.fmt(v[1], d == null ? 2 : d) + ")"; }
  function mat(F, A, d) { return "[[" + F.fmt(A[0][0], d) + ", " + F.fmt(A[0][1], d) + "], [" + F.fmt(A[1][0], d) + ", " + F.fmt(A[1][1], d) + "]]"; }
  function mv(A, x) { return [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]]; }
  function norm(v) { return Math.hypot(v[0], v[1]); }
  function unit(v) { var n = norm(v); return n < 1e-15 ? [0, 0] : [v[0] / n, v[1] / n]; }
  // Real eigenpairs of a 2×2 matrix, sorted by |λ| (largest first); null if they are complex.
  function eig2(A) {
    var a = A[0][0], b = A[0][1], c = A[1][0], d = A[1][1];
    var tr = a + d, det = a * d - b * c, disc = tr * tr / 4 - det;
    if (disc < -1e-12) return null;
    var s = Math.sqrt(Math.max(0, disc)), ls = [tr / 2 + s, tr / 2 - s];
    var out = ls.map(function (l, i) {
      var v;
      if (Math.abs(b) > 1e-12) v = [b, l - a];
      else if (Math.abs(c) > 1e-12) v = [l - d, c];
      else v = (i === 0) === (Math.abs(a) >= Math.abs(d)) ? [1, 0] : [0, 1];
      return { l: l, v: unit(v) };
    });
    // For a repeated eigenvalue of a symmetric matrix every direction works: keep two perpendicular ones.
    if (Math.abs(out[0].v[0] * out[1].v[1] - out[0].v[1] * out[1].v[0]) < 1e-9) out[1].v = [-out[0].v[1], out[0].v[0]];
    out.sort(function (p, q) { return Math.abs(q.l) - Math.abs(p.l); });
    return out;
  }

  /* ======================================================== Foundations */

  Figs.define("mid-fd-function-types", {
    title: "Injective, surjective, bijective: count the arrows that land on each output",
    libs: ["d3"],
    hint: "Pick an example, or click an input on the left to send its arrow to the next output. The number beside each output counts the arrows landing there: 2 or more (orange) breaks injectivity, 0 (red ring) breaks surjectivity.",
    render: function (F) {
      var t = F.t;
      var W = 640, H = 300;
      var svg = F.svg(boxStage(F, W, H, 660), W, H);
      var PRESETS = {
        inj: { A: ["1", "2", "3"], B: ["a", "b", "c", "d"], f: [0, 1, 2] },
        sur: { A: ["1", "2", "3", "4"], B: ["a", "b", "c"], f: [0, 1, 2, 2] },
        bij: { A: ["1", "2", "3"], B: ["a", "b", "c"], f: [1, 2, 0] },
        nei: { A: ["1", "2", "3"], B: ["a", "b", "c"], f: [0, 0, 1] }
      };
      var cur;
      function load(k) { var p = PRESETS[k]; cur = { A: p.A.slice(), B: p.B.slice(), f: p.f.slice() }; }
      load("inj");
      var AX = 175, BX = 465, CY = 162, GAP = 54;
      function ys(n) { var o = []; for (var i = 0; i < n; i++) o.push(CY + (i - (n - 1) / 2) * GAP); return o; }
      var g = svg.append("g");
      function draw() {
        g.selectAll("*").remove();
        var ya = ys(cur.A.length), yb = ys(cur.B.length);
        var hits = cur.B.map(function () { return 0; });
        cur.f.forEach(function (j) { hits[j]++; });
        [[AX, "A  (domain)"], [BX, "B  (codomain)"]].forEach(function (s) {
          g.append("ellipse").attr("cx", s[0]).attr("cy", CY).attr("rx", 78).attr("ry", 128)
            .attr("fill", t.panel).attr("stroke", t.faint).attr("stroke-width", 1.5);
          g.append("text").attr("x", s[0]).attr("y", 22).attr("text-anchor", "middle").attr("font-size", 15).attr("font-weight", 650)
            .attr("fill", t.fg).text(s[1]);
        });
        // arrows
        cur.f.forEach(function (j, i) {
          var x1 = AX + 12, y1 = ya[i], x2 = BX - 14, y2 = yb[j];
          var col = hits[j] > 1 ? t.c.orange : t.c.blue;
          g.append("line").attr("x1", x1).attr("y1", y1).attr("x2", x2 - 6 * Math.cos(Math.atan2(y2 - y1, x2 - x1))).attr("y2", y2 - 6 * Math.sin(Math.atan2(y2 - y1, x2 - x1)))
            .attr("stroke", col).attr("stroke-width", 2.2);
          head(g, x1, y1, x2, y2, col, 11);
        });
        // inputs (clickable)
        cur.A.forEach(function (name, i) {
          var gg = g.append("g").style("cursor", "pointer").on("click", function () {
            cur.f[i] = (cur.f[i] + 1) % cur.B.length; sel.value = "custom"; draw();
          });
          gg.append("circle").attr("cx", AX).attr("cy", ya[i]).attr("r", 15).attr("fill", "transparent");
          gg.append("circle").attr("cx", AX).attr("cy", ya[i]).attr("r", 7).attr("fill", t.c.blue);
          gg.append("text").attr("x", AX - 18).attr("y", ya[i] + 5).attr("text-anchor", "end").attr("font-size", 16)
            .attr("font-family", t.mono).attr("fill", t.fg).text(name);
        });
        // outputs with arrow counts
        cur.B.forEach(function (name, j) {
          var h = hits[j], col = h === 0 ? t.c.red : h > 1 ? t.c.orange : t.c.green;
          g.append("circle").attr("cx", BX).attr("cy", yb[j]).attr("r", 7).attr("fill", h === 0 ? t.bg : col)
            .attr("stroke", col).attr("stroke-width", 2.5).attr("stroke-dasharray", h === 0 ? "3 2" : null);
          g.append("text").attr("x", BX + 18).attr("y", yb[j] + 5).attr("font-size", 16).attr("font-family", t.mono).attr("fill", t.fg).text(name);
          g.append("text").attr("x", BX + 40).attr("y", yb[j] + 5).attr("font-size", 12.5).attr("font-family", t.mono).attr("fill", col)
            .text("← " + h);
        });
        var dup = hits.indexOf(Math.max.apply(null, hits)), miss = hits.indexOf(0);
        var inj = hits.every(function (h) { return h <= 1; }), sur = miss < 0;
        var shared = cur.A.filter(function (_, i) { return cur.f[i] === dup; });
        var lines = [
          "injective?  " + (inj ? "yes: no two inputs share an output" : "no: " + shared.join(" and ") + " both land on " + cur.B[dup]),
          "surjective? " + (sur ? "yes: every output receives an arrow" : "no: " + cur.B[miss] + " receives no arrow"),
          "bijective?  " + (inj && sur ? "yes: a perfect pairing, so reversing every arrow gives the inverse f⁻¹" : "no"),
          "|A| = " + cur.A.length + ", |B| = " + cur.B.length + ":  an injection needs |A| ≤ |B|, a surjection needs |A| ≥ |B|."
        ];
        ro.set(lines.join("\n"));
      }
      var c = F.controls();
      var sel = F.select(c, "Example", [["inj", "injective, not surjective"], ["sur", "surjective, not injective"], ["bij", "bijective"],
        ["nei", "neither"], ["custom", "(your own)"]], "inj", function (v) { if (PRESETS[v]) { load(v); draw(); } });
      var ro = F.readout();
      draw();
    }
  });

  /* =========================================================== Calculus */

  Figs.define("mid-calc-squeeze", {
    title: "Why sin x / x → 1: three nested areas squeeze it",
    libs: ["jsxgraph"],
    hint: "Move x. Left: inside the unit circle, the blue triangle (area ½ sin x) fits inside the orange sector (area ½ x), which fits inside the green triangle (area ½ tan x). Right: dividing by ½ sin x traps sin x / x between cos x and 1. As x → 0 both bounds go to 1, and sin x / x has nowhere else to go.",
    render: function (F) {
      var t = F.t, xv = 0.8;
      var st = twoStages(F, 300);
      var L = F.board(st[0], { boundingbox: [-0.25, 1.75, 1.55, -0.25], keepaspectratio: true });
      var R = F.board(st[1], { boundingbox: [-1.7, 1.22, 1.7, -0.16], keepaspectratio: false });
      // left: the three areas
      L.create("curve", [function (s) { return Math.cos(s); }, function (s) { return Math.sin(s); }, 0, Math.PI / 2], ink(t.muted, 1.5));
      region(L, t.c.green, 0.16, function () { return [[0, 1, 1, 0], [0, 0, Math.tan(xv), 0]]; });
      region(L, t.c.orange, 0.3, function () {
        var X = [0], Y = [0];
        for (var i = 0; i <= 40; i++) { var s = xv * i / 40; X.push(Math.cos(s)); Y.push(Math.sin(s)); }
        X.push(0); Y.push(0); return [X, Y];
      }, { strokeWidth: 0 });
      region(L, t.c.blue, 0.38, function () { return [[0, 1, Math.cos(xv), 0], [0, 0, Math.sin(xv), 0]]; });
      L.create("segment", [[0, 0], [1, function () { return Math.tan(xv); }]], ink(t.fg, 1.2, { dash: 2 }));
      L.create("segment", [[function () { return Math.cos(xv); }, 0], [function () { return Math.cos(xv); }, function () { return Math.sin(xv); }]], ink(t.c.blue, 1.5, { dash: 1 }));
      L.create("point", [function () { return Math.cos(xv); }, function () { return Math.sin(xv); }], dot(t.fg, { size: 3, fixed: true }));
      label(L, function () { return Math.cos(xv) - 0.13; }, function () { return Math.sin(xv) / 2; }, "sin x", t.c.blue);
      label(L, 1.16, function () { return Math.tan(xv) / 2 + 0.05; }, "tan x", t.c.green, { anchorX: "left" });
      label(L, function () { return 0.33 * Math.cos(xv / 2); }, function () { return 0.33 * Math.sin(xv / 2); }, "x", t.c.orange);
      label(L, 0.03, 1.62, "unit circle", t.muted, { anchorX: "left", fontSize: 12 });
      // right: the squeeze
      function sinc(x) { return Math.abs(x) < 1e-9 ? NaN : Math.sin(x) / x; }
      R.create("functiongraph", [function () { return 1; }, -1.65, 1.65], ink(t.c.green, 2, { dash: 2 }));
      R.create("functiongraph", [function (x) { return Math.cos(x); }, -1.65, 1.65], ink(t.c.blue, 2, { dash: 2 }));
      R.create("functiongraph", [sinc, -1.65, 1.65], ink(t.c.purple, 3));
      R.create("point", [0, 1], dot(t.c.purple, { size: 4, fixed: true, fillColor: t.bg, highlightFillColor: t.bg }));
      R.create("segment", [[function () { return xv; }, function () { return Math.cos(xv); }], [function () { return xv; }, 1]], ink(t.fg, 1, { dash: 1 }));
      [function (x) { return Math.cos(x); }, sinc, function () { return 1; }].forEach(function (fn, i) {
        R.create("point", [function () { return xv; }, function () { return fn(xv); }], dot([t.c.blue, t.c.purple, t.c.green][i], { size: 3.5, fixed: true }));
      });
      label(R, -1.05, 1.1, "1", t.c.green);
      label(R, -1.05, 0.68, "sin x / x", t.c.purple);
      label(R, -1.05, 0.35, "cos x", t.c.blue);
      var c = F.controls();
      F.slider(c, "x (radians)", { min: 0.02, max: 1, step: 0.01, value: xv, format: function (v) { return v.toFixed(2); } }, function (v) {
        xv = v; L.update(); R.update(); upd();
      });
      var ro = F.readout();
      function upd() {
        var s = Math.sin(xv), tn = Math.tan(xv);
        ro.set("areas:  ½ sin x = " + F.fmt(s / 2, 4) + "  ≤  ½ x = " + F.fmt(xv / 2, 4) + "  ≤  ½ tan x = " + F.fmt(tn / 2, 4) +
          "\ndivide by ½ sin x, flip:  cos x = " + F.fmt(Math.cos(xv), 4) + "  ≤  sin x / x = " + F.fmt(s / xv, 4) + "  ≤  1");
      }
      upd();
    }
  });

  Figs.define("mid-calc-zoom-linear", {
    title: "Zoom in on a differentiable function and it becomes its tangent line",
    libs: ["plotly"],
    hint: "Drag the zoom slider to the right. Blue: the function. Orange dashed: the line through the point with slope f′(a). Red: the gap between them. E is the largest gap in the window a ± w. For a smooth function E/w → 0, so the curve looks straighter and straighter. The corner of |x| never straightens: no line fits it.",
    render: function (F) {
      var t = F.t;
      var FUN = {
        sq: { f: function (x) { return x * x; }, a: 3, d: 6, d2: 2, name: "x²" },
        sin: { f: Math.sin, a: 1, d: Math.cos(1), d2: -Math.sin(1), name: "sin x" },
        exp: { f: Math.exp, a: 0, d: 1, d2: 1, name: "eˣ" },
        abs: { f: Math.abs, a: 0, d: 0, d2: NaN, name: "|x|", corner: true }
      };
      var key = "sq", z = 0;
      var stage = F.stage(330);
      var ro;
      function draw() {
        var p = FUN[key], w = 2 * Math.pow(10, -z), a = p.a;
        var xs = F.linspace(a - w, a + w, 201);
        var yc = xs.map(p.f), yl = xs.map(function (x) { return p.f(a) + p.d * (x - a); });
        var E = 0; xs.forEach(function (x, i) { E = Math.max(E, Math.abs(yc[i] - yl[i])); });
        var line = { x: xs, y: yl, mode: "lines", line: { color: t.c.orange, width: 2.5, dash: "dash" }, hoverinfo: "skip" };
        var curve = { x: xs, y: yc, mode: "lines", line: { color: t.c.blue, width: 3 }, fill: "tonexty", fillcolor: F.alpha(t.c.red, 0.18), hoverinfo: "skip" };
        var pt = { x: [a], y: [p.f(a)], mode: "markers", marker: { color: t.fg, size: 8 }, hoverinfo: "skip" };
        var pr = F.plot(stage, [line, curve, pt], {
          margin: { l: 64, r: 14, t: 10, b: 46 },
          xaxis: { title: { text: "x" }, range: [a - w, a + w], zeroline: false, nticks: 6 },
          yaxis: { title: { text: p.name }, zeroline: false, nticks: 6 }
        });
        var msg = "window x = " + F.fmt(a, 2) + " ± " + sci(F, w) + "      largest gap E = " + sci(F, E) + "      E / w = " + sci(F, E / w);
        if (p.corner) msg += "\nNo line through the corner fits: with slope s the gap is (1 + |s|)·w, so E/w ≥ 1 at every zoom. |x| (like ReLU) is not differentiable at 0.";
        else msg += "\nE ≈ ½·|f″(a)|·w² = " + sci(F, 0.5 * Math.abs(p.d2) * w * w) + ": halve the window and the gap drops 4×. That is f(a + h) = f(a) + f′(a)·h + r(h) with r(h)/h → 0.";
        ro.set(msg);
        return pr;
      }
      var c = F.controls();
      F.select(c, "Function", [["sq", "x² at a = 3"], ["sin", "sin x at a = 1"], ["exp", "eˣ at a = 0"], ["abs", "|x| at a = 0 (a corner)"]], key,
        function (v) { key = v; draw(); });
      F.slider(c, "Zoom", { min: 0, max: 3, step: 0.05, value: 0, format: function (v) { return "×" + F.fmt(Math.pow(10, v), v > 1.5 ? 0 : 1); } },
        function (v) { z = v; draw(); });
      ro = F.readout();
      return draw();
    }
  });

  Figs.define("mid-calc-mvt", {
    title: "The mean value theorem: somewhere the tangent is parallel to the chord",
    libs: ["jsxgraph"],
    hint: "Drag a and b along the curve. The orange chord joins them; its slope is the average rate of change. The green tangent lines mark every c between a and b where f′(c) equals that slope. The theorem promises at least one.",
    render: function (F) {
      var t = F.t;
      function f(x) { return 0.2 * (x * x * x - 6 * x * x + 6 * x) + 3; }
      function fp(x) { return 0.2 * (3 * x * x - 12 * x + 6); }
      var b = F.board(F.stage(360), { boundingbox: [-0.7, 6.3, 5.9, -0.6], keepaspectratio: false });
      var G = b.create("functiongraph", [f, -0.4, 5.4], ink(t.c.blue, 2.5));
      var gl = { size: 6, fixed: false, label: { offset: [0, -18], fontSize: 15, strokeColor: t.c.orange, highlight: false } };
      var A = b.create("glider", [0.2, f(0.2), G], dot(t.c.orange, extend(gl, { name: "a" })));
      var B = b.create("glider", [5, f(5), G], dot(t.c.orange, extend(gl, { name: "b" })));
      b.create("segment", [A, B], ink(t.c.orange, 2.5));
      function slope() { var dx = B.X() - A.X(); return Math.abs(dx) < 1e-9 ? NaN : (B.Y() - A.Y()) / dx; }
      function cs() {
        var m = slope(), lo = Math.min(A.X(), B.X()), hi = Math.max(A.X(), B.X());
        if (!isFinite(m)) return [];
        var D = 5.76 - 2.4 * (1.2 - m);   // 0.6c² − 2.4c + (1.2 − m) = 0
        if (D < 0) return [];
        var r = [(2.4 - Math.sqrt(D)) / 1.2, (2.4 + Math.sqrt(D)) / 1.2];
        return r.filter(function (c) { return c > lo + 1e-6 && c < hi - 1e-6; });
      }
      [0, 1].forEach(function (i) {
        function cx() { var r = cs(); return i < r.length ? r[i] : NaN; }
        var hw = 1.0;
        b.create("segment", [[function () { return cx() - hw; }, function () { return f(cx()) - hw * slope(); }],
          [function () { return cx() + hw; }, function () { return f(cx()) + hw * slope(); }]], ink(t.c.green, 2.5));
        b.create("point", [cx, function () { return f(cx()); }], dot(t.c.green, { size: 4, fixed: true }));
        b.create("segment", [[cx, -0.2], [cx, function () { return f(cx()); }]], ink(t.c.green, 1.2, { dash: 2 }));
        label(b, cx, -0.38, "c", t.c.green, { fontSize: 15 });
      });
      var ro = F.readout();
      function upd() {
        var m = slope(), r = cs();
        if (!isFinite(m)) { ro.set("Move a and b apart."); return; }
        ro.set("chord slope (f(b) − f(a)) / (b − a) = (" + F.fmt(B.Y(), 3) + " − " + F.fmt(A.Y(), 3) + ") / (" + F.fmt(B.X(), 2) + " − " + F.fmt(A.X(), 2) + ") = " + F.fmt(m, 3) +
          "\n" + (r.length ? r.map(function (c) { return "f′(" + F.fmt(c, 3) + ") = " + F.fmt(fp(c), 3); }).join("    ") + "   ← equal to the chord slope" : "no c found (move a or b off the very edge)"));
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("mid-calc-ftc", {
    title: "The fundamental theorem: the area F(x) grows at the rate f(x)",
    libs: ["plotly"],
    hint: "Top: f(t) = 0.3t² − t + 2 (the curve of the Riemann-sum figure); the blue area from 0 to x is F(x). Moving x by h adds the orange strip, about f(x)·h. Bottom: F itself. The orange secant has slope (F(x + h) − F(x))/h; shrink h and it turns into the green tangent, whose slope is the height f(x).",
    render: function (F) {
      var t = F.t, x = 2.5, h = 0.8;
      function f(s) { return 0.3 * s * s - s + 2; }
      function Fa(s) { return 0.1 * s * s * s - 0.5 * s * s + 2 * s; }
      var top = F.stage(230), bot = F.stage(230);
      var ts = F.linspace(0, 4, 161), ro;
      function draw() {
        var xa = F.linspace(0, x, 80), xb = F.linspace(x, x + h, 20);
        var area = { x: xa, y: xa.map(f), mode: "lines", line: { width: 0 }, fill: "tozeroy", fillcolor: F.alpha(t.c.blue, 0.28), hoverinfo: "skip" };
        var strip = { x: xb, y: xb.map(f), mode: "lines", line: { width: 0 }, fill: "tozeroy", fillcolor: F.alpha(t.c.orange, 0.55), hoverinfo: "skip" };
        var curve = { x: ts, y: ts.map(f), mode: "lines", line: { color: t.fg, width: 2.5 }, hoverinfo: "skip" };
        var p1 = F.plot(top, [area, strip, curve], {
          margin: { l: 52, r: 14, t: 8, b: 36 },
          xaxis: { title: { text: "t" }, range: [0, 4.05] }, yaxis: { title: { text: "f(t)" }, range: [0, 3.1] },
          annotations: [{ x: x / 2, y: 0.45, text: "F(x)", showarrow: false, font: { color: t.c.blue, size: 14 } }]
        });
        var Fx = Fa(x), Fh = Fa(x + h), sec = (Fh - Fx) / h, tl = 0.7;
        var Fcurve = { x: ts, y: ts.map(Fa), mode: "lines", line: { color: t.c.blue, width: 2.5 }, hoverinfo: "skip" };
        var tan = { x: [x - tl, x + tl], y: [Fx - tl * f(x), Fx + tl * f(x)], mode: "lines", line: { color: t.c.green, width: 2.5, dash: "dash" }, hoverinfo: "skip" };
        var secl = { x: [x, x + h], y: [Fx, Fh], mode: "lines+markers", line: { color: t.c.orange, width: 3 }, marker: { size: 7, color: t.c.orange }, hoverinfo: "skip" };
        var pt = { x: [x], y: [Fx], mode: "markers", marker: { size: 9, color: t.fg }, hoverinfo: "skip" };
        var p2 = F.plot(bot, [Fcurve, tan, secl, pt], {
          margin: { l: 52, r: 14, t: 8, b: 40 },
          xaxis: { title: { text: "x" }, range: [0, 4.05] }, yaxis: { title: { text: "F(x) = area from 0 to x" }, range: [-0.3, 7] }
        });
        ro.set("F(x) = " + F.fmt(Fx, 4) + "      strip F(x + h) − F(x) = " + F.fmt(Fh - Fx, 4) + "      ÷ h = " + F.fmt(sec, 4) + "  (secant slope)" +
          "\nheight f(x) = " + F.fmt(f(x), 4) + "  (tangent slope)      gap = " + F.fmt(sec - f(x), 4) + "  → 0 as h → 0:  F′(x) = f(x)");
        return Promise.all([p1, p2]);
      }
      var c = F.controls();
      F.slider(c, "x", { min: 0, max: 3, step: 0.05, value: x }, function (v) { x = v; draw(); });
      F.slider(c, "h", { min: 0.01, max: 1, step: 0.01, value: h }, function (v) { h = v; draw(); });
      ro = F.readout();
      return draw();
    }
  });

  /* ===================================================== Linear algebra */

  Figs.define("mid-la-row-column", {
    title: "Two pictures of Ax = b: lines that meet, or columns that combine",
    libs: ["jsxgraph"],
    hint: "Drag b (red, right). Left, the row picture: each equation is a line and the solution is where they cross. Right, the column picture: the same numbers x and y scale the columns of A, and walking along x·(column 1) then y·(column 2) lands on b. Switch to the matrix with parallel columns: now b is reachable only on one line.",
    render: function (F) {
      var t = F.t;
      var MATS = { ind: [[2, -1], [1, 1]], par: [[1, 1], [1, 1]] };
      var A = MATS.ind, bv = [1, 5];
      var st = twoStages(F, 320);
      var Rw = F.board(st[0], { boundingbox: [-1.5, 6.5, 6.5, -1.5], keepaspectratio: true });
      var Cl = F.board(st[1], { boundingbox: [-4.5, 7, 7, -2.5], keepaspectratio: true });
      function det() { return A[0][0] * A[1][1] - A[0][1] * A[1][0]; }
      // a solution (x, y): the unique one, or for parallel columns the one with x = y when b is on the column line
      function sol() {
        var d = det();
        if (Math.abs(d) > 1e-12) return [(bv[0] * A[1][1] - A[0][1] * bv[1]) / d, (A[0][0] * bv[1] - bv[0] * A[1][0]) / d];
        return Math.abs(bv[0] - bv[1]) < 1e-9 ? [bv[0] / 2, bv[0] / 2] : null;
      }
      function sx() { var s = sol(); return s ? s[0] : NaN; }
      function sy() { var s = sol(); return s ? s[1] : NaN; }
      function eq(i) {
        var a = A[i][0], c = A[i][1];
        var s = (a === 1 ? "" : F.fmt(a, 0)) + "x " + (c < 0 ? "− " : "+ ") + (Math.abs(c) === 1 ? "" : F.fmt(Math.abs(c), 0)) + "y = " + F.fmt(bv[i], 1);
        return s;
      }
      // Row picture: the lines a_i1·x + a_i2·y = b_i
      [t.c.blue, t.c.orange].forEach(function (col, i) {
        Rw.create("line", [function () { return -bv[i]; }, function () { return A[i][0]; }, function () { return A[i][1]; }], ink(col, 2.5));
      });
      Rw.create("point", [sx, sy], dot(t.fg, { size: 5, fixed: true }));
      // equation labels in the top-right corner (empty for the default b), on a background so a line can pass under them
      var tagCss = "background:" + t.bg + ";padding:0 3px;border-radius:3px";
      function rx() { return Rw.getBoundingBox()[2] - 0.15; }
      function ty(k) { return function () { return Rw.getBoundingBox()[1] - 0.2 - 0.65 * k; }; }
      label(Rw, rx, ty(0), function () { return "row 1: " + eq(0); }, t.c.blue, { anchorX: "right", anchorY: "top", fontSize: 13.5, cssStyle: tagCss });
      label(Rw, rx, ty(1), function () { return "row 2: " + eq(1); }, t.c.orange, { anchorX: "right", anchorY: "top", fontSize: 13.5, cssStyle: tagCss });
      // Column picture
      function a1() { return [A[0][0], A[1][0]]; }
      function a2() { return [A[0][1], A[1][1]]; }
      var colLine = Cl.create("line", [[0, 0], [function () { return a1()[0]; }, function () { return a1()[1]; }]],
        ink(t.c.purple, 1.5, { dash: 2, visible: false }));
      Cl.create("arrow", [[0, 0], [function () { return a1()[0]; }, function () { return a1()[1]; }]], arrowInk(F.alpha(t.c.green, 0.55), 2));
      Cl.create("arrow", [[0, 0], [function () { return a2()[0]; }, function () { return a2()[1]; }]], arrowInk(F.alpha(t.c.purple, 0.55), 2));
      function P1() { return [sx() * a1()[0], sx() * a1()[1]]; }
      Cl.create("arrow", [[0, 0], [function () { return P1()[0]; }, function () { return P1()[1]; }]], arrowInk(t.c.green, 3.5));
      Cl.create("arrow", [[function () { return P1()[0]; }, function () { return P1()[1]; }],
        [function () { return P1()[0] + sy() * a2()[0]; }, function () { return P1()[1] + sy() * a2()[1]; }]], arrowInk(t.c.purple, 3.5));
      label(Cl, function () { return a1()[0] + 0.35; }, function () { return a1()[1] - 0.35; }, "column 1", t.c.green, { fontSize: 12 });
      label(Cl, function () { return a2()[0] - 0.4; }, function () { return a2()[1] + 0.4; }, "column 2", t.c.purple, { fontSize: 12 });
      var Bp = Cl.create("point", bv.slice(), dot(t.c.red, { name: "b", size: 6, snapToGrid: true, snapSizeX: 0.5, snapSizeY: 0.5,
        label: { offset: [8, 10], strokeColor: t.c.red, fontSize: 15, highlight: false } }));
      var ro = F.readout();
      function upd() {
        bv = [Bp.X(), Bp.Y()];
        Rw.update();
        var s = sol(), f2 = function (v) { return F.fmt(v, 2); };
        if (s && Math.abs(det()) > 1e-12) {
          ro.set("row picture: the two lines cross at (x, y) = (" + f2(s[0]) + ", " + f2(s[1]) + ")" +
            "\ncolumn picture: " + f2(s[0]) + "·" + vec(F, a1(), 0) + " + " + f2(s[1]) + "·" + vec(F, a2(), 0) + " = " + vec(F, bv, 1) + " = b");
        } else if (s) {
          ro.set("row picture: the two equations are the same line: infinitely many solutions (x + y = " + F.fmt(bv[0], 1) + ")" +
            "\ncolumn picture: b lies on the line through the (parallel) columns; one solution is x = y = " + f2(s[0]));
        } else {
          ro.set("row picture: the lines are parallel and never meet: no solution" +
            "\ncolumn picture: every combination x·(1, 1) + y·(1, 1) lies on the dashed line, and b = " + vec(F, bv, 1) + " is off it");
        }
      }
      Cl.on("update", upd);
      var c = F.controls();
      F.select(c, "Matrix A", [["ind", "[[2, −1], [1, 1]]: independent columns"], ["par", "[[1, 1], [1, 1]]: parallel columns"]], "ind", function (v) {
        A = MATS[v];
        colLine.setAttribute({ visible: v === "par" });
        Cl.update(); upd();
      });
      upd();
    }
  });

  Figs.define("mid-la-rank-collapse", {
    title: "Rank–nullity: a rank-1 matrix keeps one direction and crushes the other",
    libs: ["jsxgraph"],
    hint: "Drag x (blue, left). A = [[1, 2], [2, 4]] sends it to Ax (right), always on the purple line: the column space. Every input on the blue dashed line lands on the same output, because they differ by a vector of the null space (red), which A sends to 0. x splits into a row-space part (green) and a null-space part (red), and only the row-space part survives.",
    render: function (F) {
      var t = F.t;
      var MATS = { r1: [[1, 2], [2, 4]], r2: [[2, 1], [1, 2]] };
      var key = "r1", A = MATS.r1;
      var st = twoStages(F, 320);
      var In = F.board(st[0], { boundingbox: [-3, 3, 3, -3], keepaspectratio: true });
      var Out = F.board(st[1], { boundingbox: [-13, 13, 13, -13], keepaspectratio: true });
      var r = [1, 2], n = [-2, 1];   // row-space and null-space directions of the rank-1 matrix
      function rk1() { return key === "r1"; }
      function K(v) { return function () { return rk1() ? v() : NaN; }; }
      var X = In.create("point", [1.5, 0.5], dot(t.c.blue, { name: "x", size: 6, snapToGrid: true, snapSizeX: 0.25, snapSizeY: 0.25,
        label: { offset: [8, 10], strokeColor: t.c.blue, fontSize: 15, highlight: false } }));
      // keep x within radius 2.25 so that Ax stays on the output board
      X.on("drag", function () {
        var nn = Math.hypot(X.X(), X.Y());
        if (nn > 2.25) X.moveTo([X.X() * 2.25 / nn, X.Y() * 2.25 / nn]);
      });
      function xr() { var k = (X.X() * r[0] + X.Y() * r[1]) / 5; return [k * r[0], k * r[1]]; }
      function xn() { var k = (X.X() * n[0] + X.Y() * n[1]) / 5; return [k * n[0], k * n[1]]; }
      In.create("line", [[0, 0], [K(function () { return n[0]; }), K(function () { return n[1]; })]], ink(t.c.red, 2.5));
      In.create("line", [[0, 0], [K(function () { return r[0]; }), K(function () { return r[1]; })]], ink(t.c.green, 2, { dash: 2 }));
      In.create("line", [X, [K(function () { return X.X() + n[0]; }), K(function () { return X.Y() + n[1]; })]], ink(t.c.blue, 1.5, { dash: 3 }));
      In.create("segment", [X, [K(function () { return xr()[0]; }), K(function () { return xr()[1]; })]], ink(t.muted, 1, { dash: 1 }));
      In.create("segment", [X, [K(function () { return xn()[0]; }), K(function () { return xn()[1]; })]], ink(t.muted, 1, { dash: 1 }));
      In.create("point", [K(function () { return xr()[0]; }), K(function () { return xr()[1]; })], dot(t.c.green, { size: 4, fixed: true }));
      In.create("point", [K(function () { return xn()[0]; }), K(function () { return xn()[1]; })], dot(t.c.red, { size: 4, fixed: true }));
      In.create("arrow", [[0, 0], X], arrowInk(t.c.blue, 2.5));
      label(In, K(function () { return -2.35; }), K(function () { return 1.55; }), "null space", t.c.red, { fontSize: 12 });
      label(In, K(function () { return 1.75; }), K(function () { return 2.7; }), "row space", t.c.green, { fontSize: 12, anchorX: "left" });
      label(In, -2.8, -2.7, "inputs (ℝ²)", t.muted, { anchorX: "left", fontSize: 12 });
      // outputs
      function Ax() { return mv(A, [X.X(), X.Y()]); }
      Out.create("line", [[0, 0], [K(function () { return 1; }), K(function () { return 2; })]], ink(t.c.purple, 2.5));
      Out.create("arrow", [[0, 0], [function () { return Ax()[0]; }, function () { return Ax()[1]; }]], arrowInk(t.c.blue, 2.5));
      Out.create("point", [function () { return Ax()[0]; }, function () { return Ax()[1]; }], dot(t.c.blue, { size: 5, fixed: true }));
      label(Out, function () { return Ax()[0] + 2.2; }, function () { return Ax()[1] - 0.6; }, "Ax", t.c.blue, { fontSize: 15 });
      label(Out, K(function () { return 6.4; }), K(function () { return 9; }), "column space", t.c.purple, { fontSize: 12, anchorX: "left" });
      label(Out, -12.2, -11.7, "outputs (ℝ²)", t.muted, { anchorX: "left", fontSize: 12 });
      var ro = F.readout();
      function upd() {
        Out.update();
        var x = [X.X(), X.Y()], y = Ax();
        if (rk1()) {
          ro.set("x = " + vec(F, x) + " = row-space part " + vec(F, xr()) + " + null-space part " + vec(F, xn()) +
            "\nAx = " + vec(F, y) + " = A·(row-space part); the null-space part goes to (0, 0)" +
            "\nrank 1 (one direction kept) + nullity 1 (one crushed) = 2 input dimensions");
        } else {
          ro.set("x = " + vec(F, x) + "   →   Ax = " + vec(F, y) +
            "\nThis A is invertible: nothing but 0 goes to 0, so each output comes from exactly one input." +
            "\nrank 2 (both directions kept) + nullity 0 = 2 input dimensions");
        }
      }
      In.on("update", upd);
      var c = F.controls();
      F.select(c, "Matrix A", [["r1", "[[1, 2], [2, 4]]: rank 1"], ["r2", "[[2, 1], [1, 2]]: rank 2"]], key, function (v) {
        key = v; A = MATS[v]; In.update(); upd();
      });
      upd();
    }
  });

  Figs.define("mid-la-eigen-powers", {
    title: "Apply A again and again: the vector swings toward the dominant eigenvector",
    libs: ["jsxgraph"],
    hint: "Move the step slider to apply A k times, starting from x₀ (drag it). Purple dashed lines: the eigen-directions. For the growing matrices the points are drawn scaled to length 1 (as power iteration does), because the vectors themselves grow too fast to fit. Try every preset: the Markov chain settles on its steady state, and complex eigenvalues spiral.",
    render: function (F) {
      var t = F.t, c30 = Math.cos(Math.PI / 6), s30 = Math.sin(Math.PI / 6);
      var PRE = {
        sym: { A: [[2, 1], [1, 2]], norm: true },
        markov: { A: [[0.9, 0.3], [0.1, 0.7]], norm: false },
        fib: { A: [[1, 1], [1, 0]], norm: true },
        spiral: { A: [[0.9 * c30, -0.9 * s30], [0.9 * s30, 0.9 * c30]], norm: false }
      };
      var key = "sym", P = PRE[key], k = 6, KMAX = 15, E = eig2(P.A);
      var tagCss = "background:" + t.bg + ";padding:0 3px;border-radius:3px";
      var b = F.board(squareStage(F, 400, 480), { boundingbox: [-1.6, 1.6, 1.6, -1.6], keepaspectratio: true });
      var circ = b.create("circle", [[0, 0], 1], ink(t.faint, 1.2, { fillOpacity: 0 }));
      var X0 = b.create("point", [1, 0], dot(t.c.blue, { name: "x₀", size: 6, snapToGrid: true, snapSizeX: 0.1, snapSizeY: 0.1,
        label: { offset: [6, 12], strokeColor: t.c.blue, fontSize: 15, highlight: false } }));
      function traj() {
        var x = [X0.X(), X0.Y()], out = [x];
        for (var j = 0; j < KMAX; j++) { x = mv(P.A, x); out.push(x); }
        return out;
      }
      function shown(j) { var v = traj()[j]; return P.norm ? unit(v) : v; }
      var eLines = [0, 1].map(function (i) {
        function ev() { return E ? E[i].v : [NaN, NaN]; }
        var ln = b.create("line", [[0, 0], [function () { return ev()[0]; }, function () { return ev()[1]; }]], ink(t.c.purple, 1.5, { dash: 2 }));
        // label the line where it runs through the upper half of the board
        function up() { return ev()[1] < 0 ? -1 : 1; }
        label(b, function () { return 1.38 * ev()[0] * up(); }, function () { return 1.38 * ev()[1] * up() + 0.09; },
          function () { return E ? "λ" + (i ? "₂" : "₁") + " = " + F.fmt(E[i].l, 3) : ""; }, t.c.purple, { fontSize: 13, cssStyle: tagCss });
        return ln;
      });
      var path = b.create("curve", [[0], [0]], ink(F.alpha(t.c.orange, 0.7), 1.5));
      path.updateDataArray = function () {
        var X = [], Y = [];
        for (var j = 0; j <= k; j++) { var v = shown(j); X.push(v[0]); Y.push(v[1]); }
        this.dataX = X; this.dataY = Y;
      };
      var pts = [];
      for (var j = 1; j <= KMAX; j++) (function (j) {
        pts.push(b.create("point", [function () { return shown(j)[0]; }, function () { return shown(j)[1]; }],
          dot(t.c.orange, { size: 3, fixed: true, fillOpacity: 0.35 + 0.65 * j / KMAX, strokeOpacity: 0.35 + 0.65 * j / KMAX })));
      })(j);
      b.create("arrow", [[0, 0], [function () { return shown(k)[0]; }, function () { return shown(k)[1]; }]], arrowInk(t.c.orange, 3));
      // the x_k label sits beside the arrow tip, off to the side (perpendicular), so it never covers the eigen-line the arrow lies on
      function side() { var v = shown(k), n = norm(v); return n < 1e-9 ? [0, 1] : [-v[1] / n, v[0] / n]; }
      label(b, function () { return shown(k)[0] + 0.17 * side()[0]; }, function () { return shown(k)[1] + 0.17 * side()[1]; }, function () { return "x" + subk(k); }, t.c.orange, { fontSize: 15, cssStyle: tagCss });
      function digits(n, set) { return String(n).split("").map(function (d) { return set[+d]; }).join(""); }
      function subk(n) { return digits(n, "₀₁₂₃₄₅₆₇₈₉"); }
      function sync() {
        E = eig2(P.A);
        circ.setAttribute({ visible: P.norm });
        eLines.forEach(function (ln) { ln.setAttribute({ visible: !!E }); });
        pts.forEach(function (p, i) { p.setAttribute({ visible: i + 1 <= k }); });
        b.update(); upd();
      }
      var ro = F.readout();
      function upd() {
        var xs = traj(), xk = xs[k];
        var s = "A = " + mat(F, P.A, 3) + "     x" + subk(k) + " = A" + (k === 1 ? "" : digits(k, "⁰¹²³⁴⁵⁶⁷⁸⁹")) + "x₀ = " + (Math.abs(xk[0]) > 1e4 || Math.abs(xk[1]) > 1e4 ? "(" + sci(F, xk[0]) + ", " + sci(F, xk[1]) + ")" : vec(F, xk, 3));
        if (E) {
          var v1 = E[0].v, v2 = E[1].v, x0 = xs[0], d = v1[0] * v2[1] - v1[1] * v2[0];
          var c1 = (x0[0] * v2[1] - x0[1] * v2[0]) / d, c2 = (v1[0] * x0[1] - v1[1] * x0[0]) / d;
          var g1 = c1 * Math.pow(E[0].l, k), g2 = c2 * Math.pow(E[1].l, k);
          var ang = Math.acos(Math.min(1, Math.abs(unit(xk)[0] * v1[0] + unit(xk)[1] * v1[1]))) * 180 / Math.PI;
          s += "\nx" + subk(k) + " = c₁λ₁ᵏv₁ + c₂λ₂ᵏv₂ with c₁λ₁ᵏ = " + sci(F, g1) + " and c₂λ₂ᵏ = " + sci(F, g2) +
            "\nangle between x" + subk(k) + " and the λ₁ direction: " + (norm(xk) < 1e-12 ? "undefined" : F.fmt(ang, 2) + "°") +
            (key === "markov" ? "   (steady state (0.75, 0.25); the gap shrinks by λ₂ = 0.6 per step)" : "");
        } else {
          s += "\ncomplex eigenvalues 0.9·e^(±i·30°): each step rotates by 30° and shrinks by 0.9, so the points spiral into 0";
        }
        ro.set(s);
      }
      b.on("update", upd);
      var c = F.controls();
      F.select(c, "Matrix", [["sym", "[[2, 1], [1, 2]]: λ = 3, 1"], ["markov", "Markov chain: λ = 1, 0.6"], ["fib", "Fibonacci [[1, 1], [1, 0]]"],
        ["spiral", "0.9 × rotation by 30° (complex λ)"]], key, function (v) { key = v; P = PRE[v]; sync(); });
      F.slider(c, "steps k", { min: 0, max: KMAX, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = v; sync(); });
      F.button(c, "Reset x₀", function () { X0.moveTo([1, 0]); sync(); });
      sync();
    }
  });

  Figs.define("mid-la-quadratic-form", {
    title: "A quadratic form xᵀAx: eigenvectors are its axes, eigenvalue signs give its shape",
    libs: ["plotly"],
    hint: "Set the symmetric matrix A = [[a, b], [b, c]] with the sliders (or pick a preset). Colours: f(x) = xᵀAx, red above 0, blue below. Thick line: the level set f = 1. Lines through the origin: the eigenvectors (green where f curves up, red where it curves down). On the dashed unit circle, f is largest along the top eigenvector and smallest along the other: the Rayleigh quotient.",
    render: function (F) {
      var t = F.t, a = 2, bb = 1, cc = 2;
      var stage = squareStage(F, 420, 520), ro, sl = {};
      var g = F.linspace(-2, 2, 81);
      function draw() {
        var Z = g.map(function (y) { return g.map(function (x) { return a * x * x + 2 * bb * x * y + cc * y * y; }); });
        var zmax = Math.max(1, Math.max.apply(null, Z.map(function (r) { return Math.max.apply(null, r.map(Math.abs)); })));
        var E = eig2([[a, bb], [bb, cc]]);
        E.sort(function (p, q) { return q.l - p.l; });          // λ₁ ≥ λ₂
        var traces = [
          { type: "contour", x: g, y: g, z: Z, colorscale: t.div, zmin: -zmax, zmax: zmax, ncontours: 22, showscale: false,
            contours: { coloring: "heatmap" }, line: { width: 0.5, color: F.alpha(t.fg, 0.25) }, hovertemplate: "x=%{x:.2f}, y=%{y:.2f}<br>f=%{z:.2f}<extra></extra>" },
          { type: "contour", x: g, y: g, z: Z, showscale: false, autocontour: false, contours: { coloring: "lines", start: 1, end: 1, size: 1 },
            colorscale: [[0, t.fg], [1, t.fg]], line: { width: 3.5 }, hoverinfo: "skip" },
          { x: F.linspace(0, 2 * Math.PI, 121).map(Math.cos), y: F.linspace(0, 2 * Math.PI, 121).map(Math.sin), mode: "lines",
            line: { color: t.fg, width: 1.2, dash: "dot" }, hoverinfo: "skip" }
        ];
        E.forEach(function (e, i) {
          var col = e.l > 1e-9 ? t.c.green : e.l < -1e-9 ? t.c.red : t.c.gray;
          traces.push({ x: [-2.2 * e.v[0], 2.2 * e.v[0]], y: [-2.2 * e.v[1], 2.2 * e.v[1]], mode: "lines", line: { color: col, width: 2.5 }, hoverinfo: "skip" });
          traces.push({ x: [e.v[0], -e.v[0]], y: [e.v[1], -e.v[1]], mode: "markers", marker: { size: 9, color: col, line: { color: t.bg, width: 1.5 } }, hoverinfo: "skip" });
          // label just outside the unit circle, along the eigenvector, so it clears the level-set curve
          traces.push({ x: [1.32 * e.v[0]], y: [1.32 * e.v[1]], mode: "text", textposition: "middle right", text: [" " + (i ? "min " : "max ") + F.fmt(e.l, 2)],
            textfont: { color: t.fg, size: 12 }, hoverinfo: "skip" });
        });
        var pr = F.plot(stage, traces, {
          margin: { l: 40, r: 10, t: 8, b: 36 },
          xaxis: { range: [-2, 2], title: { text: "x" }, zeroline: false }, yaxis: { range: [-2, 2], title: { text: "y" }, zeroline: false, scaleanchor: "x" }
        });
        var l1 = E[0].l, l2 = E[1].l, eps = 1e-9, kind;
        if (l2 > eps) kind = "both > 0: positive definite (a bowl). The level set f = 1 is an ellipse with semi-axes 1/√λ = " + F.fmt(1 / Math.sqrt(l1), 2) + " and " + F.fmt(1 / Math.sqrt(l2), 2);
        else if (l1 < -eps) kind = "both < 0: negative definite (a dome). f never reaches 1";
        else if (l1 > eps && l2 < -eps) kind = "opposite signs: indefinite (a saddle). The level set f = 1 is a hyperbola";
        else if (l1 > eps || l2 < -eps) kind = "one is 0: semidefinite (a trough, flat along one eigenvector)";
        else kind = "both 0: f = 0 everywhere";
        var term = function (k, s, first) { return k === 0 ? "" : (first ? (k < 0 ? "−" : "") : (k < 0 ? " − " : " + ")) + (Math.abs(k) === 1 ? "" : F.fmt(Math.abs(k), 1)) + s; };
        var poly = (term(a, "x²", true) + term(2 * bb, "xy", !a) + term(cc, "y²", !a && !bb)) || "0";
        ro.set("A = " + mat(F, [[a, bb], [bb, cc]], 1) + "    f(x, y) = " + poly +
          "\nλ₁ = " + F.fmt(l1, 3) + " along " + vec(F, E[0].v) + ",  λ₂ = " + F.fmt(l2, 3) + " along " + vec(F, E[1].v) + "  (perpendicular)" +
          "\n" + kind + ".");
        return pr;
      }
      var c = F.controls();
      F.select(c, "Preset", [["bowl", "2x² + 2xy + 2y² (bowl)"], ["saddle", "x² + 4xy + y² (saddle)"], ["trough", "x² + 2xy + y² (trough)"],
        ["dome", "−x² − y² (dome)"]], "bowl", function (v) {
        var p = { bowl: [2, 1, 2], saddle: [1, 2, 1], trough: [1, 1, 1], dome: [-1, 0, -1] }[v];
        a = p[0]; bb = p[1]; cc = p[2]; sl.a.set(a); sl.b.set(bb); sl.c.set(cc); draw();
      });
      var o = { min: -3, max: 3, step: 0.1, format: function (v) { return F.fmt(v, 1); } };
      function r1(v) { return Math.round(v * 10) / 10; }
      sl.a = F.slider(c, "a", extend(o, { value: a }), function (v) { a = r1(v); draw(); });
      sl.b = F.slider(c, "b", extend(o, { value: bb }), function (v) { bb = r1(v); draw(); });
      sl.c = F.slider(c, "c", extend(o, { value: cc }), function (v) { cc = r1(v); draw(); });
      ro = F.readout();
      return draw();
    }
  });

  Figs.define("mid-la-svd-lowrank", {
    title: "Low-rank approximation: rebuild a picture from its top k singular values",
    libs: ["plotly"],
    hint: "A 32 × 48 toy picture is a matrix of brightness values. Raise k: Aₖ = σ₁u₁v₁ᵀ + … + σₖuₖvₖᵀ keeps the k largest singular values (blue bars, log scale) and drops the rest (grey). Broad shapes come first, sharp edges like the roof need many terms. By Eckart–Young no rank-k matrix gets closer.",
    render: function (F) {
      var t = F.t, m = 32, n = 48, k = 4;
      // The picture: sky, ground, sun, a house with a dark roof, door and windows, a tree.
      var A = [];
      for (var i = 0; i < m; i++) {
        var row = [];
        for (var j = 0; j < n; j++) {
          var v = i < 23 ? 0.82 - 0.3 * i / 22 : 0.3;
          if (Math.hypot(i - 7, j - 38) < 4.6) v = 1;
          if (i >= 15 && i <= 27 && j >= 6 && j <= 22) v = 0.66;
          if (i >= 6 && i < 15 && Math.abs(j - 14) <= (i - 6) * 1.2 + 0.5) v = 0.16;
          if (i >= 20 && i <= 27 && j >= 12 && j <= 16) v = 0.1;
          if (i >= 17 && i <= 19 && ((j >= 8 && j <= 10) || (j >= 18 && j <= 20))) v = 0.95;
          if (i >= 21 && i <= 27 && j >= 31 && j <= 32) v = 0.14;
          if (Math.hypot(i - 16, (j - 31.5) * 0.9) < 5) v = 0.24;
          row.push(v);
        }
        A.push(row);
      }
      // SVD by one-sided Jacobi (Hestenes): rotate column pairs of M = A·V until they are orthogonal.
      var M = A.map(function (r) { return r.slice(); });
      var V = []; for (var p = 0; p < n; p++) { V.push([]); for (var q = 0; q < n; q++) V[p].push(p === q ? 1 : 0); }
      for (var sweep = 0; sweep < 30; sweep++) {
        var off = 0;
        for (p = 0; p < n - 1; p++) for (q = p + 1; q < n; q++) {
          var al = 0, be = 0, ga = 0;
          for (i = 0; i < m; i++) { al += M[i][p] * M[i][p]; be += M[i][q] * M[i][q]; ga += M[i][p] * M[i][q]; }
          if (Math.abs(ga) <= 1e-13 * Math.sqrt(al * be) || Math.abs(ga) < 1e-300) continue;
          off = Math.max(off, Math.abs(ga) / Math.sqrt(al * be));
          var ze = (be - al) / (2 * ga), tt = (ze >= 0 ? 1 : -1) / (Math.abs(ze) + Math.sqrt(1 + ze * ze));
          var cs = 1 / Math.sqrt(1 + tt * tt), sn = cs * tt;
          for (i = 0; i < m; i++) { var x1 = M[i][p], x2 = M[i][q]; M[i][p] = cs * x1 - sn * x2; M[i][q] = sn * x1 + cs * x2; }
          for (i = 0; i < n; i++) { var v1 = V[i][p], v2 = V[i][q]; V[i][p] = cs * v1 - sn * v2; V[i][q] = sn * v1 + cs * v2; }
        }
        if (off < 1e-12) break;
      }
      var order = [], sig = [];
      for (q = 0; q < n; q++) { var s2 = 0; for (i = 0; i < m; i++) s2 += M[i][q] * M[i][q]; sig.push(Math.sqrt(s2)); order.push(q); }
      order.sort(function (x, y) { return sig[y] - sig[x]; });
      // keep the nonzero singular values: their number is the rank (19 for this picture: some rows repeat)
      var S = order.map(function (q) { return sig[q]; }).filter(function (s) { return s > 1e-9 * sig[order[0]]; });
      var rank = S.length;
      var tot = S.reduce(function (s, x) { return s + x * x; }, 0);
      function approx(kk) {
        var B = [];
        for (var i = 0; i < m; i++) {
          var r = [];
          for (var j = 0; j < n; j++) { var s = 0; for (var h = 0; h < kk; h++) { var q = order[h]; s += M[i][q] * V[j][q]; } r.push(s); }
          B.push(r);
        }
        return B;
      }
      var gray = [[0, "rgb(18,18,22)"], [1, "rgb(246,246,246)"]];
      var row2 = F.el("div", "fig-row", null, F.body);
      var dl = F.el("div", "fig-stage", null, row2), dr = F.el("div", "fig-stage", null, row2);
      dl.style.height = dr.style.height = "230px";
      var bars = F.stage(190), ro;
      var imgLay = function (ttl) {
        return { margin: { l: 8, r: 8, t: 26, b: 8 }, title: { text: ttl, font: { size: 13, color: t.fg }, y: 0.98 },
          xaxis: { visible: false, constrain: "domain" }, yaxis: { visible: false, autorange: "reversed", scaleanchor: "x", constrain: "domain" } };
      };
      var p0 = F.plot(dl, [{ type: "heatmap", z: A, colorscale: gray, zmin: 0, zmax: 1, showscale: false, hoverinfo: "skip" }], imgLay("original A, " + m + " × " + n + ", rank " + rank));
      function draw() {
        var B = approx(k);
        var p1 = F.plot(dr, [{ type: "heatmap", z: B, colorscale: gray, zmin: 0, zmax: 1, showscale: false, hoverinfo: "skip" }], imgLay("Aₖ, rank " + k));
        var p2 = F.plot(bars, [{ type: "bar", x: S.map(function (_, i) { return i + 1; }), y: S,
          marker: { color: S.map(function (_, i) { return i < k ? t.c.blue : F.alpha(t.c.gray, 0.45); }) },
          hovertemplate: "σ%{x} = %{y:.3f}<extra></extra>" }], {
          margin: { l: 52, r: 10, t: 6, b: 40 }, bargap: 0.15,
          xaxis: { title: { text: "i" }, dtick: 2, range: [0.4, rank + 0.6] }, yaxis: { title: { text: "σᵢ (log scale)" }, type: "log" }
        });
        var rest = S.slice(k).reduce(function (s, x) { return s + x * x; }, 0);
        var store = k * (m + n + 1);
        ro.set("k = " + k + ":  stores k·(m + n + 1) = " + store + " numbers instead of m·n = " + (m * n) + " (" + Math.round(100 * store / (m * n)) + "%)" +
          "\nrelative error ‖A − Aₖ‖_F / ‖A‖_F = √(σ²ₖ₊₁ + … ) / √(σ²₁ + … ) = " + (100 * Math.sqrt(rest / tot)).toFixed(1) + "%" +
          "      largest stretch of the error = σₖ₊₁ = " + (k < rank ? F.fmt(S[k], 3) : "0 (exact)"));
        return Promise.all([p1, p2]);
      }
      var c = F.controls();
      F.slider(c, "rank k", { min: 1, max: rank, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = v; draw(); });
      ro = F.readout();
      return Promise.all([p0, draw()]);
    }
  });

  /* ====================================================== Multivariable */

  Figs.define("mid-mv-hessian-saddle", {
    title: "Near a critical point, f is a bowl, a dome or a saddle: the Hessian's eigenvalues decide",
    libs: ["plotly"],
    hint: "Pick a critical point. The surface is f near that point; the translucent orange surface is its second-order Taylor model f(p) + ½hᵀHh. The coloured curves run along the Hessian's eigenvectors: green where f curves up (λ > 0), red where it curves down (λ < 0). Drag to rotate.",
    render: function (F) {
      var t = F.t;
      var f1 = function (x, y) { return x * x * x - 3 * x + y * y; }, f2 = function (x, y) { return x * x + 4 * x * y + y * y; };
      var CASES = {
        min: { f: f1, p: [1, 0], H: [[6, 0], [0, 2]], name: "f = x³ − 3x + y² at (1, 0)" },
        sad: { f: f1, p: [-1, 0], H: [[-6, 0], [0, 2]], name: "f = x³ − 3x + y² at (−1, 0)" },
        tilt: { f: f2, p: [0, 0], H: [[2, 4], [4, 2]], name: "f = x² + 4xy + y² at (0, 0)" }
      };
      var key = "min", showQ = true, R = 1.2;
      var stage = F.stage(400), ro;
      function draw() {
        var C = CASES[key], px = C.p[0], py = C.p[1], f0 = C.f(px, py);
        var hs = F.linspace(-R, R, 41), xs = hs.map(function (h) { return px + h; }), ys = hs.map(function (h) { return py + h; });
        var Z = hs.map(function (hy) { return hs.map(function (hx) { return C.f(px + hx, py + hy); }); });
        var Q = hs.map(function (hy) { return hs.map(function (hx) {
          return f0 + 0.5 * (C.H[0][0] * hx * hx + 2 * C.H[0][1] * hx * hy + C.H[1][1] * hy * hy); }); });
        var E = eig2(C.H);
        var traces = [{ type: "surface", x: xs, y: ys, z: Z, colorscale: "Viridis", showscale: false, opacity: 0.93,
          contours: { z: { show: true, usecolormap: true, width: 1, project: { z: false } } }, hovertemplate: "x=%{x:.2f}<br>y=%{y:.2f}<br>f=%{z:.2f}<extra></extra>" }];
        if (showQ) traces.push({ type: "surface", x: xs, y: ys, z: Q, colorscale: [[0, t.c.orange], [1, t.c.orange]], showscale: false, opacity: 0.35, hoverinfo: "skip" });
        E.forEach(function (e) {
          var col = e.l > 0 ? t.c.green : t.c.red, sx = [], sy = [], sz = [];
          F.linspace(-R, R, 61).forEach(function (s) {
            var hx = s * e.v[0], hy = s * e.v[1];
            if (Math.abs(hx) <= R + 1e-9 && Math.abs(hy) <= R + 1e-9) { sx.push(px + hx); sy.push(py + hy); sz.push(C.f(px + hx, py + hy) + 0.03); }
          });
          traces.push({ type: "scatter3d", mode: "lines", x: sx, y: sy, z: sz, line: { color: col, width: 8 }, hoverinfo: "skip" });
        });
        traces.push({ type: "scatter3d", mode: "markers", x: [px], y: [py], z: [f0 + 0.03], marker: { size: 5, color: t.fg }, hoverinfo: "skip" });
        var pr = F.plot(stage, traces, {
          margin: { l: 0, r: 0, t: 0, b: 0 },
          scene: { xaxis: { title: { text: "x" } }, yaxis: { title: { text: "y" } }, zaxis: { title: { text: "f" } },
            camera: { eye: { x: 1.55, y: -1.55, z: 0.95 } }, aspectmode: "manual", aspectratio: { x: 1, y: 1, z: 0.7 } }
        });
        var verdict = E[0].l > 0 && E[1].l > 0 ? "all positive: positive definite → strict local minimum"
          : E[0].l < 0 && E[1].l < 0 ? "all negative → strict local maximum" : "opposite signs → saddle point";
        ro.set(C.name + "     ∇f = (0, 0)     H = " + mat(F, C.H, 0) +
          "\neigenvalues " + E.map(function (e) { return F.fmt(e.l, 2) + " along " + vec(F, e.v); }).join("  and  ") + ":  " + verdict +
          (key === "tilt" ? "\nBoth diagonal entries are positive, yet it is a saddle: the cross term 4xy tilts the axes." : ""));
        return pr;
      }
      var c = F.controls();
      F.select(c, "Critical point", [["min", "x³ − 3x + y² at (1, 0)"], ["sad", "x³ − 3x + y² at (−1, 0)"], ["tilt", "x² + 4xy + y² at (0, 0)"]], key,
        function (v) { key = v; draw(); });
      F.toggle(c, "Show the quadratic model", true, function (on) { showQ = on; draw(); });
      ro = F.readout();
      return draw();
    }
  });

  Figs.define("mid-mv-polar-jacobian", {
    title: "Why dx dy = r dr dθ: a polar cell is r times bigger than its (r, θ) rectangle",
    libs: ["jsxgraph"],
    hint: "Left: a small rectangle dr × dθ in the (r, θ) plane. Right: where (x, y) = (r cos θ, r sin θ) sends it, a curved cell with sides about dr and r·dθ (dashed rectangle). Move it outward: the same dr × dθ covers more area. Shrink the cell: the area ratio tends to r = |det J|.",
    render: function (F) {
      var t = F.t, r = 1.2, th = Math.PI / 6, d = 0.3;
      var st = twoStages(F, 320);
      var P = F.board(st[0], { boundingbox: [-0.35, 6.75, 2.3, -0.6], keepaspectratio: false });
      var X = F.board(st[1], { boundingbox: [-2.3, 2.3, 2.3, -2.3], keepaspectratio: true });
      var i;
      for (i = 1; i <= 8; i++) {
        P.create("segment", [[i / 4, 0], [i / 4, 2 * Math.PI]], ink(t.faint, 1));
        X.create("circle", [[0, 0], i / 4], ink(t.faint, 1, { fillOpacity: 0 }));
      }
      for (i = 0; i <= 16; i++) {
        var a = i * Math.PI / 8;
        P.create("segment", [[0, a], [2, a]], ink(t.faint, 1));
        if (i < 16) X.create("segment", [[0, 0], [2 * Math.cos(a), 2 * Math.sin(a)]], ink(t.faint, 1));
      }
      label(P, 2.17, -0.35, "r", t.muted, { fontSize: 14 });
      label(P, -0.2, 6.5, "θ", t.muted, { fontSize: 14 });
      region(P, t.c.orange, 0.45, function () { return [[r, r + d, r + d, r, r], [th, th, th + d, th + d, th]]; });
      region(X, t.c.orange, 0.45, function () {
        var Xs = [], Ys = [], s, n = 24;
        for (s = 0; s <= n; s++) { var a1 = th + d * s / n; Xs.push(r * Math.cos(a1)); Ys.push(r * Math.sin(a1)); }
        for (s = n; s >= 0; s--) { var a2 = th + d * s / n; Xs.push((r + d) * Math.cos(a2)); Ys.push((r + d) * Math.sin(a2)); }
        Xs.push(Xs[0]); Ys.push(Ys[0]);
        return [Xs, Ys];
      });
      // the approximating rectangle: sides dr (outward) and r·dθ (sideways)
      var rect = X.create("curve", [[0], [0]], ink(t.fg, 1.5, { dash: 2 }));
      rect.updateDataArray = function () {
        var e = [Math.cos(th), Math.sin(th)], p = [-Math.sin(th), Math.cos(th)], w = r * d;
        var c0 = [r * e[0], r * e[1]], c1 = [(r + d) * e[0], (r + d) * e[1]];
        this.dataX = [c0[0], c1[0], c1[0] + w * p[0], c0[0] + w * p[0], c0[0]];
        this.dataY = [c0[1], c1[1], c1[1] + w * p[1], c0[1] + w * p[1], c0[1]];
      };
      label(P, function () { return r + d / 2; }, function () { return th - 0.28; }, "dr", t.fg, { fontSize: 13 });
      label(P, function () { return r + d + 0.16; }, function () { return th + d / 2; }, "dθ", t.fg, { fontSize: 13 });
      label(X, function () { return (r + d / 2) * Math.cos(th) + 0.22 * Math.sin(th); }, function () { return (r + d / 2) * Math.sin(th) - 0.22 * Math.cos(th); }, "dr", t.fg, { fontSize: 13 });
      label(X, function () { return (r + d + 0.3) * Math.cos(th + d / 2); }, function () { return (r + d + 0.3) * Math.sin(th + d / 2); }, "r dθ", t.fg, { fontSize: 13 });
      label(P, 0.02, 6.5, "(r, θ) plane", t.muted, { anchorX: "left", fontSize: 12 });
      label(X, -2.2, 2.1, "(x, y) plane", t.muted, { anchorX: "left", fontSize: 12 });
      var ro = F.readout();
      function upd() {
        P.update(); X.update();
        var exact = 0.5 * ((r + d) * (r + d) - r * r) * d;
        ro.set("(r, θ) cell: dr × dθ = " + F.fmt(d, 2) + " × " + F.fmt(d, 2) + " = " + F.fmt(d * d, 4) +
          "\n(x, y) cell: ½((r + dr)² − r²)·dθ = (r + dr/2)·dr·dθ = " + F.fmt(exact, 4) +
          "\nratio = r + dr/2 = " + F.fmt(exact / (d * d), 3) + "  → r = " + F.fmt(r, 2) + " as the cell shrinks: |det J| = r");
      }
      var c = F.controls();
      F.slider(c, "r", { min: 0.1, max: 1.7, step: 0.05, value: r }, function (v) { r = v; upd(); });
      F.slider(c, "θ", { min: 0, max: 345, step: 5, value: 30, format: function (v) { return v + "°"; } }, function (v) { th = v * Math.PI / 180; upd(); });
      F.slider(c, "cell size", { min: 0.04, max: 0.3, step: 0.01, value: d }, function (v) { d = v; upd(); });
      upd();
    }
  });
})();
