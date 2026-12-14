/* Figures for Math Essentials M1–M4. See AUTHORING.md §5.
 *   M1  m1-machine        JSXGraph  a function maps each input to one output (this lesson's functions)
 *       m1-line           JSXGraph  slope and intercept of y = wx + b
 *       m1-exp-log        JSXGraph  log undoes exp: mirror images across y = x
 *       m1-squash         JSXGraph  sigmoid / tanh / ReLU of (w·x + b)
 *   M2  m2-word-map       D3        toy word vectors: similar meaning = similar direction (cosine ranking)
 *       m2-add-scale      JSXGraph  s·a + t·b, tip to tail
 *       m2-dot-product    JSXGraph  a·b = |a||b|cos θ = (shadow of a on b) × |b|
 *       m2-random-cosines Plotly    cosines of random vectors concentrate near 0 as d grows
 *   M3  m3-transform      JSXGraph  a 2×2 matrix moves the plane; its columns are the images of e1, e2
 *       m3-matmul         D3        row × column, the shape rule, FLOPs; a layer on a batch
 *       m3-lowrank        D3        a rank-r matrix built from thin B and A
 *   M4  m4-tangent        JSXGraph  secant → tangent as h shrinks; the derivative is the slope
 *       m4-chain          D3        chain rule: a nudge is multiplied by each local slope
 *       m4-backprop       D3        a tiny computation graph: forward values, backward gradients
 */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ------------------------------------------------------------ helpers */
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function relu(z) { return Math.max(0, z); }
  function extend(a, b) { var o = {}, k; for (k in a) o[k] = a[k]; for (k in b) o[k] = b[k]; return o; }
  // A point style: solid, no info box, same colour when highlighted.
  function dot(color, more) {
    return extend({ name: "", size: 4, fillColor: color, strokeColor: color, highlightFillColor: color,
      highlightStrokeColor: color, showInfobox: false }, more || {});
  }
  // A fixed, non-interactive line style.
  function ink(color, width, more) {
    return extend({ strokeColor: color, highlightStrokeColor: color, strokeWidth: width || 2, highlight: false, fixed: true }, more || {});
  }
  // A fixed arrow style.
  function arrowInk(color, width, more) {
    return ink(color, width || 3, extend({ lastArrow: { type: 2, size: 5 } }, more || {}));
  }
  // A draggable vector tip that snaps to a grid.
  function tip(color, name, snap, more) {
    return dot(color, extend({ name: name, size: 6, snapToGrid: true, snapSizeX: snap || 0.5, snapSizeY: snap || 0.5,
      label: { offset: [8, 10], strokeColor: color, fontSize: 15, highlight: false } }, more || {}));
  }
  // A stage for boards that need equal units on both axes: centred, not too wide.
  function squareStage(F, h, maxW) {
    var s = F.stage(h);
    s.style.maxWidth = (maxW || 560) + "px";
    s.style.margin = "0 auto";
    return s;
  }
  // A stage for a D3 viewBox: keeps the aspect ratio, optionally capped in width.
  function boxStage(F, w, h, maxW, parent) {
    var s = F.el("div", "fig-stage", null, parent || F.body);
    s.style.height = "auto";
    s.style.aspectRatio = w + " / " + h;
    if (maxW) { s.style.maxWidth = maxW + "px"; s.style.margin = "0 auto"; }
    return s;
  }
  // A filled triangular arrow head for D3 arrows from (x1,y1) to (x2,y2).
  function head(g, x1, y1, x2, y2, color, size) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = size || 9;
    var p = [[x2, y2], [x2 - s * Math.cos(a - 0.42), y2 - s * Math.sin(a - 0.42)], [x2 - s * Math.cos(a + 0.42), y2 - s * Math.sin(a + 0.42)]];
    return g.append("path").attr("d", "M" + p.map(function (q) { return q[0].toFixed(1) + "," + q[1].toFixed(1); }).join("L") + "Z")
      .attr("fill", color);
  }
  function vec(F, x, y, d) { return "(" + F.fmt(x, d == null ? 2 : d) + ", " + F.fmt(y, d == null ? 2 : d) + ")"; }
  var SUB = "₀₁₂₃₄₅₆₇₈₉";
  function sub(n) { return String(n).split("").map(function (c) { return SUB[+c]; }).join(""); }

  /* ================================================================= M1 */

  Figs.define("m1-machine", {
    title: "A function is a machine: one input in, exactly one output out",
    libs: ["jsxgraph"],
    hint: "Pick a function, then drag the orange input point along the x-axis. Follow the dashed path: up from the input to the curve, then across to the output on the y-axis.",
    render: function (F) {
      var t = F.t;
      var FUNCS = [
        { id: "line", label: "Line: 2x + 1", f: function (x) { return 2 * x + 1; }, py: "2 * x + 1", name: "2x + 1" },
        { id: "square", label: "Square: x²", f: function (x) { return x * x; }, py: "x ** 2", name: "x²" },
        { id: "exp", label: "Exponential: eˣ", f: Math.exp, py: "math.exp(x)", name: "eˣ" },
        { id: "log", label: "Logarithm: log x", f: function (x) { return x > 0 ? Math.log(x) : NaN; }, py: "math.log(x)", name: "log x" },
        { id: "sigmoid", label: "Sigmoid: σ(x)", f: sigmoid, py: "1 / (1 + math.exp(-x))", name: "σ(x)" },
        { id: "tanh", label: "tanh x", f: Math.tanh, py: "math.tanh(x)", name: "tanh x" },
        { id: "relu", label: "ReLU: max(0, x)", f: relu, py: "max(0.0, x)", name: "max(0, x)" }
      ];
      var cur = FUNCS[0];
      var stage = F.stage(340);
      var b = F.board(stage, { boundingbox: [-4.6, 6.6, 4.6, -3.4], keepaspectratio: false });
      b.create("functiongraph", [function (x) { return cur.f(x); }, -4.6, 4.6], ink(t.c.blue, 3));
      var X = b.create("glider", [1.5, 0, b.defaultAxes.x], dot(t.c.orange, {
        name: "input x", size: 7, label: { offset: [-22, -18], strokeColor: t.c.orange, fontSize: 13 }
      }));
      function x0() { return Math.max(-4.4, Math.min(4.4, X.X())); }
      function y0() { return cur.f(x0()); }
      var onCurve = b.create("point", [x0, y0], dot(t.c.blue, { size: 4, fixed: true }));
      var out = b.create("point", [0, y0], dot(t.c.green, {
        size: 6, fixed: true, name: "output f(x)", label: { offset: [-12, 12], anchorX: "right", strokeColor: t.c.green, fontSize: 13 }
      }));
      b.create("segment", [X, onCurve], ink(t.muted, 1.5, { dash: 2 }));
      b.create("segment", [onCurve, out], ink(t.muted, 1.5, { dash: 2 }));

      var c = F.controls();
      F.select(c, "Function", FUNCS.map(function (f) { return [f.id, f.label]; }), "line", function (v) {
        FUNCS.forEach(function (f) { if (f.id === v) cur = f; });
        b.update(); upd();
      });
      var ro = F.readout();
      function upd() {
        var x = x0(), y = y0();
        var outTxt = isFinite(y) ? F.fmt(y, 3) : "undefined (log needs x > 0)";
        ro.set("input x = " + F.fmt(x, 2) + "   →   f(x) = " + cur.name + "   →   output " + outTxt +
          "\nPython:  def f(x): return " + cur.py);
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("m1-line", {
    title: "The line y = wx + b: slope w, intercept b",
    libs: ["jsxgraph"],
    hint: "Move the sliders. The triangle shows the slope: one step to the right (run = 1) moves the line up by w (rise = w). The green dot is the intercept b, where the line crosses the y-axis. It starts as the taxi fare y = 2x + 3.",
    render: function (F) {
      var t = F.t, w = 2, bb = 3;
      var stage = F.stage(330);
      var b = F.board(stage, { boundingbox: [-4.6, 13, 5.6, -7], keepaspectratio: false });
      function f(x) { return w * x + bb; }
      b.create("functiongraph", [f, -4.6, 5.6], ink(t.c.blue, 3));
      // slope triangle between x = 1 and x = 2
      var P = b.create("point", [1, function () { return f(1); }], dot(t.c.blue, { size: 3, fixed: true }));
      var Q = b.create("point", [2, function () { return f(1); }], dot(t.c.orange, { size: 1, fixed: true, visible: false }));
      var R = b.create("point", [2, function () { return f(2); }], dot(t.c.blue, { size: 3, fixed: true }));
      b.create("polygon", [P, Q, R], { fillColor: t.c.orange, fillOpacity: 0.12, borders: { strokeWidth: 0, highlight: false }, vertices: { visible: false }, highlight: false, fixed: true });
      b.create("segment", [P, Q], ink(t.c.orange, 2.5));
      b.create("segment", [Q, R], ink(t.c.red, 2.5));
      b.create("text", [1.15, function () { return f(1) - (w >= 0 ? 0.9 : -0.6); }, "run = 1"], { fontSize: 12, strokeColor: t.c.orange, fixed: true, highlight: false });
      b.create("text", [2.15, function () { return f(1) + w / 2; }, function () { return "rise = w = " + F.fmt(w, 1); }], { fontSize: 12, strokeColor: t.c.red, fixed: true, highlight: false });
      b.create("point", [0, function () { return bb; }], dot(t.c.green, {
        size: 5, fixed: true, name: function () { return "b = " + F.fmt(bb, 1); }, label: { offset: [-58, 10], strokeColor: t.c.green, fontSize: 12 }
      }));

      var c = F.controls();
      F.slider(c, "slope w", { min: -3, max: 3, step: 0.1, value: w, format: function (v) { return F.fmt(v, 1); } }, function (v) { w = v; b.update(); upd(); });
      F.slider(c, "intercept b", { min: -4, max: 6, step: 0.1, value: bb, format: function (v) { return F.fmt(v, 1); } }, function (v) { bb = v; b.update(); upd(); });
      var ro = F.readout();
      function upd() {
        var dir = Math.abs(w) < 1e-9 ? "flat: y never changes" : (w > 0 ? "up " : "down ") + F.fmt(Math.abs(w), 1) + " for every step of 1 to the right";
        ro.set("y = " + F.fmt(w, 1) + "·x " + (bb < 0 ? "− " : "+ ") + F.fmt(Math.abs(bb), 1) +
          "\nslope w = " + F.fmt(w, 1) + " (" + dir + ")     intercept b = " + F.fmt(bb, 1) + " (the value at x = 0)");
      }
      upd();
    }
  });

  Figs.define("m1-exp-log", {
    title: "log undoes exp: the two graphs are mirror images across y = x",
    libs: ["jsxgraph"],
    hint: "Drag the blue point along y = eˣ. Its mirror image (orange) on y = log x has the two coordinates swapped: eᵃ = y exactly when log y = a.",
    render: function (F) {
      var t = F.t;
      var stage = squareStage(F, 400, 560);
      var b = F.board(stage, { boundingbox: [-4.3, 6.3, 7.3, -4.3], keepaspectratio: true });
      b.create("line", [[0, 0], [1, 1]], ink(t.faint, 1.5, { dash: 2 }));
      var ex = b.create("functiongraph", [Math.exp, -6, 2.1], ink(t.c.blue, 3));
      b.create("functiongraph", [function (x) { return Math.log(x); }, 0.0005, 12], ink(t.c.orange, 3));
      b.create("text", [1.45, 5.6, "y = eˣ"], { fontSize: 14, strokeColor: t.c.blue, fixed: true, highlight: false, anchorX: "right" });
      b.create("text", [5.2, 2.05, "y = log x"], { fontSize: 14, strokeColor: t.c.orange, fixed: true, highlight: false });
      b.create("text", [4.3, 4.9, "y = x"], { fontSize: 13, strokeColor: t.muted, fixed: true, highlight: false });
      var P = null;   // the label functions below run once before P exists
      P = b.create("glider", [1, Math.E, ex], dot(t.c.blue, {
        size: 6, name: function () { return P ? "(" + F.fmt(P.X(), 2) + ", " + F.fmt(P.Y(), 2) + ")" : ""; },
        label: { offset: [-10, 12], anchorX: "right", strokeColor: t.c.blue, fontSize: 12,
          cssStyle: "background:" + t.bg + ";padding:0 3px;border-radius:3px" }
      }));
      b.create("point", [function () { return P.Y(); }, function () { return P.X(); }], dot(t.c.orange, {
        size: 5, fixed: true, name: function () { return "(" + F.fmt(P.Y(), 2) + ", " + F.fmt(P.X(), 2) + ")"; },
        label: { offset: [8, -14], strokeColor: t.c.orange, fontSize: 12 }
      }));
      b.create("segment", [P, [function () { return P.Y(); }, function () { return P.X(); }]], ink(t.muted, 1.2, { dash: 3 }));
      var ro = F.readout();
      function upd() {
        var a = P.X(), y = P.Y();
        ro.set("a = " + F.fmt(a, 2) + ":   e^" + F.fmt(a, 2) + " = " + F.fmt(y, 3) + "   ⇔   log " + F.fmt(y, 3) + " = " + F.fmt(a, 2) +
          "\neˣ is always positive, so log only accepts positive inputs. Inputs below 1 give negative logs.");
      }
      b.on("update", upd);
      b.update();
      upd();
    }
  });

  Figs.define("m1-squash", {
    title: "Squashing functions with a weight and a bias: φ(w·x + b)",
    libs: ["jsxgraph"],
    hint: "Start: σ(2x − 6). The faint dashed curve is the plain function with w = 1, b = 0. Increase |w| to make the step steeper, make w negative to flip it, change b to slide it. The dotted line marks x = −b/w, where the inside w·x + b is zero.",
    render: function (F) {
      var t = F.t, w = 2, bb = -6, kind = "sigmoid";
      var ACT = {
        sigmoid: { f: sigmoid, box: [-8.5, 1.3, 8.5, -0.3], lo: 0, hi: 1, name: "σ", range: "(0, 1)", mid: "0.5" },
        tanh: { f: Math.tanh, box: [-8.5, 1.35, 8.5, -1.35], lo: -1, hi: 1, name: "tanh", range: "(−1, 1)", mid: "0" },
        relu: { f: relu, box: [-8.5, 7, 8.5, -1.5], lo: NaN, hi: NaN, name: "ReLU", range: "[0, ∞)", mid: "0 (the kink)" }
      };
      var stage = F.stage(320);
      var b = F.board(stage, { boundingbox: ACT.sigmoid.box, keepaspectratio: false });
      function A() { return ACT[kind]; }
      b.create("functiongraph", [function () { return A().hi; }], ink(t.faint, 1.2, { dash: 2 }));
      b.create("functiongraph", [function () { return A().lo; }], ink(t.faint, 1.2, { dash: 2 }));
      b.create("functiongraph", [function (x) { return A().f(x); }], ink(t.muted, 1.5, { dash: 3 }));
      b.create("functiongraph", [function (x) { return A().f(w * x + bb); }], ink(t.c.blue, 3));
      function xm() { return Math.abs(w) < 1e-9 ? NaN : -bb / w; }
      b.create("line", [[xm, 0], [xm, 1]], ink(t.c.orange, 1.5, { dash: 1, straightFirst: true, straightLast: true }));
      b.create("point", [xm, function () { return A().f(0); }], dot(t.c.orange, { size: 4, fixed: true }));

      var c = F.controls();
      F.select(c, "Function", [["sigmoid", "sigmoid σ"], ["tanh", "tanh"], ["relu", "ReLU"]], kind, function (v) {
        kind = v; b.setBoundingBox(A().box, false); b.fullUpdate(); upd();
      });
      F.slider(c, "weight w", { min: -4, max: 4, step: 0.1, value: w, format: function (v) { return F.fmt(v, 1); } }, function (v) { w = v; b.update(); upd(); });
      F.slider(c, "bias b", { min: -8, max: 8, step: 0.1, value: bb, format: function (v) { return F.fmt(v, 1); } }, function (v) { bb = v; b.update(); upd(); });
      var ro = F.readout();
      function upd() {
        var a = A(), m = xm();
        ro.set(a.name + "(" + F.fmt(w, 1) + "·x " + (bb < 0 ? "− " : "+ ") + F.fmt(Math.abs(bb), 1) + ")" +
          "     output range " + a.range +
          "\ninside is zero at x = −b/w = " + (isFinite(m) ? F.fmt(m, 2) : "none (w = 0: a flat line)") + ", where the output is " + a.mid);
      }
      upd();
    }
  });

  /* ================================================================= M2 */

  Figs.define("m2-word-map", {
    title: "Words as arrows: similar meaning, similar direction",
    libs: ["d3"],
    hint: "Click a word (on the map or in the list) to make it the query, shown in orange. The bars rank every other word by cosine similarity to the query: 1 = same direction, 0 = perpendicular, −1 = opposite. Toy 2-D vectors placed by hand: real embeddings have hundreds of dimensions, and unrelated words usually sit near cosine 0 rather than −1, but similarity is measured the same way.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      // [word, x, y, label dx, label dy, anchor]
      var WORDS = [
        ["king", 1.25, 2.5, 9, 4, "start"], ["queen", 0.5, 2.8, -9, 0, "end"],
        ["prince", 1.0, 1.6, 9, 6, "start"], ["princess", 0.2, 1.75, -9, 2, "end"],
        ["apple", 2.6, -0.55, 8, 12, "start"], ["banana", 2.3, -1.0, 6, 16, "start"], ["bread", 2.5, 0.2, 8, -4, "start"],
        ["cat", -2.3, 0.95, -8, -2, "end"], ["dog", -2.2, 0.4, -8, 6, "end"], ["puppy", -1.15, 0.3, 0, 20, "middle"]
      ].map(function (r) { return { w: r[0], v: [r[1], r[2]], dx: r[3], dy: r[4], anchor: r[5] }; });
      function norm(v) { return Math.sqrt(v[0] * v[0] + v[1] * v[1]); }
      function cos(a, b) { return (a[0] * b[0] + a[1] * b[1]) / (norm(a) * norm(b)); }
      function byName(n) { return WORDS.filter(function (w) { return w.w === n; })[0]; }
      var query = "king";

      var row = F.el("div", "fig-row", null, F.body);
      // left: the map (equal units on both axes)
      var MW = 400, MH = 340, U = 62.5, X0 = 3.0 * U, Y0 = MH - 2.0 * U;
      var svgL = F.svg(boxStage(F, MW, MH, null, row), MW, MH);
      function px(v) { return [X0 + v[0] * U, Y0 - v[1] * U]; }
      svgL.append("line").attr("x1", 0).attr("x2", MW).attr("y1", Y0).attr("y2", Y0).attr("stroke", t.faint);
      svgL.append("line").attr("x1", X0).attr("x2", X0).attr("y1", 0).attr("y2", MH).attr("stroke", t.faint);
      svgL.append("circle").attr("cx", X0).attr("cy", Y0).attr("r", U).attr("fill", "none").attr("stroke", t.faint).attr("stroke-dasharray", "3 4");
      svgL.append("text").attr("x", X0 + U * 0.72).attr("y", Y0 + U * 0.86).attr("font-size", 11).attr("fill", t.muted).text("length 1");
      var gArc = svgL.append("g"), gMap = svgL.append("g");
      // right: the ranking
      var RW = 400, RH = 340;
      var svgR = F.svg(boxStage(F, RW, RH, null, row), RW, RH);
      var xs = d3.scaleLinear().domain([-1, 1]).range([118, 340]);
      var gBars = svgR.append("g");
      svgR.append("line").attr("x1", xs(0)).attr("x2", xs(0)).attr("y1", 34).attr("y2", RH - 26).attr("stroke", t.axis);
      [-1, 0, 1].forEach(function (v) {
        svgR.append("text").attr("x", xs(v)).attr("y", RH - 8).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.muted).text(F.fmt(v, 0));
      });
      var title = svgR.append("text").attr("x", 8).attr("y", 20).attr("font-size", 14).attr("font-weight", 600).attr("fill", t.fg);

      var c = F.controls();
      var sel = F.select(c, "Query word", WORDS.map(function (w) { return w.w; }), query, function (v) { setQuery(v); });
      var ro = F.readout();

      function setQuery(n) { query = n; sel.value = n; draw(); }

      function draw() {
        var q = byName(query);
        var others = WORDS.filter(function (w) { return w.w !== query; })
          .map(function (w) { return { w: w.w, c: cos(q.v, w.v) }; })
          .sort(function (a, b) { return b.c - a.c; });
        var best = others[0], worst = others[others.length - 1];

        // map
        gMap.selectAll("*").remove(); gArc.selectAll("*").remove();
        WORDS.forEach(function (w) {
          var isQ = w.w === query, cc = cos(q.v, w.v);
          var col = isQ ? t.c.orange : cc >= 0 ? t.c.blue : t.c.red;
          var op = isQ ? 1 : 0.25 + 0.75 * Math.abs(cc);
          var p = px(w.v), g = gMap.append("g").style("cursor", "pointer").on("click", function () { setQuery(w.w); });
          g.append("line").attr("x1", X0).attr("y1", Y0).attr("x2", p[0]).attr("y2", p[1])
            .attr("stroke", col).attr("stroke-opacity", op).attr("stroke-width", isQ ? 3.5 : 2.2);
          head(g, X0, Y0, p[0], p[1], col, isQ ? 11 : 9).attr("fill-opacity", op);
          g.append("circle").attr("cx", p[0]).attr("cy", p[1]).attr("r", 12).attr("fill", "transparent");
          g.append("text").attr("x", p[0] + w.dx).attr("y", p[1] + w.dy).attr("text-anchor", w.anchor)
            .attr("font-size", 14).attr("font-weight", isQ || w.w === best.w ? 700 : 500)
            .attr("fill", isQ ? t.c.orange : t.fg).text(w.w);
        });
        // angle arc between the query and its best match
        var bw = byName(best.w), a1 = Math.atan2(q.v[1], q.v[0]), a2 = Math.atan2(bw.v[1], bw.v[0]);
        var arc = d3.arc().innerRadius(0).outerRadius(72).startAngle(Math.PI / 2 - a1).endAngle(Math.PI / 2 - a2);
        gArc.append("path").attr("d", arc()).attr("transform", "translate(" + X0 + "," + Y0 + ")")
          .attr("fill", F.alpha(t.c.green, 0.3)).attr("stroke", t.c.green).attr("stroke-width", 1.2);

        // ranking
        title.text("cosine similarity to “" + query + "”");
        var rows = gBars.selectAll("g.r").data(others, function (d) { return d.w; });
        rows.exit().remove();
        var en = rows.enter().append("g").attr("class", "r").style("cursor", "pointer")
          .on("click", function (ev, d) { setQuery(d.w); });
        en.append("text").attr("class", "lab").attr("x", 108).attr("y", 15).attr("text-anchor", "end").attr("font-size", 14);
        en.append("rect").attr("class", "bar").attr("y", 3).attr("height", 17).attr("rx", 3).attr("x", xs(0)).attr("width", 0);
        en.append("text").attr("class", "val").attr("x", RW - 6).attr("y", 15).attr("text-anchor", "end").attr("font-size", 13).attr("font-family", t.mono);
        var all = en.merge(rows);
        all.transition().duration(350).attr("transform", function (d, i) { return "translate(0," + (36 + i * 29) + ")"; });
        all.select("text.lab").attr("fill", t.fg).attr("font-weight", function (d) { return d.w === best.w ? 700 : 400; }).text(function (d) { return d.w; });
        all.select("rect.bar").transition().duration(350)
          .attr("x", function (d) { return d.c >= 0 ? xs(0) : xs(d.c); })
          .attr("width", function (d) { return Math.max(1, Math.abs(xs(d.c) - xs(0))); })
          .attr("fill", function (d) { return d.c >= 0 ? F.alpha(t.c.blue, 0.8) : F.alpha(t.c.red, 0.8); });
        all.select("text.val").attr("fill", t.muted).text(function (d) { return d.c.toFixed(3).replace("-", "−"); });

        function ang(cv) { return Math.acos(Math.max(-1, Math.min(1, cv))) * 180 / Math.PI; }
        ro.set("query “" + query + "”:  most similar “" + best.w + "” (cos = " + F.fmt(best.c, 3) + ", angle " + F.fmt(ang(best.c), 0) + "°, green wedge)" +
          "\n               least similar “" + worst.w + "” (cos = " + F.fmt(worst.c, 3) + ", angle " + F.fmt(ang(worst.c), 0) + "°)");
      }
      draw();
    }
  });

  Figs.define("m2-add-scale", {
    title: "Adding and scaling vectors: walk along one arrow, then the other",
    libs: ["jsxgraph"],
    hint: "Drag the tips of a (blue) and b (orange). The green arrow is s·a + t·b: walk along s·a, then along t·b. With s = t = 1 it is plain a + b. Try t = −1 to get a − b, or s = 2 to double a.",
    render: function (F) {
      var t = F.t, s = 1, tt = 1;
      var stage = squareStage(F, 400, 520);
      var b = F.board(stage, { boundingbox: [-5.5, 5.5, 5.5, -5.5], keepaspectratio: true });
      var O = b.create("point", [0, 0], dot(t.muted, { size: 2, fixed: true }));
      var A = b.create("point", [3, 1], tip(t.c.blue, "a"));
      var B = b.create("point", [1, 2], tip(t.c.orange, "b"));
      var SA = b.create("point", [function () { return s * A.X(); }, function () { return s * A.Y(); }], dot(t.c.blue, { visible: false, fixed: true }));
      var SM = b.create("point", [function () { return s * A.X() + tt * B.X(); }, function () { return s * A.Y() + tt * B.Y(); }],
        dot(t.c.green, { size: 3, fixed: true, name: "s·a + t·b", label: { offset: [8, -12], strokeColor: t.c.green, fontSize: 14 } }));
      b.create("arrow", [O, A], arrowInk(t.c.blue, 3));
      b.create("arrow", [O, B], arrowInk(t.c.orange, 3));
      // the walk: s·a from the origin, then t·b from the tip of s·a
      b.create("arrow", [O, SA], arrowInk(t.c.blue, 2, { dash: 2, strokeOpacity: 0.8 }));
      b.create("arrow", [SA, SM], arrowInk(t.c.orange, 2, { dash: 2, strokeOpacity: 0.8 }));
      b.create("arrow", [O, SM], arrowInk(t.c.green, 3.5));

      var c = F.controls();
      F.slider(c, "s (scales a)", { min: -2, max: 2, step: 0.5, value: s, format: function (v) { return F.fmt(v, 1); } }, function (v) { s = v; b.update(); });
      F.slider(c, "t (scales b)", { min: -2, max: 2, step: 0.5, value: tt, format: function (v) { return F.fmt(v, 1); } }, function (v) { tt = v; b.update(); });
      var ro = F.readout();
      function upd() {
        var ax = A.X(), ay = A.Y(), bx = B.X(), by = B.Y();
        ro.set("a = " + vec(F, ax, ay, 1) + "    b = " + vec(F, bx, by, 1) +
          "\ns·a + t·b = " + F.fmt(s, 1) + "·" + vec(F, ax, ay, 1) + " + " + F.fmt(tt, 1) + "·" + vec(F, bx, by, 1) +
          " = " + vec(F, s * ax, s * ay, 2) + " + " + vec(F, tt * bx, tt * by, 2) + " = " + vec(F, s * ax + tt * bx, s * ay + tt * by, 2));
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("m2-dot-product", {
    title: "The dot product: how far a reaches along b",
    libs: ["jsxgraph"],
    hint: "Drag the tips of a and b. The thick bar is a's shadow on the line through b: green when a points the same way as b, red when it points against it. The dot product is the shadow's length times the length of b, and it always equals a₁b₁ + a₂b₂.",
    render: function (F) {
      var t = F.t;
      var stage = squareStage(F, 400, 520);
      var b = F.board(stage, { boundingbox: [-4.6, 4.6, 4.6, -4.6], keepaspectratio: true });
      var O = b.create("point", [0, 0], dot(t.muted, { size: 2, fixed: true }));
      var A = b.create("point", [3, 1], tip(t.c.blue, "a"));
      var B = b.create("point", [2, 4], tip(t.c.orange, "b"));
      function dp() { return A.X() * B.X() + A.Y() * B.Y(); }
      function bb() { return B.X() * B.X() + B.Y() * B.Y(); }
      function k() { var n = bb(); return n < 1e-12 ? 0 : dp() / n; }
      b.create("line", [O, B], ink(t.faint, 1.5, { dash: 2 }));
      var P = b.create("point", [function () { return k() * B.X(); }, function () { return k() * B.Y(); }], dot(t.fg, { size: 3, fixed: true }));
      b.create("segment", [O, P], ink(t.c.green, 13, {
        strokeColor: function () { return dp() >= 0 ? t.c.green : t.c.red; }, strokeOpacity: 0.4, lineCap: "butt"
      }));
      b.create("segment", [A, P], ink(t.muted, 1.3, { dash: 3 }));
      b.create("arrow", [O, B], arrowInk(t.c.orange, 3));
      b.create("arrow", [O, A], arrowInk(t.c.blue, 3));
      b.create("nonreflexangle", [B, O, A], {
        radius: 0.75, name: "θ", fillColor: t.c.purple, fillOpacity: 0.15, strokeColor: t.c.purple, highlight: false, fixed: true,
        label: { strokeColor: t.c.purple, fontSize: 14 }
      });

      var ro = F.readout();
      function upd() {
        var ax = A.X(), ay = A.Y(), bx = B.X(), by = B.Y();
        var na = Math.hypot(ax, ay), nb = Math.hypot(bx, by), d = dp();
        var cs = na * nb < 1e-12 ? NaN : d / (na * nb), th = Math.acos(Math.max(-1, Math.min(1, cs))) * 180 / Math.PI;
        var mood = !isFinite(cs) ? "" : Math.abs(d) < 1e-9 ? "perpendicular: zero" : d > 0 ? "same general direction: positive" : "opposite general directions: negative";
        ro.set("a·b = a₁b₁ + a₂b₂ = " + F.fmt(ax, 1) + "·" + F.fmt(bx, 1) + " + " + F.fmt(ay, 1) + "·" + F.fmt(by, 1) + " = " + F.fmt(d, 2) + "   (" + mood + ")" +
          "\n‖a‖ ‖b‖ cos θ = " + F.fmt(na, 3) + " × " + F.fmt(nb, 3) + " × cos " + F.fmt(th, 1) + "° = " + F.fmt(na * nb * (isFinite(cs) ? cs : 0), 2) +
          "\nshadow of a on b = a·b / ‖b‖ = " + F.fmt(nb ? d / nb : 0, 3) + "      cosine similarity = " + (isFinite(cs) ? F.fmt(cs, 3) : "undefined"));
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("m2-random-cosines", {
    title: "In high dimensions, random arrows are almost perpendicular",
    libs: ["plotly"],
    hint: "Each histogram shows the cosine similarity of 1,000 pairs of random vectors (every entry drawn from a standard normal distribution). Grey: d = 3, for reference. Blue: the dimension on the slider. As d grows, the cosines pile up near 0, between the dashed lines at ±1/√d.",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var DS = [2, 3, 10, 50, 100, 768, 4096], N = 1000, cache = {};
      function sample(d) {
        if (cache[d]) return cache[d];
        var r = F.rng(7 + d), out = [], spare = null;
        function gauss() {   // Box–Muller, two normals per draw
          if (spare !== null) { var s = spare; spare = null; return s; }
          var u = 1 - r(), v = r(), m = Math.sqrt(-2 * Math.log(u));
          spare = m * Math.sin(2 * Math.PI * v);
          return m * Math.cos(2 * Math.PI * v);
        }
        for (var i = 0; i < N; i++) {
          var dt = 0, nx = 0, ny = 0;
          for (var j = 0; j < d; j++) { var a = gauss(), b = gauss(); dt += a * b; nx += a * a; ny += b * b; }
          out.push(dt / Math.sqrt(nx * ny));
        }
        return (cache[d] = out);
      }
      var stage = F.stage(330);
      var idx = 5;
      function traces(d) {
        return [
          { type: "histogram", x: sample(3), name: "d = 3", histnorm: "percent", xbins: { start: -1, end: 1.0001, size: 0.02 },
            marker: { color: F.alpha(t.c.gray, 0.45) }, hovertemplate: "d = 3<br>cos %{x}<br>%{y:.1f}% of pairs<extra></extra>" },
          { type: "histogram", x: sample(d), name: "d = " + d, histnorm: "percent", xbins: { start: -1, end: 1.0001, size: 0.02 },
            marker: { color: F.alpha(t.c.blue, 0.75) }, hovertemplate: "d = " + d + "<br>cos %{x}<br>%{y:.1f}% of pairs<extra></extra>" }
        ];
      }
      function layout(d) {
        var e = 1 / Math.sqrt(d);
        return {
          barmode: "overlay", bargap: 0, showlegend: true, legend: { x: 0.02, y: 0.98 },
          margin: { l: 56, r: 14, t: 10, b: 48 },
          xaxis: { title: { text: "cosine similarity of two random vectors" }, range: [-1.02, 1.02], zeroline: false },
          yaxis: { title: { text: "% of pairs" }, rangemode: "tozero" },
          shapes: [-e, e].map(function (x) {
            return { type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: t.c.orange, width: 1.5, dash: "dash" } };
          })
        };
      }
      var ro;
      function upd(d) {
        var c = sample(d), ms = 0, big = 0;
        c.forEach(function (v) { ms += v * v; if (Math.abs(v) > 0.2) big++; });
        var rms = Math.sqrt(ms / c.length);
        ro.set("d = " + d + ":   typical size of the cosine (root-mean-square) = " + F.fmt(rms, 3) + "   vs   1/√d = " + F.fmt(1 / Math.sqrt(d), 3) +
          "\ntypical angle ≈ " + F.fmt(Math.acos(rms) * 180 / Math.PI, 1) + "°      pairs with |cos| > 0.2: " + F.fmt(100 * big / c.length, 1) + "%");
      }
      var c = F.controls();
      F.slider(c, "dimension d", { min: 0, max: DS.length - 1, step: 1, value: idx, format: function (v) { return String(DS[v]); } }, function (v) {
        idx = v; var d = DS[idx];
        F.plot(stage, traces(d), layout(d)); upd(d);
      });
      ro = F.readout();
      var d0 = DS[idx];
      upd(d0);
      return F.plot(stage, traces(d0), layout(d0));
    }
  });

  /* ================================================================= M3 */

  Figs.define("m3-transform", {
    title: "A 2×2 matrix moves the whole plane",
    libs: ["jsxgraph"],
    hint: "The blue and orange arrows are where (1, 0) and (0, 1) land: the two columns of the matrix. Drag their tips (or pick a preset) and the grid and the letter F follow. Grid lines stay straight, parallel and evenly spaced, and the origin stays put: that is what “linear” means.",
    render: function (F) {
      var t = F.t;
      var stage = squareStage(F, 420, 520);
      var b = F.board(stage, { boundingbox: [-4.2, 4.2, 4.2, -4.2], keepaspectratio: true });
      var C1 = null, C2 = null;
      function c1() { return C1 ? [C1.X(), C1.Y()] : [1, 0]; }
      function c2() { return C2 ? [C2.X(), C2.Y()] : [1, 1]; }
      function M(p) { var a = c1(), d = c2(); return [a[0] * p[0] + d[0] * p[1], a[1] * p[0] + d[1] * p[1]]; }
      // images of the grid lines x2 = k (along column 1) and x1 = k (along column 2)
      for (var k = -6; k <= 6; k++) {
        (function (k) {
          b.create("curve", [function (s) { return M([s, k])[0]; }, function (s) { return M([s, k])[1]; }, -12, 12],
            ink(F.alpha(t.c.blue, k === 0 ? 0.6 : 0.28), k === 0 ? 1.6 : 1));
          b.create("curve", [function (s) { return M([k, s])[0]; }, function (s) { return M([k, s])[1]; }, -12, 12],
            ink(F.alpha(t.c.orange, k === 0 ? 0.6 : 0.28), k === 0 ? 1.6 : 1));
        })(k);
      }
      // the unit square and its image
      var SQ = [[0, 0], [1, 0], [1, 1], [0, 1]];
      function moving(pts, attrs) {
        var cv = b.create("curve", [[0], [0]], attrs);
        cv.updateDataArray = function () {
          var q = pts.map(M);
          this.dataX = q.map(function (p) { return p[0]; });
          this.dataY = q.map(function (p) { return p[1]; });
        };
        return cv;
      }
      moving(SQ.concat([SQ[0]]), ink(t.c.purple, 1, { fillColor: t.c.purple, fillOpacity: 0.14, strokeOpacity: 0.6 }));
      // the letter F, before (dashed) and after (filled)
      var FS = [[0.4, 0.3], [0.8, 0.3], [0.8, 1.1], [1.4, 1.1], [1.4, 1.5], [0.8, 1.5], [0.8, 1.9], [1.6, 1.9], [1.6, 2.3], [0.4, 2.3], [0.4, 0.3]];
      b.create("curve", [FS.map(function (p) { return p[0]; }), FS.map(function (p) { return p[1]; })], ink(t.muted, 1.2, { dash: 2 }));
      moving(FS, ink(t.c.green, 2, { fillColor: t.c.green, fillOpacity: 0.3 }));
      var O = b.create("point", [0, 0], dot(t.muted, { size: 2, fixed: true }));
      C1 = b.create("point", [1, 0], tip(t.c.blue, "column 1", 0.5, { label: { offset: [-8, -16], anchorX: "right", strokeColor: t.c.blue, fontSize: 13 } }));
      C2 = b.create("point", [1, 1], tip(t.c.orange, "column 2", 0.5, { label: { offset: [8, 12], strokeColor: t.c.orange, fontSize: 13 } }));
      b.create("arrow", [O, C1], arrowInk(t.c.blue, 3.5));
      b.create("arrow", [O, C2], arrowInk(t.c.orange, 3.5));

      var PRE = {
        shear: [[1, 0], [1, 1]], identity: [[1, 0], [0, 1]], stretch: [[2, 0], [0, 1]], rotate: [[0, 1], [-1, 0]],
        mirror: [[-1, 0], [0, 1]], squash: [[1, 0.5], [2, 1]]
      };
      var c = F.controls();
      F.select(c, "Preset", [["shear", "Shear"], ["identity", "Identity (do nothing)"], ["stretch", "Stretch x by 2"],
        ["rotate", "Rotate 90°"], ["mirror", "Mirror"], ["squash", "Squash onto a line (rank 1)"]], "shear", function (v) {
        var p = PRE[v];
        C1.setPosition(JXG.COORDS_BY_USER, p[0]); C2.setPosition(JXG.COORDS_BY_USER, p[1]);
        b.update();
      });
      var ro = F.readout();
      function pad(v) { var s = F.fmt(v, 2); return (s.length < 5 ? "     ".slice(s.length) : "") + s; }
      function upd() {
        var a = c1(), d = c2(), det = a[0] * d[1] - d[0] * a[1];
        var note = Math.abs(det) < 1e-9 ? "0: the plane is squashed onto a line (or a point). Rank < 2." :
          F.fmt(Math.abs(det), 2) + (det < 0 ? " (and the F is mirrored)" : "");
        ro.set("W = [" + pad(a[0]) + " " + pad(d[0]) + " ]    column 1 = W·(1, 0) = " + vec(F, a[0], a[1], 2) +
          "\n    [" + pad(a[1]) + " " + pad(d[1]) + " ]    column 2 = W·(0, 1) = " + vec(F, d[0], d[1], 2) +
          "\narea of the unit square (purple) after the move: " + note);
      }
      b.on("update", upd);
      b.update();
      upd();
    }
  });

  Figs.define("m3-matmul", {
    title: "Matrix multiplication: every row meets every column",
    libs: ["d3"],
    hint: "Click any cell of the result (or press “Next cell”) to see which row and which column produce it. Switch to “A layer on a batch” to see the same operation apply a layer's weights to three tokens at once.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var PRE = {
        ab: { A: [[1, 2, 0], [0, 1, -1]], B: [[1, 0, 2, 1], [0, 1, 1, 0], [2, 1, 0, 1]], nA: "A", nB: "B", nC: "C = AB", ml: 26,
          rows: null, cols: null },
        layer: { A: [[2, 1, 3], [0, 1, 0], [1, 1, 1]], B: [[0.5, 1], [-1, 0], [2, -0.5]], nA: "X (3 tokens)", nB: "Wᵀ", nC: "Y = XWᵀ", ml: 74,
          rows: ["token 1", "token 2", "token 3"], cols: ["out 1", "out 2"] }
      };
      var key = "ab", sel = [0, 1];
      var host = F.el("div", null, null, F.body);
      var c = F.controls();
      F.select(c, "Example", [["ab", "A (2×3) times B (3×4)"], ["layer", "A layer on a batch: X Wᵀ"]], key, function (v) { key = v; sel = [0, 0]; build(); });
      F.button(c, "Next cell ▸", function () {
        var p = PRE[key], m = p.A.length, n = p.B[0].length, i = sel[0], j = sel[1] + 1;
        if (j >= n) { j = 0; i = (i + 1) % m; }
        sel = [i, j]; paint();
      }).className = "primary";
      var ro = F.readout();
      var svg, cells;

      function mul(A, B) {
        return A.map(function (r) { return B[0].map(function (_, j) { return r.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0); }); });
      }
      function build() {
        host.innerHTML = "";
        var p = PRE[key], A = p.A, B = p.B, C = mul(A, B), m = A.length, k = B.length, n = B[0].length;
        var cs = 44, gap = 26, top = 40, ml = p.ml;
        var ax = ml, bx = ml + k * cs + gap, by = top, ay = top + k * cs + gap;
        var W = bx + n * cs + 16, H = ay + m * cs + 40;
        svg = F.svg(boxStage(F, W, H, Math.round(W * 1.35), host), W, H);
        cells = { A: [], B: [], C: [] };
        var gGuide = svg.append("g").attr("class", "guides");
        function grid(M, x0, y0, name, color, clickable) {
          var g = svg.append("g");
          M.forEach(function (r, i) {
            r.forEach(function (v, j) {
              var cg = g.append("g").attr("transform", "translate(" + (x0 + j * cs) + "," + (y0 + i * cs) + ")");
              var rect = cg.append("rect").attr("width", cs - 3).attr("height", cs - 3).attr("rx", 5)
                .attr("fill", t.panel).attr("stroke", t.faint);
              cg.append("text").attr("x", (cs - 3) / 2).attr("y", cs / 2 + 4).attr("text-anchor", "middle").attr("font-size", 15)
                .attr("font-family", t.mono).attr("fill", t.fg).text(F.fmt(v, 2));
              if (clickable) cg.style("cursor", "pointer").on("click", function () { sel = [i, j]; paint(); });
              (cells[name][i] = cells[name][i] || [])[j] = rect;
            });
          });
          return g;
        }
        grid(A, ax, ay, "A"); grid(B, bx, by, "B"); grid(C, bx, ay, "C", null, true);
        function label(x, y, txt, anchor, color) {
          svg.append("text").attr("x", x).attr("y", y).attr("text-anchor", anchor || "start").attr("font-size", 14)
            .attr("font-weight", 600).attr("fill", color || t.fg).text(txt);
        }
        label(bx, by - 12, p.nB + "   (" + k + " × " + n + ")", "start", t.c.orange);
        label(ax + k * cs / 2, ay + m * cs + 22, p.nA + "   (" + m + " × " + k + ")", "middle", t.c.blue);
        label(bx + n * cs / 2, ay + m * cs + 22, p.nC + "   (" + m + " × " + n + ")", "middle", t.c.green);
        if (p.rows) p.rows.forEach(function (r, i) {
          svg.append("text").attr("x", ml - 8).attr("y", ay + i * cs + cs / 2 + 4).attr("text-anchor", "end").attr("font-size", 12).attr("fill", t.muted).text(r);
        });
        if (p.cols) p.cols.forEach(function (r, j) {
          svg.append("text").attr("x", bx + j * cs + (cs - 3) / 2).attr("y", ay - 8).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(r);
        });
        build.geo = { ax: ax, ay: ay, bx: bx, by: by, cs: cs, gGuide: gGuide, A: A, B: B, C: C, m: m, k: k, n: n, p: p };
        paint();
      }
      function paint() {
        var g = build.geo, i = sel[0], j = sel[1], cs = g.cs;
        ["A", "B", "C"].forEach(function (nm) {
          cells[nm].forEach(function (r, ii) {
            r.forEach(function (rect, jj) {
              var on = (nm === "A" && ii === i) || (nm === "B" && jj === j) || (nm === "C" && ii === i && jj === j);
              var col = nm === "A" ? t.c.blue : nm === "B" ? t.c.orange : t.c.green;
              rect.attr("fill", on ? F.alpha(col, 0.28) : t.panel).attr("stroke", on ? col : t.faint).attr("stroke-width", on ? 2 : 1);
            });
          });
        });
        g.gGuide.selectAll("*").remove();
        var yRow = g.ay + i * cs + (cs - 3) / 2, xCol = g.bx + j * cs + (cs - 3) / 2;
        g.gGuide.append("line").attr("x1", g.ax + g.k * cs - 3).attr("x2", g.bx - 3).attr("y1", yRow).attr("y2", yRow)
          .attr("stroke", t.c.blue).attr("stroke-dasharray", "4 3").attr("stroke-width", 1.5);
        g.gGuide.append("line").attr("x1", xCol).attr("x2", xCol).attr("y1", g.by + g.k * cs - 3).attr("y2", g.ay - 3)
          .attr("stroke", t.c.orange).attr("stroke-dasharray", "4 3").attr("stroke-width", 1.5);
        var terms = g.A[i].map(function (v, kk) { return F.fmt(v, 2) + "·" + (g.B[kk][j] < 0 ? "(" + F.fmt(g.B[kk][j], 2) + ")" : F.fmt(g.B[kk][j], 2)); });
        var isLayer = !!g.p.rows;
        var nm = isLayer ? "Y" : "C";
        var what = isLayer ? "(token " + (i + 1) + ") · (weights of output " + (j + 1) + ")" : "(row " + (i + 1) + " of A) · (column " + (j + 1) + " of B)";
        ro.set(nm + sub(i + 1) + sub(j + 1) + " = " + what + " = " + terms.join(" + ") + " = " + F.fmt(g.C[i][j], 2) +
          "\nshape rule: (" + g.m + " × " + g.k + ")(" + g.k + " × " + g.n + ") → (" + g.m + " × " + g.n + "): the inner " + g.k + "s must match" +
          "\ncost: " + g.m * g.n + " entries × " + g.k + " multiply-adds × 2 = 2·m·n·k = " + 2 * g.m * g.n * g.k + " FLOPs");
      }
      build();
    }
  });

  Figs.define("m3-lowrank", {
    title: "Low rank: a big matrix made from two thin ones",
    libs: ["d3"],
    hint: "Each square is one number (blue negative, red positive). W is 20 × 20, but it is built as B (20 × r) times A (r × 20), so only the thin strips are stored. At rank 1 every row of W is a multiple of the same row: you can see the stripes. Raise r and the pattern gets richer.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var n = 20, R = 8, cs = 9, r = 1;
      var rnd = F.rng(11);
      var Bf = [], Af = [];
      for (var i = 0; i < n; i++) { Bf.push([]); for (var q = 0; q < R; q++) Bf[i].push(F.randn(rnd)); }
      for (var q2 = 0; q2 < R; q2++) { Af.push([]); for (var j = 0; j < n; j++) Af[q2].push(F.randn(rnd)); }
      var W = 560, H = 300;
      var svg = F.svg(boxStage(F, W, H, 760), W, H);
      var wx = 150, wy = 100;               // top-left of W
      var color = d3.scaleLinear().domain([-2.2, 0, 2.2]).range([t.c.blue, t.dark ? "#2b303b" : "#f1f3f5", t.c.red]).clamp(true);
      var gB = svg.append("g"), gA = svg.append("g"), gW = svg.append("g"), gT = svg.append("g");
      function txt(x, y, s, anchor, color, size, weight) {
        return gT.append("text").attr("x", x).attr("y", y).attr("text-anchor", anchor || "start").attr("font-size", size || 13)
          .attr("font-weight", weight || 400).attr("fill", color || t.fg).text(s);
      }
      function draw() {
        gB.selectAll("*").remove(); gA.selectAll("*").remove(); gW.selectAll("*").remove(); gT.selectAll("*").remove();
        var s = 1 / Math.sqrt(r);
        for (var i = 0; i < n; i++) {
          for (var q = 0; q < r; q++) gB.append("rect").attr("x", wx - 10 - (r - q) * cs).attr("y", wy + i * cs).attr("width", cs - 1).attr("height", cs - 1).attr("fill", color(Bf[i][q]));
          for (var j = 0; j < n; j++) {
            var v = 0; for (var q3 = 0; q3 < r; q3++) v += Bf[i][q3] * Af[q3][j];
            gW.append("rect").attr("x", wx + j * cs).attr("y", wy + i * cs).attr("width", cs - 1).attr("height", cs - 1).attr("fill", color(v * s));
          }
        }
        for (var q4 = 0; q4 < r; q4++) for (var j2 = 0; j2 < n; j2++)
          gA.append("rect").attr("x", wx + j2 * cs).attr("y", wy - 10 - (r - q4) * cs).attr("width", cs - 1).attr("height", cs - 1).attr("fill", color(Af[q4][j2]));
        txt(wx - 14 - r * cs, wy + n * cs + 18, "B (20 × " + r + ")", "start", t.c.blue, 12, 600);
        txt(wx + n * cs + 8, wy - 14 - r * cs / 2 + 4, "A (" + r + " × 20)", "start", t.c.orange, 12, 600);
        txt(wx + n * cs / 2, wy + n * cs + 18, "W = BA (20 × 20)", "middle", t.c.green, 12, 600);
        var x0 = wx + n * cs + 30, full = n * n, low = r * (n + n);
        txt(x0, 140, "numbers stored", "start", t.muted, 12);
        txt(x0, 162, "full W:  " + full, "start", t.fg, 14, 600);
        txt(x0, 184, "B and A:  " + low + "  (" + F.fmt(100 * low / full, 0) + "%)", "start", t.fg, 14, 600);
        txt(x0, 214, "rank of W:  " + r, "start", t.c.green, 14, 600);
        // bars comparing the two counts
        var bw = W - x0 - 14;
        gT.append("rect").attr("x", x0).attr("y", 230).attr("width", bw).attr("height", 10).attr("rx", 3).attr("fill", F.alpha(t.c.gray, 0.5));
        gT.append("rect").attr("x", x0).attr("y", 246).attr("width", Math.max(2, bw * low / full)).attr("height", 10).attr("rx", 3).attr("fill", t.c.green);
        ro.set("rank r = " + r + ":  B has 20·" + r + " numbers and A has " + r + "·20, so " + low + " numbers describe all " + full + " entries of W." +
          "\nAt LLM scale, a 4096 × 4096 weight with r = 16 needs 16·(4096 + 4096) = 131,072 numbers instead of 16,777,216: 0.78%.");
      }
      var c = F.controls();
      F.slider(c, "rank r", { min: 1, max: R, step: 1, value: r, format: function (v) { return String(v); } }, function (v) { r = v; draw(); });
      var ro = F.readout();
      draw();
    }
  });

  /* ================================================================= M4 */

  Figs.define("m4-tangent", {
    title: "The derivative is the slope of the curve at a point",
    libs: ["jsxgraph"],
    hint: "Drag the orange point along the curve. Then shrink h: the orange secant line through x and x + h swings onto the green tangent line, and its slope approaches the derivative f′(x). Try each function (σ is the sigmoid of M1).",
    render: function (F) {
      var t = F.t;
      var FN = {
        sq: { label: "x²", f: function (x) { return x * x; }, d: function (x) { return 2 * x; }, ds: "2x", box: [-2.6, 17.5, 5.2, -2.6], x0: 3, lo: -2.5, hi: 5 },
        cub: { label: "x³ − 3x", f: function (x) { return x * x * x - 3 * x; }, d: function (x) { return 3 * x * x - 3; }, ds: "3x² − 3", box: [-3, 4.5, 3.2, -4.5], x0: -0.5, lo: -2.4, hi: 2.4 },
        exp: { label: "eˣ", f: Math.exp, d: Math.exp, ds: "eˣ", box: [-3.2, 9, 2.8, -1.5], x0: 1, lo: -3, hi: 2.1 },
        log: { label: "log x", f: Math.log, d: function (x) { return 1 / x; }, ds: "1/x", box: [-0.6, 2.8, 6.4, -3.2], x0: 1, lo: 0.06, hi: 6 },
        sig: { label: "σ(x)", f: sigmoid, d: function (x) { return sigmoid(x) * (1 - sigmoid(x)); }, ds: "σ(x)(1 − σ(x))", box: [-6.5, 1.35, 6.5, -0.35], x0: 0, lo: -6.3, hi: 6.3 }
      };
      var key = "sq", h = 1;
      function cur() { return FN[key]; }
      var stage = F.stage(360);
      var b = F.board(stage, { boundingbox: FN.sq.box, keepaspectratio: false });
      var G = b.create("functiongraph", [function (x) { return cur().f(x); }, function () { return cur().lo; }, function () { return cur().hi + 1.6; }], ink(t.c.blue, 3));
      var P = b.create("glider", [3, 9, G], dot(t.c.orange, { size: 7, name: "", fixed: false }));
      function x0() { return Math.max(cur().lo, Math.min(cur().hi, P.X())); }
      var Q = b.create("point", [function () { return x0() + h; }, function () { return cur().f(x0() + h); }], dot(t.c.orange, { size: 4, fixed: true }));
      var K = b.create("point", [function () { return x0() + h; }, function () { return cur().f(x0()); }], dot(t.muted, { visible: false, fixed: true }));
      b.create("line", [P, Q], ink(t.c.orange, 2));
      b.create("segment", [P, K], ink(t.muted, 1.3, { dash: 2 }));
      b.create("segment", [K, Q], ink(t.muted, 1.3, { dash: 2 }));
      b.create("line", [P, [function () { return x0() + 1; }, function () { return cur().f(x0()) + cur().d(x0()); }]], ink(t.c.green, 2.5, { dash: 3 }));
      b.create("text", [function () { return x0() + h / 2; }, function () { return cur().f(x0()); }, "h"],
        { fontSize: 13, strokeColor: t.muted, anchorX: "middle", anchorY: "top", fixed: true, highlight: false });

      var c = F.controls();
      F.select(c, "Function", Object.keys(FN).map(function (k) { return [k, FN[k].label]; }), key, function (v) {
        key = v;
        b.setBoundingBox(cur().box, false);
        P.moveTo([cur().x0, cur().f(cur().x0)]);
        b.fullUpdate(); upd();
      });
      // h on a log scale: slider value s gives h = 10^s
      F.slider(c, "h", { min: -3, max: 0, step: 0.05, value: 0, format: function (s) { return F.fmt(Math.pow(10, s), 3); } }, function (s) {
        h = Math.pow(10, s); b.update(); upd();
      });
      var ro = F.readout();
      function upd() {
        var f = cur().f, x = x0(), y0 = f(x), y1 = f(x + h), sec = (y1 - y0) / h;
        ro.set("x = " + F.fmt(x, 3) + "    f(x) = " + F.fmt(y0, 4) +
          "\nsecant slope  (f(x + h) − f(x)) / h = (" + F.fmt(y1, 4) + " − " + F.fmt(y0, 4) + ") / " + F.fmt(h, 3) + " = " + F.fmt(sec, 4) +
          "\nderivative    f′(x) = " + cur().ds + " = " + F.fmt(cur().d(x), 4) + "      (gap: " + F.fmt(Math.abs(sec - cur().d(x)), 4) + ")");
      }
      b.on("update", upd);
      P.moveTo([3, 9]);
      b.update();
      upd();
    }
  });

  Figs.define("m4-chain", {
    title: "The chain rule: a nudge is multiplied by each slope it passes through",
    libs: ["d3"],
    hint: "A tiny nudge Δx = 0.01 enters at the top. The first function multiplies it by its slope du/dx, the second by dy/du. The bars show the nudge's size (drawn 1,000× larger); a bar pointing left means the nudge changed sign. Move x and switch the chain. With the sigmoid, notice how much the nudge shrinks.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var CH = {
        sq: { name: "y = (3x + 1)²", u: function (x) { return 3 * x + 1; }, du: function () { return 3; }, y: function (u) { return u * u; }, dy: function (u) { return 2 * u; },
          fu: "u = 3x + 1", fy: "y = u²", su: "du/dx = 3", sy: function (u) { return "dy/du = 2u = " + F.fmt(2 * u, 2); }, lo: -1, hi: 1.2, x0: 1 },
        exp: { name: "y = e^(−x)", u: function (x) { return -x; }, du: function () { return -1; }, y: Math.exp, dy: Math.exp,
          fu: "u = −x", fy: "y = eᵘ", su: "du/dx = −1", sy: function (u) { return "dy/du = eᵘ = " + F.fmt(Math.exp(u), 3); }, lo: -1.5, hi: 1.5, x0: 0 },
        sig: { name: "y = σ(2x − 1)", u: function (x) { return 2 * x - 1; }, du: function () { return 2; }, y: sigmoid, dy: function (u) { return sigmoid(u) * (1 - sigmoid(u)); },
          fu: "u = 2x − 1", fy: "y = σ(u)", su: "du/dx = 2", sy: function (u) { return "dy/du = σ(u)(1 − σ(u)) = " + F.fmt(sigmoid(u) * (1 - sigmoid(u)), 3); }, lo: -2, hi: 3, x0: 1 }
      };
      var key = "sq", x = 1, DX = 0.01, SC = 1000;   // 0.01 → 10 px
      var W = 600, H = 300, X0 = 300;
      var svg = F.svg(boxStage(F, W, H, 820), W, H);
      var g = svg.append("g");
      var c = F.controls(), slider;
      F.select(c, "Chain", Object.keys(CH).map(function (k) { return [k, CH[k].name]; }), key, function (v) {
        key = v; x = CH[key].x0;
        slider.input.min = CH[key].lo; slider.input.max = CH[key].hi; slider.set(x);
        draw();
      });
      slider = F.slider(c, "x", { min: CH.sq.lo, max: CH.sq.hi, step: 0.05, value: x, format: function (v) { return F.fmt(v, 2); } }, function (v) { x = v; draw(); });
      var ro = F.readout();
      function draw() {
        g.selectAll("*").remove();
        var C = CH[key], u = C.u(x), y = C.y(u), m1 = C.du(x), m2 = C.dy(u);
        var rows = [
          { lab: "x = " + F.fmt(x, 2), d: DX, txt: "Δx = " + F.fmt(DX, 3), col: t.c.blue },
          { lab: "u = " + F.fmt(u, 2), d: DX * m1, txt: "Δu ≈ " + F.fmt(DX * m1, 4) + "  (× " + F.fmt(m1, 2) + ")", col: t.c.orange },
          { lab: "y = " + F.fmt(y, 3), d: DX * m1 * m2, txt: "Δy ≈ " + F.fmt(DX * m1 * m2, 4) + "  (× " + F.fmt(m2, 3) + ")", col: t.c.green }
        ];
        var ys = [52, 150, 248];
        g.append("line").attr("x1", X0).attr("x2", X0).attr("y1", 22).attr("y2", 280).attr("stroke", t.faint).attr("stroke-dasharray", "3 3");
        g.append("text").attr("x", X0).attr("y", 16).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text("size of the nudge");
        rows.forEach(function (r, i) {
          var yy = ys[i];
          g.append("rect").attr("x", 14).attr("y", yy - 20).attr("width", 128).attr("height", 40).attr("rx", 8)
            .attr("fill", F.alpha(r.col, 0.14)).attr("stroke", r.col);
          g.append("text").attr("x", 78).attr("y", yy + 5).attr("text-anchor", "middle").attr("font-size", 15).attr("font-family", t.mono).attr("fill", t.fg).text(r.lab);
          var len = r.d * SC, lim = len >= 0 ? W - 12 - X0 : X0 - 160;
          var shown = Math.max(-lim, Math.min(lim, len));
          g.append("rect").attr("x", shown >= 0 ? X0 : X0 + shown).attr("y", yy - 9).attr("width", Math.max(1.5, Math.abs(shown))).attr("height", 18).attr("rx", 3)
            .attr("fill", F.alpha(r.col, 0.75));
          g.append("text").attr("x", X0 + 6).attr("y", yy + 30).attr("font-size", 13).attr("font-family", t.mono).attr("fill", t.muted).text(r.txt);
        });
        // the two functions between the rows
        [[C.fu, C.su], [C.fy, C.sy(u)]].forEach(function (s, i) {
          var y1 = ys[i] + 22, y2 = ys[i + 1] - 22;
          g.append("line").attr("x1", 78).attr("x2", 78).attr("y1", y1).attr("y2", y2 - 6).attr("stroke", t.muted).attr("stroke-width", 1.5);
          head(g, 78, y1, 78, y2, t.muted, 8);
          g.append("text").attr("x", 92).attr("y", (y1 + y2) / 2 - 3).attr("font-size", 13).attr("fill", t.fg).text(s[0]);
          g.append("text").attr("x", 92).attr("y", (y1 + y2) / 2 + 14).attr("font-size", 12).attr("font-family", t.mono).attr("fill", t.c.purple).text(s[1]);
        });
        var exact = C.y(C.u(x + DX)) - y;
        ro.set("chain rule:  dy/dx = dy/du · du/dx = " + F.fmt(m2, 3) + " × " + F.fmt(m1, 2) + " = " + F.fmt(m1 * m2, 4) +
          "\nprediction:  Δy ≈ " + F.fmt(m1 * m2, 4) + " × 0.01 = " + F.fmt(m1 * m2 * DX, 5) + "      actual change y(x + 0.01) − y(x) = " + F.fmt(exact, 5));
      }
      draw();
    }
  });

  Figs.define("m4-backprop", {
    title: "Backprop by hand: values flow forward, gradients flow back",
    libs: ["d3"],
    hint: "Press “Step” to replay the forward pass (values, left to right) and then the backward pass (orange gradients ∂L/∂·, right to left). Each backward step multiplies by one local slope. Move w: every number updates, and the sign of ∂L/∂w tells you which way to move w to lower the loss.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var x = 1.5, w = 0.8, b = -0.2, y = 1.0, step = 11;
      var narrow = (F.body.clientWidth || 800) < 560;
      // node positions: [wide], [narrow]
      var POS = {
        x: [[58, 40], [80, 34]], w: [[58, 190], [280, 34]], u: [[200, 115], [180, 134]], b: [[275, 222], [305, 194]],
        z: [[350, 115], [180, 250]], a: [[500, 115], [180, 360]], y: [[575, 222], [305, 414]], e: [[650, 115], [180, 470]], L: [[790, 115], [180, 580]]
      };
      var W = narrow ? 380 : 850, H = narrow ? 625 : 262;
      var svg = F.svg(boxStage(F, W, H, narrow ? 420 : null), W, H);
      function P(n) { return POS[n][narrow ? 1 : 0]; }
      var EDGES = [["x", "u", "×"], ["w", "u", "×"], ["u", "z", "+"], ["b", "z", "+"], ["z", "a", "σ"], ["a", "e", "−"], ["y", "e", "−"], ["e", "L", "( )²"]];
      var BW = 104, BH = 38;
      var gE = svg.append("g"), gN = svg.append("g");
      function fwd() {
        var u = w * x, z = u + b, a = sigmoid(z), e = a - y, L = e * e;
        var gL = 1, ge = 2 * e, ga = ge, gz = ga * a * (1 - a), gu = gz, gb = gz, gw = gu * x, gx = gu * w;
        return { v: { x: x, w: w, b: b, y: y, u: u, z: z, a: a, e: e, L: L }, g: { L: gL, e: ge, a: ga, z: gz, u: gu, b: gb, w: gw, x: gx } };
      }
      // steps: 0 = inputs only, 1–5 forward, 6–11 backward
      var FW = ["u", "z", "a", "e", "L"];
      var BK = [["L"], ["e"], ["a"], ["z"], ["u", "b"], ["w", "x"]];
      function shownV(n) { var i = FW.indexOf(n); return i < 0 || step >= i + 1; }
      function shownG(n) { for (var s = 0; s < BK.length; s++) if (BK[s].indexOf(n) >= 0) return step >= s + 6; return false; }
      function active() { return step >= 1 && step <= 5 ? [FW[step - 1]] : step >= 6 ? BK[step - 6] : []; }
      function explain(r) {
        var v = r.v, gg = r.g, f = function (q, d) { return F.fmt(q, d == null ? 4 : d); };
        return [
          "Start: the inputs x = 1.5, the weight w, the bias b and the target y = 1. Press Step.",
          "Forward 1:  u = w·x = " + f(w, 2) + " × " + f(x, 2) + " = " + f(v.u),
          "Forward 2:  z = u + b = " + f(v.u) + " + (" + f(b, 2) + ") = " + f(v.z),
          "Forward 3:  a = σ(z) = σ(" + f(v.z) + ") = " + f(v.a) + "   (the prediction)",
          "Forward 4:  e = a − y = " + f(v.a) + " − 1 = " + f(v.e) + "   (the error)",
          "Forward 5:  L = e² = " + f(v.L) + "   (the loss). Now go backward.",
          "Backward 1:  ∂L/∂L = 1   (start: nudging L by 0.001 changes L by 0.001)",
          "Backward 2:  L = e², local slope 2e.   ∂L/∂e = 1 × 2e = 2 × (" + f(v.e) + ") = " + f(gg.e),
          "Backward 3:  e = a − y, local slope 1.   ∂L/∂a = ∂L/∂e × 1 = " + f(gg.a),
          "Backward 4:  a = σ(z), local slope a(1 − a) = " + f(v.a * (1 - v.a)) + ".   ∂L/∂z = " + f(gg.a) + " × " + f(v.a * (1 - v.a)) + " = " + f(gg.z),
          "Backward 5:  z = u + b, local slopes 1 and 1.   ∂L/∂u = ∂L/∂b = " + f(gg.z) + "   (a sum passes the gradient through)",
          "Backward 6:  u = w·x, local slopes x and w.   ∂L/∂w = " + f(gg.u) + " × " + f(x, 2) + " = " + f(gg.w) + ",   ∂L/∂x = " + f(gg.u) + " × " + f(w, 2) + " = " + f(gg.x)
        ][step];
      }
      function draw() {
        var r = fwd(), act = active();
        gE.selectAll("*").remove(); gN.selectAll("*").remove();
        EDGES.forEach(function (e) {
          var p = P(e[0]), q = P(e[1]);
          // from the edge of box p to the edge of box q
          var dx = q[0] - p[0], dy = q[1] - p[1], len = Math.hypot(dx, dy);
          var tx = Math.min(Math.abs((BW / 2 + 2) / (dx || 1e-9)), Math.abs((BH / 2 + 2) / (dy || 1e-9)));
          var sx = p[0] + dx * tx, sy = p[1] + dy * tx, ex = q[0] - dx * tx, ey = q[1] - dy * tx;
          var on = act.indexOf(e[1]) >= 0 && step <= 5 || act.indexOf(e[0]) >= 0 && step >= 6;
          var col = on ? (step >= 6 ? t.c.orange : t.c.blue) : t.faint;
          gE.append("line").attr("x1", sx).attr("y1", sy).attr("x2", ex).attr("y2", ey).attr("stroke", col).attr("stroke-width", on ? 2.5 : 1.6);
          head(gE, sx, sy, ex, ey, col, 9);
          if (len > 0) {
            var mx = (sx + ex) / 2, my = (sy + ey) / 2;
            gE.append("circle").attr("cx", mx).attr("cy", my).attr("r", 11).attr("fill", t.bg).attr("stroke", col);
            gE.append("text").attr("x", mx).attr("y", my + 4.5).attr("text-anchor", "middle").attr("font-size", e[2].length > 1 ? 9.5 : 14).attr("fill", t.fg).text(e[2]);
          }
        });
        Object.keys(POS).forEach(function (n) {
          var p = P(n), on = act.indexOf(n) >= 0, isIn = ["x", "w", "b", "y"].indexOf(n) >= 0;
          var col = on ? (step >= 6 ? t.c.orange : t.c.blue) : n === "L" ? t.c.red : n === "w" || n === "b" ? t.c.purple : t.muted;
          var gg = gN.append("g").attr("transform", "translate(" + (p[0] - BW / 2) + "," + (p[1] - BH / 2) + ")");
          gg.append("rect").attr("width", BW).attr("height", BH).attr("rx", 9)
            .attr("fill", on ? F.alpha(col, 0.16) : isIn ? t.panel : t.bg).attr("stroke", col).attr("stroke-width", on ? 2.5 : 1.4);
          gg.append("text").attr("x", BW / 2).attr("y", BH / 2 + 5).attr("text-anchor", "middle").attr("font-size", 14.5).attr("font-family", t.mono).attr("fill", t.fg)
            .text(n + (shownV(n) ? " = " + F.fmt(r.v[n], n === "L" ? 4 : 3) : " = ?"));
          if (n !== "y" && shownG(n)) {
            var gt = "∂L/∂" + n + " = " + F.fmt(r.g[n], 3), tw = gt.length * 7.7 + 8;
            gg.append("rect").attr("x", BW / 2 - tw / 2).attr("y", BH + 4).attr("width", tw).attr("height", 17).attr("rx", 3).attr("fill", t.bg);
            gg.append("text").attr("x", BW / 2).attr("y", BH + 16).attr("text-anchor", "middle").attr("font-size", 12.5)
              .attr("font-family", t.mono).attr("font-weight", 600).attr("fill", t.c.orange).text(gt);
          }
        });
        ro.set(explain(r));
      }
      var c = F.controls();
      F.button(c, "◂ Back", function () { step = (step + 11) % 12; draw(); });
      F.button(c, "Step ▸", function () { step = (step + 1) % 12; draw(); }).className = "primary";
      F.slider(c, "w", { min: -2, max: 3, step: 0.1, value: w, format: function (v) { return F.fmt(v, 1); } }, function (v) { w = v; draw(); });
      var ro = F.readout();
      draw();
    }
  });
})();
