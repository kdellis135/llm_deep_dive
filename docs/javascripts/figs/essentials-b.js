/* Figures for Math Essentials M5–M8. See AUTHORING.md §5.
 *
 *   M5  m5-contour-gradient  JSXGraph  the gradient on a contour map (draggable point)
 *       m5-lr-1d             Plotly    gradient descent on a parabola: the learning rate
 *       m5-sgd-batch         Plotly    full-batch vs mini-batch gradient descent
 *       m5-optimizers        Plotly    plain GD vs momentum vs Adam in a ravine
 *   M6  m6-sentence-score    D3        the chain rule of probability scores a sentence
 *       m6-bayes-grid        D3        Bayes' rule as 1,000 people
 *       m6-softmax-temp      Plotly    logits → softmax probabilities, with temperature
 *       m6-sampling          Plotly    sampling with one uniform number; frequencies converge
 *   M7  m7-mean-spread       Plotly    mean, standard deviation and standardization
 *       m7-normal            Plotly    the normal curve and the 68–95–99.7 rule
 *       m7-clt               Plotly    averages of n draws: bell-shaped, spread σ/√n
 *       m7-mle-coin          Plotly    likelihood and log-likelihood of a coin (parameter θ)
 *   M8  m8-surprise          Plotly    surprise −log₂ p
 *       m8-entropy           Plotly    entropy of a distribution you edit
 *       m8-ce-kl             D3        H(p,q) = H(p) + KL(p‖q), with draggable model bars
 *       m8-perplexity        Plotly    perplexity as an effective number of choices
 *       m8-grad-step         Plotly    the softmax + cross-entropy gradient p − y, stepped    */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ------------------------------------------------------------ helpers */
  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  // 0.0000059 -> "5.9×10⁻⁶"; numbers between 0.001 and 1000 are printed plainly.
  function sci(x, d) {
    d = d == null ? 1 : d;
    if (x === 0) return "0";
    var a = Math.abs(x);
    if (a >= 1e-3 && a < 1e4) return Figs_fmt(x, a < 0.01 ? 4 : 3);
    var e = Math.floor(Math.log10(a)), m = x / Math.pow(10, e);
    if (Math.abs(m) >= 9.95) { m /= 10; e += 1; }
    return m.toFixed(d) + "×10" + String(e).split("").map(function (c) { return SUP[c]; }).join("");
  }
  function Figs_fmt(v, d) {
    var s = v.toFixed(d);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return s.replace("-", "−");
  }
  function pct(x, d) { return (100 * x).toFixed(d == null ? 1 : d) + "%"; }
  function sum(a) { return a.reduce(function (s, v) { return s + v; }, 0); }
  function normPdf(x, mu, s) { return Math.exp(-0.5 * Math.pow((x - mu) / s, 2)) / (s * Math.sqrt(2 * Math.PI)); }
  // D3 stage with a fixed aspect ratio (scales with the page width).
  function d3stage(F, W, H) {
    var stage = F.stage(H);
    stage.style.height = "auto";
    stage.style.aspectRatio = W + " / " + H;
    return F.svg(stage, W, H);
  }

  /* =================================================================== M5 */

  Figs.define("m5-contour-gradient", {
    title: "The gradient points straight uphill, across the contour lines",
    libs: ["jsxgraph"],
    hint: "Drag the orange point w anywhere on the map. Red arrow: the gradient ∇L (steepest uphill). Green arrow: −∇L (steepest downhill); it is exactly one gradient-descent step with learning rate η = 0.1, which is why both arrows are drawn at 0.1 × their true length. The dashed line runs along the contour through the point. Press “Step downhill” a few times.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      var b = F.board(stage, { boundingbox: [-4.6, 3.1, 4.6, -3.1], keepaspectratio: true });
      var ETA = 0.1;
      function L(x, y) { return x * x + 3 * y * y; }

      // Contour lines L = c are ellipses x²/c + y²/(c/3) = 1.
      [1, 3, 7, 12, 18, 25].forEach(function (c) {
        var rx = Math.sqrt(c), ry = Math.sqrt(c / 3);
        b.create("curve", [function (s) { return rx * Math.cos(s); }, function (s) { return ry * Math.sin(s); }, 0, 2 * Math.PI],
          { strokeColor: F.alpha(t.c.blue, 0.4), strokeWidth: 1.2, highlight: false, fixed: true });
        var a = 2.45;  // label position on the ellipse (upper left)
        b.create("text", [rx * Math.cos(a) - 0.05, ry * Math.sin(a) + 0.05, "L=" + c],
          { fontSize: 11, strokeColor: t.muted, fixed: true, highlight: false, anchorX: "right" });
      });
      b.create("point", [0, 0], { name: "minimum", size: 2.5, fixed: true, fillColor: t.fg, strokeColor: t.fg, showInfobox: false, highlight: false,
        label: { offset: [6, -12], strokeColor: t.muted, fontSize: 11 } });

      var P = b.create("point", [2, 1], { name: "w", size: 6, fillColor: t.c.orange, strokeColor: t.c.orange,
        highlightFillColor: t.c.orange, highlightStrokeColor: t.c.orange, showInfobox: false,
        label: { offset: [-4, -18], strokeColor: t.fg, fontSize: 14 } });
      function gx() { return 2 * P.X(); }
      function gy() { return 6 * P.Y(); }
      function gn() { return Math.sqrt(gx() * gx() + gy() * gy()); }
      function tx() { var n = gn(); return n < 1e-9 ? 0 : -gy() / n; }
      function ty() { var n = gn(); return n < 1e-9 ? 0 : gx() / n; }

      // The contour through w, and its direction at w (dashed).
      b.create("curve", [function (s) { return Math.sqrt(L(P.X(), P.Y())) * Math.cos(s); },
        function (s) { return Math.sqrt(L(P.X(), P.Y()) / 3) * Math.sin(s); }, 0, 2 * Math.PI],
        { strokeColor: t.c.blue, strokeWidth: 2.2, highlight: false, fixed: true });
      b.create("segment", [[function () { return P.X() - 1.1 * tx(); }, function () { return P.Y() - 1.1 * ty(); }],
        [function () { return P.X() + 1.1 * tx(); }, function () { return P.Y() + 1.1 * ty(); }]],
        { strokeColor: t.muted, dash: 2, strokeWidth: 1.6, highlight: false, fixed: true });

      function tip(sign) {
        return [function () { return P.X() + sign * ETA * gx(); }, function () { return P.Y() + sign * ETA * gy(); }];
      }
      b.create("arrow", [P, tip(1)], { strokeColor: t.c.red, strokeWidth: 3, highlight: false, fixed: true });
      b.create("arrow", [P, tip(-1)], { strokeColor: t.c.green, strokeWidth: 3, highlight: false, fixed: true });
      b.create("text", [function () { return P.X() + ETA * gx() + 0.12; }, function () { return P.Y() + ETA * gy() + 0.12; }, "∇L"],
        { strokeColor: t.c.red, fontSize: 14, fixed: true, highlight: false, visible: function () { return gn() > 0.3; } });
      b.create("text", [function () { return P.X() - ETA * gx() + 0.12; }, function () { return P.Y() - ETA * gy() - 0.12; }, "−∇L"],
        { strokeColor: t.c.green, fontSize: 14, fixed: true, highlight: false, anchorY: "top", visible: function () { return gn() > 0.3; } });

      var c = F.controls();
      var step = F.button(c, "Step downhill (η = 0.1) ▸", function () {
        P.moveTo([P.X() - ETA * gx(), P.Y() - ETA * gy()], 350);
      });
      step.className = "primary";
      F.button(c, "Reset", function () { P.moveTo([2, 1], 350); });
      var out = F.readout();
      function upd() {
        var x = P.X(), y = P.Y();
        out.set("w = (" + F.fmt(x, 3) + ", " + F.fmt(y, 3) + ")      L(w) = w₁² + 3w₂² = " + F.fmt(L(x, y), 3) +
          "\n∂L/∂w₁ = 2w₁ = " + F.fmt(gx(), 3) + "      ∂L/∂w₂ = 6w₂ = " + F.fmt(gy(), 3) +
          "\n∇L = (" + F.fmt(gx(), 3) + ", " + F.fmt(gy(), 3) + ")      steepness ‖∇L‖ = " + F.fmt(gn(), 3));
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("m5-lr-1d", {
    title: "The learning rate decides whether gradient descent crawls, converges or blows up",
    libs: ["plotly"],
    hint: "Move the learning-rate slider or press a preset. Left: the loss L(w) = (w − 3)² and the first 15 gradient-descent steps from w = 0 (labelled 0, 1, 2, …). Right: the loss after each step.",
    render: function (F) {
      var t = F.t;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "320px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "320px";
      var N = 15, eta = 0.1;
      var xs = F.linspace(-5, 11, 161);
      function Lf(w) { return (w - 3) * (w - 3); }
      function path() { var w = 0, out = [w]; for (var i = 0; i < N; i++) { w = w - eta * 2 * (w - 3); out.push(w); } return out; }

      var out;
      function draw() {
        var ws = path(), ls = ws.map(Lf), k = ws.map(function (_, i) { return i; });
        var col = ws.map(function (_, i) { return F.alpha(t.c.orange, 0.35 + 0.65 * i / N); });
        var curve = { x: xs, y: xs.map(Lf), mode: "lines", line: { color: t.muted, width: 2 }, hoverinfo: "skip" };
        var steps = { x: ws, y: ls, mode: "lines+markers+text", line: { color: F.alpha(t.c.orange, 0.55), width: 1.5 },
          marker: { color: col, size: 9, line: { width: 0 } }, text: k.map(function (i) { return i < 4 ? String(i) : ""; }),
          textposition: "top center", textfont: { color: t.fg, size: 11 }, cliponaxis: true,
          hovertemplate: "step %{text}<br>w = %{x:.3f}<br>loss = %{y:.3f}<extra></extra>" };
        var minPt = { x: [3], y: [0], mode: "markers", marker: { color: t.c.green, size: 10, symbol: "star" }, hoverinfo: "skip" };
        F.plot(left, [curve, steps, minPt], {
          margin: { l: 50, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "parameter w" }, range: [-5, 11], zeroline: false },
          yaxis: { title: { text: "loss L(w)" }, range: [-3, 45] },
          annotations: [{ x: 3, y: 0, ax: 30, ay: -90, text: "minimum (w = 3)", showarrow: true, arrowcolor: t.muted, font: { color: t.muted, size: 11 } }]
        });
        var bars = { x: k, y: ls, type: "bar", marker: { color: col }, hovertemplate: "step %{x}<br>loss %{y:.4f}<extra></extra>" };
        F.plot(right, [bars], {
          margin: { l: 50, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "step" }, range: [-0.6, N + 0.6], dtick: 5 },
          yaxis: { title: { text: "loss after the step" }, range: [0, 10] }
        });
        var f = 1 - 2 * eta, af = Math.abs(f), verdict;
        if (af < 1e-9) verdict = "lands exactly on the minimum in one step";
        else if (af < 1 && f > 0.85) verdict = "converges, but crawls: each step removes only " + pct(1 - af, 0) + " of the distance";
        else if (af < 1 && f > 0) verdict = "converges smoothly";
        else if (af < 1) verdict = "overshoots back and forth, but still converges";
        else if (af < 1 + 1e-9) verdict = "bounces between two points forever";
        else verdict = "DIVERGES: every step overshoots by more than it corrects";
        out.set("η = " + F.fmt(eta, 2) + "   →   each step multiplies the distance to the minimum by 1 − 2η = " + F.fmt(f, 2) +
          "\n" + verdict + ".   After " + N + " steps: w = " + F.fmt(ws[N], 3) + ", loss = " + sci(ls[N], 2));
      }
      var c = F.controls();
      var sl = F.slider(c, "Learning rate η", { min: 0.01, max: 1.1, step: 0.01, value: eta }, function (v) { eta = v; draw(); });
      [["Too small (0.02)", 0.02], ["Good (0.3)", 0.3], ["Too big (1.05)", 1.05]].forEach(function (p) {
        F.button(c, p[0], function () { eta = p[1]; sl.set(p[1]); draw(); });
      });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m5-sgd-batch", {
    title: "Mini-batches: cheap, noisy steps that still head downhill",
    libs: ["plotly"],
    hint: "Fitting a line ŷ = w·x + b to 64 toy data points. Dashed gray: full-batch gradient descent (every step uses all 64 points). Orange: mini-batch steps (each uses only B points). Change the batch size: small batches wander, but each step is much cheaper.",
    render: function (F) {
      var t = F.t;
      var r = F.rng(5), N = 64, X = [], Y = [];
      for (var i = 0; i < N; i++) { var x = -1.5 + 3 * r(); X.push(x); Y.push(2 * x + 1 + 0.6 * F.randn(r)); }
      function loss(w, b, idx) {
        var s = 0, n = idx ? idx.length : N;
        for (var j = 0; j < n; j++) { var k = idx ? idx[j] : j, e = w * X[k] + b - Y[k]; s += e * e; }
        return s / n;
      }
      function grad(w, b, idx) {
        var gw = 0, gb = 0, n = idx ? idx.length : N;
        for (var j = 0; j < n; j++) { var k = idx ? idx[j] : j, e = w * X[k] + b - Y[k]; gw += 2 * e * X[k]; gb += 2 * e; }
        return [gw / n, gb / n];
      }
      // Least-squares solution (the true minimum).
      var mx = sum(X) / N, my = sum(Y) / N, sxy = 0, sxx = 0;
      X.forEach(function (x, k) { sxy += (x - mx) * (Y[k] - my); sxx += (x - mx) * (x - mx); });
      var wStar = sxy / sxx, bStar = my - wStar * mx;

      var ws = F.linspace(-1.5, 4.5, 61), bs = F.linspace(-2.5, 3.5, 61);
      var Z = bs.map(function (bb) { return ws.map(function (ww) { return Math.sqrt(loss(ww, bb)); }); });
      var START = [-1, -2], STEPS = 40;
      var BS = [1, 2, 4, 8, 16, 32, 64], bi = 2, eta = 0.15, seed = 11;

      function run(B, rr) {
        var p = START.slice(), path = [p.slice()], perm = [], pos = N;
        for (var s = 0; s < STEPS; s++) {
          var idx = null;
          if (B < N) {
            if (pos + B > N) {  // new epoch: shuffle
              perm = []; for (var q = 0; q < N; q++) perm.push(q);
              for (q = N - 1; q > 0; q--) { var j = Math.floor(rr() * (q + 1)), tmp = perm[q]; perm[q] = perm[j]; perm[j] = tmp; }
              pos = 0;
            }
            idx = perm.slice(pos, pos + B); pos += B;
          }
          var g = grad(p[0], p[1], idx);
          p = [p[0] - eta * g[0], p[1] - eta * g[1]];
          path.push(p.slice());
        }
        return path;
      }
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "330px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "330px";
      var out;
      function draw() {
        var B = BS[bi];
        var full = run(N, null), mini = run(B, F.rng(seed));
        var cont = { type: "contour", x: ws, y: bs, z: Z, showscale: false, hoverinfo: "skip", ncontours: 16,
          contours: { coloring: "lines" }, line: { width: 1 },
          colorscale: [[0, F.alpha(t.c.blue, 0.7)], [1, F.alpha(t.c.blue, 0.22)]] };
        var fullT = { x: full.map(function (p) { return p[0]; }), y: full.map(function (p) { return p[1]; }), mode: "lines+markers",
          line: { color: t.muted, width: 2, dash: "dash" }, marker: { size: 4, color: t.muted }, name: "full batch (B = 64)", hoverinfo: "skip" };
        var miniT = { x: mini.map(function (p) { return p[0]; }), y: mini.map(function (p) { return p[1]; }), mode: "lines+markers",
          line: { color: t.c.orange, width: 2 }, marker: { size: 5, color: t.c.orange }, name: "mini-batch (B = " + B + ")", hoverinfo: "skip" };
        var star = { x: [wStar], y: [bStar], mode: "markers", marker: { symbol: "star", size: 13, color: t.c.green }, name: "minimum", hoverinfo: "skip" };
        var st = { x: [START[0]], y: [START[1]], mode: "markers+text", text: ["start"], textposition: "bottom right",
          textfont: { color: t.fg, size: 11 }, marker: { size: 8, color: t.fg }, hoverinfo: "skip", showlegend: false };
        F.plot(left, [cont, fullT, miniT, star, st], {
          margin: { l: 48, r: 8, t: 8, b: 44 }, showlegend: true,
          legend: { x: 0.01, y: 0.99, bgcolor: t.dark ? "rgba(30,33,41,0.8)" : "rgba(255,255,255,0.8)", font: { size: 11 } },
          xaxis: { title: { text: "slope w" }, range: [-1.5, 4.5] }, yaxis: { title: { text: "intercept b" }, range: [-2.5, 3.5] }
        });
        var k = full.map(function (_, i) { return i; });
        var lf = full.map(function (p) { return loss(p[0], p[1]); }), lm = mini.map(function (p) { return loss(p[0], p[1]); });
        F.plot(right, [
          { x: k, y: lf, mode: "lines", line: { color: t.muted, width: 2, dash: "dash" }, name: "full batch", hovertemplate: "step %{x}: %{y:.3f}<extra></extra>" },
          { x: k, y: lm, mode: "lines+markers", line: { color: t.c.orange, width: 2 }, marker: { size: 4 }, name: "mini-batch", hovertemplate: "step %{x}: %{y:.3f}<extra></extra>" }
        ], {
          margin: { l: 52, r: 8, t: 8, b: 44 },
          xaxis: { title: { text: "step" } }, yaxis: { title: { text: "loss on all 64 points" }, rangemode: "tozero" }
        });
        out.set("B = " + B + ": each step looks at " + B + " of the 64 points → " + Math.ceil(N / B) + " steps per epoch (one pass over the data)." +
          "\nAfter " + STEPS + " steps: loss " + F.fmt(lm[STEPS], 3) + " (mini-batch) vs " + F.fmt(lf[STEPS], 3) + " (full batch; best possible " + F.fmt(loss(wStar, bStar), 3) + ")." +
          "\nExamples processed: " + (STEPS * B).toLocaleString("en-US") + " (mini-batch) vs " + (STEPS * N).toLocaleString("en-US") + " (full batch).");
      }
      var c = F.controls();
      F.slider(c, "Batch size B", { min: 0, max: BS.length - 1, step: 1, value: bi, format: function (v) { return String(BS[v]); } }, function (v) { bi = v; draw(); });
      F.slider(c, "Learning rate η", { min: 0.02, max: 0.4, step: 0.01, value: eta }, function (v) { eta = v; draw(); });
      F.button(c, "New random batches", function () { seed += 1; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m5-optimizers", {
    title: "In a long, narrow valley, momentum and Adam beat plain gradient descent",
    libs: ["plotly"],
    hint: "A toy loss L = 0.02·w₁² + w₂²: steep across the valley, almost flat along it. Each optimizer starts at the same point with a learning rate tuned for this toy. Drag the step slider or press Play.",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      function Lf(x, y) { return 0.02 * x * x + y * y; }
      function g(p) { return [0.04 * p[0], 2 * p[1]]; }
      var START = [-9, 1.6], N = 60;
      function gd() { var p = START.slice(), o = [p.slice()]; for (var i = 0; i < N; i++) { var q = g(p); p = [p[0] - 0.9 * q[0], p[1] - 0.9 * q[1]]; o.push(p.slice()); } return o; }
      function mom() {
        var p = START.slice(), v = [0, 0], o = [p.slice()];
        for (var i = 0; i < N; i++) { var q = g(p); v = [0.85 * v[0] + q[0], 0.85 * v[1] + q[1]]; p = [p[0] - 0.4 * v[0], p[1] - 0.4 * v[1]]; o.push(p.slice()); }
        return o;
      }
      function adam() {
        var p = START.slice(), m = [0, 0], v = [0, 0], o = [p.slice()], b1 = 0.9, b2 = 0.999;
        for (var s = 1; s <= N; s++) {
          var q = g(p);
          for (var j = 0; j < 2; j++) {
            m[j] = b1 * m[j] + (1 - b1) * q[j]; v[j] = b2 * v[j] + (1 - b2) * q[j] * q[j];
            p[j] -= 0.3 * (m[j] / (1 - Math.pow(b1, s))) / (Math.sqrt(v[j] / (1 - Math.pow(b2, s))) + 1e-8);
          }
          o.push(p.slice());
        }
        return o;
      }
      var runs = [["plain GD (η = 0.9)", gd(), t.c.red], ["momentum (η = 0.4, μ = 0.85)", mom(), t.c.blue], ["Adam (η = 0.3)", adam(), t.c.green]];
      var xs = F.linspace(-10, 3, 66), ys = F.linspace(-2.2, 2.2, 45);
      var Z = ys.map(function (y) { return xs.map(function (x) { return Math.sqrt(Lf(x, y)); }); });
      var stage = F.stage(330);
      var k = N;
      function traces(kk) {
        var tr = [{ type: "contour", x: xs, y: ys, z: Z, showscale: false, hoverinfo: "skip", ncontours: 14, contours: { coloring: "lines" },
          line: { width: 1 }, colorscale: [[0, F.alpha(t.c.purple, 0.6)], [1, F.alpha(t.c.purple, 0.2)]], showlegend: false }];
        runs.forEach(function (r) {
          var pp = r[1].slice(0, kk + 1);
          tr.push({ x: pp.map(function (p) { return p[0]; }), y: pp.map(function (p) { return p[1]; }), mode: "lines+markers", name: r[0],
            line: { color: r[2], width: 2 }, marker: { size: 4, color: r[2] }, hoverinfo: "skip" });
        });
        tr.push({ x: [0], y: [0], mode: "markers", marker: { symbol: "star", size: 13, color: t.fg }, name: "minimum", hoverinfo: "skip" });
        return tr;
      }
      var ready = F.plot(stage, traces(k), {
        margin: { l: 48, r: 8, t: 8, b: 44 }, showlegend: true,
        legend: { orientation: "h", x: 0, y: 1.12, font: { size: 11 } },
        xaxis: { title: { text: "w₁ (the flat direction)" }, range: [-10, 3] },
        yaxis: { title: { text: "w₂ (steep)" }, range: [-2.2, 2.2] }
      });
      var out;
      function show(kk) {
        k = kk;
        var tr = traces(kk);
        P.restyle(stage, { x: tr.slice(1, 4).map(function (q) { return q.x; }), y: tr.slice(1, 4).map(function (q) { return q.y; }) }, [1, 2, 3]);
        out.set("after " + kk + " steps, loss:   " + runs.map(function (r) {
          var p = r[1][kk]; return r[0].split(" (")[0] + " " + sci(Lf(p[0], p[1]), 1);
        }).join("   ·   "));
        sl.set(kk);
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt; if (acc < 0.07) return true; acc = 0;
        show(k + 1); return k < N;
      });
      var c = F.controls();
      var play = F.button(c, "Play ▸", function () { anim.stop(); show(0); anim.start(); });
      play.className = "primary";
      var sl = F.slider(c, "Steps", { min: 0, max: N, step: 1, value: N, format: function (v) { return String(v); } }, function (v) { anim.stop(); show(v); });
      out = F.readout();
      return ready.then(function () { show(N); });
    }
  });

  /* =================================================================== M6 */

  Figs.define("m6-sentence-score", {
    title: "A language model scores a sentence by multiplying next-token probabilities",
    libs: ["d3"],
    hint: "Choose a sentence, then press “Step through” to add one token at a time. Each bar is P(token | all the tokens before it). The probabilities are a toy example, not a real model.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var S = {
        mat: { toks: ["The", " cat", " sat", " on", " the", " mat"], p: [0.04, 0.008, 0.12, 0.55, 0.60, 0.49] },
        moon: { toks: ["The", " cat", " sat", " on", " the", " moon"], p: [0.04, 0.008, 0.12, 0.55, 0.60, 0.004] },
        scr: { toks: ["mat", " the", " on", " sat", " cat", " The"], p: [0.0004, 0.01, 0.002, 0.001, 0.003, 0.002] }
      };
      var key = "mat", shown = 6;
      var W = 820, H = 300, L0 = 190, colW = (W - L0 - 10) / 6;
      var svg = d3stage(F, W, H);
      var rows = [["token", 36], ["P(token | before)", 120], ["running product", 205], ["running log-prob (ln)", 240]];
      svg.selectAll("text.rl").data(rows).enter().append("text").attr("class", "rl")
        .attr("x", 8).attr("y", function (d) { return d[1]; }).attr("font-size", 13).attr("font-weight", 600).attr("fill", t.muted)
        .text(function (d) { return d[0]; });
      var BAR0 = 170, BARH = 100; // bar baseline and full height (probability 1)
      svg.append("line").attr("x1", L0).attr("x2", W - 10).attr("y1", BAR0).attr("y2", BAR0).attr("stroke", t.faint);
      svg.append("text").attr("x", L0 - 6).attr("y", BAR0 - BARH + 4).attr("text-anchor", "end").attr("font-size", 10).attr("fill", t.muted).text("1");
      svg.append("line").attr("x1", L0).attr("x2", W - 10).attr("y1", BAR0 - BARH).attr("y2", BAR0 - BARH).attr("stroke", t.grid).attr("stroke-dasharray", "3 3");
      var g = svg.append("g");
      var total = svg.append("text").attr("x", 8).attr("y", 285).attr("font-size", 14).attr("font-family", t.mono).attr("fill", t.fg);

      function draw() {
        var s = S[key], prod = 1, lp = 0;
        var data = s.toks.map(function (tok, i) {
          prod *= s.p[i]; lp += Math.log(s.p[i]);
          return { tok: tok, p: s.p[i], prod: prod, lp: lp, i: i, on: i < shown };
        });
        var cols = g.selectAll("g.col").data(data, function (d) { return d.i; });
        var ce = cols.enter().append("g").attr("class", "col");
        ce.append("rect").attr("class", "chip").attr("y", 18).attr("height", 28).attr("rx", 6);
        ce.append("text").attr("class", "tok").attr("y", 37).attr("text-anchor", "middle").attr("font-size", 14).attr("font-family", t.mono);
        ce.append("rect").attr("class", "bar").attr("rx", 3).attr("y", BAR0).attr("height", 0);
        ce.append("text").attr("class", "pv").attr("text-anchor", "middle").attr("font-size", 12.5).attr("font-family", t.mono);
        ce.append("text").attr("class", "prod").attr("y", 205).attr("text-anchor", "middle").attr("font-size", 12.5).attr("font-family", t.mono);
        ce.append("text").attr("class", "lp").attr("y", 240).attr("text-anchor", "middle").attr("font-size", 12.5).attr("font-family", t.mono);
        var all = ce.merge(cols);
        all.attr("transform", function (d) { return "translate(" + (L0 + d.i * colW) + ",0)"; });
        all.select("rect.chip").attr("x", 6).attr("width", colW - 12)
          .attr("fill", function (d) { return d.on ? F.alpha(t.series[d.i % 6], 0.18) : "none"; })
          .attr("stroke", function (d) { return d.on ? t.series[d.i % 6] : t.faint; });
        all.select("text.tok").attr("x", colW / 2).attr("fill", function (d) { return d.on ? t.fg : t.muted; })
          .text(function (d) { return d.tok.replace(/^ /, "␣"); });
        all.select("rect.bar").attr("x", colW / 2 - 16).attr("width", 32).attr("fill", function (d) { return t.series[d.i % 6]; })
          .transition().duration(400)
          .attr("y", function (d) { return d.on ? BAR0 - Math.max(1.5, d.p * BARH) : BAR0; })
          .attr("height", function (d) { return d.on ? Math.max(1.5, d.p * BARH) : 0; });
        all.select("text.pv").attr("x", colW / 2).attr("fill", t.fg)
          .attr("y", function (d) { return BAR0 - Math.max(1.5, d.p * BARH) - 6; })
          .text(function (d) { return d.on ? (d.i ? "× " : "") + d.p : ""; });
        all.select("text.prod").attr("x", colW / 2).attr("fill", t.fg).text(function (d) { return d.on ? sci(d.prod, 1) : ""; });
        all.select("text.lp").attr("x", colW / 2).attr("fill", t.c.purple).text(function (d) { return d.on ? F.fmt(d.lp, 2) : ""; });
        var last = data[shown - 1];
        total.text(shown < 6 ? "So far: P(first " + shown + " tokens) = " + sci(last.prod, 1) + "  ·  ln P = " + F.fmt(last.lp, 2)
          : "P(sentence) = " + s.p.join(" × ") + " = " + sci(last.prod, 1) + "  ·  ln P = " + F.fmt(last.lp, 2));
        var cmp = Object.keys(S).map(function (k2) {
          var l = sum(S[k2].p.map(Math.log));
          return "“" + S[k2].toks.join("").trim() + "”: ln P = " + F.fmt(l, 2);
        });
        out.set("Compare all three:   " + cmp.join("   ·   "));
      }
      var c = F.controls();
      F.select(c, "Sentence", [["mat", "The cat sat on the mat"], ["moon", "The cat sat on the moon"], ["scr", "mat the on sat cat The"]], key,
        function (v) { key = v; shown = 6; draw(); });
      var b = F.button(c, "Step through ▸", function () { shown = shown >= 6 ? 1 : shown + 1; draw(); });
      b.className = "primary";
      F.button(c, "Show all", function () { shown = 6; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("m6-bayes-grid", {
    title: "Bayes' rule, counted: 1,000 people take a test",
    libs: ["d3"],
    hint: "Each dot is a person. Move the sliders. The question is: if your test is positive, how likely is it that you are sick? Count the filled dots: red (sick and positive) among all filled dots (everyone who tested positive).",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 300, COLS = 50, ROWS = 20, CELL = 12.4, X0 = 10, Y0 = 34;
      var svg = d3stage(F, W, H);
      var prev = 0.01, sens = 0.9, fpr = 0.1;
      var LX = X0 + COLS * CELL + 18;
      var legend = svg.append("g");
      var head = svg.append("text").attr("x", X0).attr("y", 20).attr("font-size", 13).attr("font-weight", 600).attr("fill", t.fg);
      var dots = svg.append("g").selectAll("circle").data(d3.range(1000)).enter().append("circle")
        .attr("cx", function (i) { return X0 + Math.floor(i / ROWS) * CELL + CELL / 2; })
        .attr("cy", function (i) { return Y0 + (i % ROWS) * CELL + CELL / 2; })
        .attr("r", CELL * 0.36).attr("stroke-width", 1.4);
      var STY = {
        fn: { fill: "none", stroke: t.c.red, label: "sick, test negative (missed)" },
        tp: { fill: t.c.red, stroke: t.c.red, label: "sick, test positive" },
        fp: { fill: t.c.orange, stroke: t.c.orange, label: "healthy, test positive (false alarm)" },
        tn: { fill: t.faint, stroke: "none", label: "healthy, test negative" }
      };
      var ORDER = ["fn", "tp", "fp", "tn"];
      function draw() {
        var sick = Math.round(1000 * prev), tp = Math.round(sick * sens), fn = sick - tp;
        var fp = Math.round((1000 - sick) * fpr), tn = 1000 - sick - fp;
        var n = { fn: fn, tp: tp, fp: fp, tn: tn }, kind = [];
        ORDER.forEach(function (k) { for (var i = 0; i < n[k]; i++) kind.push(k); });
        dots.attr("fill", function (i) { return STY[kind[i]].fill; }).attr("stroke", function (i) { return STY[kind[i]].stroke; });
        head.text("1,000 people: " + sick + " sick, " + (1000 - sick) + " healthy");
        var items = legend.selectAll("g").data(ORDER);
        var ie = items.enter().append("g");
        ie.append("circle").attr("r", 5).attr("stroke-width", 1.4);
        ie.append("text").attr("class", "n").attr("font-size", 14).attr("font-weight", 700).attr("font-family", t.mono);
        ie.append("text").attr("class", "l").attr("font-size", 11);
        var ia = ie.merge(items).attr("transform", function (k, i) { return "translate(" + LX + "," + (46 + i * 46) + ")"; });
        ia.select("circle").attr("cx", 5).attr("cy", -4).attr("fill", function (k) { return STY[k].fill; }).attr("stroke", function (k) { return STY[k].stroke; });
        ia.select("text.n").attr("x", 16).attr("fill", t.fg).text(function (k) { return n[k]; });
        ia.select("text.l").attr("x", 0).attr("y", 16).attr("fill", t.muted).text(function (k) { return STY[k].label; })
          .call(function (s) { s.each(function () { var e = d3.select(this); if (e.text().length > 26) e.attr("font-size", 10); }); });
        var post = tp + fp ? tp / (tp + fp) : 0;
        out.set("Positive tests: " + tp + " sick + " + fp + " healthy = " + (tp + fp) + " people." +
          "\nP(sick | positive) = " + tp + " / " + (tp + fp) + " = " + pct(post, 1) +
          "      (Bayes: " + F.fmt(sens, 3) + " × " + F.fmt(prev, 3) + " / (" + F.fmt(sens, 3) + " × " + F.fmt(prev, 3) + " + " + F.fmt(fpr, 3) + " × " + F.fmt(1 - prev, 3) + ") = " +
          pct(sens * prev / (sens * prev + fpr * (1 - prev)), 1) + ")");
      }
      var c = F.controls();
      F.slider(c, "Sick (prevalence)", { min: 0.005, max: 0.3, step: 0.005, value: prev, format: function (v) { return pct(v, 1); } }, function (v) { prev = v; draw(); });
      F.slider(c, "Test catches the sick", { min: 0.5, max: 1, step: 0.01, value: sens, format: function (v) { return pct(v, 0); } }, function (v) { sens = v; draw(); });
      F.slider(c, "False-alarm rate", { min: 0, max: 0.3, step: 0.01, value: fpr, format: function (v) { return pct(v, 0); } }, function (v) { fpr = v; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("m6-softmax-temp", {
    title: "Softmax turns scores into probabilities; temperature sharpens or flattens them",
    libs: ["plotly"],
    hint: "Left: the model's raw scores (logits) for five candidate next tokens (toy numbers). Right: the probabilities softmax makes from them. Change the temperature, raise the score of “roof”, or add the same number to every logit.",
    render: function (F) {
      var t = F.t;
      var toks = ["mat", "floor", "sofa", "bed", "roof"], base = [3.2, 2.4, 1.9, 1.6, 1.0];
      var T = 1, roof = 1.0, shift = 0;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "290px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "290px";
      var out;
      function draw() {
        var z = base.slice(); z[4] = roof; z = z.map(function (v) { return v + shift; });
        var p = F.softmax(z, T);
        F.plot(left, [{ type: "bar", x: toks, y: z, marker: { color: t.c.blue }, text: z.map(function (v) { return F.fmt(v, 1); }),
          textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: logit %{y:.2f}<extra></extra>" }], {
          margin: { l: 46, r: 8, t: 22, b: 36 }, yaxis: { title: { text: "logit z (score)" }, range: [-2.5, 12.5] },
          title: { text: "logits z", font: { size: 12, color: t.muted }, x: 0.5, y: 0.98 }
        });
        F.plot(right, [{ type: "bar", x: toks, y: p, marker: { color: t.c.orange }, text: p.map(function (v) { return v.toFixed(3); }),
          textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: p = %{y:.3f}<extra></extra>" }], {
          margin: { l: 46, r: 8, t: 22, b: 36 }, yaxis: { title: { text: "probability" }, range: [0, 1.08] },
          title: { text: "p = softmax(z / T)", font: { size: 12, color: t.muted }, x: 0.5, y: 0.98 }
        });
        var e = z.map(function (v) { return Math.exp(v / T); }), se = sum(e);
        out.set("e^(z/T) = (" + e.map(function (v) { return sci(v, 2); }).join(", ") + ")    sum = " + sci(se, 2) +
          "\np = each one ÷ the sum = (" + p.map(function (v) { return v.toFixed(3); }).join(", ") + ")    sum = " + sum(p).toFixed(3));
      }
      var c = F.controls();
      F.slider(c, "Temperature T", { min: 0.1, max: 3, step: 0.05, value: T }, function (v) { T = v; draw(); });
      F.slider(c, "Logit of “roof”", { min: -2, max: 5, step: 0.1, value: roof, format: function (v) { return F.fmt(v, 1); } }, function (v) { roof = v; draw(); });
      F.toggle(c, "Add 5 to every logit", false, function (on) { shift = on ? 5 : 0; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m6-sampling", {
    title: "Sampling a token with one random number, and why frequencies settle down",
    libs: ["plotly"],
    hint: "Top: the probabilities laid end to end on a ruler from 0 to 1. A sample is a uniform random number u (the triangles mark the most recent ones); the segment it lands in is the token. Bottom: how often each token came up so far, against its true probability. Draw more samples and watch the bars line up.",
    render: function (F) {
      var t = F.t;
      // softmax([3.2, 2.4, 1.9, 1.6, 1.0]) rounded to 3 decimals (sums to exactly 1), as in the text.
      var toks = ["mat", "floor", "sofa", "bed", "roof"], p = [0.492, 0.221, 0.134, 0.099, 0.054];
      var cum = [], acc = 0; p.forEach(function (v) { cum.push(acc); acc += v; });
      var r = F.rng(3), counts = [0, 0, 0, 0, 0], recent = [], total = 0, last = null;
      function drawOne() {
        var u = r(), k = 0;
        while (k < p.length - 1 && u > cum[k] + p[k]) k++;
        counts[k]++; total++; recent.push(u); if (recent.length > 12) recent.shift(); last = { u: u, k: k };
      }
      for (var i = 0; i < 20; i++) drawOne();
      var stage = F.stage(400);
      var out;
      function draw() {
        var shapes = [], ann = [];
        toks.forEach(function (tok, i) {
          shapes.push({ type: "rect", xref: "x", yref: "y", x0: cum[i], x1: cum[i] + p[i], y0: 0, y1: 1, line: { color: t.bg, width: 2 },
            fillcolor: F.alpha(t.series[i], last && last.k === i ? 0.85 : 0.45) });
          ann.push({ xref: "x", yref: "y", x: cum[i] + p[i] / 2, y: 0.5, text: tok + "<br>" + p[i].toFixed(3), showarrow: false,
            font: { size: p[i] > 0.08 ? 11 : 9, color: t.fg } });
        });
        var freq = counts.map(function (n) { return total ? n / total : 0; });
        var tr = [
          { x: recent, y: recent.map(function () { return 1.35; }), xaxis: "x", yaxis: "y", mode: "markers", name: "recent draws of u",
            marker: { symbol: "triangle-down", size: recent.map(function (_, j) { return j === recent.length - 1 ? 14 : 8; }),
              color: recent.map(function (_, j) { return j === recent.length - 1 ? t.fg : F.alpha(t.fg, 0.35); }) }, hovertemplate: "u = %{x:.3f}<extra></extra>" },
          { type: "bar", x: toks, y: p, xaxis: "x2", yaxis: "y2", name: "true probability", marker: { color: "rgba(0,0,0,0)", line: { color: t.fg, width: 1.5 } },
            hovertemplate: "%{x}: true %{y:.3f}<extra></extra>" },
          { type: "bar", x: toks, y: freq, xaxis: "x2", yaxis: "y2", name: "observed share of samples", marker: { color: t.series.slice(0, 5) },
            hovertemplate: "%{x}: observed %{y:.3f}<extra></extra>" }
        ];
        F.plot(stage, tr, {
          margin: { l: 52, r: 10, t: 10, b: 40 }, showlegend: true, barmode: "group",
          legend: { orientation: "h", x: 0.5, xanchor: "center", y: 0.6, font: { size: 11 } },
          xaxis: { domain: [0, 1], anchor: "y", range: [0, 1], title: { text: "u, a uniform random number between 0 and 1", standoff: 4 }, dtick: 0.1, zeroline: false },
          yaxis: { domain: [0.72, 1], range: [-0.05, 1.7], visible: false, fixedrange: true },
          xaxis2: { domain: [0, 1], anchor: "y2" },
          yaxis2: { domain: [0, 0.5], range: [0, 0.75], title: { text: "share" } },
          shapes: shapes, annotations: ann
        });
        out.set("N = " + total.toLocaleString("en-US") + " samples drawn.   Last draw: u = " + last.u.toFixed(3) + " lands in the “" + toks[last.k] + "” segment (" +
          cum[last.k].toFixed(3) + " to " + (cum[last.k] + p[last.k]).toFixed(3) + ")." +
          "\nObserved shares: " + toks.map(function (tk, j) { return tk + " " + freq[j].toFixed(3); }).join(" · ") +
          "\nTrue probabilities: " + toks.map(function (tk, j) { return tk + " " + p[j].toFixed(3); }).join(" · "));
      }
      var c = F.controls();
      var b1 = F.button(c, "Draw 1", function () { drawOne(); draw(); }); b1.className = "primary";
      F.button(c, "Draw 100", function () { for (var j = 0; j < 100; j++) drawOne(); draw(); });
      F.button(c, "Draw 10,000", function () { for (var j = 0; j < 10000; j++) drawOne(); draw(); });
      F.button(c, "Reset", function () { counts = [0, 0, 0, 0, 0]; recent = []; total = 0; drawOne(); draw(); });
      out = F.readout();
      draw();
    }
  });

  /* =================================================================== M7 */

  Figs.define("m7-mean-spread", {
    title: "Two numbers summarize a pile of data: where it sits (mean) and how spread out it is (standard deviation)",
    libs: ["plotly"],
    hint: "Each dot is one value; equal values stack up. The red line is the mean (the balance point). The shaded band is one standard deviation on each side. Pick another data set, then tick “Standardize” to see every value replaced by its z-score (x − μ)/σ.",
    render: function (F) {
      var t = F.t;
      var SETS = {
        a: [2, 4, 4, 4, 5, 5, 7, 9],
        b: [-1, 1, 3, 4, 6, 7, 9, 11],
        c: [3.5, 4, 4.5, 4.5, 5, 5, 5, 5, 5.5, 5.5, 6, 6.5]
      };
      var key = "a", z = false;
      var stage = F.stage(260);
      var out;
      function draw() {
        var raw = SETS[key], n = raw.length;
        var mu0 = sum(raw) / n, sd0 = Math.sqrt(sum(raw.map(function (v) { return (v - mu0) * (v - mu0); })) / n);
        var xs = z ? raw.map(function (v) { return (v - mu0) / sd0; }) : raw.slice();
        var mu = sum(xs) / n, sd = Math.sqrt(sum(xs.map(function (v) { return (v - mu) * (v - mu); })) / n);
        var seen = {}, ys = xs.map(function (v) { var k = v.toFixed(3); seen[k] = (seen[k] || 0) + 1; return seen[k]; });
        var ymax = Math.max(5, Math.max.apply(null, ys) + 1.5);
        var dev = { x: [], y: [], mode: "lines", line: { color: F.alpha(t.c.red, 0.45), width: 1.5 }, hoverinfo: "skip" };
        xs.forEach(function (v, i) { dev.x.push(mu, v, null); dev.y.push(ys[i], ys[i], null); });
        var dots = { x: xs, y: ys, mode: "markers", marker: { size: 15, color: t.c.blue, line: { color: t.bg, width: 1.5 } },
          hovertemplate: "%{x:.2f}<extra></extra>" };
        F.plot(stage, [dev, dots], {
          margin: { l: 20, r: 12, t: 10, b: 44 },
          xaxis: { range: [-4, 12], dtick: 1, title: { text: z ? "z-score (x − μ)/σ" : "value x" }, zeroline: true },
          yaxis: { range: [0, ymax], visible: false },
          shapes: [
            { type: "rect", xref: "x", yref: "paper", x0: mu - sd, x1: mu + sd, y0: 0, y1: 1, fillcolor: F.alpha(t.c.blue, 0.1), line: { width: 0 } },
            { type: "line", xref: "x", yref: "paper", x0: mu, x1: mu, y0: 0, y1: 1, line: { color: t.c.red, width: 2.5 } }
          ],
          annotations: [
            { x: mu, y: 1, xref: "x", yref: "paper", text: "mean μ = " + F.fmt(mu, 2), showarrow: false, yanchor: "top", xanchor: "left", xshift: 4, font: { color: t.c.red, size: 12 } },
            { x: mu - sd, y: 0.78, xref: "x", yref: "paper", text: "μ − σ", showarrow: false, xanchor: "left", xshift: 3, font: { color: t.muted, size: 11 } },
            { x: mu + sd, y: 0.78, xref: "x", yref: "paper", text: "μ + σ", showarrow: false, xanchor: "right", xshift: -3, font: { color: t.muted, size: 11 } }
          ]
        });
        out.set("values: " + xs.map(function (v) { return F.fmt(v, 2); }).join(", ") +
          "\nmean μ = " + F.fmt(mu, 3) + "      variance σ² = average squared distance to μ = " + F.fmt(sd * sd, 3) + "      standard deviation σ = " + F.fmt(sd, 3));
      }
      var c = F.controls();
      F.select(c, "Data", [["a", "8 numbers from the text"], ["b", "same mean, more spread"], ["c", "12 numbers, tightly packed"]], key, function (v) { key = v; draw(); });
      F.toggle(c, "Standardize: z = (x − μ)/σ", false, function (on) { z = on; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m7-normal", {
    title: "The normal distribution: 68% within one σ, 95% within two",
    libs: ["plotly"],
    hint: "Move μ to slide the bell; change σ to make it wider or narrower. The shaded bands are μ ± 1σ, ± 2σ and ± 3σ, and the percentages are the areas (probabilities) inside each strip. The dashed curve is the standard normal (μ = 0, σ = 1) for comparison.",
    render: function (F) {
      var t = F.t;
      var mu = 0, s = 1;
      var stage = F.stage(320);
      var out;
      function band(a, b, col) {
        var xs = F.linspace(mu + a * s, mu + b * s, 60);
        return { x: [xs[0]].concat(xs, [xs[xs.length - 1]]), y: [0].concat(xs.map(function (x) { return normPdf(x, mu, s); }), [0]),
          mode: "lines", fill: "toself", fillcolor: col, line: { width: 0 }, hoverinfo: "skip" };
      }
      function draw() {
        var xs = F.linspace(-8, 8, 401), peak = normPdf(mu, mu, s);
        var tr = [
          band(-3, 3, F.alpha(t.c.blue, 0.12)), band(-2, 2, F.alpha(t.c.blue, 0.2)), band(-1, 1, F.alpha(t.c.blue, 0.32)),
          { x: xs, y: xs.map(function (x) { return normPdf(x, 0, 1); }), mode: "lines", line: { color: t.muted, width: 1.5, dash: "dash" }, hoverinfo: "skip",
            visible: Math.abs(mu) > 1e-9 || Math.abs(s - 1) > 1e-9 },
          { x: xs, y: xs.map(function (x) { return normPdf(x, mu, s); }), mode: "lines", line: { color: t.c.blue, width: 3 },
            hovertemplate: "x = %{x:.2f}<br>density %{y:.3f}<extra></extra>" }
        ];
        var lab = function (x, y, txt) { return { x: x, y: y, text: txt, showarrow: false, font: { size: 11, color: t.fg } }; };
        var ann = [lab(mu, peak * 0.38, "68.3%"),
          lab(mu - 1.5 * s, normPdf(mu + 1.5 * s, mu, s) * 0.4, "13.6%"), lab(mu + 1.5 * s, normPdf(mu + 1.5 * s, mu, s) * 0.4, "13.6%"),
          { x: mu - 2.5 * s, y: normPdf(mu + 2.5 * s, mu, s), ax: -18, ay: -26, text: "2.1%", showarrow: true, arrowcolor: t.muted, arrowwidth: 1, font: { size: 11, color: t.fg } },
          { x: mu + 2.5 * s, y: normPdf(mu + 2.5 * s, mu, s), ax: 18, ay: -26, text: "2.1%", showarrow: true, arrowcolor: t.muted, arrowwidth: 1, font: { size: 11, color: t.fg } }];
        [-2, -1, 0, 1, 2].forEach(function (k) {
          ann.push({ x: mu + k * s, y: 0, yanchor: "top", yshift: -22, text: k === 0 ? "μ" : (k > 0 ? "μ+" : "μ−") + (Math.abs(k) === 1 ? "σ" : "2σ"),
            showarrow: false, font: { size: 10, color: t.c.blue } });
        });
        F.plot(stage, tr, {
          margin: { l: 52, r: 10, t: 10, b: 70 },
          xaxis: { range: [-8, 8], dtick: 1, title: { text: "x", standoff: 26 } },
          yaxis: { range: [0, Math.max(0.45, peak * 1.12)], title: { text: "density p(x)" } },
          annotations: ann
        });
        out.set("μ = " + F.fmt(mu, 1) + ", σ = " + F.fmt(s, 1) + ":   68.3% of the area lies in [" + F.fmt(mu - s, 1) + ", " + F.fmt(mu + s, 1) +
          "],   95.4% in [" + F.fmt(mu - 2 * s, 1) + ", " + F.fmt(mu + 2 * s, 1) + "],   99.7% in [" + F.fmt(mu - 3 * s, 1) + ", " + F.fmt(mu + 3 * s, 1) + "]." +
          "\nPeak height 1/(σ√(2π)) = " + F.fmt(peak, 3) + (peak > 1 ? "  (above 1! A density is not a probability; only areas are)" : "") + ".   Total area: always 1.");
      }
      var c = F.controls();
      F.slider(c, "Mean μ", { min: -4, max: 4, step: 0.1, value: mu, format: function (v) { return F.fmt(v, 1); } }, function (v) { mu = v; draw(); });
      F.slider(c, "Std. deviation σ", { min: 0.3, max: 3, step: 0.1, value: s, format: function (v) { return F.fmt(v, 1); } }, function (v) { s = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m7-clt", {
    title: "Average n random numbers: the result is bell-shaped and its spread shrinks like 1/√n",
    libs: ["plotly"],
    hint: "Each bar chart shows 5,000 averages, each the average of n random numbers drawn from a lopsided (exponential) distribution with mean 1 and standard deviation 1. At n = 1 you see the lopsided shape itself. Increase n: the averages pile up around 1, the shape becomes a bell (orange: the normal curve the central limit theorem predicts), and the spread shrinks like 1/√n.",
    render: function (F) {
      var t = F.t;
      var NS = [1, 2, 4, 8, 16, 32, 64], ni = 0, seed = 21, M = 5000;
      var stage = F.stage(300);
      var out;
      function draw() {
        var n = NS[ni], r = F.rng(seed), means = [];
        for (var i = 0; i < M; i++) { var s = 0; for (var j = 0; j < n; j++) s += -Math.log(1 - r()); means.push(s / n); }
        var w = 0.05, nb = 80, hist = [];
        for (var k = 0; k < nb; k++) hist.push(0);
        means.forEach(function (m) { var b = Math.floor(m / w); if (b >= 0 && b < nb) hist[b]++; });
        var centers = hist.map(function (_, k) { return (k + 0.5) * w; }), dens = hist.map(function (h) { return h / (M * w); });
        var mu = sum(means) / M, sd = Math.sqrt(sum(means.map(function (m) { return (m - mu) * (m - mu); })) / M);
        var xs = F.linspace(0, 4, 300);
        F.plot(stage, [
          { type: "bar", x: centers, y: dens, width: w * 0.95, marker: { color: F.alpha(t.c.blue, 0.7) }, hovertemplate: "%{x:.2f}: %{y:.2f}<extra></extra>" },
          { x: xs, y: xs.map(function (x) { return normPdf(x, 1, 1 / Math.sqrt(n)); }), mode: "lines", line: { color: t.c.orange, width: 2.5 }, hoverinfo: "skip" }
        ], {
          margin: { l: 52, r: 10, t: 10, b: 44 }, bargap: 0,
          xaxis: { range: [0, 4], title: { text: "the average of n draws" } },
          yaxis: { title: { text: "density" }, rangemode: "tozero" },
          shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: t.c.red, width: 1.5, dash: "dot" } }]
        });
        out.set("n = " + n + ":   the " + M.toLocaleString("en-US") + " averages have mean " + mu.toFixed(3) + " and standard deviation " + sd.toFixed(3) +
          ".   Prediction: σ/√n = 1/√" + n + " = " + (1 / Math.sqrt(n)).toFixed(3) + ".");
      }
      var c = F.controls();
      F.slider(c, "n (draws per average)", { min: 0, max: NS.length - 1, step: 1, value: ni, format: function (v) { return String(NS[v]); } }, function (v) { ni = v; draw(); });
      F.button(c, "New random numbers", function () { seed++; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m7-mle-coin", {
    title: "Maximum likelihood: the θ that makes your coin flips most probable",
    libs: ["plotly"],
    hint: "You flipped a coin n times and saw k heads. Left: the likelihood L(θ) = θᵏ(1 − θ)ⁿ⁻ᵏ, the probability of exactly that sequence of flips if the coin's heads-probability were θ. Right: its logarithm. Both peak at the same place, θ = k/n (orange); the gray dot is a fair coin, θ = 0.5. Make n large: the likelihood becomes astronomically small, the log stays readable.",
    render: function (F) {
      var t = F.t;
      var n = 10, k = 7;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "290px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "290px";
      var ps = F.linspace(0.002, 0.998, 499);
      var out, ksl;
      function ll(p) { return (k ? k * Math.log(p) : 0) + (n - k ? (n - k) * Math.log(1 - p) : 0); }
      function draw() {
        var ph = k / n, phc = Math.min(0.998, Math.max(0.002, ph));
        var L = ps.map(function (p) { return Math.exp(ll(p)); }), LL = ps.map(ll);
        var vline = function (x, col, dash) { return { type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: col, width: 1.5, dash: dash } }; };
        var common = { margin: { l: 62, r: 10, t: 24, b: 44 }, xaxis: { range: [0, 1], title: { text: "θ (probability of heads)" }, dtick: 0.1 } };
        F.plot(left, [
          { x: ps, y: L, mode: "lines", line: { color: t.c.blue, width: 2.5 }, hovertemplate: "θ = %{x:.3f}<br>L = %{y:.3e}<extra></extra>" },
          { x: [phc], y: [Math.exp(ll(phc))], mode: "markers", marker: { size: 10, color: t.c.orange }, hoverinfo: "skip" },
          { x: [0.5], y: [Math.exp(ll(0.5))], mode: "markers", marker: { size: 8, color: t.muted }, hoverinfo: "skip" }
        ], Object.assign({}, common, {
          yaxis: { title: { text: "likelihood L(θ)" }, exponentformat: "power", rangemode: "tozero" },
          title: { text: "likelihood", font: { size: 12, color: t.muted }, x: 0.5, y: 0.99 },
          shapes: [vline(ph, t.c.orange, "dot")]
        }));
        var lo = Math.max(-5 * n * 0.7 - 5, Math.min.apply(null, LL));
        F.plot(right, [
          { x: ps, y: LL, mode: "lines", line: { color: t.c.purple, width: 2.5 }, hovertemplate: "θ = %{x:.3f}<br>ln L = %{y:.2f}<extra></extra>" },
          { x: [phc], y: [ll(phc)], mode: "markers", marker: { size: 10, color: t.c.orange }, hoverinfo: "skip" },
          { x: [0.5], y: [ll(0.5)], mode: "markers", marker: { size: 8, color: t.muted }, hoverinfo: "skip" }
        ], Object.assign({}, common, {
          yaxis: { title: { text: "log-likelihood ln L(θ)" }, range: [lo, Math.max(0, ll(phc)) + 0.5] },
          title: { text: "log-likelihood", font: { size: 12, color: t.muted }, x: 0.5, y: 0.99 },
          shapes: [vline(ph, t.c.orange, "dot")]
        }));
        out.set(k + " heads in " + n + " flips   →   maximum-likelihood guess θ = k/n = " + F.fmt(ph, 3) +
          "\nL(" + F.fmt(phc, 3) + ") = " + sci(Math.exp(ll(phc)), 2) + "   vs   L(0.5) = " + sci(Math.exp(ll(0.5)), 2) + " (gray dot)" +
          "\nln L(" + F.fmt(phc, 3) + ") = " + F.fmt(ll(phc), 2) + "   vs   ln L(0.5) = " + F.fmt(ll(0.5), 2));
      }
      var c = F.controls();
      F.slider(c, "Flips n", { min: 1, max: 200, step: 1, value: n, format: function (v) { return String(v); } }, function (v) {
        var frac = k / n; n = v; k = Math.round(frac * n); ksl.input.max = n; ksl.set(k); draw();
      });
      ksl = F.slider(c, "Heads k", { min: 0, max: n, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = Math.min(v, n); draw(); });
      out = F.readout();
      draw();
    }
  });

  /* =================================================================== M8 */

  Figs.define("m8-surprise", {
    title: "Surprise: the rarer the event, the more information it carries",
    libs: ["plotly"],
    hint: "Move the slider to pick a probability p. The curve is the surprise −log₂ p, in bits. One bit is the surprise of one fair coin flip; each extra bit means the event is half as likely.",
    render: function (F) {
      var t = F.t;
      var p = 0.25;
      var stage = F.stage(300);
      var xs = F.linspace(0.005, 1, 400);
      var ref = [[0.9, "a likely event"], [0.5, "a fair coin lands heads"], [1 / 6, "a die shows 6"], [1 / 64, "6 heads in a row"]];
      var out;
      function draw() {
        var s = -Math.log2(p);
        F.plot(stage, [
          { x: xs, y: xs.map(function (x) { return -Math.log2(x); }), mode: "lines", line: { color: t.c.purple, width: 2.5 }, hovertemplate: "p = %{x:.3f}<br>%{y:.2f} bits<extra></extra>" },
          { x: ref.map(function (r) { return r[0]; }), y: ref.map(function (r) { return -Math.log2(r[0]); }), mode: "markers+text",
            text: ref.map(function (r) { return r[1]; }), textposition: "middle right", textfont: { size: 11, color: t.muted },
            marker: { size: 7, color: t.muted }, hoverinfo: "skip" },
          { x: [p], y: [s], mode: "markers", marker: { size: 13, color: t.c.orange, line: { color: t.bg, width: 2 } }, hoverinfo: "skip" }
        ], {
          margin: { l: 56, r: 12, t: 10, b: 44 },
          xaxis: { range: [0, 1.02], title: { text: "probability p" }, dtick: 0.1 },
          yaxis: { range: [0, 8], title: { text: "surprise −log₂ p (bits)" } },
          shapes: [
            { type: "line", x0: p, x1: p, y0: 0, y1: s, line: { color: t.c.orange, width: 1.5, dash: "dot" } },
            { type: "line", x0: 0, x1: p, y0: s, y1: s, line: { color: t.c.orange, width: 1.5, dash: "dot" } }
          ]
        });
        out.set("p = " + F.fmt(p, 3) + "   →   surprise −log₂ p = " + F.fmt(s, 2) + " bits   (= −ln p = " + F.fmt(-Math.log(p), 2) + " nats)" +
          (p >= 0.999 ? "\nA certain event tells you nothing new: 0 bits." : "\nAs surprising as correctly calling " + F.fmt(s, 2) + " fair coin flips in a row."));
      }
      var c = F.controls();
      F.slider(c, "Probability p", { min: 0.01, max: 1, step: 0.01, value: p }, function (v) { p = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m8-entropy", {
    title: "Entropy is the average surprise: highest when every outcome is equally likely",
    libs: ["plotly"],
    hint: "Set the four sliders (relative weights; the bars rescale them so they sum to 1). Under each bar: its surprise −log₂ p. The lower bar shows the entropy H, the probability-weighted average of those surprises, against the maximum for four outcomes, log₂ 4 = 2 bits.",
    render: function (F) {
      var t = F.t;
      var wts = [4, 2, 1, 1], names = ["A", "B", "C", "D"];
      var top = F.stage(250), gauge = F.stage(84);
      var out;
      function draw() {
        var s = sum(wts), p = s > 0 ? wts.map(function (w) { return w / s; }) : [0.25, 0.25, 0.25, 0.25];
        var surp = p.map(function (q) { return q > 0 ? -Math.log2(q) : Infinity; });
        var H = sum(p.map(function (q, i) { return q > 0 ? q * surp[i] : 0; }));
        F.plot(top, [{ type: "bar", x: names, y: p, marker: { color: t.series.slice(0, 4) },
          text: p.map(function (q) { return q.toFixed(3); }), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: p = %{y:.3f}<extra></extra>" }], {
          margin: { l: 46, r: 8, t: 14, b: 40 },
          xaxis: { tickvals: names, ticktext: names.map(function (nm, i) { return nm + "<br><span style='font-size:10px'>" + (p[i] > 0 ? F.fmt(surp[i], 2) + (Math.abs(surp[i] - 1) < 1e-9 ? " bit" : " bits") : "never happens") + "</span>"; }) },
          yaxis: { range: [0, 1.1], title: { text: "probability p" } }
        });
        F.plot(gauge, [
          { type: "bar", orientation: "h", y: ["H"], x: [H], marker: { color: t.c.purple }, text: ["H = " + H.toFixed(3) + " bits"], textposition: "outside", cliponaxis: false, hoverinfo: "skip" }
        ], {
          margin: { l: 46, r: 8, t: 6, b: 34 },
          xaxis: { range: [0, 2.35], title: { text: "entropy (bits)", standoff: 2 }, dtick: 0.5 }, yaxis: { showticklabels: true },
          shapes: [{ type: "line", x0: 2, x1: 2, yref: "paper", y0: 0, y1: 1, line: { color: t.c.red, width: 2, dash: "dash" } }],
          annotations: [{ x: 2, y: 1, yref: "paper", text: "max = 2", showarrow: false, xanchor: "left", yanchor: "top", xshift: 4, font: { size: 11, color: t.c.red } }]
        });
        out.set("H = " + p.map(function (q, i) { return q > 0 ? F.fmt(q, 3) + "×" + F.fmt(surp[i], 2) : "0"; }).join(" + ") + " = " + H.toFixed(3) + " bits");
      }
      var c = F.controls();
      names.forEach(function (nm, i) {
        F.slider(c, nm, { min: 0, max: 10, step: 0.5, value: wts[i], format: function (v) { return F.fmt(v, 1); } }, function (v) { wts[i] = v; draw(); });
      });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m8-ce-kl", {
    title: "Cross-entropy = entropy + KL: the loss splits into “unavoidable” and “the model's fault”",
    libs: ["d3"],
    hint: "Gray outlines: the true distribution p of the next token (pick one in the menu). Orange bars: the model's prediction q. Drag the orange bars up or down (the others rescale so q still sums to 1). Right: the cross-entropy H(p,q) stacked as H(p) + KL(p‖q), in nats. Toy numbers.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var toks = ["mat", "floor", "sofa", "bed"];
      var PS = { onehot: [1, 0, 0, 0], soft: [0.5, 0.3, 0.15, 0.05], unif: [0.25, 0.25, 0.25, 0.25] };
      var pk = "onehot", p = PS[pk].slice(), q0 = [0.4, 0.3, 0.2, 0.1], q = q0.slice();
      var W = 820, H = 330, X0 = 60, X1 = 470, Y0 = 280, Y1 = 40;
      var svg = d3stage(F, W, H);
      var y = d3.scaleLinear().domain([0, 1]).range([Y0, Y1]);
      var colW = (X1 - X0) / 4;
      [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
        svg.append("line").attr("x1", X0).attr("x2", X1).attr("y1", y(v)).attr("y2", y(v)).attr("stroke", v ? t.grid : t.faint);
        svg.append("text").attr("x", X0 - 8).attr("y", y(v) + 4).attr("text-anchor", "end").attr("font-size", 11).attr("fill", t.muted).text(v);
      });
      svg.append("text").attr("x", 14).attr("y", (Y0 + Y1) / 2).attr("transform", "rotate(-90 14 " + (Y0 + Y1) / 2 + ")")
        .attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.muted).text("probability");
      var cols = svg.selectAll("g.c").data(toks).enter().append("g").attr("class", "c")
        .attr("transform", function (d, i) { return "translate(" + (X0 + i * colW) + ",0)"; });
      cols.append("text").attr("x", colW / 2).attr("y", Y0 + 20).attr("text-anchor", "middle").attr("font-size", 13).attr("font-family", t.mono).attr("fill", t.fg)
        .text(function (d) { return d; });
      var pBar = cols.append("rect").attr("x", colW / 2 - 34).attr("width", 30).attr("fill", "none").attr("stroke", t.fg).attr("stroke-width", 1.6).attr("stroke-dasharray", "4 2");
      var qBar = cols.append("rect").attr("x", colW / 2 + 2).attr("width", 32).attr("rx", 3).attr("fill", t.c.orange).style("cursor", "ns-resize");
      var qTxt = cols.append("text").attr("x", colW / 2 + 18).attr("text-anchor", "middle").attr("font-size", 11).attr("font-family", t.mono).attr("fill", t.c.orange);
      var hit = cols.append("rect").attr("x", colW / 2 - 2).attr("width", 40).attr("y", Y1 - 10).attr("height", Y0 - Y1 + 10)
        .attr("fill", "transparent").style("cursor", "ns-resize");
      svg.append("text").attr("x", X0).attr("y", 22).attr("font-size", 12).attr("fill", t.muted).text("dashed outline: truth p  ·  orange: model q (drag the bars)");

      // Right: stacked bar H(p) + KL = H(p,q)
      var RX = 610, RW = 70, ymax = 5;
      var ys = d3.scaleLinear().domain([0, ymax]).range([Y0, Y1]);
      [0, 1, 2, 3, 4, 5].forEach(function (v) {
        svg.append("line").attr("x1", RX - 10).attr("x2", RX + RW + 10).attr("y1", ys(v)).attr("y2", ys(v)).attr("stroke", v ? t.grid : t.faint);
        svg.append("text").attr("x", RX - 16).attr("y", ys(v) + 4).attr("text-anchor", "end").attr("font-size", 11).attr("fill", t.muted).text(v);
      });
      svg.append("text").attr("x", RX + RW / 2).attr("y", Y0 + 20).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.fg).text("nats");
      var hBar = svg.append("rect").attr("x", RX).attr("width", RW).attr("fill", F.alpha(t.c.blue, 0.65));
      var kBar = svg.append("rect").attr("x", RX).attr("width", RW).attr("fill", F.alpha(t.c.red, 0.75));
      var hLab = svg.append("text").attr("x", RX + RW + 14).attr("font-size", 12).attr("fill", t.c.blue);
      var kLab = svg.append("text").attr("x", RX + RW + 14).attr("font-size", 12).attr("fill", t.c.red);
      var tLab = svg.append("text").attr("x", RX + RW / 2).attr("text-anchor", "middle").attr("font-size", 13).attr("font-weight", 700).attr("fill", t.fg);

      var out;
      function stats() {
        var Hp = 0, CE = 0;
        p.forEach(function (pi, i) { if (pi > 0) { Hp -= pi * Math.log(pi); CE -= pi * Math.log(q[i]); } });
        return { H: Hp, CE: CE, KL: CE - Hp };
      }
      function draw() {
        pBar.attr("y", function (d, i) { return y(p[i]); }).attr("height", function (d, i) { return Y0 - y(p[i]); });
        qBar.attr("y", function (d, i) { return y(q[i]); }).attr("height", function (d, i) { return Y0 - y(q[i]); });
        qTxt.attr("y", function (d, i) { return y(q[i]) - 6; }).text(function (d, i) { return q[i].toFixed(2); });
        var s = stats(), hTop = Math.min(ymax, s.H), tTop = Math.min(ymax, s.CE);
        hBar.attr("y", ys(hTop)).attr("height", Y0 - ys(hTop));
        kBar.attr("y", ys(tTop)).attr("height", ys(hTop) - ys(tTop));
        hLab.attr("y", Math.min(Y0 - 4, (Y0 + ys(hTop)) / 2 + 4)).text("H(p) = " + s.H.toFixed(2));
        kLab.attr("y", Math.max(Y1 + 4, Math.min((ys(hTop) + ys(tTop)) / 2 + 4, ys(hTop) - 16))).text("KL(p‖q) = " + s.KL.toFixed(2));
        tLab.attr("y", ys(tTop) - 8).text("H(p,q) = " + s.CE.toFixed(2) + (s.CE > ymax ? " ↑" : ""));
        var txt = "H(p,q) = −Σ p·ln q = " + s.CE.toFixed(3) + " nats  =  H(p) " + s.H.toFixed(3) + "  +  KL(p‖q) " + s.KL.toFixed(3);
        if (pk === "onehot") txt += "\nWith a one-hot truth this is just −ln q(mat) = −ln " + q[0].toFixed(3) + " = " + (-Math.log(q[0])).toFixed(3) + ": the training loss for this token.";
        else txt += "\nH(p) is fixed by the data; only the KL part depends on the model. Make q equal to p to drive KL to 0.";
        out.set(txt);
      }
      hit.call(d3.drag().on("start drag", function (ev, d) {
        var i = toks.indexOf(d);
        var v = Math.max(0.01, Math.min(0.97, y.invert(ev.y)));
        var rest = 1 - q[i], scale = rest > 1e-9 ? (1 - v) / rest : 0;
        q = q.map(function (qj, j) { return j === i ? v : (rest > 1e-9 ? qj * scale : (1 - v) / 3); });
        q = q.map(function (qj) { return Math.max(qj, 1e-3); });
        var s = sum(q); q = q.map(function (qj) { return qj / s; });
        draw();
      }));
      var c = F.controls();
      F.select(c, "Truth p", [["onehot", "one-hot: the next token is “mat”"], ["soft", "soft: (0.5, 0.3, 0.15, 0.05)"], ["unif", "uniform"]], pk,
        function (v) { pk = v; p = PS[v].slice(); draw(); });
      F.button(c, "Set q = p", function () { q = p.map(function (v) { return Math.max(v, 1e-3); }); var s = sum(q); q = q.map(function (v) { return v / s; }); draw(); });
      F.button(c, "Reset q", function () { q = q0.slice(); draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m8-perplexity", {
    title: "Perplexity: how many equally likely choices the model is torn between",
    libs: ["plotly"],
    hint: "Left: a toy next-token distribution over 8 tokens; the temperature slider makes it sharper or flatter. Right: a fair die with the same entropy. Its number of sides, e^H, is the perplexity.",
    render: function (F) {
      var t = F.t;
      var toks = ["mat", "floor", "sofa", "bed", "roof", "rug", "chair", "moon"], z = [3.0, 2.2, 1.6, 1.0, 0.6, 0.2, -0.4, -1.0];
      var T = 1;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "270px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "270px";
      var out;
      function draw() {
        var p = F.softmax(z, T);
        var H = -sum(p.map(function (q) { return q > 0 ? q * Math.log(q) : 0; })), ppl = Math.exp(H);
        var k = Math.max(1, Math.round(ppl));
        F.plot(left, [{ type: "bar", x: toks, y: p, marker: { color: t.c.blue }, hovertemplate: "%{x}: %{y:.3f}<extra></extra>" }], {
          margin: { l: 46, r: 8, t: 26, b: 44 }, yaxis: { range: [0, 1], title: { text: "probability" } },
          title: { text: "the model's next-token distribution", font: { size: 12, color: t.muted }, x: 0.5, y: 0.98 }
        });
        var faces = []; for (var i = 1; i <= 8; i++) faces.push(String(i));
        F.plot(right, [{ type: "bar", x: faces, y: faces.map(function (_, i) { return i < k ? 1 / ppl : 0; }), marker: { color: t.c.orange }, hoverinfo: "skip" }], {
          margin: { l: 46, r: 8, t: 26, b: 44 }, yaxis: { range: [0, 1], title: { text: "probability" } },
          xaxis: { title: { text: "side of the die" } },
          title: { text: "fair die with e^H ≈ " + F.fmt(ppl, 1) + " sides", font: { size: 12, color: t.muted }, x: 0.5, y: 0.98 }
        });
        out.set("entropy H = " + H.toFixed(3) + " nats   →   perplexity e^H = " + ppl.toFixed(2) +
          ":  the model is as unsure as a fair die with " + F.fmt(ppl, 1) + " sides (drawn with " + k + ").   Most possible here: 8 (uniform over all 8 tokens).");
      }
      var c = F.controls();
      F.slider(c, "Temperature", { min: 0.1, max: 5, step: 0.05, value: T }, function (v) { T = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("m8-grad-step", {
    title: "The gradient of the loss on the logits is p − y: push the correct token up, the others down",
    libs: ["plotly"],
    hint: "Three logits start at z = (2, 1, 0). Left: the model's probabilities p = softmax(z) against the one-hot target y (outline). Right: the gradient p − y on each logit. Press “Gradient step” to apply z ← z − η(p − y) and watch the loss fall and the gradient shrink. Pick another correct token to watch a wrong guess get corrected.",
    render: function (F) {
      var t = F.t;
      var Z0 = [2, 1, 0], z = Z0.slice(), target = 0, eta = 1, steps = 0;
      var names = ["token 1", "token 2", "token 3"];
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "290px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "290px";
      var out;
      function vec(a, d) { return "(" + a.map(function (v) { return F.fmt(v, d == null ? 3 : d); }).join(", ") + ")"; }
      function draw() {
        var p = F.softmax(z);
        var y = names.map(function (_, i) { return i === target ? 1 : 0; });
        var g = p.map(function (v, i) { return v - y[i]; });
        var loss = -Math.log(p[target]);
        var lab = names.map(function (n, i) { return n + (i === target ? " ✓" : ""); });
        F.plot(left, [
          { type: "bar", x: lab, y: y, name: "target y", width: 0.62, marker: { color: "rgba(0,0,0,0)", line: { color: t.fg, width: 1.6 } }, hoverinfo: "skip" },
          { type: "bar", x: lab, y: p, name: "prediction p", width: 0.62, marker: { color: F.alpha(t.c.blue, 0.85) },
            text: p.map(function (v) { return v.toFixed(3); }), textposition: "outside", cliponaxis: false,
            hovertemplate: "%{x}: p = %{y:.3f}<extra></extra>" }
        ], {
          barmode: "overlay", showlegend: true, margin: { l: 48, r: 8, t: 40, b: 36 },
          legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.16, font: { size: 11 } },
          yaxis: { range: [0, 1.15], title: { text: "probability" } }
        });
        F.plot(right, [
          { type: "bar", x: lab, y: g, width: 0.62, marker: { color: g.map(function (v) { return v < 0 ? t.c.green : t.c.red; }) },
            text: g.map(function (v) { return (v > 0 ? "+" : "") + v.toFixed(3); }), textposition: "outside", cliponaxis: false,
            hovertemplate: "%{x}: p − y = %{y:.3f}<extra></extra>" }
        ], {
          margin: { l: 48, r: 8, t: 40, b: 36 },
          title: { text: "gradient p − y  (green: logit goes up · red: goes down)", font: { size: 12, color: t.muted }, x: 0.5, y: 0.97 },
          yaxis: { range: [-1.15, 1.15], title: { text: "∂loss/∂z" }, zeroline: true, zerolinecolor: t.axis }
        });
        out.set("step " + steps + "   logits z = " + vec(z, 2) + "   p = softmax(z) = " + vec(p) +
          "\nloss = −ln p(correct) = −ln " + p[target].toFixed(3) + " = " + loss.toFixed(3) +
          "      gradient p − y = " + vec(g) + "  (sums to 0)" +
          "\nnext step: z ← z − " + F.fmt(eta, 1) + " × (p − y)");
      }
      var c = F.controls();
      var b = F.button(c, "Gradient step ▸", function () {
        var p = F.softmax(z);
        z = z.map(function (v, i) { return v - eta * (p[i] - (i === target ? 1 : 0)); });
        steps++; draw();
      });
      b.className = "primary";
      F.select(c, "Correct token", [["0", "token 1"], ["1", "token 2"], ["2", "token 3"]], "0", function (v) { target = +v; z = Z0.slice(); steps = 0; draw(); });
      F.slider(c, "Learning rate η", { min: 0.1, max: 3, step: 0.1, value: eta, format: function (v) { return F.fmt(v, 1); } }, function (v) { eta = v; draw(); });
      F.button(c, "Reset", function () { z = Z0.slice(); steps = 0; draw(); });
      out = F.readout();
      draw();
    }
  });
})();
