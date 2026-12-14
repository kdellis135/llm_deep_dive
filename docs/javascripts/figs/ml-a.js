/* Figures for ML Fundamentals ML1–ML4. See AUTHORING.md §5.
 *
 *   ML1  ml1-training-loop   Plotly    predict → loss → gradient → update, on five taxi trips
 *        ml1-kinds           Plotly    regression, classification and clustering side by side
 *        ml1-next-token      D3        one sentence becomes many (context → next token) examples
 *   ML2  ml2-residuals       JSXGraph  drag a line; the squared errors are drawn as squares
 *        ml2-gd-contour      Plotly    gradient descent on the (w, b) loss surface; feature scaling
 *        ml2-poly            Plotly    polynomial features: curves from a linear model
 *   ML3  ml3-logreg-2d       Plotly    logistic regression in 2-D: probability shading, moving boundary
 *        ml3-bce             Plotly    binary cross-entropy vs predicted probability
 *        ml3-xor             Plotly    XOR: no line works, one extra feature does
 *        ml3-softmax         Plotly    softmax regression with three classes
 *   ML4  ml4-complexity      Plotly    polynomial degree: training vs validation error
 *        ml4-bias-variance   Plotly    20 training sets, 20 fits: bias² and variance
 *        ml4-kfold           D3        5-fold cross-validation, fold by fold
 *        ml4-regularization  Plotly    L2 and L1 penalties: the fit and the weights
 *
 * All data are toy data, generated from fixed seeds (scripts in the lesson's notes)
 * so the pictures match the numbers in the text. */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ============================================================ helpers */
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function sum(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; }
  function mean(a) { return a.length ? sum(a) / a.length : 0; }
  function mse(a, b) { var s = 0; for (var i = 0; i < a.length; i++) { var d = a[i] - b[i]; s += d * d; } return s / a.length; }
  function col(rows, j) { return rows.map(function (r) { return r[j]; }); }
  function range(n) { var o = []; for (var i = 0; i < n; i++) o.push(i); return o; }
  function nf(v, d) { return v.toFixed(d).replace("-", "−"); }   // fixed decimals, true minus sign
  function sgn(v, d) { return (v < 0 ? "− " : "+ ") + Math.abs(v).toFixed(d); }

  /* A row of n Plotly/JSXGraph stages that wraps on narrow screens. grow = relative widths. */
  function panels(F, h, grow, basis) {
    var row = F.el("div", "fig-row", null, F.body);
    return grow.map(function (g) {
      var s = F.el("div", "fig-stage", null, row);
      s.style.height = h + "px"; s.style.flex = g + " 1 " + (basis || "15rem");
      return s;
    });
  }
  /* A D3 stage with a fixed aspect ratio (it scales with the page width). */
  function d3stage(F, W, H) {
    var stage = F.stage(H);
    stage.style.height = "auto";
    stage.style.aspectRatio = W + " / " + H;
    return F.svg(stage, W, H);
  }

  /* Least squares by Householder QR: returns w minimizing ‖A w − y‖². A is an array of rows. */
  function lstsq(A, y) {
    var m = A.length, n = A[0].length, R = A.map(function (r) { return r.slice(); }), q = y.slice(), j, i, k;
    for (j = 0; j < n; j++) {
      var nrm = 0;
      for (i = j; i < m; i++) nrm += R[i][j] * R[i][j];
      nrm = Math.sqrt(nrm);
      if (nrm < 1e-300) continue;
      var alpha = R[j][j] > 0 ? -nrm : nrm, v = [];
      for (i = j; i < m; i++) v.push(R[i][j]);
      v[0] -= alpha;
      var vv = 0; for (i = 0; i < v.length; i++) vv += v[i] * v[i];
      if (vv < 1e-300) continue;
      for (k = j; k < n; k++) {
        var s = 0; for (i = j; i < m; i++) s += v[i - j] * R[i][k];
        s = 2 * s / vv; for (i = j; i < m; i++) R[i][k] -= s * v[i - j];
      }
      var s2 = 0; for (i = j; i < m; i++) s2 += v[i - j] * q[i];
      s2 = 2 * s2 / vv; for (i = j; i < m; i++) q[i] -= s2 * v[i - j];
    }
    var w = new Array(n).fill(0);
    for (j = n - 1; j >= 0; j--) {
      var acc = q[j];
      for (k = j + 1; k < n; k++) acc -= R[j][k] * w[k];
      w[j] = Math.abs(R[j][j]) < 1e-12 ? 0 : acc / R[j][j];
    }
    return w;
  }
  /* Polynomial features of u = 2x − 1 (x in [0, 1] → u in [−1, 1]): [1, u, u², …, u^d]. */
  function polyRow(x, d) { var u = 2 * x - 1, r = [1]; for (var j = 1; j <= d; j++) r.push(r[j - 1] * u); return r; }
  function polyEval(w, x) { var u = 2 * x - 1, s = 0, p = 1; for (var j = 0; j < w.length; j++) { s += w[j] * p; p *= u; } return s; }
  function polyFit(xs, ys, d, lam) {
    var A = xs.map(function (x) { return polyRow(x, d); }), y = ys.slice();
    if (lam > 0) {   // loss = MSE + lam·Σ_{j≥1} w_j²  →  append rows √(lam·n)·e_j
      var c = Math.sqrt(lam * xs.length);
      for (var j = 1; j <= d; j++) { var r = new Array(d + 1).fill(0); r[j] = c; A.push(r); y.push(0); }
    }
    return lstsq(A, y);
  }

  /* Shared toy data ------------------------------------------------------------------ */
  // ML1: five past taxi trips (km, fare). Least squares: fare = 1.956·km + 3.167.
  var TAXI_X = [1, 2, 4, 5, 7], TAXI_Y = [5.5, 6.5, 11.5, 12.5, 17.0];
  // ML3: hours studied (x₁), hours slept (x₂) → passed (1) or not (0). 20 + 20 students.
  var STUDY0 = [[3.1, 2.0], [0.1, 2.5], [2.5, 3.0], [4.9, 2.0], [0.6, 3.6], [3.4, 2.5], [1.8, 2.5], [4.7, 4.0], [2.0, 3.3], [1.8, 0.8], [4.8, 2.7], [4.3, 1.3], [2.2, 2.9], [0.1, 3.3], [0.4, 0.9], [3.2, 4.0], [3.2, 5.1], [0.7, 3.2], [4.3, 1.2], [3.3, 2.5]];
  var STUDY1 = [[5.8, 5.6], [6.1, 3.6], [6.2, 4.7], [4.5, 5.8], [4.8, 5.0], [6.4, 5.0], [9.4, 7.5], [5.8, 7.1], [5.4, 6.0], [6.3, 3.2], [7.7, 5.4], [5.6, 3.8], [2.1, 4.3], [4.7, 5.0], [4.5, 5.7], [4.0, 6.6], [3.6, 2.1], [4.1, 6.2], [8.7, 4.4], [6.4, 5.2]];
  var STUDY_W = [1.0384, 1.2155], STUDY_B = -8.8909;   // the trained logistic regression (ML3.5)
  // ML3: three classes in the plane (and, without labels, the clusters of ML1).
  var THREE = [[2.9, 8.7, 0], [0.5, 8.9, 0], [2.4, 6.1, 0], [1.6, 5.8, 0], [2.3, 7.9, 0], [3.1, 7.7, 0], [0.6, 5.3, 0], [4.2, 8.1, 0], [4.9, 8.3, 0], [1.4, 8.4, 0], [3.2, 7.2, 0], [1.6, 7.0, 0], [2.3, 8.0, 0], [2.6, 8.7, 0], [1.6, 7.5, 0],
    [7.7, 5.5, 1], [5.9, 7.6, 1], [7.8, 6.3, 1], [7.6, 5.8, 1], [7.5, 5.8, 1], [7.4, 7.6, 1], [6.8, 7.4, 1], [6.1, 6.2, 1], [5.7, 6.4, 1], [7.3, 6.3, 1], [6.9, 8.0, 1], [8.8, 5.2, 1], [8.5, 4.6, 1], [6.4, 6.3, 1], [7.3, 5.3, 1],
    [4.2, 2.4, 2], [4.2, 1.6, 2], [5.7, 3.3, 2], [4.9, 2.3, 2], [5.0, 1.8, 2], [4.4, 1.2, 2], [5.7, 2.2, 2], [4.8, 2.5, 2], [5.6, 3.9, 2], [4.7, 1.9, 2], [5.2, 1.4, 2], [6.4, 3.3, 2], [5.8, 2.2, 2], [5.8, 3.5, 2], [5.5, 2.0, 2]];

  /* =================================================================== ML1 */

  Figs.define("ml1-training-loop", {
    title: "The training loop: predict, measure the loss, compute the gradient, update",
    libs: ["plotly"],
    hint: "Press “One step” to run the loop once, or “Play” to run it 500 times. Left: five past taxi trips (toy data), the model's current line, and its errors in red. Right: the loss after each step (log scale). Then try the other learning rates.",
    render: function (F) {
      var t = F.t;
      var X = TAXI_X, Y = TAXI_Y, N = X.length, MAXS = 500;
      var lr = 0.02, w, b, k, hist, diverged;
      function state() {
        var L = 0, gw = 0, gb = 0, yh = [];
        for (var i = 0; i < N; i++) { var p = w * X[i] + b, e = p - Y[i]; yh.push(p); L += e * e; gw += 2 * e * X[i]; gb += 2 * e; }
        return { L: L / N, gw: gw / N, gb: gb / N, yh: yh };
      }
      function reset() { w = 0; b = 0; k = 0; diverged = false; hist = [state().L]; }
      function step() {
        if (k >= MAXS || diverged) return false;
        var s = state();
        w -= lr * s.gw; b -= lr * s.gb; k++;
        var L = state().L;
        hist.push(L);
        if (!isFinite(L) || L > 1e5) { diverged = true; return false; }
        return true;
      }
      var st = panels(F, 300, [1.25, 1]);
      var out;
      function draw() {
        var s = state(), rx = [], ry = [];
        for (var i = 0; i < N; i++) { rx.push(X[i], X[i], null); ry.push(Y[i], s.yh[i], null); }
        F.plot(st[0], [
          { x: rx, y: ry, mode: "lines", line: { color: t.c.red, width: 2 }, hoverinfo: "skip", name: "errors" },
          { x: [0, 8], y: [b, 8 * w + b], mode: "lines", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip", name: "model" },
          { x: X, y: Y, mode: "markers", marker: { color: t.c.blue, size: 10 }, name: "trips",
            hovertemplate: "%{x} km → fare %{y}<extra></extra>" }
        ], {
          margin: { l: 50, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "trip length x (km)" }, range: [0, 8], dtick: 1 },
          yaxis: { title: { text: "fare y ($)" }, range: [0, 21] },
          annotations: [{ x: 0.2, y: 20.2, xanchor: "left", showarrow: false, font: { color: t.c.orange, size: 12 },
            text: "ŷ = " + nf(w, 3) + "·x " + sgn(b, 3) }]
        });
        F.plot(st[1], [
          { x: range(hist.length), y: hist, mode: "lines", line: { color: t.c.purple, width: 2 }, hovertemplate: "step %{x}<br>loss %{y:.4f}<extra></extra>" },
          { x: [k], y: [hist[hist.length - 1]], mode: "markers", marker: { color: t.c.purple, size: 9 }, hoverinfo: "skip" }
        ], {
          margin: { l: 56, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "step" }, range: [0, MAXS] },
          yaxis: { title: { text: "loss (mean squared error)" }, type: "log", range: [-1, 3.6], dtick: 1 }
        });
        var msg = "step " + k + "   (learning rate η = " + lr + ")\n" +
          "1 predict    ŷ = w·x + b = [" + s.yh.map(function (v) { return nf(v, 2); }).join(", ") + "]\n" +
          "2 loss       L = mean((ŷ − y)²) = " + F.fmt(s.L, 4) + "\n" +
          "3 gradient   ∂L/∂w = 2·mean((ŷ − y)·x) = " + F.fmt(s.gw, 3) + "    ∂L/∂b = 2·mean(ŷ − y) = " + F.fmt(s.gb, 3) + "\n" +
          "4 update     w ← w − η·∂L/∂w = " + F.fmt(w - lr * s.gw, 3) + "    b ← b − η·∂L/∂b = " + F.fmt(b - lr * s.gb, 3);
        if (diverged) msg = "step " + k + ": the loss exploded (" + F.fmt(s.L, 0) + "). The learning rate is too large: every step overshoots. Press Reset.";
        else if (k >= MAXS) msg += "\nAfter " + MAXS + " steps the line has settled. The best possible loss is 0.1912 (w = 1.956, b = 3.167).";
        out.set(msg);
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt;
        var wait = k < 15 ? 0.22 : 0.03;
        if (acc < wait) return true;
        acc = 0;
        var per = k < 15 ? 1 : k < 60 ? 1 : 4, ok = true;
        for (var i = 0; i < per && ok; i++) ok = step();
        draw();
        if (!ok) { playBtn.textContent = "Play ▸"; }
        return ok;
      });
      var c = F.controls();
      var one = F.button(c, "One step", function () { anim.stop(); playBtn.textContent = "Play ▸"; step(); draw(); });
      one.className = "primary";
      var playBtn = F.button(c, "Play ▸", function () {
        if (anim.running) { anim.stop(); playBtn.textContent = "Play ▸"; return; }
        if (k >= MAXS || diverged) { reset(); }
        playBtn.textContent = "Pause ❚❚"; anim.start();
      });
      F.button(c, "Reset", function () { anim.stop(); playBtn.textContent = "Play ▸"; reset(); draw(); });
      F.select(c, "Learning rate η", [["0.005", "0.005 (too small)"], ["0.02", "0.02 (good)"], ["0.045", "0.045 (zig-zags)"], ["0.052", "0.052 (too large)"]], "0.02",
        function (v) { lr = parseFloat(v); anim.stop(); playBtn.textContent = "Play ▸"; reset(); draw(); });
      out = F.readout();
      reset(); draw();
    }
  });

  Figs.define("ml1-kinds", {
    title: "What the data gives you decides the kind of learning",
    libs: ["plotly"],
    hint: "Untick the box to see only the data each method starts from; tick it to see what each one learns. All three datasets are toy data.",
    render: function (F) {
      var t = F.t;
      var st = panels(F, 270, [1, 1, 1], "11rem");
      // k-means (Lloyd's algorithm) on the unlabeled points, farthest-point initialization.
      var P = THREE.map(function (r) { return [r[0], r[1]]; });
      function d2(a, b) { return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]); }
      var C = [P[0].slice()];
      while (C.length < 3) {
        var best = 0, bi = 0;
        P.forEach(function (p, i) { var m = Math.min.apply(null, C.map(function (c) { return d2(p, c); })); if (m > best) { best = m; bi = i; } });
        C.push(P[bi].slice());
      }
      var lab = [];
      for (var it = 0; it < 20; it++) {
        lab = P.map(function (p) { var dd = C.map(function (c) { return d2(p, c); }); return dd.indexOf(Math.min.apply(null, dd)); });
        C = C.map(function (c, j) {
          var m = P.filter(function (p, i) { return lab[i] === j; });
          return m.length ? [mean(col(m, 0)), mean(col(m, 1))] : c;
        });
      }
      var clusterColor = [t.c.teal, t.c.purple, t.c.yellow];
      function head(txt, sub) {
        return [{ xref: "paper", yref: "paper", x: 0, y: 1.0, yanchor: "bottom", xanchor: "left", showarrow: false, align: "left",
          text: "<b>" + txt + "</b><br><span style='font-size:11px'>" + sub + "</span>", font: { size: 12.5, color: t.fg } }];
      }
      var lay = { margin: { l: 40, r: 8, t: 46, b: 40 } };
      function draw(learned) {
        // 1 · Regression: labels are numbers.
        var tr1 = [{ x: TAXI_X, y: TAXI_Y, mode: "markers", marker: { color: t.c.blue, size: 9 }, hovertemplate: "%{x} km → $%{y}<extra></extra>" }];
        if (learned) tr1.push({ x: [0, 8], y: [3.167, 3.167 + 8 * 1.956], mode: "lines", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip" });
        F.plot(st[0], tr1, Object.assign({}, lay, {
          xaxis: { title: { text: "km" }, range: [0, 8] }, yaxis: { title: { text: "fare ($)" }, range: [0, 20] },
          annotations: head("Supervised · regression", learned ? "learns a line: fare ≈ 1.96·km + 3.17" : "each trip comes with a number (the fare)")
        }));
        // 2 · Classification: labels are categories.
        var tr2 = [
          { x: col(STUDY0, 0), y: col(STUDY0, 1), mode: "markers", marker: { color: t.c.red, size: 8, symbol: "x" }, name: "failed", hovertemplate: "failed<extra></extra>" },
          { x: col(STUDY1, 0), y: col(STUDY1, 1), mode: "markers", marker: { color: t.c.green, size: 8 }, name: "passed", hovertemplate: "passed<extra></extra>" }
        ];
        if (learned) {
          var xa = [0, 10], ya = xa.map(function (x) { return (-STUDY_B - STUDY_W[0] * x) / STUDY_W[1]; });
          tr2.push({ x: xa, y: ya, mode: "lines", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip" });
        }
        F.plot(st[1], tr2, Object.assign({}, lay, {
          xaxis: { title: { text: "hours studied" }, range: [0, 10] }, yaxis: { title: { text: "hours slept" }, range: [0, 8.5] },
          annotations: head("Supervised · classification", learned ? "learns a boundary between the classes" : "each student comes with a category")
        }));
        // 3 · Clustering: no labels at all.
        var tr3 = [{ x: col(P, 0), y: col(P, 1), mode: "markers", hoverinfo: "skip",
          marker: { size: 8, color: learned ? lab.map(function (j) { return clusterColor[j]; }) : t.c.gray } }];
        if (learned) tr3.push({ x: col(C, 0), y: col(C, 1), mode: "markers", hoverinfo: "skip",
          marker: { size: 16, symbol: "x-thin", line: { width: 3, color: t.fg } } });
        F.plot(st[2], tr3, Object.assign({}, lay, {
          xaxis: { title: { text: "feature 1" }, range: [0, 10] }, yaxis: { title: { text: "feature 2" }, range: [0, 10] },
          annotations: head("Unsupervised · clustering", learned ? "finds 3 groups (× = group centers)" : "no labels: just points")
        }));
      }
      var c = F.controls();
      F.toggle(c, "Show what each method learns", true, draw);
      draw(true);
    }
  });

  Figs.define("ml1-next-token", {
    title: "Self-supervised learning: one sentence, many labeled examples",
    libs: ["d3"],
    hint: "Each row is one training example: the model sees the blue tokens and must predict the orange one. The gray tokens are hidden from it. Pick another text. (Real tokenizers split text into pieces of words, see Ch. 10; whole words keep the picture simple.)",
    render: function (F) {
      var t = F.t;
      var TEXTS = {
        cat: ["The", "cat", "sat", "on", "the", "mat", "."],
        paris: ["Paris", "is", "the", "capital", "of", "France", "."],
        math: ["2", "+", "2", "=", "4"],
        code: ["for", "i", "in", "range", "(", "10", ")", ":"]
      };
      var W = 820, H = 300;
      var svg = d3stage(F, W, H);
      var g = svg.append("g");
      var out;
      function draw(key) {
        var toks = TEXTS[key], n = toks.length;
        g.selectAll("*").remove();
        var widths = toks.map(function (s) { return Math.max(30, s.length * 9 + 16); });
        var xs = [], x = 130;
        widths.forEach(function (w) { xs.push(x); x += w + 6; });
        var rowH = 38;
        g.append("text").attr("x", 8).attr("y", 18).attr("font-size", 12).attr("font-weight", 650).attr("fill", t.muted).text("example");
        g.append("text").attr("x", 130).attr("y", 18).attr("font-size", 12).attr("font-weight", 650).attr("fill", t.muted)
          .text("what the model sees (blue) → what it must predict (orange)");
        for (var r = 1; r < n; r++) {
          var y = 30 + (r - 1) * rowH;
          g.append("text").attr("x", 8).attr("y", y + rowH / 2 + 4).attr("font-size", 12).attr("fill", t.muted)
            .attr("font-family", t.mono).text("#" + r);
          for (var i = 0; i < n; i++) {
            var kind = i < r ? "ctx" : i === r ? "tgt" : "hid";
            var colr = kind === "ctx" ? t.c.blue : kind === "tgt" ? t.c.orange : t.c.gray;
            g.append("rect").attr("x", xs[i]).attr("y", y + 4).attr("width", widths[i]).attr("height", rowH - 10).attr("rx", 6)
              .attr("fill", kind === "hid" ? "none" : F.alpha(colr, kind === "tgt" ? 0.3 : 0.16))
              .attr("stroke", kind === "hid" ? t.faint : colr).attr("stroke-dasharray", kind === "hid" ? "3,3" : null);
            g.append("text").attr("x", xs[i] + widths[i] / 2).attr("y", y + rowH / 2 + 4).attr("text-anchor", "middle")
              .attr("font-size", 13).attr("font-family", t.mono).attr("fill", kind === "hid" ? t.faint : t.fg)
              .attr("font-weight", kind === "tgt" ? 700 : 400).text(toks[i]);
          }
        }
        out.set("\"" + toks.join(" ") + "\": " + n + " tokens → " + (n - 1) + " training examples, labeled by the text itself.\n" +
          "GPT-3 was trained on about 300 billion tokens: about 300 billion examples like these, with no human labeling.");
      }
      var c = F.controls();
      F.select(c, "Text", [["cat", "The cat sat on the mat."], ["paris", "Paris is the capital of France."], ["math", "2 + 2 = 4"], ["code", "for i in range(10):"]], "cat", draw);
      out = F.readout();
      draw("cat");
    }
  });

  /* =================================================================== ML2 */
  // Eight houses: size (1,000 sq ft) and price ($100k). Least squares: price = 1.464·size + 0.714.
  var HOUSE_X = [0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4], HOUSE_Y = [1.5, 2.0, 2.1, 2.6, 2.8, 3.5, 3.6, 4.3];
  function fitLine(xs, ys) {
    var n = xs.length, mx = mean(xs), my = mean(ys), sxy = 0, sxx = 0;
    for (var i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) * (xs[i] - mx); }
    var w = sxx < 1e-12 ? 0 : sxy / sxx;
    return { w: w, b: my - w * mx };
  }

  Figs.define("ml2-residuals", {
    title: "The loss is the average area of the red squares",
    libs: ["jsxgraph"],
    hint: "Drag the two orange handles to move the line. Each red square has side = the error of one house, so its area is the squared error; the loss (MSE) is their average area. Then add an outlier and watch the best line tilt toward it. (Toy data.)",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      var b = F.board(stage, { boundingbox: [-0.32, 5.4, 2.95, -0.55], keepaspectratio: false,
        defaultAxes: { x: { ticks: { ticksDistance: 0.5, minorTicks: 0 } }, y: { ticks: { ticksDistance: 1, minorTicks: 0 } } } });
      b.create("text", [2.9, 0.22, "size (1,000 sq ft)"], { anchorX: "right", fontSize: 12, strokeColor: t.muted, fixed: true, highlight: false });
      b.create("text", [0.04, 5.25, "price ($100k)"], { fontSize: 12, strokeColor: t.muted, fixed: true, highlight: false });
      var showSq = true, withOut = false;
      var data = HOUSE_X.map(function (x, i) { return [x, HOUSE_Y[i]]; });
      var OUT = [2.2, 1.6];
      var pts = data.concat([OUT]).map(function (d, i) {
        return b.create("point", d, { name: "", size: 4.5, fixed: true, showInfobox: false, highlight: false,
          fillColor: i < data.length ? t.c.blue : t.c.purple, strokeColor: i < data.length ? t.c.blue : t.c.purple,
          visible: i < data.length });
      });
      var outPt = pts[pts.length - 1];
      function active() { return withOut ? pts : pts.slice(0, data.length); }
      var A = b.create("point", [0.3, 1.6], { name: "", size: 6, fillColor: t.c.orange, strokeColor: t.c.orange,
        highlightFillColor: t.c.orange, highlightStrokeColor: t.c.orange, showInfobox: false });
      var B = b.create("point", [2.6, 3.2], { name: "", size: 6, fillColor: t.c.orange, strokeColor: t.c.orange,
        highlightFillColor: t.c.orange, highlightStrokeColor: t.c.orange, showInfobox: false });
      function cur() {
        var dx = B.X() - A.X(), w = Math.abs(dx) < 1e-6 ? 1e6 : (B.Y() - A.Y()) / dx;
        return { w: w, b: A.Y() - w * A.X() };
      }
      b.create("line", [A, B], { strokeColor: t.c.orange, strokeWidth: 2.5, highlight: false, fixed: true });
      var outSeg = null;
      pts.forEach(function (p, i) {
        var seg = b.create("segment", [p, [function () { return p.X(); }, function () { var m = cur(); return m.w * p.X() + m.b; }]],
          { strokeColor: t.c.red, strokeWidth: 1.6, highlight: false, fixed: true, visible: i < data.length });
        if (i === data.length) outSeg = seg;
        var sq = b.create("curve", [[0], [0]], { strokeColor: F.alpha(t.c.red, 0.6), fillColor: t.c.red, fillOpacity: 0.14, strokeWidth: 1, highlight: false });
        sq.updateDataArray = function () {
          if (!showSq || !p.visPropCalc.visible) { this.dataX = []; this.dataY = []; return; }
          var m = cur(), x = p.X(), y = p.Y(), yh = m.w * x + m.b, r = y - yh;
          var sx = Math.abs(r) * (b.unitY / b.unitX);   // a true square on screen
          this.dataX = [x, x + sx, x + sx, x, x];
          this.dataY = [yh, yh, y, y, yh];
        };
      });
      var c = F.controls();
      var snap = F.button(c, "Snap to the best line", function () {
        var f = fitLine(active().map(function (p) { return p.X(); }), active().map(function (p) { return p.Y(); }));
        A.moveTo([0.3, f.w * 0.3 + f.b], 400); B.moveTo([2.6, f.w * 2.6 + f.b], 400);
      });
      snap.className = "primary";
      F.toggle(c, "Show squares", true, function (on) { showSq = on; b.update(); });
      F.toggle(c, "Add an outlier", false, function (on) { withOut = on; outPt.setAttribute({ visible: on }); outSeg.setAttribute({ visible: on }); b.fullUpdate(); upd(); });
      var out = F.readout();
      function upd() {
        var m = cur(), act = active(), xs = act.map(function (p) { return p.X(); }), ys = act.map(function (p) { return p.Y(); });
        var sse = 0; xs.forEach(function (x, i) { var e = m.w * x + m.b - ys[i]; sse += e * e; });
        var f = fitLine(xs, ys), bse = 0; xs.forEach(function (x, i) { var e = f.w * x + f.b - ys[i]; bse += e * e; });
        out.set("Your line:  ŷ = " + nf(m.w, 3) + "·x " + sgn(m.b, 3) + "\n" +
          "sum of squared errors = " + nf(sse, 4) + "    loss (MSE) = sum / " + xs.length + " = " + nf(sse / xs.length, 4) + "\n" +
          "best line:  ŷ = " + nf(f.w, 3) + "·x " + sgn(f.b, 3) + "    its loss = " + nf(bse / xs.length, 4) +
          (sse / xs.length - bse / xs.length < 0.0005 ? "    ✓ you're on it" : ""));
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("ml2-gd-contour", {
    title: "Gradient descent on the loss surface, before and after feature scaling",
    libs: ["plotly"],
    hint: "Left: the loss for every pair (w, b), darker = lower, ★ = the minimum. Press Run to watch gradient descent from (0, 0); right: the line it has reached. Then switch to “standardized size” and run again: the valley becomes round and a much larger learning rate is safe.",
    render: function (F) {
      var t = F.t, Pl = window.Plotly;
      var mu = mean(HOUSE_X), sd = Math.sqrt(mse(HOUSE_X, HOUSE_X.map(function () { return mu; })));
      var mode = "raw", lr = 0.2, path = [], shown = 1;
      var MODES = {
        raw: { xs: HOUSE_X, wr: [-0.6, 3.2], br: [-1.4, 3.2], lab: "w (per 1,000 sq ft)", lrMax: 0.305 },
        std: { xs: HOUSE_X.map(function (x) { return (x - mu) / sd; }), wr: [-1.2, 2.6], br: [-0.6, 3.6], lab: "w (per standard deviation of size)", lrMax: 1.0 }
      };
      function Lf(m, w, b0) { var s = 0; for (var i = 0; i < m.xs.length; i++) { var e = w * m.xs[i] + b0 - HOUSE_Y[i]; s += e * e; } return s / m.xs.length; }
      function grad(m, w, b0) { var gw = 0, gb = 0; for (var i = 0; i < m.xs.length; i++) { var e = w * m.xs[i] + b0 - HOUSE_Y[i]; gw += 2 * e * m.xs[i]; gb += 2 * e; } return [gw / m.xs.length, gb / m.xs.length]; }
      var st = panels(F, 330, [1.25, 1]);
      var out;
      var best = fitLine(HOUSE_X, HOUSE_Y), Lbest = mse(HOUSE_X.map(function (x) { return best.w * x + best.b; }), HOUSE_Y);
      function compute() {
        var m = MODES[mode], w = 0, b0 = 0;
        path = [[w, b0]];
        for (var k = 0; k < 400; k++) {
          var g = grad(m, w, b0); w -= lr * g[0]; b0 -= lr * g[1];
          if (!isFinite(w) || Math.abs(w) > 1e6) break;
          path.push([w, b0]);
        }
      }
      function stepsTo1pct() {
        var m = MODES[mode];
        for (var k = 0; k < path.length; k++) if (Lf(m, path[k][0], path[k][1]) <= 1.01 * Lbest) return k;
        return -1;
      }
      function surface() {
        var m = MODES[mode], ws = F.linspace(m.wr[0], m.wr[1], 70), bs = F.linspace(m.br[0], m.br[1], 70);
        var Z = bs.map(function (b0) { return ws.map(function (w) { return Math.log10(Lf(m, w, b0)); }); });
        var opt = mode === "raw" ? [best.w, best.b] : [best.w * sd, mean(HOUSE_Y)];
        return { ws: ws, bs: bs, Z: Z, opt: opt };
      }
      function drawSurface() {
        var m = MODES[mode], s = surface();
        return F.plot(st[0], [
          { type: "contour", x: s.ws, y: s.bs, z: s.Z, colorscale: "Viridis", reversescale: false, showscale: false, ncontours: 26,
            contours: { coloring: "heatmap" }, line: { width: 0.5, color: "rgba(255,255,255,0.35)" },
            hovertemplate: "w = %{x:.2f}<br>b = %{y:.2f}<br>log₁₀ loss = %{z:.2f}<extra></extra>" },
          { x: [s.opt[0]], y: [s.opt[1]], mode: "markers", marker: { symbol: "star", size: 15, color: "#ffffff", line: { color: "#000", width: 1 } }, hoverinfo: "skip" },
          { x: [], y: [], mode: "lines+markers", line: { color: t.c.orange, width: 2.5 }, marker: { size: 6, color: t.c.orange }, hoverinfo: "skip" }
        ], {
          margin: { l: 50, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: m.lab }, range: m.wr }, yaxis: { title: { text: "b" }, range: m.br }
        });
      }
      function show(k) {
        shown = Math.min(k, path.length);
        var pp = path.slice(0, shown), m = MODES[mode];
        Pl.restyle(st[0], { x: [pp.map(function (q) { return q[0]; })], y: [pp.map(function (q) { return q[1]; })] }, [2]);
        var q = path[shown - 1], xs = [0.3, 2.7];
        var line = xs.map(function (x) { var u = mode === "raw" ? x : (x - mu) / sd; return q[0] * u + q[1]; });
        F.plot(st[1], [
          { x: HOUSE_X, y: HOUSE_Y, mode: "markers", marker: { color: t.c.blue, size: 9 }, hoverinfo: "skip" },
          { x: xs, y: line, mode: "lines", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip" }
        ], {
          margin: { l: 50, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "size (1,000 sq ft)" }, range: [0.3, 2.7] }, yaxis: { title: { text: "price ($100k)" }, range: [0, 5.5] }
        });
        var L = Lf(m, q[0], q[1]), n1 = stepsTo1pct();
        var msg = "step " + (shown - 1) + "   w = " + F.fmt(q[0], 3) + "   b = " + F.fmt(q[1], 3) + "   loss = " + F.fmt(L, 4) + "   (best 0.0150)\n";
        if (lr > m.lrMax) msg += "η = " + lr + " is above the largest safe learning rate for this surface (" + m.lrMax + "): the steps overshoot and grow.";
        else msg += "η = " + lr + ": " + (n1 >= 0 ? "reaches within 1% of the best loss after " + n1 + " step" + (n1 === 1 ? "" : "s") : "not within 1% of the best loss after 400 steps") +
          ".   Largest safe η here: " + m.lrMax;
        out.set(msg);
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt; if (acc < 0.07) return true; acc = 0;
        show(shown + (shown < 40 ? 1 : 5));
        return shown < Math.min(path.length, 400);
      });
      function rerun() { anim.stop(); compute(); show(1); anim.start(); }
      var c = F.controls();
      F.select(c, "Feature", [["raw", "size in 1,000 sq ft"], ["std", "standardized size"]], "raw", function (v) {
        anim.stop(); mode = v; lr = v === "raw" ? 0.2 : 0.5; sl.set(lr); compute(); drawSurface().then(function () { show(1); anim.start(); });
      });
      var sl = F.slider(c, "Learning rate η", { min: 0.01, max: 1.1, step: 0.01, value: lr }, function (v) { lr = v; rerun(); });
      var run = F.button(c, "Run ▸", function () { if (shown >= path.length) show(1); anim.start(); });
      run.className = "primary";
      out = F.readout();
      compute();
      return drawSurface().then(function () { show(41); });   // open on the first 40 steps
    }
  });

  // Fuel use (L/100 km) at different speeds (km/h). Toy data.
  var FUEL_S = [30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130], FUEL_Y = [5.69, 5.31, 5.27, 4.83, 4.31, 4.66, 4.79, 5.38, 5.76, 7.04, 8.28];

  Figs.define("ml2-poly", {
    title: "Polynomial features: a linear model that draws curves",
    libs: ["plotly"],
    hint: "Move the degree slider. The model is still linear regression: it just gets the extra features u², u³, … where u = (speed − 80)/50. (Toy data.)",
    render: function (F) {
      var t = F.t, deg = 2;
      var stage = F.stage(320), out;
      var us = FUEL_S.map(function (s) { return (s - 80) / 50; });
      function fit(d) { return lstsq(us.map(function (u) { var r = [1]; for (var j = 1; j <= d; j++) r.push(r[j - 1] * u); return r; }), FUEL_Y); }
      function ev(w, u) { var s = 0, p = 1; for (var j = 0; j < w.length; j++) { s += w[j] * p; p *= u; } return s; }
      var SUPS = ["", "", "²", "³", "⁴", "⁵", "⁶"];
      function draw() {
        var w = fit(deg), gx = F.linspace(25, 135, 120);
        var pred = us.map(function (u) { return ev(w, u); });
        F.plot(stage, [
          { x: FUEL_S, y: FUEL_Y, mode: "markers", marker: { color: t.c.blue, size: 9 }, hovertemplate: "%{x} km/h → %{y} L/100 km<extra></extra>" },
          { x: gx, y: gx.map(function (s) { return ev(w, (s - 80) / 50); }), mode: "lines", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip" }
        ], {
          margin: { l: 56, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "speed (km/h)" }, range: [25, 135] }, yaxis: { title: { text: "fuel use (L/100 km)" }, range: [3.5, 9] }
        });
        var terms = w.map(function (v, j) { return j === 0 ? nf(v, 3) : sgn(v, 3) + "·u" + SUPS[j]; }).join(" ");
        out.set("degree " + deg + ":  features [1" + range(deg).map(function (j) { return ", u" + SUPS[j + 1]; }).join("") + "]   →   " + (deg + 1) + " parameters\n" +
          "ŷ = " + terms + "\n" +
          "training loss (MSE) = " + nf(mse(pred, FUEL_Y), 4));
      }
      var c = F.controls();
      F.slider(c, "Degree", { min: 1, max: 6, step: 1, value: deg, format: function (v) { return String(v); } }, function (v) { deg = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  /* =================================================================== ML3 */
  /* Train logistic / softmax regression by full-batch gradient descent on standardized
     features (ML2.5), and report the weights back in the original units. */
  function standardizer(X) {
    var d = X[0].length, mu = [], sd = [];
    for (var j = 0; j < d; j++) {
      var c = col(X, j), m = mean(c);
      mu.push(m); sd.push(Math.sqrt(mean(c.map(function (v) { return (v - m) * (v - m); }))));
    }
    return { mu: mu, sd: sd, f: function (x) { return x.map(function (v, j) { return (v - mu[j]) / sd[j]; }); } };
  }
  function bce(p, y) { var s = 0; for (var i = 0; i < p.length; i++) { var q = Math.min(1 - 1e-12, Math.max(1e-12, p[i])); s -= y[i] ? Math.log(q) : Math.log(1 - q); } return s / p.length; }
  function heatGrid(xr, yr, n) { return { xs: F_lin(xr[0], xr[1], n), ys: F_lin(yr[0], yr[1], n) }; }
  function F_lin(a, b, n) { var o = []; for (var i = 0; i < n; i++) o.push(a + (b - a) * i / (n - 1)); return o; }

  var STUDY_X = STUDY0.concat(STUDY1), STUDY_Y = STUDY0.map(function () { return 0; }).concat(STUDY1.map(function () { return 1; }));

  Figs.define("ml3-logreg-2d", {
    title: "Logistic regression: a probability for every point, and a straight boundary at 50%",
    libs: ["plotly"],
    hint: "Each dot is a student (toy data): green passed, red ✕ failed. The shading is the model's probability of passing, and the solid line is where it equals 50%. Press Train to run gradient descent from a bad starting line; hover anywhere to read the probability.",
    render: function (F) {
      var t = F.t, Pl = window.Plotly;
      var S = standardizer(STUDY_X), XS = STUDY_X.map(S.f), n = XS.length;
      var LR = 0.5, w, b, k;
      function reset() { w = [-1.2, 1.0]; b = 0.6; k = 0; }
      function raw() {   // weights in hours (undo the standardization)
        var wr = [w[0] / S.sd[0], w[1] / S.sd[1]];
        return { w: wr, b: b - wr[0] * S.mu[0] - wr[1] * S.mu[1] };
      }
      function probs() { return XS.map(function (x) { return sigmoid(w[0] * x[0] + w[1] * x[1] + b); }); }
      function step() {
        var p = probs(), g0 = 0, g1 = 0, gb = 0;
        for (var i = 0; i < n; i++) { var e = p[i] - STUDY_Y[i]; g0 += e * XS[i][0]; g1 += e * XS[i][1]; gb += e; }
        w[0] -= LR * g0 / n; w[1] -= LR * g1 / n; b -= LR * gb / n; k++;
      }
      var G = heatGrid([0, 10], [0, 8.5], 60);
      var stage = F.stage(360), out;
      function traces() {
        var r = raw();
        var Z = G.ys.map(function (y) { return G.xs.map(function (x) { return sigmoid(r.w[0] * x + r.w[1] * y + r.b); }); });
        var bx = [0, 10], by = bx.map(function (x) { return (-r.b - r.w[0] * x) / r.w[1]; });
        return [
          { type: "heatmap", x: G.xs, y: G.ys, z: Z, zmin: 0, zmax: 1, showscale: true, zsmooth: "best",
            colorscale: [[0, F.alpha(t.c.red, 0.42)], [0.5, F.alpha(t.c.gray, 0.04)], [1, F.alpha(t.c.green, 0.42)]],
            colorbar: { title: { text: "P(pass)", side: "right", font: { color: t.muted, size: 11 } }, thickness: 10, len: 0.9, tickfont: { color: t.muted, size: 10 }, outlinewidth: 0 },
            hovertemplate: "studied %{x:.1f} h, slept %{y:.1f} h<br>P(pass) = %{z:.3f}<extra></extra>" },
          { type: "contour", x: G.xs, y: G.ys, z: Z, showscale: false, hoverinfo: "skip",
            contours: { coloring: "none", start: 0.1, end: 0.9, size: 0.4, showlabels: true, labelfont: { color: t.muted, size: 10 } },
            line: { color: t.muted, width: 1, dash: "dot" } },
          { x: bx, y: by, mode: "lines", line: { color: t.fg, width: 2.5 }, hoverinfo: "skip" },
          { x: col(STUDY0, 0), y: col(STUDY0, 1), mode: "markers", marker: { color: t.c.red, size: 9, symbol: "x" }, hoverinfo: "skip" },
          { x: col(STUDY1, 0), y: col(STUDY1, 1), mode: "markers", marker: { color: t.c.green, size: 9, line: { color: t.bg, width: 1 } }, hoverinfo: "skip" }
        ];
      }
      var lay = { margin: { l: 50, r: 10, t: 10, b: 44 }, xaxis: { title: { text: "hours studied x₁" }, range: [0, 10] },
        yaxis: { title: { text: "hours slept x₂" }, range: [0, 8.5] } };
      function draw() {
        var p = probs(), r = raw(), acc = 0;
        p.forEach(function (q, i) { if ((q > 0.5 ? 1 : 0) === STUDY_Y[i]) acc++; });
        out.set("step " + k + "    P(pass) = σ(" + nf(r.w[0], 3) + "·x₁ " + sgn(r.w[1], 3) + "·x₂ " + sgn(r.b, 3) + ")\n" +
          "loss (binary cross-entropy) = " + F.fmt(bce(p, STUDY_Y), 4) + "    accuracy = " + acc + "/" + n + " = " + Math.round(100 * acc / n) + "%" +
          (k >= 300 ? "    (fully trained: loss 0.2336, 36/40)" : ""));
        return F.plot(stage, traces(), lay);
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt; if (acc < 0.06) return true; acc = 0;
        var per = k < 20 ? 1 : k < 80 ? 3 : 10;
        for (var i = 0; i < per && k < 300; i++) step();
        draw();
        return k < 300;
      });
      var c = F.controls();
      var tb = F.button(c, "Train ▸", function () { if (k >= 300) reset(); anim.start(); });
      tb.className = "primary";
      F.button(c, "One step", function () { anim.stop(); step(); draw(); });
      F.button(c, "Reset", function () { anim.stop(); reset(); draw(); });
      out = F.readout();
      reset();
      for (var i0 = 0; i0 < 300; i0++) step();   // open on the trained model; Train replays from the bad start
      return draw();
    }
  });

  Figs.define("ml3-bce", {
    title: "Binary cross-entropy: confident and wrong costs (almost) without limit",
    libs: ["plotly"],
    hint: "Move the slider: it is the probability p the model gives to “pass”. Blue: the loss if the student really passed (−log p). Orange: the loss if they failed (−log(1 − p)). Dashed gray: the squared error (1 − p)² for a pass, which never exceeds 1.",
    render: function (F) {
      var t = F.t, p = 0.2;
      var stage = F.stage(320), out;
      var ps = F.linspace(0.005, 0.995, 199);
      function draw() {
        F.plot(stage, [
          { x: ps, y: ps.map(function (q) { return -Math.log(q); }), mode: "lines", line: { color: t.c.blue, width: 3 }, name: "y = 1 (passed): −log p", hoverinfo: "skip" },
          { x: ps, y: ps.map(function (q) { return -Math.log(1 - q); }), mode: "lines", line: { color: t.c.orange, width: 3 }, name: "y = 0 (failed): −log(1 − p)", hoverinfo: "skip" },
          { x: ps, y: ps.map(function (q) { return (1 - q) * (1 - q); }), mode: "lines", line: { color: t.c.gray, width: 2, dash: "dash" }, name: "squared error (1 − p)², y = 1", hoverinfo: "skip" },
          { x: [p, p], y: [-Math.log(p), -Math.log(1 - p)], mode: "markers", marker: { size: 11, color: [t.c.blue, t.c.orange] }, hoverinfo: "skip", showlegend: false }
        ], {
          showlegend: true, legend: { x: 0.5, y: 1, xanchor: "center", orientation: "h", font: { size: 11 } },
          margin: { l: 50, r: 10, t: 30, b: 44 },
          xaxis: { title: { text: "predicted probability of “pass”, p" }, range: [0, 1] },
          yaxis: { title: { text: "loss" }, range: [0, 5.3] },
          shapes: [{ type: "line", x0: p, x1: p, y0: 0, y1: 5.3, line: { color: t.faint, width: 1.5, dash: "dot" } }]
        });
        out.set("p = " + p.toFixed(3) + "\n" +
          "if the student passed (y = 1):  loss = −log(" + p.toFixed(3) + ") = " + nf(-Math.log(p), 3) + "     squared error = " + nf((1 - p) * (1 - p), 3) + "\n" +
          "if the student failed (y = 0):  loss = −log(" + (1 - p).toFixed(3) + ") = " + nf(-Math.log(1 - p), 3));
      }
      var c = F.controls();
      F.slider(c, "p", { min: 0.01, max: 0.99, step: 0.01, value: p, format: function (v) { return v.toFixed(2); } }, function (v) { p = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  // XOR: four noisy clusters at the corners of the unit square. Same-color corners are diagonal.
  var XOR = [[-0.1, -0.16, 0], [-0.03, 0.05, 0], [0.14, 0.01, 0], [-0.07, -0.09, 0], [0.09, 0.2, 0], [0.03, -0.15, 0], [-0.11, 0.19, 0], [0.02, -0.21, 0], [-0.01, -0.14, 0], [-0.08, -0.06, 0],
    [0.91, 1.07, 0], [0.99, 0.93, 0], [1.05, 1.1, 0], [0.8, 0.97, 0], [0.88, 0.98, 0], [0.85, 1.0, 0], [1.0, 0.96, 0], [0.87, 0.95, 0], [0.87, 0.84, 0], [1.03, 0.87, 0],
    [0.14, 1.09, 1], [-0.24, 1.03, 1], [-0.13, 1.0, 1], [0.01, 0.76, 1], [-0.03, 0.97, 1], [0.12, 0.86, 1], [0.09, 0.87, 1], [-0.04, 0.9, 1], [0.17, 1.07, 1], [0.29, 1.08, 1],
    [1.1, 0.1, 1], [0.93, -0.01, 1], [1.16, -0.05, 1], [1.02, -0.0, 1], [1.07, -0.04, 1], [0.98, 0.03, 1], [1.01, -0.1, 1], [1.11, -0.16, 1], [0.86, -0.15, 1], [1.12, -0.04, 1]];

  Figs.define("ml3-xor", {
    title: "XOR: no straight line separates the classes, until you add one feature",
    libs: ["plotly"],
    hint: "Toy data at the four corners of a square: blue where x₁ and x₂ agree, orange where they differ. With only x₁ and x₂, logistic regression gives up and says 50% everywhere. Tick the box to add the product x₁·x₂ as a third feature and retrain.",
    render: function (F) {
      var t = F.t;
      var withProd = false;
      var stage = F.stage(340), out;
      var Y = XOR.map(function (r) { return r[2]; });
      function feats(x1, x2) { return withProd ? [x1, x2, x1 * x2] : [x1, x2]; }
      function train() {
        var X = XOR.map(function (r) { return feats(r[0], r[1]); }), S = standardizer(X), XS = X.map(S.f), d = X[0].length, n = X.length;
        var w = new Array(d).fill(0), b = 0;
        for (var it = 0; it < 300; it++) {
          var g = new Array(d).fill(0), gb = 0;
          for (var i = 0; i < n; i++) {
            var z = b; for (var j = 0; j < d; j++) z += w[j] * XS[i][j];
            var e = sigmoid(z) - Y[i]; gb += e; for (j = 0; j < d; j++) g[j] += e * XS[i][j];
          }
          for (j = 0; j < d; j++) w[j] -= 0.5 * g[j] / n; b -= 0.5 * gb / n;
        }
        return function (x1, x2) { var f = S.f(feats(x1, x2)), z = b; for (var j = 0; j < d; j++) z += w[j] * f[j]; return sigmoid(z); };
      }
      function draw() {
        var model = train(), G = heatGrid([-0.45, 1.45], [-0.45, 1.45], 70);
        var Z = G.ys.map(function (y) { return G.xs.map(function (x) { return model(x, y); }); });
        var p = XOR.map(function (r) { return model(r[0], r[1]); }), acc = 0;
        p.forEach(function (q, i) { if ((q > 0.5 ? 1 : 0) === Y[i]) acc++; });
        var tr = [
          { type: "heatmap", x: G.xs, y: G.ys, z: Z, zmin: 0, zmax: 1, showscale: false, zsmooth: "best",
            colorscale: [[0, F.alpha(t.c.blue, 0.4)], [0.5, F.alpha(t.c.gray, 0.04)], [1, F.alpha(t.c.orange, 0.4)]],
            hovertemplate: "x₁ = %{x:.2f}, x₂ = %{y:.2f}<br>P(orange) = %{z:.3f}<extra></extra>" },
          { x: XOR.filter(function (r) { return !r[2]; }).map(function (r) { return r[0]; }), y: XOR.filter(function (r) { return !r[2]; }).map(function (r) { return r[1]; }),
            mode: "markers", marker: { color: t.c.blue, size: 9 }, hoverinfo: "skip" },
          { x: XOR.filter(function (r) { return r[2]; }).map(function (r) { return r[0]; }), y: XOR.filter(function (r) { return r[2]; }).map(function (r) { return r[1]; }),
            mode: "markers", marker: { color: t.c.orange, size: 9, symbol: "diamond" }, hoverinfo: "skip" }
        ];
        if (withProd) tr.splice(1, 0, { type: "contour", x: G.xs, y: G.ys, z: Z, showscale: false, hoverinfo: "skip",
          contours: { coloring: "none", start: 0.5, end: 0.5, size: 1 }, line: { color: t.fg, width: 2.5 } });
        F.plot(stage, tr, { margin: { l: 50, r: 10, t: 10, b: 44 }, xaxis: { title: { text: "x₁" }, range: [-0.45, 1.45] },
          yaxis: { title: { text: "x₂" }, range: [-0.45, 1.45], scaleanchor: "x" } });
        out.set((withProd ? "features (x₁, x₂, x₁·x₂):  " : "features (x₁, x₂):  ") +
          "loss = " + F.fmt(bce(p, Y), 3) + "   accuracy = " + acc + "/40 = " + Math.round(100 * acc / 40) + "%" +
          (withProd ? "\nThe boundary is curved in the (x₁, x₂) picture, but it is a flat plane in the 3-feature space." :
            "\nlog 2 = 0.693: the loss of guessing 50/50. The best any straight line can do is 75% (three corners right)."));
      }
      var c = F.controls();
      F.toggle(c, "Add the feature x₁·x₂", false, function (on) { withProd = on; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("ml3-softmax", {
    title: "Softmax regression: three classes, three scores, one probability for each",
    libs: ["plotly"],
    hint: "Toy data with three classes. Press Train: the colored regions show which class the model picks, and the stronger the color, the more confident it is. Click anywhere on the plot to move the ★ probe and read its three scores (logits) and probabilities.",
    render: function (F) {
      var t = F.t;
      var COLS = [t.c.blue, t.c.orange, t.c.green], NAMES = ["A", "B", "C"];
      var X = THREE.map(function (r) { return [r[0], r[1]]; }), Y = THREE.map(function (r) { return r[2]; });
      var S = standardizer(X), XS = X.map(S.f), n = X.length, K = 3;
      var W, B, k, probe = [5.0, 5.0];
      function reset() { W = [[0, 0], [0, 0], [0, 0]]; B = [0, 0, 0]; k = 0; }
      function logits(xs) { return W.map(function (wk, j) { return wk[0] * xs[0] + wk[1] * xs[1] + B[j]; }); }
      function step() {
        var gW = [[0, 0], [0, 0], [0, 0]], gB = [0, 0, 0];
        for (var i = 0; i < n; i++) {
          var p = F.softmax(logits(XS[i]));
          for (var j = 0; j < K; j++) { var e = p[j] - (Y[i] === j ? 1 : 0); gW[j][0] += e * XS[i][0]; gW[j][1] += e * XS[i][1]; gB[j] += e; }
        }
        for (j = 0; j < K; j++) { W[j][0] -= 0.5 * gW[j][0] / n; W[j][1] -= 0.5 * gW[j][1] / n; B[j] -= 0.5 * gB[j] / n; }
        k++;
      }
      var stage = F.stage(360), out, G = heatGrid([0, 10], [0, 10], 55);
      function draw() {
        var P = G.ys.map(function (y) { return G.xs.map(function (x) { return F.softmax(logits(S.f([x, y]))); }); });
        var tr = [0, 1, 2].map(function (j) {
          return { type: "heatmap", x: G.xs, y: G.ys, z: P.map(function (row) { return row.map(function (p) { return p[j]; }); }),
            zmin: 0, zmax: 1, showscale: false, zsmooth: "best", hoverinfo: "skip",
            colorscale: [[0, F.alpha(COLS[j], 0)], [1, F.alpha(COLS[j], 0.38)]] };
        });
        [0, 1, 2].forEach(function (j) {
          tr.push({ x: X.filter(function (_, i) { return Y[i] === j; }).map(function (r) { return r[0]; }),
            y: X.filter(function (_, i) { return Y[i] === j; }).map(function (r) { return r[1]; }),
            mode: "markers", marker: { color: COLS[j], size: 8, symbol: ["circle", "diamond", "square"][j], line: { color: t.bg, width: 1 } },
            name: "class " + NAMES[j], hoverinfo: "skip" });
        });
        tr.push({ x: [probe[0]], y: [probe[1]], mode: "markers", marker: { symbol: "star", size: 16, color: t.fg }, hoverinfo: "skip", showlegend: false });
        var loss = 0, acc = 0;
        XS.forEach(function (xs, i) { var p = F.softmax(logits(xs)); loss -= Math.log(p[Y[i]]); if (p.indexOf(Math.max.apply(null, p)) === Y[i]) acc++; });
        var z = logits(S.f(probe)), p = F.softmax(z);
        out.set("step " + k + "    loss (cross-entropy) = " + F.fmt(loss / n, 4) + "    accuracy = " + acc + "/" + n + "\n" +
          "★ at (" + probe[0].toFixed(1) + ", " + probe[1].toFixed(1) + "):  logits z = (" + z.map(function (v) { return nf(v, 2); }).join(", ") +
          ")  →  softmax p = (" + p.map(function (v) { return v.toFixed(3); }).join(", ") + ")");
        return F.plot(stage, tr, { showlegend: true, legend: { orientation: "h", x: 0, y: 1.08, font: { size: 11 } },
          margin: { l: 44, r: 10, t: 30, b: 44 }, xaxis: { title: { text: "x₁" }, range: [0, 10] }, yaxis: { title: { text: "x₂" }, range: [0, 10] } });
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt; if (acc < 0.08) return true; acc = 0;
        var per = k < 10 ? 1 : 5;
        for (var i = 0; i < per && k < 150; i++) step();
        draw();
        return k < 150;
      });
      var c = F.controls();
      var tb = F.button(c, "Train ▸", function () { if (k >= 150) reset(); anim.start(); });
      tb.className = "primary";
      F.button(c, "Reset", function () { anim.stop(); reset(); draw(); });
      out = F.readout();
      reset();
      for (var i0 = 0; i0 < 150; i0++) step();   // open on the trained model; Train replays from zero
      return draw().then(function () {
        stage.on("plotly_click", function (ev) {
          if (!ev || !ev.points || !ev.points.length) return;
          probe = [ev.points[0].x, ev.points[0].y]; draw();
        });
      });
    }
  });

  /* =================================================================== ML4 */
  // y = sin(2πx) + noise (σ = 0.25). 12 training points, 50 validation points. Toy data.
  var TRUE_F = function (x) { return Math.sin(2 * Math.PI * x); };
  var G_XTR = [0.028, 0.123, 0.186, 0.293, 0.37, 0.433, 0.518, 0.654, 0.72, 0.789, 0.883, 0.945];
  var G_YTR = [0.02, 0.43, 0.62, 0.75, 0.88, 0.41, -0.23, -0.88, -1.34, -0.66, -0.97, -0.33];
  var G_XVA = [0.02, 0.04, 0.059, 0.079, 0.098, 0.118, 0.138, 0.157, 0.177, 0.196, 0.216, 0.236, 0.255, 0.275, 0.294, 0.314, 0.333, 0.353, 0.373, 0.392, 0.412, 0.431, 0.451, 0.471, 0.49, 0.51, 0.529, 0.549, 0.569, 0.588, 0.608, 0.627, 0.647, 0.667, 0.686, 0.706, 0.725, 0.745, 0.764, 0.784, 0.804, 0.823, 0.843, 0.862, 0.882, 0.902, 0.921, 0.941, 0.96, 0.98];
  var G_YVA = [0.66, -0.39, 0.01, 0.3, 0.61, 0.25, 0.7, 0.83, 0.94, 0.35, 1.14, 1.4, 1.11, 0.81, 0.81, 0.26, 0.99, 1.17, 0.88, -0.12, 0.42, 0.39, 0.18, 0.44, -0.37, -0.24, -0.03, -0.06, -0.38, -0.26, -0.5, -0.98, -0.47, -0.99, -1.33, -0.85, -0.53, -0.76, -0.75, -0.93, -1.56, -0.73, -0.79, -1.42, -0.84, -0.8, -0.21, -0.33, -0.17, -0.06];
  var GX = []; for (var gi = 0; gi <= 200; gi++) GX.push(gi / 200);
  function polyMse(w, xs, ys) { return mse(xs.map(function (x) { return polyEval(w, x); }), ys); }
  function sineTraces(F, extra) {
    var t = F.t;
    return [
      { x: GX, y: GX.map(TRUE_F), mode: "lines", line: { color: t.muted, width: 1.5, dash: "dash" }, name: "true curve sin(2πx)", hoverinfo: "skip" },
      { x: G_XVA, y: G_YVA, mode: "markers", marker: { color: F.alpha(t.c.purple, 0.45), size: 5 }, name: "validation data", hoverinfo: "skip" },
      { x: G_XTR, y: G_YTR, mode: "markers", marker: { color: t.c.blue, size: 9 }, name: "training data", hoverinfo: "skip" }
    ].concat(extra || []);
  }
  function clip(ys, lo, hi) { return ys.map(function (v) { return v < lo || v > hi ? null : v; }); }

  Figs.define("ml4-complexity", {
    title: "Too simple, just right, too flexible: training error vs validation error",
    libs: ["plotly"],
    hint: "Move the degree slider. Left: 12 training points (blue), 50 validation points the model never trains on (faint purple), the true curve (dashed) and the fitted polynomial (orange). Right: the training error keeps falling; the validation error falls, then shoots up. (Toy data.)",
    render: function (F) {
      var t = F.t, deg = 3;
      var fits = range(12).map(function (d) { return polyFit(G_XTR, G_YTR, d, 0); });
      var tr = fits.map(function (w) { return polyMse(w, G_XTR, G_YTR); }), va = fits.map(function (w) { return polyMse(w, G_XVA, G_YVA); });
      var st = panels(F, 320, [1.2, 1]), out;
      function draw() {
        var w = fits[deg];
        F.plot(st[0], sineTraces(F, [{ x: GX, y: clip(GX.map(function (x) { return polyEval(w, x); }), -2.4, 2.4), mode: "lines",
          line: { color: t.c.orange, width: 3 }, name: "model (degree " + deg + ")", hoverinfo: "skip" }]), {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.13, font: { size: 10.5 } },
          margin: { l: 44, r: 8, t: 36, b: 40 }, xaxis: { title: { text: "x" }, range: [0, 1] }, yaxis: { title: { text: "y" }, range: [-2.2, 2.2] }
        });
        F.plot(st[1], [
          { x: range(12), y: tr.map(function (v) { return Math.max(v, 1e-4); }), mode: "lines+markers", line: { color: t.c.blue, width: 2.5 }, name: "training error", hovertemplate: "degree %{x}: %{y:.4f}<extra>training</extra>" },
          { x: range(12), y: va, mode: "lines+markers", line: { color: t.c.purple, width: 2.5 }, name: "validation error", hovertemplate: "degree %{x}: %{y:.4f}<extra>validation</extra>" },
          { x: [deg, deg], y: [Math.max(tr[deg], 1e-4), va[deg]], mode: "markers", marker: { size: 14, color: "rgba(0,0,0,0)", line: { color: t.c.orange, width: 2.5 } }, hoverinfo: "skip", showlegend: false }
        ], {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.13, font: { size: 10.5 } },
          margin: { l: 50, r: 8, t: 36, b: 40 }, xaxis: { title: { text: "polynomial degree (model complexity)" }, dtick: 1, range: [-0.5, 11.5] },
          yaxis: { title: { text: "mean squared error" }, type: "log", range: [-4.2, 1.2], dtick: 1 }
        });
        var verdict = deg <= 2 ? "UNDERFITTING: too simple to follow the curve; both errors are high." :
          deg <= 6 ? "GOOD: close to the true curve; validation error near its minimum." :
          "OVERFITTING: chasing the noise in 12 points; training error tiny, validation error large.";
        out.set("degree " + deg + " (" + (deg + 1) + " parameters, 12 training points)    training error = " + F.fmt(tr[deg], 4) +
          "    validation error = " + F.fmt(va[deg], 4) + "\n" + verdict);
      }
      var c = F.controls();
      F.slider(c, "Degree", { min: 0, max: 11, step: 1, value: deg, format: function (v) { return String(v); } }, function (v) { deg = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  Figs.define("ml4-bias-variance", {
    title: "Bias and variance: refit the same model on 20 different training sets",
    libs: ["plotly"],
    hint: "Each thin line is the same kind of model trained on a different random sample of 12 noisy points from the same curve (toy data). Thick orange: their average. Low degrees miss the curve in the same way every time (bias); high degrees are right on average but wild (variance).",
    render: function (F) {
      var t = F.t, deg = 3, NS = 20, SIG = 0.25;
      var r = F.rng(11), sets = [];
      for (var s = 0; s < NS; s++) sets.push(G_XTR.map(function (x) { return TRUE_F(x) + SIG * F.randn(r); }));
      var grid = F.linspace(0.02, 0.98, 49);
      var stats = range(10).map(function (d) {
        var fits = sets.map(function (ys) { var w = polyFit(G_XTR, ys, d, 0); return grid.map(function (x) { return polyEval(w, x); }); });
        var avg = grid.map(function (_, j) { return mean(fits.map(function (f) { return f[j]; })); });
        var bias2 = mean(grid.map(function (x, j) { return (avg[j] - TRUE_F(x)) * (avg[j] - TRUE_F(x)); }));
        var vr = mean(grid.map(function (_, j) { return mean(fits.map(function (f) { return (f[j] - avg[j]) * (f[j] - avg[j]); })); }));
        return { fits: fits, avg: avg, bias2: bias2, vr: vr };
      });
      var st = panels(F, 320, [1.2, 1]), out;
      function draw() {
        var S = stats[deg];
        var thin = S.fits.map(function (f) { return { x: grid, y: clip(f, -2.4, 2.4), mode: "lines", line: { color: F.alpha(t.c.blue, 0.35), width: 1 }, hoverinfo: "skip", showlegend: false }; });
        F.plot(st[0], thin.concat([
          { x: GX, y: GX.map(TRUE_F), mode: "lines", line: { color: t.fg, width: 1.5, dash: "dash" }, name: "true curve", hoverinfo: "skip" },
          { x: grid, y: S.avg, mode: "lines", line: { color: t.c.orange, width: 3.5 }, name: "average of the 20 fits", hoverinfo: "skip" }
        ]), { showlegend: true, legend: { orientation: "h", x: 0, y: 1.13, font: { size: 10.5 } },
          margin: { l: 44, r: 8, t: 36, b: 40 }, xaxis: { title: { text: "x" }, range: [0, 1] }, yaxis: { title: { text: "y" }, range: [-2.2, 2.2] } });
        var ds = range(10);
        F.plot(st[1], [
          { x: ds, y: stats.map(function (q) { return q.bias2; }), mode: "lines+markers", line: { color: t.c.orange, width: 2.5 }, name: "bias²" },
          { x: ds, y: stats.map(function (q) { return q.vr; }), mode: "lines+markers", line: { color: t.c.blue, width: 2.5 }, name: "variance" },
          { x: ds, y: stats.map(function (q) { return q.bias2 + q.vr + SIG * SIG; }), mode: "lines+markers", line: { color: t.c.purple, width: 2.5, dash: "dot" }, name: "bias² + variance + noise" },
          { x: [deg], y: [S.bias2 + S.vr + SIG * SIG], mode: "markers", marker: { size: 14, color: "rgba(0,0,0,0)", line: { color: t.fg, width: 2 } }, hoverinfo: "skip", showlegend: false }
        ], { showlegend: true, legend: { orientation: "h", x: 0, y: 1.16, font: { size: 10.5 } },
          margin: { l: 50, r: 8, t: 40, b: 40 }, xaxis: { title: { text: "polynomial degree" }, dtick: 1 },
          yaxis: { title: { text: "error (averaged over x)" }, type: "log", range: [-3.5, 0] } });
        out.set("degree " + deg + ":   bias² = " + F.fmt(S.bias2, 4) + "   variance = " + F.fmt(S.vr, 4) + "   noise σ² = 0.0625\n" +
          "expected error on new data ≈ bias² + variance + noise = " + F.fmt(S.bias2 + S.vr + SIG * SIG, 4));
      }
      var c = F.controls();
      F.slider(c, "Degree", { min: 0, max: 9, step: 1, value: deg, format: function (v) { return String(v); } }, function (v) { deg = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  // 30 noisy points for cross-validation, and the fold (0–4) each one belongs to (a random shuffle).
  var CV_X = [0.001, 0.03, 0.086, 0.094, 0.114, 0.16, 0.237, 0.284, 0.293, 0.298, 0.314, 0.391, 0.431, 0.433, 0.471, 0.479, 0.517, 0.582, 0.585, 0.587, 0.649, 0.696, 0.707, 0.735, 0.738, 0.773, 0.801, 0.892, 0.956, 0.973];
  var CV_Y = [-0.22, 0.11, 0.74, 0.7, 0.68, 1.01, 0.29, 1.23, 0.72, 0.54, 0.99, 0.81, 0.31, 0.14, 0.19, 0.12, 0.24, -0.31, -0.46, -0.24, -0.86, -1.17, -0.82, -0.85, -1.05, -1.19, -0.89, -1.25, -0.1, -0.05];
  var CV_FOLD = [2, 3, 4, 3, 0, 2, 2, 1, 4, 1, 2, 2, 0, 3, 2, 3, 3, 4, 3, 0, 0, 4, 1, 0, 4, 0, 1, 1, 4, 1];

  Figs.define("ml4-kfold", {
    title: "5-fold cross-validation: every point gets one turn in the validation set",
    libs: ["d3"],
    hint: "30 data points (toy data), sorted by x. In each round, the orange points are held out for validation and the model is trained on the blue ones. Move the degree slider: the cross-validation score is the average of the 5 validation errors. Right: that score for every degree.",
    render: function (F) {
      var t = F.t, d3 = window.d3, deg = 3, K = 5;
      function cvScores(d) {
        return range(K).map(function (k) {
          var xs = [], ys = [], vx = [], vy = [];
          CV_X.forEach(function (x, i) { if (CV_FOLD[i] === k) { vx.push(x); vy.push(CV_Y[i]); } else { xs.push(x); ys.push(CV_Y[i]); } });
          return polyMse(polyFit(xs, ys, d, 0), vx, vy);
        });
      }
      var ALL = range(11).map(cvScores), MEANS = ALL.map(mean);
      var W = 820, H = 300, svg = d3stage(F, W, H), g = svg.append("g");
      var x0 = 70, cw = 11, gap = 2, rowH = 40, y0 = 34;
      var out;
      function draw() {
        g.selectAll("*").remove();
        var sc = ALL[deg];
        g.append("text").attr("x", x0).attr("y", 16).attr("font-size", 12).attr("fill", t.muted).text("30 data points, sorted by x →");
        g.append("text").attr("x", 590).attr("y", 16).attr("font-size", 12).attr("fill", t.muted).attr("text-anchor", "end").text("validation MSE");
        for (var k = 0; k < K; k++) {
          var y = y0 + k * rowH;
          g.append("text").attr("x", 8).attr("y", y + 17).attr("font-size", 12.5).attr("fill", t.fg).text("round " + (k + 1));
          for (var i = 0; i < CV_X.length; i++) {
            var held = CV_FOLD[i] === k;
            g.append("rect").attr("x", x0 + i * (cw + gap)).attr("y", y + 4).attr("width", cw).attr("height", 18).attr("rx", 3)
              .attr("fill", held ? t.c.orange : F.alpha(t.c.blue, 0.45)).attr("stroke", held ? t.c.orange : "none");
          }
          var v = sc[k];
          g.append("rect").attr("x", 470).attr("y", y + 6).attr("width", Math.max(2, Math.min(1, v / 0.6) * 60)).attr("height", 14).attr("rx", 2)
            .attr("fill", F.alpha(t.c.purple, 0.55));
          g.append("text").attr("x", 590).attr("y", y + 17).attr("font-size", 12).attr("font-family", t.mono).attr("fill", t.fg)
            .attr("text-anchor", "end").text(v > 99 ? v.toFixed(0) : v.toFixed(3));
        }
        var yb = y0 + K * rowH + 14;
        g.append("text").attr("x", 8).attr("y", yb).attr("font-size", 12.5).attr("font-weight", 700).attr("fill", t.fg)
          .text("cross-validation score (mean of the 5) = " + (MEANS[deg] > 99 ? MEANS[deg].toFixed(0) : MEANS[deg].toFixed(4)) + "   for degree " + deg);
        // mini chart: CV score vs degree
        var px = 650, pw = 160, py = 30, ph = 200;
        var xs = d3.scaleLinear().domain([0, 10]).range([px, px + pw]);
        var ys = d3.scaleLog().domain([0.03, 10]).range([py + ph, py]).clamp(true);
        g.append("rect").attr("x", px).attr("y", py).attr("width", pw).attr("height", ph).attr("fill", t.panel);
        [0.05, 0.1, 0.5, 1, 5].forEach(function (v) {
          g.append("line").attr("x1", px).attr("x2", px + pw).attr("y1", ys(v)).attr("y2", ys(v)).attr("stroke", t.grid);
          g.append("text").attr("x", px - 4).attr("y", ys(v) + 4).attr("font-size", 10).attr("fill", t.muted).attr("text-anchor", "end").text(v);
        });
        range(11).forEach(function (d) {
          g.append("text").attr("x", xs(d)).attr("y", py + ph + 14).attr("font-size", 10).attr("fill", t.muted).attr("text-anchor", "middle").text(d);
        });
        g.append("text").attr("x", px + pw / 2).attr("y", py + ph + 30).attr("font-size", 11).attr("fill", t.muted).attr("text-anchor", "middle").text("degree");
        g.append("text").attr("x", px).attr("y", py - 10).attr("font-size", 11).attr("fill", t.muted).text("CV score (log scale)");
        g.append("path").attr("d", d3.line().x(function (_, d) { return xs(d); }).y(function (v) { return ys(v); })(MEANS))
          .attr("fill", "none").attr("stroke", t.c.purple).attr("stroke-width", 2);
        MEANS.forEach(function (v, d) {
          g.append("circle").attr("cx", xs(d)).attr("cy", ys(v)).attr("r", d === deg ? 6 : 3)
            .attr("fill", d === deg ? t.c.orange : t.c.purple).attr("stroke", d === deg ? t.fg : "none");
        });
        var best = MEANS.indexOf(Math.min.apply(null, MEANS));
        out.set("degree " + deg + ": the 5 validation errors are " + sc.map(function (v) { return v > 99 ? v.toFixed(0) : v.toFixed(3); }).join(", ") +
          "\nmean = " + F.fmt(MEANS[deg], 4) + ",  spread between folds (standard deviation) = " + F.fmt(Math.sqrt(mse(sc, sc.map(function () { return MEANS[deg]; }))), 4) +
          ".   Lowest mean: degree " + best + " (" + F.fmt(MEANS[best], 4) + ").");
      }
      var c = F.controls();
      F.slider(c, "Degree", { min: 0, max: 10, step: 1, value: deg, format: function (v) { return String(v); } }, function (v) { deg = v; draw(); });
      out = F.readout();
      draw();
    }
  });

  // Degree-9 polynomial weights w0…w9 fitted to the 12 training points, for λ = 0 and λ = 10^-6 … 10^0
  // (loss = MSE + λ·Σ_{j≥1} w_j² for L2, MSE + λ·Σ_{j≥1} |w_j| for L1). Computed with NumPy / scikit-learn.
  var REG = {"logs":[-6.0,-5.75,-5.5,-5.25,-5.0,-4.75,-4.5,-4.25,-4.0,-3.75,-3.5,-3.25,-3.0,-2.75,-2.5,-2.25,-2.0,-1.75,-1.5,-1.25,-1.0,-0.75,-0.5,-0.25,0.0],"l2":[[0.004,-3.6648,-3.058,3.7932,20.0137,34.3063,-44.1856,-92.9206,30.2339,63.1211],[-0.0516,-4.2306,-1.2947,13.7312,8.5126,-13.0087,-20.2882,-11.0778,14.7353,16.9104],[-0.061,-4.2045,-0.8721,13.6959,5.7388,-14.0348,-14.6388,-8.0199,11.2058,14.673],[-0.0676,-4.142,-0.5117,13.277,3.3305,-13.9376,-9.6945,-6.1766,8.0915,12.869],[-0.0701,-4.0379,-0.255,12.4681,1.538,-12.918,-5.9348,-4.9693,5.6685,11.0985],[-0.0681,-3.8894,-0.108,11.27,0.3866,-11.11,-3.3944,-4.039,3.9472,9.117],[-0.0624,-3.7043,-0.0522,9.7665,-0.2443,-8.7292,-1.8291,-3.2175,2.7815,6.9027],[-0.0543,-3.5047,-0.0602,8.1588,-0.518,-6.1558,-0.9283,-2.4747,2.0009,4.6619],[-0.0454,-3.3169,-0.107,6.686,-0.5773,-3.8216,-0.4308,-1.8451,1.473,2.6959],[-0.0366,-3.1552,-0.1751,5.4949,-0.5224,-2.0046,-0.157,-1.3534,1.1094,1.2099],[-0.0282,-3.0154,-0.2536,4.59,-0.4157,-0.7537,0.0012,-0.9841,0.8566,0.2402],[-0.0203,-2.8815,-0.3347,3.884,-0.2958,0.028,0.1028,-0.694,0.6851,-0.2867],[-0.0131,-2.7352,-0.4114,3.2721,-0.1847,0.4753,0.1774,-0.4383,0.5765,-0.4746],[-0.0076,-2.566,-0.4745,2.6842,-0.0924,0.7027,0.235,-0.191,0.5112,-0.4249],[-0.0056,-2.3758,-0.5087,2.1086,-0.0227,0.792,0.2719,0.0452,0.4635,-0.2378],[-0.0095,-2.1757,-0.4972,1.5779,0.0223,0.7972,0.277,0.2464,0.4074,-0.0097],[-0.0198,-1.9733,-0.4345,1.1288,0.0423,0.7502,0.2447,0.3865,0.3278,0.1852],[-0.0336,-1.7662,-0.3367,0.7733,0.0407,0.6669,0.1826,0.4524,0.2291,0.3079],[-0.0462,-1.5458,-0.2358,0.5008,0.0241,0.5553,0.11,0.4462,0.1307,0.3502],[-0.0546,-1.3078,-0.1588,0.2935,0.0009,0.4235,0.046,0.3815,0.0523,0.3234],[-0.0596,-1.0616,-0.1122,0.138,-0.0207,0.2861,0.0015,0.2825,0.0026,0.2522],[-0.0649,-0.8273,-0.086,0.0283,-0.034,0.1629,-0.0217,0.1784,-0.0206,0.1669],[-0.0731,-0.6225,-0.0671,-0.0388,-0.0361,0.07,-0.0275,0.0925,-0.0252,0.0925],[-0.0835,-0.4535,-0.0491,-0.0692,-0.0298,0.0126,-0.0232,0.0352,-0.0203,0.0407],[-0.0932,-0.3182,-0.0327,-0.0724,-0.0205,-0.0145,-0.0156,0.0046,-0.013,0.0115],[-0.1002,-0.2135,-0.0201,-0.0605,-0.0124,-0.0216,-0.009,-0.0073,-0.0071,-0.0012]],"l1":[[0.004,-3.6648,-3.058,3.7932,20.0137,34.3063,-44.1856,-92.9206,30.2339,63.1211],[-0.0001,-3.7398,-2.9614,5.0305,19.3832,28.6413,-42.8351,-83.3695,29.3126,57.8337],[-0.0024,-3.7776,-2.9042,5.66,19.0111,25.7434,-42.0449,-78.4664,28.7802,55.1119],[-0.0064,-3.8448,-2.8026,6.7777,18.35,20.5981,-40.641,-69.7606,27.8344,50.2791],[-0.0135,-3.9637,-2.6223,8.7579,17.1771,11.4821,-38.1504,-54.3358,26.1566,41.7163],[-0.0238,-4.1094,-2.3362,11.2247,15.3191,0.0,-34.2476,-34.7656,23.5709,30.792],[-0.0322,-4.0838,-1.9734,11.0565,12.9799,-0.0,-29.5412,-33.8925,20.6673,29.9374],[-0.0568,-4.3101,-1.1835,15.1025,7.8649,-19.4685,-18.9715,-0.0,13.8456,10.718],[-0.0835,-4.2441,-0.058,14.525,0.6414,-18.3901,-4.4936,-0.0,4.9688,9.8844],[-0.0769,-4.1428,-0.0456,13.6854,-0.0,-16.8837,-2.5715,-0.0,3.5044,8.9211],[-0.0685,-3.9686,-0.0,12.2268,-0.9259,-14.2677,-0.0,-0.0,1.5766,7.2726],[-0.052,-3.6707,-0.1684,9.7115,-0.5186,-9.7599,-0.0,-0.0,1.105,4.4945],[-0.028,-3.1831,-0.3829,5.6046,-0.0,-2.4228,0.0,-0.0,0.4524,0.0],[-0.0247,-2.9913,-0.3887,4.2853,-0.0,-0.0,0.0,-1.3192,0.4501,-0.0],[-0.0267,-2.8804,-0.3783,3.9113,-0.0,-0.0,0.0,-0.9579,0.4665,-0.0],[-0.0311,-2.6877,-0.3524,3.231,0.0,-0.0,0.0,-0.0,0.4667,-0.3493],[-0.0497,-2.531,-0.2412,2.8177,0.0,0.0,0.0,-0.0,0.3171,-0.0],[-0.0805,-2.4069,-0.0567,2.5974,0.0,0.0,0.0,0.0,0.0,-0.0],[-0.0902,-2.2291,-0.0332,2.3174,-0.0,0.0,-0.0,0.0,0.0,0.0],[-0.1009,-1.7626,-0.0,1.0949,-0.0,0.6736,-0.0,0.0,-0.0,0.0],[-0.1038,-1.2039,-0.0,0.0,-0.0,0.9775,-0.0,0.0,-0.0,0.0],[-0.1154,-0.7359,-0.0,0.0,-0.0,0.0,-0.0,0.0,-0.0,0.0],[-0.1143,-0.6223,-0.0,0.0,-0.0,0.0,-0.0,0.0,-0.0,0.0],[-0.1124,-0.4204,0.0,-0.0,0.0,0.0,0.0,0.0,0.0,0.0],[-0.1089,-0.0614,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[-0.1083,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]};

  Figs.define("ml4-regularization", {
    title: "Regularization: a penalty on large weights tames a flexible model",
    libs: ["plotly"],
    hint: "A degree-9 polynomial (10 weights) fitted to the same 12 training points as above, with a penalty λ on the size of its weights. Slide λ up from 0: the wild curve calms down, and validation error drops, until too much penalty flattens everything. Switch to L1: weights become exactly zero. (Toy data.)",
    render: function (F) {
      var t = F.t, idx = 12, kind = "l2";
      var st = panels(F, 320, [1.2, 1]), out;
      function lamText(i) { return i === 0 ? "0" : "10^" + REG.logs[i - 1].toFixed(2).replace(".00", "").replace("-", "−"); }
      function draw() {
        var w = REG[kind][idx];
        F.plot(st[0], sineTraces(F, [{ x: GX, y: clip(GX.map(function (x) { return polyEval(w, x); }), -2.4, 2.4), mode: "lines",
          line: { color: t.c.orange, width: 3 }, name: "degree-9 model", hoverinfo: "skip" }]), {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.13, font: { size: 10.5 } },
          margin: { l: 44, r: 8, t: 36, b: 40 }, xaxis: { title: { text: "x" }, range: [0, 1] }, yaxis: { title: { text: "y" }, range: [-2.2, 2.2] }
        });
        var ws = w.slice(1), names = range(9).map(function (j) { return "w" + (j + 1); });
        var big = Math.max.apply(null, ws.map(Math.abs));
        F.plot(st[1], [{ type: "bar", x: names, y: ws, marker: { color: ws.map(function (v) { return Math.abs(v) < 1e-6 ? t.c.gray : v > 0 ? t.c.green : t.c.red; }) },
          hovertemplate: "%{x} = %{y:.3f}<extra></extra>" }], {
          margin: { l: 50, r: 8, t: 36, b: 40 },
          xaxis: { title: { text: "weight (of u, u², …, u⁹)" } },
          yaxis: { title: { text: "value" }, range: [-Math.max(1, big) * 1.1, Math.max(1, big) * 1.1], zeroline: true },
          annotations: [{ xref: "paper", yref: "paper", x: 0, y: 1.1, xanchor: "left", showarrow: false, font: { size: 11, color: t.muted },
            text: "the 9 weights (gray = exactly zero)" }]
        });
        var tr = polyMse(w, G_XTR, G_YTR), va = polyMse(w, G_XVA, G_YVA), zeros = ws.filter(function (v) { return Math.abs(v) < 1e-6; }).length;
        out.set("λ = " + lamText(idx) + " (" + (kind === "l2" ? "L2, penalty λ·Σw²" : "L1, penalty λ·Σ|w|") + ")    training error = " + F.fmt(tr, 4) +
          "    validation error = " + F.fmt(va, 4) + "\n" +
          "Σw² = " + F.fmt(sum(ws.map(function (v) { return v * v; })), 2) + "    Σ|w| = " + F.fmt(sum(ws.map(Math.abs)), 2) + "    weights exactly 0: " + zeros + " of 9");
      }
      var c = F.controls();
      F.slider(c, "λ", { min: 0, max: REG.logs.length, step: 1, value: idx, format: lamText }, function (v) { idx = v; draw(); });
      F.select(c, "Penalty", [["l2", "L2 (ridge, weight decay)"], ["l1", "L1 (lasso)"]], kind, function (v) { kind = v; draw(); });
      out = F.readout();
      draw();
    }
  });
})();
