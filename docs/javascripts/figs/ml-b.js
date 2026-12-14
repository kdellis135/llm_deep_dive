/* Figures for ML Fundamentals ML5–ML7. See AUTHORING.md §5.
 *   ML5 evaluation:    ml5-threshold, ml5-roc, ml5-calibration, ml5-test-noise
 *   ML6 classic tools: ml6-knn, ml6-tree, ml6-forest, ml6-boosting
 *   ML7 unsupervised:  ml7-kmeans, ml7-pca, ml7-embeddings
 * All data are toy data, generated from fixed seeds so the pictures match the text. */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ============================================================ helpers */
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function logit(p) { return Math.log(p / (1 - p)); }
  // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
  function erf(x) {
    var s = x < 0 ? -1 : 1; x = Math.abs(x);
    var k = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * k - 1.453152027) * k) + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k * Math.exp(-x * x);
    return s * y;
  }
  function Phi(x) { return 0.5 * (1 + erf(x / Math.SQRT2)); }
  function pct(v, d) { return (100 * v).toFixed(d == null ? 1 : d) + "%"; }
  function comma(n) { return Math.round(n).toLocaleString("en-US"); }
  function meanOf(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return a.length ? s / a.length : 0; }
  function mse(a, b) { var s = 0; for (var i = 0; i < a.length; i++) { var d = a[i] - b[i]; s += d * d; } return s / a.length; }
  function twoPanels(F, h, wl, wr) {
    var row = F.el("div", "fig-row", null, F.body);
    var a = F.el("div", "fig-stage", null, row); a.style.height = h + "px"; a.style.flex = (wl || 1) + " 1 16rem";
    var b = F.el("div", "fig-stage", null, row); b.style.height = h + "px"; b.style.flex = (wr || 1) + " 1 14rem";
    return [a, b];
  }

  /* Two interleaved classes in the plane (a mixture of Gaussian blobs, as in ESL §2.3).
     Shared by the k-NN and decision-tree figures so the reader compares models on one dataset. */
  var MIX_C = [
    [[-2.0, 1.5], [-0.5, -1.8], [1.2, 0.3], [2.2, 2.2], [-1.3, -0.3]],    // class 0 (blue)
    [[-2.2, -1.6], [0.0, 0.9], [1.5, -1.7], [-0.6, 2.3], [2.4, -0.2]]     // class 1 (orange)
  ];
  function mixture(F, seed, perClass) {
    var r = F.rng(seed), X = [], y = [];
    for (var c = 0; c < 2; c++) {
      for (var i = 0; i < perClass; i++) {
        var m = MIX_C[c][Math.floor(r() * 5)];
        X.push([m[0] + 0.6 * F.randn(r), m[1] + 0.6 * F.randn(r)]);
        y.push(c);
      }
    }
    return { X: X, y: y };
  }

  /* Noisy sine data shared by the random-forest and boosting figures (and the NumPy snippet's idea). */
  function sineData(F, seed, n) {
    var r = F.rng(seed), x = [], y = [];
    for (var i = 0; i < n; i++) x.push(6 * r());
    x.sort(function (a, b) { return a - b; });
    for (i = 0; i < n; i++) y.push(Math.sin(x[i]) + 0.3 * F.randn(r));
    return { x: x, y: y };
  }

  /* ============================================================ ML5 */

  Figs.define("ml5-threshold", {
    title: "A threshold turns scores into decisions, and decides every metric",
    libs: ["plotly"],
    hint: "Drag the threshold: everything to its right is flagged positive. Then set the positives to 1%: accuracy stays high while precision collapses. (Toy scores, not a real model.)",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var r = F.rng(5), NEG = [], POS = [];
      for (var i = 0; i < 4000; i++) {
        NEG.push(sigmoid(-1.3 + 1.1 * F.randn(r)));
        POS.push(sigmoid(1.3 + 1.1 * F.randn(r)));
      }
      var thr = 0.5, prev = 0.1, N = 10000;
      var st = twoPanels(F, 300, 1.5, 1);

      function fracAbove(a, c) { var k = 0; for (var i = 0; i < a.length; i++) if (a[i] >= c) k++; return k / a.length; }
      function shapes() {
        return [
          { type: "rect", xref: "x", yref: "paper", x0: thr, x1: 1, y0: 0, y1: 1, fillcolor: F.alpha(t.c.red, 0.06), line: { width: 0 } },
          { type: "line", xref: "x", yref: "paper", x0: thr, x1: thr, y0: 0, y1: 1, line: { color: t.fg, width: 2 } }
        ];
      }
      function notes() {
        return [
          { xref: "x", yref: "paper", x: thr, y: 1.0, xanchor: "right", yanchor: "top", text: "← predicted negative ", showarrow: false, font: { size: 11, color: t.muted } },
          { xref: "x", yref: "paper", x: thr, y: 1.0, xanchor: "left", yanchor: "top", text: " predicted positive →", showarrow: false, font: { size: 11, color: t.muted } }
        ];
      }
      var hist = function (data, name, col) {
        return { type: "histogram", x: data, name: name, histnorm: "percent", xbins: { start: 0, end: 1.0001, size: 0.04 },
          marker: { color: F.alpha(col, 0.55), line: { color: col, width: 1 } }, hovertemplate: "score %{x}<br>%{y:.1f}% of class<extra>" + name + "</extra>" };
      };
      var p1 = F.plot(st[0], [hist(NEG, "actual negatives", t.c.blue), hist(POS, "actual positives", t.c.orange)], {
        barmode: "overlay", showlegend: true, legend: { orientation: "h", x: 0, y: -0.22 },
        margin: { l: 50, r: 10, t: 24, b: 40 },
        xaxis: { title: { text: "model score (predicted probability of positive)" }, range: [0, 1] },
        yaxis: { title: { text: "% of each class" } },
        shapes: shapes(), annotations: notes()
      });

      function counts() {
        var nPos = Math.round(prev * N), nNeg = N - nPos;
        var tp = Math.round(fracAbove(POS, thr) * nPos), fp = Math.round(fracAbove(NEG, thr) * nNeg);
        return { tp: tp, fn: nPos - tp, fp: fp, tn: nNeg - fp, nPos: nPos, nNeg: nNeg };
      }
      function drawMatrix() {
        var c = counts();
        var ann = [["Predicted +", "Actual +", "TP", c.tp], ["Predicted −", "Actual +", "FN", c.fn],
          ["Predicted +", "Actual −", "FP", c.fp], ["Predicted −", "Actual −", "TN", c.tn]].map(function (a) {
          return { x: a[0], y: a[1], text: a[2] + "<br><b>" + comma(a[3]) + "</b>", showarrow: false, font: { size: 14, color: t.fg } };
        });
        return F.plot(st[1], [{
          type: "heatmap", x: ["Predicted +", "Predicted −"], y: ["Actual +", "Actual −"], z: [[1, 0], [0, 1]],
          zmin: 0, zmax: 1, showscale: false, xgap: 4, ygap: 4, hoverinfo: "skip",
          colorscale: [[0, F.alpha(t.c.red, 0.28)], [1, F.alpha(t.c.green, 0.28)]]
        }], {
          margin: { l: 70, r: 10, t: 24, b: 40 },
          xaxis: { side: "top", showgrid: false, zeroline: false, fixedrange: true },
          yaxis: { autorange: "reversed", showgrid: false, zeroline: false, fixedrange: true },
          annotations: ann
        }).then(function () { return c; });
      }
      var c = F.controls();
      F.slider(c, "Threshold", { min: 0.02, max: 0.98, step: 0.01, value: thr, format: function (v) { return v.toFixed(2); } },
        function (v) { thr = v; P.relayout(st[0], { shapes: shapes(), annotations: notes() }); upd(); });
      F.select(c, "Positives", [["0.5", "50% of cases"], ["0.1", "10% of cases"], ["0.01", "1% of cases"]], "0.1",
        function (v) { prev = parseFloat(v); upd(); });
      var out = F.readout();
      function upd() {
        return drawMatrix().then(function (k) {
          var acc = (k.tp + k.tn) / N, prec = k.tp + k.fp ? k.tp / (k.tp + k.fp) : NaN, rec = k.tp / k.nPos;
          var f1 = prec + rec ? 2 * prec * rec / (prec + rec) : 0;
          out.set(comma(N) + " test cases, " + comma(k.nPos) + " of them positive.\n" +
            "accuracy  = (TP+TN)/all  = " + comma(k.tp + k.tn) + "/" + comma(N) + " = " + F.fmt(acc, 3) +
            "     (always answering \"negative\" scores " + F.fmt(k.nNeg / N, 3) + ")\n" +
            "precision = TP/(TP+FP)   = " + comma(k.tp) + "/" + comma(k.tp + k.fp) + " = " + (isFinite(prec) ? F.fmt(prec, 3) : "undefined (nothing flagged)") + "\n" +
            "recall    = TP/(TP+FN)   = " + comma(k.tp) + "/" + comma(k.nPos) + " = " + F.fmt(rec, 3) + "\n" +
            "F1        = 2·P·R/(P+R)  = " + F.fmt(f1, 3));
        });
      }
      return Promise.all([p1, upd()]);
    }
  });

  Figs.define("ml5-roc", {
    title: "The ROC curve: every threshold at once",
    libs: ["plotly"],
    hint: "Lower the class separation until the curve sinks to the diagonal (a coin flip, AUC 0.5). Move the threshold to slide the dot along the curve. Set positives to 1%: the ROC curve doesn't change, but the precision–recall curve drops. (Toy model: scores are two overlapping bell curves.)",
    render: function (F) {
      var t = F.t;
      var sep = 2, thr = 0.5, prev = 0.1;
      var st = twoPanels(F, 320, 1, 1);
      var CS = F.linspace(-9, 9, 241);
      function rates(c) { return { tpr: 1 - Phi(c - sep / 2), fpr: 1 - Phi(c + sep / 2) }; }
      function prec(r) { var a = prev * r.tpr, b = (1 - prev) * r.fpr; return a + b > 0 ? a / (a + b) : 1; }
      function draw() {
        var roc = CS.map(rates).reverse();      // from (0,0) to (1,1)
        var fx = roc.map(function (q) { return q.fpr; }), fy = roc.map(function (q) { return q.tpr; });
        var auc = Phi(sep / Math.SQRT2);
        var cur = rates(logit(thr));
        // precision–recall curve and its area (average precision), by the trapezoid rule over recall
        var pr = roc.map(function (q) { return { r: q.tpr, p: prec(q) }; }).filter(function (q) { return q.r > 1e-4; });
        var ap = 0;
        for (var i = 1; i < pr.length; i++) ap += (pr[i].r - pr[i - 1].r) * (pr[i].p + pr[i - 1].p) / 2;
        ap += pr.length ? pr[0].r * pr[0].p : 0;
        var p1 = F.plot(st[0], [
          { x: [0, 1], y: [0, 1], mode: "lines", line: { color: t.faint, dash: "dash", width: 1.5 }, hoverinfo: "skip" },
          { x: fx, y: fy, mode: "lines", fill: "tozeroy", fillcolor: F.alpha(t.c.blue, 0.12), line: { color: t.c.blue, width: 3 },
            hovertemplate: "FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>" },
          { x: [cur.fpr], y: [cur.tpr], mode: "markers", marker: { size: 13, color: t.c.orange, line: { color: t.fg, width: 1.5 } },
            hovertemplate: "threshold " + thr.toFixed(2) + "<br>FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>" }
        ], {
          margin: { l: 52, r: 12, t: 30, b: 46 },
          title: { text: "ROC curve · AUC = " + auc.toFixed(3), font: { size: 13, color: t.fg }, x: 0.02, xanchor: "left", y: 0.98 },
          xaxis: { title: { text: "false positive rate (FPR)" }, range: [-0.01, 1.01], dtick: 0.2 },
          yaxis: { title: { text: "true positive rate (recall)" }, range: [-0.01, 1.03], dtick: 0.2 },
          annotations: [{ x: 0.62, y: 0.5, text: "random guessing", showarrow: false, textangle: -38, font: { size: 11, color: t.muted } }]
        });
        var p2 = F.plot(st[1], [
          { x: [0, 1], y: [prev, prev], mode: "lines", line: { color: t.faint, dash: "dash", width: 1.5 }, hoverinfo: "skip" },
          { x: pr.map(function (q) { return q.r; }), y: pr.map(function (q) { return q.p; }), mode: "lines", line: { color: t.c.purple, width: 3 },
            hovertemplate: "recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>" },
          { x: [cur.tpr], y: [prec(cur)], mode: "markers", marker: { size: 13, color: t.c.orange, line: { color: t.fg, width: 1.5 } }, hoverinfo: "skip" }
        ], {
          margin: { l: 52, r: 12, t: 30, b: 46 },
          title: { text: "Precision–recall · area = " + ap.toFixed(3), font: { size: 13, color: t.fg }, x: 0.02, xanchor: "left", y: 0.98 },
          xaxis: { title: { text: "recall" }, range: [-0.01, 1.01], dtick: 0.2 },
          yaxis: { title: { text: "precision" }, range: [-0.01, 1.03], dtick: 0.2 },
          annotations: [{ x: 0.98, y: prev, xanchor: "right", yanchor: "bottom", text: "random guessing = " + pct(prev, 0) + " positives", showarrow: false, font: { size: 11, color: t.muted } }]
        });
        out.set("AUC = " + auc.toFixed(3) + ": a randomly chosen positive gets a higher score than a randomly chosen negative " + pct(auc) + " of the time.\n" +
          "At threshold " + thr.toFixed(2) + ":  TPR (recall) = " + cur.tpr.toFixed(3) + "   FPR = " + cur.fpr.toFixed(3) +
          "   precision = " + prec(cur).toFixed(3) + "  (with " + pct(prev, 0) + " positives)");
        return Promise.all([p1, p2]);
      }
      var c = F.controls();
      F.slider(c, "Class separation", { min: 0, max: 4, step: 0.1, value: sep, format: function (v) { return v.toFixed(1); } }, function (v) { sep = v; draw(); });
      F.slider(c, "Threshold", { min: 0.02, max: 0.98, step: 0.01, value: thr, format: function (v) { return v.toFixed(2); } }, function (v) { thr = v; draw(); });
      F.select(c, "Positives", [["0.5", "50%"], ["0.1", "10%"], ["0.01", "1%"]], "0.1", function (v) { prev = parseFloat(v); draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("ml5-calibration", {
    title: "Calibration: when the model says 90%, is it right 90% of the time?",
    libs: ["plotly"],
    hint: "This toy model's raw scores are overconfident (as modern neural networks often are). Raise the temperature T until the dots sit on the diagonal: the error (ECE) and the cross-entropy both drop, while accuracy doesn't change.",
    render: function (F) {
      var t = F.t;
      var r = F.rng(11), Z = [], Y = [];
      for (var i = 0; i < 6000; i++) { var z = 1.6 * F.randn(r); Z.push(z); Y.push(r() < sigmoid(z) ? 1 : 0); }
      var K = 2.5, T = 1, B = 10;      // the model's logit is 2.5× too large; T divides it (temperature scaling)
      var stage = F.stage(380);
      function draw() {
        var p = Z.map(function (z) { return sigmoid(K * z / T); });
        var cnt = [], sp = [], sy = [];
        for (var b = 0; b < B; b++) { cnt.push(0); sp.push(0); sy.push(0); }
        var ce = 0, right = 0;
        for (var i = 0; i < p.length; i++) {
          var k = Math.min(B - 1, Math.floor(p[i] * B));
          cnt[k]++; sp[k] += p[i]; sy[k] += Y[i];
          var q = Math.min(1 - 1e-12, Math.max(1e-12, p[i]));
          ce -= Y[i] ? Math.log(q) : Math.log(1 - q);
          if ((p[i] >= 0.5 ? 1 : 0) === Y[i]) right++;
        }
        ce /= p.length;
        var conf = [], freq = [], size = [], ece = 0, gaps = [];
        for (b = 0; b < B; b++) {
          if (!cnt[b]) continue;
          var mc = sp[b] / cnt[b], mf = sy[b] / cnt[b];
          conf.push(mc); freq.push(mf); size.push(6 + 22 * Math.sqrt(cnt[b] / p.length));
          ece += cnt[b] / p.length * Math.abs(mc - mf);
          gaps.push({ type: "line", xref: "x", yref: "y", x0: mc, x1: mc, y0: mc, y1: mf, line: { color: F.alpha(t.c.red, 0.8), width: 3 } });
        }
        var top = B - 1, topTxt = "";
        if (cnt[top]) topTxt = "When it says 90–100% (" + comma(cnt[top]) + " cases, average " + pct(sp[top] / cnt[top], 0) + "), it is right " + pct(sy[top] / cnt[top], 0) + " of the time.";
        out.set("T = " + T.toFixed(2) + "   ECE (average gap) = " + ece.toFixed(3) + "   cross-entropy = " + ce.toFixed(3) + " nats   accuracy = " + pct(right / p.length) + "\n" + topTxt);
        return F.plot(stage, [
          { x: [0, 1], y: [0, 1], mode: "lines", line: { color: t.faint, dash: "dash", width: 1.5 }, hoverinfo: "skip", xaxis: "x", yaxis: "y" },
          { x: conf, y: freq, mode: "lines+markers", line: { color: t.c.blue, width: 2 }, marker: { size: size, color: t.c.blue, line: { color: t.bg, width: 1 } },
            hovertemplate: "said %{x:.2f} on average<br>actually positive %{y:.2f}<extra></extra>", xaxis: "x", yaxis: "y" },
          { type: "histogram", x: p, xbins: { start: 0, end: 1.0001, size: 0.1 }, marker: { color: F.alpha(t.c.blue, 0.45), line: { color: t.c.blue, width: 1 } },
            hovertemplate: "%{y} predictions<extra></extra>", xaxis: "x", yaxis: "y2" }
        ], {
          margin: { l: 56, r: 14, t: 12, b: 46 },
          xaxis: { title: { text: "predicted probability (the model's confidence)" }, range: [0, 1], dtick: 0.1, anchor: "y2" },
          yaxis: { title: { text: "fraction actually positive" }, range: [0, 1], dtick: 0.2, domain: [0.34, 1] },
          yaxis2: { title: { text: "count" }, domain: [0, 0.24], rangemode: "tozero" },
          shapes: gaps,
          annotations: [
            { x: 0.22, y: 0.13, xref: "x", yref: "y", text: "perfectly calibrated", showarrow: false, textangle: -33, font: { size: 11, color: t.muted } },
            { x: 0.02, y: 0.97, xref: "x", yref: "y", xanchor: "left", text: "red bars = gap between confidence and reality", showarrow: false, font: { size: 11, color: t.c.red } }
          ]
        });
      }
      var c = F.controls();
      F.slider(c, "Temperature T", { min: 0.5, max: 5, step: 0.05, value: T, format: function (v) { return v.toFixed(2); } }, function (v) { T = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("ml5-test-noise", {
    title: "A small test set gives a noisy score",
    libs: ["plotly"],
    hint: "The same model (its true accuracy is set by the slider) is scored on 30 different random test sets. Shrink the test set and watch the scores scatter. Press the button to draw 30 new test sets.",
    render: function (F) {
      var t = F.t;
      var NS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];
      var ni = 2, p = 0.8, seed = 1;
      var st = twoPanels(F, 300, 1, 1);
      function margin(n) { return 1.96 * Math.sqrt(p * (1 - p) / n); }
      function draw() {
        var n = NS[ni], m = margin(n);
        var xs = []; for (var k = 10; k <= 10000; k *= 1.12) xs.push(k);
        var p1 = F.plot(st[0], [
          { x: xs, y: xs.map(function (v) { return 100 * margin(v); }), mode: "lines", line: { color: t.c.blue, width: 3 },
            hovertemplate: "n = %{x:.0f}<br>± %{y:.1f} points<extra></extra>" },
          { x: [n], y: [100 * m], mode: "markers+text", marker: { size: 12, color: t.c.orange, line: { color: t.fg, width: 1.5 } },
            text: ["±" + (100 * m).toFixed(1)], textposition: "top right", textfont: { color: t.fg }, hoverinfo: "skip" }
        ], {
          margin: { l: 56, r: 12, t: 16, b: 46 },
          xaxis: { type: "log", title: { text: "test-set size n (log scale)" }, range: [1, 4] },
          yaxis: { title: { text: "95% margin (± accuracy points)" }, rangemode: "tozero" }
        });
        var r = F.rng(1000 * seed + ni), acc = [];
        for (var s = 0; s < 30; s++) { var k2 = 0; for (var i = 0; i < n; i++) if (r() < p) k2++; acc.push(k2 / n); }
        var lo = Math.max(0, p - 0.3), hi = Math.min(1, p + 0.3);
        var p2 = F.plot(st[1], [
          { x: [0, 31], y: [p, p], mode: "lines", line: { color: t.c.green, width: 2 }, hoverinfo: "skip" },
          { x: acc.map(function (_, j) { return j + 1; }), y: acc, mode: "markers", marker: { size: 9, color: t.c.orange, line: { color: t.fg, width: 1 } },
            hovertemplate: "test set %{x}: accuracy %{y:.3f}<extra></extra>" }
        ], {
          margin: { l: 56, r: 12, t: 30, b: 46 },
          xaxis: { title: { text: "30 different test sets of size " + comma(n) }, range: [0, 31], showticklabels: false, zeroline: false },
          yaxis: { title: { text: "measured accuracy" }, range: [lo, hi], tickformat: ".0%" },
          shapes: [{ type: "rect", xref: "paper", x0: 0, x1: 1, y0: p - m, y1: p + m, fillcolor: F.alpha(t.c.green, 0.12), line: { width: 0 } }],
          annotations: [{ xref: "paper", yref: "paper", x: 0, y: 1.01, xanchor: "left", yanchor: "bottom", text: "green band = true accuracy ± 95% margin", showarrow: false, font: { size: 11, color: t.c.green } }]
        });
        var mn = Math.min.apply(null, acc), mx = Math.max.apply(null, acc);
        out.set("n = " + comma(n) + " questions, true accuracy " + pct(p, 0) + ":  95% margin = ±" + (100 * m).toFixed(1) + " points.\n" +
          "These 30 test sets measured anywhere from " + pct(mn) + " to " + pct(mx) + ". Halving the margin takes 4× more questions.");
        return Promise.all([p1, p2]);
      }
      var c = F.controls();
      F.slider(c, "Test-set size", { min: 0, max: NS.length - 1, step: 1, value: ni, format: function (v) { return comma(NS[v]); } }, function (v) { ni = v; draw(); });
      F.slider(c, "True accuracy", { min: 0.5, max: 0.99, step: 0.01, value: p, format: function (v) { return pct(v, 0); } }, function (v) { p = v; draw(); });
      F.button(c, "Draw 30 new test sets", function () { seed++; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* ============================================================ ML6 */

  Figs.define("ml6-knn", {
    title: "k-nearest neighbours: small k memorizes, large k blurs",
    libs: ["plotly"],
    hint: "Slide k. At k = 1 every training point owns an island (100% training accuracy, worse on new data). Very large k washes out real structure. The best test accuracy is in between. (Toy data: two interleaved classes.)",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var tr = mixture(F, 21, 80), te = mixture(F, 22, 500);
      var KMAX = 79, G = 81, lo = -4.2, hi = 4.2;
      var gx = F.linspace(lo, hi, G);
      function sortedLabels(q, skipSelf) {
        var d = tr.X.map(function (p, i) { var a = p[0] - q[0], b = p[1] - q[1]; return [a * a + b * b, tr.y[i]]; });
        d.sort(function (a, b) { return a[0] - b[0]; });
        var out = new Uint8Array(KMAX);
        for (var i = 0; i < KMAX; i++) out[i] = d[i][1];
        return out;
      }
      function prefix(lbl) { var c = new Uint16Array(KMAX + 1); for (var i = 0; i < KMAX; i++) c[i + 1] = c[i] + lbl[i]; return c; }
      var gridC = [], trC = tr.X.map(function (q) { return prefix(sortedLabels(q)); }), teC = te.X.map(function (q) { return prefix(sortedLabels(q)); });
      for (var j = 0; j < G; j++) { var rowc = []; for (var i = 0; i < G; i++) rowc.push(prefix(sortedLabels([gx[i], gx[j]]))); gridC.push(rowc); }
      function vote(c, k) { return 2 * c[k] > k ? 1 : 0; }
      function acc(C, y, k) { var s = 0; for (var i = 0; i < C.length; i++) if (vote(C[i], k) === y[i]) s++; return s / C.length; }
      var KS = []; for (var k = 1; k <= KMAX; k += 2) KS.push(k);
      var trAcc = KS.map(function (k) { return acc(trC, tr.y, k); }), teAcc = KS.map(function (k) { return acc(teC, te.y, k); });
      var best = 0; teAcc.forEach(function (a, i) { if (a > teAcc[best]) best = i; });
      var K = 1, showTest = false;
      var st = twoPanels(F, 340, 1.25, 1);
      var cls = [t.c.blue, t.c.orange];
      function regions() {
        return { type: "heatmap", x: gx, y: gx, z: gridC.map(function (row) { return row.map(function (c) { return vote(c, K); }); }),
          zmin: 0, zmax: 1, showscale: false, hoverinfo: "skip", zsmooth: false,
          colorscale: [[0, F.alpha(t.c.blue, t.dark ? 0.28 : 0.2)], [1, F.alpha(t.c.orange, t.dark ? 0.28 : 0.2)]] };
      }
      function pts(d, test) {
        return [0, 1].map(function (c) {
          var idx = []; d.y.forEach(function (v, i) { if (v === c) idx.push(i); });
          return { x: idx.map(function (i) { return d.X[i][0]; }), y: idx.map(function (i) { return d.X[i][1]; }), mode: "markers",
            name: (test ? "test " : "train ") + (c ? "orange" : "blue"), hoverinfo: "skip", visible: test ? showTest : true,
            marker: test ? { size: 5, color: F.alpha(cls[c], 0.0), line: { color: cls[c], width: 1 } } :
              { size: 7, color: cls[c], line: { color: t.bg, width: 1 } } };
        });
      }
      function drawLeft() {
        return F.plot(st[0], [regions()].concat(pts(tr, false), pts(te, true)), {
          margin: { l: 40, r: 10, t: 10, b: 40 },
          xaxis: { title: { text: "feature x₁" }, range: [lo, hi], zeroline: false, constrain: "domain" },
          yaxis: { title: { text: "feature x₂" }, range: [lo, hi], zeroline: false, scaleanchor: "x" }
        });
      }
      function drawRight() {
        var ki = (K - 1) / 2;
        return F.plot(st[1], [
          { x: KS, y: trAcc, mode: "lines", name: "training accuracy", line: { color: t.c.blue, width: 2.5 } },
          { x: KS, y: teAcc, mode: "lines", name: "test accuracy", line: { color: t.c.orange, width: 2.5 } },
          { x: [K, K], y: [trAcc[ki], teAcc[ki]], mode: "markers", marker: { size: 11, color: [t.c.blue, t.c.orange], line: { color: t.fg, width: 1.5 } }, hoverinfo: "skip", showlegend: false }
        ], {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.12 },
          margin: { l: 50, r: 10, t: 30, b: 40 },
          xaxis: { title: { text: "k  (← wiggly · smooth →)" }, range: [0, KMAX + 1] },
          yaxis: { title: { text: "accuracy" }, tickformat: ".0%", range: [0.6, 1.01] }
        });
      }
      function upd() {
        var ki = (K - 1) / 2;
        out.set("k = " + K + ":  training accuracy " + pct(trAcc[ki]) + "   test accuracy " + pct(teAcc[ki]) +
          "\nBest test accuracy on this data: " + pct(teAcc[best]) + " at k = " + KS[best] + ".  (" + tr.y.length + " training points, " + te.y.length + " test points)");
      }
      var c = F.controls();
      F.slider(c, "k", { min: 1, max: KMAX, step: 2, value: K, format: function (v) { return String(v); } }, function (v) { K = v; drawLeft(); drawRight(); upd(); });
      F.toggle(c, "Show test points", false, function (on) { showTest = on; P.restyle(st[0], { visible: on }, [3, 4]); });
      var out = F.readout();
      upd();
      return Promise.all([drawLeft(), drawRight()]);
    }
  });

  /* CART for two features with Gini impurity, grown greedily to maxDepth. */
  function growTree(X, y, idx, depth, maxDepth) {
    var n = idx.length, n1 = 0;
    idx.forEach(function (i) { n1 += y[i]; });
    var p1 = n ? n1 / n : 0;
    var node = { n: n, n1: n1, cls: 2 * n1 > n ? 1 : 0, gini: 1 - p1 * p1 - (1 - p1) * (1 - p1), depth: depth };
    if (depth >= maxDepth || n1 === 0 || n1 === n) return node;
    var best = null;
    for (var f = 0; f < 2; f++) {
      var s = idx.slice().sort(function (a, b) { return X[a][f] - X[b][f]; });
      var l1 = 0;
      for (var i = 0; i < n - 1; i++) {
        l1 += y[s[i]];
        var a = X[s[i]][f], b = X[s[i + 1]][f];
        if (a === b) continue;
        var nl = i + 1, nr = n - nl, r1 = n1 - l1;
        var gl = 1 - Math.pow(l1 / nl, 2) - Math.pow(1 - l1 / nl, 2), gr = 1 - Math.pow(r1 / nr, 2) - Math.pow(1 - r1 / nr, 2);
        var score = (nl * gl + nr * gr) / n;
        if (!best || score < best.score - 1e-12) best = { score: score, f: f, thr: (a + b) / 2, left: s.slice(0, nl), right: s.slice(nl) };
      }
    }
    if (!best || best.score >= node.gini - 1e-12) return node;
    node.f = best.f; node.thr = best.thr;
    node.left = growTree(X, y, best.left, depth + 1, maxDepth);
    node.right = growTree(X, y, best.right, depth + 1, maxDepth);
    return node;
  }
  function treePredict(node, q, D) {
    while (node.left && node.depth < D) node = q[node.f] < node.thr ? node.left : node.right;
    return node.cls;
  }

  Figs.define("ml6-tree", {
    title: "A decision tree is a stack of yes/no questions that cuts the plane into boxes",
    libs: ["plotly", "d3"],
    hint: "Raise the depth. Each extra level asks one more question per box and splits it in two (always along an axis). Shallow trees underfit; deep trees carve tiny boxes around single points. Same toy data as the k-NN figure.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var tr = mixture(F, 21, 80), te = mixture(F, 22, 500);
      var MAXD = 8, D = 2, lo = -4.2, hi = 4.2;
      var root = growTree(tr.X, tr.y, tr.X.map(function (_, i) { return i; }), 0, MAXD);
      var cls = [t.c.blue, t.c.orange];
      var st = twoPanels(F, 340, 1, 1.15);
      var NAMES = ["x₁", "x₂"];
      function boxes(node, b, out) {
        if (!node.left || node.depth >= D) { out.push({ b: b, node: node }); return out; }
        var L = b.slice(), R = b.slice();
        if (node.f === 0) { L[1] = node.thr; R[0] = node.thr; } else { L[3] = node.thr; R[2] = node.thr; }
        boxes(node.left, L, out); boxes(node.right, R, out);
        return out;
      }
      function accOf(d) { var s = 0; d.X.forEach(function (q, i) { if (treePredict(root, q, D) === d.y[i]) s++; }); return s / d.y.length; }
      function drawLeft() {
        var bx = boxes(root, [lo, hi, lo, hi], []);
        var shapes = bx.map(function (o) {
          return { type: "rect", x0: o.b[0], x1: o.b[1], y0: o.b[2], y1: o.b[3], layer: "below",
            fillcolor: F.alpha(cls[o.node.cls], t.dark ? 0.26 : 0.18), line: { color: t.faint, width: 1 } };
        });
        var tr0 = [0, 1].map(function (c) {
          var idx = []; tr.y.forEach(function (v, i) { if (v === c) idx.push(i); });
          return { x: idx.map(function (i) { return tr.X[i][0]; }), y: idx.map(function (i) { return tr.X[i][1]; }), mode: "markers", hoverinfo: "skip",
            marker: { size: 7, color: cls[c], line: { color: t.bg, width: 1 } } };
        });
        out.set("depth " + D + ":  " + bx.length + " leaves (boxes)   training accuracy " + pct(accOf(tr)) + "   test accuracy " + pct(accOf(te)));
        return F.plot(st[0], tr0, {
          margin: { l: 40, r: 10, t: 10, b: 40 }, shapes: shapes,
          xaxis: { title: { text: "feature x₁" }, range: [lo, hi], zeroline: false, constrain: "domain" },
          yaxis: { title: { text: "feature x₂" }, range: [lo, hi], zeroline: false, scaleanchor: "x" }
        });
      }
      var W = 440, H = 340;
      var svg = F.svg(st[1], W, H);
      function drawTree() {
        svg.selectAll("*").remove();
        var h = d3.hierarchy(root, function (n) { return n.left && n.depth < D ? [n.left, n.right] : null; });
        var leaves = h.leaves().length;
        d3.tree().size([W - 40, H - 100])(h);
        var g = svg.append("g").attr("transform", "translate(20,52)");
        var showText = function (n) { return D <= 3 || n.depth < 2; };
        g.selectAll("path").data(h.links()).enter().append("path")
          .attr("d", d3.linkVertical().x(function (d) { return d.x; }).y(function (d) { return d.y; }))
          .attr("fill", "none").attr("stroke", t.faint).attr("stroke-width", 1.5);
        if (h.children) {
          [["yes", h.children[0]], ["no", h.children[1]]].forEach(function (a) {
            g.append("text").attr("x", (h.x + a[1].x) / 2 + (a[0] === "yes" ? -10 : 10)).attr("y", (h.y + a[1].y) / 2)
              .attr("text-anchor", a[0] === "yes" ? "end" : "start").attr("font-size", 13).attr("fill", t.muted).text(a[0]);
          });
        }
        var nodes = g.selectAll("g.n").data(h.descendants()).enter().append("g").attr("class", "n")
          .attr("transform", function (d) { return "translate(" + d.x + "," + d.y + ")"; });
        var rLeaf = Math.max(3, Math.min(13, (W - 40) / leaves / 2.6));
        nodes.each(function (d) {
          var s = d3.select(this), n = d.data;
          if (d.children) {
            if (showText(d)) {
              var label = NAMES[n.f] + " < " + n.thr.toFixed(2) + " ?";
              var w = label.length * 8.2 + 12;
              s.append("rect").attr("x", -w / 2).attr("y", -13).attr("width", w).attr("height", 25).attr("rx", 6)
                .attr("fill", t.bg).attr("stroke", t.c.purple).attr("stroke-width", 1.3);
              s.append("text").attr("y", 5).attr("text-anchor", "middle").attr("font-size", 13.5).attr("fill", t.fg).attr("font-family", t.mono).text(label);
            } else {
              s.append("circle").attr("r", 3.5).attr("fill", t.c.purple);
            }
          } else {
            s.append("circle").attr("r", rLeaf).attr("fill", F.alpha(cls[n.cls], 0.85)).attr("stroke", t.bg).attr("stroke-width", 1);
            if (leaves <= 8) {
              s.append("text").attr("y", rLeaf + 16).attr("text-anchor", "middle").attr("font-size", 13).attr("fill", t.muted)
                .text((n.n - n.n1) + " · " + n.n1);
            }
          }
          s.append("title").text(d.children ? "question: " + NAMES[n.f] + " < " + n.thr.toFixed(2) + "  (" + n.n + " points, Gini " + n.gini.toFixed(3) + ")"
            : "leaf: predicts " + (n.cls ? "orange" : "blue") + "  (" + (n.n - n.n1) + " blue, " + n.n1 + " orange)");
        });
        svg.append("text").attr("x", W / 2).attr("y", 18).attr("text-anchor", "middle").attr("font-size", 13).attr("fill", t.muted)
          .text(leaves <= 8 ? "leaf labels: (blue · orange) training points" : "hover a node for its question and counts");
      }
      var c = F.controls();
      F.slider(c, "Max depth", { min: 1, max: MAXD, step: 1, value: D, format: function (v) { return String(v); } }, function (v) { D = v; drawLeft(); drawTree(); });
      var out = F.readout();
      drawTree();
      return drawLeft();
    }
  });

  /* Regression tree on sorted 1-D data, grown until leaves have minLeaf points (or depth 24). */
  function regTree(x, y, minLeaf, depth) {
    var n = x.length, s = 0, i;
    for (i = 0; i < n; i++) s += y[i];
    var node = { val: s / n };
    if (n < 2 * minLeaf || depth > 24 || x[0] === x[n - 1]) return node;
    var best = null, ls = 0, lq = 0, tq = 0;
    for (i = 0; i < n; i++) tq += y[i] * y[i];
    for (i = 0; i < n - 1; i++) {
      ls += y[i]; lq += y[i] * y[i];
      if (i + 1 < minLeaf || n - i - 1 < minLeaf || x[i] === x[i + 1]) continue;
      var nl = i + 1, nr = n - nl, rs = s - ls, rq = tq - lq;
      var sse = (lq - ls * ls / nl) + (rq - rs * rs / nr);
      if (!best || sse < best.sse) best = { sse: sse, k: nl, thr: (x[i] + x[i + 1]) / 2 };
    }
    if (!best) return node;
    node.thr = best.thr;
    node.left = regTree(x.slice(0, best.k), y.slice(0, best.k), minLeaf, depth + 1);
    node.right = regTree(x.slice(best.k), y.slice(best.k), minLeaf, depth + 1);
    return node;
  }
  function regPredict(node, q) { while (node.left) node = q < node.thr ? node.left : node.right; return node.val; }

  Figs.define("ml6-forest", {
    title: "Bagging: many wiggly trees, averaged, give a smooth and accurate fit",
    libs: ["plotly"],
    hint: "Each thin grey line is one deep tree trained on a bootstrap sample (a random resample of the data). Each one overfits in its own way. Increase the number of trees: their average (orange) settles down and its test error drops. (Toy data: a sine wave plus noise.)",
    render: function (F) {
      var t = F.t;
      var d = sineData(F, 7, 80), te = sineData(F, 8, 400);
      var gx = F.linspace(0, 6, 301), NT = 100, SHOW = 6;
      var r = F.rng(99), G = [], TE = [];
      for (var b = 0; b < NT; b++) {
        var pairs = [];
        for (var i = 0; i < d.x.length; i++) { var j = Math.floor(r() * d.x.length); pairs.push([d.x[j], d.y[j]]); }
        pairs.sort(function (u, v) { return u[0] - v[0]; });
        var tree = regTree(pairs.map(function (p) { return p[0]; }), pairs.map(function (p) { return p[1]; }), 1, 0);
        G.push(gx.map(function (q) { return regPredict(tree, q); }));
        TE.push(te.x.map(function (q) { return regPredict(tree, q); }));
      }
      var B = 30, showTrees = true;
      var stage = F.stage(340);
      function avg(rows, m) { var o = rows[0].map(function () { return 0; }); for (var k = 0; k < m; k++) for (var i = 0; i < o.length; i++) o[i] += rows[k][i] / m; return o; }
      function draw() {
        var traces = [];
        for (var k = 0; k < SHOW; k++) traces.push({ x: gx, y: G[k], mode: "lines", line: { color: F.alpha(t.muted, 0.55), width: 1, shape: "hv" }, hoverinfo: "skip", visible: showTrees, name: "single trees", showlegend: k === 0 });
        traces.push({ x: gx, y: gx.map(Math.sin), mode: "lines", name: "true curve sin(x)", line: { color: t.c.green, width: 2, dash: "dash" }, hoverinfo: "skip" });
        traces.push({ x: d.x, y: d.y, mode: "markers", name: "training data", marker: { size: 6, color: F.alpha(t.c.blue, 0.8) }, hoverinfo: "skip" });
        traces.push({ x: gx, y: avg(G, B), mode: "lines", name: "average of " + B + " tree" + (B > 1 ? "s" : ""), line: { color: t.c.orange, width: 3, shape: "hv" }, hoverinfo: "skip" });
        var one = mse(TE[0], te.y), many = mse(avg(TE, B), te.y);
        out.set("test error (MSE):  one tree " + one.toFixed(3) + "   average of " + B + " trees " + many.toFixed(3) +
          "   best possible ≈ 0.090 (the noise variance 0.3²)");
        return F.plot(stage, traces, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.1 },
          margin: { l: 46, r: 12, t: 30, b: 42 },
          xaxis: { title: { text: "x" }, range: [0, 6] }, yaxis: { title: { text: "y" }, range: [-2, 2] }
        });
      }
      var c = F.controls();
      F.slider(c, "Number of trees", { min: 1, max: NT, step: 1, value: B, format: function (v) { return String(v); } }, function (v) { B = v; draw(); });
      F.toggle(c, "Show " + SHOW + " single trees", true, function (on) { showTrees = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("ml6-boosting", {
    title: "Gradient boosting: each new small tree fits what is still wrong",
    libs: ["plotly"],
    hint: "Start at round 0 (predict the average) and step through the rounds. The bottom panel shows the current errors (residuals) and, in purple, the stump the next round will fit to them. With learning rate 1 and many rounds, boosting starts fitting the noise. (Same toy data as the random-forest figure.)",
    render: function (F) {
      var t = F.t;
      var d = sineData(F, 7, 80), te = sineData(F, 8, 400);
      var gx = F.linspace(0, 6, 301), M = 300;
      var eta = 0.3, m = 3, stumps, trainMse, testMse;
      function fitStump(res) {
        var n = d.x.length, s = 0, best = null, ls = 0;
        for (var i = 0; i < n; i++) s += res[i];
        for (i = 0; i < n - 1; i++) {
          ls += res[i];
          var nl = i + 1, nr = n - nl, rs = s - ls;
          var gain = ls * ls / nl + rs * rs / nr;          // maximizing this = minimizing the squared error
          if (!best || gain > best.gain) best = { gain: gain, thr: (d.x[i] + d.x[i + 1]) / 2, a: ls / nl, b: rs / nr };
        }
        return best;
      }
      function sv(st0, q) { return q < st0.thr ? st0.a : st0.b; }
      function train() {
        var f0 = meanOf(d.y);
        var p = d.y.map(function () { return f0; }), pt = te.y.map(function () { return f0; });
        stumps = [{ c: f0 }]; trainMse = [mse(p, d.y)]; testMse = [mse(pt, te.y)];
        for (var k = 1; k <= M + 1; k++) {
          var st0 = fitStump(d.y.map(function (v, i) { return v - p[i]; }));
          stumps.push(st0);
          if (k > M) break;
          for (var i = 0; i < p.length; i++) p[i] += eta * sv(st0, d.x[i]);
          for (i = 0; i < pt.length; i++) pt[i] += eta * sv(st0, te.x[i]);
          trainMse.push(mse(p, d.y)); testMse.push(mse(pt, te.y));
        }
      }
      function predict(q, upto) { var v = stumps[0].c; for (var k = 1; k <= upto; k++) v += eta * sv(stumps[k], q); return v; }
      var stage = F.stage(420);
      function draw() {
        var fit = gx.map(function (q) { return predict(q, m); });
        var res = d.y.map(function (v, i) { return v - predict(d.x[i], m); });
        var nxt = stumps[m + 1];
        var sx = [], sy = [];
        res.forEach(function (rv, i) { sx.push(d.x[i], d.x[i], null); sy.push(0, rv, null); });
        out.set("round " + m + "  (" + m + " stump" + (m === 1 ? "" : "s") + " added, learning rate " + eta + "):   training MSE " + trainMse[m].toFixed(3) +
          "   test MSE " + testMse[m].toFixed(3) + "\nnext stump: if x < " + nxt.thr.toFixed(2) + " add " + F.fmt(eta * nxt.a, 3) + ", else add " + F.fmt(eta * nxt.b, 3) +
          "   (its raw values " + F.fmt(nxt.a, 3) + " and " + F.fmt(nxt.b, 3) + ", times the learning rate)");
        return F.plot(stage, [
          { x: gx, y: gx.map(Math.sin), mode: "lines", name: "true curve", line: { color: t.c.green, width: 1.5, dash: "dash" }, hoverinfo: "skip", xaxis: "x", yaxis: "y" },
          { x: d.x, y: d.y, mode: "markers", name: "training data", marker: { size: 6, color: F.alpha(t.c.blue, 0.75) }, hoverinfo: "skip", xaxis: "x", yaxis: "y" },
          { x: gx, y: fit, mode: "lines", name: "model after " + m + " rounds", line: { color: t.c.orange, width: 3, shape: "hv" }, hoverinfo: "skip", xaxis: "x", yaxis: "y" },
          { x: sx, y: sy, mode: "lines", name: "residuals", line: { color: F.alpha(t.c.red, 0.75), width: 1.5 }, hoverinfo: "skip", xaxis: "x", yaxis: "y2" },
          { x: [0, nxt.thr, nxt.thr, 6], y: [nxt.a, nxt.a, nxt.b, nxt.b], mode: "lines", name: "next stump (fit to residuals)", line: { color: t.c.purple, width: 3 }, hoverinfo: "skip", xaxis: "x", yaxis: "y2" }
        ], {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.1 },
          margin: { l: 50, r: 12, t: 34, b: 42 },
          xaxis: { title: { text: "x" }, range: [0, 6], anchor: "y2" },
          yaxis: { title: { text: "y" }, range: [-2, 2], domain: [0.42, 1] },
          yaxis2: { title: { text: "residual" }, range: [-1.5, 1.5], domain: [0, 0.32], zeroline: true }
        });
      }
      var c = F.controls();
      var rs = F.slider(c, "Rounds", { min: 0, max: M, step: 1, value: m, format: function (v) { return String(v); } }, function (v) { m = v; draw(); });
      F.select(c, "Learning rate", [["0.1", "0.1"], ["0.3", "0.3"], ["1", "1.0"]], "0.3", function (v) { eta = parseFloat(v); train(); draw(); });
      F.button(c, "+1 round", function () { if (m < M) { m++; rs.set(m); draw(); } });
      var out = F.readout();
      train();
      return draw();
    }
  });

  /* ============================================================ ML7 */

  function kmeansDatasets(F) {
    var r = F.rng(31), sets = {};
    var blobs = [];
    [[-2.2, 1.6], [1.8, 2.0], [2.1, -1.6], [-1.6, -1.9]].forEach(function (c) {
      for (var i = 0; i < 40; i++) blobs.push([c[0] + 0.55 * F.randn(r), c[1] + 0.55 * F.randn(r)]);
    });
    sets.blobs = blobs;
    var stripes = [];
    [-1.3, 0, 1.3].forEach(function (yc) {
      for (var i = 0; i < 50; i++) stripes.push([-3.6 + 7.2 * r(), yc + 0.18 * F.randn(r)]);
    });
    sets.stripes = stripes;
    var moons = [];
    for (var i = 0; i < 80; i++) {
      var a = Math.PI * r();
      moons.push([1.6 * Math.cos(a) - 0.8 + 0.15 * F.randn(r), 1.6 * Math.sin(a) - 0.4 + 0.15 * F.randn(r)]);
      var b = Math.PI * r();
      moons.push([0.8 - 1.6 * Math.cos(b) + 0.15 * F.randn(r), 0.4 - 1.6 * Math.sin(b) + 0.15 * F.randn(r) ]);
    }
    sets.moons = moons;
    return sets;
  }
  function nearest(p, C) {
    var bi = 0, bd = Infinity;
    for (var k = 0; k < C.length; k++) { var a = p[0] - C[k][0], b = p[1] - C[k][1], dd = a * a + b * b; if (dd < bd) { bd = dd; bi = k; } }
    return [bi, bd];
  }
  function inertiaOf(X, C) { var s = 0; X.forEach(function (p) { s += nearest(p, C)[1]; }); return s; }
  function kmeansPP(X, k, r) {
    var C = [X[Math.floor(r() * X.length)].slice()];
    while (C.length < k) {
      var d = X.map(function (p) { return nearest(p, C)[1]; }), s = d.reduce(function (a, b) { return a + b; }, 0), u = r() * s, acc = 0, j = 0;
      for (; j < X.length - 1; j++) { acc += d[j]; if (acc >= u) break; }
      C.push(X[j].slice());
    }
    for (var it = 0; it < 100; it++) {
      var sum = C.map(function () { return [0, 0, 0]; });
      X.forEach(function (p) { var k2 = nearest(p, C)[0]; sum[k2][0] += p[0]; sum[k2][1] += p[1]; sum[k2][2]++; });
      var moved = false;
      C = C.map(function (c, k2) { if (!sum[k2][2]) return c; var nc = [sum[k2][0] / sum[k2][2], sum[k2][1] / sum[k2][2]]; if (Math.abs(nc[0] - c[0]) + Math.abs(nc[1] - c[1]) > 1e-9) moved = true; return nc; });
      if (!moved) break;
    }
    return inertiaOf(X, C);
  }

  Figs.define("ml7-kmeans", {
    title: "k-means: assign each point to the nearest centre, move each centre to the middle, repeat",
    libs: ["plotly"],
    hint: "Press Step to alternate the two moves (assign, then update) and watch the inertia fall; Run does it automatically. The right panel is the elbow plot: inertia for each k. Try the stripes and moons: k-means only finds round, similar-sized blobs. After convergence, Step starts again from new random centres.",
    render: function (F) {
      var t = F.t;
      var SETS = kmeansDatasets(F), which = "blobs", X = SETS[which];
      var K = 4, seed = 3, C, assign, phase, steps, converged, trails, elbow;
      var lo = -4.2, hi = 4.2, G = 70, gx = F.linspace(lo, hi, G);
      function computeElbow() {
        var r = F.rng(500);
        elbow = [];
        for (var k = 1; k <= 8; k++) { var b = Infinity; for (var s = 0; s < 8; s++) b = Math.min(b, kmeansPP(X, k, r)); elbow.push(b); }
      }
      function newStart() {
        var r = F.rng(1000 + 37 * seed + K), used = {};
        C = [];
        while (C.length < K) { var j = Math.floor(r() * X.length); if (!used[j]) { used[j] = 1; C.push(X[j].slice()); } }
        assign = null; phase = "init"; steps = 0; converged = false;
        trails = C.map(function (c) { return [c.slice()]; });
      }
      function step() {
        if (converged) { seed++; newStart(); return; }
        if (phase === "assign") {
          var sum = C.map(function () { return [0, 0, 0]; });
          X.forEach(function (p, i) { var k = assign[i]; sum[k][0] += p[0]; sum[k][1] += p[1]; sum[k][2]++; });
          C = C.map(function (c, k) { return sum[k][2] ? [sum[k][0] / sum[k][2], sum[k][1] / sum[k][2]] : c; });
          C.forEach(function (c, k) { trails[k].push(c.slice()); });
          phase = "update";
        } else {
          var na = X.map(function (p) { return nearest(p, C)[0]; });
          var changed = !assign || na.some(function (v, i) { return v !== assign[i]; });
          assign = na; phase = "assign";
          if (!changed) converged = true;
        }
        steps++;
      }
      var st = twoPanels(F, 360, 1.5, 1);
      var cols = t.series;
      function draw() {
        var z = gx.map(function (y) { return gx.map(function (x) { return nearest([x, y], C)[0]; }); });
        var cs = [];
        for (var k = 0; k < K; k++) {
          var col = F.alpha(cols[k], t.dark ? 0.2 : 0.13);
          cs.push([K === 1 ? 0 : k / (K - 1) - (k ? 1e-6 : 0), col]);
          if (K > 1) cs.push([Math.min(1, k / (K - 1) + 1e-6), col]);
        }
        if (K === 1) cs.push([1, cs[0][1]]);
        cs.sort(function (a, b) { return a[0] - b[0]; });
        var traces = [{ type: "heatmap", x: gx, y: gx, z: z, zmin: 0, zmax: Math.max(1, K - 1), colorscale: cs, showscale: false, hoverinfo: "skip", zsmooth: false }];
        traces.push({ x: X.map(function (p) { return p[0]; }), y: X.map(function (p) { return p[1]; }), mode: "markers", hoverinfo: "skip",
          marker: { size: 7, color: assign ? assign.map(function (k) { return cols[k]; }) : t.muted, line: { color: t.bg, width: 1 } } });
        trails.forEach(function (tr0, k) {
          traces.push({ x: tr0.map(function (p) { return p[0]; }), y: tr0.map(function (p) { return p[1]; }), mode: "lines", line: { color: cols[k], width: 2, dash: "dot" }, hoverinfo: "skip" });
        });
        traces.push({ x: C.map(function (c) { return c[0]; }), y: C.map(function (c) { return c[1]; }), mode: "markers", hoverinfo: "skip",
          marker: { symbol: "x", size: 17, color: C.map(function (_, k) { return cols[k]; }), line: { color: t.fg, width: 2 } } });
        var inert = assign ? X.reduce(function (s, p, i) { var a = p[0] - C[assign[i]][0], b = p[1] - C[assign[i]][1]; return s + a * a + b * b; }, 0) : inertiaOf(X, C);
        var msg = phase === "init" ? "Start: " + K + " centres placed on random data points. Press Step." :
          phase === "assign" ? "Step " + steps + " · ASSIGN: each point takes the colour of its nearest centre." :
            "Step " + steps + " · UPDATE: each centre moves to the mean of its points.";
        if (converged) msg = "Converged after " + steps + " steps: no point changed colour. Press Step (or Run) for a fresh random start.";
        out.set(msg + "\ninertia (sum of squared distances to the nearest centre) = " + inert.toFixed(1) +
          "     best found for k = " + K + ": " + elbow[K - 1].toFixed(1));
        var p1 = F.plot(st[0], traces, {
          margin: { l: 36, r: 8, t: 8, b: 36 },
          xaxis: { range: [lo, hi], zeroline: false, constrain: "domain", title: { text: "x₁" } },
          yaxis: { range: [lo, hi], zeroline: false, scaleanchor: "x", title: { text: "x₂" } }
        });
        var p2 = F.plot(st[1], [
          { x: [1, 2, 3, 4, 5, 6, 7, 8], y: elbow, mode: "lines+markers", line: { color: t.c.blue, width: 2.5 }, marker: { size: 7, color: t.c.blue },
            hovertemplate: "k = %{x}<br>inertia %{y:.1f}<extra></extra>" },
          { x: [K], y: [inert], mode: "markers", marker: { size: 13, color: t.c.orange, line: { color: t.fg, width: 1.5 } }, hovertemplate: "this run: %{y:.1f}<extra></extra>" }
        ], {
          margin: { l: 50, r: 10, t: 28, b: 40 },
          title: { text: "Elbow plot", font: { size: 13, color: t.fg }, x: 0.04, xanchor: "left", y: 0.98 },
          xaxis: { title: { text: "number of clusters k" }, dtick: 1, range: [0.5, 8.5] },
          yaxis: { title: { text: "inertia" }, rangemode: "tozero" },
          annotations: [{ xref: "paper", yref: "paper", x: 0.98, y: 0.92, xanchor: "right", text: "● orange = this run", showarrow: false, font: { size: 11, color: t.c.orange } }]
        });
        return Promise.all([p1, p2]);
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt; if (acc < 0.45) return true; acc = 0;
        step(); draw(); return !converged;
      });
      var c = F.controls();
      var b1 = F.button(c, "Step ▸", function () { anim.stop(); step(); draw(); }); b1.className = "primary";
      F.button(c, "Run ▸▸", function () { if (converged) { seed++; newStart(); draw(); } anim.start(); });
      F.slider(c, "k", { min: 1, max: 8, step: 1, value: K, format: function (v) { return String(v); } }, function (v) { anim.stop(); K = v; newStart(); draw(); });
      F.select(c, "Data", [["blobs", "4 round blobs"], ["stripes", "3 long stripes"], ["moons", "2 moons"]], which,
        function (v) { anim.stop(); which = v; X = SETS[v]; computeElbow(); newStart(); draw(); });
      var out = F.readout();
      computeElbow(); newStart(); step();
      return draw();
    }
  });

  Figs.define("ml7-pca", {
    title: "PCA: find the direction along which the data spreads the most",
    libs: ["jsxgraph"],
    hint: "Drag the orange handle around the circle to turn the orange line. Each point drops onto the line (its projection); the readout shows how much of the spread survives. Find the best direction, then tick “Show PC1” to check. Change the correlation to tilt and thin the cloud.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(400);
      var b = F.board(stage, { boundingbox: [-5.2, 4.2, 5.2, -4.2] });
      var r = F.rng(3), Z1 = [], Z2 = [], N = 40;
      for (var i = 0; i < N; i++) { Z1.push(F.randn(r)); Z2.push(F.randn(r)); }
      var rho = 0.8, X = [], Y = [], cov = {};
      function makeData() {
        X = []; Y = [];
        for (var i = 0; i < N; i++) { X.push(1.7 * Z1[i]); Y.push(1.1 * (rho * Z1[i] + Math.sqrt(1 - rho * rho) * Z2[i])); }
        var mx = meanOf(X), my = meanOf(Y);
        for (i = 0; i < N; i++) { X[i] -= mx; Y[i] -= my; }
        var a = 0, c = 0, d = 0;
        for (i = 0; i < N; i++) { a += X[i] * X[i]; c += X[i] * Y[i]; d += Y[i] * Y[i]; }
        a /= N; c /= N; d /= N;
        var mid = (a + d) / 2, rad = Math.sqrt((a - d) * (a - d) / 4 + c * c);
        cov = { a: a, c: c, d: d, l1: mid + rad, l2: mid - rad, ang: 0.5 * Math.atan2(2 * c, a - d) };
      }
      makeData();
      var R = 3.8;
      b.create("circle", [[0, 0], R], { strokeColor: t.faint, dash: 2, fixed: true, highlight: false, fillOpacity: 0 });
      var H = b.create("glider", [R * Math.cos(1.9), R * Math.sin(1.9), b.objectsList[b.objectsList.length - 1]],
        { name: "", size: 7, fillColor: t.c.orange, strokeColor: t.c.orange, highlightFillColor: t.c.orange, highlightStrokeColor: t.fg, showInfobox: false });
      function u() { var l = Math.hypot(H.X(), H.Y()) || 1; return [H.X() / l, H.Y() / l]; }
      function proj(i) { var w = u(); return X[i] * w[0] + Y[i] * w[1]; }
      function sdOn(w) { var s = 0; for (var i = 0; i < N; i++) { var p = X[i] * w[0] + Y[i] * w[1]; s += p * p; } return Math.sqrt(s / N); }
      var showProj = true, showPC = false;
      // PC1 and PC2 (green), hidden until asked for
      var pc1 = b.create("line", [0, function () { return -Math.sin(cov.ang); }, function () { return Math.cos(cov.ang); }],
        { strokeColor: t.c.green, strokeWidth: 2, dash: 3, fixed: true, highlight: false, visible: showPC });
      var pc2 = b.create("line", [0, function () { return -Math.cos(cov.ang); }, function () { return -Math.sin(cov.ang); }],
        { strokeColor: F.alpha(t.c.green, 0.6), strokeWidth: 1.5, dash: 1, fixed: true, highlight: false, visible: showPC });
      // the reader's line through the origin
      b.create("line", [0, function () { return -u()[1]; }, function () { return u()[0]; }], { strokeColor: t.c.orange, strokeWidth: 2.5, fixed: true, highlight: false });
      // a bar showing ±2 standard deviations of the projected values
      b.create("segment", [[function () { var w = u(), s = 2 * sdOn(w); return -s * w[0]; }, function () { var w = u(), s = 2 * sdOn(w); return -s * w[1]; }],
        [function () { var w = u(), s = 2 * sdOn(w); return s * w[0]; }, function () { var w = u(), s = 2 * sdOn(w); return s * w[1]; }]],
        { strokeColor: F.alpha(t.c.orange, 0.35), strokeWidth: 10, fixed: true, highlight: false, lastArrow: false });
      var segs = [], feet = [];
      for (i = 0; i < N; i++) (function (i) {
        var P = b.create("point", [function () { return X[i]; }, function () { return Y[i]; }],
          { name: "", size: 3, fixed: true, fillColor: t.c.blue, strokeColor: t.c.blue, highlight: false, showInfobox: false });
        var Ft = b.create("point", [function () { return proj(i) * u()[0]; }, function () { return proj(i) * u()[1]; }],
          { name: "", size: 2, fixed: true, fillColor: t.c.orange, strokeColor: t.c.orange, highlight: false, showInfobox: false, visible: showProj });
        segs.push(b.create("segment", [P, Ft], { strokeColor: F.alpha(t.c.orange, 0.5), strokeWidth: 1, dash: 2, fixed: true, highlight: false, visible: showProj }));
        feet.push(Ft);
      })(i);
      var out = F.readout();
      function upd() {
        var w = u(), v = Math.pow(sdOn(w), 2), tot = cov.l1 + cov.l2;
        var deg = (Math.atan2(w[1], w[0]) * 180 / Math.PI + 360) % 180, pdeg = (cov.ang * 180 / Math.PI + 360) % 180;
        out.set("Your line (" + deg.toFixed(0) + "°): variance of the projections = " + v.toFixed(2) + "  →  keeps " + pct(v / tot, 0) + " of the total variance " + tot.toFixed(2) +
          "\nBest direction, PC1 (" + pdeg.toFixed(0) + "°): variance " + cov.l1.toFixed(2) + " = " + pct(cov.l1 / tot, 0) + ".   PC2 (at 90°) holds the other " + pct(cov.l2 / tot, 0) + ".");
      }
      b.on("update", upd);
      var c = F.controls();
      F.slider(c, "Correlation", { min: -0.95, max: 0.95, step: 0.05, value: rho, format: function (v) { return v.toFixed(2); } }, function (v) { rho = v; makeData(); b.update(); upd(); });
      F.toggle(c, "Show projections", showProj, function (on) { showProj = on; segs.concat(feet).forEach(function (e) { e.setAttribute({ visible: on }); }); b.update(); });
      F.toggle(c, "Show PC1", showPC, function (on) { showPC = on; pc1.setAttribute({ visible: on }); pc2.setAttribute({ visible: on }); b.update(); });
      b.update(); upd();
    }
  });

  Figs.define("ml7-embeddings", {
    title: "Embeddings: similar things get nearby vectors",
    libs: ["plotly"],
    hint: "Pick a word (or click one) to see its three nearest neighbours by cosine similarity. Tick the analogy box to compute king − man + woman. These are hand-made 2-D toy vectors; real embeddings have hundreds of dimensions, where unrelated words have cosine near 0 instead of landing on opposite sides.",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var W = {
        animals: [["cat", -2.6, 2.4], ["kitten", -2.0, 2.2], ["dog", -3.0, 1.6], ["puppy", -2.4, 1.4], ["horse", -3.4, 0.7]],
        vehicles: [["car", 2.4, 2.6], ["truck", 3.2, 2.9], ["bus", 2.6, 3.6], ["bike", 1.4, 2.9]],
        fruit: [["apple", -2.6, -2.2], ["pear", -2.2, -2.8], ["banana", -3.2, -1.6], ["grape", -1.6, -2.4]],
        people: [["man", 2.2, -2.8], ["woman", 3.0, -2.0], ["king", 3.0, -4.0], ["queen", 3.9, -3.1], ["boy", 1.5, -2.2], ["girl", 2.3, -1.3]]
      };
      var groups = ["animals", "vehicles", "fruit", "people"], gcol = [t.c.blue, t.c.orange, t.c.green, t.c.purple];
      var words = [], vec = {}, grp = {};
      groups.forEach(function (g, gi) { W[g].forEach(function (w) { words.push(w[0]); vec[w[0]] = [w[1], w[2]]; grp[w[0]] = gi; }); });
      function cos(a, b) { return (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(a[0], a[1]) * Math.hypot(b[0], b[1])); }
      function ranked(q, exclude) {
        return words.filter(function (w) { return exclude.indexOf(w) < 0; })
          .map(function (w) { return [w, cos(q, vec[w])]; }).sort(function (a, b) { return b[1] - a[1]; });
      }
      var sel = "cat", analogy = false;
      var stage = F.stage(420);
      function draw() {
        var traces = groups.map(function (g, gi) {
          return { x: W[g].map(function (w) { return w[1]; }), y: W[g].map(function (w) { return w[2]; }), text: W[g].map(function (w) { return w[0]; }),
            mode: "markers+text", textposition: "top center", name: g, textfont: { color: t.fg, size: 12 },
            marker: { size: 10, color: gcol[gi], line: { color: t.bg, width: 1 } }, hovertemplate: "%{text}  (%{x}, %{y})<extra>" + g + "</extra>" };
        });
        var ann = [], msg;
        if (!analogy) {
          var nb = ranked(vec[sel], [sel]);
          nb.slice(0, 3).forEach(function (n) {
            traces.push({ x: [vec[sel][0], vec[n[0]][0]], y: [vec[sel][1], vec[n[0]][1]], mode: "lines", line: { color: F.alpha(t.fg, 0.55), width: 1.5, dash: "dot" }, hoverinfo: "skip", showlegend: false });
          });
          traces.push({ x: [vec[sel][0]], y: [vec[sel][1]], mode: "markers", marker: { size: 20, color: "rgba(0,0,0,0)", line: { color: t.fg, width: 2 } }, hoverinfo: "skip", showlegend: false });
          traces.push({ x: [0, vec[sel][0]], y: [0, vec[sel][1]], mode: "lines", line: { color: F.alpha(gcol[grp[sel]], 0.6), width: 2 }, hoverinfo: "skip", showlegend: false });
          var last = nb[nb.length - 1];
          msg = "Nearest to \"" + sel + "\" by cosine similarity:  " + nb.slice(0, 3).map(function (n) { return n[0] + " " + n[1].toFixed(3); }).join(",  ") +
            "\nLeast similar: " + last[0] + " " + last[1].toFixed(3) + "   (cosine = cos of the angle between the arrows from the origin)";
        } else {
          var k = vec.king, m = vec.man, w = vec.woman, res = [k[0] - m[0] + w[0], k[1] - m[1] + w[1]];
          var nb2 = ranked(res, ["king", "man", "woman"]);
          var arrow = function (a, b2, col) { return { x: b2[0], y: b2[1], ax: a[0], ay: a[1], xref: "x", yref: "y", axref: "x", ayref: "y", showarrow: true, arrowhead: 3, arrowsize: 1.2, arrowwidth: 2.2, arrowcolor: col, text: "" }; };
          ann.push(arrow(m, w, t.c.red), arrow(k, res, t.c.red));
          traces.push({ x: [res[0]], y: [res[1]], mode: "markers+text", text: ["king − man + woman"], textposition: "bottom center", textfont: { color: t.c.red, size: 12 },
            marker: { symbol: "star", size: 16, color: t.c.red }, hoverinfo: "skip", showlegend: false });
          msg = "king − man + woman = (" + res[0].toFixed(1) + ", " + res[1].toFixed(1) + ").  Nearest word (excluding the three inputs): " + nb2[0][0] + "  (cosine " + nb2[0][1].toFixed(3) + ")" +
            "\nThe same red arrow (man → woman) carries king to queen: the offset encodes a direction of meaning.";
        }
        out.set(msg);
        return F.plot(stage, traces, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.08 },
          margin: { l: 40, r: 10, t: 30, b: 36 }, annotations: ann,
          xaxis: { range: [-4.6, 4.8], zeroline: true, title: { text: "dimension 1" }, constrain: "domain" },
          yaxis: { range: [-4.8, 4.4], zeroline: true, scaleanchor: "x", title: { text: "dimension 2" } }
        });
      }
      var c = F.controls();
      var s = F.select(c, "Word", words.map(function (w) { return [w, w]; }), sel, function (v) { sel = v; analogy = false; tg.checked = false; draw(); });
      var tg = F.toggle(c, "Show king − man + woman", false, function (on) { analogy = on; draw(); });
      var out = F.readout();
      return draw().then(function () {
        stage.on("plotly_click", function (ev) {
          if (!ev || !ev.points || !ev.points.length || !ev.points[0].text || !vec[ev.points[0].text]) return;
          sel = ev.points[0].text; s.value = sel; analogy = false; tg.checked = false; draw();
        });
      });
    }
  });
})();
