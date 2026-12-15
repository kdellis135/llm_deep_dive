/* Figures for Math in Depth, phases 5–10 and logic (probability, statistics, optimization,
 * information theory, discrete math, further topics). See AUTHORING.md §5.
 *   Phase 5  mid-pr-birthday   Plotly   collisions among N equally likely values: likely after about √N draws
 *            mid-pr-balance    Plotly   the expectation is the balance point of the PMF; σ measures the spread
 *   Phase 6  mid-st-ci-coverage Plotly  100 experiments, 100 intervals: "95%" is the success rate of the procedure
 *   Phase 7  mid-op-kkt-ball   JSXGraph projection onto the unit disk: an inequality is inactive (λ = 0) or active (−∇f = λ∇g)
 *   Phase 9  mid-dm-toposort   D3       topological order step by step: take a vertex with no remaining incoming edges  */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ============================================================ Phase 5 · Probability */

  Figs.define("mid-pr-birthday", {
    title: "The birthday problem: among N equally likely values, a repeat is likely after about √N draws",
    libs: ["plotly"],
    hint: "Blue: the exact probability that n draws from N equally likely values contain a repeat, 1 − ∏(1 − i/N). Dashed: the approximation 1 − exp(−n(n − 1)/(2N)) from the text. The marker is the current n; the dotted line is where the chance passes 50%. Switch N from birthdays to hash values: the curve keeps the same shape, and the 50% point stays near 1.18·√N.",
    render: function (F) {
      var t = F.t;
      var SETS = {
        bday: { N: 365, name: "N = 365 birthdays", n0: 23 },
        ids: { N: 1e6, name: "N = 1,000,000 six-digit IDs", n0: 1000 },
        h32: { N: Math.pow(2, 32), name: "N = 2³² (a 32-bit hash)", n0: 77163 }
      };
      var key = "bday", n = 23;
      var stage = F.stage(320), ro, sl;
      function exactCurve(N, nmax) {
        // log P(all distinct after n draws) = Σ_{i<n} log(1 − i/N), accumulated once
        var xs = [], ys = [], logp = 0, step = Math.max(1, Math.floor(nmax / 240)), i;
        for (i = 0; i <= nmax; i++) {
          if (i % step === 0 || i === nmax) { xs.push(i); ys.push(1 - Math.exp(logp)); }
          logp += Math.log1p(-i / N);
        }
        return { x: xs, y: ys };
      }
      function exactAt(N, m) { var lp = 0; for (var i = 0; i < m; i++) lp += Math.log1p(-i / N); return 1 - Math.exp(lp); }
      function approx(N, m) { return 1 - Math.exp(-m * (m - 1) / (2 * N)); }
      function big(v) { return v >= 1e4 ? Math.round(v).toLocaleString("en-US") : F.fmt(v, v < 10 ? 2 : 0); }
      function draw() {
        var S = SETS[key], N = S.N, nmax = Math.ceil(4 * Math.sqrt(N));
        var ex = exactCurve(N, nmax);
        var ap = ex.x.map(function (m) { return approx(N, m); });
        var half = Math.sqrt(2 * N * Math.LN2);
        var pn = exactAt(N, n);
        var pr = F.plot(stage, [
          { x: ex.x, y: ap, mode: "lines", name: "approximation 1 − exp(−n(n−1)/2N)", line: { color: t.c.orange, width: 2, dash: "dash" }, hoverinfo: "skip" },
          { x: ex.x, y: ex.y, mode: "lines", name: "exact", line: { color: t.c.blue, width: 3 }, hovertemplate: "n = %{x}<br>P(repeat) = %{y:.3f}<extra></extra>" },
          { x: [half, half], y: [0, 0.5], mode: "lines", line: { color: t.muted, width: 1.2, dash: "dot" }, hoverinfo: "skip", showlegend: false },
          { x: [0, half], y: [0.5, 0.5], mode: "lines", line: { color: t.muted, width: 1.2, dash: "dot" }, hoverinfo: "skip", showlegend: false },
          { x: [n], y: [pn], mode: "markers", marker: { color: t.c.red, size: 11, line: { color: t.bg, width: 1.5 } }, hoverinfo: "skip", showlegend: false }
        ], {
          showlegend: true, legend: { x: 0.99, xanchor: "right", y: 0.04, yanchor: "bottom" },
          margin: { l: 56, r: 14, t: 10, b: 46 },
          xaxis: { title: { text: "n = number of draws" }, range: [0, nmax], zeroline: false },
          yaxis: { title: { text: "P(at least one repeat)" }, range: [0, 1.02], tickformat: ".0%", zeroline: false }
        });
        var pairs = n * (n - 1) / 2;
        ro.set(S.name + ",  n = " + big(n) + " draws:   P(repeat) = " + F.fmt(100 * pn, pn > 0.999 ? 3 : 1) + "%   (approximation " + F.fmt(100 * approx(N, n), pn > 0.999 ? 3 : 1) + "%)" +
          "\n" + big(pairs) + " pairs, each a repeat with chance 1/N   ·   50% is passed at n ≈ √(2N ln 2) ≈ 1.18·√N = " + (half < 1e4 ? F.fmt(half, 1) : big(half)));
        return pr;
      }
      var c = F.controls();
      F.select(c, "Values", [["bday", "N = 365 (birthdays)"], ["ids", "N = 10⁶ (random IDs)"], ["h32", "N = 2³² (32-bit hash)"]], key, function (v) {
        key = v; var S = SETS[key], nmax = Math.ceil(4 * Math.sqrt(S.N));
        sl.input.max = nmax; sl.input.step = Math.max(1, Math.floor(nmax / 400)); sl.set(S.n0); n = Math.round(sl.get()); draw();
      });
      sl = F.slider(c, "draws n", { min: 0, max: Math.ceil(4 * Math.sqrt(365)), step: 1, value: n, format: function (v) { return big(v); } }, function (v) { n = Math.round(v); draw(); });
      ro = F.readout();
      return draw();
    }
  });

  Figs.define("mid-pr-balance", {
    title: "The expectation is the balance point of the distribution",
    libs: ["plotly"],
    hint: "Bars: the PMF p(x). The triangle under the axis sits at E[X] = Σ x·p(x): put the bars on a seesaw and this is where it balances. The band shows E[X] ± σ, the typical distance from the balance point (variance is §4). Click a bar to give that outcome more weight and watch the balance point slide toward it. The raffle is the worked example: a rare +9 balances a common −1.",
    render: function (F) {
      var t = F.t;
      var PRE = {
        die: { name: "fair die", xs: [1, 2, 3, 4, 5, 6], w: [2, 2, 2, 2, 2, 2] },
        two: { name: "sum of two dice", xs: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], w: [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1] },
        raffle: { name: "raffle ticket (net gain, $)", xs: [-1, 9], w: [9, 1] },
        skew: { name: "a skewed count", xs: [0, 1, 2, 3, 4, 5, 6, 7, 8], w: [12, 10, 6, 4, 3, 2, 1, 1, 1] }
      };
      var key = "die", w = PRE[key].w.slice();
      var stage = F.stage(300), ro, hooked = false;
      function stats() {
        var xs = PRE[key].xs, tot = w.reduce(function (a, b) { return a + b; }, 0);
        var p = w.map(function (v) { return v / tot; });
        var mu = 0, ex2 = 0;
        xs.forEach(function (x, i) { mu += x * p[i]; ex2 += x * x * p[i]; });
        var v = Math.max(0, ex2 - mu * mu);
        return { xs: xs, p: p, mu: mu, ex2: ex2, v: v, sd: Math.sqrt(v) };
      }
      function draw() {
        var S = stats(), xs = S.xs, pmax = Math.max.apply(null, S.p);
        var lo = Math.min(xs[0], S.mu - S.sd) - 1, hi = Math.max(xs[xs.length - 1], S.mu + S.sd) + 1;
        var top = Math.max(0.2, pmax * 1.4), yb = -0.1 * top, yband = 0.84 * top;
        var traces = [
          { type: "bar", x: xs, y: S.p, width: Math.min(0.7, 0.7 * (xs.length > 1 ? xs[1] - xs[0] : 1)), marker: { color: F.alpha(t.c.blue, 0.85) },
            hovertemplate: "x = %{x}<br>p(x) = %{y:.3f}<extra>click to add weight</extra>" },
          // the beam the bars stand on, and the band E[X] ± σ just above it
          { x: [lo + 0.5, hi - 0.5], y: [0, 0], mode: "lines", line: { color: t.fg, width: 3 }, hoverinfo: "skip" },
          { x: [S.mu - S.sd, S.mu + S.sd], y: [yband, yband], mode: "lines+markers", line: { color: t.c.green, width: 3 },
            marker: { symbol: "line-ns-open", size: 12, color: t.c.green, line: { width: 2.5, color: t.c.green } }, hoverinfo: "skip" },
          { x: [S.mu], y: [yband], mode: "text", text: ["E[X] ± σ = " + F.fmt(S.mu, 2) + " ± " + F.fmt(S.sd, 2)], textposition: "top center", textfont: { color: t.c.green, size: 12 }, hoverinfo: "skip" },
          { x: [S.mu, S.mu], y: [0, yband], mode: "lines", line: { color: t.c.orange, width: 1.5, dash: "dot" }, hoverinfo: "skip" },
          { x: [S.mu], y: [yb * 0.55], mode: "markers+text", marker: { symbol: "triangle-up", size: 22, color: t.c.orange },
            text: ["E[X] = " + F.fmt(S.mu, 2)], textposition: "middle right", textfont: { color: t.c.orange, size: 13 }, hoverinfo: "skip" }
        ];
        var pr = F.plot(stage, traces, {
          margin: { l: 52, r: 14, t: 10, b: 46 },
          xaxis: { title: { text: "x  (" + PRE[key].name + ")" }, range: [lo, hi], zeroline: false, dtick: xs.length > 6 || hi - lo > 14 ? undefined : 1 },
          yaxis: { title: { text: "p(x)" }, range: [yb, top], zeroline: false, rangemode: "normal" },
          bargap: 0.2
        });
        var terms = xs.length <= 6 ? xs.map(function (x, i) { return F.fmt(x, 0) + "·" + F.fmt(S.p[i], 3); }).join(" + ") : "Σ x·p(x)";
        ro.set("E[X] = " + terms + " = " + F.fmt(S.mu, 3) +
          "\nE[X²] = " + F.fmt(S.ex2, 3) + "    Var(X) = E[X²] − (E[X])² = " + F.fmt(S.ex2, 3) + " − " + F.fmt(S.mu * S.mu, 3) + " = " + F.fmt(S.v, 3) + "    σ = " + F.fmt(S.sd, 3));
        return Promise.resolve(pr).then(function () {
          if (!hooked && stage.on) {
            hooked = true;
            stage.on("plotly_click", function (ev) {
              var pt = ev && ev.points && ev.points[0];
              if (!pt || pt.curveNumber !== 0) return;
              var i = PRE[key].xs.indexOf(pt.x);
              if (i < 0) return;
              w[i] += Math.max(1, Math.round(w.reduce(function (a, b) { return a + b; }, 0) / 10));
              draw();
            });
          }
        });
      }
      var c = F.controls();
      F.select(c, "Distribution", [["die", "fair die"], ["two", "sum of two dice"], ["raffle", "raffle ticket (the worked example)"], ["skew", "a skewed count"]], key,
        function (v) { key = v; w = PRE[key].w.slice(); draw(); });
      F.button(c, "Reset weights", function () { w = PRE[key].w.slice(); draw(); });
      ro = F.readout();
      return draw();
    }
  });

  /* ============================================================ Phase 6 · Statistics */

  Figs.define("mid-st-ci-coverage", {
    title: "100 experiments, 100 confidence intervals: “95%” is the success rate of the procedure",
    libs: ["plotly"],
    hint: "Each row is one experiment: a model whose true accuracy is p = 0.85 (dashed line) is tested on n questions, giving an estimate p̂ (dot) and the interval p̂ ± z·√(p̂(1 − p̂)/n). Green intervals contain the true p, red ones miss it. Press “Run 100 new experiments” a few times: the count of misses wobbles around 5 for 95%. More data makes every interval narrower, not more often right. The second line gives the procedure's exact long-run success rate: close to the promise for large n, but only about 82% at n = 20, where this simple interval is too narrow. Simulated data.",
    render: function (F) {
      var t = F.t, P = 0.85, R = 100;
      var Z = { "90": 1.645, "95": 1.96, "99": 2.576 };
      var conf = "95", n = 400, seed = 1, runs = 0, hitsAll = 0, totAll = 0;
      var stage = F.stage(420), ro;
      function simulate() {
        var r = F.rng(seed), out = [], i, k, h;
        for (i = 0; i < R; i++) {
          for (h = 0, k = 0; k < n; k++) if (r() < P) h++;
          out.push(h / n);
        }
        return out;
      }
      var est = simulate();
      // the exact long-run coverage of this interval for Binomial(n, P): sum the pmf over the k whose interval contains P
      function coverage(z) {
        var lp = n * Math.log(1 - P), cov = 0, k, ph, se;
        for (k = 0; k <= n; k++) {
          if (k > 0) lp += Math.log((n - k + 1) / k) + Math.log(P / (1 - P));
          ph = k / n; se = Math.sqrt(Math.max(ph * (1 - ph), 1e-12) / n);
          if (ph - z * se <= P && P <= ph + z * se) cov += Math.exp(lp);
        }
        return cov;
      }
      function draw(count) {
        var z = Z[conf], inX = [], inY = [], outX = [], outY = [], dotX = [], dotY = [], dotC = [], hits = 0, wsum = 0;
        est.forEach(function (ph, i) {
          var se = Math.sqrt(Math.max(ph * (1 - ph), 1e-12) / n), lo = ph - z * se, hi = ph + z * se, ok = lo <= P && P <= hi, y = i + 1;
          if (ok) { hits++; inX.push(lo, hi, null); inY.push(y, y, null); } else { outX.push(lo, hi, null); outY.push(y, y, null); }
          dotX.push(ph); dotY.push(y); dotC.push(ok ? t.c.green : t.c.red); wsum += hi - lo;
        });
        if (count) { runs++; hitsAll += hits; totAll += R; }
        var pr = F.plot(stage, [
          { x: inX, y: inY, mode: "lines", line: { color: F.alpha(t.c.green, 0.85), width: 2.5 }, hoverinfo: "skip" },
          { x: outX, y: outY, mode: "lines", line: { color: t.c.red, width: 3.5 }, hoverinfo: "skip" },
          { x: dotX, y: dotY, mode: "markers", marker: { color: dotC, size: 4.5 }, hovertemplate: "p̂ = %{x:.3f}<extra>experiment %{y}</extra>" },
          { x: [P, P], y: [0, R + 1], mode: "lines", line: { color: t.fg, width: 1.5, dash: "dash" }, hoverinfo: "skip" }
        ], {
          margin: { l: 56, r: 14, t: 26, b: 46 },
          xaxis: { title: { text: "accuracy" }, range: [0.6, 1.0], zeroline: false, tickformat: ".0%" },
          yaxis: { title: { text: "experiment" }, range: [0, R + 1], zeroline: false, showgrid: false },
          annotations: [{ text: "true p = " + F.fmt(P, 2), x: P, y: R + 1, yref: "y", xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: 12, color: t.muted } }]
        });
        ro.set(hits + " of " + R + " intervals contain the true p = " + F.fmt(P, 2) + "  (the procedure promises " + conf + "%)   ·   " + (R - hits) + " miss" +
          "\nz = " + F.fmt(z, 3) + ",  n = " + n + " questions:  average width ±" + F.fmt(50 * wsum / R, 1) + " points   ·   exact long-run rate: " + F.fmt(100 * coverage(z), 1) + "%" +
          (totAll > R ? "   ·   over all " + runs + " runs: " + F.fmt(100 * hitsAll / totAll, 1) + "% contained p" : ""));
        return pr;
      }
      var c = F.controls();
      F.select(c, "Confidence", [["90", "90%"], ["95", "95%"], ["99", "99%"]], conf, function (v) { conf = v; runs = 0; hitsAll = 0; totAll = 0; draw(true); });
      F.select(c, "Questions n", [["20", "n = 20"], ["100", "n = 100"], ["400", "n = 400"], ["2000", "n = 2,000"]], String(n), function (v) {
        n = parseInt(v, 10); est = simulate(); runs = 0; hitsAll = 0; totAll = 0; draw(true);
      });
      F.button(c, "Run 100 new experiments", function () { seed++; est = simulate(); draw(true); }).className = "primary";
      ro = F.readout();
      return draw(true);
    }
  });

  /* ============================================================ Phase 7 · Optimization */

  Figs.define("mid-op-kkt-ball", {
    title: "An inequality constraint is either inactive (λ = 0) or active, pushing back with λ ≥ 0",
    libs: ["jsxgraph"],
    hint: "Minimize ‖x − a‖² subject to ‖x‖ ≤ 1: find the allowed point closest to a. Drag the orange point a. Inside the green disk the answer is a itself and the constraint is inactive (λ = 0). Outside, the answer x* is a pulled back onto the circle, the constraint is active, and at x* the two gradients line up: −∇f (toward a) is λ times ∇g (straight out), with λ = ‖a‖ − 1 ≥ 0. Reading a as a gradient vector, this is exactly gradient clipping at norm 1.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      stage.style.maxWidth = "620px"; stage.style.margin = "0 auto";
      var b = F.board(stage, { boundingbox: [-2.9, 2.3, 2.9, -2.3] });
      function ink(color, width, more) {
        var o = { strokeColor: color, highlightStrokeColor: color, strokeWidth: width || 2, highlight: false, fixed: true }, k;
        for (k in (more || {})) o[k] = more[k];
        return o;
      }
      b.create("circle", [[0, 0], 1], ink(t.c.green, 2, { fillColor: t.c.green, fillOpacity: 0.16, highlightFillOpacity: 0.16 }));
      b.create("text", [-0.8, 0.42, "‖x‖ ≤ 1"], { fontSize: 13, strokeColor: t.c.green, fixed: true, highlight: false });
      var A = b.create("point", [2.0, 1.2], { name: "a", size: 6, layer: 10, fillColor: t.c.orange, strokeColor: t.c.orange, highlightFillColor: t.c.orange,
        highlightStrokeColor: t.c.orange, showInfobox: false, label: { offset: [10, 10], fontSize: 15, strokeColor: t.c.orange, highlight: false } });
      function na() { return Math.sqrt(A.X() * A.X() + A.Y() * A.Y()); }
      function act() { return na() > 1; }
      function sx() { return act() ? A.X() / na() : A.X(); }
      function sy() { return act() ? A.Y() / na() : A.Y(); }
      // a level set of f = ‖x − a‖² through x*: the circle around a that just touches the disk
      b.create("circle", [A, function () { return act() ? na() - 1 : 0.0001; }], ink(t.muted, 1.2, { dash: 2, fillOpacity: 0 }));
      // −½∇f(x*) = a − x* (runs from x* to a) and ½∇g(x*) = x* (unit length, straight out)
      b.create("segment", [[sx, sy], [function () { return A.X(); }, function () { return A.Y(); }]],
        ink(t.c.orange, 3, { lastArrow: { type: 2, size: 5 }, visible: true }));
      b.create("segment", [[sx, sy], [function () { return sx() * (act() ? 1.6 : 1); }, function () { return sy() * (act() ? 1.6 : 1); }]],
        ink(t.c.purple, 3, { lastArrow: { type: 2, size: 5 }, dash: 0 }));
      b.create("text", [function () { return sx() * 1.6 + 0.08; }, function () { return sy() * 1.6 - 0.12; }, function () { return act() ? "∇g" : ""; }],
        { fontSize: 14, strokeColor: t.c.purple, fixed: true, highlight: false });
      b.create("text", [function () { return (sx() + A.X()) / 2 - 0.1; }, function () { return (sy() + A.Y()) / 2 + 0.2; }, function () { return act() ? "−∇f" : ""; }],
        { fontSize: 14, strokeColor: t.c.orange, fixed: true, highlight: false });
      b.create("point", [sx, sy], { name: "x*", size: 5, fixed: true, fillColor: t.fg, strokeColor: t.fg, showInfobox: false,
        label: { offset: [-26, -14], fontSize: 15, strokeColor: t.fg, highlight: false } });
      var ro = F.readout();
      function upd() {
        var n = na(), lam = act() ? n - 1 : 0;
        var head = "a = (" + F.fmt(A.X(), 2) + ", " + F.fmt(A.Y(), 2) + "),  ‖a‖ = " + F.fmt(n, 2);
        if (!act()) {
          ro.set(head + " ≤ 1:  the constraint is INACTIVE.  x* = a,  λ = 0,  g(x*) = " + F.fmt(n * n - 1, 2) + " < 0" +
            "\ncomplementary slackness: λ·g(x*) = 0 · " + F.fmt(n * n - 1, 2) + " = 0.   (Clipping leaves a vector this short alone.)");
        } else {
          ro.set(head + " > 1:  the constraint is ACTIVE.  x* = a/‖a‖ = (" + F.fmt(sx(), 2) + ", " + F.fmt(sy(), 2) + "),  g(x*) = 0" +
            "\nstationarity: −∇f(x*) = 2(a − x*) = λ·∇g(x*) = λ·2x*  with  λ = ‖a‖ − 1 = " + F.fmt(lam, 2) + " ≥ 0.  (Clipping: ×1/" + F.fmt(n, 2) + ")");
        }
      }
      b.on("update", upd);
      upd();
    }
  });
  /* ============================================================ Phase 9 · Discrete math */

  Figs.define("mid-dm-toposort", {
    title: "Topological order, one step at a time: always take a vertex with no remaining incoming edges",
    libs: ["d3"],
    hint: "Green outlines mark the free vertices: every arrow into them comes from a vertex already taken. Click a free vertex to take it next, or press “Take next” to take the top one. Taken vertices get their position number, and their outgoing arrows fade. When several vertices are free you have a choice, so the order is not unique. The computation graph is evaluated forward in this order, and backpropagation runs it in reverse.",
    render: function (F) {
      var t = F.t, d3 = window.d3, W = 800, H = 300;
      var PRE = {
        courses: {
          nodes: [{ id: "Calculus", x: 120, y: 60 }, { id: "Linear algebra", x: 120, y: 150 }, { id: "Probability", x: 120, y: 240 },
            { id: "Multivariable", x: 420, y: 105 }, { id: "ML", x: 690, y: 175 }],
          edges: [["Calculus", "Multivariable"], ["Linear algebra", "Multivariable"], ["Multivariable", "ML"], ["Probability", "ML"]],
          what: "courses"
        },
        graph: {
          nodes: [{ id: "w", x: 70, y: 50 }, { id: "x", x: 70, y: 120 }, { id: "b", x: 70, y: 190 }, { id: "y", x: 70, y: 260 },
            { id: "u = w·x", x: 250, y: 85 }, { id: "v = u + b", x: 410, y: 140 }, { id: "e = v − y", x: 560, y: 200 }, { id: "L = e²", x: 715, y: 200 }],
          edges: [["w", "u = w·x"], ["x", "u = w·x"], ["u = w·x", "v = u + b"], ["b", "v = u + b"], ["v = u + b", "e = v − y"], ["y", "e = v − y"], ["e = v − y", "L = e²"]],
          what: "computation"
        }
      };
      var key = "courses", order = [];
      var stage = F.stage(Math.round(H * 0.6), "fig-ratio");
      stage.style.height = "auto"; stage.style.aspectRatio = W + " / " + H;
      var svg = F.svg(stage, W, H);
      var mid = "middm" + Math.floor(Math.random() * 1e9);
      svg.append("defs").selectAll("marker").data([["n", t.muted], ["d", t.faint]]).enter().append("marker")
        .attr("id", function (d) { return mid + d[0]; }).attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5)
        .attr("markerUnits", "userSpaceOnUse").attr("markerWidth", 11).attr("markerHeight", 11).attr("orient", "auto")
        .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", function (d) { return d[1]; });
      var gE = svg.append("g"), gN = svg.append("g"), ro;
      function P() { return PRE[key]; }
      function byId(id) { return P().nodes.filter(function (n) { return n.id === id; })[0]; }
      function boxW(id) { return Math.max(64, 11 * id.length + 26); }
      function free() {
        return P().nodes.filter(function (n) {
          return order.indexOf(n.id) < 0 && P().edges.every(function (e) { return e[1] !== n.id || order.indexOf(e[0]) >= 0; });
        }).map(function (n) { return n.id; });
      }
      function take(id) { if (free().indexOf(id) >= 0) { order.push(id); draw(); } }
      function draw() {
        var fr = free();
        gE.selectAll("*").remove(); gN.selectAll("*").remove();
        P().edges.forEach(function (e) {
          var a = byId(e[0]), b = byId(e[1]), done = order.indexOf(e[0]) >= 0;
          var dx = b.x - a.x, dy = b.y - a.y, len = Math.sqrt(dx * dx + dy * dy);
          // start and end at the box edges (boxes are 40 tall)
          var sa = Math.min(boxW(a.id) / 2 / Math.abs(dx || 1e-9), 20 / Math.abs(dy || 1e-9));
          var sb = Math.min(boxW(b.id) / 2 / Math.abs(dx || 1e-9), 20 / Math.abs(dy || 1e-9));
          gE.append("line").attr("x1", a.x + dx * sa).attr("y1", a.y + dy * sa).attr("x2", b.x - dx * sb - 3 * dx / len).attr("y2", b.y - dy * sb - 3 * dy / len)
            .attr("stroke", done ? t.faint : t.muted).attr("stroke-width", done ? 1.4 : 2).attr("stroke-dasharray", done ? "5 4" : null)
            .attr("marker-end", "url(#" + mid + (done ? "d" : "n") + ")");
        });
        P().nodes.forEach(function (n) {
          var pos = order.indexOf(n.id), isFree = fr.indexOf(n.id) >= 0, w = boxW(n.id);
          var g = gN.append("g").style("cursor", isFree ? "pointer" : "default").on("click", function () { take(n.id); });
          g.append("rect").attr("x", n.x - w / 2).attr("y", n.y - 20).attr("width", w).attr("height", 40).attr("rx", 9)
            .attr("fill", pos >= 0 ? F.alpha(t.c.blue, 0.16) : t.panel)
            .attr("stroke", isFree ? t.c.green : pos >= 0 ? t.c.blue : t.faint).attr("stroke-width", isFree ? 3 : 1.6);
          g.append("text").attr("x", n.x).attr("y", n.y + 5).attr("text-anchor", "middle").attr("font-size", 15)
            .attr("fill", pos >= 0 ? t.muted : t.fg).text(n.id);
          if (pos >= 0) {
            g.append("circle").attr("cx", n.x - w / 2).attr("cy", n.y - 20).attr("r", 12).attr("fill", t.c.blue);
            g.append("text").attr("x", n.x - w / 2).attr("y", n.y - 15).attr("text-anchor", "middle").attr("font-size", 13)
              .attr("font-weight", 700).attr("fill", t.bg).text(pos + 1);
          }
        });
        var msg;
        if (order.length === P().nodes.length) {
          msg = "Done. Order: " + order.join("  →  ") + "\nEvery arrow points forward in this list.";
          if (P().what === "computation") msg += "\nBackpropagation visits the same vertices in reverse: " + order.slice().reverse().join(", ") + ".";
        } else {
          msg = "Step " + (order.length + 1) + ":  free = { " + fr.join(", ") + " }" + (fr.length > 1 ? "   (a choice: any of them is correct)" : "") +
            "\nOrder so far: " + (order.length ? order.join("  →  ") : "(empty)");
        }
        ro.set(msg);
      }
      var c = F.controls();
      F.select(c, "Graph", [["courses", "course prerequisites (the worked example)"], ["graph", "computation graph of L = (w·x + b − y)²"]], key,
        function (v) { key = v; order = []; draw(); });
      F.button(c, "Take next ▸", function () { var fr = free(); if (fr.length) take(fr[0]); }).className = "primary";
      F.button(c, "Reset", function () { order = []; draw(); });
      ro = F.readout();
      draw();
    }
  });
})();
