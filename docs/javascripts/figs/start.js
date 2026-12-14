/* Figures for the home page and Start Here pages.
 * These are also the reference examples for each library (see AUTHORING.md):
 *   llm-pipeline   D3        an LLM generating text, token by token
 *   fit-line       JSXGraph  learning = choosing parameters that minimize a loss
 *   loss-landscape Plotly    gradient descent rolling downhill on a loss surface   */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ------------------------------------------------------------------ D3 */
  Figs.define("llm-pipeline", {
    title: "What an LLM does, one token at a time",
    libs: ["d3"],
    hint: "Press “Sample next token”. Lower the temperature to make the choice more predictable; raise it to make it more random. (The probabilities are a toy example, not a real model.)",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 430;
      var stage = F.stage(H * 0.62, "fig-ratio");
      stage.style.height = "auto";
      stage.style.aspectRatio = W + " / " + H;
      var svg = F.svg(stage, W, H);

      // A tiny hand-written "model": next-token logits for a few contexts.
      var NEXT = {
        " the": [[" mat", 3.2], [" floor", 2.4], [" sofa", 1.9], [" bed", 1.6], [" roof", 1.0]],
        " mat": [[".", 3.0], [" and", 2.2], [",", 1.8], [" while", 1.1], [" all", 0.6]],
        " floor": [[".", 2.8], [" and", 2.1], [",", 1.7], [" by", 1.2], [" near", 0.8]],
        " sofa": [[".", 2.7], [" and", 2.2], [",", 1.6], [" again", 1.1], [" all", 0.7]],
        ".": [[" It", 2.5], [" The", 2.2], [" Then", 1.4], [" She", 1.0], [" Outside", 0.6]],
        " It": [[" was", 3.0], [" purred", 2.3], [" looked", 1.8], [" slept", 1.4], [" had", 0.9]],
        " The": [[" dog", 2.6], [" sun", 2.0], [" cat", 1.9], [" room", 1.3], [" day", 0.8]],
        "*": [[".", 2.0], [" and", 1.7], [",", 1.4], [" the", 1.0], [" quietly", 0.6]]
      };
      var START = ["The", " cat", " sat", " on", " the"];
      var tokens = START.slice();
      var rand = F.rng(7);
      var T = 1.0;

      function hash(s) { var h = 2166136261; for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
      function tokenId(s) { return hash(s) % 50257; }
      function embedding(s) { var r = F.rng(hash(s)); var v = []; for (var i = 0; i < 6; i++) v.push(F.randn(r) * 0.6); return v; }
      function candidates() { return NEXT[tokens[tokens.length - 1]] || NEXT["*"]; }
      function probs() { return F.softmax(candidates().map(function (c) { return c[1]; }), T); }
      var color = d3.scaleLinear().domain([-1.2, 0, 1.2]).range([t.c.blue, t.dark ? "#2b303b" : "#f1f3f5", t.c.red]).clamp(true);

      // Static scaffolding: stage labels and the Transformer box.
      var L = 132; // left margin for stage labels
      var labels = [["① Text → tokens", 34], ["② Token → vector", 108], ["③ Transformer", 205], ["④ Next-token odds", 300]];
      svg.selectAll("text.stage").data(labels).enter().append("text")
        .attr("x", 8).attr("y", function (d) { return d[1]; })
        .attr("font-size", 13).attr("font-weight", 650).attr("fill", t.muted).text(function (d) { return d[0]; });
      svg.append("rect").attr("x", L).attr("y", 178).attr("width", W - L - 12).attr("height", 52).attr("rx", 10)
        .attr("fill", F.alpha(t.c.purple, 0.12)).attr("stroke", t.c.purple).attr("stroke-width", 1.5);
      svg.append("text").attr("x", L + (W - L - 12) / 2).attr("y", 200).attr("text-anchor", "middle")
        .attr("font-size", 13.5).attr("font-weight", 650).attr("fill", t.fg)
        .text("Transformer: dozens of layers of attention + MLP");
      svg.append("text").attr("x", L + (W - L - 12) / 2).attr("y", 220).attr("text-anchor", "middle")
        .attr("font-size", 11.5).attr("fill", t.muted)
        .text("each token can look at every token before it; the last one predicts what comes next");

      var gTok = svg.append("g"), gEmb = svg.append("g"), gArrows = svg.append("g"), gOut = svg.append("g");

      function layout() {
        var x = L, out = [];
        tokens.forEach(function (s) {
          var w = Math.max(34, s.replace(/^ /, "␣").length * 8.2 + 16);
          out.push({ s: s, x: x, w: w });
          x += w + 6;
        });
        return out;
      }

      function draw(highlight) {
        var lay = layout();
        // ① token chips
        var chips = gTok.selectAll("g.chip").data(lay, function (d, i) { return i + d.s; });
        chips.exit().remove();
        var enter = chips.enter().append("g").attr("class", "chip");
        enter.append("rect").attr("y", 16).attr("height", 26).attr("rx", 6);
        enter.append("text").attr("class", "tok").attr("y", 34).attr("text-anchor", "middle").attr("font-size", 13).attr("font-family", t.mono);
        enter.append("text").attr("class", "id").attr("y", 58).attr("text-anchor", "middle").attr("font-size", 10).attr("fill", t.muted).attr("font-family", t.mono);
        var all = enter.merge(chips);
        all.select("rect").attr("x", function (d) { return d.x; }).attr("width", function (d) { return d.w; })
          .attr("fill", function (d, i) { return F.alpha(t.series[i % 6], i === lay.length - 1 ? 0.28 : 0.14); })
          .attr("stroke", function (d, i) { return t.series[i % 6]; });
        all.select("text.tok").attr("x", function (d) { return d.x + d.w / 2; }).attr("fill", t.fg)
          .text(function (d) { return d.s.replace(/^ /, "␣"); });
        all.select("text.id").attr("x", function (d) { return d.x + d.w / 2; }).text(function (d) { return "#" + tokenId(d.s); });

        // ② embedding columns
        var cols = gEmb.selectAll("g.col").data(lay, function (d, i) { return i + d.s; });
        cols.exit().remove();
        var ce = cols.enter().append("g").attr("class", "col");
        ce.selectAll("rect").data(function (d) { return embedding(d.s).map(function (v, k) { return { v: v, k: k, d: d }; }); })
          .enter().append("rect").attr("width", 16).attr("height", 10).attr("rx", 2);
        ce.merge(cols).selectAll("rect")
          .attr("x", function (c) { return c.d.x + c.d.w / 2 - 8; })
          .attr("y", function (c) { return 76 + c.k * 11; })
          .attr("fill", function (c) { return color(c.v); });

        // arrows into the Transformer
        var ar = gArrows.selectAll("line").data(lay);
        ar.exit().remove();
        ar.enter().append("line").merge(ar)
          .attr("x1", function (d) { return d.x + d.w / 2; }).attr("x2", function (d) { return d.x + d.w / 2; })
          .attr("y1", 144).attr("y2", 176).attr("stroke", t.faint).attr("stroke-width", 1.5);

        // ④ probabilities for the next token
        var cand = candidates(), p = probs();
        var rows = cand.map(function (c, i) { return { s: c[0], p: p[i], i: i }; });
        var maxW = W - L - 160;
        var bars = gOut.selectAll("g.bar").data(rows, function (d) { return d.s; });
        bars.exit().remove();
        var be = bars.enter().append("g").attr("class", "bar");
        be.append("text").attr("class", "lab").attr("x", L + 70).attr("text-anchor", "end").attr("font-size", 13).attr("font-family", t.mono);
        be.append("rect").attr("class", "bg").attr("x", L + 80).attr("height", 18).attr("rx", 4);
        be.append("rect").attr("class", "fg").attr("x", L + 80).attr("height", 18).attr("rx", 4).attr("width", 0);
        be.append("text").attr("class", "val").attr("font-size", 12).attr("font-family", t.mono);
        var ba = be.merge(bars);
        ba.attr("transform", function (d) { return "translate(0," + (262 + d.i * 30) + ")"; });
        ba.select("text.lab").attr("y", 14).attr("fill", t.fg).text(function (d) { return d.s.replace(/^ /, "␣"); });
        ba.select("rect.bg").attr("width", maxW).attr("fill", t.panel);
        ba.select("rect.fg").transition().duration(350).attr("width", function (d) { return Math.max(2, d.p * maxW); })
          .attr("fill", function (d) { return d.i === highlight ? t.c.orange : F.alpha(t.c.blue, 0.75); });
        ba.select("text.val").attr("y", 14).attr("fill", t.muted)
          .transition().duration(350).attr("x", function (d) { return L + 88 + Math.max(2, d.p * maxW); })
          .text(function (d) { return (100 * d.p).toFixed(1) + "%"; });
        readout.set("Context: \"" + tokens.join("") + "\"   →   " + tokens.length + " tokens · temperature " + T.toFixed(2));
      }

      function sample() {
        var p = probs(), u = rand(), acc = 0, k = 0;
        for (; k < p.length - 1; k++) { acc += p[k]; if (u < acc) break; }
        draw(k);
        var chosen = candidates()[k][0];
        setTimeout(function () {
          if (tokens.length >= 11) tokens = START.slice();
          tokens.push(chosen);
          draw(-1);
        }, 650);
      }

      var c = F.controls();
      var btn = F.button(c, "Sample next token ▸", sample); btn.className = "primary";
      F.slider(c, "Temperature", { min: 0.2, max: 2, step: 0.05, value: 1 }, function (v) { T = v; draw(-1); });
      F.button(c, "Reset", function () { tokens = START.slice(); draw(-1); });
      var readout = F.readout();
      draw(-1);
    }
  });

  /* ------------------------------------------------------------ JSXGraph */
  Figs.define("fit-line", {
    title: "Learning = choosing parameters that make the error small",
    libs: ["jsxgraph"],
    hint: "Drag the blue data points. Tick “Let me fit it” and drag the two orange handles to beat the computer: the squares show each squared error, and the loss is their average.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      var b = F.board(stage, { boundingbox: [-0.8, 10.5, 10.8, -0.8], keepaspectratio: false });
      var data = [[1, 2.2], [2.5, 2.9], [4, 4.6], [5.5, 4.4], [7, 6.9], [8.5, 7.1]];
      var pts = data.map(function (d) {
        return b.create("point", d, { name: "", size: 5, fillColor: t.c.blue, strokeColor: t.c.blue, highlightFillColor: t.c.blue, highlightStrokeColor: t.c.blue, showInfobox: false });
      });
      var manual = false;
      var A = b.create("point", [0.5, 1], { name: "", size: 6, face: "o", fillColor: t.c.orange, strokeColor: t.c.orange, visible: false, showInfobox: false });
      var B = b.create("point", [9.5, 8], { name: "", size: 6, face: "o", fillColor: t.c.orange, strokeColor: t.c.orange, visible: false, showInfobox: false });

      function best() {
        var n = pts.length, sx = 0, sy = 0, sxx = 0, sxy = 0;
        pts.forEach(function (p) { var x = p.X(), y = p.Y(); sx += x; sy += y; sxx += x * x; sxy += x * y; });
        var den = n * sxx - sx * sx;
        var w = Math.abs(den) < 1e-9 ? 0 : (n * sxy - sx * sy) / den;
        return { w: w, b: (sy - w * sx) / n };
      }
      function current() {
        if (!manual) return best();
        var dx = B.X() - A.X();
        var w = Math.abs(dx) < 1e-6 ? 1e6 : (B.Y() - A.Y()) / dx;
        return { w: w, b: A.Y() - w * A.X() };
      }
      function mse(m) { var s = 0; pts.forEach(function (p) { var r = p.Y() - (m.w * p.X() + m.b); s += r * r; }); return s / pts.length; }

      // The model line  ŷ = w·x + b, written as  b + w·x − y = 0.
      b.create("line", [function () { return current().b; }, function () { return current().w; }, -1],
        { strokeColor: t.c.orange, strokeWidth: 2.5, highlight: false, fixed: true });
      // The best line stays visible as a dashed guide when you fit by hand.
      var showBest = false;
      var bestLine = b.create("line", [function () { return best().b; }, function () { return best().w; }, -1],
        { strokeColor: t.c.green, strokeWidth: 1.5, dash: 2, highlight: false, fixed: true, visible: false });
      function syncBest() { bestLine.setAttribute({ visible: manual && showBest }); }

      pts.forEach(function (p) {
        // residual: vertical segment from the point to the line
        b.create("segment", [p, [function () { return p.X(); }, function () { var m = current(); return m.w * p.X() + m.b; }]],
          { strokeColor: t.c.red, strokeWidth: 1.5, highlight: false, fixed: true });
        // squared error, drawn as an actual square next to the residual
        var sq = b.create("curve", [[0], [0]], { strokeColor: F.alpha(t.c.red, 0.6), fillColor: t.c.red, fillOpacity: 0.12, strokeWidth: 1, highlight: false });
        sq.updateDataArray = function () {
          var m = current(), x = p.X(), y = p.Y(), yh = m.w * x + m.b, r = y - yh;
          // keep it square on screen: convert the vertical side to horizontal units
          var sx = Math.abs(r) * (b.unitY / b.unitX);
          this.dataX = [x, x + sx, x + sx, x, x];
          this.dataY = [yh, yh, y, y, yh];
        };
      });

      var c = F.controls();
      F.toggle(c, "Let me fit it", false, function (on) {
        manual = on; A.setAttribute({ visible: on }); B.setAttribute({ visible: on }); syncBest(); b.update(); upd();
      });
      F.toggle(c, "Show the best line while I fit", false, function (on) { showBest = on; syncBest(); b.update(); });
      var out = F.readout();
      function upd() {
        var m = current(), bm = best();
        var lines = (manual ? "Your line:  " : "Best line:  ") + "ŷ = " + F.fmt(m.w, 2) + "·x + " + F.fmt(m.b, 2) +
          "      loss (mean squared error) = " + F.fmt(mse(m), 3);
        if (manual) lines += "\nBest possible loss (least squares) = " + F.fmt(mse(bm), 3) +
          (mse(m) - mse(bm) < 0.01 ? "   🎉 you found it" : "");
        out.set(lines);
      }
      b.on("update", upd);
      upd();
    }
  });

  /* -------------------------------------------------------------- Plotly */
  Figs.define("loss-landscape", {
    title: "Training = rolling downhill on the loss surface",
    libs: ["plotly"],
    hint: "Press “Run gradient descent”. Change the learning rate: too small crawls, too large overshoots. Click the right-hand map to start somewhere else: start on the right and you get stuck in a local minimum (a valley that is not the lowest one). Drag the 3D plot to rotate it.",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      function L(x, y) { return 0.16 * (x * x + 2 * y * y) + 0.9 * Math.sin(1.1 * x) * Math.cos(1.3 * y) + 1.2; }
      function grad(x, y) {
        return [0.32 * x + 0.9 * 1.1 * Math.cos(1.1 * x) * Math.cos(1.3 * y),
          0.64 * y - 0.9 * 1.3 * Math.sin(1.1 * x) * Math.sin(1.3 * y)];
      }
      var xs = F.linspace(-4, 4, 61), ys = F.linspace(-3, 3, 47);
      var Z = ys.map(function (y) { return xs.map(function (x) { return L(x, y); }); });

      var row = F.el("div", "fig-row", null, F.body);
      var d3d = F.el("div", "fig-stage", null, row); d3d.style.height = "340px";
      var d2d = F.el("div", "fig-stage", null, row); d2d.style.height = "340px";

      var start = [-3.4, 2.4], lr = 0.5, path = [start.slice()];
      function compute() {
        path = [start.slice()];
        var p = start.slice();
        for (var i = 0; i < 60; i++) {
          var g = grad(p[0], p[1]);
          p = [p[0] - lr * g[0], p[1] - lr * g[1]];
          if (!isFinite(p[0]) || Math.abs(p[0]) > 50) break;
          path.push(p.slice());
        }
      }
      function pathTrace3d(k) {
        var pp = path.slice(0, k);
        return { type: "scatter3d", mode: "lines+markers", x: pp.map(function (q) { return q[0]; }), y: pp.map(function (q) { return q[1]; }),
          z: pp.map(function (q) { return L(q[0], q[1]) + 0.04; }), line: { color: t.c.orange, width: 6 }, marker: { size: 3, color: t.c.orange }, hoverinfo: "skip" };
      }
      function pathTrace2d(k) {
        var pp = path.slice(0, k);
        return { type: "scatter", mode: "lines+markers", x: pp.map(function (q) { return q[0]; }), y: pp.map(function (q) { return q[1]; }),
          line: { color: t.c.orange, width: 2.5 }, marker: { size: 6, color: t.c.orange }, hoverinfo: "skip" };
      }
      var surf = { type: "surface", x: xs, y: ys, z: Z, colorscale: "Viridis", showscale: false, opacity: 0.92,
        contours: { z: { show: true, usecolormap: true, project: { z: false }, width: 1 } }, hovertemplate: "w₁=%{x:.2f}<br>w₂=%{y:.2f}<br>loss=%{z:.3f}<extra></extra>" };
      var cont = { type: "contour", x: xs, y: ys, z: Z, colorscale: "Viridis", showscale: false, ncontours: 22,
        contours: { coloring: "heatmap" }, line: { width: 0.5, color: "rgba(255,255,255,0.35)" }, hovertemplate: "w₁=%{x:.2f}<br>w₂=%{y:.2f}<br>loss=%{z:.3f}<extra></extra>" };

      var frame = 1;
      compute();
      var ready3 = F.plot(d3d, [surf, pathTrace3d(1)], {
        margin: { l: 0, r: 0, t: 0, b: 0 },
        scene: { xaxis: { title: { text: "w₁" } }, yaxis: { title: { text: "w₂" } }, zaxis: { title: { text: "loss" } },
          camera: { eye: { x: -1.5, y: -1.5, z: 1.05 } }, aspectmode: "manual", aspectratio: { x: 1.3, y: 1, z: 0.6 } }
      });
      var ready2 = F.plot(d2d, [cont, pathTrace2d(1)], {
        margin: { l: 44, r: 10, t: 10, b: 40 },
        xaxis: { title: { text: "w₁" }, range: [-4, 4] }, yaxis: { title: { text: "w₂" }, range: [-3, 3] }
      });

      function show(k) {
        P.restyle(d3d, { x: [pathTrace3d(k).x], y: [pathTrace3d(k).y], z: [pathTrace3d(k).z] }, [1]);
        P.restyle(d2d, { x: [pathTrace2d(k).x], y: [pathTrace2d(k).y] }, [1]);
        var q = path[Math.min(k, path.length) - 1];
        out.set("step " + (Math.min(k, path.length) - 1) + "   w = (" + F.fmt(q[0], 2) + ", " + F.fmt(q[1], 2) + ")   loss = " + F.fmt(L(q[0], q[1]), 3) +
          "\nupdate rule:  w ← w − learning_rate × gradient(w)");
      }
      var acc = 0;
      var anim = F.animate(function (dt) {
        acc += dt;
        if (acc < 0.08) return true;
        acc = 0; frame++;
        show(frame);
        return frame < path.length;
      });
      function reset() { anim.stop(); compute(); frame = 1; show(1); }

      var c = F.controls();
      var run = F.button(c, "Run gradient descent ▸", function () { if (frame >= path.length) { frame = 1; } anim.start(); });
      run.className = "primary";
      F.slider(c, "Learning rate", { min: 0.05, max: 2.2, step: 0.05, value: lr }, function (v) { lr = v; reset(); });
      F.button(c, "Random start", function () { var r = Math.random; start = [-3.8 + 7.6 * r(), -2.8 + 5.6 * r()]; reset(); });
      var out = F.readout();
      return Promise.all([ready3, ready2]).then(function () {
        d2d.on("plotly_click", function (ev) {
          if (!ev || !ev.points || !ev.points.length) return;
          start = [ev.points[0].x, ev.points[0].y]; reset();
        });
        show(1);
      });
    }
  });
  /* ------------------------------------------------- D3: learning-path map */
  // Built from the .path-stage blocks on the page, so the list lives in one place.
  Figs.define("p1-path-map", {
    title: "Your map of the path",
    libs: ["d3"],
    hint: "Green: pages you have marked complete. Orange: where to continue. Click any stop to open it.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var prog = window.LDDProgress ? window.LDDProgress.load() : {};
      var keyOf = window.LDDProgress ? window.LDDProgress.keyOf : function () { return null; };
      var stages = Array.prototype.map.call(document.querySelectorAll(".path-stage"), function (st) {
        var h = st.querySelector("h3");
        var name = h ? h.textContent.replace(/^Stage\s*/, "").replace(/¶$/, "").trim() : "";
        var items = Array.prototype.map.call(st.querySelectorAll(".progress-list a[href]"), function (a) {
          var txt = a.textContent.trim();
          var m = txt.match(/^(M\d+|ML\d+|\d+)\./);
          return { title: txt, id: m ? m[1] : txt.split(/[\s:&]/)[0], href: a.href, done: !!prog[keyOf(a.href)] };
        });
        return { name: name, items: items };
      }).filter(function (s) { return s.items.length; });
      if (!stages.length) { F.readout().set("(no stages on this page)"); return; }

      var W = 820, rowH = 46, top = 22, x0 = 300, maxN = d3.max(stages, function (s) { return s.items.length; });
      var dx = Math.min(92, (W - x0 - 70) / Math.max(1, maxN - 1));
      var H = top + stages.length * rowH + 4;
      var stage = F.stage(H);
      stage.style.height = "auto"; stage.style.aspectRatio = W + " / " + H;
      var svg = F.svg(stage, W, H);

      var pts = [], next = null;
      stages.forEach(function (s, i) {
        s.items.forEach(function (it, j) {
          it.x = x0 + j * dx; it.y = top + i * rowH + 8; it.stage = i;
          pts.push(it);
          if (!it.done && !next) next = it;
        });
      });
      // the line through every stop, in order
      var line = [];
      pts.forEach(function (p, k) {
        if (k > 0 && p.stage !== pts[k - 1].stage) {
          var q = pts[k - 1];   // go right of the last label, down, then back left above the next row
          line.push([q.x + 20, q.y], [q.x + 20, p.y - 14], [p.x, p.y - 14]);
        }
        line.push([p.x, p.y]);
      });
      svg.append("path").attr("d", d3.line().curve(d3.curveLinear)(line))
        .attr("fill", "none").attr("stroke", t.faint).attr("stroke-width", 3).attr("stroke-linejoin", "round");

      // stage labels + per-stage progress
      svg.selectAll("text.st").data(stages).enter().append("text")
        .attr("x", 6).attr("y", function (s, i) { return top + i * rowH + 12; })
        .attr("font-size", 12.5).attr("font-weight", 600).attr("fill", t.fg)
        .text(function (s) { var n = s.name.split(/[:,]/)[0]; return n.length > 40 ? n.slice(0, 39) + "…" : n; });
      svg.selectAll("text.cnt").data(stages).enter().append("text")
        .attr("x", W - 6).attr("text-anchor", "end").attr("y", function (s, i) { return top + i * rowH + 12; })
        .attr("font-size", 11).attr("fill", t.muted).attr("font-family", t.mono)
        .text(function (s) { return s.items.filter(function (x) { return x.done; }).length + "/" + s.items.length; });

      var g = svg.selectAll("g.stop").data(pts).enter().append("a")
        .attr("href", function (p) { return p.href; }).append("g").attr("class", "stop").style("cursor", "pointer");
      g.append("title").text(function (p) { return p.title + (p.done ? "  ✓ complete" : ""); });
      g.filter(function (p) { return p === next; }).append("circle")
        .attr("cx", function (p) { return p.x; }).attr("cy", function (p) { return p.y; }).attr("r", 15)
        .attr("fill", "none").attr("stroke", t.c.orange).attr("stroke-width", 2).attr("opacity", 0.6);
      g.append("circle").attr("cx", function (p) { return p.x; }).attr("cy", function (p) { return p.y; }).attr("r", 9)
        .attr("fill", function (p) { return p.done ? t.c.green : p === next ? t.c.orange : t.bg; })
        .attr("stroke", function (p) { return p.done ? t.c.green : p === next ? t.c.orange : t.muted; })
        .attr("stroke-width", 2);
      g.append("text").attr("x", function (p) { return p.x; }).attr("y", function (p) { return p.y + 23; })
        .attr("text-anchor", "middle").attr("font-size", 10.5).attr("font-family", t.mono)
        .attr("fill", function (p) { return p === next ? t.c.orange : t.muted; })
        .text(function (p) { return p.id; });

      var done = pts.filter(function (p) { return p.done; }).length;
      var out = F.readout();
      if (next) out.html(done + " of " + pts.length + " pages complete.  Next up: <a href=\"" + next.href + "\">" + next.title + "</a>");
      else out.set("All " + pts.length + " pages complete. Time for the optional depth sections!");
    }
  });
})();
