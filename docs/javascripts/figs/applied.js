/* Figures for Part VII · Applying LLMs (Ch. 25–29). See AUTHORING.md §5.
 *
 *   Ch. 25  c25-context-window   D3      what fills a context window, and the cacheable prefix
 *           c25-icl-posterior    Plotly  in-context examples as evidence about the task (Bayes)
 *           c25-lost-in-middle   Plotly  accuracy vs position of the relevant document (Liu et al.)
 *   Ch. 26  c26-embedding-map    JSXGraph dense retrieval: top-k neighbours by cosine similarity (angle)
 *           c26-bm25             Plotly  BM25 term-frequency saturation and length normalization
 *           c26-chunking         DOM     chunk size and overlap on a sample passage (rag.py's chunk_text)
 *           c26-metrics          D3      recall@k, precision@k, reciprocal rank and nDCG on one ranked list
 *   Ch. 27  c27-agent-loop       D3      the agent loop on the weather example; the context grows
 *           c27-workflows        D3      the five workflow patterns (and an agent) as diagrams
 *           c27-compounding      Plotly  p^n, and what verification with retries buys
 *   Ch. 28  c28-streaming        D3      streaming vs waiting: time to first token and decode rate
 *           c28-cache-prefix     D3      prompt caching is a prefix match: edit a block, lose the rest
 *           c28-cache-cost       Plotly  cost of a multi-turn conversation, with and without caching
 *   Ch. 29  c29-ci               Plotly  confidence interval of an eval score vs number of questions
 *           c29-paired           Plotly  questions needed to detect a difference: unpaired vs paired
 *           c29-kappa            D3      raw agreement vs Cohen's kappa for an LLM judge             */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ---------------------------------------------------------------- helpers */
  function fmtInt(n) { return Math.round(n).toLocaleString("en-US"); }
  function fmtTok(n) {
    if (n >= 1e6) return F_fmt(n / 1e6, 2) + "M";
    if (n >= 1e3) return F_fmt(n / 1e3, 1) + "K";
    return String(Math.round(n));
  }
  function F_fmt(v, d) { var s = v.toFixed(d); if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, ""); return s; }
  function money(v) {
    if (v >= 100) return "$" + fmtInt(v);
    if (v >= 1) return "$" + v.toFixed(2);
    if (v >= 0.01) return "$" + v.toFixed(3);
    return "$" + v.toFixed(5);
  }
  /* A D3 stage whose height follows the viewBox aspect ratio. */
  function ratioStage(F, W, H) {
    var stage = F.stage(Math.round(H * 0.6), "fig-ratio");
    stage.style.height = "auto";
    stage.style.aspectRatio = W + " / " + H;
    return F.svg(stage, W, H);
  }
  function arrowMarker(svg, id, color) {
    svg.append("defs").append("marker").attr("id", id).attr("viewBox", "0 0 10 10")
      .attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", color);
    return "url(#" + id + ")";
  }
  var uidN = 0;
  function uid(p) { return p + "-" + (++uidN); }

  /* =================================================================== Ch. 25 */

  Figs.define("c25-context-window", {
    title: "What fills a context window, and which part can be cached",
    libs: ["d3"],
    hint: "Pick a use case and a window size. The top bar is the whole window; the bottom bar zooms in on the tokens used. Token counts are typical orders of magnitude for illustration, not measurements.",
    render: function (F) {
      var t = F.t;
      var W = 820, H = 300;
      var svg = ratioStage(F, W, H);
      var PARTS = [
        { k: "system", name: "System prompt", c: t.c.blue, stable: true },
        { k: "tools", name: "Tool definitions", c: t.c.purple, stable: true },
        { k: "examples", name: "Examples", c: t.c.teal, stable: true },
        { k: "history", name: "History + tool results", c: t.c.orange, stable: true },
        { k: "retrieved", name: "Retrieved documents", c: t.c.green, stable: false },
        { k: "question", name: "The question", c: t.c.red, stable: false },
        { k: "answer", name: "Room for the answer", c: t.c.gray, stable: false }
      ];
      var SCEN = {
        chat: { name: "Chat assistant", v: { system: 1500, tools: 0, examples: 0, history: 6000, retrieved: 0, question: 200, answer: 4000 } },
        rag: { name: "RAG question answering", v: { system: 800, tools: 0, examples: 1200, history: 1000, retrieved: 8000, question: 100, answer: 2000 } },
        agent: { name: "Coding agent, step 40", v: { system: 3000, tools: 6000, examples: 0, history: 140000, retrieved: 2000, question: 300, answer: 16000 } },
        compact: { name: "Same agent, after compaction", v: { system: 3000, tools: 6000, examples: 0, history: 14000, retrieved: 2000, question: 300, answer: 16000 } }
      };
      var scen = "chat", win = 200000;
      var X0 = 20, BW = W - 40;
      var gTop = svg.append("g"), gBot = svg.append("g"), gLeg = svg.append("g");

      function draw() {
        var v = SCEN[scen].v;
        var total = PARTS.reduce(function (s, p) { return s + v[p.k]; }, 0);
        var prefix = PARTS.filter(function (p) { return p.stable; }).reduce(function (s, p) { return s + v[p.k]; }, 0);
        gTop.selectAll("*").remove(); gBot.selectAll("*").remove(); gLeg.selectAll("*").remove();

        // --- top: the whole window
        gTop.append("text").attr("x", X0).attr("y", 22).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg)
          .text("The whole window: " + fmtTok(win) + " tokens");
        gTop.append("rect").attr("x", X0).attr("y", 32).attr("width", BW).attr("height", 30).attr("rx", 5)
          .attr("fill", t.panel).attr("stroke", t.faint);
        var x = X0, sc = BW / win;
        PARTS.forEach(function (p) {
          var w = v[p.k] * sc;
          if (v[p.k] <= 0) return;
          var vis = Math.max(0, Math.min(w, X0 + BW - x));
          if (vis > 0) gTop.append("rect").attr("x", x).attr("y", 32).attr("width", Math.max(vis, 1.2)).attr("height", 30)
            .attr("fill", p.k === "answer" ? F.alpha(p.c, 0.35) : p.c);
          x += w;
        });
        var over = total > win;
        if (over) {
          gTop.append("rect").attr("x", X0).attr("y", 32).attr("width", BW).attr("height", 30).attr("rx", 5)
            .attr("fill", "none").attr("stroke", t.c.red).attr("stroke-width", 3);
          gTop.append("text").attr("x", X0 + BW - 6).attr("y", 52).attr("text-anchor", "end").attr("font-size", 12.5)
            .attr("font-weight", 700).attr("fill", t.dark ? "#fff" : "#fff").text("does not fit: " + fmtTok(total - win) + " too many");
        } else {
          gTop.append("text").attr("x", Math.min(X0 + total * sc + 6, X0 + BW - 4)).attr("y", 52)
            .attr("text-anchor", total * sc > BW - 120 ? "end" : "start").attr("font-size", 12).attr("fill", t.muted)
            .text(total * sc > BW - 120 ? "" : "free: " + fmtTok(win - total));
        }

        // --- bottom: zoom on what is used
        var y2 = 112;
        gBot.append("text").attr("x", X0).attr("y", y2 - 26).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg)
          .text("Zoom on the " + fmtTok(total) + " tokens used, in the order the model reads them");
        var s2 = BW / total, xx = X0, cut = X0 + prefix * s2;
        PARTS.forEach(function (p) {
          var n = v[p.k];
          if (n <= 0) return;
          var w = n * s2;
          gBot.append("rect").attr("x", xx).attr("y", y2).attr("width", Math.max(w - 1, 1)).attr("height", 44)
            .attr("fill", p.k === "answer" ? F.alpha(p.c, 0.3) : F.alpha(p.c, 0.85))
            .attr("stroke", p.k === "answer" ? p.c : "none").attr("stroke-dasharray", p.k === "answer" ? "4 3" : null);
          if (w > 58) {
            gBot.append("text").attr("x", xx + w / 2).attr("y", y2 + 27).attr("text-anchor", "middle").attr("font-size", 12)
              .attr("font-weight", 650).attr("fill", p.k === "answer" ? t.fg : "#fff").text(fmtTok(n));
          }
          xx += w;
        });
        // cache boundary
        gBot.append("line").attr("x1", cut).attr("x2", cut).attr("y1", y2 - 14).attr("y2", y2 + 58)
          .attr("stroke", t.fg).attr("stroke-width", 2).attr("stroke-dasharray", "5 3");
        gBot.append("text").attr("x", cut - 6).attr("y", y2 + 74).attr("text-anchor", cut > X0 + 200 ? "end" : "start")
          .attr("dx", cut > X0 + 200 ? 0 : 12).attr("font-size", 12).attr("fill", t.fg)
          .text(cut > X0 + 200 ? "← stable prefix: same on every call, cacheable" : "← stable, cacheable prefix");
        if (X0 + BW - cut > 150) {
          gBot.append("text").attr("x", cut + 6).attr("y", y2 + 74).attr("font-size", 12).attr("fill", t.muted).text("changes per call →");
        }

        // --- legend
        var cols = 4, cw = BW / cols;
        PARTS.forEach(function (p, i) {
          var gx = X0 + (i % cols) * cw, gy = 228 + Math.floor(i / cols) * 30;
          gLeg.append("rect").attr("x", gx).attr("y", gy - 11).attr("width", 13).attr("height", 13).attr("rx", 2)
            .attr("fill", p.k === "answer" ? F.alpha(p.c, 0.35) : p.c);
          gLeg.append("text").attr("x", gx + 19).attr("y", gy).attr("font-size", 12).attr("fill", v[p.k] ? t.fg : t.muted)
            .text(p.name + ": " + (v[p.k] ? fmtTok(v[p.k]) : "none"));
        });

        out.set(SCEN[scen].name + ": " + fmtInt(total) + " of " + fmtInt(win) + " tokens (" + F.fmt(100 * total / win, 1) + "%)" +
          (over ? "  ✗ does not fit; compact the history or retrieve less" : "") +
          "\nstable prefix (cacheable) " + fmtInt(prefix) + " · per-call part " + fmtInt(total - prefix) +
          " · history is " + F.fmt(100 * v.history / total, 0) + "% of what the model reads");
      }

      var c = F.controls();
      F.select(c, "Use case", Object.keys(SCEN).map(function (k) { return [k, SCEN[k].name]; }), scen, function (s) { scen = s; draw(); });
      F.select(c, "Window", [["32000", "32K tokens"], ["200000", "200K tokens"], ["1000000", "1M tokens"]], String(win), function (s) { win = +s; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c25-icl-posterior", {
    title: "Each example is evidence about which task you mean",
    libs: ["plotly"],
    hint: "Add consistent examples and watch the belief concentrate on the intended task. Then add one contradictory example. The prior and likelihoods are the toy numbers of the worked example above.",
    render: function (F) {
      var t = F.t;
      var TASKS = ["sentiment labeling", "topic labeling", "language ID"];
      var PRIOR = [0.2, 0.5, 0.3], LIK = [0.5, 0.05, 0.025], CON = [0.01, 0.4, 0.01];
      var k = 1, contra = false;
      var div = F.stage(300);
      function post() {
        var u = PRIOR.map(function (p, i) { return p * Math.pow(LIK[i], k) * (contra ? CON[i] : 1); });
        var s = u.reduce(function (a, b) { return a + b; }, 0);
        return u.map(function (x) { return x / s; });
      }
      function draw() {
        var p = post();
        var tr = [{
          type: "bar", x: TASKS, y: PRIOR, name: "before any example (prior)",
          marker: { color: F.alpha(t.c.gray, 0.45) }, hovertemplate: "%{x}<br>prior %{y:.3f}<extra></extra>"
        }, {
          type: "bar", x: TASKS, y: p, name: "after the examples (posterior)",
          marker: { color: [t.c.blue, t.c.orange, t.c.purple] },
          text: p.map(function (v) { return v.toFixed(3); }), textposition: "outside", textfont: { color: t.fg },
          hovertemplate: "%{x}<br>posterior %{y:.3f}<extra></extra>"
        }];
        out.set("examples: " + k + " consistent" + (contra ? " + 1 contradictory" : "") +
          "   →   p(sentiment | prompt) = " + p[0].toFixed(3) + ",  p(topic | prompt) = " + p[1].toFixed(3) +
          (contra && k <= 2 ? "\nThe evidence is split: the model may blend two formats or pick the wrong task." : ""));
        return F.plot(div, tr, {
          barmode: "group", showlegend: true, legend: { orientation: "h", y: 1.13, x: 0 },
          margin: { l: 56, r: 12, t: 34, b: 40 },
          yaxis: { title: { text: "probability of the task" }, range: [0, 1.12] }, xaxis: { title: { text: "latent task (concept c)" } }
        });
      }
      var c = F.controls();
      F.slider(c, "Consistent examples", { min: 0, max: 5, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = v; draw(); });
      F.toggle(c, "add one contradictory example", false, function (on) { contra = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c25-lost-in-middle", {
    title: "Lost in the middle: accuracy depends on where the answer sits",
    libs: ["plotly"],
    hint: "Real data from Liu et al. (2023), Tables 1, 5–7: multi-document question answering with 10, 20 or 30 retrieved documents, exactly one of which contains the answer. The dashed line is the same model answering with no documents (closed-book). Pick a model.",
    render: function (F) {
      var t = F.t;
      var D = {
        "GPT-3.5-Turbo": { cb: 56.1, n10: [76.8, 61.2, 62.4], n20: [75.8, 57.2, 53.8, 55.4, 63.2], n30: [73.4, 55.1, 50.5, 50.9, 51.8, 54.9, 63.7], note: "30-document run uses the 16K version" },
        "Claude-1.3": { cb: 48.3, n10: [62.9, 58.3, 59.7], n20: [59.9, 55.9, 56.8, 57.2, 60.1], n30: [59.1, 55.1, 54.8, 55.7, 56.4, 56.2, 59.9] },
        "MPT-30B-Instruct": { cb: 31.5, n10: [60.2, 56.2, 59.7], n20: [53.7, 51.8, 52.2, 52.7, 56.3], n30: [51.6, 51.3, 51.2, 49.0, 49.6, 51.3, 54.1] },
        "LongChat-13B (16K)": { cb: 35.0, n10: [72.1, 58.9, 58.5], n20: [68.6, 57.4, 55.3, 52.5, 55.0], n30: [66.9, 54.8, 52.5, 52.9, 52.2, 51.3, 55.1] }
      };
      var POS = { n10: [1, 5, 10], n20: [1, 5, 10, 15, 20], n30: [1, 5, 10, 15, 20, 25, 30] };
      var model = "GPT-3.5-Turbo";
      var div = F.stage(340);
      function draw() {
        var d = D[model];
        var cols = { n10: t.c.teal, n20: t.c.blue, n30: t.c.purple };
        var tr = ["n10", "n20", "n30"].map(function (key) {
          return {
            type: "scatter", mode: "lines+markers", x: POS[key], y: d[key], name: key.slice(1) + " documents",
            line: { color: cols[key], width: key === "n20" ? 3 : 2 }, marker: { size: 7, color: cols[key] },
            hovertemplate: "answer in document %{x}<br>accuracy %{y:.1f}%<extra>" + key.slice(1) + " documents</extra>"
          };
        });
        tr.push({ type: "scatter", mode: "lines", x: [1, 30], y: [d.cb, d.cb], name: "closed-book (no documents)",
          line: { color: t.c.red, dash: "dash", width: 2 }, hovertemplate: "closed-book %{y:.1f}%<extra></extra>" });
        var mid = d.n20[2], first = d.n20[0];
        out.set(model + ", 20 documents: answer in document 1 → " + first.toFixed(1) + "%,  in document 10 → " + mid.toFixed(1) +
          "%,  no documents → " + d.cb.toFixed(1) + "%" + (d.note ? "\n(" + d.note + ")" : ""));
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.14, x: 0 }, margin: { l: 56, r: 14, t: 36, b: 48 },
          xaxis: { title: { text: "position of the document that contains the answer (1 = first)" }, range: [0, 31], dtick: 5 },
          yaxis: { title: { text: "accuracy (%)" }, range: [25, 82] }
        });
      }
      var c = F.controls();
      F.select(c, "Model (2023)", Object.keys(D), model, function (m) { model = m; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 26 */

  Figs.define("c26-embedding-map", {
    title: "Dense retrieval: fetch the documents closest in angle to the query",
    libs: ["jsxgraph"],
    hint: "Drag the orange query point, or pick a query. The k documents with the highest cosine similarity (the smallest angle to the query) fall inside the shaded cone and are retrieved. Drag the query further out: its length changes, the ranking doesn't. Toy 2-D vectors placed by hand; real embeddings have hundreds of dimensions.",
    render: function (F) {
      var t = F.t;
      var DOCS = [
        ["Refund policy (EU)", 15, 0.95, "top"], ["Request a refund", 33, 0.8], ["Invoice as PDF", 52, 0.9], ["Change payment card", 75, 0.98],
        ["Reset two-factor auth", 108, 0.92], ["Unlock your account", 124, 0.75], ["Add a team member", 146, 0.85],
        ["502 from load balancer", 200, 0.92], ["API rate limits", 222, 0.8], ["Status page", 246, 0.68],
        ["Export data to CSV", 298, 0.85], ["Keyboard shortcuts", 328, 0.62]
      ].map(function (d) {
        var a = d[1] * Math.PI / 180;
        return { name: d[0], x: d[2] * Math.cos(a), y: d[2] * Math.sin(a), ay: d[3] };
      });
      var QUERIES = {
        money: ["Can I get my money back?", 26, 0.9],
        login: ["I lost my phone and can't log in", 114, 0.85],
        gateway: ["The site shows Bad Gateway errors", 207, 0.9]
      };
      var k = 3;
      var stage = F.stage(400);
      var b = F.board(stage, { boundingbox: [-1.95, 1.3, 1.95, -1.3], axis: false });
      b.create("circle", [[0, 0], 1], { strokeColor: t.faint, strokeWidth: 1, dash: 2, fillOpacity: 0, fixed: true, highlight: false, hasInnerPoints: false });
      b.create("point", [0, 0], { name: "", size: 2, fixed: true, fillColor: t.muted, strokeColor: t.muted, showInfobox: false, highlight: false });
      var q0 = QUERIES.money, qa = q0[1] * Math.PI / 180;
      var Q = b.create("point", [q0[2] * Math.cos(qa), q0[2] * Math.sin(qa)], {
        name: "query", size: 6, fillColor: t.c.orange, strokeColor: t.c.orange, highlightFillColor: t.c.orange,
        highlightStrokeColor: t.c.orange, showInfobox: false, label: { strokeColor: t.c.orange, offset: [12, -6], fontSize: 13 }
      });
      function qang() { return Math.atan2(Q.Y(), Q.X()); }
      function cosine(d) {
        var qn = Math.hypot(Q.X(), Q.Y()), dn = Math.hypot(d.x, d.y);
        return qn < 1e-6 ? 0 : (Q.X() * d.x + Q.Y() * d.y) / (qn * dn);
      }
      function ranking() {
        return DOCS.map(function (d, i) { return { i: i, cos: cosine(d) }; })
          .sort(function (a, c) { return c.cos - a.cos; });
      }
      // The retrieval cone: every document inside it is in the top k.
      var cone = b.create("curve", [[0], [0]], { strokeWidth: 0, fillColor: t.c.orange, fillOpacity: 0.12, highlight: false, fixed: true });
      cone.updateDataArray = function () {
        var r = ranking(), half = Math.acos(Math.max(-1, Math.min(1, r[k - 1].cos))) + 0.035;
        var a0 = qang(), xs = [0], ys = [0];
        for (var s = 0; s <= 40; s++) {
          var a = a0 - half + 2 * half * s / 40;
          xs.push(1.12 * Math.cos(a)); ys.push(1.12 * Math.sin(a));
        }
        xs.push(0); ys.push(0);
        this.dataX = xs; this.dataY = ys;
      };
      b.create("arrow", [[0, 0], Q], { strokeColor: t.c.orange, strokeWidth: 2.5, fixed: true, highlight: false });
      var els = DOCS.map(function (d) {
        var seg = b.create("segment", [[0, 0], [d.x, d.y]], { strokeColor: t.faint, strokeWidth: 1.2, fixed: true, highlight: false });
        var p = b.create("point", [d.x, d.y], { name: "", size: 3, fixed: true, fillColor: t.c.blue, strokeColor: t.c.blue, showInfobox: false, highlight: false });
        var n = Math.hypot(d.x, d.y), ux = d.x / n, uy = d.y / n;
        var lab = b.create("text", [d.x + 0.07 * ux, d.y + 0.07 * uy, d.name], {
          anchorX: ux > 0.25 ? "left" : ux < -0.25 ? "right" : "middle", anchorY: d.ay || (uy > 0.25 ? "bottom" : uy < -0.25 ? "top" : "middle"),
          fontSize: 12, fixed: true, highlight: false, strokeColor: t.muted
        });
        return { seg: seg, p: p, lab: lab };
      });
      var c = F.controls();
      var sel = F.select(c, "Query", Object.keys(QUERIES).map(function (key) { return [key, "“" + QUERIES[key][0] + "”"]; }), "money", function (key) {
        var qq = QUERIES[key], a = qq[1] * Math.PI / 180;
        Q.setPosition(JXG.COORDS_BY_USER, [qq[2] * Math.cos(a), qq[2] * Math.sin(a)]);
        b.update(); refresh();
      });
      F.slider(c, "k (documents retrieved)", { min: 1, max: 5, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = v; b.update(); refresh(); });
      var out = F.readout();
      function refresh() {
        var r = ranking(), top = {};
        r.slice(0, k).forEach(function (e) { top[e.i] = true; });
        els.forEach(function (e, i) {
          var on = !!top[i];
          e.seg.setAttribute({ strokeColor: on ? t.c.green : t.faint, strokeWidth: on ? 2.5 : 1.2 });
          e.p.setAttribute({ size: on ? 5 : 3, fillColor: on ? t.c.green : t.c.blue, strokeColor: on ? t.c.green : t.c.blue });
          e.lab.setAttribute({ strokeColor: on ? t.fg : t.muted, cssStyle: on ? "font-weight:700" : "font-weight:400" });
        });
        var qn = Math.hypot(Q.X(), Q.Y());
        if (qn < 0.05) { out.set("Move the query away from the origin: a zero vector has no direction."); return; }
        out.set("Top " + k + " by cosine similarity (query length " + F.fmt(qn, 2) + "):\n" + r.slice(0, k).map(function (e, j) {
          return (j + 1) + ". " + DOCS[e.i].name + "   cos = " + e.cos.toFixed(3) + "   (angle " + Math.round(Math.acos(Math.max(-1, Math.min(1, e.cos))) * 180 / Math.PI) + "°)";
        }).join("\n") + "\nNext best, not retrieved: " + DOCS[r[k].i].name + "   cos = " + r[k].cos.toFixed(3));
      }
      Q.on("drag", function () { sel.value = ""; refresh(); });
      refresh();
    }
  });

  Figs.define("c26-bm25", {
    title: "BM25 term frequency: the 10th mention counts far less than the 1st",
    libs: ["plotly"],
    hint: "Each curve is BM25's term-frequency factor for one query term, as the term's count f in a document grows. Raise k₁ and repeated mentions keep counting longer; set k₁ = 0 and only presence counts. Set b = 0 and document length stops mattering.",
    render: function (F) {
      var t = F.t;
      var k1 = 1.5, b = 0.75;
      var div = F.stage(330);
      var fs = F.linspace(0, 20, 201), ints = F.linspace(0, 20, 21);
      function tf(f, L) {
        if (f <= 0) return 0;
        return f * (k1 + 1) / (f + k1 * (1 - b + b * L));
      }
      var LENS = [[0.5, "half the average length", t.c.green], [1, "average length", t.c.blue], [2, "twice the average length", t.c.purple]];
      function draw() {
        var tr = LENS.map(function (L) {
          return {
            type: "scatter", mode: "lines", x: fs, y: fs.map(function (f) { return tf(f, L[0]); }), name: "document " + L[1],
            line: { color: L[2], width: L[0] === 1 ? 3 : 2 }, hovertemplate: "f = %{x:.0f}<br>factor %{y:.3f}<extra>" + L[1] + "</extra>"
          };
        });
        tr.push({ type: "scatter", mode: "markers", x: ints.slice(1), y: ints.slice(1).map(function (f) { return tf(f, 1); }), showlegend: false,
          marker: { color: t.c.blue, size: 6 }, hovertemplate: "f = %{x}<br>factor %{y:.3f}<extra>average length</extra>" });
        tr.push({ type: "scatter", mode: "lines", x: [0, 20], y: [0, 20], name: "raw count f (no saturation)",
          line: { color: t.c.gray, dash: "dot", width: 1.5 }, hoverinfo: "skip" });
        tr.push({ type: "scatter", mode: "lines", x: [0, 20], y: [k1 + 1, k1 + 1], name: "ceiling k₁ + 1",
          line: { color: t.c.red, dash: "dash", width: 1.5 }, hoverinfo: "skip" });
        var v = [1, 2, 5, 10].map(function (f) { return "f=" + f + " → " + tf(f, 1).toFixed(2); });
        out.set("Average-length document:  " + v.join("   ") + "   (ceiling k₁+1 = " + F.fmt(k1 + 1, 2) + ")" +
          "\nOne mention scores " + tf(1, 0.5).toFixed(2) + " in a short document, " + tf(1, 1).toFixed(2) + " in an average one, " +
          tf(1, 2).toFixed(2) + " in a long one (b = " + F.fmt(b, 2) + ")");
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.16, x: 0 }, margin: { l: 56, r: 14, t: 44, b: 46 },
          xaxis: { title: { text: "f = number of times the term appears in the document" }, range: [0, 20], dtick: 2 },
          yaxis: { title: { text: "term-frequency factor" }, range: [0, Math.max(3.2, k1 + 1.6)] }
        });
      }
      var c = F.controls();
      F.slider(c, "k₁ (saturation)", { min: 0, max: 3, step: 0.1, value: k1 }, function (v) { k1 = v; draw(); });
      F.slider(c, "b (length normalization)", { min: 0, max: 1, step: 0.05, value: b }, function (v) { b = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c26-chunking", {
    title: "Chunk size and overlap: will a fact survive the split?",
    libs: [],
    hint: "Each coloured bar under a word marks a chunk that contains it; a word with two bars sits in the overlap of two chunks. The highlighted sentence is the fact a user will ask about. Set the overlap to 0 and watch it get cut in two. Chunks are made exactly as chunk_text() in rag.py does, counting words.",
    render: function (F) {
      var t = F.t;
      var TEXT = "Refunds and cancellations. You can cancel your subscription at any time from the Billing page. Cancelling stops future charges but does not refund the current period. Customers in the EU can request a full refund within 14 days of purchase, even after downloading the software. To request one, open a ticket with the subject \"Refund\" and include your invoice number. Refunds go back to the original payment method and usually arrive within 5 to 10 business days. Annual plans cancelled after 14 days are refunded pro rata for the unused full months. Business customers who pay by invoice should contact their account manager instead. Promotional credits and gift cards cannot be refunded or exchanged for cash.";
      var words = TEXT.split(/\s+/), FACT = [26, 44];   // word indices of the highlighted sentence (inclusive)
      var size = 30, ov = 8;
      var COLS = [t.c.blue, t.c.orange, t.c.green, t.c.red, t.c.purple, t.c.teal];
      function chunks(n, s, o) {             // = chunk_text() in code/rag.py
        var step = s - o, out = [];
        for (var i = 0; i < Math.max(n - o, 1); i += step) out.push([i, Math.min(i + s, n)]);
        return out;
      }
      var box = F.el("div", null, null, F.body);
      box.style.cssText = "padding:12px 10px 4px;font-size:14px;line-height:1.25;color:" + t.fg + ";";
      var c = F.controls();
      var sOv;
      F.slider(c, "Chunk size (words)", { min: 15, max: 80, step: 1, value: size, format: function (v) { return String(v); } }, function (v) {
        size = v; if (ov >= size) { ov = size - 1; sOv.set(ov); } draw();
      });
      sOv = F.slider(c, "Overlap (words)", { min: 0, max: 20, step: 1, value: ov, format: function (v) { return String(v); } }, function (v) {
        ov = Math.min(v, size - 1); draw();
      });
      var out = F.readout();
      function whole(cs) { var r = []; cs.forEach(function (ch, j) { if (ch[0] <= FACT[0] && ch[1] > FACT[1]) r.push(j + 1); }); return r; }
      function touching(cs) { var r = []; cs.forEach(function (ch, j) { if (ch[0] <= FACT[1] && ch[1] > FACT[0]) r.push(j + 1); }); return r; }
      function draw() {
        var cs = chunks(words.length, size, ov);
        box.innerHTML = "";
        words.forEach(function (w, i) {
          var cell = F.el("span", null, null, box);
          cell.style.cssText = "display:inline-block;vertical-align:top;margin:0 4px 9px 0;";
          var line = F.el("span", null, null, cell);
          cs.forEach(function (ch, j) {
            if (ch[0] === i) {
              var badge = F.el("span", null, String(j + 1), line);
              badge.style.cssText = "display:inline-block;min-width:16px;padding:0 3px;margin-right:3px;border-radius:4px;font-size:10px;font-weight:700;text-align:center;color:#fff;background:" + COLS[j % COLS.length] + ";";
            }
          });
          var txt = F.el("span", null, w, line);
          var inFact = i >= FACT[0] && i <= FACT[1];
          if (inFact) txt.style.cssText = "font-weight:700;background:" + F.alpha(t.c.yellow, t.dark ? 0.3 : 0.28) + ";border-radius:3px;padding:0 1px;";
          cs.forEach(function (ch, j) {
            if (i >= ch[0] && i < ch[1]) {
              var bar = F.el("span", null, null, cell);
              bar.style.cssText = "display:block;height:4px;margin-top:2px;border-radius:2px;background:" + COLS[j % COLS.length] + ";";
            }
          });
        });
        var wh = whole(cs), cs0 = chunks(words.length, size, 0), wh0 = whole(cs0);
        var line1 = cs.length + " chunks of up to " + size + " words, overlap " + ov + " (each chunk starts " + (size - ov) + " words after the previous one); " +
          words.length + " words in the document.";
        var line2 = wh.length ? "The highlighted fact is whole in chunk " + wh.join(" and ") + "." :
          "The highlighted fact is split across chunks " + touching(cs).join(", ") + ": no single chunk contains it whole.";
        var line3 = ov === 0 ? "" : wh0.length ? "" : "  Without overlap it would be split across chunks " + touching(cs0).join(" and ") + ".";
        out.set(line1 + "\n" + line2 + line3);
      }
      draw();
    }
  });

  Figs.define("c26-metrics", {
    title: "Retrieval metrics on one ranked list",
    libs: ["d3"],
    hint: "Click a result to mark it relevant or not. Move the cut-off k. Relevance is binary here (relevant = 1). The query and the documents are a made-up example.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var TITLES = ["Refund policy for EU customers", "Cancel your subscription", "Payment methods we accept", "When will I get my refund?",
        "Invoices and receipts", "Pricing for EU customers", "Annual plans: pro-rata refunds", "Gift cards and credits", "Tax and VAT", "Contact billing support"];
      var START = [true, false, false, true, false, false, false, false, false, false];
      var rel = START.slice(), k = 5, missed = 1;
      var W = 820, top = 34, rowH = 30, H = top + 10 * rowH + 14;
      var svg = ratioStage(F, W, H);
      svg.append("text").attr("x", 10).attr("y", 20).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg)
        .text("Query: “How long do EU refunds take?”   Results, best first:");
      svg.append("text").attr("x", W - 10).attr("y", 20).attr("text-anchor", "end").attr("font-size", 11.5).attr("fill", t.muted)
        .text("DCG term 1/log₂(i+1)");
      var rows = svg.selectAll("g.row").data(TITLES).enter().append("g").attr("class", "row").style("cursor", "pointer")
        .attr("transform", function (d, i) { return "translate(0," + (top + i * rowH) + ")"; })
        .on("click", function (ev, d) { var i = TITLES.indexOf(d); rel[i] = !rel[i]; draw(); });
      rows.append("rect").attr("class", "bg").attr("x", 44).attr("y", 2).attr("width", W - 160).attr("height", rowH - 6).attr("rx", 5);
      rows.append("text").attr("class", "rank").attr("x", 34).attr("y", rowH / 2 + 4).attr("text-anchor", "end").attr("font-size", 12.5)
        .attr("font-family", t.mono).text(function (d, i) { return "#" + (i + 1); });
      rows.append("text").attr("class", "mark").attr("x", 58).attr("y", rowH / 2 + 4.5).attr("font-size", 14).attr("font-weight", 700);
      rows.append("text").attr("class", "ttl").attr("x", 80).attr("y", rowH / 2 + 4).attr("font-size", 13);
      rows.append("text").attr("class", "gain").attr("x", W - 10).attr("y", rowH / 2 + 4).attr("text-anchor", "end").attr("font-size", 12)
        .attr("font-family", t.mono);
      var cut = svg.append("g");
      cut.append("line").attr("x1", 6).attr("x2", W - 6).attr("stroke", t.c.orange).attr("stroke-width", 2).attr("stroke-dasharray", "6 4");
      cut.append("text").attr("x", W - 120).attr("text-anchor", "end").attr("font-size", 12).attr("font-weight", 650).attr("fill", t.c.orange);
      function lg(i) { return Math.log(i + 1) / Math.LN2; }
      function draw() {
        rows.select("rect.bg").attr("fill", function (d, i) { return rel[i] ? F.alpha(t.c.green, i < k ? 0.22 : 0.1) : (i < k ? t.panel : "none"); })
          .attr("stroke", function (d, i) { return rel[i] ? t.c.green : t.faint; }).attr("stroke-opacity", function (d, i) { return i < k ? 1 : 0.5; });
        rows.select("text.rank").attr("fill", function (d, i) { return i < k ? t.fg : t.muted; });
        rows.select("text.mark").attr("fill", t.c.green).text(function (d, i) { return rel[i] ? "✓" : ""; });
        rows.select("text.ttl").attr("fill", function (d, i) { return i < k ? t.fg : t.muted; }).text(function (d) { return d; });
        rows.select("text.gain").attr("fill", function (d, i) { return rel[i] && i < k ? t.c.green : t.muted; })
          .text(function (d, i) { return rel[i] && i < k ? (1 / lg(i + 1)).toFixed(3) : i < k ? "0" : ""; });
        var y = top + k * rowH - 1;
        cut.select("line").attr("y1", y).attr("y2", y);
        cut.select("text").attr("y", y - 4).text("cut-off: top k = " + k);
        var nRel = rel.filter(Boolean).length, R = nRel + missed, hits = 0, first = 0, dcg = 0, terms = [];
        rel.forEach(function (r, i) {
          if (r && !first) first = i + 1;
          if (r && i < k) { hits++; dcg += 1 / lg(i + 1); terms.push((1 / lg(i + 1)).toFixed(3)); }
        });
        var idTerms = [], idcg = 0;
        for (var j = 1; j <= Math.min(R, k); j++) { idcg += 1 / lg(j); idTerms.push((1 / lg(j)).toFixed(3)); }
        if (!R) { out.set("Mark at least one result as relevant."); return; }
        out.set("|R| = " + R + " relevant documents (" + nRel + " in the list" + (missed ? ", " + missed + " never retrieved" : "") + ")\n" +
          "Recall@" + k + " = " + hits + " / " + R + " = " + (hits / R).toFixed(3) +
          "     Precision@" + k + " = " + hits + " / " + k + " = " + (hits / k).toFixed(3) +
          "     Reciprocal rank = " + (first ? "1 / " + first + " = " + (1 / first).toFixed(3) : "0 (nothing relevant retrieved)") + "\n" +
          "nDCG@" + k + " = DCG / IDCG = (" + (terms.join(" + ") || "0") + ") / (" + idTerms.join(" + ") + ") = " + (dcg / idcg).toFixed(3));
      }
      var c = F.controls();
      F.slider(c, "Cut-off k", { min: 1, max: 10, step: 1, value: k, format: function (v) { return String(v); } }, function (v) { k = v; draw(); });
      F.select(c, "Relevant documents never retrieved", [["0", "0"], ["1", "1"], ["2", "2"]], String(missed), function (v) { missed = +v; draw(); });
      F.button(c, "Reset", function () { rel = START.slice(); draw(); });
      var out = F.readout();
      draw();
    }
  });

  /* =================================================================== Ch. 27 */

  Figs.define("c27-agent-loop", {
    title: "The agent loop, one step at a time",
    libs: ["d3"],
    hint: "The figure opens on the finished loop. Press “Reset”, then “Next step”, to replay it one step at a time. Watch who does what: the model only produces messages; your code runs the tool and calls the API again; the messages list (the model's whole context) grows at every step.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 340;
      var svg = ratioStage(F, W, H);
      var mk = arrowMarker(svg, uid("c27a"), t.c.orange), mkF = arrowMarker(svg, uid("c27f"), t.faint);
      var BOX = {
        model: { x: 20, label: "Claude (the model)", sub: "reads messages, replies", c: t.c.purple },
        app: { x: 330, label: "Your app (the loop)", sub: "calls the API, runs tools", c: t.c.blue },
        tool: { x: 640, label: "Tool: get_weather", sub: "ordinary code / an API", c: t.c.teal }
      };
      var BW = 160, BY = 26, BH = 76;
      Object.keys(BOX).forEach(function (key) {
        var b = BOX[key];
        svg.append("rect").attr("x", b.x).attr("y", BY).attr("width", BW).attr("height", BH).attr("rx", 10)
          .attr("fill", F.alpha(b.c, 0.12)).attr("stroke", b.c).attr("stroke-width", 1.5);
        svg.append("text").attr("x", b.x + BW / 2).attr("y", BY + 32).attr("text-anchor", "middle").attr("font-size", 13.5)
          .attr("font-weight", 650).attr("fill", t.fg).text(b.label);
        svg.append("text").attr("x", b.x + BW / 2).attr("y", BY + 52).attr("text-anchor", "middle").attr("font-size", 11)
          .attr("fill", t.muted).text(b.sub);
      });
      // Four arrows: app→model (top), model→app (bottom), app→tool (top), tool→app (bottom).
      var ARR = {
        a2m: [BOX.app.x - 4, BOX.model.x + BW + 4, BY + 22, "top"], m2a: [BOX.model.x + BW + 4, BOX.app.x - 4, BY + 56, "bottom"],
        a2t: [BOX.app.x + BW + 4, BOX.tool.x - 4, BY + 22, "top"], t2a: [BOX.tool.x - 4, BOX.app.x + BW + 4, BY + 56, "bottom"]
      };
      var gA = {};
      Object.keys(ARR).forEach(function (key) {
        var a = ARR[key], g = svg.append("g");
        g.append("line").attr("x1", a[0]).attr("x2", a[1]).attr("y1", a[2]).attr("y2", a[2]).attr("stroke-width", 2);
        g.append("text").attr("x", (a[0] + a[1]) / 2).attr("y", a[3] === "top" ? a[2] - 7 : a[2] + 16).attr("text-anchor", "middle")
          .attr("font-size", 11.5).attr("font-family", t.mono);
        gA[key] = g;
      });
      svg.append("text").attr("x", 20).attr("y", 140).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg)
        .text("messages = [ … ]   the model's context: the whole list is sent on every API call");
      var gMsg = svg.append("g");
      var STEPS = [
        { arrow: "a2m", label: "messages + tools", add: ["user", "\"Should I bring an umbrella in Paris today?\""], calls: 1,
          cap: "① Your app calls the API with the conversation so far (one user message) and the tool definitions. The definitions are serialized into the model's context." },
        { arrow: "m2a", label: "tool_use", add: ["assistant", "tool_use  get_weather({\"city\": \"Paris\"})"], stop: "tool_use",
          cap: "② The model decides a tool would help. It writes a structured call and generation stops with stop_reason = \"tool_use\". The model has run nothing." },
        { arrow: "a2t", label: "get_weather(\"Paris\")",
          cap: "③ Your code runs the tool: here an HTTP call to a weather service. It could be a database query, a file read or a shell command." },
        { arrow: "t2a", label: "\"18°C, light rain\"", add: ["user", "tool_result  \"18°C, light rain in Paris\"  (matched to the call's id)"],
          cap: "④ Your app appends the result to messages as a tool_result block in a user message, matched to the call by its tool_use_id." },
        { arrow: "a2m", label: "messages + tools", calls: 1,
          cap: "⑤ Your app calls the API again with the whole list. The API is stateless: the model re-reads everything (prompt caching makes the repeated prefix cheap)." },
        { arrow: "m2a", label: "text", add: ["assistant", "\"Yes: it's 18°C with light rain in Paris, so take an umbrella.\""], stop: "end_turn",
          cap: "⑥ With the result in its context, the model answers in text. stop_reason = \"end_turn\", so the loop exits. Two API calls, one tool run." }
      ];
      var step = STEPS.length;
      function draw() {
        var s = step > 0 ? STEPS[step - 1] : null;
        Object.keys(gA).forEach(function (key) {
          var on = s && s.arrow === key;
          gA[key].select("line").attr("stroke", on ? t.c.orange : t.faint).attr("stroke-width", on ? 3 : 1.5).attr("marker-end", on ? mk : mkF);
          gA[key].select("text").attr("fill", on ? t.c.orange : t.muted).attr("font-weight", on ? 700 : 400)
            .text(on ? s.label : "");
        });
        var msgs = [], calls = 0, stop = "–";
        STEPS.slice(0, step).forEach(function (st) { if (st.add) msgs.push(st.add); if (st.calls) calls += st.calls; if (st.stop) stop = st.stop; });
        gMsg.selectAll("*").remove();
        msgs.forEach(function (m, i) {
          var y = 152 + i * 44, fresh = s && s.add && i === msgs.length - 1;
          var col = m[0] === "user" ? t.c.blue : t.c.purple;
          gMsg.append("rect").attr("x", 20).attr("y", y).attr("width", W - 40).attr("height", 36).attr("rx", 7)
            .attr("fill", fresh ? F.alpha(t.c.orange, 0.12) : t.panel).attr("stroke", fresh ? t.c.orange : t.faint).attr("stroke-width", fresh ? 2 : 1);
          gMsg.append("rect").attr("x", 30).attr("y", y + 8).attr("width", 84).attr("height", 20).attr("rx", 10).attr("fill", col);
          gMsg.append("text").attr("x", 72).attr("y", y + 22).attr("text-anchor", "middle").attr("font-size", 11.5).attr("font-weight", 700)
            .attr("fill", "#fff").text(m[0]);
          gMsg.append("text").attr("x", 128).attr("y", y + 23).attr("font-size", 12.5).attr("font-family", t.mono).attr("fill", t.fg).text(m[1]);
        });
        if (!msgs.length) {
          gMsg.append("text").attr("x", 30).attr("y", 180).attr("font-size", 12.5).attr("fill", t.muted).text("(empty: press “Next step”)");
        }
        out.set((s ? s.cap : "Press “Next step” to run the loop.") + "\nstep " + step + " of " + STEPS.length + "  ·  API calls so far: " + calls +
          "  ·  messages in context: " + msgs.length + "  ·  last stop_reason: " + stop);
      }
      var c = F.controls();
      F.button(c, "◂ Back", function () { if (step > 0) { step--; draw(); } });
      var nb = F.button(c, "Next step ▸", function () { step = step >= STEPS.length ? 0 : step + 1; draw(); });
      nb.className = "primary";
      F.button(c, "Reset", function () { step = 0; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c27-workflows", {
    title: "Workflow patterns vs an agent: who decides the path?",
    libs: ["d3"],
    hint: "Pick a pattern. Purple boxes are LLM calls, grey boxes are your code; dashed boxes are created at run time. In the five workflows your code fixes the path; in the agent the model chooses each step.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 250;
      var svg = ratioStage(F, W, H);
      var mk = arrowMarker(svg, uid("c27w"), t.muted);
      var P = {
        chain: { name: "Prompt chaining", who: "your code", use: "the task splits into known, fixed steps (outline → check → draft)",
          nodes: [["in", 45, 125, "input", "io"], ["a", 175, 125, "LLM: outline", "llm"], ["g", 320, 125, "code: check it", "code"], ["b", 465, 125, "LLM: draft", "llm"],
            ["c", 610, 125, "LLM: polish", "llm"], ["out", 750, 125, "output", "io"]],
          edges: [["in", "a"], ["a", "g"], ["g", "b", "pass"], ["b", "c"], ["c", "out"]] },
        route: { name: "Routing", who: "your code (an LLM classifies, your code dispatches)", use: "distinct kinds of input need different handling, or a cheap model can take the easy ones",
          nodes: [["in", 45, 125, "input", "io"], ["r", 210, 125, "LLM: classify", "llm"], ["a", 420, 50, "prompt: refunds", "llm"], ["b", 420, 125, "prompt: technical", "llm"],
            ["c", 420, 200, "small model: FAQ", "llm"], ["out", 640, 125, "output", "io"]],
          edges: [["in", "r"], ["r", "a"], ["r", "b"], ["r", "c"], ["a", "out"], ["b", "out"], ["c", "out"]] },
        par: { name: "Parallelization", who: "your code", use: "independent subtasks can run at once (sectioning), or several attempts can vote",
          nodes: [["in", 45, 125, "input", "io"], ["s", 190, 125, "code: split", "code"], ["a", 380, 50, "LLM: part A", "llm"], ["b", 380, 125, "LLM: part B", "llm"],
            ["c", 380, 200, "LLM: part C", "llm"], ["m", 580, 125, "combine / vote", "code"], ["out", 750, 125, "output", "io"]],
          edges: [["in", "s"], ["s", "a"], ["s", "b"], ["s", "c"], ["a", "m"], ["b", "m"], ["c", "m"], ["m", "out"]] },
        orch: { name: "Orchestrator–workers", who: "an LLM plans the subtasks; your code runs the structure", use: "subtasks can't be known in advance (which files a code change must touch)",
          nodes: [["in", 45, 125, "input", "io"], ["o", 205, 125, "LLM: orchestrator", "llm"], ["a", 415, 50, "LLM worker", "llm", true], ["b", 415, 125, "LLM worker", "llm", true],
            ["c", 415, 200, "LLM worker", "llm", true], ["s", 615, 125, "LLM: synthesize", "llm"], ["out", 765, 125, "output", "io"]],
          edges: [["in", "o"], ["o", "a"], ["o", "b"], ["o", "c"], ["a", "s"], ["b", "s"], ["c", "s"], ["s", "out"]] },
        evalopt: { name: "Evaluator–optimizer", who: "your code (a fixed generate → critique loop)", use: "clear criteria exist and iterating measurably improves the result",
          nodes: [["in", 45, 110, "input", "io"], ["g", 250, 110, "LLM: generate", "llm"], ["e", 490, 110, "LLM: evaluate", "llm"], ["out", 720, 110, "output", "io"]],
          edges: [["in", "g"], ["g", "e"], ["e", "out", "pass"], ["e", "g", "feedback", "back"]] },
        agent: { name: "Agent", who: "the model, at every step", use: "the number and kind of steps can't be known in advance (debugging, research)",
          nodes: [["in", 45, 95, "task", "io"], ["m", 300, 95, "LLM (the policy)", "llm"], ["env", 590, 95, "environment: tools, files, web", "env"], ["out", 300, 205, "result", "io"]],
          edges: [["in", "m"], ["m", "env", "action", "up"], ["env", "m", "observation", "down"], ["m", "out", "done"]] }
      };
      var key = "chain";
      var g = svg.append("g");
      function box(n) { var io = n[4] === "io"; return { x: n[1], y: n[2], w: io ? 76 : n[4] === "env" ? 200 : 128, h: io ? 30 : 42 }; }
      function draw() {
        var p = P[key], byId = {};
        g.selectAll("*").remove();
        p.nodes.forEach(function (n) { byId[n[0]] = n; });
        p.edges.forEach(function (e) {
          var A = box(byId[e[0]]), B = box(byId[e[1]]), path, lx, ly;
          if (e[3] === "back") {       // feedback loop drawn underneath
            var y0 = A.y + A.h / 2, y1 = y0 + 62;
            path = "M" + A.x + "," + y0 + " C" + A.x + "," + y1 + " " + B.x + "," + y1 + " " + B.x + "," + (B.y + B.h / 2 + 2);
            lx = (A.x + B.x) / 2; ly = y1 - 6;
          } else if (e[3] === "up" || e[3] === "down") {
            var dy = e[3] === "up" ? -9 : 9, sgn = B.x > A.x ? 1 : -1;
            var x1 = A.x + sgn * A.w / 2, x2 = B.x - sgn * B.w / 2 - sgn * 2;
            path = "M" + x1 + "," + (A.y + dy) + " L" + x2 + "," + (B.y + dy);
            lx = (x1 + x2) / 2; ly = A.y + dy + (dy < 0 ? -6 : 16);
          } else if (Math.abs(B.x - A.x) < 5) {   // vertical
            path = "M" + A.x + "," + (A.y + A.h / 2) + " L" + B.x + "," + (B.y - B.h / 2 - 2);
            lx = A.x + 8; ly = (A.y + B.y) / 2 + 4;
          } else {
            var xa = A.x + A.w / 2, xb = B.x - B.w / 2 - 2, mx = (xa + xb) / 2;
            path = "M" + xa + "," + A.y + " C" + mx + "," + A.y + " " + mx + "," + B.y + " " + xb + "," + B.y;
            lx = mx; ly = Math.min(A.y, B.y) - 6;
          }
          g.append("path").attr("d", path).attr("fill", "none").attr("stroke", t.muted).attr("stroke-width", 1.6).attr("marker-end", mk);
          if (e[2]) g.append("text").attr("x", lx).attr("y", ly).attr("text-anchor", Math.abs(B.x - A.x) < 5 ? "start" : "middle")
            .attr("font-size", 11).attr("fill", t.muted).attr("font-style", "italic").text(e[2]);
        });
        p.nodes.forEach(function (n) {
          var B = box(n), kind = n[4];
          var col = kind === "llm" ? t.c.purple : kind === "env" ? t.c.teal : kind === "code" ? t.c.gray : t.muted;
          g.append("rect").attr("x", B.x - B.w / 2).attr("y", B.y - B.h / 2).attr("width", B.w).attr("height", B.h).attr("rx", kind === "io" ? 15 : 8)
            .attr("fill", kind === "io" ? t.panel : F.alpha(col, 0.14)).attr("stroke", col).attr("stroke-width", 1.5)
            .attr("stroke-dasharray", n[5] ? "5 3" : null);
          g.append("text").attr("x", B.x).attr("y", B.y + 4.5).attr("text-anchor", "middle").attr("font-size", kind === "io" ? 12 : 12.5)
            .attr("font-weight", kind === "io" ? 400 : 600).attr("fill", t.fg).text(n[3]);
        });
        g.append("text").attr("x", 10).attr("y", 18).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg).text(p.name);
        out.set("Who decides the path: " + p.who + ".\nUse when " + p.use + ".");
      }
      var c = F.controls();
      F.select(c, "Pattern", Object.keys(P).map(function (k) { return [k, P[k].name]; }), key, function (k) { key = k; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c27-compounding", {
    title: "Errors compound over steps; verification with retries undoes it",
    libs: ["plotly"],
    hint: "p is the chance that one attempt at one step succeeds. Without recovery an n-step task succeeds with probability pⁿ (red). With a verifier that catches every failure and r retries, each step succeeds with probability 1 − (1 − p)^(r+1) (green). Steps are assumed independent.",
    render: function (F) {
      var t = F.t;
      var p = 0.9, r = 1;
      var div = F.stage(320);
      var ns = []; for (var i = 1; i <= 100; i++) ns.push(i);
      function step() { return 1 - Math.pow(1 - p, r + 1); }
      function pct(v) { return v >= 0.995 || v < 0.001 ? (100 * v).toFixed(2) + "%" : (100 * v).toFixed(1) + "%"; }
      function draw() {
        var s = step();
        var tr = [
          { type: "scatter", mode: "lines", x: ns, y: ns.map(function (n) { return Math.pow(p, n); }), name: "no recovery: pⁿ",
            line: { color: t.c.red, width: 2.5 }, hovertemplate: "n = %{x}<br>success %{y:.1%}<extra>no recovery</extra>" },
          { type: "scatter", mode: "lines", x: ns, y: ns.map(function (n) { return Math.pow(s, n); }), name: "verifier + " + r + " retr" + (r === 1 ? "y" : "ies") + " per step",
            line: { color: t.c.green, width: 2.5 }, hovertemplate: "n = %{x}<br>success %{y:.1%}<extra>with retries</extra>" },
          { type: "scatter", mode: "markers", x: [10, 50, 10, 50], y: [Math.pow(p, 10), Math.pow(p, 50), Math.pow(s, 10), Math.pow(s, 50)], showlegend: false,
            marker: { size: 8, color: [t.c.red, t.c.red, t.c.green, t.c.green] }, hoverinfo: "skip" }
        ];
        out.set("one step: p = " + F.fmt(p, 3) + "   →   10 steps " + pct(Math.pow(p, 10)) + ",  50 steps " + pct(Math.pow(p, 50)) +
          "\nwith verification and " + r + " retr" + (r === 1 ? "y" : "ies") + ": one step " + pct(s) + "   →   10 steps " + pct(Math.pow(s, 10)) +
          ",  50 steps " + pct(Math.pow(s, 50)) + "   ·   " + F.fmt(s / p, 3) + " attempts per step on average");
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.14, x: 0 }, margin: { l: 60, r: 14, t: 36, b: 46 },
          xaxis: { title: { text: "n = number of steps in the task" }, range: [0, 100] },
          yaxis: { title: { text: "probability the whole task succeeds" }, range: [0, 1.02], tickformat: ".0%" }
        });
      }
      var c = F.controls();
      F.slider(c, "p (one attempt succeeds)", { min: 0.8, max: 0.999, step: 0.001, value: p, format: function (v) { return v.toFixed(3); } }, function (v) { p = v; draw(); });
      F.slider(c, "r (retries per step)", { min: 0, max: 3, step: 1, value: r, format: function (v) { return String(v); } }, function (v) { r = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 28 */

  Figs.define("c28-streaming", {
    title: "Streaming: text appears after the time to first token, not after the whole answer",
    libs: ["d3"],
    hint: "Move the sliders. Total time is the same either way; streaming changes when the user first sees something. Turn on thinking: with the default display (\"omitted\") the thinking tokens stream as empty blocks, so the user sees a pause. Illustrative numbers, not measurements of any model.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 270, X0 = 150, X1 = W - 20;
      var svg = ratioStage(F, W, H);
      var nOut = 800, rate = 60, ttft = 0.8, think = false, nThink = 1500;
      var g = svg.append("g"), gAx = svg.append("g").attr("transform", "translate(0," + (H - 26) + ")");
      var hatch = uid("c28h");
      svg.append("defs").append("pattern").attr("id", hatch).attr("width", 7).attr("height", 7).attr("patternUnits", "userSpaceOnUse")
        .attr("patternTransform", "rotate(45)").append("rect").attr("width", 3).attr("height", 7).attr("fill", t.faint);
      function bar(x0, x1, y, h, fill, label, lc) {
        g.append("rect").attr("x", x0).attr("y", y).attr("width", Math.max(1, x1 - x0)).attr("height", h).attr("rx", 4).attr("fill", fill);
        if (label && x1 - x0 > label.length * 6.4) g.append("text").attr("x", (x0 + x1) / 2).attr("y", y + h / 2 + 4).attr("text-anchor", "middle")
          .attr("font-size", 11.5).attr("font-weight", 600).attr("fill", lc || t.fg).text(label);
      }
      function draw() {
        var tThink = think ? nThink / rate : 0, total = ttft + tThink + nOut / rate, firstText = ttft + tThink;
        var x = d3.scaleLinear().domain([0, total * 1.04]).range([X0, X1]);
        g.selectAll("*").remove(); gAx.selectAll("*").remove();
        // Row 1: no streaming.
        g.append("text").attr("x", 10).attr("y", 50).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg).text("Without streaming");
        bar(x(0), x(total), 34, 26, "url(#" + hatch + ")", "user waits: nothing on screen", t.muted);
        g.append("line").attr("x1", x(total)).attr("x2", x(total)).attr("y1", 28).attr("y2", 66).attr("stroke", t.c.red).attr("stroke-width", 3);
        g.append("text").attr("x", x(total) - 6).attr("y", 24).attr("text-anchor", "end").attr("font-size", 11.5).attr("fill", t.c.red)
          .text("whole answer appears at " + F.fmt(total, 1) + " s");
        // Row 2: streaming.
        g.append("text").attr("x", 10).attr("y", 124).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg).text("With streaming");
        bar(x(0), x(ttft), 108, 26, "url(#" + hatch + ")", "TTFT", t.muted);
        if (think) bar(x(ttft), x(firstText), 108, 26, F.alpha(t.c.purple, 0.35), "thinking (hidden)", t.fg);
        bar(x(firstText), x(total), 108, 26, F.alpha(t.c.green, 0.85), "text streams in at " + rate + " tokens/s", "#fff");
        var nTicks = Math.min(40, Math.max(6, Math.round(nOut / 40)));
        for (var i = 1; i <= nTicks; i++) {
          var tx = x(firstText + (total - firstText) * i / nTicks);
          g.append("line").attr("x1", tx).attr("x2", tx).attr("y1", 138).attr("y2", 146).attr("stroke", t.c.green).attr("stroke-width", 1.2);
        }
        g.append("line").attr("x1", x(firstText)).attr("x2", x(firstText)).attr("y1", 98).attr("y2", 140).attr("stroke", t.c.green).attr("stroke-width", 3);
        g.append("text").attr("x", x(firstText) + 6).attr("y", 98).attr("font-size", 11.5).attr("fill", t.c.green)
          .text("first words on screen at " + F.fmt(firstText, 1) + " s");
        // Row 3: the server-sent events.
        g.append("text").attr("x", 10).attr("y", 186).attr("font-size", 12).attr("font-weight", 650).attr("fill", t.fg).text("Events (SSE)");
        var ev = [[ttft, "message_start", "start"]];
        if (think) ev.push([ttft, "thinking block", null]);
        ev.push([firstText, "content_block_delta × many (text)", "mid"], [total, "message_delta, message_stop", "end"]);
        ev.forEach(function (e, j) {
          var ex = x(e[0]);
          g.append("circle").attr("cx", ex).attr("cy", 182).attr("r", 4).attr("fill", t.c.blue);
          if (!e[2]) return;
          var anchor = e[2] === "end" ? "end" : "start";
          g.append("text").attr("x", ex + (anchor === "end" ? 4 : -4)).attr("y", e[2] === "mid" ? 216 : 204).attr("text-anchor", anchor)
            .attr("font-size", 11).attr("font-family", t.mono).attr("fill", t.muted).text(e[1]);
        });
        g.append("line").attr("x1", x(firstText)).attr("x2", x(total)).attr("y1", 182).attr("y2", 182).attr("stroke", t.c.blue).attr("stroke-width", 1).attr("stroke-dasharray", "2 3");
        var ax = d3.axisBottom(x).ticks(8).tickFormat(function (v) { return v + " s"; });
        gAx.call(ax);
        gAx.selectAll("text").attr("fill", t.muted).attr("font-size", 11);
        gAx.selectAll("line,path").attr("stroke", t.faint);
        out.set("Without streaming: the screen stays empty for " + F.fmt(total, 1) + " s.   With streaming: first words after " + F.fmt(firstText, 1) + " s." +
          "\ntotal = TTFT" + (think ? " + thinking tokens ÷ rate" : "") + " + output tokens ÷ rate = " + F.fmt(ttft, 1) +
          (think ? " + " + nThink + " ÷ " + rate : "") + " + " + nOut + " ÷ " + rate + " = " + F.fmt(total, 1) + " s");
      }
      var c = F.controls();
      F.slider(c, "Output tokens", { min: 100, max: 4000, step: 100, value: nOut, format: function (v) { return String(v); } }, function (v) { nOut = v; draw(); });
      F.slider(c, "Decode rate (tokens/s)", { min: 20, max: 200, step: 10, value: rate, format: function (v) { return String(v); } }, function (v) { rate = v; draw(); });
      F.slider(c, "Time to first token (s)", { min: 0.2, max: 5, step: 0.1, value: ttft, format: function (v) { return v.toFixed(1); } }, function (v) { ttft = v; draw(); });
      F.toggle(c, "thinking first (1,500 tokens)", false, function (on) { think = on; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c28-cache-prefix", {
    title: "Prompt caching is a prefix match: change a block and everything after it is recomputed",
    libs: ["d3"],
    hint: "This is the second request of a conversation. Pick a scenario, or click any block to “edit” it. Blocks before the first change are read from the cache; the changed block and everything after it are processed again and written to the cache. Prices: Claude Sonnet 5.5 (§28.8). Box widths are not to scale.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 250;
      var svg = ratioStage(F, W, H);
      var BLOCKS = [
        { name: "tools", sub: "definitions", tok: 3000, grp: "tools" },
        { name: "system", sub: "instructions", tok: 2000, grp: "system" },
        { name: "reference docs", sub: "in system", tok: 40000, grp: "system" },
        { name: "user", sub: "turn 1", tok: 300, grp: "messages" },
        { name: "assistant", sub: "turn 1 reply", tok: 600, grp: "messages" },
        { name: "user", sub: "turn 2 (new)", tok: 200, grp: "messages" }
      ];
      var PREV = 4;   // the previous request's input was blocks 0..3: that prefix is in the cache
      var PRICE = { base: 2.0, read: 0.10, write: 2.5 };   // $ per million tokens, Claude Sonnet 5.5
      var SCEN = {
        none: ["Next turn: append only", Infinity],
        ts: ["A timestamp in the system prompt", 1],
        tools: ["Tool definitions re-ordered", 0],
        hist: ["Rewrote the earlier user message", 3]
      };
      var edit = Infinity;
      var X0 = 14, GAP = 8, Y = 64, BH = 64;
      var ws = BLOCKS.map(function (b) { return 26 + 27 * Math.log10(b.tok); });
      var scale = (W - 2 * X0 - GAP * (BLOCKS.length - 1)) / ws.reduce(function (a, b) { return a + b; }, 0);
      var xs = [], acc = X0;
      ws.forEach(function (w, i) { ws[i] = w * scale; xs.push(acc); acc += ws[i] + GAP; });
      var g = svg.append("g");
      function status(i) { return i >= edit ? "redo" : i < PREV ? "read" : "write"; }
      function draw() {
        g.selectAll("*").remove();
        // group labels (render order)
        ["tools", "system", "messages"].forEach(function (grp) {
          var idx = BLOCKS.map(function (b, i) { return b.grp === grp ? i : -1; }).filter(function (i) { return i >= 0; });
          var a = xs[idx[0]], b = xs[idx[idx.length - 1]] + ws[idx[idx.length - 1]];
          g.append("line").attr("x1", a).attr("x2", b).attr("y1", 44).attr("y2", 44).attr("stroke", t.muted).attr("stroke-width", 1.5);
          g.append("text").attr("x", (a + b) / 2).attr("y", 38).attr("text-anchor", "middle").attr("font-size", 12).attr("font-weight", 650)
            .attr("fill", t.muted).text(grp);
        });
        g.append("text").attr("x", X0).attr("y", 16).attr("font-size", 12).attr("fill", t.muted).text("render order →");
        var COL = { read: t.c.green, write: t.c.blue, redo: t.c.red };
        BLOCKS.forEach(function (b, i) {
          var st = status(i), gb = g.append("g").style("cursor", "pointer").on("click", function () { edit = edit === i ? Infinity : i; sel.value = ""; draw(); });
          gb.append("rect").attr("x", xs[i]).attr("y", Y).attr("width", ws[i]).attr("height", BH).attr("rx", 8)
            .attr("fill", F.alpha(COL[st], st === "read" ? 0.22 : 0.18)).attr("stroke", COL[st]).attr("stroke-width", i === edit ? 3 : 1.5);
          gb.append("text").attr("x", xs[i] + ws[i] / 2).attr("y", Y + 22).attr("text-anchor", "middle").attr("font-size", 12.5).attr("font-weight", 650)
            .attr("fill", t.fg).text((i === edit ? "✎ " : "") + b.name);
          gb.append("text").attr("x", xs[i] + ws[i] / 2).attr("y", Y + 38).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(b.sub);
          gb.append("text").attr("x", xs[i] + ws[i] / 2).attr("y", Y + 55).attr("text-anchor", "middle").attr("font-size", 11).attr("font-family", t.mono)
            .attr("fill", t.fg).text(b.tok.toLocaleString("en-US"));
          gb.append("text").attr("x", xs[i] + ws[i] / 2).attr("y", Y + BH + 18).attr("text-anchor", "middle").attr("font-size", 11).attr("font-weight", 600)
            .attr("fill", COL[st]).text(st === "read" ? "cache read" : st === "write" ? "new: written" : "recomputed");
        });
        // the prefix the previous request cached
        var pEnd = xs[PREV - 1] + ws[PREV - 1];
        g.append("path").attr("d", "M" + X0 + "," + (Y + BH + 30) + " v8 H" + pEnd + " v-8").attr("fill", "none").attr("stroke", t.muted).attr("stroke-width", 1.2);
        g.append("text").attr("x", (X0 + pEnd) / 2).attr("y", Y + BH + 54).attr("text-anchor", "middle").attr("font-size", 11.5).attr("fill", t.muted)
          .text("cached by the previous request (its whole input)");
        g.append("text").attr("x", W - X0).attr("y", Y + BH + 54).attr("text-anchor", "end").attr("font-size", 11.5).attr("fill", t.muted)
          .text("cache breakpoint at the end ⟶ ▮");
        var read = 0, write = 0, all = 0;
        BLOCKS.forEach(function (b, i) { all += b.tok; if (status(i) === "read") read += b.tok; else write += b.tok; });
        var cost = (read * PRICE.read + write * PRICE.write) / 1e6, base = all * PRICE.base / 1e6;
        out.set("read from cache: " + read.toLocaleString("en-US") + " tokens × $0.10/M   ·   processed and written: " + write.toLocaleString("en-US") +
          " tokens × $2.50/M" + "\ninput cost of this request: $" + cost.toFixed(4) + " vs $" + base.toFixed(4) + " without caching (" +
          (cost < base ? F.fmt(base / cost, 1) + "× cheaper" : F.fmt(cost / base, 2) + "× the price: a miss costs more than no cache") +
          "); prefill skips the " + read.toLocaleString("en-US") + " cached tokens");
      }
      var c = F.controls();
      var sel = F.select(c, "Scenario", Object.keys(SCEN).map(function (k) { return [k, SCEN[k][0]]; }), "none", function (k) { edit = SCEN[k][1]; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c28-cache-cost", {
    title: "Cost of a conversation, with and without prompt caching",
    libs: ["plotly"],
    hint: "Each turn re-sends the whole conversation. Without caching, every token is billed at the full input price on every turn; with automatic caching, the part sent last time is a cache read and only the new part is written. Assumes 200-token user messages, 500-token replies, turns less than 5 minutes apart. Prices from §28.8.",
    render: function (F) {
      var t = F.t;
      var MODELS = {
        opus: { name: "Claude Opus 5.5", inp: 4, out: 20, read: 0.20 },
        sonnet: { name: "Claude Sonnet 5.5", inp: 2, out: 10, read: 0.10 },
        haiku: { name: "Claude Haiku 5.5", inp: 0.10, out: 0.50, read: 0.01, big: { inp: 0.50, out: 2.50, read: 0.05 } }
      };
      var model = "sonnet", S = 5000, T = 20, U = 200, A = 500;
      var div = F.stage(320);
      function prices(m, promptLen) {
        var p = MODELS[m];
        return p.big && promptLen > 100000 ? p.big : p;      // Haiku 5.5: higher prices for prompts over 100K tokens
      }
      function simulate() {
        var unc = [0], cac = [0], outOnly = 0, hist = 0, prevIn = 0;
        for (var turn = 1; turn <= T; turn++) {
          var inp = S + hist + U, p = prices(model, inp);
          var u = (inp * p.inp + A * p.out) / 1e6;
          var c = turn === 1 ? (inp * p.inp * 1.25 + A * p.out) / 1e6 : (prevIn * p.read + (inp - prevIn) * p.inp * 1.25 + A * p.out) / 1e6;
          unc.push(unc[turn - 1] + u); cac.push(cac[turn - 1] + c);
          outOnly += A * p.out / 1e6;
          prevIn = inp; hist += U + A;
        }
        return { unc: unc, cac: cac, outOnly: outOnly, lastIn: prevIn };
      }
      function draw() {
        var r = simulate(), xs = []; for (var i = 0; i <= T; i++) xs.push(i);
        var tr = [
          { type: "scatter", mode: "lines+markers", x: xs, y: r.unc, name: "no caching", line: { color: t.c.red, width: 2.5 }, marker: { size: 5 },
            hovertemplate: "after turn %{x}<br>$%{y:.4f}<extra>no caching</extra>" },
          { type: "scatter", mode: "lines+markers", x: xs, y: r.cac, name: "automatic prompt caching", line: { color: t.c.green, width: 2.5 }, marker: { size: 5 },
            hovertemplate: "after turn %{x}<br>$%{y:.4f}<extra>with caching</extra>" }
        ];
        var U_ = r.unc[T], C_ = r.cac[T];
        out.set(MODELS[model].name + ", " + T + " turns, " + S.toLocaleString("en-US") + "-token system prompt + documents (last request: " +
          r.lastIn.toLocaleString("en-US") + " input tokens)" + "\nno caching " + money(U_) + "   ·   with caching " + money(C_) + "   ·   saving " +
          F.fmt(100 * (1 - C_ / U_), 0) + "%   ·   output tokens are " + F.fmt(100 * r.outOnly / C_, 0) + "% of the cached bill");
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.14, x: 0 }, margin: { l: 64, r: 14, t: 36, b: 46 },
          xaxis: { title: { text: "turn of the conversation" }, range: [0, T + 0.5] },
          yaxis: { title: { text: "cumulative cost (US$)" }, rangemode: "tozero", tickprefix: "$" }
        });
      }
      var c = F.controls();
      F.select(c, "Model", Object.keys(MODELS).map(function (k) { return [k, MODELS[k].name]; }), model, function (m) { model = m; draw(); });
      F.slider(c, "System prompt + documents (tokens)", { min: 1000, max: 100000, step: 1000, value: S, format: function (v) { return v.toLocaleString("en-US"); } },
        function (v) { S = v; draw(); });
      F.slider(c, "Turns", { min: 1, max: 40, step: 1, value: T, format: function (v) { return String(v); } }, function (v) { T = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 29 */

  function wilson(p, n, z) {
    var c = (p + z * z / (2 * n)) / (1 + z * z / n), h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n);
    return [c - h, c + h];
  }

  Figs.define("c29-ci", {
    title: "How precise is an eval score? The 95% interval shrinks like 1/√n",
    libs: ["plotly"],
    hint: "The shaded band is the 95% interval p̂ ± 1.96·√(p̂(1−p̂)/n) for every eval size n (log scale); the dashed lines are the Wilson interval, which stays inside [0, 1]. Quadrupling n only halves the width. Pick an accuracy and an eval size.",
    render: function (F) {
      var t = F.t;
      var p = 0.85, lg = Math.log10(200);
      var div = F.stage(330);
      var ns = []; for (var e = 1; e <= 3.7001; e += 0.02) ns.push(Math.round(Math.pow(10, e)));
      function draw() {
        var n = Math.round(Math.pow(10, lg));
        var se = function (m) { return Math.sqrt(p * (1 - p) / m); };
        var up = ns.map(function (m) { return p + 1.96 * se(m); }), lo = ns.map(function (m) { return p - 1.96 * se(m); });
        var wl = ns.map(function (m) { return wilson(p, m, 1.96); });
        var w = wilson(p, n, 1.96), s = se(n);
        var tr = [
          { type: "scatter", mode: "lines", x: ns, y: lo, line: { color: "rgba(0,0,0,0)" }, hoverinfo: "skip", showlegend: false },
          { type: "scatter", mode: "lines", x: ns, y: up, fill: "tonexty", fillcolor: F.alpha(t.c.blue, 0.2), line: { color: "rgba(0,0,0,0)" },
            name: "95% interval (normal approximation)", hoverinfo: "skip" },
          { type: "scatter", mode: "lines", x: ns, y: ns.map(function () { return p; }), name: "observed accuracy p̂", line: { color: t.c.blue, width: 2 }, hoverinfo: "skip" },
          { type: "scatter", mode: "lines", x: ns, y: wl.map(function (v) { return v[0]; }), name: "Wilson interval", line: { color: t.c.purple, width: 1.5, dash: "dash" },
            hovertemplate: "n = %{x}<br>Wilson low %{y:.3f}<extra></extra>" },
          { type: "scatter", mode: "lines", x: ns, y: wl.map(function (v) { return v[1]; }), showlegend: false, line: { color: t.c.purple, width: 1.5, dash: "dash" },
            hovertemplate: "n = %{x}<br>Wilson high %{y:.3f}<extra></extra>" },
          { type: "scatter", mode: "markers", x: [n], y: [p], showlegend: false, marker: { color: t.c.orange, size: 10 },
            error_y: { type: "data", symmetric: false, array: [w[1] - p], arrayminus: [p - w[0]], color: t.c.orange, thickness: 2.5, width: 8 },
            hovertemplate: "n = %{x}<extra></extra>" }
        ];
        out.set("n = " + n + " questions, p̂ = " + p.toFixed(2) + ":   standard error √(p̂(1−p̂)/n) = " + s.toFixed(4) +
          "\n95% interval ≈ [" + (p - 1.96 * s).toFixed(3) + ", " + (p + 1.96 * s).toFixed(3) + "]   ·   Wilson [" + w[0].toFixed(3) + ", " + w[1].toFixed(3) +
          "]   ·   a score change smaller than about ±" + (100 * 1.96 * s).toFixed(1) + " points is within the noise of one run");
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.15, x: 0 }, margin: { l: 60, r: 14, t: 38, b: 46 },
          xaxis: { title: { text: "n = number of eval questions (log scale)" }, type: "log", range: [1, 3.7] },
          yaxis: { title: { text: "accuracy" }, range: [Math.max(0, p - 0.4), Math.min(1.12, p + 0.4)], tickformat: ".0%" },
          shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.c.red, width: 1, dash: "dot" } }]
        });
      }
      var c = F.controls();
      F.slider(c, "Observed accuracy p̂", { min: 0.5, max: 0.99, step: 0.01, value: p, format: function (v) { return (100 * v).toFixed(0) + "%"; } }, function (v) { p = v; draw(); });
      F.slider(c, "Eval size n", { min: 1, max: 3.7, step: 0.01, value: lg, format: function (v) { return String(Math.round(Math.pow(10, v))); } }, function (v) { lg = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c29-paired", {
    title: "Questions needed to detect a real difference: unpaired vs paired",
    libs: ["plotly"],
    hint: "Questions per model needed to detect a true difference δ between two accuracies near p (95% confidence, 80% power). ρ is the correlation between the two models' scores on the same question: questions hard for one tend to be hard for the other. Running both models on the same questions removes that shared part of the noise: n shrinks by (1 − ρ).",
    render: function (F) {
      var t = F.t;
      var p = 0.8, rho = 0.5;
      var div = F.stage(320);
      var ds = F.linspace(0.01, 0.1, 91);
      function need(d, r) { return Math.pow(1.96 + 0.84, 2) * 2 * p * (1 - p) * (1 - r) / (d * d); }
      function draw() {
        var tr = [
          { type: "scatter", mode: "lines", x: ds.map(function (d) { return 100 * d; }), y: ds.map(function (d) { return need(d, 0); }), name: "independent questions (unpaired)",
            line: { color: t.c.red, width: 2.5 }, hovertemplate: "δ = %{x:.1f} points<br>n ≈ %{y:,.0f}<extra>unpaired</extra>" },
          { type: "scatter", mode: "lines", x: ds.map(function (d) { return 100 * d; }), y: ds.map(function (d) { return need(d, rho); }), name: "same questions (paired), ρ = " + rho.toFixed(2),
            line: { color: t.c.green, width: 2.5 }, hovertemplate: "δ = %{x:.1f} points<br>n ≈ %{y:,.0f}<extra>paired</extra>" },
          { type: "scatter", mode: "markers", x: [3, 3], y: [need(0.03, 0), need(0.03, rho)], showlegend: false,
            marker: { size: 9, color: [t.c.red, t.c.green] }, hoverinfo: "skip" }
        ];
        out.set("To detect a 3-point difference near " + Math.round(100 * p) + "%:  unpaired ≈ " + fmtInt(need(0.03, 0)) + " questions per model;  paired (ρ = " +
          rho.toFixed(2) + ") ≈ " + fmtInt(need(0.03, rho)) + "." + "\nTo detect 10 points: unpaired ≈ " + fmtInt(need(0.1, 0)) + ", paired ≈ " + fmtInt(need(0.1, rho)) +
          ".   n ≈ (1.96 + 0.84)² · 2p(1 − p)(1 − ρ) / δ²");
        return F.plot(div, tr, {
          showlegend: true, legend: { orientation: "h", y: 1.15, x: 0 }, margin: { l: 66, r: 14, t: 38, b: 46 },
          xaxis: { title: { text: "δ = true difference to detect (percentage points)" }, range: [1, 10], dtick: 1 },
          yaxis: { title: { text: "questions per model (log scale)" }, type: "log" }
        });
      }
      var c = F.controls();
      F.slider(c, "Accuracy near p", { min: 0.5, max: 0.95, step: 0.01, value: p, format: function (v) { return (100 * v).toFixed(0) + "%"; } }, function (v) { p = v; draw(); });
      F.slider(c, "Correlation ρ", { min: 0, max: 0.9, step: 0.05, value: rho, format: function (v) { return v.toFixed(2); } }, function (v) { rho = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c29-kappa", {
    title: "Raw agreement vs Cohen's κ: is the judge better than chance?",
    libs: ["d3"],
    hint: "Each table compares an LLM judge with human labels on the same 200 outputs. Green cells are agreements. Raw agreement p_o can look high even for a useless judge; κ subtracts the agreement p_e that two raters would reach by chance at their own pass rates. Made-up counts.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 250;
      var svg = ratioStage(F, W, H);
      // [both pass, judge pass & human fail, judge fail & human pass, both fail]
      var PRE = {
        lazy: ["A lazy judge: always says pass", [160, 40, 0, 0]],
        coin: ["A coin-flip judge", [60, 40, 60, 40]],
        good: ["A well-calibrated judge", [112, 6, 8, 74]],
        ex3: ["The judge of exercise 3 (check your answer)", [115, 25, 5, 55]]
      };
      var key = "lazy";
      var g = svg.append("g");
      function draw() {
        var v = PRE[key][1], n = v[0] + v[1] + v[2] + v[3];
        var jp = (v[0] + v[1]) / n, hp = (v[0] + v[2]) / n, po = (v[0] + v[3]) / n, pe = jp * hp + (1 - jp) * (1 - hp);
        var kappa = pe >= 1 ? 0 : (po - pe) / (1 - pe);
        g.selectAll("*").remove();
        var x0 = 150, y0 = 58, cw = 120, ch = 62;
        g.append("text").attr("x", x0 + cw).attr("y", 22).attr("text-anchor", "middle").attr("font-size", 12.5).attr("font-weight", 650).attr("fill", t.fg).text("human says");
        ["pass", "fail"].forEach(function (s, j) {
          g.append("text").attr("x", x0 + cw * j + cw / 2).attr("y", 46).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.muted).text(s);
          g.append("text").attr("x", x0 - 10).attr("y", y0 + ch * j + ch / 2 + 4).attr("text-anchor", "end").attr("font-size", 12).attr("fill", t.muted).text("judge: " + s);
        });
        [[0, 0, v[0], true], [1, 0, v[1], false], [0, 1, v[2], false], [1, 1, v[3], true]].forEach(function (cell) {
          var cx = x0 + cw * cell[1], cy = y0 + ch * cell[0], col = cell[3] ? t.c.green : t.c.red;
          g.append("rect").attr("x", cx).attr("y", cy).attr("width", cw - 4).attr("height", ch - 4).attr("rx", 6)
            .attr("fill", F.alpha(col, 0.08 + 0.5 * cell[2] / n)).attr("stroke", col).attr("stroke-width", 1.2);
          g.append("text").attr("x", cx + cw / 2 - 2).attr("y", cy + ch / 2 + 5).attr("text-anchor", "middle").attr("font-size", 18).attr("font-weight", 700)
            .attr("fill", t.fg).text(cell[2]);
        });
        g.append("text").attr("x", x0 + cw).attr("y", y0 + 2 * ch + 20).attr("text-anchor", "middle").attr("font-size", 11.5).attr("fill", t.muted)
          .text("judge passes " + Math.round(100 * jp) + "%, humans pass " + Math.round(100 * hp) + "%");
        var bx = 470, bw = 300, rows = [["p_o  observed agreement", po, t.c.blue], ["p_e  agreement by chance", pe, t.c.gray], ["κ = (p_o − p_e) / (1 − p_e)", kappa, kappa > 0.6 ? t.c.green : t.c.orange]];
        rows.forEach(function (r, i) {
          var y = 40 + i * 62;
          g.append("text").attr("x", bx).attr("y", y).attr("font-size", 12.5).attr("fill", t.fg).attr("font-weight", i === 2 ? 700 : 400).text(r[0]);
          g.append("rect").attr("x", bx).attr("y", y + 8).attr("width", bw).attr("height", 18).attr("rx", 4).attr("fill", t.panel).attr("stroke", t.faint);
          g.append("rect").attr("x", bx).attr("y", y + 8).attr("width", Math.max(0, r[1]) * bw).attr("height", 18).attr("rx", 4).attr("fill", r[2]);
          g.append("text").attr("x", bx + bw + 8).attr("y", y + 22).attr("font-size", 13).attr("font-weight", 700).attr("font-family", t.mono).attr("fill", t.fg).text(r[1].toFixed(2));
        });
        out.set(PRE[key][0] + ":  p_o = (" + v[0] + " + " + v[3] + ") / " + n + " = " + po.toFixed(3) + ",  p_e = " + jp.toFixed(2) + "·" + hp.toFixed(2) + " + " +
          (1 - jp).toFixed(2) + "·" + (1 - hp).toFixed(2) + " = " + pe.toFixed(3) + ",  κ = " + kappa.toFixed(3) +
          (kappa > 0.6 ? "  (substantial agreement)" : kappa < 0.2 ? "  (no better than chance)" : ""));
      }
      var c = F.controls();
      F.select(c, "Judge", Object.keys(PRE).map(function (k) { return [k, PRE[k][0]]; }), key, function (k) { key = k; draw(); });
      var out = F.readout();
      draw();
    }
  });

})();
