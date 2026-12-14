/* Figures for Parts IV–V · Training at scale & inference (Ch. 15–19). See AUTHORING.md §5.
 *
 *   Ch. 15  c15-data-funnel     D3      FineWeb's pipeline, by the paper's own token counts
 *           c15-minhash         D3      a min-hash is "which shingle comes first"; agreement rate → Jaccard
 *           c15-lsh-curve       Plotly  the LSH banding S-curve 1 − (1 − s^r)^b
 *           c15-compute         Plotly  C ≈ 6ND in the (tokens, parameters) plane → GPU-hours at a given MFU
 *   Ch. 16  c16-memory          Plotly  bytes per GPU for mixed-precision Adam: DDP vs ZeRO-1/2/3
 *           c16-float-bits      D3      bit layouts of fp32 / bf16 / fp16 / fp8, and what each does to a number
 *           c16-roofline        Plotly  the roofline: elementwise ops, decode, prefill on one GPU
 *           c16-pipeline        D3      GPipe schedule and its bubble (p − 1)/(m + p − 1)
 *   Ch. 17  c17-power-law       Plotly  the same power law on linear and on log–log axes (Kaplan's L(N))
 *           c17-frontier        Plotly  compute-optimal N(C), D(C) and where real models sit
 *           c17-repeat          Plotly  effective data vs epochs (Muennighoff et al.)
 *           c17-emergence       Plotly  smooth per-token accuracy vs sudden exact-match accuracy
 *   Ch. 18  c18-beam            D3      greedy vs beam search vs sampling on a small tree
 *           c18-typical         Plotly  the most likely sequence vs the typical set (coin flips)
 *           c18-truncation      Plotly  top-k vs top-p vs min-p on a confident and an open-ended context
 *   Ch. 19  c19-prefill-decode  D3      a request's timeline: prefill, then decode, with and without a KV cache
 *           c19-kv-growth       Plotly  KV-cache memory vs context length for MHA / GQA / MQA
 *           c19-quant           Plotly  absmax quantization, an outlier, and group-wise scales
 *           c19-spec            Plotly  speculative decoding: tokens per target call and wall-clock speed-up */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ---------------------------------------------------------------- helpers */
  function ratioStage(F, W, H) {
    var stage = F.stage(Math.round(H * 0.6), "fig-ratio");
    stage.style.height = "auto";
    stage.style.aspectRatio = W + " / " + H;
    return F.svg(stage, W, H);
  }
  function trimNum(v, d) {
    var s = v.toFixed(d);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return s;
  }
  /* 3.8e25 → "3.8×10²⁵" */
  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  function sci(v, d) {
    if (v === 0) return "0";
    var e = Math.floor(Math.log10(Math.abs(v)));
    d = d == null ? 1 : d;
    var m = Number((v / Math.pow(10, e)).toFixed(d));
    if (Math.abs(m) >= 10) { m /= 10; e += 1; }
    var es = String(e).split("").map(function (ch) { return SUP[ch] || ch; }).join("");
    return trimNum(m, d) + "×10" + es;
  }
  /* 7e9 → "7B", 1.5e12 → "1.5T" */
  function big(v, d) {
    d = d == null ? 1 : d;
    var a = Math.abs(v);
    if (a >= 1e12) return trimNum(v / 1e12, d) + "T";
    if (a >= 1e9) return trimNum(v / 1e9, d) + "B";
    if (a >= 1e6) return trimNum(v / 1e6, d) + "M";
    if (a >= 1e3) return trimNum(v / 1e3, d) + "K";
    return trimNum(v, d);
  }
  function gb(bytes) {
    if (bytes >= 1e12) return trimNum(bytes / 1e12, 2) + " TB";
    if (bytes >= 1e9) return trimNum(bytes / 1e9, 1) + " GB";
    if (bytes >= 1e6) return trimNum(bytes / 1e6, 1) + " MB";
    return trimNum(bytes / 1e3, 1) + " KB";
  }
  function dur(sec) {
    if (sec < 1e-3) return trimNum(sec * 1e6, 0) + " µs";
    if (sec < 1) return trimNum(sec * 1e3, sec < 0.01 ? 2 : 1) + " ms";
    if (sec < 120) return trimNum(sec, 1) + " s";
    if (sec < 7200) return trimNum(sec / 60, 1) + " min";
    if (sec < 3 * 86400) return trimNum(sec / 3600, 1) + " hours";
    if (sec < 2 * 365 * 86400) return trimNum(sec / 86400, 1) + " days";
    return trimNum(sec / (365 * 86400), 1) + " years";
  }
  function setLabel(slider, text) {
    var lab = slider.input.parentNode.querySelector(".fig-label");
    if (lab) lab.textContent = text;
  }
  function arrowMarker(svg, id, color) {
    svg.append("defs").append("marker").attr("id", id).attr("viewBox", "0 0 10 10")
      .attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", color);
    return "url(#" + id + ")";
  }
  var uidN = 0;
  function uid(p) { return p + "-" + (++uidN); }
  var H100 = { name: "H100 SXM", flops: 989e12, bw: 3.35e12 };
  var A100 = { name: "A100 SXM 80GB", flops: 312e12, bw: 2.039e12 };

  /* =================================================================== Ch. 15 */

  Figs.define("c15-data-funnel", {
    title: "FineWeb, from 96 web crawls to 1.3T tokens",
    libs: ["d3"],
    hint: "Click a stage to see what it removed. Bar widths are proportional to tokens (GPT-2 tokenizer). Numbers from Penedo et al. (2024), The FineWeb Datasets.",
    render: function (F) {
      var t = F.t;
      var W = 820, H = 372;
      var svg = ratioStage(F, W, H);
      var S = [
        { name: "96 Common Crawl snapshots", tok: null, out: "raw HTML: petabytes",
          info: "Common Crawl: 96 monthly snapshots (2013–2024) of raw HTML, petabytes in total. The paper does not count this stage in tokens." },
        { name: "Base filtering", tok: 36e12, out: "36T tokens",
          info: "Text extraction from HTML (trafilatura), URL blocklist, fastText English score ≥ 0.65, Gopher quality and repetition filters → roughly 36T tokens." },
        { name: "MinHash dedup, per snapshot", tok: 20e12, out: "20T tokens",
          info: "Near-duplicate removal within each snapshot (5-gram shingles, 112 hashes in 14 bands of 8, ~75% similarity) → 20T tokens: 44% of the filtered text was duplicated." },
        { name: "C4 + custom heuristics", tok: 15e12, out: "15T = FineWeb",
          info: "C4's filters (except terminal punctuation) and three custom filters (e.g. too many short or duplicated lines) → the 15T-token FineWeb dataset: 25% fewer tokens." },
        { name: "Educational-value classifier ≥ 3", tok: 1.3e12, out: "1.3T = FineWeb-Edu",
          info: "Llama-3-70B-Instruct scored 460,000 pages for educational value (0–5); a small classifier trained on those scores keeps pages ≥ 3 → 1.3T tokens, 8.7% of FineWeb, and better benchmark scores." }
      ];
      var X0 = 300, BW = 500, CX = X0 + BW / 2, top = 18, rowH = 70, barH = 34;
      var sel = 4;
      var g = svg.append("g");
      var sc = function (v) { return v / 36e12 * BW; };
      var arrow = arrowMarker(svg, uid("fa"), t.muted);

      function draw() {
        g.selectAll("*").remove();
        S.forEach(function (s, i) {
          var y = top + i * rowH;
          var w = s.tok == null ? BW : Math.max(6, sc(s.tok));
          var on = i === sel;
          var row = g.append("g").style("cursor", "pointer").on("click", function () { sel = i; draw(); });
          row.append("rect").attr("x", 0).attr("y", y - 6).attr("width", W).attr("height", rowH - 8)
            .attr("fill", on ? F.alpha(t.c.blue, 0.07) : "transparent").attr("rx", 6);
          row.append("text").attr("x", 10).attr("y", y + 15).attr("font-size", 14).attr("font-weight", 650)
            .attr("fill", t.fg).text((i === 0 ? "" : i + ". ") + s.name);
          row.append("text").attr("x", 10).attr("y", y + 34).attr("font-size", 12.5).attr("fill", t.muted)
            .text(i === 0 ? "the starting point" : i === 4 ? "a model judges every page" : i === 2 ? "near-duplicates removed" : "rules applied to every page");
          var col = i === 4 ? t.c.green : i === 0 ? t.c.gray : t.c.blue;
          row.append("rect").attr("x", CX - w / 2).attr("y", y).attr("width", w).attr("height", barH).attr("rx", 5)
            .attr("fill", s.tok == null ? "none" : F.alpha(col, on ? 0.9 : 0.6))
            .attr("stroke", col).attr("stroke-width", 1.5).attr("stroke-dasharray", s.tok == null ? "6 4" : null);
          var inside = w > 150;
          row.append("text").attr("x", inside ? CX : CX + w / 2 + 8).attr("y", y + barH / 2 + 5)
            .attr("text-anchor", inside ? "middle" : "start").attr("font-size", 13.5).attr("font-weight", 650)
            .attr("fill", inside && s.tok != null ? "#fff" : t.fg).text(s.out);
          if (i > 0 && S[i - 1].tok != null) {
            var kept = s.tok / S[i - 1].tok;
            var yy = y - 18;
            g.append("text").attr("x", X0 + BW + 6).attr("y", yy + 4).attr("text-anchor", "end").attr("font-size", 12)
              .attr("fill", t.muted).text(i === 4 ? "keeps " + (100 * kept).toFixed(1) + "%" : "−" + Math.round(100 * (1 - kept)) + "%");
          }
          if (i > 0) {
            g.append("line").attr("x1", CX).attr("x2", CX).attr("y1", y - 22).attr("y2", y - 3)
              .attr("stroke", t.muted).attr("stroke-width", 1.4).attr("marker-end", arrow);
          }
        });
        out.set(S[sel].info);
      }
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c15-minhash", {
    title: "A min-hash is “whichever shingle comes first”",
    libs: ["d3"],
    hint: "Each press shuffles the shingles into a new random order (one hash function). The min-hashes agree when the first shingle of the union is shared by both documents. Watch the agreement rate settle at J = 3/7.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 380;
      var svg = ratioStage(F, W, H);
      var U = [
        { s: "the cat", a: 1, b: 1 }, { s: "cat sat", a: 1, b: 1 }, { s: "sat on", a: 1, b: 1 },
        { s: "on the", a: 1, b: 0 }, { s: "the mat", a: 1, b: 0 }, { s: "on a", a: 0, b: 1 }, { s: "a mat", a: 0, b: 1 }
      ];
      var J = 3 / 7;
      var rand = F.rng(20);
      var order = [], hist = [], agree = 0;
      function shuffle() {
        var o = U.map(function (u, i) { return i; });
        for (var i = o.length - 1; i > 0; i--) { var j = Math.floor(rand() * (i + 1)); var tmp = o[i]; o[i] = o[j]; o[j] = tmp; }
        return o;
      }
      function oneHash() {
        order = shuffle();
        var first = U[order[0]];
        if (first.a && first.b) agree++;
        hist.push(agree / (hist.length + 1));
      }
      function reset() { rand = F.rng(20); hist = []; agree = 0; for (var i = 0; i < 20; i++) oneHash(); }

      var cw = 98, gap = 12, x0 = (W - (7 * cw + 6 * gap)) / 2, yc = 70, ch = 32;
      var gTop = svg.append("g"), gChart = svg.append("g");
      var cA = t.c.blue, cB = t.c.orange, cBoth = t.c.green;
      // chart frame
      var cx0 = 70, cx1 = W - 30, cy0 = 200, cy1 = H - 34;
      var xs = d3.scaleLinear().range([cx0, cx1]), ys = d3.scaleLinear().domain([0, 1]).range([cy1, cy0]);

      function draw() {
        gTop.selectAll("*").remove(); gChart.selectAll("*").remove();
        gTop.append("text").attr("x", x0).attr("y", 22).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.fg)
          .text("Hash #" + hist.length + ": all 7 shingles of A ∪ B in a random order  →");
        var firstA = -1, firstB = -1;
        order.forEach(function (ui, pos) {
          var u = U[ui], x = x0 + pos * (cw + gap);
          if (u.a && firstA < 0) firstA = pos;
          if (u.b && firstB < 0) firstB = pos;
          var col = u.a && u.b ? cBoth : u.a ? cA : cB;
          gTop.append("rect").attr("x", x).attr("y", yc).attr("width", cw).attr("height", ch).attr("rx", 6)
            .attr("fill", F.alpha(col, pos === 0 ? 0.35 : 0.14)).attr("stroke", col).attr("stroke-width", pos === 0 ? 2.5 : 1.2);
          gTop.append("text").attr("x", x + cw / 2).attr("y", yc + 21).attr("text-anchor", "middle").attr("font-size", 13)
            .attr("font-family", t.mono).attr("fill", t.fg).text(u.s);
          gTop.append("text").attr("x", x + cw / 2).attr("y", yc - 8).attr("text-anchor", "middle").attr("font-size", 11)
            .attr("fill", u.a ? cA : t.faint).text(u.a ? "in A" : "·");
          gTop.append("text").attr("x", x + cw / 2).attr("y", yc + ch + 15).attr("text-anchor", "middle").attr("font-size", 11)
            .attr("fill", u.b ? cB : t.faint).text(u.b ? "in B" : "·");
        });
        var ag = firstA === firstB;
        var msg = "min-hash(A) = “" + U[order[firstA]].s + "”,  min-hash(B) = “" + U[order[firstB]].s + "”  →  " + (ag ? "AGREE" : "differ");
        gTop.append("text").attr("x", W / 2).attr("y", yc + ch + 44).attr("text-anchor", "middle").attr("font-size", 13.5)
          .attr("font-weight", 650).attr("fill", ag ? cBoth : t.c.red).text(msg);

        // running estimate
        var n = hist.length, xmax = Math.max(50, n);
        xs.domain([1, xmax]);
        gChart.append("g").attr("transform", "translate(0," + cy1 + ")").call(d3.axisBottom(xs).ticks(6).tickSizeOuter(0))
          .call(function (s) { s.selectAll("text").attr("fill", t.muted).attr("font-size", 11); s.selectAll("line,path").attr("stroke", t.faint); });
        gChart.append("g").attr("transform", "translate(" + cx0 + ",0)").call(d3.axisLeft(ys).ticks(5).tickSizeOuter(0))
          .call(function (s) { s.selectAll("text").attr("fill", t.muted).attr("font-size", 11); s.selectAll("line,path").attr("stroke", t.faint); });
        gChart.append("text").attr("x", (cx0 + cx1) / 2).attr("y", H - 4).attr("text-anchor", "middle").attr("font-size", 12)
          .attr("fill", t.muted).text("number of hash functions k");
        gChart.append("text").attr("transform", "translate(18," + (cy0 + cy1) / 2 + ") rotate(-90)").attr("text-anchor", "middle")
          .attr("font-size", 12).attr("fill", t.muted).text("fraction that agree");
        gChart.append("line").attr("x1", cx0).attr("x2", cx1).attr("y1", ys(J)).attr("y2", ys(J))
          .attr("stroke", cBoth).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4");
        gChart.append("text").attr("x", cx1 - 4).attr("y", ys(J) - 6).attr("text-anchor", "end").attr("font-size", 12)
          .attr("fill", cBoth).text("exact J = 3/7 ≈ 0.429");
        var sd = function (k) { return Math.sqrt(J * (1 - J) / k); };
        var band = d3.area().x(function (k) { return xs(k); }).y0(function (k) { return ys(Math.max(0, J - 2 * sd(k))); })
          .y1(function (k) { return ys(Math.min(1, J + 2 * sd(k))); });
        gChart.append("path").datum(d3.range(1, xmax + 1)).attr("d", band).attr("fill", F.alpha(cBoth, 0.1));
        gChart.append("path").datum(hist).attr("fill", "none").attr("stroke", t.c.purple).attr("stroke-width", 2)
          .attr("d", d3.line().x(function (v, i) { return xs(i + 1); }).y(function (v) { return ys(v); }));
        gChart.append("circle").attr("cx", xs(n)).attr("cy", ys(hist[n - 1])).attr("r", 4.5).attr("fill", t.c.purple);
        out.set("k = " + n + " hashes, " + agree + " agreements  →  estimate " + F.fmt(agree / n, 3) +
          "   (exact J = 0.429; shaded band: ±2 standard deviations, √(J(1−J)/k) = " + F.fmt(sd(n), 3) + ")");
      }
      var c = F.controls();
      var b1 = F.button(c, "New hash (shuffle) ▸", function () { oneHash(); draw(); }); b1.className = "primary";
      F.button(c, "+100 hashes", function () { for (var i = 0; i < 100; i++) oneHash(); draw(); });
      F.button(c, "Reset", function () { reset(); draw(); });
      var out = F.readout();
      reset(); draw();
    }
  });

  Figs.define("c15-lsh-curve", {
    title: "LSH banding turns similarity into a sharp yes/no",
    libs: ["plotly"],
    hint: "Change the number of bands b and rows per band r. More rows push the step to the right (stricter); more bands pull it left (more candidates). The dashed curve is FineWeb's setting, 14 bands × 8 rows.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(340);
      var b = 14, r = 8;
      var S = F.linspace(0, 1, 201);
      function curve(bb, rr) { return S.map(function (s) { return 1 - Math.pow(1 - Math.pow(s, rr), bb); }); }
      function P(s) { return 1 - Math.pow(1 - Math.pow(s, r), b); }
      function draw() {
        var th = Math.pow(1 / b, 1 / r);
        out.set("k = b × r = " + (b * r) + " hashes per document · step near s ≈ (1/b)^(1/r) = " + F.fmt(th, 2) +
          "\nP(candidate):  s = 0.6 → " + F.fmt(P(0.6), 3) + "   s = 0.7 → " + F.fmt(P(0.7), 3) + "   s = 0.8 → " + F.fmt(P(0.8), 3));
        return F.plot(stage, [
          { x: S, y: curve(14, 8), mode: "lines", name: "FineWeb (b = 14, r = 8)", line: { color: t.muted, dash: "dash", width: 1.5 }, hoverinfo: "skip" },
          { x: S, y: curve(b, r), mode: "lines", name: "your setting", line: { color: t.c.blue, width: 3 },
            hovertemplate: "s = %{x:.2f}<br>P(candidate) = %{y:.3f}<extra></extra>" },
          { x: [th, th], y: [0, 1], mode: "lines", line: { color: t.c.orange, dash: "dot", width: 1.5 }, hoverinfo: "skip", showlegend: false }
        ], {
          xaxis: { title: { text: "Jaccard similarity s of a document pair" }, range: [0, 1] },
          yaxis: { title: { text: "probability the pair is flagged" }, range: [0, 1.02] },
          showlegend: true, legend: { x: 0.01, y: 0.98 },
          annotations: [{ x: th, y: 0.05, text: "step ≈ " + F.fmt(th, 2), showarrow: false, xanchor: "left", xshift: 6, font: { color: t.c.orange, size: 12 } }]
        });
      }
      var c = F.controls();
      F.slider(c, "bands b", { min: 1, max: 40, step: 1, value: b, format: function (v) { return String(v); } }, function (v) { b = v; draw(); });
      F.slider(c, "rows per band r", { min: 1, max: 20, step: 1, value: r, format: function (v) { return String(v); } }, function (v) { r = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c15-compute", {
    title: "C ≈ 6ND: where training runs sit, and how long yours would take",
    libs: ["plotly"],
    hint: "Move your run (orange) with the sliders. Each grey diagonal is one compute budget: along it, a bigger model sees fewer tokens. Famous runs are placed at their published parameters and tokens (DeepSeek-V3 at its 37B active parameters); compute is the 6ND estimate.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(430);
      var RUNS = [
        ["GPT-2 124M (10B-token repro)", 124e6, 10e9, "top center"],
        ["GPT-3", 175e9, 300e9, "top center"],
        ["Chinchilla", 70e9, 1.4e12, "bottom center"],
        ["Llama 3 8B", 8e9, 15e12, "middle left"],
        ["DeepSeek-V3", 37e9, 14.8e12, "middle left"],
        ["Llama 3 405B", 405e9, 15.6e12, "middle left"]
      ];
      var lN = 9, lD = 11, lG = 3, mfu = 0.4;
      var Dx = [1e9, 1e14];
      function iso(C) {
        // N = C / (6 D) across the plot range
        var xs = [], ys = [];
        for (var i = 0; i <= 50; i++) { var d = Math.pow(10, 9 + 5 * i / 50); xs.push(d); ys.push(C / (6 * d)); }
        return { x: xs, y: ys };
      }
      function draw() {
        var N = Math.pow(10, lN), D = Math.pow(10, lD), G = Math.pow(2, lG), C = 6 * N * D;
        var sec = C / (G * mfu * H100.flops);
        var traces = [];
        var ann = [];
        [18, 20, 22, 24, 26].forEach(function (e) {
          var C0 = Math.pow(10, e), l = iso(C0);
          traces.push({ x: l.x, y: l.y, mode: "lines", line: { color: t.faint, width: 1 }, hoverinfo: "skip" });
          // label where the line enters the plot: the left edge, or else the top edge
          var nLeft = C0 / (6 * 1e9);
          if (nLeft <= 1e13) ann.push({ x: 9, y: Math.log10(nLeft), text: "C = 10<sup>" + e + "</sup>", showarrow: false, xanchor: "left", yanchor: "bottom", xshift: 4, font: { size: 11, color: t.muted } });
          else ann.push({ x: Math.log10(C0 / (6 * 1e13)), y: 13, text: "C = 10<sup>" + e + "</sup> FLOPs", showarrow: false, yanchor: "bottom", font: { size: 11, color: t.muted } });
        });
        traces.push({
          x: RUNS.map(function (r) { return r[2]; }), y: RUNS.map(function (r) { return r[1]; }),
          text: RUNS.map(function (r) { return r[0]; }), textposition: RUNS.map(function (r) { return r[3]; }),
          mode: "markers+text", marker: { size: 10, color: t.c.blue }, textfont: { size: 11.5, color: t.fg },
          customdata: RUNS.map(function (r) { return sci(6 * r[1] * r[2], 1); }),
          hovertemplate: "%{text}<br>N = %{y:.3s} parameters<br>D = %{x:.3s} tokens<br>C ≈ %{customdata} FLOPs<extra></extra>"
        });
        traces.push({ x: [D], y: [N], mode: "markers+text", text: ["your run"], textposition: "bottom right",
          marker: { size: 16, color: t.c.orange, line: { color: t.bg, width: 2 } }, textfont: { size: 12.5, color: t.c.orange },
          hovertemplate: "your run<br>N = %{y:.3s}<br>D = %{x:.3s}<extra></extra>" });
        out.set("C = 6 × N × D = 6 × " + big(N) + " × " + big(D) + " = " + sci(C, 2) + " FLOPs" +
          "\non " + G + " × H100 (989 TFLOP/s bf16 peak) at " + Math.round(mfu * 100) + "% MFU:  " +
          dur(sec) + " of wall-clock time,  " + big(sec * G / 3600, 2) + " GPU-hours" +
          "   (" + trimNum(D / N, 0) + " tokens per parameter)");
        return F.plot(stage, traces, {
          xaxis: { type: "log", title: { text: "training tokens D" }, range: [9, 14], dtick: 1, exponentformat: "SI" },
          yaxis: { type: "log", title: { text: "parameters N" }, range: [7, 13], dtick: 1, exponentformat: "SI" },
          annotations: ann, margin: { l: 58, r: 46, t: 26, b: 46 }
        });
      }
      var c = F.controls();
      F.slider(c, "parameters N", { min: 8, max: 12, step: 0.1, value: lN, format: function (v) { return big(Math.pow(10, v)); } }, function (v) { lN = v; draw(); });
      F.slider(c, "tokens D", { min: 9, max: 13.5, step: 0.1, value: lD, format: function (v) { return big(Math.pow(10, v)); } }, function (v) { lD = v; draw(); });
      var c2 = F.controls();
      F.slider(c2, "GPUs", { min: 0, max: 14, step: 1, value: lG, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { lG = v; draw(); });
      F.slider(c2, "MFU", { min: 0.2, max: 0.6, step: 0.01, value: mfu, format: function (v) { return Math.round(v * 100) + "%"; } }, function (v) { mfu = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 16 */

  Figs.define("c16-memory", {
    title: "Memory per GPU: what DDP replicates and ZeRO shards",
    libs: ["plotly"],
    hint: "Pick a model and the number of data-parallel GPUs. Each bar is one GPU's memory under that scheme; the dashed line is an 80 GB H100. Activations: rough estimate for one 4,096-token sequence per GPU (Korthikanti et al., 2022), not sharded by ZeRO.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      var MODELS = { "7B": [7e9, 32, 4096], "13B": [13e9, 40, 5120], "70B": [70e9, 80, 8192] };
      var model = "7B", lN = 3, ckpt = false;
      var STAGES = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3 / FSDP"];
      var PARTS = [
        { k: "w", name: "bf16 weights (2 B)", c: t.c.blue },
        { k: "g", name: "bf16 gradients (2 B)", c: t.c.teal },
        { k: "p", name: "fp32 master weights (4 B)", c: t.c.purple },
        { k: "m", name: "Adam m (4 B)", c: t.c.orange },
        { k: "v", name: "Adam v (4 B)", c: t.c.yellow },
        { k: "a", name: "activations", c: t.c.gray }
      ];
      function bytes(stg, P, Nd, act) {
        var sh = function (on, b) { return on ? b * P / Nd : b * P; };
        return {
          w: sh(stg >= 3, 2), g: sh(stg >= 2, 2), p: sh(stg >= 1, 4), m: sh(stg >= 1, 4), v: sh(stg >= 1, 4), a: act
        };
      }
      function draw() {
        var M = MODELS[model], P = M[0], L = M[1], h = M[2], s = 4096, Nd = Math.pow(2, lN);
        var act = ckpt ? (2 * s * h * L + 34 * s * h) : 34 * s * h * L;
        var B = STAGES.map(function (n, i) { return bytes(i, P, Nd, act); });
        var tot = B.map(function (b) { return b.w + b.g + b.p + b.m + b.v + b.a; });
        var cap = Math.max(100e9, Math.min(Math.max.apply(null, tot), 260e9)) * 1.12;
        var traces = PARTS.map(function (pt) {
          return { type: "bar", name: pt.name, x: STAGES, y: B.map(function (b) { return Math.min(b[pt.k], 1e15) / 1e9; }),
            marker: { color: pt.c }, hovertemplate: pt.name + ": %{y:.1f} GB<extra>%{x}</extra>" };
        });
        var ann = tot.map(function (v, i) {
          var over = v > cap;
          return { x: STAGES[i], y: Math.min(v, cap * 0.97) / 1e9, text: (over ? "↑ " : "") + gb(v), showarrow: false, yanchor: "bottom",
            font: { size: 12.5, color: v > 80e9 ? t.c.red : t.fg } };
        });
        ann.push({ x: 1, xref: "paper", xanchor: "right", y: 80, text: "80 GB (one H100)", showarrow: false, yanchor: "bottom", font: { size: 11, color: t.c.red } });
        var fits = STAGES.filter(function (n, i) { return tot[i] <= 80e9; });
        out.set(model + " model, " + Nd + " GPU" + (Nd > 1 ? "s" : "") + ": model states = " + gb(16 * P) + " in total" +
          "\nper GPU:  " + STAGES.map(function (n, i) { return n + " " + gb(tot[i]); }).join("   ") +
          "\nfits on an 80 GB GPU: " + (fits.length ? fits.join(", ") : "none of them (add GPUs, checkpointing, or tensor/pipeline parallelism)"));
        return F.plot(stage, traces, {
          barmode: "stack", showlegend: true, legend: { orientation: "h", y: -0.16, font: { size: 11 }, traceorder: "normal" },
          yaxis: { title: { text: "GB per GPU" }, range: [0, cap / 1e9] },
          margin: { l: 56, r: 14, t: 26, b: 70 },
          shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 80, y1: 80, line: { color: t.c.red, width: 1.5, dash: "dash" } }],
          annotations: ann
        });
      }
      var c = F.controls();
      F.select(c, "model", Object.keys(MODELS), model, function (v) { model = v; draw(); });
      F.slider(c, "data-parallel GPUs", { min: 0, max: 10, step: 1, value: lN, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { lN = v; draw(); });
      F.toggle(c, "activation checkpointing", false, function (on) { ckpt = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* Round x to a float with e exponent bits and m mantissa bits (round half to even).
     fn = fp8 E4M3 "finite-only" variant (max 448, no infinities). */
  function toFloat(x, e, m, fn) {
    var bias = Math.pow(2, e - 1) - 1;
    var maxv = fn ? 448 : (2 - Math.pow(2, -m)) * Math.pow(2, Math.pow(2, e) - 2 - bias);
    var emin = 1 - bias;
    if (x === 0) return { v: 0, kind: "zero", bias: bias, emin: emin };
    var a = Math.abs(x);
    var E = Math.max(Math.floor(Math.log2(a)), emin);
    var q = Math.pow(2, E - m);
    var n = a / q, fl = Math.floor(n), fr = n - fl;
    var k = fr > 0.5 ? fl + 1 : fr < 0.5 ? fl : (fl % 2 === 0 ? fl : fl + 1);
    var r = k * q;
    if (r > maxv) return { v: fn ? NaN : Infinity, kind: "overflow", bias: bias, emin: emin, maxv: maxv };
    if (r === 0) return { v: 0, kind: "underflow", bias: bias, emin: emin };
    return { v: (x < 0 ? -r : r), kind: "ok", bias: bias, emin: emin };
  }
  function floatBits(res, e, m) {
    var v = Math.abs(res.v), bits = { s: res.v < 0 ? 1 : 0, e: [], m: [] };
    var ef, mf;
    if (res.kind === "overflow") { ef = Math.pow(2, e) - 1; mf = e === 4 ? Math.pow(2, m) - 1 : 0; }
    else if (v === 0) { ef = 0; mf = 0; }
    else {
      var E = Math.floor(Math.log2(v));
      if (E < res.emin) { ef = 0; mf = Math.round(v / Math.pow(2, res.emin) * Math.pow(2, m)); }
      else { ef = E + res.bias; mf = Math.round((v / Math.pow(2, E) - 1) * Math.pow(2, m)); if (mf >= Math.pow(2, m)) { mf = 0; ef += 1; } }
    }
    for (var i = e - 1; i >= 0; i--) bits.e.push((ef >> i) & 1);
    for (var j = m - 1; j >= 0; j--) bits.m.push(Math.floor(mf / Math.pow(2, j)) % 2);
    return bits;
  }

  Figs.define("c16-float-bits", {
    title: "Same number, five formats: range (exponent) vs precision (mantissa)",
    libs: ["d3"],
    hint: "Pick a value. Each row shows the bits that format stores and the value you get back. Orange bits set the range, blue bits the precision. fp16 runs out of range first; bf16 keeps fp32's range but rounds more coarsely.",
    render: function (F) {
      var t = F.t;
      var W = 820, H = 330;
      var svg = ratioStage(F, W, H);
      var FMT = [
        { name: "fp32", e: 8, m: 23 }, { name: "bf16", e: 8, m: 7 }, { name: "fp16", e: 5, m: 10 },
        { name: "fp8 E4M3", e: 4, m: 3, fn: true }, { name: "fp8 E5M2", e: 5, m: 2 }
      ];
      var VALS = [
        ["1e-8", "10⁻⁸ (a tiny gradient)"], ["70000", "70,000 (a large activation)"], ["3.14159", "3.14159 (π)"],
        ["1.001", "1.001 (a weight after a small update)"], ["0.1", "0.1"], ["500", "500 (just past fp8 E4M3's max, 448)"]
      ];
      var val = 1e-8;
      var g = svg.append("g");
      var bw = 12, x0 = 96, rowH = 52, y0 = 40, vx = x0 + 32 * bw + 26;
      function draw() {
        g.selectAll("*").remove();
        g.append("text").attr("x", x0).attr("y", 20).attr("font-size", 12).attr("fill", t.muted).text("bits stored (sign · exponent · mantissa)");
        g.append("text").attr("x", vx).attr("y", 20).attr("font-size", 12).attr("fill", t.muted).text("value you get back");
        var lines = [];
        FMT.forEach(function (f, i) {
          var y = y0 + i * rowH;
          var r = toFloat(val, f.e, f.m, f.fn), b = floatBits(r, f.e, f.m);
          g.append("text").attr("x", 8).attr("y", y + 17).attr("font-size", 13.5).attr("font-weight", 650).attr("fill", t.fg).text(f.name);
          g.append("text").attr("x", 8).attr("y", y + 34).attr("font-size", 11).attr("fill", t.muted).text((1 + f.e + f.m) + " bits");
          var all = [{ v: b.s, c: t.c.red }].concat(b.e.map(function (v) { return { v: v, c: t.c.orange }; }), b.m.map(function (v) { return { v: v, c: t.c.blue }; }));
          all.forEach(function (bit, j) {
            var x = x0 + j * bw;
            g.append("rect").attr("x", x).attr("y", y + 2).attr("width", bw - 1.5).attr("height", 26).attr("rx", 2)
              .attr("fill", F.alpha(bit.c, bit.v ? 0.75 : 0.14)).attr("stroke", F.alpha(bit.c, 0.6));
            g.append("text").attr("x", x + (bw - 1.5) / 2).attr("y", y + 20).attr("text-anchor", "middle").attr("font-size", 10)
              .attr("font-family", t.mono).attr("fill", bit.v ? "#fff" : t.muted).text(bit.v);
          });
          var txt, col = t.fg, sub = "";
          if (r.kind === "overflow") { txt = f.fn ? "NaN (overflow: max 448)" : "∞ (overflow)"; col = t.c.red; }
          else if (r.kind === "underflow") { txt = "0 (underflow)"; col = t.c.red; }
          else {
            var rel = Math.abs(r.v - val) / Math.abs(val);
            txt = Math.abs(r.v) >= 1e-3 && Math.abs(r.v) < 1e6 ? String(+r.v.toPrecision(10)) : sci(r.v, 5);
            sub = rel === 0 ? "exact" : "error " + (rel < 1e-4 ? rel.toExponential(1) : (100 * rel).toPrecision(2) + "%");
            if (rel > 0.02) col = t.c.orange;
          }
          g.append("text").attr("x", vx).attr("y", y + 17).attr("font-size", 13.5).attr("font-family", t.mono).attr("fill", col).text(txt);
          g.append("text").attr("x", vx).attr("y", y + 34).attr("font-size", 11).attr("fill", t.muted).text(sub);
          lines.push(f.name + ": " + txt);
        });
        // legend
        var lx = x0, ly = y0 + 5 * rowH + 4;
        [["sign", t.c.red], ["exponent: range", t.c.orange], ["mantissa: precision", t.c.blue]].forEach(function (L, i) {
          g.append("rect").attr("x", lx).attr("y", ly).attr("width", 11).attr("height", 11).attr("rx", 2).attr("fill", F.alpha(L[1], 0.75));
          g.append("text").attr("x", lx + 16).attr("y", ly + 10).attr("font-size", 12).attr("fill", t.muted).text(L[0]);
          lx += 20 + L[0].length * 7;
        });
        var notes = {
          "1e-8": "A gradient of 10⁻⁸ survives in fp32 and bf16 (8 exponent bits), but fp16 and fp8 flush it to zero: the update is silently lost.",
          "70000": "70,000 overflows fp16 (max 65,504) and both fp8 formats. bf16 stores 70,144: off by 0.2%, but alive.",
          "3.14159": "π needs many mantissa bits: bf16 gives 3.140625 (0.03% off), fp8 E5M2 only 3.",
          "1.001": "bf16 can't tell 1.001 from 1.0 (its spacing near 1 is 2⁻⁷ ≈ 0.0078): this is why training keeps fp32 master weights.",
          "0.1": "0.1 has no exact binary form in any format; more mantissa bits, smaller error.",
          "500": "fp8 E4M3 tops out at 448, so 500 overflows; E5M2 has more range (57,344) but coarser steps. This is why fp8 tensors carry scale factors."
        };
        out.set(notes[String(val)] || "");
      }
      var c = F.controls();
      F.select(c, "value", VALS, "1e-8", function (v) { val = parseFloat(v); draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c16-roofline", {
    title: "The roofline: is an operation waiting for memory or for arithmetic?",
    libs: ["plotly"],
    hint: "Slide the decode batch size and watch the orange point climb the slanted (memory-bound) part of the roof toward the flat (compute-bound) part. Intensities are for bf16 and an 8,192-wide layer; the GPU numbers are NVIDIA's dense peak specs.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(380);
      var gpu = H100, B = 1, d = 8192;
      function I_lin(b) { return b / (1 + 2 * b / d); }
      function draw() {
        var peak = gpu.flops / 1e12, bw = gpu.bw / 1e12, ridge = peak / bw;
        var xs = [], ys = [];
        for (var i = 0; i <= 120; i++) { var x = Math.pow(10, -2 + 6 * i / 120); xs.push(x); ys.push(Math.min(peak, x * bw)); }
        var att = function (I) { return Math.min(peak, I * bw); };
        var PTS = [
          ["residual add", 1 / 6, t.c.gray, "bottom right"],
          ["decode attention<br>(GQA, 8 q-heads per KV head)", 8, t.c.purple, "bottom right"],
          ["prefill, 4,096 tokens", I_lin(4096), t.c.green, "bottom center"]
        ];
        var Ib = I_lin(B);
        var traces = [
          { x: xs, y: ys, mode: "lines", line: { color: t.fg, width: 2.5 }, hoverinfo: "skip", name: "roof" },
          { x: PTS.map(function (p) { return p[1]; }), y: PTS.map(function (p) { return att(p[1]); }), mode: "markers+text",
            text: PTS.map(function (p) { return p[0]; }), textposition: PTS.map(function (p) { return p[3]; }),
            marker: { size: 11, color: PTS.map(function (p) { return p[2]; }) }, textfont: { size: 11.5, color: t.fg },
            hovertemplate: "%{text}<br>I = %{x:.3g} FLOP/byte<br>%{y:.3g} TFLOP/s<extra></extra>" },
          { x: [Ib], y: [att(Ib)], mode: "markers+text", text: ["decode, batch " + B], textposition: "top left",
            marker: { size: 15, color: t.c.orange, line: { color: t.bg, width: 2 } }, textfont: { size: 12.5, color: t.c.orange },
            hovertemplate: "decode linear layer, batch " + B + "<br>I = %{x:.3g}<br>%{y:.3g} TFLOP/s<extra></extra>" }
        ];
        var a = att(Ib);
        out.set(gpu.name + ": peak " + trimNum(peak, 0) + " TFLOP/s, bandwidth " + trimNum(bw, 2) + " TB/s → ridge at " + trimNum(ridge, 0) + " FLOP/byte" +
          "\ndecode at batch " + B + ": intensity ≈ " + F.fmt(Ib, 1) + " FLOP/byte → at most " + F.fmt(a, 1) + " TFLOP/s = " +
          F.fmt(100 * a / peak, 1) + "% of peak  (" + (Ib < ridge ? "memory-bound" : "compute-bound") + ")");
        return F.plot(stage, traces, {
          xaxis: { type: "log", title: { text: "arithmetic intensity (FLOPs per byte of memory traffic)" }, range: [-2, 4], dtick: 1 },
          yaxis: { type: "log", title: { text: "attainable TFLOP/s" }, range: [-1.5, 3.4], dtick: 1 },
          shapes: [{ type: "line", x0: ridge, x1: ridge, y0: 0.03, y1: peak, line: { color: t.muted, dash: "dot", width: 1 } }],
          annotations: [
            { x: Math.log10(ridge), y: Math.log10(peak), text: "ridge " + trimNum(ridge, 0), showarrow: false, yanchor: "bottom", xanchor: "left", xshift: 4, font: { size: 11, color: t.muted } },
            { x: -1.55, y: Math.log10(0.028 * bw) + 0.3, text: "memory-bound", showarrow: false, textangle: -33, font: { size: 12, color: t.muted } },
            { x: 4, y: Math.log10(peak), text: "compute-bound", showarrow: false, yanchor: "bottom", xanchor: "right", font: { size: 12, color: t.muted } }
          ],
          margin: { l: 56, r: 16, t: 20, b: 46 }
        });
      }
      var c = F.controls();
      F.slider(c, "decode batch size", { min: 0, max: 12, step: 1, value: 0, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { B = Math.pow(2, v); draw(); });
      F.select(c, "GPU", [["h100", "H100 SXM"], ["a100", "A100 SXM 80GB"]], "h100", function (v) { gpu = v === "a100" ? A100 : H100; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c16-pipeline", {
    title: "Pipeline parallelism and its bubble",
    libs: ["d3"],
    hint: "Each row is one GPU holding a slice of the layers; each block is one micro-batch's forward (F) or backward (B) pass. Grey cells are idle time. More micro-batches shrink the bubble; more stages grow it.",
    render: function (F) {
      var t = F.t;
      var W = 820, H = 250;
      var svg = ratioStage(F, W, H);
      var p = 4, m = 4;
      var g = svg.append("g");
      var colF = t.c.blue, colB = t.c.orange;
      function draw() {
        g.selectAll("*").remove();
        var T = 2 * (m + p - 1);
        var x0 = 84, cw = (W - x0 - 10) / T, rh = Math.min(48, (H - 34) / p), y0 = 26;
        g.append("text").attr("x", x0).attr("y", 16).attr("font-size", 12).attr("fill", t.muted).text("time →  (one unit = one stage processing one micro-batch)");
        for (var i = 0; i < p; i++) {
          var y = y0 + i * rh;
          g.append("text").attr("x", 8).attr("y", y + rh / 2 + 4).attr("font-size", 12.5).attr("fill", t.fg).text("GPU " + (i + 1));
          for (var s = 0; s < T; s++) {
            g.append("rect").attr("x", x0 + s * cw + 1).attr("y", y + 2).attr("width", cw - 2).attr("height", rh - 4).attr("rx", 3)
              .attr("fill", t.panel).attr("stroke", t.faint).attr("stroke-dasharray", "2 2");
          }
          for (var j = 0; j < m; j++) {
            var tf = i + j, tb = (m + p - 1) + (p - 1 - i) + j;
            [[tf, colF, "F"], [tb, colB, "B"]].forEach(function (q) {
              g.append("rect").attr("x", x0 + q[0] * cw + 1).attr("y", y + 2).attr("width", cw - 2).attr("height", rh - 4).attr("rx", 3)
                .attr("fill", F.alpha(q[1], 0.35 + 0.5 * (j + 1) / m)).attr("stroke", q[1]);
              if (cw > 18) g.append("text").attr("x", x0 + q[0] * cw + cw / 2).attr("y", y + rh / 2 + 4).attr("text-anchor", "middle")
                .attr("font-size", cw > 26 ? 11 : 9).attr("fill", "#fff").attr("font-weight", 650).text(q[2] + (j + 1));
            });
          }
        }
        var bub = (p - 1) / (m + p - 1);
        out.set("p = " + p + " stages, m = " + m + " micro-batches: a step takes " + T + " units; each GPU works " + (2 * m) +
          " of them.\nbubble = (p − 1)/(m + p − 1) = " + (p - 1) + "/" + (m + p - 1) + " = " + F.fmt(100 * bub, 1) + "% idle");
      }
      var c = F.controls();
      F.slider(c, "stages p", { min: 2, max: 8, step: 1, value: p, format: function (v) { return String(v); } }, function (v) { p = v; draw(); });
      F.slider(c, "micro-batches m", { min: 1, max: 12, step: 1, value: m, format: function (v) { return String(v); } }, function (v) { m = v; draw(); });
      var out = F.readout();
      draw();
    }
  });

  /* =================================================================== Ch. 17 */

  Figs.define("c17-power-law", {
    title: "One power law, two pictures",
    libs: ["plotly"],
    hint: "Both panels plot the same curve, Kaplan et al.'s L(N) = (8.8×10¹³ / N)^0.076. Move the point: on log–log axes every 10× step in N moves the loss down by the same amount (×0.84).",
    render: function (F) {
      var t = F.t;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "320px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "320px";
      var Nc = 8.8e13, a = 0.076, lN = 6;
      function L(N) { return Math.pow(Nc / N, a); }
      var xs = [];
      for (var i = 0; i <= 140; i++) xs.push(Math.pow(10, 3 + 7 * i / 140));
      var ys = xs.map(L);
      function draw() {
        var N = Math.pow(10, lN), N10 = 10 * N;
        var curve = { x: xs, y: ys, mode: "lines", line: { color: t.c.blue, width: 3 }, hovertemplate: "N = %{x:.3s}<br>L = %{y:.3f}<extra></extra>" };
        var pts = { x: [N, N10], y: [L(N), L(N10)], mode: "markers", marker: { size: [12, 12], color: [t.c.orange, t.c.green], line: { color: t.bg, width: 2 } },
          hovertemplate: "N = %{x:.3s}<br>L = %{y:.3f}<extra></extra>" };
        out.set("L(" + big(N) + ") = " + F.fmt(L(N), 3) + "   →   L(" + big(N10) + ") = " + F.fmt(L(N10), 3) +
          "   ratio = " + F.fmt(L(N10) / L(N), 3) + " = 10^(−0.076), the same at every N");
        return Promise.all([
          F.plot(left, [curve, pts], {
            xaxis: { title: { text: "parameters N (linear axis)" }, range: [0, 1.05e10], exponentformat: "SI" },
            yaxis: { title: { text: "test loss (nats/token)" }, range: [1.8, 6.5] },
            annotations: [{ x: 0.5, y: 1, xref: "paper", yref: "paper", text: "linear axes: a curve that flattens", showarrow: false, yanchor: "bottom", font: { size: 12, color: t.muted } }],
            margin: { l: 52, r: 12, t: 26, b: 46 }
          }),
          F.plot(right, [curve, pts], {
            xaxis: { type: "log", title: { text: "parameters N (log axis)" }, range: [3, 10], dtick: 1, exponentformat: "SI" },
            yaxis: { type: "log", title: { text: "test loss (log axis)" }, range: [Math.log10(1.8), Math.log10(6.5)] },
            annotations: [{ x: 0.5, y: 1, xref: "paper", yref: "paper", text: "log–log axes: a straight line, slope −0.076", showarrow: false, yanchor: "bottom", font: { size: 12, color: t.muted } }],
            margin: { l: 52, r: 12, t: 26, b: 46 }
          })
        ]);
      }
      var c = F.controls();
      F.slider(c, "model size N", { min: 3, max: 9, step: 0.1, value: lN, format: function (v) { return big(Math.pow(10, v)); } }, function (v) { lN = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  var FITS = {
    repl: { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658, name: "compute-optimal (replication fit, Besiroglu et al. 2024)" },
    hoff: { E: 1.69, A: 406.4, B: 410.7, a: 0.34, b: 0.28, name: "Hoffmann et al.'s published fit" }
  };
  function chinOpt(f, C) {
    var G = Math.pow(f.a * f.A / (f.b * f.B), 1 / (f.a + f.b));
    var N = G * Math.pow(C / 6, f.b / (f.a + f.b));
    return { N: N, D: C / (6 * N) };
  }

  Figs.define("c17-frontier", {
    title: "Compute-optimal size vs what labs actually trained",
    libs: ["plotly"],
    hint: "The solid line is the compute-optimal model size for each budget (Theorem 17.1, replication fit); the dashed line uses the published Chinchilla constants. Points above the line are too big for their data (undertrained); points below are deliberately overtrained. Compute is the 6ND estimate from published sizes.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(400);
      var MODELS = [
        ["GPT-3", 175e9, 300e9, "top left"], ["Gopher", 280e9, 300e9, "top right"],
        ["Chinchilla", 70e9, 1.4e12, "bottom right"], ["Llama 2 70B", 70e9, 2e12, "top right"],
        ["Llama 3 8B", 8e9, 15e12, "bottom right"], ["Llama 3 70B", 70e9, 15e12, "bottom right"],
        ["Llama 3 405B", 405e9, 15.6e12, "top left"]
      ];
      var mode = "N";
      function yv(N, D) { return mode === "N" ? N : D / N; }
      function draw() {
        var Cs = [];
        for (var i = 0; i <= 60; i++) Cs.push(Math.pow(10, 20 + 6.5 * i / 60));
        var lines = ["repl", "hoff"].map(function (k) {
          var f = FITS[k];
          return { x: Cs, y: Cs.map(function (C) { var o = chinOpt(f, C); return yv(o.N, o.D); }), mode: "lines", name: f.name,
            line: { color: k === "repl" ? t.c.green : t.muted, width: k === "repl" ? 3 : 1.5, dash: k === "repl" ? "solid" : "dash" },
            hovertemplate: "C = %{x:.2e}<br>%{y:.3s}<extra>" + (k === "repl" ? "replication fit" : "published fit") + "</extra>" };
        });
        var pts = {
          x: MODELS.map(function (m) { return 6 * m[1] * m[2]; }), y: MODELS.map(function (m) { return yv(m[1], m[2]); }),
          text: MODELS.map(function (m) { return m[0]; }), textposition: MODELS.map(function (m) { return m[3]; }),
          customdata: MODELS.map(function (m) { var o = chinOpt(FITS.repl, 6 * m[1] * m[2]); return [big(m[1]), big(m[2]), trimNum(m[2] / m[1], 0), big(o.N)]; }),
          mode: "markers+text", marker: { size: 11, color: t.c.blue }, textfont: { size: 11.5, color: t.fg }, name: "published models",
          hovertemplate: "%{text}: %{customdata[0]} params, %{customdata[1]} tokens (%{customdata[2]} per param)<br>compute-optimal size at this budget: %{customdata[3]}<extra></extra>"
        };
        var rows = MODELS.map(function (m) { var o = chinOpt(FITS.repl, 6 * m[1] * m[2]); return m[0] + " " + trimNum(m[1] / o.N, 1) + "×"; });
        out.set("Actual size ÷ compute-optimal size (replication fit):  " + rows.join(" · "));
        return F.plot(stage, lines.concat([pts]), {
          xaxis: { type: "log", title: { text: "training compute C (FLOPs)" }, range: [22.8, 26.2], dtick: 1 },
          yaxis: mode === "N" ? { type: "log", title: { text: "parameters N" }, range: [9.5, 12.3], dtick: 1, exponentformat: "SI" }
            : { type: "log", title: { text: "training tokens per parameter" }, range: [-0.3, 3.8], dtick: 1 },
          showlegend: true, legend: { x: 0.01, y: 0.99, font: { size: 11 } },
          margin: { l: 58, r: 16, t: 14, b: 46 }
        });
      }
      var c = F.controls();
      F.select(c, "y-axis", [["N", "parameters"], ["r", "tokens per parameter"]], "N", function (v) { mode = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c17-repeat", {
    title: "How much is repeated data worth?",
    libs: ["plotly"],
    hint: "Effective data from Muennighoff et al. (2023): D′ = U + U·R*·(1 − e^(−R/R*)) with R* ≈ 15.4, where R = epochs − 1. The dashed line is what you'd get if every epoch were fresh data.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(320);
      var Rs = 15.4, ep = 4;
      function eff(e) { var R = e - 1; return 1 + Rs * (1 - Math.exp(-R / Rs)); }
      var xs = F.linspace(1, 60, 237);
      function draw() {
        var v = eff(ep);
        out.set(ep + " epoch" + (ep > 1 ? "s" : "") + " over the same data are worth " + F.fmt(v, 2) + " epochs of fresh data (" +
          F.fmt(100 * v / ep, 0) + "% efficiency). The ceiling is 1 + R* = 16.4, however long you train.");
        return F.plot(stage, [
          { x: xs, y: xs, mode: "lines", line: { color: t.muted, dash: "dash", width: 1.5 }, name: "every epoch fresh", hoverinfo: "skip" },
          { x: xs, y: xs.map(eff), mode: "lines", line: { color: t.c.blue, width: 3 }, name: "repeated data",
            hovertemplate: "%{x:.0f} epochs → worth %{y:.2f} fresh epochs<extra></extra>" },
          { x: [1, 60], y: [1 + Rs, 1 + Rs], mode: "lines", line: { color: t.c.red, dash: "dot", width: 1.2 }, hoverinfo: "skip", showlegend: false },
          { x: [ep], y: [v], mode: "markers", marker: { size: 13, color: t.c.orange, line: { color: t.bg, width: 2 } }, hoverinfo: "skip", showlegend: false }
        ], {
          xaxis: { title: { text: "epochs over the same unique data" }, range: [0, 61] },
          yaxis: { title: { text: "worth this many epochs of fresh data" }, range: [0, 26] },
          showlegend: true, legend: { x: 0.01, y: 0.99 },
          annotations: [{ x: 60, y: 1 + Rs, text: "ceiling 16.4", showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: t.c.red } }]
        });
      }
      var c = F.controls();
      F.slider(c, "epochs", { min: 1, max: 60, step: 1, value: ep, format: function (v) { return String(v); } }, function (v) { ep = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c17-emergence", {
    title: "Smooth skill, sudden score",
    libs: ["plotly"],
    hint: "Toy model: per-token accuracy p improves smoothly with size, p(N) = 1 − 0.9·(N/10⁷)^−0.25. The exact-match score on a k-token answer is p^k. Lengthen the answer and the same smooth skill looks like a sudden jump.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(330);
      var k = 10;
      var lx = F.linspace(7, 12, 201);
      function p(l) { return 1 - 0.9 * Math.pow(Math.pow(10, l - 7), -0.25); }
      function draw() {
        var em = lx.map(function (l) { return Math.pow(p(l), k); });
        var cross = null;
        for (var i = 0; i < lx.length; i++) if (em[i] >= 0.5) { cross = lx[i]; break; }
        out.set("Answer length k = " + k + " tokens.  Exact match crosses 50% at N ≈ " + (cross == null ? "beyond 10¹²" : big(Math.pow(10, cross))) +
          ", where per-token accuracy is " + (cross == null ? "—" : F.fmt(p(cross), 3)) + ". The per-token curve never jumps.");
        return F.plot(stage, [
          { x: lx.map(function (l) { return Math.pow(10, l); }), y: lx.map(p), mode: "lines", name: "per-token accuracy p (smooth)", line: { color: t.c.blue, width: 3 },
            hovertemplate: "N = %{x:.3s}<br>p = %{y:.3f}<extra></extra>" },
          { x: lx.map(function (l) { return Math.pow(10, l); }), y: em, mode: "lines", name: "exact match on k tokens, p^k", line: { color: t.c.orange, width: 3 },
            hovertemplate: "N = %{x:.3s}<br>p^k = %{y:.3f}<extra></extra>" }
        ], {
          xaxis: { type: "log", title: { text: "model size N (toy)" }, range: [7, 12], dtick: 1, exponentformat: "SI" },
          yaxis: { title: { text: "accuracy" }, range: [0, 1.02] },
          showlegend: true, legend: { x: 0.01, y: 0.99 }
        });
      }
      var c = F.controls();
      F.slider(c, "answer length k", { min: 1, max: 40, step: 1, value: k, format: function (v) { return v + " tokens"; } }, function (v) { k = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 18 */

  Figs.define("c18-beam", {
    title: "Greedy, beam search and sampling on the same small tree",
    libs: ["d3"],
    hint: "Each edge shows the toy model's probability of the next token; each leaf shows the probability of the whole two-token continuation. Compare: greedy commits to the best first token, beam search keeps 2 candidates, sampling draws a path at random.",
    render: function (F) {
      var t = F.t;
      var W = 820, H = 370;
      var svg = ratioStage(F, W, H);
      var TREE = [
        { w: "pizza", p: 0.5, kids: [["with", 0.4], ["and", 0.3], [".", 0.3]] },
        { w: "coffee", p: 0.4, kids: [[".", 0.9], ["and", 0.05], ["with", 0.05]] },
        { w: "taxi", p: 0.1, kids: [[".", 0.6], ["to", 0.3], ["and", 0.1]] }
      ];
      var rx = 70, x1 = 330, x2 = 600, ry = 185;
      var y1 = [70, 190, 305], dy2 = 38;
      var mode = "compare", rand = F.rng(18), sampled = null;
      var g = svg.append("g");
      var cG = t.c.orange, cB = t.c.green, cS = t.c.blue;
      function leafY(i, j) { return y1[i] + (j - 1) * dy2; }
      function draw() {
        g.selectAll("*").remove();
        // which edges / nodes to highlight
        var hl = {};   // key → colour
        var beam1 = [0, 1], best = null;
        var all = [];
        TREE.forEach(function (n, i) { n.kids.forEach(function (k, j) { all.push({ i: i, j: j, p: n.p * k[1] }); }); });
        var beamCands = all.filter(function (c) { return beam1.indexOf(c.i) >= 0; }).sort(function (a, b) { return b.p - a.p; });
        var beam2 = beamCands.slice(0, 2);
        best = beam2[0];
        function mark(i, j, col) { hl["r" + i] = hl["r" + i] || col; if (j != null) hl[i + "-" + j] = col; }
        if (mode === "greedy" || mode === "compare") { mark(0, 0, cG); }
        if (mode === "beam" || mode === "compare") {
          if (mode === "beam") { beam1.forEach(function (i) { hl["r" + i] = cB; }); beam2.forEach(function (c) { hl[c.i + "-" + c.j] = cB; }); }
          else { hl["r1"] = cB; hl["1-0"] = cB; }
        }
        if (mode === "sample" && sampled) { mark(sampled.i, sampled.j, cS); }
        // root
        g.append("rect").attr("x", rx - 62).attr("y", ry - 16).attr("width", 124).attr("height", 32).attr("rx", 6)
          .attr("fill", t.panel).attr("stroke", t.faint);
        g.append("text").attr("x", rx).attr("y", ry + 5).attr("text-anchor", "middle").attr("font-size", 13).attr("font-family", t.mono).attr("fill", t.fg).text("I ordered a");
        TREE.forEach(function (n, i) {
          var c1 = hl["r" + i];
          g.append("line").attr("x1", rx + 62).attr("y1", ry).attr("x2", x1 - 46).attr("y2", y1[i])
            .attr("stroke", c1 || t.faint).attr("stroke-width", c1 ? 3.5 : 1.5);
          g.append("text").attr("x", (rx + 62 + x1 - 46) / 2).attr("y", (ry + y1[i]) / 2 - 6).attr("text-anchor", "middle")
            .attr("font-size", 12.5).attr("font-weight", 650).attr("fill", c1 || t.muted).text(F.fmt(n.p, 2));
          g.append("rect").attr("x", x1 - 46).attr("y", y1[i] - 15).attr("width", 92).attr("height", 30).attr("rx", 6)
            .attr("fill", c1 ? F.alpha(c1, 0.18) : t.panel).attr("stroke", c1 || t.faint);
          g.append("text").attr("x", x1).attr("y", y1[i] + 5).attr("text-anchor", "middle").attr("font-size", 13).attr("font-family", t.mono).attr("fill", t.fg).text(n.w);
          n.kids.forEach(function (k, j) {
            var y = leafY(i, j), c2 = hl[i + "-" + j], seq = n.p * k[1];
            g.append("line").attr("x1", x1 + 46).attr("y1", y1[i]).attr("x2", x2 - 30).attr("y2", y)
              .attr("stroke", c2 || t.faint).attr("stroke-width", c2 ? 3.5 : 1.2);
            g.append("text").attr("x", x1 + 46 + (x2 - 30 - x1 - 46) * 0.62).attr("y", y1[i] + (y - y1[i]) * 0.62 - 4).attr("text-anchor", "middle")
              .attr("font-size", 11.5).attr("fill", c2 || t.muted).text(F.fmt(k[1], 2));
            g.append("text").attr("x", x2 - 22).attr("y", y + 4.5).attr("font-size", 13).attr("font-family", t.mono).attr("fill", t.fg).text(k[0]);
            g.append("text").attr("x", x2 + 40).attr("y", y + 4.5).attr("font-size", 12.5).attr("font-family", t.mono)
              .attr("font-weight", c2 ? 700 : 400).attr("fill", c2 || t.muted).text("= " + seq.toFixed(2));
          });
        });
        g.append("text").attr("x", x2 + 40).attr("y", 18).attr("font-size", 12).attr("fill", t.muted).text("whole sequence");
        var msg = {
          compare: "Orange: greedy takes \"pizza\" (0.5, the best first token), then \"with\": 0.5 × 0.4 = 0.20.\nGreen: beam search with k = 2 also keeps \"coffee\", whose continuation is confident: 0.4 × 0.9 = 0.36, the most likely sequence.",
          greedy: "Greedy: best first token \"pizza\" (0.5), then the best follower \"with\" (0.4): sequence probability 0.20. It never looks at \"coffee\".",
          beam: "Beam (k = 2): step 1 keeps \"pizza\" and \"coffee\". Step 2 scores all 6 extensions and keeps the top 2: \"coffee .\" = 0.36 and \"pizza with\" = 0.20. The best is \"coffee .\".",
          sample: sampled ? "Sampled \"" + TREE[sampled.i].w + " " + TREE[sampled.i].kids[sampled.j][0] + "\" (probability " + F.fmt(sampled.p, 3) + "). Every path can come out; likely ones come out more often." : ""
        };
        out.set(msg[mode]);
      }
      function sampleOnce() {
        var u = rand(), i = 0, acc = 0;
        for (i = 0; i < 2; i++) { acc += TREE[i].p; if (u < acc) break; }
        var v = rand(), j = 0, acc2 = 0, kids = TREE[i].kids;
        for (j = 0; j < 2; j++) { acc2 += kids[j][1]; if (v < acc2) break; }
        sampled = { i: i, j: j, p: TREE[i].p * kids[j][1] };
      }
      var c = F.controls();
      F.button(c, "Greedy", function () { mode = "greedy"; draw(); });
      F.button(c, "Beam (k = 2)", function () { mode = "beam"; draw(); });
      F.button(c, "Compare both", function () { mode = "compare"; draw(); });
      var sb = F.button(c, "Sample a path ▸", function () { mode = "sample"; sampleOnce(); draw(); }); sb.className = "primary";
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c18-typical", {
    title: "The most likely sequence vs the typical ones",
    libs: ["plotly"],
    hint: "Flip a coin that lands heads 70% of the time, n times. Line: the probability of ONE particular sequence with k heads (highest for all heads). Bars: the total probability of ALL sequences with k heads. Raise n: the mode drifts ever further from where the probability actually is. (Log scale.)",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(360);
      var p = 0.7, n = 50;
      function lfact(m) { var s = 0; for (var i = 2; i <= m; i++) s += Math.log(i); return s; }
      function draw() {
        var ks = [], one = [], tot = [];
        var lf = [];
        for (var i = 0; i <= n; i++) lf.push(lfact(i));
        for (var k = 0; k <= n; k++) {
          var l1 = k * Math.log(p) + (n - k) * Math.log(1 - p);
          ks.push(k); one.push(Math.exp(l1)); tot.push(Math.exp(l1 + lf[n] - lf[k] - lf[n - k]));
        }
        var H = -(p * Math.log(p) + (1 - p) * Math.log(1 - p));
        var kt = Math.round(p * n), typ = Math.exp(-n * H);
        var ymin = Math.floor(Math.log10(Math.min(typ, one[Math.max(0, Math.round(0.45 * n))])) - 1);
        var band = 0;
        for (var k2 = Math.ceil(0.6 * n); k2 <= Math.floor(0.8 * n); k2++) band += tot[k2];
        out.set("n = " + n + ":  P(all heads, the single most likely sequence) = " + sci(one[n], 2) +
          "\none particular sequence with " + kt + " heads: " + sci(one[kt], 2) + "  (≈ e^(−nH) = " + sci(typ, 2) + ")" +
          "\nbut P(a sample has 60–80% heads) = " + F.fmt(band, 3) + "  vs  P(all heads) = " + sci(tot[n], 2));
        return F.plot(stage, [
          { type: "bar", x: ks, y: tot, name: "all sequences with k heads (total)", marker: { color: F.alpha(t.c.blue, 0.75) },
            hovertemplate: "k = %{x}: total %{y:.3g}<extra></extra>" },
          { x: ks, y: one, mode: "lines+markers", name: "one particular sequence with k heads", line: { color: t.c.orange, width: 2.5 }, marker: { size: n > 60 ? 3 : 6 },
            hovertemplate: "k = %{x}: one sequence %{y:.3g}<extra></extra>" }
        ], {
          xaxis: { title: { text: "number of heads k in n flips" }, range: [Math.max(-0.5, 0.4 * n - 0.5), n + 0.5] },
          yaxis: { type: "log", title: { text: "probability (log scale)" }, range: [ymin, 0.2], exponentformat: "power" },
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" }, bargap: 0.15, margin: { l: 56, r: 16, t: 34, b: 46 },
          annotations: [
            { x: n, y: Math.log10(one[n]), text: "the mode:<br>all heads", showarrow: true, arrowhead: 2, ax: -50, ay: -36, font: { size: 11.5, color: t.c.orange }, arrowcolor: t.c.orange },
            { x: kt, y: Math.log10(tot[kt]), text: "where the<br>probability is", showarrow: true, arrowhead: 2, ax: -70, ay: -26, font: { size: 11.5, color: t.c.blue }, arrowcolor: t.c.blue }
          ]
        });
      }
      var c = F.controls();
      F.slider(c, "flips n", { min: 10, max: 200, step: 10, value: n, format: function (v) { return String(v); } }, function (v) { n = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c18-truncation", {
    title: "Top-k, top-p and min-p on a confident and an open-ended context",
    libs: ["plotly"],
    hint: "Blue bars are kept, grey bars are cut (then the kept ones are renormalized). Start with top-k: the same k keeps wrong answers on the left and cuts good options on the right. Then try top-p and min-p, which adapt. The 12 most likely tokens are shown; probabilities are toy numbers.",
    render: function (F) {
      var t = F.t;
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "300px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "300px";
      var CTX = [
        { name: "“The capital of France is”", tok: ["Paris", "the", "a", "located", "Lyon", "Berlin", "London", "France", "Rome", "big", "not", "cheese"],
          p: [0.86, 0.04, 0.03, 0.02, 0.015, 0.01, 0.008, 0.006, 0.005, 0.003, 0.002, 0.001] },
        { name: "“My favorite food is”", tok: ["pizza", "sushi", "pasta", "choc…", "ice", "tacos", "steak", "curry", "ramen", "burgers", "cheese", "anything"],
          p: [0.14, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05] }
      ];
      var method = "k", val = { k: 5, p: 0.9, m: 0.1 };
      function keep(ps) {
        if (method === "k") return ps.map(function (v, i) { return i < val.k; });
        if (method === "p") { var cum = 0; return ps.map(function (v) { var before = cum; cum += v; return before < val.p - 1e-12; }); }
        var mx = Math.max.apply(null, ps); return ps.map(function (v) { return v >= val.m * mx - 1e-12; });
      }
      function panel(div, ctx) {
        var kp = keep(ctx.p);
        var mass = ctx.p.reduce(function (s, v, i) { return s + (kp[i] ? v : 0); }, 0);
        return {
          info: kp.filter(Boolean).length + " kept, holding " + F.fmt(100 * mass, 0) + "% of the mass",
          plot: F.plot(div, [{ type: "bar", x: ctx.tok, y: ctx.p,
            marker: { color: kp.map(function (k) { return k ? t.c.blue : F.alpha(t.c.gray, 0.3); }) },
            hovertemplate: "%{x}: %{y:.3f}<extra></extra>" }], {
            xaxis: { tickangle: -40, tickfont: { size: 11 } }, yaxis: { title: { text: "probability" }, range: [0, ctx.p[0] * 1.12] },
            annotations: [{ x: 0.5, y: 1, xref: "paper", yref: "paper", text: ctx.name + ": " + kp.filter(Boolean).length + " kept", showarrow: false, yanchor: "bottom", font: { size: 12.5, color: t.fg } }],
            margin: { l: 50, r: 10, t: 28, b: 62 }
          })
        };
      }
      function draw() {
        var a = panel(left, CTX[0]), b = panel(right, CTX[1]);
        var rule = method === "k" ? "top-k, k = " + val.k + ": always exactly " + val.k + " tokens"
          : method === "p" ? "top-p, p = " + val.p.toFixed(2) + ": the fewest top tokens whose total reaches p"
          : "min-p, p_min = " + val.m.toFixed(2) + ": tokens with at least p_min × (top probability)";
        out.set(rule + "\nconfident context: " + a.info + "     open-ended context: " + b.info);
        return Promise.all([a.plot, b.plot]);
      }
      var c = F.controls();
      var sl;
      F.select(c, "method", [["k", "top-k"], ["p", "top-p (nucleus)"], ["m", "min-p"]], "k", function (v) {
        method = v;
        var o = v === "k" ? { min: 1, max: 12, step: 1, label: "k" } : v === "p" ? { min: 0.05, max: 1, step: 0.01, label: "p" } : { min: 0.01, max: 1, step: 0.01, label: "p_min" };
        sl.input.min = o.min; sl.input.max = o.max; sl.input.step = o.step; setLabel(sl, o.label); sl.set(val[v]);
        draw();
      });
      sl = F.slider(c, "k", { min: 1, max: 12, step: 1, value: 5, format: function (v) { return method === "k" ? String(v) : v.toFixed(2); } },
        function (v) { val[method] = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 19 */

  /* Llama 3 8B in bf16 with the text's round numbers (§19.1): 8×10⁹ parameters, 16 GB of weights.
     KV cache: 2 × 32 layers × 8 KV heads × 128 × 2 bytes = 128 KB per token (Exercise 19.2). */
  var LL8 = { params: 8e9, wbytes: 16e9, kvTok: 2 * 32 * 8 * 128 * 2 };
  function themeAxis(sel, t) {
    sel.selectAll("text").attr("fill", t.muted).attr("font-size", 11);
    sel.selectAll("line,path").attr("stroke", t.faint);
  }
  function supNum(n) { return String(n).split("").map(function (ch) { return SUP[ch] || ch; }).join(""); }

  Figs.define("c19-prefill-decode", {
    title: "One request to Llama 3 8B: a quick prefill, then hundreds of slow decode steps",
    libs: ["d3"],
    hint: "Estimates for one H100 under the worked example's assumptions: prefill does 2 FLOPs per parameter per prompt token at 50% of the 989 TFLOP/s peak; each decode step reads the 16 GB of bf16 weights plus the KV cache so far (128 KB per token) at 3.35 TB/s. Change the lengths, then tick “compare” to see what recomputing everything at every step would cost (no KV cache, §19.2).",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var stage = F.stage(160, "fig-ratio");
      stage.style.height = "auto";
      var narrow = stage.clientWidth > 0 && stage.clientWidth < 600;   // phones: a narrower drawing, so text stays legible
      var W = narrow ? 420 : 820;
      var svg = F.svg(stage, W, 260);
      var g = svg.append("g");
      var PROMPTS = [100, 250, 500, 1000, 2000, 4000, 8000], ANSWERS = [10, 50, 100, 200, 500, 1000, 2000];
      var iP = 3, iA = 4, cmp = false;
      var mfu = 0.5, peak = H100.flops, bw = H100.bw;
      var onCol = t.dark ? "#11141b" : "#fff";
      var X0 = narrow ? 92 : 128, X1 = W - (narrow ? 8 : 14), laneH = 28;
      function dur(sec) { return sec < 1 ? trimNum(sec * 1000, 1) + " ms" : trimNum(sec, 2) + " s"; }
      function prefill(Tp) { return Math.max(2 * LL8.params * Tp / (mfu * peak), LL8.wbytes / bw); }
      // The prefill pass yields token 1; each later token takes one step over a context of Tp + k tokens.
      function timeline(Tp, n, cached) {
        var pre = prefill(Tp), steps = [], now = pre;
        for (var k = 1; k < n; k++) {
          var ctx = Tp + k;
          var d = cached ? (LL8.wbytes + LL8.kvTok * ctx) / bw : Math.max(2 * LL8.params * ctx / (mfu * peak), LL8.wbytes / bw);
          steps.push([now, now + d]); now += d;
        }
        return { pre: pre, steps: steps, end: now };
      }
      function tickFmt(max) {
        return function (v) { return v === 0 ? "0" : max >= 1 ? trimNum(v, 2) + " s" : trimNum(v * 1000, 0) + " ms"; };
      }
      function bar(x0, x1, y, col, a) {
        g.append("rect").attr("x", x0).attr("y", y).attr("width", Math.max(1.5, x1 - x0)).attr("height", laneH).attr("rx", 3)
          .attr("fill", F.alpha(col, a));
      }
      function txt(x, y, s, o) {
        o = o || {};
        return g.append("text").attr("x", x).attr("y", y).attr("text-anchor", o.anchor || "start").attr("font-size", o.size || 12)
          .attr("font-weight", o.bold ? 650 : 400).attr("fill", o.color || t.fg).text(s);
      }
      function axis(scale, y, max) {
        g.append("g").attr("transform", "translate(0," + y + ")")
          .call(d3.axisBottom(scale).ticks(narrow ? 4 : 7).tickSizeOuter(0).tickFormat(tickFmt(max))).call(function (s) { themeAxis(s, t); });
      }
      function draw() {
        g.selectAll("*").remove();
        var Tp = PROMPTS[iP], n = ANSWERS[iA];
        var A = timeline(Tp, n, true);
        var lanes = [{ name: "with KV cache", tl: A, col: t.c.blue }];
        if (cmp) lanes.push({ name: "no KV cache", tl: timeline(Tp, n, false), col: t.c.orange });
        var stepA = A.steps.length ? (A.steps[0][1] - A.steps[0][0]) : 0;
        var Z = Math.min(A.pre + 12.5 * stepA, A.end);
        if (Z <= A.pre) Z = A.pre * 1.25;

        /* ---- 1. the whole request, to scale */
        var tmax = d3.max(lanes, function (L) { return L.tl.end; });
        var xs = d3.scaleLinear().domain([0, tmax]).range([X0, X1]);
        txt(8, 18, "The whole request, to scale", { size: 13, bold: true });
        var y = 46, top1 = y;
        lanes.forEach(function (L) {
          var tl = L.tl;
          txt(4, y + laneH / 2 + 4, narrow ? L.name.replace("with ", "") : L.name, { size: narrow ? 11.5 : 12.5 });
          bar(xs(0), xs(tl.pre), y, t.c.green, 0.9);
          var px = (xs(tl.end) - xs(tl.pre)) / Math.max(1, tl.steps.length), solid = px < 12;
          if (!solid) tl.steps.forEach(function (s) { bar(xs(s[0]) + 0.6, xs(s[1]) - 0.6, y, L.col, 0.85); });
          else if (tl.steps.length) bar(xs(tl.pre), xs(tl.end), y, L.col, 0.85);
          txt(xs(0), y - 8, "▾ prefill " + dur(tl.pre), { size: 11.5, color: t.c.green, bold: true });
          var dw = xs(tl.end) - xs(tl.pre), steps = "";
          if (tl.steps.length) {
            var first = tl.steps[0][1] - tl.steps[0][0], last = tl.steps[tl.steps.length - 1][1] - tl.steps[tl.steps.length - 1][0];
            var grow = last / first > 1.15;
            var each = grow ? dur(first) + " → " + dur(last) + (narrow ? " each" : " each, growing") : "≈ " + dur(first) + " each";
            steps = tl.steps.length.toLocaleString("en-US") + (narrow ? " steps, " : " decode steps, ") + each;
          }
          var inside = steps && solid && dw > 290;
          if (inside) txt((xs(tl.pre) + xs(tl.end)) / 2, y + laneH / 2 + 4, steps, { anchor: "middle", color: onCol, bold: true });
          var done = (steps && !inside && solid ? "" : steps && !inside ? steps + " · " : "") + "done at " + dur(tl.end);
          if (X1 - xs(tl.end) > 110) txt(xs(tl.end) + 6, y + laneH / 2 + 4, "done at " + dur(tl.end), { size: 12 });
          else txt(xs(tl.end), y - 8, done, { size: 11.5, anchor: "end" });
          y += laneH + 26;
        });
        var bot1 = y - 26;
        axis(xs, bot1 + 6, tmax);
        // the zoomed window, marked on the full timeline
        g.append("rect").attr("x", xs(0) - 2).attr("y", top1 - 3).attr("width", Math.max(4, xs(Z) - xs(0) + 4)).attr("height", bot1 - top1 + 6)
          .attr("fill", "none").attr("stroke", t.fg).attr("stroke-width", 1.2).attr("stroke-dasharray", "3 2");

        /* ---- 2. zoom on the first Z seconds */
        y = bot1 + 62;
        txt(8, y, "Zoom: the first " + dur(Z), { size: 13, bold: true });
        txt(X1, y, narrow ? "1 block = 1 step = 1 token" : "one blue block = one decode step = one new token", { size: 11.5, anchor: "end", color: t.muted });
        g.append("path").attr("d", "M" + (xs(0) - 2) + "," + (bot1 + 3) + " L" + X0 + "," + (y + 12) + " M" + (xs(Z) + 2) + "," + (bot1 + 3) + " L" + X1 + "," + (y + 12))
          .attr("stroke", t.faint).attr("stroke-dasharray", "3 3").attr("fill", "none");
        var xz = d3.scaleLinear().domain([0, Z]).range([X0, X1]);
        y += 30;
        lanes.forEach(function (L, li) {
          var tl = L.tl, pw = xz(Math.min(tl.pre, Z)) - xz(0);
          txt(4, y + laneH / 2 + 4, narrow ? L.name.replace("with ", "") : L.name, { size: narrow ? 11.5 : 12.5 });
          bar(xz(0), xz(Math.min(tl.pre, Z)), y, t.c.green, 0.9);
          var plab = pw > 300 ? "prefill: all " + Tp.toLocaleString("en-US") + " prompt tokens in one pass" : pw > 64 ? "prefill" : "";
          if (plab) txt(xz(0) + pw / 2, y + laneH / 2 + 4, plab, { anchor: "middle", color: onCol, bold: true });
          tl.steps.forEach(function (s, k) {
            if (s[0] >= Z) return;
            var a = xz(s[0]) + 1, b = xz(Math.min(s[1], Z)) - 1;
            bar(a, b, y, L.col, 0.85);
            var w = b - a, lab = w > 230 ? "token " + (k + 2) + ": a full pass over " + (Tp + k + 1).toLocaleString("en-US") + " tokens" : w > 60 ? "token " + (k + 2) : w > 16 ? String(k + 2) : "";
            if (lab) txt((a + b) / 2, y + laneH / 2 + 4, lab, { anchor: "middle", color: onCol, size: w > 60 ? 12 : 11, bold: true });
          });
          if (li === 0) {
            txt(xz(Math.min(tl.pre, Z)), y - 7, "▾ token 1", { size: 11.5, anchor: pw > 80 ? "end" : "start", color: t.c.green, bold: true });
            // brackets: TTFT under the prefill, TPOT under one decode step
            var yb = y + laneH + 7;
            var brk = function (x0, x1, label, col) {
              g.append("path").attr("d", "M" + x0 + "," + (yb - 4) + " L" + x0 + "," + yb + " L" + x1 + "," + yb + " L" + x1 + "," + (yb - 4))
                .attr("stroke", col).attr("stroke-width", 1.4).attr("fill", "none");
              txt((x0 + x1) / 2, yb + 15, label, { anchor: "middle", size: 12, color: col, bold: true });
            };
            var cT = (xz(0) + xz(Math.min(tl.pre, Z))) / 2;
            brk(xz(0) + 1, xz(Math.min(tl.pre, Z)) - 1, "TTFT ≈ " + dur(tl.pre), t.c.green);
            var j = -1;
            tl.steps.forEach(function (s, k) { if (j < 0 && s[1] <= Z && (xz(s[0]) + xz(s[1])) / 2 - cT >= 120) j = k; });
            if (j < 0) j = 0;
            if (tl.steps.length) brk(xz(tl.steps[j][0]) + 1, xz(Math.min(tl.steps[j][1], Z)) - 1, "TPOT ≈ " + dur(tl.steps[j][1] - tl.steps[j][0]), t.c.blue);
            y += laneH + 50;
          } else y += laneH + 22;
        });
        var bot2 = y - (lanes.length > 1 ? 22 : 50);
        axis(xz, (lanes.length > 1 ? bot2 + 6 : bot2 + 34), Z);
        var H = (lanes.length > 1 ? bot2 + 6 : bot2 + 34) + 26;
        svg.attr("viewBox", "0 0 " + W + " " + H);
        stage.style.aspectRatio = W + " / " + H;

        /* ---- readout */
        var flops = 2 * LL8.params * Tp, memBound = flops / (mfu * peak) < LL8.wbytes / bw;
        var dec = A.end - A.pre, avg = A.steps.length ? dec / A.steps.length : 0;
        var kvMax = LL8.kvTok * (Tp + n - 1);
        var lines = [
          "TTFT ≈ " + dur(A.pre) + ": the prefill does 2 × 8×10⁹ × " + Tp.toLocaleString("en-US") + " = " + sci(flops, 1) + " FLOPs" +
            (memBound ? ", too few to keep the GPU busy: even prefill waits on reading the 16 GB of weights (memory-bound)" : " (compute-bound)"),
          "TPOT ≈ " + dur(avg) + ": each decode step reads 16 GB of weights + up to " + gb(kvMax) + " of KV cache (memory-bound)",
          "total ≈ " + dur(A.end) + ", " + Math.round(100 * dec / A.end) + "% of it decoding"
        ];
        if (cmp) {
          var B = lanes[1].tl;
          lines.push("no KV cache: every step re-runs the model over the whole text (" + dur(B.steps[0][1] - B.steps[0][0]) + " → " +
            dur(B.steps[B.steps.length - 1][1] - B.steps[B.steps.length - 1][0]) + " per step): " + dur(B.end) + ", " + trimNum(B.end / A.end, 1) + "× slower");
        }
        out.set(lines.join("\n"));
      }
      var c = F.controls();
      F.slider(c, "prompt", { min: 0, max: PROMPTS.length - 1, step: 1, value: iP, format: function (v) { return PROMPTS[v].toLocaleString("en-US") + " tokens"; } }, function (v) { iP = v; draw(); });
      F.slider(c, "answer", { min: 0, max: ANSWERS.length - 1, step: 1, value: iA, format: function (v) { return ANSWERS[v].toLocaleString("en-US") + " tokens"; } }, function (v) { iA = v; draw(); });
      F.toggle(c, "compare: no KV cache", false, function (on) { cmp = on; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c19-kv-growth", {
    title: "KV-cache memory grows with every token: MHA vs GQA vs MQA",
    libs: ["plotly"],
    hint: "The Llama 3 70B architecture (80 layers, 64 query heads of size 128; Llama 3 paper, Table 3), given 64, 8 (the real model) or 1 KV heads. Each line is Proposition 19.1; the dashed line is one 80 GB H100. Sizes use binary units, as in the text (1 GB = 2³⁰ bytes). Raise the batch or switch the cache to fp8.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(360);
      var lT = 17, lB = 0, kvb = 2, TMAX = 131072, GiB = Math.pow(2, 30);
      var KINDS = [
        { name: "MHA, 64 KV heads", h: 64, c: t.c.red },
        { name: "GQA, 8 KV heads (Llama 3 70B)", h: 8, c: t.c.blue },
        { name: "MQA, 1 KV head", h: 1, c: t.c.green }
      ];
      function perTok(h) { return 2 * 80 * h * 128 * kvb; }
      function bin(b) {
        if (b >= Math.pow(2, 40)) return trimNum(b / Math.pow(2, 40), 2) + " TB";
        if (b >= GiB) return trimNum(b / GiB, 1) + " GB";
        if (b >= Math.pow(2, 20)) return trimNum(b / Math.pow(2, 20), 1) + " MB";
        return trimNum(b / 1024, 0) + " KB";
      }
      var xs = F.linspace(0, TMAX, 65);
      var TV = [0, 32768, 65536, 98304, 131072];
      function draw() {
        var T = Math.pow(2, lT), B = Math.pow(2, lB);
        var traces = KINDS.map(function (k) {
          return { x: xs, y: xs.map(function (x) { return perTok(k.h) * x * B / GiB; }), mode: "lines", line: { color: k.c, width: 3 },
            name: k.name + ": " + bin(perTok(k.h) * T * B),
            hovertemplate: k.name + "<br>%{x:,} tokens → %{y:,.1f} GB<extra></extra>" };
        });
        traces.push({ x: [T, T, T], y: KINDS.map(function (k) { return perTok(k.h) * T * B / GiB; }), mode: "markers", showlegend: false,
          marker: { size: 12, color: KINDS.map(function (k) { return k.c; }), line: { color: t.bg, width: 2 } }, hoverinfo: "skip" });
        var ymax = perTok(64) * TMAX * B / GiB * 1.06;
        out.set("per token: " + KINDS.map(function (k) { return k.name.split(",")[0] + " " + bin(perTok(k.h)); }).join(" · ") +
          "   (= 2 × 80 layers × H_kv × 128 × " + kvb + " bytes)" +
          "\nat T = " + (T / 1024) + "K tokens, batch " + B + ": " + KINDS.map(function (k) { return k.name.split(",")[0] + " " + bin(perTok(k.h) * T * B); }).join(" · ") +
          "   (one H100 has 80 GB in total)");
        return F.plot(stage, traces, {
          xaxis: { title: { text: "context length T (tokens)" }, range: [0, TMAX * 1.02], tickvals: TV, ticktext: TV.map(function (v) { return v ? (v / 1024) + "K" : "0"; }) },
          yaxis: { title: { text: "KV cache (GB)" }, range: [0, ymax], rangemode: "tozero" },
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 11.5 } },
          shapes: [
            { type: "line", xref: "paper", x0: 0, x1: 1, y0: 80, y1: 80, line: { color: t.c.purple, width: 1.5, dash: "dash" } },
            { type: "line", x0: T, x1: T, y0: 0, y1: ymax, line: { color: t.muted, width: 1, dash: "dot" } }
          ],
          annotations: [{ xref: "paper", x: 1, xanchor: "right", y: 80, yanchor: "bottom", text: "80 GB: one H100", showarrow: false, font: { size: 11.5, color: t.c.purple } }],
          margin: { l: 60, r: 16, t: 34, b: 48 }
        });
      }
      var c = F.controls();
      F.slider(c, "context T", { min: 10, max: 17, step: 1, value: lT, format: function (v) { return (Math.pow(2, v) / 1024) + "K"; } }, function (v) { lT = v; draw(); });
      F.slider(c, "batch", { min: 0, max: 6, step: 1, value: lB, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { lB = v; draw(); });
      F.select(c, "cache in", [["2", "bf16 (2 bytes)"], ["1", "fp8 (1 byte)"]], "2", function (v) { kvb = parseFloat(v); draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* 32 toy weights: one row of a matrix (normal, σ = 0.4, rounded to 2 decimals). */
  var QW = [-0.57, -0.37, 0.16, -0.21, 0.21, 0.32, -0.58, 0.41, -0.24, 0.84, 0.29, -0.22, 0.08, 0.09, 0.13, 0.56,
    0.21, 0.66, 0.25, -0.07, -0.61, -0.62, 0.08, 0.28, 0.58, -0.25, 0.03, -0.33, -0.17, -0.91, 0.3, -0.29];
  function absmaxQuant(w, bits, group) {
    var qmax = Math.pow(2, bits - 1) - 1, deq = [], q = [], scales = [];
    for (var g0 = 0; g0 < w.length; g0 += group) {
      var blk = w.slice(g0, g0 + group);
      var s = Math.max.apply(null, blk.map(Math.abs)) / qmax;
      scales.push(s);
      blk.forEach(function (v) { var k = Math.max(-qmax, Math.min(qmax, Math.round(v / s))); q.push(k); deq.push(k * s); });
    }
    return { deq: deq, q: q, scales: scales, qmax: qmax };
  }

  Figs.define("c19-quant", {
    title: "One outlier stretches the scale for every weight that shares it",
    libs: ["plotly"],
    hint: "32 toy weights (one row of a matrix), quantized with symmetric absmax. Blue dots: the weights; orange dashes: what comes back after quantizing; faint lines: the levels the scale allows. With one scale for the row, the outlier (6.0, off the top) makes the step so coarse that most weights round to 0. Switch to groups of 8 (real formats use 64–128): only the outlier's own group suffers.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(360);
      var bits = 4, group = 32, outlier = true, OI = 13, OV = 6, YR = 1.22;
      function stats(w, r, skip) {
        var err = 0, zeros = 0, lv = {}, n = 0;
        w.forEach(function (v, i) {
          if (i === skip) return;
          n++; err += Math.abs(r.deq[i] - v);
          if (r.q[i] === 0) zeros++;
          lv[r.q[i]] = 1;
        });
        return { err: err / n, zeros: zeros, n: n, levels: Object.keys(lv).length };
      }
      function draw() {
        var w = QW.slice();
        if (outlier) w[OI] = OV;
        var r = absmaxQuant(w, bits, group), r0 = absmaxQuant(QW, bits, group);
        var skip = outlier ? OI : -1;
        var st = stats(w, r, skip), st0 = stats(QW, r0, skip);
        var idx = w.map(function (v, i) { return i; });
        var shapes = [], ann = [];
        r.scales.forEach(function (s, gi) {
          var xa = gi * group - 0.5, xb = xa + group;
          if (s >= 0.028) {
            for (var k = -r.qmax; k <= r.qmax; k++) {
              if (Math.abs(k * s) <= YR) shapes.push({ type: "line", x0: xa + 0.1, x1: xb - 0.1, y0: k * s, y1: k * s, layer: "below",
                line: { color: k === 0 ? t.axis : t.faint, width: k === 0 ? 1.2 : 1 } });
            }
          }
          if (gi > 0) shapes.push({ type: "line", x0: xa, x1: xa, y0: -YR, y1: YR, line: { color: t.muted, width: 1, dash: "dot" } });
          var big = outlier && Math.floor(OI / group) === gi;
          ann.push({ x: (xa + xb) / 2, y: YR, yanchor: "bottom", yshift: 4, showarrow: false, text: (group < 32 ? "group " + (gi + 1) + ": " : "one scale for the row: ") + "s = " + F.fmt(s, 3),
            font: { size: 11.5, color: big ? t.c.red : t.muted } });
        });
        var ex = [], ey = [];
        idx.forEach(function (i) { if (i === skip) return; ex.push(i, i, null); ey.push(w[i], r.deq[i], null); });
        var traces = [
          { x: ex, y: ey, mode: "lines", line: { color: F.alpha(t.c.red, 0.75), width: 2 }, name: "rounding error", hoverinfo: "skip" },
          { x: idx.filter(function (i) { return i !== skip; }), y: idx.filter(function (i) { return i !== skip; }).map(function (i) { return w[i]; }),
            mode: "markers", name: "original weight", marker: { size: 8, color: t.c.blue }, hovertemplate: "w = %{y:.2f}<extra></extra>" },
          { x: idx.filter(function (i) { return i !== skip; }), y: idx.filter(function (i) { return i !== skip; }).map(function (i) { return r.deq[i]; }),
            mode: "markers", name: "after quantizing", marker: { symbol: "line-ew", size: 15, color: t.c.orange, line: { color: t.c.orange, width: 3 } },
            hovertemplate: "ŵ = %{y:.3f}<extra></extra>" }
        ];
        if (outlier) traces.push({ x: [OI], y: [YR * 0.9], mode: "markers+text", showlegend: false, text: ["outlier: 6.0 ↑"], textposition: "middle left",
          marker: { symbol: "triangle-up", size: 13, color: t.c.red }, textfont: { size: 12, color: t.c.red }, hoverinfo: "skip" });
        var head = group === 32 ? "one scale for the row: s = max|w| / " + r.qmax + " = " + F.fmt(outlier ? OV : 0.91, 2) + " / " + r.qmax + " = " + F.fmt(r.scales[0], 3)
          : "4 groups of 8, one scale each: s = " + r.scales.map(function (s) { return F.fmt(s, 3); }).join(", ");
        var tail = (outlier ? "the 31 ordinary weights: " : "the 32 weights: ") + st.zeros + " round to 0" +
          (group === 32 ? ", using " + st.levels + " of the " + (2 * r.qmax + 1) + " int" + bits + " levels" : "") +
          "; mean error " + F.fmt(st.err, 3) + (outlier ? "  (" + F.fmt(st0.err, 3) + " if the outlier weren't there)" : "");
        out.set(head + "\n" + tail);
        return F.plot(stage, traces, {
          xaxis: { title: { text: "weight index (one row of the matrix)" }, range: [-0.7, 31.7], dtick: 4, showgrid: false, zeroline: false },
          yaxis: { title: { text: "weight value" }, range: [-YR, YR], showgrid: false, zeroline: false },
          shapes: shapes, annotations: ann,
          showlegend: true, legend: { orientation: "h", x: 0, y: -0.2, font: { size: 11.5 } },
          margin: { l: 54, r: 14, t: 32, b: 78 }
        });
      }
      var c = F.controls();
      F.select(c, "format", [["4", "int4 (levels −7…7)"], ["8", "int8 (levels −127…127)"]], "4", function (v) { bits = parseInt(v, 10); draw(); });
      F.select(c, "scales", [["32", "one per row"], ["8", "one per group of 8"]], "32", function (v) { group = parseInt(v, 10); draw(); });
      F.toggle(c, "outlier", true, function (on) { outlier = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c19-spec", {
    title: "Speculative decoding: how long should the draft be?",
    libs: ["plotly"],
    hint: "Blue: expected tokens per call of the big model, (1 − α^(γ+1))/(1 − α) (Proposition 19.6); it can never pass 1/(1 − α). Orange: the wall-clock speed-up once you pay for γ draft steps, each costing a fraction c of a target step (Leviathan et al., Thm 3.8). Lower the acceptance rate α or raise the draft cost c, and the best draft length shrinks.",
    render: function (F) {
      var t = F.t;
      var stage = F.stage(340);
      var a = 0.8, c = 0.05, gam = 4, GMAX = 16;
      function E(g) { return (1 - Math.pow(a, g + 1)) / (1 - a); }
      function S(g) { return E(g) / (1 + g * c); }
      function draw() {
        var gs = [];
        for (var g = 1; g <= GMAX; g++) gs.push(g);
        var best = 1;
        gs.forEach(function (g) { if (S(g) > S(best) + 1e-12) best = g; });
        var ceil = 1 / (1 - a), ymax = Math.max(E(GMAX), 2) * 1.15;
        var traces = [
          { x: gs, y: gs.map(E), mode: "lines+markers", name: "tokens per target call", line: { color: t.c.blue, width: 3 }, marker: { size: 6 },
            hovertemplate: "γ = %{x}: %{y:.2f} tokens per call<extra></extra>" },
          { x: gs, y: gs.map(S), mode: "lines+markers", name: "wall-clock speed-up (×)", line: { color: t.c.orange, width: 3 }, marker: { size: 6 },
            hovertemplate: "γ = %{x}: %{y:.2f}× faster<extra></extra>" },
          { x: [gam, gam], y: [E(gam), S(gam)], mode: "markers", showlegend: false, hoverinfo: "skip",
            marker: { size: 15, color: [t.c.blue, t.c.orange], line: { color: t.bg, width: 2 } } },
          { x: [best], y: [S(best)], mode: "markers+text", showlegend: false, hoverinfo: "skip", text: ["best γ = " + best], textposition: best >= 14 ? "bottom left" : best <= 2 ? "top right" : "bottom center",
            marker: { symbol: "star", size: 16, color: t.c.orange, line: { color: t.bg, width: 1 } }, textfont: { size: 12, color: t.c.orange } }
        ];
        var shapes = [], ann = [];
        if (ceil < ymax) {
          shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: ceil, y1: ceil, line: { color: t.muted, dash: "dot", width: 1.5 } });
          ann.push({ xref: "paper", x: 1, xanchor: "right", y: ceil, yanchor: "bottom", showarrow: false, text: "ceiling 1/(1 − α) = " + trimNum(ceil, 2), font: { size: 11.5, color: t.muted } });
        }
        shapes.push({ type: "line", y0: 1, y1: 1, xref: "paper", x0: 0, x1: 1, line: { color: t.faint, width: 1 } });
        ann.push({ xref: "paper", x: 0.995, xanchor: "right", y: 1, yanchor: "top", showarrow: false, text: "1 = plain decoding", font: { size: 11, color: t.muted } });
        out.set("γ = " + gam + ":  tokens per call = (1 − " + trimNum(a, 2) + supNum(gam + 1) + ") / (1 − " + trimNum(a, 2) + ") = " + E(gam).toFixed(2) +
          ";   speed-up = " + E(gam).toFixed(2) + " / (1 + " + gam + " × " + trimNum(c, 2) + ") = " + S(gam).toFixed(2) + "×" + (S(gam) < 1 ? " (slower than plain decoding)" : "") +
          "\nbest draft length for α = " + trimNum(a, 2) + ", c = " + trimNum(c, 2) + ":  γ = " + best + " → " + S(best).toFixed(2) + "×" +
          "   (ceiling: 1/(1 − α) = " + trimNum(ceil, 2) + " tokens per call)");
        return F.plot(stage, traces, {
          xaxis: { title: { text: "draft length γ (tokens proposed per round)" }, range: [0.5, GMAX + 0.5], dtick: 1 },
          yaxis: { title: { text: "tokens per call  ·  speed-up" }, range: [0, ymax] },
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 11.5 } },
          shapes: shapes, annotations: ann,
          margin: { l: 52, r: 16, t: 34, b: 46 }
        });
      }
      var ctl = F.controls();
      F.slider(ctl, "acceptance α", { min: 0.3, max: 0.95, step: 0.05, value: a, format: function (v) { return v.toFixed(2); } }, function (v) { a = v; draw(); });
      F.slider(ctl, "draft cost c", { min: 0, max: 0.3, step: 0.01, value: c, format: function (v) { return v.toFixed(2); } }, function (v) { c = v; draw(); });
      F.slider(ctl, "draft length γ", { min: 1, max: GMAX, step: 1, value: gam, format: function (v) { return String(v); } }, function (v) { gam = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });
})();
