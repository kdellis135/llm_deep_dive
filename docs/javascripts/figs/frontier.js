/* Figures for Part VI · Frontier models (Ch. 20–24). See AUTHORING.md §5.
 *
 *   Ch. 20  c20-moe-routing       D3      a router sends each token to its top-k experts; load balancing
 *           c20-kv-bytes          Plotly  KV cache of MHA vs GQA vs MQA vs MLA for DeepSeek-V3's shapes
 *           c20-attention-masks   Plotly  full causal, sliding-window, chunked and sink attention masks
 *   Ch. 21  c21-pipeline          D3      post-training recipes: InstructGPT, DPO, Tülu 3
 *           c21-bradley-terry     Plotly  P(A preferred) = σ(r_A − r_B) and the reward-model loss
 *           c21-kl-optimal        Plotly  π* ∝ π_ref · exp(r/β) on a toy distribution, β slider
 *           c21-ppo-clip          Plotly  PPO's clipped objective as a function of the ratio ρ
 *   Ch. 22  c22-grpo-advantages   Plotly  group-relative advantages for one prompt's samples
 *           c22-pass-at-k         Plotly  pass@k = 1 − (1 − p)^k and the unbiased estimator
 *           c22-rl-vs-base        Plotly  average pass@k: a tilted (RL) model vs its base (toy)
 *   Ch. 23  c23-lora-diagram      D3      the LoRA bypass W₀x + (α/r)·B(Ax), drawn to scale
 *           c23-memory            Plotly  training memory: full fine-tuning vs LoRA vs QLoRA
 *           c23-nf4               Plotly  NF4 levels vs uniform 4-bit levels on normal weights
 *   Ch. 24  c24-probe-steering    Plotly  a concept as a direction: probe, steer, ablate (toy)
 *           c24-superposition     Plotly  5 features in 2 dimensions as sparsity grows (toy model)   */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ---------------------------------------------------------------- helpers */
  function fmtInt(n) { return Math.round(n).toLocaleString("en-US"); }
  function fmtBytes(b) {
    if (b >= 1e12) return (b / 1e12).toFixed(2) + " TB";
    if (b >= 1e9) return (b / 1e9).toFixed(b >= 1e11 ? 0 : 1) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
    return Math.round(b) + " B";
  }
  /* A D3 stage whose height follows the viewBox aspect ratio. */
  function ratioStage(F, W, H) {
    var stage = F.stage(Math.round(H * 0.6), "fig-ratio");
    stage.style.height = "auto";
    stage.style.aspectRatio = W + " / " + H;
    return F.svg(stage, W, H);
  }
  var uidN = 0;
  function uid(p) { return p + "-" + (++uidN); }
  function arrowMarker(svg, color) {
    var id = uid("fr-arrow");
    svg.append("defs").append("marker").attr("id", id).attr("viewBox", "0 0 10 10")
      .attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", color);
    return "url(#" + id + ")";
  }
  /* Split text into lines of at most n characters (for SVG). */
  function wrap(text, n) {
    var words = text.split(" "), lines = [], cur = "";
    words.forEach(function (w) {
      if ((cur + " " + w).trim().length > n && cur) { lines.push(cur); cur = w; }
      else cur = (cur + " " + w).trim();
    });
    if (cur) lines.push(cur);
    return lines;
  }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
  function sampleStd(a) {
    var m = mean(a), s = 0;
    a.forEach(function (v) { s += (v - m) * (v - m); });
    return a.length > 1 ? Math.sqrt(s / (a.length - 1)) : 0;
  }
  function logspaceInt(maxK, n) {
    var out = [], last = 0;
    for (var i = 0; i < n; i++) {
      var k = Math.round(Math.pow(maxK, i / (n - 1)));
      if (k > last) { out.push(k); last = k; }
    }
    return out;
  }

  /* =================================================================== Ch. 20 */

  Figs.define("c20-moe-routing", {
    title: "Mixture of experts: a router sends each token to its top-k experts",
    libs: ["d3"],
    hint: "Change k. Hover or tap a token to see its router probabilities. Expert 3 is “popular” and gets too many tokens; tick “Balance the load” to add a per-expert bias to the selection scores only, as DeepSeek-V3 does. (Router scores are a toy example.)",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 400;
      var svg = ratioStage(F, W, H);
      var toks = ["The", "cat", "sat", "on", "def", "f(x)", ":", "return"];
      var E = 8, T = toks.length;
      // Toy router logits: text tokens lean to experts 1-2, code tokens to 6-7, everyone likes expert 3.
      var r = F.rng(11);
      var probs = toks.map(function (s, i) {
        var code = i >= 4, z = [];
        for (var e = 0; e < E; e++) {
          var v = 0.55 * F.randn(r);
          if (!code && (e === 0 || e === 1)) v += 1.1;
          if (code && (e === 5 || e === 6)) v += 1.1;
          if (e === 2) v += 1.5;
          z.push(v);
        }
        return F.softmax(z);
      });
      var k = 2, balance = false, focus = 1;

      function route(bias) {
        return probs.map(function (p) {
          var idx = p.map(function (v, e) { return e; });
          idx.sort(function (a, b) { return (p[b] + bias[b]) - (p[a] + bias[a]); });
          var top = idx.slice(0, k), s = 0;
          top.forEach(function (e) { s += p[e]; });
          return top.map(function (e) { return { e: e, w: p[e] / s }; });
        });
      }
      function loads(rt) {
        var l = []; for (var e = 0; e < E; e++) l.push(0);
        rt.forEach(function (ch) { ch.forEach(function (c) { l[c.e]++; }); });
        return l;
      }
      // DeepSeek-V3-style auxiliary-loss-free balancing: nudge a per-expert bias against the load.
      function balancedBias() {
        var b = [], best = null, ideal = k * T / E, e;
        for (e = 0; e < E; e++) b.push(0);
        for (var it = 0; it < 300; it++) {
          var l = loads(route(b));
          var score = Math.max.apply(null, l) * 100 + l.reduce(function (s, v) { return s + Math.abs(v - ideal); }, 0);
          if (!best || score < best.score) best = { score: score, b: b.slice() };
          for (e = 0; e < E; e++) b[e] -= 0.004 * Math.sign(l[e] - ideal);
        }
        return best.b;
      }

      var X0 = 24, TW = 112, XE = 560, EW = 236, top = 62, rowH = 45;
      function ty(i) { return top + i * rowH; }
      svg.append("text").attr("x", X0).attr("y", 30).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.muted).text("Tokens");
      svg.append("text").attr("x", XE).attr("y", 30).attr("font-size", 13).attr("font-weight", 650).attr("fill", t.muted).text("Experts (8 separate FFNs)");
      svg.append("text").attr("x", (X0 + TW + XE) / 2).attr("y", 30).attr("text-anchor", "middle").attr("font-size", 12.5).attr("fill", t.muted)
        .text("router: p = softmax(W_r x), keep the top k");
      var gLinks = svg.append("g"), gTok = svg.append("g"), gExp = svg.append("g");

      var tokG = gTok.selectAll("g").data(toks).enter().append("g").style("cursor", "pointer")
        .on("mouseenter", function (ev, d) { focus = toks.indexOf(d); draw(); })
        .on("click", function (ev, d) { focus = toks.indexOf(d); draw(); });
      tokG.append("rect").attr("x", X0).attr("y", function (d, i) { return ty(i) - 15; }).attr("width", TW).attr("height", 30).attr("rx", 7);
      tokG.append("text").attr("x", X0 + TW / 2).attr("y", function (d, i) { return ty(i) + 5; }).attr("text-anchor", "middle")
        .attr("font-size", 14).attr("font-family", t.mono).attr("fill", t.fg).text(function (d) { return d; });

      var expG = gExp.selectAll("g").data(d3.range(E)).enter().append("g");
      expG.append("rect").attr("x", XE).attr("y", function (e) { return ty(e) - 17; }).attr("width", EW).attr("height", 34).attr("rx", 7)
        .attr("fill", t.panel).attr("stroke", t.faint);
      expG.append("text").attr("x", XE + 12).attr("y", function (e) { return ty(e) + 5; }).attr("font-size", 13).attr("fill", t.fg)
        .text(function (e) { return "Expert " + (e + 1); });
      var gLoad = gExp.append("g");

      function colorOf(i) { return i < 4 ? t.c.blue : t.c.orange; }

      function draw() {
        var bias = balance ? balancedBias() : [0, 0, 0, 0, 0, 0, 0, 0];
        var rt = route(bias), l = loads(rt), ideal = k * T / E;
        var links = [];
        rt.forEach(function (ch, i) { ch.forEach(function (c) { links.push({ i: i, e: c.e, w: c.w }); }); });
        var sel = gLinks.selectAll("path").data(links);
        sel.exit().remove();
        sel.enter().append("path").attr("fill", "none").merge(sel)
          .attr("d", function (d) {
            var x1 = X0 + TW, y1 = ty(d.i), x2 = XE, y2 = ty(d.e), mx = (x1 + x2) / 2;
            return "M" + x1 + "," + y1 + " C" + mx + "," + y1 + " " + mx + "," + y2 + " " + x2 + "," + y2;
          })
          .attr("stroke", function (d) { return colorOf(d.i); })
          .attr("stroke-width", function (d) { return 1.2 + 7 * d.w; })
          .attr("stroke-opacity", function (d) { return d.i === focus ? 0.95 : 0.28; });
        tokG.select("rect")
          .attr("fill", function (d, i) { return F.alpha(colorOf(i), i === focus ? 0.32 : 0.12); })
          .attr("stroke", function (d, i) { return colorOf(i); })
          .attr("stroke-width", function (d, i) { return i === focus ? 2.2 : 1; });
        // load: one small square per token routed to the expert
        var sq = [];
        rt.forEach(function (ch, i) { ch.forEach(function (c) { sq.push({ i: i, e: c.e }); }); });
        var count = []; for (var e = 0; e < E; e++) count.push(0);
        sq.sort(function (a, b) { return a.e - b.e || a.i - b.i; });
        sq.forEach(function (s) { s.n = count[s.e]++; });
        var q = gLoad.selectAll("rect").data(sq);
        q.exit().remove();
        q.enter().append("rect").attr("width", 13).attr("height", 13).attr("rx", 2).merge(q)
          .attr("x", function (s) { return XE + 86 + s.n * 16; }).attr("y", function (s) { return ty(s.e) - 6.5; })
          .attr("fill", function (s) { return F.alpha(colorOf(s.i), s.i === focus ? 1 : 0.55); });
        expG.select("rect").attr("stroke", function (e) { return l[e] > ideal * 1.5 ? t.c.red : t.faint; })
          .attr("stroke-width", function (e) { return l[e] > ideal * 1.5 ? 2 : 1; });

        var p = probs[focus], chosen = rt[focus];
        var pl = p.map(function (v, e) { return "E" + (e + 1) + " " + v.toFixed(2); }).join("  ");
        var mix = chosen.map(function (c) { return "E" + (c.e + 1) + " × " + c.w.toFixed(2); }).join(" + ");
        out.set("Token “" + toks[focus] + "”: router p = [" + pl + "]\n" +
          "  → output = " + mix + "   (top-" + k + " probabilities renormalized to sum to 1)\n" +
          "Load: " + l.join(" · ") + " tokens per expert (ideal " + ideal + ") · busiest expert has " + (Math.max.apply(null, l) / ideal).toFixed(1) + "× its share" +
          "\nEach token runs " + k + " of " + E + " expert FFNs: " + Math.round(100 * k / E) + "% of the expert parameters" + (balance ? " · biases used only to choose, not to mix" : ""));
      }

      var c = F.controls();
      F.select(c, "experts per token k", [["1", "1"], ["2", "2"], ["4", "4"]], "2", function (v) { k = parseInt(v, 10); draw(); });
      F.toggle(c, "Balance the load (bias)", false, function (on) { balance = on; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c20-kv-bytes", {
    title: "KV cache for one sequence: MHA vs GQA vs MQA vs MLA",
    libs: ["plotly"],
    hint: "Slide the context length. Shapes are DeepSeek-V3's (61 layers, 128 heads of dimension 128; MLA caches a 512-dim latent + a 64-dim RoPE key per token per layer; DeepSeek-AI 2024). The MHA, GQA-8 and MQA bars are the same model with those attention types swapped in, for comparison. bf16 (2 bytes per value).",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var L = 61, bytes = 2;
      var V = [
        { n: "MHA<br>(128 K/V heads)", v: 2 * 128 * 128, c: t.c.red },
        { n: "GQA-8<br>(8 K/V heads)", v: 2 * 8 * 128, c: t.c.orange },
        { n: "MQA<br>(1 K/V head)", v: 2 * 128, c: t.c.purple },
        { n: "MLA<br>(latent 512 + RoPE 64)", v: 512 + 64, c: t.c.green }
      ];
      var stage = F.stage(330);
      var logT = 17, logScale = false;
      function draw() {
        var T = Math.pow(2, logT);
        var xs = V.map(function (d) { return d.v * L * bytes * T; });
        var txt = V.map(function (d, i) {
          var perTok = d.v * L * bytes;
          return " " + fmtBytes(xs[i]) + "  (" + (perTok / 1024).toFixed(perTok < 1024 * 100 ? 1 : 0) + " KiB/token)";
        });
        var maxX = Math.max.apply(null, xs);
        var layout = {
          margin: { l: 150, r: 20, t: 10, b: 46 },
          xaxis: logScale ? { type: "log", title: { text: "KV cache for one sequence of " + fmtInt(T) + " tokens (bytes, log scale)" }, range: [Math.log10(Math.min.apply(null, xs) / 2), Math.log10(Math.max(maxX, 80e9) * 6)] }
            : { title: { text: "KV cache for one sequence of " + fmtInt(T) + " tokens (GB)" }, range: [0, maxX / 1e9 * 1.55] },
          yaxis: { autorange: "reversed", tickfont: { size: 12, color: t.fg } },
          shapes: [{ type: "line", x0: logScale ? 80e9 : 80, x1: logScale ? 80e9 : 80, y0: -0.5, y1: 3.5, line: { color: t.muted, width: 1.5, dash: "dot" } }],
          annotations: [{ x: logScale ? 80e9 : 80, y: 3.45, xanchor: "left", yanchor: "bottom", text: " one 80 GB GPU", showarrow: false, font: { size: 11, color: t.muted } }]
        };
        var trace = {
          type: "bar", orientation: "h", y: V.map(function (d) { return d.n; }),
          x: logScale ? xs : xs.map(function (x) { return x / 1e9; }),
          marker: { color: V.map(function (d) { return F.alpha(d.c, 0.8); }), line: { color: V.map(function (d) { return d.c; }), width: 1 } },
          text: txt, textposition: "outside", cliponaxis: false, textfont: { color: t.fg, size: 12 },
          hovertemplate: "%{y}<extra></extra>"
        };
        out.set("Values cached per token per layer: MHA 2·128·128 = 32,768 · GQA-8 2·8·128 = 2,048 · MQA 2·128 = 256 · MLA 512 + 64 = 576\n" +
          "MLA stores " + (32768 / 576).toFixed(0) + "× less than MHA, about as much as GQA with 2.25 groups.");
        return F.plot(stage, [trace], layout);
      }
      var c = F.controls();
      F.slider(c, "context length", { min: 10, max: 17, step: 1, value: logT, format: function (v) { return fmtInt(Math.pow(2, v)) + " tokens"; } },
        function (v) { logT = v; draw(); });
      F.toggle(c, "log scale", false, function (on) { logScale = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c20-attention-masks", {
    title: "Who attends to whom: attention patterns for long context",
    libs: ["plotly"],
    hint: "Each row is a query token; coloured cells are the earlier tokens it may attend to. Pick a pattern and change the window. A sliding window keeps only w keys per layer in the KV cache; stacking layers still lets information travel further back. (24 tokens for display; real windows are 128–4,096 tokens.)",
    render: function (F) {
      var t = F.t;
      var T = 24, mode = "window", w = 6, nSink = 2;
      var stage = F.stage(430);
      var off = t.dark ? "#262b35" : "#eef0f3";
      function allowed(i, j) {
        if (j > i) return 0;
        if (mode === "causal") return 1;
        if (mode === "window") return i - j < w ? 1 : 0;
        if (mode === "chunked") return Math.floor(i / w) === Math.floor(j / w) ? 1 : 0;
        if (mode === "sinks") return i - j < w ? 1 : (j < nSink ? 2 : 0);
        return 0;
      }
      function draw() {
        var z = [], pairs = 0, maxKeys = 0;
        for (var i = 0; i < T; i++) {
          var row = [], n = 0;
          for (var j = 0; j < T; j++) { var a = allowed(i, j); row.push(a); if (a) n++; }
          pairs += n; maxKeys = Math.max(maxKeys, n);
          z.push(row);
        }
        var trace = {
          type: "heatmap", z: z, x: F.linspace(0, T - 1, T), y: F.linspace(0, T - 1, T), zmin: 0, zmax: 2,
          colorscale: [[0, off], [0.33, off], [0.34, t.c.blue], [0.66, t.c.blue], [0.67, t.c.orange], [1, t.c.orange]],
          showscale: false, xgap: 1.5, ygap: 1.5,
          hovertemplate: "query %{y} → key %{x}<extra></extra>"
        };
        var full = T * (T + 1) / 2;
        var names = { causal: "Full causal attention", window: "Sliding window (w = " + w + ")", chunked: "Chunked attention (chunks of " + w + ")", sinks: "Sliding window + " + nSink + " sink tokens" };
        var cache = mode === "causal" ? "all T tokens (grows with the context)" : mode === "sinks" ? (w + nSink) + " tokens (constant)" : w + " tokens (constant)";
        out.set(names[mode] + ": " + pairs + " query–key pairs computed, vs " + full + " for full causal attention\n" +
          "KV cache per layer while generating: " + cache +
          (mode === "window" || mode === "sinks" ? "\nAfter L stacked layers, information can still travel up to L·(w−1) = " + (4 * (w - 1)) + " tokens back with L = 4" : ""));
        return F.plot(stage, [trace], {
          margin: { l: 56, r: 12, t: 8, b: 48 },
          xaxis: { title: { text: "key position j (the token attended to)" }, dtick: 4, constrain: "domain" },
          yaxis: { title: { text: "query position i" }, autorange: "reversed", dtick: 4, scaleanchor: "x", constrain: "domain" }
        });
      }
      var c = F.controls();
      F.select(c, "pattern", [["causal", "Full causal"], ["window", "Sliding window"], ["chunked", "Chunked (Llama 4 style)"], ["sinks", "Window + sink tokens"]], mode,
        function (v) { mode = v; draw(); });
      F.slider(c, "window / chunk w", { min: 2, max: 12, step: 1, value: w, format: function (v) { return v + " tokens"; } }, function (v) { w = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 21 */

  Figs.define("c21-pipeline", {
    title: "From base model to assistant: three post-training recipes",
    libs: ["d3"],
    hint: "Pick a recipe. Each box is one training stage: what it learns from, and what signal it maximizes. Stages run left to right; each starts from the previous stage's model.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 268;
      var svg = ratioStage(F, W, H);
      var R = {
        instructgpt: {
          note: "InstructGPT (Ouyang et al., 2022): the classic three-stage RLHF pipeline. The RL stage keeps four models in memory: policy, frozen reference, reward model and value model.",
          stages: [
            { n: "1 · SFT", c: "blue", data: "human-written demonstrations", sig: "next-token cross-entropy on the responses" },
            { n: "2 · Reward model", c: "purple", data: "humans rank several responses per prompt", sig: "Bradley–Terry: chosen scores above rejected" },
            { n: "3 · RL (PPO)", c: "orange", data: "prompts only; the policy writes the responses", sig: "reward-model score − β·KL to the SFT model" }
          ]
        },
        dpo: {
          note: "DPO (Rafailov et al., 2023) replaces stages 2 and 3 with one supervised loss on preference pairs. Only two models in memory: the policy and the frozen reference.",
          stages: [
            { n: "1 · SFT", c: "blue", data: "demonstrations", sig: "next-token cross-entropy on the responses" },
            { n: "2 · DPO", c: "green", data: "preference pairs (chosen, rejected)", sig: "logistic loss on the implicit reward margin" }
          ]
        },
        tulu: {
          note: "Tülu 3 (Lambert et al., 2024), a fully open recipe: SFT, then DPO on preference pairs that include the model's own samples (on-policy), then RL with verifiable rewards: a program checks the answer, no learned reward model.",
          stages: [
            { n: "1 · SFT", c: "blue", data: "curated + synthetic instructions", sig: "next-token cross-entropy on the responses" },
            { n: "2 · DPO", c: "green", data: "on-policy preference pairs", sig: "logistic loss on the implicit reward margin" },
            { n: "3 · RLVR", c: "red", data: "math and instruction prompts with checkable answers", sig: "verifier says correct (1) or not (0)" }
          ]
        }
      };
      var head = arrowMarker(svg, t.muted);
      var g = svg.append("g");
      function draw(key) {
        g.selectAll("*").remove();
        var rec = R[key], n = rec.stages.length;
        var endW = 92, gap = 26, x0 = 8;
        var cardW = (W - 2 * x0 - 2 * endW - (n + 1) * gap) / n;
        var y0 = 24, cardH = 220;
        function endBox(x, label, sub) {
          g.append("rect").attr("x", x).attr("y", y0 + 70).attr("width", endW).attr("height", 80).attr("rx", 10)
            .attr("fill", t.panel).attr("stroke", t.muted).attr("stroke-width", 1.2);
          g.append("text").attr("x", x + endW / 2).attr("y", y0 + 106).attr("text-anchor", "middle").attr("font-size", 13.5).attr("font-weight", 650).attr("fill", t.fg).text(label);
          g.append("text").attr("x", x + endW / 2).attr("y", y0 + 126).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(sub);
        }
        endBox(x0, "Base model", "completes text");
        var x = x0 + endW + gap;
        rec.stages.forEach(function (s, i) {
          var col = t.c[s.c];
          g.append("line").attr("x1", x - gap + 2).attr("x2", x - 3).attr("y1", y0 + 110).attr("y2", y0 + 110)
            .attr("stroke", t.muted).attr("stroke-width", 1.6).attr("marker-end", head);
          g.append("rect").attr("x", x).attr("y", y0).attr("width", cardW).attr("height", cardH).attr("rx", 10)
            .attr("fill", F.alpha(col, 0.1)).attr("stroke", col).attr("stroke-width", 1.6);
          g.append("text").attr("x", x + 12).attr("y", y0 + 26).attr("font-size", 15).attr("font-weight", 700).attr("fill", t.fg).text(s.n);
          var cw = Math.max(16, Math.floor(cardW / 7.1));
          var yy = y0 + 56;
          g.append("text").attr("x", x + 12).attr("y", yy).attr("font-size", 11).attr("font-weight", 650).attr("fill", col).text("LEARNS FROM");
          wrap(s.data, cw).forEach(function (ln, j) {
            g.append("text").attr("x", x + 12).attr("y", yy + 18 + j * 16).attr("font-size", 12.5).attr("fill", t.fg).text(ln);
          });
          yy = y0 + 136;
          g.append("text").attr("x", x + 12).attr("y", yy).attr("font-size", 11).attr("font-weight", 650).attr("fill", col).text("MAXIMIZES");
          wrap(s.sig, cw).forEach(function (ln, j) {
            g.append("text").attr("x", x + 12).attr("y", yy + 18 + j * 16).attr("font-size", 12.5).attr("fill", t.fg).text(ln);
          });
          x += cardW + gap;
        });
        g.append("line").attr("x1", x - gap + 2).attr("x2", x - 3).attr("y1", y0 + 110).attr("y2", y0 + 110)
          .attr("stroke", t.muted).attr("stroke-width", 1.6).attr("marker-end", head);
        endBox(x, "Assistant", "answers you");
        out.set(rec.note);
      }
      var c = F.controls();
      F.select(c, "recipe", [["instructgpt", "InstructGPT · SFT → RM → PPO"], ["dpo", "DPO · SFT → DPO"], ["tulu", "Tülu 3 · SFT → DPO → RLVR"]], "instructgpt", draw);
      var out = F.readout();
      draw("instructgpt");
    }
  });

  Figs.define("c21-bradley-terry", {
    title: "Bradley–Terry: only the score difference matters",
    libs: ["plotly"],
    hint: "Move the two reward scores. The dot sits at their difference. Press “Add 1 to both”: the scores change, the probability does not. The orange curve is the reward-model loss when the labeler chose A.",
    render: function (F) {
      var t = F.t;
      var rA = 1.5, rB = 0.5;
      var xs = F.linspace(-6, 6, 241);
      var stage = F.stage(330);
      function draw() {
        var d = rA - rB, p = sigmoid(d), loss = -Math.log(p);
        var traces = [
          { x: xs, y: xs.map(sigmoid), mode: "lines", line: { color: t.c.blue, width: 3 }, name: "P(A ≻ B) = σ(r_A − r_B)", hovertemplate: "Δ=%{x:.2f}<br>P=%{y:.3f}<extra></extra>" },
          { x: xs, y: xs.map(function (v) { return -Math.log(sigmoid(v)); }), mode: "lines", yaxis: "y2", line: { color: t.c.orange, width: 2, dash: "dash" }, name: "loss −log σ(Δ) if A was chosen", hovertemplate: "Δ=%{x:.2f}<br>loss=%{y:.3f}<extra></extra>" },
          { x: [d], y: [p], mode: "markers", marker: { color: t.c.blue, size: 12, line: { color: t.bg, width: 2 } }, hoverinfo: "skip", showlegend: false },
          { x: [d], y: [loss], yaxis: "y2", mode: "markers", marker: { color: t.c.orange, size: 10, line: { color: t.bg, width: 2 } }, hoverinfo: "skip", showlegend: false }
        ];
        out.set("r_A = " + F.fmt(rA, 2) + ", r_B = " + F.fmt(rB, 2) + "  →  Δ = r_A − r_B = " + F.fmt(d, 2) + "  →  P(A ≻ B) = σ(Δ) = " + p.toFixed(3) +
          "\nIf the labeler chose A: loss = −log " + p.toFixed(3) + " = " + loss.toFixed(3) + "; one gradient step raises r_A and lowers r_B, each in proportion to σ(−Δ) = " + (1 - p).toFixed(3));
        return F.plot(stage, traces, {
          showlegend: true, legend: { x: 0.62, y: 0.42, xanchor: "left", yanchor: "middle", bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 56, t: 10, b: 46 },
          xaxis: { title: { text: "score difference Δ = r_A − r_B" }, range: [-6, 6] },
          yaxis: { title: { text: "probability A is preferred" }, range: [0, 1.02] },
          yaxis2: { title: { text: "loss", font: { color: t.c.orange } }, overlaying: "y", side: "right", range: [0, 6.2], showgrid: false, tickfont: { color: t.c.orange } }
        });
      }
      var c = F.controls();
      var sa = F.slider(c, "r_A", { min: -4, max: 6, step: 0.1, value: rA }, function (v) { rA = v; draw(); });
      var sb = F.slider(c, "r_B", { min: -4, max: 6, step: 0.1, value: rB }, function (v) { rB = v; draw(); });
      F.button(c, "Add 1 to both", function () {
        if (rA + 1 > 6 || rB + 1 > 6) { rA -= 4; rB -= 4; } else { rA += 1; rB += 1; }
        sa.set(rA); sb.set(rB); draw();
      });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c21-kl-optimal", {
    title: "The RLHF optimum tilts the reference model toward reward",
    libs: ["plotly"],
    hint: "Drag β. Large β: stay with the reference model. Small β: pile everything on the highest-reward response. The bars always cover the same four responses, only reweighted by exp(r/β). (Toy: four possible responses.)",
    render: function (F) {
      var t = F.t;
      var pref = [0.5, 0.3, 0.15, 0.05], rw = [0, 1, 2, 3];
      var labels = rw.map(function (r, i) { return "y" + (i + 1) + "  (reward " + r + ")"; });
      var beta = 1;
      var stage = F.stage(320);
      function draw() {
        var w = pref.map(function (p, i) { return p * Math.exp(rw[i] / beta); });
        var Z = w.reduce(function (s, v) { return s + v; }, 0);
        var ps = w.map(function (v) { return v / Z; });
        var Er = 0, Eref = 0, KL = 0;
        ps.forEach(function (p, i) { Er += p * rw[i]; Eref += pref[i] * rw[i]; if (p > 0) KL += p * Math.log(p / pref[i]); });
        out.set("β = " + F.fmt(beta, 2) + "   Z = Σ π_ref·e^(r/β) = " + F.fmt(Z, 3) +
          "\nexpected reward: π_ref " + Eref.toFixed(3) + " → π* " + Er.toFixed(3) + "   KL(π*‖π_ref) = " + KL.toFixed(3) +
          "\nobjective E[r] − β·KL = " + (Er - beta * KL).toFixed(3) + "  ( = β·log Z = " + (beta * Math.log(Z)).toFixed(3) + ", the best any policy can do)");
        return F.plot(stage, [
          { type: "bar", name: "π_ref (reference)", x: labels, y: pref, marker: { color: F.alpha(t.c.gray, 0.55), line: { color: t.c.gray, width: 1 } }, hovertemplate: "%{x}<br>π_ref = %{y:.3f}<extra></extra>" },
          { type: "bar", name: "π* (optimal)", x: labels, y: ps, marker: { color: F.alpha(t.c.blue, 0.8), line: { color: t.c.blue, width: 1 } }, text: ps.map(function (p) { return p.toFixed(2); }), textposition: "outside", cliponaxis: false, textfont: { color: t.fg }, hovertemplate: "%{x}<br>π* = %{y:.3f}<extra></extra>" }
        ], {
          barmode: "group", showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 12, t: 16, b: 46 },
          yaxis: { title: { text: "probability" }, range: [0, 1.08] }
        });
      }
      var c = F.controls();
      F.slider(c, "β (KL strength)", { min: -1, max: 1, step: 0.02, value: 0, format: function (v) { return F.fmt(Math.pow(10, v), 2); } },
        function (v) { beta = Math.pow(10, v); draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c21-ppo-clip", {
    title: "PPO's clipped objective: no reward for moving too far",
    libs: ["plotly"],
    hint: "Pick the sign of the advantage A and move the ratio ρ = π_new / π_old. Where the solid curve is flat, its gradient is zero: this batch gives no reason to move the token's probability further. The dashed line is the unclipped objective ρ·A.",
    render: function (F) {
      var t = F.t;
      var sgn = 1, eps = 0.2, rho = 1.5;
      var xs = F.linspace(0, 2, 201);
      var stage = F.stage(320);
      function clip(v) { return Math.min(Math.max(v, 1 - eps), 1 + eps); }
      function obj(v) { return Math.min(v * sgn, clip(v) * sgn); }
      function draw() {
        var ys = xs.map(obj), un = xs.map(function (v) { return v * sgn; });
        var o = obj(rho), u = rho * sgn, cl = clip(rho) * sgn;
        var grad = (u <= cl) ? sgn : 0;
        out.set("A = " + (sgn > 0 ? "+1 (better than expected)" : "−1 (worse than expected)") + ",  ρ = " + rho.toFixed(2) + ",  ε = " + eps.toFixed(2) +
          "\nunclipped ρ·A = " + u.toFixed(2) + ",  clipped clip(ρ)·A = " + cl.toFixed(2) + "  →  objective = min = " + o.toFixed(2) +
          "\ngradient with respect to ρ: " + grad + (grad === 0 ? "  (flat: no further push in this direction)" : sgn > 0 ? "  (keeps raising the probability)" : "  (pushes the probability back down)"));
        var lo = Math.min.apply(null, un) - 0.2, hi = Math.max.apply(null, un) + 0.2;
        return F.plot(stage, [
          { x: xs, y: un, mode: "lines", line: { color: t.c.gray, width: 1.6, dash: "dash" }, name: "unclipped ρ·A", hoverinfo: "skip" },
          { x: xs, y: ys, mode: "lines", line: { color: t.c.blue, width: 3.2 }, name: "PPO objective min(ρA, clip(ρ)A)", hovertemplate: "ρ=%{x:.2f}<br>objective=%{y:.2f}<extra></extra>" },
          { x: [rho], y: [o], mode: "markers", marker: { color: t.c.orange, size: 12, line: { color: t.bg, width: 2 } }, hoverinfo: "skip", showlegend: false }
        ], {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 12, t: 10, b: 46 },
          xaxis: { title: { text: "probability ratio ρ = π_θ(token) / π_old(token)" }, range: [0, 2] },
          yaxis: { title: { text: "objective (to maximize)" }, range: [lo, hi] },
          shapes: [{ type: "rect", x0: 1 - eps, x1: 1 + eps, y0: lo, y1: hi, fillcolor: F.alpha(t.c.green, 0.1), line: { width: 0 }, layer: "below" },
            { type: "line", x0: 1, x1: 1, y0: lo, y1: hi, line: { color: t.faint, width: 1 } }],
          annotations: [{ x: 1, y: hi, yanchor: "top", text: "trust region 1 ± ε", showarrow: false, font: { size: 11, color: t.muted } }]
        });
      }
      var c = F.controls();
      F.select(c, "advantage", [["1", "A > 0 (good token)"], ["-1", "A < 0 (bad token)"]], "1", function (v) { sgn = parseInt(v, 10); draw(); });
      F.slider(c, "ratio ρ", { min: 0, max: 2, step: 0.01, value: rho }, function (v) { rho = v; draw(); });
      F.slider(c, "ε", { min: 0.05, max: 0.5, step: 0.05, value: eps }, function (v) { eps = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 22 */

  Figs.define("c22-grpo-advantages", {
    title: "GRPO: each sample is judged against its own group",
    libs: ["plotly"],
    hint: "Click a bar (or use the buttons) to mark samples right or wrong. Grey bars are rewards, coloured bars the advantages. Try “All correct”: every advantage is zero and the prompt teaches nothing. Untick “divide by std” to see Dr. GRPO's version.",
    render: function (F) {
      var t = F.t, P = window.Plotly;
      var G = 8, rew = [1, 0, 0, 0, 1, 0, 0, 0], useStd = true;
      var names = []; for (var i = 0; i < G; i++) names.push("sample " + (i + 1));
      var stage = F.stage(320);
      function adv() {
        var m = mean(rew), s = sampleStd(rew);
        return rew.map(function (r) { return useStd ? (r - m) / (s + 1e-6) : r - m; });
      }
      function draw() {
        var a = adv(), m = mean(rew), s = sampleStd(rew), c = rew.reduce(function (x, y) { return x + y; }, 0);
        var aR = a.map(function (v) { return Math.abs(v) < 1e-9 ? 0 : v; });
        var col = aR.map(function (v) { return v > 0 ? t.c.green : v < 0 ? t.c.red : t.c.gray; });
        var lines = c + " of " + G + " correct · mean reward " + m.toFixed(3) + " · std " + s.toFixed(3) + " (sample std, as torch.std)";
        if (c === 0 || c === G) lines += "\nAll rewards are equal → every advantage is 0: this prompt gives no learning signal.";
        else lines += "\nadvantage of a correct sample: " + (useStd ? "(1 − " + m.toFixed(3) + ") / " + s.toFixed(3) + " = " : "1 − " + m.toFixed(3) + " = ") + aR[rew.indexOf(1)].toFixed(3) +
          "   ·   of a wrong one: " + aR[rew.indexOf(0)].toFixed(3) + "   ·   the advantages sum to 0";
        out.set(lines);
        return F.plot(stage, [
          { type: "bar", x: names, y: rew, name: "reward", marker: { color: F.alpha(t.c.gray, 0.35), line: { color: t.c.gray, width: 1 } }, hovertemplate: "%{x}: reward %{y}<extra></extra>" },
          { type: "bar", x: names, y: aR, name: "advantage", marker: { color: col.map(function (c2) { return F.alpha(c2, 0.85); }) }, text: aR.map(function (v) { return v.toFixed(2); }), textposition: "outside", cliponaxis: false, textfont: { color: t.fg, size: 11 }, hovertemplate: "%{x}: advantage %{y:.3f}<extra></extra>" }
        ], {
          barmode: "group", showlegend: true, legend: { orientation: "h", x: 0, y: 1.12, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 12, t: 30, b: 40 },
          yaxis: { title: { text: "reward / advantage" }, range: useStd ? [-3.4, 3.4] : [-1.2, 1.2], zeroline: true, zerolinecolor: t.axis }
        }).then(function () {
          if (!stage.__clickBound) {
            stage.__clickBound = true;
            stage.on("plotly_click", function (ev) {
              if (!ev || !ev.points || !ev.points.length) return;
              var k = names.indexOf(ev.points[0].x);
              if (k >= 0) { rew[k] = 1 - rew[k]; draw(); }
            });
          }
        });
      }
      function preset(c) { rew = []; for (var j = 0; j < G; j++) rew.push(0); var idx = [0, 4, 2, 6, 1, 5, 3, 7]; for (j = 0; j < c; j++) rew[idx[j]] = 1; draw(); }
      var c = F.controls();
      F.button(c, "Hard (1/8)", function () { preset(1); });
      F.button(c, "Medium (4/8)", function () { preset(4); });
      F.button(c, "Easy (7/8)", function () { preset(7); });
      F.button(c, "All correct", function () { preset(8); });
      F.toggle(c, "divide by std", true, function (on) { useStd = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c22-pass-at-k", {
    title: "pass@k: the chance that at least one of k samples is right",
    libs: ["plotly"],
    hint: "Set the per-sample success rate p. The blue curve is the true pass@k = 1 − (1 − p)^k. Then one simulated run of n samples gives the two estimates: the unbiased estimator (dots) and the naive plug-in 1 − (1 − c/n)^k (dashed), which is always lower. Press “New samples” to rerun.",
    render: function (F) {
      var t = F.t;
      var p = 0.05, n = 100, seed = 1;
      var stage = F.stage(330);
      function logC(a, b) { // log of the binomial coefficient
        if (b < 0 || b > a) return -Infinity;
        var s = 0; for (var i = 1; i <= b; i++) s += Math.log(a - b + i) - Math.log(i);
        return s;
      }
      function draw() {
        var r = F.rng(seed * 7919 + Math.round(p * 1e4)), c = 0;
        for (var i = 0; i < n; i++) if (r() < p) c++;
        var ks = logspaceInt(1000, 60);
        var truth = ks.map(function (k) { return 1 - Math.pow(1 - p, k); });
        var kn = ks.filter(function (k) { return k <= n; });
        var unb = kn.map(function (k) { return n - c < k ? 1 : 1 - Math.exp(logC(n - c, k) - logC(n, k)); });
        var plug = kn.map(function (k) { return 1 - Math.pow(1 - c / n, k); });
        var k10 = Math.min(10, n);
        var u10 = n - c < k10 ? 1 : 1 - Math.exp(logC(n - c, k10) - logC(n, k10));
        out.set("true: pass@1 = " + p.toFixed(3) + ", pass@10 = " + (1 - Math.pow(1 - p, 10)).toFixed(3) + ", pass@100 = " + (1 - Math.pow(1 - p, 100)).toFixed(3) +
          "\nthis run: c = " + c + " correct out of n = " + n + " → unbiased pass@" + k10 + " = " + u10.toFixed(3) + ", plug-in = " + (1 - Math.pow(1 - c / n, k10)).toFixed(3));
        return F.plot(stage, [
          { x: ks, y: truth, mode: "lines", name: "true pass@k", line: { color: t.c.blue, width: 3 }, hovertemplate: "k=%{x}<br>pass@k=%{y:.3f}<extra></extra>" },
          { x: kn, y: unb, mode: "markers", name: "unbiased estimate from n samples", marker: { color: t.c.green, size: 7 }, hovertemplate: "k=%{x}<br>estimate=%{y:.3f}<extra></extra>" },
          { x: kn, y: plug, mode: "lines", name: "plug-in 1 − (1 − c/n)^k", line: { color: t.c.orange, width: 2, dash: "dash" }, hovertemplate: "k=%{x}<br>plug-in=%{y:.3f}<extra></extra>" }
        ], {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 12, t: 10, b: 46 },
          xaxis: { type: "log", title: { text: "k (samples per problem, log scale)" } },
          yaxis: { title: { text: "pass@k" }, range: [0, 1.03] }
        });
      }
      var c = F.controls();
      F.slider(c, "per-sample success p", { min: -2.7, max: -0.1, step: 0.01, value: Math.log10(p), format: function (v) { return F.fmt(Math.pow(10, v), 3); } },
        function (v) { p = Math.pow(10, v); draw(); });
      F.slider(c, "samples n", { min: 10, max: 200, step: 10, value: n, format: function (v) { return String(v); } }, function (v) { n = v; draw(); });
      F.button(c, "New samples", function () { seed++; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c22-rl-vs-base", {
    title: "Does RL add abilities or reweight them? Average pass@k on 200 problems",
    libs: ["plotly"],
    hint: "Toy model. The base model solves each problem with some probability p (30 of the 200 it never solves). RL tilts each p toward success by the factor of Theorem 21.1 and, optionally, loses the problems the base model solved only rarely. Tilting alone lifts the whole curve; the curves cross only when RL loses coverage.",
    render: function (F) {
      var t = F.t;
      var N = 200, base = [];
      for (var i = 0; i < N; i++) {
        if (i < 30) base.push(0);
        else base.push(Math.pow(10, -3 + ((i - 30 + 0.5) / (N - 30)) * Math.log10(900)));
      }
      var tilt = 20, lose = 0.2;
      var stage = F.stage(330);
      var ks = logspaceInt(1024, 50);
      function passk(P, k) { var s = 0; P.forEach(function (p) { s += 1 - Math.pow(1 - p, k); }); return s / P.length; }
      function rlModel() {
        var solv = base.filter(function (p) { return p > 0; }).sort(function (a, b) { return a - b; });
        var cut = lose > 0 ? solv[Math.floor(lose * solv.length)] : -1;
        return base.map(function (p) { return (p === 0 || p < cut) ? 0 : p * tilt / (p * tilt + 1 - p); });
      }
      function draw() {
        var rl = rlModel();
        var yb = ks.map(function (k) { return passk(base, k); }), yr = ks.map(function (k) { return passk(rl, k); });
        var cross = null;
        for (var j = 1; j < ks.length; j++) if (yr[j - 1] >= yb[j - 1] && yr[j] < yb[j]) { cross = ks[j]; break; }
        var cov = function (P) { return P.filter(function (p) { return p > 0; }).length; };
        out.set("pass@1: base " + passk(base, 1).toFixed(3) + " → RL " + passk(rl, 1).toFixed(3) +
          "     pass@1024: base " + passk(base, 1024).toFixed(3) + " → RL " + passk(rl, 1024).toFixed(3) +
          "\nproblems solvable at all: base " + cov(base) + ", RL " + cov(rl) + (cross ? "   ·   curves cross near k ≈ " + cross : "   ·   RL is ahead at every k"));
        return F.plot(stage, [
          { x: ks, y: yb, mode: "lines", name: "base model", line: { color: t.c.gray, width: 3 }, hovertemplate: "k=%{x}<br>base %{y:.3f}<extra></extra>" },
          { x: ks, y: yr, mode: "lines", name: "after RL", line: { color: t.c.blue, width: 3 }, hovertemplate: "k=%{x}<br>RL %{y:.3f}<extra></extra>" }
        ], {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 52, r: 12, t: 10, b: 46 },
          xaxis: { type: "log", title: { text: "k (samples per problem, log scale)" } },
          yaxis: { title: { text: "fraction of problems solved (pass@k)" }, range: [0, 1] }
        });
      }
      var c = F.controls();
      F.slider(c, "RL tilt e^(1/β)", { min: 1, max: 50, step: 1, value: tilt, format: function (v) { return "×" + v; } }, function (v) { tilt = v; draw(); });
      F.slider(c, "rare solutions lost by RL", { min: 0, max: 0.4, step: 0.05, value: lose, format: function (v) { return Math.round(v * 100) + "%"; } }, function (v) { lose = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 23 */

  Figs.define("c23-lora-diagram", {
    title: "LoRA: a thin trainable bypass around a frozen weight",
    libs: ["d3"],
    hint: "Drag the rank r. Widths are drawn to scale for a 4096 × 4096 projection. Tick “At initialization”: B starts at zero, so the bypass adds nothing and the model is exactly the pretrained one.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var W = 820, H = 380;
      var svg = ratioStage(F, W, H);
      var d = 4096, rank = 16, alpha = 32, init = false;
      var head = arrowMarker(svg, t.muted);
      var g = svg.append("g");
      function draw() {
        g.selectAll("*").remove();
        var Hm = 250, y0 = 60, scale = Hm / d;
        var rw = Math.max(3, rank * scale * 4);      // rank drawn 4× wider so small r stays visible
        // input x
        var xx = 40;
        g.append("rect").attr("x", xx).attr("y", y0).attr("width", 22).attr("height", Hm).attr("rx", 4).attr("fill", F.alpha(t.c.gray, 0.25)).attr("stroke", t.c.gray);
        g.append("text").attr("x", xx + 11).attr("y", y0 - 10).attr("text-anchor", "middle").attr("font-size", 14).attr("font-weight", 650).attr("fill", t.fg).text("x");
        g.append("text").attr("x", xx + 11).attr("y", y0 + Hm + 20).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(fmtInt(d));
        // frozen W0 (main path, top-ish)
        var wx = 180, wy = y0;
        g.append("rect").attr("x", wx).attr("y", wy).attr("width", Hm).attr("height", Hm).attr("rx", 6)
          .attr("fill", F.alpha(t.c.gray, 0.18)).attr("stroke", t.c.gray).attr("stroke-width", 1.4);
        g.append("text").attr("x", wx + Hm / 2).attr("y", wy + Hm / 2 - 8).attr("text-anchor", "middle").attr("font-size", 20).attr("font-weight", 700).attr("fill", t.fg).text("W₀  (frozen)");
        g.append("text").attr("x", wx + Hm / 2).attr("y", wy + Hm / 2 + 16).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.muted)
          .text(fmtInt(d) + " × " + fmtInt(d) + " = " + fmtInt(d * d) + " weights");
        g.append("text").attr("x", wx + Hm / 2).attr("y", wy + Hm / 2 + 34).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.muted)
          .text("no gradients, no optimizer state");
        g.append("line").attr("x1", xx + 26).attr("x2", wx - 4).attr("y1", y0 + 40).attr("y2", y0 + 40).attr("stroke", t.muted).attr("stroke-width", 1.5).attr("marker-end", head);
        // bypass: A (r x d) then B (d x r), drawn to the right
        var ax = 470, ay = y0, aw = rw, ah = Hm;            // A: r rows × d cols → drawn as thin vertical bar (input side d tall)
        var bx = 560, bw = rw, bh = Hm;
        var colA = t.c.blue, colB = t.c.orange;
        g.append("rect").attr("x", ax).attr("y", ay).attr("width", aw).attr("height", ah).attr("rx", 3).attr("fill", F.alpha(colA, 0.35)).attr("stroke", colA).attr("stroke-width", 1.4);
        g.append("rect").attr("x", bx).attr("y", ay).attr("width", bw).attr("height", bh).attr("rx", 3)
          .attr("fill", init ? "none" : F.alpha(colB, 0.35)).attr("stroke", colB).attr("stroke-width", 1.4).attr("stroke-dasharray", init ? "5,3" : null);
        g.append("text").attr("x", ax + aw / 2).attr("y", ay - 10).attr("text-anchor", "middle").attr("font-size", 15).attr("font-weight", 700).attr("fill", colA).text("A");
        g.append("text").attr("x", bx + bw / 2).attr("y", ay - 10).attr("text-anchor", "middle").attr("font-size", 15).attr("font-weight", 700).attr("fill", colB).text(init ? "B = 0" : "B");
        g.append("text").attr("x", ax + aw / 2).attr("y", ay + ah + 20).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(rank + "×" + fmtInt(d));
        g.append("text").attr("x", bx + bw / 2).attr("y", ay + ah + 20).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(fmtInt(d) + "×" + rank);
        // bottleneck arrow A -> B, labelled with r
        g.append("line").attr("x1", ax + aw + 3).attr("x2", bx - 4).attr("y1", ay + ah / 2).attr("y2", ay + ah / 2).attr("stroke", t.muted).attr("stroke-width", 1.5).attr("marker-end", head);
        g.append("text").attr("x", (ax + aw + bx) / 2).attr("y", ay + ah / 2 - 8).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", t.fg).text("Ax");
        g.append("text").attr("x", (ax + aw + bx) / 2).attr("y", ay + ah / 2 + 20).attr("text-anchor", "middle").attr("font-size", 11).attr("fill", t.muted).text(rank + " numbers");
        // x -> A path (below W0)
        g.append("path").attr("d", "M" + (xx + 26) + "," + (y0 + Hm - 30) + " L" + (wx - 20) + "," + (y0 + Hm - 30) + " L" + (wx - 20) + "," + (y0 + Hm + 40) + " L" + (ax - 30) + "," + (y0 + Hm + 40) + " L" + (ax - 30) + "," + (y0 + Hm - 30) + " L" + (ax - 4) + "," + (y0 + Hm - 30))
          .attr("fill", "none").attr("stroke", F.alpha(colA, 0.8)).attr("stroke-width", 1.5).attr("marker-end", head);
        g.append("text").attr("x", (wx + ax) / 2 - 10).attr("y", y0 + Hm + 34).attr("text-anchor", "middle").attr("font-size", 11.5).attr("fill", colA).text("trainable bypass, scaled by α/r = " + F.fmt(alpha / rank, 2));
        // sum and output
        var sx = 690, sy = y0 + Hm / 2;
        g.append("circle").attr("cx", sx).attr("cy", sy).attr("r", 16).attr("fill", t.panel).attr("stroke", t.fg).attr("stroke-width", 1.4);
        g.append("text").attr("x", sx).attr("y", sy + 6).attr("text-anchor", "middle").attr("font-size", 20).attr("fill", t.fg).text("+");
        g.append("path").attr("d", "M" + (wx + Hm + 2) + "," + (y0 + 40) + " L" + (sx) + "," + (y0 + 40) + " L" + sx + "," + (sy - 20))
          .attr("fill", "none").attr("stroke", t.muted).attr("stroke-width", 1.5).attr("marker-end", head);
        g.append("line").attr("x1", bx + bw + 3).attr("x2", sx - 20).attr("y1", sy).attr("y2", sy).attr("stroke", init ? t.faint : colB).attr("stroke-width", 1.5).attr("marker-end", head);
        g.append("line").attr("x1", sx + 18).attr("x2", sx + 62).attr("y1", sy).attr("y2", sy).attr("stroke", t.muted).attr("stroke-width", 1.5).attr("marker-end", head);
        g.append("text").attr("x", sx + 72).attr("y", sy + 5).attr("font-size", 15).attr("font-weight", 650).attr("fill", t.fg).text("h");
        g.append("text").attr("x", W / 2).attr("y", 26).attr("text-anchor", "middle").attr("font-size", 14).attr("fill", t.fg)
          .text(init ? "h = W₀x + (α/r)·B(Ax) = W₀x + 0   (step 0: exactly the pretrained layer)" : "h = W₀x + (α/r)·B(Ax)");
        var train = rank * 2 * d;
        out.set("rank r = " + rank + ":  x (" + fmtInt(d) + " numbers) → Ax (" + rank + " numbers) → B(Ax) (" + fmtInt(d) + " numbers), added to W₀x" +
          "\ntrainable A + B: " + fmtInt(train) + " weights (" + (100 * train / (d * d)).toFixed(2) + "% of W₀); extra FLOPs per token: 2·r·(d_in + d_out) = " + fmtInt(2 * train) + " vs 2·d_in·d_out = " + fmtInt(2 * d * d) + " for W₀" +
          (init ? "\nat initialization B = 0, so ∇_A = 0: in the first step only B moves" : ""));
      }
      var c = F.controls();
      F.slider(c, "rank r", { min: 0, max: 8, step: 1, value: 4, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { rank = Math.pow(2, v); draw(); });
      F.toggle(c, "At initialization (B = 0)", false, function (on) { init = on; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c23-memory", {
    title: "Training memory: full fine-tuning vs LoRA vs QLoRA",
    libs: ["plotly"],
    hint: "Pick a model and a LoRA rank. Computed from the Llama 3 shapes (LoRA on all 7 linear layers per block) and these rules: bf16 weights 2 bytes per parameter; full fine-tuning adds bf16 gradients (2) and fp32 Adam moments + master weights (12); adapters cost 16 bytes per trainable parameter; QLoRA stores the block weights in 4.127 bits (NF4 + double quantization) and keeps embeddings in bf16. Activations are not included: they depend on batch size and sequence length.",
    render: function (F) {
      var t = F.t;
      var M = {
        "8b": { n: "Llama 3 8B", d: 4096, kv: 1024, ffn: 14336, L: 32, V: 128256 },
        "70b": { n: "Llama 3 70B", d: 8192, kv: 1024, ffn: 28672, L: 80, V: 128256 }
      };
      var key = "8b", rank = 16;
      var stage = F.stage(360);
      function draw() {
        var m = M[key];
        var blocks = m.L * (2 * m.d * m.d + 2 * m.d * m.kv + 3 * m.d * m.ffn), emb = 2 * m.V * m.d, N = blocks + emb;
        var lora = rank * m.L * (2 * (m.d + m.d) + 2 * (m.d + m.kv) + 3 * (m.d + m.ffn));
        var GB = 1e9;
        var cats = ["Full fine-tuning", "LoRA (r = " + rank + ")", "QLoRA (r = " + rank + ")"];
        var wts = [2 * N / GB, 2 * N / GB, (blocks * 4.127 / 8 + 2 * emb) / GB];
        var grads = [2 * N / GB, 0, 0];
        var opt = [12 * N / GB, 0, 0];
        var adp = [0, 16 * lora / GB, 16 * lora / GB];
        var tot = wts.map(function (w, i) { return w + grads[i] + opt[i] + adp[i]; });
        function tr(name, y, col) {
          return { type: "bar", name: name, x: cats, y: y, marker: { color: F.alpha(col, 0.85) }, hovertemplate: name + ": %{y:.1f} GB<extra></extra>" };
        }
        var traces = [
          tr("model weights", wts, t.c.gray), tr("gradients", grads, t.c.orange), tr("Adam moments + fp32 master copy", opt, t.c.red), tr("LoRA adapters (weights, grads, Adam)", adp, t.c.blue),
          { type: "scatter", mode: "text", x: cats, y: tot, text: tot.map(function (v) { return v.toFixed(v < 100 ? 1 : 0) + " GB"; }), textposition: "top center", textfont: { color: t.fg, size: 13 }, hoverinfo: "skip", showlegend: false }
        ];
        var ymax = tot[0] * 1.12;
        var gpus = [[24, "24 GB (consumer GPU)"], [80, "80 GB (H100)"]];
        out.set(m.n + ": " + (N / 1e9).toFixed(2) + "B parameters · LoRA r = " + rank + " trains " + fmtInt(lora) + " (" + (100 * lora / N).toFixed(2) + "%)" +
          "\nfull " + tot[0].toFixed(0) + " GB → LoRA " + tot[1].toFixed(1) + " GB → QLoRA " + tot[2].toFixed(1) + " GB  (plus activations)");
        return F.plot(stage, traces, {
          barmode: "stack", showlegend: true, legend: { orientation: "h", x: 0, y: 1.16, bgcolor: "rgba(0,0,0,0)", font: { size: 11 } },
          margin: { l: 56, r: 12, t: 46, b: 36 },
          yaxis: { title: { text: "memory (GB)" }, range: [0, ymax] },
          shapes: gpus.map(function (gp) { return { type: "line", xref: "paper", x0: 0, x1: 1, y0: gp[0], y1: gp[0], line: { color: t.muted, width: 1.2, dash: "dot" } }; }),
          annotations: gpus.map(function (gp) { return { xref: "paper", x: 1, y: gp[0], xanchor: "right", yanchor: "bottom", text: gp[1], showarrow: false, font: { size: 10.5, color: t.muted } }; })
        });
      }
      var c = F.controls();
      F.select(c, "model", [["8b", "Llama 3 8B"], ["70b", "Llama 3 70B"]], key, function (v) { key = v; draw(); });
      F.slider(c, "LoRA rank r", { min: 2, max: 8, step: 1, value: 4, format: function (v) { return String(Math.pow(2, v)); } }, function (v) { rank = Math.pow(2, v); draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c23-nf4", {
    title: "NF4 puts its 16 levels where normally distributed weights are",
    libs: ["plotly"],
    hint: "The histogram is 4,096 simulated weights drawn from a normal distribution, scaled per block of 64 by the block's largest |w| (absmax), as QLoRA does. Orange lines: the 16 NF4 levels. Grey lines: plain symmetric 4-bit levels (−7…7)/7. NF4 is denser near zero, where most weights live.",
    render: function (F) {
      var t = F.t;
      var NF4 = [-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1];
      var UNI = []; for (var q = -7; q <= 7; q++) UNI.push(q / 7);
      var show = "both";
      var r = F.rng(4), xs = [];
      for (var b = 0; b < 64; b++) {
        var blk = [], mx = 0;
        for (var i = 0; i < 64; i++) { var w = F.randn(r); blk.push(w); mx = Math.max(mx, Math.abs(w)); }
        blk.forEach(function (w2) { xs.push(w2 / mx); });
      }
      function mse(levels) {
        var s = 0;
        xs.forEach(function (x) {
          var best = Infinity;
          levels.forEach(function (l) { var e = (x - l) * (x - l); if (e < best) best = e; });
          s += best;
        });
        return s / xs.length;
      }
      var eN = mse(NF4), eU = mse(UNI);
      var stage = F.stage(320);
      function draw() {
        var shapes = [];
        if (show !== "uni") NF4.forEach(function (l) { shapes.push({ type: "line", x0: l, x1: l, y0: 0, y1: 1, yref: "paper", line: { color: t.c.orange, width: 2 } }); });
        if (show !== "nf4") UNI.forEach(function (l) { shapes.push({ type: "line", x0: l, x1: l, y0: 0, y1: 0.55, yref: "paper", line: { color: t.c.gray, width: 2, dash: "dot" } }); });
        out.set("mean squared rounding error on these weights:  NF4 " + eN.toFixed(5) + "   ·   uniform 4-bit " + eU.toFixed(5) +
          "   →  NF4 is " + (eU / eN).toFixed(2) + "× more accurate here, with the same 4 bits");
        return F.plot(stage, [
          { type: "histogram", x: xs, xbins: { start: -1, end: 1, size: 0.025 }, marker: { color: F.alpha(t.c.blue, 0.45), line: { color: F.alpha(t.c.blue, 0.8), width: 0.5 } }, hovertemplate: "%{x}: %{y} weights<extra></extra>" }
        ], {
          margin: { l: 52, r: 12, t: 10, b: 46 },
          xaxis: { title: { text: "weight ÷ block absmax" }, range: [-1.05, 1.05] },
          yaxis: { title: { text: "number of weights" } },
          shapes: shapes
        });
      }
      var c = F.controls();
      F.select(c, "levels", [["both", "NF4 and uniform"], ["nf4", "NF4 only"], ["uni", "uniform only"]], show, function (v) { show = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* =================================================================== Ch. 24 */

  Figs.define("c24-probe-steering", {
    title: "A concept as a direction: probe it, steer with it, ablate it",
    libs: ["plotly"],
    hint: "Toy 2-D “activations” for prompts with and without a concept (think: requests a chat model refuses vs ones it answers). The arrow r is the difference of the two class means; the dashed line is the probe's decision boundary. Slide “steer” to add α·r to the blue points; tick “ablate” to project r out of every point.",
    render: function (F) {
      var t = F.t;
      var r0 = F.rng(21), A = [], B = [], i;
      var muA = [1.3, 1.0], muB = [-1.1, -0.5];
      for (i = 0; i < 60; i++) {
        var u = F.randn(r0), v = F.randn(r0);
        A.push([muA[0] + 0.55 * u - 0.25 * v, muA[1] + 0.25 * u + 0.5 * v]);
        u = F.randn(r0); v = F.randn(r0);
        B.push([muB[0] + 0.55 * u - 0.25 * v, muB[1] + 0.25 * u + 0.5 * v]);
      }
      function m(P) { var s = [0, 0]; P.forEach(function (p) { s[0] += p[0]; s[1] += p[1]; }); return [s[0] / P.length, s[1] / P.length]; }
      var mA = m(A), mB = m(B);
      var dv = [mA[0] - mB[0], mA[1] - mB[1]], dn = Math.sqrt(dv[0] * dv[0] + dv[1] * dv[1]);
      var rr = [dv[0] / dn, dv[1] / dn];                         // unit direction r
      var thr = (rr[0] * (mA[0] + mB[0]) + rr[1] * (mA[1] + mB[1])) / 2;   // probe: r·x > thr → concept present
      var alpha = 0, ablate = false;
      var stage = F.stage(420);
      function tf(P, steer) {
        return P.map(function (p) {
          var q = [p[0] + steer * rr[0], p[1] + steer * rr[1]];
          if (ablate) { var s = rr[0] * q[0] + rr[1] * q[1]; q = [q[0] - s * rr[0], q[1] - s * rr[1]]; }
          return q;
        });
      }
      function draw() {
        var a = tf(A, 0), b = tf(B, alpha);
        var score = function (p) { return rr[0] * p[0] + rr[1] * p[1]; };
        var hitA = a.filter(function (p) { return score(p) > thr; }).length, hitB = b.filter(function (p) { return score(p) > thr; }).length;
        var acc = (hitA + (b.length - hitB)) / (a.length + b.length);
        // boundary line: points x with r·x = thr  →  x = thr·r + s·r⊥
        var perp = [-rr[1], rr[0]], L = 6;
        var bx = [thr * rr[0] - L * perp[0], thr * rr[0] + L * perp[0]], by = [thr * rr[1] - L * perp[1], thr * rr[1] + L * perp[1]];
        out.set("probe accuracy (concept present ⇔ r·x > threshold): " + Math.round(100 * acc) + "%" +
          (alpha !== 0 ? "   ·   steering α = " + F.fmt(alpha, 1) + ": " + hitB + " of " + b.length + " blue points now read as “concept present”" : "") +
          (ablate ? "\nablated: every point has r·x = 0, so the probe sees no difference (and a model reading this direction would lose the concept)" : ""));
        return F.plot(stage, [
          { x: a.map(function (p) { return p[0]; }), y: a.map(function (p) { return p[1]; }), mode: "markers", name: "concept present", marker: { color: F.alpha(t.c.red, 0.75), size: 7 }, hoverinfo: "skip" },
          { x: b.map(function (p) { return p[0]; }), y: b.map(function (p) { return p[1]; }), mode: "markers", name: "concept absent", marker: { color: F.alpha(t.c.blue, 0.75), size: 7 }, hoverinfo: "skip" },
          { x: bx, y: by, mode: "lines", name: "probe boundary", line: { color: t.muted, width: 1.5, dash: "dash" }, hoverinfo: "skip" }
        ], {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.1, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 44, r: 12, t: 30, b: 40 },
          xaxis: { range: [-4, 4.5], title: { text: "activation dim 1" }, zeroline: true, constrain: "domain" },
          yaxis: { range: [-3, 3.2], title: { text: "activation dim 2" }, scaleanchor: "x", zeroline: true, constrain: "domain" },
          annotations: [{ x: rr[0] * 2.2, y: rr[1] * 2.2, ax: 0, ay: 0, axref: "x", ayref: "y", xref: "x", yref: "y", showarrow: true, arrowhead: 3, arrowsize: 1.2, arrowwidth: 2.5, arrowcolor: t.c.green, text: "" },
            { x: rr[0] * 2.4, y: rr[1] * 2.4 + 0.1, text: "<b>r</b>", showarrow: false, font: { color: t.c.green, size: 15 } }]
        });
      }
      var c = F.controls();
      F.slider(c, "steer: add α·r to blue", { min: -1, max: 4, step: 0.1, value: 0 }, function (v) { alpha = v; draw(); });
      F.toggle(c, "ablate r (project it out)", false, function (on) { ablate = on; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* Trained with PyTorch: x ∈ R^5, feature i present with prob. 1 − S, value ~ U[0,1];
     x' = ReLU(WᵀW x + b), W ∈ R^{2×5}; loss Σ_i 0.9^i (x_i − x'_i)²; Adam, 6,000 steps,
     best of 8 seeds; rotated so feature 1 points up. After Elhage et al. (2022). */
  var SUP = [{"S":0.0,"x":[-0.0,1.0,-0.001,-0.012,-0.004],"y":[1.0,0.001,-0.004,-0.006,0.004],"b":[0.0,0.01,0.5,0.51,0.5],"loss":0.1835},{"S":0.3,"x":[-0.0,1.005,0.197,0.002,-0.022],"y":[1.008,0.032,-0.153,-0.003,-0.022],"b":[0.03,-0.09,0.31,0.35,0.36],"loss":0.2437},{"S":0.5,"x":[0.0,0.992,-0.011,-0.923,-0.007],"y":[0.995,0.003,-0.914,0.006,-0.015],"b":[0.09,0.09,0.12,0.12,0.25],"loss":0.2001},{"S":0.6,"x":[0.0,1.017,-0.008,-0.982,0.012],"y":[1.012,0.003,-0.98,-0.001,-0.01],"b":[0.04,0.04,0.05,0.05,0.19],"loss":0.1497},{"S":0.7,"x":[0.0,1.013,0.011,-1.003,-0.006],"y":[1.021,0.003,-0.998,-0.009,0.005],"b":[0.02,0.01,0.02,0.02,0.16],"loss":0.1012},{"S":0.8,"x":[-0.0,1.015,-0.001,-1.005,0.005],"y":[1.007,-0.002,-1.01,-0.001,-0.006],"b":[0.01,0.01,0.0,0.01,0.11],"loss":0.0601},{"S":0.85,"x":[-0.0,0.544,1.031,-1.003,-0.633],"y":[1.093,-0.916,0.266,0.305,-0.779],"b":[-0.17,-0.17,-0.14,-0.17,-0.15],"loss":0.041},{"S":0.9,"x":[0.0,0.677,-0.624,-1.053,1.015],"y":[1.125,-0.877,-0.896,0.317,0.334],"b":[-0.22,-0.22,-0.2,-0.21,-0.2],"loss":0.0214},{"S":0.95,"x":[0.0,1.089,0.632,-1.075,-0.682],"y":[1.136,0.323,-0.943,0.333,-0.885],"b":[-0.25,-0.24,-0.25,-0.24,-0.25],"loss":0.0073},{"S":0.99,"x":[0.0,0.667,1.112,-1.106,-0.69],"y":[1.165,-0.947,0.364,0.345,-0.924],"b":[-0.29,-0.26,-0.26,-0.27,-0.27],"loss":0.0008}];

  Figs.define("c24-superposition", {
    title: "Superposition: 5 features squeezed into 2 dimensions",
    libs: ["plotly"],
    hint: "Toy model after Elhage et al. (2022), trained for this page: 5 features, 2 hidden dimensions, feature importance 1, 0.9, 0.81, … Each arrow is where one feature is written in the 2-D hidden space. Slide the sparsity up: dense features get one dimension each; sparse features get packed in as antipodal pairs, then a pentagon.",
    render: function (F) {
      var t = F.t;
      var idx = 7;
      var stage = F.stage(400);
      var cols = [t.c.blue, t.c.orange, t.c.green, t.c.red, t.c.purple];
      function draw() {
        var d = SUP[idx], ann = [], n = 0, rep = [];
        for (var i = 0; i < 5; i++) {
          var x = d.x[i], y = d.y[i], norm = Math.sqrt(x * x + y * y);
          if (norm > 0.5) { n++; rep.push(i + 1); }
          if (norm > 0.08) {
            ann.push({ x: x, y: y, ax: 0, ay: 0, axref: "x", ayref: "y", xref: "x", yref: "y", showarrow: true, arrowhead: 3, arrowsize: 1, arrowwidth: 3, arrowcolor: cols[i], text: "" });
            ann.push({ x: x * 1.2, y: y * 1.2, text: "<b>" + (i + 1) + "</b>", showarrow: false, font: { color: cols[i], size: 14 } });
          }
        }
        var circ = F.linspace(0, 2 * Math.PI, 100);
        var cosines = [];
        for (var a = 0; a < 5; a++) for (var b2 = a + 1; b2 < 5; b2++) {
          var na = Math.hypot(d.x[a], d.y[a]), nb = Math.hypot(d.x[b2], d.y[b2]);
          if (na > 0.5 && nb > 0.5) cosines.push((d.x[a] * d.x[b2] + d.y[a] * d.y[b2]) / (na * nb));
        }
        var worst = cosines.length ? Math.max.apply(null, cosines) : 0;
        out.set("sparsity S = " + d.S + " (each feature is zero " + Math.round(d.S * 100) + "% of the time) → " + n + " of 5 features represented: " + rep.join(", ") +
          "\nlargest positive overlap (cosine) between represented features: " + (n > 1 ? worst.toFixed(2) : "–") + "   ·   reconstruction loss " + d.loss);
        return F.plot(stage, [
          { x: circ.map(Math.cos), y: circ.map(Math.sin), mode: "lines", line: { color: t.faint, width: 1, dash: "dot" }, hoverinfo: "skip" },
          { x: [0], y: [0], mode: "markers", marker: { color: t.muted, size: 5 }, hoverinfo: "skip" }
        ], {
          margin: { l: 40, r: 12, t: 10, b: 40 },
          xaxis: { range: [-1.6, 1.6], title: { text: "hidden dim 1" }, zeroline: false, constrain: "domain" },
          yaxis: { range: [-1.5, 1.6], title: { text: "hidden dim 2" }, scaleanchor: "x", zeroline: false, constrain: "domain" },
          annotations: ann
        });
      }
      var c = F.controls();
      F.slider(c, "sparsity S", { min: 0, max: SUP.length - 1, step: 1, value: idx, format: function (v) { return String(SUP[v].S); } }, function (v) { idx = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });
})();
