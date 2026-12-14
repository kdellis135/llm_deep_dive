/* Figures for Part II · Neural networks (Ch. 6–9). See AUTHORING.md §5.
 *   c6-neuron          D3      one neuron: weighted sum + activation, and its line in input space
 *   c6-xor             D3      a hidden layer moves the XOR points so one line separates them
 *   c6-relu-sum        Plotly  universal approximation as a sum of ReLU kinks
 *   c7-graph           D3      a computation graph: forward values, then backward gradients
 *   c7-flops           D3      where "6N FLOPs per token" comes from (+ checkpointing)
 *   c7-memory          Plotly  activation memory over one training step, with/without checkpointing
 *   c8-depth-stats     Plotly  activation and gradient scale per layer vs. init scale
 *   c8-norm-axes       D3      BatchNorm vs LayerNorm vs RMSNorm: which numbers share statistics
 *   c8-residual        Plotly  gradient reaching each layer, plain vs residual network
 *   c8-loss-doctor     Plotly  "diagnose this loss curve" (illustrative curves)
 *   c9-bigram          Plotly  character bigram counts/probabilities on a real sentence
 *   c9-rnn             D3      an RNN unrolled through time, and its vanishing gradient
 *   c9-teacher-forcing D3      inputs vs shifted targets, and the causal mask              */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ---------------------------------------------------------------- helpers */
  var uid = 0;
  function sigm(z) { return 1 / (1 + Math.exp(-z)); }
  function relu(z) { return z > 0 ? z : 0; }
  function sub(s) { return String(s).replace(/[0-9]/g, function (d) { return "₀₁₂₃₄₅₆₇₈₉"[+d]; }); }
  /* A D3 stage that keeps its aspect ratio (W:H) at any width. */
  function ratioStage(F, parent, W, H) {
    var s = F.el("div", "fig-stage", null, parent || F.body);
    s.style.height = "auto";
    s.style.aspectRatio = W + " / " + H;
    return s;
  }
  function clipRect(svg, x, y, w, h) {
    var id = "nnclip" + (++uid);
    svg.append("defs").append("clipPath").attr("id", id)
      .append("rect").attr("x", x).attr("y", y).attr("width", w).attr("height", h);
    return "url(#" + id + ")";
  }
  function arrowMarker(svg, color, name) {
    var id = "nnarr" + (++uid);
    svg.select("defs").empty() && svg.append("defs");
    svg.select("defs").append("marker").attr("id", id).attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5)
      .attr("markerUnits", "userSpaceOnUse").attr("markerWidth", 11).attr("markerHeight", 11).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", color);
    return "url(#" + id + ")";
  }
  function label(g, x, y, text, o) {
    o = o || {};
    return g.append("text").attr("x", x).attr("y", y).attr("text-anchor", o.anchor || "middle")
      .attr("font-size", o.size || 12).attr("font-weight", o.weight || 400)
      .attr("font-family", o.mono ? F_MONO : null)
      .attr("fill", o.color).text(text);
  }
  var F_MONO = "JetBrains Mono, ui-monospace, Consolas, monospace";

  /* ======================================================== Chapter 6 */

  var ACT6 = {
    sigmoid: { f: sigm, lo: 0, hi: 1, mid: 0.5, name: "σ", long: "sigmoid" },
    tanh: { f: Math.tanh, lo: -1, hi: 1, mid: 0, name: "tanh", long: "tanh" },
    relu: { f: relu, lo: 0, hi: 4, mid: 0, name: "ReLU", long: "ReLU" }
  };

  Figs.define("c6-neuron", {
    title: "One neuron: a weighted sum, then a squashing function",
    libs: ["d3"],
    hint: "Drag the orange point x in the right panel, or change the weights. The shading is the neuron's output for every input (blue = high, orange = low); the dashed line is where z = 0, and the arrow is the weight vector w.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var st = { x1: 2, x2: 1, w1: 0.6, w2: -0.4, b: 0.1, act: "sigmoid" };
      var row = F.el("div", "fig-row", null, F.body);
      var LW = 500, LH = 300, RW = 300, RH = 300;
      var left = ratioStage(F, row, LW, LH), right = ratioStage(F, row, RW, RH);
      left.style.flex = "1.55 1 18rem"; right.style.flex = "1 1 13rem";
      var sl = F.svg(left, LW, LH), sr = F.svg(right, RW, RH);

      /* ---- left: the neuron diagram */
      var N1 = { x: 52, y: 78 }, N2 = { x: 52, y: 202 }, S = { x: 200, y: 140 }, BOX = { x: 268, y: 82, w: 118, h: 116 };
      var gE = sl.append("g"), gN = sl.append("g"), gB = sl.append("g"), gO = sl.append("g");
      var e1 = gE.append("line").attr("x1", N1.x + 26).attr("y1", N1.y).attr("x2", S.x - 30).attr("y2", S.y - 8);
      var e2 = gE.append("line").attr("x1", N2.x + 26).attr("y1", N2.y).attr("x2", S.x - 30).attr("y2", S.y + 8);
      var l1 = label(gE, 116, 84, "", { size: 12.5, mono: true, color: t.fg });
      var l2 = label(gE, 116, 212, "", { size: 12.5, mono: true, color: t.fg });
      [N1, N2].forEach(function (n, i) {
        gN.append("circle").attr("cx", n.x).attr("cy", n.y).attr("r", 26).attr("fill", t.panel).attr("stroke", t.c.orange).attr("stroke-width", 2);
        label(gN, n.x, n.y - 34, i ? "input x₂" : "input x₁", { size: 12, color: t.muted });
      });
      var v1 = label(gN, N1.x, N1.y + 5, "", { size: 14, mono: true, color: t.fg, weight: 600 });
      var v2 = label(gN, N2.x, N2.y + 5, "", { size: 14, mono: true, color: t.fg, weight: 600 });
      gN.append("circle").attr("cx", S.x).attr("cy", S.y).attr("r", 30).attr("fill", t.panel).attr("stroke", t.c.purple).attr("stroke-width", 2);
      label(gN, S.x, S.y + 8, "Σ", { size: 24, color: t.c.purple, weight: 600 });
      label(gN, S.x, S.y - 40, "weighted sum", { size: 12, color: t.muted });
      var lb = label(gN, S.x, S.y + 50, "", { size: 12.5, mono: true, color: t.fg });
      var lz = label(gN, S.x, S.y + 68, "", { size: 13, mono: true, color: t.c.purple, weight: 700 });
      var mk = arrowMarker(sl, t.muted);
      gN.append("line").attr("x1", S.x + 30).attr("y1", S.y).attr("x2", BOX.x - 4).attr("y2", S.y)
        .attr("stroke", t.muted).attr("stroke-width", 1.6).attr("marker-end", mk);
      // activation box with a mini plot of phi
      gB.append("rect").attr("x", BOX.x).attr("y", BOX.y).attr("width", BOX.w).attr("height", BOX.h).attr("rx", 8)
        .attr("fill", t.panel).attr("stroke", t.c.blue).attr("stroke-width", 2);
      var lAct = label(gB, BOX.x + BOX.w / 2, BOX.y - 10, "", { size: 12, color: t.muted });
      var zx = d3.scaleLinear().domain([-4, 4]).range([BOX.x + 8, BOX.x + BOX.w - 8]);
      var zy = d3.scaleLinear().range([BOX.y + BOX.h - 10, BOX.y + 10]);
      var axZ = gB.append("line").attr("stroke", t.faint);
      var curve = gB.append("path").attr("fill", "none").attr("stroke", t.c.blue).attr("stroke-width", 2.2);
      var guide = gB.append("line").attr("stroke", t.c.purple).attr("stroke-dasharray", "3 3");
      var dot = gB.append("circle").attr("r", 5).attr("fill", t.c.purple).attr("stroke", t.bg).attr("stroke-width", 1.5);
      gO.append("line").attr("x1", BOX.x + BOX.w + 2).attr("y1", S.y).attr("x2", BOX.x + BOX.w + 26).attr("y2", S.y)
        .attr("stroke", t.muted).attr("stroke-width", 1.6).attr("marker-end", mk);
      label(gO, BOX.x + BOX.w + 30, S.y - 16, "output", { size: 12, color: t.muted, anchor: "start" });
      var lout = label(gO, BOX.x + BOX.w + 30, S.y + 5, "", { size: 14, mono: true, color: t.c.blue, weight: 700, anchor: "start" });
      var lsum = label(gO, LW / 2, LH - 14, "", { size: 12.5, mono: true, color: t.fg });

      /* ---- right: input space */
      var m = 26, sx = d3.scaleLinear().domain([-3, 3]).range([m, RW - 8]), sy = d3.scaleLinear().domain([-3, 3]).range([RH - m, 8]);
      var clip = clipRect(sr, sx(-3), sy(3), sx(3) - sx(-3), sy(-3) - sy(3));
      var gH = sr.append("g").attr("clip-path", clip), gA = sr.append("g"), gL = sr.append("g").attr("clip-path", clip), gP = sr.append("g");
      var NC = 30, cw = (sx(3) - sx(-3)) / NC, ch = (sy(-3) - sy(3)) / NC, cells = [];
      for (var i = 0; i < NC; i++) for (var j = 0; j < NC; j++) cells.push({ i: i, j: j, x1: -3 + (i + 0.5) * 6 / NC, x2: 3 - (j + 0.5) * 6 / NC });
      var rects = gH.selectAll("rect").data(cells).enter().append("rect")
        .attr("x", function (c) { return sx(-3) + c.i * cw; }).attr("y", function (c) { return sy(3) + c.j * ch; })
        .attr("width", cw + 0.5).attr("height", ch + 0.5);
      gA.append("line").attr("x1", sx(-3)).attr("x2", sx(3)).attr("y1", sy(0)).attr("y2", sy(0)).attr("stroke", t.faint);
      gA.append("line").attr("x1", sx(0)).attr("x2", sx(0)).attr("y1", sy(-3)).attr("y2", sy(3)).attr("stroke", t.faint);
      [-2, -1, 1, 2].forEach(function (v) {
        label(gA, sx(v), sy(0) + 13, String(v).replace("-", "−"), { size: 9.5, color: t.muted });
        label(gA, sx(0) - 5, sy(v) + 3, String(v).replace("-", "−"), { size: 9.5, color: t.muted, anchor: "end" });
      });
      label(gA, sx(3) - 4, sy(0) - 6, "x₁", { size: 12, color: t.fg, anchor: "end" });
      label(gA, sx(0) + 6, sy(3) + 12, "x₂", { size: 12, color: t.fg, anchor: "start" });
      var zline = gL.append("line").attr("stroke", t.fg).attr("stroke-width", 1.6).attr("stroke-dasharray", "6 4");
      var foot = gL.append("line").attr("stroke", t.c.purple).attr("stroke-width", 1.4).attr("stroke-dasharray", "2 3");
      var wm = arrowMarker(sr, t.c.purple);
      var warr = gL.append("line").attr("stroke", t.c.purple).attr("stroke-width", 2.4).attr("marker-end", wm);
      var wlab = gL.append("text").attr("font-size", 12.5).attr("font-weight", 700).attr("fill", t.c.purple).text("w");
      var px = gP.append("circle").attr("r", 8).attr("fill", t.c.orange).attr("stroke", t.bg).attr("stroke-width", 2).style("cursor", "grab");
      var plab = gP.append("text").attr("font-size", 12).attr("font-weight", 600).attr("fill", t.fg).text("x");

      function shade(v, A) {
        if (v >= A.mid) return F.alpha(t.c.blue, 0.06 + 0.5 * Math.min(1, (v - A.mid) / (A.hi - A.mid)));
        return F.alpha(t.c.orange, 0.06 + 0.5 * Math.min(1, (A.mid - v) / (A.mid - A.lo)));
      }
      function draw() {
        var A = ACT6[st.act];
        var z = st.w1 * st.x1 + st.w2 * st.x2 + st.b, a = A.f(z), wn = Math.hypot(st.w1, st.w2);
        // left
        [[e1, st.w1], [e2, st.w2]].forEach(function (p) {
          p[0].attr("stroke", p[1] >= 0 ? t.c.blue : t.c.red).attr("stroke-width", 1 + 3 * Math.abs(p[1])).attr("opacity", 0.85);
        });
        l1.text("w₁ = " + F.fmt(st.w1, 2)); l2.text("w₂ = " + F.fmt(st.w2, 2));
        v1.text(F.fmt(st.x1, 2)); v2.text(F.fmt(st.x2, 2));
        lb.text("+ b = " + F.fmt(st.b, 2));
        lz.text("z = " + F.fmt(z, 2));
        lAct.text("activation φ = " + A.long);
        zy.domain([A.lo - 0.08 * (A.hi - A.lo), A.hi + 0.08 * (A.hi - A.lo)]);
        axZ.attr("x1", zx(-4)).attr("x2", zx(4)).attr("y1", zy(0)).attr("y2", zy(0));
        curve.attr("d", d3.line()(F.linspace(-4, 4, 81).map(function (u) { return [zx(u), zy(Math.min(A.hi, A.f(u)))]; })));
        var zc = Math.max(-4, Math.min(4, z)), ac = Math.min(A.hi, A.f(zc));
        guide.attr("x1", zx(zc)).attr("x2", zx(zc)).attr("y1", zy(A.lo)).attr("y2", zy(ac));
        dot.attr("cx", zx(zc)).attr("cy", zy(ac));
        lout.text("a = " + F.fmt(a, 3));
        lsum.text("z = " + F.fmt(st.w1, 2) + "·" + F.fmt(st.x1, 2) + " + (" + F.fmt(st.w2, 2) + ")·" + F.fmt(st.x2, 2) + " + " + F.fmt(st.b, 2) + " = " + F.fmt(z, 3));
        // right
        rects.attr("fill", function (c) { return shade(A.f(st.w1 * c.x1 + st.w2 * c.x2 + st.b), A); });
        if (wn > 1e-6) {
          var p0 = [-st.b * st.w1 / (wn * wn), -st.b * st.w2 / (wn * wn)], dir = [-st.w2 / wn, st.w1 / wn];
          zline.attr("visibility", "visible").attr("x1", sx(p0[0] - 12 * dir[0])).attr("y1", sy(p0[1] - 12 * dir[1]))
            .attr("x2", sx(p0[0] + 12 * dir[0])).attr("y2", sy(p0[1] + 12 * dir[1]));
          warr.attr("visibility", "visible").attr("x1", sx(0)).attr("y1", sy(0)).attr("x2", sx(st.w1)).attr("y2", sy(st.w2));
          wlab.attr("visibility", "visible").attr("x", sx(st.w1 * 1.12) + 4).attr("y", sy(st.w2 * 1.12) + 4);
          var k = z / (wn * wn);
          foot.attr("visibility", "visible").attr("x1", sx(st.x1)).attr("y1", sy(st.x2)).attr("x2", sx(st.x1 - k * st.w1)).attr("y2", sy(st.x2 - k * st.w2));
        } else { zline.attr("visibility", "hidden"); warr.attr("visibility", "hidden"); wlab.attr("visibility", "hidden"); foot.attr("visibility", "hidden"); }
        px.attr("cx", sx(st.x1)).attr("cy", sy(st.x2));
        plab.attr("x", sx(st.x1) + 11).attr("y", sy(st.x2) - 9);
        out.set("z = w·x + b = " + F.fmt(z, 3) + "      a = " + A.name + "(z) = " + F.fmt(a, 3) +
          "\nsigned distance of x from the dashed line:  z / ‖w‖ = " + (wn > 1e-6 ? F.fmt(z / wn, 3) : "undefined (w = 0)") +
          (z >= 0 ? "   (on the side w points to)" : "   (on the far side)"));
      }
      px.call(d3.drag().on("start", function () { px.style("cursor", "grabbing"); }).on("drag", function (ev) {
        var p = d3.pointer(ev, sr.node());
        st.x1 = Math.round(Math.max(-3, Math.min(3, sx.invert(p[0]))) * 10) / 10;
        st.x2 = Math.round(Math.max(-3, Math.min(3, sy.invert(p[1]))) * 10) / 10;
        draw();
      }).on("end", function () { px.style("cursor", "grab"); }));

      var c = F.controls();
      var fmt2 = function (v) { return F.fmt(v, 1); };
      F.slider(c, "w₁", { min: -2, max: 2, step: 0.1, value: st.w1, format: fmt2 }, function (v) { st.w1 = v; draw(); });
      F.slider(c, "w₂", { min: -2, max: 2, step: 0.1, value: st.w2, format: fmt2 }, function (v) { st.w2 = v; draw(); });
      F.slider(c, "b", { min: -2, max: 2, step: 0.1, value: st.b, format: fmt2 }, function (v) { st.b = v; draw(); });
      F.select(c, "φ", [["sigmoid", "sigmoid"], ["tanh", "tanh"], ["relu", "ReLU"]], st.act, function (v) { st.act = v; draw(); });
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c6-xor", {
    title: "A hidden layer moves the points so that one straight line can separate them",
    libs: ["d3"],
    hint: "Drag the purple probe in the left panel and watch where the hidden layer sends it. Orange points should output 1, blue points 0. Every input lands on the bent grey line on the right.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var row = F.el("div", "fig-row", null, F.body);
      var W = 300, H = 300;
      var sL = F.svg(ratioStage(F, row, W, H), W, H), sR = F.svg(ratioStage(F, row, W, H), W, H);
      var C1 = t.c.orange, C0 = t.c.blue, PR = t.c.purple;
      var probe = [0.3, 0.9];
      var PTS = [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]];
      function hid(x) { var s = x[0] + x[1]; return [relu(s), relu(s - 1)]; }
      function yOf(h) { return h[0] - 2 * h[1]; }

      // ---- left: input space
      var ax = d3.scaleLinear().domain([-0.5, 1.75]).range([34, W - 10]), ay = d3.scaleLinear().domain([-0.5, 1.75]).range([H - 30, 14]);
      var clipL = clipRect(sL, ax(-0.5), ay(1.75), ax(1.75) - ax(-0.5), ay(-0.5) - ay(1.75));
      label(sL, W / 2 + 12, 11, "input space (x₁, x₂)", { size: 12, color: t.muted, weight: 600 });
      var gl = sL.append("g").attr("clip-path", clipL);
      gl.append("rect").attr("x", ax(-0.5)).attr("y", ay(1.75)).attr("width", ax(1.75) - ax(-0.5)).attr("height", ay(-0.5) - ay(1.75)).attr("fill", t.panel);
      gl.append("polygon").attr("points", [[-4, 4.5], [4.5, -4], [5.5, -4], [-4, 5.5]].map(function (p) { return ax(p[0]) + "," + ay(p[1]); }).join(" "))
        .attr("fill", F.alpha(C1, 0.16));
      [[0.5, C1, ""], [1.5, C1, ""]].forEach(function (d) {
        gl.append("line").attr("x1", ax(-4)).attr("y1", ay(d[0] + 4)).attr("x2", ax(d[0] + 4)).attr("y2", ay(-4)).attr("stroke", d[1]).attr("stroke-width", 1.6);
      });
      [[0, "h₁ switches on"], [1, "h₂ switches on"]].forEach(function (d) {
        gl.append("line").attr("x1", ax(-4)).attr("y1", ay(d[0] + 4)).attr("x2", ax(d[0] + 4)).attr("y2", ay(-4))
          .attr("stroke", t.muted).attr("stroke-dasharray", "4 4");
      });
      function along(x, y, txt, col, w, size) {   // a label parallel to the line x1 + x2 = x + y, just above it
        label(sL, ax(x), ay(y) - 5, txt, { size: size || 10, color: col, weight: w || 400 }).attr("transform", "rotate(45," + ax(x) + "," + ay(y) + ")");
      }
      along(0.27, -0.27, "h₁ switches on", t.muted, 400, 9);
      along(1.27, -0.27, "h₂ switches on", t.muted, 400, 9);
      along(1.3, -0.05, "output-1 band", C1, 600);
      [0, 1].forEach(function (v) {
        label(sL, ax(v), ay(-0.5) + 13, String(v), { size: 10, color: t.muted });
        label(sL, ax(-0.5) - 5, ay(v) + 3, String(v), { size: 10, color: t.muted, anchor: "end" });
      });
      label(sL, ax(1.75) - 2, ay(-0.5) + 13, "x₁", { size: 12, color: t.fg, anchor: "end" });
      label(sL, ax(-0.5) - 6, ay(1.75) + 10, "x₂", { size: 12, color: t.fg, anchor: "end" });
      PTS.forEach(function (p) {
        sL.append("circle").attr("cx", ax(p[0])).attr("cy", ay(p[1])).attr("r", 8).attr("fill", p[2] ? C1 : C0).attr("stroke", t.bg).attr("stroke-width", 2);
        var o00 = !p[0] && !p[1];   // (0,0): label below-left, off the dashed line
        label(sL, ax(p[0]) + (o00 ? -10 : p[0] ? -12 : 12), ay(p[1]) + (o00 ? 17 : p[1] ? -11 : 19), "(" + p[0] + "," + p[1] + ")", { size: 10.5, color: t.fg, mono: true, anchor: o00 ? "end" : "middle" });
      });
      var pL = sL.append("circle").attr("r", 7).attr("fill", PR).attr("stroke", t.bg).attr("stroke-width", 2).style("cursor", "grab");

      // ---- right: hidden space
      var bx = d3.scaleLinear().domain([-0.35, 2.75]).range([34, W - 10]), by = d3.scaleLinear().domain([-0.35, 1.7]).range([H - 30, 14]);
      var clipR = clipRect(sR, bx(-0.35), by(1.7), bx(2.75) - bx(-0.35), by(-0.35) - by(1.7));
      label(sR, W / 2 + 12, 11, "hidden space (h₁, h₂)", { size: 12, color: t.muted, weight: 600 });
      var gr = sR.append("g").attr("clip-path", clipR);
      gr.append("rect").attr("x", bx(-0.35)).attr("y", by(1.7)).attr("width", bx(2.75) - bx(-0.35)).attr("height", by(-0.35) - by(1.7)).attr("fill", t.panel);
      // side of the line h1 - 2 h2 > 0.5 (output 1)
      gr.append("polygon").attr("points", [[0.5 - 2 * 4, -4], [0.5 + 2 * 4, 4], [10, 4], [10, -4]].map(function (p) { return bx(p[0]) + "," + by(p[1]); }).join(" "))
        .attr("fill", F.alpha(C1, 0.16));
      gr.append("line").attr("x1", bx(-1)).attr("y1", by(-0.75)).attr("x2", bx(4)).attr("y2", by(1.75)).attr("stroke", C1).attr("stroke-width", 2);
      gr.append("path").attr("d", d3.line()([[0, 0], [1, 0], [3.5, 2.5]].map(function (p) { return [bx(p[0]), by(p[1])]; })))
        .attr("fill", "none").attr("stroke", t.faint).attr("stroke-width", 7).attr("stroke-linecap", "round");
      var ang = Math.atan2(by(0) - by(0.5), bx(1) - bx(0)) * 180 / Math.PI;   // on-screen angle of the line (slope 1/2)
      label(sR, bx(2.0), by(0.75) - 6, "one straight line", { size: 10.5, color: C1, weight: 600 }).attr("transform", "rotate(" + (-ang) + "," + bx(2.0) + "," + (by(0.75) - 6) + ")");
      [0, 1, 2].forEach(function (v) { label(sR, bx(v), by(-0.35) + 13, String(v), { size: 10, color: t.muted }); });
      [0, 1].forEach(function (v) { label(sR, bx(-0.35) - 5, by(v) + 3, String(v), { size: 10, color: t.muted, anchor: "end" }); });
      label(sR, bx(2.75) - 2, by(-0.35) + 13, "h₁", { size: 12, color: t.fg, anchor: "end" });
      label(sR, bx(-0.35) - 6, by(1.7) + 10, "h₂", { size: 12, color: t.fg, anchor: "end" });
      [[[0, 0], C0, "from (0,0)", 4, -14], [[1, 0], C1, "from (1,0) and (0,1)", 8, 24], [[2, 1], C0, "from (1,1)", -2, -14]].forEach(function (d) {
        sR.append("circle").attr("cx", bx(d[0][0])).attr("cy", by(d[0][1])).attr("r", 8).attr("fill", d[1]).attr("stroke", t.bg).attr("stroke-width", 2);
        label(sR, bx(d[0][0]) + d[3], by(d[0][1]) + d[4], d[2], { size: 10.5, color: t.fg });
      });
      var pR = sR.append("circle").attr("r", 7).attr("fill", PR).attr("stroke", t.bg).attr("stroke-width", 2);

      function draw() {
        var h = hid(probe), y = yOf(h);
        pL.attr("cx", ax(probe[0])).attr("cy", ay(probe[1]));
        pR.attr("cx", bx(Math.min(2.75, h[0]))).attr("cy", by(Math.min(1.7, h[1])));
        out.set("x = (" + F.fmt(probe[0], 2) + ", " + F.fmt(probe[1], 2) + ")   →   h = (ReLU(x₁+x₂), ReLU(x₁+x₂−1)) = (" +
          F.fmt(h[0], 2) + ", " + F.fmt(h[1], 2) + ")\n→   y = h₁ − 2h₂ = " + F.fmt(y, 2) + "   →   " + (y > 0.5 ? "class 1 (y > 0.5)" : "class 0 (y ≤ 0.5)"));
      }
      pL.call(d3.drag().on("drag", function (ev) {
        var p = d3.pointer(ev, sL.node());
        probe = [Math.max(-0.5, Math.min(1.75, ax.invert(p[0]))), Math.max(-0.5, Math.min(1.75, ay.invert(p[1])))];
        probe = probe.map(function (v) { return Math.round(v * 20) / 20; });
        draw();
      }));
      var k = 0;
      var c = F.controls();
      F.button(c, "Jump to the next XOR point ▸", function () { probe = PTS[k % 4].slice(0, 2); k++; draw(); }).className = "primary";
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c6-relu-sum", {
    title: "Universal approximation: adding ReLUs, one kink at a time",
    libs: ["plotly"],
    hint: "Move the slider to add hidden units: each ReLU adds one kink, and the worst-case error shrinks. Tick “show each ReLU” to see the pieces being added up (the constructive proof below, drawn).",
    render: function (F) {
      var t = F.t;
      var TG = {
        wave: { f: function (x) { return Math.sin(2 * Math.PI * x); }, name: "sin(2πx)" },
        bump: { f: function (x) { return Math.exp(-30 * (x - 0.5) * (x - 0.5)); }, name: "a bump" },
        square: { f: function (x) { return x * x; }, name: "x²" }
      };
      var st = { m: 4, tg: "wave", parts: false };
      var stage = F.stage(340);
      var xs = F.linspace(0, 1, 401);
      function build() {
        var f = TG[st.tg].f, m = st.m, knots = F.linspace(0, 1, m + 1), s = [], c = [];
        for (var k = 1; k <= m; k++) s.push((f(knots[k]) - f(knots[k - 1])) * m);
        c.push(s[0]);
        for (k = 1; k < m; k++) c.push(s[k] - s[k - 1]);
        var p = xs.map(function (x) { var v = f(0); for (var k = 0; k < m; k++) v += c[k] * relu(x - knots[k]); return v; });
        return { f: f, knots: knots, c: c, p: p };
      }
      function clean(v) { return Math.abs(v) < 1e-9 ? 0 : v; }
      function draw() {
        var B = build(), fx = xs.map(B.f);
        var err = 0; for (var i = 0; i < xs.length; i++) err = Math.max(err, Math.abs(fx[i] - B.p[i]));
        var lo = Math.min.apply(null, fx), hi = Math.max.apply(null, fx), pad = 0.25 * (hi - lo) + 0.1;
        var tr = [];
        if (st.parts) {
          B.c.forEach(function (ck, k) {
            tr.push({ x: xs, y: xs.map(function (x) { return ck * relu(x - B.knots[k]); }), mode: "lines", name: "one ReLU term c·ReLU(x − t)", showlegend: k === 0, legendgroup: "parts", line: { color: F.alpha(t.c.blue, 0.55), width: 1.2 }, hoverinfo: "skip" });
          });
        }
        tr.push({ x: xs, y: fx, mode: "lines", name: "target f(x)", line: { color: t.muted, width: 2.5, dash: "dot" }, hovertemplate: "f(%{x:.2f}) = %{y:.3f}<extra></extra>" });
        tr.push({ x: xs, y: B.p, mode: "lines", name: "network p(x)", line: { color: t.c.orange, width: 3 }, hovertemplate: "p(%{x:.2f}) = %{y:.3f}<extra></extra>" });
        tr.push({ x: B.knots, y: B.knots.map(B.f), mode: "markers", name: "kinks", marker: { color: t.c.orange, size: 7, line: { color: t.bg, width: 1.5 } }, hoverinfo: "skip" });
        out.set(st.m + " hidden ReLU unit" + (st.m > 1 ? "s" : "") + "    worst-case error max|f − p| = " + F.fmt(err, 4) +
          "\np(x) = " + F.fmt(clean(B.f(0)), 2) + B.c.slice(0, 3).map(function (ck, k) { ck = clean(ck); return (ck < 0 ? " − " : " + ") + F.fmt(Math.abs(ck), 2) + "·ReLU(x − " + F.fmt(B.knots[k], 2) + ")"; }).join("") + (st.m > 3 ? " + …" : ""));
        return F.plot(stage, tr, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.1 },
          margin: { t: 30 },
          xaxis: { title: { text: "x" }, range: [0, 1] }, yaxis: { title: { text: "output" }, range: [lo - pad, hi + pad] }
        });
      }
      var c = F.controls();
      F.slider(c, "hidden units m", { min: 1, max: 40, step: 1, value: st.m, format: function (v) { return String(v); } }, function (v) { st.m = v; draw(); });
      F.select(c, "target", [["wave", "sin(2πx)"], ["bump", "a bump"], ["square", "x²"]], st.tg, function (v) { st.tg = v; draw(); });
      F.toggle(c, "show each ReLU", false, function (v) { st.parts = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* ======================================================== Chapter 7 */

  /* Computation graphs: node = value box or op circle; steps fill in data (forward) and grads (backward). */
  var GRAPHS7 = {
    tanh: {
      name: "L = tanh(a·b + c)",
      W: 800, H: 300,
      nodes: {
        a: { v: true, x: 75, y: 70, label: "a", data: 2 }, b: { v: true, x: 75, y: 180, label: "b", data: -3 },
        mul: { x: 200, y: 125, label: "×" }, e: { v: true, x: 310, y: 125, label: "e" },
        c: { v: true, x: 310, y: 245, label: "c", data: 10 }, add: { x: 430, y: 185, label: "+" },
        d: { v: true, x: 540, y: 185, label: "d" }, tanh: { x: 642, y: 185, label: "tanh" }, L: { v: true, x: 735, y: 185, label: "L" }
      },
      edges: [["a", "mul"], ["b", "mul"], ["mul", "e"], ["e", "add"], ["c", "add"], ["add", "d"], ["d", "tanh"], ["tanh", "L"]],
      steps: [
        { text: "Start: the inputs a = 2, b = −3, c = 10 are known. Press “Next step” to run the forward pass." },
        { fwd: true, on: ["mul", "e"], edges: [0, 1, 2], data: { e: -6 }, text: "Forward 1:  e = a·b = 2·(−3) = −6" },
        { fwd: true, on: ["add", "d"], edges: [3, 4, 5], data: { d: 4 }, text: "Forward 2:  d = e + c = −6 + 10 = 4" },
        { fwd: true, on: ["tanh", "L"], edges: [6, 7], data: { L: Math.tanh(4) }, text: "Forward 3:  L = tanh(d) = tanh(4) ≈ 0.99933.  The forward pass is done; every value is stored." },
        { on: ["L"], grad: { L: 1 }, text: "Backward 0 (seed):  L̄ = ∂L/∂L = 1.  From here on, a bar means “gradient of L with respect to this value”." },
        { on: ["tanh", "d"], edges: [6, 7], grad: { d: 1 - Math.tanh(4) * Math.tanh(4) }, text: "Backward 1:  d̄ = L̄ · (1 − tanh²d) = 1 · (1 − 0.99933²) ≈ 0.001341   (local derivative of tanh, which needs the stored d)" },
        { on: ["add", "e", "c"], edges: [3, 4, 5], grad: { e: 1 - Math.tanh(4) * Math.tanh(4), c: 1 - Math.tanh(4) * Math.tanh(4) }, text: "Backward 2:  “add distributes”: ē = d̄ · 1 and c̄ = d̄ · 1, both ≈ 0.001341" },
        { on: ["mul", "a", "b"], edges: [0, 1, 2], grad: { a: -3 * (1 - Math.tanh(4) * Math.tanh(4)), b: 2 * (1 - Math.tanh(4) * Math.tanh(4)) }, text: "Backward 3:  “multiply swaps”: ā = ē · b ≈ 0.001341·(−3) = −0.004023 and b̄ = ē · a ≈ 0.001341·2 = 0.002682.  Done: one backward sweep gave every gradient." }
      ]
    },
    branch: {
      name: "L = a·b + b  (b is used twice)",
      W: 800, H: 300,
      nodes: {
        a: { v: true, x: 75, y: 80, label: "a", data: 3 }, b: { v: true, x: 75, y: 215, label: "b", data: -2 },
        mul: { x: 220, y: 120, label: "×" }, e: { v: true, x: 350, y: 120, label: "e" },
        add: { x: 500, y: 175, label: "+" }, L: { v: true, x: 640, y: 175, label: "L" }
      },
      edges: [["a", "mul"], ["b", "mul"], ["mul", "e"], ["e", "add"], ["b", "add"], ["add", "L"]],
      steps: [
        { text: "Start: a = 3 and b = −2. Note that b feeds two operations, × and +. Press “Next step”." },
        { fwd: true, on: ["mul", "e"], edges: [0, 1, 2], data: { e: -6 }, text: "Forward 1:  e = a·b = 3·(−2) = −6" },
        { fwd: true, on: ["add", "L"], edges: [3, 4, 5], data: { L: -8 }, text: "Forward 2:  L = e + b = −6 + (−2) = −8" },
        { on: ["L"], grad: { L: 1 }, text: "Backward 0 (seed):  L̄ = 1" },
        { on: ["add", "e", "b"], edges: [3, 4, 5], grad: { e: 1, b: 1 }, text: "Backward 1:  add distributes: ē = 1, and b̄ += 1 (first path into b, so b̄ = 1 so far)" },
        { on: ["mul", "a", "b"], edges: [0, 1, 2], grad: { a: -2, b: 4 }, text: "Backward 2:  multiply swaps: ā = ē·b = −2, and b̄ += ē·a = 3.  “Branches accumulate”: b̄ = 1 + 3 = 4.  (Check: L = ab + b, so ∂L/∂b = a + 1 = 4 ✓.  With “=” instead of “+=” you would get 3.)" }
      ]
    }
  };

  Figs.define("c7-graph", {
    title: "Backprop on a computation graph: values flow forward, gradients flow back",
    libs: ["d3"],
    hint: "Press “Next step ▸”. Blue = forward pass (values), orange = backward pass (gradients). Switch the example to see why gradients must be added up (+=) when a value is used twice.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var key = "tanh", k = 0, G, svg, stage;
      var host = F.el("div", null, null, F.body);
      var c = F.controls();
      var bBack = F.button(c, "◂ Back", function () { if (k > 0) { k--; draw(); } });
      var bNext = F.button(c, "Next step ▸", function () { if (k < G.steps.length - 1) { k++; draw(); } });
      bNext.className = "primary";
      F.button(c, "Reset", function () { k = 0; draw(); });
      F.select(c, "example", [["tanh", "tanh(a·b + c)  (§7.2)"], ["branch", "a·b + b  (branching)"]], key, function (v) { key = v; k = 0; build(); draw(); });
      var out = F.readout();
      var nodesSel, edgeSel, mF, mB;
      function build() {
        G = GRAPHS7[key];
        host.innerHTML = "";
        stage = ratioStage(F, host, G.W, G.H);
        svg = F.svg(stage, G.W, G.H);
        mF = arrowMarker(svg, t.c.blue); mB = arrowMarker(svg, t.c.orange);
        var mN = arrowMarker(svg, t.faint);
        var ids = Object.keys(G.nodes);
        edgeSel = svg.append("g").selectAll("line").data(G.edges).enter().append("line").each(function (e) {
          var A = G.nodes[e[0]], B = G.nodes[e[1]];
          var ax = A.x + (A.v ? 60 : 22), bx = B.x - (B.v ? 62 : 24);
          d3.select(this).attr("x1", ax).attr("y1", A.y).attr("x2", bx).attr("y2", B.y);
        }).attr("stroke-width", 2).attr("marker-end", mN);
        nodesSel = svg.append("g").selectAll("g").data(ids).enter().append("g").attr("transform", function (id) { return "translate(" + G.nodes[id].x + "," + G.nodes[id].y + ")"; });
        nodesSel.each(function (id) {
          var n = G.nodes[id], g = d3.select(this);
          if (n.v) {
            g.append("rect").attr("x", -60).attr("y", -27).attr("width", 120).attr("height", 54).attr("rx", 8).attr("stroke-width", 2);
            g.append("text").attr("class", "nm").attr("x", -52).attr("y", -9).attr("font-size", 14).attr("font-weight", 700).attr("fill", t.fg).text(n.label);
            g.append("text").attr("class", "dv").attr("x", 52).attr("y", -9).attr("text-anchor", "end").attr("font-size", 12.5).attr("font-family", F_MONO);
            g.append("text").attr("class", "gv").attr("x", 52).attr("y", 16).attr("text-anchor", "end").attr("font-size", 12.5).attr("font-family", F_MONO);
            g.append("text").attr("x", -52).attr("y", 16).attr("font-size", 11).attr("fill", t.muted).text("grad");
          } else {
            g.append("circle").attr("r", 22).attr("stroke-width", 2);
            g.append("text").attr("y", n.label.length > 1 ? 4 : 6).attr("text-anchor", "middle").attr("font-size", n.label.length > 1 ? 12 : 18).attr("font-weight", 600).attr("fill", t.fg).text(n.label);
          }
        });
        bBack.disabled = false;
      }
      function draw() {
        var data = {}, grad = {}, s;
        Object.keys(G.nodes).forEach(function (id) { if (G.nodes[id].data != null) data[id] = G.nodes[id].data; });
        for (var i = 0; i <= k; i++) {
          s = G.steps[i];
          if (s.data) Object.keys(s.data).forEach(function (id) { data[id] = s.data[id]; });
          if (s.grad) Object.keys(s.grad).forEach(function (id) { grad[id] = s.grad[id]; });
        }
        s = G.steps[k];
        var on = {}; (s.on || []).forEach(function (id) { on[id] = true; });
        var col = s.fwd ? t.c.blue : t.c.orange, act = {};
        (s.edges || []).forEach(function (ix) { act[ix] = true; });
        edgeSel.attr("stroke", function (e, i) { return act[i] ? col : t.faint; })
          .attr("stroke-width", function (e, i) { return act[i] ? 3 : 2; })
          .attr("marker-end", function (e, i) { return act[i] && s.fwd ? mF : null; })
          .attr("marker-start", function (e, i) { return act[i] && !s.fwd ? mB : null; });
        nodesSel.select("rect").attr("fill", function (id) { return on[id] ? F.alpha(col, 0.16) : t.panel; })
          .attr("stroke", function (id) { return on[id] ? col : t.faint; });
        nodesSel.select("circle").attr("fill", function (id) { return on[id] ? F.alpha(col, 0.16) : t.panel; })
          .attr("stroke", function (id) { return on[id] ? col : t.faint; });
        nodesSel.select("text.dv").attr("fill", t.c.blue).text(function (id) { return id in data ? "= " + fmtG(data[id]) : "= ?"; });
        nodesSel.select("text.gv").attr("fill", t.c.orange).text(function (id) { return id in grad ? fmtG(grad[id]) : "–"; });
        bBack.disabled = k === 0; bNext.disabled = k === G.steps.length - 1;
        out.set("Step " + k + " of " + (G.steps.length - 1) + "  ·  " + s.text);
      }
      function fmtG(v) { return Math.abs(v) < 0.01 && v !== 0 ? F.fmt(v, 6) : F.fmt(v, 5); }
      build(); draw();
    }
  });

  var MODELS7 = {
    gpt3: { name: "GPT-3", N: 175e9, D: 300e9, cite: "Brown et al., 2020" },
    chin: { name: "Chinchilla", N: 70e9, D: 1.4e12, cite: "Hoffmann et al., 2022" },
    llama: { name: "Llama 2 7B", N: 7e9, D: 2e12, cite: "Touvron et al., 2023" }
  };
  function sci(v) {
    var e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
    return m.toFixed(2).replace(/\.?0+$/, "") + "×10" + String(e).replace(/[0-9]/g, function (d) { return "⁰¹²³⁴⁵⁶⁷⁸⁹"[+d]; });
  }

  Figs.define("c7-flops", {
    title: "Where “6N FLOPs per token” comes from",
    libs: ["plotly"],
    hint: "Every weight does one multiply-add per token going forward (2 FLOPs), and two more on the way back. Tick checkpointing to add the recomputed forward pass (§7.7). Hardware assumption for the GPU-hours: 4×10¹⁴ FLOP/s per GPU (40% of a 10¹⁵ FLOP/s chip), illustrative.",
    render: function (F) {
      var t = F.t, st = { m: "gpt3", ck: false };
      var stage = F.stage(300);
      var ROWS = [
        { y: "Forward<br>Y = X·Wᵀ", what: "makes the output", col: t.c.blue },
        { y: "Backward<br>X̄ = Ȳ·W", what: "gradient for the input (to keep backpropagating)", col: t.c.orange },
        { y: "Backward<br>W̄ = Ȳᵀ·X", what: "gradient for the weights (what the optimizer needs)", col: t.c.red },
        { y: "Recompute<br>(checkpointing)", what: "forward pass again, only with gradient checkpointing", col: t.c.gray }
      ];
      var TOT = "<b>Total per token</b>";
      function draw() {
        var M = MODELS7[st.m], n = st.ck ? 4 : 3, k = st.ck ? 8 : 6;
        var tr = ROWS.slice(0, n).map(function (r) {
          return { type: "bar", orientation: "h", y: [r.y, TOT], x: [2, 2], marker: { color: F.alpha(r.col, 0.8), line: { color: t.bg, width: 1.5 } },
            text: ["2N", "2N"], textposition: "inside", insidetextanchor: "middle", textfont: { color: "#ffffff", size: 12 },
            hovertemplate: r.what + "<extra></extra>" };
        });
        var C = k * M.N * M.D;
        out.set("each bar: 2N = " + sci(2 * M.N) + " FLOPs;  total per token = " + k + "N = " + sci(k * M.N) + " FLOPs\n" +
          M.name + " (" + M.cite + "):  N = " + sci(M.N) + " parameters, D = " + sci(M.D) + " training tokens\n" +
          "training compute  C ≈ " + k + "·N·D = " + sci(C) + " FLOPs  ≈  " + Math.round(C / 4e14 / 3600).toLocaleString("en-US") + " GPU-hours at 4×10¹⁴ FLOP/s");
        return F.plot(stage, tr, {
          barmode: "stack", bargap: 0.28, margin: { l: 10, r: 10, t: 10, b: 44 },
          xaxis: { title: { text: "FLOPs per token, in units of N" }, range: [0, 8.2], dtick: 2, ticksuffix: "N" },
          yaxis: { categoryorder: "array", categoryarray: ROWS.map(function (r) { return r.y; }).concat([TOT]), autorange: "reversed", tickfont: { color: t.fg, size: 11.5 } }
        });
      }
      var c = F.controls();
      F.select(c, "model", [["gpt3", "GPT-3 (175B)"], ["chin", "Chinchilla (70B)"], ["llama", "Llama 2 7B"]], st.m, function (v) { st.m = v; draw(); });
      F.toggle(c, "gradient checkpointing", false, function (v) { st.ck = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c7-memory", {
    title: "Activation memory during one training step, with and without checkpointing",
    libs: ["plotly"],
    hint: "Idealized: each layer's saved activations take one unit. Without checkpointing, memory climbs to L during the forward pass. With checkpoints every k layers, you keep only the segment inputs and recompute each segment just before its backward pass. Try k ≈ √L.",
    render: function (F) {
      var t = F.t;
      var st = { L: 24, k: 5 };
      var stage = F.stage(330);
      function sched() {
        var L = st.L, k = Math.min(st.k, L), S = Math.ceil(L / k), i, j, s, len;
        var plain = [0];
        for (i = 1; i <= L; i++) plain.push(i);            // forward: keep every layer's input
        for (i = L - 1; i >= 0; i--) plain.push(i);        // backward: free them one by one
        var ck = [0];
        for (i = 1; i <= L; i++) ck.push(Math.ceil(i / k)); // forward: keep only segment inputs
        for (s = S; s >= 1; s--) {
          len = Math.min(k, L - (s - 1) * k);
          for (j = 1; j <= len - 1; j++) ck.push(s + j);   // recompute the segment from its checkpoint
          for (j = len - 2; j >= -1; j--) ck.push(s + j);  // backward through it, freeing as we go
        }
        return { plain: plain, ck: ck, S: S };
      }
      function draw() {
        var R = sched(), pk = Math.max.apply(null, R.ck);
        var tr = [
          { x: R.plain.map(function (v, i) { return i; }), y: R.plain, mode: "lines", line: { shape: "hv", color: t.c.red, width: 2.5 }, name: "store everything" },
          { x: R.ck.map(function (v, i) { return i; }), y: R.ck, mode: "lines", line: { shape: "hv", color: t.c.green, width: 2.5 }, name: "checkpoint every " + st.k + " layers" }
        ];
        out.set("L = " + st.L + " layers.  Peak memory: " + st.L + " units without checkpointing, " + pk + " with checkpoints every k = " + st.k +
          " layers (" + R.S + " checkpoints + up to " + (st.k - 1) + " recomputed activations).\nCost: one extra forward pass, about +33% compute (8N instead of 6N per token).");
        return F.plot(stage, tr, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.12 }, margin: { t: 34 },
          xaxis: { title: { text: "time through the training step (one tick = one layer forward, recomputed or backward)" } },
          yaxis: { title: { text: "activations held (units)" }, rangemode: "tozero" }
        });
      }
      var c = F.controls();
      var kS;
      F.slider(c, "layers L", { min: 4, max: 64, step: 1, value: st.L, format: String }, function (v) {
        st.L = v; st.k = Math.max(1, Math.round(Math.sqrt(v))); kS.input.max = v; kS.set(st.k); draw();
      });
      kS = F.slider(c, "segment size k", { min: 1, max: 24, step: 1, value: st.k, format: String }, function (v) { st.k = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* ======================================================== Chapter 8 */

  function std8(a) { var m = 0, i, n = a.length; for (i = 0; i < n; i++) m += a[i]; m /= n; var s = 0; for (i = 0; i < n; i++) s += (a[i] - m) * (a[i] - m); return Math.sqrt(s / n); }
  /* A deep MLP with weights N(0, (g/√n)²): std of activations per layer (forward) and of
     the gradient dL/dh per layer (backward, from a random upstream gradient). Real numbers. */
  function deepStats(act, g, n, B, L, seed) {
    var r = gauss(seed), f, fp, i, j, b, l;
    if (act === "tanh") { f = Math.tanh; fp = function (z, h) { return 1 - h * h; }; }
    else if (act === "relu") { f = relu; fp = function (z) { return z > 0 ? 1 : 0; }; }
    else { f = function (z) { return z; }; fp = function () { return 1; }; }
    var H = new Float64Array(B * n); for (i = 0; i < B * n; i++) H[i] = r();
    var Ws = [], Zs = [], Hs = [H], sat = [];
    for (l = 0; l < L; l++) {
      var s = g / Math.sqrt(n), W = new Float64Array(n * n);
      for (i = 0; i < n * n; i++) W[i] = r() * s;
      Ws.push(W);
      var Hp = Hs[l], Z = new Float64Array(B * n), Hn = new Float64Array(B * n), ns = 0;
      for (b = 0; b < B; b++) for (i = 0; i < n; i++) {
        var acc = 0, wo = i * n, ho = b * n;
        for (j = 0; j < n; j++) acc += W[wo + j] * Hp[ho + j];
        Z[b * n + i] = acc; var h = f(acc); Hn[b * n + i] = h;
        if (act === "tanh" && Math.abs(h) > 0.97) ns++;
      }
      Zs.push(Z); Hs.push(Hn); sat.push(ns / (B * n));
    }
    var G = new Float64Array(B * n); for (i = 0; i < B * n; i++) G[i] = r();
    var gs = []; gs[L] = std8(G);
    for (l = L - 1; l >= 1; l--) {
      var Wl = Ws[l], dz = new Float64Array(B * n), Gn = new Float64Array(B * n);
      for (i = 0; i < B * n; i++) dz[i] = G[i] * fp(Zs[l][i], Hs[l + 1][i]);
      for (b = 0; b < B; b++) for (i = 0; i < n; i++) {
        var gz = dz[b * n + i]; if (gz === 0) continue;
        var o = i * n; for (j = 0; j < n; j++) Gn[b * n + j] += Wl[o + j] * gz;
      }
      G = Gn; gs[l] = std8(G);
    }
    var a = []; for (l = 1; l <= L; l++) a.push(std8(Hs[l]));
    return { a: a, g: gs.slice(1, L + 1), sat: sat };
  }
  /* seeded standard-normal generator (mulberry32 + Box–Muller), same stream as Figs' F.rng/F.randn */
  function gauss(seed) {
    var a = seed >>> 0;
    function u() { a |= 0; a = a + 0x6D2B79F5 | 0; var q = Math.imul(a ^ a >>> 15, 1 | a); q = q + Math.imul(q ^ q >>> 7, 61 | q) ^ q; return ((q ^ q >>> 14) >>> 0) / 4294967296; }
    return function () { var x = 1 - u(), y = u(); return Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * y); };
  }

  Figs.define("c8-depth-stats", {
    title: "Initialization decides whether signals survive 20 layers",
    libs: ["plotly"],
    hint: "Real numbers: a 20-layer MLP, width 128, batch 64, weights drawn from N(0, (g/√n)²). Left: how big the activations are at each layer. Right: how big the gradient is when it arrives back at each layer. Flat lines = healthy. Switch the activation; click legend entries to hide curves; drag “your g” to explore.",
    render: function (F) {
      var t = F.t, n = 128, B = 64, L = 20;
      var PRE = [
        { g: Math.sqrt(n), name: "σ_w = 1 (naive)", col: t.c.red },
        { g: 0.5, name: "g = 0.5 (too small)", col: t.c.gray },
        { g: 1, name: "g = 1 (Xavier / LeCun)", col: t.c.blue },
        { g: 5 / 3, name: "g = 5/3 (tanh gain)", col: t.c.green },
        { g: Math.SQRT2, name: "g = √2 (Kaiming)", col: t.c.purple }
      ];
      var st = { act: "tanh", lg: 1 };      // your g = 2^lg
      var stage = F.stage(380);
      var cache = {};
      function stats(act, g) {
        var k = act + ":" + g.toFixed(4);
        if (!cache[k]) cache[k] = deepStats(act, g, n, B, L, 11);
        return cache[k];
      }
      var layers = []; for (var i = 1; i <= L; i++) layers.push(i);
      function draw() {
        var tr = [], g = Math.pow(2, st.lg);
        PRE.forEach(function (p) {
          var s = stats(st.act, p.g);
          tr.push({ x: layers, y: s.a, mode: "lines", name: p.name, legendgroup: p.name, line: { color: p.col, width: 2 }, hovertemplate: "layer %{x}: std %{y:.3g}<extra>" + p.name + "</extra>" });
          tr.push({ x: layers, y: s.g, mode: "lines", name: p.name, legendgroup: p.name, showlegend: false, xaxis: "x2", yaxis: "y2", line: { color: p.col, width: 2 }, hovertemplate: "layer %{x}: grad std %{y:.3g}<extra>" + p.name + "</extra>" });
        });
        var me = stats(st.act, g), nm = "your g = " + F.fmt(g, 2);
        tr.push({ x: layers, y: me.a, mode: "lines+markers", name: nm, legendgroup: "me", line: { color: t.c.orange, width: 3.5, dash: "dot" }, marker: { size: 5 }, hovertemplate: "layer %{x}: std %{y:.3g}<extra>your g</extra>" });
        tr.push({ x: layers, y: me.g, mode: "lines+markers", name: nm, legendgroup: "me", showlegend: false, xaxis: "x2", yaxis: "y2", line: { color: t.c.orange, width: 3.5, dash: "dot" }, marker: { size: 5 }, hovertemplate: "layer %{x}: grad std %{y:.3g}<extra>your g</extra>" });
        out.set("your g = " + F.fmt(g, 2) + "  (σ_w = " + F.fmt(g / Math.sqrt(n), 3) + "):  activation std at layer 20 = " + F.fmt(me.a[L - 1], 3) +
          ",  gradient std at layer 1 = " + F.fmt(me.g[0], 3) + " (it starts at ≈ 1 at the top)" +
          (st.act === "tanh" ? "\nsaturated tanh units (|h| > 0.97) at layer 20: " + Math.round(100 * me.sat[L - 1]) + "%" : ""));
        return F.plot(stage, tr, {
          showlegend: true, legend: { orientation: "h", x: 0, y: -0.22, font: { size: 11 } },
          margin: { t: 26, b: 20 },
          annotations: [
            { text: "activations (forward)", x: 0.22, xref: "paper", y: 1.07, yref: "paper", showarrow: false, font: { color: t.fg, size: 12 } },
            { text: "gradients (backward)", x: 0.78, xref: "paper", y: 1.07, yref: "paper", showarrow: false, font: { color: t.fg, size: 12 } }
          ],
          xaxis: { title: { text: "layer" }, domain: [0, 0.45] }, yaxis: { title: { text: "std (log scale)" }, type: "log", exponentformat: "power" },
          xaxis2: { title: { text: "layer" }, domain: [0.55, 1], anchor: "y2" }, yaxis2: { type: "log", exponentformat: "power", anchor: "x2" }
        });
      }
      var c = F.controls();
      F.select(c, "activation", [["tanh", "tanh"], ["relu", "ReLU"], ["linear", "none (linear)"]], st.act, function (v) { st.act = v; draw(); });
      F.slider(c, "your g", { min: -1.5, max: 3.6, step: 0.05, value: st.lg, format: function (v) { return F.fmt(Math.pow(2, v), 2); } }, function (v) { st.lg = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c8-norm-axes", {
    title: "BatchNorm, LayerNorm, RMSNorm: which numbers are normalized together",
    libs: ["d3"],
    hint: "Each grid is a batch of 4 token vectors (rows) with 6 features (columns). The outlined group shares one mean and standard deviation. Hover any cell to see its group's statistics. (Toy numbers.)",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var X = [[2.0, -1.0, 4.0, 0.5, 9.0, -3.0], [1.0, 0.0, 6.0, -0.5, 12.0, -1.0], [3.5, -2.0, 5.0, 1.5, 6.0, -2.5], [0.5, 1.0, 3.0, 0.0, 10.0, -4.0]];
      var Bn = 4, D = 6, st = { kind: "ln", hi: [0, 0] };
      var W = 380, H = 196, cw = 50, chh = 34, x1 = 66, y0 = 52, i, j;
      var row = F.el("div", "fig-row", null, F.body);
      var svgs = [F.svg(ratioStage(F, row, W, H), W, H), F.svg(ratioStage(F, row, W, H), W, H)];
      label(svgs[0], x1 + D * cw / 2, 22, "input X  (batch × features)", { size: 13, color: t.fg, weight: 600 });
      var lOut = label(svgs[1], x1 + D * cw / 2, 22, "", { size: 13, color: t.fg, weight: 600 });
      svgs.forEach(function (sv) {
        for (j = 0; j < D; j++) label(sv, x1 + j * cw + cw / 2, y0 - 8, "f" + sub(j + 1), { size: 11, color: t.muted });
        for (i = 0; i < Bn; i++) label(sv, x1 - 8, y0 + i * chh + chh / 2 + 4, "token " + (i + 1), { size: 11, color: t.muted, anchor: "end" });
      });
      var cells = []; for (i = 0; i < Bn; i++) for (j = 0; j < D; j++) cells.push({ i: i, j: j });
      function stats(kind, i, j) {
        var v = kind === "bn" ? X.map(function (r) { return r[j]; }) : X[i];
        var m = v.reduce(function (a, b) { return a + b; }, 0) / v.length;
        var ms = v.reduce(function (a, b) { return a + b * b; }, 0) / v.length;
        var vr = v.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / v.length;
        return { m: m, s: Math.sqrt(vr), rms: Math.sqrt(ms) };
      }
      function norm(kind, i, j) {
        var s = stats(kind, i, j), x = X[i][j];
        return kind === "rms" ? x / s.rms : (x - s.m) / s.s;
      }
      var col = d3.scaleLinear().domain([-1, 0, 1]).range([t.c.blue, t.dark ? "#2a2f3a" : "#f4f5f7", t.c.red]).clamp(true);
      function grid(sv, x0, val, scale) {
        var g = sv.append("g");
        var sel = g.selectAll("g").data(cells).enter().append("g")
          .attr("transform", function (c) { return "translate(" + (x0 + c.j * cw) + "," + (y0 + c.i * chh) + ")"; });
        sel.append("rect").attr("width", cw - 3).attr("height", chh - 3).attr("rx", 4);
        sel.append("text").attr("x", (cw - 3) / 2).attr("y", chh / 2 + 3).attr("text-anchor", "middle").attr("font-size", 11.5).attr("font-family", F_MONO).attr("fill", t.fg);
        sel.on("mouseenter", function (ev, c) { st.hi = [c.i, c.j]; draw(); });
        return { sel: sel, val: val, scale: scale };
      }
      var gin = grid(svgs[0], x1, function (c) { return X[c.i][c.j]; }, 8), gout = grid(svgs[1], x1, function (c) { return norm(st.kind, c.i, c.j); }, 1.6);
      var outlines = svgs.map(function (sv) { return sv.append("g"); });
      function inGroup(c) { return st.kind === "bn" ? c.j === st.hi[1] : c.i === st.hi[0]; }
      function draw() {
        [gin, gout].forEach(function (G) {
          G.sel.select("rect").attr("fill", function (c) { return col(G.val(c) / G.scale); })
            .attr("stroke", function (c) { return inGroup(c) ? t.c.orange : "none"; }).attr("stroke-width", 2);
          G.sel.select("text").text(function (c) { return F.fmt(G.val(c), G === gin ? 1 : 2); })
            .attr("font-weight", function (c) { return inGroup(c) ? 700 : 400; });
        });
        outlines.forEach(function (o) {
          o.selectAll("*").remove();
          if (st.kind === "bn") o.append("rect").attr("x", x1 + st.hi[1] * cw - 3).attr("y", y0 - 3).attr("width", cw + 3).attr("height", Bn * chh + 3);
          else o.append("rect").attr("x", x1 - 3).attr("y", y0 + st.hi[0] * chh - 3).attr("width", D * cw + 3).attr("height", chh + 3);
          o.selectAll("rect").attr("fill", "none").attr("stroke", t.c.orange).attr("stroke-width", 2.5).attr("rx", 6).attr("pointer-events", "none");
        });
        var nm = { bn: "BatchNorm", ln: "LayerNorm", rms: "RMSNorm" }[st.kind];
        lOut.text("→  output after " + nm);
        var s = stats(st.kind, st.hi[0], st.hi[1]);
        var grp = st.kind === "bn" ? "feature f" + sub(st.hi[1] + 1) + " across the 4 tokens of the batch" : "token " + (st.hi[0] + 1) + " across its 6 features";
        out.set(nm + " normalizes " + (st.kind === "bn" ? "each column" : "each row") + ".  Highlighted group: " + grp + "\n" +
          (st.kind === "rms" ? "rms = √(mean of squares) = " + F.fmt(s.rms, 3) + "   →   output = x / rms   (no mean subtracted)"
            : "mean μ = " + F.fmt(s.m, 3) + ",  std σ = " + F.fmt(s.s, 3) + "   →   output = (x − μ) / σ") +
          (st.kind === "bn" ? "\nA token's output depends on the other tokens in the batch." : "\nEach token is normalized on its own: the same in training and at inference."));
      }
      var c = F.controls();
      F.select(c, "normalization", [["bn", "BatchNorm"], ["ln", "LayerNorm"], ["rms", "RMSNorm"]], st.kind, function (v) { st.kind = v; draw(); });
      var out = F.readout();
      draw();
    }
  });

  /* gradient norm reaching each layer of a deep tanh network: plain vs residual */
  function resGrad(L, n, mode, seed) {
    var r = gauss(seed), i, j, l, c = mode === "scaled" ? 1 / Math.sqrt(L) : 1;
    var x = new Float64Array(n); for (i = 0; i < n; i++) x[i] = r();
    var Ws = [], xs = [x], zs = [];
    for (l = 0; l < L; l++) {
      var W = new Float64Array(n * n); for (i = 0; i < n * n; i++) W[i] = r() / Math.sqrt(n);
      Ws.push(W);
      var xp = xs[l], z = new Float64Array(n), xn = new Float64Array(n);
      for (i = 0; i < n; i++) { var a = 0; for (j = 0; j < n; j++) a += W[i * n + j] * xp[j]; z[i] = a; var f = Math.tanh(a); xn[i] = mode === "plain" ? f : xp[i] + c * f; }
      zs.push(z); xs.push(xn);
    }
    var g = new Float64Array(n); for (i = 0; i < n; i++) g[i] = r();
    function nrm(v) { var s = 0; for (var k = 0; k < v.length; k++) s += v[k] * v[k]; return Math.sqrt(s); }
    var out = []; out[L] = nrm(g);
    for (l = L - 1; l >= 0; l--) {
      var Wl = Ws[l], dz = new Float64Array(n);
      for (i = 0; i < n; i++) { var th = Math.tanh(zs[l][i]); dz[i] = g[i] * (1 - th * th) * (mode === "plain" ? 1 : c); }
      var gn = new Float64Array(n);
      for (j = 0; j < n; j++) { var s = 0; for (i = 0; i < n; i++) s += Wl[i * n + j] * dz[i]; gn[j] = s + (mode === "plain" ? 0 : g[j]); }
      g = gn; out[l] = nrm(g);
    }
    return { g: out.map(function (v) { return v / out[L]; }), xstd: std8(xs[L]) };
  }

  Figs.define("c8-residual", {
    title: "Residual connections keep the gradient alive at every depth",
    libs: ["plotly"],
    hint: "Real numbers: tanh blocks of width 64 with Xavier-scaled weights. The y-axis is the size of the gradient arriving at each block, relative to the gradient at the top. Increase the depth and compare.",
    render: function (F) {
      var t = F.t, n = 64, st = { L: 50 };
      var stage = F.stage(340);
      function draw() {
        var L = st.L, xs = []; for (var l = 0; l <= L; l++) xs.push(l);
        var P = resGrad(L, n, "plain", 5), R = resGrad(L, n, "res", 5), S = resGrad(L, n, "scaled", 5);
        var tr = [
          { x: xs, y: P.g, mode: "lines", name: "plain:  x ← f(x)", line: { color: t.c.red, width: 2.5 }, hovertemplate: "block %{x}: %{y:.3g}<extra>plain</extra>" },
          { x: xs, y: R.g, mode: "lines", name: "residual:  x ← x + f(x)", line: { color: t.c.blue, width: 2.5 }, hovertemplate: "block %{x}: %{y:.3g}<extra>residual</extra>" },
          { x: xs, y: S.g, mode: "lines", name: "residual, branch × 1/√L", line: { color: t.c.green, width: 2.5 }, hovertemplate: "block %{x}: %{y:.3g}<extra>scaled residual</extra>" },
          { x: [0, L], y: [1, 1], mode: "lines", line: { color: t.faint, width: 1, dash: "dot" }, hoverinfo: "skip", showlegend: false }
        ];
        out.set("depth L = " + L + ".  Gradient reaching block 0 (relative to the top):  plain " + F.fmt(P.g[0], 3) + "   ·   residual " + F.fmt(R.g[0], 3) +
          "   ·   residual with scaled branches " + F.fmt(S.g[0], 3) +
          "\nstd of the output vector (input std ≈ 1):  plain " + F.fmt(P.xstd, 2) + "   ·   residual " + F.fmt(R.xstd, 2) + "   ·   scaled " + F.fmt(S.xstd, 2));
        return F.plot(stage, tr, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.13 }, margin: { t: 34 },
          xaxis: { title: { text: "block (0 = input, " + L + " = output)" } },
          yaxis: { title: { text: "gradient size (relative, log scale)" }, type: "log", exponentformat: "power" }
        });
      }
      var c = F.controls();
      F.slider(c, "depth L", { min: 2, max: 100, step: 1, value: st.L, format: String }, function (v) { st.L = v; draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* Illustrative loss curves (made-up but typical shapes) for a GPT-2-sized vocabulary. */
  var LNV = Math.log(50257);
  var CASES8 = [
    { id: "A", dx: "Healthy run", fix: "Nothing to fix. The loss starts near ln V ≈ 10.8 (a uniform guess over 50,257 tokens), drops fast, then keeps improving slowly; validation tracks training closely.",
      tr: function (s, z) { return 3.1 + 7.1 * Math.exp(-s / 120) + 0.6 * Math.exp(-s / 700) + 0.04 * z; }, va: function (s, z) { return 3.18 + 7.1 * Math.exp(-s / 120) + 0.6 * Math.exp(-s / 700) + 0.015 * z; } },
    { id: "B", dx: "Learning rate too high", fix: "The loss falls at first, then becomes jumpy and finally blows up: the line shoots off the chart and stops where the loss became NaN. Lower the learning rate (try ÷3), add warmup, and clip the gradient norm at 1.0.",
      tr: function (s, z) { if (s > 1460) return null; if (s > 1400) return 6 + 0.25 * (s - 1400); return 4.6 + 6.2 * Math.exp(-s / 90) + (s > 500 ? 0.0012 * (s - 500) : 0) + (0.12 + s / 3000) * z * 1.6; } },
    { id: "C", dx: "Learning rate too low", fix: "Smooth but painfully slow: after 2,000 steps the loss is still far above where a healthy run would be. Raise the learning rate (sweep it on a log scale).",
      tr: function (s, z) { return 10.8 - 3.2 * (1 - Math.exp(-s / 1600)) + 0.03 * z; } },
    { id: "D", dx: "Bad output initialization (the “hockey stick”)", fix: "The first loss is far above ln V ≈ 10.8: the model starts confidently wrong, and the first hundred steps are spent just shrinking the logits. Initialize the output layer small (or zero its bias) so the first prediction is near uniform.",
      tr: function (s, z) { return 3.1 + 7.1 * Math.exp(-s / 120) + 0.6 * Math.exp(-s / 700) + 12 * Math.exp(-s / 14) + 0.04 * z; } },
    { id: "E", dx: "Overfitting", fix: "Training loss keeps falling, but validation loss bottoms out and turns up: the model is memorizing a small dataset. Stop early (keep the best checkpoint), add data, or add regularization (dropout, weight decay).",
      tr: function (s, z) { return 0.6 + 8.6 * Math.exp(-s / 160) + 1.6 * Math.exp(-s / 1200) + 0.03 * z; }, va: function (s, z) { return 3.0 + 7.8 * Math.exp(-s / 160) + 0.0000012 * Math.pow(Math.max(0, s - 500), 2) + 0.04 * z; } },
    { id: "F", dx: "Loss spike (instability)", fix: "A healthy run that suddenly jumps up and slowly recovers. Common at scale; the global gradient norm usually spikes just before. Clip gradients, lower the learning rate or β₂, and consider QK-norm or z-loss (box at the end of §8.6).",
      tr: function (s, z) { var base = 3.1 + 7.1 * Math.exp(-s / 120) + 0.6 * Math.exp(-s / 700); var d = s - 1150; return base + (d >= 0 ? 3.2 * Math.exp(-d / 90) : 0) + 0.04 * z; } },
    { id: "G", dx: "Not learning at all (a bug)", fix: "Flat at ln V ≈ 10.8: the model never gets better than a uniform guess. Usually a bug: the optimizer isn't stepping the model's parameters, the learning rate is 0, gradients are detached, or inputs and targets are misaligned. Overfit one batch to find it.",
      tr: function (s, z) { return LNV + 0.05 * z; } }
  ];

  Figs.define("c8-loss-doctor", {
    title: "Diagnose this loss curve",
    libs: ["plotly"],
    hint: "Pick a mystery curve, decide what went wrong, then press “Reveal diagnosis”. (Illustrative curves with typical shapes, not real runs.)",
    render: function (F) {
      var t = F.t, st = { k: 0, shown: false };
      var stage = F.stage(320);
      var steps = []; for (var s = 0; s <= 2000; s += 10) steps.push(s);
      function draw() {
        var C = CASES8[st.k], r = F.rng(17 + st.k);
        var noise = steps.map(function () { return F.randn(r); }), noise2 = steps.map(function () { return F.randn(r); });
        var tr = [{ x: steps, y: steps.map(function (s, i) { return C.tr(s, noise[i]); }), mode: "lines", name: "training loss", line: { color: t.c.blue, width: 2 } }];
        if (C.va) tr.push({ x: steps, y: steps.map(function (s, i) { return C.va(s, noise2[i]); }), mode: "lines", name: "validation loss", line: { color: t.c.orange, width: 2.5 } });
        tr.push({ x: [0, 2000], y: [LNV, LNV], mode: "lines", name: "ln V (uniform guess)", line: { color: t.muted, width: 1.2, dash: "dash" }, hoverinfo: "skip" });
        if (st.shown) out.html("<b>" + C.dx + ".</b> " + C.fix);
        else out.set("Curve " + C.id + ": what went wrong? Think first, then reveal.");
        var top = 13; tr.forEach(function (q) { q.y.forEach(function (v) { if (v != null && v > top) top = v; }); });
        return F.plot(stage, tr, {
          showlegend: true, legend: { orientation: "h", x: 0, y: 1.13 }, margin: { t: 34 },
          xaxis: { title: { text: "training step" } }, yaxis: { title: { text: "loss (nats per token)" }, range: [0, Math.min(24, top * 1.05)] }
        });
      }
      var c = F.controls();
      var sel = F.select(c, "curve", CASES8.map(function (C, i) { return [String(i), "Mystery curve " + C.id]; }), "0", function (v) { st.k = +v; st.shown = false; draw(); });
      F.button(c, "Reveal diagnosis", function () { st.shown = true; draw(); }).className = "primary";
      F.button(c, "Next curve ▸", function () { st.k = (st.k + 1) % CASES8.length; st.shown = false; sel.value = String(st.k); draw(); });
      var out = F.readout();
      return draw();
    }
  });

  /* ======================================================== Chapter 9 */

  var DICKENS = "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, " +
    "it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of Darkness, " +
    "it was the spring of hope, it was the winter of despair, we had everything before us, we had nothing before us, " +
    "we were all going direct to Heaven, we were all going direct the other way";

  Figs.define("c9-bigram", {
    title: "A bigram model is a table of counts: which character follows which",
    libs: ["plotly"],
    hint: "Text: the opening of Dickens's A Tale of Two Cities (1859), lowercased, punctuation removed (403 characters). Row = current character, column = next character; ␣ is a space. Hover a cell. Switch to probabilities to see each row become a distribution, and press “Generate” to sample from it.",
    render: function (F) {
      var t = F.t;
      var s = DICKENS.toLowerCase().replace(/[^a-z ]/g, "").replace(/ +/g, " ").trim();
      var chars = Array.from(new Set(s.split(""))).sort();          // space sorts first
      var ix = {}; chars.forEach(function (c, i) { ix[c] = i; });
      var V = chars.length, N = [], i, j;
      for (i = 0; i < V; i++) { N.push([]); for (j = 0; j < V; j++) N[i].push(0); }
      for (i = 0; i + 1 < s.length; i++) N[ix[s[i]]][ix[s[i + 1]]]++;
      var show = chars.map(function (c) { return c === " " ? "␣" : c; });
      var st = { mode: "prob", alpha: 0, sample: "", seed: 1 };
      var stage = F.stage(470);
      function P() {
        return N.map(function (row) {
          var tot = row.reduce(function (a, b) { return a + b; }, 0) + st.alpha * V;
          return row.map(function (n) { return tot ? (n + st.alpha) / tot : 0; });
        });
      }
      function nll(Pm) {
        var tot = 0; for (var k = 0; k + 1 < s.length; k++) tot -= Math.log(Pm[ix[s[k]]][ix[s[k + 1]]]);
        return tot / (s.length - 1);
      }
      function generate() {
        var Pm = P(), r = F.rng(st.seed++), c = "i", out = "i";
        for (var k = 0; k < 70; k++) {
          var row = Pm[ix[c]], u = r(), acc = 0, m = 0;
          for (; m < V - 1; m++) { acc += row[m]; if (u < acc) break; }
          c = chars[m]; out += c;
        }
        st.sample = out; draw();
      }
      function draw() {
        var Pm = P(), z = st.mode === "count" ? N : Pm;
        var text = N.map(function (row, a) { return row.map(function (n, b) {
          return "after “" + show[a] + "” comes “" + show[b] + "”: " + n + " time" + (n === 1 ? "" : "s") + "<br>p(" + show[b] + " | " + show[a] + ") = " + Pm[a][b].toFixed(3);
        }); });
        var L = nll(Pm);
        out.set("average loss of this model on the text: " + F.fmt(L, 3) + " nats per character   (uniform guess over 27 symbols: ln 27 = 3.296)" +
          (st.sample ? "\nsample: " + st.sample.replace(/ /g, "␣") : ""));
        return F.plot(stage, [{
          type: "heatmap", z: z, x: show, y: show, text: text, hoverinfo: "text", colorscale: t.seq, reversescale: !t.dark,
          xgap: 1, ygap: 1, colorbar: { title: { text: st.mode === "count" ? "count" : "p(next | current)", side: "right", font: { color: t.muted } }, tickfont: { color: t.muted }, thickness: 12 }
        }], {
          margin: { l: 44, r: 10, t: 10, b: 40 },
          xaxis: { title: { text: "next character" }, side: "bottom", tickfont: { family: t.mono, size: 11, color: t.fg }, dtick: 1, showgrid: false },
          yaxis: { title: { text: "current character" }, autorange: "reversed", tickfont: { family: t.mono, size: 11, color: t.fg }, dtick: 1, showgrid: false }
        });
      }
      var c = F.controls();
      F.select(c, "show", [["prob", "probabilities (rows sum to 1)"], ["count", "raw counts"]], st.mode, function (v) { st.mode = v; draw(); });
      F.toggle(c, "add-1 smoothing", false, function (v) { st.alpha = v ? 1 : 0; draw(); });
      F.button(c, "Generate 70 characters ▸", generate).className = "primary";
      var out = F.readout();
      return draw();
    }
  });

  Figs.define("c9-rnn", {
    title: "An RNN unrolled through time: one weight, reused at every step",
    libs: ["d3"],
    hint: "A one-number RNN, hₜ = tanh(w·hₜ₋₁ + xₜ), gets a single pulse x₁ = 1 and then zeros. Top: the hidden state carrying the memory forward. Bottom: how much of a gradient at step 8 reaches each earlier step. Try w = 0.5, 1 and 1.5, then switch off the tanh.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var T = 8, W = 740, H = 330, st = { w: 1.0, act: "tanh", shown: T };
      var svg = F.svg(ratioStage(F, null, W, H), W, H);
      var x0 = 60, dx = 84, cy = 96, R = 30;
      var am = arrowMarker(svg, t.muted), ar = arrowMarker(svg, t.c.purple);
      label(svg, 8, cy + 5, "hidden", { size: 11.5, color: t.muted, anchor: "start" });
      label(svg, 8, cy + 76, "input", { size: 11.5, color: t.muted, anchor: "start" });
      var g = svg.append("g");
      var cells = [], k;
      for (k = 0; k < T; k++) {
        var cx = x0 + 40 + k * dx, cg = g.append("g");
        if (k > 0) {
          cg.append("line").attr("x1", cx - dx + R + 2).attr("x2", cx - R - 4).attr("y1", cy).attr("y2", cy).attr("stroke", t.c.purple).attr("stroke-width", 2).attr("marker-end", ar);
          label(cg, cx - dx / 2, cy - 8, "w", { size: 12, color: t.c.purple, weight: 700 });
        }
        cg.append("line").attr("x1", cx).attr("x2", cx).attr("y1", cy + 62).attr("y2", cy + R + 4).attr("stroke", t.muted).attr("stroke-width", 1.5).attr("marker-end", am);
        cg.append("rect").attr("x", cx - 15).attr("y", cy + 62).attr("width", 30).attr("height", 22).attr("rx", 4).attr("fill", t.panel).attr("stroke", t.faint);
        label(cg, cx, cy + 78, k === 0 ? "1" : "0", { size: 12, mono: true, color: t.fg });
        var circ = cg.append("circle").attr("cx", cx).attr("cy", cy).attr("r", R).attr("stroke", t.c.blue).attr("stroke-width", 2);
        var val = label(cg, cx, cy + 5, "", { size: 12.5, mono: true, color: t.fg, weight: 600 });
        label(cg, cx, cy - R - 8, "h" + sub(k + 1), { size: 12, color: t.muted });
        cells.push({ circ: circ, val: val, cx: cx });
      }
      // bottom: gradient bars on a log scale
      var by0 = 200, bh = 110, lo = -6, hi = 2;
      var ys = d3.scaleLinear().domain([lo, hi]).range([by0 + bh, by0]).clamp(true);
      label(svg, 8, by0 + 8, "∂h₈/∂hₖ", { size: 11.5, color: t.muted, anchor: "start" });
      [-6, -4, -2, 0, 2].forEach(function (e) {
        svg.append("line").attr("x1", x0 + 8).attr("x2", W - 10).attr("y1", ys(e)).attr("y2", ys(e)).attr("stroke", e === 0 ? t.faint : t.grid);
        label(svg, x0 + 4, ys(e) + 4, "10" + String(e).replace("-", "⁻").replace(/[0-9]/g, function (d) { return "⁰¹²³⁴⁵⁶⁷⁸⁹"[+d]; }), { size: 10, color: t.muted, anchor: "end" });
      });
      var bars = [], bl = [];
      for (k = 0; k < T; k++) {
        bars.push(svg.append("rect").attr("x", cells[k].cx - 18).attr("width", 36).attr("rx", 3));
        bl.push(label(svg, cells[k].cx, 0, "", { size: 10.5, mono: true, color: t.fg }));
      }
      var timer = null;
      F.onCleanup(function () { if (timer) clearTimeout(timer); });
      function compute() {
        var h = [], a = [], prev = 0;
        for (var j = 0; j < T; j++) { var pre = st.w * prev + (j === 0 ? 1 : 0); a.push(pre); prev = st.act === "tanh" ? Math.tanh(pre) : pre; h.push(prev); }
        var grad = []; grad[T - 1] = 1;
        for (j = T - 2; j >= 0; j--) grad[j] = grad[j + 1] * st.w * (st.act === "tanh" ? 1 - h[j + 1] * h[j + 1] : 1);
        return { h: h, grad: grad };
      }
      function draw() {
        var C = compute(), mx = Math.max.apply(null, C.h.map(Math.abs).concat([1]));
        cells.forEach(function (c, j) {
          var on = j < st.shown;
          c.circ.attr("fill", on ? F.alpha(t.c.blue, 0.08 + 0.6 * Math.min(1, Math.abs(C.h[j]) / mx)) : t.panel);
          c.val.text(on ? F.fmt(C.h[j], 3) : "");
          var gv = Math.abs(C.grad[j]), e = gv > 0 ? Math.log10(gv) : lo;
          bars[j].attr("y", Math.min(ys(e), ys(lo))).attr("height", Math.max(1, ys(lo) - ys(e)))
            .attr("fill", F.alpha(gv > 1.0001 ? t.c.red : t.c.orange, 0.75));
          bl[j].attr("y", ys(e) - 5).text(gv >= 1e-6 ? (gv >= 100 ? gv.toFixed(0) : F.fmt(gv, gv < 0.01 ? 4 : 3)) : "<10⁻⁶");
        });
        out.set("h₈ = " + F.fmt(C.h[T - 1], 4) + " (what is left of the pulse)     ∂h₈/∂h₁ = " + F.fmt(C.grad[0], 4) +
          "  = the product of 7 per-step factors " + (st.act === "tanh" ? "w·(1 − h²)" : "w"));
      }
      function play() {
        if (timer) clearTimeout(timer);
        st.shown = 0; draw();
        (function next() { st.shown++; draw(); if (st.shown < T) timer = setTimeout(next, 280); })();
      }
      var c = F.controls();
      F.slider(c, "recurrent weight w", { min: 0.3, max: 1.6, step: 0.05, value: st.w, format: function (v) { return F.fmt(v, 2); } }, function (v) { st.w = v; st.shown = T; draw(); });
      F.select(c, "activation", [["tanh", "tanh"], ["linear", "none (linear RNN)"]], st.act, function (v) { st.act = v; st.shown = T; draw(); });
      F.button(c, "Run forward ▸", play).className = "primary";
      var out = F.readout();
      draw();
    }
  });

  Figs.define("c9-teacher-forcing", {
    title: "One sequence, five training examples: inputs and shifted targets",
    libs: ["d3"],
    hint: "Move the slider (or press Play) to pick a position t. The model sees the inputs up to t (blue) and must predict the target at t (orange). The small grid is the causal mask: row t shows which inputs position t may look at.",
    render: function (F) {
      var t = F.t, d3 = window.d3;
      var tok = ["The", "␣cat", "␣sat", "␣on", "␣the", "␣mat"], T = tok.length - 1;
      var W = 610, H = 262, MW = 230, st = { p: 3 };
      var row = F.el("div", "fig-row", null, F.body);
      var svg = F.svg(ratioStage(F, row, W, H), W, H), msvg = F.svg(ratioStage(F, row, MW, H), MW, H);
      row.children[0].style.flex = "2.6 1 20rem"; row.children[1].style.flex = "1 1 9rem"; row.children[1].style.maxWidth = "17rem"; row.children[1].style.margin = "0 auto";
      var x0 = 132, dx = 80, cw = 70, chH = 30, yC = 40, yI = 130, yT = 210;
      var am = arrowMarker(svg, t.faint), ao = arrowMarker(svg, t.c.orange);
      label(svg, 8, yC + 20, "chunk (T+1)", { size: 12, color: t.muted, anchor: "start" });
      label(svg, 8, yI + 14, "inputs x", { size: 12, color: t.c.blue, anchor: "start", weight: 600 });
      label(svg, 8, yI + 29, "= chunk[:-1]", { size: 10.5, color: t.muted, anchor: "start", mono: true });
      label(svg, 8, yT + 14, "targets y", { size: 12, color: t.c.orange, anchor: "start", weight: 600 });
      label(svg, 8, yT + 29, "= chunk[1:]", { size: 10.5, color: t.muted, anchor: "start", mono: true });
      var gl = svg.append("g"), gc = svg.append("g");
      function chip(g, x, y, s) {
        var r = g.append("rect").attr("x", x).attr("y", y).attr("width", cw).attr("height", chH).attr("rx", 6).attr("stroke-width", 1.5);
        var tx = label(g, x + cw / 2, y + 20, s, { size: 13, mono: true, color: t.fg });
        return { r: r, t: tx };
      }
      var C = [], I = [], Tg = [], j;
      for (j = 0; j <= T; j++) C.push(chip(gc, x0 + j * dx, yC, tok[j]));
      for (j = 0; j < T; j++) {
        gl.append("line").attr("x1", x0 + j * dx + cw / 2).attr("x2", x0 + j * dx + cw / 2).attr("y1", yC + chH + 2).attr("y2", yI - 4).attr("stroke", t.faint).attr("stroke-width", 1.4).attr("marker-end", am);
        gl.append("line").attr("x1", x0 + (j + 1) * dx + cw / 2).attr("x2", x0 + j * dx + cw / 2 + 6).attr("y1", yC + chH + 2).attr("y2", yT - 4).attr("stroke", t.faint).attr("stroke-width", 1.2).attr("stroke-dasharray", "3 3").attr("marker-end", am);
        I.push(chip(gc, x0 + j * dx, yI, tok[j]));
        Tg.push(chip(gc, x0 + j * dx, yT, tok[j + 1]));
      }
      for (j = 0; j < T; j++) label(gc, x0 + j * dx + cw / 2, yT + chH + 16, "t = " + (j + 1), { size: 10.5, color: t.muted });
      var bracket = svg.append("path").attr("fill", "none").attr("stroke", t.c.blue).attr("stroke-width", 2);
      var pred = svg.append("line").attr("stroke", t.c.orange).attr("stroke-width", 2.2).attr("marker-end", ao);
      // causal mask
      var mx = 62, my = 58, mc = 30;
      label(msvg, mx + T * mc / 2, 26, "causal mask", { size: 12, color: t.fg, weight: 600 });
      label(msvg, mx + T * mc / 2, 42, "row t may look at columns ≤ t", { size: 10, color: t.muted });
      var mcells = [];
      for (var a = 0; a < T; a++) {
        label(msvg, mx - 6, my + a * mc + mc / 2 + 4, tok[a], { size: 10.5, color: t.muted, anchor: "end", mono: true });
        for (var b = 0; b < T; b++) {
          mcells.push({ a: a, b: b, r: msvg.append("rect").attr("x", mx + b * mc).attr("y", my + a * mc).attr("width", mc - 2).attr("height", mc - 2).attr("rx", 3) });
        }
      }
      for (b = 0; b < T; b++) label(msvg, mx + b * mc + mc / 2 - 1, my + T * mc + 14, String(b + 1), { size: 10, color: t.muted });
      label(msvg, mx + T * mc / 2, my + T * mc + 32, "input position →", { size: 10.5, color: t.muted });
      function draw() {
        var p = st.p;
        I.forEach(function (c, k) {
          var on = k < p;
          c.r.attr("fill", on ? F.alpha(t.c.blue, 0.2) : t.panel).attr("stroke", on ? t.c.blue : t.faint);
          c.t.attr("opacity", on ? 1 : 0.55);
        });
        Tg.forEach(function (c, k) {
          var on = k === p - 1;
          c.r.attr("fill", on ? F.alpha(t.c.orange, 0.25) : t.panel).attr("stroke", on ? t.c.orange : t.faint).attr("stroke-width", on ? 2.5 : 1.5);
          c.t.attr("opacity", on ? 1 : 0.55);
        });
        C.forEach(function (c) { c.r.attr("fill", t.panel).attr("stroke", t.faint); });
        var xa = x0 - 4, xb = x0 + (p - 1) * dx + cw + 4, yb = yI + chH + 8;
        bracket.attr("d", "M" + xa + "," + (yb - 5) + " L" + xa + "," + yb + " L" + xb + "," + yb + " L" + xb + "," + (yb - 5));
        var xm = x0 + (p - 1) * dx + cw / 2;
        pred.attr("x1", xm).attr("x2", xm).attr("y1", yb + 2).attr("y2", yT - 4);
        mcells.forEach(function (m) {
          var vis = m.b <= m.a, row = m.a === p - 1;
          m.r.attr("fill", vis ? F.alpha(t.c.blue, row ? 0.75 : 0.25) : (row ? F.alpha(t.c.gray, 0.25) : t.panel))
            .attr("stroke", row ? t.c.orange : "none").attr("stroke-width", 1.5);
        });
        out.set("position t = " + p + ":   context “" + tok.slice(0, p).join("").replace(/␣/g, " ") + "”  →  predict “" + tok[p].replace("␣", " ").trim() + "”" +
          "\nOne forward pass scores all " + T + " positions at once; the loss is the average of the " + T + " cross-entropies.");
      }
      var timer = null;
      F.onCleanup(function () { if (timer) clearTimeout(timer); });
      var c = F.controls();
      var sl = F.slider(c, "position t", { min: 1, max: T, step: 1, value: st.p, format: String }, function (v) { st.p = v; draw(); });
      F.button(c, "Play ▸", function () {
        if (timer) clearTimeout(timer);
        st.p = 0;
        (function next() { st.p++; sl.set(st.p); draw(); if (st.p < T) timer = setTimeout(next, 900); })();
      }).className = "primary";
      var out = F.readout();
      draw();
    }
  });

})();
