/* Figures for Math Reference (Ch. 1–5). See AUTHORING.md §5.
 *   Ch. 1  c1-svd              JSXGraph  A = UΣVᵀ: rotate, stretch, rotate; the unit circle becomes an ellipse
 *   Ch. 2  c2-jacobian         JSXGraph  zoom in on a curved map and it becomes the linear map J (incl. polar, det J = r)
 *          c2-taylor           Plotly    order-0, -1, -2 Taylor approximations and their errors
 *          c2-gradcheck        Plotly    forward vs centered differences: truncation vs rounding error, float64 vs float32
 *   Ch. 3  c3-mvn              Plotly    2-D Gaussian: covariance eigenvectors are the ellipse's axes
 *          c3-map              Plotly    MAP = NLL + Gaussian-prior penalty: shrinkage toward 0, weaker with more data
 *          c3-gumbel           Plotly    Gumbel-max: argmax of logits + Gumbel noise samples from the softmax
 *   Ch. 4  c4-jensen           JSXGraph  φ(E X) ≤ E φ(X) for convex φ (x², −log x, eˣ)
 *          c4-code-tree        D3        a prefix code as a binary tree; Kraft inequality; E[ℓ] vs H
 *          c4-forward-reverse  Plotly    one Gaussian fitted to two peaks by forward vs reverse KL
 *   Ch. 5  c5-descent-lemma    JSXGraph  L-smoothness: f lies under a parabola; a 1/L step minimizes it
 *          c5-noise-floor      Plotly    SGD with constant LR stalls at a noise floor; decay breaks through
 * Ch. 1 also embeds m2-dot-product (essentials-a.js) and mid-la-svd-lowrank (mid-a.js).                  */
(function () {
  "use strict";
  if (!window.Figs) return;

  /* ------------------------------------------------------------ helpers */
  var uid = 0;
  function extend(a, b) { var o = {}, k; for (k in a) o[k] = a[k]; for (k in b) o[k] = b[k]; return o; }
  function dot(color, more) {
    return extend({ name: "", size: 4, fillColor: color, strokeColor: color, highlightFillColor: color,
      highlightStrokeColor: color, showInfobox: false }, more || {});
  }
  function ink(color, width, more) {
    return extend({ strokeColor: color, highlightStrokeColor: color, strokeWidth: width || 2, highlight: false, fixed: true }, more || {});
  }
  function arrowInk(color, width, more) { return ink(color, width || 3, extend({ lastArrow: { type: 2, size: 5 } }, more || {})); }
  function txt(color, size, more) { return extend({ strokeColor: color, fontSize: size || 13, fixed: true, highlight: false }, more || {}); }
  // A centred stage for boards that need equal units on both axes.
  function squareStage(F, h, maxW) {
    var s = F.stage(h);
    s.style.maxWidth = (maxW || 560) + "px";
    s.style.margin = "0 auto";
    return s;
  }
  // A stage inside a .fig-row (JSXGraph needs an id).
  function rowStage(F, row, h) {
    var s = F.el("div", "fig-stage", null, row);
    s.id = "fig-mathref-" + (++uid);
    s.style.height = h + "px";
    return s;
  }
  // A D3 stage that keeps its aspect ratio.
  function d3stage(F, W, H, maxW) {
    var s = F.stage(H);
    s.style.height = "auto";
    s.style.aspectRatio = W + " / " + H;
    if (maxW) { s.style.maxWidth = maxW + "px"; s.style.margin = "0 auto"; }
    return F.svg(s, W, H);
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function vec(F, v, d) { return "(" + F.fmt(v[0], d == null ? 2 : d) + ", " + F.fmt(v[1], d == null ? 2 : d) + ")"; }
  function sub(k) { return String(k).split("").map(function (d) { return "₀₁₂₃₄₅₆₇₈₉"[+d]; }).join(""); }
  function pad(s, n) { s = String(s); while (s.length < n) s += " "; return s; }
  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  // 0.0000059 -> "5.9×10⁻⁶"; moderate numbers are printed plainly.
  function sci(F, x, d) {
    if (!isFinite(x)) return "diverged";
    if (x === 0) return "0";
    var a = Math.abs(x);
    if (a >= 1e-2 && a < 1e4) return F.fmt(x, a < 0.1 ? 4 : 3);
    var e = Math.floor(Math.log10(a)), m = x / Math.pow(10, e);
    if (Math.abs(m) >= 9.95) { m /= 10; e += 1; }
    return m.toFixed(d == null ? 1 : d) + "×10" + String(e).split("").map(function (c) { return SUP[c]; }).join("");
  }
  // 2×2 helpers
  function rot(a) { var c = Math.cos(a), s = Math.sin(a); return [[c, -s], [s, c]]; }
  function mm(X, Y) {
    return [[X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]],
      [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]]];
  }
  function mv(M, v) { return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]; }
  function mat2(F, M, d) {
    var a = M.map(function (r) { return r.map(function (v) { return F.fmt(v, d == null ? 2 : d); }); });
    var w = 0; a.forEach(function (r) { r.forEach(function (s) { w = Math.max(w, s.length); }); });
    function p(s) { while (s.length < w) s = " " + s; return s; }
    return ["[ " + p(a[0][0]) + "  " + p(a[0][1]) + " ]", "[ " + p(a[1][0]) + "  " + p(a[1][1]) + " ]"];
  }

  /* SVD of a 2×2 matrix: A = U Σ Vᵀ with V = R(phv) and U = R(phu) rotations, Σ = diag(s1, sg·s2). */
  function svd2(M) {
    var a = M[0][0], b = M[0][1], c = M[1][0], d = M[1][1];
    var p = a * a + c * c, q = a * b + c * d, r = b * b + d * d;     // AᵀA = [[p, q], [q, r]]
    var mid = (p + r) / 2, rad = Math.sqrt((p - r) * (p - r) / 4 + q * q);
    var l1 = mid + rad, l2 = Math.max(0, mid - rad);
    var phv = 0.5 * Math.atan2(2 * q, p - r);
    var Av1 = mv(M, [Math.cos(phv), Math.sin(phv)]);
    var det = a * d - b * c;
    return { s1: Math.sqrt(l1), s2: Math.sqrt(l2), phv: phv, phu: Math.atan2(Av1[1], Av1[0]), sg: det < 0 ? -1 : 1, det: det };
  }

  /* One-sided Jacobi SVD of an m×n matrix (rows). Returns S (desc), B = AV (columns σᵢuᵢ), V. */
  function svdJacobi(Ain) {
    var m = Ain.length, n = Ain[0].length, i, j, k;
    var A = Ain.map(function (r) { return r.slice(); });
    var V = []; for (i = 0; i < n; i++) { V.push([]); for (j = 0; j < n; j++) V[i].push(i === j ? 1 : 0); }
    for (var sweep = 0; sweep < 80; sweep++) {
      var off = 0;
      for (j = 0; j < n - 1; j++) for (k = j + 1; k < n; k++) {
        var al = 0, be = 0, ga = 0;
        for (i = 0; i < m; i++) { al += A[i][j] * A[i][j]; be += A[i][k] * A[i][k]; ga += A[i][j] * A[i][k]; }
        if (ga === 0 || Math.abs(ga) <= 1e-15 * Math.sqrt(al * be)) continue;
        off = Math.max(off, Math.abs(ga) / Math.sqrt(al * be));
        var zeta = (be - al) / (2 * ga);
        var tt = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        var cs = 1 / Math.sqrt(1 + tt * tt), sn = cs * tt;
        for (i = 0; i < m; i++) { var x = A[i][j], y = A[i][k]; A[i][j] = cs * x - sn * y; A[i][k] = sn * x + cs * y; }
        for (i = 0; i < n; i++) { var x2 = V[i][j], y2 = V[i][k]; V[i][j] = cs * x2 - sn * y2; V[i][k] = sn * x2 + cs * y2; }
      }
      if (off < 1e-13) break;
    }
    var idx = [], S = [];
    for (j = 0; j < n; j++) { var s = 0; for (i = 0; i < m; i++) s += A[i][j] * A[i][j]; S.push(Math.sqrt(s)); idx.push(j); }
    idx.sort(function (p, q) { return S[q] - S[p]; });
    return {
      S: idx.map(function (j) { return S[j]; }),
      B: A.map(function (r) { return idx.map(function (j) { return r[j]; }); }),
      V: V.map(function (r) { return idx.map(function (j) { return r[j]; }); })
    };
  }

  /* =============================================================== Ch. 1 */

  Figs.define("c1-svd", {
    title: "The SVD: rotate, stretch, rotate. Every 2×2 matrix turns the unit circle into an ellipse",
    libs: ["jsxgraph"],
    hint: "Press Play, or drag the step slider through Ax = UΣVᵀx, read right to left. Vᵀ turns the input directions v₁ (blue) and v₂ (orange) onto the axes; Σ stretches the axes by σ₁ and σ₂; U turns them onto the output directions u₁ and u₂. The dashed circle is the unit circle you started from. Pick the symmetric matrix: there U = V, which is the spectral theorem of §1.8. (A pair vᵢ, uᵢ can flip sign together without changing anything, so v₂ here may be minus the one in the worked example.)",
    render: function (F) {
      var t = F.t;
      var PRE = {
        ex: { m: [[3, 0], [4, 5]], label: "(3 0; 4 5), the worked example" },
        sym: { m: [[2, 1], [1, 2]], label: "symmetric (2 1; 1 2): U = V" },
        shear: { m: [[1, 1], [0, 1]], label: "shear (1 1; 0 1)" },
        rank1: { m: [[1, 2], [2, 4]], label: "rank 1 (1 2; 2 4): σ₂ = 0" }
      };
      var key = "ex", S = svd2(PRE[key].m), s = 3;
      function R() { return Math.max(1.7, S.s1 * 1.15); }
      var stage = squareStage(F, 400, 520);
      var b = F.board(stage, { boundingbox: [-R(), R(), R(), -R()], keepaspectratio: true });
      function M() {
        var a = clamp(s, 0, 1), u = clamp(s - 1, 0, 1), w = clamp(s - 2, 0, 1);
        var Sig = [[1 + u * (S.s1 - 1), 0], [0, 1 + u * (S.sg * S.s2 - 1)]];
        return mm(rot(w * S.phu), mm(Sig, rot(-a * S.phv)));
      }
      function v1() { return [Math.cos(S.phv), Math.sin(S.phv)]; }
      function v2() { return [-Math.sin(S.phv), Math.cos(S.phv)]; }
      function img(v) { return mv(M(), v); }
      b.create("curve", [function (th) { return Math.cos(th); }, function (th) { return Math.sin(th); }, 0, 2 * Math.PI], ink(t.muted, 1.3, { dash: 2 }));
      b.create("curve", [function (th) { return img([Math.cos(th), Math.sin(th)])[0]; }, function (th) { return img([Math.cos(th), Math.sin(th)])[1]; }, 0, 2 * Math.PI],
        ink(t.c.purple, 2, { fillColor: t.c.purple, fillOpacity: 0.12 }));
      var O = b.create("point", [0, 0], dot(t.muted, { size: 2, fixed: true }));
      var T1 = b.create("point", [function () { return img(v1())[0]; }, function () { return img(v1())[1]; }], dot(t.c.blue, { size: 2.5, fixed: true }));
      var T2 = b.create("point", [function () { return img(v2())[0]; }, function () { return img(v2())[1]; }], dot(t.c.orange, { size: 2.5, fixed: true }));
      b.create("arrow", [O, T1], arrowInk(t.c.blue, 3.5));
      b.create("arrow", [O, T2], arrowInk(t.c.orange, 3.5));
      function lab(i) {
        var d = i === 1 ? "₁" : "₂";
        if (s < 0.5) return "v" + d;
        if (s < 1.5) return "e" + d;
        if (s < 2.5) return "σ" + d + "e" + d;
        return "Av" + d + " = σ" + d + "u" + d;
      }
      function out(T, k) {
        var x = T.X(), y = T.Y(), n = Math.hypot(x, y), o = 0.09 * R();
        return n < 1e-9 ? [o * 0.6, o * 0.6] : [x + o * x / n, y + o * y / n];
      }
      b.create("text", [function () { return out(T1)[0]; }, function () { return out(T1)[1]; }, function () { return lab(1); }],
        txt(t.c.blue, 14, { anchorX: "middle", anchorY: "middle" }));
      b.create("text", [function () { return out(T2)[0]; }, function () { return out(T2)[1]; }, function () { return lab(2); }],
        txt(t.c.orange, 14, { anchorX: "middle", anchorY: "middle" }));

      var c = F.controls();
      F.select(c, "Matrix", Object.keys(PRE).map(function (k) { return [k, PRE[k].label]; }), key, function (v) {
        key = v; S = svd2(PRE[key].m);
        b.setBoundingBox([-R(), R(), R(), -R()], true);
        b.fullUpdate(); upd();
      });
      var sl = F.slider(c, "step", { min: 0, max: 3, step: 0.01, value: s, format: function (v) {
        return v < 0.5 ? "x" : v < 1.5 ? "Vᵀx" : v < 2.5 ? "ΣVᵀx" : "UΣVᵀx = Ax";
      } }, function (v) { anim.stop(); s = v; b.update(); upd(); });
      var anim = F.animate(function (dt) { s = Math.min(3, s + dt * 0.8); sl.set(s); b.update(); upd(); return s < 3; });
      F.button(c, "Play ▸", function () { anim.stop(); s = 0; sl.set(0); b.update(); upd(); anim.start(); }).className = "primary";
      var ro = F.readout();
      function upd() {
        var A = PRE[key].m, m = mat2(F, A, 0), a1 = mv(A, v1()), a2 = mv(A, v2());
        var now = s < 0.5 ? "the input circle" : s < 1.5 ? "after Vᵀ (turned)" : s < 2.5 ? "after ΣVᵀ (stretched along the axes)" : "after UΣVᵀ = A (turned again)";
        ro.set("A = " + m[0] + "    σ₁ = " + F.fmt(S.s1, 3) + ",  σ₂ = " + F.fmt(S.s2, 3) + "      showing: " + now +
          "\n    " + m[1] + "    v₁ = " + vec(F, v1(), 3) + " → Av₁ = " + vec(F, a1, 3) + " = σ₁u₁      v₂ = " + vec(F, v2(), 3) + " → Av₂ = " + vec(F, a2, 3) + " = σ₂u₂" +
          "\nlongest stretch ‖A‖₂ = σ₁ = " + F.fmt(S.s1, 3) + "      area of the ellipse ÷ area of the circle = σ₁σ₂ = " + F.fmt(S.s1 * S.s2, 3) + " = |det A|");
      }
      b.update();
      upd();
    }
  });

  /* =============================================================== Ch. 2 */

  Figs.define("c2-jacobian", {
    title: "Zoom in on a curved map and it becomes the linear map J",
    libs: ["jsxgraph"],
    hint: "Left: the input plane. Drag the orange point P and change the size h of the little square around it. Right: what the map does to that square, magnified by 1/h so it keeps the same size. Blue is the true image (f(P + h·u) − f(P)) / h; dashed orange is the Jacobian's prediction J·u. Shrink h and the blue grid settles onto the orange one: that is f(P + Δ) ≈ f(P) + JΔ. The polar map is the change of variables used for the Gaussian integral in §2.8; there det J = r.",
    render: function (F) {
      var t = F.t;
      var MAPS = {
        ex: { label: "f(x, y) = (xy, x + y), the worked example", xl: "x", yl: "y", P: [1, 2], lo: [0, 0], hi: [3, 3],
          f: function (x, y) { return [x * y, x + y]; }, J: function (x, y) { return [[y, x], [1, 1]]; } },
        polar: { label: "polar: (r, φ) ↦ (r cos φ, r sin φ)", xl: "r", yl: "φ", P: [1.5, 0.8], lo: [0.9, 0], hi: [3, 3.1],
          f: function (r, p) { return [r * Math.cos(p), r * Math.sin(p)]; }, J: function (r, p) { return [[Math.cos(p), -r * Math.sin(p)], [Math.sin(p), r * Math.cos(p)]]; } }
      };
      var key = "ex", cur = MAPS[key], h = 0.5, R2 = 4;
      var row = F.el("div", "fig-row", null, F.body);
      var s1 = rowStage(F, row, 330), s2 = rowStage(F, row, 330);
      var BOX = [-0.6, 3.6, 3.6, -0.6];
      var b1 = F.board(s1, { boundingbox: BOX, keepaspectratio: true });
      var b2 = F.board(s2, { boundingbox: [-R2, R2, R2, -R2], keepaspectratio: true });
      b1.addChild(b2);
      var P = b1.create("point", cur.P.slice(), dot(t.c.orange, { name: "P", size: 6, label: { offset: [8, 10], strokeColor: t.c.orange, fontSize: 14 } }));
      P.on("drag", function () {
        var x = clamp(P.X(), cur.lo[0], cur.hi[0]), y = clamp(P.Y(), cur.lo[1], cur.hi[1]);
        if (x !== P.X() || y !== P.Y()) P.setPositionDirectly(JXG.COORDS_BY_USER, [x, y]);
      });
      function px() { return clamp(P.X(), cur.lo[0], cur.hi[0]); }
      function py() { return clamp(P.Y(), cur.lo[1], cur.hi[1]); }
      function g(u1, u2) { var a = cur.f(px() + h * u1, py() + h * u2), o = cur.f(px(), py()); return [(a[0] - o[0]) / h, (a[1] - o[1]) / h]; }
      function lin(u1, u2) { return mv(cur.J(px(), py()), [u1, u2]); }
      var KS = [-1, -0.5, 0, 0.5, 1];
      KS.forEach(function (k) {
        var mid = k === 0, wb = mid ? 1.8 : 1.1;
        b1.create("curve", [function () { return px() + h * k; }, function (u) { return py() + h * u; }, -1, 1], ink(F.alpha(t.c.blue, mid ? 0.95 : 0.6), wb));
        b1.create("curve", [function (u) { return px() + h * u; }, function () { return py() + h * k; }, -1, 1], ink(F.alpha(t.c.blue, mid ? 0.95 : 0.6), wb));
        b2.create("curve", [function (u) { return lin(k, u)[0]; }, function (u) { return lin(k, u)[1]; }, -1, 1], ink(t.c.orange, 1.6, { dash: 2 }));
        b2.create("curve", [function (u) { return lin(u, k)[0]; }, function (u) { return lin(u, k)[1]; }, -1, 1], ink(t.c.orange, 1.6, { dash: 2 }));
        b2.create("curve", [function (u) { return g(k, u)[0]; }, function (u) { return g(k, u)[1]; }, -1, 1], ink(F.alpha(t.c.blue, mid ? 0.95 : 0.65), wb));
        b2.create("curve", [function (u) { return g(u, k)[0]; }, function (u) { return g(u, k)[1]; }, -1, 1], ink(F.alpha(t.c.blue, mid ? 0.95 : 0.65), wb));
      });
      var xl = b1.create("text", [BOX[2] - 0.12, 0.08, function () { return cur.xl; }], txt(t.muted, 13, { anchorX: "right", anchorY: "bottom" }));
      var yl = b1.create("text", [0.1, BOX[1] - 0.12, function () { return cur.yl; }], txt(t.muted, 13, { anchorX: "left", anchorY: "top" }));
      b1.create("text", [BOX[0] + 0.1, BOX[3] + 0.1, "input plane"], txt(t.muted, 12, { anchorX: "left", anchorY: "bottom" }));
      b2.create("text", [function () { return -R2 + 0.04 * R2; }, function () { return -R2 + 0.04 * R2; }, "output change ÷ h (zoomed)"], txt(t.muted, 12, { anchorX: "left", anchorY: "bottom" }));
      void xl; void yl;

      var c = F.controls();
      F.select(c, "Map", Object.keys(MAPS).map(function (k) { return [k, MAPS[k].label]; }), key, function (v) {
        key = v; cur = MAPS[key];
        P.setPositionDirectly(JXG.COORDS_BY_USER, cur.P.slice());
        b1.fullUpdate(); b2.fullUpdate(); upd();
      });
      F.slider(c, "square size h", { min: 0.05, max: 0.8, step: 0.01, value: h, format: function (v) { return F.fmt(v, 2); } }, function (v) {
        h = v; b1.update(); b2.update(); upd();
      });
      var ro = F.readout();
      function upd() {
        var x = px(), y = py(), J = cur.J(x, y), det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
        // keep the zoomed view a sensible size
        var ext = 0;
        [[-1, -1], [-1, 1], [1, -1], [1, 1]].forEach(function (u) {
          var a = lin(u[0], u[1]), q = g(u[0], u[1]);
          ext = Math.max(ext, Math.abs(a[0]), Math.abs(a[1]), Math.abs(q[0]), Math.abs(q[1]));
        });
        var want = Math.max(1.2, 1.2 * ext);
        if (Math.abs(want - R2) / R2 > 0.15) { R2 = want; b2.setBoundingBox([-R2, R2, R2, -R2], true); b2.update(); }
        var gap = 0;
        KS.forEach(function (u1) { KS.forEach(function (u2) { var a = g(u1, u2), q = lin(u1, u2); gap = Math.max(gap, Math.hypot(a[0] - q[0], a[1] - q[1])); }); });
        // area of the true image of the square (shoelace on its boundary) ÷ area of the square
        var poly = [], N = 40, sgn = [[-1, -1, 1, 0], [1, -1, 0, 1], [1, 1, -1, 0], [-1, 1, 0, -1]];
        sgn.forEach(function (e) { for (var i = 0; i < N; i++) { var s = i / N; poly.push(cur.f(x + h * (e[0] + 2 * s * e[2]), y + h * (e[1] + 2 * s * e[3]))); } });
        var area = 0;
        for (var i = 0; i < poly.length; i++) { var p = poly[i], q = poly[(i + 1) % poly.length]; area += p[0] * q[1] - q[0] * p[1]; }
        area = Math.abs(area) / 2 / (4 * h * h);
        var m = mat2(F, J, 2), fp = cur.f(x, y);
        ro.set("P = " + vec(F, [x, y]) + "    f(P) = " + vec(F, fp) + "    h = " + F.fmt(h, 2) +
          "\nJ = " + m[0] + "    det J = " + F.fmt(det, 3) + (key === "polar" ? " = r" : " = y − x") +
          "\n    " + m[1] + "    largest gap between blue and orange: " + F.fmt(gap, 3) + " (shrinks with h)" +
          "\narea of the image ÷ area of the square = " + F.fmt(area, 3) + "  ≈ |det J|: near P, the map scales areas by |det J|");
      }
      b1.on("update", upd);
      b1.update();
      upd();
    }
  });

  Figs.define("c2-taylor", {
    title: "Taylor approximations: the linear term matches the slope, the quadratic term adds the curvature",
    libs: ["plotly"],
    hint: "Blue: the function. Gray: the constant f(x₀). Green: the tangent line f(x₀) + f′(x₀)h. Orange: the quadratic f(x₀) + f′(x₀)h + ½f″(x₀)h². Move the expansion point x₀ and the distance h; the readout compares the three at x₀ + h. Halve h and the linear error drops about 4×, the quadratic error about 8×. The defaults are the worked example, e^0.1.",
    render: function (F) {
      var t = F.t;
      var FN = {
        exp: { label: "eˣ", f: Math.exp, d1: Math.exp, d2: Math.exp, x0: 0, lo: -3, hi: 2.6, y: [-1.5, 8], r: [-2.5, 1.5] },
        sig: { label: "σ(x), the sigmoid", f: sigmoid,
          d1: function (x) { var s = sigmoid(x); return s * (1 - s); },
          d2: function (x) { var s = sigmoid(x); return s * (1 - s) * (1 - 2 * s); }, x0: 1, lo: -6, hi: 6, y: [-0.5, 1.5], r: [-5, 4.5] },
        log: { label: "log x", f: Math.log, d1: function (x) { return 1 / x; }, d2: function (x) { return -1 / (x * x); }, x0: 1, lo: 0.02, hi: 5, y: [-3.5, 2.5], r: [0.3, 3.5] }
      };
      var key = "exp", x0 = 0, h = 0.1;
      var stage = F.stage(340);
      var c = F.controls();
      F.select(c, "Function", Object.keys(FN).map(function (k) { return [k, FN[k].label]; }), key, function (v) {
        key = v; x0 = FN[key].x0;
        xs.input.min = FN[key].r[0]; xs.input.max = FN[key].r[1]; xs.set(x0); draw();
      });
      var xs = F.slider(c, "x₀", { min: FN.exp.r[0], max: FN.exp.r[1], step: 0.05, value: x0, format: function (v) { return F.fmt(v, 2); } }, function (v) { x0 = v; draw(); });
      F.slider(c, "h", { min: 0.05, max: 1.5, step: 0.05, value: h, format: function (v) { return F.fmt(v, 2); } }, function (v) { h = v; draw(); });
      var ro = F.readout();
      function draw() {
        var fn = FN[key];
        var a = clamp(x0, fn.r[0], fn.r[1]);
        var f0 = fn.f(a), d1 = fn.d1(a), d2 = fn.d2(a);
        var hi = Math.max(fn.hi, a + h + 0.3);
        var X = F.linspace(fn.lo, hi, 400);
        function T(k) { return X.map(function (x) { var u = x - a; return k === 0 ? f0 : k === 1 ? f0 + d1 * u : f0 + d1 * u + 0.5 * d2 * u * u; }); }
        var xh = a + h, fx = fn.f(xh);
        var ap = [f0, f0 + d1 * h, f0 + d1 * h + 0.5 * d2 * h * h];
        var yr = fn.y.slice(), span = yr[1] - yr[0];
        [fx].concat(ap).forEach(function (v) { yr[0] = Math.min(yr[0], v - 0.08 * span); yr[1] = Math.max(yr[1], v + 0.08 * span); });
        var traces = [
          { x: X, y: X.map(fn.f), mode: "lines", name: "f(x) = " + fn.label, line: { color: t.c.blue, width: 3 }, hoverinfo: "skip" },
          { x: X, y: T(0), mode: "lines", name: "order 0", line: { color: t.c.gray, width: 1.5, dash: "dot" }, hoverinfo: "skip" },
          { x: X, y: T(1), mode: "lines", name: "order 1 (tangent)", line: { color: t.c.green, width: 2, dash: "dash" }, hoverinfo: "skip" },
          { x: X, y: T(2), mode: "lines", name: "order 2", line: { color: t.c.orange, width: 2.5 }, hoverinfo: "skip" },
          { x: [a], y: [f0], mode: "markers", name: "x₀", marker: { color: t.fg, size: 9 }, showlegend: false, hoverinfo: "skip" },
          { x: [xh, xh, xh, xh], y: [fx].concat(ap), mode: "markers", showlegend: false, hoverinfo: "skip",
            marker: { color: [t.c.blue, t.c.gray, t.c.green, t.c.orange], size: 8, symbol: ["circle", "line-ew-open", "line-ew-open", "line-ew-open"], line: { width: 3, color: [t.c.blue, t.c.gray, t.c.green, t.c.orange] } } }
        ];
        var p = F.plot(stage, traces, {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 48, r: 12, t: 10, b: 40 },
          xaxis: { range: [fn.lo, hi], title: { text: "x" }, zeroline: true },
          yaxis: { range: yr, zeroline: true },
          shapes: [{ type: "line", x0: xh, x1: xh, yref: "paper", y0: 0, y1: 1, line: { color: t.faint, width: 1, dash: "dot" } }]
        });
        var e = ap.map(function (v) { return Math.abs(v - fx); });
        ro.set("x₀ = " + F.fmt(a, 2) + ",  h = " + F.fmt(h, 2) + ":   true value f(x₀ + h) = " + F.fmt(fx, 5) +
          "\norder 0   f(x₀)                          = " + pad(F.fmt(ap[0], 5), 9) + "  error " + sci(F, e[0], 2) +
          "\norder 1   f(x₀) + f′(x₀)h                = " + pad(F.fmt(ap[1], 5), 9) + "  error " + sci(F, e[1], 2) +
          "\norder 2   f(x₀) + f′(x₀)h + ½f″(x₀)h²    = " + pad(F.fmt(ap[2], 5), 9) + "  error " + sci(F, e[2], 2));
        return p;
      }
      return draw();
    }
  });

  Figs.define("c2-gradcheck", {
    title: "Numerical derivatives: centered differences win, until rounding error takes over",
    libs: ["plotly"],
    hint: "The error of two finite-difference estimates of f′(x), against the exact value, for step sizes h from 10⁻¹² to 1 (both axes logarithmic). On the right, truncation error dominates: the forward line has slope 1 (error ∝ h), the centered line slope 2 (error ∝ h²). On the left, the rounding error in f(x ± h) is divided by a tiny h and blows up. Switch to float32 (simulated by rounding every operation): the good range of h shrinks and moves right, which is why gradient checks run in float64.",
    render: function (F) {
      var t = F.t, fr = Math.fround;
      var FN = {
        cube: { label: "f(x) = x³ at x = 1 (the worked example)", x: 1, d: 3,
          f64: function (x) { return x * x * x; }, f32: function (x) { return fr(fr(x * x) * x); } },
        exp: { label: "f(x) = eˣ at x = 0", x: 0, d: 1,
          f64: Math.exp, f32: function (x) { return fr(Math.exp(x)); } }
      };
      var key = "cube", prec = "f64";
      var stage = F.stage(340);
      var c = F.controls();
      F.select(c, "Function", Object.keys(FN).map(function (k) { return [k, FN[k].label]; }), key, function (v) { key = v; draw(); });
      F.select(c, "Precision", [["f64", "float64"], ["f32", "float32 (simulated)"]], prec, function (v) { prec = v; draw(); });
      var ro = F.readout();
      var E = F.linspace(-12, 0, 121), H = E.map(function (e) { return Math.pow(10, e); });
      function draw() {
        var fn = FN[key], x = fn.x, fw = [], ce = [];
        H.forEach(function (h) {
          var a, b;
          if (prec === "f64") {
            a = (fn.f64(x + h) - fn.f64(x)) / h;
            b = (fn.f64(x + h) - fn.f64(x - h)) / (2 * h);
          } else {
            var xf = fr(x), hf = fr(h), xp = fr(xf + hf), xm = fr(xf - hf);
            a = fr(fr(fn.f32(xp) - fn.f32(xf)) / hf);
            b = fr(fr(fn.f32(xp) - fn.f32(xm)) / fr(2 * h));
          }
          var ea = Math.abs(a - fn.d), eb = Math.abs(b - fn.d);
          fw.push(ea > 0 ? ea : null); ce.push(eb > 0 ? eb : null);
        });
        function best(arr) { var k = -1; arr.forEach(function (v, i) { if (v != null && (k < 0 || v < arr[k])) k = i; }); return k; }
        var bf = best(fw), bc = best(ce), i01 = 110;   // H[110] = 0.1
        var p = F.plot(stage, [
          { x: H, y: fw, mode: "lines", name: "forward (f(x+h) − f(x)) / h", line: { color: t.c.blue, width: 2.5 }, connectgaps: false,
            hovertemplate: "h = %{x:.1e}<br>error %{y:.1e}<extra>forward</extra>" },
          { x: H, y: ce, mode: "lines", name: "centered (f(x+h) − f(x−h)) / 2h", line: { color: t.c.orange, width: 2.5 }, connectgaps: false,
            hovertemplate: "h = %{x:.1e}<br>error %{y:.1e}<extra>centered</extra>" },
          { x: [H[bf], H[bc]], y: [fw[bf], ce[bc]], mode: "markers", showlegend: false, hoverinfo: "skip",
            marker: { size: 10, color: [t.c.blue, t.c.orange], symbol: "circle-open", line: { width: 2.5 } } }
        ], {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 60, r: 14, t: 10, b: 46 },
          xaxis: { type: "log", title: { text: "step size h" }, range: [-12, 0], dtick: 1, exponentformat: "power" },
          yaxis: { type: "log", title: { text: "|estimate − true f′(x)|" }, range: [-13, 1], dtick: 2, exponentformat: "power" }
        });
        ro.set((prec === "f64" ? "float64" : "float32") + ", " + fn.label +
          "\nforward:   smallest error " + sci(F, fw[bf], 1) + " at h ≈ " + sci(F, H[bf], 0) + "      at h = 0.1 the estimate is off by " + sci(F, fw[i01], 2) +
          "\ncentered:  smallest error " + sci(F, ce[bc], 1) + " at h ≈ " + sci(F, H[bc], 0) + "      at h = 0.1 the estimate is off by " + sci(F, ce[i01], 2));
        return p;
      }
      return draw();
    }
  });

  /* =============================================================== Ch. 3 */

  Figs.define("c3-mvn", {
    title: "A 2-D Gaussian: the covariance matrix's eigenvectors are the axes of the bell",
    libs: ["plotly"],
    hint: "600 points drawn from N(0, Σ) (the same underlying random numbers each time, so the cloud morphs as you move the sliders). σ₁ and σ₂ are the spreads of x₁ and x₂, ρ their correlation. The ellipses are the 1σ and 2σ contours of the density; the arrows are the eigenvectors of Σ, each drawn √λᵢ long: the standard deviation along that axis.",
    render: function (F) {
      var t = F.t, N = 600, rz = F.rng(5), Z = [];
      for (var i = 0; i < N; i++) Z.push([F.randn(rz), F.randn(rz)]);
      var in1 = 0, in2 = 0;
      Z.forEach(function (z) { var d = z[0] * z[0] + z[1] * z[1]; if (d <= 1) in1++; if (d <= 4) in2++; });
      var s1 = 1.5, s2 = 0.8, rho = 0.6;
      var stage = F.stage(400);
      stage.style.maxWidth = "560px"; stage.style.margin = "0 auto";
      var c = F.controls();
      F.slider(c, "σ₁", { min: 0.3, max: 2, step: 0.05, value: s1 }, function (v) { s1 = v; draw(); });
      F.slider(c, "σ₂", { min: 0.3, max: 2, step: 0.05, value: s2 }, function (v) { s2 = v; draw(); });
      F.slider(c, "ρ", { min: -0.95, max: 0.95, step: 0.05, value: rho }, function (v) { rho = v; draw(); });
      var ro = F.readout();
      function draw() {
        var S11 = s1 * s1, S22 = s2 * s2, S12 = rho * s1 * s2;
        var L21 = rho * s2, L22 = s2 * Math.sqrt(1 - rho * rho);
        var X = Z.map(function (z) { return s1 * z[0]; }), Y = Z.map(function (z) { return L21 * z[0] + L22 * z[1]; });
        var mid = (S11 + S22) / 2, rad = Math.sqrt((S11 - S22) * (S11 - S22) / 4 + S12 * S12);
        var l1 = mid + rad, l2 = Math.max(0, mid - rad), ang = 0.5 * Math.atan2(2 * S12, S11 - S22);
        var q1 = [Math.cos(ang), Math.sin(ang)], q2 = [-Math.sin(ang), Math.cos(ang)];
        function ell(k) {
          var th = F.linspace(0, 2 * Math.PI, 120);
          return { x: th.map(function (a) { return k * (Math.sqrt(l1) * Math.cos(a) * q1[0] + Math.sqrt(l2) * Math.sin(a) * q2[0]); }),
            y: th.map(function (a) { return k * (Math.sqrt(l1) * Math.cos(a) * q1[1] + Math.sqrt(l2) * Math.sin(a) * q2[1]); }) };
        }
        var e1 = ell(1), e2 = ell(2);
        function arrow(q, l, col, name) {
          var x = Math.sqrt(l) * q[0], y = Math.sqrt(l) * q[1];
          return [{ x: x, y: y, ax: 0, ay: 0, xref: "x", yref: "y", axref: "x", ayref: "y", showarrow: true, arrowhead: 2, arrowsize: 1, arrowwidth: 3, arrowcolor: col, text: "" },
            { x: x * 1.18 + 0.12 * (x >= 0 ? 1 : -1), y: y * 1.18 + 0.12, xref: "x", yref: "y", showarrow: false, text: name, font: { color: col, size: 13 } }];
        }
        var p = F.plot(stage, [
          { x: X, y: Y, mode: "markers", marker: { size: 4, color: F.alpha(t.c.blue, 0.35) }, hoverinfo: "skip", name: "samples" },
          { x: e1.x, y: e1.y, mode: "lines", line: { color: t.c.purple, width: 2 }, hoverinfo: "skip", name: "1σ" },
          { x: e2.x, y: e2.y, mode: "lines", line: { color: t.c.purple, width: 1.5, dash: "dash" }, hoverinfo: "skip", name: "2σ" }
        ], {
          margin: { l: 44, r: 10, t: 10, b: 40 },
          xaxis: { range: [-4.6, 4.6], title: { text: "x₁" }, dtick: 1, zeroline: true },
          yaxis: { range: [-4.6, 4.6], title: { text: "x₂" }, dtick: 1, scaleanchor: "x", zeroline: true },
          annotations: arrow(q1, l1, t.c.orange, "√λ₁ q₁").concat(arrow(q2, l2, t.c.green, "√λ₂ q₂"))
        });
        var m = mat2(F, [[S11, S12], [S12, S22]], 2);
        ro.set("Σ = " + m[0] + "    eigenvalues λ₁ = " + F.fmt(l1, 3) + ", λ₂ = " + F.fmt(l2, 3) + ": the variances along the ellipse's two axes" +
          "\n    " + m[1] + "    first axis q₁ at " + F.fmt(ang * 180 / Math.PI, 1) + "°;  λ₁ + λ₂ = " + F.fmt(l1 + l2, 3) + " = σ₁² + σ₂² (the trace)" +
          "\ninside the 1σ ellipse: " + F.fmt(100 * in1 / N, 1) + "% of the points (theory in 2-D: 1 − e^−½ = 39.3%);  inside 2σ: " + F.fmt(100 * in2 / N, 1) + "% (theory 1 − e^−2 = 86.5%)");
        return p;
      }
      return draw();
    }
  });

  Figs.define("c3-map", {
    title: "MAP = maximum likelihood plus a pull toward zero: a Gaussian prior is weight decay",
    libs: ["plotly"],
    hint: "Estimating one number θ from n noisy measurements (toy data, drawn around θ = 2, ticks along the bottom). Blue: the negative log-likelihood, lowest at the sample mean (the MLE). Gray: the penalty θ²/(2τ²) from a prior θ ~ N(0, τ²). Orange: their sum, lowest at the MAP estimate. A narrow prior (small τ) pulls hard toward 0; more data makes the blue bowl steeper and the prior matters less.",
    render: function (F) {
      var t = F.t, r = F.rng(17), DATA = [];
      for (var i = 0; i < 100; i++) DATA.push(2 + F.randn(r));
      var n = 3, tau = 0.5;
      var stage = F.stage(330);
      var c = F.controls();
      F.slider(c, "data points n", { min: 1, max: 100, step: 1, value: n, format: function (v) { return String(v); } }, function (v) { n = v; draw(); });
      F.slider(c, "prior width τ", { min: -1, max: 0.7, step: 0.01, value: Math.log10(tau), format: function (v) { return F.fmt(Math.pow(10, v), 2); } },
        function (v) { tau = Math.pow(10, v); draw(); });
      var ro = F.readout();
      function draw() {
        var xs = DATA.slice(0, n), mean = 0;
        xs.forEach(function (x) { mean += x; }); mean /= n;
        var lam = 1 / (tau * tau), map = n * mean / (n + lam);
        var TH = F.linspace(-1, 4, 401);
        var nll = TH.map(function (th) { return 0.5 * n * (th - mean) * (th - mean); });
        var pen = TH.map(function (th) { return 0.5 * lam * th * th; });
        var tmin = 0.5 * n * (map - mean) * (map - mean) + 0.5 * lam * map * map;
        var tot = TH.map(function (th, k) { return nll[k] + pen[k] - tmin; });
        function vline(x, col, dash) { return { type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: col, width: 2, dash: dash } }; }
        // the MAP estimate is always nearer 0 than the MLE: label it on its far side
        function lab(x, s, col, side) { return { x: x, y: 0.97, yref: "paper", text: " " + s + " ", showarrow: false, font: { color: col, size: 12 }, xanchor: side, yanchor: "top" }; }
        var mapLeft = map <= mean;
        var p = F.plot(stage, [
          { x: TH, y: nll, mode: "lines", name: "NLL (data)", line: { color: t.c.blue, width: 2.2 }, hoverinfo: "skip" },
          { x: TH, y: pen, mode: "lines", name: "penalty θ²/(2τ²) from the prior", line: { color: t.c.gray, width: 2, dash: "dash" }, hoverinfo: "skip" },
          { x: TH, y: tot, mode: "lines", name: "sum (shifted down to touch 0)", line: { color: t.c.orange, width: 3 }, hoverinfo: "skip" },
          { x: xs, y: xs.map(function () { return 0.12; }), mode: "markers", name: "data", marker: { symbol: "line-ns-open", size: 12, color: t.muted, line: { width: 1.5 } }, hoverinfo: "skip" }
        ], {
          showlegend: true, legend: { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 48, r: 12, t: 30, b: 42 },
          xaxis: { range: [-1, 4], title: { text: "θ" }, zeroline: true },
          yaxis: { range: [0, 6], title: { text: "−log probability (up to a constant)" } },
          shapes: [vline(mean, t.c.blue, "dot"), vline(map, t.c.orange, "solid")],
          annotations: [lab(mean, "MLE", t.c.blue, mapLeft ? "left" : "right"), lab(map, "MAP", t.c.orange, mapLeft ? "right" : "left")]
        });
        ro.set("n = " + n + " data points, sample mean x̄ = " + F.fmt(mean, 3) + " = the MLE" +
          "\nprior θ ~ N(0, τ²) with τ = " + F.fmt(tau, 2) + "  →  penalty θ²/(2τ²) = (λ/2)θ² with λ = 1/τ² = " + F.fmt(lam, 2) + "  (L2 / weight decay)" +
          "\nMAP = x̄ · n / (n + λ) = " + F.fmt(mean, 3) + " × " + F.fmt(n / (n + lam), 3) + " = " + F.fmt(map, 3) + "   (pulled toward 0)");
        return p;
      }
      return draw();
    }
  });

  Figs.define("c3-gumbel", {
    title: "The Gumbel-max trick: add noise to the logits, take the argmax, and you sample from the softmax",
    libs: ["plotly"],
    hint: "Logits z = (2, 1, 0, −1), as in the code below. Each draw adds fresh standard Gumbel noise gₖ = −log(−log uₖ) to every logit and picks the largest zₖ + gₖ (left; the dashes mark zₖ alone). Right: how often each token has won so far, next to softmax(z); the figure opens after 100 draws. Press “Draw 1,000” a few times: the shares settle onto the softmax probabilities, as Theorem 3.10 promises.",
    render: function (F) {
      var t = F.t, z = [2, 1, 0, -1], p = F.softmax(z), K = z.length;
      var CAT = z.map(function (v, k) { return "token " + (k + 1) + " (z = " + F.fmt(v, 0) + ")"; });
      var rnd = F.rng(2024), counts = [0, 0, 0, 0], total = 0, last = null, winner = -1;
      function gumbel() { var u = rnd() * (1 - 2e-12) + 1e-12; return -Math.log(-Math.log(u)); }
      function drawOnce() {
        var g = z.map(gumbel), s = z.map(function (v, k) { return v + g[k]; }), w = 0;
        for (var k = 1; k < K; k++) if (s[k] > s[w]) w = k;
        counts[w]++; total++; last = g; winner = w;
      }
      var row = F.el("div", "fig-row", null, F.body);
      var left = F.el("div", "fig-stage", null, row); left.style.height = "300px";
      var right = F.el("div", "fig-stage", null, row); right.style.height = "300px";
      var c = F.controls();
      F.button(c, "Draw once ▸", function () { drawOnce(); draw(); }).className = "primary";
      F.button(c, "Draw 1,000", function () { for (var i = 0; i < 1000; i++) drawOnce(); draw(); });
      F.button(c, "Reset", function () { counts = [0, 0, 0, 0]; total = 0; rnd = F.rng(2024); drawOnce(); draw(); });
      var ro = F.readout();
      function draw() {
        var s = z.map(function (v, k) { return v + last[k]; });
        var share = counts.map(function (n) { return total ? n / total : 0; });
        var p1 = F.plot(left, [
          { type: "bar", x: CAT, y: s, name: "zₖ + gₖ", marker: { color: s.map(function (v, k) { return k === winner ? t.c.orange : F.alpha(t.c.blue, 0.6); }) },
            hovertemplate: "%{x}<br>z + g = %{y:.2f}<extra></extra>" },
          { x: CAT, y: z, mode: "markers", name: "zₖ", marker: { symbol: "line-ew-open", size: 34, color: t.fg, line: { width: 2.5, color: t.fg } }, hoverinfo: "skip" }
        ], {
          margin: { l: 44, r: 8, t: 26, b: 56 },
          yaxis: { range: [-4, 8], title: { text: "logit + noise" }, zeroline: true, zerolinecolor: t.axis },
          xaxis: { tickfont: { size: 10 } },
          annotations: [{ text: "this draw: token " + (winner + 1) + " wins", x: 0.5, xref: "paper", y: 1, yref: "paper", yanchor: "bottom", showarrow: false, font: { size: 12, color: t.muted } }]
        });
        var p2 = F.plot(right, [
          { type: "bar", x: CAT, y: share, name: "share of " + total + " draws", marker: { color: t.c.blue }, hovertemplate: "%{x}<br>%{y:.3f}<extra>observed</extra>" },
          { type: "bar", x: CAT, y: p, name: "softmax(z)", marker: { color: F.alpha(t.c.orange, 0.85) }, hovertemplate: "%{x}<br>%{y:.3f}<extra>softmax</extra>" }
        ], {
          barmode: "group", showlegend: true, legend: { x: 0.99, xanchor: "right", y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 44, r: 8, t: 26, b: 56 },
          yaxis: { range: [0, 1], title: { text: "probability" } },
          xaxis: { tickfont: { size: 10 } },
          annotations: [{ text: "wins so far vs softmax", x: 0.5, xref: "paper", y: 1, yref: "paper", yanchor: "bottom", showarrow: false, font: { size: 12, color: t.muted } }]
        });
        var gap = 0; share.forEach(function (v, k) { gap = Math.max(gap, Math.abs(v - p[k])); });
        ro.set("draw " + total + ":  noise g = (" + last.map(function (v) { return F.fmt(v, 2); }).join(", ") + ")   z + g = (" +
          s.map(function (v) { return F.fmt(v, 2); }).join(", ") + ")   argmax → token " + (winner + 1) +
          "\nafter " + total + " draws:  shares (" + share.map(function (v) { return F.fmt(v, 3); }).join(", ") + ")   softmax (" +
          p.map(function (v) { return F.fmt(v, 3); }).join(", ") + ")   largest gap " + F.fmt(gap, 3));
        return Promise.all([p1, p2]);
      }
      // open after 100 draws, so the default already shows the shares approaching the softmax
      for (var i0 = 0; i0 < 100; i0++) drawOnce();
      return draw();
    }
  });

  /* =============================================================== Ch. 4 */

  Figs.define("c4-jensen", {
    title: "Jensen's inequality: for a convex curve, the average of φ(x) sits above φ of the average",
    libs: ["jsxgraph"],
    hint: "X takes the value x₁ with probability λ and x₂ otherwise. Drag x₁ and x₂ along the axis and change λ. Orange: the point (E X, E φ(X)), always on the chord. Green: (E X, φ(E X)), on the curve. For a convex φ the chord lies above the curve, so the red gap is never negative. With φ = −log x this is the step that proves KL ≥ 0 (Theorem 4.8). The defaults are the worked example: x = 1 or 3, φ = x².",
    render: function (F) {
      var t = F.t;
      var PH = {
        sq: { label: "φ(x) = x²", f: function (x) { return x * x; }, box: [-1.4, 10.5, 4.4, -1.2], x1: 1, x2: 3, lo: -1.2, hi: 4.2 },
        nlog: { label: "φ(x) = −log x", f: function (x) { return -Math.log(x); }, box: [-0.35, 3.3, 5.3, -2.2], x1: 0.4, x2: 3, lo: 0.05, hi: 5.1 },
        exp: { label: "φ(x) = eˣ", f: Math.exp, box: [-2.6, 8.2, 2.6, -1], x1: -1.5, x2: 1.8, lo: -2.4, hi: 2.1 }
      };
      var key = "sq", ph = PH[key], lam = 0.5;
      var stage = F.stage(360);
      var b = F.board(stage, { boundingbox: ph.box, keepaspectratio: false });
      b.create("functiongraph", [function (x) { return ph.f(x); }, function () { return ph.lo; }, function () { return ph.hi; }], ink(t.c.blue, 3));
      var G1 = b.create("glider", [ph.x1, 0, b.defaultAxes.x], dot(t.c.blue, { name: "x₁", size: 6, label: { offset: [-6, -16], strokeColor: t.c.blue, fontSize: 14 } }));
      var G2 = b.create("glider", [ph.x2, 0, b.defaultAxes.x], dot(t.c.blue, { name: "x₂", size: 6, label: { offset: [-6, -16], strokeColor: t.c.blue, fontSize: 14 } }));
      function x1() { return clamp(G1.X(), ph.lo, ph.hi); }
      function x2() { return clamp(G2.X(), ph.lo, ph.hi); }
      function ex() { return lam * x1() + (1 - lam) * x2(); }
      function eph() { return lam * ph.f(x1()) + (1 - lam) * ph.f(x2()); }
      var A1 = b.create("point", [x1, function () { return ph.f(x1()); }], dot(t.c.blue, { size: 4, fixed: true }));
      var A2 = b.create("point", [x2, function () { return ph.f(x2()); }], dot(t.c.blue, { size: 4, fixed: true }));
      b.create("segment", [G1, A1], ink(t.muted, 1.2, { dash: 2 }));
      b.create("segment", [G2, A2], ink(t.muted, 1.2, { dash: 2 }));
      b.create("segment", [A1, A2], ink(t.c.orange, 2, { dash: 3 }));
      var Mp = b.create("point", [ex, eph], dot(t.c.orange, { size: 6, fixed: true, name: "E φ(X)", label: { offset: [10, 6], strokeColor: t.c.orange, fontSize: 13 } }));
      var Cp = b.create("point", [ex, function () { return ph.f(ex()); }], dot(t.c.green, { size: 6, fixed: true, name: "φ(E X)", label: { offset: [10, -14], strokeColor: t.c.green, fontSize: 13 } }));
      b.create("segment", [Mp, Cp], ink(t.c.red, 3.5));
      var EX = b.create("point", [ex, 0], dot(t.fg, { size: 3, fixed: true, name: "E X", label: { offset: [-10, 14], strokeColor: t.fg, fontSize: 13 } }));
      b.create("segment", [EX, Cp], ink(t.faint, 1.2, { dash: 2 }));

      var c = F.controls();
      F.select(c, "φ", Object.keys(PH).map(function (k) { return [k, PH[k].label]; }), key, function (v) {
        key = v; ph = PH[key];
        b.setBoundingBox(ph.box, false);
        G1.setPosition(JXG.COORDS_BY_USER, [ph.x1, 0]); G2.setPosition(JXG.COORDS_BY_USER, [ph.x2, 0]);
        b.fullUpdate(); upd();
      });
      F.slider(c, "λ = P(X = x₁)", { min: 0, max: 1, step: 0.01, value: lam }, function (v) { lam = v; b.update(); upd(); });
      var ro = F.readout();
      function upd() {
        var a = x1(), d = x2(), m = ex(), fm = ph.f(m), e = eph();
        ro.set(ph.label + ":   X = " + F.fmt(a, 2) + " with probability " + F.fmt(lam, 2) + ",  " + F.fmt(d, 2) + " with probability " + F.fmt(1 - lam, 2) +
          "\nE X = " + F.fmt(m, 3) + "      φ(E X) = " + F.fmt(fm, 4) + "      E φ(X) = " + F.fmt(lam, 2) + "·" + F.fmt(ph.f(a), 3) + " + " + F.fmt(1 - lam, 2) + "·" + F.fmt(ph.f(d), 3) + " = " + F.fmt(e, 4) +
          "\nJensen gap E φ(X) − φ(E X) = " + F.fmt(e - fm, 4) + "  ≥ 0");
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("c4-code-tree", {
    title: "A prefix code is a binary tree: a codeword of length ℓ uses up 2⁻ˡ of it",
    libs: ["d3"],
    hint: "Each codeword is a node of the tree (left = 0, right = 1) and claims every branch below it, so no codeword can be the start of another. A codeword of length ℓ owns 2⁻ˡ of the 16 slots on the bottom row; the slots can't run out, which is the Kraft inequality. The lengths are Shannon's ℓ = ⌈−log₂ p⌉. For the worked example they equal −log₂ p exactly and the average length equals the entropy; for the others, rounding up leaves slots unused and costs up to 1 extra bit.",
    render: function (F) {
      var t = F.t;
      var PRE = {
        ex: { label: "½, ¼, ⅛, ⅛ (the worked example)", p: [0.5, 0.25, 0.125, 0.125] },
        a: { label: "0.4, 0.3, 0.2, 0.1", p: [0.4, 0.3, 0.2, 0.1] },
        skew: { label: "0.7, 0.1, 0.1, 0.1", p: [0.7, 0.1, 0.1, 0.1] },
        uni: { label: "uniform, ¼ each", p: [0.25, 0.25, 0.25, 0.25] }
      };
      var SYM = ["A", "B", "C", "D"], COL = [t.c.blue, t.c.orange, t.c.green, t.c.purple];
      var D = 4, W = 640, H = 314, top = 24, dy = 56, X0 = 14, X1 = W - 14;
      var svg = d3stage(F, W, H);
      var gTree = svg.append("g"), gOwn = svg.append("g"), gNodes = svg.append("g"), gSlots = svg.append("g");
      function nx(d, i) { return X0 + (i + 0.5) * (X1 - X0) / Math.pow(2, d); }
      function ny(d) { return top + d * dy; }
      var key = "ex";
      var c = F.controls();
      F.select(c, "Probabilities of A, B, C, D", Object.keys(PRE).map(function (k) { return [k, PRE[k].label]; }), key, function (v) { key = v; draw(); });
      var ro = F.readout();
      function code() {
        var items = PRE[key].p.map(function (p, k) { return { k: k, p: p, len: Math.ceil(-Math.log2(p) - 1e-9) }; });
        var order = items.slice().sort(function (a, b) { return a.len - b.len || a.k - b.k; });
        var v = 0, prev = order[0].len;
        order.forEach(function (it, i) {
          if (i > 0) { v = (v + 1) * Math.pow(2, it.len - prev); prev = it.len; }
          it.code = v;
          var s = v.toString(2); while (s.length < it.len) s = "0" + s;
          it.bits = s;
        });
        return items;
      }
      function draw() {
        var items = code(), owner = [], d, i;
        for (i = 0; i < Math.pow(2, D); i++) owner.push(-1);
        items.forEach(function (it) {
          var lo = it.code * Math.pow(2, D - it.len), hi = (it.code + 1) * Math.pow(2, D - it.len);
          for (var j = lo; j < hi; j++) owner[j] = it.k;
        });
        gTree.selectAll("*").remove(); gOwn.selectAll("*").remove(); gNodes.selectAll("*").remove(); gSlots.selectAll("*").remove();
        // the full tree, faint, with 0/1 edge labels
        for (d = 0; d < D; d++) {
          for (i = 0; i < Math.pow(2, d); i++) {
            [0, 1].forEach(function (bit) {
              var cx = nx(d + 1, 2 * i + bit), cy = ny(d + 1), px = nx(d, i), py = ny(d);
              gTree.append("line").attr("x1", px).attr("y1", py).attr("x2", cx).attr("y2", cy).attr("stroke", t.faint).attr("stroke-width", 1.2);
              gTree.append("text").attr("x", (px + cx) / 2 + (bit ? 5 : -5)).attr("y", (py + cy) / 2 - 3).attr("text-anchor", bit ? "start" : "end")
                .attr("font-size", d < 2 ? 13 : 11).attr("fill", t.muted).attr("font-family", t.mono).text(bit);
            });
          }
        }
        for (d = 1; d <= D; d++) for (i = 0; i < Math.pow(2, d); i++)
          gNodes.append("circle").attr("cx", nx(d, i)).attr("cy", ny(d)).attr("r", 3).attr("fill", t.faint);
        gNodes.append("circle").attr("cx", nx(0, 0)).attr("cy", ny(0)).attr("r", 5).attr("fill", t.muted);
        // each codeword: its path, its subtree (shaded) and its node
        items.forEach(function (it) {
          var col = COL[it.k], idx = 0, lo = it.code * Math.pow(2, D - it.len), hi = (it.code + 1) * Math.pow(2, D - it.len);
          var cw = (X1 - X0) / Math.pow(2, D);
          for (var j = 0; j < it.len; j++) {
            var bit = +it.bits[j], nidx = 2 * idx + bit;
            gOwn.append("line").attr("x1", nx(j, idx)).attr("y1", ny(j)).attr("x2", nx(j + 1, nidx)).attr("y2", ny(j + 1))
              .attr("stroke", col).attr("stroke-width", 3);
            idx = nidx;
          }
          var x = nx(it.len, idx), y = ny(it.len);
          if (it.len < D) {
            gOwn.append("path").attr("d", "M" + x + "," + y + " L" + (X0 + hi * cw - 2) + "," + ny(D) + " L" + (X0 + lo * cw + 2) + "," + ny(D) + " Z")
              .attr("fill", F.alpha(col, 0.13)).attr("stroke", F.alpha(col, 0.35));
          }
          gNodes.append("circle").attr("cx", x).attr("cy", y).attr("r", 13).attr("fill", col);
          gNodes.append("text").attr("x", x).attr("y", y + 5).attr("text-anchor", "middle").attr("font-size", 14).attr("font-weight", 700)
            .attr("fill", t.bg).text(SYM[it.k]);
          // the codeword: right of the node, or above it on the crowded bottom row
          var lt = gNodes.append("text").attr("font-family", t.mono).attr("font-weight", 700).attr("fill", col)
            .attr("stroke", t.bg).attr("stroke-width", 4).attr("paint-order", "stroke").text(it.bits);
          if (it.len < D) lt.attr("x", x + 17).attr("y", y + 5).attr("font-size", 14);
          else lt.attr("x", x).attr("y", y - 17).attr("text-anchor", "middle").attr("font-size", 12);
        });
        // the 16 slots at depth D
        var cw2 = (X1 - X0) / Math.pow(2, D), used = 0;
        owner.forEach(function (o, j) {
          if (o >= 0) used++;
          gSlots.append("rect").attr("x", X0 + j * cw2 + 2).attr("y", ny(D) + 22).attr("width", cw2 - 4).attr("height", 16).attr("rx", 3)
            .attr("fill", o >= 0 ? F.alpha(COL[o], 0.6) : "none").attr("stroke", o >= 0 ? COL[o] : t.faint).attr("stroke-dasharray", o >= 0 ? null : "3 2");
        });
        gSlots.append("text").attr("x", W / 2).attr("y", ny(D) + 56).attr("text-anchor", "middle").attr("font-size", 13).attr("fill", t.muted)
          .text("the 2⁴ = 16 slots at depth 4: " + used + " used" + (used < 16 ? ", " + (16 - used) + " left empty (dashed)" : ", none wasted"));
        var H2 = 0, EL = 0, kraft = 0;
        var lines = ["symbol  p       −log₂ p   ℓ = ⌈−log₂ p⌉   codeword   2⁻ˡ"];
        items.forEach(function (it) {
          var inf = -Math.log2(it.p);
          H2 += it.p * inf; EL += it.p * it.len; kraft += Math.pow(2, -it.len);
          lines.push(pad(SYM[it.k], 8) + pad(F.fmt(it.p, 3), 8) + pad(F.fmt(inf, 3), 10) + pad(it.len, 16) + pad(it.bits, 11) + "1/" + Math.pow(2, it.len));
        });
        lines.push("Kraft: Σ 2⁻ˡ = " + F.fmt(kraft, 4) + " ≤ 1      average length E[ℓ] = " + F.fmt(EL, 3) + " bits      entropy H = " + F.fmt(H2, 3) +
          " bits      (H ≤ E[ℓ] < H + 1)");
        ro.set(lines.join("\n"));
      }
      draw();
    }
  });

  Figs.define("c4-forward-reverse", {
    title: "Fitting one bell to two peaks: forward KL covers both, reverse KL picks one",
    libs: ["plotly"],
    hint: "Gray: a two-peaked “true” distribution p (toy). Blue: the single Gaussian q that minimizes the forward KL(p‖q); it is the one with p's mean and variance, smeared over both peaks. Orange: the Gaussian that minimizes the reverse KL(q‖p), found numerically; it sits on one peak and ignores the other. Pull the peaks apart, or make one heavier. When they overlap, the two fits agree.",
    render: function (F) {
      var t = F.t, s0 = 0.7, dx = 0.02, X = F.linspace(-8, 8, 801);
      var dist = 4, w = 0.5;
      function gpdf(x, m, s) { var u = (x - m) / s; return Math.exp(-0.5 * u * u) / (s * Math.sqrt(2 * Math.PI)); }
      var stage = F.stage(330);
      var c = F.controls();
      F.slider(c, "distance between the peaks", { min: 0, max: 6, step: 0.1, value: dist, format: function (v) { return F.fmt(v, 1); } }, function (v) { dist = v; draw(); });
      F.slider(c, "weight of the right peak", { min: 0.2, max: 0.8, step: 0.05, value: w, format: function (v) { return F.fmt(v, 2); } }, function (v) { w = v; draw(); });
      var ro = F.readout();
      function draw() {
        var mR = dist / 2, mL = -dist / 2;
        var P = X.map(function (x) { return w * gpdf(x, mR, s0) + (1 - w) * gpdf(x, mL, s0); });
        var LP = P.map(function (v) { return Math.log(v); });
        function klqp(m, s) {   // ∫ q log q − ∫ q log p, with the Gaussian's ∫ q log q in closed form
          var a = 0;
          for (var i = 0; i < X.length; i++) a += gpdf(X[i], m, s) * LP[i];
          return -0.5 * Math.log(2 * Math.PI * Math.E * s * s) - a * dx;
        }
        function klpq(m, s) {
          var a = 0;
          for (var i = 0; i < X.length; i++) { var u = (X[i] - m) / s; a += P[i] * (LP[i] + 0.5 * u * u + Math.log(s * Math.sqrt(2 * Math.PI))); }
          return a * dx;
        }
        var muF = w * mR + (1 - w) * mL, sF = Math.sqrt(s0 * s0 + w * mR * mR + (1 - w) * mL * mL - muF * muF);
        // reverse KL: coarse grid (right to left, so ties go to the right peak), then coordinate refinement
        var best = null, m, ls;
        for (m = 5; m >= -5; m -= 0.25) for (ls = Math.log(0.3); ls <= Math.log(4) + 1e-9; ls += 0.18) {
          var v = klqp(m, Math.exp(ls));
          if (!best || v < best[0] - 1e-12) best = [v, m, ls];
        }
        var stepM = 0.125, stepS = 0.09;
        for (var it = 0; it < 40 && (stepM > 1e-3 || stepS > 1e-3); it++) {
          var moved = false;
          [[stepM, 0], [-stepM, 0], [0, stepS], [0, -stepS]].forEach(function (d) {
            var v2 = klqp(best[1] + d[0], Math.exp(best[2] + d[1]));
            if (v2 < best[0] - 1e-12) { best = [v2, best[1] + d[0], best[2] + d[1]]; moved = true; }
          });
          if (!moved) { stepM /= 2; stepS /= 2; }
        }
        var muR = best[1], sR = Math.exp(best[2]);
        var p = F.plot(stage, [
          { x: X, y: P, mode: "lines", name: "p (true)", fill: "tozeroy", fillcolor: F.alpha(t.c.gray, 0.25), line: { color: t.c.gray, width: 1.5 }, hoverinfo: "skip" },
          { x: X, y: X.map(function (x) { return gpdf(x, muF, sF); }), mode: "lines", name: "q minimizing KL(p‖q): forward", line: { color: t.c.blue, width: 3 }, hoverinfo: "skip" },
          { x: X, y: X.map(function (x) { return gpdf(x, muR, sR); }), mode: "lines", name: "q minimizing KL(q‖p): reverse", line: { color: t.c.orange, width: 3, dash: "dash" }, hoverinfo: "skip" }
        ], {
          showlegend: true, legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 48, r: 12, t: 10, b: 40 },
          xaxis: { range: [-7, 7], title: { text: "x" } },
          yaxis: { range: [0, 0.8], title: { text: "density" } }
        });
        ro.set("forward fit  q = N(" + F.fmt(muF, 2) + ", " + F.fmt(sF, 2) + "²):   KL(p‖q) = " + F.fmt(klpq(muF, sF), 3) + "   KL(q‖p) = " + F.fmt(klqp(muF, sF), 3) +
          "\nreverse fit  q = N(" + F.fmt(muR, 2) + ", " + F.fmt(sR, 2) + "²):   KL(p‖q) = " + F.fmt(klpq(muR, sR), 3) + "   KL(q‖p) = " + F.fmt(best[0], 3) +
          "      (nats; each fit wins on its own objective)");
        return p;
      }
      return draw();
    }
  });

  /* =============================================================== Ch. 5 */

  Figs.define("c5-descent-lemma", {
    title: "Smoothness puts the loss under a parabola; a step of 1/L lands at that parabola's bottom",
    libs: ["jsxgraph"],
    hint: "Blue: a non-convex loss f (toy) whose curvature never exceeds L in size. Orange: the bowl f(x) + f′(x)(y − x) + (L/2)(y − x)² touching it at the orange point; the descent lemma says f never rises above it. Drag the orange point along the axis and change the step size: the green point is where one gradient step lands, and it is always at or below the hollow point on the bowl. At η = 1/L the step lands at the bowl's bottom; beyond η = 2/L the bowl no longer promises any decrease. Press “Take the step” to walk downhill.",
    render: function (F) {
      var t = F.t;
      function f(x) { return 0.2 * x * x + 0.7 * Math.sin(1.3 * x) + 1.5; }
      function df(x) { return 0.4 * x + 0.91 * Math.cos(1.3 * x); }
      var L = 0.4 + 0.7 * 1.69;   // max |f″| = max |0.4 − 1.183 sin(1.3x)|
      var etaL = 1;
      var stage = F.stage(360);
      var b = F.board(stage, { boundingbox: [-5, 7.2, 5, -0.7], keepaspectratio: false });
      b.create("functiongraph", [f, -5, 5], ink(t.c.blue, 3));
      var G = b.create("glider", [-2.5, 0, b.defaultAxes.x], dot(t.c.orange, { name: "x", size: 6, label: { offset: [-4, -16], strokeColor: t.c.orange, fontSize: 14 } }));
      function x() { return clamp(G.X(), -4.7, 4.7); }
      function y() { return x() - (etaL / L) * df(x()); }
      function q(z) { var u = z - x(); return f(x()) + df(x()) * u + 0.5 * L * u * u; }
      var Px = b.create("point", [x, function () { return f(x()); }], dot(t.c.orange, { size: 5, fixed: true }));
      b.create("segment", [G, Px], ink(t.muted, 1.2, { dash: 2 }));
      b.create("functiongraph", [q, function () { return x() - 3.2; }, function () { return x() + 3.2; }], ink(t.c.orange, 2.2));
      b.create("line", [Px, [function () { return x() + 1; }, function () { return f(x()) + df(x()); }]], ink(t.faint, 1.3, { dash: 2 }));
      b.create("segment", [Px, [y, function () { return f(x()); }]], ink(t.muted, 1, { dash: 1 }));
      var Qy = b.create("point", [y, function () { return q(y()); }], dot(t.c.orange, { size: 5, fixed: true, fillColor: t.bg, fillOpacity: 1 }));
      var Fy = b.create("point", [y, function () { return f(y()); }], dot(t.c.green, { size: 6, fixed: true, name: "after the step", label: { offset: [8, -12], strokeColor: t.c.green, fontSize: 13 } }));
      b.create("segment", [Qy, Fy], ink(t.c.green, 1.5, { dash: 2 }));
      b.create("text", [4.85, 0.45, "f (blue)  ≤  bowl f(x) + f′(x)(y − x) + (L/2)(y − x)²  (orange)"], txt(t.muted, 12, { anchorX: "right", anchorY: "bottom" }));

      var c = F.controls();
      F.slider(c, "step size η", { min: 0.1, max: 2.4, step: 0.05, value: etaL, format: function (v) { return F.fmt(v, 2) + " / L"; } }, function (v) { etaL = v; b.update(); upd(); });
      F.button(c, "Take the step ▸", function () { G.moveTo([clamp(y(), -4.7, 4.7), 0], 400); }).className = "primary";
      F.button(c, "Reset", function () { G.moveTo([-2.5, 0], 300); });
      var ro = F.readout();
      function upd() {
        var a = x(), g = df(a), eta = etaL / L, yy = y(), bound = f(a) - eta * (1 - L * eta / 2) * g * g;
        ro.set("x = " + F.fmt(a, 3) + "    f(x) = " + F.fmt(f(a), 4) + "    f′(x) = " + F.fmt(g, 4) + "    L = " + F.fmt(L, 3) + " (the largest |f″|)" +
          "\nstep η = " + F.fmt(etaL, 2) + "/L = " + F.fmt(eta, 3) + "   →   y = x − η f′(x) = " + F.fmt(yy, 3) +
          "\nthe lemma promises f(y) ≤ f(x) − η(1 − Lη/2) f′(x)² = " + F.fmt(bound, 4) + "   (a decrease of at least " + F.fmt(f(a) - bound, 4) + ")" +
          "\nactual f(y) = " + F.fmt(f(yy), 4) + "   (actual decrease " + F.fmt(f(a) - f(yy), 4) + ")");
      }
      b.on("update", upd);
      upd();
    }
  });

  Figs.define("c5-noise-floor", {
    title: "SGD with a constant learning rate stalls at a noise floor; decaying the rate breaks through",
    libs: ["plotly"],
    hint: "Mini-batch SGD fitting one weight by least squares on 512 toy examples, averaged over 16 runs. The y-axis is the excess loss L(w) − L(w*) on a log scale. Blue (constant η) drops fast, then hovers at a floor; green (constant η/4) is slower but settles about 4× lower; orange starts at η and decays it to 0 with a cosine schedule, and keeps going down. A 4× bigger batch lowers both constant-rate floors about 4×: the noise term Lησ² of Theorem 5.5.",
    render: function (F) {
      var t = F.t, N = 512, K = 300, R = 16, rd = F.rng(31), X = [], Y = [], sxx = 0, sxy = 0, i;
      for (i = 0; i < N; i++) { var xi = F.randn(rd), yi = 2 * xi + F.randn(rd); X.push(xi); Y.push(yi); sxx += xi * xi; sxy += xi * yi; }
      var wHat = sxy / sxx, m = sxx / N;
      function excess(w) { return 0.5 * m * (w - wHat) * (w - wHat); }
      function curve(eta0, sched, B) {
        var avg = []; for (var k = 0; k <= K; k++) avg.push(0);
        for (var run = 0; run < R; run++) {
          var r = F.rng(1000 + run), w = -2, dead = false;
          avg[0] += excess(w);
          for (var k2 = 0; k2 < K; k2++) {
            var eta = sched === "cos" ? eta0 * 0.5 * (1 + Math.cos(Math.PI * k2 / K)) : eta0, g = 0;
            for (var j = 0; j < B; j++) { var n = Math.floor(r() * N); g += (w * X[n] - Y[n]) * X[n]; }
            w -= eta * g / B;
            if (!isFinite(w) || Math.abs(w) > 1e6) dead = true;
            avg[k2 + 1] += dead ? Infinity : excess(w);
          }
        }
        return avg.map(function (v) { return isFinite(v) ? v / R : null; });
      }
      var eta = 0.4, B = 4;
      var stage = F.stage(340);
      var c = F.controls();
      F.slider(c, "learning rate η", { min: 0.05, max: 0.8, step: 0.05, value: eta, format: function (v) { return F.fmt(v, 2); } }, function (v) { eta = v; draw(); });
      F.select(c, "batch size B", [["1", "1"], ["4", "4"], ["16", "16"], ["64", "64"]], String(B), function (v) { B = parseInt(v, 10); draw(); });
      var ro = F.readout();
      function tail(a) { var s = 0, n = 0; for (var k = K - 49; k <= K; k++) if (a[k] != null) { s += a[k]; n++; } return n ? s / n : Infinity; }
      function draw() {
        var steps = F.linspace(0, K, K + 1);
        var cA = curve(eta, "const", B), cB = curve(eta / 4, "const", B), cC = curve(eta, "cos", B);
        var p = F.plot(stage, [
          { x: steps, y: cA, mode: "lines", name: "constant η = " + F.fmt(eta, 2), line: { color: t.c.blue, width: 2 }, hoverinfo: "skip" },
          { x: steps, y: cB, mode: "lines", name: "constant η/4 = " + F.fmt(eta / 4, 3), line: { color: t.c.green, width: 2 }, hoverinfo: "skip" },
          { x: steps, y: cC, mode: "lines", name: "cosine decay from η to 0", line: { color: t.c.orange, width: 2.5 }, hoverinfo: "skip" }
        ], {
          showlegend: true, legend: { x: 0.99, xanchor: "right", y: 0.99, bgcolor: "rgba(0,0,0,0)" },
          margin: { l: 60, r: 12, t: 10, b: 44 },
          xaxis: { title: { text: "SGD step" }, range: [0, K] },
          yaxis: { type: "log", title: { text: "excess loss L(w) − L(w*)" }, range: [-5, 1.3], dtick: 1, exponentformat: "power" }
        });
        var a = tail(cA), b2 = tail(cB), d = tail(cC);
        ro.set("average excess loss over the last 50 steps (B = " + B + ", 16 runs):" +
          "\n  constant η = " + F.fmt(eta, 2) + ":  " + sci(F, a, 1) + "      constant η/4:  " + sci(F, b2, 1) + "  (" + F.fmt(a / b2, 1) + "× lower)" +
          "      cosine decay:  " + sci(F, d, 1) + "  (" + F.fmt(a / d, 0) + "× lower)");
        return p;
      }
      return draw();
    }
  });
})();
