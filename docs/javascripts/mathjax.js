window.MathJax = {
  loader: { load: ["[tex]/mathtools", "[tex]/boldsymbol", "[tex]/cancel"] },
  tex: {
    packages: { "[+]": ["mathtools", "boldsymbol", "cancel"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    tags: "none",
    macros: {
      R: "\\mathbb{R}",
      E: "\\mathbb{E}",
      softmax: "\\operatorname{softmax}",
      argmax: "\\operatorname*{arg\\,max}",
      argmin: "\\operatorname*{arg\\,min}",
      KL: "D_{\\mathrm{KL}}",
      diag: "\\operatorname{diag}",
      tr: "\\operatorname{tr}",
      rank: "\\operatorname{rank}",
      Var: "\\operatorname{Var}",
      Cov: "\\operatorname{Cov}",
      // Used by the Math in Depth section
      N: "\\mathbb{N}",
      Z: "\\mathbb{Z}",
      Q: "\\mathbb{Q}",
      C: "\\mathbb{C}",
      sgn: "\\operatorname{sgn}",
      d: "\\mathrm{d}",
      T: "^{\\top}",
      vv: ["\\mathbf{#1}", 1],
      norm: ["\\left\\lVert #1 \\right\\rVert", 1],
      abs: ["\\left\\lvert #1 \\right\\rvert", 1],
      inner: ["\\left\\langle #1, #2 \\right\\rangle", 2]
    }
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  },
  chtml: { scale: 1.02 }
};

document$.subscribe(() => {
  if (window.MathJax && MathJax.typesetPromise) {
    MathJax.startup.output.clearCache();
    MathJax.typesetClear();
    MathJax.texReset();
    MathJax.typesetPromise();
  }
});
