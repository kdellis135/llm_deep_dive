# Authoring guide

How pages on this site are written, structured, illustrated and checked. Everything here exists so that a reader never hits a wall: no long stretches of text, no proofs they must read to move on, no abstract idea without a picture or a number.

## 1. The reader

Write for **an experienced software engineer, around 40, who forgot most university math**. They:

- read code fluently, so a Python line often explains better than a formula;
- are smart and motivated but short on time (30–60 minute sittings);
- will quit if a page dumps dense paragraphs, unexplained symbols, or proofs with no picture;
- want to *really* understand (not a cartoon), and want to trust that what they read is correct.

## 2. Structure of the site

The **core path** is what the reader must learn; everything else is optional depth. The nav is in learning order.

| Track | Folder | Pages | Level |
|---|---|---|---|
| Start here | `docs/start/` | Learning path (`path.md`), Setup, Notation | core |
| **Math Essentials** | `docs/essentials/` | M1–M8, the must-have math, short and visual | core |
| **ML Fundamentals** | `docs/ml/` | ML1–ML7, classical machine learning | core (ML6–ML7 partly optional) |
| Part II · Neural networks | `docs/nn/` | Ch. 6–9 | core |
| Part III · Transformer | `docs/transformer/` | Ch. 10–14 | core |
| Part IV · Training at scale | `docs/scale/` | Ch. 15–17 | core, with optional sections |
| Part V · Inference | `docs/inference/` | Ch. 18–19 | core, with optional sections |
| Part VI · Frontier models | `docs/frontier/` | Ch. 20–24 | core, with optional sections |
| Part VII · Applying LLMs | `docs/applied/` | Ch. 25–29 | core |
| Math Reference | `docs/math/` | Ch. 1–5, the full math behind Essentials | optional (pages are `level: optional`; core pages link into them for full derivations) |
| Math in Depth | `docs/math-in-depth/` | 45-lesson university-style course | optional |
| Appendix | `docs/appendix/` | Formula sheet, glossary, resources | reference |

### Pages in the new tracks (fixed paths: link to them freely)

| Id | Path | Title |
|---|---|---|
| — | `essentials/index.md` | Math Essentials (overview) |
| M1 | `essentials/functions.md` | Functions, Exponentials & Logarithms |
| M2 | `essentials/vectors.md` | Vectors & the Dot Product |
| M3 | `essentials/matrices.md` | Matrices & Matrix Multiplication |
| M4 | `essentials/derivatives.md` | Derivatives & the Chain Rule |
| M5 | `essentials/gradients.md` | Gradients & Gradient Descent |
| M6 | `essentials/probability.md` | Probability & Distributions |
| M7 | `essentials/statistics.md` | Mean, Variance, the Normal Distribution & Maximum Likelihood |
| M8 | `essentials/information.md` | Surprise, Entropy, Cross-Entropy & KL |
| — | `ml/index.md` | ML Fundamentals (overview) |
| ML1 | `ml/what-is-ml.md` | What Is Machine Learning? |
| ML2 | `ml/linear-regression.md` | Linear Regression |
| ML3 | `ml/classification.md` | Classification & Logistic Regression |
| ML4 | `ml/generalization.md` | Overfitting, Regularization & Validation |
| ML5 | `ml/evaluation.md` | Evaluating Models |
| ML6 | `ml/classic-models.md` | The Classic Toolbox: k-NN, Trees & Ensembles |
| ML7 | `ml/unsupervised.md` | Unsupervised Learning: Clustering, PCA & Embeddings |

### Numbering and stability

- Existing chapters keep their numbers (Ch. 1–29), **section numbers (§12.3), theorem numbers (Thm 2.7), anchors and file names**. Many pages cross-reference them. Add new sections *between* existing ones without renumbering, e.g. as unnumbered `###` subsections, or append them at the end.
- New tracks number sections by lesson: `## M2.3 Cosine similarity`, `## ML4.2 The bias–variance trade-off`. Numbered boxes, where useful: `Definition M2.1`.
- Link to sections with relative paths and anchors: `[§2.5](../math/calculus.md#25-matrix-calculus-you-will-actually-use)`, `[M4](../essentials/derivatives.md)`.

## 3. Page template

Every lesson and chapter follows this shape. Sections in brackets are optional.

```markdown
---
seo_title: "Vectors & the Dot Product for Machine Learning"
description: "One or two sentences for search engines (150–160 characters)."
level: core          # core | optional   (shows a badge and a "Mark as complete" button)
time: "40 min"       # honest reading + doing time
---

# M2. Vectors & the Dot Product

!!! abstract "In this lesson"
    **You'll learn**

    - 3 to 5 bullets, each a concrete ability ("compute a cosine similarity by hand")

    **Why it matters:** one or two sentences tying it to LLMs.

!!! prereq "Before you start"
    - [M1. Functions, Exponentials & Logarithms](functions.md): you can read $f(x)$ and $\log$.
    - (Or: "Only school algebra.") List *only* what is truly needed, with a link to where it is taught.

<div class="fig" data-fig="m2-big-picture"></div>    ← [a visual hook, when one exists]

!!! watch "Watch (15 min)"
    One primary video, embedded, chosen because it explains *this* page's idea best:

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/VIDEO_ID" allowfullscreen loading="lazy"></iframe></div>

    Then up to three more: links to videos, notes or interactive explainers, each with a few words on what it adds.

---

## M2.1 First idea

...

## Key takeaways

- 4 to 7 bullets. Someone who reads only these should know what the page taught.

## Practice

1. Exercises that check understanding, from easy to harder, numbered.

??? success "Solutions"
    1. Worked answers, not just final numbers.

## Go deeper

!!! deeper "Optional: for the curious"
    - The full treatment: [Ch. 1 §1.2](../math/linear-algebra.md#12-the-dot-product-angles-and-similarity), [Math in Depth: Vectors](../math-in-depth/linear-algebra/vectors.md)
    - Book chapters, lecture notes and videos, each with one line on why it's worth it.

## References      ← [papers and primary sources, for chapters that cite them]
```

## 4. Writing rules (the important part)

**The screen rule.** On any screen-full of a page there must be at least one of: a figure, a worked numeric example, a table, a code block, or a short list. If you have written more than about **8 lines of plain prose in a row**, break it up.

**Order of every idea:** *why we need it (one sentence)* → *picture or concrete example with numbers* → *the definition or formula* → *what each symbol means* → *where it shows up in ML/LLMs*. Never put the formula first and the meaning later.

**Paragraphs:** at most 3–4 sentences, one idea each. Lead with the point, in bold if it's the key sentence of the section.

**Formulas:**

- Introduce every symbol the first time it appears, in words, right next to the formula ("where $d$ is the vector length").
- After a formula, plug in small numbers and compute the result. Readers trust what they can check.
- Put shapes next to matrix expressions: $\mathbf{W}\mathbf{x}$ with $\mathbf{W}\in\R^{3\times 4}$, $\mathbf{x}\in\R^{4}$ gives $\R^3$.
- Prefer one line of NumPy/PyTorch over a second formula, when it says the same thing.

**Proofs and derivations** are *optional* unless the derivation **is** the understanding (e.g. why the softmax-cross-entropy gradient is $\mathbf{p}-\mathbf{y}$, which is short and central).

- Optional proofs go in a collapsed block: `??? proof "Why this is true (optional)"`.
- Written as numbered steps, each saying *what* is done and *why* it is allowed ("**Step 2 · Expand the square.**").
- Never require a proof to follow the next section.

**Levels.**

- Page level: front matter `level: core` or `level: optional`.
- Section level: core is the default. Mark sections a reader can skip on the first pass with `{ .optional }`, e.g. `## 6.6 Universal approximation { .optional }`. They get an "Optional" badge in the page and in the sidebar. Use it for: proofs and derivations, historical detail, advanced variants, research frontiers.
- Core means: needed to understand later core pages, or used constantly in practice. Be honest; don't mark half a page optional, and don't make everything core.

**Boxes** (use them; they break up text and signal what kind of content follows):

| Box | Use for |
|---|---|
| `!!! abstract "In this lesson"` | top-of-page summary |
| `!!! prereq "Before you start"` | what the page assumes, with links |
| `!!! watch "Watch"` | videos, with one embedded |
| `!!! definition "Definition M2.1 (Dot product)"` | a precise definition |
| `!!! example "Worked example"` | numbers, step by step |
| `!!! intuition "The picture to keep in mind"` | an analogy or mental image |
| `!!! key "Key idea"` | the one sentence to remember from a section (use sparingly: ~1 per section at most) |
| `!!! recall "Refresher: logarithms"` | a quick reminder of background math, right where it's needed |
| `!!! question "Check yourself"` then `??? success "Answer"` | 30-second self-tests after each major section |
| `!!! llm "Where this shows up in LLMs"` | the connection to real models |
| `!!! lab "Try it"` | code to run or modify |
| `!!! warning "Common mistake"` | pitfalls |
| `!!! theorem` / `??? proof` | formal results / their proofs |
| `!!! deeper "Optional: …"` | pointers to deeper material |

Inside boxes, indent content by 4 spaces. Leave a blank line before lists and display math.

**Math syntax.** Inline `$...$`, display `$$ ... $$` on their own lines. Macros available: `\R \E \softmax \argmax \argmin \KL \Var \Cov \diag \tr \rank \norm{x} \abs{x} \inner{a}{b}`. Bold vectors and matrices (`\mathbf{x}`, `\mathbf{W}`), as on the [Notation](docs/start/notation.md) page. In headings with math, add a plain-text TOC label: `## 4.1 Why $-\log p$? { data-toc-label="4.1 Why −log p?" }`.

**Tone.** Plain, warm, direct. "You" for the reader. No hype, no filler ("It is important to note that…"), no rhetorical questions as section openers. Use the house style of the existing pages: sentence-case headings, en dashes for ranges, `§` for sections.

## 5. Figures

Figures are the main way this site teaches. Aim for **at least one figure per major idea** on core pages. A figure must teach one thing, with sensible defaults that already show it before the reader touches anything.

### Which library

All three are pinned and loaded lazily from jsDelivr by `docs/javascripts/figs/core.js`, only on pages that use them.

| Library | Best for | Examples |
|---|---|---|
| **JSXGraph** | draggable math: points, vectors, lines, curves, geometry | vector addition, dot product as projection, tangent line, matrix acting on a grid |
| **Plotly** | data plots: lines, scatter, histograms, heatmaps, contours, 3D surfaces | distributions, loss curves, attention heatmaps, scaling-law log-log plots, loss landscapes |
| **D3** | custom diagrams and animations | neural-network graphs, computation graphs, token flows, trees, pipelines |

Static diagrams that don't need interaction can also be Mermaid (` ```mermaid `) or a Markdown table.

### Writing a figure

In Markdown:

```html
<div class="fig" data-fig="m2-dot-product"></div>
```

Optional attributes: `data-title="…"` (overrides the title), `data-height="420"`, `data-hint="…"`.

In a module (one file per area, e.g. `docs/javascripts/figs/essentials-a.js`; the integrator adds it to `extra_javascript` in `mkdocs.yml`):

```js
(function () {
  "use strict";
  if (!window.Figs) return;

  Figs.define("m2-dot-product", {
    title: "The dot product measures how much two arrows agree",
    libs: ["jsxgraph"],
    hint: "Drag the tips of a and b.",
    render: function (F) {
      var t = F.t;                                   // theme: t.fg, t.muted, t.grid, t.c.blue, t.series[i], …
      var stage = F.stage(360);                       // a drawing area, 360 px high
      var b = F.board(stage, { boundingbox: [-4, 4, 4, -4] });   // JSXGraph board with themed axes
      var A = b.create("point", [3, 1], { name: "a", fillColor: t.c.blue, strokeColor: t.c.blue });
      b.create("text", [-3.5, 3.5, function () { return "a = (" + F.fmt(A.X(), 1) + ", " + F.fmt(A.Y(), 1) + ")"; }]);  // text/labels are themed automatically
      // …
      var c = F.controls();                           // a row for sliders/buttons
      F.slider(c, "angle", { min: 0, max: 180, step: 1, value: 45, format: function (v) { return v + "°"; } }, function (v) { /* … */ });
      var out = F.readout();                          // live numbers: out.set("a·b = 3.2")
    }
  });
})();
```

The helper object `F`:

| Helper | What it does |
|---|---|
| `F.t` | theme colours for the current light/dark scheme: `fg, muted, bg, grid, axis, faint, panel, c.{blue,orange,green,red,purple,teal,yellow,gray}, series[], seq, div, font, mono` |
| `F.stage(h)` | a full-width `div` of height `h` px for a library to draw into |
| `F.controls()` | a row for controls; then `F.slider(row, label, {min,max,step,value,format}, fn)`, `F.select(row, label, options, value, fn)`, `F.button(row, label, fn)`, `F.toggle(row, label, checked, fn)` |
| `F.readout()` | a monospace line for live values: `.set(text)`, `.html(html)`, `.tex(html with \( \))` |
| `F.plot(div, traces, layout, config)` | `Plotly.react` with theme defaults (fonts, colours, transparent background, no mode bar); returns a promise |
| `F.board(div, attrs)` | a JSXGraph board with themed axes, no zoom/pan, auto-resize |
| `F.svg(div, w, h)` | a D3 selection of a responsive SVG with viewBox `0 0 w h` |
| `F.animate(step)` | a `requestAnimationFrame` loop: `.start()`, `.stop()`; `step(dt)` returns `false` to stop |
| `F.rng(seed)`, `F.randn(r)`, `F.linspace(a,b,n)`, `F.softmax(z,T)`, `F.fmt(x,digits)`, `F.alpha(color,a)`, `F.el(tag,cls,text,parent)` | utilities |
| `F.onCleanup(fn)` | run on re-render (e.g. clear timers) |

`render` may return a promise (e.g. from `F.plot`); the figure counts as ready when it resolves. Working references for each library are in `docs/javascripts/figs/start.js`.

### Figure rules

- **Theme:** take every colour from `F.t`. Figures are re-rendered from scratch when the reader toggles dark mode, so build everything inside `render`.
- **Deterministic:** use `F.rng(seed)` for random data, so the picture matches the text.
- **Labelled:** axes titled, legends or direct labels, units where they exist. A hint line saying what to try.
- **Small:** at most 3–4 controls. Keep a readout of the key numbers so the figure connects to the formulas.
- **Responsive:** must work from 360 px to 1200 px wide. Use `F.svg` viewBoxes or a `fig-row` of two stages (`F.el("div", "fig-row", null, F.body)`) that wraps on narrow screens.
- **Honest:** illustrative toy numbers are fine but must be labelled as such in the hint or caption. Anything presented as real data must be real and cited.
- **Self-contained:** no network requests besides the three libraries; no other CDNs.
- **Names** are unique, prefixed by page: `m2-…` (Essentials M2), `ml3-…` (ML3), `c12-…` (Chapter 12), `p1-…` (start pages). Never reuse a name already defined (`grep -r "Figs.define(\"name\"" docs/javascripts`).
- ES5-style JavaScript (`var`, `function`) is used across modules for consistency; ES2017 features are fine where they help.

Legacy figures (`<div class="viz" data-viz=…>` from `viz.js` and `<div class="widget" data-widget=…>` from `widgets.js`) still work and stay where they are; new figures use the framework above.

## 6. Videos, notes and links: authority and verification

**Prefer, in this order:** primary sources (papers, official docs) and university courses (MIT OCW, Stanford CS229/CS231n/CS224n/CS336, CMU), then established educators (3Blue1Brown, Andrej Karpathy, StatQuest with Josh Starmer, Welch Labs, Serrano.Academy, Umar Jamil), then well-known texts (Goodfellow et al. *Deep Learning*; Bishop & Bishop *Deep Learning: Foundations and Concepts*; Prince *Understanding Deep Learning*; Zhang et al. *Dive into Deep Learning*; Deisenroth et al. *Mathematics for Machine Learning*; James et al. *An Introduction to Statistical Learning*; Jurafsky & Martin *Speech and Language Processing*), then respected blogs (Jay Alammar, Lilian Weng, Chris Olah, Sebastian Raschka, distill.pub). Free resources first.

**Never invent a URL or a video ID.** Every link you add must be one you have verified:

- reuse links already on the site (`grep -rn "youtube" docs` is a good start), or
- find it with web search, and
- run `python tools/check_links.py <your files>`; anything reported **BROKEN** must be fixed or removed. YouTube links are verified through oEmbed, so a wrong ID is caught.

Embed at most one video per page section; link the rest. Embed with `https://www.youtube-nocookie.com/embed/ID` (or `embed/videoseries?list=PLAYLIST`). Say how long a video is when you know it.

**Correctness.** State only what a standard textbook or the primary source supports, and cite it where it isn't textbook-standard. Every number in a worked example must be computed (use Python), not estimated. Code must run.

## 7. Checking your work

From the repo root:

```bash
# 1. Build into a private folder (never the shared site/), strict: no warnings allowed
python -m mkdocs build --strict -d <your-scratch-dir>/site

# 2. Check JavaScript syntax of figure modules
node --check docs/javascripts/figs/<module>.js

# 3. Render pages in headless Chrome, light + dark, with a screenshot per figure
#    (first time only: cd tools/smoke && npm install)
node tools/smoke/smoke.mjs --site <your-scratch-dir>/site --pages essentials/vectors,essentials/matrices --dark --shots <your-scratch-dir>/shots

# 4. Look at the screenshots (they are PNGs; open them and check they teach what you meant)

# 5. Verify every external link in the files you touched
python tools/check_links.py docs/essentials/vectors.md docs/essentials/matrices.md
```

A page is done when the strict build passes, the smoke test reports no problems in light and dark mode, the screenshots look right, and no link is broken.
