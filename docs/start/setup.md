---
seo_title: "Setup & How to Study LLMs"
description: "Set up a Python environment that runs every code sample on LLM Deep Dive, learn the repository layout, and adopt a study method that turns reading into understanding."
level: core
time: "25 min"
---

# Setup & How to Study

!!! abstract "In this page"
    Install a Python environment that runs every code sample on this site, learn the repository layout, and adopt a study method that turns reading into understanding.

## 1. Get the code

```bash
git clone https://github.com/kdellis135/llm_deep_dive.git
cd llm_deep_dive
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install torch numpy regex matplotlib jupyter
python code/test_all.py      # should end with:  All 60 checks passed.
```

A CPU is enough for everything on this site except the optional "train GPT-2 for real" sections, which point you to cloud GPUs. If you have an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/). On Apple Silicon, PyTorch's `mps` device works for the small models.

## 2. Repository layout

```text
llm_deep_dive/
├── docs/                 # this website (Markdown + MathJax + small JS widgets)
├── code/                 # tested reference implementations shown on the site
│   ├── micrograd.py      # Ch 7  — scalar autograd engine + MLP
│   ├── backprop.py       # Ch 7  — hand-written backward for an MLP and LayerNorm
│   ├── optim.py          # Ch 5  — SGD-momentum, AdamW, LR schedule (match torch.optim)
│   ├── ngram.py          # Ch 9  — bigram (counts and neural) and Bengio MLP language model
│   ├── bpe.py            # Ch 10 — byte-level BPE tokenizer with GPT-4 split regex
│   ├── attention.py      # Ch 12 — attention, its backward pass, multi-head, online-softmax tiling
│   ├── gpt.py            # Ch 14 — complete GPT-2 (124M) + tiny training loop
│   ├── sampling.py       # Ch 18 — temperature, top-k, top-p, min-p
│   ├── quant.py          # Ch 19 — int8 / zero-point / group-wise int4
│   ├── llama.py          # Ch 20 — RMSNorm, RoPE, GQA, SwiGLU, KV cache
│   ├── moe.py            # Ch 20 — mixture-of-experts layer with load-balancing loss
│   ├── alignment.py      # Ch 21–22 — reward model, PPO, DPO, GRPO losses
│   ├── lora.py           # Ch 23 — LoRA layer, injection, merging
│   ├── sae.py            # Ch 24 — sparse autoencoder recovering features from superposition
│   ├── rag.py            # Ch 26 — chunking, BM25, dense search, RRF
│   └── test_all.py       # 60 checks, many against PyTorch reference implementations
├── tools/                # site checks: link checker, headless-browser smoke test
└── mkdocs.yml
```

To preview the site locally:

```bash
pip install mkdocs-material
mkdocs serve      # open http://127.0.0.1:8000
```

## 3. How to study this material (it matters)

Understanding comes from **retrieval and generation**, not re-reading. A method that works:

1. **Preview.** Read the page's "In this lesson/chapter" box and skim the headings (2 minutes).
2. **Play first.** Before reading a figure's explanation, move its sliders and predict what will happen. Being surprised is how intuition gets built.
3. **Check yourself.** Answer each "Check yourself" box *before* opening the answers. A wrong guess you then correct sticks better than a right answer you read.
4. **Write it down.** After each section, close the page and write the key equation from memory, with shapes.
5. **Code it.** Re-type the code rather than copy-pasting it. Change one thing and predict the effect before running it.
6. **Explain it.** Write a 5-sentence explanation for a colleague. If you can't, re-read the gap.
7. **Space it.** Mark the page complete, and come back to its "Check yourself" questions after a few days. Revisit the [Formula Sheet](../appendix/formulas.md) after 1 day, 1 week and 1 month.

Proofs are optional on the core path. When you do read one, try to prove the result yourself first, then open the fold.

!!! tip "Shape discipline"
    About 80% of the bugs (and the confusion) in deep learning are **shape** problems. Whenever you see a tensor expression, annotate its shape, e.g. `(B, T, C)`. Every code sample on this site does this, and you should too.

## 4. How to read a page

Above each title, a label says whether the page is on the **Core path** or **Optional · deeper**, with a time estimate. Inside a page, sections a first-time reader can skip carry an **Optional** badge, and are dimmed in the left sidebar too.

The site uses the same colored boxes everywhere:

!!! prereq "Before you start"
    What the page assumes, with links to where it's taught.

!!! key "Key idea"
    The one sentence to remember from a section.

!!! recall "Refresher"
    A quick reminder of background math, right where it's needed.

!!! example "Worked example"
    The idea with real numbers, step by step.

!!! question "Check yourself"
    A 30-second self-test. Answer before opening the answers.

!!! deeper "Optional: go deeper"
    Pointers to fuller treatments, proofs, books and longer videos.

!!! definition "Definition"
    A precise statement of what a term means. Terms are used **only** in their defined sense from then on.

!!! theorem "Theorem / Proposition"
    A claim that is proved.

??? proof "Proof (click to expand)"
    The step-by-step derivation. Try first, then open.

!!! intuition "Intuition"
    The picture to keep in your head.

!!! llm "LLM connection"
    Where the idea shows up in real language models.

!!! watch "Watch"
    A curated video that explains this visually.

!!! lab "Lab"
    Code to run or modify.

!!! warning "Common pitfall"
    Mistakes that even experienced practitioners make.

## 5. A note on the math prerequisites

You need school algebra and the willingness to read notation slowly. [Math Essentials](../essentials/index.md) (M1–M8, about seven hours) teaches everything else the core path uses, visually and with numbers. If a symbol is ever unclear, the [Notation](notation.md) page and the [Glossary](../appendix/glossary.md) define it once for the whole site.

There are two optional layers of depth behind the Essentials:

- **[Math Reference (Ch. 1–5)](../math/linear-algebra.md):** the full math with proofs, matrix calculus, eigenvalues and the SVD. Chapters link to it as "for the full derivation, see §2.5".
- **[Math in Depth](../math-in-depth/index.md):** a 45-lesson university-style course with MIT lecture videos for every lesson. Its Phases 1–8 cover everything this site uses; Phases 9–10 go further.

Follow the [Learning Path](path.md) for the order to take everything in.
