# LLM Deep Dive

**From first principles to frontier LLMs: the math, the proofs, the code, and how to apply it.**

📖 **Read the site: https://kdellis135.github.io/llm_deep_dive/**

A structured, 29-chapter path from linear algebra and the chain rule to Transformers, scaling laws, efficient inference, RLHF/DPO/GRPO, reasoning models, interpretability, and building production applications with RAG, agents and the Claude API. Every key formula is derived step by step, every major component is implemented in tested Python, and each chapter links the best videos (Karpathy, 3Blue1Brown, and others) and primary papers.

Each chapter also links its matching MIT OpenCourseWare lectures (6.036, 15.773, 6.7960, 18.065), and the home page lays out the MIT courses to study alongside each Part. For the full math behind Part I, see the [Math in Depth](https://kdellis135.github.io/llm_deep_dive/math-in-depth/) section: 45 lessons in 10 phases, from logic and proofs to Fourier analysis, each paired with its MIT lectures. (It was previously the separate site *Advanced Math, Properly*.)

| Part | Chapters |
|---|---|
| Start here | Setup & study method, Notation |
| I · Math foundations | Linear algebra, Calculus, Probability, Information theory, Optimization |
| Math in Depth (full course) | 10 phases, 45 lessons: Foundations, Calculus, Linear algebra, Multivariable calculus, Probability, Statistics, Optimization, Information theory, Discrete math, Signals & dynamics |
| II · Neural networks | MLPs, Backpropagation, Training deep nets, Language modeling basics |
| III · The Transformer | Tokenization, Embeddings & positions, Attention, The block, GPT from scratch |
| IV · Training at scale | Pretraining, Distributed training & precision, Scaling laws |
| V · Inference | Decoding & sampling, Efficient inference |
| VI · Frontier models | Modern architectures, Post-training, Reasoning models, Fine-tuning, Interpretability |
| VII · Applying LLMs | Prompt & context engineering, Embeddings & RAG, Tool use & agents, Building with Claude, Evaluation & production |

## Run the code

```bash
pip install torch numpy regex
python code/test_all.py        # All 60 checks passed.
```

`code/` contains the implementations shown on the site: a scalar autograd engine, manual backprop, n-gram and MLP language models, a byte-level BPE tokenizer, attention (with its backward pass and the online-softmax trick), a complete GPT-2, a Llama-style model with RoPE/GQA/SwiGLU/KV cache, mixture-of-experts, sampling, quantization, LoRA, reward/PPO/DPO/GRPO losses, a sparse autoencoder, and a retrieval core (BM25, dense search, RRF).

## Build the site locally

```bash
pip install -r requirements-docs.txt
mkdocs serve                   # http://127.0.0.1:8000
```

Before writing or changing a page, read [AUTHORING.md](AUTHORING.md): the page template, readability rules, the figure framework (Plotly, JSXGraph and D3, loaded lazily) and the checks a page must pass:

```bash
python tools/check_links.py                       # every external link; YouTube IDs verified via oEmbed
cd tools/smoke && npm install && cd ../..         # once
node tools/smoke/smoke.mjs --site site --dark     # render every page and figure in headless Chrome
```

The site is built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) and deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`.

## License

- **Text content** (`docs/**/*.md`): [Creative Commons Attribution 4.0 International](LICENSE-CONTENT) (CC BY 4.0).
- **Code** (`code/`, the site's JavaScript/CSS and build config): [MIT](LICENSE).
