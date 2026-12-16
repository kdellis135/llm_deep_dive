---
seo_title: "LLM Deep Dive: Learn Machine Learning and LLMs from First Principles"
description: "Learn machine learning, deep learning and large language models step by step: the must-have math, visual interactive lessons, tested Python code, and practical guides to RAG, agents and the Claude API."
hide:
  - navigation
---

# LLM Deep Dive

**From school algebra to frontier language models, one small step at a time.**

This site teaches machine learning, deep learning and large language models (LLMs) **properly**, so that you can explain, build and reason about them, not just use them. It's written for software engineers who can program but have forgotten most of their university math.

- **No math is assumed.** The must-have math is taught in eight short, visual lessons, right before you need it.
- **Visual first.** Every idea starts with something you can drag, slide or watch, then numbers you can check, then the formula.
- **Core path, optional depth.** The path is small steps in a fixed order. Proofs, derivations and advanced topics are folded away and marked *Optional*, for when you're curious.

[Start the learning path :material-arrow-right:](start/path.md){ .md-button .md-button--primary } [What does an LLM actually do?](#the-one-picture-to-start-with){ .md-button }

## The one picture to start with

!!! llm "The one-sentence summary of an LLM"
    An LLM is a function $p_\theta(x_{t} \mid x_{<t})$, a **Transformer** with parameters $\theta$, trained by **gradient descent** to minimize the **cross-entropy** of predicting the next **token** on trillions of tokens of text, then **post-trained** with supervised examples and **reinforcement learning** to be a helpful, honest, harmless assistant, and finally **sampled** one token at a time at inference.

    Every bolded word is a page of this site. By the end of the path you'll understand each one completely.

<div class="fig" data-fig="llm-pipeline"></div>

## What "learning" means, in two pictures

Every model on this site, from a straight line to Claude, is trained the same way: pick a **loss** that measures how wrong the model is, then nudge the parameters to make it smaller.

<div class="fig" data-fig="fit-line"></div>

With millions or billions of parameters you can't drag handles by hand. Instead, **gradient descent** computes which direction is downhill for every parameter at once and takes a small step that way, again and again.

<div class="fig" data-fig="loss-landscape"></div>

## How the site is organized

```mermaid
flowchart TB
  subgraph F["1 · Foundations"]
    direction LR
    S[Start here] --> ME[Math Essentials<br/>M1–M8] --> ML[ML Fundamentals<br/>ML1–ML7]
  end
  subgraph D["2 · Deep learning and the Transformer"]
    direction LR
    NN[Neural networks<br/>Ch. 6–9] --> TR[The Transformer<br/>Ch. 10–14] --> SC[Scale & inference<br/>Ch. 15–19]
  end
  subgraph L["3 · Modern LLMs in practice"]
    direction LR
    FR[Frontier models<br/>Ch. 20–24] --> AP[Applying LLMs<br/>Ch. 25–29]
  end
  F --> D --> L
```

The optional depth (Math Reference and Math in Depth) sits beside the path; pages link into it exactly where it helps.

| Track | What you'll be able to do | Time |
|---|---|---|
| **[Start here](start/path.md)** | Follow the path, track your progress, run all the code; or [watch it instead](start/videos.md) | 30 min |
| **[Math Essentials](essentials/index.md)** · M1–M8 | Read every formula on the site: vectors, matrices, derivatives, gradient descent, probability, cross-entropy | ~7 h |
| **[ML Fundamentals](ml/index.md)** · ML1–ML7 | Train and evaluate models; diagnose overfitting; understand embeddings | ~6.5 h |
| **II · Neural networks** · Ch. 6–9 | Build an autograd engine; derive backprop; explain initialization, normalization and residuals; train small language models | ~5 h |
| **III · The Transformer** · Ch. 10–14 | Implement BPE, embeddings, RoPE, attention, the full block, and GPT-2 from an empty file | ~7 h |
| **IV–V · Scale & inference** · Ch. 15–19 | Estimate compute and memory; explain parallelism, mixed precision and scaling laws; implement sampling, KV caching and quantization | ~6 h |
| **VI · Frontier models** · Ch. 20–24 | Explain Llama/DeepSeek/MoE designs, RLHF, DPO, GRPO and reasoning models; fine-tune with LoRA; read interpretability research | ~6 h |
| **VII · Applying LLMs** · Ch. 25–29 | Engineer prompts and context; build RAG and agents; use the Claude API well; evaluate and operate LLM systems | ~5 h |
| *Math Reference* · Ch. 1–5 *(optional)* | The full math behind the Essentials: proofs, matrix calculus, the SVD, convergence of gradient descent | as needed |
| *[Math in Depth](math-in-depth/index.md) (optional)* | A 45-lesson university-style math course, each lesson paired with MIT lectures | ~12 months |

## How every page works

- A **Core path** or **Optional** label and a time estimate sit above each title.
- **Before you start** lists exactly what the page assumes, with links. If something is fuzzy, follow the link, then come back.
- **Watch** embeds the single best video for the page, with a few more links.
- Sections marked **Optional** (in the page and in the sidebar) can be skipped on a first pass. Proofs are folded: open them when you want the *why*.
- **Check yourself** boxes after each section are 30-second self-tests. **Key takeaways** sum up the page. **Mark as complete** at the bottom tracks your progress.

!!! tip "What makes this site different"
    - **Correct, and checkable.** Every key formula is derived step by step (in optional folds): why softmax-cross-entropy has gradient $\mathbf{p} - \mathbf{y}$, why attention divides by $\sqrt{d_h}$, why Chinchilla says ~20 tokens per parameter, why DPO's loss follows from the RLHF objective. Explanations follow the original papers and standard textbooks.
    - **Tested code.** Every major component (autograd, manual backprop, n-gram and MLP language models, BPE, attention, GPT-2, a Llama-style model with KV cache, mixture-of-experts, LoRA, DPO/GRPO, quantization, sparse autoencoders, retrieval) lives in [`code/`](https://github.com/kdellis135/llm_deep_dive/tree/main/code) as runnable Python, with [60 automated checks](https://github.com/kdellis135/llm_deep_dive/blob/main/code/test_all.py), most of them against PyTorch reference implementations or known exact answers.
    - **Interactive figures everywhere**, built on Plotly, JSXGraph and D3: drag vectors, transform grids, race optimizers, step through attention, size KV caches, and watch networks learn.
    - **Curated, verified resources.** Each page links the best explanations available, from 3Blue1Brown, Andrej Karpathy, StatQuest, MIT and Stanford, and every video link is checked automatically.

## Study it alongside university courses

Each chapter's **Watch** box links the matching lectures. To go further, take the full courses alongside:

| This site | Study alongside | Videos |
|---|---|---|
| **Math Essentials** | 3Blue1Brown's [*Essence of linear algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) and [*Essence of calculus*](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr); for the full treatment, [Math in Depth](math-in-depth/index.md) with MIT 18.01, 18.06, 18.065, 18.02, 18.05 and 6.041 ([week-by-week plan](math-in-depth/start/roadmap.md#the-study-plan-week-by-week)) | in each lesson |
| **ML Fundamentals**, **Part II** | [MIT 6.036 Intro to Machine Learning](https://ocw.mit.edu/courses/6-036-introduction-to-machine-learning-fall-2020/), with the [official notes](https://introml.mit.edu/notes/) | [playlist](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV) |
| **Part III** and **VII** · Transformers, RAG, fine-tuning | [MIT 15.773 Hands-On Deep Learning](https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/) | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60YyhMjYmXuVmX562QcClSp) |
| **Parts III–VI** · Why it works: generalization, scaling laws, language models | [MIT 6.7960 Deep Learning](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/) (graduate) | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8) |
| **Parts III–V** · Build it all | Stanford [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/), the capstone | [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) |

Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) runs alongside Parts II–III.

## Primary sources this site is built on

The explanations here follow the authoritative sources: original papers (linked by arXiv ID throughout), standard textbooks (Goodfellow et al., *Deep Learning*; Bishop & Bishop, *Deep Learning: Foundations and Concepts*; Prince, *Understanding Deep Learning*; Deisenroth et al., *Mathematics for Machine Learning*; James et al., *An Introduction to Statistical Learning*; Cover & Thomas, *Elements of Information Theory*; Boyd & Vandenberghe, *Convex Optimization*), Karpathy's code (micrograd, makemore, nanoGPT, minbpe, build-nanogpt, nanochat), and official documentation from Anthropic, PyTorch and Hugging Face. See [Resources](appendix/resources.md) for the full list.
