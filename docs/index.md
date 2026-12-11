---
seo_title: "LLM Deep Dive: Learn Large Language Models from First Principles"
description: "Learn how large language models work from first principles: the math, step-by-step proofs, tested Python code, and practical guides to RAG, agents and the Claude API."
hide:
  - navigation
---

# LLM Deep Dive

**From first principles to frontier models: the math, the proofs, the code, and how to use it.**

This site is a structured path to understanding modern large language models (LLMs) completely. It doesn't stop at "attention is a weighted average". The goal is that you can **derive every equation, implement every layer, and reason about every engineering trade-off**, from the chain rule all the way to Claude-class models, RLHF, reasoning models, and production agents.

It's written for an experienced software engineer. It assumes you can program and are comfortable learning math, but it **doesn't** assume you remember any linear algebra, calculus, or probability. Everything is rebuilt from the ground up, in an order where each idea uses only ideas already established.

!!! tip "How this site is different"
    - **Proofs, not just results.** Every key formula is derived step by step: why softmax-cross-entropy has gradient $\mathbf{p} - \mathbf{y}$, why attention divides by $\sqrt{d_h}$, why Chinchilla says ~20 tokens per parameter, why DPO's loss follows from the RLHF objective.
    - **Tested code.** Every major component (autograd, manual backprop, n-gram and MLP language models, BPE, attention, GPT-2, a Llama-style model with KV cache, mixture-of-experts, LoRA, DPO/GRPO, quantization, sparse autoencoders, retrieval) lives in [`code/`](https://github.com/kdellis135/llm_deep_dive/tree/main/code) as runnable Python, with [60 automated checks](https://github.com/kdellis135/llm_deep_dive/blob/main/code/test_all.py), most of them against PyTorch reference implementations or known exact answers. The code you read on the page is the code that was tested.
    - **Interactive.** Widgets let you drag matrices, race optimizers, change softmax temperature, inspect attention heads, rotate RoPE vectors, run BPE merges, and size KV caches.
    - **Curated videos.** Each chapter links the best explanations available, especially [Andrej Karpathy's *Neural Networks: Zero to Hero*](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) and [3Blue1Brown](https://www.youtube.com/@3blue1brown), placed where they help most.
    - **Theory → practice.** The last part covers how to actually use LLMs in business: prompting, RAG, agents, the Claude API, fine-tuning decisions, evals, and cost/latency engineering.

## The roadmap

```mermaid
flowchart LR
  subgraph I["Part I · Math"]
    LA[1 Linear algebra] --> CA[2 Calculus]
    CA --> PR[3 Probability]
    PR --> IT[4 Information theory]
    CA --> OP[5 Optimization]
  end
  subgraph II["Part II · Neural nets"]
    MLP[6 Neurons & MLPs] --> BP[7 Backprop]
    BP --> TR[8 Training deep nets]
    TR --> LM[9 Language modeling]
  end
  subgraph III["Part III · Transformer"]
    TOK[10 Tokenization] --> POS[11 Embeddings & positions]
    POS --> ATT[12 Attention]
    ATT --> BLK[13 Block]
    BLK --> GPT[14 GPT from scratch]
  end
  subgraph IV["Part IV–V · Scale & inference"]
    PRE[15 Pretraining] --> DIST[16 Distributed]
    DIST --> SL[17 Scaling laws]
    SL --> DEC[18 Decoding]
    DEC --> EFF[19 Efficient inference]
  end
  subgraph VI["Part VI–VII · Frontier & applied"]
    ARCH[20 Modern arch] --> POST[21 Post-training]
    POST --> REA[22 Reasoning]
    REA --> FT[23 Fine-tuning]
    FT --> INT[24 Interpretability]
    INT --> APP[25–29 Prompting, RAG, agents, Claude, production]
  end
  I --> II --> III --> IV --> VI
```

| Part | Chapters | You will be able to… |
|---|---|---|
| **Start here** | [Setup](start/setup.md), [Notation](start/notation.md) | Run all code; read every formula on this site unambiguously |
| **I · Math foundations** | 1–5 | Manipulate vectors, matrices, gradients, Jacobians, distributions, entropy, KL; prove convergence of gradient descent; derive Adam |
| **Math in Depth** *(full course)* | [10 phases, 45 lessons](math-in-depth/index.md) | The slow, complete version of Part I and more: proofs, limits, integrals, linear systems, counting, statistical tests, KKT, Big-O, Fourier. Interactive figures and MIT lectures in every lesson |
| **II · Neural networks** | 6–9 | Build an autograd engine; derive backprop by hand; explain initialization and normalization from variance arguments; train an n-gram, MLP and RNN language model |
| **III · The Transformer** | 10–14 | Implement BPE, embeddings, RoPE, attention, the full block, and GPT-2 (124M) from an empty file |
| **IV · Training at scale** | 15–17 | Estimate FLOPs and memory; explain data/tensor/pipeline parallelism, ZeRO, mixed precision; derive compute-optimal scaling |
| **V · Inference** | 18–19 | Implement sampling strategies, KV caching, FlashAttention's online softmax, quantization, speculative decoding |
| **VI · Frontier models** | 20–24 | Explain Llama/DeepSeek/MoE design choices; derive RLHF, PPO, DPO, GRPO; understand reasoning models; fine-tune with LoRA/QLoRA; read interpretability research |
| **VII · Applying LLMs** | 25–29 | Engineer prompts and context; build RAG and agents; use the Claude API well (tools, caching, thinking, structured output); evaluate and operate LLM systems |

## How to read this site

1. **Go in order the first time.** Each chapter lists its prerequisites at the top, and later chapters refer back to earlier ones by number ("see §2.4").
2. **Do the derivations with a pen.** Proofs are in collapsible blocks. Try to prove the result yourself first, then open the block.
3. **Run the code.** Clone the repo, run `python code/test_all.py`, then change things and break them.
4. **Watch the linked videos** when a concept doesn't click. They're placed where they add the most.
5. **Do the exercises.** Each chapter ends with exercises, and the solutions are collapsible.

## Study it alongside MIT courses

Each chapter's **Watch** box links the matching MIT OpenCourseWare lectures. To go deeper, take the full courses in this order:

| This site | Study alongside | Videos |
|---|---|---|
| **Part I** · Math | [Math in Depth](math-in-depth/index.md), this site's full math course, which Part I condenses, with every lesson paired to MIT 18.01, 18.06, 18.065, 18.02, 18.05 and 6.041 ([week-by-week plan](math-in-depth/start/roadmap.md#the-study-plan-week-by-week)) | in each lesson |
| **Part II** · Neural networks | [MIT 6.036 Intro to Machine Learning](https://ocw.mit.edu/courses/6-036-introduction-to-machine-learning-fall-2020/), with the [official notes](https://introml.mit.edu/notes/) | [playlist](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV) |
| **Part III** and **VII** · Transformers, RAG, fine-tuning | [MIT 15.773 Hands-On Deep Learning](https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/) | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60YyhMjYmXuVmX562QcClSp) |
| **Parts III–VI** · Why it works: generalization, scaling laws, language models | [MIT 6.7960 Deep Learning](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/) (graduate) | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8) |
| **Parts III–V** · Build it all | Stanford [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/), the capstone | [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) |

At 8–10 hours a week, the math takes about 12 months and the three MIT ML courses about 6 more. Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) runs alongside Parts II–III.

!!! llm "The one-sentence summary of an LLM"
    An LLM is a function $p_\theta(x_{t} \mid x_{<t})$, a **Transformer** with parameters $\theta$, trained by **gradient descent** to minimize the **cross-entropy** of predicting the next **token** on trillions of tokens of text, then **post-trained** with supervised examples and **reinforcement learning** to be a helpful, honest, harmless assistant, and finally **sampled** one token at a time at inference.

    Every bolded word is a chapter of this site. By the end you'll understand each one completely.

<div class="fig" data-fig="llm-pipeline"></div>

## What "learning" means, in two pictures

Every model on this site, from a straight line to Claude, is trained the same way: pick a **loss** that measures how wrong the model is, then nudge the parameters to make it smaller.

<div class="fig" data-fig="fit-line"></div>

With millions or billions of parameters you can't drag handles by hand. Instead, **gradient descent** computes which direction is downhill for every parameter at once and takes a small step that way, again and again.

<div class="fig" data-fig="loss-landscape"></div>

## Primary sources this site is built on

The explanations here follow the authoritative sources: original papers (linked by arXiv ID throughout), standard textbooks (Goodfellow et al., *Deep Learning*; Deisenroth et al., *Mathematics for Machine Learning*; Prince, *Understanding Deep Learning*; Cover & Thomas, *Elements of Information Theory*; Boyd & Vandenberghe, *Convex Optimization*), Karpathy's code (micrograd, makemore, nanoGPT, minbpe, build-nanogpt, nanochat), and official documentation from Anthropic, PyTorch and Hugging Face. See [Resources](appendix/resources.md) for the full list.
