---
seo_title: "Math Essentials for Machine Learning and LLMs"
description: "The must-have math for machine learning and LLMs in eight short, visual lessons: functions and logs, vectors, matrices, derivatives, gradient descent, probability, statistics and cross-entropy."
---

# Math Essentials

**The math you actually need for machine learning and LLMs: eight short lessons, about seven hours in total.**

Each lesson is visual first: you drag, slide and watch before you see a formula, and every formula comes with numbers you can check. Nothing here assumes you remember university math. School algebra is enough to start.

## Why these eight, and not more

We picked these topics by working backwards from the rest of the site. A topic is here only if a later **core** page depends on it.

| Lesson | You'll use it for | Time |
|---|---|---|
| [M1. Functions, exponentials & logarithms](functions.md) | reading any formula; log-probabilities; the sigmoid | 45 min |
| [M2. Vectors & the dot product](vectors.md) | embeddings, similarity search, attention scores | 50 min |
| [M3. Matrices & matrix multiplication](matrices.md) | every layer of every network; tensor shapes; LoRA | 60 min |
| [M4. Derivatives & the chain rule](derivatives.md) | how a model knows which way to adjust; backpropagation | 60 min |
| [M5. Gradients & gradient descent](gradients.md) | how every model is trained | 60 min |
| [M6. Probability & distributions](probability.md) | what a language model outputs; softmax; sampling | 55 min |
| [M7. Mean, variance, the normal distribution & maximum likelihood](statistics.md) | initialization, normalization, and why the loss is what it is | 55 min |
| [M8. Surprise, entropy, cross-entropy & KL](information.md) | the loss that trains every LLM; perplexity; RLHF's KL penalty | 50 min |

```mermaid
flowchart LR
  M1[M1 Functions, exp, log] --> M2[M2 Vectors]
  M2 --> M3[M3 Matrices]
  M1 --> M4[M4 Derivatives]
  M2 --> M5[M5 Gradients]
  M4 --> M5
  M1 --> M6[M6 Probability]
  M6 --> M7[M7 Mean, variance, likelihood]
  M7 --> M8[M8 Entropy, cross-entropy]
  M3 --> ML[ML Fundamentals]
  M5 --> ML
  M8 --> ML
```

An arrow means "is used by". The numbered order works; so does any order that respects the arrows.

## Already know some of it? Skip what you can do

If you can answer a lesson's question without looking anything up, skim that lesson's **Key takeaways** and move on.

| Lesson | Skip it if you can… |
|---|---|
| M1 | explain why $\log(ab) = \log a + \log b$ makes multiplying 1,000 small probabilities safe on a computer |
| M2 | compute the cosine similarity of $(1, 2)$ and $(2, 1)$, and say what a negative dot product means |
| M3 | give the shape of $\mathbf{X}\mathbf{W}^\top$ for $\mathbf{X}\in\R^{32\times 512}$, $\mathbf{W}\in\R^{2048\times 512}$, and count its multiply-adds |
| M4 | differentiate $\sigma(wx+b)$ with respect to $w$ using the chain rule |
| M5 | explain why a learning rate that is too large makes the loss go *up* |
| M6 | turn the scores $(2, 1, 0)$ into probabilities with a softmax, and say what temperature does to them |
| M7 | explain why the standard deviation of a sum of $d$ independent unit-variance numbers is $\sqrt d$ |
| M8 | compute the cross-entropy loss when the model gives the correct next token probability $0.25$, and its perplexity |

## What's deliberately not here

These topics are real and useful, but no core page *needs* them. They're one click away when you're curious.

| Topic | Where it lives |
|---|---|
| Proofs (Cauchy–Schwarz, convergence of gradient descent, …) | [Math Reference, Ch. 1–5](../math/linear-algebra.md), folded as optional |
| Eigenvalues, the spectral theorem, the SVD | [Ch. 1 §1.8–1.9](../math/linear-algebra.md#18-eigenvalues-eigenvectors-and-the-spectral-theorem), [Math in Depth · Linear algebra](../math-in-depth/linear-algebra/index.md) |
| Matrix calculus, Jacobians in full, Hessians | [Ch. 2 §2.4–2.6](../math/calculus.md#24-jacobians-and-the-multivariate-chain-rule), [Math in Depth · Multivariable calculus](../math-in-depth/multivariable/index.md) |
| Integrals, continuous probability in depth | [Ch. 2 §2.8](../math/calculus.md#28-integrals-just-enough-for-probability), [Math in Depth · Probability](../math-in-depth/probability/index.md) |
| Convexity, constrained optimization, KKT | [Ch. 5](../math/optimization.md), [Math in Depth · Optimization](../math-in-depth/optimization/index.md) |
| Statistical tests and confidence intervals in depth | [Math in Depth · Statistics](../math-in-depth/statistics/index.md) |

!!! tip "If a later chapter uses something you don't recognize"
    Every chapter starts with a **Before you start** box that links the exact Essentials lesson it relies on. Jump back, read that section, and return. Re-learning just in time is normal and efficient.

## Videos to watch alongside

- 3Blue1Brown, [*Essence of linear algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab), chapters 1–4 and 9, alongside M2–M3.
- 3Blue1Brown, [*Essence of calculus*](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr), chapters 1–4, alongside M4–M5.
- StatQuest, [*Machine Learning*](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) playlist, for probability and statistics refreshers alongside M6–M8.
- The free textbook Deisenroth, Faisal & Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/), when you want a single book that covers all of it more formally.
