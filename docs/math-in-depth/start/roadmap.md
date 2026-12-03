---
description: "The full roadmap of math for machine learning: how the ten phases depend on each other, suggested tracks, a week-by-week MIT OpenCourseWare study plan, the ML courses that come next, and your saved progress."
---

# The roadmap

<p class="progress-label">Your progress</p>
<div class="progress-meter"><div></div></div>

## How the phases depend on each other

An arrow means "is used by". You can work on any phase whose arrows all come from phases you've finished.

```mermaid
graph LR
  F[1 · Foundations] --> CA[2 · Calculus]
  F --> LA[3 · Linear Algebra]
  F --> DM[9 · Discrete & Algorithms]
  CA --> MV[4 · Multivariable]
  LA --> MV
  CA --> PR[5 · Probability]
  PR --> ST[6 · Statistics]
  MV --> OP[7 · Optimization]
  LA --> OP
  PR --> IT[8 · Information Theory]
  OP --> ST
  CA --> SD[10 · Signals & Dynamics]
  LA --> SD
  ST --> ML[[ML track: 6.036 → 15.773 → 6.7960]]
  IT --> ML
```

!!! tip "Interleaving is allowed"
    Phases 2 and 3 are independent, and so are 5 and 9. Many people find it refreshing to alternate, e.g. a calculus lesson then a linear algebra lesson, instead of doing one phase in a block.

## Tracks

You don't have to do everything in order. Pick the track that matches your goal. Each one is the full set of prerequisites for that goal.

=== "Machine learning / deep learning"

    Phases **1 → 2 → 3 → 4 → 5 → 6 → 7 → 8**, then [the ML track](#after-phase-8-the-ml-track). Phases 9 and 10 are not needed to start it.

    You may skip:

    - complex numbers (until Phase 10);
    - *Solving linear systems* §LU;
    - *Multiple integrals* (on a first pass);
    - *Confidence intervals and tests*;
    - *Constraints, KKT and duality* (until you meet SVMs).

=== "Algorithms / CS theory"

    Phases **1 → 9**, then **5** (probability for randomized algorithms) and **3** (for graph algorithms on matrices, spectral methods).

=== "Information theory"

    Phases **1 → 2 (Integrals, Series) → 5 → 8**, plus *Convexity and Jensen* from Phase 7.

=== "Physics foundations"

    Phases **1 → 2 → 3 → 4 → 10**, with Phase 5 for statistical mechanics and quantum measurement.

## The study plan, week by week

Each phase pairs the lessons on this site with a full MIT OpenCourseWare course: watch the lecture, read its notes, then do problems. The weeks assume **8–10 hours a week**; at 15+ hours a week, halve them. Every lesson links its matching lectures, and every phase page lists the course, its playlist and its notes.

| Weeks | Phase | MIT course (videos and notes) |
|---|---|---|
| 1–3 | [1 · Foundations](../foundations/index.md) | [6.042J](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/) Unit 1 · [videos](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ) |
| 4–11 | [2 · Calculus](../calculus/index.md) | [18.01SC](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) · [videos](https://www.youtube.com/playlist?list=PL590CCC2BC5AF3BC1) |
| 12–22 | [3 · Linear Algebra](../linear-algebra/index.md) | [18.06SC](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) · [videos](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8), then [18.065](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) L1–9 · [videos](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) |
| 23–28 | [4 · Multivariable](../multivariable/index.md) | [18.02SC](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) Units 1–2 · [videos](https://www.youtube.com/playlist?list=PL4C4C8A7D06566F38), then 18.065 L15–16 |
| 29–36 | [5 · Probability](../probability/index.md) | [18.05](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) classes 1–8, then [6.041SC](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/) L1–20 · [videos](https://www.youtube.com/playlist?list=PLUl4u3cNGP61MdtwGTqZA0MreSaDybji8) |
| 37–41 | [6 · Statistics](../statistics/index.md) | 18.05 classes 10–26, then 6.041SC L21–25 |
| 42–47 | [7 · Optimization](../optimization/index.md) | 18.065 L10–36, especially **L19–27** |
| 48–50 | [8 · Information Theory](../information-theory/index.md) | MacKay, [*ITILA*](https://www.inference.org.uk/itila/) Ch. 1–2, 4–6 · [videos](https://www.inference.org.uk/itprnn_lectures/) |
| 51–75 | **ML track** | see [below](#after-phase-8-the-ml-track) |
| any time | [9 · Discrete](../discrete/index.md) *(optional)* | 6.042J Units 2–3, about 4 weeks |
| any time | [10 · Signals & Dynamics](../further/index.md) *(optional)* | [18.03SC](https://ocw.mit.edu/courses/18-03sc-differential-equations-fall-2011/) · [videos](https://www.youtube.com/playlist?list=PL64BDFBDA2AF24F7E), about 8 weeks; ideally before 6.7960 |

The math takes about **12 months** and the ML track about **6 more**.

## After Phase 8: the ML track

By the end of Phase 8 you have every piece of math the three MIT machine-learning courses use. Take them in this order:

| Weeks | Course | What it adds | Videos |
|---|---|---|---|
| 51–58 | [**6.036** Intro to Machine Learning](https://ocw.mit.edu/courses/6-036-introduction-to-machine-learning-fall-2020/) | the ML setup, linear classifiers, gradient descent, neural nets, backprop, CNNs, RNNs. Read the [official notes](https://introml.mit.edu/notes/) and do the labs on the [Open Learning Library](https://openlearninglibrary.mit.edu/). | [playlist](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV) |
| 59–63 | [**15.773** Hands-On Deep Learning](https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/) | CNNs, embeddings, transformers, LLMs, RAG and LoRA fine-tuning, with real code | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60YyhMjYmXuVmX562QcClSp) |
| 64–75 | [**6.7960** Deep Learning](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/) | *why* it works: approximation, generalization, transformers, scaling laws, language models | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8) |

- **Earliest start:** after Phase 6, take 6.036 alongside Phase 7. Don't start 6.7960 before finishing Phases 7 and 8.
- **Then build an LLM yourself.** Work through [Parts II–VII](../../nn/mlp.md) of this site, which go from this math to a working GPT, then take Stanford [CS336 *Language Modeling from Scratch*](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) as the capstone.

## All lessons

Each lesson shows ✓ here once you've marked it complete.

<div class="progress-list" markdown>

**Phase 1 · Foundations**

1. [Logic and proofs](../foundations/logic-and-proofs.md)
2. [Sets, functions and notation](../foundations/sets-functions.md)
3. [Exponentials, logarithms and trig](../foundations/exp-log-trig.md)
4. [Complex numbers](../foundations/complex-numbers.md)

**Phase 2 · Calculus**

1. [Limits and continuity](../calculus/limits.md)
2. [Derivatives](../calculus/derivatives.md)
3. [Using derivatives](../calculus/applications.md)
4. [Integrals](../calculus/integrals.md)
5. [Series and Taylor expansions](../calculus/series-taylor.md)

**Phase 3 · Linear Algebra**

1. [Vectors and the dot product](../linear-algebra/vectors.md)
2. [Matrices are transformations](../linear-algebra/matrices.md)
3. [Solving linear systems](../linear-algebra/linear-systems.md)
4. [Vector spaces, basis, rank](../linear-algebra/vector-spaces.md)
5. [Determinants](../linear-algebra/determinants.md)
6. [Orthogonality and least squares](../linear-algebra/orthogonality.md)
7. [Eigenvalues and eigenvectors](../linear-algebra/eigen.md)
8. [Symmetric matrices and the spectral theorem](../linear-algebra/spectral.md)
9. [SVD and PCA](../linear-algebra/svd.md)

**Phase 4 · Multivariable Calculus**

1. [Partial derivatives and the gradient](../multivariable/gradient.md)
2. [Jacobians, the chain rule and backprop](../multivariable/chain-rule.md)
3. [The Hessian and second-order Taylor](../multivariable/hessian.md)
4. [Matrix calculus for ML](../multivariable/matrix-calculus.md)
5. [Multiple integrals and change of variables](../multivariable/integrals.md)
6. [Lagrange multipliers](../multivariable/lagrange.md)

**Phase 5 · Probability**

1. [Counting](../probability/counting.md)
2. [Probability, conditioning and Bayes](../probability/foundations.md)
3. [Random variables and expectation](../probability/random-variables.md)
4. [The distribution zoo](../probability/distributions.md)
5. [Several random variables](../probability/joint.md)
6. [Inequalities and limit theorems](../probability/limit-theorems.md)

**Phase 6 · Statistics**

1. [Estimation, MLE and MAP](../statistics/estimation.md)
2. [Bias, variance and generalization](../statistics/bias-variance.md)
3. [Confidence intervals and tests](../statistics/inference.md)

**Phase 7 · Optimization**

1. [Convexity and Jensen](../optimization/convexity.md)
2. [Gradient descent and friends](../optimization/gradient-descent.md)
3. [Constraints, KKT and duality](../optimization/constrained.md)

**Phase 8 · Information Theory**

1. [Entropy](../information-theory/entropy.md)
2. [Cross-entropy, KL and mutual information](../information-theory/kl-divergence.md)
3. [Compression and coding](../information-theory/coding.md)

**Phase 9 · Discrete Math & Algorithms**

1. [Asymptotics and Big-O](../discrete/asymptotics.md)
2. [Recurrences and divide and conquer](../discrete/recurrences.md)
3. [Graphs](../discrete/graphs.md)
4. [Number theory for computing](../discrete/number-theory.md)

**Phase 10 · Signals & Dynamics**

1. [Differential equations](../further/differential-equations.md)
2. [Fourier series and transforms](../further/fourier.md)

</div>

## Milestones worth celebrating

- 🎯 **After Phase 3**: you understand what every line of `numpy.linalg` does.
- 🎯 **After Phase 4**: you can derive backpropagation by hand.
- 🎯 **After Phase 6**: you know why "minimize mean squared error" and "maximize likelihood" are the same thing.
- 🎯 **After Phase 8**: you know exactly what the cross-entropy loss of a language model measures, and you are ready for the ML track.
