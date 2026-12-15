---
description: "Phase 6 of a free math-for-ML course: maximum likelihood, MAP and Bayesian inference, bias–variance and regularization, confidence intervals and hypothesis tests."
---

# Phase 6 · Statistics

**Goal:** go from data back to the process that generated it.

- **Estimate parameters:** MLE, MAP, Bayesian posteriors.
- **Understand generalization:** why models generalize or overfit (bias–variance, regularization).
- **Quantify uncertainty:** confidence intervals, tests.

**Why it matters:** *training a model is statistical estimation.*

| Deep learning practice | Statistics behind it |
|---|---|
| minimizing cross-entropy | maximum likelihood |
| weight decay | a Gaussian prior |
| overfitting | variance |

Once you see this, deep learning's design choices stop looking like arbitrary tricks.

**Time:** about 10–12 hours.

**On the core path**, [M7](../../essentials/statistics.md) covers maximum likelihood, and [ML4](../../ml/generalization.md) and [ML5](../../ml/evaluation.md) cover generalization and how far to trust a test score. This phase adds the theory: estimators, the bias–variance decomposition, confidence intervals and tests.

<div class="progress-list" markdown>

1. [Estimation, MLE and MAP](estimation.md): likelihood, why squared error and cross-entropy are MLE, priors as regularizers.
2. [Bias, variance and generalization](bias-variance.md): the decomposition, overfitting, ridge regression, cross-validation.
3. [Confidence intervals and tests](inference.md): quantifying uncertainty; p-values and A/B tests without the confusion.

</div>

!!! tip "Prerequisites"
    All of [Phase 5](../probability/index.md), plus [Matrix calculus](../multivariable/matrix-calculus.md) for the regression derivations.

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 5 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.05** Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) | Classes 10–26: MLE, Bayesian updating, NHST, confidence intervals, bootstrap, regression. | none (use 6.041SC) | [download](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/download/) |
    | [**6.041SC** Probabilistic Systems Analysis (Tsitsiklis)](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/) | Lectures 21–25: Bayesian and classical inference, from a second angle. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP61MdtwGTqZA0MreSaDybji8) | [download](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/download/) |

    ✅ Done when you can derive the MLE for a Gaussian and explain MAP as MLE plus a prior.
