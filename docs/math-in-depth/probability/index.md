---
description: "Phase 5 of a free math-for-ML course: counting, conditional probability and Bayes, random variables, common distributions, covariance, the LLN and the CLT."
---

# Phase 5 · Probability

**Goal:** reason precisely about uncertainty:

- conditional probability and Bayes;
- random variables and their averages;
- the standard distributions;
- how variables relate;
- why averages of many random things are so predictable.

**Why it matters:** modern ML is probabilistic at its core.

- A classifier outputs a probability distribution.
- A language model is a probability distribution over text.
- Training maximizes likelihood.
- Generative models sample from learned distributions.
- Generalization guarantees are probability inequalities.

**The one big idea:** *probability is weighted counting, and expectation is a weighted average.*

Almost every result in this phase comes down to linearity of expectation plus a clever choice of what to average.

**Time:** about 18–22 hours.

**On the core path**, [M6. Probability & Distributions](../../essentials/probability.md) and [M7. Mean, Variance, the Normal Distribution & Maximum Likelihood](../../essentials/statistics.md) cover the probability the LLM chapters use. This phase is the slower version, with proofs.

<div class="progress-list" markdown>

1. [Counting](counting.md): permutations, combinations, the binomial theorem, inclusion–exclusion.
2. [Probability, conditioning and Bayes](foundations.md): axioms, conditional probability, independence, Bayes' theorem.
3. [Random variables and expectation](random-variables.md): PMFs, PDFs, linearity of expectation, variance.
4. [The distribution zoo](distributions.md): Bernoulli to Gaussian, where each comes from and why.
5. [Several random variables](joint.md): joint distributions, covariance, the multivariate Gaussian.
6. [Inequalities and limit theorems](limit-theorems.md): Markov, Chebyshev, the law of large numbers, the central limit theorem.

</div>

!!! tip "Prerequisites"
    [Integrals](../calculus/integrals.md) for continuous distributions; [Multiple integrals](../multivariable/integrals.md) and [symmetric matrices](../linear-algebra/spectral.md) for lesson 5.

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 8 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**6.042J** Mathematics for Computer Science](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/) | Sessions 25–27 (counting), 1 week. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ) | [download](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/download/) |
    | [**18.05** Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) | Classes 1–8: read the readings first, then the slides. The gentle pass. | none (use 6.041SC) | [download](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/download/) |
    | [**6.041SC** Probabilistic Systems Analysis (Tsitsiklis)](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/) | Lectures 1–20, the deeper pass. Short on time? Do 1–12 and 19–20. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP61MdtwGTqZA0MreSaDybji8) | [download](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/download/) |

    ✅ Done when you can compute an expectation with linearity and an indicator trick, and state the CLT precisely.
