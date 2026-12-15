---
description: "Phase 7 of a free math-for-ML course: convexity and Jensen's inequality, gradient descent convergence, SGD, momentum, Adam, KKT conditions and duality."
---

# Phase 7 · Optimization

**Goal:** understand the algorithms that train models:

- when minimization is easy (convexity);
- why gradient descent converges, and how fast;
- what SGD, momentum and Adam add;
- how constraints are handled (KKT, duality).

**Why it matters:** "training" *is* optimization. Knowing the theory tells you:

- why learning rates have upper limits;
- why ill-conditioned problems zigzag;
- why momentum helps;
- what a convergence guarantee can and cannot promise for a non-convex network.

**Time:** about 10–14 hours.

**On the core path**, [M5. Gradients & Gradient Descent](../../essentials/gradients.md) covers gradient descent, SGD, momentum and Adam in pictures, and [Math Reference Ch. 5](../../math/optimization.md) has the convergence proofs. This phase is the course version, with convexity and constrained optimization.

<div class="progress-list" markdown>

1. [Convexity and Jensen](convexity.md): convex sets and functions, local = global, Jensen's inequality.
2. [Gradient descent and friends](gradient-descent.md): convergence proofs, conditioning, SGD, momentum, Adam, Newton.
3. [Constraints, KKT and duality](constrained.md): Lagrangians with inequalities, complementary slackness, the dual problem, SVMs.

</div>

!!! tip "Prerequisites"
    [Phase 4](../multivariable/index.md) (gradients, Hessians, Lagrange multipliers) and the [spectral theorem](../linear-algebra/spectral.md).

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 6 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.065** Matrix Methods in Data Analysis and ML (Strang)](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) | **Lectures 19–27**: saddle points, gradient descent, momentum, duality, SGD, neural nets, backprop. Then 32–33 (CNNs, the learning function). 10–14 and 30–36 are optional. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | [download](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/download/) |

    ✅ Done when you can explain why the learning rate must stay below $2/L$ and what momentum fixes.
