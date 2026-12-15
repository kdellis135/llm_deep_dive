---
description: "Phase 4 of a free math-for-ML course: gradients, Jacobians, the chain rule and backpropagation, Hessians, matrix calculus, change of variables and Lagrange multipliers."
---

# Phase 4 · Multivariable Calculus

**Goal:** extend calculus to functions of many variables, which is the setting of every ML model, since a loss is a function of millions of parameters.

**The one big idea (again):** *zoom in and every smooth function looks linear.* The "linear part" changes shape:

| Function | Linear part |
|---|---|
| one input, one output | a number $f'(x)$ |
| many inputs, one output | a vector: the **gradient** |
| many inputs, many outputs | a matrix: the **Jacobian** |

The chain rule becomes matrix multiplication. Applied to a neural network, it becomes **backpropagation**.

**Time:** about 18–22 hours.

**On the core path**, [M5. Gradients & gradient descent](../../essentials/gradients.md) covers gradients and a first look at the Jacobian, and [M4.6](../../essentials/derivatives.md#m46-computation-graphs-and-backprop-by-hand) does backprop by hand. [Ch. 7. Backpropagation & Autograd](../../nn/backprop.md) then applies the chain rule to whole networks.

<div class="progress-list" markdown>

1. [Partial derivatives and the gradient](gradient.md): steepest ascent, contour lines, directional derivatives.
2. [Jacobians, the chain rule and backprop](chain-rule.md): computational graphs, forward vs reverse mode, a fully worked backprop example.
3. [The Hessian and second-order Taylor](hessian.md): curvature, saddle points, conditioning.
4. [Matrix calculus for ML](matrix-calculus.md): the identities you need to read (and write) gradient derivations.
5. [Multiple integrals and change of variables](integrals.md): the Jacobian determinant and the Gaussian integral.
6. [Lagrange multipliers](lagrange.md): optimizing with constraints.

</div>

!!! tip "Prerequisites"
    You need [Derivatives](../calculus/derivatives.md) (especially the chain rule and the linear-approximation view) and Phase 3 up to [Eigenvalues](../linear-algebra/eigen.md) and the [spectral theorem](../linear-algebra/spectral.md).

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 6 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.02SC** Multivariable Calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) | **Unit 1 (vectors, matrices) and Unit 2 (partial derivatives)** are the core. In Unit 3, do double integrals and change of variables. Unit 4 is optional. | [playlist](https://www.youtube.com/playlist?list=PL4C4C8A7D06566F38) | [download](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/download/) |
    | [**18.065** Matrix Methods in Data Analysis and ML (Strang)](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) | Then lectures 15–16 (derivatives of matrices) and 27 (backpropagation) as a bridge to matrix calculus. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | [download](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/download/) |

    ✅ Done when you can derive the gradient of $\|Ax-b\|^2$ and run backprop on a 2-layer network by hand.
