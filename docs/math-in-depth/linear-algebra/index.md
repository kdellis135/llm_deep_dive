---
description: "Phase 3 of a free math-for-ML course: vectors, matrices as transformations, rank, determinants, least squares, eigenvalues, the spectral theorem, SVD and PCA."
---

# Phase 3 · Linear Algebra

**Goal:** see matrices the way experts do, as **transformations of space**, and understand the decompositions (eigen, spectral, SVD) that power data science.

**Why it matters most:** if you could learn only one area of math for machine learning, it would be this one.

| ML object | Linear algebra |
|---|---|
| a dataset | a matrix |
| a neural network layer | a matrix multiplication |
| an embedding | a vector |
| attention | dot products |
| PCA, least squares, LoRA | pure linear algebra |

**The one big idea:** *a matrix is a function that moves vectors, and its columns tell you where the basis vectors go.*

Choose a clever basis (eigenvectors, singular vectors) and the function becomes simple scaling.

**Time:** about 25–30 hours. This is the longest phase, and it's worth it.

**On the core path**, [M2. Vectors & the dot product](../../essentials/vectors.md) and [M3. Matrices & matrix multiplication](../../essentials/matrices.md) cover the linear algebra the LLM chapters use. Eigenvalues, the spectral theorem and the SVD live only here and in [Math Reference Ch. 1](../../math/linear-algebra.md).

<div class="progress-list" markdown>

1. [Vectors and the dot product](vectors.md): length, angle, Cauchy–Schwarz, cosine similarity.
2. [Matrices are transformations](matrices.md): column picture, composition, why multiplication is defined that way.
3. [Solving linear systems](linear-systems.md): elimination, LU, inverses.
4. [Vector spaces, basis, rank](vector-spaces.md): span, independence, the four fundamental subspaces, rank–nullity.
5. [Determinants](determinants.md): signed volume scaling and its properties.
6. [Orthogonality and least squares](orthogonality.md): projections, normal equations, Gram–Schmidt, QR.
7. [Eigenvalues and eigenvectors](eigen.md): directions a matrix only stretches; diagonalization and powers.
8. [Symmetric matrices and the spectral theorem](spectral.md): real eigenvalues, orthogonal eigenvectors, positive definiteness.
9. [SVD and PCA](svd.md): every matrix is rotate–stretch–rotate; best low-rank approximations.

</div>

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 11 weeks** at 8–10 hours a week (the longest phase). Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.06SC** Linear Algebra (Strang)](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) | All 34 lectures, in order. | [playlist](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8) | [download](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/download/) |
    | [**18.065** Matrix Methods in Data Analysis and ML (Strang)](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) | Then lectures 1–9: SVD, Eckart–Young (low rank), norms, least squares. Use the transcripts and Strang's ZoomNotes. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | [download](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/download/) |

    ✅ Done when you can explain the SVD geometrically and say why PCA = the SVD of centered data.

!!! tip "For intuition"
    Watch 3Blue1Brown's [*Essence of Linear Algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) before or alongside each lesson.
