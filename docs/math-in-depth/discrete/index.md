---
description: "Phase 9 of a free math course: Big-O and asymptotics, recurrences and the master theorem, graphs and graph algorithms, number theory and RSA."
---

# Phase 9 · Discrete Math & Algorithms

**Goal:** the math of computation.

- Measure how running time grows (Big-O).
- Solve the recurrences that describe recursive algorithms.
- Reason about graphs.
- Handle the modular arithmetic behind hashing and cryptography.

**Why it matters:**

- Every algorithm you write or read comes with a cost analysis, and the language of that analysis is this phase.
- Graphs model networks, dependencies, computational graphs and knowledge graphs.
- Number theory secures every HTTPS connection.

**Time:** about 10–12 hours.

**On the core path**, nothing in this phase is required. Three ideas come back: cost in Big-O terms (attention's cost grows with the square of the context length, [Ch. 12 §12.6](../../transformer/attention.md#126-multi-head-attention)); topological order (backpropagation runs a computation graph backwards, [Ch. 7 §7.1](../../nn/backprop.md#71-computation-graphs)); and hashing (deduplicating training data, [Ch. 15](../../scale/pretraining.md#deduplication-with-minhash)).

This phase depends only on [Phase 1](../foundations/index.md), so you can start it at any time. It's a good change of pace between the heavier phases.

<div class="progress-list" markdown>

1. [Asymptotics and Big-O](asymptotics.md): O, Ω, Θ, the growth hierarchy, sums and integrals.
2. [Recurrences and divide and conquer](recurrences.md): recursion trees, the master theorem, linear recurrences.
3. [Graphs](graphs.md): paths, trees, BFS/DFS, shortest paths, adjacency matrices and spectra.
4. [Number theory for computing](number-theory.md): Euclid's algorithm, modular arithmetic, Fermat's little theorem, RSA.

</div>

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 4 weeks** at 8–10 hours a week (optional for ML). Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**6.042J** Mathematics for Computer Science](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/) | Units 2–3, sessions 12–24: number theory (through RSA), digraphs and partial orders, graphs, sums and asymptotics. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ) | [download](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/download/) |
