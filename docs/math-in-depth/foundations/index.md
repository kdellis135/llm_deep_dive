---
description: "Phase 1 of a free math-for-ML course: logic and proofs, sets and functions, exponentials, logarithms, trigonometry and complex numbers."
---

# Phase 1 · Foundations

**Goal:**

- Learn the *language* of advanced math: logic, proof, sets, functions, notation.
- Refresh the high-school functions that show up everywhere: exponentials, logarithms, trigonometry.
- Extend numbers to the complex plane.

**Why it matters:** this is where most people got lost the first time.

University courses assume you can read a proof and parse $\forall \varepsilon > 0\ \exists \delta > 0$, and almost nobody is taught to. Two weeks here pays back for the rest of the site.

**Time:** about 8–12 hours.

**On the core path**, [M1. Functions, exponentials & logarithms](../../essentials/functions.md) covers the part of this phase you need for the LLM chapters in about 45 minutes. This phase is the slower version, with proofs.

<div class="progress-list" markdown>

1. [Logic and proofs](logic-and-proofs.md): implication, quantifiers, and the five proof techniques you'll see everywhere.
2. [Sets, functions and notation](sets-functions.md): the vocabulary, plus summation notation, which ML papers use constantly.
3. [Exponentials, logarithms and trig](exp-log-trig.md): why $e$ is special, why logs turn products into sums, and where trig identities come from.
4. [Complex numbers](complex-numbers.md): multiplication as rotation, Euler's formula, roots of unity.

</div>

!!! ml "Where Phase 1 shows up"
    - **Logs** are everywhere in ML: log-likelihood, log-probabilities, cross-entropy, log-sum-exp.
    - **Summation notation** is how every loss function is written: $L = \frac{1}{n}\sum_{i=1}^n \ell(y_i, \hat y_i)$.
    - **Induction** is how you prove algorithms correct.
    - **Complex numbers** are behind the Fourier transform, eigenvalues of rotations, and rotary position embeddings (RoPE) in Transformers.

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 3 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**6.042J** Mathematics for Computer Science](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/) | Unit 1, sessions 1–11: proofs, logic, sets, induction. Skip state machines if short on time. | [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ) | [download](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/download/) |

    ✅ Done when you can write a clean induction proof and a proof by contradiction without notes.
