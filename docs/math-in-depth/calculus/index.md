---
description: "Phase 2 of a free math-for-ML course: limits, derivatives, the mean value theorem, integrals and Taylor series, explained properly with full proofs."
---

# Phase 2 · Calculus

**Goal:** understand single-variable calculus *properly*:

- what a limit really is;
- why the derivative rules are true;
- why integration undoes differentiation;
- how any smooth function can be approximated by polynomials.

**The one big idea:** *zoom in far enough and every smooth curve looks like a straight line.*

The derivative is the slope of that line. Nearly everything in this phase, and in Phase 4, is a consequence of taking this idea seriously.

**Time:** about 14–18 hours.

**On the core path**, [M4. Derivatives & the chain rule](../../essentials/derivatives.md) covers the derivatives you need for the LLM chapters, without proofs. This phase proves them and adds integrals and Taylor series.

<div class="progress-list" markdown>

1. [Limits and continuity](limits.md): the ε–δ definition, and why it's exactly the right definition.
2. [Derivatives](derivatives.md): the derivative as the best linear approximation, and proofs of the product and chain rules.
3. [Using derivatives](applications.md): optimization, the mean value theorem, L'Hôpital, Newton's method.
4. [Integrals](integrals.md): Riemann sums, the fundamental theorem of calculus, substitution and parts.
5. [Series and Taylor expansions](series-taylor.md): infinite sums, power series, Taylor's theorem, and a proof of Euler's formula.

</div>

!!! ml "Where Phase 2 shows up"
    - **Training a model = following derivatives downhill.** Gradient descent is the derivative used as a compass.
    - **The chain rule is backpropagation.** You'll prove it here in one variable; Phase 4 generalizes it.
    - **Integrals are expectations.** Every average over a continuous distribution is an integral.
    - **Taylor expansions** explain why gradient descent works for small steps, why Newton's method is fast, and why $\log(1+x) \approx x$ shows up in so many derivations.

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 8 weeks** at 8–10 hours a week. Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.01SC** Single Variable Calculus](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) | All of it, sessions 1–101. Skim Unit 4 (integration techniques) after substitution and parts. **Don't skip Unit 5 (Taylor series).** | [playlist](https://www.youtube.com/playlist?list=PL590CCC2BC5AF3BC1) | [download](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/download/) |

    ✅ Done when you can write the second-order Taylor expansion of any smooth function and say what each term means.
