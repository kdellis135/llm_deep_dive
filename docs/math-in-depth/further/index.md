---
description: "Phase 10 of a free math course: differential equations and Fourier analysis, connecting calculus and linear algebra to physics, signals and modern ML."
---

# Phase 10 · Signals & Dynamics

**Goal:** two topics that connect everything you've learned to physics, engineering and modern ML:

| Topic | Studies |
|---|---|
| **Differential equations** | how systems evolve over time |
| **Fourier analysis** | how signals decompose into frequencies |

**Why it matters:**

- Physics is written in differential equations.
- Gradient descent is a discretized differential equation, and so are diffusion models, neural ODEs and state-space sequence models.
- The Fourier transform underlies signal processing, the FFT, convolutions, positional encodings and much of physics.

**What you'll see:** the ideas from earlier phases working together. Both topics need exactly these tools:

- exponentials and Euler's formula (Phase 1);
- Taylor series (Phase 2);
- eigenvalues and orthogonal projection (Phase 3).

**Time:** about 8–10 hours.

**On the core path**, nothing in this phase is required. Two ideas come back: Transformers encode positions with sines and cosines at many frequencies ([Ch. 11](../../transformer/positions.md)), and gradient descent is Euler's method for the gradient-flow equation ([M5.3](../../essentials/gradients.md#m53-gradient-descent)).

<div class="progress-list" markdown>

1. [Differential equations](differential-equations.md): growth and decay, oscillators, systems solved by eigenvalues, stability, numerical methods.
2. [Fourier series and transforms](fourier.md): orthogonality of sines, frequency decomposition, convolution, the FFT.

</div>

!!! abstract "Study it with MIT OpenCourseWare"
    Watch the lectures, read the notes, do the problem sets. Plan on **about 8 weeks** at 8–10 hours a week (optional for ML). Each lesson above links its matching lectures.

    | Course | What to do | Videos | Notes |
    |---|---|---|---|
    | [**18.03SC** Differential Equations](https://ocw.mit.edu/courses/18-03sc-differential-equations-fall-2011/) | Sessions 0–35: first-order ODEs → oscillators → **Fourier series and Laplace transform** → first-order systems (matrix exponentials, phase portraits). | [playlist](https://www.youtube.com/playlist?list=PL64BDFBDA2AF24F7E) | [download](https://ocw.mit.edu/courses/18-03sc-differential-equations-fall-2011/download/) |

    ✅ Helpful before diffusion models: gradient flow, diffusion and state-space models are all differential equations.
