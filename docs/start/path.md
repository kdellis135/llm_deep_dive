---
seo_title: "The Learning Path: From Zero Math to LLMs, Step by Step"
description: "A step-by-step path from school algebra to how large language models work: the must-have math, machine learning, neural networks, Transformers and applied LLMs, with progress tracking."
level: core
time: "10 min"
---

# The Learning Path

!!! abstract "How to use this page"
    This is the order to learn everything on the site, in **ten stages** of small steps. Each step is one page, sized for one or two sittings of 30–60 minutes.

    - **Tick pages off** with the "Mark as complete" button at the bottom of each page. Your progress is saved in this browser and shown below.
    - **Each stage ends with a checkpoint.** If you can do it, move on. If not, revisit the page that covers it.
    - **"Core" pages are the path. "Optional" sections and pages are depth**, for later or for when you're curious. You never need an optional section to follow a core page.
    - **Rather watch than read?** [The Video Path](videos.md) is this same path as a watch list, with the same stages and checkpoints.

<p class="progress-label">Your progress</p>
<div class="progress-meter"><div></div></div>

<div class="fig" data-fig="p1-path-map"></div>

## Which route is yours?

| You want to… | Route | Time |
|---|---|---|
| **Understand how LLMs work, properly** (recommended) | Stages 0–9 in order | about 45–55 hours |
| **Build with LLMs at work soon**, theory later | Stage 0 → [ML1](../ml/what-is-ml.md) → [Ch. 9](../nn/language-modeling.md) → [Ch. 12](../transformer/attention.md) (first half) → Stage 9; then come back for the rest | about 10 hours |
| **Refresh ML you once knew** | Skim Stages 1–4 using each page's "Check yourself" boxes as a test; read only what you miss | 3–6 hours, then Stage 5 onwards |

!!! tip "A sustainable pace"
    Three or four sessions a week of about 45 minutes gets you through the whole path in three to four months. Short and regular beats long and rare: the "Check yourself" questions work best when you come back to them a few days later.

---

<div class="path-stage" markdown>

### Stage 0 · Get set up

<p class="path-meta">About 30 minutes</p>

<div class="progress-list" markdown>

1. [Setup & how to study](setup.md): install Python and the code, and a study method that works.
2. [Notation & conventions](notation.md): skim it once; come back whenever a symbol is unclear.

</div>

**Checkpoint:** `python code/test_all.py` passes on your machine.

</div>

<div class="path-stage" markdown>

### Stage 1 · The language of ML: functions, vectors, matrices

<p class="path-meta">About 2.5 hours · Companion videos: 3Blue1Brown, <a href="https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab">Essence of linear algebra</a>, chapters 1–4</p>

<div class="progress-list" markdown>

1. [M1. Functions, exponentials & logarithms](../essentials/functions.md)
2. [M2. Vectors & the dot product](../essentials/vectors.md)
3. [M3. Matrices & matrix multiplication](../essentials/matrices.md)

</div>

**Checkpoint:** given $\mathbf{W}\in\R^{3\times4}$ and $\mathbf{x}\in\R^{4}$, you can say what shape $\mathbf{W}\mathbf{x}+\mathbf{b}$ has, compute it for small numbers, and explain why a dot product measures similarity.

</div>

<div class="path-stage" markdown>

### Stage 2 · How machines learn: derivatives and gradient descent

<p class="path-meta">About 4 hours · Companion videos: 3Blue1Brown, <a href="https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr">Essence of calculus</a>, chapters 1–4</p>

<div class="progress-list" markdown>

1. [M4. Derivatives & the chain rule](../essentials/derivatives.md)
2. [M5. Gradients & gradient descent](../essentials/gradients.md)
3. [ML1. What is machine learning?](../ml/what-is-ml.md)
4. [ML2. Linear regression](../ml/linear-regression.md)

</div>

**Checkpoint:** you can train a linear regression with gradient descent in a few lines of NumPy, and explain what happens when the learning rate is too large.

</div>

<div class="path-stage" markdown>

### Stage 3 · Probability, and the loss that trains every LLM

<p class="path-meta">About 4 hours · Companion videos: StatQuest, <a href="https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF">Machine Learning</a> playlist (logistic regression, cross-entropy)</p>

<div class="progress-list" markdown>

1. [M6. Probability & distributions](../essentials/probability.md)
2. [M7. Mean, variance, the normal distribution & maximum likelihood](../essentials/statistics.md)
3. [M8. Surprise, entropy, cross-entropy & KL](../essentials/information.md)
4. [ML3. Classification & logistic regression](../ml/classification.md)

</div>

**Checkpoint:** you can explain why "predict the next token" is trained with cross-entropy, compute the loss for one prediction by hand, and say what a perplexity of 10 means.

</div>

<div class="path-stage" markdown>

### Stage 4 · Doing machine learning well

<p class="path-meta">About 4 hours · Free textbook alongside: <a href="https://www.statlearning.com/"><em>An Introduction to Statistical Learning</em></a>, chapters 2, 5 and 8</p>

<div class="progress-list" markdown>

1. [ML4. Overfitting, regularization & validation](../ml/generalization.md)
2. [ML5. Evaluating models](../ml/evaluation.md)
3. [ML6. The classic toolbox: k-NN, trees & ensembles](../ml/classic-models.md)
4. [ML7. Unsupervised learning: clustering, PCA & embeddings](../ml/unsupervised.md)

</div>

**Checkpoint:** shown a training curve and a validation curve, you can tell underfitting from overfitting and name two fixes for each; you can explain precision and recall to a colleague.

</div>

<div class="path-stage" markdown>

### Stage 5 · Neural networks

<p class="path-meta">About 5 hours · Companion videos: 3Blue1Brown, <a href="https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi">Neural networks</a>; Andrej Karpathy, <a href="https://www.youtube.com/watch?v=VMj-3S1tku0">building micrograd</a>, <a href="https://www.youtube.com/watch?v=PaCmpygFfXo">building makemore</a> and <a href="https://www.youtube.com/watch?v=TCH_1BHY58I">makemore part 2: MLP</a></p>

<div class="progress-list" markdown>

1. [6. Neurons & MLPs](../nn/mlp.md)
2. [7. Backpropagation & autograd](../nn/backprop.md)
3. [8. Training deep networks](../nn/training.md)
4. [9. Language modeling basics](../nn/language-modeling.md)

</div>

**Checkpoint:** you can explain backpropagation on a two-layer network with a pen, and say why deep networks need careful initialization, normalization and residual connections.

</div>

<div class="path-stage" markdown>

### Stage 6 · The Transformer

<p class="path-meta">About 7 hours · Companion videos: Andrej Karpathy, <a href="https://www.youtube.com/watch?v=zduSFxRajkE">Let's build the GPT tokenizer</a> and <a href="https://www.youtube.com/watch?v=kCc8FmEb1nY">Let's build GPT: from scratch, in code, spelled out</a></p>

<div class="progress-list" markdown>

1. [10. Tokenization](../transformer/tokenization.md)
2. [11. Embeddings & positions](../transformer/positions.md)
3. [12. Attention](../transformer/attention.md)
4. [13. The Transformer block](../transformer/block.md)
5. [14. GPT from scratch](../transformer/gpt.md)

</div>

**Checkpoint:** you can draw a Transformer block from memory with every tensor shape, and explain what attention computes with a 3-token example.

</div>

<div class="path-stage" markdown>

### Stage 7 · Training at scale, and fast inference

<p class="path-meta">About 6 hours · Going further: Stanford <a href="https://stanford-cs336.github.io/">CS336 Language Modeling from Scratch</a></p>

<div class="progress-list" markdown>

1. [15. Pretraining](../scale/pretraining.md)
2. [16. Distributed training & precision](../scale/distributed.md)
3. [17. Scaling laws](../scale/scaling-laws.md)
4. [18. Decoding & sampling](../inference/decoding.md)
5. [19. Efficient inference](../inference/efficient.md)

</div>

**Checkpoint:** you can estimate the compute to train a model of a given size, and explain why generating tokens is limited by memory bandwidth rather than arithmetic.

</div>

<div class="path-stage" markdown>

### Stage 8 · Frontier models

<p class="path-meta">About 6 hours</p>

<div class="progress-list" markdown>

1. [20. Modern architectures](../frontier/architectures.md)
2. [21. Post-training & alignment](../frontier/post-training.md)
3. [22. Reasoning models](../frontier/reasoning.md)
4. [23. Fine-tuning in practice](../frontier/fine-tuning.md)
5. [24. Interpretability](../frontier/interpretability.md)

</div>

**Checkpoint:** you can explain how a pretrained model becomes an assistant (SFT, preference learning, RL), and when you would fine-tune rather than prompt.

</div>

<div class="path-stage" markdown>

### Stage 9 · Building with LLMs

<p class="path-meta">About 5 hours · Alongside: Anthropic's free <a href="https://github.com/anthropics/courses">courses</a> (prompt engineering, tool use)</p>

<div class="progress-list" markdown>

1. [25. Prompt & context engineering](../applied/prompting.md)
2. [26. Embeddings & RAG](../applied/rag.md)
3. [27. Tool use & agents](../applied/agents.md)
4. [28. Building with Claude](../applied/claude-api.md)
5. [29. Evaluation & production](../applied/production.md)

</div>

**Checkpoint:** you can design, build and evaluate a retrieval-augmented assistant with tools, and estimate its cost and latency.

</div>

---

## Optional depth, whenever you want it

You never *need* these to follow the path, but they're here when a topic grabs you.

| Section | What it is | When to use it |
|---|---|---|
| [Math Reference (Ch. 1–5)](../math/linear-algebra.md) | The full math behind Math Essentials: proofs, matrix calculus, eigenvalues and the SVD, convergence of gradient descent, information theory | When a chapter links "for the full derivation, see §2.5", or when you want the *why* behind a formula |
| [Math in Depth](../math-in-depth/index.md) | A 45-lesson university-style course, each lesson paired with MIT lectures | If you want to really own the math, at roughly a year's pace |
| [Formula sheet](../appendix/formulas.md) · [Glossary](../appendix/glossary.md) | Every key formula and term on one page | Revision, and whenever you meet an unfamiliar word |
| [Resources](../appendix/resources.md) | Courses, books, videos and papers, curated | Choosing what to read or watch next |
