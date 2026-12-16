---
seo_title: "The Video Path: Learn the Math, Machine Learning, Deep Learning and LLMs from Videos"
description: "The whole learning path as a watch list: free videos for the must-have math, machine learning, neural networks, Transformers and LLMs, in prerequisite order."
time: "5 min to read"
---

# The Video Path

!!! abstract "How to use this page"
    This is the whole [Learning Path](path.md) as a watch list: **87 videos, about 48 hours**, chosen so that together they teach what the pages teach. If you'd rather watch than read, start here.

    - **Watch from top to bottom.** Each video only needs the ones above it. The stages match the Learning Path's, so you can switch between watching and reading at any stage.
    - **Tick each video when you've watched it.** Ticks are saved in this browser.
    - **The ticked list is the path; extras are optional.** Watch an extra when a topic grabs you or a video went too fast.
    - **Each stage ends with a checkpoint.** If you can't do it, open the page named next to the topic: it has worked examples and exercises no video has.
    - **Advanced math comes last, not first.** The short math videos in Stages 1–3 are all the math the rest of the path needs. The university math lectures are [at the end](#advanced-math), for whenever you want them.

<p class="video-label" data-group="core">Videos watched</p>
<div class="progress-meter video-meter" data-group="core"><div></div></div>

## At a glance

| Stage | Topic | Videos | Time |
|---|---|---|---|
| [0](#stage-0) | The big picture | 2 | 1 h 8 min |
| [1](#stage-1) | Functions, vectors, matrices | 8 | 1 h 25 min |
| [2](#stage-2) | Derivatives and gradient descent | 8 | 2 h 11 min |
| [3](#stage-3) | Probability, and the loss that trains every LLM | 10 | 1 h 56 min |
| [4](#stage-4) | Doing machine learning well | 14 | 2 h 49 min |
| [5](#stage-5) | Neural networks | 17 | 10 h 22 min |
| [6](#stage-6) | The Transformer | 6 | 5 h 40 min |
| [7](#stage-7) | Training at scale, and fast inference | 8 | 9 h 14 min |
| [8](#stage-8) | Frontier models | 7 | 7 h 41 min |
| [9](#stage-9) | Building with LLMs | 7 | 5 h 45 min |
| | **The whole path** | **87** | **about 48 h** |
| [A](#more-3blue1brown) | *Optional:* more math from 3Blue1Brown | 26 | 6 h 55 min |
| [B](#university-math) | *Optional:* university math, lecture by lecture | 138 | about 93 h |

!!! tip "Watch actively"
    Pause before each step and predict what comes next. When Karpathy codes, type along. And do each stage's checkpoint from memory a few days later: that, more than any video, is what makes it stick.

| You want to… | Watch | Time |
|---|---|---|
| **Understand how LLMs work, properly** | Stages 0–9 in order | about 48 h |
| **Get the picture this week** | Stage 0's first video, then chapters 1–7 of 3Blue1Brown's *Neural networks* series ([playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)); they are also in Stages 5–6 below | 2 h 26 min |
| **Refresh the math only** | Stages 1–3 (they also cover ML1–ML3) | 5 h 32 min |

---

<div class="path-stage" markdown>

## Stage 0 · The big picture { #stage-0 }

<p class="path-meta">2 videos · 1 h 8 min<span class="stage-watched"></span></p>

Watch at least the first video, even if you skip everything else: in eight minutes it shows where the whole path is going.

<div class="video"><iframe src="https://www.youtube-nocookie.com/embed/LPZh9BOjkQs" title="Large Language Models explained briefly" allowfullscreen loading="lazy"></iframe></div>

<div class="video-list" data-group="core" markdown>

**What an LLM is**

- [Large language models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) *(3Blue1Brown, 8 min)*. What an LLM does, how it is trained and why it works, with no math. By Stage 8 you'll understand every step of it.
- [Intro to large language models](https://www.youtube.com/watch?v=zjkBMFhNj_g) *(Andrej Karpathy, 1 h)*. A talk for everyone: what is inside an LLM, how it is trained, what it can't do yet, and its security problems.

<p class="video-extra" markdown>Coding along later? From Stage 5 on, Karpathy writes Python on screen and you'll learn most by typing it with him: the [setup page](setup.md) gets you ready in about 20 minutes.</p>

</div>

**Checkpoint:** you can say in two sentences what an LLM is trained to do, and name its two big training phases.

</div>

<div class="path-stage" markdown>

## Stage 1 · Functions, vectors, matrices { #stage-1 }

<p class="path-meta">8 videos · 1 h 25 min<span class="stage-watched"></span></p>

The language every later video speaks. 3Blue1Brown's *Essence of linear algebra* does most of the work; watch its chapters in the order below.

<div class="video-list" data-group="core" markdown>

**M1 · Functions, exponentials and logarithms** · [the page](../essentials/functions.md)

- [Logs (logarithms), clearly explained](https://www.youtube.com/watch?v=VSi0Z04fWj0) *(StatQuest, 16 min)*. What a logarithm is, and why statistics and machine learning take the log of almost everything.

<p class="video-extra" markdown>Extra: 3Blue1Brown's [Logarithm fundamentals](https://www.youtube.com/watch?v=cEvgcoyZvB4) (1 h 34 min), a patient live lesson, if logs still feel slippery. Sigmoid and ReLU (M1.5) come with logistic regression in Stage 3 and neural networks in Stage 5.</p>

**M2 · Vectors** · [the page](../essentials/vectors.md)

- [Vectors (Essence of linear algebra, Ch. 1)](https://www.youtube.com/watch?v=fNk_zzaMoSs) *(3Blue1Brown, 10 min)*. The arrow picture and the list-of-numbers picture, and why you need both.
- [Linear combinations, span and basis vectors (Ch. 2)](https://www.youtube.com/watch?v=k7RM-ot2NWY) *(3Blue1Brown, 10 min)*. Scaling and adding vectors: the two moves everything else is built from.

**M3 · Matrices** · [the page](../essentials/matrices.md)

- [Linear transformations and matrices (Ch. 3)](https://www.youtube.com/watch?v=kYB8IZa5AuE) *(3Blue1Brown, 11 min)*. A matrix moves space, and its columns say where the axes land. After this, matrices stop being tables of numbers.
- [Matrix multiplication as composition (Ch. 4)](https://www.youtube.com/watch?v=XkY2DOUCWMU) *(3Blue1Brown, 10 min)*. Multiplying two matrices means doing one transformation, then the other.
- [Nonsquare matrices as transformations between dimensions (Ch. 8)](https://www.youtube.com/watch?v=v8VSDg_WQlA) *(3Blue1Brown, 4 min)*. A 3×4 matrix turns 4-D vectors into 3-D ones: the shape rule of every neural-network layer.

<p class="video-extra" markdown>Extra: [The determinant (Ch. 6)](https://www.youtube.com/watch?v=Ip3X9LOh2dk) (10 min) then [Inverse matrices, column space and null space (Ch. 7)](https://www.youtube.com/watch?v=uQhTuRlWMxw) (12 min): the picture behind rank and low-rank matrices (M3.7), which LoRA uses in Stage 8.</p>

**M2 again · The dot product** · [the page](../essentials/vectors.md)

- [Dot products and duality (Ch. 9)](https://www.youtube.com/watch?v=LyGKycYT2v0) *(3Blue1Brown, 14 min)*. The dot product as projection: how much two arrows point the same way. It uses the matrix picture of Ch. 3, so it comes after it.
- [Cosine similarity, clearly explained](https://www.youtube.com/watch?v=e9U0QAFbfLI) *(StatQuest, 10 min)*. The dot product turned into a similarity score, step by step on word counts.

</div>

**Checkpoint:** given $\mathbf{W}\in\R^{3\times4}$ and $\mathbf{x}\in\R^{4}$, you can say what shape $\mathbf{W}\mathbf{x}+\mathbf{b}$ has, compute it for small numbers, and explain why a dot product measures similarity.

**More math, when you want it:** [the rest of 3Blue1Brown's linear algebra](#more-3blue1brown) · [Phase 3 · Linear algebra](#phase-3).

</div>

<div class="path-stage" markdown>

## Stage 2 · Derivatives and gradient descent { #stage-2 }

<p class="path-meta">8 videos · 2 h 11 min<span class="stage-watched"></span></p>

How a model learns: measure how wrong it is, then nudge every parameter downhill.

<div class="video-list" data-group="core" markdown>

**M4 · Derivatives and the chain rule** · [the page](../essentials/derivatives.md)

- [The paradox of the derivative (Essence of calculus, Ch. 2)](https://www.youtube.com/watch?v=9vKqVkMQHKk) *(3Blue1Brown, 17 min)*. What “the slope at a single point” really means: the nudge picture used everywhere after this.
- [Derivative formulas through geometry (Ch. 3)](https://www.youtube.com/watch?v=S0_qX4VJhMQ) *(3Blue1Brown, 18 min)*. Where the power rule and friends come from, drawn instead of memorized.
- [Visualizing the chain rule and product rule (Ch. 4)](https://www.youtube.com/watch?v=YG15m2VwSjA) *(3Blue1Brown, 16 min)*. Sensitivities multiply along a chain: the rule behind backpropagation.

<p class="video-extra" markdown>Extra: StatQuest's [The chain rule, clearly explained](https://www.youtube.com/watch?v=wl1myxrtQHQ) (18 min) (one concrete example, slowly) and 3Blue1Brown's [What's so special about Euler's number e?](https://www.youtube.com/watch?v=m2MIpDrF7Es) (14 min) (why $e^x$ is its own derivative).</p>

**ML1 · What is machine learning?** · [the page](../ml/what-is-ml.md)

- [A gentle introduction to machine learning](https://www.youtube.com/watch?v=Gv9_4yMHFhI) *(StatQuest, 13 min)*. What learning from data means, and why you test on data the model has never seen.

**ML2 and M5 · Linear regression, trained by gradient descent** · [ML2](../ml/linear-regression.md) · [M5](../essentials/gradients.md)

- [Linear regression, clearly explained](https://www.youtube.com/watch?v=7ArmBVF2dCs) *(StatQuest, 27 min)*. Fitting a line by least squares, and what $R^2$ tells you about the fit.
- [Gradient descent, step-by-step](https://www.youtube.com/watch?v=sDv4f4s2SB8) *(StatQuest, 24 min)*. Every arithmetic step of gradient descent on the same kind of line, with partial derivatives and the learning rate.
- [Stochastic gradient descent, clearly explained](https://www.youtube.com/watch?v=vMh0zPT0tLI) *(StatQuest, 11 min)*. Why one random example, or a small batch, per step is enough.
- [Normalizing inputs](https://www.youtube.com/watch?v=FDCfw-YqWTE) *(DeepLearning.AI, 6 min)*. Subtract the mean, divide by the spread: why scaled features make gradient descent faster (ML2.5).

<p class="video-extra" markdown>Momentum and Adam (M5.6) come in Stage 5, next to the networks they were made for.</p>

</div>

**Checkpoint:** you can train a linear regression with gradient descent in a few lines of NumPy, and explain what happens when the learning rate is too large.

**More math, when you want it:** [the rest of 3Blue1Brown's calculus](#more-3blue1brown) · [Phase 2 · Calculus](#phase-2) · [Phase 4 · Multivariable calculus](#phase-4).

**Prefer university lectures?** MIT 6.036 *Introduction to Machine Learning* ([playlist](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV)) covers Stages 2–5 at university pace.

</div>

<div class="path-stage" markdown>

## Stage 3 · Probability, and the loss that trains every LLM { #stage-3 }

<p class="path-meta">10 videos · 1 h 56 min<span class="stage-watched"></span></p>

An LLM outputs a probability for every possible next token, and is trained by maximum likelihood, which turns out to be cross-entropy.

<div class="video-list" data-group="core" markdown>

**M6 · Probability** · [the page](../essentials/probability.md)

- [The main ideas behind probability distributions](https://www.youtube.com/watch?v=oI3hZJqXJuc) *(StatQuest, 5 min)*. Discrete and continuous distributions in five minutes.
- [Bayes' theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) *(3Blue1Brown, 15 min)*. Conditional probability and Bayes' rule as areas of rectangles.

<p class="video-extra" markdown>Extra: 3Blue1Brown's [The medical test paradox](https://www.youtube.com/watch?v=lG4VkPoG3ko) (21 min), the base-rate trap with a neat shortcut.</p>

**M7 · Mean, variance and maximum likelihood** · [the page](../essentials/statistics.md)

- [But what is the central limit theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) *(3Blue1Brown, 31 min)*. Mean, variance and standard deviation, why averages settle down, and where the bell curve comes from.
- [In statistics, probability is not likelihood](https://www.youtube.com/watch?v=pYxNSUDSFH4) *(StatQuest, 5 min)*. The two words of M7.6, side by side.
- [Maximum likelihood, clearly explained](https://www.youtube.com/watch?v=XepXtl9YKwc) *(StatQuest, 6 min)*. Choose the parameters that make the data most probable: the idea behind every training loss.

<p class="video-extra" markdown>Extra, slower versions of the first video: StatQuest's [mean, variance and standard deviation](https://www.youtube.com/watch?v=SzZ6GpcfoQY) (14 min), [expected values](https://www.youtube.com/watch?v=KLs_7b7SKi4) (14 min) and [the normal distribution](https://www.youtube.com/watch?v=rzFX5NWojp0) (5 min).</p>

**ML3 · Classification and logistic regression** · [the page](../ml/classification.md)

- [Logistic regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) *(StatQuest, 9 min)*. The S-shaped sigmoid curve, what it predicts, and how it differs from linear regression.
- [Logistic regression details, part 2: maximum likelihood](https://www.youtube.com/watch?v=BfKanl1aSG0) *(StatQuest, 10 min)*. Fitting the curve by maximum likelihood, which is where the cross-entropy loss comes from.

**M8 · Entropy and cross-entropy** · [the page](../essentials/information.md)

- [A short introduction to entropy, cross-entropy and KL divergence](https://www.youtube.com/watch?v=ErfnhcEV1O8) *(Aurélien Géron, 11 min)*. Surprise, entropy, cross-entropy and KL from one idea: bits of surprise.
- [Neural networks part 5: ArgMax and SoftMax](https://www.youtube.com/watch?v=KpKog-L9veg) *(StatQuest, 14 min)*. Softmax turns raw scores into probabilities (ML3.7, M6.5). Its example is a small network; all you need is that it outputs one score per class.
- [Neural networks part 6: cross entropy](https://www.youtube.com/watch?v=6ArSys5qHAU) *(StatQuest, 10 min)*. The loss for softmax outputs, computed by hand. It is the loss that trains every LLM.

<p class="video-extra" markdown>Extra: StatQuest's [Entropy, clearly explained](https://www.youtube.com/watch?v=YtebGVx-Fxw) (17 min) and 3Blue1Brown's [Solving Wordle using information theory](https://www.youtube.com/watch?v=v68zYyaEmEA) (31 min). Not in these videos: perplexity (M8.5). It is $e$ raised to the cross-entropy, read as “the model is choosing between this many tokens”; [M8.5](../essentials/information.md) explains it in a few lines.</p>

</div>

**Checkpoint:** you can explain why “predict the next token” is trained with cross-entropy, compute the loss for one prediction by hand, and say what a perplexity of 10 means.

**More math, when you want it:** [3Blue1Brown on probability](#more-3blue1brown) · [Phase 5 · Probability](#phase-5) · [Phase 6 · Statistics](#phase-6) · [Phase 8 · Information theory](#phase-8).

</div>

<div class="path-stage" markdown>

## Stage 4 · Doing machine learning well { #stage-4 }

<p class="path-meta">14 videos · 2 h 49 min<span class="stage-watched"></span></p>

Classical machine learning: how to tell whether a model is any good, and the tools that still beat neural networks on tables of data.

<div class="video-list" data-group="core" markdown>

**ML4 · Overfitting, regularization and validation** · [the page](../ml/generalization.md)

- [Machine learning fundamentals: bias and variance](https://www.youtube.com/watch?v=EuBBz3bI-aA) *(StatQuest, 7 min)*. Underfitting and overfitting, in one picture.
- [Train / dev / test sets](https://www.youtube.com/watch?v=1waHlpKiNyY) *(DeepLearning.AI, 12 min)*. What each split is for, and how big to make them.
- [Machine learning fundamentals: cross validation](https://www.youtube.com/watch?v=fSytzGwwBVw) *(StatQuest, 6 min)*. Use every example for both training and testing, in turns.
- [Regularization part 1: ridge (L2) regression](https://www.youtube.com/watch?v=Q81RR3yKn30) *(StatQuest, 20 min)*. Penalize large weights to trade a little bias for much less variance.
- [Regularization part 2: lasso (L1) regression](https://www.youtube.com/watch?v=NGf0voTMlcs) *(StatQuest, 8 min)*. The L1 penalty, which can switch features off entirely.

**ML5 · Evaluating models** · [the page](../ml/evaluation.md)

- [Machine learning fundamentals: the confusion matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) *(StatQuest, 7 min)*. Right and wrong answers, sorted into four boxes.
- [Machine learning fundamentals: sensitivity and specificity](https://www.youtube.com/watch?v=vP06aMoz4v8) *(StatQuest, 12 min)*. Two rates read off the confusion matrix. Sensitivity is another name for recall.
- [ROC and AUC, clearly explained](https://www.youtube.com/watch?v=4jRBRDbJemM) *(StatQuest, 16 min)*. Thresholds, ROC curves and AUC, with precision at the end.

<p class="video-extra" markdown>Not in these videos: calibration and error bars on a test score (ML5.6–ML5.7).</p>

**ML6 · k-NN, trees and ensembles** · [the page](../ml/classic-models.md)

- [K-nearest neighbors, clearly explained](https://www.youtube.com/watch?v=HVXime0nQeI) *(StatQuest, 6 min)*. Classify a point by asking its neighbours.
- [Decision and classification trees, clearly explained](https://www.youtube.com/watch?v=_L39rN6gz7Y) *(StatQuest, 18 min)*. How a tree is grown from data, with Gini impurity computed by hand.
- [Random forests part 1](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) *(StatQuest, 10 min)*. Bootstrapping and bagging: many trees, averaged.
- [Gradient boost part 1: regression main ideas](https://www.youtube.com/watch?v=3CC4N4z3GJc) *(StatQuest, 16 min)*. Each new tree fixes what the previous ones still get wrong.

<p class="video-extra" markdown>Extra: StatQuest's [Gradient boost part 2](https://www.youtube.com/watch?v=2xudPOBz-vs) (27 min) and [XGBoost part 1](https://www.youtube.com/watch?v=OtD8wVaFm6E) (26 min).</p>

**ML7 · Unsupervised learning** · [the page](../ml/unsupervised.md)

- [K-means clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) *(StatQuest, 8 min)*. Find groups in unlabelled data.
- [Principal component analysis (PCA), step-by-step](https://www.youtube.com/watch?v=FgakZw6K1QQ) *(StatQuest, 22 min)*. The directions of greatest spread, built up from a 2-D picture.

<p class="video-extra" markdown>Extra: StatQuest's [t-SNE, clearly explained](https://www.youtube.com/watch?v=NEaUSP4YerM) (12 min). Embeddings (ML7.5) come in Stage 5, with word2vec.</p>

</div>

**Checkpoint:** shown a training curve and a validation curve, you can tell underfitting from overfitting and name two fixes for each; you can explain precision and recall to a colleague.

**More math, when you want it:** [Phase 3 · Linear algebra](#phase-3) (its last lesson is SVD and PCA) · [Phase 6 · Statistics](#phase-6).

**Prefer university lectures?** MIT 6.036 *Introduction to Machine Learning* ([playlist](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV)).

</div>

<div class="path-stage" markdown>

## Stage 5 · Neural networks { #stage-5 }

<p class="path-meta">17 videos · 10 h 22 min<span class="stage-watched"></span></p>

This stage follows Andrej Karpathy's *Neural Networks: Zero to Hero*, where each video builds on the code of the one before. That's why language models (Ch. 9) start before the training tricks of Ch. 8.

<div class="video-list" data-group="core" markdown>

**6 · Neurons and MLPs** · [the page](../nn/mlp.md)

- [But what is a neural network? (Deep learning, Ch. 1)](https://www.youtube.com/watch?v=aircAruvnKk) *(3Blue1Brown, 19 min)*. Neurons, layers, weights and biases, on a network that reads handwritten digits.
- [Gradient descent, how neural networks learn (Ch. 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) *(3Blue1Brown, 21 min)*. Stage 2's gradient descent with 13,000 parameters at once: what it means for a network to learn.

<p class="video-extra" markdown>Extra: StatQuest's [The essential main ideas of neural networks](https://www.youtube.com/watch?v=CqOfi41LfDw) (19 min) and [ReLU in action](https://www.youtube.com/watch?v=68BZ5f7P94E) (9 min): how a few bent lines add up to a curve.</p>

**7 · Backpropagation and autograd** · [the page](../nn/backprop.md)

- [Backpropagation, intuitively (Ch. 3)](https://www.youtube.com/watch?v=Ilg3gGewQ5U) *(3Blue1Brown, 13 min)*. Which nudges to which weights would help most, without formulas.
- [Backpropagation calculus (Ch. 4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) *(3Blue1Brown, 10 min)*. The same thing with the chain rule of Stage 2.
- [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) *(Andrej Karpathy, 2 h 26 min)*. **The most important video on this page.** Build a working autograd engine with him, in plain Python.

<p class="video-extra" markdown>Extra: StatQuest's [Backpropagation main ideas](https://www.youtube.com/watch?v=IN2XmBhILt4) (18 min) (one gradient, slowly) and [Cross entropy derivatives and backpropagation](https://www.youtube.com/watch?v=xBEh66V9gZo) (22 min) (the famous $\mathbf p-\mathbf y$ gradient of M8.6).</p>

**9 · Language modeling basics, part 1** · [the page](../nn/language-modeling.md)

- [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) *(Andrej Karpathy, 1 h 58 min)*. A character-level model built by counting, then as a neural network: probabilities, sampling and the log-likelihood loss, in code.
- [Building makemore part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) *(Andrej Karpathy, 1 h 16 min)*. Bengio's 2003 neural language model, with learned embeddings, trained on names.

**8 · Training deep networks** · [the page](../nn/training.md)

- [Building makemore part 3: activations and gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) *(Andrej Karpathy, 1 h 56 min)*. Initialization, saturated neurons and normalization, diagnosed from inside the network of part 2.
- [ResNets](https://www.youtube.com/watch?v=ZILIbUvp5lk) *(DeepLearning.AI, 7 min)*. Residual connections: adding the input back is what lets very deep networks train.
- [Dropout regularization](https://www.youtube.com/watch?v=D8PJAL-MZv8) *(DeepLearning.AI, 9 min)*. Switch random neurons off during training, so no single one can be relied on.
- [Exponentially weighted averages](https://www.youtube.com/watch?v=lAq96T8FkTw) *(DeepLearning.AI, 6 min)*. A running average where old values fade: the building block of the next two videos.
- [Gradient descent with momentum](https://www.youtube.com/watch?v=k8fTYJPd3_I) *(DeepLearning.AI, 9 min)*. Step along a running average of gradients instead of the latest one (M5.6).
- [Adam optimization algorithm](https://www.youtube.com/watch?v=JXQT_vxqwIs) *(DeepLearning.AI, 7 min)*. Momentum plus a step size for each weight: the optimizer that trains nearly every LLM.

<p class="video-extra" markdown>Extra, from the same course: [Vanishing and exploding gradients](https://www.youtube.com/watch?v=qhXZsFVxGKo) (6 min), [Weight initialization](https://www.youtube.com/watch?v=s2coXdufOzE) (6 min), [Normalizing activations (batch norm)](https://www.youtube.com/watch?v=tNIpEZLv_eg) (9 min) and [Learning rate decay](https://www.youtube.com/watch?v=QzulmoOg2JE) (7 min). After part 3, Karpathy's [Becoming a backprop ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) (1 h 55 min) does backprop by hand through that whole network.</p>

**9 · Language modeling basics, part 2** · [the page](../nn/language-modeling.md)

- [Word embedding and word2vec, clearly explained](https://www.youtube.com/watch?v=viZrOnJclY0) *(StatQuest, 16 min)*. How a network learns a vector for every word (ML7.5, §9.5).
- [Recurrent neural networks (RNNs), clearly explained](https://www.youtube.com/watch?v=AsNTP8Kwu80) *(StatQuest, 17 min)*. A network with a loop, reading a sequence one step at a time.
- [Sequence-to-sequence (seq2seq) encoder-decoder networks](https://www.youtube.com/watch?v=L8HKweZIOmg) *(StatQuest, 17 min)*. Translation with two RNNs, and the bottleneck between them.
- [Attention for neural networks, clearly explained](https://www.youtube.com/watch?v=PSs6nxngL6k) *(StatQuest, 16 min)*. Attention as it was born, inside seq2seq (§9.7): the bridge to Stage 6.

<p class="video-extra" markdown>Extra: StatQuest's [Long short-term memory (LSTM)](https://www.youtube.com/watch?v=YCzL96nL7j0) (21 min) and Karpathy's [makemore part 5: building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) (56 min).</p>

</div>

**Checkpoint:** you can explain backpropagation on a two-layer network with a pen, and say why deep networks need careful initialization, normalization and residual connections.

**More math, when you want it:** [Phase 4 · Multivariable calculus](#phase-4) (Jacobians and backprop) · [Phase 7 · Optimization](#phase-7).

**Prefer university lectures?** MIT 6.036 [L6 Neural networks](https://www.youtube.com/watch?v=N0uGnAfXUes) (1 h 21 min) and [L11 Recurrent neural networks](https://www.youtube.com/watch?v=JZ0WVuk4mt8) (1 h 21 min); the graduate MIT 6.7960 *Deep Learning* ([playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8)).

</div>

<div class="path-stage" markdown>

## Stage 6 · The Transformer { #stage-6 }

<p class="path-meta">6 videos · 5 h 40 min<span class="stage-watched"></span></p>

Text becomes tokens, tokens become vectors, attention lets them talk to each other, and a stack of blocks predicts the next token.

<div class="video-list" data-group="core" markdown>

**10 · Tokenization** · [the page](../transformer/tokenization.md)

- [Let's build the GPT tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(Andrej Karpathy, 2 h 14 min)*. UTF-8, byte-pair encoding, the regex split and special tokens, built from scratch. Many LLM oddities trace back to here.

<p class="video-extra" markdown>Short on time? Hugging Face's [Byte pair encoding tokenization](https://www.youtube.com/watch?v=HEikzVL-lZU) (5 min) gives the core idea; come back to Karpathy's version later.</p>

**11 · Embeddings** · [the page](../transformer/positions.md)

- [Transformers, the tech behind LLMs (Deep learning, Ch. 5)](https://www.youtube.com/watch?v=wjZofJX0v4M) *(3Blue1Brown, 27 min)*. The whole model at a glance, embeddings as directions that carry meaning, and softmax with temperature.

**12 · Attention** · [the page](../transformer/attention.md)

- [Attention in transformers, step-by-step (Ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) *(3Blue1Brown, 26 min)*. Queries, keys and values, the causal mask, and many heads at once.
- [How rotary position embedding supercharges modern LLMs](https://www.youtube.com/watch?v=SMBkImDWOyQ) *(Jia-Bin Huang, 14 min)*. RoPE (§11.5): positions as rotations of queries and keys. It needs attention, so it comes after it.

<p class="video-extra" markdown>Extra: StatQuest's [The matrix math behind transformer neural networks](https://www.youtube.com/watch?v=KphmOJnLAdI) (24 min): $\mathbf{Q}$, $\mathbf{K}$ and $\mathbf{V}$ with small numbers.</p>

**13 · The Transformer block** · [the page](../transformer/block.md)

- [How might LLMs store facts (Ch. 7)](https://www.youtube.com/watch?v=9-Jl0dxWQs8) *(3Blue1Brown, 23 min)*. The MLP half of the block, and superposition: why high dimensions have room for so many ideas.

<p class="video-extra" markdown>Extra: StatQuest's [Decoder-only transformers](https://www.youtube.com/watch?v=bQ5BoolX9Ag) (37 min) (the whole GPT-style model, slowly) and [Transformer neural networks](https://www.youtube.com/watch?v=zxQyTK8quyY) (36 min) (the original encoder-decoder).</p>

**14 · GPT from scratch** · [the page](../transformer/gpt.md)

- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) *(Andrej Karpathy, 1 h 56 min)*. Attention, blocks, residuals and LayerNorm assembled into a GPT that writes Shakespeare.

<p class="video-extra" markdown>If Karpathy moves too fast: Umar Jamil's [Coding a transformer from scratch on PyTorch](https://www.youtube.com/watch?v=ISNdQcPhsts) (2 h 59 min), slower and line by line.</p>

</div>

**Checkpoint:** you can draw a Transformer block from memory with every tensor shape, and explain what attention computes with a 3-token example.

**Prefer university lectures?** MIT 15.773 [Transformers I](https://www.youtube.com/watch?v=IeF7aATDaw4) (1 h 17 min) and [Transformers II](https://www.youtube.com/watch?v=v-lHsawHyaI) (1 h 17 min); MIT 6.7960 [L08 Transformers](https://www.youtube.com/watch?v=Q1HOKrNeh2M) (1 h 15 min).

</div>

<div class="path-stage" markdown>

## Stage 7 · Training at scale, and fast inference { #stage-7 }

<p class="path-meta">8 videos · 9 h 14 min<span class="stage-watched"></span></p>

From the model you built to a real training run on many GPUs, and then how to serve it fast and cheaply.

<div class="video-list" data-group="core" markdown>

**15 · Pretraining** · [the page](../scale/pretraining.md)

- [Deep dive into LLMs like ChatGPT, part 1](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(Andrej Karpathy, 1 h)*. Watch the first hour: pretraining data, tokens, the network, and what a base model is. The rest is in Stage 8.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) *(Andrej Karpathy, 4 h 1 min)*. Stage 6's GPT taken to a real training run: mixed precision, FlashAttention, `torch.compile`, several GPUs and web-scale data (§14.6, Ch. 15–16).

**16 · Distributed training and precision** · [the page](../scale/distributed.md)

- [Distributed data parallel (DDP) with PyTorch](https://www.youtube.com/watch?v=toUSzwR0EV8) *(Umar Jamil, 1 h 13 min)*. How gradients are averaged across GPUs, with code you can run on rented machines.

<p class="video-extra" markdown>Extra: Yannic Kilcher's [ZeRO optimizer](https://www.youtube.com/watch?v=tC01FRB0M7w) (21 min) paper walk-through and PyTorch's [FSDP video series](https://www.youtube.com/playlist?list=PL_lsbAsL_o2BT6aerEKgIoufVD_fodnuT). Not in these videos: tensor and pipeline parallelism (§16.7–16.11); [the chapter](../scale/distributed.md) covers them.</p>

**17 · Scaling laws** · [the page](../scale/scaling-laws.md)

- [AI can't cross this line and we don't know why](https://www.youtube.com/watch?v=5eqRuVp65eY) *(Welch Labs, 24 min)*. Scaling laws and the compute-optimal frontier, beautifully animated.

<p class="video-extra" markdown>Extra: MIT 6.7960 [L20 Scaling laws](https://www.youtube.com/watch?v=7hbf4klU3ks) (38 min).</p>

**18 · Decoding and sampling** · [the page](../inference/decoding.md)

- [Lecture 24: inference methods for deep learning](https://www.youtube.com/watch?v=mbgFTqKxR7A) *(MIT 6.7960, 1 h 23 min)*. Decoding, sampling and search, and spending more compute at answer time.

**19 · Efficient inference** · [the page](../inference/efficient.md)

- [The KV cache: memory usage in transformers](https://www.youtube.com/watch?v=80bIUggRJf4) *(Efficient NLP, 9 min)*. What the cache stores, why it grows with every token, and how much memory it takes.
- [Speculative decoding: when two LLMs are faster than one](https://www.youtube.com/watch?v=S-8yr_RibJ4) *(Efficient NLP, 13 min)*. A small model drafts, the big one checks several tokens at once.
- [Quantization explained with PyTorch](https://www.youtube.com/watch?v=0VdNflU08yA) *(Umar Jamil, 51 min)*. Storing weights in fewer bits: absmax, zero-point and calibration, with code.

<p class="video-extra" markdown>Extra, for §19.3–19.4: Tri Dao on [FlashAttention](https://www.youtube.com/watch?v=gMOAud7hZg4) (59 min) and Anyscale's [Fast LLM serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U) (32 min).</p>

</div>

**Checkpoint:** you can estimate the compute to train a model of a given size, and explain why generating tokens is limited by memory bandwidth rather than arithmetic.

**Prefer university lectures?** Stanford CS336 *Language Modeling from Scratch* ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)), the capstone course for Stages 6–7.

</div>

<div class="path-stage" markdown>

## Stage 8 · Frontier models { #stage-8 }

<p class="path-meta">7 videos · 7 h 41 min<span class="stage-watched"></span></p>

What changed between GPT-2 and today's models: architecture tweaks, post-training that turns a base model into an assistant, and reasoning.

<div class="video-list" data-group="core" markdown>

**20 · Modern architectures** · [the page](../frontier/architectures.md)

- [LLaMA explained](https://www.youtube.com/watch?v=Mn_9W1nCFLo) *(Umar Jamil, 1 h 11 min)*. RMSNorm, rotary embeddings, the KV cache, grouped-query attention and SwiGLU, one at a time.
- [Mistral / Mixtral explained](https://www.youtube.com/watch?v=UiX8K-xBUpE) *(Umar Jamil, 1 h 26 min)*. Sliding-window attention and sparse mixture of experts.
- [How DeepSeek rewrote the transformer](https://www.youtube.com/watch?v=0VLAoVGf_74) *(Welch Labs, 18 min)*. Multi-head latent attention, beautifully animated.

**21 · Post-training and alignment** · [the page](../frontier/post-training.md)

- [Deep dive into LLMs like ChatGPT, part 2](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=3600s) *(Andrej Karpathy, 2 h 31 min)*. From the one-hour mark to the end: post-training on conversations, hallucinations and tools, reinforcement learning, DeepSeek-R1 and RLHF.

<p class="video-extra" markdown>Extra: Umar Jamil's [RLHF explained](https://www.youtube.com/watch?v=qGyFrqc34yc) (2 h 15 min) and [DPO explained](https://www.youtube.com/watch?v=hvGa5Mba4c8) (49 min): the derivations of §21.3–21.7 on a whiteboard.</p>

**22 · Reasoning models** · [the page](../frontier/reasoning.md)

- [Speculations on test-time scaling (o1)](https://www.youtube.com/watch?v=6PEJ96k1kiw) *(Sasha Rush, 48 min)*. What is publicly known about how reasoning models are trained, and why thinking longer helps.

<p class="video-extra" markdown>Extra: Yannic Kilcher's [GRPO explained](https://www.youtube.com/watch?v=bAWV_yrqx4w) (1 h 9 min).</p>

**23 · Fine-tuning in practice** · [the page](../frontier/fine-tuning.md)

- [LoRA: low-rank adaptation, explained visually with PyTorch code](https://www.youtube.com/watch?v=PXWYUTMt-AU) *(Umar Jamil, 27 min)*. Train a small low-rank add-on instead of the whole model: the picture, then the code.

<p class="video-extra" markdown>Extra: MIT 15.773 [Parameter-efficient fine-tuning](https://www.youtube.com/watch?v=d-tngNnaG4U) (1 h 18 min).</p>

**24 · Interpretability** · [the page](../frontier/interpretability.md)

- [Interpretability: understanding how AI models think](https://www.youtube.com/watch?v=fGKNUvivvnc) *(Anthropic, 59 min)*. Researchers on features, circuits and what they found inside Claude. Superposition, its key idea, was in 3Blue1Brown's Ch. 7 (Stage 6).

<p class="video-extra" markdown>Not in these videos: multimodal models (§20.7) and Constitutional AI (§21.8).</p>

</div>

**Checkpoint:** you can explain how a pretrained model becomes an assistant (SFT, preference learning, RL), and when you would fine-tune rather than prompt.

**Prefer university lectures?** MIT 6.7960 *Deep Learning* ([playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63URZnh5iqBzDTDYPUTQT-8)), especially [L21 Language models](https://www.youtube.com/watch?v=9GWd3SAWLbA) (1 h 17 min).

</div>

<div class="path-stage" markdown>

## Stage 9 · Building with LLMs { #stage-9 }

<p class="path-meta">7 videos · 5 h 45 min<span class="stage-watched"></span></p>

Using models well: prompts and context, retrieval, tools and agents, the Claude API, and measuring whether any of it works.

<div class="video-list" data-group="core" markdown>

**25 · Prompt and context engineering** · [the page](../applied/prompting.md)

- [How I use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) *(Andrej Karpathy, 2 h 11 min)*. A practitioner's tour of chat models, tools, thinking modes, files and context.
- [AI prompt engineering: a deep dive](https://www.youtube.com/watch?v=T9aRN5JkmL8) *(Anthropic, 1 h 17 min)*. Anthropic's prompt engineers on how they actually work.

**26 · Embeddings and RAG** · [the page](../applied/rag.md)

- [Retrieval augmented language models (Stanford CS25)](https://www.youtube.com/watch?v=mE7IDf2SmJg) *(Douwe Kiela, 1 h 19 min)*. Why and how language models retrieve, from a co-author of the original RAG paper.

<p class="video-extra" markdown>Extra: MIT 15.773 [LLMs and RAG](https://www.youtube.com/watch?v=KGDe1QvfKJ8) (1 h 14 min).</p>

**27 · Tool use and agents** · [the page](../applied/agents.md)

- [How we build effective agents](https://www.youtube.com/watch?v=D7_ipDqhtwk) *(Barry Zhang, Anthropic, 15 min)*. Start simple, prefer workflows, and use agents only where they pay off.

<p class="video-extra" markdown>Extra: Mahesh Murag's [Building agents with the Model Context Protocol](https://www.youtube.com/watch?v=kQmXtrmQ5Zg) (Anthropic, 1 h 44 min) workshop (§27.5) and Andrej Karpathy's [Software is changing (again)](https://www.youtube.com/watch?v=LCEmiRjPEtQ) (40 min).</p>

**28 · Building with Claude** · [the page](../applied/claude-api.md)

- [Evolving Claude APIs for agents](https://www.youtube.com/watch?v=aqW68Is_Kj4) *(Katelyn Lesse, Anthropic, 13 min)*. How the API's features fit together for people building agents.

<p class="video-extra" markdown>For the API details themselves (§28.2–28.13), [the chapter](../applied/claude-api.md) and Anthropic's documentation are faster than any video.</p>

**29 · Evaluation and production** · [the page](../applied/production.md)

- [How to construct domain-specific LLM evaluation systems](https://www.youtube.com/watch?v=eLXF0VojuSs) *(Hamel Husain and Emil Sedgh, 19 min)*. A real product's path from vibe checks to unit tests, LLM judges and error analysis.
- [Carrying out error analysis](https://www.youtube.com/watch?v=JoAxZsdw_3w) *(Andrew Ng, DeepLearning.AI, 11 min)*. Read your model's mistakes and count them: the habit behind every good evaluation.

</div>

**Checkpoint:** you can design, build and evaluate a retrieval-augmented assistant with tools, and estimate its cost and latency.

</div>

---

## Advanced math (optional) { #advanced-math }

**You don't need anything below for Stages 0–9.** Come here when a video's math went too fast, or when you want to own the math properly. Two levels:

- **A · More 3Blue1Brown**: 26 short visual videos, 6 h 55 min in all. The natural next step, any time after Stage 3.
- **B · University math**: 138 lectures from MIT and Cambridge, about 93 h, in prerequisite order. A real course, best taken one phase at a time, at the moment the table suggests. Each lecture is paired with a lesson of [Math in Depth](../math-in-depth/index.md), the text version.

<p class="video-label" data-group="adv">Advanced videos watched</p>
<div class="progress-meter video-meter" data-group="adv"><div></div></div>

### A · More 3Blue1Brown { #more-3blue1brown }

<div class="video-list" data-group="adv" markdown>

**Linear algebra: the rest of *Essence of linear algebra***

- [Three-dimensional linear transformations (Ch. 5)](https://www.youtube.com/watch?v=rHLEWRxRGiM) *(3Blue1Brown, 5 min)*. Stage 1's picture, one dimension up.
- [The determinant (Ch. 6)](https://www.youtube.com/watch?v=Ip3X9LOh2dk) *(3Blue1Brown, 10 min)*. How much a matrix stretches area or volume.
- [Inverse matrices, column space and null space (Ch. 7)](https://www.youtube.com/watch?v=uQhTuRlWMxw) *(3Blue1Brown, 12 min)*. Undoing a transformation, and rank.
- [Cross products (Ch. 10)](https://www.youtube.com/watch?v=eu6i7WJeinw) *(3Blue1Brown, 9 min)*. Rare in ML; skip it if you like.
- [Cross products in the light of linear transformations (Ch. 11)](https://www.youtube.com/watch?v=BaM7OCEm3G0) *(3Blue1Brown, 13 min)*. Rare in ML; skip it if you like.
- [Cramer's rule, explained geometrically (Ch. 12)](https://www.youtube.com/watch?v=jBsC34PxzoM) *(3Blue1Brown, 12 min)*. Solving equations with determinants; also skippable.
- [Change of basis (Ch. 13)](https://www.youtube.com/watch?v=P2LTAUO1TdA) *(3Blue1Brown, 13 min)*. The same vector in different coordinates.
- [Eigenvectors and eigenvalues (Ch. 14)](https://www.youtube.com/watch?v=PFDu9oVAE-g) *(3Blue1Brown, 17 min)*. The directions a matrix only stretches. The key to PCA and SVD.
- [A quick trick for computing eigenvalues (Ch. 15)](https://www.youtube.com/watch?v=e50Bj7jn9IQ) *(3Blue1Brown, 13 min)*. Eigenvalues of a 2×2 matrix in your head.
- [Abstract vector spaces (Ch. 16)](https://www.youtube.com/watch?v=TgKwz5Ikpc8) *(3Blue1Brown, 17 min)*. Functions are vectors too.

**Calculus: the rest of *Essence of calculus***

- [The essence of calculus (Ch. 1)](https://www.youtube.com/watch?v=WUvTyaaNkzM) *(3Blue1Brown, 17 min)*. The whole subject from one question: the area of a circle.
- [What's so special about Euler's number e? (Ch. 5)](https://www.youtube.com/watch?v=m2MIpDrF7Es) *(3Blue1Brown, 14 min)*. Why $e^x$ is its own derivative.
- [Implicit differentiation, what's going on here? (Ch. 6)](https://www.youtube.com/watch?v=qb40J4N1fa4) *(3Blue1Brown, 16 min)*. Derivatives of curves that aren't functions.
- [Limits, L'Hôpital's rule, and epsilon delta definitions (Ch. 7)](https://www.youtube.com/watch?v=kfF40MiS7zA) *(3Blue1Brown, 18 min)*. What a limit really is.
- [Integration and the fundamental theorem of calculus (Ch. 8)](https://www.youtube.com/watch?v=rfG8ce4nNh0) *(3Blue1Brown, 21 min)*. Areas, and why they undo derivatives.
- [What does area have to do with slope? (Ch. 9)](https://www.youtube.com/watch?v=FnJqaIESC2s) *(3Blue1Brown, 13 min)*. Averages of continuous things.
- [Higher order derivatives (Ch. 10)](https://www.youtube.com/watch?v=BLkz5LGWihw) *(3Blue1Brown, 6 min)*. Curvature, the idea behind the Hessian.
- [Taylor series (Ch. 11)](https://www.youtube.com/watch?v=3d6DsjIBzJ4) *(3Blue1Brown, 22 min)*. Any smooth function as a polynomial, locally.
- [The other way to visualize derivatives (Ch. 12)](https://www.youtube.com/watch?v=CfW845LNObM) *(3Blue1Brown, 14 min)*. Derivatives as stretching the number line.

**Probability and information**

- [Binomial distributions: probabilities of probabilities](https://www.youtube.com/watch?v=8idr1WZ1A7Q) *(3Blue1Brown, 13 min)*. How sure can you be of a 95% rating from 50 reviews?
- [The medical test paradox, and redesigning Bayes' rule](https://www.youtube.com/watch?v=lG4VkPoG3ko) *(3Blue1Brown, 21 min)*. Bayes' rule with odds instead of probabilities.
- [Why π is in the normal distribution](https://www.youtube.com/watch?v=cy8r7WSuT1I) *(3Blue1Brown, 25 min)*. Where the bell curve's constant comes from.
- [But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) *(3Blue1Brown, 23 min)*. Combining two lists or functions by sliding one over the other.
- [Convolutions: why X+Y in probability is a beautiful mess](https://www.youtube.com/watch?v=IaSGqQa5O-M) *(3Blue1Brown, 27 min)*. The distribution of a sum of random variables.
- [A pretty reason why Gaussian + Gaussian = Gaussian](https://www.youtube.com/watch?v=d_qvLDhkg00) *(3Blue1Brown, 13 min)*. The geometry behind the central limit theorem.
- [Solving Wordle using information theory](https://www.youtube.com/watch?v=v68zYyaEmEA) *(3Blue1Brown, 31 min)*. Entropy as expected bits of information, used to play a game.

</div>

### B · University math, lecture by lecture { #university-math }

The phases are in prerequisite order: each needs only the phases in its *Needs* column. Phases 9 and 10 are not needed for machine learning.

| Phase | Needs | Lectures | Time | Best moment |
|---|---|---|---|---|
| [1 · Foundations](#phase-1) | — | 15 | about 4 h | any time; first, if proofs and notation put you off |
| [2 · Calculus](#phase-2) | Phase 1 | 18 | about 15 h | after Stage 2 |
| [3 · Linear algebra](#phase-3) | Phase 1 | 31 | about 25 h | after Stage 4, or alongside Stages 1–4 |
| [4 · Multivariable calculus](#phase-4) | Phases 2 and 3 | 13 | about 11 h | after Stage 5, when backprop has made you curious |
| [5 · Probability](#phase-5) | Phase 2 | 18 | about 13 h | after Stage 3 |
| [6 · Statistics](#phase-6) | Phase 5 | 9 | about 9 h | after Stage 4 |
| [7 · Optimization](#phase-7) | Phases 3 and 4 | 6 | about 5 h | after Stage 5 |
| [8 · Information theory](#phase-8) | Phase 5 | 4 | under 4 h | after Stage 3 |
| [9 · Discrete math and algorithms](#phase-9) | Phase 1 | 13 | about 3 h | any time; not needed for machine learning |
| [10 · Signals and dynamics](#phase-10) | Phases 2 and 3 | 11 | about 4 h | after Phase 3; not needed for machine learning |

#### Phase 1 · Foundations { #phase-1 }

MIT 6.042J (short clips) and 18.01. Needs nothing but school math. Best moment: any time; first, if proofs and notation put you off. Whole course: [6.042J playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ).

<div class="video-list" data-group="adv" markdown>

**Logic and proofs** · [the lesson](../math-in-depth/foundations/logic-and-proofs.md)

- [Intro to proofs](https://www.youtube.com/watch?v=GyFVgJZ0hIs) *(MIT 6.042J, 10 min)*
- [Proof by contradiction](https://www.youtube.com/watch?v=CpW0ZJ7i0oc) *(MIT 6.042J, 8 min)*
- [Propositional logic](https://www.youtube.com/watch?v=0exBzsexUoI) *(MIT 6.042J, 9 min)*
- [Predicate logic](https://www.youtube.com/watch?v=UroprmQHTLc) *(MIT 6.042J, 13 min)*
- [Induction](https://www.youtube.com/watch?v=XnV8GAuAqJM) *(MIT 6.042J, 22 min)*
- [Strong induction](https://www.youtube.com/watch?v=TUueMeRooBk) *(MIT 6.042J, 10 min)*

**Sets, functions and notation** · [the lesson](../math-in-depth/foundations/sets-functions.md)

- [Sets](https://www.youtube.com/watch?v=KZ7jjLTQ9r4) *(MIT 6.042J, 12 min)*
- [Set operations](https://www.youtube.com/watch?v=Mhip1rljvRo) *(MIT 6.042J, 9 min)*
- [Relations](https://www.youtube.com/watch?v=FkfsmwAtDdY) *(MIT 6.042J, 25 min)*
- [Relational mappings](https://www.youtube.com/watch?v=gFD1Lp6zK3w) *(MIT 6.042J, 9 min)*
- [Countable sets](https://www.youtube.com/watch?v=AipSRi3CyLg) *(MIT 6.042J, 10 min)*

**Exponentials, logarithms and trig** · [the lesson](../math-in-depth/foundations/exp-log-trig.md)

- [Lecture 6: exponentials and logs](https://www.youtube.com/watch?v=9v25gg2qJYE) *(MIT 18.01, 48 min)*
- [Lecture 3: derivatives of sin and cos](https://www.youtube.com/watch?v=kCPVBl953eY) *(MIT 18.01, 50 min)*

**Complex numbers** · [the lesson](../math-in-depth/foundations/complex-numbers.md)

- [Complex numbers and Euler's formula](https://www.youtube.com/watch?v=sn3orkHWqUQ) *(MIT 18.03SC, 12 min)*
- [Sinusoidal functions](https://www.youtube.com/watch?v=2IBWxERRjvM) *(MIT 18.03SC, 15 min)*

</div>

#### Phase 2 · Calculus { #phase-2 }

MIT 18.01. Needs Phase 1. Best moment: after Stage 2. Whole course: [18.01 playlist](https://www.youtube.com/playlist?list=PL590CCC2BC5AF3BC1).

<div class="video-list" data-group="adv" markdown>

**Limits and continuity** · [the lesson](../math-in-depth/calculus/limits.md)

- [Lecture 2: limits and continuity](https://www.youtube.com/watch?v=ryLdyDrBfvI) *(MIT 18.01, 53 min)*

**Derivatives** · [the lesson](../math-in-depth/calculus/derivatives.md)

- [Lecture 1: derivatives](https://www.youtube.com/watch?v=7K1sB05pE0A) *(MIT 18.01, 52 min)*
- [Lecture 4: product, quotient and chain rules](https://www.youtube.com/watch?v=4sTKcvYMNxk) *(MIT 18.01, 46 min)*
- [Lecture 5: implicit differentiation](https://www.youtube.com/watch?v=5q_3FDOkVRQ) *(MIT 18.01, 49 min)*

**Using derivatives** · [the lesson](../math-in-depth/calculus/applications.md)

- [Lecture 9: linear approximation](https://www.youtube.com/watch?v=BSAA0akmPEU) *(MIT 18.01, 47 min)*
- [Lecture 10: quadratic approximation](https://www.youtube.com/watch?v=eRCN3daFCmU) *(MIT 18.01, 52 min)*
- [Lecture 12: optimization](https://www.youtube.com/watch?v=YN7k_bXXggY) *(MIT 18.01, 50 min)*
- [Lecture 14: Newton's method, mean value theorem](https://www.youtube.com/watch?v=4Q37iOyBq44) *(MIT 18.01, 50 min)*
- [Lecture 35: L'Hôpital's rule](https://www.youtube.com/watch?v=PNTnmH6jsRI) *(MIT 18.01, 49 min)*

**Integrals** · [the lesson](../math-in-depth/calculus/integrals.md)

- [Lecture 15: antiderivatives, substitution](https://www.youtube.com/watch?v=-MI0b4h3rS0) *(MIT 18.01, 49 min)*
- [Lecture 18: Riemann sums](https://www.youtube.com/watch?v=hjZhPczMkL4) *(MIT 18.01, 47 min)*
- [Lecture 19: the fundamental theorem](https://www.youtube.com/watch?v=1RLctDS2hUQ) *(MIT 18.01, 48 min)*
- [Lecture 20: the second fundamental theorem](https://www.youtube.com/watch?v=Pd2xP5zDsRw) *(MIT 18.01, 50 min)*
- [Lecture 30: integration by parts](https://www.youtube.com/watch?v=aeXp1zC6Hls) *(MIT 18.01, 51 min)*
- [Lecture 36: improper integrals](https://www.youtube.com/watch?v=KhwQKE_tld0) *(MIT 18.01, 49 min)*

**Series and Taylor expansions** · [the lesson](../math-in-depth/calculus/series-taylor.md)

- [Lecture 37: infinite series](https://www.youtube.com/watch?v=MK_0QHbUnIA) *(MIT 18.01, 50 min)*
- [Lecture 38: power and Taylor series](https://www.youtube.com/watch?v=wOHrNt9ScYs) *(MIT 18.01, 48 min)*
- [Lecture 39: Taylor series, continued](https://www.youtube.com/watch?v=--lPz7VFnKI) *(MIT 18.01, 39 min)*

</div>

#### Phase 3 · Linear algebra { #phase-3 }

MIT 18.06 and 18.065 (Gilbert Strang). Needs Phase 1. Best moment: after Stage 4, or alongside Stages 1–4. Whole course: [18.06 playlist](https://www.youtube.com/playlist?list=PLE7DDD91010BC51F8) · [18.065 playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k).

<div class="video-list" data-group="adv" markdown>

**Vectors and the dot product** · [the lesson](../math-in-depth/linear-algebra/vectors.md)

- [L1: the geometry of linear equations](https://www.youtube.com/watch?v=J7DzL2_Na80) *(MIT 18.06, 40 min)*
- [L1: the dot product](https://www.youtube.com/watch?v=PxCxlsl_YwY) *(MIT 18.02, 39 min)*

**Matrices are transformations** · [the lesson](../math-in-depth/linear-algebra/matrices.md)

- [L3: multiplication and inverse matrices](https://www.youtube.com/watch?v=FX4C-JpTFgY) *(MIT 18.06, 47 min)*
- [L30: linear transformations and their matrices](https://www.youtube.com/watch?v=Ts3o2I8_Mxc) *(MIT 18.06, 49 min)*
- [L1: the column space of A](https://www.youtube.com/watch?v=YiqIkSHSmyc) *(MIT 18.065, 52 min)*

**Solving linear systems** · [the lesson](../math-in-depth/linear-algebra/linear-systems.md)

- [L2: elimination with matrices](https://www.youtube.com/watch?v=QVKj3LADCnA) *(MIT 18.06, 48 min)*
- [L4: factorization into A = LU](https://www.youtube.com/watch?v=MsIvs_6vC38) *(MIT 18.06, 48 min)*

**Vector spaces, basis, rank** · [the lesson](../math-in-depth/linear-algebra/vector-spaces.md)

- [L5: transposes, permutations, spaces](https://www.youtube.com/watch?v=JibVXBElKL0) *(MIT 18.06, 48 min)*
- [L6: column space and nullspace](https://www.youtube.com/watch?v=8o5Cmfpeo6g) *(MIT 18.06, 46 min)*
- [L7: solving Ax = 0](https://www.youtube.com/watch?v=VqP2tREMvt0) *(MIT 18.06, 43 min)*
- [L8: solving Ax = b](https://www.youtube.com/watch?v=9Q1q7s1jTzU) *(MIT 18.06, 47 min)*
- [L9: independence, basis and dimension](https://www.youtube.com/watch?v=yjBerM5jWsc) *(MIT 18.06, 50 min)*
- [L10: the four fundamental subspaces](https://www.youtube.com/watch?v=nHlE7EgJFds) *(MIT 18.06, 49 min)*

**Determinants** · [the lesson](../math-in-depth/linear-algebra/determinants.md)

- [L18: properties of determinants](https://www.youtube.com/watch?v=srxexLishgY) *(MIT 18.06, 49 min)*
- [L19: determinant formulas and cofactors](https://www.youtube.com/watch?v=23LLB9mNJvc) *(MIT 18.06, 53 min)*
- [L20: Cramer's rule, inverse matrix and volume](https://www.youtube.com/watch?v=QNpj-gOXW9M) *(MIT 18.06, 51 min)*

**Orthogonality and least squares** · [the lesson](../math-in-depth/linear-algebra/orthogonality.md)

- [L14: orthogonal vectors and subspaces](https://www.youtube.com/watch?v=YzZUIYRCE38) *(MIT 18.06, 50 min)*
- [L15: projections onto subspaces](https://www.youtube.com/watch?v=Y_Ac6KiQ1t0) *(MIT 18.06, 49 min)*
- [L16: projection matrices and least squares](https://www.youtube.com/watch?v=osh80YCg_GM) *(MIT 18.06, 48 min)*
- [L17: orthogonal matrices and Gram–Schmidt](https://www.youtube.com/watch?v=0MtwqhIwdrI) *(MIT 18.06, 49 min)*
- [L9: four ways to solve least squares](https://www.youtube.com/watch?v=ZUU57Q3CFOU) *(MIT 18.065, 50 min)*

**Eigenvalues and eigenvectors** · [the lesson](../math-in-depth/linear-algebra/eigen.md)

- [L21: eigenvalues and eigenvectors](https://www.youtube.com/watch?v=cdZnhQjJu4I) *(MIT 18.06, 51 min)*
- [L22: diagonalization and powers of A](https://www.youtube.com/watch?v=13r9QY6cmjc) *(MIT 18.06, 52 min)*
- [L4: eigenvalues and eigenvectors](https://www.youtube.com/watch?v=k095NdrHxY4) *(MIT 18.065, 49 min)*

**Symmetric matrices and the spectral theorem** · [the lesson](../math-in-depth/linear-algebra/spectral.md)

- [L25: symmetric matrices and positive definiteness](https://www.youtube.com/watch?v=UCc9q_cAhho) *(MIT 18.06, 44 min)*
- [L27: positive definite matrices and minima](https://www.youtube.com/watch?v=vF7eyJ2g3kU) *(MIT 18.06, 51 min)*
- [L5: positive definite and semidefinite matrices](https://www.youtube.com/watch?v=xsP-S7yKaRA) *(MIT 18.065, 45 min)*

**SVD and PCA** · [the lesson](../math-in-depth/linear-algebra/svd.md)

- [L29: singular value decomposition](https://www.youtube.com/watch?v=TX_vooSnhm8) *(MIT 18.06, 40 min)*
- [L6: singular value decomposition](https://www.youtube.com/watch?v=rYz83XPxiZo) *(MIT 18.065, 54 min)*
- [L7: Eckart–Young, the closest rank-k matrix](https://www.youtube.com/watch?v=Y4f7K9XF04k) *(MIT 18.065, 47 min)*
- [L33: left and right inverses, pseudoinverse](https://www.youtube.com/watch?v=Go2aLo7ZOlU) *(MIT 18.06, 42 min)*

</div>

#### Phase 4 · Multivariable calculus { #phase-4 }

MIT 18.02 and 18.065. Needs Phases 2 and 3. Best moment: after Stage 5, when backprop has made you curious. Whole course: [18.02 playlist](https://www.youtube.com/playlist?list=PL4C4C8A7D06566F38).

<div class="video-list" data-group="adv" markdown>

**Partial derivatives and the gradient** · [the lesson](../math-in-depth/multivariable/gradient.md)

- [L8: level curves, partial derivatives, tangent plane](https://www.youtube.com/watch?v=dK3NEf13nPc) *(MIT 18.02, 46 min)*
- [L12: gradient and directional derivative](https://www.youtube.com/watch?v=2XraaWefBd8) *(MIT 18.02, 50 min)*

**Jacobians, the chain rule and backprop** · [the lesson](../math-in-depth/multivariable/chain-rule.md)

- [L11: differentials and the chain rule](https://www.youtube.com/watch?v=7eZVshlT33Q) *(MIT 18.02, 50 min)*
- [L27: backpropagation](https://www.youtube.com/watch?v=lZrIPRnoGQQ) *(MIT 18.065, 53 min)*

**The Hessian and second-order Taylor** · [the lesson](../math-in-depth/multivariable/hessian.md)

- [L9: max-min problems, least squares](https://www.youtube.com/watch?v=UYe98CcxPbs) *(MIT 18.02, 50 min)*
- [L10: the second derivative test](https://www.youtube.com/watch?v=3_goGnJm5sA) *(MIT 18.02, 52 min)*

**Matrix calculus for ML** · [the lesson](../math-in-depth/multivariable/matrix-calculus.md)

- [L15: matrices depending on t, dA/dt](https://www.youtube.com/watch?v=z3SmljnD_nQ) *(MIT 18.065, 51 min)*
- [L16: derivatives of inverse and singular values](https://www.youtube.com/watch?v=AdTvkFsqcDc) *(MIT 18.065, 43 min)*

**Multiple integrals and change of variables** · [the lesson](../math-in-depth/multivariable/integrals.md)

- [L16: double integrals](https://www.youtube.com/watch?v=YP_B0AapU0c) *(MIT 18.02, 48 min)*
- [L17: polar coordinates](https://www.youtube.com/watch?v=60e4hdCi1D4) *(MIT 18.02, 52 min)*
- [L18: change of variables](https://www.youtube.com/watch?v=UZb9hZIAvL4) *(MIT 18.02, 50 min)*

**Lagrange multipliers** · [the lesson](../math-in-depth/multivariable/lagrange.md)

- [L13: Lagrange multipliers](https://www.youtube.com/watch?v=15HVevXRsBA) *(MIT 18.02, 50 min)*
- [L14: non-independent variables](https://www.youtube.com/watch?v=23xbkrpQuAo) *(MIT 18.02, 49 min)*

</div>

#### Phase 5 · Probability { #phase-5 }

MIT 6.041 (John Tsitsiklis). Needs Phase 2. Best moment: after Stage 3. Whole course: [6.041 playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP61MdtwGTqZA0MreSaDybji8).

<div class="video-list" data-group="adv" markdown>

**Counting** · [the lesson](../math-in-depth/probability/counting.md)

- [L4: counting](https://www.youtube.com/watch?v=6oV3pKLgW2I) *(MIT 6.041, 52 min)*
- [Sum and product rules](https://www.youtube.com/watch?v=yTrtVwKZkwU) *(MIT 6.042J, 7 min)*
- [The binomial theorem](https://www.youtube.com/watch?v=jwjDj4GoSV0) *(MIT 6.042J, 6 min)*
- [Inclusion–exclusion](https://www.youtube.com/watch?v=nwpzBE9IwJQ) *(MIT 6.042J, 7 min)*

**Probability, conditioning and Bayes** · [the lesson](../math-in-depth/probability/foundations.md)

- [L1: probability models and axioms](https://www.youtube.com/watch?v=j9WZyLZCBzs) *(MIT 6.041, 51 min)*
- [L2: conditioning and Bayes' rule](https://www.youtube.com/watch?v=TluTv5V0RmE) *(MIT 6.041, 51 min)*
- [L3: independence](https://www.youtube.com/watch?v=19Ql_Q3l0GA) *(MIT 6.041, 46 min)*

**Random variables and expectation** · [the lesson](../math-in-depth/probability/random-variables.md)

- [L5: discrete random variables](https://www.youtube.com/watch?v=3MOahpLxj6A) *(MIT 6.041, 51 min)*
- [L6: expectation and variance](https://www.youtube.com/watch?v=-qCEoqpwjf4) *(MIT 6.041, 51 min)*

**The distribution zoo** · [the lesson](../math-in-depth/probability/distributions.md)

- [L8: continuous random variables](https://www.youtube.com/watch?v=mHfn_7ym6to) *(MIT 6.041, 50 min)*
- [L13: the Bernoulli process](https://www.youtube.com/watch?v=gMTiAeE0NCw) *(MIT 6.041, 51 min)*
- [L14: the Poisson process](https://www.youtube.com/watch?v=jsqSScywvMc) *(MIT 6.041, 53 min)*

**Several random variables** · [the lesson](../math-in-depth/probability/joint.md)

- [L7: joint distributions](https://www.youtube.com/watch?v=EObHWIEKGjA) *(MIT 6.041, 51 min)*
- [L9: multiple continuous random variables](https://www.youtube.com/watch?v=CadZXGNauY0) *(MIT 6.041, 51 min)*
- [L11: derived distributions and covariance](https://www.youtube.com/watch?v=l4NoMKEHQwM) *(MIT 6.041, 52 min)*
- [L12: iterated expectations](https://www.youtube.com/watch?v=P7a4bjE6Crk) *(MIT 6.041, 48 min)*

**Inequalities and limit theorems** · [the lesson](../math-in-depth/probability/limit-theorems.md)

- [L19: the law of large numbers](https://www.youtube.com/watch?v=3eiio3Tw7UQ) *(MIT 6.041, 50 min)*
- [L20: the central limit theorem](https://www.youtube.com/watch?v=Tx7zzD4aeiA) *(MIT 6.041, 51 min)*

</div>

#### Phase 6 · Statistics { #phase-6 }

MIT 6.041 and 18.650. Needs Phase 5. Best moment: after Stage 4. Whole course: [18.650 playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60uVBMaoNERc6knT_MgPKS0).

<div class="video-list" data-group="adv" markdown>

**Estimation, MLE and MAP** · [the lesson](../math-in-depth/statistics/estimation.md)

- [L21: Bayesian inference](https://www.youtube.com/watch?v=1jDBM9UM9xk) *(MIT 6.041, 49 min)*
- [L22: Bayesian inference II](https://www.youtube.com/watch?v=XtNXQJkgkhI) *(MIT 6.041, 52 min)*
- [Maximum likelihood estimation](https://www.youtube.com/watch?v=rLlZpnT02ZU) *(MIT 18.650, 1 h 18 min)*
- [Maximum likelihood estimation, continued](https://www.youtube.com/watch?v=0Va2dOLqUfM) *(MIT 18.650, 1 h 17 min)*

**Bias, variance and generalization** · [the lesson](../math-in-depth/statistics/bias-variance.md)

- [L23: classical inference](https://www.youtube.com/watch?v=4UJc0S8APm4) *(MIT 6.041, 50 min)*
- [Regression](https://www.youtube.com/watch?v=yP1S37BiEsQ) *(MIT 18.650, 1 h 16 min)*

**Confidence intervals and tests** · [the lesson](../math-in-depth/statistics/inference.md)

- [L24: classical inference II](https://www.youtube.com/watch?v=tBUHRpFZy0s) *(MIT 6.041, 52 min)*
- [L25: classical inference III](https://www.youtube.com/watch?v=rYefUsYuEp0) *(MIT 6.041, 52 min)*
- [Hypothesis testing](https://www.youtube.com/watch?v=phbw9r1iUDI) *(MIT 18.650, 1 h 19 min)*

</div>

#### Phase 7 · Optimization { #phase-7 }

MIT 18.065. Needs Phases 3 and 4. Best moment: after Stage 5. Whole course: [18.065 playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k).

<div class="video-list" data-group="adv" markdown>

**Convexity and Jensen** · [the lesson](../math-in-depth/optimization/convexity.md)

- [L21: minimizing a function step by step](https://www.youtube.com/watch?v=nvXRJIBOREc) *(MIT 18.065, 54 min)*

**Gradient descent and friends** · [the lesson](../math-in-depth/optimization/gradient-descent.md)

- [L22: gradient descent, downhill to a minimum](https://www.youtube.com/watch?v=AeRwohPuUHQ) *(MIT 18.065, 53 min)*
- [L23: accelerating gradient descent with momentum](https://www.youtube.com/watch?v=wrEcHhoJxjM) *(MIT 18.065, 49 min)*
- [L25: stochastic gradient descent](https://www.youtube.com/watch?v=k3AiUhwHQ28) *(MIT 18.065, 53 min)*

**Constraints, KKT and duality** · [the lesson](../math-in-depth/optimization/constrained.md)

- [L11: minimizing ‖x‖ subject to Ax = b](https://www.youtube.com/watch?v=MuEW9pG9oxE) *(MIT 18.065, 50 min)*
- [L24: linear programming and two-person games](https://www.youtube.com/watch?v=feb9j65Iz4w) *(MIT 18.065, 54 min)*

</div>

#### Phase 8 · Information theory { #phase-8 }

David MacKay's Cambridge lectures. Needs Phase 5. Best moment: after Stage 3.

<div class="video-list" data-group="adv" markdown>

**Entropy · Cross-entropy, KL and mutual information · Compression and coding** · [the lessons](../math-in-depth/information-theory/index.md)

- [Lectures 1–4: entropy, then data compression](https://www.inference.org.uk/itprnn_lectures/) *(David MacKay, Cambridge, 2012; under an hour each)*. Lecture 1 introduces information theory; 2–4 are entropy and data compression. Chapters 1–2 and 4–6 of his free book go with them.

</div>

#### Phase 9 · Discrete math and algorithms { #phase-9 }

MIT 6.042J (short clips) and 18.06. Needs Phase 1. Best moment: any time; not needed for machine learning. Whole course: [6.042J playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP60UlabZBeeqOuoLuj_KNphQ).

<div class="video-list" data-group="adv" markdown>

**Asymptotics and Big-O** · [the lesson](../math-in-depth/discrete/asymptotics.md)

- [Arithmetic sums](https://www.youtube.com/watch?v=v6axtBS6IF8) *(MIT 6.042J, 4 min)*
- [The integral method](https://www.youtube.com/watch?v=EegG5TPL29c) *(MIT 6.042J, 10 min)*
- [Asymptotic notation](https://www.youtube.com/watch?v=CWkh5kb4TGc) *(MIT 6.042J, 8 min)*
- [Asymptotic properties](https://www.youtube.com/watch?v=HeyEK0TWiBw) *(MIT 6.042J, 10 min)*

**Graphs** · [the lesson](../math-in-depth/discrete/graphs.md)

- [Digraphs: walks and paths](https://www.youtube.com/watch?v=MX-mBxt6huU) *(MIT 6.042J, 4 min)*
- [DAGs](https://www.youtube.com/watch?v=Sdw8_0RDZuw) *(MIT 6.042J, 11 min)*
- [Degree](https://www.youtube.com/watch?v=TIpnudrzvgg) *(MIT 6.042J, 11 min)*
- [Trees](https://www.youtube.com/watch?v=ZEsk64C0fJg) *(MIT 6.042J, 8 min)*
- [L12: graphs, networks, incidence matrices](https://www.youtube.com/watch?v=6-wh6yvk6uc) *(MIT 18.06, 48 min)*

**Number theory for computing** · [the lesson](../math-in-depth/discrete/number-theory.md)

- [The Euclidean algorithm](https://www.youtube.com/watch?v=dW0f62lcCLE) *(MIT 6.042J, 10 min)*
- [Congruence mod n](https://www.youtube.com/watch?v=KvtLWgCTwn4) *(MIT 6.042J, 13 min)*
- [Euler's function](https://www.youtube.com/watch?v=TeRYL7kkhqs) *(MIT 6.042J, 6 min)*
- [RSA public-key encryption](https://www.youtube.com/watch?v=ZUZ8VbX1YNQ) *(MIT 6.042J, 22 min)*

</div>

#### Phase 10 · Signals and dynamics { #phase-10 }

MIT 18.03SC, 18.06 and 18.065. Needs Phases 2 and 3. Best moment: after Phase 3; not needed for machine learning. Whole course: [18.03SC playlist](https://www.youtube.com/playlist?list=PL64BDFBDA2AF24F7E).

<div class="video-list" data-group="adv" markdown>

**Differential equations** · [the lesson](../math-in-depth/further/differential-equations.md)

- [Separable equations](https://www.youtube.com/watch?v=76WdBlGpxVw) *(MIT 18.03SC, 7 min)*
- [Euler's method](https://www.youtube.com/watch?v=X5-ucBtneVM) *(MIT 18.03SC, 10 min)*
- [Damped harmonic oscillators](https://www.youtube.com/watch?v=2-5oq-igwtU) *(MIT 18.03SC, 10 min)*
- [Linear systems: matrix methods](https://www.youtube.com/watch?v=YUjdyKhWt6E) *(MIT 18.03SC, 8 min)*
- [Phase portraits](https://www.youtube.com/watch?v=zmzyW1rP-hk) *(MIT 18.03SC, 12 min)*
- [L23: differential equations and exp(At)](https://www.youtube.com/watch?v=IZqwi0wJovM) *(MIT 18.06, 51 min)*

**Fourier series and transforms** · [the lesson](../math-in-depth/further/fourier.md)

- [But what is the Fourier transform? A visual introduction](https://www.youtube.com/watch?v=spUNpyF58BY) *(3Blue1Brown, 20 min)*
- [Computing Fourier series](https://www.youtube.com/watch?v=jzzpxqVohhI) *(MIT 18.03SC, 15 min)*
- [Convolution and Green's formula](https://www.youtube.com/watch?v=IGk-7EKR35A) *(MIT 18.03SC, 10 min)*
- [L26: complex matrices, the fast Fourier transform](https://www.youtube.com/watch?v=M0Sa8fLOajA) *(MIT 18.06, 48 min)*
- [L31: eigenvectors of circulant matrices, the Fourier matrix](https://www.youtube.com/watch?v=1pFv7e9xtHo) *(MIT 18.065, 53 min)*

</div>

## Where the videos stop

Some things no video on this list teaches as well as the pages do: the step-by-step derivations, the exercises, and a few topics named in each stage (“Not in these videos”). When a checkpoint feels shaky, open the page named next to that topic and do its *Check yourself* questions. For more courses, books and videos, see [Resources](../appendix/resources.md).
