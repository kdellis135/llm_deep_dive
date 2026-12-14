---
seo_title: "Overfitting, Regularization & Validation: Bias–Variance, Cross-Validation"
description: "Generalization step by step: under- and overfitting, the bias–variance trade-off, train/validation/test splits, k-fold cross-validation, L2 and L1 regularization, early stopping, double descent."
level: core
time: "60 min"
---

# ML4. Overfitting, Regularization & Validation

!!! abstract "In this lesson"
    **You'll learn**

    - recognize underfitting and overfitting from a pair of numbers: training error and validation error
    - explain the bias–variance trade-off with a picture, and say what reduces each part
    - split data into training, validation and test sets, and avoid the classic leaks
    - estimate performance with k-fold cross-validation when data is scarce
    - tame a flexible model with L2 (weight decay), L1, or early stopping
    - say honestly what "double descent" changes, and what it doesn't

    **Why it matters:** a model is only useful on data it hasn't seen. Every LLM training run tracks a validation loss, every modern LLM optimizer applies weight decay, and fine-tuning on a small dataset overfits within a few epochs if you let it.

!!! prereq "Before you start"
    - [ML2](linear-regression.md): mean squared error, gradient descent, polynomial features ([ML2.6](linear-regression.md#ml26-polynomial-features-curves-from-a-linear-model)).
    - [ML3](classification.md): classification and the cross-entropy loss.
    - Helpful: [M7](../essentials/statistics.md) for mean and variance.

<div class="fig" data-fig="ml4-complexity"></div>

!!! watch "Watch (6 min)"
    StatQuest (Josh Starmer), *Machine Learning Fundamentals: Bias and Variance*: the trade-off in one short, clear picture.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/EuBBz3bI-aA" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [Machine Learning Fundamentals: Cross Validation](https://www.youtube.com/watch?v=fSytzGwwBVw) (6 min): ML4.4.
    - StatQuest, [Regularization Part 1: Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30) (20 min) and [Part 2: Lasso (L1) Regression](https://www.youtube.com/watch?v=NGf0voTMlcs): ML4.5.
    - MLU-Explain, [The Bias–Variance Tradeoff](https://mlu-explain.github.io/bias-variance/) and [Double Descent](https://mlu-explain.github.io/double-descent/): interactive explainers.

---

## ML4.1 The real goal: new data

**A model is judged on data it has never seen. The training loss only tells you how well it fits the past.**

The figure above fits polynomials of different degrees ([ML2.6](linear-regression.md#ml26-polynomial-features-curves-from-a-linear-model)) to 12 noisy training points from the curve $y = \sin(2\pi x)$, and scores each fit on 50 separate **validation** points the model never trains on.

| Degree | Parameters | Training error | Validation error | Verdict |
|---|---|---|---|---|
| 0 (a constant) | 1 | 0.504 | 0.554 | underfits |
| 1 (a line) | 2 | 0.237 | 0.270 | underfits |
| 3 | 4 | 0.045 | **0.099** | good |
| 5 | 6 | 0.029 | 0.105 | good |
| 7 | 8 | 0.019 | 0.145 | starts to overfit |
| 9 | 10 | 0.014 | 0.363 | overfits |
| 11 | 12 | 0.0000 | 7.849 | memorizes |

Read the table column by column:

- **Training error only goes down** as the model gets more flexible. At degree 11 there are as many parameters as points, so the curve passes through every one: training error 0.
- **Validation error goes down, then up.** It is lowest around degree 3. Degree 11 is 80 times worse than degree 3 on new data.
- Even the true curve $\sin(2\pi x)$ scores 0.100 on these validation points. That part is pure noise, which no model can predict. Degree 3 is already at that floor.

!!! definition "Definition ML4.1 (Underfitting, overfitting, generalization)"
    - **Generalization:** how well a model performs on new data from the same source.
    - **Underfitting:** the model is too simple to capture the pattern. Training error *and* validation error are high.
    - **Overfitting:** the model fits the noise of its particular training set. Training error is low but validation error is much higher.
    - The difference, validation error minus training error, is the **generalization gap**.

| Training error | Validation error | Diagnosis | Try |
|---|---|---|---|
| high | high | underfitting | a more flexible model, better features, train longer |
| low | high | overfitting | more data, a simpler model, regularization (ML4.5), early stopping (ML4.6) |
| low | low (close to training) | good fit | ship it, after one test (ML4.3) |

!!! question "Check yourself"
    1. A model has training error 0.02 and validation error 0.40. Under- or overfitting?
    2. Why can't you detect overfitting by looking at the training error alone?

??? success "Answers"
    1. Overfitting: a large gap between a low training error and a high validation error.
    2. Training error keeps falling as a model gets more flexible, whether it's learning the pattern or memorizing noise. Only data the model didn't train on tells the two apart.

---

## ML4.2 The bias–variance trade-off

**A model's error on new data comes from three places: systematic misses (bias), sensitivity to the particular training set (variance), and noise nobody can predict.**

Imagine collecting 20 different training sets of 12 points from the same curve and refitting the model on each. The figure does exactly that.

<div class="fig" data-fig="ml4-bias-variance"></div>

- **Bias:** how far the *average* fit (thick orange) is from the true curve. A straight line misses the wave in the same way every time, however lucky the sample.
- **Variance:** how much the 20 fits disagree with each other (the spread of the thin lines). A degree-9 polynomial follows each sample's noise, so every training set gives a different wiggle.
- **Noise:** the scatter of the data around the true curve ($\sigma^2 = 0.25^2 = 0.0625$ here). No model can remove it.

For squared error, these three add up exactly:

$$
\underbrace{\E\big[(\hat y - y)^2\big]}_{\text{expected error on new data}} = \underbrace{\text{bias}^2}_{\text{systematic miss}} + \underbrace{\text{variance}}_{\text{sensitivity to the sample}} + \underbrace{\sigma^2}_{\text{noise}} ,
$$

where $\E$ is the average over many training sets and many new points.

| Degree | bias² | variance | bias² + variance + noise |
|---|---|---|---|
| 0 | 0.510 | 0.005 | 0.578 |
| 1 | 0.184 | 0.009 | 0.255 |
| 3 | 0.004 | 0.015 | **0.081** |
| 5 | 0.001 | 0.029 | 0.092 |
| 7 | 0.003 | 0.068 | 0.133 |
| 9 | 0.002 | 0.158 | 0.222 |

Simple models have high bias and low variance; flexible ones the reverse. The total is smallest in between, at degree 3. (The numbers come from 20 random training sets, so they wobble a little: the bias² of degrees 5–9 is essentially zero.)

??? proof "Where the decomposition comes from (optional)"
    Fix one input $x$. Write the true value as $f(x)$, the observed label as $y = f(x) + \varepsilon$ with noise $\varepsilon$ of mean 0 and variance $\sigma^2$, and the model's prediction as $\hat y$, which depends on the random training set. Let $\bar y = \E[\hat y]$ be the average prediction.

    **Step 1 · Split the error.** $\hat y - y = (\hat y - \bar y) + (\bar y - f(x)) - \varepsilon$.

    **Step 2 · Square and average.** The three pieces are uncorrelated: $\varepsilon$ is fresh noise, independent of the training set, and $\E[\hat y - \bar y] = 0$ by definition of $\bar y$. So every cross term averages to zero, and

    $$
    \E[(\hat y - y)^2] = \E[(\hat y - \bar y)^2] + (\bar y - f(x))^2 + \E[\varepsilon^2] = \text{variance} + \text{bias}^2 + \sigma^2 .
    $$

    **Step 3 · Average over $x$** to get the numbers in the table. $\blacksquare$

    Full treatment: [Math in Depth: Bias, variance and generalization](../math-in-depth/statistics/bias-variance.md#2-the-decomposition).

What moves each term:

| Change | bias | variance |
|---|---|---|
| more flexible model (higher degree, more parameters) | ↓ | ↑ |
| **more training data** | — | ↓ |
| regularization (ML4.5) | ↑ a little | ↓ |

!!! intuition "The picture to keep in mind"
    Bias is a rifle whose sights are off: the shots cluster, but in the wrong place. Variance is a shaky hand: the shots are centered on the target but scattered. The best model balances a slightly imperfect aim against a steady hand.

!!! question "Check yourself"
    1. You double the training data. Which term shrinks?
    2. A model's 20 fits all look almost the same, and all miss the curve's peaks. High bias or high variance?

??? success "Answers"
    1. Variance: with more points, each sample's noise matters less, so the fits agree more. Bias stays the same (a line is still a line).
    2. High bias, low variance.

---

## ML4.3 Train, validation and test sets

**Fit parameters on the training set, choose settings on the validation set, and report performance once on the test set.**

Every decision you make by looking at a score bends the model toward that data. So each job gets its own slice:

| Split | Used for | Typical share | Touched |
|---|---|---|---|
| **training** | fitting the parameters (gradient descent) | 60–80% | every step |
| **validation** (dev) | choosing hyperparameters: degree, $\lambda$, learning rate, when to stop | 10–20% | many times |
| **test** | a final, unbiased estimate of performance on new data | 10–20% | **once**, at the end |

With millions of examples, a few percent is plenty for validation and test: what matters is that they're large enough for the score to be precise ([ML5](evaluation.md)).

```python
import numpy as np

rng = np.random.default_rng(0)
n = 1000
idx = rng.permutation(n)                 # shuffle the example indices once
train, val, test = idx[:700], idx[700:850], idx[850:]
print(len(train), len(val), len(test))   # 700 150 150
```

Shuffle before splitting, so each slice looks like the whole dataset. (Exception: for time series, split by time, so the model never trains on the future.)

!!! warning "Common mistake: data leakage"
    Information from the validation or test data sneaking into training. Classic ways:

    - **Duplicates:** the same example (or a near copy) in both training and test.
    - **Preprocessing on everything:** computing the standardization mean and standard deviation ([ML2.5](linear-regression.md#ml25-feature-scaling)) on all the data instead of the training slice.
    - **The future:** training on data from after the period you test on.
    - **Test-set tuning:** checking the test score after every change. After a while you have selected the model that got lucky on the test set.

    Each one makes the reported score too optimistic, sometimes wildly so.

!!! llm "Where this shows up in LLMs"
    - Pretraining runs track the loss on a held-out **validation set** of text, and that curve is how teams compare runs ([§8.5](../nn/training.md#85-generalization-and-regularization)).
    - **Benchmark contamination** is test-set leakage at internet scale: if benchmark questions and answers appear in the pretraining data, the model can score well by memory. It's why careful evaluations use fresh, private or held-out test sets ([§29.5](../applied/production.md#295-public-benchmarks-and-arenas)).

!!! question "Check yourself"
    1. You try 50 learning rates and pick the one with the best **test** score. What's wrong?
    2. Why compute the standardization statistics on the training set only?

??? success "Answers"
    1. The test set has become a validation set: the chosen learning rate is partly the luckiest one for those test examples, so the test score overestimates performance on new data. Use a validation set for the search, then test once.
    2. Real future inputs arrive one at a time; their mean is unknown when you train. Using all the data lets information about the validation and test sets into training.

---

## ML4.4 Cross-validation

**When data is scarce, rotate: let every part of the data take a turn as the validation set, and average.**

With 30 examples, holding out 20% leaves a validation set of 6 points: its score depends heavily on *which* 6. **$k$-fold cross-validation** uses all of the data for validation, once each:

1. Shuffle the data and cut it into $k$ equal **folds** (here $k = 5$, 6 points each).
2. For each fold: train on the other $k - 1$ folds, compute the error on this fold.
3. The **cross-validation score** is the average of the $k$ errors.

<div class="fig" data-fig="ml4-kfold"></div>

```python
import numpy as np

x = np.array([0.001, 0.03, 0.086, 0.094, 0.114, 0.16, 0.237, 0.284, 0.293, 0.298, 0.314, 0.391, 0.431, 0.433, 0.471,
              0.479, 0.517, 0.582, 0.585, 0.587, 0.649, 0.696, 0.707, 0.735, 0.738, 0.773, 0.801, 0.892, 0.956, 0.973])
y = np.array([-0.22, 0.11, 0.74, 0.7, 0.68, 1.01, 0.29, 1.23, 0.72, 0.54, 0.99, 0.81, 0.31, 0.14, 0.19,
              0.12, 0.24, -0.31, -0.46, -0.24, -0.86, -1.17, -0.82, -0.85, -1.05, -1.19, -0.89, -1.25, -0.1, -0.05])
fold = np.array([2, 3, 4, 3, 0, 2, 2, 1, 4, 1, 2, 2, 0, 3, 2, 3, 3, 4, 3, 0, 0, 4, 1, 0, 4, 0, 1, 1, 4, 1])

def cv_score(degree, k=5):
    errors = []
    for f in range(k):
        train, val = fold != f, fold == f                 # boolean masks
        coef = np.polyfit(x[train], y[train], degree)     # fit on 4 folds
        pred = np.polyval(coef, x[val])                   # predict the 5th
        errors.append(np.mean((pred - y[val]) ** 2))
    return np.mean(errors), np.std(errors)

for d in (1, 3, 5, 9):
    m, s = cv_score(d)
    print(f"degree {d}: CV error {m:.4f}  (fold std {s:.4f})")

# degree 1: CV error 0.2761  (fold std 0.1019)
# degree 3: CV error 0.0580  (fold std 0.0323)
# degree 5: CV error 0.0550  (fold std 0.0361)
# degree 9: CV error 0.5052  (fold std 0.8649)
```

!!! example "Worked example: choosing a degree"
    Degree 5 has the lowest CV score (0.0550), but degree 3 (0.0580) is barely worse, and the folds disagree by about 0.03. The difference is noise.

    A common rule, the **one-standard-error rule** (ISLR §6.1): compute the standard error of the best score, $0.0361/\sqrt5 = 0.016$, and pick the **simplest** model within that distance of the best, here within $0.055 + 0.016 = 0.071$. Degree 3 qualifies (0.058), so choose degree 3: same accuracy, fewer parameters, less variance.

The price of cross-validation is $k$ trainings instead of one. Typical choices are $k = 5$ or $10$. In deep learning, where one training run can cost days, people almost always use a single validation split instead.

!!! question "Check yourself"
    1. With 100 examples and 10-fold cross-validation, how many examples does each model train on? How many models are trained?
    2. Why does the degree-9 CV score have such a large spread (0.86)?

??? success "Answers"
    1. 90 examples each; 10 models.
    2. In one round the held-out fold contains the last point, $x = 0.973$, beyond all the training points of that round. A degree-9 polynomial shoots off outside its training range, so that one fold's error is 2.23 while the others are below 0.17.

---

## ML4.5 Regularization

**Add a penalty on large weights to the loss. The model then needs a good reason (lots of data agreeing) to use a big weight.**

Look at the weights of the overfit degree-9 model from ML4.1:

$$
\mathbf{w} = (0.00,\ -3.66,\ -3.06,\ 3.79,\ 20.01,\ 34.31,\ -44.19,\ -92.92,\ 30.23,\ 63.12) .
$$

Huge weights of opposite signs nearly cancel at the training points and swing wildly between them. Penalizing large weights discourages exactly that.

!!! definition "Definition ML4.2 (L2 regularization)"
    $$
    \mathcal{L}_\text{reg}(\mathbf{w}) = \underbrace{\frac1n\sum_{i=1}^{n}\big(\hat y^{(i)} - y^{(i)}\big)^2}_{\text{fit the data}} + \underbrace{\lambda\sum_{j=1}^{d} w_j^2}_{\text{keep weights small}} ,
    $$

    where $\lambda \ge 0$ (Greek "lambda") is a hyperparameter that sets the strength of the penalty. The bias $w_0$ is not penalized: shifting the whole curve up or down isn't a sign of overfitting. Also called **ridge regression**, or **weight decay** in deep learning.

<div class="fig" data-fig="ml4-regularization"></div>

| $\lambda$ | 0 | $10^{-5}$ | $10^{-4}$ | $10^{-3.25}$ | $10^{-2}$ | $10^{-1}$ | 1 |
|---|---|---|---|---|---|---|---|
| $\sum_j w_j^2$ | 17,100 | 392 | 49.0 | 19.4 | 4.66 | 0.78 | 0.05 |
| training error | 0.014 | 0.019 | 0.029 | 0.035 | 0.071 | 0.197 | 0.379 |
| validation error | 0.363 | 0.132 | 0.099 | **0.095** | 0.118 | 0.242 | 0.429 |

- $\lambda = 0$: the overfit curve.
- Small $\lambda$ ($10^{-4}$ to $10^{-3}$): the sum of squared weights drops from 17,100 to under 50, the wiggles vanish, and validation error drops from 0.363 to 0.095, as good as the best degree-3 model. The model kept its 10 parameters; it just can't use them wildly.
- Large $\lambda$: the penalty wins, the curve flattens toward a constant, and the model underfits.

Like the degree in ML4.1, $\lambda$ is chosen on validation data (or by cross-validation), never on the test set.

```python
import numpy as np

x = np.array([0.028, 0.123, 0.186, 0.293, 0.37, 0.433, 0.518, 0.654, 0.72, 0.789, 0.883, 0.945])
y = np.array([0.02, 0.43, 0.62, 0.75, 0.88, 0.41, -0.23, -0.88, -1.34, -0.66, -0.97, -0.33])
A = np.vander(2 * x - 1, 10, increasing=True)     # features 1, u, u², …, u⁹  (12 × 10)
n = len(x)

def ridge(lam):
    P = np.eye(10); P[0, 0] = 0                    # don't penalize the bias w0
    # minimize  mean((A w − y)²) + lam·Σ_{j≥1} w_j²  →  (AᵀA + n·lam·P) w = Aᵀy
    return np.linalg.solve(A.T @ A + n * lam * P, A.T @ y)

for lam in (0, 1e-4, 1e-2):
    w = ridge(lam)
    print(f"lam {lam:g}: largest |w| = {np.abs(w).max():6.2f}, train MSE = {np.mean((A @ w - y) ** 2):.4f}")

# lam 0: largest |w| =  92.92, train MSE = 0.0140
# lam 0.0001: largest |w| =   5.49, train MSE = 0.0287
# lam 0.01: largest |w| =   1.77, train MSE = 0.0712
```

### Why it's called weight decay

The gradient of the penalty $\lambda w_j^2$ is $2\lambda w_j$. So one gradient-descent step on $\mathcal{L}_\text{reg}$ is

$$
w_j \leftarrow w_j - \eta\Big(\frac{\partial\,\text{MSE}}{\partial w_j} + 2\lambda w_j\Big) = \underbrace{(1 - 2\eta\lambda)}_{\text{shrink}}\,w_j - \eta\,\frac{\partial\,\text{MSE}}{\partial w_j} .
$$

Every step first multiplies each weight by a number slightly below 1, then takes the usual step. With $\eta = 0.1$ and $\lambda = 0.01$, the factor is $0.998$: unless the data keep pushing a weight up, it **decays** toward zero.

### L1: a penalty that zeroes weights

Replace the squares by absolute values:

$$
\mathcal{L}_\text{L1}(\mathbf{w}) = \text{MSE} + \lambda\sum_{j=1}^{d}\lvert w_j\rvert .
$$

This is the **lasso**. Its push toward zero has the same size, $\lambda$, however small the weight already is, so small weights get pushed all the way to exactly 0. L2's push, $2\lambda w_j$, fades as $w_j$ shrinks, so its weights get small but rarely zero.

!!! example "Worked example: L1 picks the features"
    Switch the figure to L1 at $\lambda = 10^{-2}$. Of the nine weights, six are exactly zero:

    $$
    \mathbf{w} = (-0.08,\ -2.41,\ -0.06,\ 2.60,\ 0,\ 0,\ 0,\ 0,\ 0,\ 0) .
    $$

    The lasso discovered that a cubic in $u$ is enough, and switched off $u^4$ to $u^9$. Validation error: 0.101.

| | L2 (ridge, weight decay) | L1 (lasso) |
|---|---|---|
| penalty | $\lambda\sum_j w_j^2$ | $\lambda\sum_j\lvert w_j\rvert$ |
| effect on weights | all shrink smoothly | many become exactly 0 |
| good for | general-purpose smoothing; the default | selecting a few features out of many |

!!! llm "Where this shows up in LLMs"
    - LLMs are trained with **AdamW**, Adam plus decoupled weight decay ([§5.6](../math/optimization.md#adamw-decoupled-weight-decay)). GPT-3 used a weight decay of 0.1 ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)), and so did Llama 2 ([Touvron et al., 2023](https://arxiv.org/abs/2307.09288)). Biases and normalization gains are usually excluded, just as we excluded $w_0$.
    - **Dropout**, which randomly zeroes activations during training, is another regularizer for neural networks ([§8.5](../nn/training.md#85-generalization-and-regularization)). Large pretraining runs usually switch it off: with each token seen about once, overfitting isn't the problem.
    - The ML3 warning applies too: logistic regression on separable data needs regularization to keep its weights finite ([ML3.5](classification.md#ml35-training-logistic-regression)).

!!! question "Check yourself"
    1. What happens to the regularized loss when $\lambda = 0$? When $\lambda$ is enormous?
    2. With $\eta = 0.01$ and $\lambda = 0.05$, by what factor does weight decay shrink each weight per step?
    3. You have 1,000 candidate features and suspect only 20 matter. L1 or L2?

??? success "Answers"
    1. $\lambda = 0$: ordinary least squares, free to overfit. Enormous $\lambda$: all penalized weights are forced to 0, leaving only the bias, a constant prediction (underfitting).
    2. $1 - 2\cdot 0.01\cdot 0.05 = 0.999$.
    3. L1: it tends to set the weights of irrelevant features to exactly zero.

---

## ML4.6 Early stopping

**Gradient descent fits the broad shape first and the noise last. Stop when the validation error stops improving.**

Train the degree-9 model by plain gradient descent (no penalty), starting from all-zero weights, and record both errors:

| Steps | 10 | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---|---|---|---|---|---|
| training error | 0.191 | 0.064 | 0.036 | 0.029 | 0.018 | 0.016 |
| validation error | 0.237 | 0.113 | **0.095** | 0.099 | 0.148 | 0.197 |

The training error falls forever. The validation error bottoms out around 1,000 steps at 0.095, the same as the best L2 penalty, then climbs as the model starts fitting the noise.

**Early stopping** turns this into a rule:

1. Every so often (each **epoch**, i.e. each full pass over the training data, or every few hundred steps), compute the validation loss.
2. Save a copy of the weights whenever it is the best so far (a **checkpoint**).
3. Stop when it hasn't improved for a while (the **patience**), and keep the best checkpoint.

Stopping early limits how far the weights can travel from their small starting values, which is why it behaves much like an L2 penalty (for a quadratic loss the two are approximately equivalent; Goodfellow et al., [*Deep Learning*, §7.8](https://www.deeplearningbook.org/contents/regularization.html)).

!!! llm "Where this shows up in LLMs"
    Fine-tuning an LLM on a few thousand examples overfits fast, so recipes run only 1–3 epochs, watch the validation loss, and keep the best checkpoint ([§23.7](../frontier/fine-tuning.md#237-hyperparameters-that-work)). In pretraining, the data is so large that most of it is seen only once, and the training loss itself tracks the validation loss closely ([§8.5](../nn/training.md#85-generalization-and-regularization)).

!!! question "Check yourself"
    1. After how many steps would early stopping with the table above keep the weights?
    2. Why does early stopping need a validation set?

??? success "Answers"
    1. Around 1,000 steps, where the validation error is lowest (0.095).
    2. The training error keeps falling, so it can never say when to stop. Only held-out data shows when extra training starts hurting.

---

## ML4.7 Double descent { .optional }

**Past the point where a model can fit its training data exactly, test error can fall again as the model keeps growing.**

The classical picture of ML4.1–ML4.2 is a U: test error falls, then rises as the model gets more flexible. Deep networks seemed to break it: they have far more parameters than training examples, can fit their training data perfectly (even random labels), and still generalize well.

Belkin et al. ([2019](https://arxiv.org/abs/1812.11118)) showed that both pictures are part of one curve. As the number of parameters $p$ grows past the number of training points $n$ (the **interpolation threshold**), the test error often rises to a peak at $p \approx n$ and then **descends a second time**. Nakkiran et al. ([2019](https://arxiv.org/abs/1912.02292)) found the same shape in deep networks, as a function of model size and also of training time.

You can see it on our 12 training points. Use $p$ random wave features $\cos(a_k x + c_k)$ (with random $a_k$ and $c_k$), fit by least squares, and when many weight vectors fit the data exactly, take the one with the smallest $\sum_j w_j^2$. Median errors over 200 random draws of the features:

| Features $p$ | 2 | 4 | 6 | 10 | **12** | 16 | 30 | 100 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| training error | 0.296 | 0.119 | 0.030 | 0.016 | 0.000 | 0 | 0 | 0 | 0 |
| validation error | 0.341 | 0.185 | **0.115** | 0.176 | **2.863** | 1.838 | 0.886 | 0.358 | 0.153 |

- Up to $p = 6$: the classical U begins, and the error falls to 0.115.
- At $p = 12 = n$: exactly one curve fits all 12 points, and it has to contort itself to do so. Validation error spikes to 2.86.
- Beyond: infinitely many curves fit the points, and the smallest-weight one gets smoother as $p$ grows. Validation error falls again, to 0.153 at $p = 1{,}000$.

Why the second descent? With many more parameters than points, the fitting procedure has a choice among many perfect fits, and the one it picks (smallest weights here; for gradient descent started near zero, something similar) is smooth. This **implicit regularization** is part of why huge networks generalize.

!!! warning "What double descent does and doesn't mean"
    - In this tiny example the second descent never beats the classical sweet spot (0.153 vs 0.115). In deep networks the largest models often do end up best ([Nakkiran et al., 2019](https://arxiv.org/abs/1912.02292)), but not always.
    - The peak is avoidable: well-tuned L2 regularization largely removes it ([Nakkiran et al., 2020](https://arxiv.org/abs/2003.01897)).
    - It doesn't retire validation. Whichever side of the peak you're on, held-out data is still how you know.

---

## Key takeaways

- The goal is **generalization**: low error on new data. Training error alone can't measure it.
- **Underfitting**: both errors high. **Overfitting**: training error low, validation error much higher.
- Expected error = **bias² + variance + noise**. Flexible models trade bias for variance; more data cuts variance.
- **Training** set fits parameters, **validation** set picks hyperparameters, **test** set is used once. Beware leakage: duplicates, preprocessing on all data, the future, test-set tuning.
- **k-fold cross-validation** averages $k$ validation scores when data is scarce; prefer the simplest model within one standard error of the best.
- **L2 regularization** (weight decay) penalizes $\lambda\sum w_j^2$ and shrinks every weight a little each step. **L1** penalizes $\lambda\sum\lvert w_j\rvert$ and zeroes many weights. **Early stopping** keeps the checkpoint with the best validation loss.
- **Double descent**: past the interpolation threshold, test error can fall again. It's real, but held-out validation remains the judge.

## Practice

1. A model scores training error 0.30 and validation error 0.32; a bigger model scores 0.05 and 0.31. Diagnose each. Which would you try to improve, and how?
2. Using the bias–variance table, which degree would you expect to benefit most from doubling the training data? Which the least?
3. A dataset has 2,000 examples. Propose a split, and say what each part is for. Would you use cross-validation?
4. You standardize features with the mean and standard deviation of the whole dataset, then split. Your test score is 0.5% better than it should be. What happened, and how do you fix it?
5. Compute one weight-decay step for $w = 2.0$, $\partial\,\text{MSE}/\partial w = 0.5$, $\eta = 0.1$, $\lambda = 0.05$. Compare with the step without decay.
6. **Code:** modify `cv_score` to use 10 folds (assign folds with `np.arange(30) % 10` after a shuffle) and compare the chosen degree with the 5-fold result.

??? success "Solutions"
    1. The first underfits (both errors high and close). The second overfits (small training error, a gap of 0.26). Both have similar validation error. Start from the second and regularize it, or get more data; or make the first more flexible step by step while watching the validation error.
    2. Degree 9 benefits most: its error is mostly variance (0.158), and more data reduces variance. Degree 0 benefits least: its error is almost all bias (0.510), which more data doesn't fix.
    3. For example 1,400 / 300 / 300: training to fit, validation to choose hyperparameters and when to stop, test once at the end. With 2,000 examples and a cheap model, 5-fold cross-validation on the 1,700 non-test examples gives a steadier choice of hyperparameters.
    4. Leakage: the standardization statistics included the test examples, so information about them reached training. Split first, compute the mean and standard deviation on the training set only, and apply those to validation and test.
    5. With decay: $w \leftarrow (1 - 2\cdot 0.1\cdot 0.05)\cdot 2.0 - 0.1\cdot 0.5 = 0.99\cdot 2.0 - 0.05 = 1.93$. Without: $2.0 - 0.05 = 1.95$. The extra $0.02$ is the decay, $2\eta\lambda w = 0.02$.
    6. Each fold now has 3 points, and the scores move a little with the shuffle. Over five different shuffles (`np.random.default_rng(seed).permutation(np.arange(30) % 10)` for seeds 0–4), the lowest CV score was at degree 5 four times and degree 4 once, always between 0.058 and 0.072, and the one-standard-error rule picked degree 3 every time: the same choice as with 5 folds.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [§8.5](../nn/training.md#85-generalization-and-regularization) (dropout, weight decay and double descent in deep networks) · [§3.8](../math/probability.md#38-map-estimation-and-regularization) (L2 regularization is a Gaussian prior on the weights) · [Math in Depth: Bias, variance and generalization](../math-in-depth/statistics/bias-variance.md) (the decomposition, ridge regression and cross-validation, with MIT lectures).
    - **Books:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 2.2 (bias–variance), Ch. 5 (cross-validation) and Ch. 6 (ridge and lasso), free PDF. Goodfellow et al., [*Deep Learning*, Ch. 7](https://www.deeplearningbook.org/contents/regularization.html): regularization for deep networks, including early stopping as L2.
    - **Practice:** Google ML Crash Course, [Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting) and [L2 regularization](https://developers.google.com/machine-learning/crash-course/overfitting/regularization).
    - **Papers:** Belkin et al., [Reconciling modern machine learning practice and the bias–variance trade-off](https://arxiv.org/abs/1812.11118) (2019); Nakkiran et al., [Deep Double Descent](https://arxiv.org/abs/1912.02292) (2019).
