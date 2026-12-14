---
seo_title: "Linear Regression for Machine Learning: MSE, Gradient Descent, Scaling"
description: "Linear regression step by step: the model, mean squared error, training by gradient descent, the matrix form, feature scaling, polynomial features and the closed form."
level: core
time: "60 min"
---

# ML2. Linear Regression

!!! abstract "In this lesson"
    **You'll learn**

    - write a linear model for one feature and for many ($\hat y = \mathbf{w}^\top\mathbf{x} + b$), and read what each weight means
    - compute the mean squared error of a line by hand, and see it as the area of squares
    - derive the gradient of that loss and train the model by gradient descent, in NumPy
    - explain why unscaled features make gradient descent crawl, and fix it by standardizing
    - fit curves with a linear model by adding polynomial features

    **Why it matters:** linear regression is the smallest complete machine-learning system: a model, a loss, gradients, and an optimizer. A neural network layer is many linear regressions side by side, and every LLM is trained with the same gradient-descent loop you'll write here.

!!! prereq "Before you start"
    - [ML1](what-is-ml.md): features, labels, loss, and the training loop.
    - [M2](../essentials/vectors.md): vectors and the dot product, for models with many features.
    - [M3](../essentials/matrices.md): matrix–vector products and shapes, for the matrix form (ML2.4).
    - [M5](../essentials/gradients.md): gradients and gradient descent. ([M4](../essentials/derivatives.md)'s chain rule is used in one optional derivation.)

<div class="fig" data-fig="ml2-residuals"></div>

!!! watch "Watch (27 min)"
    StatQuest (Josh Starmer), *Linear Regression, Clearly Explained!!!*: least squares, $R^2$ and what the fitted line tells you, with pictures for every step.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/7ArmBVF2dCs" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8) (23 min): ML2.3 done slowly, on the same kind of line-fitting problem.
    - MLU-Explain, [Linear Regression](https://mlu-explain.github.io/linear-regression/): a scrolling interactive explainer.
    - Google ML Crash Course, [Linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression): short readings with exercises on loss and gradient descent.

---

## ML2.1 The model

**Linear regression predicts a number as a weighted sum of the features, plus a constant.**

Here are eight houses that sold recently in a (made-up) town:

| House | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| size $x$ (1,000 sq ft) | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 | 1.8 | 2.1 | 2.4 |
| price $y$ (\$100k) | 1.5 | 2.0 | 2.1 | 2.6 | 2.8 | 3.5 | 3.6 | 4.3 |

The points in the figure above rise roughly along a line. So we try the model

$$
\hat y = w\,x + b ,
$$

where $x$ is the size, $\hat y$ the predicted price, and the two parameters are

- the **weight** $w$: how much the price rises per extra 1,000 sq ft;
- the **bias** $b$: the predicted price at size 0, which just positions the line.

The best line for these houses (ML2.3 finds it) is $\hat y = 1.464\,x + 0.714$. Read it in plain words: each extra 1,000 sq ft adds about \$146,400, on top of a base of about \$71,400. A 2,000 sq ft house is predicted at $1.464\cdot 2 + 0.714 = 3.642$, that is \$364,200.

### Many features

A house has more than a size. With $d$ features $x_1, \dots, x_d$, give each its own weight:

$$
\hat y = w_1x_1 + w_2x_2 + \dots + w_dx_d + b = \mathbf{w}^\top\mathbf{x} + b ,
$$

where $\mathbf{x} = (x_1, \dots, x_d)$ is the feature vector, $\mathbf{w} = (w_1, \dots, w_d)$ the weight vector, and $\mathbf{w}^\top\mathbf{x}$ is their **dot product** ([M2](../essentials/vectors.md)): multiply matching entries and add.

!!! example "Worked example: two features"
    Add the age of each house (in years). Fitting both features (ML2.4) gives

    $$
    \hat y = 1.342\cdot\text{size} - 0.011\cdot\text{age} + 1.128 .
    $$

    For house 3 (1,000 sq ft, 40 years old): $1.342\cdot 1.0 - 0.011\cdot 40 + 1.128 = 1.342 - 0.440 + 1.128 = 2.030$. It sold for 2.1.

    Each weight reads "all else equal": one more year of age lowers the predicted price by \$1,100, at the same size.

!!! llm "Where this shows up in LLMs"
    A neuron computes exactly $\mathbf{w}^\top\mathbf{x} + b$ and then bends the result ([§6.1](../nn/mlp.md#61-one-neuron-linear-and-logistic-regression)). A layer of $m$ neurons is $m$ linear regressions on the same input, written $\mathbf{W}\mathbf{x} + \mathbf{b}$: that is `nn.Linear`. GPT-2 small is mostly such layers: about 85 million of its 124 million parameters are weights of linear maps inside its 12 blocks.

!!! question "Check yourself"
    1. With $\hat y = 1.464x + 0.714$, what is the predicted price of a 1,500 sq ft house?
    2. A model has 5 features. How many parameters does $\mathbf{w}^\top\mathbf{x} + b$ have?

??? success "Answers"
    1. $1.464\cdot 1.5 + 0.714 = 2.910$, about \$291,000.
    2. Six: five weights and one bias.

---

## ML2.2 Measuring the error

**The error of one prediction is its residual; the loss averages the squared residuals.**

For each house, the **residual** is the vertical gap between the point and the line: $y^{(i)} - \hat y^{(i)}$. In the figure at the top of the page, these are the red segments, and each red square has the residual as its side. The loss is the **mean squared error** of [ML1](what-is-ml.md#ml12-the-vocabulary):

$$
\mathcal{L}(w, b) = \frac{1}{n}\sum_{i=1}^{n}\big(\hat y^{(i)} - y^{(i)}\big)^2 = \frac{1}{n}\sum_{i=1}^{n}\big(w\,x^{(i)} + b - y^{(i)}\big)^2 ,
$$

with $n = 8$ houses here. Geometrically, it is **the average area of the red squares**. Training shrinks the squares.

!!! example "Worked example: the loss of a guess"
    Try $w = 1.5$, $b = 0.5$.

    | House | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
    |---|---|---|---|---|---|---|---|---|
    | $\hat y = 1.5x + 0.5$ | 1.40 | 1.70 | 2.00 | 2.30 | 2.75 | 3.20 | 3.65 | 4.10 |
    | residual $y - \hat y$ | 0.10 | 0.30 | 0.10 | 0.30 | 0.05 | 0.30 | −0.05 | 0.20 |
    | squared | 0.01 | 0.09 | 0.01 | 0.09 | 0.0025 | 0.09 | 0.0025 | 0.04 |

    Sum of squares $= 0.335$. Loss $= 0.335/8 = 0.0419$.

    The best line, $\hat y = 1.464x + 0.714$, has loss $0.0150$. No other line does better on these eight houses.

Drag the orange handles in the figure to try your own lines, then press "Snap to the best line".

### Why squares?

| Choice | Formula | Behaviour |
|---|---|---|
| absolute error | $\lvert\hat y - y\rvert$ | all misses count in proportion; not smooth at 0 |
| **squared error** | $(\hat y - y)^2$ | smooth everywhere, easy gradients, a formula for the best line; **big misses dominate** |

Squared error is the default for three reasons: it's smooth, so its gradient is simple (next section); the best line has a closed-form solution (ML2.7); and it is exactly what maximum likelihood gives when the noise around the line is normally distributed ([M7](../essentials/statistics.md)).

!!! warning "Common mistake: outliers"
    Because errors are squared, one wild point can pull the whole line. Tick "Add an outlier" in the figure: a single cheap sale drags the best line's slope from 1.464 down to 0.990. Look at your data before trusting the fit, and consider a loss that grows more slowly for big errors (absolute error, or the Huber loss) when outliers are expected.

!!! question "Check yourself"
    1. A line has residuals $0.2, -0.2, 0.4, 0$ on four points. What is its loss?
    2. Why can't we just average the residuals (without squaring)?

??? success "Answers"
    1. Squares $0.04, 0.04, 0.16, 0$, sum $0.24$, loss $= 0.24/4 = 0.06$.
    2. Positive and negative residuals cancel. A terrible line can have an average residual of exactly 0, for example a flat line through the mean of $y$.

---

## ML2.3 Training by gradient descent

**Compute how the loss changes with each parameter, step against that slope, repeat.**

The loss $\mathcal{L}(w, b)$ is a function of two numbers, so we can draw it as a landscape over the $(w, b)$ plane. Training means walking downhill on it.

<div class="fig" data-fig="ml2-gd-contour"></div>

### The gradient

For the mean squared error of a line, the two slopes are

$$
\frac{\partial\mathcal{L}}{\partial w} = \frac{2}{n}\sum_{i=1}^{n}\big(\hat y^{(i)} - y^{(i)}\big)\,x^{(i)}, \qquad
\frac{\partial\mathcal{L}}{\partial b} = \frac{2}{n}\sum_{i=1}^{n}\big(\hat y^{(i)} - y^{(i)}\big).
$$

Read them as:

- $\partial\mathcal{L}/\partial b$ is twice the **average error**. If the line is too high on average (positive errors), lowering $b$ helps.
- $\partial\mathcal{L}/\partial w$ is twice the average of **error × input**. Points with large $x$ have more say in the slope, because changing $w$ moves the line most where $x$ is large.

??? proof "Where the formulas come from (optional)"
    **Step 1 · Name the error.** For house $i$, let $e_i = w\,x^{(i)} + b - y^{(i)}$, so $\mathcal{L} = \frac1n\sum_i e_i^2$.

    **Step 2 · Differentiate one term with the chain rule** ([M4](../essentials/derivatives.md)). The outer function is "square", with derivative $2e_i$. The inner function $e_i$ changes by $x^{(i)}$ per unit of $w$ (and by $1$ per unit of $b$). So

    $$
    \frac{\partial (e_i^2)}{\partial w} = 2e_i\cdot x^{(i)}, \qquad \frac{\partial (e_i^2)}{\partial b} = 2e_i\cdot 1 .
    $$

    **Step 3 · Average.** The derivative of a sum is the sum of the derivatives, and the constant $\frac1n$ stays in front. That gives the two formulas above. $\blacksquare$

### One step by hand

!!! example "Worked example: one gradient-descent step"
    Start at $w = 1$, $b = 1$ (loss $0.2325$), with learning rate $\eta = 0.1$.

    **Step 1 · Errors** $e_i = \hat y^{(i)} - y^{(i)}$ with $\hat y = x + 1$:

    $$
    0.1,\ -0.2,\ -0.1,\ -0.4,\ -0.3,\ -0.7,\ -0.5,\ -0.9 \qquad(\text{sum } -3.0).
    $$

    **Step 2 · Errors × inputs** $e_i\,x^{(i)}$:

    $$
    0.06,\ -0.16,\ -0.10,\ -0.48,\ -0.45,\ -1.26,\ -1.05,\ -2.16 \qquad(\text{sum } -5.6).
    $$

    **Step 3 · Gradient.** $\partial\mathcal{L}/\partial w = \frac{2}{8}(-5.6) = -1.4$ and $\partial\mathcal{L}/\partial b = \frac{2}{8}(-3.0) = -0.75$. The line is too low, mostly on the right.

    **Step 4 · Update.**

    $$
    w \leftarrow 1 - 0.1\cdot(-1.4) = 1.14, \qquad b \leftarrow 1 - 0.1\cdot(-0.75) = 1.075 .
    $$

    **Check.** The loss drops from $0.2325$ to $0.0626$.

The same loop in NumPy, over all eight houses at once:

```python
import numpy as np

x = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4])   # size, 1,000 sq ft
y = np.array([1.5, 2.0, 2.1, 2.6, 2.8, 3.5, 3.6, 4.3])   # price, $100k

w, b, lr = 0.0, 0.0, 0.2
for step in range(100):
    err = w * x + b - y                     # ŷ − y for all 8 houses at once
    w -= lr * 2 * np.mean(err * x)          # ∂L/∂w
    b -= lr * 2 * np.mean(err)              # ∂L/∂b

print(round(w, 4), round(b, 4), round(np.mean((w * x + b - y) ** 2), 4))
print(np.polyfit(x, y, deg=1))              # NumPy's exact least-squares line

# 1.463 0.7154 0.015
# [1.46409807 0.71366025]
```

After 100 steps, gradient descent agrees with NumPy's exact answer to two decimals.

### The learning rate, again

In the figure, set $\eta$ above 0.305 with the raw feature: each step overshoots across the valley by more than it corrects, and the path flies off. The largest safe learning rate depends on how curved the loss is in its steepest direction ([M5](../essentials/gradients.md), and [§5.3](../math/optimization.md#53-conditioning-why-gd-zig-zags) for the full story). That curvature depends on the scale of your features, which is the next section.

!!! llm "Where this shows up in LLMs"
    An LLM's training step is this loop: errors flow back into gradients, and every weight moves a little against its slope. Two things change at scale. The gradient is computed on a small random **mini-batch** of examples rather than the whole dataset (stochastic gradient descent, [§5.4](../math/optimization.md#54-stochastic-gradient-descent)), and the step is adapted per parameter by AdamW ([§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam)). The learning rate is still the most important number to get right ([§8.6](../nn/training.md#86-a-practical-recipe-for-diagnosing-training)).

!!! question "Check yourself"
    1. At some $(w, b)$, every error is $+0.5$ (the line is 0.5 too high everywhere). What is $\partial\mathcal{L}/\partial b$? Which way does $b$ move?
    2. Why does the update subtract the gradient instead of adding it?

??? success "Answers"
    1. $\frac{2}{n}\sum 0.5 = 2\cdot 0.5 = 1$. The update $b \leftarrow b - \eta\cdot 1$ lowers $b$, moving the line down toward the points.
    2. The gradient points uphill, toward a larger loss. We want a smaller loss, so we go the opposite way.

---

## ML2.4 Many features: the matrix form

**Stack the examples as rows of a matrix, and the model for all of them is one matrix–vector product.**

With $n$ examples and $d$ features, put each example's features in a row:

$$
\mathbf{X} = \begin{pmatrix} \text{— } \mathbf{x}^{(1)\top} \text{ —} \\ \vdots \\ \text{— } \mathbf{x}^{(n)\top} \text{ —} \end{pmatrix} \in \R^{n\times d},
\qquad
\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b ,
$$

where $\mathbf{w}\in\R^{d}$, and $+\,b$ adds the bias to every entry. Shapes: $(n\times d)\cdot(d) \to (n)$, one prediction per example ([M3](../essentials/matrices.md)).

!!! example "Worked example: three houses, two features"
    $$
    \mathbf{X} = \begin{pmatrix} 1.0 & 40 \\ 1.5 & 30 \\ 2.4 & 5 \end{pmatrix},\quad
    \mathbf{w} = \begin{pmatrix} 1.342 \\ -0.011 \end{pmatrix},\quad b = 1.128 .
    $$

    Each row of $\mathbf{X}$ dotted with $\mathbf{w}$, plus $b$:

    - row 1: $1.342\cdot 1.0 - 0.011\cdot 40 + 1.128 = 2.030$
    - row 2: $1.342\cdot 1.5 - 0.011\cdot 30 + 1.128 = 2.811$
    - row 3: $1.342\cdot 2.4 - 0.011\cdot 5 + 1.128 = 4.294$

    So $\hat{\mathbf{y}} = (2.030,\ 2.811,\ 4.294)$. The real prices were $(2.1,\ 2.8,\ 4.3)$.

The gradient takes the same matrix form. With the error vector $\mathbf{e} = \hat{\mathbf{y}} - \mathbf{y}$:

$$
\nabla_{\mathbf{w}}\mathcal{L} = \frac{2}{n}\,\mathbf{X}^\top\mathbf{e}, \qquad \frac{\partial\mathcal{L}}{\partial b} = \frac{2}{n}\sum_{i=1}^{n} e_i .
$$

Shapes: $\mathbf{X}^\top$ is $(d\times n)$ and $\mathbf{e}$ is $(n)$, so the gradient is $(d)$, the same shape as $\mathbf{w}$, as it must be. Entry $j$ is "average of error × feature $j$", the one-feature formula once per feature. In NumPy: `grad_w = 2 * X.T @ err / n`.

!!! llm "Where this shows up in LLMs"
    This is the batched layout of every network on this site: a batch of examples (or tokens) is a matrix with one row each, and a layer is `X @ W.T + b` ([Notation](../start/notation.md), [§6.4](../nn/mlp.md#64-the-multilayer-perceptron)). The gradient $\mathbf{X}^\top\mathbf{e}$ reappears as the weight gradient of a linear layer in backpropagation ([§7.4](../nn/backprop.md#74-backprop-in-matrix-form)).

!!! question "Check yourself"
    1. $\mathbf{X}$ has shape $(500, 12)$. What are the shapes of $\mathbf{w}$, $\hat{\mathbf{y}}$ and $\nabla_{\mathbf{w}}\mathcal{L}$?
    2. In the worked example, what would the prediction for row 1 be if the house were 10 years old instead of 40?

??? success "Answers"
    1. $\mathbf{w}$: $(12)$. $\hat{\mathbf{y}}$: $(500)$. Gradient: $(12)$, like $\mathbf{w}$.
    2. $1.342 - 0.110 + 1.128 = 2.360$: 30 fewer years add $30\cdot 0.011 = 0.33$.

---

## ML2.5 Feature scaling

**When features have very different scales, the loss valley is long and narrow, and gradient descent crawls. Standardizing the features makes it round.**

Back to the figure in ML2.3. With the raw feature (size in 1,000 sq ft), the valley of the loss is a stretched ellipse. A step big enough to make progress along the valley overshoots across it, so the learning rate must stay small (below 0.305) and the path zig-zags. This is also why, in [ML1](what-is-ml.md#ml14-the-training-loop), the taxi intercept took hundreds of steps.

The fix is to **standardize** each feature: subtract its mean, divide by its standard deviation.

$$
x' = \frac{x - \mu}{s},
$$

where $\mu$ is the mean of the feature over the training data and $s$ its standard deviation ([M7](../essentials/statistics.md)). After this, every feature has mean 0 and standard deviation 1.

!!! example "Worked example: standardizing the sizes"
    The sizes have mean $\mu = 1.425$ and standard deviation $s = 0.597$. House 1 (size 0.6) becomes $(0.6 - 1.425)/0.597 = -1.381$; house 8 (size 2.4) becomes $(2.4 - 1.425)/0.597 = 1.632$.

    Switch the figure to "standardized size": the valley becomes a circle.

    | Feature | Valley shape | Largest safe $\eta$ | Steps to within 1% of the best loss |
    |---|---|---|---|
    | size (1,000 sq ft) | stretched, 30 : 1 | 0.305 | 28 (at $\eta = 0.25$) |
    | standardized size | round, 1 : 1 | 1.0 | **1** (at $\eta = 0.5$) |
    | size in sq ft (600–2,400) | stretched, 16,000,000 : 1 | 0.0000004 | hopeless |

    The model is the same; only the units changed. (The "30 : 1" is how much more sharply the loss curves across the valley than along it.)

With several features in different units, the problem is worse. For the houses with size (about 1) and age (5–40 years):

```python
import numpy as np

size = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4])   # 1,000 sq ft
age  = np.array([35, 20, 40, 8, 30, 12, 25, 5])              # years
y    = np.array([1.5, 2.0, 2.1, 2.6, 2.8, 3.5, 3.6, 4.3])   # price, $100k
X = np.column_stack([size, age])                             # shape (8, 2)

def train(X, y, lr, steps):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        err = X @ w + b - y                  # (8,)
        w -= lr * 2 * X.T @ err / n          # gradient w.r.t. w: (2,)
        b -= lr * 2 * err.mean()
    return w, b, np.mean((X @ w + b - y) ** 2)

print(train(X, y, lr=0.0015, steps=1000))    # raw: any lr above 0.0016 diverges

mu, sd = X.mean(axis=0), X.std(axis=0)
Xs = (X - mu) / sd                           # standardize each column
print(train(Xs, y, lr=0.3, steps=50))        # scaled: large lr, few steps

# (array([ 1.49766503, -0.0018933 ]), np.float64(0.6754890834241437), np.float64(0.013262965799072303))
# (array([ 0.80184182, -0.13196569]), np.float64(2.8), np.float64(0.0028930706395896384))
```

The age column (values up to 40) forces a tiny learning rate, and after 1,000 steps the loss is still 0.0133, more than four times the best (0.0029). Raw gradient descent needs about 24,000 steps; standardized, it needs 14.

The standardized weights mean "per standard deviation": $0.802$ per $0.597$ thousand sq ft is $1.342$ per thousand sq ft, the same model as before.

!!! warning "Common mistake"
    Compute $\mu$ and $s$ on the **training** data only, store them, and apply the *same* $\mu$ and $s$ to validation data, test data and every future input. Recomputing them on new data silently changes what the weights mean.

!!! llm "Where this shows up in LLMs"
    Deep networks face the same problem inside: the outputs of one layer are the inputs of the next, and their scale drifts during training. **Normalization layers** (LayerNorm, RMSNorm) re-standardize every token's vector inside the network, with the same "subtract the mean, divide by the standard deviation" ([§8.3](../nn/training.md#83-normalization-layers)). Adam goes further and rescales each parameter's step individually ([§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam)).

!!! question "Check yourself"
    1. A feature has mean 50 and standard deviation 10. What is the standardized value of 65? Of 50?
    2. Does standardizing change which predictions the best model makes?

??? success "Answers"
    1. $(65 - 50)/10 = 1.5$ and $(50 - 50)/10 = 0$.
    2. No. The best line in standardized units is the same line in raw units, written differently. Only the *path* gradient descent takes to reach it changes.

---

## ML2.6 Polynomial features: curves from a linear model

**"Linear" regression is linear in its parameters, not necessarily in $x$. Feed it $x^2$, $x^3$, … as extra features and it fits curves.**

Fuel use is lowest at moderate speeds and rises at both ends: no straight line fits that.

<div class="fig" data-fig="ml2-poly"></div>

The trick: from the one raw input, build several features and use ordinary linear regression on them. With the scaled speed $u = (\text{speed} - 80)/50$:

$$
\hat y = w_0 + w_1u + w_2u^2 + \dots + w_du^d ,
$$

which is $\mathbf{w}^\top\mathbf{x}$ with the feature vector $\mathbf{x} = (1, u, u^2, \dots, u^d)$. The prediction is a curve in $u$, but it is still a weighted sum of features, so the loss, the gradient and the code of ML2.3–ML2.4 work unchanged.

| Degree $d$ | Parameters | Training loss (MSE) |
|---|---|---|
| 1 (a line) | 2 | 0.777 |
| 2 | 3 | 0.049 |
| 3 | 4 | 0.020 |
| 4 | 5 | 0.018 |
| 6 | 7 | 0.017 |

Degree 2 removes 94% of the error of the line. Higher degrees keep lowering the training loss, but by less and less. Does that make them better models? Not necessarily: [ML4](generalization.md) shows how a high degree starts fitting the noise.

```python
import numpy as np

speed = np.array([30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130])
fuel  = np.array([5.69, 5.31, 5.27, 4.83, 4.31, 4.66, 4.79, 5.38, 5.76, 7.04, 8.28])

u = (speed - 80) / 50                       # scale first: u is in [-1, 1]
X = np.column_stack([u, u**2])              # two features from one input
A = np.column_stack([X, np.ones(len(u))])   # column of 1s for the bias
w = np.linalg.lstsq(A, fuel, rcond=None)[0]
print(w.round(3))                           # [1.042 2.414 4.609]  w1, w2, b
print(np.mean((A @ w - fuel) ** 2).round(4))   # 0.0494
```

Scale before you square. Raw speeds squared reach 16,900 while the constant feature is 1, and the problem becomes 18,000 times worse conditioned than with $u$ (condition numbers 60,305 vs 3.3).

!!! llm "Where this shows up in LLMs"
    Choosing $u^2$ by hand is **feature engineering**. A neural network learns its features instead: its hidden layers turn the input into new features, and its last layer is a linear model on top of them ([§6.5](../nn/mlp.md#65-how-depth-bends-space-xor)). An LLM's final layer is a linear map from learned features (the residual stream) to one score per token ([§6.7](../nn/mlp.md#67-multi-class-outputs-softmax-regression)).

!!! question "Check yourself"
    1. For degree 3 with one input $u$, what is the feature vector? How many parameters?
    2. Is $\hat y = w_1\sin(x) + w_2\cos(x) + b$ a linear regression model?

??? success "Answers"
    1. $(u, u^2, u^3)$ plus the bias: 4 parameters.
    2. Yes. It's linear in the parameters $w_1, w_2, b$, with features $\sin x$ and $\cos x$.

---

## ML2.7 The closed form { .optional }

**For squared error, the best weights can be computed directly, without any steps.**

For one feature, setting both slopes of ML2.3 to zero and solving gives

$$
w = \frac{\text{cov}(x, y)}{\text{var}(x)}, \qquad b = \bar y - w\,\bar x ,
$$

where $\bar x$, $\bar y$ are the means, $\text{var}(x) = \frac1n\sum_i (x^{(i)} - \bar x)^2$ and $\text{cov}(x, y) = \frac1n\sum_i (x^{(i)} - \bar x)(y^{(i)} - \bar y)$.

!!! example "Worked example"
    For the houses: $\bar x = 1.425$, $\bar y = 2.8$, $\text{cov}(x, y) = 0.5225$, $\text{var}(x) = 0.356875$.

    $w = 0.5225/0.356875 = 1.4641$ and $b = 2.8 - 1.4641\cdot 1.425 = 0.7137$: the best line, with no iterations.

For many features, the zero-gradient condition $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) = \mathbf{0}$ gives the **normal equations** (with a column of 1s in $\mathbf{X}$ to carry $b$):

$$
\mathbf{X}^\top\mathbf{X}\,\mathbf{w} = \mathbf{X}^\top\mathbf{y} .
$$

```python
import numpy as np

size = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4])
age  = np.array([35, 20, 40, 8, 30, 12, 25, 5])
y    = np.array([1.5, 2.0, 2.1, 2.6, 2.8, 3.5, 3.6, 4.3])

A = np.column_stack([size, age, np.ones(8)])     # (8, 3): a column of 1s carries b
theta, *_ = np.linalg.lstsq(A, y, rcond=None)    # solves the normal equations stably
print(theta.round(4))                            # [ 1.3422 -0.011   1.1276]  w_size, w_age, b
print(np.mean((A @ theta - y) ** 2).round(4))    # 0.0029
```

| | Closed form | Gradient descent |
|---|---|---|
| Speed | one solve, about $d^3$ operations | many cheap steps |
| Works for | squared error with a linear model | any differentiable loss and model |
| At LLM scale | impossible ($d$ in the billions, no formula) | the only option |

So the closed form is a handy check for small linear problems, and gradient descent is the method that generalizes. Logistic regression ([ML3](classification.md)) already has no closed form.

??? proof "Why the normal equations give the minimum (optional)"
    **Step 1 · Gradient.** From ML2.4, $\nabla_{\mathbf{w}}\mathcal{L} = \frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$.

    **Step 2 · Set it to zero.** $\mathbf{X}^\top\mathbf{X}\mathbf{w} - \mathbf{X}^\top\mathbf{y} = \mathbf{0}$, which rearranges to the normal equations.

    **Step 3 · It's a minimum, not a maximum.** $\mathcal{L}$ is a sum of squares of linear functions of $\mathbf{w}$: a bowl (convex), so any flat point is a global minimum. The full argument is [Ch. 2, least squares revisited](../math/calculus.md#least-squares-revisited) and [Ch. 1 §1.10](../math/linear-algebra.md#110-projections-and-least-squares). $\blacksquare$

---

## Key takeaways

- **Linear regression** predicts $\hat y = \mathbf{w}^\top\mathbf{x} + b$: one weight per feature plus a bias. For a batch, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$.
- The **mean squared error** averages the squared residuals: the average area of the squares. It's smooth and easy to differentiate, but sensitive to outliers.
- Its gradient is "twice the average error" for $b$ and "twice the average error × feature" for each weight: $\nabla_{\mathbf{w}}\mathcal{L} = \frac2n\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$. Gradient descent steps against it.
- **Standardize features** (subtract the training mean, divide by the training standard deviation): it makes the loss valley round, allows a large learning rate, and can cut the number of steps by orders of magnitude.
- **Polynomial features** let a linear model fit curves; "linear" refers to the parameters.
- The **closed form** (normal equations) exists only for this special case. Gradient descent works for every model on the rest of the site.

## Practice

1. For the houses, compute the loss of the flat line $\hat y = 2.8$ (the mean price). How much better is the best line (loss 0.0150)?
2. For three points $(0, 1)$, $(1, 3)$, $(2, 4)$ and the line $\hat y = x + 1$: compute the errors, the loss and both slopes $\partial\mathcal{L}/\partial w$ and $\partial\mathcal{L}/\partial b$. Which way should $w$ and $b$ move?
3. Do one gradient-descent step for exercise 2 with $\eta = 0.1$. Does the loss go down?
4. Use the closed form of ML2.7 to find the best line for the three points of exercise 2.
5. A dataset has features "income in dollars" (around 50,000) and "number of children" (0–5). What will happen if you run gradient descent without scaling? What do you do?
6. **Code:** fit the fuel data with degrees 1 to 8 using `np.linalg.lstsq` and print the training loss and the largest absolute weight. What happens to the weights at degree 7?

??? success "Solutions"
    1. The residuals are $y - 2.8$: $-1.3, -0.8, -0.7, -0.2, 0, 0.7, 0.8, 1.5$. Squares: $1.69, 0.64, 0.49, 0.04, 0, 0.49, 0.64, 2.25$, sum $6.24$, loss $0.78$. The best line's loss is 52 times smaller: size explains most of the variation in price.
    2. Predictions $1, 2, 3$; errors $\hat y - y = 0, -1, -1$; loss $= (0 + 1 + 1)/3 = 0.667$. $\partial\mathcal{L}/\partial w = \frac23(0\cdot0 + (-1)\cdot 1 + (-1)\cdot 2) = -2$. $\partial\mathcal{L}/\partial b = \frac23(0 - 1 - 1) = -1.333$. Both negative, so both should increase.
    3. $w = 1 + 0.1\cdot 2 = 1.2$, $b = 1 + 0.1\cdot 1.333 = 1.133$. Predictions $1.133, 2.333, 3.533$; errors $0.133, -0.667, -0.467$; loss $= (0.018 + 0.444 + 0.218)/3 = 0.227$. Down from $0.667$.
    4. $\bar x = 1$, $\bar y = 8/3 = 2.667$. $\text{var}(x) = (1 + 0 + 1)/3 = 0.667$. $\text{cov}(x, y) = ((-1)(-1.667) + 0 + (1)(1.333))/3 = 3/3 = 1$. So $w = 1/0.667 = 1.5$ and $b = 2.667 - 1.5 = 1.167$. Its loss is $0.056$.
    5. The income feature is about 10,000 times larger, so the loss is extremely curved in its direction: any learning rate large enough to train the "children" weight makes the income weight diverge, and any safe one leaves the "children" weight almost frozen. Standardize both features first (with the training mean and standard deviation).
    6. The training loss keeps falling (0.777, 0.049, 0.020, 0.018, 0.018, 0.017, 0.005, 0.005), but at degree 7 the weights jump from single digits to about 20 in size (largest $\lvert w\rvert = 20.3$), with large positive and negative terms cancelling each other. That is the signature of overfitting, the subject of [ML4](generalization.md).

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 1 §1.10](../math/linear-algebra.md#110-projections-and-least-squares) (least squares as a projection) · [Ch. 5 §5.3](../math/optimization.md#53-conditioning-why-gd-zig-zags) (why stretched valleys slow gradient descent, exactly) · [Math in Depth: Orthogonality and least squares](../math-in-depth/linear-algebra/orthogonality.md).
    - **Books:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 3 (free PDF): linear regression from the statistics side, with standard errors and $R^2$. Stanford CS229 [lecture notes](https://cs229.stanford.edu/main_notes.pdf), Ch. 1: gradient descent and the normal equations, with derivations.
    - **Reading:** Google ML Crash Course, [Numerical data: Normalization](https://developers.google.com/machine-learning/crash-course/numerical-data/normalization): practical feature-scaling choices (z-scores, log scaling, clipping).
