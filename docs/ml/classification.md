---
seo_title: "Classification & Logistic Regression: Cross-Entropy, Softmax, XOR"
description: "Logistic regression step by step: the sigmoid, binary cross-entropy, decision boundaries, why XOR defeats a linear model, and softmax regression, the output layer of every LLM."
level: core
time: "60 min"
---

# ML3. Classification & Logistic Regression

!!! abstract "In this lesson"
    **You'll learn**

    - turn a linear score into a probability with the sigmoid, and read off the decision boundary
    - compute the binary cross-entropy loss by hand, and explain why it beats squared error for probabilities
    - train logistic regression with the gradient "(prediction − label) × input"
    - show why no straight line can solve XOR, and what that means for neural networks
    - extend to many classes with softmax regression and the cross-entropy loss

    **Why it matters:** predicting the next token is a classification problem with one class per vocabulary entry. The last layer of every LLM is the softmax regression of ML3.7, trained with the cross-entropy loss of ML3.3, and its gradient is the "prediction minus target" of ML3.4.

!!! prereq "Before you start"
    - [ML2](linear-regression.md): a linear model $\mathbf{w}^\top\mathbf{x} + b$, gradient descent, feature scaling.
    - [M1.5](../essentials/functions.md#m15-squashing-functions-sigmoid-tanh-relu): the sigmoid $\sigma(z) = 1/(1 + e^{-z})$.
    - [M6](../essentials/probability.md): probabilities and the softmax.
    - [M8](../essentials/information.md): surprise $-\log p$ and cross-entropy.

<div class="fig" data-fig="ml3-logreg-2d"></div>

!!! watch "Watch (9 min)"
    StatQuest (Josh Starmer), *Logistic Regression*: the S-shaped curve, what it predicts, and how it differs from linear regression.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/yIYKR4sgzI8" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [Logistic Regression Details Pt 2: Maximum Likelihood](https://www.youtube.com/watch?v=BfKanl1aSG0): where the cross-entropy loss comes from.
    - StatQuest, [Neural Networks Part 5: ArgMax and SoftMax](https://www.youtube.com/watch?v=KpKog-L9veg): the softmax of ML3.7, slowly.
    - MLU-Explain, [Logistic Regression](https://mlu-explain.github.io/logistic-regression/): an interactive scrolling explainer.

---

## ML3.1 From numbers to categories

**In classification the label is a category. The model should output a probability for it, not just a guess.**

Our running example: 40 students (made-up data), each with two features, hours studied $x_1$ and hours slept $x_2$ the night before, and a label $y = 1$ if they passed the exam, $y = 0$ if not.

| Student | studied $x_1$ | slept $x_2$ | passed $y$ |
|---|---|---|---|
| 1 | 3.1 | 2.0 | 0 |
| 2 | 0.1 | 2.5 | 0 |
| 21 | 5.8 | 5.6 | 1 |
| 27 | 9.4 | 7.5 | 1 |

A useful classifier says *how sure* it is: "pass, with probability 0.92" is more useful than "pass", because you can choose what to do with a 0.55.

### Why not just use linear regression on 0 and 1?

You can fit a line to labels coded 0/1, but its outputs aren't probabilities.

- Fitting a line to "passed" from hours studied alone gives $\hat y = 0.154\,x_1 - 0.129$. It predicts $-0.13$ for 0 hours and $1.41$ for 10 hours: "probabilities" below 0 and above 1.
- Squared error also punishes the model for being *too right*: a student who studied 10 hours and passed counts as an error of $0.41$.

We need a model whose output always lies between 0 and 1.

---

## ML3.2 Logistic regression

**Compute a linear score, then squash it into a probability with the sigmoid.**

!!! definition "Definition ML3.1 (Logistic regression)"
    $$
    z = \mathbf{w}^\top\mathbf{x} + b, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}} ,
    $$

    where $z$ is the **score** (also called the **logit**), any real number, and $p$ is the model's probability that $y = 1$, written $p = P(y = 1 \mid \mathbf{x})$. The probability of $y = 0$ is $1 - p$.

The sigmoid ([M1.5](../essentials/functions.md#m15-squashing-functions-sigmoid-tanh-relu)) maps $z = 0$ to $0.5$, large positive $z$ toward 1 and large negative $z$ toward 0.

!!! example "Worked example: one feature"
    Suppose a model of pass/fail from hours studied alone is $p = \sigma(1.5\,x - 4)$.

    | hours $x$ | score $z = 1.5x - 4$ | $p = \sigma(z)$ | reads as |
    |---|---|---|---|
    | 1 | $-2.5$ | 0.076 | very likely to fail |
    | 2 | $-1.0$ | 0.269 | probably fails |
    | $2.67$ | $0$ | 0.500 | a coin flip |
    | 4 | $2.0$ | 0.881 | probably passes |

    The weight $1.5$ sets how fast the probability rises; the bias $-4$ sets where it crosses one half.

### Reading the weights

The trained model for the 40 students (ML3.5 trains it) is

$$
P(\text{pass}) = \sigma(1.038\,x_1 + 1.216\,x_2 - 8.891) .
$$

- Each extra hour of study adds $1.038$ to the score; each extra hour of sleep adds $1.216$. Both help, sleep slightly more.
- A student who studied 2 hours and slept 3: $z = 2.076 + 3.648 - 8.891 = -3.167$, so $p = \sigma(-3.167) = 0.040$.
- Studied 5, slept 5: $z = 5.190 + 6.080 - 8.891 = 2.379$, so $p = 0.915$.

!!! question "Check yourself"
    1. With $p = \sigma(1.5x - 4)$, what score $z$ gives $p = 0.5$? At how many hours?
    2. If $p = 0.915$ for "pass", what is the probability of "fail"?

??? success "Answers"
    1. $z = 0$, at $1.5x = 4$, so $x = 2.67$ hours.
    2. $1 - 0.915 = 0.085$.

---

## ML3.3 The decision boundary

**Predict "pass" when $p > 0.5$, that is when $z > 0$. The boundary $z = 0$ is a straight line (in general, a flat plane).**

Since $\sigma(z) > 0.5$ exactly when $z > 0$, the rule "predict 1 when $p > 0.5$" is the rule "predict 1 when $\mathbf{w}^\top\mathbf{x} + b > 0$". The points where $\mathbf{w}^\top\mathbf{x} + b = 0$ form the **decision boundary**:

- with 2 features it is a line (the solid line in the figure at the top);
- with 3 features, a plane; with $d$ features, a flat "hyperplane".

!!! example "Worked example: drawing the boundary"
    For the trained model, $1.038\,x_1 + 1.216\,x_2 - 8.891 = 0$. Solve for $x_2$:

    $$
    x_2 = \frac{8.891 - 1.038\,x_1}{1.216} .
    $$

    At $x_1 = 0$: $x_2 = 7.31$. At $x_1 = 5$: $x_2 = 3.04$. At $x_2 = 0$: $x_1 = 8.57$. The line slopes down: less study needs more sleep to pass, and vice versa.

The probability changes smoothly across the boundary. The dotted lines in the figure are the 10% and 90% contours: parallel lines, spaced by how large the weights are. **Larger weights mean a sharper switch** from "fail" to "pass". The model gets 36 of the 40 students right. The 4 it misses are surprises: two students who studied and slept a fair amount but failed, and two who passed with little of either.

!!! llm "Where this shows up in LLMs"
    A single neuron with a sigmoid *is* logistic regression ([§6.1](../nn/mlp.md#61-one-neuron-linear-and-logistic-regression)): it splits its input space with a flat boundary and reports a soft "which side, how far". Probing classifiers in interpretability research ([Ch. 24](../frontier/interpretability.md)) are logistic regressions trained on an LLM's internal vectors to test whether some concept is linearly readable there.

!!! question "Check yourself"
    1. Which side of the boundary is the point $(x_1, x_2) = (6, 4)$ on? Compute $z$.
    2. If you doubled all three numbers $1.038$, $1.216$, $-8.891$, would the boundary move?

??? success "Answers"
    1. $z = 6.228 + 4.864 - 8.891 = 2.201 > 0$: the "pass" side ($p = 0.90$).
    2. No: $z = 0$ at exactly the same points. But the probabilities become more extreme on each side: the switch from 10% to 90% happens over half the distance.

---

## ML3.4 The loss: binary cross-entropy

**Score a predicted probability by the surprise of what actually happened: $-\log$ of the probability the model gave to the true label.**

If the student passed ($y = 1$), the model's probability for what happened is $p$. If they failed, it is $1 - p$. The loss is the **surprise** of the outcome ([M8](../essentials/information.md)):

!!! definition "Definition ML3.2 (Binary cross-entropy)"
    For one example,

    $$
    \ell(p, y) = -\big[\,y\log p + (1 - y)\log(1 - p)\,\big] =
    \begin{cases} -\log p & \text{if } y = 1 \\ -\log(1 - p) & \text{if } y = 0 \end{cases}
    $$

    and the loss over the dataset is the average, $\mathcal{L} = \frac1n\sum_{i=1}^{n}\ell(p^{(i)}, y^{(i)})$. The formula on the left is just a way to write the two cases in one line: when $y = 1$ the second term vanishes, and when $y = 0$ the first does.

<div class="fig" data-fig="ml3-bce"></div>

!!! example "Worked example: the cost of being wrong"
    | Model's $p$ for "pass" | loss if passed, $-\log p$ | loss if failed, $-\log(1 - p)$ |
    |---|---|---|
    | 0.9 | 0.105 | 2.303 |
    | 0.6 | 0.511 | 0.916 |
    | 0.5 | 0.693 | 0.693 |
    | 0.2 | 1.609 | 0.223 |
    | 0.01 | 4.605 | 0.010 |

    - Confident and right costs almost nothing (0.105).
    - Unsure costs $\log 2 = 0.693$ either way. That's the loss of a model that always says 50%.
    - Confident and wrong is punished hard, and without limit as $p \to 0$: 4.605 at $p = 0.01$.

### Why not squared error?

Two reasons, one principled and one practical.

1. **It is maximum likelihood.** Minimizing the cross-entropy is the same as choosing the parameters that make the observed labels most probable ([M7](../essentials/statistics.md), [§3.7](../math/probability.md#37-maximum-likelihood-estimation-mle)). Squared error is the right loss for Gaussian noise on a number, not for a yes/no outcome.
2. **It keeps learning when the model is confidently wrong.** Compare the gradients with respect to the score $z$ when $y = 1$ but $p = 0.01$:
    - cross-entropy: $p - y = -0.99$, a strong push;
    - squared error on $p$: $2(p - y)\,p(1 - p) = -0.0196$, fifty times weaker, because the flat tail of the sigmoid multiplies it by $p(1 - p) \approx 0.01$.

    With squared error, the examples the model gets most wrong are the ones it learns from least.

### The gradient: prediction minus label

For one example, the derivative of the cross-entropy with respect to the score $z$ is remarkably simple:

$$
\frac{\partial\ell}{\partial z} = p - y ,
\qquad\text{so}\qquad
\nabla_{\mathbf{w}}\ell = (p - y)\,\mathbf{x}, \qquad \frac{\partial\ell}{\partial b} = p - y .
$$

It is the same shape as linear regression's gradient in [ML2.3](linear-regression.md#ml23-training-by-gradient-descent), "error × input", with the error now $p - y$: how far the predicted probability is from the label.

??? proof "Why $\partial\ell/\partial z = p - y$ (optional)"
    Take $y = 1$, so $\ell = -\log p$ with $p = \sigma(z)$.

    **Step 1 · Outer derivative.** $\dfrac{d}{dp}(-\log p) = -\dfrac{1}{p}$.

    **Step 2 · Inner derivative.** The sigmoid's derivative is $\sigma'(z) = \sigma(z)\,(1 - \sigma(z)) = p(1 - p)$ ([Ch. 2, the sigmoid](../math/calculus.md#the-sigmoid)).

    **Step 3 · Chain rule.** $\dfrac{\partial\ell}{\partial z} = -\dfrac{1}{p}\cdot p(1 - p) = -(1 - p) = p - 1 = p - y$.

    For $y = 0$, $\ell = -\log(1 - p)$, and the same steps give $\dfrac{1}{1 - p}\cdot p(1 - p) = p = p - y$. Both cases: $p - y$. Then $z = \mathbf{w}^\top\mathbf{x} + b$ changes by $x_j$ per unit of $w_j$, so $\partial\ell/\partial w_j = (p - y)\,x_j$. $\blacksquare$

!!! question "Check yourself"
    1. A model gives $p = 0.8$ to a student who failed. What is the loss? What is $\partial\ell/\partial z$, and which way will training move $z$?
    2. What loss does a model get if it always predicts $p = 0.5$?

??? success "Answers"
    1. $-\log(1 - 0.8) = -\log 0.2 = 1.609$. $\partial\ell/\partial z = 0.8 - 0 = 0.8$, positive, so gradient descent lowers $z$ (toward "fail").
    2. $\log 2 = 0.693$ per example, whatever the labels.

---

## ML3.5 Training logistic regression

**The training loop of ML1, with $\sigma$ in step 1 and cross-entropy in step 2. There is no closed form, so gradient descent it is.**

```python
import numpy as np

# hours studied, hours slept (40 students) and passed (1) / failed (0)
X = np.array([[3.1, 2.0], [0.1, 2.5], [2.5, 3.0], [4.9, 2.0], [0.6, 3.6], [3.4, 2.5], [1.8, 2.5], [4.7, 4.0], [2.0, 3.3], [1.8, 0.8],
              [4.8, 2.7], [4.3, 1.3], [2.2, 2.9], [0.1, 3.3], [0.4, 0.9], [3.2, 4.0], [3.2, 5.1], [0.7, 3.2], [4.3, 1.2], [3.3, 2.5],
              [5.8, 5.6], [6.1, 3.6], [6.2, 4.7], [4.5, 5.8], [4.8, 5.0], [6.4, 5.0], [9.4, 7.5], [5.8, 7.1], [5.4, 6.0], [6.3, 3.2],
              [7.7, 5.4], [5.6, 3.8], [2.1, 4.3], [4.7, 5.0], [4.5, 5.7], [4.0, 6.6], [3.6, 2.1], [4.1, 6.2], [8.7, 4.4], [6.4, 5.2]])
y = np.array([0] * 20 + [1] * 20)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

mu, sd = X.mean(axis=0), X.std(axis=0)
Xs = (X - mu) / sd                          # standardize (ML2.5)
w, b, lr = np.zeros(2), 0.0, 0.5

for step in range(301):
    p = sigmoid(Xs @ w + b)                 # 1. predict probabilities
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))   # 2. BCE
    w -= lr * Xs.T @ (p - y) / len(y)       # 3+4. gradient: (p − y) · x
    b -= lr * np.mean(p - y)
    if step in (0, 10, 100, 300):
        print(f"step {step:3d}  loss {loss:.4f}  accuracy {np.mean((p > 0.5) == y):.3f}")

w_raw = w / sd                              # back to "per hour"
print(w_raw.round(3), round(b - w_raw @ mu, 3))

# step   0  loss 0.6931  accuracy 0.500
# step  10  loss 0.3194  accuracy 0.900
# step 100  loss 0.2348  accuracy 0.900
# step 300  loss 0.2336  accuracy 0.900
# [1.029 1.215] -8.848
```

- At step 0 every $p$ is $0.5$ and the loss is $\log 2 = 0.693$, as predicted.
- After 300 steps the weights are within 0.05 of the fully converged model of ML3.2 ($1.038, 1.216, -8.891$, loss $0.2336$).
- The loss never reaches 0: four students sit on the wrong side of the trained line.

The figure at the top of the page runs this loop from a deliberately bad starting line. Press "Train" and watch the boundary rotate into place.

!!! warning "Common mistake: perfectly separable data"
    If some line separates the classes perfectly, the cross-entropy keeps falling as the weights grow, forever: $p$ creeps toward exactly 0 and 1 and the weights head to infinity. Stop early, or add a penalty on large weights (**regularization**, [ML4.5](generalization.md#ml45-regularization)). Libraries such as scikit-learn add a small one by default.

!!! question "Check yourself"
    1. In the code, why is the initial accuracy exactly 0.5?
    2. Which line of the code would change if the loss were squared error instead of cross-entropy?

??? success "Answers"
    1. At $w = 0$, $b = 0$ every $p$ is exactly $0.5$, so `p > 0.5` is false for everyone: the model predicts "fail" for all 40, and 20 of them did fail.
    2. The gradient line: `(p - y)` would become `2 * (p - y) * p * (1 - p)`. (And the `loss` line, which is only printed.)

---

## ML3.6 Where linear models fail: XOR

**A linear classifier can only draw a straight boundary. Some patterns need a bend, and XOR is the smallest one.**

In XOR ("exclusive or"), the label is 1 when exactly one of two inputs is "on":

| $x_1$ | $x_2$ | label |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |

The two classes sit on opposite diagonals of a square. Try to draw one straight line with both 0s on one side and both 1s on the other: you can't. Any line gets at most three of the four corners right.

<div class="fig" data-fig="ml3-xor"></div>

With features $(x_1, x_2)$ only, logistic regression on these 40 noisy points ends at loss $0.690$, essentially $\log 2 = 0.693$, with 50% accuracy: the best it can do is shrug.

### Fix 1 · Add a feature by hand

Add the product $x_3 = x_1 x_2$. It is 1 only at the corner $(1, 1)$, and that is exactly the information a line was missing. After training on $(x_1, x_2, x_1x_2)$:

$$
z = 5.87\,x_1 + 6.81\,x_2 - 14.25\,x_1x_2 - 2.90 .
$$

Check the four corners: $(0,0) \to -2.90$, $(1,1) \to -4.47$, $(0,1) \to 3.91$, $(1,0) \to 2.97$. Negative for the 0s, positive for the 1s: 100% accuracy. The boundary is a flat plane in the three-feature space, and it looks curved when drawn back in the $(x_1, x_2)$ plane.

### Fix 2 · Let the model learn the feature

Guessing the right feature works for XOR. For images or text, nobody knows which products and combinations to add. A **neural network** puts a layer of neurons in between that computes new features, and *learns* them by gradient descent. [§6.5](../nn/mlp.md#65-how-depth-bends-space-xor) solves XOR exactly this way, with two hidden neurons.

!!! key "Key idea"
    A linear model on good features can do a lot. The power of deep learning is that the network **learns** its features instead of you inventing them.

!!! question "Check yourself"
    1. Why can't the weights of a logistic regression on $(x_1, x_2)$ solve XOR, even with infinite training?
    2. Is the AND function ($y = 1$ only at $(1, 1)$) linearly separable?

??? success "Answers"
    1. Its boundary $w_1x_1 + w_2x_2 + b = 0$ is a straight line for any weights, and no straight line separates the diagonals.
    2. Yes, for example $x_1 + x_2 - 1.5 > 0$ is true only at $(1, 1)$.

---

## ML3.7 Many classes: softmax regression

**With $K$ classes, compute one score per class and turn the scores into probabilities with the softmax.**

Binary classification needed one score. With $K$ classes (three species, ten digits, 50,257 tokens), give each class $k$ its own weight vector $\mathbf{w}_k$ and bias $b_k$:

$$
z_k = \mathbf{w}_k^\top\mathbf{x} + b_k \quad (k = 1, \dots, K), \qquad \mathbf{p} = \softmax(\mathbf{z}), \quad p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} .
$$

- $\mathbf{z} = (z_1, \dots, z_K)$ are the **logits**: one raw score per class.
- The softmax ([M6](../essentials/probability.md)) makes them positive and adds them up to 1.
- In matrix form, the logits are $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ with $\mathbf{W}\in\R^{K\times d}$, one row per class: a linear layer.

The loss is the **cross-entropy**: $-\log$ of the probability given to the true class $y$,

$$
\ell = -\log p_y ,
$$

and its gradient with respect to the logits is again **prediction minus target**: $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$, where $\mathbf{y}$ is the **one-hot** vector of the true class (1 in position $y$, 0 elsewhere).

!!! example "Worked example: three classes"
    Logits $\mathbf{z} = (2.0,\ 0.5,\ -1.0)$ for classes A, B, C.

    **Step 1 · Exponentiate:** $e^{2.0} = 7.389$, $e^{0.5} = 1.649$, $e^{-1.0} = 0.368$. Sum: $9.406$.

    **Step 2 · Normalize:** $\mathbf{p} = (0.786,\ 0.175,\ 0.039)$.

    **Step 3 · Loss.** If the true class is A: $-\log 0.786 = 0.241$. If it is C: $-\log 0.039 = 3.241$.

    **Step 4 · Gradient** if the true class is A: $\mathbf{p} - \mathbf{y} = (0.786 - 1,\ 0.175,\ 0.039) = (-0.214,\ 0.175,\ 0.039)$. Gradient descent raises A's logit and lowers the other two.

<div class="fig" data-fig="ml3-softmax"></div>

The trained model splits the plane into three regions, one per class, separated by straight boundaries (where two logits tie). At step 0 all logits are 0, every probability is $1/3$, and the loss is $\log 3 = 1.099$. After 150 steps the loss is 0.044.

!!! note "Two classes: softmax = sigmoid"
    With $K = 2$ and logits $(0, z)$: $p_2 = \dfrac{e^z}{e^0 + e^z} = \dfrac{1}{e^{-z} + 1} = \sigma(z)$. Logistic regression is softmax regression with two classes, and binary cross-entropy is cross-entropy with two classes.

!!! llm "Where this shows up in LLMs"
    The output layer of an LLM **is** softmax regression ([§6.7](../nn/mlp.md#67-multi-class-outputs-softmax-regression)):

    | | Softmax regression here | GPT-2 small |
    |---|---|---|
    | features $\mathbf{x}$ | $(x_1, x_2)$ | the 768-number vector the Transformer computes for the current position |
    | classes $K$ | 3 | 50,257 tokens |
    | $\mathbf{W}$ | $3\times 2$ | $50{,}257\times 768$ |
    | loss | $-\log p_y$ | $-\log p(\text{true next token})$, averaged over every position |
    | loss at the start | $\log 3 = 1.099$ | about $\log 50{,}257 = 10.82$ ([§8.2](../nn/training.md#82-initialization-from-a-variance-argument)) |

    Everything else in an LLM exists to compute a good $\mathbf{x}$ for this last layer. The gradient $\mathbf{p} - \mathbf{y}$ is where backpropagation starts ([§2.5](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm)).

!!! question "Check yourself"
    1. A 4-class model outputs logits $(1, 1, 1, 1)$. What are the probabilities and the loss?
    2. With logits $(2.0, 0.5, -1.0)$, which class does the model predict? What happens to the probabilities if you add 10 to every logit?

??? success "Answers"
    1. All equal: $\mathbf{p} = (0.25, 0.25, 0.25, 0.25)$. The loss is $-\log 0.25 = \log 4 = 1.386$, whatever the true class.
    2. Class A, the largest logit. Adding the same number to every logit changes nothing: each $e^{z_k}$ is multiplied by $e^{10}$, which cancels in the ratio.

---

## Key takeaways

- **Logistic regression**: a linear score $z = \mathbf{w}^\top\mathbf{x} + b$ squashed by the sigmoid into $p = P(y = 1\mid\mathbf{x})$.
- The **decision boundary** $z = 0$ (where $p = 0.5$) is a straight line, plane or hyperplane. Larger weights make the switch sharper.
- **Binary cross-entropy** $-[y\log p + (1 - y)\log(1 - p)]$ is the surprise of the true label. It is maximum likelihood, and it punishes confident mistakes hard. Always guessing 50% costs $\log 2 = 0.693$.
- The gradient is **(prediction − label) × input**: $(p - y)\,\mathbf{x}$. Train with gradient descent; there is no closed form.
- A linear classifier can't solve **XOR**. Adding a feature by hand ($x_1x_2$) fixes it; neural networks learn such features themselves (Ch. 6).
- **Softmax regression**: one logit per class, $\mathbf{p} = \softmax(\mathbf{W}\mathbf{x} + \mathbf{b})$, loss $-\log p_y$, gradient $\mathbf{p} - \mathbf{y}$. It is the output layer of every LLM.

## Practice

1. Compute $p = \sigma(1.038\,x_1 + 1.216\,x_2 - 8.891)$ for a student who studied 3 hours and slept 4. Pass or fail?
2. A model gives probabilities $0.9, 0.3, 0.6$ for "pass" to three students whose labels are $1, 0, 0$. Compute the binary cross-entropy of each and the average.
3. For the second student of exercise 2, compute $\partial\ell/\partial z$. Is the push on $z$ up or down?
4. Write the decision boundary of $p = \sigma(2x_1 - x_2 + 1)$ as "$x_2 = \dots$". Is the point $(0, 3)$ classified as 1 or 0?
5. Logits $(1.0, 3.0, 0.0)$, true class: the first. Compute the softmax, the cross-entropy and the gradient $\mathbf{p} - \mathbf{y}$.
6. **Code:** in the NumPy logistic regression above, start from a confidently wrong model, `w = np.array([-5.0, -5.0])`, and count the steps until the accuracy first reaches 90%. Then replace the gradient `(p - y)` with the squared-error one, `2 * (p - y) * p * (1 - p)` (in both update lines), and count again.

??? success "Solutions"
    1. $z = 3.114 + 4.864 - 8.891 = -0.913$, so $p = \sigma(-0.913) = 0.286$: predicted to fail.
    2. $-\log 0.9 = 0.105$; $-\log(1 - 0.3) = -\log 0.7 = 0.357$; $-\log(1 - 0.6) = -\log 0.4 = 0.916$. Average: $1.378/3 = 0.459$.
    3. $p - y = 0.3 - 0 = 0.3 > 0$: gradient descent pushes $z$ down, making "pass" less likely for a student who failed.
    4. $2x_1 - x_2 + 1 = 0$ gives $x_2 = 2x_1 + 1$. At $(0, 3)$: $z = 0 - 3 + 1 = -2 < 0$, so class 0.
    5. $e^1 = 2.718$, $e^3 = 20.086$, $e^0 = 1$, sum $23.804$. $\mathbf{p} = (0.114, 0.844, 0.042)$. Loss $-\log 0.114 = 2.170$. Gradient $(0.114 - 1,\ 0.844,\ 0.042) = (-0.886,\ 0.844,\ 0.042)$.
    6. Cross-entropy reaches 90% after 17 steps. Squared error needs 1,207. At the start almost every student gets a probability near 0 or 1 on the wrong side, where $p(1 - p)$ is tiny, so the squared-error gradient barely moves the weights: the "confidently wrong learns slowly" effect of ML3.4.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [§3.7](../math/probability.md#37-maximum-likelihood-estimation-mle) (cross-entropy as maximum likelihood) · [§4.6](../math/information-theory.md#46-cross-entropy-loss-maximum-likelihood-minimum-kl) (cross-entropy = maximum likelihood = minimum KL) · [§2.5](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm) (the softmax gradient $\mathbf{p} - \mathbf{y}$, derived for vectors).
    - **Books:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 4 (free PDF): logistic regression from the statistics side, with odds ratios. Stanford CS229 [lecture notes](https://cs229.stanford.edu/main_notes.pdf), Ch. 2: logistic and softmax regression, derived.
    - **Practice:** Google ML Crash Course, [Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression): log loss and regularization, with exercises.
