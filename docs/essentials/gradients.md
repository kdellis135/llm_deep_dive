---
seo_title: "Gradients & Gradient Descent for Machine Learning"
description: "Partial derivatives, the gradient as the steepest way uphill, gradient descent, choosing a learning rate, mini-batch SGD, momentum and Adam, with interactive plots."
level: core
time: "60 min"
---

# M5. Gradients & Gradient Descent

!!! abstract "In this lesson"
    **You'll learn**

    - compute partial derivatives and stack them into a gradient
    - explain why the gradient points straight uphill, and why training steps the other way
    - run gradient descent by hand, in NumPy and in PyTorch
    - tell a learning rate that is too small, about right, or too big from the loss curve
    - explain mini-batch SGD, momentum and Adam in one sentence each

    **Why it matters:** every neural network, from a two-parameter line to a frontier LLM, is trained by the loop in this lesson: compute the gradient of the loss, take a small step against it, repeat.

!!! prereq "Before you start"
    - [M2. Vectors & the Dot Product](vectors.md): a vector is a list of numbers; the dot product $\mathbf{a}\cdot\mathbf{b} = \sum_i a_ib_i$; the length $\lVert\mathbf{a}\rVert$.
    - [M4. Derivatives & the Chain Rule](derivatives.md): the derivative $f'(x)$ is the slope of $f$ at $x$; the chain rule.

This is where the lesson is heading. The surface is a **loss**: a number that measures how wrong a model with two parameters is, for every setting of those two parameters. Training means rolling downhill on it.

<div class="fig" data-fig="loss-landscape"></div>

!!! watch "Watch (21 min)"
    3Blue1Brown, *Gradient descent, how neural networks learn* (Deep Learning, Ch. 2): the loss as a landscape, the gradient as the way downhill, and what it means for a network to "learn".

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/IHZwWFHWa-w" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8): every arithmetic step of gradient descent on a tiny line-fitting problem.
    - StatQuest, [Stochastic Gradient Descent, Clearly Explained!!!](https://www.youtube.com/watch?v=vMh0zPT0tLI): why one random example (or a small batch) per step is enough.
    - Gabriel Goh, [Why Momentum Really Works](https://distill.pub/2017/momentum/) (Distill): an interactive essay; play with the sliders even if you skip the math.

---

## M5.1 Partial derivatives: one knob at a time

**A function of several inputs has one slope per input. To find the slope for one input, freeze all the others.**

A model has many knobs (parameters), and its loss depends on all of them. Start with two knobs, $w_1$ and $w_2$, and the loss

$$
L(w_1, w_2) = w_1^2 + 3w_2^2 .
$$

It is a bowl whose lowest point, $L = 0$, is at $(0, 0)$. Stand at $(w_1, w_2) = (2, 1)$, where $L = 4 + 3 = 7$, and nudge one knob at a time:

| Nudge | New loss | Change | Change ÷ nudge |
|---|---|---|---|
| $w_1$: $2 \to 2.01$ (keep $w_2 = 1$) | $7.0401$ | $+0.0401$ | $\approx 4$ |
| $w_2$: $1 \to 1.01$ (keep $w_1 = 2$) | $7.0603$ | $+0.0603$ | $\approx 6$ |

The loss is more sensitive to $w_2$: per unit of nudge it rises about 6, against 4 for $w_1$.

!!! definition "Definition M5.1 (Partial derivative)"
    The **partial derivative** $\dfrac{\partial L}{\partial w_1}$ (read "partial $L$ by partial $w_1$") is the ordinary derivative of $L$ with respect to $w_1$, **treating every other input as a constant**.

    The curly $\partial$ only signals "there are other inputs, and they are frozen".

Apply the ordinary rules from [M4](derivatives.md):

- $\dfrac{\partial L}{\partial w_1} = 2w_1$. The term $3w_2^2$ is a constant here, so its derivative is 0. At $(2, 1)$: $2\cdot 2 = 4$ ✓.
- $\dfrac{\partial L}{\partial w_2} = 6w_2$. Now $w_1^2$ is the constant. At $(2, 1)$: $6\cdot 1 = 6$ ✓.

Both match the nudge table.

!!! example "Worked example: the loss of a real (tiny) model"
    A model predicts $\hat y = wx + b$ (a line, [M1](functions.md#m12-lines-y-wx-b)). One training example: input $x = 2$, correct answer $y = 7$. The **squared error** is

    $$
    \ell(w, b) = (wx + b - y)^2 .
    $$

    Start at $w = 1$, $b = 1$: the prediction is $\hat y = 1\cdot 2 + 1 = 3$, the error is $\hat y - y = -4$, and the loss is $(-4)^2 = 16$.

    **Step 1 · Chain rule.** The outer function is "square it" (derivative $2u$); the inner one is $u = wx + b - y$.

    **Step 2 · Slope of the inner part.** With respect to $w$ it is $x$ (since $b$ and $y$ are frozen); with respect to $b$ it is $1$.

    **Step 3 · Multiply:**

    $$
    \frac{\partial \ell}{\partial w} = 2(wx + b - y)\cdot x = 2(-4)(2) = -16, \qquad
    \frac{\partial \ell}{\partial b} = 2(wx + b - y)\cdot 1 = -8 .
    $$

    Both are negative: increasing $w$ or $b$ would *lower* the loss. That makes sense, because the prediction 3 is too low.

!!! question "Check yourself"
    1. For $f(x, y) = x^2y + 3y$, what are $\partial f/\partial x$ and $\partial f/\partial y$?
    2. In the worked example, which knob matters more right now, $w$ or $b$? Why does $x$ appear in $\partial\ell/\partial w$?

??? success "Answers"
    1. $\partial f/\partial x = 2xy$ (freeze $y$; the term $3y$ is constant). $\partial f/\partial y = x^2 + 3$ (freeze $x$).
    2. $w$: its partial derivative is $-16$ against $-8$. The weight $w$ is multiplied by the input $x = 2$, so changing $w$ moves the prediction twice as fast as changing $b$ does.

---

## M5.2 The gradient points uphill

**Stack the partial derivatives into one vector, the gradient. It points in the direction where the loss rises fastest, and its length says how steep that is.**

!!! definition "Definition M5.2 (Gradient)"
    For a function $L$ of the vector $\mathbf{w} = (w_1, \dots, w_n)$, the **gradient** is the vector of all its partial derivatives:

    $$
    \nabla L(\mathbf{w}) = \left(\frac{\partial L}{\partial w_1},\ \frac{\partial L}{\partial w_2},\ \dots,\ \frac{\partial L}{\partial w_n}\right).
    $$

    $\nabla$ is read "nabla" or "grad". The gradient has **the same shape as $\mathbf{w}$**: one entry per parameter.

For the bowl: $\nabla L = (2w_1,\ 6w_2)$, and at $(2, 1)$ it is $(4, 6)$.

The figure is a **contour map** of the bowl, like a hiking map seen from above. Each ellipse joins the points where the loss has the same value. Drag the point and watch the gradient.

<div class="fig" data-fig="m5-contour-gradient"></div>

What to notice:

- The red arrow $\nabla L$ always crosses the contour lines at a right angle, pointing to higher loss.
- It is longer where the contours are packed tightly (steep ground) and shrinks to nothing at the minimum.
- The green arrow $-\nabla L$ points straight downhill. It does not point at the minimum, only at "down, from here".

### Why "steepest"?

Take a small step $\Delta\mathbf{w}$. The partial derivatives say how much each coordinate of the step changes the loss; add up the contributions and you get a **dot product** ([M2](vectors.md)):

$$
\Delta L \;\approx\; \frac{\partial L}{\partial w_1}\Delta w_1 + \frac{\partial L}{\partial w_2}\Delta w_2 \;=\; \nabla L\cdot\Delta\mathbf{w}.
$$

Check it at $(2, 1)$, where $\nabla L = (4, 6)$, with steps of length $0.1$ in different directions:

| Direction of the step | $\Delta\mathbf{w}$ | Predicted $\nabla L\cdot\Delta\mathbf{w}$ | Actual change |
|---|---|---|---|
| along the gradient | $(0.055,\ 0.083)$ | $+0.721$ | $+0.745$ |
| $+w_2$ only | $(0,\ 0.1)$ | $+0.600$ | $+0.630$ |
| $+w_1$ only | $(0.1,\ 0)$ | $+0.400$ | $+0.410$ |
| along the contour | $(-0.083,\ 0.055)$ | $0$ | $+0.016$ |
| $-w_1$ only | $(-0.1,\ 0)$ | $-0.400$ | $-0.390$ |
| **against** the gradient | $(-0.055,\ -0.083)$ | $\mathbf{-0.721}$ | $\mathbf{-0.697}$ |

The prediction is close for small steps, and the order is clear: **no direction of the same length goes up faster than the gradient, or down faster than minus the gradient.**

The reason is the dot product. For a step $t\,\mathbf{u}$ of length $t$ in a unit direction $\mathbf{u}$, $\nabla L\cdot\mathbf{u} = \lVert\nabla L\rVert\cos\theta$, where $\theta$ is the angle between them ([M2](vectors.md)). The cosine is largest ($+1$) when $\mathbf{u}$ points along the gradient, $0$ when it is perpendicular (along a contour), and $-1$ when it points the opposite way.

!!! key "Key idea"
    The gradient $\nabla L$ points in the direction of steepest increase, perpendicular to the contour lines. Its length $\lVert\nabla L\rVert$ is the slope in that direction: here $\sqrt{4^2 + 6^2} = 7.21$. The negative gradient $-\nabla L$ is the direction of steepest decrease.

!!! question "Check yourself"
    1. What is the gradient of $L = w_1^2 + 3w_2^2$ at $(1, -1)$? Which way does $-\nabla L$ point?
    2. At the minimum of a smooth bowl, what is the gradient?
    3. You step along a contour line. To first order, how much does the loss change?

??? success "Answers"
    1. $\nabla L = (2, -6)$. So $-\nabla L = (-2, 6)$: a little to the left, a lot upward, toward the long axis of the bowl.
    2. The zero vector: every partial derivative is 0, so the ground is flat in every direction.
    3. Zero: the step is perpendicular to the gradient, so $\nabla L\cdot\Delta\mathbf{w} = 0$.

---

## M5.3 Gradient descent

**Take a small step against the gradient. Recompute the gradient. Repeat.**

!!! definition "Definition M5.3 (Gradient descent)"
    Starting from some $\mathbf{w}$, repeat:

    $$
    \mathbf{w} \;\leftarrow\; \mathbf{w} - \eta\,\nabla L(\mathbf{w}),
    $$

    where $\eta$ (Greek "eta") is a small positive number called the **learning rate**. The arrow means "replace by", as in code: `w = w - eta * grad(w)`.

!!! example "Worked example: five steps on the bowl"
    Start at $\mathbf{w} = (2, 1)$ with $\eta = 0.1$.

    **Step 1 by hand:** $\nabla L = (2\cdot2,\ 6\cdot1) = (4, 6)$, so $\mathbf{w} \leftarrow (2, 1) - 0.1\cdot(4, 6) = (2 - 0.4,\ 1 - 0.6) = (1.6,\ 0.4)$. The loss drops from 7 to $1.6^2 + 3\cdot0.4^2 = 3.04$.

    | Step | $\mathbf{w}$ | $L(\mathbf{w})$ | $\nabla L(\mathbf{w})$ |
    |---|---|---|---|
    | 0 | $(2,\ 1)$ | $7$ | $(4,\ 6)$ |
    | 1 | $(1.6,\ 0.4)$ | $3.04$ | $(3.2,\ 2.4)$ |
    | 2 | $(1.28,\ 0.16)$ | $1.715$ | $(2.56,\ 0.96)$ |
    | 3 | $(1.024,\ 0.064)$ | $1.061$ | $(2.048,\ 0.384)$ |
    | 4 | $(0.819,\ 0.026)$ | $0.673$ | $(1.638,\ 0.154)$ |
    | 5 | $(0.655,\ 0.010)$ | $0.430$ | $(1.311,\ 0.061)$ |

    Press "Step downhill" in the figure above to watch the same steps.

Two things to notice in the table:

- **The steps shrink by themselves.** Near the bottom the gradient is small, so $\eta\nabla L$ is small. You don't need to slow down by hand.
- **The steep direction is fixed first.** $w_2$ (curvature 6) collapses in three steps; $w_1$ (curvature 2) creeps. Unequal curvature is what makes training hard ([M5.6](#m56-momentum-and-adam)).

The same loop in NumPy, with the gradient written by hand:

```python
import numpy as np

def loss(w):
    return w[0]**2 + 3 * w[1]**2

def grad(w):
    return np.array([2 * w[0], 6 * w[1]])     # (∂L/∂w1, ∂L/∂w2)

w = np.array([2.0, 1.0])
eta = 0.1                                      # learning rate
for step in range(30):
    w = w - eta * grad(w)                      # one gradient-descent step
    if step < 3 or step == 29:
        print(step + 1, w, loss(w))
# 1 [1.6 0.4] 3.04
# 2 [1.28 0.16] 1.7152
# 3 [1.024 0.064] 1.060864
# 30 [2.47588008e-03 1.15292150e-12] 6.129982163463559e-06
```

In PyTorch you never write `grad` yourself. Mark the parameters with `requires_grad=True`, compute the loss, and call `.backward()`: the gradient appears in `.grad`, with the same shape as the parameter.

```python
import torch

w = torch.tensor([2.0, 1.0], requires_grad=True)   # track gradients for w
loss = w[0]**2 + 3 * w[1]**2
loss.backward()                                    # fills w.grad with ∇L
print(loss.item(), w.grad)                         # 7.0 tensor([4., 6.])

with torch.no_grad():
    w -= 0.1 * w.grad                              # one gradient-descent step
print(w)                                           # tensor([1.6000, 0.4000], requires_grad=True)
```

!!! llm "Where this shows up in LLMs"
    Training an LLM is this loop with a much bigger $\mathbf{w}$, usually written $\theta$: every weight of the network, billions of numbers, in one long vector. The loss is the average surprise at the correct next tokens ([M8](information.md)). Backpropagation ([Ch. 7](../nn/backprop.md)) computes the gradient, and `loss.backward()` runs it. The one big change from plain gradient descent is the update rule: LLMs use Adam ([M5.6](#m56-momentum-and-adam)) on mini-batches ([M5.5](#m55-stochastic-gradient-descent-and-mini-batches)).

!!! question "Check yourself"
    1. With $L(w) = w^2$, $w = 3$ and $\eta = 0.25$, what is $w$ after one step?
    2. Why do we subtract $\eta\nabla L$ instead of adding it?

??? success "Answers"
    1. $L'(w) = 2w = 6$, so $w \leftarrow 3 - 0.25\cdot 6 = 1.5$.
    2. The gradient points uphill (higher loss). We want lower loss, so we move the opposite way.

---

## M5.4 The learning rate

**Too small and training crawls. Too big and every step jumps past the minimum to a point that is even worse, so the loss goes up.**

Use one knob so the picture is easy: $L(w) = (w - 3)^2$, with its minimum at $w = 3$, starting from $w = 0$.

<div class="fig" data-fig="m5-lr-1d"></div>

The slope is $L'(w) = 2(w - 3)$. Track the distance to the minimum, $w - 3$, through one step:

$$
w_\text{new} - 3 = (w - 3) - \eta\cdot 2(w - 3) = (1 - 2\eta)(w - 3).
$$

So **every step multiplies the distance to the minimum by the same factor, $1 - 2\eta$.**

| $\eta$ | Factor $1 - 2\eta$ | $w$ after steps 1, 2, 3, 4 | Loss after 4 steps | Behaviour |
|---|---|---|---|---|
| $0.02$ | $0.96$ | $0.12,\ 0.24,\ 0.35,\ 0.45$ | $6.49$ | crawls |
| $0.1$ | $0.8$ | $0.6,\ 1.08,\ 1.46,\ 1.77$ | $1.51$ | steady |
| $0.3$ | $0.4$ | $1.8,\ 2.52,\ 2.81,\ 2.92$ | $0.006$ | fast |
| $0.9$ | $-0.8$ | $5.4,\ 1.08,\ 4.54,\ 1.77$ | $1.51$ | overshoots, zig-zags, still converges |
| $1.05$ | $-1.1$ | $6.3,\ -0.63,\ 6.99,\ -1.39$ | $19.29$ | **diverges**: the loss grows |

The starting loss is $9$. Read the table with the figure: press the three preset buttons.

- **$\lvert 1 - 2\eta\rvert < 1$**: the distance shrinks every step, so gradient descent converges. Here that means $0 < \eta < 1$.
- **A negative factor** means each step lands on the other side of the minimum. That is fine while it still lands closer.
- **$\lvert 1 - 2\eta\rvert > 1$**: each step lands *farther* away than it started. The loss goes up, faster and faster, until the numbers overflow to `inf` or `nan`.

Where does the limit $\eta < 1$ come from? The $2$ in $1 - 2\eta$ is the **curvature** of this parabola: how fast its slope changes (the slope $2(w - 3)$ grows by 2 for every step of 1 in $w$). A sharper valley tolerates only a smaller step: the safe range is $\eta < 2/\text{curvature}$ ([§5.2](../math/optimization.md#first-a-parabola-with-numbers) shows this in general).

!!! warning "Common mistake"
    When a loss curve goes **up**, or jumps to `nan`, the first suspect is a learning rate that is too large. Divide it by 3 to 10 and try again. When the loss falls but painfully slowly, try a larger one.

!!! llm "Where this shows up in LLMs"
    The learning rate is the single most important training setting. For example, GPT-3 used $6\times10^{-4}$ for its smallest model and $0.6\times10^{-4}$ for the 175-billion-parameter one: bigger models are trained with smaller steps ([Brown et al., 2020](https://arxiv.org/abs/2005.14165), Table 2.1). In practice it also changes during training: a short **warmup** from 0, then a slow **decay** ([§5.7](../math/optimization.md#57-learning-rate-schedules)).

!!! question "Check yourself"
    1. For $L(w) = (w - 3)^2$, which learning rate reaches the minimum in exactly one step?
    2. For $L(w) = 5w^2$ (slope $10w$), what is the per-step factor, and which learning rates converge?

??? success "Answers"
    1. $\eta = 0.5$: the factor $1 - 2\eta$ is 0, so the distance becomes 0. (This only works because the loss is an exact parabola; real losses never allow it.)
    2. $w \leftarrow w - \eta\cdot 10w = (1 - 10\eta)w$. It converges when $\lvert 1 - 10\eta\rvert < 1$, i.e. $0 < \eta < 0.2$. The curvature is 10, and $2/10 = 0.2$.

---

## M5.5 Stochastic gradient descent and mini-batches

**The loss is an average over training examples, so its gradient is an average too. Averaging over a small random batch gives an estimate that is cheap, noisy, and right on average.**

With $n$ training examples, the loss is the average of the per-example losses $\ell_i$:

$$
L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\ell_i(\mathbf{w})
\qquad\Longrightarrow\qquad
\nabla L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\nabla\ell_i(\mathbf{w}).
$$

The arrow holds because the derivative of a sum is the sum of the derivatives ([M4](derivatives.md)).

!!! example "Worked example: four examples, batches of two"
    Data: $(x, y) = (1, 2),\ (2, 4),\ (3, 7),\ (4, 8)$. Model: $\hat y = wx$ (one knob). Per-example loss $\ell_i = (wx_i - y_i)^2$, with slope $\dfrac{d\ell_i}{dw} = 2(wx_i - y_i)\,x_i$. At $w = 1$:

    | Example $i$ | $x_i$ | $y_i$ | Error $wx_i - y_i$ | Gradient $2(wx_i - y_i)x_i$ |
    |---|---|---|---|---|
    | 1 | 1 | 2 | $-1$ | $-2$ |
    | 2 | 2 | 4 | $-2$ | $-8$ |
    | 3 | 3 | 7 | $-4$ | $-24$ |
    | 4 | 4 | 8 | $-4$ | $-32$ |

    **Full gradient** (all four): $(-2 - 8 - 24 - 32)/4 = -16.5$.

    **Mini-batch gradients** (average over just two examples):

    | Batch | Estimate |
    |---|---|
    | $\{1, 2\}$ | $(-2 - 8)/2 = -5$ |
    | $\{3, 4\}$ | $(-24 - 32)/2 = -28$ |
    | $\{1, 3\}$ | $-13$ |
    | $\{2, 4\}$ | $-20$ |

    Each estimate is off, but all four agree on the direction ("increase $w$"), and one pass over both batches of a split averages to the truth: $(-5 - 28)/2 = -16.5$ ✓.

The vocabulary:

| Term | Meaning |
|---|---|
| **mini-batch** | a small random subset of the training examples, used for one step |
| **batch size** $B$ | how many examples are in it |
| **SGD** (stochastic gradient descent) | gradient descent where each step uses a mini-batch gradient ("stochastic" = random) |
| **epoch** | one full pass over the training data: $n/B$ steps |

<div class="fig" data-fig="m5-sgd-batch"></div>

What the figure shows: with batch size 64 (everything) the path is smooth. With $B = 4$ it wanders, but it still reaches the bottom, and each step costs only $4/64$ of the work. Over the same number of examples processed, small batches make far more progress.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.0, 4.0, 7.0, 8.0])
rng = np.random.default_rng(0)

w, eta, B = 1.0, 0.02, 2                         # start, learning rate, batch size
for epoch in range(4):
    for batch in rng.permutation(4).reshape(-1, B):   # shuffle, then split into batches
        xb, yb = x[batch], y[batch]
        g = np.mean(2 * (w * xb - yb) * xb)      # gradient on this batch only
        w = w - eta * g
    print(epoch + 1, round(w, 4), round(np.mean((w * x - y)**2), 4))
# 1 1.556 2.3945
# 2 1.8542 0.6281
# 3 1.99 0.2657
# 4 2.0312 0.2105        (the best possible: w = 2.1, loss 0.175)
```

!!! llm "Where this shows up in LLMs"
    Computing the exact gradient over trillions of training tokens for every step is out of the question. LLMs take steps on mini-batches of about half a million to a few million tokens: GPT-3 used batches of 0.5M tokens for its smallest model and 3.2M for the largest ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)). The noise in each step shrinks as the batch grows, in a precise way you will meet in [M7](statistics.md#m75-averages-settle-down-lln-and-clt) and [§5.4](../math/optimization.md#54-stochastic-gradient-descent).

!!! question "Check yourself"
    1. A dataset has 1,000,000 examples and the batch size is 500. How many steps make one epoch?
    2. Why does an SGD loss curve wiggle, while full-batch gradient descent on the same problem goes down smoothly?

??? success "Answers"
    1. $1{,}000{,}000 / 500 = 2{,}000$ steps.
    2. Each SGD step follows a noisy estimate of the gradient, so some steps go slightly the wrong way. Full-batch gradient descent with a safe learning rate follows the exact gradient, so the loss decreases every step.

---

## M5.6 Momentum and Adam

**Plain gradient descent zig-zags across narrow valleys and crawls along them. Momentum smooths the steps; Adam also gives every parameter its own step size. A version of Adam trains nearly every LLM.**

Real losses are not round bowls. Take a long, narrow valley:

$$
L(w_1, w_2) = 0.02\,w_1^2 + w_2^2 .
$$

- Across the valley ($w_2$, curvature 2) it is steep, so the learning rate must stay below $2/2 = 1$ ([M5.4](#m54-the-learning-rate)).
- Along the valley ($w_1$, curvature $0.04$) it is nearly flat. With $\eta = 0.9$, each step removes only $3.6\%$ of the distance in that direction.

The steep direction caps the step size, and the flat direction then takes forever.

<div class="fig" data-fig="m5-optimizers"></div>

After 60 steps from the same start (loss 4.18), plain gradient descent is at loss $0.020$, Adam at $0.0063$, momentum at $0.00009$. (Toy problem, tuned by hand; on other problems the ranking changes.)

### Momentum: a heavy ball

Keep a running **velocity** $\mathbf{v}$ that adds up recent gradients, and step along it:

$$
\mathbf{v} \leftarrow \mu\,\mathbf{v} + \nabla L(\mathbf{w}),
\qquad
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{v},
$$

where $\mu$ (Greek "mu", typically $0.9$) is how much of the old velocity survives each step. Watch what it does to two kinds of gradient sequence, with $\mu = 0.9$:

| Gradients | Velocity after steps 1–6 |
|---|---|
| consistent: $1, 1, 1, 1, 1, 1$ | $1,\ 1.9,\ 2.71,\ 3.44,\ 4.10,\ 4.69$ (heading for 10) |
| flip-flopping: $1, -1, 1, -1, 1, -1$ | $1,\ -0.1,\ 0.91,\ -0.18,\ 0.84,\ -0.25$ |

A direction where the gradient keeps its sign **builds up speed** (up to $1/(1-\mu) = 10\times$). A direction where it flips **cancels out**. That is exactly the fix for the valley: speed along it, calm across it.

### Adam: a step size for every parameter

Adam ([Kingma & Ba, 2015](https://arxiv.org/abs/1412.6980)) keeps two running averages **for each parameter separately**:

- the average gradient (that is momentum), and
- the average *squared* gradient, whose square root is the parameter's typical gradient size.

Its step is roughly $\eta\times\dfrac{\text{average gradient}}{\text{typical gradient size}}$. Dividing by the typical size makes every parameter move **about $\eta$ per step**, whether its raw gradients are tiny or huge.

!!! example "Worked example: two parameters on very different scales"
    Parameter A has gradient $0.001$, parameter B has gradient $100$, and $\eta = 0.01$.

    | | Plain gradient descent step $\eta g$ | Adam's first step |
    |---|---|---|
    | A | $0.00001$ | $0.01$ |
    | B | $1$ | $0.01$ |

    Plain gradient descent barely moves A and throws B far away. On its first step Adam divides each gradient by its own size, $g/\lvert g\rvert = \pm1$, so both move by $\eta$ (up to the tiny $\epsilon$ in the formula below).

??? info "Adam's update, line by line (optional)"
    For each parameter, with gradient $g$ at step $t$, starting from $m = v = 0$:

    $$
    \begin{aligned}
    m &\leftarrow \beta_1 m + (1 - \beta_1)\,g &&\text{running average of } g \ (\beta_1 = 0.9)\\
    v &\leftarrow \beta_2 v + (1 - \beta_2)\,g^2 &&\text{running average of } g^2 \ (\beta_2 = 0.95\text{ to }0.999)\\
    \hat m &= m/(1 - \beta_1^t),\quad \hat v = v/(1 - \beta_2^t) &&\text{fix the bias from starting at 0}\\
    w &\leftarrow w - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon} &&\text{the step } (\epsilon \approx 10^{-8} \text{ avoids } \div 0)
    \end{aligned}
    $$

    [§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam) explains every line, including why the bias correction is needed.

In PyTorch, switching optimizer is one line. The training loop stays the same:

```python
import torch

w = torch.tensor([2.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1)          # or torch.optim.SGD([w], lr=0.1, momentum=0.9)
                                            # or torch.optim.AdamW([w], lr=0.1)
for step in range(3):
    loss = w[0]**2 + 3 * w[1]**2
    opt.zero_grad()                         # clear the old gradient
    loss.backward()                         # compute the new one
    opt.step()                              # w ← w − lr · w.grad  (for plain SGD)
    print(step, round(loss.item(), 4))
# 0 7.0
# 1 3.04
# 2 1.7152
```

!!! llm "Where this shows up in LLMs"
    GPT-3 was trained with Adam ($\beta_1 = 0.9$, $\beta_2 = 0.95$) plus weight decay ([Brown et al., 2020](https://arxiv.org/abs/2005.14165), Appendix B); that combination, **AdamW**, is still the default for LLMs. Adam's two running averages take two extra numbers per parameter, which is a large part of the memory bill of training ([§16.1](../scale/distributed.md#161-the-memory-budget)).

!!! question "Check yourself"
    1. With $\mu = 0.5$ and a constant gradient of 1, what are the first four velocities, and where are they heading?
    2. In one sentence each: what problem does momentum fix, and what does Adam add?

??? success "Answers"
    1. $1,\ 1.5,\ 1.75,\ 1.875$, heading for $1/(1 - 0.5) = 2$.
    2. Momentum averages recent gradients, so consistent directions speed up and zig-zags cancel. Adam also divides each parameter's step by that parameter's typical gradient size, so all parameters move at a similar rate.

---

## M5.7 A first look at the Jacobian

**When a function has many outputs, its derivative is a table: one row per output, one column per input.**

A gradient handles one output (the loss) and many inputs. A network layer has many outputs too: it turns a vector into another vector. Take two inputs and two outputs:

$$
\mathbf{f}(x, y) = (\,xy,\ \ x + y\,).
$$

Take every partial derivative, one row per output:

$$
\mathbf{J} =
\begin{pmatrix}
\dfrac{\partial(xy)}{\partial x} & \dfrac{\partial(xy)}{\partial y}\\[2mm]
\dfrac{\partial(x + y)}{\partial x} & \dfrac{\partial(x + y)}{\partial y}
\end{pmatrix}
=
\begin{pmatrix} y & x\\ 1 & 1 \end{pmatrix},
\qquad\text{at } (2, 3):\ \begin{pmatrix} 3 & 2\\ 1 & 1 \end{pmatrix}.
$$

This table is the **Jacobian** $\mathbf{J}$. Row $i$ is the gradient of output $i$. One picture covers every case:

| Function | Derivative | Shape |
|---|---|---|
| 1 input → 1 output | the slope $f'(x)$ | a number |
| $n$ inputs → 1 output | the gradient $\nabla f$ | $n$ numbers |
| $n$ inputs → $m$ outputs | the Jacobian $\mathbf{J}$ | an $m\times n$ table |

```python
import torch

def f(v):                       # f(x, y) = (x·y, x + y)
    x, y = v
    return torch.stack([x * y, x + y])

J = torch.autograd.functional.jacobian(f, torch.tensor([2.0, 3.0]))
print(J)
# tensor([[3., 2.],
#         [1., 1.]])
```

!!! llm "Where this shows up in LLMs"
    A network is a chain of vector-to-vector layers, so in principle its derivative is a chain of Jacobians multiplied together ([§2.4](../math/calculus.md#24-jacobians-and-the-multivariate-chain-rule)). In practice they are far too big to build: one layer of width 4,096 has a $4096\times4096$ Jacobian. **Backpropagation** ([Ch. 7](../nn/backprop.md)) gets the gradient of the loss without ever building them, using the trick in [§2.4](../math/calculus.md#the-vectorjacobian-product-vjp-the-heart-of-backprop).

!!! question "Check yourself"
    1. What is the Jacobian of $\mathbf{f}(x, y) = (x^2,\ 3y)$? What shape is it?
    2. A layer maps $\R^{768}$ to $\R^{3072}$. What shape is its Jacobian?

??? success "Answers"
    1. $\begin{pmatrix} 2x & 0\\ 0 & 3 \end{pmatrix}$, a $2\times2$ table. The zeros say that output 1 ignores $y$ and output 2 ignores $x$.
    2. $3072\times768$: one row per output, one column per input.

---

## Key takeaways

- A **partial derivative** $\partial L/\partial w_i$ is the slope with respect to one input, with all the others frozen.
- The **gradient** $\nabla L$ stacks them into a vector with the same shape as the parameters. It points in the direction of steepest increase, perpendicular to the contour lines; $-\nabla L$ is steepest descent.
- **Gradient descent** repeats $\mathbf{w} \leftarrow \mathbf{w} - \eta\nabla L(\mathbf{w})$. Steps shrink by themselves near a minimum.
- The **learning rate** $\eta$ must be below about $2/\text{curvature}$. Too small crawls; too large overshoots and makes the loss *rise*.
- **SGD** uses the average gradient of a small random **mini-batch**: noisy, cheap, and correct on average.
- **Momentum** averages recent gradients (speed along valleys, calm across them). **Adam** also scales each parameter's step by its typical gradient size; AdamW trains nearly every LLM.
- With many outputs, the derivative is a **Jacobian**: one row (a gradient) per output.

## Practice

1. For $f(x, y) = x^2y + 3y$, compute the gradient at $(1, 2)$. Check $\partial f/\partial x$ numerically by nudging $x$ to $1.01$.
2. $L(w_1, w_2) = (w_1 - 1)^2 + 2(w_2 + 2)^2$. (a) Where is the minimum? (b) Compute $\nabla L$. (c) Take one gradient-descent step from $(0, 0)$ with $\eta = 0.1$, and compare the loss before and after.
3. For $L(w) = 5w^2$ and $w = 1$: compute two steps with $\eta = 0.05$, with $\eta = 0.1$, and with $\eta = 0.25$. Which converges, which lands on the minimum, which diverges?
4. Using the four data points of M5.5 at $w = 1$, compute the gradient of the mini-batch $\{1, 4\}$, then the mean of the batch gradients $\{1, 4\}$ and $\{2, 3\}$. What do you notice?
5. With momentum $\mu = 0.9$, the gradients are $2, 2, 2$. What is the velocity after each step?
6. Write the Jacobian of $\mathbf{f}(x, y) = (x^2,\ xy,\ y)$ at $(1, 2)$. What is its shape? Then check exercise 2(c) with PyTorch: build the loss from `w = torch.tensor([0.0, 0.0], requires_grad=True)`, call `.backward()` and read `w.grad`.

??? success "Solutions"
    1. $\partial f/\partial x = 2xy = 4$ and $\partial f/\partial y = x^2 + 3 = 4$, so $\nabla f(1, 2) = (4, 4)$. Numerically: $f(1, 2) = 2 + 6 = 8$ and $f(1.01, 2) = 1.0201\cdot2 + 6 = 8.0402$; the change is $0.0402$ for a nudge of $0.01$, a slope of $4.02 \approx 4$ ✓.
    2. (a) At $(1, -2)$, where both squares are 0. (b) $\nabla L = \big(2(w_1 - 1),\ 4(w_2 + 2)\big)$. (c) At $(0, 0)$: $\nabla L = (-2, 8)$, so $\mathbf{w} \leftarrow (0, 0) - 0.1\cdot(-2, 8) = (0.2,\ -0.8)$. The loss falls from $1 + 2\cdot4 = 9$ to $(0.2 - 1)^2 + 2(-0.8 + 2)^2 = 0.64 + 2.88 = 3.52$.
    3. The slope is $10w$, so each step multiplies $w$ by $1 - 10\eta$. $\eta = 0.05$: factor $0.5$, $w = 0.5,\ 0.25$ (converges). $\eta = 0.1$: factor $0$, $w = 0,\ 0$ (lands on the minimum in one step). $\eta = 0.25$: factor $-1.5$, $w = -1.5,\ 2.25$ (diverges; the loss goes $5 \to 11.25 \to 25.3$).
    4. Batch $\{1, 4\}$: $(-2 - 32)/2 = -17$. Batch $\{2, 3\}$: $(-8 - 24)/2 = -16$. Their mean is $-16.5$, the full gradient again: the batches of any split into equal halves average to the full gradient.
    5. $v = 2$, then $0.9\cdot2 + 2 = 3.8$, then $0.9\cdot3.8 + 2 = 5.42$. It is heading for $2/(1 - 0.9) = 20$.
    6. $\mathbf{J} = \begin{pmatrix} 2x & 0\\ y & x\\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 2 & 0\\ 2 & 1\\ 0 & 1 \end{pmatrix}$, shape $3\times2$ (three outputs, two inputs). In PyTorch:

        ```python
        import torch
        w = torch.tensor([0.0, 0.0], requires_grad=True)
        loss = (w[0] - 1)**2 + 2 * (w[1] + 2)**2
        loss.backward()
        print(loss.item(), w.grad)      # 9.0 tensor([-2.,  8.])
        ```

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 2 §2.3](../math/calculus.md#23-partial-derivatives-and-the-gradient) (the proof that the gradient is steepest, directional derivatives) · [§2.4](../math/calculus.md#24-jacobians-and-the-multivariate-chain-rule) (Jacobians and the chain rule for vectors) · [Ch. 5 §5.2](../math/optimization.md#52-gradient-descent-and-the-descent-lemma) (when and how fast gradient descent converges) · [§5.3](../math/optimization.md#53-conditioning-why-gd-zig-zags) (why narrow valleys are slow) · [§5.4–5.6](../math/optimization.md#54-stochastic-gradient-descent) (SGD, momentum, Adam in full).
    - **Math in Depth:** [The gradient](../math-in-depth/multivariable/gradient.md) · [The multivariable chain rule](../math-in-depth/multivariable/chain-rule.md) · [Gradient descent](../math-in-depth/optimization/gradient-descent.md).
    - **Reading:** Sebastian Ruder, [An overview of gradient descent optimization algorithms](https://ruder.io/optimizing-gradient-descent/) (every optimizer you'll hear of, in one page) · Stanford CS231n, [Optimization notes](https://cs231n.github.io/optimization-1/) · Zhang et al., *Dive into Deep Learning*, [SGD](https://d2l.ai/chapter_optimization/sgd.html) and [Adam](https://d2l.ai/chapter_optimization/adam.html) (with runnable code).
