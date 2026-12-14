---
seo_title: "Functions, Exponentials & Logarithms for Machine Learning"
description: "A gentle refresher on functions, lines, e^x, logarithms, sigmoid, tanh, ReLU and Σ/Π notation, with Python, interactive graphs and why LLMs need each one."
level: core
time: "45 min"
---

# M1. Functions, Exponentials & Logarithms

!!! abstract "In this lesson"
    **You'll learn**

    - read $f(x)$ notation and turn it into a Python function
    - read the slope and intercept of a line $y = wx + b$
    - use the rules of $e^x$ and $\log x$, and explain why models work with log-probabilities
    - recognize the three "squashing" functions of neural networks: sigmoid, tanh and ReLU
    - read $\sum$ and $\prod$ as loops

    **Why it matters:** an LLM is one big function with billions of adjustable numbers. Its output scores go through $e^x$ (softmax), its training loss is a logarithm, and its neurons use squashing functions. These ideas appear on nearly every page that follows.

!!! prereq "Before you start"
    - Only school algebra: fractions, negative numbers, powers like $2^3$, and solving $2x + 3 = 7$.
    - Basic Python (functions and loops). A few snippets use NumPy; see [Setup](../start/setup.md) to run them.

<div class="fig" data-fig="m1-machine"></div>

!!! watch "Watch"
    StatQuest (Josh Starmer), *Logs (logarithms), Clearly Explained!!!*: what a logarithm is and why statistics and machine learning use them everywhere.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/VSi0Z04fWj0" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [What's so special about Euler's number e?](https://www.youtube.com/watch?v=m2MIpDrF7Es) (Essence of Calculus, Ch. 5): why $e^x$ is special. Best watched after [M4](derivatives.md).
    - 3Blue1Brown, [Logarithm Fundamentals](https://www.youtube.com/watch?v=cEvgcoyZvB4) (Lockdown Math, Ep. 6): a long, patient live lesson on logs, if they still feel slippery.

---

## M1.1 A function is a machine

**A function takes an input and gives back exactly one output. Same input, same output, every time.**

Think of a machine with a slot on each side. Put a number in, get a number out. Here is the machine "double it, then add 1":

| Input $x$ | What the machine does | Output $f(x)$ |
|---|---|---|
| $0$ | $2\cdot 0 + 1$ | $1$ |
| $1$ | $2\cdot 1 + 1$ | $3$ |
| $2.5$ | $2\cdot 2.5 + 1$ | $6$ |
| $-2$ | $2\cdot(-2) + 1$ | $-3$ |

In math we write it as $f(x) = 2x + 1$.

- $f$ is the **name** of the function.
- $x$ is the **input**.
- $f(x)$, read "f of x", is the **output** for that input. It is *not* "$f$ times $x$".

The same machine in Python:

```python
def f(x):
    return 2 * x + 1

f(2.5)   # 6.0
```

**The graph of a function** is the picture you get by plotting every pair $(x, f(x))$ as a point: input across, output up. The figure at the top of this page does exactly that for the functions of this lesson. Drag the input and watch the output.

### Functions of several inputs

A function can take more than one input. For example, $g(x, y) = x^2 + 3y$:

- $g(2, 1) = 2^2 + 3\cdot 1 = 7$
- In Python: `def g(x, y): return x**2 + 3*y`

In machine learning the input is usually a whole list of numbers, called a **vector** ([M2](vectors.md)).

### A model is a function with knobs

A machine-learning **model** is a function with some extra numbers inside that we are allowed to tune. We write them after a semicolon:

$$
f(x;\, w, b) = w\,x + b .
$$

- $x$ is the **input** (the data).
- $w$ and $b$ are **parameters**: knobs that **training** adjusts until the outputs are good.

!!! example "Worked example: a taxi-fare model"
    Suppose a taxi charges a base fare plus a price per km. A model of the fare for a trip of $x$ km is $f(x;\, w, b) = wx + b$.

    - With $w = 2$ and $b = 3$: a 5 km trip costs $f(5) = 2\cdot 5 + 3 = 13$.
    - With $w = 1.5$ and $b = 4$: the same trip costs $1.5\cdot 5 + 4 = 11.5$.

    Same input, same formula, different knobs, different predictions. **Learning** means choosing the knobs from data (past trips and their fares).

!!! key "Key idea"
    Every model on this site, from a straight line to GPT-4, is a function $f(x;\,\theta)$. The input $x$ is data. The symbol $\theta$ (Greek "theta") stands for *all* the parameters at once. GPT-2 small has 124 million of them.

!!! question "Check yourself"
    1. If $f(x) = x^2 - 1$, what are $f(3)$ and $f(-3)$?
    2. If $g(x, y) = 2x - y$, what is $g(1, 4)$?
    3. In $f(x;\, w)$, which symbol does training change?

??? success "Answers"
    1. $f(3) = 9 - 1 = 8$ and $f(-3) = 9 - 1 = 8$. Two inputs can share an output; one input can never have two outputs.
    2. $g(1, 4) = 2 - 4 = -2$.
    3. $w$, the parameter. $x$ is the data, which is given.

---

## M1.2 Lines: y = wx + b

**A line goes up by the same amount, $w$, for every step of 1 to the right.**

Back to the taxi with $w = 2$ and $b = 3$:

| km $x$ | $0$ | $1$ | $2$ | $3$ | $4$ |
|---|---|---|---|---|---|
| fare $y$ | $3$ | $5$ | $7$ | $9$ | $11$ |
| change | | $+2$ | $+2$ | $+2$ | $+2$ |

Every extra km adds exactly 2. That constant step is the **slope**. The fare at $x = 0$ is 3: that's where the line crosses the vertical axis, the **intercept**.

!!! definition "Definition M1.1 (Line)"
    A line is a function $y = wx + b$, where

    - $w$ is the **slope**: the change in $y$ per unit change in $x$, "rise over run":

    $$
    w = \frac{\text{rise}}{\text{run}} = \frac{y_2 - y_1}{x_2 - x_1} \quad\text{for any two points } (x_1, y_1),\ (x_2, y_2) \text{ on the line;}
    $$

    - $b$ is the **intercept**: the value of $y$ when $x = 0$.

    In ML, $w$ is called a **weight** and $b$ a **bias**.

!!! example "Worked example: slope from two points"
    The taxi line passes through $(1, 5)$ and $(4, 11)$.

    - rise $= 11 - 5 = 6$
    - run $= 4 - 1 = 3$
    - slope $w = 6/3 = 2$ ✓

    Any two points give the same answer. That is what makes it a line.

<div class="fig" data-fig="m1-line"></div>

| Slope $w$ | The line… |
|---|---|
| positive | goes up to the right |
| $0$ | is flat ($y = b$ everywhere) |
| negative | goes down to the right |
| large $\lvert w\rvert$ | is steep |

!!! llm "Where this shows up in LLMs"
    - **Linear regression** ([ML2](../ml/linear-regression.md)) fits $w$ and $b$ to data. It is the first model you will train.
    - **A neuron** ([§6.1](../nn/mlp.md#61-one-neuron-linear-and-logistic-regression)) computes the same $w x + b$, but with many inputs at once, and then bends the result with a squashing function ([M1.5](#m15-squashing-functions-sigmoid-tanh-relu)).
    - The **slope** is the seed of calculus: [M4](derivatives.md) asks "what is the slope of a *curve*?", and the answer is how neural networks learn.

!!! question "Check yourself"
    1. A line passes through $(0, -1)$ and $(2, 3)$. What are $w$ and $b$?
    2. For $y = -0.5x + 4$, what happens to $y$ when $x$ increases by 2?

??? success "Answers"
    1. $w = \frac{3 - (-1)}{2 - 0} = \frac{4}{2} = 2$, and $b = -1$ (the value at $x = 0$). So $y = 2x - 1$.
    2. It changes by $-0.5\times 2 = -1$: it goes down by 1.

---

## M1.3 Powers and the exponential function

**$e^x$ is repeated multiplication stretched to every real number. It is always positive, and it turns sums into products.**

!!! recall "Refresher: powers"
    | Expression | Meaning | Value |
    |---|---|---|
    | $2^3$ | $2\cdot2\cdot2$ | $8$ |
    | $2^1$ | just $2$ | $2$ |
    | $2^0$ | by convention | $1$ |
    | $2^{-1}$ | $1/2^1$ | $0.5$ |
    | $2^{-3}$ | $1/2^3$ | $0.125$ |
    | $4^{1/2}$ | $\sqrt4$ | $2$ |

    Two rules do almost all the work:

    - **Same base, multiply → add the powers:** $a^m\cdot a^n = a^{m+n}$. Check: $2^2\cdot2^3 = 4\cdot8 = 32 = 2^5$.
    - **Power of a power → multiply the powers:** $(a^m)^n = a^{mn}$. Check: $(2^2)^3 = 4^3 = 64 = 2^6$.

### The number e

The number $e \approx 2.71828$ appears whenever growth compounds continuously. Imagine a bank paying 100% interest a year, split into $n$ smaller payments. After one year, \$1 becomes $(1 + 1/n)^n$ dollars:

| Paid out $n$ times a year | $(1 + 1/n)^n$ |
|---|---|
| $1$ (once) | $2$ |
| $2$ | $2.25$ |
| $12$ (monthly) | $2.613$ |
| $365$ (daily) | $2.7146$ |
| $1{,}000{,}000$ | $2.71828$ |

The values creep up to a limit, and that limit is $e$. Its real superpower appears in [M4](derivatives.md): the slope of $e^x$ at every point equals its height.

### The exponential function

The **exponential function** is $\exp(x) = e^x$. In code: `math.exp(x)`, `np.exp(x)`, `torch.exp(x)`.

| $x$ | $-2$ | $-1$ | $0$ | $1$ | $2$ | $5$ | $10$ |
|---|---|---|---|---|---|---|---|
| $e^x$ | $0.135$ | $0.368$ | $1$ | $2.718$ | $7.389$ | $148.4$ | $22{,}026$ |

Select "Exponential" in the figure at the top to see its graph. Four properties matter:

| Property | Formula | Check with numbers |
|---|---|---|
| always positive | $e^x > 0$ for every $x$ | $e^{-3} = 0.0498$, small but positive |
| zero maps to one | $e^0 = 1$ | |
| sums become products | $e^{a+b} = e^a\cdot e^b$ | $e^2\cdot e^3 = 7.389\times20.09 = 148.4 = e^5$ |
| minus means "one over" | $e^{-x} = 1/e^x$ | $e^{-1} = 1/2.718 = 0.368$ |

### Why softmax uses e^x

A language model scores every possible next token with a raw number called a **logit**. Logits can be any real number, negative included. To turn them into probabilities (positive, adding up to 1), models use $e^x$.

!!! example "Worked example: softmax by hand"
    Three candidate tokens with logits $\mathbf{z} = (2.0,\ 1.0,\ -1.0)$.

    **Step 1 · Exponentiate.** Every result is positive, and the order is kept:

    $$
    e^{2} = 7.389,\qquad e^{1} = 2.718,\qquad e^{-1} = 0.368 .
    $$

    **Step 2 · Add them up:** $7.389 + 2.718 + 0.368 = 10.475$.

    **Step 3 · Divide each by the total:**

    $$
    \frac{7.389}{10.475} = 0.705,\qquad \frac{2.718}{10.475} = 0.259,\qquad \frac{0.368}{10.475} = 0.035 .
    $$

    These add up to 1. That is the **softmax**:

    $$
    \softmax(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}},
    $$

    where $z_i$ is the logit of candidate $i$ and $\sum_j$ means "add up over every candidate $j$" ([M1.6](#m16-sums-and-products-as-loops)).

!!! llm "Where this shows up in LLMs"
    The last step of every LLM is a softmax over the whole vocabulary: 50,257 logits for GPT-2, turned into next-token probabilities. The **temperature** setting divides the logits by a number before the softmax ([§18.3](../inference/decoding.md#183-temperature)). Attention weights are softmaxes too ([§12.2](../transformer/attention.md#122-scaled-dot-product-attention)).

!!! question "Check yourself"
    1. What are $e^0$ and $e^{x}\cdot e^{-x}$?
    2. Can softmax ever output a negative probability? Why not?
    3. What is the softmax of $(1, 1, 1)$?

??? success "Answers"
    1. $e^0 = 1$, and $e^x\cdot e^{-x} = e^{x - x} = e^0 = 1$.
    2. No. Every $e^{z_i}$ is positive, and so is their sum, so every ratio is positive.
    3. $(1/3,\ 1/3,\ 1/3)$: equal scores give equal probabilities.

---

## M1.4 Logarithms

**The logarithm undoes the exponential. $\log y$ answers the question "$e$ to what power gives $y$?"**

$$
e^a = y \quad\Longleftrightarrow\quad \log y = a .
$$

- $\log 1 = 0$, because $e^0 = 1$.
- $\log e = 1$, because $e^1 = e$.
- $\log 10 = 2.303$, because $e^{2.303} \approx 10$.

The same question works for any base $b$: $\log_b y$ means "$b$ to what power gives $y$?" For example $\log_2 8 = 3$, because $2^3 = 8$.

!!! warning "Which log?"
    On this site (and in NumPy and PyTorch), $\log$ with no base means the **natural log**, base $e$. Calculators call it $\ln$. Base 2 is always written $\log_2$.

<div class="fig" data-fig="m1-exp-log"></div>

What the picture shows:

- The two curves are **mirror images** across the line $y = x$: the point $(a, e^a)$ on one matches $(e^a, a)$ on the other.
- $\log y$ exists only for $y > 0$, because $e^a$ is never zero or negative.
- $\log$ of a number between 0 and 1 is **negative**.
- $\log$ grows very slowly: $\log 1000 = 6.9$.

### The rules

| Rule | Formula | Check with numbers |
|---|---|---|
| product → sum | $\log(ab) = \log a + \log b$ | $\log 2 + \log 5 = 0.693 + 1.609 = 2.303 = \log 10$ |
| quotient → difference | $\log(a/b) = \log a - \log b$ | $\log 10 - \log 2 = 2.303 - 0.693 = 1.609 = \log 5$ |
| power → multiple | $\log(a^k) = k\log a$ | $\log(2^{10}) = 10\times0.693 = 6.93 = \log 1024$ |
| undoes exp | $\log(e^x) = x$ and $e^{\log y} = y$ | $\log(e^{4}) = 4$ |

??? proof "Why does a log turn products into sums? (optional)"
    **Step 1 · Name the logs.** Let $p = \log a$ and $q = \log b$. By definition, $a = e^p$ and $b = e^q$.

    **Step 2 · Multiply.** $ab = e^p\cdot e^q = e^{p+q}$, by the exponential rule "sums become products".

    **Step 3 · Take the log.** $\log(ab) = p + q = \log a + \log b$. $\blacksquare$

    The log rules are the exponential rules read backwards.

### Logs of probabilities are negative

A probability is a number between 0 and 1. Its log is never positive:

| probability $p$ | $1$ | $0.9$ | $0.5$ | $0.1$ | $0.01$ |
|---|---|---|---|---|---|
| $\log p$ | $0$ | $-0.105$ | $-0.693$ | $-2.303$ | $-4.605$ |

The less likely the event, the more negative its log. The flipped version, $-\log p$, is called the **surprise** of the event ([M8](information.md)).

### Why ML works with log-probabilities

The probability a model assigns to a whole text is the **product** of the probabilities it gives each token. Products of many small numbers get tiny very fast.

!!! example "Worked example: underflow"
    A text of 400 tokens, each given probability $0.1$:

    $$
    0.1 \times 0.1 \times \dots \times 0.1 = 0.1^{400} = 10^{-400}.
    $$

    The smallest positive number a standard 64-bit float can hold is about $5\times10^{-324}$. For a 32-bit float, common on GPUs, it is about $1.4\times10^{-45}$. Anything smaller silently becomes **0** (this is called **underflow**), and every text would look "impossible".

    Take logs instead. The product becomes a sum, which stays a reasonable size:

    $$
    \log(0.1^{400}) = 400\times\log 0.1 = 400\times(-2.303) = -921.0 .
    $$

```python
import numpy as np

p = np.full(400, 0.1)          # 400 tokens, each given probability 0.1

print(np.prod(p[:100]))        # 1.000000000000006e-100   product of the first 100: still fine
print(np.prod(p))              # 0.0                      all 400: underflow
print(np.log(p).sum())         # -921.0340371976183       sum of logs: no problem

p32 = p.astype(np.float32)     # GPUs often use 32-bit floats or fewer
print(np.prod(p32[:50]))       # 0.0                      only 50 tokens and it is gone
print(np.log(p32).sum())       # -921.0342
```

So models store and add **log-probabilities**. Sums are also easier to average and to differentiate ([M4](derivatives.md)) than long products.

### Bits: logs in base 2

$\log_2$ counts doublings and halvings: $\log_2 8 = 3$, $\log_2\frac12 = -1$, $\log_2\frac{1}{1024} = -10$.

- An event with probability $\frac12$ has surprise $-\log_2\frac12 = 1$ **bit**: one fair coin flip.
- An event with probability $\frac{1}{1024}$ has surprise 10 bits: as surprising as 10 heads in a row.
- To convert, divide by $\log 2$: $\log_2 x = \log x / 0.693$. So $1$ **nat** (natural-log unit) $= 1.443$ bits.

!!! llm "Where this shows up in LLMs"
    - An LLM's training loss is the average of $-\log p$ over the correct next tokens (the **cross-entropy**, [M8](information.md)). PyTorch reports it in nats.
    - APIs return **logprobs** for each generated token; they are natural logs ([§18.9](../inference/decoding.md#189-log-probabilities-as-a-tool)).
    - PyTorch's `cross_entropy` works with log-probabilities directly (through `log_softmax`) and never forms the tiny probabilities, for the same numerical reason.

!!! question "Check yourself"
    1. What are $\log(e^4)$ and $\log_2 32$?
    2. A model gives the correct token probability $0.5$. What is $-\log p$ in nats? In bits?
    3. Why is $\log p$ never positive when $p$ is a probability?

??? success "Answers"
    1. $\log(e^4) = 4$. $\log_2 32 = 5$, because $2^5 = 32$.
    2. $-\log 0.5 = 0.693$ nats, which is $0.693/0.693 = 1$ bit.
    3. $p \le 1$, and $\log 1 = 0$. The log only goes up as its input goes up, so $\log p \le 0$.

---

## M1.5 Squashing functions: sigmoid, tanh, ReLU

**Neural networks pass numbers through simple bending functions. Three of them are worth knowing on sight.**

### The sigmoid

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

($\sigma$ is the Greek letter "sigma".) It squashes **any** number into the open interval $(0, 1)$, which makes it a natural way to turn a score into a probability.

!!! example "Worked example: $\sigma(2)$"
    **Step 1 ·** $e^{-2} = 0.1353$.

    **Step 2 ·** $1 + 0.1353 = 1.1353$.

    **Step 3 ·** $1/1.1353 = 0.8808$.

| $z$ | $-4$ | $-2$ | $-1$ | $0$ | $1$ | $2$ | $4$ |
|---|---|---|---|---|---|---|---|
| $\sigma(z)$ | $0.018$ | $0.119$ | $0.269$ | $0.5$ | $0.731$ | $0.881$ | $0.982$ |

Why it works:

- Big positive $z$: $e^{-z}$ is nearly 0, so $\sigma(z) \approx 1/1 = 1$.
- Big negative $z$: $e^{-z}$ is huge, so $\sigma(z) \approx 0$.
- $z = 0$: $e^0 = 1$, so $\sigma(0) = 1/2$.
- It is symmetric: $\sigma(-z) = 1 - \sigma(z)$. Check: $\sigma(-2) = 0.119 = 1 - 0.881$ ✓.

### Weight and bias inside: σ(wx + b)

In a neuron, the sigmoid is applied to a line: $\sigma(wx + b)$. The two knobs have clear jobs.

<div class="fig" data-fig="m1-squash"></div>

- The output crosses $0.5$ where the inside is zero: $wx + b = 0$, so $x = -b/w$. For $\sigma(2x - 6)$ that is $x = 3$.
- A larger $\lvert w\rvert$ makes the step **steeper**. A negative $w$ flips it.
- Changing $b$ **slides** the step left or right.

### tanh and ReLU

| Name | Formula | Output range | Used for |
|---|---|---|---|
| sigmoid | $\sigma(z) = \dfrac{1}{1+e^{-z}}$ | $(0, 1)$ | yes/no probabilities, gates |
| tanh | $\tanh z = 2\sigma(2z) - 1$ | $(-1, 1)$ | older networks; centered at 0 |
| ReLU | $\max(0, z)$ | $[0, \infty)$ | hidden layers of most networks |

**tanh** is a sigmoid stretched to run from $-1$ to $1$: $\tanh(0) = 0$, $\tanh(1) = 0.762$, $\tanh(-2) = -0.964$.

**ReLU** ("rectified linear unit") is a **piecewise** function: it uses one rule for negative inputs and another for positive ones.

```python
def relu(z):
    return z if z > 0 else 0.0     # NumPy: np.maximum(0, z)

relu(-2.0), relu(0.0), relu(1.5)   # (0.0, 0.0, 1.5)
```

Switch the figure above to tanh or ReLU to compare their shapes.

!!! llm "Where this shows up in LLMs"
    These are **activation functions** ([§6.3](../nn/mlp.md#63-activation-functions)). Without a bend between layers, a stack of layers collapses into a single line-like map ([§6.2](../nn/mlp.md#62-layers-and-why-we-need-nonlinearity)). GPT-2 uses GELU and Llama uses SiLU: both are smooth cousins of ReLU. The sigmoid survives inside LSTM gates and inside SiLU, $z\,\sigma(z)$.

!!! question "Check yourself"
    1. What is $\sigma(0)$? Given $\sigma(2) = 0.881$, what is $\sigma(-2)$?
    2. What are $\text{ReLU}(-3)$ and $\text{ReLU}(3)$?
    3. Where does $\sigma(4x + 2)$ equal $0.5$?

??? success "Answers"
    1. $\sigma(0) = 0.5$. By symmetry, $\sigma(-2) = 1 - 0.881 = 0.119$.
    2. $0$ and $3$.
    3. Where $4x + 2 = 0$, so $x = -0.5$.

---

## M1.6 Sums and products as loops

**$\sum$ is a for-loop that adds. $\prod$ is a for-loop that multiplies.**

$$
\sum_{i=1}^{4} i^2 = 1^2 + 2^2 + 3^2 + 4^2 = 1 + 4 + 9 + 16 = 30 .
$$

Read it piece by piece:

| Piece | Meaning | Here |
|---|---|---|
| $\sum$ (capital sigma) | add up | |
| $i = 1$ (below) | the loop variable and where it starts | $i$ starts at 1 |
| $4$ (above) | where it stops (included) | $i$ stops at 4 |
| $i^2$ (right) | what to compute each time | $1, 4, 9, 16$ |

As code:

```python
total = 0
for i in range(1, 5):   # i = 1, 2, 3, 4
    total += i**2
print(total)            # 30
```

The product sign $\prod$ (capital pi) works the same way, but multiplies:

$$
\prod_{i=1}^{3} p_i = p_1\cdot p_2\cdot p_3 . \qquad\text{With } \mathbf{p} = (0.5,\ 0.2,\ 0.1):\quad 0.5\times0.2\times0.1 = 0.01 .
$$

| Written | Means | NumPy |
|---|---|---|
| $\sum_{i=1}^{n} x_i$ | $x_1 + x_2 + \dots + x_n$ | `x.sum()` |
| $\frac1n\sum_{i=1}^{n} x_i$ | the average | `x.mean()` |
| $\sum_{i=1}^{n} x_i y_i$ | multiply pairs, then add | `(x * y).sum()`, the dot product of [M2](vectors.md) |
| $\prod_{i=1}^{n} p_i$ | $p_1\cdot p_2\cdots p_n$ | `p.prod()` |

Two rules are used constantly:

- **Constants factor out:** $\sum_i c\,x_i = c\sum_i x_i$.
- **Sums split:** $\sum_i (x_i + y_i) = \sum_i x_i + \sum_i y_i$.

### The payoff: log of a product is a sum of logs

The product rule of logs, written with these symbols:

$$
\log \prod_{i=1}^{n} p_i = \sum_{i=1}^{n} \log p_i .
$$

Check with $\mathbf{p} = (0.5, 0.2, 0.1)$: $\log 0.01 = -4.605$, and $-0.693 - 1.609 - 2.303 = -4.605$ ✓.

```python
import numpy as np

x = np.array([1, 2, 3, 4])
p = np.array([0.5, 0.2, 0.1])

print(np.sum(x**2))            # 30                Σ i² for i = 1..4
print(np.prod(p))              # 0.010000000000000002     Π p_i
print(np.log(np.prod(p)), np.sum(np.log(p)))   # -4.605170185988091 -4.605170185988091
```

!!! llm "Where this shows up in LLMs"
    You can now read the loss that trains every LLM ([§9.1](../nn/language-modeling.md#91-what-a-language-model-is)):

    $$
    \mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p(x_t \mid x_{<t}) .
    $$

    - $T$ is the number of tokens in the text, $x_t$ is the token at position $t$, and $x_{<t}$ means "all the tokens before position $t$".
    - $p(x_t \mid x_{<t})$ is the probability the model gave the correct token, given what came before.
    - So $\mathcal{L}$ is the **average surprise** at the correct next token. Training turns the knobs $\theta$ to make it small.

!!! question "Check yourself"
    1. Compute $\sum_{i=1}^{3} (2i + 1)$.
    2. Write $\sum_{i=1}^{n} (y_i - \hat y_i)^2$ as one line of NumPy, for arrays `y` and `y_hat`.
    3. What is $\log\prod_{i=1}^{3} 0.5$?

??? success "Answers"
    1. $3 + 5 + 7 = 15$.
    2. `((y - y_hat)**2).sum()`. (This is the "sum of squared errors" of [ML2](../ml/linear-regression.md).)
    3. $\sum_{i=1}^3\log 0.5 = 3\times(-0.693) = -2.079$.

---

## Key takeaways

- A **function** maps each input to exactly one output; $f(x)$ is the output for input $x$. A **model** is a function $f(x;\,\theta)$ whose parameters $\theta$ are tuned by training.
- A **line** $y = wx + b$ has slope $w$ (rise over run) and intercept $b$. In ML they are the weight and the bias.
- **$e^x$** is always positive and turns sums into products. Softmax uses it to turn any scores into probabilities.
- **$\log$** undoes $e^x$ and turns products into sums. Logs of probabilities are negative. Models add log-probabilities because multiplying many probabilities underflows to 0.
- $\log$ means natural log (nats); $\log_2$ measures **bits**. $1$ nat $= 1.443$ bits.
- **Sigmoid** squashes into $(0,1)$, **tanh** into $(-1,1)$, **ReLU** zeroes out negatives. In $\sigma(wx+b)$, $w$ sets the steepness and $b$ the position.
- **$\sum$ and $\prod$** are loops that add and multiply.

## Practice

1. For $f(x) = 3x - 2$: compute $f(0)$, $f(2)$ and $f(-1)$. What are the slope and the intercept?
2. Simplify, then compute: (a) $e^3\cdot e^{-3}$, (b) $e^{2}\cdot e^{0.5}$, (c) $(e^2)^3$.
3. Without a calculator, using only $\log 2 = 0.693$: find $\log 4$, $\log 0.5$, $\log 0.25$ and $\log_2 \frac18$.
4. A model gives probability $0.5$ to each of 200 tokens in a text. What is the probability of the whole text? Its log-probability in nats? In bits?
5. (a) Compute $\sigma(3)$. (b) Use symmetry to get $\sigma(-3)$. (c) Where does $\sigma(2x - 6)$ cross $0.5$? Is it rising or falling?
6. Write the mean squared error $\frac1n\sum_{i=1}^{n}(y_i - \hat y_i)^2$ as a Python loop, then compute it for $\mathbf{y} = (1, 2, 3)$ and $\hat{\mathbf{y}} = (1.5, 2, 2)$.

??? success "Solutions"
    1. $f(0) = -2$, $f(2) = 6 - 2 = 4$, $f(-1) = -3 - 2 = -5$. Slope $w = 3$, intercept $b = -2$. Check the slope from two points: $\frac{4 - (-2)}{2 - 0} = 3$ ✓.
    2. (a) $e^{3 - 3} = e^0 = 1$. (b) $e^{2.5} = 12.18$. (c) $e^{2\cdot3} = e^6 = 403.4$.
    3. $\log 4 = \log 2^2 = 2\times0.693 = 1.386$. $\log 0.5 = \log\frac12 = \log 1 - \log 2 = -0.693$. $\log 0.25 = \log 2^{-2} = -1.386$. $\log_2\frac18 = \log_2 2^{-3} = -3$.
    4. $0.5^{200} = 6.2\times10^{-61}$. Log-probability $= 200\times\log 0.5 = 200\times(-0.693) = -138.6$ nats $= 200\times\log_2 0.5 = -200$ bits. Each token is worth 1 bit of surprise.
    5. (a) $e^{-3} = 0.0498$, so $\sigma(3) = 1/1.0498 = 0.953$. (b) $\sigma(-3) = 1 - 0.953 = 0.047$. (c) $2x - 6 = 0$ at $x = 3$. The weight $w = 2$ is positive, so it rises from 0 to 1 as $x$ grows.
    6. Code:

        ```python
        y, y_hat = [1, 2, 3], [1.5, 2, 2]
        total = 0
        for i in range(len(y)):
            total += (y[i] - y_hat[i])**2
        print(total / len(y))   # 0.4166666666666667
        ```

        By hand: $(0.25 + 0 + 1)/3 = 1.25/3 = 0.417$.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 4, warm-up: logarithms](../math/information-theory.md#warm-up-logarithms) (bits vs nats, change of base) · [Ch. 1, warm-up: reading the notation](../math/linear-algebra.md#warm-up-reading-the-notation) ($\sum$ and subscripts) · [Ch. 2, the sigmoid](../math/calculus.md#the-sigmoid) (its derivative, which you'll meet in [M4](derivatives.md)).
    - **Math in Depth:** [Sets & functions](../math-in-depth/foundations/sets-functions.md) (what "function" means precisely) · [Exponentials, logarithms & trigonometry](../math-in-depth/foundations/exp-log-trig.md) (the full story of $e$, with MIT lectures).
    - **Play:** [Desmos graphing calculator](https://www.desmos.com/calculator). Type `y = 1/(1+e^(-(a x + b)))` and add sliders for `a` and `b`.
