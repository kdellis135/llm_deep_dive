---
seo_title: "Derivatives & the Chain Rule for Machine Learning"
description: "Derivatives as slopes and as sensitivities, numerical derivatives in Python, the rules you need, the sigmoid's derivative, the chain rule, and backprop by hand on a computation graph."
level: core
time: "60 min"
---

# M4. Derivatives & the Chain Rule

!!! abstract "In this lesson"
    **You'll learn**

    - read a derivative as the slope of a curve, and as "nudge the input by a little, the output moves by slope × that much"
    - estimate any derivative numerically with three lines of Python
    - differentiate the functions neural networks use, with five rules, and get $\sigma'(z) = \sigma(z)(1 - \sigma(z))$
    - apply the chain rule: through a chain of functions, slopes multiply
    - run a forward and a backward pass by hand on a small computation graph: backpropagation in miniature

    **Why it matters:** training a model means asking, for every one of its parameters, "if I nudge this number, does the loss go up or down, and how fast?" That question is a derivative, and the chain rule is how a network answers it for billions of parameters at once.

!!! prereq "Before you start"
    - [M1. Functions, Exponentials & Logarithms](functions.md): $f(x)$ notation, the slope of a line ([M1.2](functions.md#m12-lines-y-wx-b)), $e^x$ and $\log$, and the sigmoid ([M1.5](functions.md#m15-squashing-functions-sigmoid-tanh-relu)).
    - Basic Python. The last snippet uses PyTorch; see [Setup](../start/setup.md).

<div class="fig" data-fig="m4-tangent"></div>

!!! watch "Watch"
    3Blue1Brown, *The paradox of the derivative* (Essence of Calculus, Ch. 2, 17 min): what "the slope at a single point" really means, with the nudge picture this lesson uses.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/9vKqVkMQHKk" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [Visualizing the chain rule and product rule](https://www.youtube.com/watch?v=YG15m2VwSjA) (Ch. 4): the picture behind [M4.4](#m44-the-chain-rule).
    - Andrej Karpathy, [Building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0): the first hour does [M4.2](#m42-the-derivative-as-a-sensitivity) and [M4.6](#m46-computation-graphs-and-backprop-by-hand) in live Python, nudge by nudge. The rest builds a working autograd engine ([Ch. 7](../nn/backprop.md)).
    - StatQuest, [The Chain Rule, Clearly Explained!!!](https://www.youtube.com/watch?v=wl1myxrtQHQ): the chain rule on a small, concrete example.

---

## M4.1 The slope of a curve

**The derivative of $f$ at $x$ is the slope of the curve at that point: the slope of the straight line that just touches it there.**

A line has the same slope everywhere ([M1.2](functions.md#m12-lines-y-wx-b)). A curve like $f(x) = x^2$ gets steeper as you go right. So "the slope" of a curve depends on where you stand.

To find the slope at $x = 3$, take a second point a small step $h$ to the right, at $x = 3 + h$. The line through the two points is a **secant**. Compute its slope, rise over run, then make the step smaller:

| Step $h$ | $f(3 + h)$ | Rise $f(3+h) - f(3)$ | Slope $= \text{rise}/h$ |
|---|---|---|---|
| $1$ | $16$ | $7$ | $7$ |
| $0.1$ | $9.61$ | $0.61$ | $6.1$ |
| $0.01$ | $9.0601$ | $0.0601$ | $6.01$ |
| $0.001$ | $9.006001$ | $0.006001$ | $6.001$ |

The slopes settle on **6**. That number is the derivative of $x^2$ at $x = 3$. In the figure at the top, shrink $h$ and watch the orange secant swing onto the green line, the **tangent**, which touches the curve at one point.

!!! definition "Definition M4.1 (Derivative)"
    The **derivative** of $f$ at $x$ is the value the secant slope approaches as the step $h$ shrinks toward 0:

    $$
    f'(x) = \lim_{h\to0}\frac{f(x+h) - f(x)}{h} .
    $$

    - $\lim_{h\to0}$ ("the limit as $h$ goes to 0") means "the value this gets closer and closer to as $h$ gets tiny". We never set $h = 0$ itself, which would give $0/0$.
    - $f'(x)$ is read "f prime of x". Another common notation is $\dfrac{df}{dx}$ ("d f d x"): a tiny change in $f$ divided by the tiny change in $x$ that caused it.

!!! example "Worked example: the derivative of $x^2$, for every $x$ at once"
    **Step 1 · Expand.** $f(x + h) = (x + h)^2 = x^2 + 2xh + h^2$.

    **Step 2 · Rise over run.** $\dfrac{f(x+h) - f(x)}{h} = \dfrac{2xh + h^2}{h} = 2x + h$.

    **Step 3 · Shrink $h$.** As $h\to0$, $2x + h \to 2x$. So $f'(x) = 2x$.

    At $x = 3$: $f'(3) = 6$, matching the table. The table also shows the leftover $h$: with $h = 0.1$ the secant slope was $6 + 0.1$.

!!! intuition "The picture to keep in mind"
    Zoom in far enough on a smooth curve and it looks like a straight line. The derivative is the slope of that line.

!!! question "Check yourself"
    1. Using $f'(x) = 2x$, what is the slope of $x^2$ at $x = -1$? At $x = 0$? What does each mean for the curve?
    2. In the figure, pick $x^3 - 3x$. At which two points is the tangent flat?

??? success "Answers"
    1. $-2$: the curve goes down there. $0$: it is flat, at the bottom of the bowl.
    2. At $x = -1$ (a hilltop) and $x = 1$ (a valley floor). There the slope $3x^2 - 3$ is 0.

---

## M4.2 The derivative as a sensitivity

**The derivative tells you how sensitive the output is to the input: nudge $x$ by a small amount $h$, and $f$ moves by about $f'(x)\times h$.**

$$
f(x + h) \approx f(x) + f'(x)\,h \qquad\text{for small } h .
$$

!!! example "Worked example: nudging $x^2$"
    At $x = 3$, $f(3) = 9$ and $f'(3) = 6$. Nudge $x$ by $0.001$:

    - **Prediction:** $f$ moves by about $6\times0.001 = 0.006$, to $9.006$.
    - **Actual:** $f(3.001) = 9.006001$.

    The error, $0.000001$, is tiny compared with the move itself. The smaller the nudge, the better the prediction.

How to read the sign and size of a derivative:

| $f'(x)$ | Nudging $x$ up makes $f$… |
|---|---|
| large positive | go up fast |
| small positive | go up slowly |
| $0$ | stay (almost) put: a flat spot, such as a minimum |
| negative | go down |

### Why training needs this

A model's **loss** measures how wrong it is ([M1.6](functions.md#m16-sums-and-products-as-loops)). Training adjusts each weight $w$ to make the loss $L$ smaller. The derivative $dL/dw$ says which way to go:

- In the example of [M4.6](#m46-computation-graphs-and-backprop-by-hand), $dL/dw = -0.159$ at $w = 0.8$.
- Negative means "increase $w$ and the loss goes down". Predicted change for $w \to 0.81$: $-0.159\times0.01 = -0.0016$.
- Actual: the loss goes from $0.07233$ to $0.07076$, a change of $-0.0016$ ✓.

Moving every weight a little in the downhill direction, over and over, is **gradient descent**, the subject of [M5](gradients.md).

### Numerical derivatives in Python

You can estimate any derivative by doing exactly what the definition says: nudge and measure.

```python
def f(x):
    return x ** 2

def slope(f, x, h):
    return (f(x + h) - f(x)) / h            # rise over run across a small step h

for h in [1, 0.1, 0.01, 0.001]:
    print(h, slope(f, 3.0, h))
# 1 7.0
# 0.1 6.100000000000012
# 0.01 6.009999999999849
# 0.001 6.000999999999479
```

Stepping both ways, $\dfrac{f(x+h) - f(x-h)}{2h}$, is much more accurate for the same $h$ (the errors of the two sides cancel). This **centered difference** is what people use in practice:

```python
import math

def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)  # centered: step both ways

print(derivative(lambda x: x ** 3, 2.0))                        # 12.00000000021184   rule: 3x² = 12
print(derivative(math.exp, 1.0), math.e)                        # 2.718281828517632 2.718281828459045
print(derivative(math.log, 2.0))                                # 0.5000000000088267   rule: 1/x = 0.5
print(derivative(lambda x: x * math.exp(x), 1.0), 2 * math.e)   # 5.436563657124082 5.43656365691809
```

The comments preview the rules of the next section.

!!! llm "Where this shows up in LLMs"
    - **Gradient checking.** When you write a layer's derivative by hand, you test it against this numerical estimate ([§2.7](../math/calculus.md#27-numerical-gradient-checking)).
    - **Why not train this way?** GPT-2 small has 124 million weights. Nudging each one separately would cost 124 million forward passes *per training step*. Backpropagation ([M4.6](#m46-computation-graphs-and-backprop-by-hand)) gets all 124 million derivatives for the cost of about two extra passes ([§7.1](../nn/backprop.md#71-computation-graphs)).

!!! question "Check yourself"
    1. $f(2) = 5$ and $f'(2) = -3$. Estimate $f(2.01)$.
    2. A loss has $dL/dw = 4$. Should $w$ go up or down to lower the loss?

??? success "Answers"
    1. $5 + (-3)\times0.01 = 4.97$.
    2. Down. A positive derivative means increasing $w$ increases the loss.

---

## M4.3 The rules you need

**You rarely compute a derivative from the definition. Five facts and three combining rules cover nearly everything in this course.**

### The basic derivatives

| Function | Derivative | Check with numbers |
|---|---|---|
| a constant $c$ | $0$ | a flat line has slope 0 |
| $x^n$ (the **power rule**) | $n\,x^{n-1}$ | $x^3$ at 2: $3\cdot2^2 = 12$ (numerically 12.0000) |
| $e^x$ | $e^x$ | at 1: $e = 2.718$ (numerically 2.71828) |
| $\log x$ | $1/x$ | at 2: $0.5$ (numerically 0.50000) |
| $\text{ReLU}(z) = \max(0, z)$ | $0$ for $z < 0$, $1$ for $z > 0$ | flat on the left, slope 1 on the right |

Two of these deserve a comment.

- **$e^x$ is its own derivative.** At every point, the slope of $e^x$ equals its height. That property is what makes $e$ special ([M1.3](functions.md#m13-powers-and-the-exponential-function)), and it makes the softmax easy to differentiate.
- **ReLU has a kink at 0**, where the slope jumps from 0 to 1. Libraries simply use 0 there.

### Combining functions

| Rule | Formula | In words |
|---|---|---|
| constant multiple | $(c\,f)' = c\,f'$ | constants come along for the ride |
| sum | $(f + g)' = f' + g'$ | differentiate term by term |
| product | $(f\,g)' = f'\,g + f\,g'$ | each factor takes a turn being differentiated |
| chain | $f(g(x))' = f'(g(x))\cdot g'(x)$ | next section |

!!! example "Worked example: a polynomial"
    $f(x) = 3x^2 + 2x + 1$.

    **Step 1 · Term by term** (sum rule): the derivatives of $3x^2$, $2x$ and $1$.

    **Step 2 · Each term** (constant multiple and power rules): $3\cdot2x = 6x$, then $2\cdot1 = 2$, then $0$.

    **Step 3 · Add:** $f'(x) = 6x + 2$. At $x = 1$: $f'(1) = 8$. Numerically, $(f(1.001) - f(1))/0.001 = 8.003$ ✓.

!!! example "Worked example: a product"
    $f(x) = x\,e^x$. Take $x$ and $e^x$ as the two factors, with derivatives $1$ and $e^x$:

    $$
    f'(x) = 1\cdot e^x + x\cdot e^x = (1 + x)\,e^x .
    $$

    At $x = 1$: $2e = 5.437$. The code above got 5.43656 ✓.

??? proof "Why the product rule has two terms (optional)"
    Picture $f\cdot g$ as the area of a rectangle with sides $f$ and $g$.

    **Step 1 · Nudge $x$.** The sides grow by small amounts $\Delta f \approx f'h$ and $\Delta g \approx g'h$.

    **Step 2 · The new area** is $(f + \Delta f)(g + \Delta g) = fg + f\,\Delta g + g\,\Delta f + \Delta f\,\Delta g$.

    **Step 3 · The change in area** is two thin strips, $f\,\Delta g + g\,\Delta f$, plus a tiny corner, $\Delta f\,\Delta g$. The corner is a small number times a small number, so it vanishes faster than $h$.

    **Step 4 · Divide by $h$ and shrink it:** $(fg)' = f\,g' + g\,f'$. $\blacksquare$

!!! question "Check yourself"
    1. Differentiate $2x^3 - 5x + 1$ and evaluate at $x = 2$.
    2. Differentiate $4e^x + \log x$.

??? success "Answers"
    1. $6x^2 - 5$, which is $24 - 5 = 19$ at $x = 2$.
    2. $4e^x + 1/x$.

---

## M4.4 The chain rule

**When functions are chained, their slopes multiply.**

Think of gears. If $u$ turns 3 times as fast as $x$, and $y$ turns 2 times as fast as $u$, then $y$ turns $3\times2 = 6$ times as fast as $x$.

In terms of nudges: a nudge $\Delta x$ becomes $\Delta u \approx \frac{du}{dx}\Delta x$ after the first function, then $\Delta y \approx \frac{dy}{du}\Delta u$ after the second. Put together, $\Delta y \approx \frac{dy}{du}\cdot\frac{du}{dx}\cdot\Delta x$.

!!! theorem "The chain rule"
    If $y$ depends on $u$, and $u$ depends on $x$:

    $$
    \frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx} .
    $$

    In function notation, for $y = f(g(x))$: $\quad y' = f'(g(x))\cdot g'(x)$. The outer slope is measured at the inner value $u = g(x)$.

<div class="fig" data-fig="m4-chain"></div>

!!! example "Worked example 1: $y = (3x + 1)^2$ at $x = 1$"
    **Step 1 · Name the inside.** $u = 3x + 1$, so $y = u^2$.

    **Step 2 · Each local slope.** $\dfrac{du}{dx} = 3$ and $\dfrac{dy}{du} = 2u$.

    **Step 3 · Evaluate at the point.** At $x = 1$, $u = 4$, so $\dfrac{dy}{du} = 8$.

    **Step 4 · Multiply.** $\dfrac{dy}{dx} = 8\times3 = 24$.

    **Check by expanding first:** $y = 9x^2 + 6x + 1$, so $y' = 18x + 6 = 24$ at $x = 1$ ✓. Numerically, $\big((3\cdot1.001 + 1)^2 - 16\big)/0.001 = 24.009$ ✓.

!!! example "Worked example 2: $y = e^{-x}$"
    Inside $u = -x$, with $\dfrac{du}{dx} = -1$. Outside $y = e^u$, with $\dfrac{dy}{du} = e^u$. Multiply:

    $$
    \frac{d}{dx}e^{-x} = e^{-x}\cdot(-1) = -e^{-x} .
    $$

    At $x = 0$ that is $-1$. Numerically, $(e^{-0.001} - 1)/0.001 = -0.9995$ ✓.

Longer chains work the same way: **multiply all the local slopes along the chain.** For $x \to u \to v \to y$, $\dfrac{dy}{dx} = \dfrac{dy}{dv}\cdot\dfrac{dv}{du}\cdot\dfrac{du}{dx}$.

!!! key "Key idea"
    The chain rule turns one hard derivative into several easy ones. Each step of a computation only needs to know its own local slope; the total is their product.

!!! llm "Where this shows up in LLMs"
    - A deep network is a long chain: layer after layer. **Backpropagation** is the chain rule applied along it, from the loss back to every weight ([§7.1](../nn/backprop.md#71-computation-graphs)).
    - A product of many slopes can explode (slopes above 1) or vanish (slopes below 1). This is the **vanishing / exploding gradient** problem that shaped modern architectures ([§8.1](../nn/training.md#81-vanishing-and-exploding-gradients)). Pick the sigmoid chain in the figure to see a nudge shrink.

!!! question "Check yourself"
    1. Differentiate $(x^2 + 1)^3$ and evaluate at $x = 1$.
    2. Differentiate $\log(1 + x^2)$ and evaluate at $x = 1$.

??? success "Answers"
    1. Inside $u = x^2 + 1$ ($u' = 2x$), outside $u^3$ (slope $3u^2$). Product: $3(x^2 + 1)^2\cdot2x$. At $x = 1$: $3\cdot4\cdot2 = 24$.
    2. Inside $u = 1 + x^2$, outside $\log u$ (slope $1/u$). Product: $\dfrac{2x}{1 + x^2}$, which is $2/2 = 1$ at $x = 1$.

---

## M4.5 The derivative of the sigmoid

**The sigmoid's slope has a famously neat form: $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$. It is never more than 0.25.**

Recall the sigmoid from [M1.5](functions.md#m15-squashing-functions-sigmoid-tanh-relu): $\sigma(z) = \dfrac{1}{1 + e^{-z}}$, which squashes any number into $(0, 1)$.

| $z$ | $-5$ | $-2$ | $0$ | $2$ | $5$ |
|---|---|---|---|---|---|
| $\sigma(z)$ | $0.0067$ | $0.119$ | $0.5$ | $0.881$ | $0.9933$ |
| $\sigma'(z) = \sigma(1 - \sigma)$ | $0.0066$ | $0.105$ | $0.25$ | $0.105$ | $0.0066$ |

Check one: at $z = 2$, $0.881\times(1 - 0.881) = 0.881\times0.119 = 0.105$. Numerically, $(\sigma(2.001) - \sigma(2))/0.001 = 0.105$ ✓.

What the table says (select $\sigma(x)$ in the figure at the top to see it):

- The slope is largest, $0.25$, in the middle, at $z = 0$.
- Far out on either side the curve is flat and the slope is nearly 0. The sigmoid **saturates**: nudging the input barely changes the output.
- The slope is written in terms of the output. If the forward pass already computed $a = \sigma(z)$, the slope is just $a(1 - a)$: no new exponentials needed.

??? proof "Deriving $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ with the chain rule (optional)"
    **Step 1 · Write it as a power.** $\sigma(z) = (1 + e^{-z})^{-1}$. The inside is $u = 1 + e^{-z}$; the outside is $u^{-1}$.

    **Step 2 · Local slopes.** Outside: by the power rule, $\dfrac{d}{du}u^{-1} = -u^{-2}$. Inside: $\dfrac{du}{dz} = -e^{-z}$ (worked example 2 of M4.4; the 1 is a constant).

    **Step 3 · Multiply** (chain rule):

    $$
    \sigma'(z) = -(1 + e^{-z})^{-2}\cdot(-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} .
    $$

    **Step 4 · Split into two factors:**

    $$
    \sigma'(z) = \frac{1}{1 + e^{-z}}\cdot\frac{e^{-z}}{1 + e^{-z}} .
    $$

    **Step 5 · Recognize them.** The first factor is $\sigma(z)$. The second is $\dfrac{(1 + e^{-z}) - 1}{1 + e^{-z}} = 1 - \sigma(z)$. $\blacksquare$

!!! llm "Where this shows up in LLMs"
    - Every sigmoid in a chain multiplies the gradient by at most $0.25$. Ten of them shrink it by at least $4^{10}\approx 10^6$. That's a big reason modern networks use ReLU-like activations in their hidden layers ([§6.3](../nn/mlp.md#63-activation-functions)).
    - The sigmoid lives on inside **SiLU**, $z\,\sigma(z)$, the activation inside the feed-forward layers of Llama-style models. Its derivative comes from the product rule ([§6.3](../nn/mlp.md#63-activation-functions)).

!!! question "Check yourself"
    1. $\sigma(z) = 0.9$ for some $z$. What is $\sigma'(z)$, without computing $z$?
    2. Using the chain rule, what is the derivative of $\sigma(2x)$ at $x = 0$?

??? success "Answers"
    1. $0.9\times0.1 = 0.09$.
    2. Inside $u = 2x$ (slope 2), outside $\sigma(u)$ (slope $\sigma(u)(1 - \sigma(u)) = 0.25$ at $u = 0$). Product: $0.5$.

---

## M4.6 Computation graphs and backprop by hand

**Break a big formula into small steps and draw them as a graph. Compute the values forward, then the derivatives backward, multiplying by one local slope per step.**

Take one neuron with one weight, and a squared-error loss:

$$
L = \big(\sigma(w\,x + b) - y\big)^2 ,
$$

with input $x = 1.5$, weight $w = 0.8$, bias $b = -0.2$ and target $y = 1$. The model's prediction is $\sigma(wx + b)$, and $L$ measures how far it is from the target.

### The forward pass

Split the formula into one operation per step, and compute left to right:

| Step | Operation | Value |
|---|---|---|
| 1 | $u = w\cdot x$ | $0.8\times1.5 = 1.2$ |
| 2 | $z = u + b$ | $1.2 - 0.2 = 1.0$ |
| 3 | $a = \sigma(z)$ | $\sigma(1) = 0.7311$ (the prediction) |
| 4 | $e = a - y$ | $0.7311 - 1 = -0.2689$ (the error) |
| 5 | $L = e^2$ | $0.0723$ (the loss) |

These steps form a **computation graph**: each value is a node, and arrows show which values were used to compute which.

<div class="fig" data-fig="m4-backprop"></div>

### The backward pass

Now we want $\dfrac{\partial L}{\partial w}$: how much the loss changes when we nudge $w$.

!!! recall "A new symbol: ∂"
    $L$ depends on several numbers ($w$, $b$, …). The **partial derivative** $\dfrac{\partial L}{\partial w}$ (read "partial L, partial w") is the derivative of $L$ when you nudge **only** $w$ and hold everything else fixed. It is computed exactly like an ordinary derivative. [M5](gradients.md) collects all of them into a gradient.

Go backward through the steps. At each one, multiply the gradient arriving from the right by that step's **local slope**:

| Step (backward) | Local slope | Gradient of $L$ |
|---|---|---|
| start | $\partial L/\partial L = 1$ | $1$ |
| $L = e^2$ | $2e = -0.5379$ | $\partial L/\partial e = 1\times(-0.5379) = -0.5379$ |
| $e = a - y$ | $1$ | $\partial L/\partial a = -0.5379$ |
| $a = \sigma(z)$ | $a(1 - a) = 0.7311\times0.2689 = 0.1966$ | $\partial L/\partial z = -0.5379\times0.1966 = -0.1058$ |
| $z = u + b$ | $1$ for $u$, $1$ for $b$ | $\partial L/\partial u = -0.1058$, $\ \partial L/\partial b = -0.1058$ |
| $u = w\cdot x$ | $x = 1.5$ for $w$ | $\partial L/\partial w = -0.1058\times1.5 = -0.1586$ |

That is the chain rule ([M4.4](#m44-the-chain-rule)), organized so that every local slope is used once:

$$
\frac{\partial L}{\partial w} = \underbrace{\frac{\partial L}{\partial e}}_{2e}\cdot\underbrace{\frac{\partial e}{\partial a}}_{1}\cdot\underbrace{\frac{\partial a}{\partial z}}_{a(1-a)}\cdot\underbrace{\frac{\partial z}{\partial u}}_{1}\cdot\underbrace{\frac{\partial u}{\partial w}}_{x}
= (-0.5379)(1)(0.1966)(1)(1.5) = -0.1586 .
$$

Three patterns cover almost every step of every network:

| Operation | Backward rule |
|---|---|
| **add**, $z = u + b$ | passes the gradient through unchanged to both inputs |
| **multiply**, $u = w\cdot x$ | each input gets the gradient times the *other* input |
| **a function**, $a = \sigma(z)$ | multiplies the gradient by the function's local slope |

Note the multiply rule: to get $\partial L/\partial w$ you need $x$, a value from the forward pass. That's why training keeps the forward values in memory until the backward pass is done.

**Check with PyTorch**, which does all of this automatically:

```python
import torch

x, y = torch.tensor(1.5), torch.tensor(1.0)
w = torch.tensor(0.8, requires_grad=True)     # ask PyTorch to track gradients
b = torch.tensor(-0.2, requires_grad=True)

L = (torch.sigmoid(w * x + b) - y) ** 2      # forward pass
L.backward()                                  # backward pass: the chain rule, automated

print(L.item())                               # 0.07232947647571564
print(w.grad.item(), b.grad.item())           # -0.15863126516342163 -0.10575417429208755
```

Both gradients are negative, so increasing $w$ and $b$ slightly lowers the loss: the prediction $0.73$ moves toward the target 1. Turning that into an update rule is [M5](gradients.md).

!!! llm "Where this shows up in LLMs"
    This is **backpropagation**, exactly. An LLM's computation graph has billions of nodes instead of nine, and its operations work on whole matrices instead of single numbers, but every training step does the same thing: a forward pass to get the loss, then one backward pass that hands every weight its $\partial L/\partial w$ ([§7.1–7.2](../nn/backprop.md#72-backprop-by-hand)). In PyTorch that is the line `loss.backward()`. Chapter 7 writes $\partial L/\partial v$ more compactly as $\bar v$, and has you build the engine yourself.

!!! question "Check yourself"
    1. In the example, what is $\partial L/\partial x$? (Use the multiply rule.)
    2. If a value is used by two later steps, its gradient gets a contribution from each. Should they be added or multiplied?

??? success "Answers"
    1. $\partial L/\partial u\times w = -0.1058\times0.8 = -0.0846$.
    2. Added: each path's effect on $L$ adds up. (Within one path, slopes multiply; across paths, contributions add. [Ch. 7 §7.2](../nn/backprop.md#72-backprop-by-hand) calls this "branches accumulate".)

---

## Key takeaways

- The **derivative** $f'(x) = \lim_{h\to0}\frac{f(x+h) - f(x)}{h}$ is the slope of the curve at $x$: the slope of the tangent line.
- It is a **sensitivity**: $f(x + h) \approx f(x) + f'(x)\,h$. Its sign says which way to nudge the input to lower the output.
- You can always **estimate** it numerically: `(f(x + h) - f(x - h)) / (2 * h)`.
- The rules: constants vanish, $(x^n)' = nx^{n-1}$, $(e^x)' = e^x$, $(\log x)' = 1/x$; sums term by term; products $f'g + fg'$.
- The **chain rule**: through a chain of functions, slopes multiply, $\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}$.
- $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 0.25$: sigmoids saturate and shrink gradients.
- **Backpropagation** = a forward pass for the values, then a backward pass that multiplies local slopes from the loss back to every weight. Add passes gradients through, multiply swaps in the other input, functions multiply by their slope.

## Practice

1. Differentiate: (a) $4x^3 - 2x$, and evaluate at $x = 1$; (b) $5e^x + \log x$; (c) $x^2 e^x$.
2. $f(x) = x^3$. Use $f'(2)$ to estimate $f(2.01)$, then compare with the exact value.
3. Use the chain rule: (a) the derivative of $e^{3x}$; (b) the slope of $\sigma(wx + b)$ with respect to $w$, at $w = 2$, $x = 1$, $b = -1$.
4. A loss is $L(w) = (w - 3)^2$. Compute $dL/dw$ at $w = 1$. Should $w$ go up or down? Predict the change in $L$ if $w$ goes to $1.1$, and check it.
5. Backprop by hand on $L = (w\,x + b - y)^2$ with $x = 2$, $w = 1$, $b = 0.5$, $y = 3$. Write the forward steps ($z = wx + b$, $e = z - y$, $L = e^2$), then find $\partial L/\partial w$ and $\partial L/\partial b$.
6. Write a short Python check that $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ at $z = -1$, $0$ and $3$, using the centered difference.

??? success "Solutions"
    1. (a) $12x^2 - 2$, which is $10$ at $x = 1$. (b) $5e^x + 1/x$. (c) Product rule with factors $x^2$ and $e^x$: $2x\,e^x + x^2e^x = (2x + x^2)\,e^x$.
    2. $f'(x) = 3x^2$, so $f'(2) = 12$. Estimate: $8 + 12\times0.01 = 8.12$. Exact: $2.01^3 = 8.120601$. Off by only $0.0006$.
    3. (a) Inside $3x$ (slope 3), outside $e^u$ (slope $e^u$): $3e^{3x}$. (b) Inside $u = wx + b$, whose slope with respect to $w$ is $x$; outside $\sigma(u)$, slope $\sigma(u)(1 - \sigma(u))$. At these numbers $u = 1$, so the answer is $0.7311\times0.2689\times1 = 0.1966$.
    4. $dL/dw = 2(w - 3) = -4$ at $w = 1$. Negative, so increase $w$. Predicted change: $-4\times0.1 = -0.4$. Exact: $L(1.1) - L(1) = 3.61 - 4 = -0.39$ ✓.
    5. Forward: $z = 2.5$, $e = -0.5$, $L = 0.25$. Backward: $\partial L/\partial e = 2e = -1$; $\partial L/\partial z = -1$ (subtracting $y$ has slope 1); $\partial L/\partial w = -1\times x = -2$; $\partial L/\partial b = -1$. Check: $w = 1.01$ gives $L = 0.2304$, a change of $-0.0196\approx-2\times0.01$ ✓.
    6. Code:

        ```python
        import math

        def sigmoid(z):
            return 1 / (1 + math.exp(-z))

        def derivative(f, x, h=1e-5):
            return (f(x + h) - f(x - h)) / (2 * h)

        for z in [-1.0, 0.0, 3.0]:
            s = sigmoid(z)
            print(z, round(derivative(sigmoid, z), 6), round(s * (1 - s), 6))
        # -1.0 0.196612 0.196612
        # 0.0 0.25 0.25
        # 3.0 0.045177 0.045177
        ```

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 2 §2.1–2.2](../math/calculus.md#22-the-chain-rule) (the derivative as the best linear approximation, the chain rule with proof, the quotient rule) · [Ch. 2, the sigmoid](../math/calculus.md#the-sigmoid) · [Ch. 2 §2.7](../math/calculus.md#27-numerical-gradient-checking) (why centered differences are more accurate) · [Ch. 7](../nn/backprop.md) (backprop at scale, and an autograd engine in 100 lines).
    - **Math in Depth:** [Derivatives](../math-in-depth/calculus/derivatives.md) (every rule with its proof, worked ML examples) · [The chain rule and computational graphs](../math-in-depth/multivariable/chain-rule.md) (Jacobians, forward vs reverse mode, a neuron by hand).
    - **Watch:** 3Blue1Brown, [*Essence of Calculus*](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr), Ch. 1–4, and [Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) (the chain rule inside a network).
    - **Read:** Karpathy, [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b): why doing it by hand once pays off.
