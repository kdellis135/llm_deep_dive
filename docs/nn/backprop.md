---
seo_title: "Backpropagation & Autograd, Derived and Coded"
description: "Backpropagation from first principles: computation graphs, reverse-mode autodiff, a micrograd autograd engine line by line, matrix backprop with proof, and how PyTorch autograd works."
level: core
time: "90 min + the video"
---

# 7. Backpropagation & Autograd

!!! abstract "In this chapter"
    **You'll learn**

    - draw any computation as a graph and run backprop on it by hand
    - explain why reverse mode (backprop) beats forward mode when there is one loss and billions of parameters
    - read a complete scalar autograd engine (micrograd), line by line
    - use the matrix form of backprop for an MLP, and the backward rule of every common op (matmul, broadcast, softmax, LayerNorm, embedding lookup)
    - explain why training costs about 3× a forward pass ($6N$ FLOPs per token), and what activation memory and gradient checkpointing are
    - map micrograd's ideas onto PyTorch autograd

    **Why it matters:** backprop is the algorithm that makes it possible to train a trillion-parameter model. If you can derive the backward pass of a layer yourself, you'll be able to debug training, read kernels, and understand every memory and compute estimate in Part IV.

!!! prereq "Before you start"
    - [M4.4 The chain rule](../essentials/derivatives.md#m44-the-chain-rule) and [M4.6 Computation graphs and backprop by hand](../essentials/derivatives.md#m46-computation-graphs-and-backprop-by-hand): this chapter starts exactly where M4.6 stops.
    - [M3.4 Matrix multiplication](../essentials/matrices.md#m34-matrix-multiplication) and [M3.5 The transpose](../essentials/matrices.md#m35-the-transpose): shapes and FLOP counts for §7.4–7.6.
    - [M5.7 A first look at the Jacobian](../essentials/gradients.md#m57-a-first-look-at-the-jacobian): one matrix of partial derivatives per layer.
    - [M8.6 The gradient that trains every LLM](../essentials/information.md#m86-the-gradient-that-trains-every-llm-mathbfp-mathbfy): the output error $\mathbf{p}-\mathbf{y}$.
    - [Ch. 6](mlp.md): the MLP of Definition 6.1 and the activation derivatives.
    - Optional, for the full derivations: [§2.4 Jacobians and vector–Jacobian products](../math/calculus.md#24-jacobians-and-the-multivariate-chain-rule).

!!! watch "Watch (the core video of this site)"
    Andrej Karpathy, *The spelled-out intro to neural networks and backpropagation: building micrograd* (2.5 h). Build it along with him: it is the code of §7.3.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/VMj-3S1tku0" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [Backpropagation, intuitively](https://www.youtube.com/watch?v=Ilg3gGewQ5U) and [Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8): the picture first, then the chain rule.
    - StatQuest, [Neural Networks Pt. 2: Backpropagation Main Ideas](https://www.youtube.com/watch?v=IN2XmBhILt4): a gentle, slow walk through one gradient.
    - Karpathy, [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI): manual backprop through a whole MLP with BatchNorm.
    - Reading: C. Olah, [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) (forward vs reverse mode, with pictures); Karpathy, [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b); Stanford [CS231n notes on backprop](https://cs231n.github.io/optimization-2/).
    - **MIT lectures:** 6.036 [L06 Neural networks](https://www.youtube.com/watch?v=N0uGnAfXUes) · 18.065 [L27 Backpropagation](https://www.youtube.com/watch?v=lZrIPRnoGQQ) · 15.773 [Training deep NNs](https://www.youtube.com/watch?v=3Lr8nVUDCpk).

---

## 7.1 Computation graphs

**Any calculation is a chain of small steps. Draw the steps as a graph, and the chain rule becomes a walk backward through it.**

Any computation built from primitive operations is a **directed acyclic graph (DAG)**: nodes are values, edges say "this value was used to compute that one". The loss is the final node. For example,

$$
e = a\cdot b,\qquad d = e + c,\qquad \mathcal{L} = \tanh(d).
$$

Step through it below: first the forward pass fills in the values, then the backward pass fills in the gradients.

<div class="fig" data-fig="c7-graph"></div>

Each primitive knows its **local derivative**: how its output changes when one input changes.

| Operation | Local derivatives |
|---|---|
| $e = a\cdot b$ | $\partial e/\partial a = b$, $\ \partial e/\partial b = a$ |
| $d = e + c$ | $\partial d/\partial e = 1$, $\ \partial d/\partial c = 1$ |
| $\mathcal{L} = \tanh(d)$ | $\partial\mathcal{L}/\partial d = 1-\tanh^2d$ |

The chain rule (Thm 2.4, [M4.4](../essentials/derivatives.md#m44-the-chain-rule)) says the derivative of the output with respect to any node is the **sum over all paths** from that node to the output of the **product of local derivatives** along each path. For $a$ there is one path, $a\to e\to d\to\mathcal{L}$, so $\partial\mathcal{L}/\partial a = b\cdot1\cdot(1-\tanh^2 d)$.

There are two ways to organize that sum:

| | **Forward mode** | **Reverse mode** (backprop) |
|---|---|---|
| fixes | one *input* $x$ | the *output* $\mathcal{L}$ |
| pushes | $\partial(\cdot)/\partial x$ forward through the graph | $\partial\mathcal{L}/\partial(\cdot)$ backward through the graph |
| one pass gives | derivatives of every output w.r.t. *one* input | derivative of *one* output w.r.t. *every* input |
| passes for a net with $10^9$ parameters | $10^9$ | **1** |

A neural network has one scalar output (the loss) and $10^9$+ inputs (the parameters), so reverse mode is the right choice by a factor of $10^9$. **Backpropagation is reverse-mode automatic differentiation** applied to a neural network ([Rumelhart, Hinton & Williams, 1986](https://www.nature.com/articles/323533a0); for the general theory see [Baydin et al., 2018](https://arxiv.org/abs/1502.05767)).

How expensive is that one backward pass? Only a few times the forward pass:

!!! theorem "Theorem 7.1 (Cheap gradient principle)"
    For any program computing a scalar $f(\mathbf{x})$ from primitives whose local derivatives cost $O(1)$ times the primitive itself, reverse mode computes the full gradient $\nabla f$ at cost at most a small constant (≈ 2–4) times the cost of evaluating $f$, **independent of the number of inputs**.

??? proof "Proof sketch (optional)"
    **Step 1 · One visit per node.** Reverse mode visits each node once, in reverse topological order (outputs before the things they were computed from).

    **Step 2 · One multiply-add per edge.** At node $v$ with incoming gradient $\bar v = \partial\mathcal{L}/\partial v$, it adds $\bar v\cdot\partial v/\partial u$ into $\bar u$ for each parent $u$. That's one multiply-add per edge of the graph.

    **Step 3 · Compare with the forward pass.** The forward pass already spent at least one operation per edge. So the backward pass is a constant multiple of the forward pass. The constant depends on the primitives: for a matmul it is exactly 2 (§7.6). $\blacksquare$

## 7.2 Backprop by hand

Take $a = 2$, $b = -3$, $c = 10$ in the graph above: the numbers the figure shows.

**Forward:** $e = -6$, $d = 4$, $\mathcal{L} = \tanh4\approx0.99933$.

**Backward**, from the output, writing $\bar v$ for $\partial\mathcal{L}/\partial v$ (read "v-bar": how much the loss changes per unit change of $v$):

| Node | Rule | Value |
|---|---|---|
| $\bar{\mathcal{L}}$ | seed | $1$ |
| $\bar d$ | $\bar{\mathcal{L}}\cdot(1-\tanh^2d)$ | $1-0.99933^2\approx0.001341$ |
| $\bar e,\ \bar c$ | $+$ passes the gradient through unchanged | $0.001341$ each |
| $\bar a$ | $\bar e\cdot b$ | $-0.004023$ |
| $\bar b$ | $\bar e\cdot a$ | $0.002682$ |

Check $\bar a$ numerically: $\tanh(2.0001\cdot(-3)+10) - \tanh(4)\approx -4.0\times10^{-7}$, divided by $10^{-4}$ that's $\approx-0.00402$. ✓.

Three patterns cover nearly everything:

| Pattern | Rule | Consequence |
|---|---|---|
| **Add distributes** | $+$ copies the incoming gradient to every input | residual connections pass gradients through untouched (Ch. 8) |
| **Multiply swaps** | $\bar a$ gets $\bar e$ times the *other* input | the forward pass must **save its inputs** for the backward pass, which is why activations dominate training memory (§7.7) |
| **Branches accumulate** | if a value is used twice, its gradient is the **sum** of the gradients from both uses (the sum over paths) | in code that's `+=`, never `=` (switch the figure to the branching example) |

!!! question "Check yourself"
    1. In $\mathcal{L} = a\cdot b$ with $a = 4$, $b = 5$, what are $\bar a$ and $\bar b$?
    2. In $\mathcal{L} = x\cdot x$ with $x = 3$, what is $\bar x$, and which pattern gives it?
    3. Why must the forward pass of $e = a\cdot b$ keep $a$ and $b$ in memory?

??? success "Answers"
    1. Multiply swaps: $\bar a = b = 5$ and $\bar b = a = 4$.
    2. $x$ is used twice; each use contributes $x = 3$, so $\bar x = 3+3 = 6 = 2x$. Branches accumulate.
    3. The backward pass needs $\bar a = \bar e\cdot b$ and $\bar b = \bar e\cdot a$: the inputs themselves.

## 7.3 A complete autograd engine in about 100 lines

**An autograd engine is the backward walk of §7.2, automated: every value remembers how it was made and how to pass a gradient back.**

Here is the whole engine. Each `Value` stores four things:

- its `data` (the number) and its `grad` (filled in by the backward pass);
- its parents `_prev` (the values it was computed from);
- a closure `_backward` that applies its **local** chain rule.

`backward()` sorts the graph topologically and calls the closures in reverse.

```python
--8<-- "code/micrograd.py:value"
```

Things to notice:

1. **Every `_backward` uses `+=`.** That's the "branches accumulate" rule. It's also why PyTorch accumulates into `.grad` and you must call `zero_grad()` each step.
2. **Topological order** guarantees that when `v._backward()` runs, `v.grad` is already complete: every node that consumes `v` comes later in `topo`, so it was processed earlier in the reversed loop.
3. **Derived ops** (`-`, `/`) reuse primitives, so their gradients come for free.

A neuron, a layer and an MLP are a few lines on top:

```python
--8<-- "code/micrograd.py:nn"
```

And training is the three-step loop you'll see in every training script on this site: **zero grads, backward, step.**

```python
--8<-- "code/micrograd.py:train"
```

The test suite builds the same expression in micrograd and in PyTorch and checks that the forward values and all gradients agree to $10^{-9}$, and that this MLP drives its loss below 0.01.

## 7.4 Backprop in matrix form

**Real networks do the same walk, but one whole layer at a time: one matrix product per layer instead of one Python object per number.**

Scalar graphs are great for understanding but far too slow. Real networks run backprop on **tensors**, with one vector–Jacobian product (VJP) per layer. For the MLP of Definition 6.1 on one example, define the **error signal**

$$
\boldsymbol\delta^{(\ell)} = \frac{\partial\mathcal{L}}{\partial\mathbf{z}^{(\ell)}},
$$

the gradient of the loss with respect to layer $\ell$'s pre-activations $\mathbf{z}^{(\ell)}$: "how much would the loss change if this neuron's weighted sum moved a little?"

!!! theorem "Theorem 7.2 (Backpropagation equations)"
    With $\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)}$, $\mathbf{h}^{(\ell)} = \phi(\mathbf{z}^{(\ell)})$, and softmax-cross-entropy on the output logits $\mathbf{z}^{(L)}$:

    $$
    \begin{aligned}
    \boldsymbol\delta^{(L)} &= \mathbf{p}-\mathbf{y}, \\
    \boldsymbol\delta^{(\ell)} &= \big(\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)}\big)\odot\phi'(\mathbf{z}^{(\ell)}), \\
    \nabla_{\mathbf{W}^{(\ell)}}\mathcal{L} &= \boldsymbol\delta^{(\ell)}\,\mathbf{h}^{(\ell-1)\top},\qquad \nabla_{\mathbf{b}^{(\ell)}}\mathcal{L} = \boldsymbol\delta^{(\ell)}.
    \end{aligned}
    $$

| Line | In words |
|---|---|
| $\boldsymbol\delta^{(L)} = \mathbf{p}-\mathbf{y}$ | the output error is prediction minus target (§6.7) |
| $\boldsymbol\delta^{(\ell)} = (\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)})\odot\phi'(\mathbf{z}^{(\ell)})$ | send the error back through the transposed weights, then multiply each entry ($\odot$) by the activation's slope |
| $\nabla_{\mathbf{W}^{(\ell)}}\mathcal{L} = \boldsymbol\delta^{(\ell)}\mathbf{h}^{(\ell-1)\top}$ | a weight's gradient = error at its output × activity at its input (an outer product, same shape as $\mathbf{W}^{(\ell)}$) |
| $\nabla_{\mathbf{b}^{(\ell)}}\mathcal{L} = \boldsymbol\delta^{(\ell)}$ | a bias's gradient is just the error |

!!! example "Worked example: a 2-2-2 network"
    Input $\mathbf{x} = (1, 2)$, ReLU hidden layer with $\mathbf{W}^{(1)} = \begin{pmatrix}1&-1\\0.5&0.5\end{pmatrix}$, $\mathbf{b}^{(1)} = (0, -1)$; output layer $\mathbf{W}^{(2)} = \begin{pmatrix}1&2\\-1&1\end{pmatrix}$, $\mathbf{b}^{(2)} = \mathbf{0}$; the correct class is the second, $\mathbf{y} = (0, 1)$.

    | Step | Computation | Result |
    |---|---|---|
    | forward, layer 1 | $\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}$, $\ \mathbf{h}^{(1)} = \operatorname{ReLU}(\mathbf{z}^{(1)})$ | $\mathbf{z}^{(1)} = (-1, 0.5)$, $\ \mathbf{h}^{(1)} = (0, 0.5)$ |
    | forward, layer 2 | $\mathbf{z}^{(2)} = \mathbf{W}^{(2)}\mathbf{h}^{(1)}$, $\ \mathbf{p} = \softmax(\mathbf{z}^{(2)})$ | $\mathbf{z}^{(2)} = (1, 0.5)$, $\ \mathbf{p} = (0.622, 0.378)$, loss $0.974$ |
    | output error | $\boldsymbol\delta^{(2)} = \mathbf{p}-\mathbf{y}$ | $(0.622, -0.622)$ |
    | output weights | $\boldsymbol\delta^{(2)}\mathbf{h}^{(1)\top}$ | $\begin{pmatrix}0&0.311\\0&-0.311\end{pmatrix}$ |
    | error sent back | $\mathbf{W}^{(2)\top}\boldsymbol\delta^{(2)}$ | $(1.245, 0.622)$ |
    | through ReLU | $\odot\,\phi'(\mathbf{z}^{(1)}) = \odot\,(0, 1)$ | $\boldsymbol\delta^{(1)} = (0, 0.622)$ |
    | hidden weights | $\boldsymbol\delta^{(1)}\mathbf{x}^\top$ | $\begin{pmatrix}0&0\\0.622&1.245\end{pmatrix}$ |

    The first hidden unit was off ($z = -1$), so its whole row of gradients is zero: this is how a "dead ReLU" stops learning. PyTorch's `loss.backward()` gives exactly these numbers.

??? proof "Proof of Theorem 7.2 (optional)"
    **Step 1 · The output layer.** $\boldsymbol\delta^{(L)} = \mathbf{p}-\mathbf{y}$ is Theorem 2.8 (the softmax-cross-entropy gradient).

    **Step 2 · Two Jacobians per layer.** $\mathbf{z}^{(\ell+1)}$ depends on $\mathbf{z}^{(\ell)}$ through $\mathbf{h}^{(\ell)} = \phi(\mathbf{z}^{(\ell)})$. The Jacobian of $\mathbf{z}^{(\ell+1)}$ with respect to $\mathbf{h}^{(\ell)}$ is $\mathbf{W}^{(\ell+1)}$, and that of the elementwise $\phi$ is $\diag(\phi'(\mathbf{z}^{(\ell)}))$.

    **Step 3 · Apply the VJP rule twice.** By $\nabla_\mathbf{x}\mathcal{L} = \mathbf{J}^\top\nabla_\mathbf{y}\mathcal{L}$:

    $$
    \boldsymbol\delta^{(\ell)} = \diag(\phi'(\mathbf{z}^{(\ell)}))\,\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)} = \big(\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)}\big)\odot\phi'(\mathbf{z}^{(\ell)}).
    $$

    (Multiplying by a diagonal matrix is the same as multiplying entry by entry.)

    **Step 4 · The weights.** $z_i^{(\ell)} = \sum_jW_{ij}h_j^{(\ell-1)}+b_i$, so $\partial\mathcal{L}/\partial W_{ij} = \delta_i^{(\ell)}h_j^{(\ell-1)}$: the outer product. And $\partial z_i/\partial b_i = 1$. (This is Theorem 2.6, the linear-layer gradients.) $\blacksquare$

!!! key "Key idea"
    **Read the backward pass as a reversed network.** It runs from output to input: multiply by $\mathbf{W}^\top$ instead of $\mathbf{W}$, and multiply elementwise by $\phi'$ instead of applying $\phi$. Every weight's gradient is "error at its output × activity at its input", a local, Hebbian-looking rule.

**Batched.** Stack $B$ examples as rows ($\mathbf{H}\in\R^{B\times n}$, $\boldsymbol\Delta\in\R^{B\times m}$). Then:

- $\nabla_\mathbf{W}\mathcal{L} = \boldsymbol\Delta^\top\mathbf{H}$, which *sums* the per-example outer products;
- $\nabla_\mathbf{b}\mathcal{L} = \boldsymbol\Delta^\top\mathbf{1}$, the column sums.

Here is the whole backward pass written by hand, checked against autograd in the test suite:

```python
--8<-- "code/backprop.py:mlp"
```

!!! warning "Broadcast in forward ⇒ sum in backward"
    The bias $\mathbf{b}$ is *broadcast* (copied) across the batch in the forward pass, so in the backward pass its gradient is the *sum* over the batch. In general, **if a tensor was broadcast along an axis in the forward pass, sum the gradient along that axis in the backward pass.** "Copy" and "sum" are adjoint (transpose) operations. Forgetting this is the most common bug in hand-written backprop.

!!! question "Check yourself"
    1. $\mathbf{W}^{(\ell)}$ has shape $256\times784$. What shape is $\nabla_{\mathbf{W}^{(\ell)}}\mathcal{L}$, and what shapes are $\boldsymbol\delta^{(\ell)}$ and $\mathbf{h}^{(\ell-1)}$?
    2. With a batch of 32, a bias of shape $(256,)$ is added to a $(32, 256)$ matrix. What does the bias gradient's computation look like?
    3. In the worked example, why is the first row of the hidden-weight gradient zero?

??? success "Answers"
    1. Same as $\mathbf{W}$: $256\times784$. $\boldsymbol\delta^{(\ell)}\in\R^{256}$ and $\mathbf{h}^{(\ell-1)}\in\R^{784}$; their outer product is $256\times784$.
    2. Sum the upstream gradient over the batch axis: `dY.sum(dim=0)`, shape $(256,)$.
    3. That unit's pre-activation was $-1$, so ReLU's slope there is 0 and $\delta^{(1)}_1 = 0$.

## 7.5 Backward rules for the ops in a Transformer

**Every op in a Transformer has a short backward rule. You'll meet them again inside FlashAttention, LayerNorm and embedding layers.**

With upstream gradient $\bar{\mathbf{Y}} = \partial\mathcal{L}/\partial\mathbf{Y}$, always the same shape as $\mathbf{Y}$ (the gradient convention):

| Forward | Backward | Notes |
|---|---|---|
| $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}$, $\ \bar{\mathbf{W}} = \bar{\mathbf{Y}}^\top\mathbf{X}$ | two matmuls, each as costly as the forward |
| $\mathbf{Y} = \mathbf{X} + \mathbf{1}\mathbf{b}^\top$ (broadcast) | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}$, $\ \bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ | sum over broadcast axis |
| $\mathbf{Y} = \phi(\mathbf{X})$ elementwise | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\odot\phi'(\mathbf{X})$ | needs $\mathbf{X}$ (or $\mathbf{Y}$) saved |
| $\mathbf{Y} = \mathbf{A}\odot\mathbf{B}$ | $\bar{\mathbf{A}} = \bar{\mathbf{Y}}\odot\mathbf{B}$, $\ \bar{\mathbf{B}} = \bar{\mathbf{Y}}\odot\mathbf{A}$ | "multiply swaps" |
| $\mathbf{y} = \softmax(\mathbf{x})$ | $\bar{\mathbf{x}} = \mathbf{y}\odot(\bar{\mathbf{y}} - (\bar{\mathbf{y}}^\top\mathbf{y})\mathbf{1})$ | from the softmax Jacobian $\diag(\mathbf{y})-\mathbf{y}\mathbf{y}^\top$ (Thm 2.7) |
| $\ell = -\log\softmax(\mathbf{z})_y$ | $\bar{\mathbf{z}} = \mathbf{p}-\mathbf{y}$ | fused: never backprop through softmax and log separately |
| $\mathbf{Y} = \mathbf{E}[\mathbf{x}]$ (embedding lookup) | $\bar{\mathbf{E}}[x_t] \mathrel{+}= \bar{\mathbf{Y}}_t$ for each $t$ | scatter-add; repeated tokens accumulate |
| $s = \sum_i x_i$, $\ m = \frac1n\sum_i x_i$ | $\bar{\mathbf{x}} = \bar s\,\mathbf{1}$, $\ \bar{\mathbf{x}} = \frac{\bar m}{n}\mathbf{1}$ | reductions broadcast back |
| $\mathbf{Y} = \text{reshape/transpose}(\mathbf{X})$ | inverse reshape/transpose of $\bar{\mathbf{Y}}$ | data movement only |

A quick way to remember the matmul rule: **the shapes force it.** $\bar{\mathbf{W}}$ must have $\mathbf{W}$'s shape $(m, n)$, and the only product of $\bar{\mathbf{Y}}$ $(T, m)$ and $\mathbf{X}$ $(T, n)$ with that shape is $\bar{\mathbf{Y}}^\top\mathbf{X}$.

??? proof "Derivation of the softmax backward rule (optional)"
    **Step 1 · VJP.** $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$ with $\mathbf{J} = \diag(\mathbf{y})-\mathbf{y}\mathbf{y}^\top$, which is symmetric, so $\mathbf{J}^\top = \mathbf{J}$.

    **Step 2 · Multiply out.** $\bar{\mathbf{x}} = \mathbf{y}\odot\bar{\mathbf{y}} - \mathbf{y}(\mathbf{y}^\top\bar{\mathbf{y}}) = \mathbf{y}\odot(\bar{\mathbf{y}}-(\mathbf{y}^\top\bar{\mathbf{y}})\mathbf{1})$.

    **Step 3 · Cost.** It costs $O(n)$, not $O(n^2)$, so the Jacobian is never formed. This is the rule FlashAttention's backward pass uses (Ch. 19). $\blacksquare$

### LayerNorm backward { .optional }

LayerNorm (Ch. 8) computes, over the $d$ features of one vector:

- the mean $\mu = \frac1d\sum x_i$ and variance $\sigma^2 = \frac1d\sum(x_i-\mu)^2$;
- the standardized vector $\hat x_i = (x_i-\mu)/\sqrt{\sigma^2+\epsilon}$ ([M7.4](../essentials/statistics.md#m74-standardization-z-scores-and-layernorm));
- the output $y_i = \gamma_i\hat x_i+\beta_i$, with learned gain $\boldsymbol\gamma$ and bias $\boldsymbol\beta$.

!!! theorem "Proposition 7.3 (LayerNorm gradient)"
    With $\mathbf{g} = \bar{\mathbf{y}}\odot\boldsymbol\gamma$ and $r = (\sigma^2+\epsilon)^{-1/2}$,

    $$
    \bar{\mathbf{x}} = r\Big(\mathbf{g} - \overline{g}\,\mathbf{1} - \hat{\mathbf{x}}\,\overline{g\hat x}\Big),\qquad \overline{g} = \tfrac1d\textstyle\sum_ig_i,\quad \overline{g\hat x} = \tfrac1d\sum_ig_i\hat x_i,
    $$

    and $\bar{\boldsymbol\gamma} = \sum_\text{rows}\bar{\mathbf{y}}\odot\hat{\mathbf{x}}$, $\bar{\boldsymbol\beta} = \sum_\text{rows}\bar{\mathbf{y}}$.

??? proof "Proof (optional)"
    **Step 1 · Write $\hat x_i = (x_i-\mu)r$ and differentiate the statistics.** $\frac{\partial\mu}{\partial x_j} = \frac1d$, and $\frac{\partial\sigma^2}{\partial x_j} = \frac2d(x_j-\mu)$ (the terms from $\partial\mu/\partial x_j$ cancel because $\sum_i(x_i-\mu) = 0$).

    **Step 2 · Differentiate $r$.** $\frac{\partial r}{\partial x_j} = -\frac12r^3\cdot\frac2d(x_j-\mu) = -\frac rd\hat x_j\,r$.

    **Step 3 · Product rule on $\hat x_i$.**

    $$
    \frac{\partial\hat x_i}{\partial x_j} = r\Big(\delta_{ij}-\frac1d\Big) + (x_i-\mu)\frac{\partial r}{\partial x_j} = r\Big(\delta_{ij}-\frac1d-\frac1d\hat x_i\hat x_j\Big).
    $$

    **Step 4 · Contract with the upstream gradient** $g_i = \partial\mathcal{L}/\partial\hat x_i$: $\bar x_j = r\big(g_j - \frac1d\sum_ig_i - \hat x_j\frac1d\sum_ig_i\hat x_i\big)$. $\blacksquare$

    **Interpretation:** the gradient is projected to remove its mean and its component along $\hat{\mathbf{x}}$. Those are exactly the two directions LayerNorm's output is invariant to (shifting $\mathbf{x}$, and scaling it).

```python
--8<-- "code/backprop.py:layernorm"
```

## 7.6 The cost of training: why "6N FLOPs per token"

**Every weight does one multiply-add per token on the way forward, and two on the way back. That's the whole story of training compute.**

Take one linear layer $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ with $\mathbf{X}\in\R^{T\times n}$ ($T$ tokens, $n$ input features) and $\mathbf{W}\in\R^{m\times n}$.

- **Forward:** the matmul costs $2Tmn$ FLOPs (Fact 1.6, [M3.4](../essentials/matrices.md#m34-matrix-multiplication)).
- **Backward:** **two** matmuls of the same size: $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}$ (to keep backpropagating) and $\bar{\mathbf{W}} = \bar{\mathbf{Y}}^\top\mathbf{X}$ (the parameter gradient), so $4Tmn$ FLOPs.

<div class="fig" data-fig="c7-flops"></div>

!!! theorem "Proposition 7.4 (Training FLOPs)"
    For a network dominated by matmuls with $N$ parameters, a forward pass costs about $2N$ FLOPs per token and a forward + backward pass about $6N$ FLOPs per token. Training on $D$ tokens therefore costs

    $$
    C\approx 6ND.
    $$

??? proof "Proof (optional)"
    **Step 1 · Forward.** Each weight $W_{ij}$ takes part in one multiply-add per token in the forward pass: $2$ FLOPs per parameter per token, so $2N$ in total.

    **Step 2 · Backward.** By the argument above, the backward pass costs twice the forward, $4N$. The sum is $6N$.

    **Step 3 · What's left out.** Attention's score computation adds $\approx 2\cdot2\cdot LTd$ forward FLOPs per token, which is small next to $2N$ when $T\ll 6d$ or so (Ch. 15 does this precisely). $\blacksquare$

!!! example "Worked example: GPT-3"
    GPT-3 has $N = 175\times10^9$ parameters and was trained on $D = 300\times10^9$ tokens:

    $$
    C \approx 6\times175\times10^9\times300\times10^9\approx3.15\times10^{23}\ \text{FLOPs}.
    $$

    At an effective $4\times10^{14}$ FLOP/s per GPU, that's about $219{,}000$ GPU-hours.

This is **the** most important cost formula in Part IV.

## 7.7 Memory: activations and gradient checkpointing

**The backward pass needs numbers from the forward pass, so training has to keep them in memory until they're used.**

The backward pass needs values from the forward pass: inputs to matmuls ("multiply swaps"), pre-activations for $\phi'$, softmax outputs. These **activations** must be stored from the forward pass until the backward pass uses them.

- For a Transformer, activation memory grows with $B\times T\times d\times L$ (batch × sequence length × width × layers).
- For long sequences it can exceed the memory for the weights themselves.

**Gradient (activation) checkpointing** ([Chen et al., 2016](https://arxiv.org/abs/1604.06174)) stores activations only at block boundaries and **recomputes** the inside of each block during the backward pass.

<div class="fig" data-fig="c7-memory"></div>

- **Memory:** storing every $\sqrt L$-th layer gives $O(\sqrt L)$ memory. Set $L = 48$ in the figure: the peak drops from 48 units to 12 (with $k = 7$).
- **Compute:** one extra forward pass, about **33% more compute** ($8N$ instead of $6N$ per token).
- **In PyTorch:** `torch.utils.checkpoint.checkpoint(block, x)`.
- **Selective variants** recompute only the cheap, memory-heavy ops such as attention softmax and GELU ([Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)).

!!! question "Check yourself"
    1. A 7B-parameter model is trained on 2T tokens. Roughly how many FLOPs is that?
    2. Why does the backward pass of a matmul cost twice the forward?
    3. You turn on checkpointing. What goes up, and what goes down?

??? success "Answers"
    1. $6\cdot7\times10^9\cdot2\times10^{12} = 8.4\times10^{22}$ FLOPs.
    2. It needs two matmuls of the same size: one for the input gradient (to keep backpropagating) and one for the weight gradient.
    3. Compute goes up by about one forward pass (+33%); activation memory goes down from $O(L)$ to about $O(\sqrt L)$.

## 7.8 How PyTorch autograd works

**PyTorch is micrograd with tensors, a C++ engine and GPU kernels.** Here is §7.2 again:

```python
import torch
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
L = torch.tanh(a * b + c)
print(L.grad_fn)                     # <TanhBackward0>: the closure, like micrograd's _backward
print(L.grad_fn.next_functions)      # ((AddBackward0, 0),): edges to the parents
L.backward()                         # reverse topological traversal, accumulating .grad
print(a.grad, b.grad, c.grad)        # tensor(-0.0040) tensor(0.0027) tensor(0.0013), as in §7.2
```

| Concept | micrograd | PyTorch |
|---|---|---|
| node | `Value` | `Tensor` with `requires_grad=True` |
| local backward | `_backward` closure | `grad_fn` (a `Function` node) |
| parents | `_prev` | `grad_fn.next_functions` |
| run backprop | `loss.backward()` | `loss.backward()` (graph freed afterwards unless `retain_graph=True`) |
| reset | `p.grad = 0` | `optimizer.zero_grad(set_to_none=True)` |
| stop tracking | n/a | `with torch.no_grad():`, `tensor.detach()` |

**Custom backward rules.** When you know a better gradient formula (more stable, fused, or deliberately "wrong" such as a straight-through estimator), write a `torch.autograd.Function`:

```python
class StraightThroughRound(torch.autograd.Function):
    """Forward: round to integers. Backward: pretend it was the identity.
    The trick behind quantization-aware training (Ch. 19)."""
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out              # d round(x)/dx is 0 almost everywhere; use 1 instead
```

!!! tip "Debugging gradients"
    - Check a new layer with `torch.autograd.gradcheck` (it compares against centered finite differences in float64, §2.7).
    - Log the global gradient norm, and per-layer norms, every step.
    - A `None` gradient means the parameter isn't connected to the loss (often a `.detach()` or a non-differentiable op such as `argmax`). An all-zero gradient often means dead ReLUs or a saturated softmax.

## Key takeaways

- Backprop = reverse-mode autodiff = repeated vector–Jacobian products from the loss backward. The cost is a small constant times the forward pass, regardless of parameter count.
- Local rules: add distributes, multiply swaps, branches accumulate (`+=`), broadcast becomes sum.
- Matrix form: $\boldsymbol\delta^{(\ell)} = (\mathbf{W}^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)})\odot\phi'(\mathbf{z}^{(\ell)})$, $\nabla_\mathbf{W} = \boldsymbol\delta\,\mathbf{h}^\top$.
- Backward ≈ 2× forward for matmuls, so **training ≈ 6N FLOPs per token**, and $C\approx6ND$.
- Training memory = weights + gradients + optimizer state + **activations**. Checkpointing trades ~33% extra compute for much less activation memory.

## Exercises

1. Extend micrograd with `sigmoid()` and `__truediv__` for `Value / Value`, and check against PyTorch.
2. For $f(x) = x\cdot x$ (a node used twice), show that micrograd gives $f'(x) = 2x$ *only* because of `+=`. What would `=` give?
3. Derive the backward pass of $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ in index notation and confirm the shapes.
4. Derive the backward pass of RMSNorm, $y_i = \gamma_ix_i/\sqrt{\frac1d\sum_jx_j^2+\epsilon}$ (Ch. 20).
5. A 7B-parameter model is trained on 2T tokens. How many FLOPs is that? At 40% utilization of GPUs delivering $10^{15}$ FLOP/s each, how many GPU-hours?
6. **Code:** watch Karpathy's "Backprop Ninja" and do exercise 1 of his notebook: backprop through cross-entropy, BatchNorm and tanh by hand, and match PyTorch.

??? success "Solutions"
    1. `sigmoid`: `s = 1/(1+exp(-x))`, backward `self.grad += s*(1-s)*out.grad`. Division is already derived as `self * other**-1`.
    2. `__mul__` with `self is other`: the closure runs `self.grad += other.data * out.grad` twice in effect (once for each role), giving $2x$. With `=`, the second assignment overwrites the first and gives $x$.
    3. $Y_{ti} = \sum_jX_{tj}W_{ij}$. $\partial\mathcal{L}/\partial X_{tj} = \sum_i\bar Y_{ti}W_{ij}$, so $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}$, shape $(T, n)$. $\partial\mathcal{L}/\partial W_{ij} = \sum_t\bar Y_{ti}X_{tj}$, so $\bar{\mathbf{W}} = \bar{\mathbf{Y}}^\top\mathbf{X}$, shape $(m, n)$.
    4. With $r = (\overline{x^2}+\epsilon)^{-1/2}$, $\hat{\mathbf{x}} = r\mathbf{x}$, $\mathbf{g} = \bar{\mathbf{y}}\odot\boldsymbol\gamma$: $\bar{\mathbf{x}} = r\big(\mathbf{g} - \hat{\mathbf{x}}\cdot\frac1d\sum_ig_i\hat x_i\big)$. It's LayerNorm's formula without the mean term.
    5. $6\cdot7\times10^9\cdot2\times10^{12} = 8.4\times10^{22}$ FLOPs. At $4\times10^{14}$ effective FLOP/s per GPU, that's $2.1\times10^8$ GPU-seconds ≈ 58,000 GPU-hours.
    6. See Karpathy's [notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part4_backprop.ipynb).

## Go deeper

!!! deeper "Optional: for the curious"
    - **The math behind this chapter:** [§2.4 Jacobians and the VJP](../math/calculus.md#the-vectorjacobian-product-vjp-the-heart-of-backprop), [§2.5 Gradients of a linear layer](../math/calculus.md#gradients-of-a-linear-layer) and [§2.7 Numerical gradient checking](../math/calculus.md#27-numerical-gradient-checking) in the Math Reference; [Math in Depth: The multivariable chain rule](../math-in-depth/multivariable/chain-rule.md) and [Matrix calculus](../math-in-depth/multivariable/matrix-calculus.md) for the full course.
    - M. Nielsen, [*Neural Networks and Deep Learning*, Ch. 2](http://neuralnetworksanddeeplearning.com/chap2.html): the four backprop equations derived slowly, in the same notation as §7.4.
    - Zhang et al., [*Dive into Deep Learning*, §5.3](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html): forward and backward propagation with computational graphs and memory costs.
    - PyTorch docs, [torch.utils.checkpoint](https://pytorch.org/docs/stable/checkpoint.html): the API behind §7.7.
    - A. Griewank & A. Walther, *Evaluating Derivatives* (SIAM, 2008): the standard reference on automatic differentiation.

## References

- D. Rumelhart, G. Hinton, R. Williams, [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0), *Nature* 323 (1986).
- A. G. Baydin, B. Pearlmutter, A. Radul, J. Siskind, [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) (JMLR 2018).
- A. Griewank & A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM (2008). The standard reference on AD and the cheap gradient principle.
- A. Karpathy, [micrograd](https://github.com/karpathy/micrograd) and [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero).
- T. Chen et al., [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) (2016).
- PyTorch docs, [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html).
