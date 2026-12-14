---
seo_title: "Neurons & Multilayer Perceptrons (MLPs)"
description: "The artificial neuron, every activation function used in LLMs (ReLU, GELU, SiLU) and its derivative, MLP shapes and parameter counts, and a proof of universal approximation."
level: core
time: "75 min"
---

# 6. Neurons & MLPs

!!! abstract "In this chapter"
    **You'll learn**

    - compute what one artificial neuron does, by hand, and picture it as a "which side of a line?" test
    - explain why stacking linear layers gains nothing without a nonlinearity between them
    - recognize the activation functions used in LLMs (sigmoid, tanh, ReLU, GELU, SiLU) and their derivatives
    - write down an MLP's shapes, parameter count and forward cost, and build one in PyTorch
    - see how a hidden layer re-represents data so that XOR becomes easy
    - say what the universal approximation theorem promises, and what it doesn't
    - find the MLPs inside a Transformer

    **Why it matters:** about two-thirds of an LLM's parameters sit in MLP (feed-forward) layers. Everything in this chapter appears unchanged inside GPT-2 and Llama.

!!! prereq "Before you start"
    - [ML3. Classification & Logistic Regression](../ml/classification.md): [logistic regression](../ml/classification.md#ml32-logistic-regression), [binary cross-entropy](../ml/classification.md#ml34-the-loss-binary-cross-entropy), and [why no straight line solves XOR](../ml/classification.md#ml36-where-linear-models-fail-xor). This chapter re-reads that model as one "neuron".
    - [M3.6 A neural-network layer, and batches](../essentials/matrices.md#m36-a-neural-network-layer-and-batches): a layer is $\mathbf{y} = \mathbf{W}\mathbf{x}+\mathbf{b}$; you need the shape rule and the FLOP count of a matmul.
    - [M1.5 Squashing functions](../essentials/functions.md#m15-squashing-functions-sigmoid-tanh-relu): the sigmoid, tanh and ReLU curves.
    - [M4.4 The chain rule](../essentials/derivatives.md#m44-the-chain-rule) and [M4.5 The derivative of the sigmoid](../essentials/derivatives.md#m45-the-derivative-of-the-sigmoid): for the derivative column of the activation table and for Proposition 6.1.
    - [M6.5 Softmax](../essentials/probability.md#m65-softmax-and-temperature) and [M8.3 Cross-entropy](../essentials/information.md#m83-cross-entropy-the-llm-training-loss): the output layer and loss in §6.7.
    - Optional, for the full derivations: [§2.5 Matrix calculus](../math/calculus.md#25-matrix-calculus-you-will-actually-use) (softmax and cross-entropy gradients).

!!! watch "Watch"
    3Blue1Brown, *But what is a neural network?* (Ch. 1 of the *Neural Networks* series): the clearest picture of neurons, layers, weights and biases.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/aircAruvnKk" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [The Essential Main Ideas of Neural Networks](https://www.youtube.com/watch?v=CqOfi41LfDw) and [Neural Networks Pt. 3: ReLU In Action!!!](https://www.youtube.com/watch?v=68BZ5f7P94E): how a few bent lines add up to a curvy fit, which is §6.6 in pictures.
    - [TensorFlow Playground](https://playground.tensorflow.org/): train tiny MLPs in your browser and watch each neuron's decision boundary form.
    - M. Nielsen, [*Neural Networks and Deep Learning*, Ch. 4](http://neuralnetworksanddeeplearning.com/chap4.html): an interactive visual proof of universality.
    - **MIT lectures:** 6.036 [L06 Neural networks](https://www.youtube.com/watch?v=N0uGnAfXUes) · 6.7960 [L01 Introduction](https://www.youtube.com/watch?v=6FkRvTtUc-o) · [L03 Approximation theory](https://www.youtube.com/watch?v=ySaoWrv3T_Q) · 15.773 [Intro to neural networks](https://www.youtube.com/watch?v=kyQ0CRkYhy4).

---

## 6.1 One neuron: linear and logistic regression

**A neuron takes a weighted vote of its inputs, adds a bias, and passes the result through a fixed curve.**

Start with numbers. A neuron with two inputs has two **weights** and one **bias**:

!!! example "Worked example: one neuron, by hand"
    Inputs $\mathbf{x} = (2, 1)$, weights $\mathbf{w} = (0.6, -0.4)$, bias $b = 0.1$.

    | Step | Computation | Result |
    |---|---|---|
    | weighted sum | $0.6\cdot 2 + (-0.4)\cdot 1 + 0.1$ | $z = 0.9$ |
    | sigmoid activation | $\sigma(0.9) = 1/(1+e^{-0.9})$ | $a \approx 0.711$ |
    | (or) ReLU activation | $\max(0, 0.9)$ | $a = 0.9$ |
    | (or) tanh activation | $\tanh(0.9)$ | $a \approx 0.716$ |

<div class="fig" data-fig="c6-neuron"></div>

The same computation in symbols:

$$
a = \phi(z),\qquad z = \mathbf{w}^\top\mathbf{x} + b = \sum_{j=1}^{n}w_jx_j + b.
$$

| Symbol | Name | In the example |
|---|---|---|
| $\mathbf{x}\in\R^n$ | the inputs | $(2, 1)$, so $n = 2$ |
| $\mathbf{w}\in\R^n$ | the weights, one per input | $(0.6, -0.4)$ |
| $b$ | the bias | $0.1$ |
| $z$ | the **pre-activation** (weighted sum plus bias) | $0.9$ |
| $\phi$ | the **activation function**, a fixed curve | sigmoid $\sigma$ |
| $a$ | the **activation**, the neuron's output | $0.711$ |

**Geometrically, a neuron asks: *how far, and on which side of my line, is this input?*** The points where $\mathbf{w}^\top\mathbf{x}+b = 0$ form a line in 2-D (a hyperplane in general), and $z$ is proportional to the signed distance of $\mathbf{x}$ from it: the distance is $z/\lVert\mathbf{w}\rVert$. In the example, $\lVert\mathbf{w}\rVert = \sqrt{0.6^2+0.4^2}\approx 0.721$, so $\mathbf{x}$ sits $0.9/0.721\approx 1.25$ units from the line, on the side that $\mathbf{w}$ points to. Drag $\mathbf{x}$ in the figure to check.

### Two special cases you already know

Two choices of $\phi$ give the two classic models of [ML2](../ml/linear-regression.md) and [ML3](../ml/classification.md#ml32-logistic-regression):

| Model | Activation $\phi$ | Output means | Trained with | Statistical view |
|---|---|---|---|---|
| **Linear regression** | $\phi(z) = z$ (none) | a predicted number | mean-squared error | MLE under Gaussian noise (Exercise 3.3); the optimum solves the normal equations (Thm 1.13) |
| **Logistic regression** | $\phi = \sigma$, the sigmoid | $p(y=1\mid\mathbf{x})$ | binary cross-entropy $-y\log a - (1-y)\log(1-a)$ | MLE under a Bernoulli model (§3.7) |

To train logistic regression we need the gradient of its loss. It comes out remarkably clean:

!!! theorem "Proposition 6.1 (Logistic regression gradient)"
    For one example, $\dfrac{\partial\mathcal{L}}{\partial z} = a - y$, so $\nabla_\mathbf{w}\mathcal{L} = (a-y)\,\mathbf{x}$ and $\dfrac{\partial\mathcal{L}}{\partial b} = a-y$.

!!! example "Worked example: the gradient for our neuron"
    Say the true label is $y = 1$ and the neuron outputs $a = 0.711$.

    - Loss: $-\log 0.711 \approx 0.341$.
    - Error signal: $a - y = 0.711 - 1 = -0.289$.
    - Weight gradient: $(a-y)\,\mathbf{x} = -0.289\cdot(2, 1) = (-0.578,\ -0.289)$.
    - Bias gradient: $-0.289$.

    Gradient descent subtracts these, so both weights and the bias *increase*, which pushes $z$ up and $a$ toward the target 1. (A finite-difference check, nudging $w_1$ by $10^{-6}$, gives $-0.578$ too.)

??? proof "Proof (optional)"
    **Step 1 · Differentiate the loss with respect to $a$.** From $\mathcal{L} = -y\log a - (1-y)\log(1-a)$:

    $$
    \frac{\partial\mathcal{L}}{\partial a} = -\frac ya + \frac{1-y}{1-a} = \frac{a-y}{a(1-a)}.
    $$

    **Step 2 · Differentiate the sigmoid.** $\dfrac{da}{dz} = a(1-a)$ ([Example 2.2](../math/calculus.md#the-sigmoid)).

    **Step 3 · Chain rule.** Multiply: $\dfrac{\partial\mathcal{L}}{\partial z} = \dfrac{a-y}{a(1-a)}\cdot a(1-a) = a-y$. The awkward factor $a(1-a)$ cancels exactly.

    **Step 4 · Down to the weights.** $z = \sum_jw_jx_j+b$, so $\partial z/\partial w_j = x_j$ and $\partial z/\partial b = 1$. Multiply by $a-y$. $\blacksquare$

**"Prediction minus target, times input."** The same pattern, $\mathbf{p}-\mathbf{y}$, is the gradient of softmax cross-entropy (Thm 2.8), the loss that trains every LLM. Sigmoid + binary cross-entropy is the two-class special case of softmax + cross-entropy: $\sigma(z) = \softmax(0, z)_2$.

!!! question "Check yourself"
    1. A neuron has $\mathbf{w} = (1, 1)$, $b = -1$ and a ReLU. What does it output for $\mathbf{x} = (0.5, 0.2)$? For $\mathbf{x} = (2, 1)$?
    2. In the worked example, which way would gradient descent move $b$ if the label were $y = 0$ instead?
    3. What does the sign of $z$ tell you, geometrically?

??? success "Answers"
    1. $z = 0.5+0.2-1 = -0.3$, so ReLU gives $0$. For $(2,1)$: $z = 2$, output $2$.
    2. Now $a - y = 0.711 > 0$, so $\partial\mathcal{L}/\partial b = 0.711$ and gradient descent *decreases* $b$, pushing the output toward 0.
    3. Which side of the line $\mathbf{w}^\top\mathbf{x}+b = 0$ the input is on: positive on the side $\mathbf{w}$ points to.

## 6.2 Layers, and why we need nonlinearity

**A layer is many neurons reading the same input, computed all at once as one matrix–vector product.**

Stack $m$ neurons that share the same input and you get a **layer**:

$$
\mathbf{a} = \phi(\mathbf{W}\mathbf{x}+\mathbf{b}),
$$

where row $i$ of $\mathbf{W}\in\R^{m\times n}$ holds neuron $i$'s weights, $\mathbf{b}\in\R^m$ holds the $m$ biases, and $\phi$ is applied to each entry separately. Shapes: $\mathbf{W}\mathbf{x}$ with $\mathbf{W}\in\R^{m\times n}$ and $\mathbf{x}\in\R^n$ gives $\R^m$, one number per neuron.

Now stack two layers. If there is no $\phi$ in between, something disappointing happens:

!!! theorem "Proposition 6.2 (Linear layers collapse)"
    Without a nonlinearity, any stack of layers is a single affine map: $\mathbf{W}_2(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)$.

!!! example "Worked example: two layers, one map"
    Take $\mathbf{W}_1 = \begin{pmatrix}1&2\\0&1\end{pmatrix}$, $\mathbf{b}_1 = (1, 0)$, $\mathbf{W}_2 = \begin{pmatrix}1&-1\end{pmatrix}$, $b_2 = 0.5$, and $\mathbf{x} = (3, 1)$.

    - Two steps: $\mathbf{W}_1\mathbf{x}+\mathbf{b}_1 = (6, 1)$, then $6 - 1 + 0.5 = 5.5$.
    - One step: $\mathbf{W}_2\mathbf{W}_1 = (1,\ 1)$ and $\mathbf{W}_2\mathbf{b}_1+b_2 = 1.5$, so $3 + 1 + 1.5 = 5.5$. Same answer, with a single layer.

So a 100-layer linear network can only represent what one linear layer can: hyperplane decision boundaries. Depth only helps if something bends space between the layers.

!!! key "Key idea"
    The **activation function** is what makes depth worth having. Remove it and every deep network collapses to one linear layer.

## 6.3 Activation functions

**An activation function is a fixed curve applied to each neuron's $z$. Its job is to bend.** Tick the boxes below to compare them, and show their derivatives (the slope that backprop multiplies by in [Ch. 7](backprop.md)).

<div class="widget" data-widget="activations"></div>

| Name | $\phi(z)$ | $\phi'(z)$ | Used in |
|---|---|---|---|
| Sigmoid | $\sigma(z) = \frac{1}{1+e^{-z}}$ | $\sigma(z)(1-\sigma(z))\le\frac14$ | gates (LSTM), binary outputs |
| Tanh | $\tanh z = 2\sigma(2z)-1$ | $1-\tanh^2z$ | RNNs, early MLPs, micrograd |
| ReLU | $\max(0,z)$ | $\mathbb{1}[z>0]$ | CNNs, original Transformer |
| GELU | $z\,\Phi(z)$ | $\Phi(z)+z\,\varphi(z)$ | BERT, GPT-2, GPT-3 |
| SiLU / Swish | $z\,\sigma(z)$ | $\sigma(z)\big(1+z(1-\sigma(z))\big)$ | inside SwiGLU: Llama, Mistral, Qwen, DeepSeek |

Here $\Phi$ and $\varphi$ are the standard normal CDF and density ([M7.3](../essentials/statistics.md#m73-the-normal-distribution)), and $\mathbb{1}[z>0]$ is 1 when $z>0$ and 0 otherwise.

!!! example "The same five functions, in numbers"
    | $z$ | $-2$ | $-1$ | $0$ | $1$ | $2$ |
    |---|---|---|---|---|---|
    | sigmoid | 0.119 | 0.269 | 0.5 | 0.731 | 0.881 |
    | tanh | −0.964 | −0.762 | 0 | 0.762 | 0.964 |
    | ReLU | 0 | 0 | 0 | 1 | 2 |
    | GELU | −0.046 | −0.159 | 0 | 0.841 | 1.955 |
    | SiLU | −0.238 | −0.269 | 0 | 0.731 | 1.762 |
    | sigmoid′ | 0.105 | 0.197 | **0.25** | 0.197 | 0.105 |
    | tanh′ | 0.071 | 0.420 | **1** | 0.420 | 0.071 |

    GELU and SiLU look like ReLU for large $|z|$, but dip slightly below zero for negative $z$.

What to remember about each:

- **Sigmoid and tanh saturate.** For $|z|\gtrsim4$ the derivative is nearly zero, so gradients passing through vanish (Ch. 8). The sigmoid's derivative is at most $1/4$, so even at best a chain of $L$ sigmoids shrinks gradients by $4^{-L}$ (for $L = 10$: about $10^{-6}$).
- **ReLU** doesn't saturate for $z>0$ and is very cheap. Its drawback is that a neuron whose pre-activation is negative for every input gets zero gradient forever (a "dead ReLU").
- **GELU** ([Hendrycks & Gimpel, 2016](https://arxiv.org/abs/1606.08415)) weights the input by the probability that a standard Gaussian is below it, $\Phi(z)$: a smooth, probabilistic ReLU. It's slightly negative for $z<0$ (minimum $\approx-0.17$ at $z\approx-0.75$) and smooth everywhere.
- **GELU in GPT-2** uses the tanh approximation $\tfrac12z\big(1+\tanh\big[\sqrt{2/\pi}(z+0.044715z^3)\big]\big)$. That's why our code uses `nn.GELU(approximate="tanh")`: to match the pretrained weights exactly.
- **SiLU** ([Ramachandran et al., 2017](https://arxiv.org/abs/1710.05941); also called Swish) has almost the same shape as GELU. Its main use today is as the gate in **SwiGLU** (Ch. 13, 20).

??? proof "Derivation of the GELU and SiLU derivatives (optional)"
    **Step 1 · GELU, product rule.** $\frac{d}{dz}[z\Phi(z)] = \Phi(z) + z\Phi'(z) = \Phi(z)+z\varphi(z)$, because the derivative of a CDF is its density.

    **Step 2 · SiLU, product rule.** $\frac{d}{dz}[z\sigma(z)] = \sigma(z) + z\sigma'(z) = \sigma(z) + z\sigma(z)(1-\sigma(z))$, using $\sigma' = \sigma(1-\sigma)$ ([Example 2.2](../math/calculus.md#the-sigmoid)). Factor out $\sigma(z)$ to get the table's form. $\blacksquare$

!!! question "Check yourself"
    1. Why does a deep stack of sigmoids train badly, even when every neuron sits at $z = 0$?
    2. What is the gradient of a ReLU neuron whose $z$ is $-3$ for every training example? What is this failure called?
    3. Which activation would you pick to load GPT-2's pretrained weights, and why that exact variant?

??? success "Answers"
    1. Each sigmoid multiplies the gradient by at most $\sigma'(0) = 1/4$, so ten layers shrink it by about $10^{-6}$.
    2. Zero, for every example, so its weights never change: a dead ReLU.
    3. GELU with the tanh approximation (`nn.GELU(approximate="tanh")`), because that's the function GPT-2 was trained with.

## 6.4 The multilayer perceptron

**An MLP alternates two moves: a linear layer, then an activation. Repeat. The last layer has no activation.**

Here is a small one, for 28×28-pixel digit images (MNIST): $784\to256\to256\to10$.

| Layer | Computes | Weight shape | Parameters |
|---|---|---|---|
| input | $\mathbf{h}^{(0)} = \mathbf{x}$, the 784 pixel values | | |
| hidden 1 | $\mathbf{h}^{(1)} = \phi(\mathbf{W}^{(1)}\mathbf{h}^{(0)}+\mathbf{b}^{(1)})$ | $256\times784$ | $256\cdot784+256 = 200{,}960$ |
| hidden 2 | $\mathbf{h}^{(2)} = \phi(\mathbf{W}^{(2)}\mathbf{h}^{(1)}+\mathbf{b}^{(2)})$ | $256\times256$ | $256\cdot256+256 = 65{,}792$ |
| output | $\mathbf{z} = \mathbf{W}^{(3)}\mathbf{h}^{(2)}+\mathbf{b}^{(3)}$, 10 logits | $10\times256$ | $10\cdot256+10 = 2{,}570$ |
| **total** | | | **269,322** |

In general:

!!! definition "Definition 6.1 (MLP)"
    An $L$-layer MLP with widths $n_0\to n_1\to\cdots\to n_L$ computes

    $$
    \mathbf{h}^{(0)} = \mathbf{x},\qquad \mathbf{h}^{(\ell)} = \phi\big(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)}\big)\ \ (\ell = 1,\dots,L-1),\qquad \mathbf{z} = \mathbf{W}^{(L)}\mathbf{h}^{(L-1)}+\mathbf{b}^{(L)},
    $$

    with $\mathbf{W}^{(\ell)}\in\R^{n_\ell\times n_{\ell-1}}$. The last layer has **no** activation; its outputs $\mathbf{z}$ are logits (classification) or predictions (regression). The intermediate $\mathbf{h}^{(\ell)}$ are **hidden** representations.

The superscript $(\ell)$ is a layer number, not a power. $n_\ell$ is the width (number of neurons) of layer $\ell$.

**Parameter count:** $\sum_{\ell=1}^L n_\ell(n_{\ell-1}+1)$, the weights plus one bias per neuron. For the table above, $256\cdot785+256\cdot257+10\cdot257 = 269{,}322$.

**Forward cost:** about $2\sum_\ell n_\ell n_{\ell-1}$ FLOPs per example (Fact 1.6: one multiply and one add per weight). Here, $2\cdot(200{,}704+65{,}536+2{,}560) = 537{,}600$ FLOPs per image.

**Batched form.** With a batch stacked as rows, $\mathbf{X}\in\R^{B\times n_0}$, each layer is $\mathbf{H}^{(\ell)} = \phi(\mathbf{H}^{(\ell-1)}\mathbf{W}^{(\ell)\top}+\mathbf{1}\mathbf{b}^{(\ell)\top})$: one matrix multiplication per layer for the whole batch. This is exactly what `nn.Linear` computes (see the row/column convention in [Notation](../start/notation.md)).

```python
import torch, torch.nn as nn

mlp = nn.Sequential(          # 784 -> 256 -> 256 -> 10, e.g. MNIST digits
    nn.Linear(784, 256), nn.GELU(),
    nn.Linear(256, 256), nn.GELU(),
    nn.Linear(256, 10),       # logits, no activation
)
x = torch.randn(32, 784)      # (B, n_0)
logits = mlp(x)               # (B, 10)
loss = nn.functional.cross_entropy(logits, torch.randint(0, 10, (32,)))
print(sum(p.numel() for p in mlp.parameters()))   # 784*256+256 + 256*256+256 + 256*10+10 = 269,322
```

In Ch. 7 you will build the same thing from scalars with your own autograd engine (`code/micrograd.py`), and check that it agrees with PyTorch to 9 decimal places.

## 6.5 How depth bends space: XOR

**A hidden layer moves the data points. Move them well, and a problem no line could solve becomes easy for the next layer.**

XOR ($y = 1$ iff exactly one of $x_1,x_2\in\{0,1\}$ is 1) is the classic function a single neuron can't compute: no line separates $\{(0,1),(1,0)\}$ from $\{(0,0),(1,1)\}$ ([ML3.6](../ml/classification.md#ml36-where-linear-models-fail-xor)). One hidden layer of two ReLUs solves it exactly:

$$
h_1 = \operatorname{ReLU}(x_1+x_2),\qquad h_2 = \operatorname{ReLU}(x_1+x_2-1),\qquad y = h_1-2h_2.
$$

Check all four inputs:

| Input $(x_1, x_2)$ | Target | $h_1$ | $h_2$ | Hidden point $(h_1, h_2)$ | $y = h_1 - 2h_2$ |
|---|---|---|---|---|---|
| $(0,0)$ | 0 | 0 | 0 | $(0, 0)$ | $0$ ✓ |
| $(1,0)$ | 1 | 1 | 0 | $(1, 0)$ | $1$ ✓ |
| $(0,1)$ | 1 | 1 | 0 | $(1, 0)$ | $1$ ✓ |
| $(1,1)$ | 0 | 2 | 1 | $(2, 1)$ | $2-2 = 0$ ✓ |

The hidden layer maps the four inputs to $(0,0), (1,0), (1,0), (2,1)$. The two "1" inputs land on the *same* point, and the new points are linearly separable: the straight line $h_1 - 2h_2 = 0.5$ does it.

<div class="fig" data-fig="c6-xor"></div>

Back in the input space, the network's "output 1" region is the diagonal band $0.5 < x_1+x_2 < 1.5$: two parallel boundaries, something no single neuron can draw.

!!! key "Key idea"
    **Each layer re-represents the data so that the next layer's job is easier.** That's the whole idea of representation learning, and an LLM's residual stream (Ch. 13) is the same idea at a scale of 100 layers.

!!! question "Check yourself"
    1. Where does the network send the input $(0.5, 0.5)$, and what does it output?
    2. Why can't a network *without* the ReLUs (just $y = \mathbf{v}^\top(\mathbf{W}\mathbf{x}+\mathbf{b})$) solve XOR?
    3. How many parameters does this XOR network have (weights and biases, counting the zero output bias)?

??? success "Answers"
    1. $x_1+x_2 = 1$, so $h = (1, 0)$ and $y = 1$: class 1. It lands on the same hidden point as $(1,0)$ and $(0,1)$.
    2. By Proposition 6.2 it collapses to one affine function of $\mathbf{x}$, whose decision boundary is a single line.
    3. Hidden layer: 4 weights + 2 biases; output: 2 weights + 1 bias. Total 9.

## 6.6 Universal approximation { .optional }

How expressive is one hidden layer? Surprisingly: enough for *any* continuous function, if you allow enough neurons.

!!! theorem "Theorem 6.3 (Universal approximation)"
    Let $\phi$ be continuous and not a polynomial. For any continuous $f:[0,1]^n\to\R$ and any $\epsilon>0$ there is a one-hidden-layer network $g(\mathbf{x}) = \sum_{i=1}^m c_i\,\phi(\mathbf{w}_i^\top\mathbf{x}+b_i)$ with $\sup_\mathbf{x}|f(\mathbf{x})-g(\mathbf{x})|<\epsilon$.

    (Cybenko, 1989, for sigmoids; Hornik, 1991; Leshno et al., 1993, for this general form.)

In words: $m$ hidden neurons with weights $\mathbf{w}_i$ and biases $b_i$, added up with output weights $c_i$, can get within $\epsilon$ of $f$ *everywhere* ($\sup$ means "the largest value over all $\mathbf{x}$").

**The picture in 1-D, with ReLUs:** each ReLU $\operatorname{ReLU}(x - t)$ is flat until $x = t$ and then rises. Adding ReLUs with different kink points $t$ and weights $c$ builds a connect-the-dots curve, and more dots means a closer fit.

<div class="fig" data-fig="c6-relu-sum"></div>

!!! example "Worked example: $x^2$ with two ReLUs"
    Approximate $f(x) = x^2$ on $[0,1]$ with knots at $0, 0.5, 1$.

    - Slopes of the connect-the-dots line: $s_1 = (0.25-0)/0.5 = 0.5$ on $[0, 0.5]$ and $s_2 = (1-0.25)/0.5 = 1.5$ on $[0.5, 1]$.
    - Network: $p(x) = 0 + 0.5\operatorname{ReLU}(x) + (1.5-0.5)\operatorname{ReLU}(x-0.5)$.
    - Check $x = 1$: $0.5 + 1\cdot0.5 = 1 = f(1)$ ✓.
    - Worst error: $0.0625$, at $x = 0.25$ and $0.75$. With $m$ equal pieces it is $1/(4m^2)$: $m = 8$ gives $0.0039$.

We prove the one-dimensional ReLU case completely, because the proof shows *how* networks approximate.

??? proof "Proof for $n = 1$ and $\phi = \operatorname{ReLU}$ (optional)"
    **Step 1 · Continuous functions on $[0,1]$ are uniformly close to piecewise-linear ones.** $f$ is uniformly continuous on the compact interval, so there's a $\delta$ with $|f(x)-f(y)|<\epsilon$ whenever $|x-y|<\delta$. Choose knots $0 = t_0<t_1<\dots<t_m = 1$ with spacing $<\delta$, and let $p$ be the linear interpolant of $f$ through the points $(t_k, f(t_k))$.

    **Step 2 · The interpolant is within $\epsilon$.** On each piece $[t_{k-1},t_k]$, $p(x)$ lies between $f(t_{k-1})$ and $f(t_k)$, both within $\epsilon$ of $f(x)$ (their distance to $x$ is less than $\delta$). So $|f-p|<\epsilon$ everywhere.

    **Step 3 · Every piecewise-linear function is exactly a one-layer ReLU network.** Let $s_k$ be the slope of $p$ on $[t_{k-1},t_k]$. Then

    $$
    p(x) = f(0) + s_1\operatorname{ReLU}(x-t_0) + \sum_{k=2}^{m}(s_k-s_{k-1})\operatorname{ReLU}(x-t_{k-1}).
    $$

    **Step 4 · Check the formula.** On $[t_{j-1},t_j]$ exactly the first $j$ ReLUs are active, so the slope there is $s_1+\sum_{k=2}^{j}(s_k-s_{k-1}) = s_j$, and at $x = 0$ the value is $f(0)$. Two piecewise-linear functions with the same starting value and the same slopes on every piece are equal. (The constant $f(0)$ is the output bias.) So $m$ hidden ReLUs approximate $f$ to within $\epsilon$. $\blacksquare$

    **Beyond 1-D.** The $n$-dimensional case can be reduced to this one by approximating $f$ with sums of "ridge functions" $\psi(\mathbf{w}^\top\mathbf{x})$ (a consequence of the Stone–Weierstrass theorem), each of which is a 1-D problem.

!!! warning "What the theorem does *not* say"
    - It says nothing about **how many** neurons you need (in general, exponentially many in $n$).
    - It says nothing about whether gradient descent will **find** the weights,
    - or whether the network will **generalize** beyond its training data ([ML4.1](../ml/generalization.md#ml41-the-real-goal-new-data)).

    **Depth matters for efficiency.** Telgarsky ([2016](https://arxiv.org/abs/1602.04485)) constructed functions that a deep ReLU network computes with $O(k^3)$ neurons, but a network with only $O(k)$ layers needs $\Omega(2^k)$. Composing $k$ "tent" maps produces $2^k$ linear pieces, while a shallow network gets only about one piece per neuron.

## 6.7 Multi-class outputs: softmax regression

**For $K$ classes, the network outputs $K$ scores, and softmax turns them into probabilities.**

The last layer outputs logits $\mathbf{z}\in\R^K$, and the model's distribution is $\mathbf{p} = \softmax(\mathbf{z})$ ([M6.5](../essentials/probability.md#m65-softmax-and-temperature); [ML3.7](../ml/classification.md#ml37-many-classes-softmax-regression) trains this model on its own). Training minimizes the cross-entropy $-\log p_y$ ([M8.3](../essentials/information.md#m83-cross-entropy-the-llm-training-loss)), where $y$ is the correct class. This is MLE for a categorical model (§3.7) and equals forward KL from the data plus a constant (Thm 4.9). Its gradient with respect to the logits is $\mathbf{p}-\mathbf{y}$ (Thm 2.8, or [M8.6](../essentials/information.md#m86-the-gradient-that-trains-every-llm-mathbfp-mathbfy) for the short version), with $\mathbf{y}$ the one-hot vector of the correct class.

!!! example "Worked example: three classes"
    Logits $\mathbf{z} = (2.0,\ 1.0,\ 0.1)$, correct class $y = 0$ (the first).

    - Probabilities: $\mathbf{p} = \softmax(\mathbf{z}) \approx (0.659,\ 0.242,\ 0.099)$.
    - Loss: $-\log 0.659 \approx 0.417$.
    - Gradient: $\mathbf{p}-\mathbf{y} = (0.659-1,\ 0.242,\ 0.099) = (-0.341,\ 0.242,\ 0.099)$. The correct logit is pushed up, the others down, each in proportion to its probability.

**An LLM is exactly this**, with $K = V\approx 10^5$ classes (the vocabulary) and an extremely elaborate network computing the logits from the context. The rest of this site is about that network.

!!! llm "Where MLPs live in a Transformer"
    Every Transformer block contains a position-wise **feed-forward network** (FFN): a 2-layer MLP applied to each token's vector independently,

    $$
    \operatorname{FFN}(\mathbf{x}) = \mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2,\qquad \mathbf{W}_1\in\R^{4d\times d},\ \mathbf{W}_2\in\R^{d\times4d}.
    $$

    - **Size.** With hidden width $4d$, the FFN has $8d^2$ weights against attention's $4d^2$, so it holds about **2/3 of the block's parameters** (Ch. 13). For GPT-2 small ($d = 768$): 4.7M FFN weights vs 2.4M attention weights per block.
    - **Keys and values.** Geva et al., [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913) (2021), interpret it this way: each row of $\mathbf{W}_1$ is a "key" that detects a pattern in the residual stream, and the matching column of $\mathbf{W}_2$ is a "value" written back when the key fires.
    - **Facts.** Factual associations ("Paris" → "France") appear to be stored largely in these layers ([Meng et al., ROME, 2022](https://arxiv.org/abs/2202.05262); see Ch. 24). 3Blue1Brown's [How might LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) animates this.

!!! question "Check yourself"
    1. Logits $(0, 0, 0)$ over 3 classes: what are the probabilities and the loss?
    2. Why does the last layer of an MLP classifier have no activation function?
    3. How many weights does one GPT-2 small FFN have (ignoring biases)?

??? success "Answers"
    1. Uniform, $(1/3, 1/3, 1/3)$, and the loss is $\ln 3\approx 1.099$ whatever the correct class.
    2. Softmax (inside the loss) already turns the logits into probabilities. The logits must be free to take any real value.
    3. $8d^2 = 8\cdot768^2 = 4{,}718{,}592$.

## Key takeaways

- A neuron is a hyperplane test followed by a nonlinearity. Logistic regression is one neuron with a sigmoid, and its gradient is (prediction − target) × input.
- Without nonlinearities, depth collapses to one linear map.
- Know the activations and their derivatives: sigmoid/tanh saturate, ReLU is piecewise linear, GELU (GPT-2) and SiLU (SwiGLU in Llama) are smooth ReLU-like functions.
- An MLP is alternating affine maps and elementwise nonlinearities. Each layer re-represents the data.
- One hidden layer is a universal approximator (proved in 1-D by piecewise-linear interpolation), but depth can be exponentially more efficient.
- The output layer of an LLM is softmax regression over the vocabulary. The FFN inside each block is a 2-layer MLP holding about 2/3 of the parameters.

## Exercises

1. Find a single neuron (weights, bias, and a threshold activation) that computes AND, and one that computes OR, on $\{0,1\}^2$.
2. Show that $\tanh(z) = 2\sigma(2z)-1$, and hence that a tanh network can be rewritten exactly as a sigmoid network (with rescaled weights and biases).
3. Count the parameters of an MLP with widths $768\to3072\to768$ (with biases). Compare it with GPT-2's per-block FFN.
4. Write $f(x) = |x|$ on $[-1,1]$ as an exact ReLU network. How many hidden units does it need?
5. Show that GELU's minimum is the solution of $\Phi(z)+z\varphi(z) = 0$, and find it numerically.
6. **Code:** train the PyTorch MLP above to fit $f(x) = \sin(3x)$ on $[-2,2]$ with 4, 16 and 64 ReLU hidden units. Plot the fits and point out the "kinks".

??? success "Solutions"
    1. AND: $\mathbb{1}[x_1+x_2-1.5>0]$. OR: $\mathbb{1}[x_1+x_2-0.5>0]$.
    2. $2\sigma(2z)-1 = \frac{2}{1+e^{-2z}}-1 = \frac{1-e^{-2z}}{1+e^{-2z}} = \tanh z$. A tanh unit $\tanh(\mathbf{w}^\top\mathbf{x}+b)$ equals $2\sigma(2\mathbf{w}^\top\mathbf{x}+2b)-1$; absorb the factor 2 and the offset into the next layer's weights and bias.
    3. $768\cdot3072+3072+3072\cdot768+768 = 4{,}722{,}432$. That's exactly GPT-2's per-block MLP (`c_fc` + `c_proj`).
    4. $|x| = \operatorname{ReLU}(x)+\operatorname{ReLU}(-x)$: two hidden units.
    5. Setting the derivative to zero gives $z\approx-0.7518$, where $\operatorname{GELU}(z)\approx-0.170$.
    6. Each ReLU unit adds one kink. With 4 units the fit is visibly polygonal; with 64 it's smooth to the eye.

## Go deeper

!!! deeper "Optional: for the curious"
    - **The math behind this chapter:** [§2.2 The chain rule](../math/calculus.md#22-the-chain-rule) and [§2.5 Softmax and cross-entropy](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm) in the Math Reference; [Math in Depth: Matrix calculus](../math-in-depth/multivariable/matrix-calculus.md) for the full course.
    - C. Olah, [Neural Networks, Manifolds, and Topology](https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/): beautiful pictures of layers bending space, the idea of §6.5.
    - Stanford CS231n notes, [Neural Networks Part 1](https://cs231n.github.io/neural-networks-1/): neurons, activations and layer sizes, concisely.
    - Zhang et al., [*Dive into Deep Learning*, Ch. 5 (MLPs)](https://d2l.ai/chapter_multilayer-perceptrons/index.html): the same material with runnable notebooks.
    - Goodfellow, Bengio & Courville, [*Deep Learning*, Ch. 6](https://www.deeplearningbook.org/contents/mlp.html): the textbook treatment, including universal approximation.
    - S. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), Ch. 3–4: shallow vs deep networks, with excellent figures of ReLU regions.

## References

- G. Cybenko, Approximation by Superpositions of a Sigmoidal Function, *Math. Control Signals Systems* 2 (1989).
- M. Leshno, V. Lin, A. Pinkus, S. Schocken, Multilayer Feedforward Networks With a Nonpolynomial Activation Function Can Approximate Any Function, *Neural Networks* 6 (1993).
- M. Telgarsky, [Benefits of Depth in Neural Networks](https://arxiv.org/abs/1602.04485) (COLT 2016).
- D. Hendrycks & K. Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) (2016).
- M. Geva et al., [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913) (EMNLP 2021).
- I. Goodfellow, Y. Bengio, A. Courville, [*Deep Learning*](https://www.deeplearningbook.org/), Ch. 6 (2016).
- S. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), Ch. 3–4 (2023). Free, with excellent figures.
