---
seo_title: "Entropy, Cross-Entropy & KL Divergence for LLMs"
description: "Surprise −log p, entropy, cross-entropy (the LLM training loss), KL divergence, perplexity, and why the gradient of softmax cross-entropy is p − y, with interactive plots."
level: core
time: "50 min"
---

# M8. Surprise, Entropy, Cross-Entropy & KL

!!! abstract "In this lesson"
    **You'll learn**

    - measure how surprising an outcome is, in bits and in nats
    - compute the entropy of a distribution, and say when it is largest
    - compute the cross-entropy loss of a prediction by hand, and recognize it as the LLM training loss
    - split cross-entropy into entropy plus KL divergence, and say what each part means
    - turn a loss into a perplexity, and derive the gradient $\mathbf{p} - \mathbf{y}$ that trains every LLM

    **Why it matters:** every LLM is trained to minimize cross-entropy, evaluated by perplexity, and kept on a leash during RLHF by a KL divergence. These four ideas are one idea, surprise, seen from four angles.

!!! prereq "Before you start"
    - [M1. Functions, Exponentials & Logarithms](functions.md): $\log$ and its rules, bits and nats.
    - [M6. Probability & Distributions](probability.md): distributions, softmax, the chain rule of probability.
    - [M7. Mean, Variance, the Normal Distribution & Maximum Likelihood](statistics.md): expected value, and the negative log-likelihood loss.
    - [M4](derivatives.md) (the chain rule) for the last section.

Start with the one quantity everything else is built from. The rarer the event, the bigger its **surprise**.

<div class="fig" data-fig="m8-surprise"></div>

!!! watch "Watch (11 min)"
    Aurélien Géron, *A Short Introduction to Entropy, Cross-Entropy and KL-Divergence*: the whole lesson in eleven minutes, built from the same idea of "bits of surprise".

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/ErfnhcEV1O8" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [Entropy (for data science) Clearly Explained!!!](https://www.youtube.com/watch?v=YtebGVx-Fxw): surprise and entropy, step by step.
    - 3Blue1Brown, [Solving Wordle using information theory](https://www.youtube.com/watch?v=v68zYyaEmEA): entropy as "expected bits of information", used to play a game.
    - Chris Olah, [Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/): entropy, cross-entropy and KL drawn as pictures of codes.

---

## M8.1 Surprise: $-\log p$ { data-toc-label="M8.1 Surprise: −log p" }

**The surprise of an outcome with probability $p$ is $-\log p$: zero for a sure thing, and larger the rarer the outcome.**

| Event | $p$ | Surprise $-\log_2 p$ (bits) |
|---|---|---|
| the sun rises | $1$ | $0$ |
| a likely event | $0.9$ | $0.15$ |
| a fair coin lands heads | $1/2$ | $1$ |
| a fair die shows 6 | $1/6$ | $2.58$ |
| 6 heads in a row | $1/64$ | $6$ |
| 10 heads in a row | $1/1024$ | $10$ |

**Each extra bit means half the probability.**

Why a logarithm, and not, say, $1/p$? Independent events multiply their probabilities (M6.2), but their surprises should **add**: two coin flips should be twice as surprising as one. The log turns products into sums ([M1.4](functions.md#m14-logarithms)):

$$
-\log(p\,q) = -\log p - \log q .
$$

Two heads: $p = \frac14$, and $-\log_2\frac14 = 2$ bits $= 1 + 1$ ✓.

!!! definition "Definition M8.1 (Surprise, or information content)"
    $$
    I(x) = -\log p(x).
    $$

    With $\log_2$ it is measured in **bits**; with the natural log, in **nats**. $1$ nat $= 1.443$ bits. PyTorch, and this site, use nats unless we say bits.

!!! llm "Where this shows up in LLMs"
    When a model gives the actual next token probability $p$, its loss on that token is exactly the surprise $-\log p$ (M8.3). A model guessing blindly among GPT-2's 50,257 tokens gives each one $p = 1/50257$: a surprise of $10.82$ nats ($15.6$ bits) per token.

!!! question "Check yourself"
    1. What is the surprise of an event with probability $1/8$, in bits? Of one with probability $0.25$, in nats?
    2. Can a surprise be negative?

??? success "Answers"
    1. $-\log_2\frac18 = 3$ bits. $-\log 0.25 = 1.386$ nats ($= 2$ bits).
    2. No. $p \le 1$, so $\log p \le 0$ and $-\log p \ge 0$.

---

## M8.2 Entropy: the average surprise

**Entropy is the average surprise of a distribution: how uncertain you are before you see the outcome.**

!!! definition "Definition M8.2 (Entropy)"
    $$
    H(p) = \sum_x p(x)\,\big(-\log p(x)\big) = -\sum_x p(x)\log p(x),
    $$

    the expected value (M7.1) of the surprise. Outcomes with $p(x) = 0$ contribute nothing.

!!! example "Worked example: four outcomes with probabilities $\tfrac12, \tfrac14, \tfrac18, \tfrac18$"
    | Outcome | A | B | C | D | total |
    |---|---|---|---|---|---|
    | $p(x)$ | $1/2$ | $1/4$ | $1/8$ | $1/8$ | 1 |
    | surprise $-\log_2 p(x)$ | 1 | 2 | 3 | 3 | |
    | $p(x)\times$ surprise | $0.5$ | $0.5$ | $0.375$ | $0.375$ | $\mathbf{1.75}$ bits |

    On average you are surprised by 1.75 bits per outcome.

<div class="fig" data-fig="m8-entropy"></div>

The figure starts at this example. Make one bar dominate and $H$ falls toward 0; make all four equal and $H$ reaches its maximum, 2 bits.

| Distribution | Entropy (bits) |
|---|---|
| certain: $(1,\ 0)$ | $0$ |
| $(0.97,\ 0.01,\ 0.01,\ 0.01)$ | $0.24$ |
| biased coin $(0.9,\ 0.1)$ | $0.47$ |
| fair coin $(0.5,\ 0.5)$ | $1$ |
| $(\frac12, \frac14, \frac18, \frac18)$ | $1.75$ |
| four equal outcomes | $2$ |
| fair die | $2.585$ |

**Entropy is largest when every outcome is equally likely**, and then it equals $\log V$ for $V$ outcomes ($\log_2 4 = 2$ bits above).

!!! llm "Where this shows up in LLMs"
    - The entropy of a next-token distribution measures how unsure the model is at that point. After "The capital of France is" it is near 0; after "My favourite food is" it is high. The toy five-token distribution of [M6](probability.md#m61-probability-distributions) has entropy $1.34$ nats.
    - Raising the temperature (M6.5) raises the entropy; lowering it lowers it.
    - Real text is genuinely uncertain, so even a perfect model has a loss above zero. The leftover is the **entropy of language itself**, the floor of every loss curve ([§4.6](../math/information-theory.md#46-cross-entropy-loss-maximum-likelihood-minimum-kl)).

!!! question "Check yourself"
    1. What is the entropy of $(0.25,\ 0.25,\ 0.5)$ in bits?
    2. What is the largest possible entropy over GPT-2's 50,257 tokens, in nats?

??? success "Answers"
    1. $0.25\times2 + 0.25\times2 + 0.5\times1 = 1.5$ bits.
    2. $\log 50257 = 10.82$ nats, reached by the uniform distribution.

---

## M8.3 Cross-entropy: the LLM training loss

**Cross-entropy is the average surprise of a model $q$ when the outcomes really come from $p$. When the target is a single known token, it is just $-\log q(\text{correct token})$: the loss that trains every LLM.**

!!! definition "Definition M8.3 (Cross-entropy)"
    $$
    H(p, q) = -\sum_x p(x)\log q(x).
    $$

    Note the roles: the **average** is over the truth $p$ (how often each outcome really happens); the **surprise** is the model's, $-\log q(x)$.

!!! example "Worked example: a fair coin, and a model that thinks heads is likely"
    | | heads | tails |
    |---|---|---|
    | truth $p$ | $0.5$ | $0.5$ |
    | model $q$ | $0.9$ | $0.1$ |
    | model's surprise $-\log q$ (nats) | $0.105$ | $2.303$ |

    $H(p, q) = 0.5\times0.105 + 0.5\times2.303 = 1.204$ nats per flip. A model that knew the truth would pay only $H(p) = \log 2 = 0.693$. The overconfident model pays extra, mostly from being shocked by tails.

**In training, the truth is one token.** The text says what the next token actually was, so $p$ puts probability 1 on it (a **one-hot** vector $\mathbf{y}$) and 0 on everything else. Every term of the sum vanishes except one:

$$
H(\mathbf{y}, \mathbf{q}) = -\log q(\text{correct token}).
$$

| Model's probability for the correct token | $0.99$ | $0.9$ | $0.5$ | $0.25$ | $0.01$ | $1/50257$ |
|---|---|---|---|---|---|---|
| Cross-entropy loss (nats) | $0.010$ | $0.105$ | $0.693$ | $1.386$ | $4.605$ | $10.82$ |

Confident and right costs almost nothing; confident and wrong costs a lot.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[3.2, 2.4, 1.9, 1.6, 1.0]])   # mat, floor, sofa, bed, roof
target = torch.tensor([1])                           # the actual next token: "floor"

print(F.cross_entropy(logits, target))               # tensor(1.5103)
p = torch.softmax(logits, dim=-1)
print(p[0, 1], -torch.log(p[0, 1]))                  # tensor(0.2208) tensor(1.5103)
```

`F.cross_entropy` takes the raw logits, applies softmax internally (in a numerically safe way), and returns $-\log q(\text{correct})$.

**It is the same loss as in M7.** Averaged over all the tokens of a text, the cross-entropy with one-hot targets is $-\frac1T\sum_t\log q_\theta(x_t \mid x_{<t})$, the negative log-likelihood of [M7.7](statistics.md#m77-negative-log-likelihood-the-loss). "Minimize cross-entropy" and "maximize likelihood" are two names for one training objective.

!!! llm "Where this shows up in LLMs"
    The number printed as "loss" during pretraining is this cross-entropy, averaged over every position of every sequence in the batch ([§4.6](../math/information-theory.md#46-cross-entropy-loss-maximum-likelihood-minimum-kl)). A freshly initialized GPT-2 starts near $10.82$ (blind guessing); a trained one gets down to around $3$.

!!! question "Check yourself"
    1. The model gives the correct next token probability $0.25$. What is the loss?
    2. Why can't the loss on a token be negative?

??? success "Answers"
    1. $-\log 0.25 = 1.386$ nats.
    2. It is a surprise, $-\log q$ with $q \le 1$ (M8.1).

---

## M8.4 KL divergence: the price of a wrong model

**KL divergence is the extra surprise you pay for using model $q$ when the truth is $p$: cross-entropy minus entropy. It is never negative, and it is zero only when $q = p$.**

$$
\underbrace{H(p, q)}_{\text{what you pay}} \;=\; \underbrace{H(p)}_{\text{unavoidable}} \;+\; \underbrace{\KL(p \,\Vert\, q)}_{\text{the model's fault}} .
$$

!!! definition "Definition M8.4 (Kullback–Leibler divergence)"
    $$
    \KL(p \,\Vert\, q) = H(p, q) - H(p) = \sum_x p(x)\log\frac{p(x)}{q(x)} .
    $$

    (The second form: $\log\frac{p}{q} = \log p - \log q$, so the sum splits into the two terms.) Read $\KL(p \,\Vert\, q)$ as "the divergence of $q$ from $p$".

For the coin: $\KL(p \,\Vert\, q) = 1.204 - 0.693 = 0.511$ nats per flip, the price of overconfidence.

<div class="fig" data-fig="m8-ce-kl"></div>

Drag the orange bars. Whatever you do, the red KL part never goes below zero, and it disappears exactly when the orange bars match the dashed truth ("Set q = p"). With the soft truth, the blue part $H(p)$ never moves: it belongs to the data, not the model.

Three facts to keep:

| Fact | Meaning |
|---|---|
| $\KL(p \,\Vert\, q) \ge 0$, with $= 0$ only if $q = p$ | no model beats the truth; the proof is in [§4.5](../math/information-theory.md#45-kl-divergence) |
| minimizing $H(p, q)$ over $q$ = minimizing $\KL(p \,\Vert\, q)$ | $H(p)$ doesn't depend on the model, so training only ever shrinks the KL part |
| **not symmetric**: $\KL(p \,\Vert\, q) \ne \KL(q \,\Vert\, p)$ | for the coin, $\KL(q \,\Vert\, p) = 0.368 \ne 0.511$; KL is not a distance |

!!! llm "Where this shows up in LLMs"
    - **RLHF** fine-tunes a model $\pi_\theta$ to earn high reward, minus a penalty $\beta\,\KL(\pi_\theta \,\Vert\, \pi_\text{ref})$ that keeps it close to the model it started from ([§21.4](../frontier/post-training.md#214-the-rlhf-objective-and-its-optimal-policy)). Without the leash, it drifts into text that games the reward.
    - **Distillation** trains a small student to match a big teacher's probabilities by minimizing a KL between them.

!!! question "Check yourself"
    1. Truth $p = (0.5,\ 0.5)$, model $q = (0.5,\ 0.5)$. What are $H(p, q)$ and $\KL(p \,\Vert\, q)$?
    2. Training lowers the cross-entropy from 3.2 to 3.0 nats. Which part went down, $H(p)$ or the KL?

??? success "Answers"
    1. $H(p, q) = H(p) = 0.693$ nats and $\KL = 0$: the model is perfect.
    2. The KL. $H(p)$ is a property of the data; only the model's part can change.

---

## M8.5 Perplexity

**Perplexity is $e^{\text{loss}}$: the number of equally likely choices the model is, on average, torn between.**

A model that spreads its probability evenly over $k$ tokens has loss $-\log\frac1k = \log k$, and $e^{\log k} = k$. So perplexity converts a loss in nats back into a count of options.

!!! definition "Definition M8.5 (Perplexity)"
    $$
    \text{PPL} = \exp\!\Big(-\frac{1}{T}\sum_{t=1}^{T}\log q(x_t \mid x_{<t})\Big) = e^{\mathcal{L}},
    $$

    where $\mathcal{L}$ is the average cross-entropy loss per token, in nats.

!!! example "Worked example: four tokens"
    The model gives the actual tokens of a 4-token text the probabilities $0.5,\ 0.25,\ 0.125,\ 0.5$.

    - Losses: $0.693,\ 1.386,\ 2.079,\ 0.693$ nats. Average: $\mathcal{L} = 1.213$ nats.
    - Perplexity: $e^{1.213} = 3.36$. On average the model was as unsure as a fair choice among about 3.4 options.

<div class="fig" data-fig="m8-perplexity"></div>

| Loss $\mathcal{L}$ (nats/token) | Perplexity $e^{\mathcal{L}}$ | Meaning |
|---|---|---|
| $10.82$ | $50{,}257$ | blind guessing over GPT-2's vocabulary |
| $3.3$ | $27$ | roughly GPT-2 small on web text |
| $3.0$ | $20$ | like choosing among 20 equally likely tokens |
| $2.0$ | $7.4$ | |
| $0.693$ | $2$ | a fair coin flip per token |
| $0$ | $1$ | total certainty (impossible for real text) |

A small change in loss is a big change in perplexity: going from $3.0$ to $2.0$ nats cuts the effective number of choices from 20 to 7.4.

!!! warning "Perplexity depends on the tokenizer"
    Two models with different tokenizers cut the same text into different numbers of tokens, so their per-token perplexities are not comparable. Compare them per byte of text instead ([§4.7](../math/information-theory.md#47-perplexity-and-bits-per-byte)).

!!! question "Check yourself"
    1. The model gives the correct next token probability $0.25$ at every position. What are the loss and the perplexity?
    2. A model has perplexity 10. What is its loss in nats?

??? success "Answers"
    1. Loss $-\log 0.25 = 1.386$ nats; perplexity $e^{1.386} = 4$. Like a fair choice among 4 tokens.
    2. $\log 10 = 2.303$ nats.

---

## M8.6 The gradient that trains every LLM: $\mathbf{p} - \mathbf{y}$ { data-toc-label="M8.6 The gradient that trains every LLM: p − y" }

**For logits $\mathbf{z}$, softmax probabilities $\mathbf{p}$ and one-hot target $\mathbf{y}$, the gradient of the cross-entropy loss is simply $\mathbf{p} - \mathbf{y}$: predicted probability minus target, logit by logit.**

Gradient descent ([M5](gradients.md)) needs the gradient of the loss with respect to everything the model computes. It starts at the very end, at the logits. The derivation takes three steps.

!!! recall "Refresher: the derivative facts used below"
    - $\dfrac{\partial\mathcal{L}}{\partial z_k}$ is the slope of the loss with respect to the logit $z_k$, with all the other logits frozen ([M5.1](gradients.md#m51-partial-derivatives-one-knob-at-a-time)).
    - The slope of $e^{z}$ is $e^{z}$ itself, and the slope of $\log u$ is $1/u$.
    - **Chain rule** ([M4](derivatives.md)): if $S$ depends on $z_k$, the slope of $\log S$ is $\dfrac{1}{S}\times(\text{slope of } S)$.

!!! example "Derivation: $\nabla_{\mathbf{z}}\mathcal{L} = \mathbf{p} - \mathbf{y}$"
    Let $y$ be the index of the correct token, and $S = \sum_j e^{z_j}$ the softmax denominator, so $p_k = e^{z_k}/S$.

    **Step 1 · Write the loss with logs.** $\mathcal{L} = -\log p_y = -\log\dfrac{e^{z_y}}{S} = -z_y + \log S$, using $\log\frac{a}{b} = \log a - \log b$ and $\log e^{z_y} = z_y$.

    **Step 2 · Differentiate $-z_y$** with respect to one logit $z_k$: it is $-1$ if $k = y$ and $0$ otherwise. That is $-y_k$, an entry of the one-hot vector, negated.

    **Step 3 · Differentiate $\log S$** with the chain rule ([M4](derivatives.md)): the slope of $\log u$ is $1/u$, and only one term of $S$ contains $z_k$, with slope $e^{z_k}$. So

    $$
    \frac{\partial \log S}{\partial z_k} = \frac{1}{S}\cdot e^{z_k} = p_k .
    $$

    **Add the two parts:**

    $$
    \frac{\partial\mathcal{L}}{\partial z_k} = p_k - y_k,
    \qquad\text{i.e.}\qquad
    \nabla_{\mathbf{z}}\mathcal{L} = \mathbf{p} - \mathbf{y}. \quad\blacksquare
    $$

!!! example "Worked example: logits $(2, 1, 0)$, correct token 1"
    | | token 1 (correct) | token 2 | token 3 |
    |---|---|---|---|
    | logits $\mathbf{z}$ | $2$ | $1$ | $0$ |
    | $\mathbf{p} = \softmax(\mathbf{z})$ | $0.665$ | $0.245$ | $0.090$ |
    | target $\mathbf{y}$ | $1$ | $0$ | $0$ |
    | gradient $\mathbf{p} - \mathbf{y}$ | $-0.335$ | $+0.245$ | $+0.090$ |

    The loss is $-\log 0.665 = 0.408$. One gradient step with $\eta = 1$, $\mathbf{z} \leftarrow \mathbf{z} - (\mathbf{p} - \mathbf{y})$, gives $\mathbf{z} = (2.335,\ 0.755,\ -0.090)$, then $\mathbf{p} = (0.773,\ 0.159,\ 0.068)$, and the loss drops to $0.258$.

<div class="fig" data-fig="m8-grad-step"></div>

How to read the gradient:

- **The correct logit is pushed up** by $1 - p_y$: a lot when the model was wrong, hardly at all when it was right.
- **Every wrong logit is pushed down** in proportion to the probability it took.
- **The entries add up to 0**: probability is moved between tokens, not created.
- **When the model is confident and right**, $\mathbf{p} \approx \mathbf{y}$, and the gradient fades away. Press "Gradient step" a few times and watch it shrink.

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.0], requires_grad=True)   # logits
y = torch.tensor([1.0, 0.0, 0.0])                        # one-hot: token 1 is correct

loss = F.cross_entropy(z[None], torch.tensor([0]))      # PyTorch counts tokens from 0
loss.backward()
print(loss.item())                                       # 0.40760594606399536
print(z.grad)                                            # tensor([-0.3348,  0.2447,  0.0900])
print(torch.softmax(z.detach(), dim=-1) - y)             # tensor([-0.3348,  0.2447,  0.0900])
```

!!! llm "Where this shows up in LLMs"
    This is where every training step of every LLM begins: at each position, the gradient on the $V$ output logits is $\mathbf{p} - \mathbf{y}$. Backpropagation ([Ch. 7](../nn/backprop.md)) then carries it back through every layer. The same result, with the softmax Jacobian behind it, is Theorem 2.8 in [§2.5](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm).

!!! question "Check yourself"
    1. Logits $(2, 1, 0)$, but now token 3 is correct. What is the gradient?
    2. Which logit gets the biggest push in that case, and in which direction?

??? success "Answers"
    1. $\mathbf{p} - \mathbf{y} = (0.665,\ 0.245,\ 0.090 - 1) = (0.665,\ 0.245,\ -0.910)$.
    2. Token 3's logit: its gradient is $-0.910$, so gradient descent raises it by $0.910\,\eta$. Token 1, which wrongly took most of the probability, is pushed down the most of the others.

---

## Key takeaways

- The **surprise** of an outcome is $-\log p$: 0 for a sure thing, 1 bit for a coin flip, more for rarer events. Surprises of independent events add.
- **Entropy** $H(p) = -\sum p\log p$ is the average surprise. It is 0 for a certain outcome and largest, $\log V$, for a uniform one.
- **Cross-entropy** $H(p, q) = -\sum p\log q$ is the average surprise of model $q$ on data from $p$. With a one-hot target it is $-\log q(\text{correct})$, the LLM loss, and it equals the negative log-likelihood of M7.
- **KL divergence** $\KL(p \,\Vert\, q) = H(p, q) - H(p) \ge 0$ is the model's avoidable part of the loss. It is not symmetric. RLHF penalizes $\KL(\pi_\theta \,\Vert\, \pi_\text{ref})$.
- **Perplexity** $e^{\mathcal{L}}$ is the effective number of equally likely choices: loss $1.386$ nats is perplexity 4.
- The gradient of softmax cross-entropy with respect to the logits is **$\mathbf{p} - \mathbf{y}$**: up for the correct token, down for the others in proportion to their probability.

## Practice

1. Compute the surprise of an event with probability $1/32$ in bits, and of one with probability $0.2$ in nats.
2. Compute the entropy of $(0.25,\ 0.25,\ 0.5)$ in bits, and compare it with the maximum for three outcomes, $\log_2 3 = 1.585$.
3. A model predicts $\mathbf{q} = (0.7,\ 0.2,\ 0.1)$ and the correct token is the second one. What is the loss? What would the perplexity be if the model did this at every position?
4. Truth $p = (0.5,\ 0.5)$, model $q = (0.6,\ 0.4)$. Compute $H(p, q)$, $H(p)$ and $\KL(p \,\Vert\, q)$ in nats. Compare with the $q = (0.9,\ 0.1)$ example of M8.3.
5. A model's loss falls from $2.3$ to $2.0$ nats per token. What happens to its perplexity?
6. Logits $\mathbf{z} = (1,\ 2,\ 0)$ and the correct token is the second. Compute $\mathbf{p}$, the loss and the gradient by hand, then check with PyTorch.

??? success "Solutions"
    1. $-\log_2\frac1{32} = 5$ bits. $-\log 0.2 = 1.609$ nats.
    2. $0.25\times2 + 0.25\times2 + 0.5\times1 = 1.5$ bits, a little below the maximum $1.585$ because the outcomes aren't equally likely.
    3. Loss $= -\log 0.2 = 1.609$ nats. Perplexity $e^{1.609} = 5$: as unsure as a fair choice among 5 tokens.
    4. $H(p, q) = -0.5\log0.6 - 0.5\log0.4 = 0.5\times0.511 + 0.5\times0.916 = 0.714$ nats. $H(p) = 0.693$. $\KL = 0.714 - 0.693 = 0.020$ nats, far smaller than $0.511$ for the overconfident $(0.9, 0.1)$.
    5. From $e^{2.3} = 9.97$ to $e^{2.0} = 7.39$: about 10 choices down to about 7.4.
    6. $e^{\mathbf{z}} = (2.718,\ 7.389,\ 1)$, sum $11.107$, so $\mathbf{p} = (0.245,\ 0.665,\ 0.090)$. Loss $-\log 0.665 = 0.408$. Gradient $\mathbf{p} - \mathbf{y} = (0.245,\ -0.335,\ 0.090)$. Check:

        ```python
        import torch, torch.nn.functional as F
        z = torch.tensor([1.0, 2.0, 0.0], requires_grad=True)
        loss = F.cross_entropy(z[None], torch.tensor([1]))
        loss.backward()
        print(loss.item(), z.grad)    # 0.40760594606399536 tensor([ 0.2447, -0.3348,  0.0900])
        ```

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 4 §4.1](../math/information-theory.md#41-information-content-why-log-p) (why $-\log p$ is the *only* sensible measure of surprise) · [§4.2](../math/information-theory.md#42-entropy) (entropy and its maximum, with proofs) · [§4.3](../math/information-theory.md#43-source-coding-compression-is-prediction) (compression is prediction: why next-token prediction works) · [§4.5](../math/information-theory.md#45-kl-divergence) (why KL is never negative; forward vs reverse KL) · [§4.6](../math/information-theory.md#46-cross-entropy-loss-maximum-likelihood-minimum-kl) (cross-entropy = MLE = minimum KL) · [§4.7](../math/information-theory.md#47-perplexity-and-bits-per-byte) (perplexity and bits per byte).
    - **Math in Depth:** [Entropy](../math-in-depth/information-theory/entropy.md) · [Cross-entropy, KL and mutual information](../math-in-depth/information-theory/kl-divergence.md) · [Compression and coding](../math-in-depth/information-theory/coding.md).
    - **Books:** David MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itprnn/book.html) (free; Ch. 2 and 4) · Goodfellow et al., *Deep Learning*, [Ch. 3.13: Information Theory](https://www.deeplearningbook.org/contents/prob.html).
