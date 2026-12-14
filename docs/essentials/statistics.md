---
seo_title: "Mean, Variance, the Normal Distribution & Maximum Likelihood"
description: "Statistics for ML: mean, variance, why noise grows like √n, the normal curve, z-scores and LayerNorm, the LLN and CLT, maximum likelihood and the NLL loss."
level: core
time: "55 min"
---

# M7. Mean, Variance, the Normal Distribution & Maximum Likelihood

!!! abstract "In this lesson"
    **You'll learn**

    - summarize data with its mean and standard deviation, and compute both by hand
    - explain why a sum of $n$ independent noisy numbers has spread $\sqrt n$ times larger, and why attention divides by $\sqrt{d}$
    - read the normal distribution and its 68–95–99.7 rule
    - standardize numbers into z-scores, the idea inside LayerNorm
    - fit a parameter by maximum likelihood, and turn it into the negative log-likelihood loss that trains LLMs

    **Why it matters:** variance arguments decide how networks are initialized and why attention scores are scaled; standardization is in every Transformer block; and "maximize the likelihood of the training text" is the definition of pretraining.

!!! prereq "Before you start"
    - [M6. Probability & Distributions](probability.md): distributions, independence, the chain rule of probability.
    - [M1](functions.md) logs ($\log(ab) = \log a + \log b$) and [M4](derivatives.md) derivatives, both used once in M7.6.

Two numbers summarize a pile of data: where it sits (the **mean**) and how spread out it is (the **standard deviation**). The figure shows both for the eight numbers used in M7.1 and M7.2.

<div class="fig" data-fig="m7-mean-spread"></div>

!!! watch "Watch (31 min)"
    3Blue1Brown, *But what is the Central Limit Theorem?*: mean, variance, standard deviation, why spreads grow like $\sqrt n$, and where the bell curve comes from. Covers M7.1 to M7.5.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/zeJD6dqJ5lo" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [The Normal Distribution, Clearly Explained!!!](https://www.youtube.com/watch?v=rzFX5NWojp0): the bell curve and what $\mu$ and $\sigma$ do to it.
    - StatQuest, [Maximum Likelihood, clearly explained!!!](https://www.youtube.com/watch?v=XepXtl9YKwc): fitting a distribution to data by maximum likelihood, with pictures.
    - StatQuest, [In Statistics, Probability is not Likelihood.](https://www.youtube.com/watch?v=pYxNSUDSFH4): the difference between the two words in M7.6.

---

## M7.1 The mean

**The mean is the balance point of the data: add everything up and divide by how many there are.**

Eight numbers: $2, 4, 4, 4, 5, 5, 7, 9$. Their sum is $40$, so the mean is $40/8 = 5$. In the figure it is the red line: put the dots on a ruler and it would balance there.

!!! definition "Definition M7.1 (Mean and expected value)"
    The **mean** of $n$ numbers $x_1, \dots, x_n$ is

    $$
    \mu = \frac{1}{n}\sum_{i=1}^{n} x_i .
    $$

    The **expected value** of a random variable $X$ with distribution $p$ is the probability-weighted average of its values:

    $$
    \E[X] = \sum_x x\,p(x).
    $$

    It is the mean you would get from a very long run of samples. ($\mu$ is the Greek "mu"; you'll also see $\bar x$ for the mean of data.)

!!! example "Worked example: two expected values"
    **A fair die.** $\E[X] = 1\cdot\frac16 + 2\cdot\frac16 + \dots + 6\cdot\frac16 = \frac{21}{6} = 3.5$. No single roll gives 3.5; it is the long-run average.

    **A game.** You win \$10 with probability $0.1$, \$1 with probability $0.3$, and nothing otherwise. $\E[\text{win}] = 10\times0.1 + 1\times0.3 + 0\times0.6 = 1.3$. Over many games you average \$1.30 per game.

```python
import numpy as np

x = np.array([2, 4, 4, 4, 5, 5, 7, 9])
print(x.mean())                          # 5.0

values = np.arange(1, 7)                 # a fair die
probs = np.full(6, 1 / 6)
print((values * probs).sum())            # 3.5   (= Σ x·p(x))
```

!!! question "Check yourself"
    1. What is the mean of $1, 2, 3, 10$?
    2. A coin shows heads with probability $0.7$. You score 1 for heads and 0 for tails. What is the expected score?

??? success "Answers"
    1. $16/4 = 4$. One large value pulls the mean up a lot.
    2. $1\times0.7 + 0\times0.3 = 0.7$. The expected value of a 0/1 outcome is its probability of being 1.

---

## M7.2 Variance and standard deviation

**The variance is the average squared distance from the mean. The standard deviation is its square root, back in the original units.**

!!! example "Worked example: the spread of $2, 4, 4, 4, 5, 5, 7, 9$"
    | $x_i$ | 2 | 4 | 4 | 4 | 5 | 5 | 7 | 9 | sum |
    |---|---|---|---|---|---|---|---|---|---|
    | distance $x_i - \mu$ | $-3$ | $-1$ | $-1$ | $-1$ | $0$ | $0$ | $2$ | $4$ | $0$ |
    | squared $(x_i - \mu)^2$ | 9 | 1 | 1 | 1 | 0 | 0 | 4 | 16 | 32 |

    - **Variance:** $32/8 = 4$.
    - **Standard deviation:** $\sqrt4 = 2$.

    The plain distances always add up to 0 (that is what makes $\mu$ the balance point), so we square them first: negative and positive distances both count.

!!! definition "Definition M7.2 (Variance, standard deviation)"
    $$
    \sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2,
    \qquad
    \sigma = \sqrt{\sigma^2}.
    $$

    For a random variable, $\Var(X) = \E\big[(X - \E[X])^2\big]$. $\sigma$ is the Greek "sigma"; the standard deviation is in the same units as the data (metres, dollars), the variance in squared units.

In the figure at the top, pick "same mean, more spread": the mean stays at 5 but $\sigma$ grows to $3.77$, and the shaded band $\mu \pm \sigma$ widens. A fair die has variance $2.92$ and standard deviation $1.71$.

!!! warning "Divide by $n$ or by $n - 1$?"
    Some formulas divide by $n - 1$ instead of $n$ (the "sample" variance, slightly larger, preferred when estimating from a small sample). NumPy's `np.var` and `np.std` divide by $n$ by default; PyTorch's `torch.var` and `torch.std` divide by $n - 1$. For thousands of numbers the difference is negligible.

### How spreads combine: noise grows like $\sqrt n$

Three rules do almost all the work:

| Operation | Effect | Example |
|---|---|---|
| add a constant: $X + c$ | variance unchanged | shifting all data by 10 doesn't change its spread |
| scale: $aX$ | variance $\times a^2$, standard deviation $\times\lvert a\rvert$ | data in cm instead of m: $\sigma$ is $100\times$ larger |
| add **independent** $X + Y$ | **variances add**: $\Var(X + Y) = \Var X + \Var Y$ | two dice: $2.92 + 2.92 = 5.83$ |

Variances add, standard deviations don't. So for a sum of $n$ independent numbers, each with standard deviation $\sigma$:

$$
\Var(\text{sum}) = n\sigma^2 \quad\Longrightarrow\quad \text{standard deviation of the sum} = \sqrt{n}\,\sigma .
$$

And for their **average** (the sum times $\frac1n$, so the variance times $\frac1{n^2}$): standard deviation $\sigma/\sqrt n$.

```python
import numpy as np

rng = np.random.default_rng(0)
for n in [1, 4, 16, 64, 256]:
    x = rng.standard_normal((100_000, n))       # 100,000 rows of n independent numbers, σ = 1
    sums = x.sum(axis=1)
    print(n, sums.std().round(2), (sums / n).std().round(3))
# n   std of the sum   std of the average
# 1   1.0              1.0
# 4   2.0              0.5
# 16  4.01             0.25
# 64  7.99             0.125
# 256 16.01            0.063
```

$\times4$ more numbers, $\times2$ bigger sum spread and $\times2$ smaller average spread. That square root shows up all over deep learning.

!!! example "Worked example: why attention divides by $\sqrt{d}$"
    Attention compares a query vector $\mathbf{q}$ and a key vector $\mathbf{k}$ with a dot product $\mathbf{q}\cdot\mathbf{k} = \sum_{i=1}^{d} q_ik_i$ ([M2](vectors.md)). Suppose their $d$ entries are independent with mean 0 and variance 1. Each product $q_ik_i$ then has mean 0 and variance 1, and the dot product is a sum of $d$ of them:

    - variance $d$, standard deviation $\sqrt d$. With $d = 64$: about 8.
    - Divide by $\sqrt d$ and the standard deviation is back to 1, for any $d$.

    ```python
    rng = np.random.default_rng(0)
    d = 64
    q = rng.standard_normal((20_000, d))        # 20,000 random query vectors
    k = rng.standard_normal((20_000, d))        # and key vectors
    scores = (q * k).sum(axis=1)                # 20,000 dot products
    print(scores.std().round(2))                # 8.04
    print((scores / np.sqrt(d)).std().round(3)) # 1.005
    ```

!!! llm "Where this shows up in LLMs"
    - **Scaled attention** divides scores by $\sqrt{d_h}$ for exactly this reason ([§12.3](../transformer/attention.md#123-why-divide-by-sqrtd_h)). Without it, scores in large heads are so spread out that softmax puts nearly all weight on one token and learning stalls.
    - **Initialization** chooses the spread of random starting weights so that signals neither explode nor vanish as they pass through many layers ([§8.2](../nn/training.md#82-initialization-from-a-variance-argument)).

!!! question "Check yourself"
    1. You multiply every number in a data set by 10. What happens to the mean, the variance and the standard deviation?
    2. Why is the standard deviation of a sum of $d$ independent numbers, each with standard deviation 1, equal to $\sqrt d$ and not $d$?

??? success "Answers"
    1. Mean $\times10$, variance $\times100$, standard deviation $\times10$.
    2. Variances add, so the variance of the sum is $d\times1 = d$, and the standard deviation is its square root. Positive and negative errors partly cancel, so the spread grows more slowly than the number of terms.

---

## M7.3 The normal distribution

**The bell curve. Two numbers describe it completely: its mean $\mu$ (where the centre is) and its standard deviation $\sigma$ (how wide it is).**

So far every distribution was a list of outcomes. Some quantities can take any value on a line: a height, a weight in a network. For those, a **density** curve $p(x)$ replaces the list, and **probabilities are areas** under the curve: $P(a \le X \le b)$ is the area between $a$ and $b$. The total area is 1.

<div class="fig" data-fig="m7-normal"></div>

!!! definition "Definition M7.3 (Normal distribution)"
    The **normal** (or **Gaussian**) distribution with mean $\mu$ and standard deviation $\sigma$, written $\mathcal{N}(\mu, \sigma^2)$, has density

    $$
    p(x) = \frac{1}{\sigma\sqrt{2\pi}}\;e^{-\frac{(x - \mu)^2}{2\sigma^2}} .
    $$

    Read it from the inside out:

    - $(x - \mu)/\sigma$ is how many standard deviations $x$ is from the centre.
    - $e^{-(\ldots)^2/2}$ is 1 at the centre and drops fast on both sides, symmetrically.
    - $\frac{1}{\sigma\sqrt{2\pi}}$ scales the height so that the total area is exactly 1.

    $\mathcal{N}(0, 1)$ is the **standard normal**.

The rule worth memorizing:

| Range | Probability |
|---|---|
| $\mu \pm 1\sigma$ | $68.3\%$ |
| $\mu \pm 2\sigma$ | $95.4\%$ |
| $\mu \pm 3\sigma$ | $99.7\%$ |

!!! example "Worked example: heights"
    Adult heights in some group are roughly normal with $\mu = 170$ cm and $\sigma = 10$ cm.

    - About 68% are between 160 and 180 cm ($\mu \pm \sigma$).
    - About 95% are between 150 and 190 cm ($\mu \pm 2\sigma$).
    - Taller than 190 cm: half of the remaining 4.6%, so about 2.3%.

Move the $\sigma$ slider down to $0.3$ in the figure: the peak rises above 1. That is allowed, because a density is not a probability; only areas are, and the area stays 1.

```python
import torch

torch.manual_seed(0)
W = torch.randn(768, 768) * 0.02            # 589,824 numbers drawn from N(0, 0.02²)
print(W.mean().item(), W.std().item())      # -4.08e-05 0.02000577   (≈ 0 and ≈ 0.02)
print((W.abs() < 2 * 0.02).float().mean().item())   # 0.9548  (95% within 2σ)
```

`torch.randn` draws from the standard normal; multiplying by $0.02$ scales the standard deviation to $0.02$ (rule 2 of M7.2).

!!! llm "Where this shows up in LLMs"
    GPT-2 starts every weight matrix with numbers drawn from $\mathcal{N}(0, 0.02^2)$, exactly the line above ([§8.2](../nn/training.md#gpt-2s-initialization)). The normal distribution also describes, approximately, the noise in averages (M7.5), which is why it appears whenever we talk about error bars.

!!! question "Check yourself"
    1. Test scores are normal with $\mu = 500$, $\sigma = 100$. What range holds about 95% of scores? About what share scores above 700?
    2. What happens to the curve when $\sigma$ doubles?

??? success "Answers"
    1. $300$ to $700$ ($\mu \pm 2\sigma$). Above 700: about $(100\% - 95.4\%)/2 = 2.3\%$.
    2. It becomes twice as wide and half as tall, so the area stays 1.

---

## M7.4 Standardization: z-scores and LayerNorm

**Subtract the mean, then divide by the standard deviation. Whatever the original units, the result has mean 0 and standard deviation 1.**

A height of 185 cm, in a group with $\mu = 170$ and $\sigma = 10$, is

$$
z = \frac{x - \mu}{\sigma} = \frac{185 - 170}{10} = 1.5
$$

standard deviations above average. That number, the **z-score**, means the same thing for heights, prices or neuron activations.

!!! example "Worked example: standardizing the eight numbers"
    With $\mu = 5$ and $\sigma = 2$:

    | $x$ | 2 | 4 | 4 | 4 | 5 | 5 | 7 | 9 |
    |---|---|---|---|---|---|---|---|---|
    | $z = (x - 5)/2$ | $-1.5$ | $-0.5$ | $-0.5$ | $-0.5$ | $0$ | $0$ | $1$ | $2$ |

    The new numbers have mean 0 and standard deviation 1. Tick "Standardize" in the figure at the top of the page: the dots keep their shape, and only the axis changes.

**LayerNorm** does exactly this to each token's vector inside a Transformer. A token is represented by $d$ numbers. LayerNorm computes the mean $\mu$ and standard deviation $\sigma$ of *those $d$ numbers*, standardizes them, and then applies two learned vectors, a scale $\boldsymbol\gamma$ and a shift $\boldsymbol\beta$:

$$
\operatorname{LayerNorm}(\mathbf{x}) = \boldsymbol\gamma \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \boldsymbol\beta ,
$$

where $\odot$ multiplies entry by entry and $\epsilon$ (about $10^{-5}$) prevents division by zero. Training can learn any $\boldsymbol\gamma$ and $\boldsymbol\beta$; they start at 1 and 0, so at first LayerNorm *is* standardization:

```python
import torch

x = torch.tensor([[2.0, 4, 4, 4, 5, 5, 7, 9]])   # one token vector with d = 8 features
ln = torch.nn.LayerNorm(8)                       # γ starts at 1, β at 0
print(ln(x))
# tensor([[-1.5000, -0.5000, -0.5000, -0.5000,  0.0000,  0.0000,  1.0000,  2.0000]],
#        grad_fn=<NativeLayerNormBackward0>)
```

Same z-scores as the table.

!!! llm "Where this shows up in LLMs"
    Every Transformer block normalizes the token vectors twice, once before attention and once before the feed-forward network ([§13.1](../transformer/block.md#131-anatomy-of-a-block)). Keeping each vector at a standard scale stops numbers from drifting larger or smaller through dozens of layers, and makes training stable. Llama and most recent models use **RMSNorm**, which skips subtracting the mean ([§8.3](../nn/training.md#83-normalization-layers)).

!!! question "Check yourself"
    1. Standardize $10, 20, 30$.
    2. After LayerNorm (with $\boldsymbol\gamma = 1$, $\boldsymbol\beta = 0$), what are the mean and the standard deviation of a token's vector?

??? success "Answers"
    1. $\mu = 20$, $\sigma = \sqrt{(100 + 0 + 100)/3} = 8.165$, so $z = (-1.22,\ 0,\ 1.22)$.
    2. Mean 0 and standard deviation 1 (up to the tiny $\epsilon$).

---

## M7.5 Averages settle down: LLN and CLT

**Average more independent samples and the average gets closer to the true mean (the law of large numbers). Its remaining error is bell-shaped and shrinks like $1/\sqrt n$ (the central limit theorem).**

Roll a fair die $n$ times and average the rolls. The true mean is 3.5:

| Rolls $n$ | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|---|
| average (one run) | 2.8 | 3.67 | 3.574 | 3.4989 | 3.49914 |

**Law of large numbers (LLN).** The average of $n$ independent draws from the same distribution gets closer and closer to the expected value as $n$ grows. That is why the sampling figure in [M6.6](probability.md#m66-sampling-the-next-token) settled down.

**Central limit theorem (CLT).** It also says what the leftover error looks like. For large $n$, the average of $n$ independent draws, from almost any distribution with mean $\mu$ and standard deviation $\sigma$, is approximately

$$
\mathcal{N}\!\left(\mu,\ \Big(\frac{\sigma}{\sqrt n}\Big)^2\right):
$$

bell-shaped, centred on the truth, with standard deviation $\sigma/\sqrt n$ (that is M7.2's rule for averages).

<div class="fig" data-fig="m7-clt"></div>

Start at $n = 1$: the draws come from a lopsided distribution, nothing like a bell. Increase $n$ and the histogram of averages turns into the orange bell curve and narrows: $\sigma/\sqrt n = 1, 0.71, 0.5, 0.35, \dots$

| Samples $n$ | Standard deviation of the average |
|---|---|
| 100 | $\sigma/10$ |
| 400 | $\sigma/20$: twice as precise |
| 10,000 | $\sigma/100$: ten times as precise |

**To halve the error, you need four times as many samples.**

!!! llm "Where this shows up in LLMs"
    - **Mini-batch gradients** ([M5.5](gradients.md#m55-stochastic-gradient-descent-and-mini-batches)) are averages over $B$ examples, so their noise shrinks like $1/\sqrt B$. A batch 4× larger gives a gradient only 2× less noisy, which is part of why batch sizes stop helping beyond a point ([§5.4](../math/optimization.md#54-stochastic-gradient-descent)).
    - **Eval scores have error bars.** An accuracy is an average of 0/1 scores. A 0/1 score that is 1 with probability $p$ has variance $p(1 - p)$, so with $p = 0.8$ on $n = 400$ questions the standard deviation of the accuracy is $\sqrt{0.8\times0.2/400} = 0.02$. About 95% of the time it lands within $\pm 2\times0.02 = \pm 4$ points of the true value: a 2-point gain on such a benchmark could be noise.

!!! question "Check yourself"
    1. How many more samples do you need to make an average 10 times more precise?
    2. What is the standard deviation of the average of 100 die rolls? (One roll has $\sigma = 1.71$.)

??? success "Answers"
    1. $10^2 = 100$ times more, since the error shrinks like $1/\sqrt n$.
    2. $1.71/\sqrt{100} = 0.171$. So the average of 100 rolls is usually within about $\pm0.34$ of 3.5.

---

## M7.6 Maximum likelihood

**To fit a parameter, choose the value under which the data you actually saw is most probable.**

You flip a coin 10 times and see **7 heads and 3 tails**. The coin may be unfair: call its unknown probability of heads $\theta$ (Greek "theta", the usual letter for parameters). What is the best guess for $\theta$?

For any candidate $\theta$, the probability of your exact sequence of flips is a product, because the flips are independent (M6.2): $\theta$ for each head, $1 - \theta$ for each tail.

$$
L(\theta) = \theta^7\,(1 - \theta)^3 .
$$

| Candidate $\theta$ | 0.3 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 |
|---|---|---|---|---|---|---|
| $L(\theta)$ | $0.000075$ | $0.00098$ | $0.00179$ | $\mathbf{0.00222}$ | $0.00168$ | $0.00048$ |

The data is most probable at $\theta = 0.7$.

<div class="fig" data-fig="m7-mle-coin"></div>

!!! definition "Definition M7.4 (Likelihood, maximum likelihood)"
    For data $x_1, \dots, x_n$ and a model $p_\theta$ with parameter $\theta$, the **likelihood** is the probability of the data, read as a function of $\theta$:

    $$
    L(\theta) = \prod_{i=1}^{n} p_\theta(x_i).
    $$

    The **maximum likelihood estimate** (MLE) $\hat\theta$ ("theta hat") is the $\theta$ that makes $L(\theta)$ largest.

    *Probability* and *likelihood* use the same formula. Probability asks "with $\theta$ fixed, how likely is each outcome?" Likelihood asks "with the data fixed, how well does each $\theta$ explain it?"

!!! recall "Refresher: slopes and peaks"
    The derivative $\frac{d}{d\theta}f$ is the slope of $f$ at $\theta$ ([M4](derivatives.md)). At the top of a smooth hill the ground is flat, so the slope is 0. Two slopes are needed below:

    - the slope of $\log\theta$ is $\dfrac{1}{\theta}$ (check at $\theta = 0.5$: $\log 0.501 - \log 0.5 = 0.0020$, and $0.0020/0.001 = 2 = 1/0.5$);
    - the slope of $\log(1 - \theta)$ is $-\dfrac{1}{1 - \theta}$: the same rule, with a minus sign because $1 - \theta$ goes *down* as $\theta$ goes up.

!!! example "Worked example: finding the peak exactly"
    **Step 1 · Take the log.** The log turns the product into a sum ([M1.4](functions.md#m14-logarithms)), and it doesn't move the peak, because $\log$ only goes up as its input goes up:

    $$
    \log L(\theta) = 7\log\theta + 3\log(1 - \theta).
    $$

    **Step 2 · Differentiate**, using the two slopes in the refresher:

    $$
    \frac{d}{d\theta}\log L = \frac{7}{\theta} - \frac{3}{1 - \theta}.
    $$

    **Step 3 · The peak is where the slope is 0:** $\dfrac{7}{\theta} = \dfrac{3}{1 - \theta}$, so $7(1 - \theta) = 3\theta$, so $7 = 10\theta$, so $\hat\theta = 0.7$.

The answer is the obvious one, the observed fraction of heads. What matters is the recipe, which works for models where no obvious answer exists, including a neural network with billions of parameters.

!!! question "Check yourself"
    1. You see 3 heads in 12 flips. What is the maximum likelihood estimate of $\theta$?
    2. Why can we maximize $\log L$ instead of $L$?

??? success "Answers"
    1. $\hat\theta = 3/12 = 0.25$.
    2. $\log$ is increasing: whichever $\theta$ gives the largest $L$ also gives the largest $\log L$.

---

## M7.7 Negative log-likelihood: the loss

**Take the log, flip the sign, and average. "Maximize the likelihood" becomes "minimize an average loss", and that loss trains every LLM.**

Three harmless changes turn the likelihood into a loss:

| Change | Why it is allowed | Why it helps |
|---|---|---|
| take the $\log$ | $\log$ is increasing, so the best $\theta$ doesn't move | the product of many tiny probabilities becomes a sum, which doesn't underflow |
| flip the sign | the largest $\log L$ is the smallest $-\log L$ | optimizers *minimize* losses ([M5](gradients.md)) |
| divide by $n$ | a positive constant doesn't move the best $\theta$ | an average is comparable across data sets of any size |

!!! definition "Definition M7.5 (Negative log-likelihood)"
    $$
    \text{NLL}(\theta) = -\frac{1}{n}\sum_{i=1}^{n}\log p_\theta(x_i),
    $$

    the average **surprise** of the model at each data point. Minimizing it gives exactly the maximum likelihood estimate.

For the coin with 7 heads in 10 flips: $\text{NLL}(0.7) = -\frac{1}{10}(7\log 0.7 + 3\log 0.3) = 0.611$ nats per flip, against $\text{NLL}(0.5) = \log 2 = 0.693$ for a fair coin. Lower is better.

Why the log is not optional: with 10,000 flips, the likelihood itself is far too small for any computer.

```python
import numpy as np

theta = np.linspace(0.01, 0.99, 99)           # candidate values 0.01, 0.02, ..., 0.99
heads, tails = 7000, 3000                     # 10,000 flips

L = theta**heads * (1 - theta)**tails         # the likelihood itself...
print(L.max())                                # 0.0   ...underflows to 0 for every θ

nll = -(heads * np.log(theta) + tails * np.log(1 - theta)) / (heads + tails)
best = np.argmin(nll)
print(theta[best], nll[best])                 # 0.7000000000000001 0.6108643020548934
```

**For a language model** the data is real text, and the chain rule (M6.3) gives the probability of each token given the ones before it. The NLL is the average surprise at each actual next token:

$$
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t \mid x_{<t}).
$$

For "The cat sat on the mat" in M6.3, the log-probabilities add up to $-11.99$ over 6 tokens, so the NLL is $11.99/6 = 2.00$ nats per token.

!!! llm "Where this shows up in LLMs"
    **Pretraining is maximum likelihood.** The loss printed during LLM training is this NLL, averaged over every token in the batch; in [M8](information.md) you'll meet it under its other name, **cross-entropy**. For the simplest language model, a table of next-token probabilities, the maximum likelihood answer is "count and divide", just like 7/10 for the coin ([§9.2](../nn/language-modeling.md#92-n-gram-models-counting-is-maximum-likelihood)).

!!! question "Check yourself"
    1. What is the NLL per flip of $\theta = 0.25$ for data with 3 heads in 12 flips?
    2. A model gives the correct next token probability $0.5$ at every position of a 100-token text. What is its NLL?

??? success "Answers"
    1. $-\frac{1}{12}(3\log0.25 + 9\log0.75) = -(0.25\times(-1.386) + 0.75\times(-0.288)) = 0.562$ nats.
    2. $-\log 0.5 = 0.693$ nats per token, whatever the length.

---

## Key takeaways

- The **mean** $\mu$ is the balance point; the **expected value** $\E[X] = \sum_x x\,p(x)$ is the long-run mean of a random variable.
- The **variance** is the average squared distance from the mean; the **standard deviation** $\sigma$ is its square root, in the data's units.
- For independent noise, **variances add**: a sum of $n$ terms has spread $\sqrt n\,\sigma$ and an average $\sigma/\sqrt n$. That is why attention divides scores by $\sqrt{d}$.
- The **normal** distribution $\mathcal{N}(\mu, \sigma^2)$ holds 68% / 95% / 99.7% of its probability within 1 / 2 / 3 standard deviations. Probabilities are areas under a density.
- **Standardizing**, $z = (x - \mu)/\sigma$, gives mean 0 and standard deviation 1. LayerNorm standardizes each token vector, then applies a learned scale and shift.
- **LLN:** averages converge to the expected value. **CLT:** their error is roughly normal and shrinks like $1/\sqrt n$; 4× the data halves the error.
- **Maximum likelihood** picks the parameters that make the observed data most probable. Minimizing the **negative log-likelihood**, the average $-\log p$, is the same thing, and it is the LLM pretraining loss.

## Practice

1. For the data $3, 5, 7, 9, 11$: compute the mean, the variance and the standard deviation, and the z-score of 11.
2. $X$ is 0 with probability $0.5$, 1 with probability $0.3$, and 4 with probability $0.2$. Compute $\E[X]$ and $\Var(X)$.
3. You roll 100 dice ($\sigma = 1.71$ each). What are the mean and the standard deviation of their *sum*? Of their *average*?
4. A model's weights start as $\mathcal{N}(0, 0.02^2)$. What share of the weights is larger than $0.04$ in absolute value?
5. You flip a coin 12 times and see 3 heads. (a) Write the log-likelihood $\log L(\theta)$. (b) Find $\hat\theta$ by setting the derivative to 0. (c) Compute the NLL per flip at $\hat\theta$ and at $\theta = 0.5$.
6. Check the attention argument yourself: draw 20,000 pairs of random vectors with $d = 256$ entries from $\mathcal{N}(0, 1)$ and print the standard deviation of their dot products, before and after dividing by $\sqrt{256}$. What do you expect?

??? success "Solutions"
    1. Mean $35/5 = 7$. Distances $-4, -2, 0, 2, 4$, squares $16, 4, 0, 4, 16$, sum 40, variance $40/5 = 8$, standard deviation $\sqrt8 = 2.83$. The z-score of 11 is $(11 - 7)/2.83 = 1.41$.
    2. $\E[X] = 0\times0.5 + 1\times0.3 + 4\times0.2 = 1.1$. $\Var(X) = (0 - 1.1)^2\times0.5 + (1 - 1.1)^2\times0.3 + (4 - 1.1)^2\times0.2 = 0.605 + 0.003 + 1.682 = 2.29$.
    3. Sum: mean $100\times3.5 = 350$, standard deviation $\sqrt{100}\times1.71 = 17.1$. Average: mean 3.5, standard deviation $1.71/\sqrt{100} = 0.171$.
    4. $0.04 = 2\sigma$, and 95.4% of a normal lies within $2\sigma$, so about $4.6\%$ of the weights are larger than $0.04$ in absolute value.
    5. (a) $\log L(\theta) = 3\log\theta + 9\log(1 - \theta)$. (b) $\dfrac{3}{\theta} - \dfrac{9}{1 - \theta} = 0$ gives $3(1 - \theta) = 9\theta$, so $\hat\theta = 3/12 = 0.25$. (c) $\text{NLL}(0.25) = 0.562$ nats; $\text{NLL}(0.5) = 0.693$ nats. The MLE has the lower loss, as it must.
    6. Expect $\sqrt{256} = 16$ before and 1 after:

        ```python
        import numpy as np
        rng = np.random.default_rng(0)
        q = rng.standard_normal((20_000, 256))
        k = rng.standard_normal((20_000, 256))
        s = (q * k).sum(axis=1)
        print(s.std().round(2), (s / 16).std().round(3))    # 15.96 0.998
        ```

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 3 §3.4](../math/probability.md#34-expectation-and-variance) (expectation and variance, with proofs of the rules) · [§3.5](../math/probability.md#gaussian-normal-the-bell-curve) (the Gaussian) · [§3.6](../math/probability.md#36-law-of-large-numbers-clt-and-monte-carlo) (LLN and CLT, with proofs) · [§3.7](../math/probability.md#37-maximum-likelihood-estimation-mle) (maximum likelihood, including for a whole vocabulary) · [§8.2–8.3](../nn/training.md#82-initialization-from-a-variance-argument) (initialization and normalization layers).
    - **Math in Depth:** [Random variables and expectation](../math-in-depth/probability/random-variables.md) · [Inequalities and limit theorems](../math-in-depth/probability/limit-theorems.md) · [Estimation, MLE and MAP](../math-in-depth/statistics/estimation.md).
    - **Free books:** Deisenroth, Faisal & Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/), Ch. 6 (probability and distributions) and Ch. 8 (maximum likelihood) · Joe Blitzstein, [Harvard Stat 110](https://projects.iq.harvard.edu/stat110).
