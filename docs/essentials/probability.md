---
seo_title: "Probability & Distributions for Machine Learning and LLMs"
description: "Probability for LLMs: distributions, conditional probability, Bayes' rule, the chain rule that scores a sentence, softmax with temperature, and sampling tokens."
level: core
time: "55 min"
---

# M6. Probability & Distributions

!!! abstract "In this lesson"
    **You'll learn**

    - read a probability distribution and check that it is valid
    - compute a conditional probability from a table, and use Bayes' rule without falling for the base-rate trap
    - score a whole sentence with the chain rule of probability, the way a language model does
    - turn scores into probabilities with softmax, and predict what temperature does
    - sample a token from a distribution with one random number

    **Why it matters:** a language model *is* a probability distribution. At every step it outputs probabilities for the next token. It scores text by multiplying them, and it writes text by sampling from them.

!!! prereq "Before you start"
    - [M1. Functions, Exponentials & Logarithms](functions.md): $e^x$, $\log$, $\sum$ and $\prod$, and the softmax worked example in [M1.3](functions.md#why-softmax-uses-ex).

This is where the lesson is heading. A language model gives every token a probability *given the tokens before it*, and multiplies them to score the whole sentence. By the end of the lesson you'll be able to explain every number in this figure.

<div class="fig" data-fig="m6-sentence-score"></div>

!!! watch "Watch (15 min)"
    3Blue1Brown, *Bayes theorem, the geometry of changing beliefs*: conditional probability and Bayes' rule as areas of rectangles. The picture behind [M6.4](#m64-bayes-rule).

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/HZGCoVF3YvM" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [The medical test paradox, and redesigning Bayes' rule](https://www.youtube.com/watch?v=lG4VkPoG3ko): the base-rate trap of M6.4, with a neat shortcut.
    - Andrej Karpathy, [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo): the first hour builds a tiny language model from counts, turns them into probabilities and samples names from it. M6 to M8 in code.
    - Brown University, [Seeing Theory](https://seeing-theory.brown.edu/): interactive visualizations of basic probability and distributions.

---

## M6.1 Probability distributions

**A probability distribution lists every possible outcome with a number between 0 and 1, and the numbers add up to 1.**

A fair die:

| Outcome $x$ | 1 | 2 | 3 | 4 | 5 | 6 | total |
|---|---|---|---|---|---|---|---|
| $p(x)$ | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 | 1 |

A language model after "The cat sat on the". Pretend the vocabulary has only five tokens (toy numbers):

| Next token $x$ | mat | floor | sofa | bed | roof | total |
|---|---|---|---|---|---|---|
| $p(x)$ | 0.492 | 0.221 | 0.134 | 0.099 | 0.054 | 1.000 |

!!! definition "Definition M6.1 (Discrete probability distribution)"
    A **discrete distribution** gives every outcome $x$ in a list a probability $p(x)$ with

    $$
    p(x) \ge 0 \quad\text{for every } x, \qquad \sum_{x} p(x) = 1 .
    $$

    A **random variable** $X$ is a quantity whose value is decided by chance: the die roll, the next token. We write $P(X = x) = p(x)$, "the probability that $X$ comes out as $x$".

Two rules follow from "it all adds up to 1":

| Rule | Formula | Example (next token) |
|---|---|---|
| **complement** | $P(\text{not } A) = 1 - P(A)$ | $P(\text{not mat}) = 1 - 0.492 = 0.508$ |
| **either–or** (outcomes that can't happen together) | $P(A \text{ or } B) = P(A) + P(B)$ | $P(\text{mat or floor}) = 0.492 + 0.221 = 0.713$ |

In code a distribution is just an array of non-negative numbers that sums to 1:

```python
import numpy as np

p = np.array([0.492, 0.221, 0.134, 0.099, 0.054])   # mat, floor, sofa, bed, roof
print(p.min() >= 0, p.sum())                          # True 1.0
```

!!! llm "Where this shows up in LLMs"
    At every position, an LLM outputs one distribution over its whole vocabulary: 50,257 tokens for GPT-2, about 128,000 for Llama 3. A distribution over a list of $V$ outcomes is called a **categorical** distribution ([§3.5](../math/probability.md#categorical-one-roll-of-a-v-sided-possibly-unfair-die)).

!!! question "Check yourself"
    1. A distribution over three outcomes is $(0.5,\ 0.3,\ q)$. What must $q$ be?
    2. For a fair die, what is $P(\text{even})$? What is $P(\text{not } 6)$?

??? success "Answers"
    1. $q = 1 - 0.5 - 0.3 = 0.2$.
    2. $P(\text{even}) = P(2) + P(4) + P(6) = 3/6 = 0.5$. $P(\text{not } 6) = 1 - 1/6 = 5/6$.

---

## M6.2 Joint and conditional probability

**A conditional probability is a probability after you learn something: keep only the cases where it is true, then rescale them so they add up to 1.**

One random day. $X$ is the weather, $Y$ is whether a person carries an umbrella. The table gives the probability of each combination (the **joint** distribution):

| | umbrella | no umbrella | row total |
|---|---|---|---|
| **sun** | 0.05 | 0.55 | **0.60** |
| **rain** | 0.30 | 0.10 | **0.40** |
| column total | **0.35** | **0.65** | **1.00** |

- **Joint**, one cell: $P(\text{rain and umbrella}) = 0.30$.
- **Marginal**, a row or column total: $P(\text{rain}) = 0.30 + 0.10 = 0.40$.
- **Conditional**: you're told it is raining. Only the rain row is still possible. Rescale it by its total so it adds up to 1:

$$
P(\text{umbrella} \mid \text{rain}) = \frac{0.30}{0.40} = 0.75,
\qquad
P(\text{no umbrella} \mid \text{rain}) = \frac{0.10}{0.40} = 0.25 .
$$

The bar $\mid$ is read "given".

!!! definition "Definition M6.2 (Conditional probability)"
    $$
    P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)},
    $$

    the probability of $A$ once you know $B$ happened (with $P(B) > 0$). Multiply both sides by $P(B)$ to get the **product rule**:

    $$
    P(A \text{ and } B) = P(B)\, P(A \mid B).
    $$

    Check with the table: $P(\text{rain})\,P(\text{umbrella} \mid \text{rain}) = 0.40\times0.75 = 0.30$ ✓.

**Order matters.** $P(\text{umbrella} \mid \text{rain}) = 0.75$, but $P(\text{rain} \mid \text{umbrella}) = 0.30/0.35 = 0.857$. Different questions, different rows of the table.

**Independence.** $A$ and $B$ are **independent** if learning $B$ doesn't change the probability of $A$: $P(A \mid B) = P(A)$. Two dice are independent. Weather and umbrellas are not: $P(\text{umbrella}) = 0.35$, but $P(\text{umbrella} \mid \text{rain}) = 0.75$.

!!! llm "Where this shows up in LLMs"
    Every number an LLM outputs is a conditional probability: $p(\text{next token} \mid \text{everything so far})$. Change the context and the distribution changes, just as learning "rain" changed the umbrella odds. Writing a good prompt is choosing what to condition on ([§25.1](../applied/prompting.md#in-context-learning-as-inference)).

!!! question "Check yourself"
    1. From the table, what is $P(\text{sun} \mid \text{no umbrella})$?
    2. Are "the first die shows 6" and "the second die shows 6" independent? What is the probability of both?

??? success "Answers"
    1. Keep the "no umbrella" column: $0.55/0.65 = 0.846$.
    2. Yes. By the product rule, $P(\text{both}) = \frac16\times\frac16 = \frac1{36}$.

---

## M6.3 The chain rule: how a language model scores a sentence

**The probability of a whole sequence is a product of next-item probabilities, each one conditioned on everything before it.**

Apply the product rule twice to three tokens $x_1, x_2, x_3$:

$$
p(x_1, x_2, x_3) = p(x_1)\; p(x_2 \mid x_1)\; p(x_3 \mid x_1, x_2).
$$

In words: the probability of the first token, times the probability of the second given the first, times the probability of the third given the first two. The same works for any length.

!!! definition "Definition M6.3 (Chain rule of probability)"
    For a sequence of $T$ tokens,

    $$
    p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_{<t}),
    $$

    where $x_t$ is the token at position $t$, $x_{<t}$ is shorthand for "all the tokens before position $t$" (nothing, when $t = 1$), and $\prod$ multiplies the factors ([M1.6](functions.md#m16-sums-and-products-as-loops)).

    It holds for **any** sequence and any distribution. Nothing is assumed or approximated.

!!! example "Worked example: scoring “The cat sat on the mat”"
    These are the toy numbers in the figure at the top of the page. Each row is one next-token probability.

    | $t$ | Token $x_t$ | $p(x_t \mid x_{<t})$ | Running product | $\log p(x_t \mid x_{<t})$ |
    |---|---|---|---|---|
    | 1 | The | $0.04$ | $0.04$ | $-3.22$ |
    | 2 | ␣cat | $0.008$ | $0.00032$ | $-4.83$ |
    | 3 | ␣sat | $0.12$ | $3.84\times10^{-5}$ | $-2.12$ |
    | 4 | ␣on | $0.55$ | $2.11\times10^{-5}$ | $-0.60$ |
    | 5 | ␣the | $0.60$ | $1.27\times10^{-5}$ | $-0.51$ |
    | 6 | ␣mat | $0.49$ | $6.21\times10^{-6}$ | $-0.71$ |

    So $p(\text{sentence}) = 6.21\times10^{-6}$ and $\log p = -11.99$: the sum of the last column.

What the numbers say:

- **"cat" after "The" is the least likely step** ($0.008$): many words could follow "The". Once "The cat sat on" is known, "the" is very likely ($0.60$).
- **Probabilities of whole texts are tiny**, even for perfectly normal sentences. That is why models add **log-probabilities** instead of multiplying probabilities ([M1.4](functions.md#why-ml-works-with-log-probabilities)).
- **Plausible text scores higher.** In the figure, switch to "…on the moon": only the last factor changes ($0.004$), and the log-probability drops to $-16.8$. The scrambled "mat the on sat cat The" scores $-37.58$.

```python
import math

# P(token | all the tokens before it), toy numbers for "The cat sat on the mat"
probs = [0.04, 0.008, 0.12, 0.55, 0.60, 0.49]

print(math.prod(probs))                    # 6.20928e-06
print(sum(math.log(p) for p in probs))     # -11.989465610769669
```

!!! llm "Where this shows up in LLMs"
    This is the definition of an **autoregressive language model** ([§9.1](../nn/language-modeling.md#91-what-a-language-model-is)): GPT, Llama and Claude all compute one factor $p_\theta(x_t \mid x_{<t})$ at a time. The same factorization gives the model its three jobs:

    - **scoring** text: add up the log-probabilities, as above;
    - **generating** text: sample a token from one factor, append it, repeat ([M6.6](#m66-sampling-the-next-token));
    - **training**: make the log-probability of real text as high as possible ([M7](statistics.md), [M8](information.md)).

!!! question "Check yourself"
    1. Write $p(x_1, x_2, x_3, x_4)$ as a chain of four factors.
    2. A model gives "I" probability $0.1$, "am" after "I" $0.3$, and "here" after "I am" $0.05$. What is the probability of "I am here", and its log-probability?

??? success "Answers"
    1. $p(x_1)\,p(x_2 \mid x_1)\,p(x_3 \mid x_1, x_2)\,p(x_4 \mid x_1, x_2, x_3)$.
    2. $0.1\times0.3\times0.05 = 0.0015$. $\log 0.0015 = -2.303 - 1.204 - 2.996 = -6.50$.

---

## M6.4 Bayes' rule

**Bayes' rule turns $P(\text{evidence} \mid \text{cause})$ into $P(\text{cause} \mid \text{evidence})$. A rare cause stays fairly unlikely even after evidence that looks strong.**

A disease affects 1% of people. A test catches 90% of sick people, and wrongly flags 10% of healthy people. **You test positive. How likely is it that you are sick?** Most people guess about 90%. Count 1,000 people instead:

- 10 are sick, and the test catches 9 of them.
- 990 are healthy, and the test wrongly flags 10% of them: 99 people.
- 108 people test positive, and only 9 of them are sick.

$$
P(\text{sick} \mid \text{positive}) = \frac{9}{9 + 99} = \frac{9}{108} = 8.3\%.
$$

<div class="fig" data-fig="m6-bayes-grid"></div>

The healthy group is so much larger that its 10% false alarms (99 people) swamp the true positives (9 people). Move the "Sick (prevalence)" slider up to 20% and the same test becomes far more convincing.

!!! definition "Definition M6.4 (Bayes' rule)"
    $$
    P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)},
    \qquad
    P(B) = P(B \mid A)\,P(A) + P(B \mid \text{not }A)\,P(\text{not }A).
    $$

    | Term | Name | In the example |
    |---|---|---|
    | $P(A)$ | **prior**: belief before the evidence | $P(\text{sick}) = 0.01$ |
    | $P(B \mid A)$ | **likelihood** of the evidence if $A$ is true | $P(\text{positive} \mid \text{sick}) = 0.9$ |
    | $P(B)$ | total probability of the evidence | $0.9\times0.01 + 0.1\times0.99 = 0.108$ |
    | $P(A \mid B)$ | **posterior**: belief after the evidence | $0.009/0.108 = 0.083$ |

??? proof "Why it's true (optional)"
    **Step 1 · Write "A and B" two ways** with the product rule of M6.2:

    $$
    P(A \text{ and } B) = P(B)\,P(A \mid B) = P(A)\,P(B \mid A).
    $$

    **Step 2 · Divide** both sides by $P(B)$.

    **Step 3 · The denominator.** $B$ happens either together with $A$ or together with "not $A$", and these can't both happen, so their probabilities add (M6.1). Write each with the product rule. $\blacksquare$

**Evidence accumulates.** Take a second, independent test and it is positive again. Today's posterior is tomorrow's prior: start from $8.3\%$ instead of $1\%$, and the same formula gives $45\%$.

!!! llm "Where this shows up in LLMs"
    - **Guardrails and evals.** A classifier that flags harmful text faces the same trap: when harmful text is rare, most flags can be false alarms even for an accurate classifier ([§3.3](../math/probability.md#33-bayes-theorem) works through one).
    - **In-context learning** can be read as Bayesian inference: the examples in a prompt are evidence about which task you want ([§25.1](../applied/prompting.md#in-context-learning-as-inference)).

!!! question "Check yourself"
    1. Same test (catches 90%, 10% false alarms), but 20% of people are sick. Out of 1,000 people, how many test positive, and what is $P(\text{sick} \mid \text{positive})$?
    2. Why does a rare disease make a positive test less convincing?

??? success "Answers"
    1. 200 sick → 180 positive. 800 healthy → 80 positive. $P(\text{sick} \mid \text{positive}) = 180/260 = 69\%$.
    2. The false alarms come from the healthy group. The rarer the disease, the larger that group, so the more false alarms there are for each true positive.

---

## M6.5 Softmax and temperature

**Softmax turns any list of scores into a probability distribution. Temperature divides the scores first: a low temperature sharpens the distribution, a high one flattens it.**

A model's last layer produces one raw score per token, called a **logit** (a vector $\mathbf{z}$). Logits can be any real numbers. You met the fix in [M1.3](functions.md#why-softmax-uses-ex):

$$
\softmax(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}} .
$$

Exponentiating makes every score positive; dividing by the total makes them add up to 1. Bigger logit, bigger probability.

!!! example "Worked example: softmax of $(2, 1, 0)$ at three temperatures"
    **Temperature** $T$ divides every logit before the softmax: $\softmax(\mathbf{z}/T)$.

    | $T$ | $\mathbf{z}/T$ | $e^{z_i/T}$ | sum | probabilities |
    |---|---|---|---|---|
    | $1$ | $(2,\ 1,\ 0)$ | $(7.389,\ 2.718,\ 1)$ | $11.107$ | $(0.665,\ 0.245,\ 0.090)$ |
    | $0.5$ | $(4,\ 2,\ 0)$ | $(54.60,\ 7.389,\ 1)$ | $62.99$ | $(0.867,\ 0.117,\ 0.016)$ |
    | $2$ | $(1,\ 0.5,\ 0)$ | $(2.718,\ 1.649,\ 1)$ | $5.367$ | $(0.506,\ 0.307,\ 0.186)$ |

    Lower $T$ stretches the gaps between logits, so the top token takes more of the probability. Higher $T$ shrinks the gaps, so the distribution evens out.

<div class="fig" data-fig="m6-softmax-temp"></div>

What the figure shows, and why:

- **$T \to 0$**: the top token gets nearly all the probability (this is **greedy** choice). **$T \to \infty$**: every token gets the same probability.
- **Adding the same number to every logit changes nothing** (tick "Add 5 to every logit"). The factor $e^5$ appears in every term, top and bottom, and cancels.
- **Only differences matter:** $p_i/p_j = e^{(z_i - z_j)/T}$. At $T = 1$, a logit 1 higher means $e \approx 2.7$ times more probable.

```python
import torch

z = torch.tensor([2.0, 1.0, 0.0])           # logits for three tokens
for T in [1.0, 0.5, 2.0]:
    print(T, torch.softmax(z / T, dim=-1))
# 1.0 tensor([0.6652, 0.2447, 0.0900])
# 0.5 tensor([0.8668, 0.1173, 0.0159])
# 2.0 tensor([0.5065, 0.3072, 0.1863])
print(torch.softmax(z + 5, dim=-1))         # tensor([0.6652, 0.2447, 0.0900]): shifting changes nothing
```

!!! llm "Where this shows up in LLMs"
    The **temperature** setting of an LLM API is exactly this $T$ ([§18.3](../inference/decoding.md#183-temperature)). Low values give focused, repeatable answers; higher values give more varied ones. Softmax also turns attention scores into attention weights ([§12.2](../transformer/attention.md#122-scaled-dot-product-attention)).

!!! question "Check yourself"
    1. What is the softmax of $(5, 5, 5)$? Of $(105, 105, 105)$?
    2. As the temperature goes up, does the top token's probability go up or down?

??? success "Answers"
    1. Both are $(\frac13, \frac13, \frac13)$: equal logits give equal probabilities, and adding 100 to all of them changes nothing.
    2. Down: the distribution flattens toward uniform, so the top token loses probability to the others.

---

## M6.6 Sampling the next token

**To sample from a distribution, lay the probabilities end to end on a ruler from 0 to 1, pick a uniformly random point, and take the segment it lands in.**

The five-token distribution as a ruler. Each token owns a segment as long as its probability:

| Token | mat | floor | sofa | bed | roof |
|---|---|---|---|---|---|
| probability | $0.492$ | $0.221$ | $0.134$ | $0.099$ | $0.054$ |
| segment of the ruler | $0$ – $0.492$ | $0.492$ – $0.713$ | $0.713$ – $0.847$ | $0.847$ – $0.946$ | $0.946$ – $1$ |

Draw a **uniform** random number $u$ between 0 and 1 (every value equally likely). If $u = 0.637$, it lands in floor's segment, so the sample is "floor". A segment of length $0.221$ catches $u$ exactly $22.1\%$ of the time, so each token comes up with exactly its probability.

<div class="fig" data-fig="m6-sampling"></div>

Press "Draw 10,000": the observed shares settle onto the true probabilities. A few draws are noisy; many draws are reliable. [M7](statistics.md#m75-averages-settle-down-lln-and-clt) explains how fast that happens.

```python
import numpy as np

tokens = ["mat", "floor", "sofa", "bed", "roof"]
p = np.array([0.492, 0.221, 0.134, 0.099, 0.054])

cum = np.cumsum(p)                            # the ruler: [0.492 0.713 0.847 0.946 1.   ]
u = 0.637                                     # a uniform random number in [0, 1)
k = np.searchsorted(cum, u, side="right")     # the first segment that ends after u
print(tokens[k])                              # floor

rng = np.random.default_rng(1)
draws = rng.choice(len(p), size=100_000, p=p) # NumPy does the same for you
print(np.bincount(draws) / len(draws))        # [0.49267 0.21969 0.13394 0.10011 0.05359]
```

In PyTorch, `torch.multinomial(p, num_samples=1)` draws a token index from `p`.

**Sampling versus greedy.** Greedy decoding always takes the most likely token ("mat", every time). Sampling usually takes "mat" but sometimes "floor", and about one time in twenty "roof". That variety is what makes sampled text sound natural, and also what lets it wander.

!!! llm "Where this shows up in LLMs"
    Text generation is a loop: compute the next-token distribution, apply the temperature, sample, append the token, repeat ([§18.1](../inference/decoding.md#181-the-generation-loop)). Real vocabularies have a long tail of individually unlikely tokens that together hold real probability, so decoders usually cut the tail off first with **top-k** or **top-p** ([§18.4](../inference/decoding.md#184-truncation-top-k-top-p-min-p)).

!!! question "Check yourself"
    1. With the ruler above, which token does $u = 0.95$ pick? And $u = 0.10$?
    2. You sample 1,000 times from this distribution. About how many times do you expect "roof"?

??? success "Answers"
    1. $0.95$ is in roof's segment ($0.946$ – $1$). $0.10$ is in mat's segment.
    2. About $1000\times0.054 = 54$ times (it will vary a little from run to run).

---

## Key takeaways

- A **distribution** gives each outcome a probability $\ge 0$, and the probabilities add up to 1. An LLM outputs one over its whole vocabulary at every step.
- A **conditional probability** $P(A \mid B) = P(A \text{ and } B)/P(B)$ keeps only the cases where $B$ is true and rescales them. Order matters: $P(A \mid B) \ne P(B \mid A)$.
- The **chain rule** $p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$ is how a language model scores text, generates it, and is trained on it. In practice, add log-probabilities.
- **Bayes' rule** turns $P(B \mid A)$ into $P(A \mid B)$. When $A$ is rare, false positives from "not $A$" can dominate.
- **Softmax** turns logits into probabilities. **Temperature** divides the logits: $T < 1$ sharpens, $T > 1$ flattens. Adding a constant to every logit changes nothing.
- **Sampling** picks a token with one uniform random number and the cumulative probabilities. Over many samples, frequencies match the probabilities.

## Practice

1. A distribution over A, B, C is $(0.5,\ 0.3,\ 0.2)$. Compute $P(\text{not A})$ and $P(\text{A or C})$.
2. From the weather table in M6.2, compute $P(\text{rain} \mid \text{no umbrella})$. Then check the product rule: $P(\text{no umbrella})\,P(\text{rain} \mid \text{no umbrella})$ should give a cell of the table.
3. A model gives the tokens of "Hello world !" the probabilities $0.02$, $0.15$ (for "world" after "Hello") and $0.4$ (for "!" after "Hello world"). Compute the probability of the sequence and its log-probability.
4. 2% of emails are phishing. A filter catches 95% of phishing emails and wrongly flags 1% of good ones. An email is flagged. What is the probability that it is phishing? Use 10,000 emails, then check with Bayes' rule.
5. Compute the softmax of $\mathbf{z} = (0,\ \log 2,\ \log 3)$ at $T = 1$ and at $T = 0.5$. (Hint: $e^{\log a} = a$.)
6. Write a Python function `sample(p, u)` that returns the index picked by the ruler method, check it on $\mathbf{p} = (0.5, 0.3, 0.2)$ with $u = 0.65$, then compare it with `np.random.default_rng(0).choice` over 10,000 draws.

??? success "Solutions"
    1. $P(\text{not A}) = 1 - 0.5 = 0.5$. $P(\text{A or C}) = 0.5 + 0.2 = 0.7$.
    2. $P(\text{rain} \mid \text{no umbrella}) = 0.10/0.65 = 0.154$. Check: $0.65\times0.154 = 0.10$, the rain/no-umbrella cell ✓.
    3. $0.02\times0.15\times0.4 = 0.0012$. $\log 0.0012 = \log 0.02 + \log 0.15 + \log 0.4 = -3.912 - 1.897 - 0.916 = -6.725$.
    4. Of 10,000 emails, 200 are phishing and 190 of them are flagged; 9,800 are good and 98 of them are flagged. $P(\text{phishing} \mid \text{flagged}) = 190/288 = 66\%$. Bayes: $\dfrac{0.95\times0.02}{0.95\times0.02 + 0.01\times0.98} = \dfrac{0.019}{0.0288} = 0.66$ ✓.
    5. $T = 1$: $e^{z_i} = (1, 2, 3)$, sum 6, so $\mathbf{p} = (\frac16, \frac26, \frac36) = (0.167, 0.333, 0.5)$. $T = 0.5$: $e^{2z_i} = (1, 4, 9)$, sum 14, so $\mathbf{p} = (0.071, 0.286, 0.643)$. Halving the temperature squared every probability ratio.
    6. Code:

        ```python
        import numpy as np

        def sample(p, u):
            return int(np.searchsorted(np.cumsum(p), u, side="right"))

        p = np.array([0.5, 0.3, 0.2])
        print(sample(p, 0.65))                       # 1  (the second outcome: 0.5 ≤ 0.65 < 0.8)
        rng = np.random.default_rng(0)
        mine = [sample(p, rng.random()) for _ in range(10_000)]
        print(np.bincount(mine) / 10_000)            # [0.499  0.2989 0.2021]
        theirs = np.random.default_rng(0).choice(3, size=10_000, p=p)
        print(np.bincount(theirs) / 10_000)          # [0.499  0.2989 0.2021]  (same draws: choice uses the same ruler)
        ```

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 3 §3.1](../math/probability.md#31-random-variables-and-distributions) (random variables, continuous distributions) · [§3.2](../math/probability.md#32-joint-marginal-conditional) (joint, marginal, conditional, and a proof of the chain rule) · [§3.3](../math/probability.md#33-bayes-theorem) (Bayes with a guardrail example) · [§3.9](../math/probability.md#39-sampling-from-a-categorical-and-the-gumbel-max-trick) (sampling, and the Gumbel-max trick) · [Ch. 2, softmax and cross-entropy](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm) (the derivative of softmax).
    - **Math in Depth:** [Probability, conditioning and Bayes](../math-in-depth/probability/foundations.md) · [Several random variables](../math-in-depth/probability/joint.md) · [The distribution zoo](../math-in-depth/probability/distributions.md).
    - **Free courses and books:** Joe Blitzstein, [Harvard Stat 110](https://projects.iq.harvard.edu/stat110) (lectures and a free book; the gold standard) · Goodfellow et al., *Deep Learning*, [Ch. 3: Probability and Information Theory](https://www.deeplearningbook.org/contents/prob.html).
