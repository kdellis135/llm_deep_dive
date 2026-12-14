---
seo_title: "Self-Attention Explained: Derivations, Proofs & Code"
description: "Scaled dot-product attention with exact shapes, why scores are divided by sqrt(d), causal masking, the attention backward pass, multi-head attention, and induction heads."
level: core
time: "75 min"
---

# 12. Attention

!!! abstract "In this chapter"
    **You'll learn**

    - attention as a **soft, learnable dictionary lookup**: queries, keys and values
    - scaled dot-product attention step by step, with every shape, on a 4-token example you can follow by hand
    - why scores are divided by $\sqrt{d_h}$
    - how the **causal mask** lets one forward pass train $T$ next-token predictions, and what happens without it (a real experiment)
    - **multi-head attention**, its cost, and what real heads in GPT-2 actually do (previous-token, induction and "sink" heads)

    **Why it matters:** attention is the only place in a Transformer where tokens exchange information. Everything else operates on each position separately. Understanding attention means understanding how an LLM uses its context.

!!! prereq "Before you start"
    - [M2. Vectors & the Dot Product](../essentials/vectors.md): a dot product is large when two vectors point the same way.
    - [M3. Matrices](../essentials/matrices.md): matrix multiplication, the shape rule, transposes and `(B, T, C)` tensors.
    - [M6.5 Softmax and temperature](../essentials/probability.md#m65-softmax-and-temperature): softmax turns scores into probabilities; large scores make it peaky.
    - [M7.2 Variance](../essentials/statistics.md#m72-variance-and-standard-deviation): variances of independent terms add (used in §12.3).
    - [Ch. 11](positions.md): each token arrives as a $d$-dimensional vector that already knows its position.
    - Only for the optional §12.5: [Ch. 7](../nn/backprop.md) (backprop) and the softmax Jacobian of [§2.5](../math/calculus.md#25-matrix-calculus-you-will-actually-use).

!!! watch "Watch"
    3Blue1Brown, *Attention in transformers, step-by-step* (Deep Learning Ch. 6, 26 min): the same "fluffy blue creature" picture as §12.2, animated.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/eMlx5fFNoYc" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [The matrix math behind transformer neural networks, one step at a time](https://www.youtube.com/watch?v=KphmOJnLAdI): $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ and the softmax as matrices, with small numbers.
    - Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY): the section "the mathematical trick in self-attention" builds attention from a running average, exactly as in §12.1.
    - Reading: J. Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/); L. Weng, [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/). Interactive: [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) and B. Bycroft's [LLM Visualization](https://bbycroft.net/llm).

    **MIT lectures:** 15.773 [Transformers I](https://www.youtube.com/watch?v=IeF7aATDaw4) · 6.7960 [L08 Transformers](https://www.youtube.com/watch?v=Q1HOKrNeh2M).

---

## 12.1 From averaging to attention

**Each position wants to gather information from the positions before it. Attention is a weighted average whose weights the model computes from the data.**

Start with the simplest choice: a plain **average** of the previous positions,

$$
\mathbf{y}_t = \frac1t\sum_{s\le t}\mathbf{x}_s ,
$$

where $\mathbf{x}_s$ is the vector at position $s$ and $\mathbf{y}_t$ is the output at position $t$.

!!! example "Worked example: averaging as a matrix, $T = 3$"
    As a matrix, $\mathbf{Y} = \mathbf{A}\mathbf{X}$ with a lower-triangular $\mathbf{A}$:

    $$
    \mathbf{A} = \begin{pmatrix}1&0&0\\ \tfrac12&\tfrac12&0\\ \tfrac13&\tfrac13&\tfrac13\end{pmatrix}.
    $$

    Row $t$ says how much of each position goes into $\mathbf{y}_t$. Each row sums to 1.

    Karpathy's "mathematical trick" builds this $\mathbf{A}$ by filling the upper triangle of a zero matrix with $-\infty$ and applying a row-wise softmax: $e^{0} = 1$ for the visible positions, $e^{-\infty} = 0$ for the future, then divide by the row sum.

A uniform average treats every past token as equally relevant. **Attention makes the weights data-dependent**: each position computes how relevant every earlier position is to it, and averages accordingly. It works like a soft dictionary lookup. Every position emits three vectors:

- a **query** $\mathbf{q}_t$: "what am I looking for?"
- a **key** $\mathbf{k}_s$: "what do I contain?"
- a **value** $\mathbf{v}_s$: "what do I pass on if selected?"

The output at $t$ is a weighted average of the values, weighted by how well the query matches each key.

| | Python `dict` | Attention |
|---|---|---|
| Lookup | `d[query]`: the one exactly matching key | every key, scored by similarity to the query |
| Returns | one value | a *blend* of all values, weighted by the scores |
| Learnable? | no | yes: it's differentiable, so queries, keys and values are learned |

## 12.2 Scaled dot-product attention

**The recipe in one sentence: score every query against every key with a dot product, hide the future, softmax each row, and use the weights to average the values.**

Follow it on a toy 4-token example, "a fluffy blue creature", where the noun should collect the meaning of its adjectives. The numbers are hand-made so that each step is readable:

<div class="fig" data-fig="c12-steps"></div>

!!! example "Worked example: the row for "creature""
    The toy embeddings have 4 features (noun, modifier, fluffy, blue) and the head size is $d_h = 2$. The projections are chosen by hand: nouns ask "where are my modifiers?", modifiers answer "here", and values carry fluffiness and blueness.

    | Token | query $\mathbf{q}$ | key $\mathbf{k}$ | value $\mathbf{v}$ |
    |---|---|---|---|
    | a | (0, 0) | (1, 0) | (0, 0) |
    | fluffy | (0, 0) | (2, 0) | (1, 0) |
    | blue | (0, 0) | (2, 0) | (0, 1) |
    | creature | (2, 0) | (0, 2) | (0, 0) |

    For "creature" ($t = 4$):

    1. **Scores:** $\mathbf{q}_4\cdot\mathbf{k}_s/\sqrt2$ for $s = 1..4$ is $(2, 4, 4, 0)/1.414 = (1.41, 2.83, 2.83, 0)$.
    2. **Mask:** nothing to hide, it's the last position.
    3. **Softmax:** $(0.106, 0.434, 0.434, 0.026)$. The two adjectives get most of the weight.
    4. **Weighted sum:** $\mathbf{y}_4 = 0.434\,(1,0) + 0.434\,(0,1) = (0.43, 0.43)$: "creature" now carries "fluffy" and "blue".

    The other rows have zero queries, so all their scores are 0 and the softmax is a plain average over the visible positions: back to §12.1.

Now the general definition.

!!! definition "Definition 12.1 (Scaled dot-product attention)"
    For input rows $\mathbf{X}\in\R^{T\times d}$, projections $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V\in\R^{d\times d_h}$ (the paper's convention; see [Notation](../start/notation.md)):

    $$
    \mathbf{Q} = \mathbf{X}\mathbf{W}_Q,\quad \mathbf{K} = \mathbf{X}\mathbf{W}_K,\quad \mathbf{V} = \mathbf{X}\mathbf{W}_V\qquad(\text{each }T\times d_h),
    $$

    $$
    \operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \underbrace{\softmax\!\Big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}} + \mathbf{M}\Big)}_{\mathbf{A}\ \in\ \R^{T\times T}}\mathbf{V}\ \in\R^{T\times d_h},
    $$

    with the softmax applied to each row and $\mathbf{M}$ the causal mask ($M_{ts} = 0$ for $s\le t$, $-\infty$ for $s>t$).

What each symbol is:

| Symbol | Shape | Meaning |
|---|---|---|
| $T$ | | number of tokens in the sequence |
| $d$, $d_h$ | | model width, and the (smaller) width of one attention head |
| $\mathbf{X}$ | $T\times d$ | one row per token |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ | $T\times d_h$ | queries, keys, values: one row per token |
| $\mathbf{Q}\mathbf{K}^\top$ | $T\times T$ | entry $(t,s)$ is $\mathbf{q}_t\cdot\mathbf{k}_s$ |
| $\mathbf{A}$ | $T\times T$ | attention weights: each row is a probability distribution over the positions that row may see |
| output | $T\times d_h$ | one new vector per position |

Per position, with $s_{ts} = \mathbf{q}_t^\top\mathbf{k}_s/\sqrt{d_h}$:

$$
a_{ts} = \frac{\exp(s_{ts})}{\sum_{s'\le t}\exp(s_{ts'})},\qquad \mathbf{y}_t = \sum_{s\le t}a_{ts}\,\mathbf{v}_s.
$$

The whole thing is five lines of PyTorch:

```python
--8<-- "code/attention.py:sdpa"
```

The test suite checks this function against PyTorch's fused `F.scaled_dot_product_attention`, checks that rows sum to 1, and checks that the upper triangle of $\mathbf{A}$ is exactly zero.

??? intuition "Attention is a kernel smoother (optional)"
    $\mathbf{y}_t = \sum_s\frac{\kappa(\mathbf{q}_t,\mathbf{k}_s)}{\sum_{s'}\kappa(\mathbf{q}_t,\mathbf{k}_{s'})}\mathbf{v}_s$ with the kernel $\kappa(\mathbf{q},\mathbf{k}) = \exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$.

    That's the Nadaraya–Watson estimator from 1960s statistics: predict at a query point by averaging the values at nearby keys, weighted by a similarity kernel. The difference is that a Transformer **learns** the space ($\mathbf{W}_Q,\mathbf{W}_K$) in which similarity is measured ([Tsai et al., 2019](https://arxiv.org/abs/1908.11775)).

!!! question "Check yourself"
    1. $T = 10$, $d = 64$, $d_h = 16$. What are the shapes of $\mathbf{W}_Q$, $\mathbf{Q}$, $\mathbf{Q}\mathbf{K}^\top$ and the output?
    2. In the toy example, what would $\mathbf{y}_4$ be if "fluffy" had key $(0,0)$?
    3. Why must each row of $\mathbf{A}$ sum to 1?

    ??? success "Answers"
        1. $\mathbf{W}_Q$: $64\times16$. $\mathbf{Q}$: $10\times16$. $\mathbf{Q}\mathbf{K}^\top$: $10\times10$. Output: $10\times16$.
        2. Scores become $(1.41, 0, 2.83, 0)$, weights $\approx(0.18, 0.04, 0.74, 0.04)$, so $\mathbf{y}_4\approx(0.04, 0.74)$: mostly "blue".
        3. It's a softmax, and that makes $\mathbf{y}_t$ a weighted *average* of the values: the output stays on the same scale however many tokens there are.

## 12.3 Why divide by $\sqrt{d_h}$? { data-toc-label="12.3 Why divide by √dₕ?" }

**Without the division, dot products of long vectors are large, the softmax becomes one-hot, and learning stalls.**

Turn the scaling off in the widget and increase $d$: one key takes all the weight.

<div class="widget" data-widget="attention-scaling"></div>

!!! theorem "Proposition 12.1 (Dot products grow like $\sqrt{d_h}$)"
    If $\mathbf{q},\mathbf{k}\in\R^{d_h}$ have independent entries with mean 0 and variance 1, then $\E[\mathbf{q}^\top\mathbf{k}] = 0$ and $\Var(\mathbf{q}^\top\mathbf{k}) = d_h$. Hence $\Var(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) = 1$ for every $d_h$.

??? proof "Why this is true (optional)"
    **Step 1 · One term.** $q_ik_i$ has mean $\E q_i\E k_i = 0$ (independent, mean 0) and variance $\E[q_i^2]\E[k_i^2] = 1\cdot1 = 1$.

    **Step 2 · Add the terms.** The $d_h$ terms are independent, so their variances add ([M7.2](../essentials/statistics.md#m72-variance-and-standard-deviation)): $\Var\sum_iq_ik_i = d_h$.

    **Step 3 · Scale.** Dividing by $\sqrt{d_h}$ divides the variance by $d_h$. $\blacksquare$

Why do large scores hurt?

1. With unit-variance scores, the softmax is reasonably spread out.
2. With $d_h = 128$ and no scaling, scores have standard deviation $\sqrt{128}\approx 11.3$. The largest score dominates and the softmax becomes nearly one-hot.
3. The softmax's Jacobian $\diag(\mathbf{a})-\mathbf{a}\mathbf{a}^\top$ (Thm 2.7) then goes to **zero**: if $\mathbf{a}\approx\mathbf{e}_j$, every entry $a_i(\delta_{ik}-a_k)\approx0$.
4. Gradients through the attention weights vanish, and the queries and keys stop learning.

!!! key "Key idea"
    Dividing by $\sqrt{d_h}$ keeps the softmax in its responsive regime at initialization, whatever the head size. It is the same idea as a softmax temperature ([M6.5](../essentials/probability.md#m65-softmax-and-temperature)) of $\sqrt{d_h}$.

## 12.4 Causal masking: $T$ predictions from one pass { data-toc-label="12.4 Causal masking: T predictions from one pass" }

**A language model predicts $x_{t+1}$ from $x_{\le t}$. If position $t$ could attend to position $t+1$, it could just copy the answer.**

The **causal mask** sets $s_{ts} = -\infty$ for $s>t$, so $e^{-\infty} = 0$ and those weights vanish exactly. What happens if you forget it? We trained the small character-level GPT of Ch. 14 on tiny Shakespeare twice, once with and once without the mask:

<div class="fig" data-fig="c12-nomask"></div>

Without the mask, the training loss falls to about 0.05: the model learned to copy the next character, which it could see. Used the way it will be at generation time (with the mask, on held-out text), the same model's loss climbs to 7.7, worse than guessing uniformly ($\ln 65\approx4.17$).

!!! theorem "Proposition 12.2 (Causality)"
    With a causal mask in every attention layer, the output at position $t$ of a Transformer is a function of $x_1,\dots,x_t$ only.

??? proof "Why this is true (optional)"
    By induction on layers.

    **Step 1 · Base case.** The input at position $t$ depends only on $x_t$ (its embedding plus position).

    **Step 2 · Attention.** Suppose every vector at position $s$ entering a layer depends only on $x_{\le s}$. Attention at $t$ combines values at positions $s\le t$ with weights computed from $\mathbf{q}_t$ and $\mathbf{k}_{s\le t}$: all functions of $x_{\le t}$.

    **Step 3 · Everything else.** MLPs, norms and residual adds act position-wise, so they keep the property. $\blacksquare$

    (The test suite checks this directly: perturbing the last token leaves every earlier output unchanged.)

This is what makes Transformer training efficient. One forward pass over a sequence of $T$ tokens produces **$T$ next-token predictions at once**, each using exactly the context it would have at generation time:

| Position $t$ | Context the model may see | Target |
|---|---|---|
| 1 | The | ␣cat |
| 2 | The ␣cat | ␣sat |
| 3 | The ␣cat ␣sat | ␣on |
| 4 | The ␣cat ␣sat ␣on | ␣the |

The loss averages all of them (teacher forcing, [§9.9](../nn/language-modeling.md#99-training-layout-teacher-forcing-and-shifted-targets)). An RNN needs $T$ sequential steps for the same thing.

!!! question "Check yourself"
    1. A batch has 8 sequences of 1,024 tokens. How many next-token predictions does one forward pass train on?
    2. With the mask, what is $a_{13}$ (row 1, column 3) of any attention matrix?

    ??? success "Answers"
        1. $8\times1024 = 8{,}192$.
        2. Exactly 0: position 1 may not see position 3.

## 12.5 The backward pass of attention { .optional }

**Backprop through attention is four matrix products and one softmax rule; it is worth seeing once, because it explains why attention needs $O(T^2)$ memory.**

Let $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top/\sqrt{d_h}$, $\mathbf{A} = \softmax(\mathbf{S})$ row-wise, $\mathbf{Y} = \mathbf{A}\mathbf{V}$, with upstream gradient $\bar{\mathbf{Y}}$ (a bar means "gradient of the loss with respect to"). Applying the rules of §7.5 line by line in reverse:

$$
\bar{\mathbf{V}} = \mathbf{A}^\top\bar{\mathbf{Y}},\qquad \bar{\mathbf{A}} = \bar{\mathbf{Y}}\mathbf{V}^\top,\qquad \bar{\mathbf{S}}_{t,:} = \mathbf{A}_{t,:}\odot\big(\bar{\mathbf{A}}_{t,:}-(\bar{\mathbf{A}}_{t,:}\cdot\mathbf{A}_{t,:})\mathbf{1}\big),
$$

$$
\bar{\mathbf{Q}} = \frac{\bar{\mathbf{S}}\,\mathbf{K}}{\sqrt{d_h}},\qquad \bar{\mathbf{K}} = \frac{\bar{\mathbf{S}}^\top\mathbf{Q}}{\sqrt{d_h}}.
$$

Masked positions have $A_{ts} = 0$, so they get zero gradient automatically. Each line is checked against autograd in the tests:

```python
--8<-- "code/attention.py:backward"
```

Note that the backward pass needs $\mathbf{A}$, a $T\times T$ matrix per head. Storing it for every head and layer is what makes naive attention memory-hungry at long context. FlashAttention avoids storing it by *recomputing* it block by block during the backward pass (Ch. 19).

## 12.6 Multi-head attention

**One head computes one weighted average per position, so it can follow one kind of relation at a time. Multi-head attention runs several heads in parallel.**

Here are four real heads of GPT-2 small, all reading the same sentence at the same time (computed from OpenAI's released weights; "L.h" means layer L, head h):

<div class="fig" data-fig="c12-heads"></div>

Each head $h$ has its own $\mathbf{W}_Q^{(h)},\mathbf{W}_K^{(h)},\mathbf{W}_V^{(h)}\in\R^{d\times d_h}$, usually with $d_h = d/H$. The heads' outputs are concatenated and mixed by an output projection $\mathbf{W}_O\in\R^{d\times d}$:

$$
\operatorname{MHA}(\mathbf{X}) = \big[\operatorname{head}_1;\dots;\operatorname{head}_H\big]\,\mathbf{W}_O,\qquad \operatorname{head}_h = \operatorname{Attention}(\mathbf{X}\mathbf{W}_Q^{(h)},\mathbf{X}\mathbf{W}_K^{(h)},\mathbf{X}\mathbf{W}_V^{(h)}).
$$

- $H$ is the number of heads (12 in GPT-2 small, with $d = 768$ and $d_h = 64$).
- $[\,\cdot\,;\,\cdot\,]$ means "concatenate side by side": $H$ blocks of width $d_h$ make width $d$ again.

In code, all heads' projections are fused into one $d\times3d$ matrix multiplication, and the head dimension is split out with a reshape. No loop over heads:

```python
--8<-- "code/attention.py:mha"
```

Follow the shapes:

1. `(B, T, C)` → fused projection `(B, T, 3C)` → split into q, k, v, each `(B, T, C)`.
2. View as `(B, T, H, d_h)`, then transpose to `(B, H, T, d_h)`, so batch and head are both "batch-like" dimensions.
3. Attention per head: scores `(B, H, T, T)`, output `(B, H, T, d_h)`.
4. Transpose back and concatenate to `(B, T, C)` → $\mathbf{W}_O$.

The widget below shows the textbook head types on a toy sentence (synthetic scores, not a trained model), so you can see each pattern in isolation and play with the mask and the sharpness:

<div class="widget" data-widget="attention"></div>

**Parameters and cost.**

- **Parameters:** $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O$ give $4d^2$ (plus biases), independent of $H$.
- **Projection FLOPs** per sequence: $2\cdot4Td^2 = 8Td^2$.
- **Score + weighted-sum FLOPs:** $2\cdot2T^2d$ ($\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$, summed over heads), halved in principle by the causal mask. For GPT-2 small at $T = 1024$: 4.8 GFLOPs of projections vs 3.2 GFLOPs of scores.
- The $T^2$ term dominates once $T$ is larger than a few times $d$. Memory for the scores is $O(HT^2)$ per layer unless fused.

**The output projection is a sum over heads.** Split $\mathbf{W}_O$ into row blocks $\mathbf{W}_O^{(h)}\in\R^{d_h\times d}$. Then $\operatorname{MHA}(\mathbf{X}) = \sum_h\operatorname{head}_h\mathbf{W}_O^{(h)}$: **each head independently writes its result into the residual stream**. Elhage et al. ([2021](https://transformer-circuits.pub/2021/framework/index.html)) build their whole interpretability framework on this. Each head is a pair of low-rank matrices:

- a **QK circuit** $\mathbf{W}_Q^{(h)}\mathbf{W}_K^{(h)\top}$ that decides *where* to read;
- an **OV circuit** $\mathbf{W}_V^{(h)}\mathbf{W}_O^{(h)}$ that decides *what* to write.

## 12.7 What attention heads learn

**Researchers have identified heads with clear, consistent jobs. You saw three of them in the GPT-2 figure above.**

- **Previous-token heads** attend from position $t$ to $t-1$. They copy information about the previous token forward, which lets later layers see bigrams. Head 4.11 of GPT-2 small does this with weight ≈ 1.00 at every position.
- **Induction heads** ([Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)) implement copying: if the context contains "… **A B** … **A**", they predict **B**. In the figure, head 5.5 at the second " Alice" looks at " Smith" (weight 0.90), the token that followed " Alice" last time.
- **Attention sinks**: many heads put large weight on the first token when they have "nothing to do", using it as a no-op ([Xiao et al., 2023](https://arxiv.org/abs/2309.17453)). Head 7.2 does this almost everywhere. Keeping these sink tokens is necessary when evicting old tokens from a KV cache (Ch. 19).
- **Other observed heads** track syntax (a verb attending to its subject) or resolve coreference.

How an induction head works, in two steps across two layers:

1. A previous-token head writes "the token before me was A" into position B's residual stream.
2. At the second A, an induction head's query ("I am A") matches the key at B ("the token before me was A"), and its OV circuit copies B to the output.

Induction heads form abruptly at one point in training, at the same time as a sharp improvement in **in-context learning**: loss on later tokens of a document falls relative to earlier ones. They're the simplest example of a model using its context as working memory.

!!! llm "In-context learning, mechanically"
    "Few-shot prompting works" (Ch. 25) is, at its simplest, induction heads matching the pattern of your examples and copying the format to the new input. Larger models build far more abstract versions of the same matching, such as "a question in this style is followed by an answer in that style".

!!! question "Check yourself"
    1. GPT-2 small has $d = 768$ and $H = 12$. How many parameters do $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O$ have together (no biases)? Would $H = 24$ change that?
    2. In the GPT-2 figure, where does the induction head 5.5 look from the second " old"? Why there?

    ??? success "Answers"
        1. $4d^2 = 4\cdot768^2 = 2{,}359{,}296$. No: more heads just split the same matrices into narrower pieces ($d_h = 32$).
        2. At the first " door" (weight 0.82): the token that followed " old" the first time. That is the token the model should predict next.

## 12.8 Variants you will meet { .optional }

| Variant | Idea | Where |
|---|---|---|
| Cross-attention | queries from the decoder, keys and values from the encoder | original Transformer, T5, Whisper |
| MQA / GQA | several query heads share one key/value head | most modern LLMs (Ch. 19–20) |
| MLA | compress keys and values to a small latent per token | DeepSeek-V2/V3 (Ch. 20) |
| Sliding window | attend only to the last $w$ tokens | Mistral 7B, Gemma 2/3 local layers |
| Linear attention | replace $\exp(\mathbf{q}^\top\mathbf{k})$ with a feature-map product | Mamba-style and hybrid models (Ch. 20) |

- **Cross-attention** (encoder–decoder models): queries come from the decoder, keys and values from the encoder's output. No causal mask on the encoder side.
- **Multi-query and grouped-query attention (MQA/GQA)**: several query heads share one key/value head, cutting the KV cache by a factor $H/H_{kv}$ (Ch. 19–20).
- **Multi-head latent attention (MLA)** (DeepSeek-V2/V3): compress keys and values to a small latent vector per token (Ch. 20).
- **Sliding-window attention** (Mistral 7B, Gemma 2/3 local layers): each token attends only to the last $w$ tokens. Cost is $O(Tw)$ instead of $O(T^2)$. Information still travels further through depth, since $L$ layers reach $L\cdot w$ tokens back.
- **Linear attention** ([Katharopoulos et al., 2020](https://arxiv.org/abs/2006.16236)): replace $\exp(\mathbf{q}^\top\mathbf{k})$ with $\phi(\mathbf{q})^\top\phi(\mathbf{k})$ for a feature map $\phi$. Then

    $$
    \mathbf{y}_t = \frac{\phi(\mathbf{q}_t)^\top\sum_{s\le t}\phi(\mathbf{k}_s)\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top\sum_{s\le t}\phi(\mathbf{k}_s)},
    $$

    and the sums can be updated one token at a time: a **recurrent** state of fixed size. Cost is linear in $T$, generation cost per token is constant, but quality lags softmax attention, because a fixed-size state can't hold arbitrary context. State-space models like Mamba ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) and gated linear attention refine this. Hybrid models interleave them with a few full-attention layers (Ch. 20).

## Key takeaways

- Attention: $\softmax(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_h}+\mathbf{M})\mathbf{V}$, a learned, data-dependent weighted average of values; each row of weights is a distribution.
- $\sqrt{d_h}$ keeps score variance at 1, so the softmax doesn't saturate and gradients flow.
- The causal mask makes position $t$ depend only on $x_{\le t}$, so one forward pass trains $T$ predictions. Without it, the model learns to copy the answer.
- Backward: $\bar{\mathbf{V}} = \mathbf{A}^\top\bar{\mathbf{Y}}$, softmax VJP per row, then $\bar{\mathbf{Q}},\bar{\mathbf{K}}$ via $\bar{\mathbf{S}}$. It needs $\mathbf{A}$, which is $O(T^2)$ memory.
- Multi-head attention: $H$ heads of size $d/H$ in parallel, $4d^2$ parameters; each head reads with a QK circuit and writes with an OV circuit into the residual stream.
- Heads learn interpretable jobs. Previous-token + induction heads implement copying and underlie in-context learning.

## Exercises

1. Show that if all keys are equal, attention returns the average of the (visible) values regardless of the query.
2. Take $T = 3$, $d_h = 1$, $\mathbf{q} = \mathbf{k} = (1,2,3)^\top$, $\mathbf{v} = (10,20,30)^\top$, causal. Compute $\mathbf{A}$ and $\mathbf{y}$ by hand.
3. Prove that $\softmax(\mathbf{s}/\tau)$ converges to a one-hot vector on $\argmax\mathbf{s}$ as $\tau\to0$ (assume a unique maximum), and to uniform as $\tau\to\infty$.
4. Count FLOPs for one attention layer of GPT-2 small ($d = 768$, $H = 12$) at $T = 1024$: projections vs scores. Which dominates? At what $T$ do they match?
5. Why is the cost of MHA's projections independent of $H$, while the number of $T\times T$ score matrices grows with $H$?
6. **Code:** extract attention weights from `attention()` for a trained small model (e.g. the char-level GPT from Ch. 14) and plot them for a few heads. Can you find a previous-token head?

??? success "Solutions"
    1. Equal keys give equal scores in each row, so the softmax is uniform over the visible positions, and $\mathbf{y}_t$ is the plain average of $\mathbf{v}_{1..t}$.
    2. Scores $s_{ts} = q_tk_s$ (no scaling needed: $\sqrt{d_h} = 1$): row 1: $(1)$ → $a = (1)$, $y_1 = 10$. Row 2: $(2, 4)$ → $a = (0.119, 0.881)$, $y_2\approx18.8$. Row 3: $(3,6,9)$ → $a\approx(0.0025, 0.0473, 0.9502)$, $y_3\approx29.5$.
    3. $\frac{e^{s_i/\tau}}{\sum_je^{s_j/\tau}} = \frac{1}{\sum_je^{(s_j-s_i)/\tau}}$. For $i = \argmax$, every other term has $s_j-s_i<0$ and vanishes as $\tau\to0$, so the weight tends to 1. As $\tau\to\infty$ all exponents tend to 0 and the weights to $1/n$.
    4. Projections: $8Td^2 = 8\cdot1024\cdot768^2\approx4.8$ GFLOPs. Scores + weighted sum: $4T^2d = 4\cdot1024^2\cdot768\approx3.2$ GFLOPs (before exploiting the mask). Projections dominate slightly; they match at $T = 2d = 1536$.
    5. The projections are $d\times d$ matrices whatever the split into heads; splitting only reshapes them. But each head computes its own $T\times T$ matrix, of total size $HT^2$. (The FLOPs are the same, $\sum_h2T^2d_h = 2T^2d$, but memory isn't.)
    6. Look for a head whose weight matrix has a bright line just below the diagonal, like head 4.11 in the GPT-2 figure.

## Go deeper

!!! deeper "Optional: for the curious"
    - The math: dot products and [high-dimensional geometry](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal) (§1.12, why random vectors are nearly orthogonal), and the [softmax gradient](../math/calculus.md#softmax-and-cross-entropy-the-gradient-that-trains-every-llm) (§2.5) used in §12.5.
    - A. Rush, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the original paper, line by line, with runnable code.
    - S. Raschka, [Understanding and coding self-attention from scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html): the same steps as §12.2 in plain PyTorch.
    - Zhang et al., *Dive into Deep Learning*, [Multi-head attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html), and Umar Jamil, [Attention is all you need, explained (with math)](https://www.youtube.com/watch?v=bCz4OMemCcA): two longer, careful walkthroughs.
    - N. Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html): QK and OV circuits, and why heads compose.

## References

- A. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017).
- D. Bahdanau, K. Cho, Y. Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2015).
- N. Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Anthropic, 2021).
- C. Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Anthropic, 2022).
- A. Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) (ICML 2020).
- G. Xiao et al., [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (ICLR 2024).
- A. Rush, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/).
- OpenAI, [GPT-2 weights](https://huggingface.co/openai-community/gpt2) (Hugging Face), used for the attention-head figure.
