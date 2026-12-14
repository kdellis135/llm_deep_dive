---
seo_title: "Post-Training & Alignment: SFT, RLHF, PPO and DPO"
description: "From base model to assistant: SFT with loss masking, Bradley-Terry reward models, the KL-regularized RL objective, REINFORCE, PPO and GAE, DPO derived from RLHF, and Constitutional AI."
level: core
time: "90 min"
---

# 21. Post-Training & Alignment

!!! abstract "In this chapter"
    **You'll learn**

    - why a base model isn't an assistant, and the stages that turn it into one;
    - supervised fine-tuning (SFT), with the loss counted only on the response;
    - how a reward model learns a score from "A is better than B" (the Bradley–Terry model);
    - the RLHF objective (reward minus a KL penalty) and the exact policy that maximizes it;
    - policy gradients, advantages and PPO's clipped objective, with numbers;
    - DPO: the same objective turned into a simple loss on preference pairs;
    - Constitutional AI, the failure modes of preference training, and how modern pipelines fit together.

    **Why it matters:** post-training is what turns a document-completer into ChatGPT or Claude. It sets the model's helpfulness, honesty, safety and personality. The mathematics is compact, and every method in use today follows from three or four equations in this chapter.

!!! prereq "Before you start"
    - [Ch. 14 · GPT from scratch](../transformer/gpt.md) and [Ch. 15 · Pretraining](../scale/pretraining.md): a base model trained with next-token cross-entropy.
    - [ML3 §ML3.2 · Logistic regression](../ml/classification.md#ml32-logistic-regression): the sigmoid $\sigma$ and the log-loss. A reward model is logistic regression on score differences.
    - [M8 §M8.4 · KL divergence](../essentials/information.md#m84-kl-divergence-the-price-of-a-wrong-model): the "stay close to the reference model" penalty.
    - [M6 §M6.6 · Sampling](../essentials/probability.md#m66-sampling-the-next-token): a policy samples responses; expectations are averages over those samples.
    - [M5 §M5.3 · Gradient descent](../essentials/gradients.md#m53-gradient-descent): RL here is gradient *ascent* on the expected reward.
    - For the full math (optional): forward vs reverse KL in [§4.5](../math/information-theory.md#45-kl-divergence), maximum likelihood in [§3.7](../math/probability.md#37-maximum-likelihood-estimation-mle).

!!! watch "Watch & read"
    Andrej Karpathy, [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI), the sections on post-training, SFT conversations and RLHF.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/7xTGNNLPyMI" allowfullscreen loading="lazy"></iframe></div>

    - Umar Jamil, [Reinforcement Learning from Human Feedback explained](https://www.youtube.com/watch?v=qGyFrqc34yc): reward models, policy gradients and PPO, derived on a whiteboard and then coded (§21.3–21.6).
    - Umar Jamil, [Direct Preference Optimization (DPO) explained](https://www.youtube.com/watch?v=hvGa5Mba4c8): the DPO derivation of §21.7, step by step.
    - Reading: N. Lambert, [*Reinforcement Learning from Human Feedback*](https://rlhfbook.com/) (free online book, 2025). L. Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT, 2022). R. Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023). Y. Bai et al., [Constitutional AI](https://arxiv.org/abs/2212.08073) (Anthropic, 2022).
    - **MIT lectures:** 6.036 [L10 Reinforcement learning](https://www.youtube.com/watch?v=Ir93m9OmOHo) · 6.7960 [L21 Language models (instruction tuning)](https://www.youtube.com/watch?v=9GWd3SAWLbA).

---

## 21.1 From base model to assistant

**A base model continues documents. An assistant answers you.**

A base model continues documents (§15.7). Asked "How do I bake bread?", it might continue with whatever is likely on the web:

| Prompt: "How do I bake bread?" | |
|---|---|
| **Base model** might write | "How do I bake cookies? How do I bake a cake? …" (a list of similar questions), or the next post of a forum thread |
| **Assistant** writes | "Here's a simple loaf: mix 500 g flour, 350 ml water, 10 g salt and 7 g yeast …" |

An assistant should reliably respond helpfully, follow instructions, admit uncertainty, refuse harmful requests, and keep a consistent persona across a conversation. Anthropic's original framing was **helpful, honest and harmless** ([Askell et al., 2021](https://arxiv.org/abs/2112.00861)).

The classic pipeline comes from InstructGPT ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)): supervised fine-tuning, then a reward model, then RL against it. The figure also shows the two later recipes this chapter builds up to.

<div class="fig" data-fig="c21-pipeline"></div>

A striking result: human raters preferred the outputs of a 1.3B InstructGPT model over the 175B base GPT-3. Post-training uses well under 1% of pretraining compute, but it decides how usable the model is.

## 21.2 Supervised fine-tuning (SFT)

**SFT is ordinary next-token training on example conversations, with the loss counted only on the response.**

Collect (prompt, ideal response) pairs, format them with the chat template (§10.6), and train with the ordinary next-token cross-entropy, **but only on the response tokens**. The prompt is context, not something to imitate.

!!! example "Which tokens count"
    | Token | `<user>` | How | do | I | bake | bread | ? | `<assistant>` | Mix | 500 | g | flour | … |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | In the loss? | no | no | no | no | no | no | no | no | **yes** | **yes** | **yes** | **yes** | **yes** |

    The model still *reads* the prompt (it is in the context); it just isn't graded on predicting it.

$$
\mathcal{L}_\text{SFT}(\theta) = -\E_{(x,y)\sim\mathcal{D}}\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x, y_{<t}).
$$

- $x$ is the prompt and $y = (y_1,\dots,y_{|y|})$ the ideal response, drawn from the dataset $\mathcal{D}$.
- $\pi_\theta$ is the model, now called a **policy** because it chooses what to say; $\pi_\theta(y_t\mid x, y_{<t})$ is its probability for the next response token.
- The sum runs over response tokens only: that is the loss mask.

In code, this is a mask over the token positions, which is also how we compute a sequence's log-probability for the preference methods later in this chapter:

```python
--8<-- "code/alignment.py:logprobs"
```

What matters in practice:

- **Quality over quantity.** LIMA ([Zhou et al., 2023](https://arxiv.org/abs/2305.11206)) fine-tuned a 65B model on just 1,000 carefully curated examples and got a strong assistant: "the model's knowledge is learned in pretraining; SFT teaches it the format and style of interaction" (the *superficial alignment hypothesis*).
- **Diversity** of tasks: coding, math, writing, multi-turn conversation, tool use, refusals.
- **Synthetic data.** Most modern SFT data is generated by models (often a stronger model, or the model itself with rejection sampling) and filtered by humans or graders.
- Typical settings: 1–3 epochs, learning rate around $10^{-5}$ to $2\times10^{-5}$ for full fine-tuning, packing several short examples into one sequence (with attention masks that keep them separate).

SFT alone has a ceiling: the model can only imitate demonstrations, and humans are better at **judging** responses than at **writing** perfect ones. Preference learning exploits that.

## 21.3 Reward models and the Bradley–Terry model

**A reward model turns many judgments of "A is better than B" into a score for any single response.**

Show a labeler a prompt $x$ and two responses, and record which one they prefer: $y_w\succ y_l$ (winner, loser). The **Bradley–Terry model** (1952) assumes each response has a latent quality score $r(x,y)$ and

$$
\Pr(y_w\succ y_l\mid x) = \frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}} = \sigma\big(r(x,y_w)-r(x,y_l)\big).
$$

- $r(x,y)$ is a real number: higher means better.
- $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid of [ML3](../ml/classification.md#ml32-logistic-regression). The second form follows by dividing top and bottom by $e^{r(x,y_w)}$.

<div class="fig" data-fig="c21-bradley-terry"></div>

!!! example "Worked example"
    Suppose $r(x,y_w) = 1.5$ and $r(x,y_l) = 0.5$.

    - $\Pr(y_w\succ y_l) = \sigma(1.0) = 0.731$: the model thinks the labeler picks the winner 73% of the time.
    - Scores $11.5$ and $10.5$ give exactly the same 0.731: only the difference matters.
    - Equal scores give $\sigma(0) = 0.5$, a coin flip.

Only *differences* of scores matter, so $r$ is defined up to an additive constant per prompt. A **reward model** $r_\phi$ is usually the SFT model with its unembedding replaced by a scalar head, applied to the last token. It's trained by maximum likelihood on the comparisons:

$$
\mathcal{L}_\text{RM}(\phi) = -\E_{(x,y_w,y_l)}\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big).
$$

```python
--8<-- "code/alignment.py:rm"
```

It's logistic regression on score differences. At initialization (equal scores) the loss is $\ln2\approx0.693$, which the tests check. In the worked example above the loss is $-\log0.731 = 0.313$. Reward-model accuracy on held-out comparisons is typically only 65–80%, because human preferences are noisy and inconsistent.

!!! question "Check yourself"
    1. In SFT, why isn't the model trained to predict the prompt tokens?
    2. A reward model gives a pair of responses the scores 4.0 and 4.0. What probability does it assign to either being preferred, and what is the loss?
    3. Why can't you compare reward scores across two *different* prompts?

    ??? success "Answers"
        1. The prompt is written by the user; the goal is to learn how to *respond*. Training on prompts would teach the model to imitate users.
        2. $\sigma(0) = 0.5$ each, and the loss is $-\log 0.5 = \ln2\approx0.693$, whichever one won.
        3. Bradley–Terry only constrains differences within a prompt, so each prompt's scores can be shifted by its own constant without changing the likelihood (Exercise 1).

## 21.4 The RLHF objective and its optimal policy

**Maximize reward, but pay a penalty for drifting away from the SFT model.**

Treat the LM as a **policy** $\pi_\theta(y\mid x)$ over whole responses. We want high reward, but a reward model is only accurate near the data it was trained on. Optimized without limit, the policy finds responses the reward model scores highly but humans don't like (§21.9). So we penalize moving far from the SFT model $\pi_\text{ref}$:

$$
\max_\pi\ \E_{x\sim\mathcal{D}}\Big[\E_{y\sim\pi(\cdot\mid x)}\big[r(x,y)\big] - \beta\,\KL\big(\pi(\cdot\mid x)\,\Vert\,\pi_\text{ref}(\cdot\mid x)\big)\Big].
$$

- $\E_{y\sim\pi}[r(x,y)]$: the average reward of responses the policy samples.
- $\pi_\text{ref}$: the frozen SFT model, the "reference".
- $\KL(\pi\Vert\pi_\text{ref}) = \sum_y\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_\text{ref}(y\mid x)}$: how far the policy has moved ([M8](../essentials/information.md#m84-kl-divergence-the-price-of-a-wrong-model)).
- $\beta>0$: the exchange rate between reward and distance.

(This is the reverse KL of §4.5.)

!!! theorem "Theorem 21.1 (Optimal KL-regularized policy)"
    For each prompt $x$, the objective is maximized by

    $$
    \pi^*(y\mid x) = \frac{1}{Z(x)}\,\pi_\text{ref}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big),\qquad Z(x) = \sum_y\pi_\text{ref}(y\mid x)\,e^{r(x,y)/\beta}.
    $$

In words: take the reference model's probabilities, multiply each by $e^{r/\beta}$, and renormalize. $Z(x)$ is just the normalizing constant.

<div class="fig" data-fig="c21-kl-optimal"></div>

!!! example "Worked example: four possible responses, β = 1"
    | Response | $\pi_\text{ref}$ | reward $r$ | $\pi_\text{ref}\cdot e^{r/\beta}$ | $\pi^*$ |
    |---|---|---|---|---|
    | $y_1$ | 0.50 | 0 | 0.500 | 0.146 |
    | $y_2$ | 0.30 | 1 | 0.815 | 0.238 |
    | $y_3$ | 0.15 | 2 | 1.108 | 0.323 |
    | $y_4$ | 0.05 | 3 | 1.004 | 0.293 |
    | | | | $Z = 3.428$ | |

    The expected reward rises from 0.75 under $\pi_\text{ref}$ to 1.763 under $\pi^*$, at a cost of $\KL(\pi^*\Vert\pi_\text{ref}) = 0.531$. With $\beta = 0.25$ instead, $\pi^*$ puts 0.946 on $y_4$ alone.

The optimal policy **reweights the reference model by $e^{r/\beta}$**: the same responses, with probabilities tilted toward high reward. $\beta$ sets the trade-off: $\beta\to\infty$ keeps $\pi_\text{ref}$; $\beta\to0$ puts all mass on the reward-maximizing response. $Z(x)$ sums over all possible responses, so we can't compute $\pi^*$ directly. RL approximates it by sampling; DPO (§21.7) avoids it algebraically.

??? proof "Proof of Theorem 21.1 (optional)"
    Fix $x$ and drop it from the notation.

    **Step 1 · Write the KL from any policy $\pi$ to $\pi^*$.** Substitute the formula for $\pi^*$ into the definition of KL:

    $$
    \KL(\pi\Vert\pi^*) = \sum_y\pi(y)\log\frac{\pi(y)\,Z}{\pi_\text{ref}(y)e^{r(y)/\beta}}.
    $$

    **Step 2 · Split the logarithm** into $\log\frac{\pi(y)}{\pi_\text{ref}(y)} + \log Z - \frac{r(y)}{\beta}$ and sum each piece against $\pi$:

    $$
    \KL(\pi\Vert\pi^*) = \KL(\pi\Vert\pi_\text{ref}) - \frac1\beta\E_\pi[r] + \log Z.
    $$

    **Step 3 · Rearrange** (multiply by $-\beta$ and move terms). The objective is

    $$
    \E_\pi[r]-\beta\KL(\pi\Vert\pi_\text{ref}) = \beta\log Z - \beta\,\KL(\pi\Vert\pi^*).
    $$

    **Step 4 · Read off the maximum.** $\beta\log Z$ doesn't depend on $\pi$, and $\KL(\pi\Vert\pi^*)\ge0$ with equality iff $\pi = \pi^*$ (Thm 4.8). So the objective is largest exactly at $\pi = \pi^*$, where it equals $\beta\log Z$. $\blacksquare$

    Check with the worked example: $\beta\log Z = \log3.428 = 1.232 = 1.763 - 0.531$.

## 21.5 Policy gradients

**To raise the expected reward, raise the log-probability of each sampled response in proportion to how good it was.**

To maximize $J(\theta) = \E_{y\sim\pi_\theta}[R(y)]$ by gradient ascent, we need $\nabla_\theta J$, but the sampling distribution itself depends on $\theta$. We can't backpropagate through "pick a random token", so we need another route.

!!! theorem "Theorem 21.2 (Policy gradient / REINFORCE)"
    $$
    \nabla_\theta\E_{y\sim\pi_\theta}[R(y)] = \E_{y\sim\pi_\theta}\big[R(y)\,\nabla_\theta\log\pi_\theta(y)\big],
    $$

    and for any baseline $b$ that doesn't depend on $y$, $\E_{y\sim\pi_\theta}\big[b\,\nabla_\theta\log\pi_\theta(y)\big] = 0$. For an autoregressive policy, $\nabla_\theta\log\pi_\theta(y\mid x) = \sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$.

- The right-hand side is an average over samples, so we can **estimate it by sampling**.
- $\nabla_\theta\log\pi_\theta(y)$ is the direction that makes $y$ more likely; it is exactly the gradient SFT would use on $y$.
- The baseline $b$ can be subtracted from $R$ for free.

!!! example "Worked example: one REINFORCE step"
    For one prompt, sample 4 responses and score them: rewards $(1, 0, 0, 1)$.

    1. Baseline: the average reward, $b = 0.5$.
    2. Advantages $A_i = R_i - b$: $(+0.5, -0.5, -0.5, +0.5)$.
    3. Loss to minimize: $-\frac14\sum_iA_i\log\pi_\theta(y_i)$. Its gradient makes responses 1 and 4 more likely and 2 and 3 less likely.

    ```python
    logp = sequence_logprob(logits, tokens, mask)    # (4,) log π_θ(y_i | x), see §21.2
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])
    advantages = rewards - rewards.mean()            # baseline = average reward
    loss = -(advantages * logp).mean()               # minimizing this = ascent on Σ A_i log π
    loss.backward()
    ```

    Without the baseline, the two wrong responses would get zero weight and every step would only push *up*. With it, wrong answers are actively pushed down.

The estimator is simple: sample responses, compute $\log\pi_\theta$ of each, and do gradient ascent on $\frac1n\sum_i(R_i-b)\log\pi_\theta(y_i)$. It's like SFT on the model's own samples, **weighted by how much better than average each sample was**. Subtracting a baseline doesn't change the expectation but can greatly reduce the variance. The quantity $A = R-b$ is the **advantage**: how much better this response was than expected.

??? proof "Proof of Theorem 21.2 (optional)"
    **Step 1 · Write the expectation as a sum** over all responses: $J(\theta) = \sum_y\pi_\theta(y)R(y)$.

    **Step 2 · Differentiate term by term.** $R(y)$ doesn't depend on $\theta$, so $\nabla_\theta J = \sum_y\nabla_\theta\pi_\theta(y)\,R(y)$.

    **Step 3 · The log-derivative trick.** Since $\nabla\log\pi = \nabla\pi/\pi$, we can write $\nabla_\theta\pi_\theta(y) = \pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y)$. Then

    $$
    \nabla_\theta\sum_y\pi_\theta(y)R(y) = \sum_y\pi_\theta(y)\frac{\nabla_\theta\pi_\theta(y)}{\pi_\theta(y)}R(y) = \sum_y\pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y)\,R(y),
    $$

    which is an expectation under $\pi_\theta$: the first claim.

    **Step 4 · The baseline adds nothing on average.** $\sum_y\pi_\theta(y)\nabla_\theta\log\pi_\theta(y)\,b = b\,\nabla_\theta\sum_y\pi_\theta(y) = b\,\nabla_\theta1 = 0$, because probabilities always sum to 1.

    **Step 5 · Autoregressive policies.** $\log\pi_\theta(y\mid x) = \sum_t\log\pi_\theta(y_t\mid x,y_{<t})$ (the log of the chain-rule factorization), and the gradient of a sum is the sum of gradients. $\blacksquare$

### From sequences to tokens: values and GAE { .optional }

**Credit each token, not just the whole response.** Treat generation as a Markov decision process:

- the **state** $s_t$ is $(x, y_{<t})$, the prompt plus what has been generated so far;
- the **action** is the next token $y_t$;
- the **reward** $r_t$ arrives at the end (in RLHF), with a per-token KL penalty $-\beta\log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_\text{ref}(y_t\mid\cdot)}$ often folded into each step.

A **value model** $V_\psi(s_t)$ predicts the expected future reward from each state and serves as a per-token baseline. **Generalized advantage estimation** ([Schulman et al., 2016](https://arxiv.org/abs/1506.02438)) combines temporal-difference errors:

$$
\delta_t = r_t+\gamma V(s_{t+1})-V(s_t),\qquad A_t = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l},
$$

- $\delta_t$: how much better step $t$ turned out than the value model expected;
- $\gamma$: the discount factor for future rewards; $\lambda\in[0,1]$: how far ahead to look.

$\lambda$ trades bias ($\lambda = 0$) against variance ($\lambda = 1$, plain Monte Carlo returns). For LLMs, $\gamma = 1$ is usual.

## 21.6 PPO

**PPO reuses each batch of samples for several updates, but clips the objective so the policy can't move far.**

Policy gradients are only valid near the policy that generated the samples. A step that's too large can wreck the policy. **Proximal Policy Optimization** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) reuses each batch of samples for several gradient steps but limits how far the policy can move. With the probability ratio $\rho_t(\theta) = \pi_\theta(y_t\mid s_t)/\pi_{\theta_\text{old}}(y_t\mid s_t)$:

$$
\mathcal{L}^\text{CLIP}(\theta) = -\E_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\big)\Big],\qquad\epsilon\approx0.2.
$$

- $\rho_t$ compares the current policy with the one that sampled the batch: $\rho_t = 1.5$ means the token is now 50% more likely.
- $A_t$ is the token's advantage (§21.5); $\operatorname{clip}$ limits $\rho_t$ to $[1-\epsilon, 1+\epsilon]$.

<div class="fig" data-fig="c21-ppo-clip"></div>

!!! example "Worked example: four tokens, ε = 0.2"
    | Advantage $A_t$ | Ratio $\rho_t$ | $\rho_tA_t$ | $\operatorname{clip}(\rho_t)A_t$ | min | Gradient pushes … |
    |---|---|---|---|---|---|
    | $+2$ | 1.1 | 2.2 | 2.2 | 2.2 | up (inside the trust region) |
    | $+2$ | 1.5 | 3.0 | 2.4 | 2.4 | nothing: already raised enough |
    | $-2$ | 0.5 | −1.0 | −1.6 | −1.6 | nothing: already lowered enough |
    | $-2$ | 1.5 | −3.0 | −2.4 | −3.0 | down: the bad token became *more* likely, fix it |

```python
--8<-- "code/alignment.py:ppo"
```

How the clip works: if $A_t>0$ (a good action), the objective grows with $\rho_t$ only until $1+\epsilon$, so there's no incentive to raise its probability further in this batch. If $A_t<0$, there's no incentive to push $\rho_t$ below $1-\epsilon$. The $\min$ makes the objective a pessimistic bound, so it never *rewards* large moves. It's a cheap approximation to a trust region (TRPO).

**PPO for LLMs is heavy**: it needs four models in memory (policy, reference, reward model, value model), generation inside the training loop, and careful tuning. It works (InstructGPT, early ChatGPT and Claude used it), but its cost motivated simpler alternatives.

!!! question "Check yourself"
    1. In Theorem 21.1, what happens to $\pi^*$ as $\beta$ grows very large? As $\beta\to0$?
    2. Why does subtracting a baseline from the rewards not bias the policy gradient?
    3. A token has $A_t = +1$ and $\rho_t = 1.3$ with $\epsilon = 0.2$. Does PPO keep pushing its probability up?

    ??? success "Answers"
        1. Large $\beta$: the KL penalty dominates and $\pi^*\to\pi_\text{ref}$. $\beta\to0$: all probability goes to the highest-reward response(s).
        2. Its expected contribution is $b\,\nabla_\theta\sum_y\pi_\theta(y) = b\,\nabla_\theta1 = 0$ (Step 4 of the proof). It changes each sample's weight, not the average.
        3. No. $\rho_t > 1.2$, so the min selects the clipped term $1.2\times1$, which is flat in $\rho_t$: the gradient is zero.

## 21.7 Direct Preference Optimization (DPO)

**DPO turns the whole RLHF problem into a simple loss on preference pairs: no reward model, no sampling, no RL.**

Here is the result first; where it comes from is below.

!!! theorem "The DPO loss"
    $$
    \mathcal{L}_\text{DPO}(\theta) = -\E_{(x,y_w,y_l)}\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_\text{ref}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}\Big).
    $$

    The **implicit reward** is $\hat r_\theta(x,y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_\text{ref}(y\mid x)}$. Minimizing this loss trains a reward model and solves the RLHF problem for it in one step, with no sampling, no reward model and no value model.

Read it as the reward-model loss of §21.3, where the "score" of a response is how much more likely the policy makes it than the reference model did:

- $\pi_\theta(y\mid x)$: the probability of the whole response under the model being trained (a product of token probabilities, computed as a sum of log-probabilities with `sequence_logprob`);
- $\pi_\text{ref}$: the frozen SFT model; $\beta$: the same KL strength as in §21.4 (typically 0.1).

```python
--8<-- "code/alignment.py:dpo"
```

!!! example "Worked example: one preference pair, β = 0.1"
    | | $\log\pi_\theta$ | $\log\pi_\text{ref}$ | implicit reward $\beta(\log\pi_\theta-\log\pi_\text{ref})$ |
    |---|---|---|---|
    | winner $y_w$ | −20.0 | −21.0 | $0.1\times(+1.0) = +0.1$ |
    | loser $y_l$ | −25.0 | −24.0 | $0.1\times(-1.0) = -0.1$ |

    Margin $= 0.1-(-0.1) = 0.2$, so the loss is $-\log\sigma(0.2) = 0.598$, down from $\ln2 = 0.693$ at the start. Training has made the winner more likely and the loser less likely, relative to the reference.

At $\pi_\theta = \pi_\text{ref}$ both implicit rewards are 0 and the loss is $\ln2$ (checked in the tests).

??? proof "Where the DPO loss comes from (optional)"
    Rafailov et al. ([2023](https://arxiv.org/abs/2305.18290)) noticed that Theorem 21.1 can be **inverted**.

    **Step 1 · Solve the optimal policy for the reward.** Take logs of $\pi^* = \pi_\text{ref}e^{r/\beta}/Z$ and rearrange:

    $$
    r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_\text{ref}(y\mid x)}+\beta\log Z(x).
    $$

    **Any reward function corresponds to an optimal policy, and vice versa.**

    **Step 2 · Substitute into Bradley–Terry.** The intractable $\beta\log Z(x)$ appears in both responses' rewards (same prompt $x$) and **cancels** in the difference:

    $$
    \Pr(y_w\succ y_l\mid x) = \sigma\Big(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_\text{ref}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}\Big).
    $$

    **Step 3 · Parameterize the policy directly**, $\pi^* = \pi_\theta$, and fit by maximum likelihood on the preference data. The negative log-likelihood of the observed preferences is exactly $\mathcal{L}_\text{DPO}$. $\blacksquare$

**What the gradient does.** Differentiating (Exercise 4),

$$
\nabla_\theta\mathcal{L}_\text{DPO} = -\beta\,\E\Big[\underbrace{\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)}_{\text{large when the model ranks the pair wrongly}}\Big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\Big)\Big].
$$

It raises the probability of the winner and lowers the loser's, weighted by how wrong the current implicit ranking is. Pairs the model already ranks correctly contribute little. In the worked example the weight is $\sigma(-0.2) = 0.45$.

**Caveats.**

- DPO is *offline*: it learns from a fixed set of pairs, usually generated by a different model, while PPO learns from the current policy's own samples. Online and iterative DPO (regenerate pairs with the current model, relabel, repeat) closes much of the gap.
- DPO can lower the likelihood of *both* responses while widening their margin.
- It can overfit when preferences are nearly deterministic.

**Variants:**

| Method | What changes |
|---|---|
| IPO ([Azar et al., 2023](https://arxiv.org/abs/2310.12036)) | a squared loss that pulls the margin toward a fixed target instead of to infinity, so near-deterministic preferences don't overfit |
| KTO ([Ethayarajh et al., 2024](https://arxiv.org/abs/2402.01306)) | unpaired thumbs-up/down data instead of pairs |
| SimPO ([Meng et al., 2024](https://arxiv.org/abs/2405.14734)) | no reference model; length-normalized implicit reward |
| ORPO ([Hong et al., 2024](https://arxiv.org/abs/2403.07691)) | folds the preference term into SFT, no reference model |

!!! key "Key idea"
    DPO and RLHF optimize the same objective. RLHF fits a reward model and then searches for its optimal policy; DPO writes the reward in terms of the policy, so fitting the preferences *is* finding the policy.

!!! question "Check yourself"
    1. Why does the intractable $Z(x)$ disappear in DPO?
    2. What two models must be in memory during DPO training, compared with PPO's four?
    3. In the worked example, the loser's log-probability went *down* by 1. Could DPO lower the winner's log-probability too, and still reduce the loss?

    ??? success "Answers"
        1. Bradley–Terry depends only on the *difference* of two rewards for the same prompt, and both rewards contain the same $\beta\log Z(x)$.
        2. The policy and the frozen reference. (PPO adds a reward model and a value model.)
        3. Yes: only the margin matters. If the winner drops by 1 and the loser by 3, the margin still grows. This is the "lowers both" caveat.

## 21.8 RLAIF and Constitutional AI

**Let a model do the labeling, guided by written principles.**

Human preference labels are slow, expensive and inconsistent. **RL from AI feedback (RLAIF)** uses a model to produce the labels. Anthropic's **Constitutional AI** ([Bai et al., 2022](https://arxiv.org/abs/2212.08073)) makes the values explicit as a written list of principles, the *constitution*:

1. **Supervised stage (critique and revise).** Prompt the model with potentially harmful requests, have it respond, then ask it to *critique* its response according to a sampled principle ("Identify ways the response is harmful, unethical or dishonest") and *revise* it. Fine-tune on the revised responses.
2. **RL stage (RLAIF).** Generate pairs of responses; ask a model which one better follows a principle; train a preference model on these AI labels; run RL against it.

The result was a model that was both less harmful and *less evasive* than one trained with human harmlessness labels: it explained its objections instead of just refusing.

Writing the principles down makes the training target inspectable and editable. Anthropic has published [the constitution it uses for Claude](https://www.anthropic.com/news/claudes-constitution). Related ideas: OpenAI's *Model Spec* and *deliberative alignment*, where reasoning models are trained to consult a written specification in their chain of thought.

## 21.9 Failure modes

**The reward is a proxy, and optimizing a proxy hard exploits its errors.**

- **Reward hacking / overoptimization.** The reward model is a proxy, so optimizing it too hard exploits its errors (Goodhart's law). Gao et al. ([2023](https://arxiv.org/abs/2210.10760)) measured it: as the KL from the reference grows, the *proxy* reward keeps rising, but the *true* reward (as judged by a larger "gold" model) rises, peaks, then falls. Classic symptoms: longer and longer answers (length is an easy correlate of preference), excessive hedging, flattery, confident-sounding formatting.
- **Sycophancy.** Models learn that agreeing with the user is rewarded. They change correct answers when the user pushes back, and praise weak work ([Sharma et al., 2023](https://arxiv.org/abs/2310.13548)). The cause is the human preference data itself.
- **Loss of diversity and calibration.** The reverse-KL objective is mode-seeking (§4.5), so RLHF models produce narrower outputs than base models ("mode collapse"), and their stated confidences become less calibrated (§4.10).
- **Over-refusal.** Safety training can generalize too broadly, refusing harmless requests that resemble harmful ones. Measured by benchmarks like XSTest.
- **Shallow alignment.** Safety behaviors can be removed by fine-tuning on a few hundred examples, and jailbreak prompts find gaps in the training distribution.

Mitigations include reward-model ensembles, length penalties or length-controlled evaluation, mixing objectives, training on specific counterexamples, and verifiable rewards wherever possible (Ch. 22).

## 21.10 Modern post-training pipelines

**Real pipelines repeat and mix the stages above.** Public descriptions of recent pipelines share a structure:

- **Llama 3** (Meta, 2024): several rounds of SFT → reward model → **rejection sampling** (sample many responses, keep the best by RM score, add to SFT data) → DPO, with each round's model generating the next round's data.
- **Tülu 3** ([Lambert et al., 2024](https://arxiv.org/abs/2411.15124)), a fully open recipe: SFT on curated and synthetic data → DPO on on-policy preference pairs → **RLVR** (RL with verifiable rewards) on math and instruction-following with checkable answers. Pick it in the figure of §21.1.
- **DeepSeek-R1** (2025): RL with verifiable rewards at large scale to teach reasoning, combined with SFT and preference stages (Ch. 22).
- Beyond capability, labs train **character and values** (personality traits, honesty, how to handle uncertainty), **safety policies**, and **tool use and agentic behavior** (Ch. 27), each with dedicated data and evaluations.

Open-source libraries: Hugging Face [TRL](https://github.com/huggingface/trl) (SFT, DPO, PPO, GRPO trainers), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [verl](https://github.com/volcengine/verl).

## Key takeaways

- SFT: cross-entropy on response tokens only. It teaches format and style; quality beats quantity.
- Reward model: Bradley–Terry, $\Pr(y_w\succ y_l) = \sigma(r_w-r_l)$, trained by logistic loss on comparisons.
- RLHF objective: $\max\E[r]-\beta\KL(\pi\Vert\pi_\text{ref})$, with optimum $\pi^*\propto\pi_\text{ref}e^{r/\beta}$.
- Policy gradient: $\E[(R-b)\nabla\log\pi]$. Baselines reduce variance without bias. PPO clips the probability ratio to stay near the sampling policy.
- DPO inverts the optimal policy, $r = \beta\log\frac{\pi}{\pi_\text{ref}}+\beta\log Z$; $Z$ cancels in Bradley–Terry, giving a supervised loss on preference pairs.
- Constitutional AI replaces human harm labels with model critiques guided by written principles.
- Watch for reward hacking (length, flattery), sycophancy, reduced diversity and over-refusal.

## Exercises

1. Show that the Bradley–Terry likelihood is unchanged if you add any function $c(x)$ to the reward.
2. Derive the gradient of $\mathcal{L}_\text{RM}$ with respect to $r_\phi(x,y_w)$ and interpret it.
3. In Theorem 21.1, what is $\pi^*$ when $r(x,y) = \beta\log\frac{q(y\mid x)}{\pi_\text{ref}(y\mid x)}$ for some distribution $q$?
4. Derive the DPO gradient formula from the loss.
5. In PPO with $A_t>0$ and $\rho_t = 1.5$ ($\epsilon = 0.2$), what is the gradient of the clipped objective with respect to $\rho_t$? With $A_t<0$ and $\rho_t = 1.5$?
6. **Code:** with TRL's `DPOTrainer`, fine-tune a small instruct model (e.g. 0.5B) on a preference dataset such as UltraFeedback for a few hundred steps. Plot the implicit-reward margin and accuracy over training.

??? success "Solutions"
    1. $\sigma\big((r_w+c)-(r_l+c)\big) = \sigma(r_w-r_l)$.
    2. $\frac{\partial\mathcal{L}}{\partial r_w} = -(1-\sigma(r_w-r_l)) = -\sigma(r_l-r_w)$: the winner's score is pushed up in proportion to the model's current probability of ranking the pair *wrongly*.
    3. $\pi^*\propto\pi_\text{ref}\cdot q/\pi_\text{ref} = q$, so $\pi^* = q$ (and $Z = 1$).
    4. With $u = \hat r_w-\hat r_l$, $\nabla[-\log\sigma(u)] = -(1-\sigma(u))\nabla u = -\sigma(-u)\,\beta\big(\nabla\log\pi_\theta(y_w)-\nabla\log\pi_\theta(y_l)\big)$, since $\pi_\text{ref}$ is constant.
    5. $A_t>0$, $\rho_t = 1.5>1.2$: the min picks the clipped term, which is constant in $\rho_t$, so the gradient is 0 (no further push). $A_t<0$, $\rho_t = 1.5$: $\rho_tA_t<1.2A_t$, so the min picks the unclipped term with gradient $A_t<0$. The objective still pushes $\rho_t$ back down, since clipping never stops corrections toward the old policy.
    6. The margin and preference accuracy on the training pairs should rise steadily; also check held-out pairs and the output length to detect overfitting.

## Go deeper

!!! deeper "Optional: for the curious"
    - The math behind §21.4: KL divergence and forward vs reverse KL in [§4.5](../math/information-theory.md#45-kl-divergence), the KL estimators used in RLHF and GRPO in [§4.9](../math/information-theory.md#49-kl-estimators-used-in-rlhf-and-grpo) (Math Reference); the full lesson is [Math in Depth: KL divergence](../math-in-depth/information-theory/kl-divergence.md).
    - N. Lambert, [*Reinforcement Learning from Human Feedback*](https://rlhfbook.com/): the most complete free treatment of everything in this chapter, kept up to date.
    - Hugging Face, [Illustrating Reinforcement Learning from Human Feedback](https://huggingface.co/blog/rlhf): the three-stage pipeline in pictures.
    - OpenAI Spinning Up, [Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html), and L. Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/): policy gradients from the RL side, with all the derivations.
    - L. Weng, [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/): a survey of the failure modes of §21.9, with many examples.

## References

- L. Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (NeurIPS 2022).
- P. Christiano et al., [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) (NeurIPS 2017); N. Stiennon et al., [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325) (NeurIPS 2020).
- J. Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017) and [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (ICLR 2016).
- R. Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (NeurIPS 2023).
- Y. Bai et al., [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862) (2022) and [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022).
- L. Gao, J. Schulman, J. Hilton, [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (ICML 2023).
- M. Sharma et al., [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) (ICLR 2024).
- N. Lambert, [*Reinforcement Learning from Human Feedback*](https://rlhfbook.com/) (2025).
