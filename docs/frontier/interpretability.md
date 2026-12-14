---
seo_title: "LLM Interpretability: Probes, Sparse Autoencoders, Circuits"
description: "Linear probes, superposition, sparse autoencoders with a working implementation, circuits and activation patching, attribution graphs inside Claude, and steering vectors."
level: core
time: "65 min"
---

# 24. Interpretability

!!! abstract "In this chapter"
    **You'll learn**

    - the three levels at which you can understand a model: behavioral, representational, mechanistic;
    - linear probes, and the idea that concepts are *directions* in activation space;
    - superposition: why models store more features than they have dimensions;
    - sparse autoencoders, which pull those features back out, with a working implementation;
    - circuits and causal interventions: activation patching and attribution patching;
    - what attribution graphs revealed inside Claude, and how steering vectors such as the "refusal direction" work.

    **Why it matters:** we train LLMs but don't design their internal algorithms. Interpretability tries to reverse-engineer them. It's increasingly practical, for debugging, steering and auditing models, and it's central to making advanced AI safe.

!!! prereq "Before you start"
    - [M2 §M2.4 · The dot product](../essentials/vectors.md#m24-the-dot-product) and [§M2.6 · High dimensions](../essentials/vectors.md#m26-high-dimensions-almost-everything-is-perpendicular): projections, and why random directions are nearly perpendicular.
    - [ML3 §ML3.2 · Logistic regression](../ml/classification.md#ml32-logistic-regression): a linear probe *is* a logistic regression on activations.
    - [ML7 §ML7.5 · Embeddings](../ml/unsupervised.md#ml75-embeddings-learned-coordinates): learned vectors whose directions carry meaning.
    - [Ch. 12 §12.7 · What attention heads learn](../transformer/attention.md#127-what-attention-heads-learn): induction heads, the first circuit you met.
    - [Ch. 13 §13.5 · The residual stream view](../transformer/block.md#135-the-residual-stream-view): every layer reads from and adds to one shared vector; the logit lens.
    - For the full math (optional): near-orthogonality in [§1.12](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal).

!!! watch "Watch & read"
    3Blue1Brown, *How might LLMs store facts* (Deep Learning, Ch. 7): MLPs as stores of facts, ending with superposition and why high dimensions leave room for so many features.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/9-Jl0dxWQs8" allowfullscreen loading="lazy"></iframe></div>

    - Anthropic, [Interpretability: Understanding how AI models think](https://www.youtube.com/watch?v=fGKNUvivvnc): Anthropic's interpretability researchers discuss features, circuits and what they have found in Claude.
    - Anthropic, [Mapping the Mind of a Large Language Model](https://www.anthropic.com/research/mapping-mind-language-model) (2024), the accessible summary of *Scaling Monosemanticity*; and [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model) (2025), the accessible summary of *On the Biology of a Large Language Model*.
    - N. Nanda, [A Comprehensive Mechanistic Interpretability Explainer & Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary), and the [ARENA](https://arena-chapter1-transformer-interp.streamlit.app/) course for hands-on exercises.
    - **MIT lectures:** 6.7960 [L11 Representation learning](https://www.youtube.com/watch?v=QxOzQRtd440) · [L13 Architectural bias on representations](https://www.youtube.com/watch?v=-eC0-5mXHQg).

---

## 24.1 Three levels of understanding

**You can study what a model does, what it represents, or how it computes.**

| Level | Question | Methods |
|---|---|---|
| **Behavioral** | *what* does the model do? | inputs and outputs: benchmarks, red-teaming |
| **Representational** | what information is encoded in the activations, and where? | probing |
| **Mechanistic** | what algorithm do the weights implement? | features and circuits |

Mechanistic understanding is the goal of **mechanistic interpretability**: explanations as precise as reading the source code.

The residual-stream view (§13.5) makes the mechanistic level tractable. Every component reads from and writes to one shared vector space by linear maps, so contributions can be traced and added up.

## 24.2 Probes and the linear representation hypothesis

**If a simple linear classifier can read a property off the activations, the model has that property in an easy-to-use form.**

A **linear probe** is a logistic regression trained to predict some property (part of speech, truth of a statement, a board-game state) from a layer's activations. High accuracy means the property is linearly decodable there. A sketch with scikit-learn:

```python
from sklearn.linear_model import LogisticRegression

# acts: (n_prompts, d) residual-stream activations at one layer; labels: 0/1 for the property
probe = LogisticRegression(max_iter=1000).fit(acts_train, labels_train)
print(probe.score(acts_test, labels_test))     # high accuracy ⇒ linearly decodable here
direction = probe.coef_[0]                      # (d,) the property's direction
```

The **linear representation hypothesis**: models represent many concepts as **directions** in activation space, so the strength of a concept is the projection onto its direction. Evidence:

- word-embedding analogies (§9.5);
- a "truth direction" in which true and false statements separate ([Marks & Tegmark, 2023](https://arxiv.org/abs/2310.06824));
- **Othello-GPT**, a model trained only on sequences of legal moves, whose activations linearly encode the board state, once you express it as "my piece vs their piece" rather than "black vs white" ([Li et al., 2023](https://arxiv.org/abs/2210.13382); [Nanda et al., 2023](https://arxiv.org/abs/2309.00941)). It shows a sequence model building an internal *world model* that nobody gave it.

<div class="fig" data-fig="c24-probe-steering"></div>

The figure is a two-dimensional cartoon of this idea. The difference between the two class means is a direction $\mathbf{r}$; projecting onto it separates the classes. The same direction can be *added* to change the model's behavior, or *removed* (§24.7).

The caveat: a probe shows information is *present*, not that the model *uses* it. Causal interventions (§24.5) are needed for that.

## 24.3 Superposition

**Models store more features than they have dimensions, as nearly perpendicular directions.**

If each neuron represented one concept, we could read models neuron by neuron. In practice most neurons are **polysemantic**: one neuron fires for academic citations, Korean text and HTTP requests. The leading explanation is **superposition** ([Elhage et al., Toy Models of Superposition, 2022](https://transformer-circuits.pub/2022/toy_model/index.html)): the model represents **more features than it has dimensions**, as nearly orthogonal directions, accepting a little interference between them.

<div class="fig" data-fig="c24-superposition"></div>

What the toy model shows, read off the figure:

| Sparsity $S$ (fraction of the time a feature is 0) | Features stored in 2 dimensions | Arrangement |
|---|---|---|
| 0 (dense) | 2 | the 2 most important, perpendicular |
| 0.5 – 0.8 | 4 | two antipodal pairs (each feature's opposite is another feature) |
| 0.85 and above | 5 | a pentagon, about 72° apart |

In the pentagon, neighbouring features overlap with a cosine of about 0.3 ($\cos72°\approx0.31$ for a perfect pentagon; at most 0.33 in the trained model). When one feature is active, its neighbours read a false signal of about 0.31 times its value; a negative bias and the ReLU filter most of it out, and because features are rarely active together, the errors are rare.

Why is that possible in a real model? In $d$ dimensions you can have at most $d$ exactly orthogonal directions, but exponentially many *nearly* orthogonal ones.

!!! theorem "Fact 24.1 (Johnson–Lindenstrauss and near-orthogonality)"
    For any $n$ points in $\R^D$ and $\epsilon\in(0,1)$, a random linear map to $k = O(\epsilon^{-2}\log n)$ dimensions preserves all pairwise distances within a factor $1\pm\epsilon$ with high probability. Equivalently, $\R^k$ contains $e^{\Omega(\epsilon^2k)}$ unit vectors whose pairwise cosine similarities are all below $\epsilon$. (Random unit vectors in $\R^k$ have cosine similarity of order $1/\sqrt k$, Prop. 1.14.)

For a residual stream of width $d = 4096$, two random directions have a typical cosine of about $1/\sqrt{4096} = 1/64\approx0.016$: almost no interference, and room for far more than 4,096 of them.

Superposition works when features are **sparse**: if each input activates only a few of the many features, the interference between simultaneously active features is rarely large. Elhage et al.'s toy models show a sharp transition. With dense features the model stores only the $d$ most important features, one per dimension. As sparsity increases, it switches to packing more features than dimensions into geometric arrangements (antipodal pairs, triangles, pentagons). Language is full of sparse features (any given concept is absent from most contexts), so superposition is expected.

!!! question "Check yourself"
    1. A probe reaches 95% accuracy at layer 12. Does that prove the model uses this information?
    2. In the toy model, why are all 5 features stored only when they are sparse?
    3. What does it mean for a neuron to be polysemantic, and how does superposition explain it?

    ??? success "Answers"
        1. No. It shows the information is linearly decodable there; only a causal intervention (patching, ablation, steering) shows the model uses it.
        2. With 5 features in 2 dimensions, directions must overlap. Overlaps cause errors only when two features are active at once; with sparse features that is rare, so storing more features is worth it. With dense features it happens constantly, so the model keeps just 2.
        3. It responds to several unrelated concepts. If features are directions not aligned with the neuron axes, each neuron (one axis) picks up a little of many features.

## 24.4 Sparse autoencoders: extracting features

**Learn a large dictionary of directions such that every activation is a sparse sum of a few of them.**

If activations are sparse combinations of many feature directions, we can try to recover those directions by **dictionary learning**. A **sparse autoencoder (SAE)** maps an activation $\mathbf{x}\in\R^d$ to a much wider, sparse code $\mathbf{f}\in\R^m$ ($m\gg d$) and back:

$$
\mathbf{f} = \operatorname{ReLU}\big(\mathbf{W}_\text{enc}(\mathbf{x}-\mathbf{b}_\text{dec})+\mathbf{b}_\text{enc}\big),\qquad \hat{\mathbf{x}} = \mathbf{W}_\text{dec}\mathbf{f}+\mathbf{b}_\text{dec} = \mathbf{b}_\text{dec} + \sum_if_i\,\mathbf{d}_i,
$$

$$
\mathcal{L} = \lVert\mathbf{x}-\hat{\mathbf{x}}\rVert^2 + \lambda\sum_if_i\lVert\mathbf{d}_i\rVert.
$$

- The **encoder** ($\mathbf{W}_\text{enc}$, $\mathbf{b}_\text{enc}$) computes how strongly each of the $m$ candidate features is present; the ReLU keeps the values non-negative.
- The **decoder** rebuilds $\mathbf{x}$ as a weighted sum of its columns $\mathbf{d}_i$.
- The first loss term asks for a good reconstruction; the second, weighted by $\lambda$, asks for few active features.

Each decoder column $\mathbf{d}_i$ is a candidate **feature direction**, and $f_i$ its activation. The L1 penalty (weighted by the decoder norms, so the model can't cheat by shrinking $\mathbf{f}$ and growing $\mathbf{d}$) makes most $f_i$ zero for any given input.

```python
--8<-- "code/sae.py:sae"
```

To check that this works, we make data where we **know** the answer: 64 random feature directions in only 16 dimensions, each input activating about 2 of them.

```python
--8<-- "code/sae.py:toy"
```

The test suite trains the SAE above with a 128-entry dictionary and checks that it recovers at least 90% of the 64 true directions (cosine similarity > 0.9), with about 6 active codes per input. Run `python code/sae.py` and try smaller $\lambda$: reconstruction improves, but codes stop being sparse and the recovered directions turn into mixtures of features. That's the core trade-off in real SAEs.

### At scale

- Anthropic's *Towards Monosemanticity* ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html)) trained SAEs on a one-layer model and found interpretable features (DNA sequences, Arabic script, base64).
- *Scaling Monosemanticity* ([Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/)) scaled to **Claude 3 Sonnet** with up to 34 million features, finding features for specific entities (the Golden Gate Bridge), abstract concepts (code bugs, sycophancy, secrecy, inner conflict), and multilingual and multimodal features (the same feature fires for the concept in text and images, in many languages).
- **Steering** with a feature works: clamping the Golden Gate Bridge feature high produced "Golden Gate Claude", which brought up the bridge in every answer and even claimed to be the bridge.
- Variants such as TopK SAEs ([Gao et al., 2024](https://arxiv.org/abs/2406.04093)) and JumpReLU SAEs (used for Google DeepMind's open [Gemma Scope](https://arxiv.org/abs/2408.05147)) improve the reconstruction–sparsity trade-off.

Limits: SAEs don't reconstruct activations perfectly (the unexplained "dark matter" can matter for behavior), features split into finer features as the dictionary grows, and a feature's label from its top activating examples can be misleading.

## 24.5 Circuits and causal interventions

**A circuit is the part of the network that implements one behavior; you find it by intervening and measuring.**

A **circuit** is a subgraph of components (heads, MLP neurons, features) and the connections between them that implements a behavior. You've seen one: the **induction circuit** of a previous-token head and an induction head (§12.7). A larger example is the **indirect object identification** (IOI) circuit in GPT-2 small ([Wang et al., 2022](https://arxiv.org/abs/2211.00593)): for "When Mary and John went to the store, John gave a drink to ___", about 26 heads in several functional groups (duplicate-token heads, S-inhibition heads, name-mover heads) together produce "Mary".

Circuits are found by **causal interventions**:

- **Activation patching** (causal tracing).
    1. Run the model on a *clean* input (with the behavior) and a *corrupted* one (e.g. names swapped), and save the activations.
    2. Rerun the corrupted input, but replace one component's activation with its value from the clean run.
    3. If a metric $M$ (e.g. the logit difference between the correct and incorrect name) recovers, that component carries the relevant information:

    $$
    \text{effect}(h) = M\big(\text{corrupted}\mid h\leftarrow h_\text{clean}\big) - M(\text{corrupted}).
    $$

- **Attribution patching** ([Nanda, 2023](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching); [Syed et al., 2023](https://arxiv.org/abs/2310.10348)): patching every component one at a time is expensive. A first-order Taylor expansion (Thm 2.9) approximates all effects at once from one forward and one backward pass:

    $$
    \text{effect}(h)\approx(h_\text{clean}-h_\text{corr})^\top\nabla_hM\big|_\text{corrupted}.
    $$

- **Ablation**: set a component to zero or to its mean value and see what breaks.

!!! example "Worked example: reading a patching result (illustrative numbers)"
    On the IOI prompt, suppose the logit difference "Mary" − "John" is $+3.0$ on the clean input and $-3.0$ on the corrupted one (names swapped). Patching one head's clean output into the corrupted run brings it back to $+1.5$:

    $$
    \text{effect} = 1.5-(-3.0) = 4.5,
    $$

    that is, $4.5/6.0 = 75\%$ of the gap between corrupted and clean. That head is an important part of the circuit.

## 24.6 Attribution graphs: tracing Claude's thoughts

**Replace the model's MLPs with an interpretable stand-in, then trace which features cause which, for one prompt.**

Anthropic's 2025 work ([Ameisen et al., Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Lindsey et al., On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)) replaces the MLPs of a model with a **cross-layer transcoder**, an interpretable sparse replacement trained to reproduce the MLPs' outputs from their inputs, and then traces, for a specific prompt, which features cause which, all the way from input tokens to the output. The resulting **attribution graphs** for Claude 3.5 Haiku showed, among other things:

```mermaid
flowchart LR
  D["token: Dallas"] --> T["feature: Texas"]
  C["token: capital"] --> S["feature: say a capital"]
  T --> A["output: Austin"]
  S --> A
```

- **Multi-step reasoning in one forward pass**: for "the capital of the state containing Dallas", features for *Dallas* activate *Texas*, which with *capital* activates *Austin*. The intermediate step is visible internally (the diagram above, simplified).
- **Planning ahead**: when writing a rhyming couplet, the model picks the rhyming word for the end of the next line *before* writing the line, then writes toward it.
- **Shared multilingual concepts**: the same features for concepts like "small" and "opposite" across English, French and Chinese, with language-specific features at the input and output ends. Larger models share more.
- **Parallel arithmetic paths**: for addition, one path estimates the rough magnitude and another computes the exact last digit, then they combine, while the model *describes* the schoolbook carry algorithm when asked how it did it.
- **Unfaithful reasoning made visible**: when given a wrong hint on a hard math problem, the model sometimes works backward from the hint to construct plausible-looking intermediate steps (cf. §22.8).
- **Hallucination mechanics**: a default "can't answer" circuit is suppressed by features for *known entities*. Misfires of that suppression on partially familiar names produce confident hallucinations.

!!! question "Check yourself"
    1. Why does an SAE need the L1 penalty at all? What would it learn without it?
    2. Activation patching moves the metric from −3.0 to −2.7 for one head. Is that head important?
    3. Why is attribution patching only an approximation?

    ??? success "Answers"
        1. Without it, with $m\gg d$ the SAE can reconstruct perfectly using dense, mixed codes; nothing forces each input to be explained by a few interpretable directions.
        2. Not much: it recovers $0.3/6.0 = 5\%$ of the gap. The behavior lives mostly elsewhere (or in many small contributions).
        3. It replaces the true change in $M$ with a first-order Taylor estimate; when $M$ is far from linear between the corrupted and clean activations, the estimate can be off.

## 24.7 Steering with directions

**If concepts are directions, you can add or remove them at inference to change behavior, with no training.**

- **Activation addition** ([Turner et al., 2023](https://arxiv.org/abs/2308.10248)): take the difference of activations between two contrasting prompts (e.g. "Love" − "Hate") and add a multiple of it during generation.
- **Representation engineering** ([Zou et al., 2023](https://arxiv.org/abs/2310.01405)): find directions for honesty, emotion or power-seeking from many contrasting examples, then read or control them.
- **The refusal direction** ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)): in 13 open chat models, refusal of harmful requests is mediated by **one direction** $\mathbf{r}$: the difference of mean activations on harmful vs harmless prompts. Projecting it out of the residual stream ($\mathbf{x}\leftarrow\mathbf{x}-(\mathbf{r}^\top\mathbf{x})\mathbf{r}$, $\lVert\mathbf{r}\rVert = 1$) at every layer removes refusals almost completely; adding it makes harmless requests get refused. A striking result, and also a warning about how shallow some safety training is for open-weight models.
- **Persona vectors** ([Anthropic, 2025](https://www.anthropic.com/research/persona-vectors)): directions for traits such as sycophancy or "evil", used to monitor shifts in a model's character during training and to flag training data that would cause them.

The figure in §24.2 lets you try both moves: "steer" adds $\alpha\mathbf{r}$, "ablate" applies $\mathbf{x}\leftarrow\mathbf{x}-(\mathbf{r}^\top\mathbf{x})\mathbf{r}$.

!!! example "Worked example: projecting out a direction"
    Take $\mathbf{r} = (0.6, 0.8)$ (a unit vector) and an activation $\mathbf{x} = (2, 1)$.

    1. Component along $\mathbf{r}$: $\mathbf{r}^\top\mathbf{x} = 1.2 + 0.8 = 2.0$.
    2. Remove it: $\mathbf{x} - 2.0\,\mathbf{r} = (2-1.2,\ 1-1.6) = (0.8, -0.6)$.
    3. Check: $\mathbf{r}^\top(0.8, -0.6) = 0.48 - 0.48 = 0$. The concept is gone; everything perpendicular to it is untouched.

## 24.8 Where is knowledge stored? { .optional }

**Factual recall concentrates in middle-layer MLPs, at the last token of the subject.**

Meng et al., [Locating and Editing Factual Associations in GPT (ROME)](https://arxiv.org/abs/2202.05262) (2022), used causal tracing on prompts like "The Eiffel Tower is located in the city of": restoring clean activations at the **last token of the subject** ("Tower") in **middle-layer MLPs** recovered the correct answer. This is consistent with the key-value memory view of FFNs (§6.7).

They then edited a fact ("The Eiffel Tower is in Rome") with a **rank-one update** to one MLP weight matrix, computed in closed form. Edits generalize to paraphrases but have side effects and don't always propagate to related facts ("What country is the Eiffel Tower in?"), which suggests knowledge is stored in a more distributed and entangled way than one matrix.

## 24.9 Tools

**You can do all of this on open models today.**

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens): load open models with hooks on every activation; patching, caching, ablation.
- [nnsight](https://nnsight.net/): interventions on any PyTorch model, including remote execution on large models.
- [SAELens](https://github.com/jbloomAus/SAELens) and [Gemma Scope](https://huggingface.co/google/gemma-scope): pretrained SAEs for open models; [Neuronpedia](https://www.neuronpedia.org/): browse features and their activations in the browser.
- Anthropic's open-sourced [circuit-tracer](https://github.com/safety-research/circuit-tracer) library generates attribution graphs for open models.

## 24.10 Why it matters, and what's unsolved

**Interpretability is becoming a practical tool for debugging, steering, monitoring and auditing.**

Interpretability is used for **debugging** (why did the model do that?), **steering** (control without retraining), **monitoring** (detect deception, sycophancy, or harmful plans in activations), and **auditing**: in an Anthropic experiment, teams were given a model deliberately trained with a hidden objective, and the teams using interpretability tools found it ([Marks et al., 2025](https://arxiv.org/abs/2503.10965)).

Open problems: SAE features aren't guaranteed to be the model's "true" units; explanations cover only part of the computation; attention circuits are harder to trace than MLPs; and methods must scale to the largest models and to long agentic transcripts. Progress is fast.

## Key takeaways

- Probes show what's linearly decodable; causal interventions show what's used.
- Concepts tend to be directions (the linear representation hypothesis). Models store more sparse features than dimensions (superposition), as nearly orthogonal directions.
- Sparse autoencoders recover features by reconstructing activations through a wide, L1-sparse code. They scaled to millions of interpretable features in Claude 3 Sonnet, and feature clamping steers behavior.
- Circuits are found with activation patching; attribution patching approximates it with gradients. Attribution graphs reveal multi-step reasoning, planning and shared multilingual features.
- Adding or removing directions steers models; refusal in many chat models is a single direction.
- Factual recall concentrates in mid-layer MLPs at the subject's last token, and can be edited with rank-one updates, imperfectly.

## Exercises

1. Show that if two feature directions $\mathbf{d}_1,\mathbf{d}_2$ have cosine similarity $c$, reading feature 1 by projection when only feature 2 is active (with value 1) gives interference $c$. Why does sparsity make this acceptable?
2. Why must the SAE's L1 penalty be weighted by the decoder column norms (or the columns be normalized)?
3. Derive the attribution-patching formula from a first-order Taylor expansion of $M$ around the corrupted activations.
4. Show that projecting out a unit direction $\mathbf{r}$ from $\mathbf{x}$ is a linear map with matrix $\mathbf{I}-\mathbf{r}\mathbf{r}^\top$, and that it can be folded into the weights of every matrix that writes to the residual stream.
5. Using the logit lens (§13.5) on GPT-2 with a factual prompt, at which layer does the correct answer first become the top prediction?
6. **Code:** in `sae.py`, vary `p_active` from 0.01 to 0.3. How does feature recovery change, and why?

??? success "Solutions"
    1. $\hat f_1 = \mathbf{d}_1^\top(1\cdot\mathbf{d}_2) = c$. If features are rarely active together, interference appears rarely, and a ReLU threshold can filter small values.
    2. Otherwise the model can shrink $\mathbf{f}$ by any factor and grow $\mathbf{W}_\text{dec}$ to compensate, making the L1 penalty arbitrarily small without becoming sparser.
    3. $M(h_\text{corr}+\Delta)\approx M(h_\text{corr})+\nabla_hM^\top\Delta$ with $\Delta = h_\text{clean}-h_\text{corr}$.
    4. $\mathbf{x}-\mathbf{r}(\mathbf{r}^\top\mathbf{x}) = (\mathbf{I}-\mathbf{r}\mathbf{r}^\top)\mathbf{x}$. For a matrix $\mathbf{W}_\text{out}$ that writes $\mathbf{W}_\text{out}\mathbf{z}$ into the stream, replace it by $(\mathbf{I}-\mathbf{r}\mathbf{r}^\top)\mathbf{W}_\text{out}$, so the direction is never written. This is how "abliterated" open models are made.
    5. Typically in the middle-to-late layers. Earlier layers predict generic continuations.
    6. Recovery is easy when features are very sparse and degrades as `p_active` grows: with many features active at once, interference grows, the code can't be both sparse and accurate, and the features stop being recoverable (the dense regime of the toy models).

## Go deeper

!!! deeper "Optional: for the curious"
    - The geometry behind superposition: [§1.12 High-dimensional geometry](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal) and projections in [§1.10](../math/linear-algebra.md#110-projections-and-least-squares) (Math Reference); the full lesson is [Math in Depth: orthogonality](../math-in-depth/linear-algebra/orthogonality.md).
    - N. Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html): the interactive original of the figure in §24.3, with phase diagrams and many more arrangements.
    - N. Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html): the residual stream, QK and OV circuits, and induction heads, derived from scratch.
    - The [ARENA](https://arena-chapter1-transformer-interp.streamlit.app/) course: exercises on probing, patching, SAEs and the IOI circuit, with solutions.
    - [Neuronpedia](https://www.neuronpedia.org/): explore SAE features of open models in your browser.

## References

- N. Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (Anthropic, 2022).
- T. Bricken et al., [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html) (Anthropic, 2023); A. Templeton et al., [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (Anthropic, 2024).
- E. Ameisen et al., [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) and J. Lindsey et al., [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) (Anthropic, 2025).
- K. Wang et al., [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (ICLR 2023).
- K. Meng et al., [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) (NeurIPS 2022).
- A. Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (NeurIPS 2024).
- K. Li et al., [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382) (ICLR 2023).
- C. Olah et al., [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) (Distill, 2020).
