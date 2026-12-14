---
seo_title: "Unsupervised Learning: k-Means, PCA, t-SNE & Embeddings"
description: "Learning without labels: k-means clustering, PCA as the directions of greatest spread, t-SNE and UMAP maps, embeddings as learned coordinates, and self-supervised learning."
level: core
time: "55 min"
---

# ML7. Unsupervised Learning: Clustering, PCA & Embeddings

!!! abstract "In this lesson"
    **You'll learn**

    - run **k-means** by hand and say when it fails
    - find the **principal components** of a cloud of points and say how much of the spread they keep
    - read a t-SNE or UMAP picture without being fooled by it
    - explain an **embedding** as a learned list of coordinates where "close" means "similar", and compare two with cosine similarity
    - explain **self-supervised learning**: how unlabeled text becomes millions of training examples, which is how every LLM is pretrained

    **Why it matters:** most of the world's data has no labels. LLMs are trained on raw text by inventing their own labels (the next word), and the first thing they compute is an embedding. This lesson is the bridge from classical ML to the rest of the site.

!!! prereq "Before you start"
    - [M2. Vectors & the Dot Product](../essentials/vectors.md): distance, length and cosine similarity.
    - [M3. Matrices & Matrix Multiplication](../essentials/matrices.md): a matrix times a vector, and shapes like $\R^{5\times 3}$.
    - [ML1. What Is Machine Learning?](what-is-ml.md): supervised learning learns from (input, label) pairs.

<div class="fig" data-fig="ml7-kmeans"></div>

No labels anywhere: just points. Yet the algorithm finds the four groups by itself. Press **Step** a few times and watch the crosses (cluster centres) walk to the middle of their groups. [ML7.2](#ml72-k-means-clustering) explains every move.

!!! watch "Watch"
    StatQuest (Josh Starmer), *Principal Component Analysis (PCA), Step-by-Step*: the hardest idea of this lesson, built up from a 2-D picture.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/FgakZw6K1QQ" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [K-means clustering](https://www.youtube.com/watch?v=4b5d3muPQmA) and [t-SNE, Clearly Explained](https://www.youtube.com/watch?v=NEaUSP4YerM).
    - StatQuest, [Word Embedding and Word2Vec, Clearly Explained!!!](https://www.youtube.com/watch?v=viZrOnJclY0): how a network learns word vectors, for [ML7.5](#ml75-embeddings-learned-coordinates).
    - Wattenberg, Viégas & Johnson, [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (distill.pub): interactive, and the best guide to its pitfalls.

---

## ML7.1 Learning without labels

**Supervised learning learns from (input, answer) pairs. Unsupervised learning gets only the inputs and looks for structure in them.**

Labels are expensive: someone has to mark every email as spam or not. Raw data is cheap: billions of web pages, photos and transactions, with no answers attached. Four things you can do with it:

| Task | Question | Example | Section |
|---|---|---|---|
| **clustering** | which items form groups? | customer segments; topics in a pile of documents | [ML7.2](#ml72-k-means-clustering) |
| **dimensionality reduction** | can fewer numbers describe each item? | 1,000 survey answers → 2 scores you can plot | [ML7.3](#ml73-pca-the-directions-of-greatest-spread), [ML7.4](#ml74-maps-for-the-eye-t-sne-and-umap) |
| **representation learning** | which coordinates make similar things close? | word and sentence embeddings | [ML7.5](#ml75-embeddings-learned-coordinates) |
| **self-supervised learning** | can the data provide its own labels? | predict the next word: how LLMs are pretrained | [ML7.6](#ml76-self-supervised-learning-the-bridge-to-llms) |

There is no single right answer to check against, so unsupervised results need more judgment: always look at the output and ask whether it's useful.

---

## ML7.2 k-means clustering

**Pick $k$ centres. Assign every point to its nearest centre, move every centre to the average of its points, and repeat until nothing changes.**

The two moves:

1. **Assign.** Each point joins the cluster of the closest centre.
2. **Update.** Each centre moves to the **mean** (average position) of the points assigned to it.

Each move can only lower the **inertia**, the total squared distance from every point to its own centre:

$$
\text{inertia} = \sum_{i=1}^{n} \lVert \mathbf{x}_i - \mathbf{c}_{a(i)} \rVert^2 ,
$$

where $\mathbf{x}_i$ is point $i$, $a(i)$ is the cluster it's assigned to, and $\mathbf{c}_{a(i)}$ is that cluster's centre. Since it can't fall forever, the algorithm always stops.

!!! example "Worked example: k-means on six numbers"
    Points on a line: $1, 2, 3, 10, 11, 12$. Take $k = 2$ with a bad start: centres at $2$ and $3$.

    | Step | Centre 1 | Centre 2 | Cluster 1 | Cluster 2 |
    |---|---|---|---|---|
    | assign | 2 | 3 | 1, 2 (closer to 2) | 3, 10, 11, 12 (closer to 3) |
    | update | $(1+2)/2 = 1.5$ | $(3+10+11+12)/4 = 9$ | | |
    | assign | 1.5 | 9 | 1, 2, 3 | 10, 11, 12 |
    | update | 2 | 11 | | |
    | assign | 2 | 11 | 1, 2, 3 | 10, 11, 12: **no change, stop** |

    Final inertia: $(1^2 + 0^2 + 1^2) + (1^2 + 0^2 + 1^2) = 4$.

In the figure at the top, the readout labels each **Step** as an assign or an update move. Every step lowers the inertia, and the default start converges after 9 steps to inertia 85.6. The right panel is the **elbow plot**: the best inertia for each $k$.

The same algorithm in NumPy, about ten lines:

```python
import numpy as np

def kmeans(X, k, steps=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]           # k random points as centres
    for _ in range(steps):
        d = ((X[:, None, :] - C[None, :, :])**2).sum(-1)  # (n, k) squared distances
        a = d.argmin(axis=1)                              # ASSIGN: nearest centre
        C = np.array([X[a == j].mean(axis=0) for j in range(k)])   # UPDATE: means
    return C, a, d.min(axis=1).sum()                      # centres, labels, inertia

rng = np.random.default_rng(1)
X = np.vstack([rng.normal(m, 0.5, size=(50, 2)) for m in [(0, 0), (4, 0), (2, 3)]])
C, a, inertia = kmeans(X, 3)
print(C.round(2))          # [[-0.01 -0.07]  [ 3.93 -0.01]  [ 1.85  2.99]]  ≈ the true centres
print(np.bincount(a), round(inertia, 1))   # [50 50 50] 62.9
```

### Three practical problems

| Problem | What happens | The usual fix |
|---|---|---|
| **Choosing $k$** | inertia always falls as $k$ grows (with $k = n$ it is 0), so you can't just minimize it | look for the **elbow** where adding clusters stops helping much (at $k = 4$ in the figure), or judge by usefulness |
| **Bad starts** | k-means stops at the nearest "valley", not always the best one. In the figure, press Step after convergence to restart: some restarts end at inertia 327 instead of 85.6, with two groups merged | run 10 or so random starts and keep the lowest inertia; start with **k-means++**, which spreads the first centres apart |
| **Shape** | it assumes round, similar-sized blobs, because it only uses distance to a centre | switch the figure's data to *stripes* or *moons* to see it fail; use another method (e.g. DBSCAN) for such shapes |

Like k-NN ([ML6](classic-models.md)), k-means uses distances, so **standardize the features** first.

!!! llm "Where this shows up in LLMs"
    Vector databases use k-means to search millions of embeddings fast. An **IVF index** clusters the stored vectors with k-means and, for each query, only searches the few nearest clusters. **Product quantization** compresses each vector by replacing pieces of it with the nearest of 256 k-means centres ([§26.4](../applied/rag.md#264-dense-retrieval-and-vector-indexes)).

!!! question "Check yourself"
    1. Points $0, 1, 5, 6$ with $k = 2$ and starting centres $0$ and $1$. Run k-means to the end.
    2. Why can't you choose $k$ by picking the one with the smallest inertia?

??? success "Answers"
    1. Assign: $\{0\}$ and $\{1, 5, 6\}$. Update: centres $0$ and $4$. Assign: $\{0, 1\}$ (1 is closer to 0 than to 4) and $\{5, 6\}$. Update: $0.5$ and $5.5$. Assign: no change. Final inertia $= 0.25 \times 4 = 1$.
    2. Inertia keeps falling as $k$ grows and reaches 0 when every point is its own cluster, which is useless.

---

## ML7.3 PCA: the directions of greatest spread

**Principal component analysis finds the direction along which the data spreads the most, then the most spread-out direction at right angles to it, and so on. Keep the first few directions and you describe each point with far fewer numbers, losing little.**

Why we want it: data often has many features that move together. Height and arm span, say, or 768 numbers inside an LLM. PCA finds the few directions that carry most of the variation.

<div class="fig" data-fig="ml7-pca"></div>

Drag the orange handle to turn the line. Each point is **projected** onto the line (dropped onto it at a right angle), and the readout shows how much of the spread survives. At the default angle only 10% of the variance survives; along the best direction, **PC1**, 92% does. Tick "Show PC1" to check your answer.

!!! recall "Refresher: projection and variance"
    - **Projecting** a point $\mathbf{x}$ onto a direction given by a unit vector $\mathbf{u}$ (length 1) gives the single number $\mathbf{u}^\top\mathbf{x}$, a dot product ([M2](../essentials/vectors.md)): how far along $\mathbf{u}$ the point lies.
    - The **variance** of a list of numbers is the average squared distance from their mean ([M7](../essentials/statistics.md)). It measures spread.

So PCA's first question is: which unit vector $\mathbf{u}$ makes the variance of the projected numbers $\mathbf{u}^\top\mathbf{x}_i$ as large as possible?

### The recipe

1. **Centre** the data: subtract each feature's mean, so the cloud sits around the origin.
2. Compute the **covariance matrix** $\mathbf{C} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ (with $\mathbf{X}$ the centred data, one row per point). Its diagonal holds each feature's variance; the other entries say how pairs of features move together.
3. Its **eigenvectors** are the principal components. The **eigenvalue** of each is the variance along it.
4. Keep the top few components and project the data onto them.

!!! recall "Refresher: eigenvectors"
    An **eigenvector** of a square matrix $\mathbf{C}$ is a direction that $\mathbf{C}$ only stretches, without turning it: $\mathbf{C}\mathbf{v} = \lambda\mathbf{v}$. The number $\lambda$ (lambda) is its **eigenvalue**, the stretch factor. A covariance matrix has one eigenvector per feature, all at right angles to each other. [§1.8](../math/linear-algebra.md#18-eigenvalues-eigenvectors-and-the-spectral-theorem) explains them fully; here you only need the definition, and NumPy computes them.

!!! example "Worked example: PCA on five points"
    Points $(-2, -1)$, $(-1, -1)$, $(0, 0)$, $(1, 1)$, $(2, 1)$. Both means are already 0.

    **Step 1 · Covariance matrix.**

    - variance of $x$: $(4 + 1 + 0 + 1 + 4)/5 = 2$
    - variance of $y$: $(1 + 1 + 0 + 1 + 1)/5 = 0.8$
    - covariance: average of $x\cdot y$ $= (2 + 1 + 0 + 1 + 2)/5 = 1.2$

    $$
    \mathbf{C} = \begin{pmatrix} 2 & 1.2 \\ 1.2 & 0.8 \end{pmatrix} .
    $$

    **Step 2 · Eigenvalues and eigenvectors** (from NumPy): $\lambda_1 = 2.742$ with $\mathbf{v}_1 = (0.851, 0.526)$, and $\lambda_2 = 0.058$ with $\mathbf{v}_2$ at right angles.

    **Check** that $\mathbf{v}_1$ is only stretched: $\mathbf{C}\mathbf{v}_1 = (2\times0.851 + 1.2\times0.526,\ 1.2\times0.851 + 0.8\times0.526) = (2.333, 1.442) = 2.742\times(0.851, 0.526)$ ✓.

    **Step 3 · How much is kept.** Total variance $= 2 + 0.8 = 2.8 = \lambda_1 + \lambda_2$. PC1 keeps $2.742/2.8 = 97.9\%$ of it.

    **Step 4 · Project.** Each point becomes one number, e.g. $(2, 1) \to 0.851\times2 + 0.526\times1 = 2.227$. Five 2-D points became five numbers, keeping 97.9% of the spread.

```python
import numpy as np

X = np.array([[-2, -1], [-1, -1], [0, 0], [1, 1], [2, 1]], dtype=float)
Xc = X - X.mean(axis=0)                  # 1. centre each feature
C = Xc.T @ Xc / len(X)                   # 2. covariance matrix (2×2)
print(C)                                 # [[2.  1.2]  [1.2 0.8]]
vals, vecs = np.linalg.eigh(C)           # 3. eigenvalues (ascending) and eigenvectors
print(vals.round(3), vecs[:, -1].round(3))   # [0.058 2.742] [-0.851 -0.526]
z = Xc @ vecs[:, -1]                     # 4. project onto PC1: one number per point
print(z.round(3))                        # [ 2.227  1.376  0.    -1.376 -2.227]
print((vals[-1] / vals.sum()).round(3))  # 0.979   share of the variance kept
```

NumPy returned $-\mathbf{v}_1$: an eigenvector's sign is arbitrary (both point along the same line), so the projections come out negated. In practice, use `sklearn.decomposition.PCA`, which computes the same thing with the SVD ([§1.9](../math/linear-algebra.md#19-the-singular-value-decomposition-svd)).

### Using PCA

- **Plot** high-dimensional data in 2-D by projecting onto PC1 and PC2.
- **Compress:** keep enough components for, say, 95% of the variance, and feed those to another model.
- **Denoise:** small components are often mostly noise.
- **Standardize first** if the features are in different units, or the biggest-unit feature becomes PC1 for no good reason (the same issue as k-NN).

PCA only finds **straight-line** directions. If the data lies on a curved surface, the next section's methods do better for pictures.

!!! llm "Where this shows up in LLMs"
    - Interpretability researchers often project a model's internal activations onto their top principal components to look for structure. Plotted this way, true and false statements separate along a direction ([Marks & Tegmark, 2023](https://arxiv.org/abs/2310.06824)), part of the evidence that models store concepts as **directions** ([§24.2](../frontier/interpretability.md#242-probes-and-the-linear-representation-hypothesis)).
    - Keeping only the top components is a **low-rank approximation**. The same idea makes fine-tuning cheap: **LoRA** learns weight updates of low rank ([§23.4](../frontier/fine-tuning.md#234-lora)).

!!! question "Check yourself"
    1. A 3-feature dataset has covariance eigenvalues 6, 3 and 1. What share of the variance do the first two components keep?
    2. Why must the data be centred before PCA?

??? success "Answers"
    1. $(6 + 3)/(6 + 3 + 1) = 90\%$.
    2. PCA looks for lines **through the origin**. If the cloud sits far from the origin, the "direction of most spread" would just point at the cloud's centre instead of along its shape.

---

## ML7.4 Maps for the eye: t-SNE and UMAP { .optional }

**t-SNE and UMAP squash high-dimensional data into a 2-D picture that keeps each point's nearest neighbours near. They make striking maps of embeddings, but the map's sizes and distances can lie.**

PCA keeps straight-line directions of spread. These methods ignore global directions and try only to keep **neighbourhoods**: points that are close in the original space should be close in the picture. That lets them unroll curved structure and show clusters that PCA smears together.

- **t-SNE** ([van der Maaten & Hinton, 2008](https://www.jmlr.org/papers/v9/vandermaaten08a.html)) turns distances into "how likely is $j$ to be $i$'s neighbour" probabilities, in both the original space and the picture, and moves the points of the picture until the two sets of probabilities match (it minimizes a KL divergence, [M8](../essentials/information.md)). Its main knob, **perplexity**, is roughly the number of neighbours each point pays attention to.
- **UMAP** ([McInnes et al., 2018](https://arxiv.org/abs/1802.03426)) has the same goal with different mathematics. It's faster, and is often said to keep more of the large-scale layout, but its pictures need the same caution.

The pitfalls, from distill.pub's [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/):

| What you see | What it really tells you |
|---|---|
| clusters of different sizes | nothing: t-SNE evens out densities, so a big blob may be a tight cluster |
| two clusters far apart | not much: distances *between* clusters are often not meaningful |
| a different picture with a different perplexity or random seed | normal: try several settings before believing a shape |
| clumps in data that is pure noise | it happens at low perplexity: random data can look clustered |

!!! warning "Common mistake"
    Using a t-SNE or UMAP picture as evidence ("these two groups are far apart, so they're very different"). Use it to **explore** and to form hypotheses. Check them with measurements in the original space, such as distances or a classifier's accuracy.

---

## ML7.5 Embeddings: learned coordinates

**An embedding gives each item (a word, a product, a user, a sentence) a list of numbers, learned so that similar items get nearby vectors.**

Start with the naive way to turn words into numbers: **one-hot vectors**. With a vocabulary of 5 words, "cat" is $(1, 0, 0, 0, 0)$ and "dog" is $(0, 1, 0, 0, 0)$. Every pair of different words has dot product 0: "cat" is exactly as unlike "dog" as it is unlike "truck". The vectors carry no meaning, and with GPT-2's 50,257 tokens they would be 50,257 numbers long.

An **embedding** replaces each one-hot vector with a short, dense vector whose numbers are **learned**:

<div class="fig" data-fig="ml7-embeddings"></div>

The figure uses hand-made 2-D toy vectors so you can see them. Animals cluster together, as do vehicles, fruit and people. The analogy box shows a famous property of real embeddings: the arrow from *man* to *woman* also carries *king* to (near) *queen*. A direction in the space carries a piece of meaning.

### Measuring similarity: cosine

Two embeddings are compared with **cosine similarity** ([M2](../essentials/vectors.md)), the cosine of the angle between them:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert} .
$$

It is 1 for vectors pointing the same way, 0 for vectors at right angles, and −1 for opposite ones.

!!! example "Worked example: cat, dog, car"
    Toy 3-D embeddings: cat $= (0.9, 0.8, 0.1)$, dog $= (0.8, 0.9, 0.2)$, car $= (0.1, 0.2, 0.9)$.

    - cat · dog $= 0.72 + 0.72 + 0.02 = 1.46$. Lengths: $\lVert\text{cat}\rVert = \sqrt{1.46} = 1.208$, $\lVert\text{dog}\rVert = \sqrt{1.49} = 1.221$. Cosine $= 1.46/(1.208\times1.221) = 0.990$.
    - cat · car $= 0.09 + 0.16 + 0.09 = 0.34$. $\lVert\text{car}\rVert = \sqrt{0.86} = 0.927$. Cosine $= 0.34/(1.208\times0.927) = 0.303$.

    Cat is far more similar to dog than to car, as it should be.

Finding the most similar items is then a matrix–vector product. Normalize every row to length 1, and one product gives all the cosines at once:

```python
import numpy as np

words = ["cat", "dog", "kitten", "car", "truck"]
E = np.array([[0.9, 0.8, 0.1],           # a toy embedding matrix: one row per word
              [0.8, 0.9, 0.2],
              [0.9, 0.7, 0.0],
              [0.1, 0.2, 0.9],
              [0.0, 0.3, 1.0]])

En = E / np.linalg.norm(E, axis=1, keepdims=True)   # unit-length rows
sims = En @ En[0]                                   # cosine of every word with "cat"
for i in np.argsort(-sims):
    print(f"{words[i]:7s} {sims[i]:.3f}")
# cat     1.000
# kitten  0.994
# dog     0.990
# car     0.303
# truck   0.270
```

### An embedding is a row of a matrix

Stack the embeddings as the rows of a matrix $\mathbf{E}\in\R^{V\times d}$: $V$ items (here 5), $d$ numbers each (here 3). Looking up an item's embedding is just reading its row. Equivalently, it's the one-hot vector times $\mathbf{E}$: $(0, 1, 0, 0, 0)\,\mathbf{E}$ picks out row 2 ([M3](../essentials/matrices.md)). So an embedding layer is a linear layer whose input is one-hot, and its numbers are trained by gradient descent like any other weights.

**Where do the numbers come from?** Nobody writes them by hand. They are trained on some task where similar items must behave similarly: predict a word's neighbours in text (word2vec, [§9.5](../nn/language-modeling.md#95-word-embeddings)), predict the next token (every LLM), or pull matching pairs together and push others apart (contrastive learning, [§26.2](../applied/rag.md#262-embedding-models)). Similarity in the vectors is a side effect of the training task.

!!! llm "Where this shows up in LLMs"
    - **The first layer of every LLM** is an embedding matrix: GPT-2 small maps each of its 50,257 tokens to a vector of $d = 768$ numbers ([§11.1](../transformer/positions.md#111-token-embeddings)).
    - **RAG** embeds documents and questions with an embedding model and retrieves by cosine similarity ([§26.2](../applied/rag.md#262-embedding-models), [§26.4](../applied/rag.md#264-dense-retrieval-and-vector-indexes)).
    - **Interpretability** finds that concepts are directions in the model's vector spaces, as the analogy arrow suggests ([§24.2](../frontier/interpretability.md#242-probes-and-the-linear-representation-hypothesis)).

!!! question "Check yourself"
    1. Why do one-hot vectors make every pair of different words "equally different"?
    2. With $\mathbf{E}\in\R^{50{,}257\times768}$, how many numbers does the embedding layer have?
    3. Two vectors are $(1, 0)$ and $(3, 0)$. What is their cosine similarity? Their Euclidean distance?

??? success "Answers"
    1. Any two different one-hot vectors have dot product 0 and the same distance $\sqrt{2}$, whatever the words mean.
    2. $50{,}257\times768 = 38{,}597{,}376$, about 38.6 million.
    3. Cosine 1 (same direction); distance 2. Cosine ignores length, which is why embeddings are often normalized to length 1 first.

---

## ML7.6 Self-supervised learning: the bridge to LLMs

**Self-supervised learning hides part of the data and trains the model to predict it. The data supplies its own labels, so any amount of raw text, images or audio becomes training data.**

Take one sentence, "the cat sat on the mat". Hiding the next word at each position turns it into five supervised examples, with no human labelling:

| Input (context) | Label (next word) |
|---|---|
| the | cat |
| the cat | sat |
| the cat sat | on |
| the cat sat on | the |
| the cat sat on the | mat |

That is exactly the task every GPT-style LLM is pretrained on, across trillions of tokens ([§9.1](../nn/language-modeling.md#91-what-a-language-model-is)). To predict the next word well, the model has to learn grammar, facts and some reasoning, and along the way it learns embeddings in which similar words sit close together.

Other ways to invent labels from the data itself:

| Method | Hide or pair what | Learns | Used in |
|---|---|---|---|
| next-token prediction | the next token | a generator and its embeddings | GPT, Llama, Claude |
| masked prediction | random words in the middle ("the [MASK] sat on the mat" → *cat*) | text understanding | BERT ([Devlin et al., 2019](https://arxiv.org/abs/1810.04805)) |
| contrastive learning | which pairs belong together (two crops of one photo; an image and its caption) | embeddings where matching pairs are close | SimCLR, CLIP ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)), embedding models ([§26.2](../applied/rag.md#262-embedding-models)) |

It's called *self*-supervised because the training loop is the ordinary supervised one ([ML1](what-is-ml.md)): input, prediction, loss, gradient step. Only the source of the labels is new. It sits between the two families: no human labels (like unsupervised learning), but a precise prediction target (like supervised learning).

!!! key "Key idea"
    **An LLM is a model trained by self-supervision on next-token prediction.** Everything in the rest of this site, from neural networks (Part II) to Transformers (Part III), is about building a model that is very good at this one self-supervised task, and then putting it to work.

!!! llm "Where this shows up in LLMs"
    Pretraining ([§15.1](../scale/pretraining.md#151-the-pipeline)) is self-supervised learning on a huge text corpus, and it produces a **base model** ([§15.7](../scale/pretraining.md#157-what-a-base-model-is)). Only the later, much smaller post-training stages use human-written demonstrations and preferences.

!!! question "Check yourself"
    1. How many next-word training examples does a 10-word sentence give?
    2. Is next-token prediction supervised or unsupervised?

??? success "Answers"
    1. Nine: one for each word after the first.
    2. Both, in a sense: there's a precise label and an ordinary supervised loss, but nobody wrote the labels. That middle ground is exactly what "self-supervised" means.

---

## ML7.7 Anomaly detection { .optional }

Some unsupervised problems ask "which items don't fit?": fraud, failing machines, intrusions, corrupted data. With few or no labelled anomalies, the tools of this lesson give simple scores:

| Method | Anomaly score | Idea |
|---|---|---|
| k-means | distance to the nearest centre | normal points sit inside a cluster |
| k-NN | distance to the $k$-th nearest neighbour | normal points have close neighbours |
| PCA | **reconstruction error**: distance between a point and its projection onto the top components | normal points lie near the main directions of the data |
| isolation forest | how few random splits it takes to isolate the point | anomalies are separated by very few cuts |

Flag the highest scores, and choose the cut-off with the precision–recall thinking of [ML5](evaluation.md): anomalies are a rare class by definition. The isolation forest ([Liu et al., 2008](https://doi.org/10.1109/ICDM.2008.17)) is a tree ensemble in the spirit of [ML6](classic-models.md).

---

## Key takeaways

- **Unsupervised learning** finds structure in data without labels: groups, fewer coordinates, useful representations.
- **k-means** alternates two moves, assign to the nearest centre and move each centre to the mean, which only ever lower the inertia. Choose $k$ with the elbow plot, restart several times, and expect it to find only round blobs.
- **PCA** finds the orthogonal directions of greatest variance: the eigenvectors of the covariance matrix, with the eigenvalues as the variance along each. Keep the top few to compress or plot data.
- **t-SNE and UMAP** make 2-D maps that keep neighbours together. Their cluster sizes and between-cluster distances are not reliable.
- An **embedding** is a learned vector per item, a row of a matrix $\mathbf{E}$, where cosine similarity measures relatedness and directions can carry meaning.
- **Self-supervised learning** makes labels from the data itself (next word, masked word, matching pairs). LLM pretraining is self-supervised next-token prediction.

## Practice

1. Run k-means on the points $1, 2, 6, 7, 8$ with $k = 2$, starting from centres $1$ and $2$. Give the final clusters, centres and inertia.
2. You run k-means for $k = 1$ to $6$ and get inertias 400, 160, 70, 60, 54, 50. Which $k$ would you pick, and why?
3. Centred 2-D data has covariance matrix $\begin{pmatrix} 3 & 0 \\ 0 & 1 \end{pmatrix}$. What are the principal components and the share of variance PC1 keeps?
4. Compute the cosine similarity of $(1, 2, 2)$ and $(2, 1, 2)$, and of $(1, 2, 2)$ and $(-2, -1, 2)$.
5. Turn the sentence "to be or not to be" into next-word training examples. How many are there? Which label appears most often?
6. A colleague shows a t-SNE plot of customer embeddings with one small, tight cluster far from a big one, and concludes "the small group is tiny and totally unlike the rest". What would you say?

??? success "Solutions"
    1. Assign: $\{1\}$ and $\{2, 6, 7, 8\}$. Update: $1$ and $5.75$. Assign: 2 is closer to 1 (distance 1) than to 5.75 (distance 3.75): $\{1, 2\}$ and $\{6, 7, 8\}$. Update: $1.5$ and $7$. Assign: no change. Inertia $= 0.25 + 0.25 + 1 + 0 + 1 = 2.5$.
    2. $k = 3$. The drops are 240, 90, then only 10, 6, 4: the elbow is at 3. Beyond it, extra clusters barely help.
    3. The matrix is already diagonal, so the eigenvectors are the axes: PC1 $= (1, 0)$ with variance 3, PC2 $= (0, 1)$ with variance 1. PC1 keeps $3/4 = 75\%$.
    4. Both vectors have length 3. $(1,2,2)\cdot(2,1,2) = 2 + 2 + 4 = 8$, cosine $8/9 = 0.889$. $(1,2,2)\cdot(-2,-1,2) = -2 - 2 + 4 = 0$, cosine 0: at right angles.
    5. Five examples (one per word after the first): "to" → be; "to be" → or; "to be or" → not; "to be or not" → to; "to be or not to" → be. The label "be" appears twice.
    6. Neither conclusion follows from a t-SNE plot: cluster sizes and between-cluster distances aren't reliable there. Check in the original space: count the group's members, and measure distances or train a simple classifier to separate the groups. Also try other perplexities and seeds.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [§1.8 Eigenvalues and eigenvectors](../math/linear-algebra.md#18-eigenvalues-eigenvectors-and-the-spectral-theorem) and [§1.9 The SVD](../math/linear-algebra.md#19-the-singular-value-decomposition-svd) (the linear algebra behind PCA) · [§9.5 Word embeddings](../nn/language-modeling.md#95-word-embeddings) (word2vec and why analogies work) · [§11.1 Token embeddings](../transformer/positions.md#111-token-embeddings) · [§26.2 Embedding models](../applied/rag.md#262-embedding-models) (contrastive training).
    - **Math in Depth:** [The SVD, §4 PCA](../math-in-depth/linear-algebra/svd.md#4-pca-principal-component-analysis): PCA derived properly, with proofs.
    - **Book:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 12 (PCA and clustering, with Python labs).
    - **Interactive:** Google PAIR, [Understanding UMAP](https://pair-code.github.io/understanding-umap/), which compares UMAP and t-SNE on the same data. Google's [Clustering](https://developers.google.com/machine-learning/clustering) course for k-means in practice.
    - **Reference:** scikit-learn user guide, [Clustering](https://scikit-learn.org/stable/modules/clustering.html) and [Decomposition (PCA)](https://scikit-learn.org/stable/modules/decomposition.html).
    - **Video:** 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M): embeddings as directions in a high-dimensional space, beautifully animated.

## References

- L. van der Maaten and G. Hinton, [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html), *JMLR* 9 (2008).
- M. Wattenberg, F. Viégas and I. Johnson, [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/), *Distill* (2016).
- L. McInnes, J. Healy and J. Melville, [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426) (2018).
- T. Mikolov et al., [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (2013).
- J. Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), NAACL 2019.
- A. Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (CLIP), ICML 2021.
- S. Marks and M. Tegmark, [The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets](https://arxiv.org/abs/2310.06824) (2023).
- F. T. Liu, K. M. Ting and Z.-H. Zhou, [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17), ICDM 2008.
