---
seo_title: "Vectors & the Dot Product for Machine Learning"
description: "Vectors as arrows and NumPy arrays, adding and scaling, length, the dot product, cosine similarity and high-dimensional geometry, with interactive figures and code."
level: core
time: "50 min"
---

# M2. Vectors & the Dot Product

!!! abstract "In this lesson"
    **You'll learn**

    - picture a vector as an arrow, and store it as a NumPy array
    - add, subtract and scale vectors, and compute their length
    - compute a dot product by hand, and read its sign as "same way", "perpendicular" or "opposite"
    - compute the cosine similarity of two embeddings, and rank search results with it
    - explain why random vectors in high dimension are almost perpendicular, and why that matters

    **Why it matters:** inside an LLM, every token is a vector of hundreds or thousands of numbers. Attention scores are dot products, the next-token scores are dot products, and semantic search ranks documents by cosine similarity.

!!! prereq "Before you start"
    - [M1. Functions, Exponentials & Logarithms](functions.md): you can read $\sum$ ([M1.6](functions.md#m16-sums-and-products-as-loops)) and a square root.
    - Basic Python. The snippets use NumPy; see [Setup](../start/setup.md) to run them.

<div class="fig" data-fig="m2-word-map"></div>

!!! watch "Watch"
    3Blue1Brown, *Vectors, what even are they?* (Essence of Linear Algebra, Ch. 1, 10 min): the arrow picture and the list-of-numbers picture, and why you need both.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/fNk_zzaMoSs" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [Dot products and duality](https://www.youtube.com/watch?v=LyGKycYT2v0) (Ch. 9): the projection picture of [M2.4](#m24-the-dot-product). Watch it after this lesson.
    - StatQuest, [Cosine Similarity, Clearly Explained!!!](https://www.youtube.com/watch?v=e9U0QAFbfLI): cosine similarity on word counts, step by step.
    - 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) (Deep Learning, Ch. 5): its middle part shows real word embeddings and directions that carry meaning.

---

## M2.1 A vector is a list of numbers

**A vector is an ordered list of numbers. With two numbers, you can draw it as an arrow.**

Take the list $(3, 1)$. There are three ways to look at it, and you will switch between them all the time:

| View | $(3, 1)$ is… |
|---|---|
| a list | two numbers, in this order |
| an arrow | "start at the origin, go 3 right and 1 up" |
| code | `np.array([3.0, 1.0])`, a 1-D array of shape `(2,)` |

Notation:

- Vectors are **bold lowercase** letters: $\mathbf{a} = (3, 1)$.
- The entries are plain letters with a subscript: $a_1 = 3$, $a_2 = 1$.
- $\mathbf{a}\in\R^n$ ("$\mathbf{a}$ is in R-n") means "$\mathbf{a}$ is a list of $n$ real numbers". $n$ is the **dimension**.

!!! warning "Counting from 1 or from 0"
    Math counts entries from 1 ($a_1, a_2, \dots$). Python counts from 0 (`a[0]`, `a[1]`, …). Same entries, different labels.

The order matters: $(3, 1)$ and $(1, 3)$ are different vectors, pointing different ways.

### Vectors as data

In machine learning, a vector is any list of measurements about one thing. Each position always means the same feature.

| Thing | Vector | Dimension |
|---|---|---|
| a house | (area in m², bedrooms, age in years) $= (120, 3, 25)$ | 3 |
| a 28×28 grayscale image | its 784 pixel brightnesses, row after row | 784 |
| a token in GPT-2 | its **embedding**: 768 numbers learned in training | 768 |

You cannot draw an arrow in 768 dimensions. You don't need to. Everything in this lesson is defined by formulas on the entries, so it works in any dimension. The 2-D pictures are there to build intuition, and that intuition carries over remarkably well.

```python
import numpy as np

a = np.array([3.0, 1.0])       # a vector is a 1-D array
b = np.array([1.0, 2.0])

print(a.shape)                 # (2,)          number of entries
print(a + b)                   # [4. 3.]       add entry by entry
print(2 * a)                   # [6. 2.]       scale every entry
print(a - b)                   # [ 2. -1.]
print(a[0], a[1])              # 3.0 1.0       entries (Python counts from 0)
```

!!! llm "Where this shows up in LLMs"
    The first thing an LLM does with a token is look up its **embedding vector** ([§11.1](../transformer/positions.md#111-token-embeddings)). GPT-2 small stores one 768-number vector for each of its 50,257 tokens. From then on, everything the model "thinks" about that token lives in a vector of that size.

!!! question "Check yourself"
    1. What is the dimension of $\mathbf{v} = (2, -1, 0, 5)$? What is $v_2$?
    2. Describe the arrow $(-2, 1)$ in words.

??? success "Answers"
    1. Dimension 4. $v_2 = -1$ (the second entry; `v[1]` in Python).
    2. Start at the origin, go 2 to the left and 1 up.

---

## M2.2 Adding and scaling

**Add two vectors entry by entry: walk along one arrow, then the other. Scale a vector by multiplying every entry by the same number: the arrow stretches, shrinks or flips.**

With $\mathbf{a} = (3, 1)$ and $\mathbf{b} = (1, 2)$:

| Operation | Entry by entry | Result | Picture |
|---|---|---|---|
| $\mathbf{a} + \mathbf{b}$ | $(3+1,\ 1+2)$ | $(4, 3)$ | $\mathbf{b}$'s arrow placed at the tip of $\mathbf{a}$ |
| $2\mathbf{a}$ | $(2\cdot3,\ 2\cdot1)$ | $(6, 2)$ | same direction, twice as long |
| $0.5\,\mathbf{a}$ | $(0.5\cdot3,\ 0.5\cdot1)$ | $(1.5, 0.5)$ | same direction, half as long |
| $-\mathbf{a}$ | $(-3,\ -1)$ | $(-3, -1)$ | same length, opposite direction |
| $\mathbf{a} - \mathbf{b}$ | $(3-1,\ 1-2)$ | $(2, -1)$ | the arrow from the tip of $\mathbf{b}$ to the tip of $\mathbf{a}$ |

A number that scales a vector is called a **scalar** (it "scales"). Combining both operations gives a **linear combination**, such as $2\mathbf{a} - \mathbf{b} = (6, 2) - (1, 2) = (5, 0)$.

<div class="fig" data-fig="m2-add-scale"></div>

Both operations only make sense for vectors of the **same dimension**: $(3, 1) + (1, 2, 5)$ is undefined. NumPy will raise an error rather than guess.

!!! llm "Where this shows up in LLMs"
    - **The residual stream.** Each token's vector is passed up through the layers, and every layer *adds* a vector to it ([§13.5](../transformer/block.md#135-the-residual-stream-view)). An LLM's internal state is built by vector addition.
    - **Directions carry meaning.** In word2vec embeddings, $\text{vec}(\text{king}) - \text{vec}(\text{man}) + \text{vec}(\text{woman})$ lands closest to $\text{vec}(\text{queen})$ ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)): the difference "man → woman" is roughly the same arrow wherever you start.

!!! question "Check yourself"
    1. Compute $\mathbf{a} + 2\mathbf{b}$ for $\mathbf{a} = (3, 1)$, $\mathbf{b} = (1, 2)$.
    2. Which number $s$ makes $s\cdot(2, 4) = (-1, -2)$?

??? success "Answers"
    1. $(3, 1) + (2, 4) = (5, 5)$.
    2. $s = -0.5$: half as long, pointing the opposite way.

---

## M2.3 Length and distance

**The length of a vector is Pythagoras: square the entries, add them, take the square root.**

!!! recall "Refresher: Pythagoras"
    In a right triangle with short sides $x$ and $y$, the long side has length $\sqrt{x^2 + y^2}$. With sides 3 and 4: $\sqrt{9 + 16} = \sqrt{25} = 5$.

The arrow $(3, 4)$ is the long side of exactly that triangle: 3 across, 4 up. So its length is 5.

!!! definition "Definition M2.1 (Length, or norm)"
    The **length** (or **norm**) of $\mathbf{a}\in\R^n$ is

    $$
    \lVert\mathbf{a}\rVert = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2} = \sqrt{\sum_{i=1}^{n} a_i^2} .
    $$

    The double bars $\lVert\cdot\rVert$ are read "the norm of". In code: `np.linalg.norm(a)`.

!!! example "Worked example: three lengths"
    | Vector | Squares added | Length |
    |---|---|---|
    | $(3, 4)$ | $9 + 16 = 25$ | $5$ |
    | $(1, 2, 2)$ | $1 + 4 + 4 = 9$ | $3$ |
    | $(3, 1)$ | $9 + 1 = 10$ | $\sqrt{10} = 3.162$ |

    The formula is the same in 3 or 768 dimensions: one more square per entry.

**Scaling scales the length.** $\lVert 2\mathbf{a}\rVert = 2\lVert\mathbf{a}\rVert$, and $\lVert -\mathbf{a}\rVert = \lVert\mathbf{a}\rVert$. In general $\lVert s\mathbf{a}\rVert = \lvert s\rvert\,\lVert\mathbf{a}\rVert$.

### Distance between two points

The distance between the tips of $\mathbf{p}$ and $\mathbf{q}$ is the length of the arrow between them, $\lVert\mathbf{p} - \mathbf{q}\rVert$.

- $\mathbf{p} = (1, 2)$, $\mathbf{q} = (4, 6)$: $\mathbf{p} - \mathbf{q} = (-3, -4)$, so the distance is $\sqrt{9 + 16} = 5$.

### Unit vectors

A **unit vector** has length 1. Divide any nonzero vector by its length and you get the unit vector pointing the same way. This is called **normalizing**.

- $(3, 4) / 5 = (0.6, 0.8)$. Check: $\sqrt{0.36 + 0.64} = 1$ ✓.

Normalizing keeps the direction and throws away the length. Keep that in mind for [M2.5](#m25-cosine-similarity).

### Another way to measure size { .optional }

The length above is also called the **$\ell_2$ norm**. Sometimes ML uses the **$\ell_1$ norm**, the sum of absolute values (the "taxicab" distance: how far you walk on a street grid).

| Norm | Formula | For $(3, -4)$ | Used for |
|---|---|---|---|
| $\ell_2$ (the default) | $\sqrt{\sum_i a_i^2}$ | $5$ | lengths, distances, gradient clipping |
| $\ell_1$ | $\sum_i \lvert a_i\rvert$ | $7$ | L1 regularization ([ML4](../ml/generalization.md)) |

```python
import numpy as np

a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])

print(np.linalg.norm(a))                  # 3.1622776601683795   length: sqrt(3² + 1²)
print(np.sqrt((a * a).sum()))             # 3.1622776601683795   the same, spelled out
print(np.linalg.norm(a - b))              # 2.23606797749979     distance between the two tips
print(a / np.linalg.norm(a))              # [0.9486833  0.31622777]   unit vector, length 1
```

!!! llm "Where this shows up in LLMs"
    - **Normalization layers** (LayerNorm, RMSNorm) rescale each token's vector to a standard size before every sub-layer ([§8.3](../nn/training.md#83-normalization-layers)).
    - **Gradient clipping** measures the length of the whole gradient (billions of numbers, one vector) and shrinks it if it exceeds a threshold, usually 1.0 ([§5.8](../math/optimization.md#58-gradient-clipping)).

!!! question "Check yourself"
    1. What is the length of $(2, -1, 2)$?
    2. Normalize $(0, -5)$.
    3. How far apart are the points $(1, 1)$ and $(4, 5)$?

??? success "Answers"
    1. $\sqrt{4 + 1 + 4} = \sqrt9 = 3$.
    2. Its length is 5, so the unit vector is $(0, -1)$.
    3. The difference is $(3, 4)$, so the distance is 5.

---

## M2.4 The dot product

**Multiply matching entries and add them up. The result is one number that says how much two arrows point the same way.**

!!! definition "Definition M2.2 (Dot product)"
    For two vectors of the same dimension $n$:

    $$
    \mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2 + \dots + a_nb_n = \sum_{i=1}^{n} a_ib_i .
    $$

    It is also written $\mathbf{a}^\top\mathbf{b}$ (you'll see why in [M3.5](matrices.md#m35-the-transpose)). In NumPy: `a @ b`.

!!! example "Worked example: two dot products"
    $\mathbf{a} = (3, 1)$, $\mathbf{b} = (1, 2)$:

    $$
    \mathbf{a}\cdot\mathbf{b} = 3\cdot1 + 1\cdot2 = 3 + 2 = 5 .
    $$

    $\mathbf{x} = (1, 2, 3)$, $\mathbf{y} = (4, -5, 6)$:

    | Step | Computation |
    |---|---|
    | multiply matching entries | $1\cdot4 = 4,\quad 2\cdot(-5) = -10,\quad 3\cdot6 = 18$ |
    | add | $4 - 10 + 18 = 12$ |

```python
print((a * b).sum())           # 5.0   multiply matching entries, then add
print(a @ b)                   # 5.0   the same: @ is the dot product
print(np.dot(a, b))            # 5.0   and so is np.dot
```

Two facts follow straight from the definition:

- **Order doesn't matter:** $\mathbf{a}\cdot\mathbf{b} = \mathbf{b}\cdot\mathbf{a}$, because $a_ib_i = b_ia_i$.
- **A vector dotted with itself is its squared length:** $\mathbf{a}\cdot\mathbf{a} = a_1^2 + \dots + a_n^2 = \lVert\mathbf{a}\rVert^2$. Check: $(3,1)\cdot(3,1) = 10 = (\sqrt{10})^2$ ✓.

### What the number means: angles

!!! recall "Refresher: the cosine of an angle"
    Walk around a circle of radius 1, starting at the point $(1, 0)$. After turning by an angle $\theta$, your horizontal position is $\cos\theta$.

    | $\theta$ | $0^\circ$ | $30^\circ$ | $45^\circ$ | $60^\circ$ | $90^\circ$ | $120^\circ$ | $180^\circ$ |
    |---|---|---|---|---|---|---|---|
    | $\cos\theta$ | $1$ | $0.866$ | $0.707$ | $0.5$ | $0$ | $-0.5$ | $-1$ |

    It starts at 1, falls to 0 at a right angle, and reaches $-1$ when you face the opposite way. In code: `np.cos(np.radians(60))` gives 0.5.

The sum $\sum a_ib_i$ looks like pure bookkeeping, but it has a geometric meaning:

$$
\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta ,
$$

where $\theta$ (Greek "theta") is the angle between the two arrows.

Read it as a **shadow**. Shine a light straight down onto the line through $\mathbf{b}$. The shadow of $\mathbf{a}$ on that line has length $\lVert\mathbf{a}\rVert\cos\theta$. The dot product is that shadow's length times the length of $\mathbf{b}$.

<div class="fig" data-fig="m2-dot-product"></div>

The figure starts with $\mathbf{a} = (3, 1)$ and $\mathbf{b} = (2, 4)$. That $\mathbf{b}$ is twice the $(1, 2)$ of the next example: same direction, so the same angle, but the dot product doubles, from 5 to 10.

!!! example "Worked example: the angle between (3, 1) and (1, 2)"
    **Step 1 · Dot product:** $\mathbf{a}\cdot\mathbf{b} = 5$ (above).

    **Step 2 · Lengths:** $\lVert\mathbf{a}\rVert = \sqrt{10} = 3.162$ and $\lVert\mathbf{b}\rVert = \sqrt5 = 2.236$.

    **Step 3 · Solve for the cosine:**

    $$
    \cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert} = \frac{5}{3.162\times2.236} = \frac{5}{7.071} = 0.707 .
    $$

    **Step 4 · Read the angle** from the refresher table: $\cos\theta = 0.707$ means $\theta = 45^\circ$. That is what the figure shows at its starting position.

Since lengths are never negative, the **sign** of the dot product is the sign of $\cos\theta$:

| Angle | $\cos\theta$ | Dot product | The arrows point… |
|---|---|---|---|
| $0^\circ$ | $1$ | as large as possible, $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$ | the same way |
| below $90^\circ$ | positive | positive | roughly the same way |
| $90^\circ$ | $0$ | $0$ | at a right angle: **orthogonal** (perpendicular) |
| above $90^\circ$ | negative | negative | roughly opposite ways |
| $180^\circ$ | $-1$ | as negative as possible | exactly opposite ways |

For example, $(2, 1)\cdot(1, -2) = 2 - 2 = 0$, so those two arrows are perpendicular. Check by drawing them.

??? proof "Why $\sum a_ib_i$ equals $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ (optional)"
    **Step 1 · Draw the triangle.** Put $\mathbf{a}$ and $\mathbf{b}$ tail to tail. The third side runs from the tip of $\mathbf{b}$ to the tip of $\mathbf{a}$: it is the vector $\mathbf{a} - \mathbf{b}$.

    **Step 2 · The law of cosines** (Pythagoras corrected for angles other than $90^\circ$) says

    $$
    \lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta .
    $$

    **Step 3 · Expand the left side with entries.** Each entry gives $(a_i - b_i)^2 = a_i^2 - 2a_ib_i + b_i^2$. Adding over $i$:

    $$
    \lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} .
    $$

    **Step 4 · Compare.** Both right-hand sides are equal. Cancel $\lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$ and divide by $-2$: $\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$. $\blacksquare$

    In more than 3 dimensions there are no triangles to draw, so the formula is turned around and used to *define* the angle. [Ch. 1 §1.2](../math/linear-algebra.md#12-the-dot-product-angles-and-similarity) proves (Cauchy–Schwarz) that this always gives a cosine between $-1$ and $1$.

!!! llm "Where this shows up in LLMs"
    - **Attention scores are dot products.** Each token makes a *query* vector $\mathbf{q}$ and a *key* vector $\mathbf{k}$. The score "how relevant is that earlier token to me?" is $\mathbf{q}\cdot\mathbf{k}$, scaled ([§12.2](../transformer/attention.md#122-scaled-dot-product-attention)). Large when they point the same way, near zero when perpendicular.
    - **Next-token scores are dot products.** In GPT-2, the score (logit) of each candidate token is the dot product of the model's final vector with that token's embedding ([§11.1](../transformer/positions.md#111-token-embeddings)).

!!! question "Check yourself"
    1. Compute $(1, 2, 3)\cdot(1, 0, -1)$.
    2. Two vectors have lengths 2 and 3 and an angle of $60^\circ$. What is their dot product?
    3. $\mathbf{a}\cdot\mathbf{b} = -4$. Is the angle smaller or larger than $90^\circ$?

??? success "Answers"
    1. $1 + 0 - 3 = -2$.
    2. $2\times3\times\cos60^\circ = 6\times0.5 = 3$.
    3. Larger: a negative dot product means a negative cosine, so the arrows point roughly opposite ways.

---

## M2.5 Cosine similarity

**Divide the dot product by both lengths. What is left is the cosine of the angle: a similarity score from −1 to 1 that ignores length and compares direction only.**

The dot product mixes two things: how aligned the arrows are, and how long they are. Doubling $\mathbf{b}$ doubles $\mathbf{a}\cdot\mathbf{b}$ (from 5 to 10) without changing the direction at all. When you want "how similar", divide the lengths out.

!!! definition "Definition M2.3 (Cosine similarity)"
    For nonzero vectors $\mathbf{a}$ and $\mathbf{b}$:

    $$
    \cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert} .
    $$

    | Value | Meaning |
    |---|---|
    | $1$ | same direction |
    | $0$ | perpendicular: unrelated |
    | $-1$ | opposite directions |

!!! example "Worked example: toy word vectors"
    Give three words made-up features (royal, female, food):

    | Word | royal | female | food | Length |
    |---|---|---|---|---|
    | king | $0.9$ | $0.2$ | $0.1$ | $\sqrt{0.86} = 0.927$ |
    | queen | $0.9$ | $0.9$ | $0.1$ | $\sqrt{1.63} = 1.277$ |
    | apple | $0.0$ | $0.2$ | $0.9$ | $\sqrt{0.85} = 0.922$ |

    **king vs queen.** Dot product $0.81 + 0.18 + 0.01 = 1.00$. Cosine $= 1.00 / (0.927\times1.277) = 0.845$, an angle of about $32^\circ$. Quite similar.

    **king vs apple.** Dot product $0 + 0.04 + 0.09 = 0.13$. Cosine $= 0.13 / (0.927\times0.922) = 0.152$, about $81^\circ$. Nearly unrelated.

Real embeddings are learned, not hand-made, and no single entry means "royal". But the arithmetic is exactly this, with 384 to 4,096 entries instead of 3.

```python
import numpy as np

def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

#                       royal  female  food      (toy features)
E = {"king":  np.array([0.9,   0.2,    0.1]),
     "queen": np.array([0.9,   0.9,    0.1]),
     "apple": np.array([0.0,   0.2,    0.9])}

print(cosine(E["king"], E["queen"]))         # 0.8446114646277452
print(cosine(E["king"], E["apple"]))         # 0.15204938358270187

# "Search": rank the words by similarity to a query vector
query = np.array([0.8, 0.7, 0.0])            # "something royal and female"
ranked = sorted(E, key=lambda w: cosine(query, E[w]), reverse=True)
print(ranked)                                # ['queen', 'king', 'apple']
```

That last line is semantic search in miniature. Go back to the figure at the top of this page and click "dog", then "puppy": the arrows have different lengths but nearly the same direction, so their cosine is close to 1.

!!! key "Key idea"
    For **unit vectors** (length 1), cosine similarity *is* the dot product, because both lengths are 1. So search systems normalize every vector once, then compare with plain dot products, which are fast.

!!! llm "Where this shows up in LLMs"
    **Retrieval-augmented generation (RAG)** embeds every document chunk as a vector, embeds the user's question the same way, and hands the model the chunks with the highest cosine similarity ([§26.2](../applied/rag.md#262-embedding-models), [§26.4](../applied/rag.md#264-dense-retrieval-and-vector-indexes)). Embedding models are trained precisely so that texts with similar meaning get a high cosine.

!!! question "Check yourself"
    1. What is the cosine similarity of $(1, 2)$ and $(2, 1)$?
    2. What is the cosine similarity of $(1, 2)$ and $(10, 20)$? Why?
    3. Two unit vectors have dot product $0.6$. What is their cosine similarity?

??? success "Answers"
    1. Dot product $2 + 2 = 4$; both lengths are $\sqrt5$, so the cosine is $4/5 = 0.8$.
    2. Exactly 1: $(10, 20) = 10\cdot(1, 2)$ points the same way, and cosine ignores length.
    3. $0.6$: for unit vectors the dot product is the cosine.

---

## M2.6 High dimensions: almost everything is perpendicular

**Pick two random directions in hundreds of dimensions and they are almost always nearly perpendicular: their cosine is close to 0.**

This is one of the few places where 2-D intuition misleads you. In the plane, two random arrows can easily point the same way. In 768 dimensions, they essentially never do.

<div class="fig" data-fig="m2-random-cosines"></div>

The numbers, from 20,000 random pairs per row (each entry drawn from a standard normal distribution):

| Dimension $d$ | Typical size of $\cos$ | $1/\sqrt d$ | Typical angle | Pairs with $\lvert\cos\rvert > 0.2$ |
|---|---|---|---|---|
| 2 | 0.705 | 0.707 | $45^\circ$ | 87% |
| 3 | 0.575 | 0.577 | $55^\circ$ | 80% |
| 10 | 0.316 | 0.316 | $72^\circ$ | 55% |
| 100 | 0.100 | 0.100 | $84^\circ$ | 4.5% |
| 768 (GPT-2) | 0.036 | 0.036 | $88^\circ$ | none of 20,000 |
| 4,096 | 0.016 | 0.016 | $89^\circ$ | none of 20,000 |

"Typical size" is the root-mean-square: square every cosine, average, take the square root. It matches $1/\sqrt d$.

### Why it happens

- The dot product $\sum_i a_ib_i$ adds $d$ terms. For random vectors, each term is as likely to be positive as negative, so they **mostly cancel**. The sum ends up only about $\sqrt d$ in size, not $d$. (This "$\sqrt d$ rule" for sums of random numbers is explained in [M7](statistics.md).)
- Each length is about $\sqrt d$: a sum of $d$ squares, each about 1 on average, is about $d$, and its square root is $\sqrt d$.
- Divide: $\cos \approx \dfrac{\sqrt d}{\sqrt d\cdot\sqrt d} = \dfrac{1}{\sqrt d}$.

The full argument is [Ch. 1 §1.12](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal).

```python
import numpy as np

rng = np.random.default_rng(0)
for d in [3, 100, 768, 4096]:
    x = rng.standard_normal((1000, d))        # 1,000 random vectors ...
    y = rng.standard_normal((1000, d))        # ... and 1,000 more
    cos = (x * y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    print(d, np.sqrt((cos**2).mean()).round(3), (1 / np.sqrt(d)).round(3))
# 3 0.574 0.577
# 100 0.098 0.1
# 768 0.037 0.036
# 4096 0.016 0.016
```

### Why it matters

| Consequence | What it means in practice |
|---|---|
| **Lots of room** | In 2-D only 2 directions can be exactly perpendicular, which is why the toy map at the top had to put "food" opposite "animals". In 768-D there are 768 exactly perpendicular directions, and vastly more *nearly* perpendicular ones. A model can give many unrelated concepts their own direction without them interfering much ([§11.1](../transformer/positions.md#111-token-embeddings)). |
| **A small cosine can be a strong signal** | For random 768-D vectors, cosines beyond 0.15 essentially never happen. A cosine of 0.3 between two such vectors is far beyond chance. (Learned vectors are not random, though: in many models even unrelated words have a clearly positive average cosine ([Ethayarajh, 2019](https://arxiv.org/abs/1909.00512) measured this in BERT and GPT-2). Judge a score by how it ranks against the other candidates, not by its distance from 0.) |
| **Dot products grow like $\sqrt d$** | The dot product of two random vectors with entries of size about 1 is typically about $\sqrt d$. Attention divides its scores by $\sqrt{d_h}$ to cancel exactly this ([§12.3](../transformer/attention.md#123-why-divide-by-sqrtd_h)). |

!!! question "Check yourself"
    1. Roughly what cosine do you expect between two random vectors in $\R^{10{,}000}$?
    2. Why does attention divide $\mathbf{q}\cdot\mathbf{k}$ by $\sqrt{d_h}$ rather than by $d_h$?

??? success "Answers"
    1. About $1/\sqrt{10{,}000} = 0.01$: almost exactly perpendicular.
    2. For random-like vectors the dot product grows like $\sqrt{d_h}$, not like $d_h$, because its terms mostly cancel. Dividing by $\sqrt{d_h}$ keeps the scores around size 1 whatever the head size.

---

## Key takeaways

- A **vector** is an ordered list of $n$ numbers: an arrow in 2-D, a 1-D NumPy array in code, an embedding in an LLM.
- **Add** and **scale** entry by entry. Adding is "tip to tail"; scaling stretches, shrinks or flips.
- **Length** is Pythagoras, $\lVert\mathbf{a}\rVert = \sqrt{\sum a_i^2}$. Dividing by it gives a **unit vector**.
- The **dot product** $\mathbf{a}\cdot\mathbf{b} = \sum a_ib_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$. Positive: same way. Zero: perpendicular. Negative: opposite.
- **Cosine similarity** divides out both lengths and compares direction only. For unit vectors it equals the dot product. It ranks results in semantic search and RAG.
- In **high dimension**, random vectors are nearly perpendicular (cosine about $1/\sqrt d$), and their dot products grow like $\sqrt d$. That is why embeddings have room for many concepts, and why attention divides by $\sqrt{d_h}$.

## Practice

1. Let $\mathbf{u} = (2, -1)$ and $\mathbf{v} = (1, 3)$. Compute $\mathbf{u} + \mathbf{v}$, $3\mathbf{u}$, $\mathbf{u} - 2\mathbf{v}$ and $\lVert\mathbf{u}\rVert$.
2. Compute $\mathbf{u}\cdot\mathbf{v}$ for the vectors in exercise 1. Is the angle between them smaller or larger than $90^\circ$?
3. Find a nonzero vector perpendicular to $(3, 4)$. Then find a *unit* vector perpendicular to it.
4. Two document embeddings have dot product $12$ and lengths $4$ and $5$. What is their cosine similarity? What is the angle (use $\cos 53^\circ \approx 0.6$)?
5. A search index stores 1,000,000 unit-length embeddings of dimension 768. How many multiplications does it take to score one query against all of them with dot products? Why is it fine to use the dot product instead of the cosine?
6. Write a NumPy function `top_k(query, docs, k)` that takes a query vector and a 2-D array `docs` (one document embedding per row) and returns the row indices of the `k` most cosine-similar documents.

??? success "Solutions"
    1. $\mathbf{u} + \mathbf{v} = (3, 2)$. $3\mathbf{u} = (6, -3)$. $\mathbf{u} - 2\mathbf{v} = (2 - 2,\ -1 - 6) = (0, -7)$. $\lVert\mathbf{u}\rVert = \sqrt{4 + 1} = \sqrt5 = 2.236$.
    2. $\mathbf{u}\cdot\mathbf{v} = 2\cdot1 + (-1)\cdot3 = -1$. Negative, so the angle is larger than $90^\circ$ (it is about $98^\circ$).
    3. $(4, -3)$ works: $(3, 4)\cdot(4, -3) = 12 - 12 = 0$. So does $(-4, 3)$. Its length is 5, so a unit vector is $(0.8, -0.6)$.
    4. $\cos = 12/(4\times5) = 0.6$, so the angle is about $53^\circ$.
    5. Each dot product takes 768 multiplications (and 767 additions), so $768\times1{,}000{,}000 = 768$ million multiplications. That is a single matrix–vector product ([M3](matrices.md)), exactly the kind of work numerical hardware is built for. Because every stored vector has length 1, dividing by the lengths changes nothing (normalize the query once too), so the dot product ranks the documents exactly as the cosine does.
    6. Normalize, take dot products, sort:

        ```python
        import numpy as np

        def top_k(query, docs, k):
            q = query / np.linalg.norm(query)
            D = docs / np.linalg.norm(docs, axis=1, keepdims=True)   # every row to length 1
            scores = D @ q                                          # one cosine per document
            return np.argsort(-scores)[:k]                          # highest first

        docs = np.array([[0.9, 0.2, 0.1], [0.9, 0.9, 0.1], [0.0, 0.2, 0.9]])
        print(top_k(np.array([0.8, 0.7, 0.0]), docs, 2))           # [1 0]
        ```

        `D @ q` multiplies a matrix by a vector, which is the next lesson.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 1 §1.1–1.2](../math/linear-algebra.md#12-the-dot-product-angles-and-similarity) (span, the Cauchy–Schwarz inequality with proof, other norms) · [Ch. 1 §1.12](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal) (the high-dimensional argument in full) · [Ch. 24 §24.3](../frontier/interpretability.md#243-superposition) (how models pack more features than dimensions).
    - **Math in Depth:** [Vectors](../math-in-depth/linear-algebra/vectors.md) (two views of a vector, length, dot product, Cauchy–Schwarz, with MIT lectures).
    - **Book:** Deisenroth, Faisal & Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/), §3.1–3.4 (norms, inner products, angles), free online.
    - **Watch:** the rest of 3Blue1Brown's [*Essence of Linear Algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab), especially Ch. 2 ([linear combinations, span and basis vectors](https://www.youtube.com/watch?v=k7RM-ot2NWY)).
