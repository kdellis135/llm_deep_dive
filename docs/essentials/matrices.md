---
seo_title: "Matrices & Matrix Multiplication for Machine Learning"
description: "Matrix times vector two ways, matrices as transformations, matrix multiplication with the shape rule and FLOP count, transpose, layers, batches, (B, T, C) tensors, and low rank."
level: core
time: "60 min"
---

# M3. Matrices & Matrix Multiplication

!!! abstract "In this lesson"
    **You'll learn**

    - compute a matrix–vector product two ways: rows dotted with the vector, or a mix of columns
    - see a 2×2 matrix as a transformation of the plane, and read its columns as "where the axes land"
    - multiply matrices, predict the result's shape, and count the cost in FLOPs ($2mnk$)
    - write a neural-network layer as $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$, and apply it to a batch of shape `(B, T, C)`
    - explain rank, and why a big low-rank matrix can be stored as two thin ones (the idea behind LoRA)

    **Why it matters:** an LLM is, to a first approximation, a long sequence of matrix multiplications. Almost all of its parameters sit in weight matrices, and almost all of its compute is spent multiplying by them.

!!! prereq "Before you start"
    - [M2. Vectors & the Dot Product](vectors.md): vectors, adding and scaling ([M2.2](vectors.md#m22-adding-and-scaling)), the dot product ([M2.4](vectors.md#m24-the-dot-product)).
    - Basic NumPy. One snippet uses PyTorch; see [Setup](../start/setup.md).

<div class="fig" data-fig="m3-transform"></div>

!!! watch "Watch"
    3Blue1Brown, *Linear transformations and matrices* (Essence of Linear Algebra, Ch. 3, 11 min): the picture at the top of this page, animated. After it, matrices stop being tables of numbers.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/kYB8IZa5AuE" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [Matrix multiplication as composition](https://www.youtube.com/watch?v=XkY2DOUCWMU) (Ch. 4): why multiplying matrices means "do one transformation, then the other" ([M3.4](#m34-matrix-multiplication)).
    - 3Blue1Brown, [Inverse matrices, column space and null space](https://www.youtube.com/watch?v=uQhTuRlWMxw) (Ch. 7): the picture behind rank ([M3.7](#m37-rank-and-low-rank-matrices)).

---

## M3.1 A matrix is a grid of numbers

**A matrix is a rectangle of numbers with $m$ rows and $n$ columns. Its shape is written $m\times n$, rows first.**

$$
\mathbf{W} = \begin{pmatrix} 1 & 0 & 2 \\ -1 & 3 & 1 \end{pmatrix}
\qquad\text{2 rows, 3 columns: } \mathbf{W}\in\R^{2\times 3}.
$$

| Notation | Means | Here |
|---|---|---|
| **bold capital** $\mathbf{W}$ | a matrix | |
| $\mathbf{W}\in\R^{m\times n}$ | $m$ rows, $n$ columns of real numbers | $\R^{2\times3}$ |
| $W_{ij}$ | the entry in row $i$, column $j$ | $W_{13} = 2$, $W_{21} = -1$ |
| `W.shape` in NumPy | the shape as a tuple | `(2, 3)` |
| `W[i, j]` in NumPy | an entry, counting from 0 | `W[0, 2]` is 2 |

You can read the same grid two ways:

- as a **stack of rows**: two row vectors $(1, 0, 2)$ and $(-1, 3, 1)$, each in $\R^3$;
- as a **row of columns**: three column vectors $(1, -1)$, $(0, 3)$ and $(2, 1)$, each in $\R^2$.

Both readings matter in the next section.

### Matrices you will meet

| Matrix | Shape | One row is… |
|---|---|---|
| a data table | examples × features, e.g. $1000\times3$ | one example (a house: area, bedrooms, age) |
| a token embedding table | $V\times d$, GPT-2: $50{,}257\times768$ | one token's embedding vector ([M2.1](vectors.md#m21-a-vector-is-a-list-of-numbers)) |
| a layer's weights | outputs × inputs, GPT-2 MLP: $3072\times768$ | one neuron's weights ([M3.6](#m36-a-neural-network-layer-and-batches)) |

!!! question "Check yourself"
    1. What is the shape of $\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{pmatrix}$? What is its entry in row 3, column 1?
    2. GPT-2's embedding table has shape $50{,}257\times768$. How many numbers is that?

??? success "Answers"
    1. $3\times2$ (3 rows, 2 columns). Row 3, column 1 is 5.
    2. $50{,}257\times768 = 38{,}597{,}376$, almost a third of GPT-2 small's 124 million parameters.

---

## M3.2 Matrix times vector: two views

**$\mathbf{W}\mathbf{x}$ dots every row of $\mathbf{W}$ with $\mathbf{x}$. Equivalently, it mixes the columns of $\mathbf{W}$, using the entries of $\mathbf{x}$ as the amounts.**

The **shape rule**: $\mathbf{x}$ must have as many entries as $\mathbf{W}$ has columns. The result has as many entries as $\mathbf{W}$ has rows.

$$
\underbrace{\mathbf{W}}_{2\times3}\;\underbrace{\mathbf{x}}_{3} \;\to\; \underbrace{\mathbf{W}\mathbf{x}}_{2}
$$

!!! example "Worked example: two ways to compute $\mathbf{W}\mathbf{x}$"
    Take $\mathbf{W}$ from M3.1 and $\mathbf{x} = (2, 1, 1)$.

    **View 1 · Rows.** Entry $i$ of the result is (row $i$ of $\mathbf{W}$) $\cdot\ \mathbf{x}$:

    | Row of $\mathbf{W}$ | Dot product with $\mathbf{x} = (2, 1, 1)$ |
    |---|---|
    | $(1, 0, 2)$ | $1\cdot2 + 0\cdot1 + 2\cdot1 = 4$ |
    | $(-1, 3, 1)$ | $-1\cdot2 + 3\cdot1 + 1\cdot1 = 2$ |

    **View 2 · Columns.** The result is a mix of the columns, $x_1$ of the first, $x_2$ of the second, $x_3$ of the third:

    $$
    2\begin{pmatrix}1\\-1\end{pmatrix} + 1\begin{pmatrix}0\\3\end{pmatrix} + 1\begin{pmatrix}2\\1\end{pmatrix}
    = \begin{pmatrix}2 + 0 + 2\\-2 + 3 + 1\end{pmatrix} = \begin{pmatrix}4\\2\end{pmatrix}.
    $$

    Both give $\mathbf{W}\mathbf{x} = (4, 2)$. They always agree: both compute the same six products $W_{ij}x_j$ and add them, just grouped differently.

In symbols, the row view is

$$
(\mathbf{W}\mathbf{x})_i = \sum_{j=1}^{n} W_{ij}\,x_j ,
$$

where $i$ picks the row (the output entry) and $j$ runs along it.

```python
import numpy as np

W = np.array([[ 1, 0, 2],
              [-1, 3, 1]])     # shape (2, 3): 2 rows, 3 columns
x = np.array([2, 1, 1])        # shape (3,)

print(W.shape, x.shape)                          # (2, 3) (3,)
print(W @ x)                                     # [4 2]   row view: [row 1 · x, row 2 · x]
print(2 * W[:, 0] + 1 * W[:, 1] + 1 * W[:, 2])   # [4 2]   column view: the same answer
```

| View | Good for thinking about… |
|---|---|
| rows dotted with $\mathbf{x}$ | **neurons**: each row is one neuron's weights, and each output is that neuron's score for the input |
| a mix of columns | **geometry**: every output is built from the columns, so the columns are the only directions the output can point in (M3.3 and M3.7) |

!!! question "Check yourself"
    1. Compute $\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}\begin{pmatrix} 1 \\ -1 \end{pmatrix}$ with the row view, then check it with the column view.
    2. $\mathbf{W}$ is $5\times3$. Which vectors $\mathbf{x}$ can it multiply, and what shape is $\mathbf{W}\mathbf{x}$?

??? success "Answers"
    1. Rows: $(1 - 2,\ 3 - 4) = (-1, -1)$. Columns: $1\cdot(1, 3) - 1\cdot(2, 4) = (-1, -1)$ ✓.
    2. Vectors with 3 entries. The result has 5 entries.

---

## M3.3 A matrix transforms space

**A 2×2 matrix moves every point of the plane. Its two columns tell you where the arrows $(1, 0)$ and $(0, 1)$ land, and everything else follows.**

Why the columns? Use the column view on the two basic arrows:

$$
\mathbf{W}\begin{pmatrix}1\\0\end{pmatrix} = 1\cdot(\text{column 1}) + 0\cdot(\text{column 2}) = \text{column 1},
\qquad
\mathbf{W}\begin{pmatrix}0\\1\end{pmatrix} = \text{column 2}.
$$

Any other point $(x_1, x_2)$ is "$x_1$ steps along $(1, 0)$, then $x_2$ steps along $(0, 1)$". After the matrix acts, it becomes "$x_1$ steps along column 1, then $x_2$ steps along column 2". That is the column view again. The figure at the top of the page draws exactly this: the grid lines are the images of the original grid lines.

!!! example "Worked example: a gallery of 2×2 matrices"
    Each matrix sends the point $(2, 1)$ somewhere. Check the first one by hand: $\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} 2 \\ 1 \end{pmatrix} = (0\cdot2 - 1\cdot1,\ 1\cdot2 + 0\cdot1) = (-1, 2)$.

    | Matrix | Columns land at | $(2, 1)$ goes to | What it does |
    |---|---|---|---|
    | $\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ | $(0, 1)$ and $(-1, 0)$ | $(-1, 2)$ | rotates $90^\circ$ counter-clockwise |
    | $\begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$ | $(2, 0)$ and $(0, 1)$ | $(4, 1)$ | stretches horizontally by 2 |
    | $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ | $(1, 0)$ and $(1, 1)$ | $(3, 1)$ | shears: slides each row sideways |
    | $\begin{pmatrix} 1 & 2 \\ 0.5 & 1 \end{pmatrix}$ | $(1, 0.5)$ and $(2, 1)$ | $(4, 2)$ | squashes the whole plane onto one line |

    Pick each one from the figure's presets to see it.

Three things are always true, whatever the matrix:

- the origin stays put ($\mathbf{W}\mathbf{0} = \mathbf{0}$);
- straight lines stay straight;
- parallel, evenly spaced grid lines stay parallel and evenly spaced.

A map with these properties is called **linear**. Matrices are exactly the linear maps: every linear map of vectors can be written as a matrix ([Ch. 1, Thm 1.4](../math/linear-algebra.md#13-matrices-are-linear-maps)).

!!! llm "Where this shows up in LLMs"
    A layer's matrix can rotate, stretch, shear and squash, but it can't *bend*. Stack two matrices and you still get a matrix: a straight-line warp. That's why every layer of a neural network is followed by a bending function such as ReLU ([M1.5](functions.md#m15-squashing-functions-sigmoid-tanh-relu)): without it, a 100-layer network could do no more than one matrix ([§6.2](../nn/mlp.md#62-layers-and-why-we-need-nonlinearity)).

!!! question "Check yourself"
    1. Which matrix sends $(1, 0)$ to $(3, 1)$ and $(0, 1)$ to $(0, 2)$?
    2. Where does $\begin{pmatrix} -1 & 0 \\ 0 & 1 \end{pmatrix}$ send $(2, 1)$? Describe the transformation.

??? success "Answers"
    1. Put the landing spots in as columns: $\begin{pmatrix} 3 & 0 \\ 1 & 2 \end{pmatrix}$.
    2. To $(-2, 1)$. It mirrors the plane across the vertical axis (the "Mirror" preset; watch the F flip).

---

## M3.4 Matrix multiplication

**To multiply two matrices, dot every row of the first with every column of the second. The inner sizes must match, and they disappear.**

!!! definition "Definition M3.1 (Matrix product)"
    For $\mathbf{A}\in\R^{m\times k}$ and $\mathbf{B}\in\R^{k\times n}$, the product $\mathbf{C} = \mathbf{A}\mathbf{B}$ is the $m\times n$ matrix with

    $$
    C_{ij} = (\text{row } i \text{ of } \mathbf{A})\cdot(\text{column } j \text{ of } \mathbf{B}) = \sum_{r=1}^{k} A_{ir}B_{rj} .
    $$

    Here $r$ runs along the shared inner size $k$.

**The shape rule:**

$$
\underbrace{(m\times \boxed{k})}_{\mathbf{A}}\;\underbrace{(\boxed{k}\times n)}_{\mathbf{B}} \;\to\; (m\times n).
$$

<div class="fig" data-fig="m3-matmul"></div>

| $\mathbf{A}$ | $\mathbf{B}$ | $\mathbf{A}\mathbf{B}$ |
|---|---|---|
| $2\times3$ | $3\times4$ | $2\times4$ |
| $2\times3$ | $3\times1$ | $2\times1$: a matrix times a vector (M3.2) is the case $n = 1$ |
| $1\times5$ | $5\times1$ | $1\times1$: a single number, the dot product |
| $2\times3$ | $2\times3$ | not allowed: $3 \neq 2$ |

!!! example "Worked example: order matters"
    $$
    \mathbf{A} = \begin{pmatrix}1&2\\3&4\end{pmatrix},\qquad \mathbf{B} = \begin{pmatrix}0&1\\1&0\end{pmatrix}.
    $$

    | Entry of $\mathbf{AB}$ | Row of $\mathbf{A}$ · column of $\mathbf{B}$ | Value |
    |---|---|---|
    | $(1,1)$ | $(1,2)\cdot(0,1)$ | $2$ |
    | $(1,2)$ | $(1,2)\cdot(1,0)$ | $1$ |
    | $(2,1)$ | $(3,4)\cdot(0,1)$ | $4$ |
    | $(2,2)$ | $(3,4)\cdot(1,0)$ | $3$ |

    So $\mathbf{AB} = \begin{pmatrix}2&1\\4&3\end{pmatrix}$. The other order gives $\mathbf{BA} = \begin{pmatrix}3&4\\1&2\end{pmatrix}$. **In general $\mathbf{AB}\neq\mathbf{BA}$.**

**What a product means.** $(\mathbf{AB})\mathbf{x} = \mathbf{A}(\mathbf{B}\mathbf{x})$: multiplying by $\mathbf{AB}$ is the same as applying $\mathbf{B}$ first, then $\mathbf{A}$. Rotating then shearing is a different move from shearing then rotating, which is why the order matters.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[0, 1], [1, 0]])
print(A @ B)                   # [[2 1] [4 3]]   rows of A dotted with columns of B
print(B @ A)                   # [[3 4] [1 2]]   a different matrix: order matters

X = np.ones((32, 512))
W = np.ones((2048, 512))
print((X @ W.T).shape)         # (32, 2048)      (32, 512) @ (512, 2048)
try:
    X @ W                      # (32, 512) @ (2048, 512): the inner sizes differ
except ValueError as e:
    print(e)                   # matmul: Input operand 1 has a mismatch in its core dimension 0, ...
                               # ... (size 2048 is different from 512)
```

When a shape error appears in real code, write the shapes side by side and check the inner pair. It is the most common bug in deep-learning code.

### What a matrix multiplication costs

!!! key "Key idea"
    Multiplying an $m\times k$ matrix by a $k\times n$ matrix costs about $2mnk$ FLOPs.

Where the count comes from:

1. The result has $m\times n$ entries.
2. Each entry is a dot product of length $k$: $k$ multiplications and about $k$ additions.
3. A **FLOP** is one floating-point operation, a multiply *or* an add. So each entry costs about $2k$ FLOPs, and the whole product $2k\times mn = 2mnk$.

!!! example "Worked example: one layer of GPT-2"
    GPT-2's feed-forward layer multiplies each 768-number token vector by a weight matrix of shape $3072\times768$.

    - **One token:** $m = 3072$, $k = 768$, $n = 1$. FLOPs $= 2\times3072\times768\times1 = 4{,}718{,}592$, about 4.7 million.
    - **A batch of 8 sequences of 1,024 tokens** (8,192 tokens): $2\times3072\times768\times8192 \approx 3.9\times10^{10}$, about 39 billion FLOPs, for one matrix in one of 12 layers.
    - The matrix has $3072\times768 = 2{,}359{,}296$ weights. So the forward pass costs **2 FLOPs per weight per token**: one multiply, one add.

!!! llm "Where this shows up in LLMs"
    "2 FLOPs per parameter per token" is the start of every compute estimate in the field. The backward pass costs about twice the forward pass, which gives the famous **6 FLOPs per parameter per training token** ([§7.6](../nn/backprop.md#76-the-cost-of-training-why-6n-flops-per-token), [§13.4](../transformer/block.md#134-compute-and-memory-of-a-block)). GPUs are, above all, machines for doing matrix multiplications fast.

!!! question "Check yourself"
    1. What is the shape of $\mathbf{A}\mathbf{B}$ for $\mathbf{A}\in\R^{4\times2}$, $\mathbf{B}\in\R^{2\times7}$? About how many FLOPs does it take?
    2. Compute $\begin{pmatrix}1&0\\2&1\end{pmatrix}\begin{pmatrix}3&1\\0&2\end{pmatrix}$.

??? success "Answers"
    1. $4\times7$. About $2\times4\times7\times2 = 112$ FLOPs.
    2. Row 1: $(1,0)\cdot(3,0) = 3$, $(1,0)\cdot(1,2) = 1$. Row 2: $(2,1)\cdot(3,0) = 6$, $(2,1)\cdot(1,2) = 4$. Result $\begin{pmatrix}3&1\\6&4\end{pmatrix}$.

---

## M3.5 The transpose

**The transpose flips a matrix across its diagonal: rows become columns. An $m\times n$ matrix becomes $n\times m$.**

$$
\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}^\top = \begin{pmatrix}1&4\\2&5\\3&6\end{pmatrix}
\qquad (2\times3 \;\to\; 3\times2).
$$

The superscript $\top$ is read "transpose". In symbols, $(\mathbf{A}^\top)_{ij} = A_{ji}$. In NumPy and PyTorch: `A.T`.

**The dot product as a matrix product.** On paper, a vector is a column: an $n\times1$ matrix. Its transpose $\mathbf{a}^\top$ is a row, $1\times n$. Then

$$
\underbrace{\mathbf{a}^\top}_{1\times n}\;\underbrace{\mathbf{b}}_{n\times1} = \underbrace{a_1b_1 + \dots + a_nb_n}_{1\times1} = \mathbf{a}\cdot\mathbf{b}.
$$

That is why the rest of the site writes dot products as $\mathbf{q}^\top\mathbf{k}$.

**The order reverses.** The transpose of a product is the product of the transposes, in the opposite order:

$$
(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top .
$$

Check with shapes: $\mathbf{AB}$ is $m\times n$, so its transpose is $n\times m$; and $\mathbf{B}^\top\mathbf{A}^\top$ is $(n\times k)(k\times m) \to n\times m$ ✓. The other order, $\mathbf{A}^\top\mathbf{B}^\top$, wouldn't even fit together. (Think of socks and shoes: you take them off in the reverse order.)

!!! question "Check yourself"
    1. $\mathbf{W}$ has shape $3072\times768$. What shape is $\mathbf{W}^\top$?
    2. For column vectors $\mathbf{a}, \mathbf{b}\in\R^3$, what are the shapes of $\mathbf{a}^\top\mathbf{b}$ and of $\mathbf{a}\mathbf{b}^\top$?

??? success "Answers"
    1. $768\times3072$.
    2. $\mathbf{a}^\top\mathbf{b}$ is $(1\times3)(3\times1) = 1\times1$: a number, the dot product. $\mathbf{a}\mathbf{b}^\top$ is $(3\times1)(1\times3) = 3\times3$: a whole matrix, called the **outer product** (M3.7).

---

## M3.6 A neural-network layer, and batches

**A layer multiplies its input vector by a weight matrix and adds a bias vector: $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$.**

$$
\underbrace{\mathbf{y}}_{d_\text{out}} = \underbrace{\mathbf{W}}_{d_\text{out}\times d_\text{in}}\;\underbrace{\mathbf{x}}_{d_\text{in}} + \underbrace{\mathbf{b}}_{d_\text{out}}
$$

- $\mathbf{x}$ is the input, with $d_\text{in}$ numbers.
- Each **row** of $\mathbf{W}$ holds one output neuron's weights. Output $i$ is (row $i$)$\,\cdot\,\mathbf{x} + b_i$: a weighted sum plus a bias, the line $wx + b$ of [M1.2](functions.md#m12-lines-y-wx-b) with many inputs at once.
- $\mathbf{b}$ is the **bias** vector, one number per output.
- The layer has $d_\text{out}\times d_\text{in} + d_\text{out}$ parameters.

!!! example "Worked example: a layer with 3 inputs and 2 outputs"
    $$
    \mathbf{W} = \begin{pmatrix} 0.5 & -1 & 2 \\ 1 & 0 & -0.5 \end{pmatrix},\qquad
    \mathbf{b} = \begin{pmatrix} 0.1 \\ -0.2 \end{pmatrix},\qquad
    \mathbf{x} = \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix}.
    $$

    **Step 1 · Rows dotted with $\mathbf{x}$:** $0.5\cdot2 - 1\cdot1 + 2\cdot3 = 6$ and $1\cdot2 + 0\cdot1 - 0.5\cdot3 = 0.5$.

    **Step 2 · Add the bias:** $\mathbf{y} = (6 + 0.1,\ 0.5 - 0.2) = (6.1,\ 0.3)$.

    The layer has $2\times3 + 2 = 8$ parameters.

### A batch: many inputs at once

Models never process one input at a time. They stack a **batch** of $B$ inputs as the rows of a matrix $\mathbf{X}$, of shape $B\times d_\text{in}$, and compute every output in one matrix multiplication:

$$
\underbrace{\mathbf{Y}}_{B\times d_\text{out}} = \underbrace{\mathbf{X}}_{B\times d_\text{in}}\;\underbrace{\mathbf{W}^\top}_{d_\text{in}\times d_\text{out}} + \mathbf{b} .
$$

Row $t$ of $\mathbf{Y}$ is exactly $\mathbf{W}\mathbf{x}_t + \mathbf{b}$ for input $t$. The transpose is there because the inputs are now rows instead of columns. "$+\,\mathbf{b}$" adds the same bias to every row; NumPy and PyTorch do that automatically (it's called **broadcasting**).

Switch the matrix figure in [M3.4](#m34-matrix-multiplication) to "A layer on a batch" to watch it: each output row is one token, each output column one neuron.

```python
import numpy as np

W = np.array([[0.5, -1.0,  2.0],
              [1.0,  0.0, -0.5]])  # (d_out, d_in) = (2, 3)
b = np.array([0.1, -0.2])          # (d_out,)

x = np.array([2.0, 1.0, 3.0])      # one input, (d_in,)
print(W @ x + b)                   # [6.1 0.3]                one output, (d_out,)

X = np.array([[2.0, 1.0, 3.0],     # a batch: one input per row, (B, d_in) = (3, 3)
              [0.0, 1.0, 0.0],
              [1.0, 1.0, 1.0]])
print(X @ W.T + b)                 # [[ 6.1  0.3]  [-0.9 -0.2]  [ 1.6  0.3]]
                                   # (3, 3) @ (3, 2) -> (3, 2); b is added to every row
```

### The (B, T, C) convention

Language models add one more axis. A batch holds $B$ sequences, each of $T$ tokens, each token a vector of $C$ numbers. In code that is one 3-D array (a **tensor**) of shape `(B, T, C)`.

| Letter | Stands for | GPT-2 small |
|---|---|---|
| `B` | batch: how many sequences at once | e.g. 8 |
| `T` | time: positions in each sequence | up to 1,024 |
| `C` | channels: numbers per token (the model width $d$) | 768 |

A linear layer acts on the **last axis only**: every one of the $B\times T$ token vectors goes through the same $\mathbf{W}$ and $\mathbf{b}$.

```python
import torch, torch.nn as nn

layer = nn.Linear(768, 3072)       # d_in = 768, d_out = 3072 (GPT-2's MLP up-projection)
print(layer.weight.shape)          # torch.Size([3072, 768])   stored as (d_out, d_in)
print(layer.bias.shape)            # torch.Size([3072])

x = torch.randn(8, 1024, 768)      # (B, T, C): 8 sequences, 1,024 tokens each, 768 numbers per token
y = layer(x)
print(y.shape)                     # torch.Size([8, 1024, 3072])   last axis 768 -> 3072; B and T untouched

by_hand = x @ layer.weight.T + layer.bias
print(torch.allclose(y, by_hand, atol=1e-5))   # True
```

!!! warning "Two ways to write the same layer"
    PyTorch stores $\mathbf{W}$ as `(d_out, d_in)` and computes `x @ W.T + b`. The Transformer chapters follow the original paper and write $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$, with $\mathbf{W}_Q$ of shape $d_\text{in}\times d_\text{out}$: the same layer, with the matrix stored already transposed. When shapes look backwards, this is usually why ([Notation](../start/notation.md)).

!!! llm "Where this shows up in LLMs"
    - A **neuron**, a **layer** and a **multilayer perceptron** are exactly this, with a bending function after each layer ([§6.1–6.4](../nn/mlp.md#64-the-multilayer-perceptron)).
    - A whole GPT forward pass is a sequence of `(B, T, C)` tensors going through matrix multiplications ([§14.1](../transformer/gpt.md#141-the-forward-pass-tensor-by-tensor)).
    - Attention multiplies a `(T, d_h)` matrix of queries by the transpose of a `(T, d_h)` matrix of keys, giving a `(T, T)` table of dot products: every token scored against every token ([§12.2](../transformer/attention.md#122-scaled-dot-product-attention)).

!!! question "Check yourself"
    1. A layer maps 512 numbers to 2,048. What are the shapes of $\mathbf{W}$ and $\mathbf{b}$, and how many parameters does it have?
    2. You apply it to a tensor of shape `(4, 100, 512)`. What shape comes out?

??? success "Answers"
    1. $\mathbf{W}$ is $2048\times512$ and $\mathbf{b}$ has 2,048 entries: $2048\times512 + 2048 = 1{,}050{,}624$ parameters.
    2. `(4, 100, 2048)`: the last axis changes, the batch and sequence axes don't.

---

## M3.7 Rank and low-rank matrices

**The rank of a matrix is the number of genuinely different directions its outputs can point in. A big matrix with low rank can be stored as the product of two thin ones.**

Look at the "Squash onto a line" preset in the figure at the top: $\mathbf{W} = \begin{pmatrix} 1 & 2 \\ 0.5 & 1 \end{pmatrix}$. Its second column, $(2, 1)$, is just twice the first, $(1, 0.5)$. Every output is a mix of the columns ([M3.2](#m32-matrix-times-vector-two-views)), and here both columns point the same way, so every output lands on one line. The matrix is $2\times2$, but its outputs only use **one** direction. Its rank is 1.

!!! definition "Definition M3.2 (Rank, informally)"
    The **rank** of $\mathbf{W}$ is the number of independent columns: columns that cannot be built as a mix of the other columns. It is also the number of independent directions in which $\mathbf{W}\mathbf{x}$ can point.

    An $m\times n$ matrix has rank at most $\min(m, n)$.

| Matrix | Columns | Rank |
|---|---|---|
| $\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ | two different directions | 2 |
| $\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$ | $(2, 4) = 2\cdot(1, 2)$ | 1 |
| $\begin{pmatrix} 4 & 5 \\ 8 & 10 \\ 12 & 15 \end{pmatrix}$ | both are multiples of $(1, 2, 3)$ | 1 |

### Rank 1: an outer product

The last matrix is a column times a row, the **outer product** of M3.5:

$$
\begin{pmatrix}1\\2\\3\end{pmatrix}\begin{pmatrix}4&5\end{pmatrix} = \begin{pmatrix}4&5\\8&10\\12&15\end{pmatrix}.
$$

Its six entries are fully described by five numbers ($3 + 2$). Every rank-1 matrix looks like this, and every row is a multiple of the same row.

### Low-rank factorization

Multiply a tall thin matrix $\mathbf{B}$ ($d\times r$) by a short wide one $\mathbf{A}$ ($r\times k$). The product is big, $d\times k$, but every output passes through a "narrow middle" of size $r$, so its rank is at most $r$.

<div class="fig" data-fig="m3-lowrank"></div>

$$
\underbrace{\mathbf{W}}_{d\times k} = \underbrace{\mathbf{B}}_{d\times r}\;\underbrace{\mathbf{A}}_{r\times k}
\qquad\text{stores } r(d + k) \text{ numbers instead of } d\times k .
$$

!!! example "Worked example: the savings at LLM scale"
    A $4096\times4096$ weight matrix (one of many in a 7B-parameter model), with $r = 16$:

    | | Numbers stored |
    |---|---|
    | full matrix | $4096\times4096 = 16{,}777{,}216$ |
    | $\mathbf{B}$ and $\mathbf{A}$ | $16\times(4096 + 4096) = 131{,}072$ |
    | ratio | $0.78\%$ |

    It is also cheaper to *use*. Never build $\mathbf{W}$: compute $\mathbf{B}(\mathbf{A}\mathbf{x})$, small step by small step. By the $2mnk$ rule that costs $2\times16\times4096 + 2\times4096\times16 = 262{,}144$ FLOPs per token, against $2\times4096\times4096 = 33{,}554{,}432$ for the full matrix: 128 times less.

```python
import numpy as np

u = np.array([1, 2, 3])
v = np.array([4, 5])
M = np.outer(u, v)             # u (as a column) times v (as a row): shape (3, 2)
print(M)                       # [[ 4  5] [ 8 10] [12 15]]
print(np.linalg.matrix_rank(M))   # 1

d, r = 4096, 16
print(d * d, r * (d + d), r * (d + d) / (d * d))   # 16777216 131072 0.0078125
```

!!! llm "Where this shows up in LLMs"
    **LoRA** fine-tunes a big model without touching its weights. For a frozen weight matrix $\mathbf{W}_0$, it learns only a low-rank change, $\mathbf{W} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$, with a small rank such as 8 or 16 ([§23.4](../frontier/fine-tuning.md#234-lora); [Hu et al., 2021](https://arxiv.org/abs/2106.09685)). Fewer than 1% of the parameters are trained, which is why you can fine-tune a 7B model on a single GPU.

!!! question "Check yourself"
    1. What is the rank of $\begin{pmatrix} 1 & 3 \\ 2 & 6 \end{pmatrix}$? Of $\begin{pmatrix} 1 & 3 \\ 2 & 5 \end{pmatrix}$?
    2. A $1000\times500$ matrix is stored as rank-10 factors. How many numbers does that take, and what fraction of the full matrix is it?

??? success "Answers"
    1. The first has rank 1: $(3, 6) = 3\cdot(1, 2)$. The second has rank 2: $(3, 5)$ is not a multiple of $(1, 2)$.
    2. $10\times(1000 + 500) = 15{,}000$ numbers, against $500{,}000$: 3%.

---

## Key takeaways

- A **matrix** $\mathbf{W}\in\R^{m\times n}$ has $m$ rows and $n$ columns; read it as a stack of rows or a row of columns.
- $\mathbf{W}\mathbf{x}$ = **every row dotted with $\mathbf{x}$** = **a mix of the columns**, weighted by the entries of $\mathbf{x}$. Shapes: $(m\times n)(n) \to (m)$.
- A 2×2 matrix **transforms the plane**: its columns are where $(1, 0)$ and $(0, 1)$ land. It can rotate, stretch, shear, mirror or squash, but never bend.
- **Matrix multiplication** dots rows with columns. Shape rule $(m\times k)(k\times n)\to(m\times n)$; cost about $2mnk$ FLOPs; order matters ($\mathbf{AB}\neq\mathbf{BA}$).
- The **transpose** swaps rows and columns; $\mathbf{a}^\top\mathbf{b}$ is the dot product; $(\mathbf{AB})^\top = \mathbf{B}^\top\mathbf{A}^\top$.
- A **layer** is $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$; a **batch** is $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top + \mathbf{b}$; LLM activations have shape `(B, T, C)` and layers act on the last axis.
- **Rank** counts independent directions. A rank-$r$ matrix $\mathbf{BA}$ needs $r(d + k)$ numbers instead of $dk$, which is the idea behind **LoRA**.

## Practice

1. Compute $\begin{pmatrix} 2 & -1 & 0 \\ 1 & 1 & 3 \end{pmatrix}\begin{pmatrix} 1 \\ 4 \\ -1 \end{pmatrix}$ with the row view, then check it with the column view.
2. Find the $2\times2$ matrix that sends $(1, 0)$ to $(0, -1)$ and $(0, 1)$ to $(1, 0)$. What does it do to $(2, 1)$? Describe the transformation.
3. For each pair, give the shape of the product or say why it is not defined: (a) $(3\times5)(5\times2)$, (b) $(5\times2)(3\times5)$, (c) $(3\times5)^\top(3\times4)$.
4. $\mathbf{X}\in\R^{32\times512}$ and $\mathbf{W}\in\R^{2048\times512}$. What is the shape of $\mathbf{X}\mathbf{W}^\top$? How many multiply-adds does it take, and how many FLOPs?
5. A GPT-2 block contains a layer $768\to3072$ and a layer $3072\to768$, both with biases. Count their parameters. How many FLOPs do the two matrix multiplications cost for one token?
6. A $4096\times11008$ weight matrix gets a LoRA update of rank 8. How many trainable numbers is that? What fraction of the matrix?

??? success "Solutions"
    1. Rows: $2\cdot1 - 1\cdot4 + 0\cdot(-1) = -2$ and $1\cdot1 + 1\cdot4 + 3\cdot(-1) = 2$, so the result is $(-2, 2)$. Columns: $1\cdot(2, 1) + 4\cdot(-1, 1) - 1\cdot(0, 3) = (2 - 4 - 0,\ 1 + 4 - 3) = (-2, 2)$ ✓.
    2. The landing spots are the columns: $\begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$. It sends $(2, 1)$ to $(0\cdot2 + 1\cdot1,\ -1\cdot2 + 0\cdot1) = (1, -2)$. It rotates the plane $90^\circ$ clockwise.
    3. (a) $3\times2$. (b) Not defined: the inner sizes are 2 and 3. (c) $(3\times5)^\top$ is $5\times3$, so the product is $(5\times3)(3\times4) = 5\times4$.
    4. $\mathbf{W}^\top$ is $512\times2048$, so $\mathbf{X}\mathbf{W}^\top$ is $32\times2048$. Each of its $32\times2048 = 65{,}536$ entries is a length-512 dot product: $65{,}536\times512 = 33{,}554{,}432$ multiply-adds, which is $2mnk = 67{,}108{,}864$ FLOPs.
    5. $768\times3072 + 3072 = 2{,}362{,}368$ and $3072\times768 + 768 = 2{,}360{,}064$, so $4{,}722{,}432$ in total. FLOPs per token: $2\times768\times3072 = 4{,}718{,}592$ each, about 9.4 million for the two. (These match the `mlp.c_fc` and `mlp.c_proj` rows of [§13.3](../transformer/block.md#133-counting-every-parameter-of-gpt-2-small).)
    6. $8\times(4096 + 11008) = 120{,}832$ trainable numbers, against $4096\times11008 = 45{,}088{,}768$: about $0.27\%$.

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 1 §1.3–1.5](../math/linear-algebra.md#14-matrix-multiplication-is-composition) (linear maps, composition with proof, transpose rules, rank–nullity) · [Ch. 1 §1.9](../math/linear-algebra.md#19-the-singular-value-decomposition-svd) (the SVD: the best low-rank approximation of any matrix) · [Ch. 1 §1.11](../math/linear-algebra.md#111-tensors-batching-broadcasting-and-einsum) (tensors, broadcasting and `einsum`).
    - **Math in Depth:** [Matrices](../math-in-depth/linear-algebra/matrices.md) (a gallery of 2×2 transformations, four ways to see a product, with MIT lectures).
    - **Lectures:** Gilbert Strang, [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), the classic course; lecture 3 covers matrix multiplication four ways.
    - **Book:** Deisenroth, Faisal & Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/), §2.2 (matrices), §2.6 (rank) and §2.7 (linear mappings), free online.
