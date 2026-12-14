---
seo_title: "k-NN, Decision Trees, Random Forests & Gradient Boosting Explained"
description: "k-nearest neighbours, decision trees split by Gini and entropy, random forests (bagging), gradient boosting (fitting residuals), and when they beat neural nets on tables."
level: core
time: "60 min"
---

# ML6. The Classic Toolbox: k-NN, Trees & Ensembles

!!! abstract "In this lesson"
    **You'll learn**

    - classify a point by its $k$ nearest neighbours, and explain how $k$ trades memorizing against blurring
    - grow a decision tree by hand, choosing each split with Gini impurity or entropy
    - explain why averaging many trees (a **random forest**) beats any single tree
    - build **gradient boosting** from scratch: each new small tree fits what is still wrong
    - decide when to reach for these models instead of a neural network (hint: spreadsheets)

    **Why it matters:** these are the models that still win on tabular data, and you should try them before a neural net. Two of their ideas come back in LLMs: nearest-neighbour search powers retrieval (RAG), and "combine many imperfect answers" powers majority voting over sampled answers.

!!! prereq "Before you start"
    - [ML3. Classification & Logistic Regression](classification.md): classes, predicted probabilities, accuracy.
    - [ML4. Overfitting, Regularization & Validation](generalization.md): training vs test error, and why a model that memorizes its training data does badly on new data.
    - [M8. Surprise, Entropy, Cross-Entropy & KL](../essentials/information.md): entropy, used in [ML6.2](#ml62-decision-trees-twenty-questions). The distance between two points is the length of their difference vector ([M2](../essentials/vectors.md)).

<div class="fig" data-fig="ml6-knn"></div>

The simplest possible classifier, in one picture: colour each spot of the plane like the training points nearest to it. Slide $k$ and watch the same trade-off you met in [ML4](generalization.md): $k = 1$ is perfect on the training data and worse on new data; a huge $k$ washes everything out.

!!! watch "Watch"
    StatQuest (Josh Starmer), *Decision and Classification Trees, Clearly Explained!!!*: how a tree is grown from data, with Gini impurity computed by hand.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/_L39rN6gz7Y" allowfullscreen loading="lazy"></iframe></div>

    More from StatQuest:

    - [K-nearest neighbors, Clearly Explained](https://www.youtube.com/watch?v=HVXime0nQeI): [ML6.1](#ml61-k-nearest-neighbours) in five minutes.
    - [Random Forests Part 1](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ): bootstrapping and bagging, [ML6.3](#ml63-random-forests-many-trees-averaged).
    - [Gradient Boost Part 1: Regression Main Ideas](https://www.youtube.com/watch?v=3CC4N4z3GJc): residual fitting, step by step, [ML6.4](#ml64-gradient-boosting-fix-what-is-still-wrong).

---

## ML6.1 k-nearest neighbours

**To classify a new point, find the $k$ training points closest to it and let them vote.**

There is no training step at all: the model *is* the training data. All the work happens at prediction time.

!!! example "Worked example: k-NN by hand"
    Five training points: A $(1, 1.5)$ and B $(2, 1)$ are **blue**; C $(4, 3)$, D $(5, 4)$ and E $(3, 2.5)$ are **orange**. Classify the new point $q = (2.5, 2)$.

    **Step 1 · Distances.** The straight-line (Euclidean) distance. For E: $\sqrt{(3 - 2.5)^2 + (2.5 - 2)^2} = \sqrt{0.25 + 0.25} = 0.707$.

    | Point | E | B | A | C | D |
    |---|---|---|---|---|---|
    | distance to $q$ | 0.707 | 1.118 | 1.581 | 1.803 | 3.202 |
    | colour | orange | blue | blue | orange | orange |

    **Step 2 · Vote among the $k$ nearest.**

    - $k = 1$: E alone → **orange**.
    - $k = 3$: E, B, A → 1 orange, 2 blue → **blue**.
    - $k = 5$: all five → 3 orange, 2 blue → **orange**.

    The answer depends on $k$. That is the model's one knob.

The same thing in NumPy:

```python
import numpy as np

X = np.array([[1, 1.5], [2, 1], [4, 3], [5, 4], [3, 2.5]])   # training points A–E
y = np.array([0, 0, 1, 1, 1])                                  # 0 = blue, 1 = orange
q = np.array([2.5, 2])                                         # the new point

d = np.sqrt(((X - q)**2).sum(axis=1))      # distance from q to every training point
order = np.argsort(d)                      # indices, nearest first
print(d.round(3))                          # [1.581 1.118 1.803 3.202 0.707]
for k in [1, 3, 5]:
    votes = y[order[:k]]                   # labels of the k nearest
    print(k, votes, "orange" if votes.mean() > 0.5 else "blue")
# 1 [1] orange
# 3 [1 0 0] blue
# 5 [1 0 0 1 1] orange
```

For **regression**, average the neighbours' values instead of voting. For a **probability**, report the fraction of votes: 2 of 3 neighbours orange gives 0.67.

### Choosing k

In the figure at the top, $k$ controls how wiggly the boundary is:

| $k$ | Boundary | Training accuracy | On new data |
|---|---|---|---|
| 1 | an island around every point | 100% (each point is its own nearest neighbour) | overfits: 80.7% here |
| moderate (here 15) | smooth, follows the real structure | lower | best: 84.5% here |
| very large | almost one colour everywhere | low | underfits |

Choose $k$ the way [ML4](generalization.md) chooses any knob: try several and keep the one with the best **validation** accuracy.

### Scale your features first

Distances add up differences in every feature, so a feature measured in big numbers drowns the others.

!!! example "Worked example: age vs income"
    Three people as (age, income): P1 $(30, \$50{,}000)$, P2 $(60, \$51{,}000)$, P3 $(31, \$60{,}000)$.

    - Raw distances: P1 to P2 $= \sqrt{30^2 + 1000^2} = 1{,}000$; P1 to P3 $= \sqrt{1^2 + 10{,}000^2} = 10{,}000$. So P2 is "nearest", even though P2 is twice P1's age. The \$1,000 income gap counts more than 30 years.
    - Divide age by 10 years and income by \$10,000 (roughly each feature's spread): P1 to P2 $= \sqrt{3^2 + 0.1^2} = 3.00$; P1 to P3 $= \sqrt{0.1^2 + 1^2} = 1.00$. Now P3 is nearest, which matches common sense.

    **Standardizing** (subtract each feature's mean, divide by its standard deviation) is the usual fix. In scikit-learn: `StandardScaler`.

### Weak spots

- **Slow predictions:** every query compares against every training point. Fine for thousands of points, a problem for billions, which is why vector databases use *approximate* nearest-neighbour indexes ([§26.4](../applied/rag.md#264-dense-retrieval-and-vector-indexes)).
- **Many features:** in high dimensions, all points end up at nearly the same distance from each other, and "nearest" stops meaning much. For 1,000 random points in a unit cube, the nearest point is about 1% as far away as the farthest in 2 dimensions, but about 90% as far in 1,000 dimensions. This is the **curse of dimensionality** ([§1.12](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal) explains the geometry).

!!! llm "Where this shows up in LLMs"
    - **Retrieval-augmented generation** is nearest-neighbour search: embed the question, find the $k$ stored passages whose embeddings are closest, and hand them to the LLM ([§26.4](../applied/rag.md#264-dense-retrieval-and-vector-indexes)). It works because embedding models are trained so that "close" means "related" ([ML7](unsupervised.md)).
    - **kNN-LM** ([Khandelwal et al., 2020](https://arxiv.org/abs/1911.00172)) mixes a language model's next-token probabilities with a k-NN vote over a datastore of stored contexts, and improves perplexity without retraining.

!!! question "Check yourself"
    1. What is the training accuracy of 1-NN (assuming no two identical points with different labels), and why?
    2. One feature is in metres, another in millimetres. What goes wrong, and what's the fix?

??? success "Answers"
    1. 100%: each training point's nearest neighbour is itself, so it always gets its own label. That says nothing about new data.
    2. The millimetre feature has numbers 1,000 times larger, so it dominates the distance. Standardize every feature first.

---

## ML6.2 Decision trees: twenty questions

**A decision tree asks a sequence of yes/no questions about the features, each one chosen to separate the classes as cleanly as possible. The answers lead to a leaf, which gives the prediction.**

Like the game "twenty questions". A tree for loan approval might ask "income > \$40k?", then "has defaulted before?". Each question compares **one feature** with **one threshold**, so the tree cuts the plane into boxes with axis-aligned walls:

<div class="fig" data-fig="ml6-tree"></div>

Each leaf predicts the **majority class** of the training points that land in it (for regression: their **average** value). Raise the depth: every extra level splits each box in two.

| Depth | Leaves | Training accuracy | Test accuracy | |
|---|---|---|---|---|
| 2 | 4 | 63.7% | 65.9% | underfits |
| 5 | 17 | 88.1% | 80.3% | the best here |
| 8 | 29 | 98.1% | 78.9% | small boxes around single points: overfits, like 1-NN |

On this data of round blobs, even the best tree (80%) trails k-NN (84.5%): staircase walls fit curved boundaries poorly.

### Choosing a split: impurity

A good question leaves each side **pure** (mostly one class). Two standard ways to score impurity, for a node whose points are a fraction $p_k$ of class $k$:

$$
\text{Gini} = 1 - \sum_k p_k^2 , \qquad \text{Entropy} = -\sum_k p_k \log_2 p_k .
$$

| Class mix | Gini | Entropy (bits) |
|---|---|---|
| 100% / 0% (pure) | 0 | 0 |
| 80% / 20% | $1 - 0.64 - 0.04 = 0.32$ | 0.722 |
| 50% / 50% (worst) | $1 - 0.25 - 0.25 = 0.5$ | 1 |

**Entropy** is the average surprise of [M8](../essentials/information.md): a 50/50 node is one full bit of uncertainty, a pure node zero. **Gini** is the chance that two points drawn at random from the node (with replacement) have different classes. The two almost always pick the same split; Gini is a little cheaper to compute.

!!! example "Worked example: which question first?"
    10 emails: 5 spam, 5 not spam. Parent Gini $= 0.5$, entropy $= 1$ bit. Two candidate questions:

    **"Contains the word *free*?"** Yes: 5 emails (4 spam, 1 not). No: 5 emails (1 spam, 4 not).

    - Each side is 80/20, so Gini $0.32$ on each side.
    - Weighted by size: $\tfrac{5}{10}\times0.32 + \tfrac{5}{10}\times0.32 = 0.32$.
    - Impurity drop: $0.5 - 0.32 = 0.18$. In entropy terms: $1 - 0.722 = 0.278$ bits, the **information gain**.

    **"Contains a link?"** Yes: 6 emails (3 spam, 3 not). No: 4 emails (2 spam, 2 not).

    - Both sides are still 50/50: weighted Gini $= 0.6\times0.5 + 0.4\times0.5 = 0.5$. Drop: **0**. Useless.

    The tree asks about *free* first, then repeats the same search inside each side.

The algorithm (called **CART**) is **greedy**:

1. For every feature and every threshold between neighbouring values, compute the weighted impurity of the two sides.
2. Keep the split with the biggest drop.
3. Recurse into each side. Stop when a node is pure, too small, or the maximum depth is reached.

For regression trees, the impurity is the squared error around each side's average.

### Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| easy to read and explain ("rejected because income < \$40k and …") | **unstable**: change a few training points and the tree can change completely |
| no feature scaling needed: only the order of values matters | overfits easily; must limit depth or leaf size |
| handles numbers and categories, and ignores useless features | boxy, axis-aligned boundaries; a diagonal boundary needs many steps |

The instability is the key weakness, and the next two sections turn it into a strength.

!!! question "Check yourself"
    1. A node has 9 points of class A and 1 of class B. What is its Gini impurity?
    2. Why doesn't a decision tree care whether income is in dollars or thousands of dollars?

??? success "Answers"
    1. $1 - 0.9^2 - 0.1^2 = 1 - 0.81 - 0.01 = 0.18$.
    2. Each split only asks "is this value above a threshold?". Rescaling a feature moves the threshold but keeps the same points on each side.

---

## ML6.3 Random forests: many trees, averaged

**Train many deep trees, each on a slightly different random version of the data, and average their predictions. Each tree overfits in its own way; the errors partly cancel.**

This is **bagging** (short for *bootstrap aggregating*):

1. **Bootstrap.** Draw $n$ training points *with replacement* from the $n$ you have. Some points appear twice, about a third not at all.
2. Grow a deep tree on that sample.
3. Repeat $B$ times (typically a few hundred), then **average** the trees' predictions (for classification: take a majority vote, or average their probabilities).

<div class="fig" data-fig="ml6-forest"></div>

Each grey staircase is one tree: wiggly, chasing the noise. Their average (orange) is much closer to the true curve. In the default view one tree has test error 0.252; the average of 30 trees has 0.155 (the noise alone sets a floor of 0.09).

### Why averaging helps, and why it isn't enough

Say each tree's prediction has variance $\sigma^2$ ([M7](../essentials/statistics.md)), and every pair of trees has **correlation** $\rho$ (rho): a number from −1 to 1 saying how much two trees' errors move together, with 0 for independent trees and 1 for identical ones. Then the average of $B$ trees has variance ([Hastie et al., ESL §15.2](https://hastie.su.domains/ElemStatLearn/))

$$
\rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2 .
$$

With $\sigma^2 = 1$:

| Correlation $\rho$ | $B = 1$ | $B = 10$ | $B = 100$ |
|---|---|---|---|
| 0 (independent) | 1 | 0.10 | 0.01 |
| 0.3 | 1 | 0.37 | 0.31 |
| 0.9 | 1 | 0.91 | 0.90 |

More trees shrink the second term, but the first term $\rho\sigma^2$ never goes away. Trees grown on bootstrap samples of the same data are strongly correlated: they all split on the same strong feature first. So a **random forest** ([Breiman, 2001](https://doi.org/10.1023/A:1010933404324)) adds a second source of randomness:

- At **each split**, the tree may only choose among a **random subset of the features** (commonly $\sqrt{p}$ of the $p$ features for classification).

This lowers $\rho$, and the average gets better even though each single tree gets a little worse.

Two free bonuses:

- **Out-of-bag error.** Each point was left out of about a third of the bootstraps. Predict it with only those trees and you get a validation score without holding out any data.
- **Feature importance.** Add up how much each feature reduced impurity across all splits of all trees: a rough ranking of which features matter.

!!! llm "Where this shows up in LLMs"
    **Self-consistency** is bagging for LLM answers: sample several reasoning chains and take a majority vote on the final answer ([§18.8](../inference/decoding.md#188-spending-more-samples-best-of-n-and-self-consistency)). It helps for the same reason a forest does: the samples make partly independent mistakes, and the vote cancels some of them.

!!! question "Check yourself"
    1. Why grow each tree of a forest deep, when a single deep tree overfits?
    2. What happens to a random forest's error as you add more and more trees: does it keep falling, or level off?

??? success "Answers"
    1. Deep trees have low bias but high variance. Averaging removes much of the variance and keeps the low bias.
    2. It levels off at the $\rho\sigma^2$ floor (plus the bias). More trees never hurt accuracy; they just stop helping, and cost time.

---

## ML6.4 Gradient boosting: fix what is still wrong

**Start with a crude prediction. Fit a small tree to the errors that remain, add a fraction of it, and repeat. Hundreds of small corrections add up to a very accurate model.**

A forest builds independent trees in parallel and averages them. **Boosting** builds trees **one after another**, each one trained to fix the mistakes of the sum so far.

!!! example "Worked example: three rounds of boosting by hand"
    Data: $x = (1, 2, 3, 4)$, $y = (1, 2, 6, 7)$. Each round fits a **stump** (a tree with one question) and adds it with **learning rate** $\eta = 0.5$.

    | Round | Prediction for $x = 1, 2, 3, 4$ | Residuals $y - \hat y$ | Stump fitted to the residuals | MSE |
    |---|---|---|---|---|
    | 0 | 4, 4, 4, 4 (the mean of $y$) | −3, −2, 2, 3 | $x < 2.5$: −2.5, else +2.5 | 6.50 |
    | 1 | 2.75, 2.75, 5.25, 5.25 | −1.75, −0.75, 0.75, 1.75 | $x < 2.5$: −1.25, else +1.25 | 1.81 |
    | 2 | 2.125, 2.125, 5.875, 5.875 | −1.125, −0.125, 0.125, 1.125 | $x < 1.5$: −1.125, else +0.375 | 0.64 |
    | 3 | 1.5625, 2.3125, 6.0625, 6.0625 | −0.5625, −0.3125, −0.0625, 0.9375 | | 0.32 |

    Each row: new prediction = old prediction + $0.5\times$ the stump. For $x = 1$ in round 1: $4 + 0.5\times(-2.5) = 2.75$. The **residuals** (what is still wrong) shrink every round.

<div class="fig" data-fig="ml6-boosting"></div>

The bottom panel shows the current residuals and, in purple, the stump the next round will add. Step through the rounds: the orange model bends towards the true curve. Then set the learning rate to 1 and push the rounds to 300: the training error keeps falling while the test error creeps back up. Boosting **overfits if you run it too long**, so the number of rounds is chosen on validation data (**early stopping**).

The whole algorithm, from scratch:

```python
import numpy as np
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 80))
y = np.sin(x) + rng.normal(0, 0.3, 80)          # toy data: a sine wave plus noise

def fit_stump(x, r):
    """The best single split of x: returns (threshold, left value, right value)."""
    best = None
    for t in (x[1:] + x[:-1]) / 2:              # candidate thresholds between points
        L, R = r[x < t], r[x >= t]
        sse = ((L - L.mean())**2).sum() + ((R - R.mean())**2).sum()
        if best is None or sse < best[0]:
            best = (sse, t, L.mean(), R.mean())
    return best[1:]

eta = 0.3                                       # learning rate (shrinkage)
pred = np.full_like(y, y.mean())                # round 0: predict the mean
print(f"round   0  train MSE {np.mean((y - pred)**2):.3f}")
for m in range(1, 101):
    t, a, b = fit_stump(x, y - pred)            # fit a stump to the residuals
    pred += eta * np.where(x < t, a, b)         # take a small step towards them
    if m in (1, 10, 100):
        print(f"round {m:3d}  train MSE {np.mean((y - pred)**2):.3f}")
# round   0  train MSE 0.557
# round   1  train MSE 0.337
# round  10  train MSE 0.086
# round 100  train MSE 0.044
```

The noise in this data has variance $0.3^2 = 0.09$. A training error of 0.044 is *below* the noise level: by round 100 the model is memorizing noise, which a validation set would reveal.

### Why it's called *gradient* boosting

For the squared loss $L = \tfrac12 (y - \hat y)^2$, the derivative with respect to the prediction is $\partial L / \partial \hat y = -(y - \hat y)$. So the residual $y - \hat y$ is exactly the **negative gradient** ([M5](../essentials/gradients.md)): each round takes a gradient-descent step, but in the space of *predictions*, with a tree deciding the shape of the step. For other losses (log loss for classification, absolute error, ranking losses) you fit each tree to that loss's negative gradient instead. That's the general recipe of [Friedman (2001)](https://doi.org/10.1214/aos/1013203451).

### Inside XGBoost and LightGBM { .optional }

The libraries everyone uses add engineering on top of the same loop:

- **Second-order steps.** XGBoost ([Chen & Guestrin, 2016](https://arxiv.org/abs/1603.02754)) uses the second derivative too, so each leaf's value is a Newton step, and adds a penalty on the size of leaf values (regularization, as in [ML4](generalization.md)).
- **Histograms.** LightGBM ([Ke et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)) and scikit-learn's `HistGradientBoosting` bucket each feature into about 256 bins, so finding the best split scans bins instead of points: much faster on large data.
- **Subsampling.** Each tree sees a random subset of rows and features, as in a random forest.
- **Typical settings:** learning rate 0.05–0.1, trees of depth 3–8, hundreds to thousands of rounds with early stopping on a validation set.

!!! question "Check yourself"
    1. In the worked example, what would round 1's prediction for $x = 4$ be with learning rate $\eta = 1$?
    2. Random forest or gradient boosting: which one can overfit by adding more trees?

??? success "Answers"
    1. $4 + 1\times2.5 = 6.5$. A full step; with $\eta = 0.5$ it was $5.25$.
    2. Gradient boosting. Each new tree keeps chasing the remaining residuals, noise included. A forest's extra trees only average, so they can't add overfitting.

---

## ML6.5 When to reach for these instead of a neural net

**For tabular data (rows of records, columns of features, like a spreadsheet or a database table), gradient-boosted trees are usually the best first choice. Neural networks win on images, audio and text.**

A test on a real table: 20,640 California districts, 8 numeric features (income, house age, location, …), predict the median house value. The score is $R^2$, the share of the variation explained (1 is perfect, 0 is no better than always predicting the average). Each model gets 5-fold cross-validation ([ML4](generalization.md)) with default settings:

```python
# pip install scikit-learn  (downloads the dataset, about 400 KB, on first use)
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

X, y = fetch_california_housing(return_X_y=True)   # 20,640 districts, 8 numeric features
models = {
    "linear regression": make_pipeline(StandardScaler(), LinearRegression()),
    "k-NN (k=10)":       make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
    "decision tree":     DecisionTreeRegressor(min_samples_leaf=20, random_state=0),
    "neural net (MLP)":  make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500, early_stopping=True, random_state=0)),
    "random forest":     RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=0),
    "gradient boosting": HistGradientBoostingRegressor(random_state=0),
}
for name, model in models.items():
    r2 = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
    print(f"{name:18s} R² = {r2.mean():.3f}")
# linear regression  R² = 0.604
# k-NN (k=10)        R² = 0.696
# decision tree      R² = 0.726
# neural net (MLP)   R² = 0.788
# random forest      R² = 0.809
# gradient boosting  R² = 0.836
```

Gradient boosting wins with no tuning at all. That matches large benchmarks: on medium-sized tabular datasets, tree ensembles still beat deep networks ([Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815); [Shwartz-Ziv & Armon, 2022](https://arxiv.org/abs/2106.03253)). Reasons they found: table columns each mean something different (rotating them, as a neural layer's weighted sums do, destroys information), tables often contain useless columns that trees simply ignore, and the true patterns are often irregular step-like rules that trees fit naturally.

| Your data | First thing to try |
|---|---|
| a table, up to a few million rows | **gradient boosting** (LightGBM, XGBoost, CatBoost, scikit-learn `HistGradientBoosting`) |
| a small table, or a need to explain every decision | logistic/linear regression, or a shallow tree |
| quick, robust, little tuning | random forest |
| "find items similar to this one" | k-NN on good features or embeddings |
| images, audio, text, or anything with a sequence | a neural network ([Part II](../nn/mlp.md) onward) |
| text, via a pretrained model | an LLM, or a small classifier on top of LLM embeddings ([ML7](unsupervised.md)) |

!!! tip "Always start with a baseline"
    Before anything fancy, fit the simplest reasonable model and the "always predict the average / majority class" baseline ([ML5](evaluation.md)). On some datasets a logistic regression is within a hair of everything else. You then know what each extra bit of complexity buys.

!!! question "Check yourself"
    1. You have 50,000 customers with 40 columns each (age, plan, monthly usage, …) and want to predict who cancels. What do you try first?
    2. Why might a neural network beat trees on photos of products but not on the product table?

??? success "Answers"
    1. A gradient-boosted tree model, compared against a logistic-regression baseline, evaluated with precision and recall ([ML5](evaluation.md)) since cancellers are usually a minority.
    2. In a photo, nearby pixels form edges and shapes, and the same pattern can appear anywhere; neural networks are built to exploit that structure. A table's columns have no such shared structure, and trees handle each column on its own terms.

---

## ML6.6 Support vector machines { .optional }

A **support vector machine** (SVM) draws the line between two classes that stays as **far as possible** from the nearest points of either class: the **maximum-margin** line. Only those nearest points, the **support vectors**, decide where it goes.

With labels $y = \pm1$ and a score $s = \mathbf{w}^\top\mathbf{x} + b$, define the **margin** of one example as $m = y\,s$: positive when it's on the right side, large when it's far on the right side. The SVM's **hinge loss** is $\max(0, 1 - m)$; logistic regression's loss ([ML3](classification.md)) is $\log(1 + e^{-m})$:

| margin $m$ | −1 | 0 | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| hinge loss | 2 | 1 | 0.5 | 0 | 0 | 0 |
| logistic loss | 1.313 | 0.693 | 0.474 | 0.313 | 0.127 | 0.049 |

The hinge loss is exactly **zero** once a point is safely classified ($m \ge 1$), so those points have no influence at all. Logistic loss keeps rewarding more confidence. Otherwise the two models are close cousins.

The **kernel trick** lets an SVM draw curved boundaries: it replaces every dot product $\mathbf{x}^\top\mathbf{x}'$ with a similarity function $k(\mathbf{x}, \mathbf{x}')$, which acts like a dot product in a much bigger feature space without ever computing it. Kernel SVMs were state of the art in the 2000s; today, gradient boosting usually wins on tables and neural networks on everything else. ISLR Ch. 9 is a gentle full treatment.

---

## ML6.7 Naive Bayes { .optional }

**Naive Bayes** classifies with Bayes' rule ([M6](../essentials/probability.md)), plus one bold simplification: it pretends the features are **independent** given the class.

!!! example "Worked example: a tiny spam filter"
    30% of emails are spam. From training counts: *free* appears in 20% of spam and 1% of normal emails; *winner* in 5% of spam and 0.1% of normal; *meeting* in 1% of spam and 5% of normal.

    **Email "free … winner":**

    - spam score: $0.3\times0.2\times0.05 = 0.003$
    - normal score: $0.7\times0.01\times0.001 = 0.000007$
    - $P(\text{spam}) = 0.003/(0.003 + 0.000007) = 0.998$

    **Email "free … meeting":** spam score $0.3\times0.2\times0.01 = 0.0006$, normal $0.7\times0.01\times0.05 = 0.00035$, so $P(\text{spam}) = 0.0006/0.00095 = 0.63$.

Multiplying the per-word probabilities is only correct if the words are independent, which they aren't ("free" and "winner" travel together), so the probabilities come out overconfident. But the *ranking* is often good, and training is just counting, so naive Bayes is fast, needs little data, and was the classic spam filter. In practice, add up **log**-probabilities instead of multiplying ([M1](../essentials/functions.md)), to avoid underflow.

---

## Key takeaways

- **k-NN** predicts from the $k$ closest training points. Small $k$ overfits, large $k$ underfits. Standardize features first. Nearest-neighbour search is the core of retrieval for LLMs.
- A **decision tree** asks one-feature yes/no questions, choosing each split to reduce **Gini impurity** or **entropy** the most. Trees are readable and need no scaling, but are unstable and overfit when deep.
- A **random forest** averages many deep trees grown on bootstrap samples with random feature subsets. Averaging cuts variance; the correlation between trees sets a floor.
- **Gradient boosting** adds small trees one at a time, each fitted to the current residuals (the negative gradient of the loss), scaled by a learning rate. Stop early, using validation data.
- On **tabular data**, gradient-boosted trees are usually the strongest first choice; neural networks win on images, audio and text. Always compare against a simple baseline.

## Practice

1. With the five points of the k-NN worked example, classify the new point $(4, 3.5)$ with $k = 1$ and $k = 3$.
2. A node holds 6 points of class A and 2 of class B. Compute its Gini impurity and its entropy in bits.
3. A node with 8 A and 8 B is split into left (7 A, 1 B) and right (1 A, 7 B). Compute the weighted Gini after the split and the impurity drop.
4. A random forest's trees each have prediction variance 4, and every pair has correlation 0.25. What is the variance of the average of 100 trees? Of infinitely many?
5. Continue the boosting worked example by one more round: round 3's residuals are $(-0.5625, -0.3125, -0.0625, 0.9375)$. The best stump splits at $x < 3.5$. Compute its two leaf values, the round-4 predictions with $\eta = 0.5$, and the new MSE.
6. For each case, name a sensible first model and one reason: (a) predicting delivery times from a table of 2 million past orders; (b) sorting support emails into 12 categories; (c) recommending "similar songs" given a vector per song.

??? success "Solutions"
    1. Distances from $(4, 3.5)$: C $(4,3)$ 0.5; D $(5,4)$ $\sqrt{1 + 0.25} = 1.118$; E $(3,2.5)$ $\sqrt{1 + 1} = 1.414$; B $(2,1)$ $\sqrt{4 + 6.25} = 3.202$; A $(1,1.5)$ $\sqrt{9 + 4} = 3.606$. $k = 1$: C, **orange**. $k = 3$: C, D, E, all orange: **orange**.
    2. $p = (0.75, 0.25)$. Gini $= 1 - 0.5625 - 0.0625 = 0.375$. Entropy $= -0.75\log_2 0.75 - 0.25\log_2 0.25 = 0.311 + 0.5 = 0.811$ bits.
    3. Parent Gini $= 0.5$. Each child is 7/8 vs 1/8: Gini $= 1 - 0.7656 - 0.0156 = 0.219$. Weighted: $0.5\times0.219 + 0.5\times0.219 = 0.219$. Drop $= 0.5 - 0.219 = 0.281$.
    4. $\rho\sigma^2 + (1 - \rho)\sigma^2/B = 0.25\times4 + 0.75\times4/100 = 1 + 0.03 = 1.03$. With infinitely many trees: $1$, the floor $\rho\sigma^2$.
    5. Left of 3.5: residuals $-0.5625, -0.3125, -0.0625$, mean $-0.3125$. Right: $0.9375$. New predictions: $1.5625 - 0.15625 = 1.40625$; $2.3125 - 0.15625 = 2.15625$; $6.0625 - 0.15625 = 5.90625$; $6.0625 + 0.46875 = 6.53125$. Residuals: $-0.40625, -0.15625, 0.09375, 0.46875$. MSE $= (0.1650 + 0.0244 + 0.0088 + 0.2197)/4 = 0.104$.
    6. (a) Gradient boosting: a large table of mixed features is its home ground. (b) A classifier on text: fine-tune or prompt an LLM, or train logistic regression on LLM embeddings; trees on raw words would be weak. (c) k-NN (cosine similarity) on the song vectors: "similar" is literally "nearby".

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [§26.4 Dense retrieval and vector indexes](../applied/rag.md#264-dense-retrieval-and-vector-indexes) (nearest-neighbour search at scale) · [§4.2 Entropy](../math/information-theory.md#42-entropy) (the full story of the impurity measure) · [Math in Depth: bias–variance](../math-in-depth/statistics/bias-variance.md) (why averaging reduces variance).
    - **Book:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 2 (k-NN), Ch. 8 (trees, bagging, random forests, boosting) and Ch. 9 (SVMs), with Python labs. Hastie, Tibshirani & Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/), Ch. 10, 15 and 16, for the mathematics.
    - **Course:** Google, [Decision Forests](https://developers.google.com/machine-learning/decision-forests): a short course on trees, forests and boosting.
    - **Reference:** scikit-learn user guide, [Decision trees](https://scikit-learn.org/stable/modules/tree.html) and [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html).
    - **Videos:** StatQuest's [Gradient Boost Part 2: Regression Details](https://www.youtube.com/watch?v=2xudPOBz-vs) and [XGBoost Part 1](https://www.youtube.com/watch?v=OtD8wVaFm6E).

## References

- L. Breiman, [Random Forests](https://doi.org/10.1023/A:1010933404324), *Machine Learning* 45 (2001).
- J. H. Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451), *Annals of Statistics* 29 (2001).
- T. Chen and C. Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754), KDD 2016.
- G. Ke et al., [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), NeurIPS 2017.
- L. Grinsztajn, E. Oyallon and G. Varoquaux, [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815), NeurIPS 2022 Datasets and Benchmarks.
- R. Shwartz-Ziv and A. Armon, [Tabular Data: Deep Learning is Not All You Need](https://arxiv.org/abs/2106.03253), *Information Fusion* (2022).
- U. Khandelwal et al., [Generalization through Memorization: Nearest Neighbor Language Models](https://arxiv.org/abs/1911.00172), ICLR 2020.
