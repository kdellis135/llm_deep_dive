---
seo_title: "What Is Machine Learning? Features, Labels, Loss and the Training Loop"
description: "Machine learning from zero: features, labels, parameters and loss; supervised, unsupervised, self-supervised and reinforcement learning; the training loop step by step."
level: core
time: "40 min"
---

# ML1. What Is Machine Learning?

!!! abstract "In this lesson"
    **You'll learn**

    - name the parts of every machine-learning problem: examples, features, labels, model, parameters, loss
    - tell supervised, unsupervised, self-supervised and reinforcement learning apart, and say which ones train an LLM
    - run the training loop (predict → loss → gradient → update) by hand for one step, then in 15 lines of NumPy
    - describe the workflow of a real ML project, from the question to a deployed model

    **Why it matters:** an LLM is a machine-learning model. It is trained by exactly the loop on this page, with a few billion parameters instead of two and trillions of words instead of five taxi trips.

!!! prereq "Before you start"
    - Only school algebra and basic Python.
    - Helpful but not required: [M1](../essentials/functions.md) (functions and lines, $y = wx + b$) and [M5](../essentials/gradients.md) (gradient descent). This lesson explains what it needs in place.

<div class="fig" data-fig="ml1-training-loop"></div>

!!! watch "Watch (12 min)"
    StatQuest (Josh Starmer), *A Gentle Introduction to Machine Learning*: what it means to learn from data, and why we test on data the model has never seen.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/Gv9_4yMHFhI" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Google, [Introduction to Machine Learning](https://developers.google.com/machine-learning/intro-to-ml): a short free course on the same vocabulary, with quizzes.
    - 3Blue1Brown, [Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) (21 min): the training loop of ML1.4, pictured for a neural network.

---

## ML1.1 Learning a program from examples

**In ordinary programming you write the rules. In machine learning you supply examples, and an algorithm finds the rules.**

| | Ordinary programming | Machine learning |
|---|---|---|
| You provide | the rules (code) and the input | many examples of inputs with the right outputs |
| The computer produces | the output | the rules (a **model**), which then produce outputs for new inputs |
| Spam filter | `if "FREE $$$" in subject: spam` (and 500 more rules) | 100,000 emails marked "spam" or "not spam" |

### A tiny example: taxi fares

You don't know how a taxi company prices its rides, but you have five receipts:

| Trip | Length $x$ (km) | Fare $y$ (\$) |
|---|---|---|
| 1 | 1 | 5.50 |
| 2 | 2 | 6.50 |
| 3 | 4 | 11.50 |
| 4 | 5 | 12.50 |
| 5 | 7 | 17.00 |

What will a 6 km trip cost? A reasonable guess is "a fixed amount plus a price per km", that is, a line $\hat y = wx + b$. Learning means finding the $w$ and $b$ that fit the receipts. That is the whole of this lesson in one sentence, and the figure at the top of the page does it in front of you.

### When machine learning is the right tool

- **The rules are too complex to write down:** recognizing a face, translating a sentence, continuing a story.
- **The rules change:** spam tactics, prices, user tastes. Retraining on fresh data is easier than rewriting code.
- **You have many examples:** the more examples, the better the learned rules (usually).

When a handful of clear rules does the job, write the rules. ML costs data, compute and testing.

!!! question "Check yourself"
    1. Is "sort this list" a good machine-learning problem? Why or why not?
    2. Is "guess the price of a used car from its photo, age and mileage"?

??? success "Answers"
    1. No. The exact rule is known and easy to code, and a learned sorter could make mistakes.
    2. Yes. Nobody can write down the rule, but millions of past sales are examples of it.

---

## ML1.2 The vocabulary

**Every machine-learning problem has the same parts. Learn their names once and every later page reads more easily.**

| Term | Meaning | In the taxi example | In code |
|---|---|---|---|
| **example** (data point) | one case we learned from | one trip | one row |
| **feature** $x$ | an input the model reads | trip length in km | `x` |
| **label** (target) $y$ | the right answer for that example | the fare paid | `y` |
| **dataset** $\mathcal{D}$ | all the examples, $n$ of them | the 5 trips, $n = 5$ | `x, y` arrays |
| **model** $f(x;\,\theta)$ | a function with adjustable knobs | $\hat y = wx + b$ | `w * x + b` |
| **parameters** $\theta$ | the knobs that training sets | $w$ (weight) and $b$ (bias) | `w, b` |
| **prediction** $\hat y$ | the model's answer ("y-hat") | the predicted fare | `y_hat` |
| **loss** $\mathcal{L}(\theta)$ | one number: how wrong the model is on the data | mean squared error | `loss` |
| **training** | searching for parameters with a small loss | finding $w$ and $b$ | the loop of ML1.4 |
| **inference** | using the trained model on new inputs | pricing a 6 km trip | `w * 6 + b` |

Two more words:

- A **hyperparameter** is a setting *you* choose rather than one training learns: the learning rate, the number of steps, the shape of the model.
- Real problems have **many features**. A house has a size, an age, a number of rooms… Its features form a list of numbers, a **vector** $\mathbf{x}$ ([M2](../essentials/vectors.md)). The example $i$ of a dataset is written $(\mathbf{x}^{(i)}, y^{(i)})$, with the index in parentheses up top so it isn't confused with a power.

### The loss: one number for "how wrong"

To compare two candidate models we need a single score. For numeric labels, the standard score squares each error and averages.

!!! definition "Definition ML1.1 (Mean squared error)"
    $$
    \mathcal{L}(\theta) = \frac{1}{n}\sum_{i=1}^{n}\big(\hat y^{(i)} - y^{(i)}\big)^2 ,
    $$

    where $n$ is the number of examples, $\hat y^{(i)} = f(x^{(i)};\,\theta)$ is the prediction for example $i$ and $y^{(i)}$ its label. The sum $\sum$ is a loop that adds ([M1.6](../essentials/functions.md#m16-sums-and-products-as-loops)).

!!! example "Worked example: the loss of a guess"
    Guess $w = 2$ (\$2 per km) and $b = 3$ (\$3 base fare).

    | Trip | $x$ | $y$ | $\hat y = 2x + 3$ | error $\hat y - y$ | squared |
    |---|---|---|---|---|---|
    | 1 | 1 | 5.5 | 5 | $-0.5$ | 0.25 |
    | 2 | 2 | 6.5 | 7 | $+0.5$ | 0.25 |
    | 3 | 4 | 11.5 | 11 | $-0.5$ | 0.25 |
    | 4 | 5 | 12.5 | 13 | $+0.5$ | 0.25 |
    | 5 | 7 | 17.0 | 17 | $0$ | 0 |

    Loss $= (0.25 + 0.25 + 0.25 + 0.25 + 0)/5 = 1.0/5 = 0.2$.

    Is there a better line? Yes, slightly: $w = 1.956$, $b = 3.167$ has loss $0.191$, the smallest possible. [ML2](linear-regression.md) shows how to find it.

Why square the errors? A positive and a negative error must not cancel out, and squaring also punishes one big miss more than several small ones. [ML2.2](linear-regression.md#ml22-measuring-the-error) looks at this choice more closely.

!!! llm "Where this shows up in LLMs"
    For an LLM, the **features** are the tokens of the text so far, the **label** is the token that actually comes next, the **parameters** are billions of weights, and the **loss** is the cross-entropy: the average of $-\log(\text{probability given to the right token})$ ([M8](../essentials/information.md), [§9.1](../nn/language-modeling.md#91-what-a-language-model-is)). Same parts, bigger numbers.

!!! question "Check yourself"
    1. In "predict tomorrow's temperature from today's temperature and humidity", what are the features and what is the label?
    2. With $w = 2$ and $b = 3$, what does the model predict for a 10 km trip? Is that training or inference?
    3. What is the loss of the line $\hat y = 2x + 3$ on just trips 1 and 5?

??? success "Answers"
    1. Features: today's temperature and humidity (a vector of 2 numbers). Label: tomorrow's temperature.
    2. $2\cdot 10 + 3 = 23$ dollars. Inference: the parameters are fixed and we use them.
    3. Errors $-0.5$ and $0$, so the loss is $(0.25 + 0)/2 = 0.125$.

---

## ML1.3 Kinds of learning

**The kinds of machine learning differ in one thing: what the data gives you to learn from.**

<div class="fig" data-fig="ml1-kinds"></div>

| Kind | The data you have | What the model learns | Classic example | Where it trains an LLM |
|---|---|---|---|---|
| **Supervised** | inputs **with** labels, $(\mathbf{x}, y)$ | to map $\mathbf{x}$ to $y$ | prices, spam, diagnoses | fine-tuning on (prompt, ideal answer) pairs |
| **Unsupervised** | inputs only | structure: groups, directions, similarities | customer segments | analysis of embeddings ([ML7](unsupervised.md)) |
| **Self-supervised** | inputs only, but labels are cut out of the inputs | to predict a hidden part from the rest | next word, missing word | **pretraining** |
| **Reinforcement** | actions and a score (reward) for them | a strategy (policy) that earns high reward | games, robots | RLHF and reasoning training |

### Supervised learning: regression and classification

Every example comes with its right answer. Two flavours, by the type of the label:

- **Regression:** the label is a **number** (a fare, a price, a temperature). [ML2](linear-regression.md).
- **Classification:** the label is a **category** (spam or not, which digit, *which word comes next*). [ML3](classification.md).

### Unsupervised learning

No labels at all. The algorithm looks for structure: groups of similar points (**clustering**), or the few directions along which the data varies most (**dimensionality reduction**). The right panel of the figure found three groups without being told they exist. [ML7](unsupervised.md) covers both.

### Self-supervised learning: how LLMs get labels for free

Labeling data by hand is slow and expensive. A language model needs no human labels at all: **every position in a text is an example, and the next token is its label**.

<div class="fig" data-fig="ml1-next-token"></div>

!!! example "Worked example: one sentence, six examples"
    The sentence "The cat sat on the mat ." has 7 tokens. It becomes 6 supervised examples:

    | Input (context) | Label (next token) |
    |---|---|
    | The | cat |
    | The cat | sat |
    | The cat sat | on |
    | The cat sat on | the |
    | The cat sat on the | mat |
    | The cat sat on the mat | . |

    Nobody labeled anything: the text supplies its own answers. That is why it's called **self**-supervised. Each row is a classification problem with one class per vocabulary token.

GPT-3 was trained on 300 billion tokens ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)), so roughly 300 billion examples like these. No human team could label that many.

### Reinforcement learning

Here nobody gives the right answer, only a **score** after the fact. An **agent** takes **actions**, receives **rewards**, and learns a **policy** (a way of choosing actions) that earns more reward over time. A game-playing program learns from wins and losses. A chatbot can learn from a score that says "people preferred this answer".

!!! llm "The three stages of training an LLM"
    | Stage | Kind of learning | Data | Where on this site |
    |---|---|---|---|
    | Pretraining | self-supervised | trillions of tokens of raw text | [§9.1](../nn/language-modeling.md#91-what-a-language-model-is), [Ch. 15](../scale/pretraining.md) |
    | Supervised fine-tuning (SFT) | supervised | thousands of (prompt, ideal answer) pairs | [§21.2](../frontier/post-training.md#212-supervised-fine-tuning-sft) |
    | RLHF, RL for reasoning | reinforcement | rewards from a learned preference model or from checking answers | [§21.4](../frontier/post-training.md#214-the-rlhf-objective-and-its-optimal-policy), [Ch. 22](../frontier/reasoning.md) |

    All three stages run the same training loop, which comes next.

!!! question "Check yourself"
    Which kind of learning is each?

    1. Predicting house prices from 10,000 past sales.
    2. Grouping news articles by topic, with no topic labels.
    3. Training a model to fill in a masked word: "The capital of France is [MASK]."
    4. Teaching a robot to walk by rewarding forward progress.

??? success "Answers"
    1. Supervised (regression: the label is a price).
    2. Unsupervised (clustering).
    3. Self-supervised: the hidden word is cut out of the text itself. (This is how BERT was pretrained.)
    4. Reinforcement learning.

---

## ML1.4 The training loop

**Training repeats four steps: predict, measure the loss, compute the gradient, nudge every parameter downhill.**

```mermaid
flowchart LR
  A["1 · Predict<br/>ŷ = f(x; θ)"] --> B["2 · Loss<br/>how wrong is ŷ?"]
  B --> C["3 · Gradient<br/>which way is downhill<br/>for each parameter?"]
  C --> D["4 · Update<br/>θ ← θ − η · gradient"]
  D --> A
```

The only new idea is step 3.

!!! recall "Refresher: what the gradient tells you"
    For each parameter, ask: *if I increase this knob a tiny bit, does the loss go up or down, and how fast?* That rate is the **slope** of the loss in that knob's direction, written $\partial\mathcal{L}/\partial w$ ("the partial derivative of $\mathcal{L}$ with respect to $w$").

    - Positive slope: increasing $w$ raises the loss, so **decrease** $w$.
    - Negative slope: increasing $w$ lowers the loss, so **increase** $w$.
    - The **gradient** is the list of these slopes, one per parameter. Stepping against it is **gradient descent** ([M5](../essentials/gradients.md)).

    For our line and the mean squared error, the two slopes are (derived in [ML2.3](linear-regression.md#ml23-training-by-gradient-descent)):

    $$
    \frac{\partial\mathcal{L}}{\partial w} = \frac{2}{n}\sum_{i=1}^{n}(\hat y^{(i)} - y^{(i)})\,x^{(i)},\qquad \frac{\partial\mathcal{L}}{\partial b} = \frac{2}{n}\sum_{i=1}^{n}(\hat y^{(i)} - y^{(i)}).
    $$

    In words: "twice the average error times the input" and "twice the average error".

!!! example "Worked example: one step of training, by hand"
    Start from $w = 0$, $b = 0$ (a model that predicts \$0 for every trip), with learning rate $\eta = 0.02$ ($\eta$ is the Greek letter "eta").

    **Step 1 · Predict.** $\hat y = 0\cdot x + 0 = 0$ for all five trips.

    **Step 2 · Loss.** The errors $\hat y - y$ are $-5.5, -6.5, -11.5, -12.5, -17$. Their squares are $30.25, 42.25, 132.25, 156.25, 289$. The mean is $650/5 = 130.0$.

    **Step 3 · Gradient.**

    - error × input: $-5.5\cdot1,\ -6.5\cdot2,\ -11.5\cdot4,\ -12.5\cdot5,\ -17\cdot7 = -5.5, -13, -46, -62.5, -119$. Mean $= -246/5 = -49.2$, so $\partial\mathcal{L}/\partial w = 2\cdot(-49.2) = -98.4$.
    - mean error $= -53/5 = -10.6$, so $\partial\mathcal{L}/\partial b = 2\cdot(-10.6) = -21.2$.

    Both slopes are negative: increasing either knob lowers the loss.

    **Step 4 · Update.** Move each parameter against its slope, scaled by $\eta$:

    $$
    w \leftarrow 0 - 0.02\cdot(-98.4) = 1.968, \qquad b \leftarrow 0 - 0.02\cdot(-21.2) = 0.424 .
    $$

    **Check.** With the new knobs the loss is $7.469$, down from $130$. Press "One step" in the figure at the top and compare.

Repeating the loop:

| After step | 0 | 1 | 2 | 3 | 10 | 100 | 300 | 500 | best possible |
|---|---|---|---|---|---|---|---|---|---|
| loss | 130.0 | 7.469 | 2.076 | 1.811 | 1.604 | 0.458 | 0.198 | 0.191 | 0.1912 |
| $w$ | 0 | 1.97 | 2.38 | 2.46 | 2.45 | 2.17 | 1.99 | 1.96 | 1.956 |
| $b$ | 0 | 0.42 | 0.53 | 0.57 | 0.74 | 2.11 | 3.00 | 3.14 | 3.167 |

Two things to notice:

- The first few steps fix the slope $w$ and remove almost all of the loss. The intercept $b$ then creeps up over hundreds of steps. [ML2.5](linear-regression.md#ml25-feature-scaling) explains why and fixes it with one line of code.
- The **learning rate** matters. Pick "0.052" in the figure: each step overshoots by more than it corrects, and the loss explodes. Pick "0.005": it works, but slowly.

The whole loop in NumPy:

```python
import numpy as np

x = np.array([1, 2, 4, 5, 7])              # feature: trip length (km)
y = np.array([5.5, 6.5, 11.5, 12.5, 17.0]) # label: fare paid ($)

w, b = 0.0, 0.0                            # parameters, start anywhere
lr = 0.02                                  # learning rate (a hyperparameter)

for step in range(501):
    y_hat = w * x + b                      # 1. predict
    loss = np.mean((y_hat - y) ** 2)       # 2. loss (mean squared error)
    grad_w = 2 * np.mean((y_hat - y) * x)  # 3. gradient
    grad_b = 2 * np.mean(y_hat - y)
    w -= lr * grad_w                       # 4. update
    b -= lr * grad_b
    if step in (0, 1, 10, 100, 500):
        print(f"step {step:3d}  loss {loss:8.3f}")

print(f"w = {w:.3f}, b = {b:.3f}")
print("6 km trip:", round(w * 6 + b, 2))   # inference

# step   0  loss  130.000
# step   1  loss    7.469
# step  10  loss    1.604
# step 100  loss    0.458
# step 500  loss    0.191
# w = 1.961, b = 3.141
# 6 km trip: 14.91
```

The last line is **inference**: training is over, the knobs are frozen, and the model answers a question it never saw (a 6 km trip costs about \$14.91).

!!! llm "Where this shows up in LLMs"
    Training GPT is this loop with four upgrades, each covered later:

    | Step | Taxi model | An LLM |
    |---|---|---|
    | 1 · Predict | $wx + b$ | a Transformer computes next-token probabilities ([Ch. 14](../transformer/gpt.md)) |
    | 2 · Loss | mean squared error | cross-entropy on the next token ([M8](../essentials/information.md)) |
    | 3 · Gradient | two formulas by hand | backpropagation computes billions of slopes automatically ([Ch. 7](../nn/backprop.md)) |
    | 4 · Update | $w \leftarrow w - \eta\,\partial\mathcal{L}/\partial w$ | AdamW, a smarter step ([§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam)), on a small random batch of data each time ([§5.4](../math/optimization.md#54-stochastic-gradient-descent)) |

    See [§14.4](../transformer/gpt.md#144-the-training-loop) for GPT's real training loop: the same four lines, in PyTorch.

!!! question "Check yourself"
    1. At some point $\partial\mathcal{L}/\partial w = +3$. Should the update increase or decrease $w$? By how much, with $\eta = 0.02$?
    2. What happens to $w$ and $b$ when the gradient is zero?
    3. Which of these are hyperparameters: $w$, $b$, $\eta$, the number of steps?

??? success "Answers"
    1. Decrease it, by $0.02\cdot 3 = 0.06$. A positive slope means the loss rises as $w$ rises.
    2. Nothing changes: the update subtracts $\eta\cdot 0$. Training has reached a flat point, here the minimum.
    3. $\eta$ and the number of steps. $w$ and $b$ are parameters: training sets them.

---

## ML1.5 The workflow of an ML project

**Training is one step of a longer loop. Most of the work is in the data and in honest evaluation.**

```mermaid
flowchart LR
  Q["1 · Define the task<br/>and how to score it"] --> D["2 · Collect and<br/>clean data"]
  D --> S["3 · Split: train /<br/>validation / test"]
  S --> M["4 · Choose features<br/>and a model"]
  M --> T["5 · Train"]
  T --> V["6 · Evaluate on<br/>validation data"]
  V -- "not good enough" --> M
  V -- "good enough" --> X["7 · Test once"]
  X --> P["8 · Deploy and<br/>monitor"]
  P -- "new data, drift" --> D
```

| Step | What you do | What goes wrong if you skip it | Covered in |
|---|---|---|---|
| 1 · Define | Decide what to predict, and the score that means "good" | You optimize a number nobody cares about | [ML5](evaluation.md) |
| 2 · Data | Gather examples; fix errors, duplicates, missing values | Garbage in, garbage out | [§15.3](../scale/pretraining.md#153-cleaning-the-web) for LLMs |
| 3 · Split | Hold out data the model never trains on | You can't tell learning from memorizing | [ML4.3](generalization.md#ml43-train-validation-and-test-sets) |
| 4 · Model | Start with the simplest model that could work (a **baseline**) | You can't tell if a fancy model helps | ML2–ML3, [ML6](classic-models.md) |
| 5 · Train | Run the training loop | | ML1.4 |
| 6 · Evaluate | Score on validation data; compare to the baseline; iterate | You tune to noise | [ML4](generalization.md), [ML5](evaluation.md) |
| 7 · Test | Score once on the untouched test set | Your reported score is too optimistic | [ML4.3](generalization.md#ml43-train-validation-and-test-sets) |
| 8 · Deploy | Serve predictions (inference); watch for changes in the data | The world changes, the model doesn't | [Ch. 29](../applied/production.md) |

!!! warning "Common mistake"
    Judging a model by its loss on the data it was trained on. A model that memorized every receipt would score a perfect 0 there and still be useless on the next trip. The real goal is **new data**, and [ML4](generalization.md) is about exactly that.

!!! llm "Where this shows up in LLMs"
    Building on an LLM follows the same workflow at a different level: you define the task, build an **evaluation set** before anything else, try a prompt (your baseline), then iterate on prompts, retrieval or fine-tuning, and keep monitoring in production. [Ch. 29](../applied/production.md#291-eval-driven-development) calls it eval-driven development.

!!! question "Check yourself"
    1. Why build a simple baseline before a complex model?
    2. Why look at the test set only once, at the end?

??? success "Answers"
    1. To know what "good" means: a complex model that can't beat a straight line (or "always predict the average") isn't worth its cost.
    2. Every decision you make by looking at a score bends the model toward that data. Used many times, the test set stops being "new" data, and its score stops predicting real-world performance.

---

## Key takeaways

- Machine learning finds the rules from **examples** instead of having you write them.
- The parts: **features** $\mathbf{x}$ (inputs), **labels** $y$ (answers), a **model** $f(\mathbf{x};\theta)$ with **parameters** $\theta$, a **loss** that scores how wrong it is, **training** to lower the loss, and **inference** to use it.
- **Supervised** learning has labels (regression: numbers; classification: categories). **Unsupervised** has none. **Self-supervised** cuts labels out of the data itself, which is how LLMs are pretrained. **Reinforcement** learns from rewards, which is how LLMs are aligned.
- The **training loop**: predict → loss → gradient → update, $\theta \leftarrow \theta - \eta\,\nabla\mathcal{L}$, repeated many times. The **learning rate** $\eta$ is a hyperparameter: too small is slow, too large diverges.
- Training is one step of a workflow: define, collect, **split**, model, train, **evaluate on held-out data**, test once, deploy.

## Practice

1. For the taxi data, compute the loss of the line $\hat y = 2x + 4$. Is it better or worse than $\hat y = 2x + 3$ (loss 0.2)?
2. A model predicts tomorrow's electricity demand (in megawatts) from the date, the temperature forecast and yesterday's demand. Name the features, the label, and the kind of learning.
3. Turn the text "I like green tea" (4 tokens) into self-supervised training examples. How many are there?
4. In the worked example of ML1.4, do the second step by hand: start from $w = 1.968$, $b = 0.424$ and compute the predictions, the loss and the two slopes.
5. Run the NumPy loop with `lr = 0.052`. What happens to the loss? Now try `lr = 0.04`. How many steps does it take to reach a loss below 0.2?
6. A team reports 99% accuracy for its model "on the data we trained it on". What question should you ask?

??? success "Solutions"
    1. Predictions $6, 8, 12, 14, 18$; errors $0.5, 1.5, 0.5, 1.5, 1.0$; squares $0.25, 2.25, 0.25, 2.25, 1.0$; loss $= 6.0/5 = 1.2$. Much worse than $0.2$: adding \$1 to every prediction makes every error larger.
    2. Features: the date (or day of week and month), the temperature forecast, yesterday's demand. Label: tomorrow's demand, a number. Supervised learning, regression.
    3. Three examples: "I" → "like", "I like" → "green", "I like green" → "tea".
    4. Predictions $\hat y = 1.968x + 0.424$: $2.392, 4.360, 8.296, 10.264, 14.200$. Errors: $-3.108, -2.140, -3.204, -2.236, -2.800$. Squared errors: $9.660, 4.580, 10.266, 5.000, 7.840$, so the loss is $37.345/5 = 7.469$. Mean of error × input $= (-3.108 - 4.280 - 12.816 - 11.180 - 19.600)/5 = -10.197$, so $\partial\mathcal{L}/\partial w = -20.39$. Mean error $= -2.698$, so $\partial\mathcal{L}/\partial b = -5.40$. The update gives $w = 1.968 + 0.02\cdot 20.39 = 2.376$ and $b = 0.424 + 0.02\cdot 5.40 = 0.532$, the "after step 2" column of the table.
    5. With `lr = 0.052` the loss grows every step and becomes astronomically large: it diverges. With `lr = 0.04` it converges, and the loss first drops below 0.2 at step 142 (at step 100 it is 0.232; at step 200, 0.192): faster than with 0.02, which needs about 300 steps.
    6. "What is its accuracy on data it was *not* trained on?" Training accuracy can be near perfect for a model that memorized its examples ([ML4](generalization.md)).

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [Ch. 5 §5.2](../math/optimization.md#52-gradient-descent-and-the-descent-lemma) (why gradient descent works, and the largest safe learning rate) · [§9.1](../nn/language-modeling.md#91-what-a-language-model-is) (self-supervised next-token prediction, formally) · [Ch. 21](../frontier/post-training.md) (supervised fine-tuning and reinforcement learning for LLMs).
    - **Books:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 2 (free PDF): the standard gentle introduction to supervised and unsupervised learning. Sutton & Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (free), Ch. 1, for RL.
    - **Course:** Stanford CS229 [lecture notes](https://cs229.stanford.edu/main_notes.pdf), Part I: the same training loop, written for any number of features.
