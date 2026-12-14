---
seo_title: "Evaluating ML Models: Precision, Recall, ROC, AUC & Calibration"
description: "The confusion matrix, why accuracy misleads, precision, recall and F1, decision thresholds, ROC and AUC, calibration, and how many test examples you need."
level: core
time: "50 min"
---

# ML5. Evaluating Models

!!! abstract "In this lesson"
    **You'll learn**

    - fill in a confusion matrix and read the four kinds of right and wrong from it
    - explain why 99% accuracy can be worthless, and compute precision, recall and F1 instead
    - choose a decision threshold, read an ROC curve, and say what AUC means in one sentence
    - check whether a model's probabilities can be trusted (calibration)
    - put an error bar on a test score, and work out how many test examples you need

    **Why it matters:** every claim about a model, from "our spam filter works" to "the new LLM beats the old one by 2 points", is a measurement on a test set. This lesson is how to make that measurement honestly, and how to tell a real improvement from noise.

!!! prereq "Before you start"
    - [ML3. Classification & Logistic Regression](classification.md): a classifier outputs a probability, and we turn it into a yes/no answer with a threshold (usually 0.5).
    - [M7. Mean, Variance, the Normal Distribution & Maximum Likelihood](../essentials/statistics.md): standard deviation, and "95% of a bell curve lies within about 2 standard deviations". Only needed for [ML5.7](#ml57-how-much-can-you-trust-a-test-score).
    - The idea of a **test set**: examples held back from training, used only to measure the finished model. [ML4](generalization.md) explains how to split data; here you only need the idea.

<div class="fig" data-fig="ml5-threshold"></div>

The figure above is the whole lesson in one picture. A model gives every case a score. A threshold turns scores into yes/no decisions. Counting the four kinds of outcome gives the box on the right, and every metric below is computed from that box. Don't worry about the terms yet: each is explained in the sections that follow.

!!! watch "Watch"
    StatQuest (Josh Starmer), *ROC and AUC, Clearly Explained!*: thresholds, true and false positive rates, ROC curves and AUC, built up one picture at a time.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/4jRBRDbJemM" allowfullscreen loading="lazy"></iframe></div>

    More:

    - StatQuest, [The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) and [Sensitivity and Specificity](https://www.youtube.com/watch?v=vP06aMoz4v8): two short videos on [ML5.1](#ml51-the-confusion-matrix) and [ML5.3](#ml53-precision-recall-and-f1).
    - Google Machine Learning Crash Course, [Accuracy, precision, recall](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) and [ROC and AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc): short pages with their own interactive exercises.

---

## ML5.1 The confusion matrix

**A yes/no classifier can be right in two ways and wrong in two ways. Count all four.**

Our running example: a **fraud detector** checks 10,000 card transactions. 100 of them are really fraud. The model flags 280 as fraud. Sorting every transaction by *what it really was* and *what the model said* gives four counts:

| | Model says **fraud** | Model says **OK** | Total |
|---|---|---|---|
| **Really fraud** | TP = 80 | FN = 20 | 100 |
| **Really OK** | FP = 200 | TN = 9,700 | 9,900 |
| **Total** | 280 | 9,720 | 10,000 |

This 2×2 table is the **confusion matrix**. "Fraud" is the **positive** class (the thing we are looking for), "OK" is the **negative** class.

| Cell | Name | Meaning here |
|---|---|---|
| TP | true positive | fraud, and the model caught it |
| FN | false negative | fraud, but the model missed it (a **miss**) |
| FP | false positive | an honest purchase flagged as fraud (a **false alarm**) |
| TN | true negative | honest, and left alone |

!!! tip "Reading the names"
    The second word is **what the model said** (positive or negative). The first word is **whether that was correct** (true or false). A *false negative* is a case the model called negative, wrongly.

The same counts in NumPy, on ten transactions:

```python
import numpy as np

y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])          # 1 = fraud
p      = np.array([.95, .80, .55, .30, .60, .40, .20, .10, .05, .02])  # model's P(fraud)

y_pred = (p >= 0.5).astype(int)                             # threshold 0.5
tp = np.sum((y_pred == 1) & (y_true == 1))
fp = np.sum((y_pred == 1) & (y_true == 0))
fn = np.sum((y_pred == 0) & (y_true == 1))
tn = np.sum((y_pred == 0) & (y_true == 0))
print(tp, fp, fn, tn)                                       # 3 1 1 5
```

!!! question "Check yourself"
    1. A covid test says "positive" for a healthy person. Which cell is that?
    2. In the fraud table, how many transactions did the model get wrong in total?

??? success "Answers"
    1. A false positive: the test said positive, and it was wrong.
    2. FN + FP = 20 + 200 = 220.

---

## ML5.2 Accuracy, and why it misleads

**Accuracy is the fraction of answers that are right. When one class is rare, a model that never finds it still scores high.**

$$
\text{accuracy} = \frac{\text{TP} + \text{TN}}{\text{everything}} = \frac{80 + 9{,}700}{10{,}000} = 0.978 .
$$

97.8% sounds great. Now consider a "model" that ignores its input and always answers **OK**:

| | always says OK |
|---|---|
| TP, FN | 0, 100 |
| FP, TN | 0, 9,900 |
| accuracy | $9{,}900/10{,}000 = 0.990$ |

The useless model scores **higher** (99.0%) than the real one, and it catches zero fraud. This is the **accuracy paradox**: when 99% of cases are negative, any model gets 99% for free.

In the figure at the top, set *Positives* to "1% of cases". The model's accuracy barely moves (0.88 at threshold 0.5), "always negative" now scores 0.99, and the precision line collapses: most of the model's alarms are now false.

!!! warning "Common mistake"
    Reporting accuracy without the **base rate** (the share of the most common class). Always compare against the "always predict the majority class" baseline. Accuracy is a fine metric only when the classes are roughly balanced and both kinds of mistake cost about the same.

!!! question "Check yourself"
    1. 2% of emails in a test set are phishing. What accuracy does "never phishing" get?
    2. Why can't accuracy tell the real fraud model and the "always OK" model apart in a useful way?

??? success "Answers"
    1. 98%.
    2. Accuracy counts every correct answer equally. Almost all answers are easy negatives, so the 100 cases we care about barely move the total.

---

## ML5.3 Precision, recall and F1

**Precision asks "when the model raises an alarm, how often is it right?" Recall asks "of all the real cases, how many did it catch?"**

Both ignore the huge pile of true negatives, which is exactly why they work on imbalanced data.

$$
\text{precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{80}{80 + 200} = 0.286, \qquad
\text{recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{80}{80 + 20} = 0.800 .
$$

- **Precision** divides by the **flagged** column: of 280 alarms, only 80 were fraud. Most alarms are false.
- **Recall** divides by the **really positive** row: of 100 frauds, the model caught 80.
- The "always OK" model has recall $0/100 = 0$. Precision exposes it immediately.

!!! intuition "The picture to keep in mind"
    Fishing with a net. **Recall** is the share of the fish in the lake that ended up in your net. **Precision** is the share of your catch that is fish rather than old boots. A huge net has high recall and low precision; a tiny spear has high precision and low recall.

Which one matters depends on what a mistake costs:

| Task | A miss (FN) costs | A false alarm (FP) costs | Favour |
|---|---|---|---|
| cancer screening | a missed cancer | an extra, harmless test | **recall** |
| spam filter (positive = spam) | one spam in the inbox | a real email lost in the spam folder | **precision** |
| fraud detection | money lost | a phone call to the customer | mostly recall, within a review budget |

### F1: one number for both

To rank models with a single number, the **F1 score** combines the two with the **harmonic mean**:

$$
F_1 = \frac{2\cdot \text{precision}\cdot\text{recall}}{\text{precision} + \text{recall}} = \frac{2 \times 0.286 \times 0.800}{0.286 + 0.800} = 0.421 .
$$

The harmonic mean is pulled towards the **smaller** of the two. A model with precision 1.0 and recall 0.01 (it flags one sure case and nothing else) has an ordinary average of 0.505 but $F_1 = 2\times1\times0.01/1.01 = 0.020$. You can't hide a terrible recall behind a perfect precision.

### Other names you will meet

Different fields named the same ratios differently. Using the fraud numbers:

| Name | Formula | Value | Also called |
|---|---|---|---|
| recall | TP / (TP + FN) | 0.800 | **sensitivity**, **true positive rate (TPR)**, hit rate |
| specificity | TN / (TN + FP) | 0.980 | true negative rate |
| false positive rate (FPR) | FP / (FP + TN) | 0.020 | 1 − specificity, false alarm rate |
| precision | TP / (TP + FP) | 0.286 | positive predictive value |

Notice the trap: the false *positive rate* is only 2%, yet 71% of alarms are false. With 99 honest transactions for every fraud, even a 2% false alarm rate produces more false alarms than true ones.

**More than two classes.** Compute precision and recall for each class (that class against the rest), then average. The **macro** average treats every class equally; the **micro** average pools all the counts first, so big classes dominate.

!!! llm "Where this shows up in LLMs"
    - A RAG system's retriever is scored by **Recall@k**: of the passages that answer the question, how many are in the top $k$ results ([§26.8](../applied/rag.md#268-evaluating-rag)). If the answer isn't retrieved, the LLM can't use it.
    - Safety classifiers that screen prompts and outputs ([§29.8](../applied/production.md#298-safety-security-and-governance)) face exactly this trade-off: every refused harmless request is a false positive, every harmful output let through is a false negative.

!!! question "Check yourself"
    1. A model flags 50 cases; 40 are real positives. There are 200 real positives in total. What are precision and recall?
    2. Precision 0.5 and recall 0.5. What is $F_1$?
    3. For a smoke alarm (positive = fire), which matters more?

??? success "Answers"
    1. Precision $= 40/50 = 0.8$. Recall $= 40/200 = 0.2$.
    2. $2\times0.5\times0.5/1.0 = 0.5$. When the two are equal, $F_1$ equals them.
    3. Recall. A missed fire is a disaster; burnt toast setting off the alarm is an annoyance.

---

## ML5.4 The decision threshold

**The model gives a score; you choose where to cut. Every threshold gives a different confusion matrix, so a different precision and recall.**

A logistic regression ([ML3](classification.md)) outputs a probability $p$ that the case is positive. The rule "say yes if $p \ge 0.5$" is a choice, not a law. Drag the threshold in the [figure at the top](#ml5-evaluating-models):

| Move the threshold… | Fewer or more flags? | Precision | Recall |
|---|---|---|---|
| **up** (e.g. 0.5 → 0.8) | fewer, only the confident cases | goes up | goes down |
| **down** (e.g. 0.5 → 0.2) | more, even the doubtful cases | goes down | goes up |

There is no free lunch: on the same model, you trade one against the other.

### Choosing the threshold from costs

If you know what each mistake costs, you can compute the best threshold. Say a missed fraud costs \$500 and checking a false alarm costs \$5. For a transaction with fraud probability $p$:

- **Flag it:** you pay \$5 if it's honest, which happens with probability $1-p$. Expected cost $5(1-p)$.
- **Let it through:** you pay \$500 if it's fraud, probability $p$. Expected cost $500p$.

Flag it when letting it through is more expensive:

$$
500p > 5(1-p) \iff p > \frac{5}{5 + 500} = 0.0099 .
$$

In general, with $c_\text{FP}$ the cost of a false alarm and $c_\text{FN}$ the cost of a miss, the best threshold is

$$
t^* = \frac{c_\text{FP}}{c_\text{FP} + c_\text{FN}} .
$$

Equal costs give $t^* = 0.5$, the usual default. Here a miss costs 100 times more, so the model should flag anything above about 1%.

!!! warning "Two conditions"
    This formula only works if the model's probabilities are **calibrated** (when it says 1%, it really is 1%): that's [ML5.6](#ml56-calibration-does-80-mean-80). And choose the threshold on **validation** data, never on the test set, or your test score is no longer an honest estimate ([ML4](generalization.md)).

!!! question "Check yourself"
    1. You raise the threshold from 0.5 to 0.9. Can recall go up?
    2. A false alarm and a miss cost the same. What threshold does the cost formula give?

??? success "Answers"
    1. No. A higher threshold flags a subset of what was flagged before, so TP can only stay the same or drop, while the number of real positives is fixed.
    2. $t^* = c/(c + c) = 0.5$.

---

## ML5.5 ROC curves and AUC

**The ROC curve shows every threshold at once: the share of positives you catch (TPR) against the share of negatives you falsely flag (FPR).**

"ROC" stands for *receiver operating characteristic*, a name inherited from radar signal detection. The idea is simple. Slide the threshold from high to low. Each position gives one pair (FPR, TPR); plot them all.

!!! example "Worked example: an ROC curve by hand"
    Six test cases. Three are positive, with scores 0.9, 0.7, 0.4. Three are negative, with scores 0.6, 0.3, 0.2. Lower the threshold one score at a time:

    | Threshold (flag if score ≥) | Flagged | TPR = caught / 3 | FPR = false alarms / 3 |
    |---|---|---|---|
    | above 0.9 | nothing | 0 | 0 |
    | 0.9 | 0.9 | 1/3 | 0 |
    | 0.7 | 0.9, 0.7 | 2/3 | 0 |
    | 0.6 | … + 0.6 (a negative) | 2/3 | 1/3 |
    | 0.4 | … + 0.4 | 1 | 1/3 |
    | 0.3 | … + 0.3 (a negative) | 1 | 2/3 |
    | 0.2 | everything | 1 | 1 |

    Each positive moves the curve **up** by 1/3, each negative moves it **right** by 1/3. Join the points: the area under this staircase is $8/9 = 0.889$.

The **area under the curve (AUC)** has a beautiful meaning:

!!! key "Key idea"
    **AUC is the probability that a randomly chosen positive gets a higher score than a randomly chosen negative.** In the example there are $3\times3 = 9$ (positive, negative) pairs, and the positive wins in 8 of them (only 0.4 < 0.6 loses). So AUC $= 8/9$.

```python
import numpy as np

pos = np.array([0.9, 0.7, 0.4])        # scores of the actual positives
neg = np.array([0.6, 0.3, 0.2])        # scores of the actual negatives

wins = (pos[:, None] > neg[None, :])   # 3×3 table: does positive i beat negative j?
print(wins.astype(int))
# [[1 1 1]
#  [1 1 1]
#  [0 1 1]]
print(wins.mean())                     # 0.8888888888888888   the AUC
```

(Ties count as half a win. Libraries such as scikit-learn's `roc_auc_score` compute the same number, faster.)

<div class="fig" data-fig="ml5-roc"></div>

How to read it:

| AUC | Meaning |
|---|---|
| 1.0 | perfect ranking: every positive scores above every negative |
| 0.5 | a coin flip: the curve lies on the diagonal |
| below 0.5 | worse than random: flip the model's answers |

- AUC measures **ranking**, not any single threshold. It's the usual way to compare classifiers before choosing a threshold.
- The ROC curve does **not** change when positives become rarer (TPR and FPR are each computed within one class). Set *Positives* to 1% in the figure and see.
- That is also its weakness. With rare positives, a tiny FPR can still mean most alarms are false, as in the fraud example. The **precision–recall curve** on the right does change: it drops. For rare-positive problems, look at precision–recall too ([Saito & Rehmsmeier, 2015](https://doi.org/10.1371/journal.pone.0118432)).

!!! question "Check yourself"
    1. A model's AUC is 0.5. What does that say about its scores?
    2. Positives score 0.8 and 0.3; negatives score 0.5 and 0.1. What is the AUC?

??? success "Answers"
    1. A random positive outscores a random negative only half the time: the scores carry no information about the class.
    2. Pairs: (0.8, 0.5) win, (0.8, 0.1) win, (0.3, 0.5) loss, (0.3, 0.1) win. AUC $= 3/4 = 0.75$.

---

## ML5.6 Calibration: does 80% mean 80%?

**A model is calibrated if its probabilities can be taken at face value: of all the cases where it says 80%, about 80% really are positive.**

Ranking well (high AUC) and being calibrated are different things. A model can put every positive above every negative and still say "99%" when it should say "70%". Calibration matters whenever you *use* the probability: the cost threshold of [ML5.4](#ml54-the-decision-threshold), deciding when to hand a case to a human, or combining several models.

**How to check it: a reliability diagram.**

1. Group the test predictions into bins by confidence: 0–10%, 10–20%, …, 90–100%.
2. In each bin, compare the **average confidence** with the **fraction that were actually positive**.
3. Plot one point per bin. A calibrated model's points sit on the diagonal.

<div class="fig" data-fig="ml5-calibration"></div>

At $T = 1$ this toy model is **overconfident**. The readout shows that when it says 90–100% (97% on average), it is right only 83% of the time. Its points bend away from the diagonal: too high at the top, too low at the bottom.

The figure's summary number is the **expected calibration error (ECE)**: the average gap between confidence and reality, weighting each bin by how many predictions fall in it:

$$
\text{ECE} = \sum_{\text{bins } b} \frac{n_b}{n}\,\big|\,\text{confidence}_b - \text{accuracy}_b\,\big| ,
$$

where $n_b$ is the number of predictions in bin $b$ and $n$ the total.

!!! example "Worked example: ECE with two bins"
    1,000 predictions. 200 of them have confidence around 0.95, and 80% of those are positive: gap $0.15$. The other 800 have confidence around 0.30, and 30% are positive: gap $0$.

    $$
    \text{ECE} = \tfrac{200}{1000}\times0.15 + \tfrac{800}{1000}\times0 = 0.03 .
    $$

### The fix: temperature scaling

Recall from [ML3](classification.md) that the model computes a **logit** $z$ and outputs $\sigma(z)$. **Temperature scaling** divides the logit by one number $T$ before the sigmoid (or softmax):

$$
p = \sigma(z / T) .
$$

- $T > 1$ pulls every probability towards 50%: less confident.
- $T < 1$ pushes them towards 0 or 1: more confident.
- The order of the scores doesn't change, so accuracy and AUC don't change either.

Pick $T$ on validation data (the value that minimizes cross-entropy). Raise $T$ in the figure until the dots sit on the diagonal: ECE and cross-entropy drop together. [Guo et al. (2017)](https://arxiv.org/abs/1706.04599) found that modern deep networks are typically overconfident, and that this one-parameter fix works remarkably well.

!!! llm "Where this shows up in LLMs"
    - The **temperature** you set when sampling from an LLM is this same division of the logits ([§18.3](../inference/decoding.md#183-temperature)).
    - Pretrained LLMs are well calibrated on multiple-choice questions: when they put 70% on an answer, they're right about 70% of the time ([Kadavath et al., 2022](https://arxiv.org/abs/2207.05221)). Cross-entropy training rewards honest probabilities ([§4.10](../math/information-theory.md#410-temperature-label-smoothing-and-entropy-in-practice)).
    - Post-training (RLHF) makes them noticeably **less** calibrated ([GPT-4 technical report](https://arxiv.org/abs/2303.08774), Fig. 8). So treat a chat model's token probabilities as a signal, not an exact confidence ([§18.9](../inference/decoding.md#189-log-probabilities-as-a-tool)).

!!! question "Check yourself"
    1. Of 100 cases where a model said 0.9, 60 were positive. Overconfident or underconfident?
    2. Does temperature scaling change which class the model predicts at threshold 0.5?

??? success "Answers"
    1. Overconfident: it claimed 90% but was right 60% of the time.
    2. No. $\sigma(z/T) \ge 0.5$ exactly when $z \ge 0$, whatever $T > 0$ is. Only the confidence changes.

---

## ML5.7 How much can you trust a test score?

**A test score is measured on a sample, so it is noisy. With $n$ test examples, an accuracy wobbles by roughly $\pm 1/\sqrt{n}$.**

Score the same model on two different random test sets of 100 questions and you will get two different accuracies. The figure shows 30 such test sets:

<div class="fig" data-fig="ml5-test-noise"></div>

At $n = 100$ and a true accuracy of 80%, the measured scores range over about 15 points. At $n = 10{,}000$ they agree to within about a point.

!!! recall "Refresher: standard deviation and the 95% rule"
    The **standard deviation** measures how far values typically land from their average ([M7](../essentials/statistics.md)). For anything shaped like a bell curve (a normal distribution), about **95%** of values fall within **1.96 standard deviations** of the mean. That's where the 1.96 below comes from.

**The formula.** Treat each test question as a coin flip that comes up "correct" with probability $p$, the model's true accuracy. The measured accuracy $\hat p$ (read "p-hat", an estimate of $p$) is the average of $n$ such flips. Its standard deviation, called the **standard error**, is

$$
\text{SE} = \sqrt{\frac{p(1-p)}{n}} ,
$$

and the 95% interval is $\hat p \pm 1.96\,\text{SE}$ (using $\hat p$ in place of the unknown $p$).

- $p(1-p)$ is the variance of one correct/incorrect outcome ([M6](../essentials/probability.md)).
- Averaging $n$ independent outcomes divides the variance by $n$, so the standard deviation by $\sqrt{n}$.

!!! example "Worked example: 85% on 200 questions"
    **Step 1 · Standard error.** $\sqrt{0.85\times0.15/200} = \sqrt{0.0006375} = 0.0252$.

    **Step 2 · Margin.** $1.96\times0.0252 = 0.049$, about **±5 points**.

    **Step 3 · Interval.** $0.85\pm0.049$, so the true accuracy is plausibly anywhere from **80% to 90%**.

    A second model scoring 87% on the same 200 questions is not clearly better.

### How many test examples do you need?

Solve the margin formula for $n$: to get a margin of $\pm m$, you need $n = 1.96^2\,p(1-p)/m^2$.

| Desired margin | $n$ at $p = 0.8$ | $n$ at $p = 0.5$ (the worst case) |
|---|---|---|
| ±5 points | 246 | 385 |
| ±2 points | 1,537 | 2,401 |
| ±1 point | 6,147 | 9,604 |

!!! key "Key idea"
    **Halving the margin takes four times as many examples**, because the margin shrinks like $1/\sqrt{n}$. A test set of a few hundred examples can only detect big differences.

A quick simulation shows the wobble directly:

```python
import numpy as np

rng = np.random.default_rng(0)
true_acc = 0.80
for n in [100, 1000, 10000]:
    # score the same model on 5 different random test sets of n questions
    scores = rng.binomial(n, true_acc, size=5) / n
    margin = 1.96 * np.sqrt(true_acc * (1 - true_acc) / n)
    print(n, scores, f"±{margin:.3f}")
# 100 [0.79 0.83 0.87 0.88 0.76] ±0.078
# 1000 [0.808 0.826 0.821 0.817 0.814] ±0.025
# 10000 [0.7963 0.7954 0.8042 0.7978 0.804 ] ±0.008
```

Two more habits protect you from fooling yourself:

- **Compare models on the same questions.** Much of the noise is "which questions happened to be in the test set", and it's shared by both models. A paired comparison cancels it ([§29.4](../applied/production.md#294-the-statistics-of-evals) shows how).
- **A test set gets used up.** If you try 50 ideas and keep the one with the best test score, that score is optimistic: some of the win is luck. Choose on validation data and look at the test set once, at the end ([ML4](generalization.md)).

!!! llm "Where this shows up in LLMs"
    LLM benchmarks are test sets, and many are small: a few hundred questions. A model going from 85% to 87% on 200 questions is within the noise. [§29.4](../applied/production.md#294-the-statistics-of-evals) applies exactly this standard error to LLM evals, with paired tests and sample-size planning; [Miller (2024)](https://arxiv.org/abs/2411.00640) argues every eval result should come with error bars.

!!! question "Check yourself"
    1. A test set has 400 questions. Roughly how big is the 95% margin at 50% accuracy?
    2. You want a margin 3 times smaller. How many more test examples do you need?

??? success "Answers"
    1. $1.96\sqrt{0.25/400} = 1.96\times0.025 = 0.049$: about ±5 points. (The rule of thumb $1/\sqrt{n} = 1/20$ gives the same.)
    2. $3^2 = 9$ times as many.

---

## ML5.8 Metrics for regression { .optional }

When the model predicts a number (a price, a temperature), there is no confusion matrix. Measure the size of the errors instead. Five house prices, in thousands of dollars:

| | | | | | |
|---|---|---|---|---|---|
| true $y$ | 200 | 250 | 300 | 350 | 400 |
| predicted $\hat y$ | 210 | 240 | 330 | 340 | 390 |
| error $y - \hat y$ | −10 | 10 | −30 | 10 | 10 |

| Metric | Formula | Here | Meaning |
|---|---|---|---|
| MAE (mean absolute error) | average of $\lvert y - \hat y\rvert$ | 14.0 | the typical miss, in dollars (thousands) |
| RMSE (root mean squared error) | $\sqrt{\text{average of } (y - \hat y)^2}$ | 16.1 | like MAE, but big misses count extra |
| $R^2$ | $1 - \dfrac{\sum (y-\hat y)^2}{\sum (y - \bar y)^2}$ | 0.948 | share of the variation explained: 1 is perfect, 0 is no better than always predicting the average $\bar y$ |

Change the last prediction from 390 to 300 (one bad miss of 100): MAE rises to 32.0, RMSE to 47.3, and $R^2$ falls to 0.552. RMSE reacts more because it squares the errors. Use MAE when an occasional big miss is no worse than several small ones, RMSE when big misses are especially bad.

---

## Key takeaways

- The **confusion matrix** (TP, FN, FP, TN) is the raw material of every classification metric.
- **Accuracy** misleads when one class is rare: always compare it with the "predict the majority class" baseline.
- **Precision** = of the alarms, how many were real; **recall** = of the real cases, how many were caught. **F1** is their harmonic mean and punishes a weak side.
- The **threshold** is your choice. Raising it trades recall for precision. With calibrated probabilities, the best threshold is $c_\text{FP}/(c_\text{FP} + c_\text{FN})$.
- The **ROC curve** plots TPR against FPR over all thresholds. **AUC** is the probability that a random positive outscores a random negative. For rare positives, also check the precision–recall curve.
- **Calibration** asks whether "80%" means 80%. Check it with a reliability diagram; fix it with temperature scaling.
- A test score is an estimate with a margin of about $\pm1.96\sqrt{p(1-p)/n}$. Halving the margin takes 4× the data.

## Practice

1. A screening test on 1,000 patients, 50 of them sick: TP = 45, FN = 5, FP = 95, TN = 855. Compute accuracy, precision, recall, specificity and $F_1$. What accuracy does "everyone is healthy" get?
2. For each task, say whether you would favour precision or recall, and why: (a) flagging possibly fraudulent insurance claims for a human investigator who can check 20 a day; (b) detecting a rare but treatable disease with a cheap follow-up test.
3. Positives score 0.8, 0.6, 0.35; negatives score 0.7, 0.3, 0.2, 0.1. Compute the AUC by counting pairs.
4. A missed tumour is judged 100 times as costly as an unnecessary biopsy. Assuming calibrated probabilities, what threshold should trigger a biopsy?
5. Your model scores 92% on a 400-question test set. Give a 95% interval. How many questions would you need for a margin of ±1 point?
6. A model says "0.9" on 50 test cases, and 30 of them are positive. Is it calibrated on these cases? Would a temperature above or below 1 help?

??? success "Solutions"
    1. Accuracy $= (45 + 855)/1000 = 0.900$. Precision $= 45/140 = 0.321$. Recall $= 45/50 = 0.900$. Specificity $= 855/950 = 0.900$. $F_1 = 2\times0.321\times0.9/(0.321 + 0.9) = 0.474$. "Everyone is healthy" gets $950/1000 = 0.950$: higher accuracy than the real test, and useless. Note that two thirds of positive results are false alarms, even though the test is "90% accurate" in every other sense.
    2. (a) Precision: the investigator's time is the bottleneck, so the 20 flagged claims should be as likely as possible to be real fraud. (b) Recall: a missed case is serious and a false alarm only costs a cheap extra test.
    3. Pairs: 0.8 beats all four negatives (4); 0.6 beats 0.3, 0.2, 0.1 but not 0.7 (3); 0.35 beats 0.3, 0.2, 0.1 (3). Total $10$ of $3\times4 = 12$ pairs: AUC $= 0.833$.
    4. $t^* = c_\text{FP}/(c_\text{FP} + c_\text{FN}) = 1/(1 + 100) = 0.0099$: biopsy whenever the probability exceeds about 1%.
    5. SE $= \sqrt{0.92\times0.08/400} = 0.0136$; margin $= 1.96\times0.0136 = 0.027$. Interval: about 89.3% to 94.7%. For ±1 point: $n = 1.96^2\times0.92\times0.08/0.01^2 = 2{,}828$ questions.
    6. No: it says 90% but is right $30/50 = 60\%$ of the time, so it is overconfident. A temperature **above** 1 softens its probabilities towards 50%. (With only 50 cases, the 60% itself has a margin of about ±14 points, but the gap to 90% is far larger than that.)

## Go deeper

!!! deeper "Optional: for the curious"
    - **On this site:** [§29.4 The statistics of evals](../applied/production.md#294-the-statistics-of-evals) (paired tests, sample sizes, repeated sampling for LLMs) · [§3.6 Law of large numbers and CLT](../math/probability.md#36-law-of-large-numbers-clt-and-monte-carlo) (why test scores are bell-shaped) · [§4.10 Calibration](../math/information-theory.md#410-temperature-label-smoothing-and-entropy-in-practice) (why cross-entropy rewards honest probabilities).
    - **Math in Depth:** [Statistical inference](../math-in-depth/statistics/inference.md) (confidence intervals, hypothesis tests and A/B tests, in full).
    - **Book:** James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/), Ch. 4 (the confusion matrix, thresholds and ROC curves, in a worked credit-card default example).
    - **Reference:** scikit-learn user guide, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) and [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html): every metric on this page, with code.
    - **Read:** T. Fawcett, [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010) (2006), the classic tutorial.

## References

- T. Fawcett, [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010), *Pattern Recognition Letters* 27 (2006).
- T. Saito and M. Rehmsmeier, [The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets](https://doi.org/10.1371/journal.pone.0118432), *PLoS ONE* (2015).
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), ICML 2017.
- S. Kadavath et al., [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) (2022).
- OpenAI, [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) (2023).
- E. Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024).
