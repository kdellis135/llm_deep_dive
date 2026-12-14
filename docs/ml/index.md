---
seo_title: "Machine Learning Fundamentals: From Linear Regression to Embeddings"
description: "Classical machine learning in seven visual lessons: what ML is, linear and logistic regression, overfitting and validation, evaluation metrics, trees and ensembles, clustering, PCA and embeddings."
---

# ML Fundamentals

**How machines learn from data, before any neural network: seven lessons, about six and a half hours.**

Large language models are machine learning at enormous scale, and almost every idea that makes them work appears first, in a small and visible form, in classical ML: a model with parameters, a loss, gradient descent, the gap between training and test data, honest evaluation, and embeddings. These lessons build those ideas on problems small enough to see in a single picture.

| Lesson | The big idea | Time |
|---|---|---|
| [ML1. What is machine learning?](what-is-ml.md) | learning a program from examples; the training loop; supervised, self-supervised and reinforcement learning | 40 min |
| [ML2. Linear regression](linear-regression.md) | a model, a loss, and gradient descent, end to end on the simplest model | 60 min |
| [ML3. Classification & logistic regression](classification.md) | predicting categories with probabilities; cross-entropy; the softmax output layer every LLM uses | 60 min |
| [ML4. Overfitting, regularization & validation](generalization.md) | doing well on *new* data: the real goal | 60 min |
| [ML5. Evaluating models](evaluation.md) | measuring the right thing: precision, recall, calibration, and how noisy a test set is | 50 min |
| [ML6. The classic toolbox: k-NN, trees & ensembles](classic-models.md) | the models that still win on spreadsheets and tables | 60 min |
| [ML7. Unsupervised learning: clustering, PCA & embeddings](unsupervised.md) | finding structure without labels; embeddings; self-supervision, the bridge to LLMs | 55 min |

```mermaid
flowchart LR
  ML1[ML1 What is ML] --> ML2[ML2 Linear regression]
  ML2 --> ML3[ML3 Classification]
  ML3 --> ML4[ML4 Generalization]
  ML3 --> ML5[ML5 Evaluation]
  ML4 --> ML6[ML6 Trees & ensembles]
  ML1 --> ML7[ML7 Unsupervised & embeddings]
  ML4 --> NN[Part II · Neural networks]
  ML5 --> NN
  ML7 --> NN
```

!!! prereq "Before you start"
    ML1 needs nothing. From ML2 on, the lessons use [Math Essentials](../essentials/index.md) M1–M5 (vectors, matrices, derivatives, gradient descent), and ML3 onward also uses M6–M8 (probability and cross-entropy). Each lesson's **Before you start** box names the exact lessons.

## Core and optional

ML1–ML5 are core: Part II builds directly on them. In ML6 and ML7, the core is k-NN, decision trees, embeddings and self-supervised learning; sections on support vector machines, naive Bayes, t-SNE/UMAP and anomaly detection are marked **Optional**.

## Courses and books to use alongside

- Google, [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course): short, practical, free.
- James, Witten, Hastie, Tibshirani & Taylor, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF, with Python labs): the standard gentle textbook for this material.
- StatQuest with Josh Starmer, [*Machine Learning*](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) playlist: clear, visual videos on nearly every topic here.
- MIT 6.036, [Introduction to Machine Learning](https://ocw.mit.edu/courses/6-036-introduction-to-machine-learning-fall-2020/), with [lecture videos](https://www.youtube.com/playlist?list=PLxC_ffO4q_rW0bqQB80_vcQB09HOA3ClV) and [notes](https://introml.mit.edu/notes/): a university course covering the same ground and leading into neural networks.
