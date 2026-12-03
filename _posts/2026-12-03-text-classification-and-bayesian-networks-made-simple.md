---
layout: post
title: "Text Classification and Bayesian Networks, Made Simple (Part 1: The Big Picture)"
date: 2026-12-03 10:01:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, bayesian-networks, nlp, python]
description: A beginner-friendly roadmap to text classification with Naive Bayes and reasoning with Bayesian networks, with everyday examples, pictures and a 30-line Python preview.
series: text-classification-bayesian-networks
---

How does your phone know that "WIN a FREE phone NOW" is spam, but "meeting at 10 tomorrow" is not? And how can a computer look at a single clue, like *you were late to class*, and work out the most likely reason?

Both questions have the same answer: **counting, plus one rule from probability called Bayes' rule.** This 13-part series explains the whole story from zero. No heavy maths, lots of pictures, and every number is worked out by hand and then checked with Python.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`01_big_picture.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/01_big_picture.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 1 of 13

## What this series covers

The series has two halves.

![Series roadmap]({{ "/assets/images/text-classification-bayesian-networks/01-series-roadmap.png" | relative_url }})
*The 13 parts at a glance. The first half teaches a computer to read; the second teaches it to reason about causes.*

**Half 1: Teach a computer to read.** We turn messages into numbers (bag of words, TF-IDF), then sort them with **Multinomial Naive Bayes**, the classic spam filter. Along the way we fix two practical problems: tiny numbers that disappear inside a computer (solved with logs) and words the model has never seen (solved with Laplace smoothing).

**Half 2: Reason about causes.** We meet **Bayesian networks**: pictures of what causes what. They let us go backwards from a clue ("I'm late") to its likely cause ("traffic jam?"), and they explain a surprising effect called **explaining away**.

## The one idea underneath everything: Bayes' rule

Before we start, let's make sure the core idea is clear. Bayes' rule says:

> **new belief ∝ how well the evidence fits × old belief**
>
> P(c \| x) ∝ P(x \| c) · P(c)

![Bayes' rule in one picture]({{ "/assets/images/text-classification-bayesian-networks/01-bayes-rule.png" | relative_url }})
*Old belief times how well the clue fits gives the new belief, up to a constant.*

Let's read each part in plain words:

| Symbol | Name | Plain meaning | Spam example |
|---|---|---|---|
| P(c) | prior | How common the class is before you look at the message | Half of all messages are spam |
| P(x \| c) | likelihood | If the class were c, how likely is this message? | Spam often says "free" |
| P(c \| x) | posterior | What we believe after reading the message | This one is 98.6% spam |

The symbol **∝** means "proportional to". In practice we compute the right-hand side for every class, then divide each result by their total so they add up to 1.

> **Picture it:** A doctor hears "fever". Before that, flu was not very likely (prior). But fever fits flu very well (likelihood). Multiply the two and flu becomes the leading suspect (posterior).

## A quick recap of Naive Bayes

**Naive Bayes** applies Bayes' rule to a list of features x₁, x₂, … and makes one bold, "naive" assumption: once you know the class, the features don't affect each other. That lets us multiply simple per-feature probabilities:

> ŷ = argmax over c of P(c) · Π P(xⱼ \| c)

*argmax* just means "the class that gives the biggest value". Training is nothing more than **counting**. But counting has a weakness: if one count is zero, the whole product becomes zero. Fixing that is one of the goals of this series (Part 6).

## What you will be able to do by the end

1. Turn text into numbers with tokens, a vocabulary and bag-of-words vectors.
2. Explain Multinomial Naive Bayes and why we use log-probabilities.
3. Apply Laplace (add-one) smoothing and explain the zero-frequency problem.
4. Classify a message **by hand** with Multinomial Naive Bayes.
5. Define a Bayesian network (a DAG plus small tables called CPTs) and write its joint probability.
6. Do simple inference by enumeration and explain "explaining away".

## The whole week in one minute

> **Key idea:** Count the words in a message (bag of words). For each class, add up how typical each word is for that class (in logs, to stay safe), plus how common the class is. Add one to every count so no word is ever "impossible". The highest score wins.
>
> A **Bayesian network** generalises this: draw an arrow for each direct influence, give each circle a small table, and the joint probability is the product of those tables.

## The data we'll use

Everything in the series uses small, everyday data so you can check every number with a pen:

- **Short phone messages** (spam vs normal) for the spam filter.
- **A Food vs Sports quiz**: "pizza burger pizza" is Food, "goal match pizza" is Sports. This is the classic textbook China/Japan example with friendlier words; every number is the same.
- **A "late to class" story** with three yes/no facts: Overslept, Traffic jam, Late.

## Set up Python once

{% raw %}
```bash
pip install numpy pandas scikit-learn matplotlib pgmpy
```
{% endraw %}

pgmpy 1.0 and later needs Python 3.10 or newer. Any editor works: VS Code, Jupyter Notebook or Spyder.

## Full code

This preview runs both halves of the series in about 30 lines. Don't worry if some of it looks new; each part of it gets its own post.

{% raw %}
```python
"""
Part 1 - The big picture.
A 30-line preview of everything in this series:
  half 1: turn messages into word counts and classify them with Naive Bayes
  half 2: describe "what causes what" with a tiny Bayesian network
Run:  python 01_big_picture.py
"""
from itertools import product

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------- Half 1: text classification ----------
messages = ["win a free phone now", "free money claim now",      # spam
            "meeting at 10 tomorrow", "see you at the meeting"]  # normal
labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()            # text -> word counts (bag of words)
X = vectorizer.fit_transform(messages)
model = MultinomialNB(alpha=1.0)          # Naive Bayes with Laplace smoothing
model.fit(X, labels)

new = ["free phone money", "meeting tomorrow"]
for text, label in zip(new, model.predict(vectorizer.transform(new))):
    print(f"{text!r:22} -> {label}")

# ---------- Half 2: a Bayesian network ----------
# Overslept (O) and Traffic jam (T) can each make you Late (L).
P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.80,
       (True, False): 0.90, (True, True): 0.99}

def joint(o, t, late=True):
    p = P_L[(o, t)]
    return P_O[o] * P_T[t] * (p if late else 1 - p)

p_late = sum(joint(o, t) for o, t in product([True, False], repeat=2))
p_traffic_and_late = sum(joint(o, True) for o in [True, False])
print("P(traffic jam | you are late) =", round(p_traffic_and_late / p_late, 3))
```
{% endraw %}

**Output:**

{% raw %}
```text
'free phone money'     -> spam
'meeting tomorrow'     -> ham
P(traffic jam | you are late) = 0.603
```
{% endraw %}

The first two lines are a tiny spam filter at work. The last line says: if you are late, there is about a 60% chance there was a traffic jam, up from 20% before you knew you were late. By Part 10 you will be able to compute that 0.603 by hand.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. **Text Classification and Bayesian Networks, Made Simple** (you are here)
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

[Next: Part 2]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }}) →
