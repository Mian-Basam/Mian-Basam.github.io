---
layout: post
title: "Laplace Smoothing and the Zero-Count Problem in Naive Bayes (Part 6)"
date: 2026-12-03 10:06:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, laplace-smoothing, python]
description: Why a single unseen word can wipe out a whole class in Naive Bayes, and how Laplace (add-one) smoothing fixes it, with tables, charts and Python code.
series: text-classification-bayesian-networks
---

Naive Bayes has one famous weakness. If a word **never** appeared in a class during training, the model treats it as **impossible** for that class, and one impossible word wipes out everything else. The fix is called **Laplace smoothing**, and it is one line of maths.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`06_laplace_smoothing.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/06_laplace_smoothing.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 6 of 13

## The problem, with real numbers

Our tiny training set (from Part 4):

| # | Words | Class |
|---|---|---|
| 1 | pizza burger pizza | Food |
| 2 | pizza pizza pasta | Food |
| 3 | pizza fries | Food |
| 4 | goal match pizza | Sports |
| Test | **pizza pizza pizza goal match** | ? |

"goal" never appears in a Food message, so P(goal \| Food) = 0/8 = **0**.

Because the score is a **product**, that single zero makes the whole Food score 0, no matter how loudly three "pizza"s shout Food. In log form it's even worse: log 0 = **−∞** (and Python just crashes).

![One zero wipes out the product]({{ "/assets/images/text-classification-bayesian-networks/06-zero-veto.png" | relative_url }})
*Without smoothing, one unseen word vetoes the whole class.*

> **Picture it:** A judge who throws out an entire case because one witness said something never heard before. "Never seen in my small training set" is not the same as "impossible".

## Laplace (add-one) smoothing

The idea: **pretend every vocabulary word appeared one extra time in every class.**

> P(w \| c) = ( count(w, c) + 1 ) / ( total words in c + \|V\| )

**Why add \|V\| at the bottom?** We added 1 to each of the \|V\| words, so the total grew by \|V\|. Adding it to the denominator keeps the probabilities **summing to 1**.

For our data, the vocabulary is {pizza, burger, pasta, fries, goal, match}, so **\|V\| = 6**:

| Word | Raw P(w \| Food) | Laplace P(w \| Food) |
|---|---|---|
| pizza | 5/8 = 0.625 | 6/14 = 0.4286 |
| burger | 1/8 = 0.125 | 2/14 = 0.1429 |
| goal | **0/8 = 0** | 1/14 = 0.0714 |
| match | **0/8 = 0** | 1/14 = 0.0714 |

![Raw vs smoothed probabilities]({{ "/assets/images/text-classification-bayesian-networks/06-smoothing.png" | relative_url }})
*Grey: raw fractions with zeros. Coloured: after Laplace smoothing, no word is impossible and the big values shrink a little.*

> **Key idea:** Smoothing takes a little probability from frequent words and gives it to unseen words, so a single new word can no longer veto a class.

## A dial, not just a switch: α

More generally we add a number **α** (alpha) instead of 1:

> P(w \| c) = (count + α) / (total + α\|V\|)

- **α = 1** is **Laplace** smoothing.
- **0 < α < 1** is called **Lidstone** smoothing (a lighter touch).
- In scikit-learn: `MultinomialNB(alpha=1.0)`.

Part 7 shows that the choice of α can actually flip the prediction.

## What about words not in the vocabulary at all?

If a test message contains a word that never appeared in **any** training message (say "dragon"), it isn't in V, and it is simply **ignored**. No training data says anything about it, so it shouldn't push the score either way.

## The result

| | Food score | Sports score | Prediction |
|---|---|---|---|
| α = 0 (no smoothing) | 0 | 0.00103 | Sports (forced) |
| α = 1 (Laplace) | 0.000301 | 0.000135 | **Food** |

With smoothing, three "pizza"s finally get a fair hearing.

## Full code

The script prints raw and smoothed tables side by side, checks each class's smoothed probabilities sum to 1, scores the test message with and without smoothing, and shows that unknown words are skipped.

{% raw %}
```python
"""
Part 6 - Zero counts and Laplace (add-one) smoothing.
  no smoothing : P(w | c) = count(w, c) / total(c)            -> zeros veto a class
  Laplace      : P(w | c) = (count(w, c) + 1) / (total(c) + |V|)
  general      : P(w | c) = (count(w, c) + a) / (total(c) + a|V|)
Run:  python 06_laplace_smoothing.py
"""
import math
from collections import Counter

train = [("pizza burger pizza", "Food"),
         ("pizza pizza pasta", "Food"),
         ("pizza fries", "Food"),
         ("goal match pizza", "Sports")]
classes = ["Food", "Sports"]
vocab = sorted({w for text, _ in train for w in text.split()})
V = len(vocab)

prior = {c: sum(l == c for _, l in train) / len(train) for c in classes}
counts = {c: Counter() for c in classes}
for text, label in train:
    counts[label].update(text.split())
total = {c: sum(counts[c].values()) for c in classes}


def p_word(w, c, alpha):
    return (counts[c][w] + alpha) / (total[c] + alpha * V)


# ---------- Probability tables: raw vs smoothed ----------
print(f"Vocabulary ({V} words):", vocab)
print(f"{'word':8}{'raw Food':>10}{'Laplace Food':>14}{'raw Sports':>12}{'Laplace Sports':>16}")
for w in vocab:
    print(f"{w:8}{p_word(w, 'Food', 0):>10.4f}{p_word(w, 'Food', 1):>14.4f}"
          f"{p_word(w, 'Sports', 0):>12.4f}{p_word(w, 'Sports', 1):>16.4f}")
for c in classes:
    print(f"Sum over vocabulary for {c} (alpha=1): {sum(p_word(w, c, 1) for w in vocab):.4f}")
print()


# ---------- The zero-frequency problem ----------
def product_score(text, c, alpha):
    s = prior[c]
    for w in text.split():
        if w in vocab:                       # unknown words are ignored
            s *= p_word(w, c, alpha)
    return s


test = "pizza pizza pizza goal match"
print(f"Test: {test!r}")
for alpha in [0, 1]:
    scores = {c: product_score(test, c, alpha) for c in classes}
    pred = max(scores, key=scores.get)
    print(f"  alpha={alpha}: Food={scores['Food']:.6f}  Sports={scores['Sports']:.6f}  -> {pred}")

print("\nWhy alpha=0 breaks: P(goal | Food) =", p_word("goal", "Food", 0),
      "-> log of it would be -infinity")

# ---------- Unknown words ----------
print("\n'pizza dragon': 'dragon' is not in the vocabulary, so it is simply skipped:")
print("  Food  =", round(product_score("pizza dragon", "Food", 1), 4),
      "  (same as 'pizza' alone:", round(product_score("pizza", "Food", 1), 4), ")")
```
{% endraw %}

**Output:**

{% raw %}
```text
Vocabulary (6 words): ['burger', 'fries', 'goal', 'match', 'pasta', 'pizza']
word      raw Food  Laplace Food  raw Sports  Laplace Sports
burger      0.1250        0.1429      0.0000          0.1111
fries       0.1250        0.1429      0.0000          0.1111
goal        0.0000        0.0714      0.3333          0.2222
match       0.0000        0.0714      0.3333          0.2222
pasta       0.1250        0.1429      0.0000          0.1111
pizza       0.6250        0.4286      0.3333          0.2222
Sum over vocabulary for Food (alpha=1): 1.0000
Sum over vocabulary for Sports (alpha=1): 1.0000

Test: 'pizza pizza pizza goal match'
  alpha=0: Food=0.000000  Sports=0.001029  -> Sports
  alpha=1: Food=0.000301  Sports=0.000135  -> Food

Why alpha=0 breaks: P(goal | Food) = 0.0 -> log of it would be -infinity

'pizza dragon': 'dragon' is not in the vocabulary, so it is simply skipped:
  Food  = 0.3214   (same as 'pizza' alone: 0.3214 )
```
{% endraw %}

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. **Laplace Smoothing and the Zero-Count Problem in Naive Bayes** (you are here)
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 5]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }}) · [Next: Part 7]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }}) →
