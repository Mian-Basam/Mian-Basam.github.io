---
layout: post
title: "Laplace Smoothing and the Zero-Count Problem in Naive Bayes (Part 6)"
date: 2026-12-03 10:06:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, laplace-smoothing, python]
description: A beginner-friendly explanation of why one unseen word can wipe out a whole class in Naive Bayes, and how Laplace (add-one) smoothing fixes it, with tables, charts and Python code.
series: text-classification-bayesian-networks
---

Naive Bayes has one famous weakness. If a word **never** appeared in a class during training, the model treats that word as **impossible** for that class. And one "impossible" word wipes out everything else. The fix is called **Laplace smoothing**, and it's one line of maths.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`06_laplace_smoothing.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/06_laplace_smoothing.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 6 of 13

<!-- -->

> **Before you start:** You should know how Naive Bayes learns word probabilities by counting (Part 4): P(word \| class) = count of the word in that class ÷ total words in that class.
>
> **You will learn:** why a zero count is so dangerous, how "add one to every count" fixes it, and why the fix can even change the final answer.

## The problem, with real numbers

Here's our tiny training set from Part 4, plus a new message to classify:

| # | Words | Class |
|---|---|---|
| 1 | pizza burger pizza | Food |
| 2 | pizza pizza pasta | Food |
| 3 | pizza fries | Food |
| 4 | goal match pizza | Sports |
| Test | **pizza pizza pizza goal match** | ? |

The word "goal" never appears in any Food message. So:

> P(goal \| Food) = 0 / 8 = **0**

Now remember, the Food score is a **multiplication** of one number per word. Anything multiplied by 0 is 0.

> **Example:** Food score = P(Food) × P(pizza\|Food) × P(pizza\|Food) × P(pizza\|Food) × P(goal\|Food) × P(match\|Food)
>
> = 0.75 × 0.625 × 0.625 × 0.625 × **0** × **0** = **0**
>
> Three loud "pizza"s shouting "Food!" make no difference. One zero cancels everything.

![One zero wipes out the product]({{ "/assets/images/text-classification-bayesian-networks/06-zero-veto.png" | relative_url }})
*Without smoothing, one unseen word "vetoes" the whole class.*

In log form it's even worse: log 0 is **minus infinity**, and Python simply crashes.

> **Picture it:** A judge who throws out an entire case because one witness said a word the judge had never heard before. "I've never seen this in my small set of examples" is **not** the same as "this is impossible".

## The fix: Laplace (add-one) smoothing

The idea is wonderfully simple:

> **In plain English:** Pretend every word in the vocabulary appeared **one extra time** in every class. Then no word ever has a count of zero.

As a formula:

> P(w \| c) = ( count(w, c) + 1 ) / ( total words in c + \|V\| )

<!-- -->

> **New word: \|V\| (vocabulary size)**
> The number of different words in the training data (Part 2). Here the vocabulary is {pizza, burger, pasta, fries, goal, match}, so \|V\| = 6.

**Why add \|V\| at the bottom?** We added 1 to each of the \|V\| words, so the total number of words grew by \|V\|. Adding it to the bottom keeps all the probabilities **adding up to exactly 1**, as probabilities must.

> **Example:** Smoothed probabilities for the Food class (8 words, \|V\| = 6, so the bottom is 8 + 6 = 14):
>
> | Word | Count | Raw P(w \| Food) | Laplace P(w \| Food) |
> |---|---|---|---|
> | pizza | 5 | 5/8 = 0.625 | (5+1)/14 = 0.4286 |
> | burger | 1 | 1/8 = 0.125 | (1+1)/14 = 0.1429 |
> | goal | 0 | **0/8 = 0** | (0+1)/14 = 0.0714 |
> | match | 0 | **0/8 = 0** | (0+1)/14 = 0.0714 |

![Raw vs smoothed probabilities]({{ "/assets/images/text-classification-bayesian-networks/06-smoothing.png" | relative_url }})
*Grey: raw fractions, with zeros. Coloured: after Laplace smoothing. No word is impossible any more, and the big values shrink a little.*

> **Key idea:** Smoothing takes a tiny bit of probability from frequent words and gives it to unseen words. That way, one new word can no longer veto a whole class.

## A dial, not just a switch: α (alpha)

Instead of always adding exactly 1, we can add any number **α** (the Greek letter alpha):

> P(w \| c) = (count + α) / (total + α·\|V\|)

- **α = 1** is **Laplace** smoothing (add one).
- **α between 0 and 1** is called **Lidstone** smoothing: a lighter touch.
- **α = 0** means no smoothing at all.
- In scikit-learn, it's one setting: `MultinomialNB(alpha=1.0)`.

Part 7 shows that the choice of α can actually flip the final answer.

## What about words not in the vocabulary at all?

If a new message contains a word that never appeared in **any** training message, say "dragon", it isn't in the vocabulary. We simply **skip** it.

> **In plain English:** We have no evidence about "dragon" either way, so it shouldn't push the score toward Food or Sports.

## The result

| | Food score | Sports score | Prediction |
|---|---|---|---|
| α = 0 (no smoothing) | 0 | 0.00103 | Sports (forced) |
| α = 1 (Laplace) | 0.000301 | 0.000135 | **Food** |

With smoothing, the three "pizza"s finally get a fair hearing, and the answer changes to Food.

> **Quick check:** With Laplace smoothing, what is P(fries \| Sports)? Sports has 3 words, "fries" appears 0 times, \|V\| = 6. *(Answer: (0+1)/(3+6) = 1/9 = 0.111.)*

<!-- -->

> **Recap:**
>
> - A word never seen in a class gets probability 0, and one 0 makes the whole class score 0.
> - **Laplace smoothing:** add 1 to every count, and add \|V\| to the total, so probabilities still add up to 1.
> - **α** controls how much we add: 1 is Laplace, smaller is lighter.
> - Words not in the vocabulary at all are simply skipped.

## Full code

The script prints the raw and smoothed tables side by side, checks each class's smoothed probabilities add up to 1, scores the test message with and without smoothing, and shows that unknown words are skipped.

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
