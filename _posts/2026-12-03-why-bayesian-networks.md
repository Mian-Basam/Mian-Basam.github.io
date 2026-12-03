---
layout: post
title: "Why Do We Need Bayesian Networks? (Part 9)"
date: 2026-12-03 10:09:00 +0500
categories: [Machine Learning]
tags: [machine-learning, bayesian-networks, probability, python]
description: Why a full joint probability table explodes with more variables, how Bayesian networks keep only the influences that exist, and how Naive Bayes fits in, with a parameter-counting script.
series: text-classification-bayesian-networks
---

Naive Bayes makes one big assumption: once you know the class, **all features ignore each other**. That's fine for spam filtering. But the real world is more connected. Oversleeping and a traffic jam can each make you late. Rain changes whether the sprinkler runs, and both make the grass wet. We need a tool that can describe these richer links. That tool is the **Bayesian network**.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`09_why_bayesian_networks.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/09_why_bayesian_networks.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 9 of 13

## Option 1: write down everything (the full joint table)

The most complete description of some yes/no variables is the **full joint probability table**: one probability for **every combination** of values.

With 3 variables (Overslept, Traffic, Late) there are 2 × 2 × 2 = **8** combinations:

| Overslept | Traffic | Late | probability |
|---|---|---|---|
| no | no | no | ? |
| no | no | yes | ? |
| … | … | … | … |
| yes | yes | yes | ? |

Since all 8 probabilities must add up to 1, the last one is fixed by the others, so we need **2³ − 1 = 7** numbers. Fine.

But **n** yes/no variables have **2ⁿ** combinations, so we need **2ⁿ − 1** numbers:

| Variables n | Full table needs |
|---|---|
| 10 | 1,023 |
| 20 | 1,048,575 |
| 30 | **1,073,741,823** |

Over a billion numbers for 30 variables. Nobody can estimate that many from data, or even store them comfortably.

## Option 2: write down only the influences that exist

In most real problems, each variable is **directly** affected by only a few others. Your lateness depends on oversleeping and traffic, not on the weather in another city.

A **Bayesian network** keeps exactly those direct influences, as arrows, and gives each variable a small table that depends only on the variables pointing at it.

If every variable has **at most 2 parents**, each yes/no node needs at most 2² = 4 numbers. For 30 variables that's about **115 numbers instead of over a billion**.

![Parameter growth]({{ "/assets/images/text-classification-bayesian-networks/09-parameter-growth.png" | relative_url }})
*Numbers needed to describe n yes/no variables (log scale). The full table explodes; the network stays small.*

> **Key idea:** A Bayesian network is a compressed joint probability table. It stores the same information, but only for the influences that actually exist.

## Naive Bayes is already a (tiny) Bayesian network

Here's a nice surprise: you've been using a Bayesian network since Part 4.

![Naive Bayes vs a general Bayesian network]({{ "/assets/images/text-classification-bayesian-networks/09-nb-vs-bn.png" | relative_url }})
*Left: Naive Bayes has one arrow from the class to each feature, and no links between features. Right: a general Bayesian network can have any sensible arrows.*

Naive Bayes is the special case where the class points at every feature and features never point at each other. Bayesian networks simply let us draw **more** arrows when the problem needs them.

## Where this goes next

- **Part 10** gives the formal definition (DAGs and CPTs) and answers questions like "I'm late; was there a traffic jam?"
- **Part 11** shows the surprising effect called **explaining away**.
- **Part 12** builds everything in Python with pgmpy.

## Full code

The script counts the numbers needed by a full table vs a Bayesian network for growing n, and lists all 8 rows of the 3-variable joint table.

{% raw %}
```python
"""
Part 9 - Why Bayesian networks?
Count how many numbers we must store to describe n yes/no variables:
  full joint table      : 2**n - 1
  Bayesian network      : sum over nodes of 2**(number of parents)
Run:  python 09_why_bayesian_networks.py
"""
from itertools import product


def full_joint_size(n):
    """One probability per combination, minus 1 because they must sum to 1."""
    return 2 ** n - 1


def bn_size(n, max_parents=2):
    """Each yes/no node needs one number per combination of its parents' values.
    Node i can have at most min(i, max_parents) parents (earlier nodes only, so no loops)."""
    return sum(2 ** min(i, max_parents) for i in range(n))


print(f"{'n':>3} {'full joint table':>18} {'BN (<= 2 parents)':>18}")
for n in [3, 5, 10, 20, 30]:
    print(f"{n:>3} {full_joint_size(n):>18,} {bn_size(n):>18,}")
print()

# ---------- The full joint table really is a list of every combination ----------
names = ["Overslept", "Traffic", "Late"]
rows = list(product([False, True], repeat=len(names)))
print(f"A full joint table over {names} has {len(rows)} rows:")
for r in rows:
    print("  ", dict(zip(names, r)))
print("We only need", full_joint_size(3), "of them; the last is 1 minus the rest.")
print("The 'late to class' network needs 1 + 1 + 4 =", 1 + 1 + 4, "numbers.")
```
{% endraw %}

**Output:**

{% raw %}
```text
  n   full joint table  BN (<= 2 parents)
  3                  7                  7
  5                 31                 15
 10              1,023                 35
 20          1,048,575                 75
 30      1,073,741,823                115

A full joint table over ['Overslept', 'Traffic', 'Late'] has 8 rows:
   {'Overslept': False, 'Traffic': False, 'Late': False}
   {'Overslept': False, 'Traffic': False, 'Late': True}
   {'Overslept': False, 'Traffic': True, 'Late': False}
   {'Overslept': False, 'Traffic': True, 'Late': True}
   {'Overslept': True, 'Traffic': False, 'Late': False}
   {'Overslept': True, 'Traffic': False, 'Late': True}
   {'Overslept': True, 'Traffic': True, 'Late': False}
   {'Overslept': True, 'Traffic': True, 'Late': True}
We only need 7 of them; the last is 1 minus the rest.
The 'late to class' network needs 1 + 1 + 4 = 6 numbers.
```
{% endraw %}

For 3 variables the saving is tiny (7 vs 6 for our network), but for 30 variables it's the difference between impossible and easy.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. **Why Do We Need Bayesian Networks?** (you are here)
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 8]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }}) · [Next: Part 10]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }}) →
