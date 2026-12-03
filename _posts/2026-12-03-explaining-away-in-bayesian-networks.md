---
layout: post
title: "Explaining Away: How Bayesian Networks Reason About Competing Causes (Part 11)"
date: 2026-12-03 10:11:00 +0500
categories: [Machine Learning]
tags: [machine-learning, bayesian-networks, explaining-away, probability, python]
description: Understand "explaining away" with everyday examples and the textbook sprinkler network, compute every number by hand, and build a small reusable inference engine in Python.
series: text-classification-bayesian-networks
---

Here's a puzzle. Oversleeping and traffic jams have nothing to do with each other. But if you **know you were late**, learning that you overslept makes a traffic jam **less** likely. How can two unrelated things suddenly become linked? This effect is called **explaining away**, and it's one of the most useful ideas in probabilistic reasoning.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`11_explaining_away.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/11_explaining_away.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 11 of 13

## The setup

We use the "late to class" network from Part 10: Overslept → Late ← Traffic jam, with P(O) = 0.1, P(T) = 0.2 and the same CPT for Late.

You are late. Then a friend says: *"you overslept, didn't you?"* How likely is a traffic jam **now**?

## Three numbers tell the whole story

| What we know | P(traffic jam) | How |
|---|---|---|
| Nothing yet | **0.200** | the prior |
| You are late | **0.603** | 0.1638 / 0.2718 (Part 10) |
| Late **and** overslept | **0.216** | 0.0198 / (0.0720 + 0.0198) |

The last line uses only the joint rows with L = yes **and** O = yes (0.0720 for T = no, 0.0198 for T = yes).

Learning about one cause (oversleeping) **explains away** the evidence, so the other cause (traffic) drops right back to roughly where it started.

It works the other way too:

- P(O = yes \| L = yes) = **0.338**
- once you know there was a jam: P(O = yes \| L = yes, T = yes) = 0.0198 / 0.1638 = **0.121**

![Explaining away]({{ "/assets/images/text-classification-bayesian-networks/11-explaining-away.png" | relative_url }})
*Being late makes both causes more likely; confirming one cause makes the other drop sharply.*

> **Picture it:** Your phone is dead. Maybe the battery is empty, maybe the phone is broken. Then a friend says "you left it playing videos all night". Suddenly "broken" looks much less likely, even though nothing changed about the phone.

## Why does this happen?

Before you know you're late, the two causes are **independent**: knowing you overslept tells you nothing about traffic (the code below confirms P(T \| O) = P(T) = 0.2).

But once you **observe their common effect** (being late), the causes start **competing** to explain it. If one cause is confirmed, the other isn't needed any more.

> **Key idea:** Two causes that were independent become linked once their common effect is observed. This pattern (A → C ← B) is called a **v-structure** or **collider**.

## The textbook sprinkler network

The same idea with the classic numbers from the readings. Rain influences whether people switch the sprinkler on (they rarely do when it rains), and both rain and the sprinkler can make the grass wet.

![Sprinkler network]({{ "/assets/images/text-classification-bayesian-networks/11-sprinkler-dag.png" | relative_url }})
*The sprinkler DAG with its CPTs.*

Joint: **P(R, S, W) = P(R) · P(S \| R) · P(W \| S, R)**

The four joint rows with W = yes are:

| R | S | P(R) × P(S \| R) × P(W = yes \| S, R) | Value |
|---|---|---|---|
| yes | yes | 0.2 × 0.01 × 0.99 | 0.00198 |
| yes | no | 0.2 × 0.99 × 0.80 | 0.15840 |
| no | yes | 0.8 × 0.40 × 0.90 | 0.28800 |
| no | no | 0.8 × 0.60 × 0.00 | 0 |

Their sum, P(W = yes), is **0.44838**. Now every question is one division:

| Question | Calculation | Answer |
|---|---|---|
| P(R = yes \| W = yes) | (0.00198 + 0.15840) / 0.44838 | **0.358** |
| P(S = yes) before evidence | 0.8 × 0.4 + 0.2 × 0.01 | **0.322** |
| P(S = yes \| W = yes) | (0.00198 + 0.28800) / 0.44838 | **0.647** |
| P(S = yes \| W = yes, R = yes) | 0.00198 / 0.16038 | **0.012** ← explained away |

![Sprinkler beliefs]({{ "/assets/images/text-classification-bayesian-networks/11-sprinkler-beliefs.png" | relative_url }})
*Wet grass makes the sprinkler likely (0.647); learning it rained explains the wet grass away (0.012).*

## Uses and limits

**Uses:** medical diagnosis (diseases → symptoms), fault diagnosis in machines, spam filtering, risk analysis.

**Limits:** exact inference is hard in large, densely connected networks (enumeration grows like 2ⁿ), so **approximate** methods are used, such as **sampling**: simulate many random worlds and count.

**Where does the graph come from?** It can be drawn by experts or **learned from data** (Part 12 shows learning the tables from data).

## Full code

Instead of hard-coding each formula, this script builds a small **reusable inference engine**: give it parents and CPTs, ask any P(target \| evidence), and it enumerates for you. We use it on both networks.

{% raw %}
```python
"""
Part 11 - Explaining away.
A small, general inference-by-enumeration engine, used on two networks:
  1. Late to class :  Overslept -> Late <- Traffic
  2. Sprinkler     :  Rain -> Sprinkler,  Rain -> Wet <- Sprinkler   (textbook numbers)
Run:  python 11_explaining_away.py
"""
from itertools import product


class BayesNet:
    """Yes/no Bayesian network. cpt[node] maps a tuple of parent values -> P(node = True)."""

    def __init__(self, parents, cpt):
        self.parents, self.cpt = parents, cpt
        self.nodes = list(parents)

    def joint(self, world):
        """P(world) = product over nodes of P(node | its parents)."""
        p = 1.0
        for node in self.nodes:
            key = tuple(world[q] for q in self.parents[node])
            p_true = self.cpt[node][key]
            p *= p_true if world[node] else 1 - p_true
        return p

    def query(self, target, evidence):
        """P(target = True | evidence), by listing every matching world and adding them up."""
        hidden = [n for n in self.nodes if n not in evidence]
        num = den = 0.0
        for values in product([True, False], repeat=len(hidden)):
            world = {**evidence, **dict(zip(hidden, values))}
            p = self.joint(world)
            den += p                       # P(evidence)
            if world[target]:
                num += p                   # P(target = True, evidence)
        return num / den


# ---------- 1. Late to class ----------
late = BayesNet(
    parents={"Overslept": [], "Traffic": [], "Late": ["Overslept", "Traffic"]},
    cpt={"Overslept": {(): 0.1},
         "Traffic": {(): 0.2},
         "Late": {(False, False): 0.05, (False, True): 0.8,
                  (True, False): 0.9, (True, True): 0.99}})

print("LATE TO CLASS")
print("  P(Traffic)                      =", round(late.query("Traffic", {}), 3))
print("  P(Traffic | Late)               =", round(late.query("Traffic", {"Late": True}), 3))
print("  P(Traffic | Late, Overslept)    =",
      round(late.query("Traffic", {"Late": True, "Overslept": True}), 3), " <- explained away")
print("  P(Overslept)                    =", round(late.query("Overslept", {}), 3))
print("  P(Overslept | Late)             =", round(late.query("Overslept", {"Late": True}), 3))
print("  P(Overslept | Late, Traffic)    =",
      round(late.query("Overslept", {"Late": True, "Traffic": True}), 3), " <- explained away")
print("  Without seeing Late, are the causes independent?",
      round(late.query("Traffic", {"Overslept": True}), 3), "==", round(late.query("Traffic", {}), 3))
print()

# ---------- 2. Sprinkler ----------
sprinkler = BayesNet(
    parents={"Rain": [], "Sprinkler": ["Rain"], "Wet": ["Sprinkler", "Rain"]},
    cpt={"Rain": {(): 0.2},
         "Sprinkler": {(False,): 0.4, (True,): 0.01},
         "Wet": {(False, False): 0.0, (False, True): 0.8,
                 (True, False): 0.9, (True, True): 0.99}})

print("SPRINKLER")
print("  P(Rain | Wet)                   =", round(sprinkler.query("Rain", {"Wet": True}), 3))
print("  P(Sprinkler)                    =", round(sprinkler.query("Sprinkler", {}), 3))
print("  P(Sprinkler | Wet)              =", round(sprinkler.query("Sprinkler", {"Wet": True}), 3))
print("  P(Sprinkler | Wet, Rain)        =",
      round(sprinkler.query("Sprinkler", {"Wet": True, "Rain": True}), 3), " <- explained away")
```
{% endraw %}

**Output:**

{% raw %}
```text
LATE TO CLASS
  P(Traffic)                      = 0.2
  P(Traffic | Late)               = 0.603
  P(Traffic | Late, Overslept)    = 0.216  <- explained away
  P(Overslept)                    = 0.1
  P(Overslept | Late)             = 0.338
  P(Overslept | Late, Traffic)    = 0.121  <- explained away
  Without seeing Late, are the causes independent? 0.2 == 0.2

SPRINKLER
  P(Rain | Wet)                   = 0.358
  P(Sprinkler)                    = 0.322
  P(Sprinkler | Wet)              = 0.647
  P(Sprinkler | Wet, Rain)        = 0.012  <- explained away
```
{% endraw %}

Every number matches the hand calculations above.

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
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. **Explaining Away: How Bayesian Networks Reason About Competing Causes** (you are here)
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 10]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }}) · [Next: Part 12]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }}) →
