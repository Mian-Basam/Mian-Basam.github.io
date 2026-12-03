---
layout: post
title: "Bayesian Networks: DAGs, CPTs and Inference by Enumeration (Part 10)"
date: 2026-12-03 10:10:00 +0500
categories: [Machine Learning]
tags: [machine-learning, bayesian-networks, inference, probability, python]
description: Define a Bayesian network as a DAG plus conditional probability tables, write its joint probability, and answer "I'm late, was there a traffic jam?" by enumeration, by hand and in Python.
series: text-classification-bayesian-networks
---

In Part 9 we saw *why* Bayesian networks are useful. Now let's define one properly, build a small one about being late to class, and use it to reason **backwards** from a clue to its likely cause.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`10_dags_cpts_inference.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/10_dags_cpts_inference.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 10 of 13

## The definition

A **Bayesian network** (also called a **belief network**) has two parts:

1. **A Directed Acyclic Graph (DAG)**: one circle (**node**) per variable. An arrow A → B means "A directly influences B". A is a **parent** of B, and B is a **child** of A.
   - **Directed** = arrows have a direction.
   - **Acyclic** = you can never follow arrows and come back to where you started.
2. **A Conditional Probability Table (CPT)** for each node: P(node \| its parents). A node with no parents just has its own probability.

![DAG rules]({{ "/assets/images/text-classification-bayesian-networks/10-dag-rules.png" | relative_url }})
*Left: Naive Bayes is itself a Bayesian network. Middle: cycles are forbidden. Right: arrows point from cause to effect.*

> **Picture it:** A Bayesian network is a family tree of influences. To know about a child you only need to ask its parents, not every great-grandparent.

### The key property

Each node is **conditionally independent of its non-descendants given its parents**. In plain words: once you know a node's parents, nothing else "upstream" tells you anything new about it. This gives the **factorisation** of the joint distribution:

> P(X₁, …, Xₙ) = Π P(Xᵢ \| Parents(Xᵢ))

The giant joint table from Part 9 becomes a product of small tables.

## An easy example: late to class

Three yes/no variables: **Overslept (O)**, **Traffic jam (T)** and **Late to class (L)**. Either cause can make you late. The two causes don't affect each other, so there's **no arrow** between them.

![Late to class network]({{ "/assets/images/text-classification-bayesian-networks/10-late-to-class-dag.png" | relative_url }})
*The DAG with its CPTs. Each table lists only P(… = yes); P(… = no) is 1 minus that.*

| CPT entry | Value | Meaning |
|---|---|---|
| P(O = yes) | 0.10 | You oversleep on 10% of days |
| P(T = yes) | 0.20 | Traffic is jammed on 20% of days |
| P(L = yes \| O = no, T = no) | 0.05 | Late for some other reason |
| P(L = yes \| O = no, T = yes) | 0.80 | Traffic alone |
| P(L = yes \| O = yes, T = no) | 0.90 | Oversleeping alone |
| P(L = yes \| O = yes, T = yes) | 0.99 | Both |

**The joint:** P(O, T, L) = P(O) · P(T) · P(L \| O, T).

This needs 1 + 1 + 4 = **6** numbers instead of 2³ − 1 = 7. The saving looks small here, but it becomes huge for larger, sparser networks (Part 9).

**Example row:** P(O = no, T = yes, L = yes) = P(O = no) × P(T = yes) × P(L = yes \| O = no, T = yes) = 0.9 × 0.2 × 0.8 = **0.144**.

## Inference: reasoning backwards

**Question:** you are late. What is the probability there was a traffic jam? We want **P(T = yes \| L = yes)**.

The arrows point from cause to effect, but we're asking from effect to cause. That's what **inference** means here.

### Inference by enumeration

The simplest method: **list every row of the joint that matches the evidence (L = yes), and sum out (add up over) the unknown variable O.**

| O | T | P(O) × P(T) × P(L = yes \| O, T) | Value |
|---|---|---|---|
| no | no | 0.9 × 0.8 × 0.05 | 0.0360 |
| no | yes | 0.9 × 0.2 × 0.80 | **0.1440** |
| yes | no | 0.1 × 0.8 × 0.90 | 0.0720 |
| yes | yes | 0.1 × 0.2 × 0.99 | **0.0198** |

1. **Numerator**, rows where T = yes: P(T = yes, L = yes) = 0.1440 + 0.0198 = **0.1638**
2. **Denominator**, all four rows: P(L = yes) = **0.2718**
3. **Divide:** P(T = yes \| L = yes) = 0.1638 / 0.2718 = **0.603**

Being late raised our belief in a traffic jam from **20% to about 60%**.

![Enumeration]({{ "/assets/images/text-classification-bayesian-networks/10-enumeration.png" | relative_url }})
*Left: the four matching joint rows. Right: after dividing by their sum, the belief in a traffic jam.*

> **Watch out:** Don't forget the last step: divide by P(evidence). The raw sum 0.1638 is P(T = yes, L = yes), a **joint** probability, not the answer.

> **Key idea:** Inference by enumeration = (1) write down the joint as a product of CPTs, (2) add up the rows that match your question and evidence, (3) divide by the rows that match the evidence alone.

## Full code

The script checks the graph has no loops, builds the joint from the 6 CPT numbers (and checks all 8 rows sum to 1), and answers P(Traffic \| Late) by enumeration.

{% raw %}
```python
"""
Part 10 - DAGs, CPTs and inference by enumeration.
The "late to class" network:  Overslept -> Late <- Traffic jam
  joint:  P(O, T, L) = P(O) * P(T) * P(L | O, T)
Question: you are late. How likely is a traffic jam?  P(T = yes | L = yes)
Run:  python 10_dags_cpts_inference.py
"""
from itertools import product

# ---------- The DAG: who are each node's parents? ----------
parents = {"O": [], "T": [], "L": ["O", "T"]}


def has_cycle(parents):
    """A DAG must have no loops: depth-first search looking for a back edge."""
    state = {}                                   # 1 = visiting, 2 = done

    def visit(node):
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:
            return False
        state[node] = 1
        if any(visit(p) for p in parents[node]):
            return True
        state[node] = 2
        return False

    return any(visit(n) for n in parents)


print("Late-to-class graph has a cycle?", has_cycle(parents))
print("A -> B -> C -> A has a cycle?   ", has_cycle({"A": ["C"], "B": ["A"], "C": ["B"]}))
print()

# ---------- The CPTs (store only P(... = yes)) ----------
P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L_given_OT = {(False, False): 0.05, (False, True): 0.8,
                (True, False): 0.9, (True, True): 0.99}


def joint(o, t, l):
    """P(O=o, T=t, L=l) = P(o) * P(t) * P(l | o, t)   (the factorisation)"""
    pl = P_L_given_OT[(o, t)]
    return P_O[o] * P_T[t] * (pl if l else 1 - pl)


# The whole joint table, built from 6 numbers, sums to 1
total = sum(joint(o, t, l) for o, t, l in product([True, False], repeat=3))
print("Sum of all 8 joint rows =", round(total, 6))
print("P(O=no, T=yes, L=yes) =", round(joint(False, True, True), 4))
print()

# ---------- Inference by enumeration ----------
print(" O     T     P(O)*P(T)*P(L=yes|O,T)")
for o, t in product([False, True], repeat=2):
    print(f" {str(o):5} {str(t):5} {joint(o, t, True):.4f}")

p_l = sum(joint(o, t, True) for o, t in product([True, False], repeat=2))   # evidence
p_t_l = sum(joint(o, True, True) for o in [True, False])                     # sum out O
print("\nP(T=yes, L=yes) =", round(p_t_l, 4), " <- joint, NOT the answer yet")
print("P(L=yes)        =", round(p_l, 4))
print("P(T=yes | L=yes) =", round(p_t_l / p_l, 4), " <- divide by P(evidence)")
```
{% endraw %}

**Output:**

{% raw %}
```text
Late-to-class graph has a cycle? False
A -> B -> C -> A has a cycle?    True

Sum of all 8 joint rows = 1.0
P(O=no, T=yes, L=yes) = 0.144

 O     T     P(O)*P(T)*P(L=yes|O,T)
 False False 0.0360
 False True  0.1440
 True  False 0.0720
 True  True  0.0198

P(T=yes, L=yes) = 0.1638  <- joint, NOT the answer yet
P(L=yes)        = 0.2718
P(T=yes | L=yes) = 0.6026  <- divide by P(evidence)
```
{% endraw %}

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
10. **Bayesian Networks: DAGs, CPTs and Inference by Enumeration** (you are here)
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 9]({{ '/blog/why-bayesian-networks/' | relative_url }}) · [Next: Part 11]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }}) →
