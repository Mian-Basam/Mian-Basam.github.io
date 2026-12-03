---
layout: post
title: "Hands-On: Bayesian Networks in Python With pgmpy (Part 12)"
date: 2026-12-03 10:12:00 +0500
categories: [Machine Learning]
tags: [machine-learning, bayesian-networks, pgmpy, python]
description: Build the sprinkler and late-to-class Bayesian networks in pgmpy, understand TabularCPD's layout, query them with Variable Elimination, verify against hand calculations and learn CPTs from data.
series: text-classification-bayesian-networks
---

So far we computed everything ourselves. For real projects you'll use a library. In Python the standard one for Bayesian networks is **pgmpy**. This post walks through it slowly, explains the one confusing part (how tables are laid out), and checks every answer against our hand calculations.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`12_pgmpy_hands_on.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/12_pgmpy_hands_on.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 12 of 13

## Install

{% raw %}
```bash
pip install numpy pandas scikit-learn pgmpy
```
{% endraw %}

> **Watch out:** Recent versions of pgmpy (1.0 and later) need **Python 3.10 or newer**. On Python 3.9 the import fails with <code>TypeError: unsupported operand type(s) for &#124;</code>. Upgrade Python, or install an older pgmpy. In older pgmpy the model class is called `BayesianNetwork` instead of `DiscreteBayesianNetwork`; the code below handles both.

## The five steps

![pgmpy workflow]({{ "/assets/images/text-classification-bayesian-networks/12-pgmpy-workflow.png" | relative_url }})
*Building and querying a Bayesian network in pgmpy.*

### 1. Draw the DAG

You give the model a list of arrows (parent, child):

{% raw %}
```python
model = BN([("Rain", "Sprinkler"), ("Rain", "Wet"), ("Sprinkler", "Wet")])
```
{% endraw %}

### 2. Write the CPTs with `TabularCPD`

This is the part that confuses everyone, so let's be careful. States are numbered: **0 = False, 1 = True**.

- Each **row** is one state of the variable.
- Each **column** is one combination of the parents' states.
- The **first** parent in `evidence` changes **slowest**.
- Every **column must sum to 1**.

![TabularCPD layout]({{ "/assets/images/text-classification-bayesian-networks/12-tabularcpd-layout.png" | relative_url }})
*The Wet table: columns go (S=0,R=0), (S=0,R=1), (S=1,R=0), (S=1,R=1).*

{% raw %}
```python
cpd_w = TabularCPD("Wet", 2, [[1.0, 0.2, 0.1, 0.01],   # Wet=0
                              [0.0, 0.8, 0.9, 0.99]],  # Wet=1
                   evidence=["Sprinkler", "Rain"], evidence_card=[2, 2])
```
{% endraw %}

Compare it with the sprinkler CPT from Part 11: P(W = yes \| S = no, R = yes) = 0.80 is row 1, column 2. `evidence_card=[2, 2]` says each parent has 2 states.

### 3. Attach and 4. check

{% raw %}
```python
model.add_cpds(cpd_r, cpd_s, cpd_w)
model.check_model()   # True if every table matches the graph and columns sum to 1
```
{% endraw %}

### 5. Ask questions

{% raw %}
```python
infer = VariableElimination(model)
infer.query(["Rain"], evidence={"Wet": 1})
```
{% endraw %}

**Variable Elimination** is a smarter version of enumeration (Part 10). Instead of listing every row of the joint, it sums out variables **one at a time**, reusing partial results. Same answers, much faster on bigger networks.

## Checking pgmpy against our hand calculations

We build both networks from this series and compare seven queries with the numbers from Parts 10 and 11. They all match (see the output at the end).

| Query | pgmpy | by hand |
|---|---|---|
| P(Traffic \| Late) | 0.603 | 0.603 |
| P(Traffic \| Late, Overslept) | 0.216 | 0.216 |
| P(Rain \| Wet) | 0.358 | 0.358 |
| P(Sprinkler \| Wet, Rain) | 0.012 | 0.012 |

## Bonus: learning the tables from data

Where do CPT numbers come from? Often from **data**. We simulate 20,000 days using the true late-to-class probabilities, then let pgmpy **fit** the CPTs. Fitting a Bayesian network with maximum likelihood is just **counting**, exactly like training Naive Bayes:

> P(Late = yes \| O = no, T = yes) ≈ (days late with no oversleep and a jam) / (days with no oversleep and a jam)

The learned numbers (0.051, 0.794, 0.897, 0.983) land very close to the true ones (0.05, 0.80, 0.90, 0.99).

> **Key idea:** In pgmpy you describe the graph, describe the tables, and ask questions. The library does the summing for you, and it can even learn the tables from data.

## The five examples from this series, side by side

| Example | What it shows | Post |
|---|---|---|
| Text to numbers | CountVectorizer and TF-IDF | Parts 2 and 3 |
| Naive Bayes from scratch | Counting, smoothing, log scores | Parts 4 to 7 |
| Spam filter | Pipeline, cross-validation, predict_proba | Part 8 |
| Bayesian network by hand | Factorisation and enumeration | Parts 10 and 11 |
| pgmpy | TabularCPD, VariableElimination, fitting | This post |

## Full code

{% raw %}
```python
"""
Part 12 - Hands-on: Bayesian networks with pgmpy.
Builds both networks from this series in pgmpy, runs Variable Elimination,
and checks every answer against our own enumeration code from Part 11.
Install: pip install numpy pandas scikit-learn pgmpy   (pgmpy 1.0+ needs Python 3.10+)
Run:     python 12_pgmpy_hands_on.py
"""
import logging

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

try:                                    # pgmpy >= 1.0
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:                     # older pgmpy
    from pgmpy.models import BayesianNetwork as BN

logging.getLogger("pgmpy").setLevel(logging.ERROR)   # hide info messages

# ======================================================================
# 1. The sprinkler network  (Rain -> Sprinkler, Rain -> Wet <- Sprinkler)
# ======================================================================
sprinkler = BN([("Rain", "Sprinkler"), ("Rain", "Wet"), ("Sprinkler", "Wet")])

# state 0 = False, state 1 = True.
# Each ROW is one state of the variable, each COLUMN one combination of parent states
# (the first parent listed in `evidence` changes slowest). Every column sums to 1.
cpd_r = TabularCPD("Rain", 2, [[0.8], [0.2]])
cpd_s = TabularCPD("Sprinkler", 2, [[0.6, 0.99],      # Sprinkler=0 given Rain=0, Rain=1
                                    [0.4, 0.01]],     # Sprinkler=1
                   evidence=["Rain"], evidence_card=[2])
cpd_w = TabularCPD("Wet", 2, [[1.0, 0.2, 0.1, 0.01],  # Wet=0 for (S,R) = 00 01 10 11
                              [0.0, 0.8, 0.9, 0.99]], # Wet=1
                   evidence=["Sprinkler", "Rain"], evidence_card=[2, 2])
sprinkler.add_cpds(cpd_r, cpd_s, cpd_w)
print("Sprinkler model valid?", sprinkler.check_model())
print(cpd_w)

infer = VariableElimination(sprinkler)
print(infer.query(["Rain"], evidence={"Wet": 1}))
print(infer.query(["Sprinkler"], evidence={"Wet": 1, "Rain": 1}))


def p_true(inference, var, evidence):
    """Just the number P(var = 1 | evidence)."""
    return float(inference.query([var], evidence=evidence, show_progress=False).values[1])


# ======================================================================
# 2. The late-to-class network  (Overslept -> Late <- Traffic)
# ======================================================================
late = BN([("Overslept", "Late"), ("Traffic", "Late")])
late.add_cpds(
    TabularCPD("Overslept", 2, [[0.9], [0.1]]),
    TabularCPD("Traffic", 2, [[0.8], [0.2]]),
    TabularCPD("Late", 2,
               [[0.95, 0.20, 0.10, 0.01],     # Late=0 for (O,T) = 00 01 10 11
                [0.05, 0.80, 0.90, 0.99]],    # Late=1
               evidence=["Overslept", "Traffic"], evidence_card=[2, 2]))
print("Late model valid?", late.check_model())
late_infer = VariableElimination(late)

# ======================================================================
# 3. Compare with the hand-written enumeration from Part 11
# ======================================================================
expected = {   # (network, variable, evidence): answer from Parts 10-11
    ("late", "Traffic", ()): 0.200,
    ("late", "Traffic", (("Late", 1),)): 0.603,
    ("late", "Traffic", (("Late", 1), ("Overslept", 1))): 0.216,
    ("late", "Overslept", (("Late", 1), ("Traffic", 1))): 0.121,
    ("sprinkler", "Rain", (("Wet", 1),)): 0.358,
    ("sprinkler", "Sprinkler", (("Wet", 1),)): 0.647,
    ("sprinkler", "Sprinkler", (("Wet", 1), ("Rain", 1))): 0.012,
}
engines = {"late": late_infer, "sprinkler": infer}
print(f"\n{'query':48} {'pgmpy':>7} {'by hand':>8}")
for (net, var, ev), want in expected.items():
    got = p_true(engines[net], var, dict(ev))
    cond = ", ".join(f"{k}={v}" for k, v in ev) or "-"
    ok = "OK" if abs(got - want) < 1e-3 else "MISMATCH"
    print(f"P({var}=1 | {cond})".ljust(48), f"{got:7.3f} {want:8.3f}  {ok}")

# ======================================================================
# 4. Learning CPTs from data instead of typing them in
# ======================================================================
rng = np.random.default_rng(0)
n = 20_000
o = rng.random(n) < 0.1
t = rng.random(n) < 0.2
p_l = np.select([~o & ~t, ~o & t, o & ~t], [0.05, 0.8, 0.9], 0.99)
data = pd.DataFrame({"Overslept": o, "Traffic": t, "Late": rng.random(n) < p_l}).astype(int)

learned = BN([("Overslept", "Late"), ("Traffic", "Late")])
learned.fit(data)                       # maximum likelihood = counting, just like Naive Bayes
print("\nCPT for Late learned from", n, "simulated days:")
cpd = learned.get_cpds("Late")
for o_val in (0, 1):
    for t_val in (0, 1):
        p = cpd.values[1, o_val, t_val]          # P(Late=1 | Overslept=o, Traffic=t)
        print(f"  P(Late=1 | Overslept={o_val}, Traffic={t_val}) = {p:.3f}")
print("  (true values: 0.05, 0.80, 0.90, 0.99)")
```
{% endraw %}

**Output:**

{% raw %}
```text
Sprinkler model valid? True
+-----------+--------------+--------------+--------------+--------------+
| Sprinkler | Sprinkler(0) | Sprinkler(0) | Sprinkler(1) | Sprinkler(1) |
+-----------+--------------+--------------+--------------+--------------+
| Rain      | Rain(0)      | Rain(1)      | Rain(0)      | Rain(1)      |
+-----------+--------------+--------------+--------------+--------------+
| Wet(0)    | 1.0          | 0.2          | 0.1          | 0.01         |
+-----------+--------------+--------------+--------------+--------------+
| Wet(1)    | 0.0          | 0.8          | 0.9          | 0.99         |
+-----------+--------------+--------------+--------------+--------------+
+---------+-------------+
| Rain    |   phi(Rain) |
+=========+=============+
| Rain(0) |      0.6423 |
+---------+-------------+
| Rain(1) |      0.3577 |
+---------+-------------+
+--------------+------------------+
| Sprinkler    |   phi(Sprinkler) |
+==============+==================+
| Sprinkler(0) |           0.9877 |
+--------------+------------------+
| Sprinkler(1) |           0.0123 |
+--------------+------------------+
Late model valid? True

query                                              pgmpy  by hand
P(Traffic=1 | -)                                   0.200    0.200  OK
P(Traffic=1 | Late=1)                              0.603    0.603  OK
P(Traffic=1 | Late=1, Overslept=1)                 0.216    0.216  OK
P(Overslept=1 | Late=1, Traffic=1)                 0.121    0.121  OK
P(Rain=1 | Wet=1)                                  0.358    0.358  OK
P(Sprinkler=1 | Wet=1)                             0.647    0.647  OK
P(Sprinkler=1 | Wet=1, Rain=1)                     0.012    0.012  OK

CPT for Late learned from 20000 simulated days:
  P(Late=1 | Overslept=0, Traffic=0) = 0.051
  P(Late=1 | Overslept=0, Traffic=1) = 0.794
  P(Late=1 | Overslept=1, Traffic=0) = 0.897
  P(Late=1 | Overslept=1, Traffic=1) = 0.983
  (true values: 0.05, 0.80, 0.90, 0.99)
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
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. **Hands-On: Bayesian Networks in Python With pgmpy** (you are here)
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 11]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }}) · [Next: Part 13]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }}) →
