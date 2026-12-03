---
layout: post
title: "Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them (Part 13)"
date: 2026-12-03 10:13:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, bayesian-networks, debugging, python]
description: The six mistakes beginners make most often with Naive Bayes and Bayesian networks, each explained simply and shown wrong and then right with real numbers and runnable Python.
series: text-classification-bayesian-networks
---

We've covered a lot in this series. This last post collects the six mistakes I see most often when students build Naive Bayes classifiers and Bayesian networks. For each one: what goes wrong, why it's wrong, and what to do instead. The code at the end runs every mistake next to its fix, so you can *see* the difference.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`13_common_mistakes.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/13_common_mistakes.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 13 of 13

<!-- -->

> **Before you start:** This post reviews the whole series. Each mistake links back to the part that explains the idea, so you can jump back if something feels unfamiliar.
>
> **You will learn:** six mistakes to avoid, and two quick checks that catch almost all of them.

![Six common mistakes]({{ "/assets/images/text-classification-bayesian-networks/13-common-mistakes.png" | relative_url }})
*Each panel shows the wrong version (red) next to the right one (green), using numbers from this series.*

## The cheat sheet

| Mistake | Why it's wrong | Do this instead |
|---|---|---|
| Forgetting to add \|V\| at the bottom of Laplace smoothing | Probabilities no longer add up to 1 | (count + 1) / (total + \|V\|) |
| Building the vocabulary from test messages too | Test information sneaks into training (cheating) | Build the vocabulary from training data only (use a pipeline) |
| Multiplying probabilities in code | Long messages shrink to 0 (underflow) | Add log-probabilities |
| Dividing word counts by the number of messages | Naive Bayes counts word *occurrences* | Divide by the total number of **words** in the class |
| Drawing arrows from effect to cause, or making loops | The tables and the product rule stop making sense | Arrows go cause → effect; check there are no loops |
| Forgetting to divide by P(evidence) | You get a "together" probability, not the answer | Divide by P(evidence) |

Now each one, slowly.

## 1. Forgetting \|V\| in Laplace smoothing

**What goes wrong:** you add 1 to the top of the fraction but forget to add \|V\| (the number of different words) to the bottom.

> **Example:** Food class: 8 words, \|V\| = 6.
>
> - **Wrong:** (count + 1) / 8. The "probabilities" add up to **1.75**.
> - **Right:** (count + 1) / (8 + 6). They add up to exactly **1**.

<!-- -->

> **In plain English:** We added 1 to each of the 6 words, so the total grew by 6. The bottom of the fraction must grow too. (Part 6)

## 2. Building the vocabulary from test messages

**What goes wrong:** you build the word list from training **and** test messages together, e.g. `CountVectorizer().fit(train + test)`.

> **New word: Data leakage**
> When information from the test data sneaks into training. Your model then looks better than it really is, like a student who saw the exam questions in advance.

<!-- -->

> **Example:** The test message "free lottery prize" adds "lottery" and "prize" to the vocabulary, even though the model should never have seen them.

**Fix:** build the vocabulary from training data only. The easiest way is a pipeline: `make_pipeline(CountVectorizer(), MultinomialNB())`. During cross-validation, the pipeline rebuilds the vocabulary from each training group automatically. (Part 8)

## 3. Multiplying probabilities in code

**What goes wrong:** it works on tiny examples, then silently fails on real ones.

> **Example:**
>
> - **Wrong:** multiply 500 probabilities of 0.001 → stored as **0.0**. Every class ties at zero.
> - **Right:** add their logs → 500 × ln(0.001) = **−3453.9**, a perfectly normal number, and the winner doesn't change.

(Part 5)

## 4. Dividing by the number of messages

**What goes wrong:** to get P(pizza \| Food), you divide the 5 "pizza"s by the 3 Food **messages**.

> **Example:**
>
> - **Wrong:** 5 / 3 messages = **1.667**. That's bigger than 1, and no probability can be bigger than 1.
> - **Right:** 5 / 8 words = **0.625**.

<!-- -->

> **In plain English:** Multinomial Naive Bayes is about **words**, so divide by the total number of words in the class. (Part 4)

## 5. Wrong arrows, or loops, in a Bayesian network

**What goes wrong:** arrows point the wrong way, or go round in a circle.

> **Example:** Flu causes fever, so the arrow is **Flu → Fever**, not Fever → Flu. Drawn backwards, the tables ask strange questions ("given the fever, how likely is flu?") that are hard to fill in and break the product rule.

And a Bayesian network must have **no loops**: A → B → C → A is not allowed, because the product of the tables would no longer describe valid probabilities. The code below includes a small loop detector. (Part 10)

## 6. Forgetting to divide by P(evidence)

**What goes wrong:** you add up the matching rows and stop there.

> **Example:** In "late to class", the sum of the matching rows is **0.1638**. That's the chance of "being late **and** a traffic jam", not "a traffic jam, **given** that you're late". Divide by P(late) = 0.2718 to get the real answer: **0.6026**. (Parts 10 and 11)

<!-- -->

> **Key idea:** Most of these mistakes produce numbers that *look* fine. Two quick sanity checks catch nearly all of them:
>
> 1. **Every probability must be between 0 and 1.**
> 2. **Every set of probabilities that covers all cases must add up to 1.**

## Where to go from here

You can now:

- turn text into numbers (bag of words, n-grams, TF-IDF),
- classify it with Multinomial Naive Bayes, using logs and smoothing,
- build and test a real spam filter,
- describe causes with a Bayesian network, and reason backwards from clues,
- explain "explaining away", and do it all in pgmpy.

Good next steps: try the spam filter on a real dataset (such as the SMS Spam Collection), test different values of α with cross-validation, and draw a Bayesian network for a problem you know well, like "why won't my laptop turn on?".

> **Recap:**
>
> - Smoothing: add \|V\| to the bottom. Vocabulary: training data only. Code: add logs.
> - Naive Bayes divides by **words**, not messages.
> - Bayesian networks: arrows go cause → effect, no loops, and always divide by P(evidence).
> - Sanity checks: between 0 and 1, and adds up to 1.

## Full code

Each mistake, wrong then right:

{% raw %}
```python
"""
Part 13 - Common student mistakes, each shown WRONG then RIGHT.
  1. Forgetting |V| in the Laplace denominator
  2. Building the vocabulary from test messages too (leakage)
  3. Multiplying probabilities in code (underflow)
  4. Dividing word counts by the number of messages
  5. Drawing arrows effect -> cause, or creating loops
  6. Forgetting to normalise in enumeration
Run:  python 13_common_mistakes.py
"""
import math
from collections import Counter
from itertools import product

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

food = ["pizza burger pizza", "pizza pizza pasta", "pizza fries"]
counts = Counter(w for t in food for w in t.split())
vocab = ["burger", "fries", "goal", "match", "pasta", "pizza"]
total, V = sum(counts.values()), len(vocab)

print("1) Laplace denominator")
wrong = sum((counts[w] + 1) / total for w in vocab)
right = sum((counts[w] + 1) / (total + V) for w in vocab)
print(f"   WRONG (count+1)/total      -> probabilities sum to {wrong:.3f}")
print(f"   RIGHT (count+1)/(total+|V|) -> probabilities sum to {right:.3f}\n")

print("2) Vocabulary leakage")
train = ["win free money", "meeting tomorrow"]
test = ["free lottery prize"]
leaky = CountVectorizer().fit(train + test)            # WRONG: peeks at test words
clean = make_pipeline(CountVectorizer(), MultinomialNB()).fit(train, ["spam", "ham"])
print("   WRONG vocabulary includes test-only words:",
      sorted(set(leaky.get_feature_names_out()) - set(CountVectorizer().fit(train).get_feature_names_out())))
print("   RIGHT pipeline vocabulary (train only):",
      list(clean.named_steps["countvectorizer"].get_feature_names_out()), "\n")

print("3) Underflow")
probs = [0.001] * 500
prod = 1.0
for p in probs:
    prod *= p
print(f"   WRONG multiply 500 probabilities -> {prod}")
print(f"   RIGHT add 500 log-probabilities  -> {sum(math.log(p) for p in probs):.1f}\n")

print("4) Dividing by messages instead of words")
print(f"   WRONG P(pizza|Food) = 5 / {len(food)} messages = {5 / len(food):.3f}  (bigger than 1!)")
print(f"   RIGHT P(pizza|Food) = 5 / {total} words    = {5 / total:.3f}\n")

print("5) Arrows and loops")
right_graph = {"Flu": [], "Fever": ["Flu"]}               # cause -> effect
loop_graph = {"A": ["C"], "B": ["A"], "C": ["B"]}         # A -> B -> C -> A


def has_cycle(parents):
    seen, stack = set(), set()

    def visit(n):
        if n in stack:
            return True
        if n in seen:
            return False
        seen.add(n), stack.add(n)
        found = any(visit(p) for p in parents[n])
        stack.discard(n)
        return found

    return any(visit(n) for n in parents)


print("   Flu -> Fever has a loop?       ", has_cycle(right_graph), "(good: arrows go cause -> effect)")
print("   A -> B -> C -> A has a loop?   ", has_cycle(loop_graph), "(not allowed in a Bayesian network)\n")

print("6) Forgetting to normalise")
P_O, P_T = {True: 0.1, False: 0.9}, {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.8, (True, False): 0.9, (True, True): 0.99}
joint = lambda o, t: P_O[o] * P_T[t] * P_L[(o, t)]       # P(O=o, T=t, L=yes)
p_t_and_l = sum(joint(o, True) for o in [True, False])
p_l = sum(joint(o, t) for o, t in product([True, False], repeat=2))
print(f"   WRONG answer P(T=yes, L=yes)          = {p_t_and_l:.4f}  (a joint probability)")
print(f"   RIGHT answer P(T=yes, L=yes) / P(L=yes) = {p_t_and_l / p_l:.4f}")
```
{% endraw %}

**Output:**

{% raw %}
```text
1) Laplace denominator
   WRONG (count+1)/total      -> probabilities sum to 1.750
   RIGHT (count+1)/(total+|V|) -> probabilities sum to 1.000

2) Vocabulary leakage
   WRONG vocabulary includes test-only words: ['lottery', 'prize']
   RIGHT pipeline vocabulary (train only): ['free', 'meeting', 'money', 'tomorrow', 'win'] 

3) Underflow
   WRONG multiply 500 probabilities -> 0.0
   RIGHT add 500 log-probabilities  -> -3453.9

4) Dividing by messages instead of words
   WRONG P(pizza|Food) = 5 / 3 messages = 1.667  (bigger than 1!)
   RIGHT P(pizza|Food) = 5 / 8 words    = 0.625

5) Arrows and loops
   Flu -> Fever has a loop?        False (good: arrows go cause -> effect)
   A -> B -> C -> A has a loop?    True (not allowed in a Bayesian network)

6) Forgetting to normalise
   WRONG answer P(T=yes, L=yes)          = 0.1638  (a joint probability)
   RIGHT answer P(T=yes, L=yes) / P(L=yes) = 0.6026
```
{% endraw %}

Thanks for following the series! If one part helped you, go back to Part 1 and try to work out every number by hand before reading it. That's the fastest way to make it stick.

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
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. **Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them** (you are here)

← [Previous: Part 12]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
