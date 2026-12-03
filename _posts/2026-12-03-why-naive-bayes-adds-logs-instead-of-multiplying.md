---
layout: post
title: "Why Naive Bayes Adds Logs Instead of Multiplying (Part 5)"
date: 2026-12-03 10:05:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, numerical-stability, python]
description: See floating-point underflow happen in real Python, understand why log-probabilities fix it, and learn the log-sum-exp trick for turning log scores back into probabilities.
series: text-classification-bayesian-networks
---

On paper, Naive Bayes multiplies probabilities. In code, almost everyone **adds their logs** instead. This post shows, with real numbers, why multiplying breaks on a computer and why logs fix it without changing the answer.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`05_why_logs.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/05_why_logs.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 5 of 13

## The problem: numbers too small to store

Imagine a 500-word message where each word has probability around 0.001. The score is a product of 500 such numbers:

> 0.001⁵⁰⁰ = 10⁻¹⁵⁰⁰

That is a perfectly valid number in maths. But the smallest positive number a normal computer (a 64-bit float) can store is about **5 × 10⁻³²⁴**. Anything smaller is rounded to **exactly 0**. This is called **underflow**.

When that happens, **every class scores 0**, and we can no longer tell which one is bigger. The classifier is blind.

![Underflow vs log sum]({{ "/assets/images/text-classification-bayesian-networks/05-underflow.png" | relative_url }})
*Real floating-point arithmetic. Left: the running product hits exactly 0 at the 108th word. Right: the running sum of logs is perfectly safe.*

The left chart is not a drawing; it's what Python actually does. After 108 words of 0.001, the product is stored as 0.0.

## The fix: logs turn multiplying into adding

Logarithms have one magic property:

> log(a × b) = log a + log b

So instead of multiplying tiny numbers, we **add moderate negative numbers**:

> 500 × ln(0.001) = 500 × (−6.908) = **−3453.9**

A computer stores −3453.9 with no trouble at all.

> **Picture it:** Halve a pizza slice again and again and soon it's too small to pick up. Counting "how many times did I halve it?" instead gives a number that never disappears. That count is the log.

![Halving a slice]({{ "/assets/images/text-classification-bayesian-networks/05-halving.png" | relative_url }})
*The slice size shrinks toward zero; the number of halvings just keeps going up by 1.*

## Logs never change the winner

The logarithm is an **increasing** function: if a > b then log a > log b. So the class with the largest product is also the class with the largest log score. We get the same prediction, safely.

From Part 7's example:

| | raw score | log score |
|---|---|---|
| Food | 0.000301 | −8.108 |
| Sports | 0.000135 | −8.907 |

Food wins either way.

> **Key idea:** Logs don't change *which* class wins. They only change the numbers into a range computers can handle.

## Bonus: getting probabilities back (log-sum-exp)

Sometimes you want real probabilities, like "this is 91% spam". You can't just do exp(−3453.9): that underflows to 0 again. The standard trick is to **subtract the largest log score first**:

1. m = max of the log scores
2. compute exp(score − m) for each class (the biggest becomes exp(0) = 1, so nothing underflows)
3. divide each by their sum

This is called the **log-sum-exp trick**, and it's exactly what scikit-learn's `predict_proba` does internally.

## Try it

In Python, run `0.5 ** 1100`. Then run `1100 * math.log(0.5)`. One gives 0.0, the other gives −762.5.

## Full code

The script multiplies 500 probabilities to show underflow (and finds the word where it happens), adds logs instead, shows the winner doesn't change, and converts huge negative log scores back into probabilities.

{% raw %}
```python
"""
Part 5 - Why we add logs instead of multiplying.
Multiply 500 probabilities of 0.001 and watch the computer give up (underflow),
then add their logs instead and get a perfectly normal number.
Run:  python 05_why_logs.py
"""
import math
import sys

p = 0.001
n_words = 500

print("Smallest positive float this computer can store:", 5e-324)
print("Smallest 'normal' float:", sys.float_info.min)
print()

# ---------- Multiplying: underflows ----------
product = 1.0
first_zero = None
for i in range(1, n_words + 1):
    product *= p
    if product == 0.0 and first_zero is None:
        first_zero = i
print(f"Product of {n_words} x {p}: {product}")
print(f"The running product became exactly 0 at word {first_zero}")
print()

# ---------- Adding logs: safe ----------
log_sum = sum(math.log(p) for _ in range(n_words))
print(f"Sum of {n_words} x ln({p}) = {log_sum:.1f}   (a normal number)")
print()

# ---------- Logs never change which class wins ----------
food = 3/4 * (3/7)**3 * (1/14)**2      # the Food score from Part 7
sports = 1/4 * (2/9)**5                 # the Sports score from Part 7
print("Raw scores   :", round(food, 6), ">", round(sports, 6), "->", food > sports)
print("Log scores   :", round(math.log(food), 3), ">", round(math.log(sports), 3),
      "->", math.log(food) > math.log(sports))
print()

# ---------- Turning log scores back into probabilities (log-sum-exp trick) ----------
def softmax_from_logs(log_scores):
    m = max(log_scores.values())                       # subtract the max so exp() never underflows
    exp = {c: math.exp(s - m) for c, s in log_scores.items()}
    total = sum(exp.values())
    return {c: v / total for c, v in exp.items()}

# two classes with very long messages: raw products would both be 0.0
log_scores = {"spam": -3453.9, "ham": -3456.2}
print("Raw products would be:", {c: math.exp(s) for c, s in log_scores.items()})
print("Probabilities via log-sum-exp:",
      {c: round(v, 3) for c, v in softmax_from_logs(log_scores).items()})
```
{% endraw %}

**Output:**

{% raw %}
```text
Smallest positive float this computer can store: 5e-324
Smallest 'normal' float: 2.2250738585072014e-308

Product of 500 x 0.001: 0.0
The running product became exactly 0 at word 108

Sum of 500 x ln(0.001) = -3453.9   (a normal number)

Raw scores   : 0.000301 > 0.000135 -> True
Log scores   : -8.108 > -8.907 -> True

Raw products would be: {'spam': 0.0, 'ham': 0.0}
Probabilities via log-sum-exp: {'spam': 0.909, 'ham': 0.091}
```
{% endraw %}

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. **Why Naive Bayes Adds Logs Instead of Multiplying** (you are here)
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 4]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }}) · [Next: Part 6]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }}) →
