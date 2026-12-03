---
layout: post
title: "TF-IDF Explained: Why Rare Words Matter More (Part 3)"
date: 2026-12-03 10:03:00 +0500
categories: [Machine Learning]
tags: [machine-learning, nlp, tf-idf, scikit-learn, python]
description: A beginner-friendly explanation of TF-IDF with an everyday analogy and a fully worked example, then reproducing scikit-learn's TfidfVectorizer numbers by hand in Python.
series: text-classification-bayesian-networks
---

In Part 2, every word counted the same. But think about it: the word "now" appears in lots of messages, spam or not. The word "lottery" appears in very few. Which one tells you more about a message? **TF-IDF** is a simple way to give rare, informative words a bigger say.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`03_tf_idf.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/03_tf_idf.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 3 of 13

<!-- -->

> **Before you start:** Read Part 2 first, or just know this: a **bag of words** turns a message into a row of word counts. You also need one maths tool, the **logarithm**, which is explained below in plain words.
>
> **You will learn:** what TF and IDF mean, why rare words get a bigger weight, and how to calculate TF-IDF by hand for a tiny example.

## The idea in one picture

> **Picture it:** In a class where *everyone* is called "Ali", shouting "Ali!" tells you nothing about who you mean. But a name that only one student has points straight at them. Rare words are like rare names: they point at specific kinds of messages.

So we want a score for each word that is:

- **high** if the word appears a lot *in this message*, and
- **high** if the word is *rare across all messages*.

TF-IDF is exactly those two ideas multiplied together.

## What the letters mean

**TF-IDF = term frequency × inverse document frequency.** Two parts:

> **New word: Term frequency (TF)**
> How many times a word appears **in this one message**. This is just the bag-of-words count from Part 2. ("Term" is another word for "word"; "document" means one message.)

<!-- -->

> **New word: Inverse document frequency (IDF)**
> A score that is **big for rare words and small for common words**, measured across **all** messages.

The IDF formula is:

> idf(w) = ln( N / df(w) )

- **N** = how many messages we have in total.
- **df(w)** ("document frequency") = how many of those messages contain the word w.
- **ln** = the natural logarithm.

> **New word: Logarithm (ln)**
> You don't need to know how to compute it by hand; your calculator or Python does that. You only need to know its behaviour: ln(1) = 0, and ln grows slowly as the number gets bigger (ln 2 ≈ 0.69, ln 4 ≈ 1.39). We use it so that very rare words don't get absurdly huge weights.

### Two quick sanity checks

> **Example:** We have N = 4 messages.
>
> - A word found in **all 4** messages: idf = ln(4/4) = ln 1 = **0**. It carries no information, so it gets no weight.
> - A word found in **just 1** message: idf = ln(4/1) = ln 4 = **1.386**, the biggest possible weight.

![IDF curve]({{ "/assets/images/text-classification-bayesian-networks/03-idf-curve.png" | relative_url }})
*The rarer the word (left), the bigger its IDF weight. The dashed line is scikit-learn's slightly smoothed version.*

## A worked example, step by step

Here are four short messages, so N = 4:

| # | Message |
|---|---|
| 1 | win a free phone now |
| 2 | free pizza tonight |
| 3 | pizza party at home tonight |
| 4 | call me now |

Let's focus on **message 1**. First, count how many messages contain each of its words:

| Word | Messages containing it (df) |
|---|---|
| phone | 1 (only message 1) |
| win | 1 (only message 1) |
| free | 2 (messages 1 and 2) |
| now | 2 (messages 1 and 4) |

("a" is dropped, because scikit-learn ignores one-letter words, as we saw in Part 2.)

**Textbook IDF:**

- idf(phone) = ln(4/1) = **1.386**
- idf(free) = ln(4/2) = **0.693**

> **Key idea:** "phone" is rarer than "free", so it gets **twice** the weight. That's TF-IDF doing its job.

### What scikit-learn actually computes

scikit-learn's `TfidfVectorizer` uses a slightly **smoothed** version, so no word ever gets exactly zero and nothing is ever divided by zero:

> idf(w) = ln( (1 + N) / (1 + df) ) + 1

Then it does one more thing: it **scales each row so its length is 1**.

> **In plain English:** Scaling to length 1 makes long and short messages comparable. Without it, a 100-word message would get bigger numbers than a 5-word message just for being long.

Let's do message 1 by hand. Every kept word appears once, so TF = 1 for each:

1. **IDF for each word:** idf(phone) = idf(win) = ln(5/2) + 1 = **1.916**; idf(free) = idf(now) = ln(5/3) + 1 = **1.511**
2. **Length of the row:** √(1.916² + 1.916² + 1.511² + 1.511²) = √11.910 = **3.451**
3. **Divide each by the length:** 1.916 / 3.451 = **0.555** and 1.511 / 3.451 = **0.438**

These are exactly the numbers scikit-learn prints.

![TF-IDF weights]({{ "/assets/images/text-classification-bayesian-networks/03-tfidf-weights.png" | relative_url }})
*Every kept word appears once in message 1, but the words that are rarer across the 4 messages get a higher weight.*

> **Key idea:** TF says "this word is important **here**". IDF says "this word is unusual **in general**". Multiply them, and words that are both present and distinctive stand out.

## When should you use it?

TF-IDF is the default in search engines and many text models. For **Multinomial Naive Bayes** (Parts 4 to 8) we usually feed plain **counts** instead, because that model is built around counting words. Still, TF-IDF is well worth knowing, and it often helps other models such as logistic regression.

> **Quick check:** Using the textbook formula, what is idf("pizza") for the four messages above? *(It appears in 2 messages: ln(4/2) = 0.693.)*

<!-- -->

> **Recap:**
>
> - **TF** = how often a word appears in this message.
> - **IDF** = how rare the word is across all messages; idf = ln(N / df).
> - A word in every message gets IDF 0; a word in only one message gets the biggest IDF.
> - scikit-learn adds smoothing and scales each row to length 1, and we can reproduce its numbers by hand.

## Full code

This script computes the textbook IDF, then reproduces scikit-learn's TF-IDF numbers for message 1 by hand, and finally checks that the two agree.

{% raw %}
```python
"""
Part 3 - TF-IDF: rare words matter more.
1. Textbook IDF:   idf(w) = ln(N / df(w))
2. scikit-learn's smoothed IDF:  idf(w) = ln((1 + N) / (1 + df(w))) + 1,
   then each row is scaled to length 1
3. Check our hand calculation against TfidfVectorizer
Run:  python 03_tf_idf.py
"""
import math
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["win a free phone now",
        "free pizza tonight",
        "pizza party at home tonight",
        "call me now"]
N = len(docs)

# Use the same tokeniser as scikit-learn so the vocabularies match
analyse = CountVectorizer().build_analyzer()
tokenised = [analyse(d) for d in docs]
vocab = sorted({w for t in tokenised for w in t})

# df(w): in how many messages does w appear?
df = {w: sum(w in t for t in tokenised) for w in vocab}

# ---------- 1. Textbook IDF ----------
print("Textbook idf = ln(N / df)")
for w in ["phone", "win", "free", "now"]:
    print(f"  {w:6} df={df[w]}  idf={math.log(N / df[w]):.3f}")
print()

# ---------- 2. scikit-learn style, by hand, for message 1 ----------
def smooth_idf(w):
    return math.log((1 + N) / (1 + df[w])) + 1

tf = Counter(tokenised[0])                       # term frequency in message 1
raw = {w: tf[w] * smooth_idf(w) for w in tf}     # tf x idf
length = math.sqrt(sum(v * v for v in raw.values()))
by_hand = {w: v / length for w, v in raw.items()}
print("By hand (smoothed idf, row scaled to length 1):")
print("  length =", round(length, 3))
for w, v in sorted(by_hand.items(), key=lambda kv: -kv[1]):
    print(f"  {w:6} {v:.3f}")
print()

# ---------- 3. scikit-learn ----------
tfidf = TfidfVectorizer().fit(docs)
row = tfidf.transform(docs[:1]).toarray()[0]
sk = {str(w): round(float(v), 3) for w, v in zip(tfidf.get_feature_names_out(), row) if v > 0}
print("scikit-learn TfidfVectorizer, message 1:", sk)
print("Match:", all(abs(by_hand[w] - v) < 1e-3 for w, v in sk.items()))
```
{% endraw %}

**Output:**

{% raw %}
```text
Textbook idf = ln(N / df)
  phone  df=1  idf=1.386
  win    df=1  idf=1.386
  free   df=2  idf=0.693
  now    df=2  idf=0.693

By hand (smoothed idf, row scaled to length 1):
  length = 3.451
  win    0.555
  phone  0.555
  free   0.438
  now    0.438

scikit-learn TfidfVectorizer, message 1: {'free': 0.438, 'now': 0.438, 'phone': 0.555, 'win': 0.555}
Match: True
```
{% endraw %}

`Match: True` means our hand calculation and scikit-learn agree exactly.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. **TF-IDF Explained: Why Rare Words Matter More** (you are here)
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

← [Previous: Part 2]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }}) · [Next: Part 4]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }}) →
