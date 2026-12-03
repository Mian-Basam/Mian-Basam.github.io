---
layout: post
title: "TF-IDF Explained: Why Rare Words Matter More (Part 3)"
date: 2026-12-03 10:03:00 +0500
categories: [Machine Learning]
tags: [machine-learning, nlp, tf-idf, scikit-learn, python]
description: Understand TF-IDF with an everyday analogy and a fully worked example, then reproduce scikit-learn's TfidfVectorizer numbers by hand in Python.
series: text-classification-bayesian-networks
---

In Part 2 every word counted the same. But think about it: the word "now" appears in lots of messages, spam or not. The word "lottery" appears in very few. Which one tells you more? **TF-IDF** is a simple way to give rare, informative words a bigger say.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`03_tf_idf.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/03_tf_idf.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 3 of 13

> **Picture it:** In a class where everyone is called "Ali", shouting "Ali!" tells you nothing about who you mean. A name only one student has points straight at them. Rare words are like rare names.

## What the letters mean

**TF-IDF = term frequency × inverse document frequency.**

- **Term frequency (TF)**: how often the word appears **in this message**. (Just the bag-of-words count from Part 2.)
- **Inverse document frequency (IDF)**: **large for rare words, small for common ones**, measured across **all** messages:

> idf(w) = ln( N / df(w) )

Here **N** is the number of messages and **df(w)** ("document frequency") is how many of them contain the word w. `ln` is the natural logarithm.

Two quick sanity checks:

- A word in **every** message gets ln(N/N) = ln 1 = **0**. It carries no information, so it gets no weight.
- A word in **just one** message gets the **biggest** weight, ln N.

![IDF curve]({{ "/assets/images/text-classification-bayesian-networks/03-idf-curve.png" | relative_url }})
*The rarer the word (left), the bigger its IDF weight. The dashed line is scikit-learn's smoothed version.*

## A worked example

Four short messages (N = 4):

| # | Message |
|---|---|
| 1 | win a free phone now |
| 2 | free pizza tonight |
| 3 | pizza party at home tonight |
| 4 | call me now |

Look at message 1. "phone" and "win" occur in only **1** message; "free" and "now" occur in **2**.

**Textbook formula:**

- idf(phone) = ln(4/1) = **1.386**
- idf(free) = ln(4/2) = **0.693**

So the rarer word gets **twice** the weight. ("a" is dropped by scikit-learn's tokeniser, as we saw in Part 2.)

### What scikit-learn actually computes

`TfidfVectorizer` uses a slightly **smoothed** version, so no word ever gets exactly zero and there's never a division by zero:

> idf(w) = ln( (1 + N) / (1 + df) ) + 1

Then it **scales each row to length 1** (so long and short messages are comparable). Let's do it by hand for message 1, where every kept word appears once (TF = 1):

1. idf(phone) = idf(win) = ln(5/2) + 1 = **1.916**; idf(free) = idf(now) = ln(5/3) + 1 = **1.511**
2. length = √(1.916² + 1.916² + 1.511² + 1.511²) = √11.910 = **3.451**
3. weights: 1.916 / 3.451 = **0.555** and 1.511 / 3.451 = **0.438**

These are exactly the numbers scikit-learn prints.

![TF-IDF weights]({{ "/assets/images/text-classification-bayesian-networks/03-tfidf-weights.png" | relative_url }})
*Every kept word appears once in message 1, but the words that are rarer across the 4 messages get a higher weight.*

> **Key idea:** TF says "this word is important **here**". IDF says "this word is unusual **in general**". Multiply them and the words that are both present and distinctive stand out.

## When to use it

TF-IDF is the default in search engines and many text models. For **Multinomial Naive Bayes** (Parts 4–8) we usually feed plain **counts**, because the model is built around counting words. But TF-IDF is worth knowing, and it often helps other models like logistic regression and SVMs.

## Try it

Using the textbook formula, what is idf("pizza") for the four messages above? *(It appears in 2 messages: ln(4/2) = 0.693.)*

## Full code

This script computes textbook IDF, then reproduces scikit-learn's TF-IDF row for message 1 by hand, and finally checks the two agree.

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
