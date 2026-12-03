---
layout: post
title: "Bag of Words: Turning Text Into Numbers (Part 2)"
date: 2026-12-03 10:02:00 +0500
categories: [Machine Learning]
tags: [machine-learning, nlp, bag-of-words, scikit-learn, python]
description: Learn how a computer turns sentences into numbers with lower-casing, tokenisation, a vocabulary and bag-of-words vectors, built from scratch and with scikit-learn's CountVectorizer.
series: text-classification-bayesian-networks
---

Machine learning models only understand **numbers**, not sentences. So before we can ask "is this message spam?", we must turn the message into a list of numbers. The simplest way to do it is surprisingly powerful: **count the words**.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`02_bag_of_words.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/02_bag_of_words.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 2 of 13

> **Picture it:** Cut a message into single words with scissors and throw them in a bag. You can no longer read the sentence, but you can still count: two "free", one "win", one "money". That bag already tells you a lot about whether the message is spam.

That is literally why it's called a **bag of words**.

## Step by step: from raw text to a count vector

![From raw text to a count vector]({{ "/assets/images/text-classification-bayesian-networks/02-bow-pipeline.png" | relative_url }})
*From raw text to a count vector, one step at a time.*

1. **Lower-case** everything, so "Free" and "free" count as the same word.
2. **Tokenise**: split the text into words, called **tokens**. "win free money now" → `[win, free, money, now]`.
3. *Optional:* remove **stop words** (very common words like "the", "a", "is"), punctuation and numbers.
4. *Optional:* **stemming / lemmatisation**, which cuts words to a root: "winning", "wins" → "win".

Here is steps 1 and 2 in Python, using a regular expression that keeps only letters and digits:

{% raw %}
```python
import re

def tokenise(text):
    return re.findall(r"[a-z0-9]+", text.lower())

tokenise("Win FREE money, free!")   # ['win', 'free', 'money', 'free']
```
{% endraw %}

## The vocabulary and the bag

Two new words you'll see everywhere:

- **Vocabulary V**: every *distinct* word seen in the **training** messages. **\|V\|** (read "size of V") is how many words it has.
- **Bag of words (BoW)**: each message becomes a row of \|V\| numbers. Entry *j* counts how often vocabulary word *j* appears in the message.

![Bag-of-words matrix]({{ "/assets/images/text-classification-bayesian-networks/02-bow-matrix.png" | relative_url }})
*Three messages, five vocabulary words. Each row is one message; each column is one word.*

For example, "win free money, free!" becomes `free=2, meeting=0, money=1, tomorrow=0, win=1`.

### Sparse vectors

Real vocabularies have tens of thousands of words, but one message uses only a handful, so almost every entry is 0. A vector that is mostly zeros is called **sparse**. scikit-learn stores it in a special "sparse matrix" format that only remembers the non-zero entries, which saves a huge amount of memory.

> **Watch out:** scikit-learn's `CountVectorizer` keeps only tokens with **2 or more letters** by default. That is why "a" in "win a free phone now" never reaches the vocabulary. This is not a bug; it's the default `token_pattern`.

## What a bag forgets: word order

"dog bites man" and "man bites dog" go into the bag as the **same three words**, even though one is everyday life and the other is news.

The fix is to also count **pairs of neighbouring words**, called **bigrams** (or n-grams in general). "dog bites man" contains the pairs "dog bites" and "bites man"; "man bites dog" contains "man bites" and "bites dog". Now the rows differ:

![Unigrams vs bigrams]({{ "/assets/images/text-classification-bayesian-networks/02-bigrams.png" | relative_url }})
*Left: single words give identical rows. Right: word pairs bring a little order back.*

In scikit-learn this is one argument: `CountVectorizer(ngram_range=(1, 2))` counts single words **and** pairs.

## Four flavours of bag of words

| Variant | What each entry holds | Used for |
|---|---|---|
| Count BoW | How many times the word occurs | Multinomial Naive Bayes (this series) |
| Binary BoW | 1 if the word appears at all, else 0 | Bernoulli Naive Bayes |
| TF-IDF | Count × a weight that is small for words found almost everywhere | Search engines, many text models (Part 3) |
| n-grams | Also counts runs of n words in a row, e.g. "not good" | Keeping a little word order |

> **Key idea:** A bag of words throws away grammar and order but keeps *which words* appear and *how often*. For deciding "spam or not", that is usually enough.

## Try it

Write the count vector for "free free free meeting" using the vocabulary `{free, meeting, money, tomorrow, win}`. *(Answer: 3, 1, 0, 0, 0.)*

## Full code

The script below does everything in this post: preprocessing by hand, a bag of words from scratch, the same thing with scikit-learn, the 2-letter watch-out, and unigrams vs bigrams.

{% raw %}
```python
"""
Part 2 - Turning text into numbers (bag of words).
1. Preprocess by hand: lower-case, tokenise, remove stop words
2. Build a vocabulary and count vectors from scratch
3. Do the same thing with scikit-learn's CountVectorizer
4. Show what a bag forgets (word order) and how bigrams bring some back
Run:  python 02_bag_of_words.py
"""
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

STOP_WORDS = {"a", "an", "the", "is", "at", "to"}


def tokenise(text, remove_stop_words=False):
    """Lower-case the text and cut it into words (tokens)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())   # letters/digits only, punctuation dropped
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


# ---------- 1. Preprocessing, step by step ----------
raw = "Win FREE money, free!"
print("Raw text    :", raw)
print("Lower-case  :", raw.lower())
print("Tokens      :", tokenise(raw))
print("Bag (counts):", dict(Counter(tokenise(raw))))
print()

# ---------- 2. Vocabulary + bag of words from scratch ----------
docs = ["win free money, free!", "meeting tomorrow"]
tokenised = [tokenise(d) for d in docs]
vocab = sorted({w for tokens in tokenised for w in tokens})   # every distinct word
print("Vocabulary V:", vocab, "| |V| =", len(vocab))

rows = []
for tokens in tokenised:
    counts = Counter(tokens)
    rows.append([counts[w] for w in vocab])                     # one number per vocabulary word
print(pd.DataFrame(rows, columns=vocab, index=docs))
print()

# ---------- 3. Same thing with scikit-learn ----------
cv = CountVectorizer()
X = cv.fit_transform(docs)            # fit = build vocabulary, transform = count
print("scikit-learn vocabulary:", list(cv.get_feature_names_out()))
print(pd.DataFrame(X.toarray(), columns=cv.get_feature_names_out(), index=docs))
print("Stored as a sparse matrix:", type(X).__name__)
print()

# Watch out: the default token pattern keeps words of 2+ letters only
cv2 = CountVectorizer().fit(["win a free phone now"])
print("'a' is dropped by default:", list(cv2.get_feature_names_out()))
print()

# ---------- 4. Word order: unigrams vs bigrams ----------
pair = ["dog bites man", "man bites dog"]
uni = CountVectorizer(ngram_range=(1, 1)).fit(pair)
bi = CountVectorizer(ngram_range=(2, 2)).fit(pair)
print("Single words (identical rows):")
print(pd.DataFrame(uni.transform(pair).toarray(), columns=uni.get_feature_names_out(), index=pair))
print("\nWord pairs (rows differ):")
print(pd.DataFrame(bi.transform(pair).toarray(), columns=bi.get_feature_names_out(), index=pair))
```
{% endraw %}

**Output:**

{% raw %}
```text
Raw text    : Win FREE money, free!
Lower-case  : win free money, free!
Tokens      : ['win', 'free', 'money', 'free']
Bag (counts): {'win': 1, 'free': 2, 'money': 1}

Vocabulary V: ['free', 'meeting', 'money', 'tomorrow', 'win'] | |V| = 5
                       free  meeting  money  tomorrow  win
win free money, free!     2        0      1         0    1
meeting tomorrow          0        1      0         1    0

scikit-learn vocabulary: ['free', 'meeting', 'money', 'tomorrow', 'win']
                       free  meeting  money  tomorrow  win
win free money, free!     2        0      1         0    1
meeting tomorrow          0        1      0         1    0
Stored as a sparse matrix: csr_matrix

'a' is dropped by default: ['free', 'now', 'phone', 'win']

Single words (identical rows):
               bites  dog  man
dog bites man      1    1    1
man bites dog      1    1    1

Word pairs (rows differ):
               bites dog  bites man  dog bites  man bites
dog bites man          0          1          1          0
man bites dog          1          0          0          1
```
{% endraw %}

Our hand-made table and scikit-learn's table are identical, which is the best proof that you now understand what `CountVectorizer` does inside.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. **Bag of Words: Turning Text Into Numbers** (you are here)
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
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 1]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }}) · [Next: Part 3]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }}) →
