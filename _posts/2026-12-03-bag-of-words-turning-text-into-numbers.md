---
layout: post
title: "Bag of Words: Turning Text Into Numbers (Part 2)"
date: 2026-12-03 10:02:00 +0500
categories: [Machine Learning]
tags: [machine-learning, nlp, bag-of-words, scikit-learn, python]
description: A gentle, beginner-friendly guide to how a computer turns sentences into numbers by simply counting words, built step by step from scratch and then with scikit-learn's CountVectorizer.
series: text-classification-bayesian-networks
---

A computer cannot read. It only understands **numbers**. So before a computer can decide "is this message spam?", we must turn the message into numbers. The simplest way to do that is also surprisingly powerful: **count the words**.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`02_bag_of_words.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/02_bag_of_words.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 2 of 13

<!-- -->

> **Before you start:** You don't need any maths or machine learning knowledge. If you can count, you can follow this post. Knowing a little Python helps for the code at the end, but you can skip the code and still understand every idea.
>
> **You will learn:** what a "token", a "vocabulary" and a "bag of words" are, how to turn any sentence into a row of numbers, and what this simple trick forgets.

## Why do we need numbers at all?

Think about how a calculator works. You can type `2 + 3`, but you cannot type "is this email rude?". Machine learning models are the same: they do maths, and maths needs numbers.

So our job in this post is simple to describe:

> **In plain English:** Take a sentence like "Win FREE money, free!" and turn it into a short list of numbers, in a way that keeps the useful information.

## The idea in one picture: a bag

> **Picture it:** Print a message on paper. Cut out every word with scissors and throw the pieces into a bag. Shake the bag. You can no longer read the sentence, because the order is gone. But you can still tip the bag out and count: two "free", one "win", one "money". That count already tells you a lot: this message is probably spam.

That is literally why the method is called a **bag of words**. We keep *which* words appear and *how many times*, and we throw away the order.

## Step by step: from a sentence to numbers

Let's follow one message all the way: **"Win FREE money, free!"**

![From raw text to a count vector]({{ "/assets/images/text-classification-bayesian-networks/02-bow-pipeline.png" | relative_url }})
*The journey from raw text to a list of counts, one small step at a time.*

### Step 1: Make everything lower-case

To a computer, "Free", "FREE" and "free" are three different things, because the letters are different. But to us they mean the same word. So we turn everything into small letters first.

> **Example:** "Win FREE money, free!" → "win free money, free!"

### Step 2: Cut the sentence into words (tokenise)

Now we split the sentence into separate words and drop the punctuation (commas, exclamation marks).

> **New word: Token**
> A token is one piece of text after cutting, usually one word. Cutting text into tokens is called **tokenising**.

<!-- -->

> **Example:** "win free money, free!" → `[win, free, money, free]` (4 tokens)

### Step 3 (optional): Remove very common words

Words like "the", "a", "is" and "at" appear in almost every sentence, so they don't help us tell messages apart. These are called **stop words**, and we can remove them. This step is optional.

### Step 4 (optional): Cut words down to their root

"winning", "wins" and "win" are really the same idea. Some programs trim words down to a root form ("win"). This is called **stemming** or **lemmatisation**. Also optional, and we won't need it in this series.

Here are steps 1 and 2 in Python. Don't worry if you have never seen `re` before: it just finds every run of letters and digits in the text.

{% raw %}
```python
import re

def tokenise(text):
    return re.findall(r"[a-z0-9]+", text.lower())

tokenise("Win FREE money, free!")   # ['win', 'free', 'money', 'free']
```
{% endraw %}

## The vocabulary: the list of every word we know

Now that we can cut a message into tokens, we need a fixed list of words to count against.

> **New word: Vocabulary**
> The vocabulary (written **V**) is the list of every *different* word found in our **training** messages, the examples we learn from. **\|V\|** (read "size of V") is simply how many words are on that list.

<!-- -->

> **Example:** Suppose our training messages are:
>
> 1. "win free money, free!"
> 2. "meeting tomorrow"
>
> Every different word, sorted alphabetically: **free, meeting, money, tomorrow, win**. So the vocabulary has 5 words, and \|V\| = 5.

## The bag of words: one row of counts per message

Now the main trick. For each message, we write one number for every vocabulary word: **how many times that word appears in the message**.

> **New word: Bag of words (BoW)**
> A way to represent a message as a row of \|V\| numbers. Number *j* in the row counts how often vocabulary word *j* appears in the message.

<!-- -->

> **Example:** Message 1, "win free money, free!"
>
> | Vocabulary word | free | meeting | money | tomorrow | win |
> |---|---|---|---|---|---|
> | Count | 2 | 0 | 1 | 0 | 1 |
>
> So the message becomes the numbers **2, 0, 1, 0, 1**. That's it. The sentence is now numbers.

Do the same for every message and stack the rows. You get a table, also called a **matrix**:

![Bag-of-words matrix]({{ "/assets/images/text-classification-bayesian-networks/02-bow-matrix.png" | relative_url }})
*Three messages and five vocabulary words. Each row is one message; each column is one word; each cell is a count.*

> **Quick check:** Using the vocabulary {free, meeting, money, tomorrow, win}, what is the row for "free free free meeting"? *(Answer: 3, 1, 0, 0, 0.)*

### Most of the numbers are zero

A real vocabulary can have tens of thousands of words, but one message uses only a handful of them. So almost every number in a row is 0.

> **New word: Sparse**
> A list of numbers that is mostly zeros is called sparse. **scikit-learn** (the most popular free machine learning library for Python) stores these cleverly by remembering only the non-zero numbers, which saves a lot of memory.

<!-- -->

> **Watch out:** scikit-learn's `CountVectorizer` (the tool that builds bags of words for you) ignores words with only **one letter** by default. So "a" in "win a free phone now" never reaches the vocabulary. This is not a bug; it's simply the default setting.

## What does a bag forget? Word order

Remember the shaken bag? Order is lost. That causes one famous problem:

> **Example:** "dog bites man" and "man bites dog" contain exactly the same three words. In a bag of words, both become the same row: bites = 1, dog = 1, man = 1. But one is everyday life and the other is front-page news!

### The fix: also count pairs of words

Instead of only single words, we can also count **neighbouring pairs** of words.

> **New word: Bigram (and n-gram)**
> A bigram is two words that sit next to each other, like "dog bites". An n-gram is the same idea with *n* words in a row (a trigram is 3 words, and so on).

- "dog bites man" contains the pairs **"dog bites"** and **"bites man"**.
- "man bites dog" contains the pairs **"man bites"** and **"bites dog"**.

Now the two rows are different, so the computer can tell the sentences apart.

![Unigrams vs bigrams]({{ "/assets/images/text-classification-bayesian-networks/02-bigrams.png" | relative_url }})
*Left: counting single words gives identical rows. Right: counting word pairs brings a little order back.*

In scikit-learn, this is one setting: `CountVectorizer(ngram_range=(1, 2))` counts single words **and** pairs.

## More n-gram examples, step by step

N-grams are easiest to understand by doing a few by hand. Grab a pen and try each one before reading the answer.

### Example 1: Cutting one sentence into 1-, 2- and 3-word pieces

Take the sentence **"we love machine learning"**. It has 4 words. Slide a "window" along the sentence, one word at a time:

> **Example:**
>
> | Window size | Name | Pieces | How many |
> |---|---|---|---|
> | 1 word | unigrams | we · love · machine · learning | 4 |
> | 2 words | bigrams | we love · love machine · machine learning | 3 |
> | 3 words | trigrams | we love machine · love machine learning | 2 |

<!-- -->

> **Key idea:** A sentence with **L** words has **L − n + 1** n-grams. Here L = 4, so: unigrams 4 − 1 + 1 = **4**, bigrams 4 − 2 + 1 = **3**, trigrams 4 − 3 + 1 = **2**.

<!-- -->

> **Picture it:** Hold a paper strip with a hole that shows exactly 2 words, and slide it along the sentence from left to right. Every position of the hole shows one bigram.

### Example 2: Catching "not good"

Two short movie reviews:

- Review A: **"the movie was good"** (positive)
- Review B: **"the movie was not good"** (negative)

**With single words**, the two reviews differ by only one word, "not". The word "good" appears in **both**, so it can't tell them apart.

**With bigrams**, let's list the pairs:

- Review A: "the movie", "movie was", **"was good"**
- Review B: "the movie", "movie was", **"was not"**, **"not good"**

Now count each bigram in each review (alphabetical order):

> **Example:**
>
> | Bigram | movie was | not good | the movie | was good | was not |
> |---|---|---|---|---|---|
> | Review A | 1 | 0 | 1 | 1 | 0 |
> | Review B | 1 | 1 | 1 | 0 | 1 |

The column **"not good"** is 1 only in Review B. A model can learn that "not good" means a bad review, something single words could never show.

### Example 3: The same pair can appear twice

Message: **"free money free money now"** (5 words, so 5 − 2 + 1 = 4 bigrams).

1. Slide the 2-word window: "free money", "money free", "free money", "money now".
2. Count the repeats:

> **Example:**
>
> | Bigram | Count |
> |---|---|
> | free money | **2** |
> | money free | 1 |
> | money now | 1 |
> | **Total** | **4** ✓ (matches L − n + 1) |

### Example 4: The cost: many more columns

Every new n-gram becomes a new column in our table. Take three messages:

1. "win free money now"
2. "free money for you"
3. "call me now please"

Let's count the vocabulary (the columns):

- **Single words:** win, free, money, now, for, you, call, me, please = **9 columns**
- **Bigrams:** each message gives 4 − 2 + 1 = 3, so 9 in total, but "free money" appears twice, so only **8 different** ones. Single words + bigrams = 9 + 8 = **17 columns**
- **Trigrams:** each message gives 4 − 3 + 1 = 2, so **6 different** ones. Everything together = 17 + 6 = **23 columns**

> **Watch out:** Adding n-grams almost **triples** the number of columns here, and most cells are 0. With a big collection of messages this gets large fast. That's why bigrams `(1, 2)` are common, but trigrams and beyond are used carefully.

<!-- -->

> **Quick check:** How many bigrams does "please send the report today" have, and what are they? *(5 words, so 5 − 2 + 1 = 4: "please send", "send the", "the report", "report today".)*

### Check it yourself in Python

```python
from sklearn.feature_extraction.text import CountVectorizer

# 1. Every 1-, 2- and 3-word piece of one sentence
analyse = CountVectorizer(ngram_range=(1, 3)).build_analyzer()
print(analyse("we love machine learning"))

# 2. Bigram counts for two movie reviews
reviews = ["the movie was good", "the movie was not good"]
cv = CountVectorizer(ngram_range=(2, 2)).fit(reviews)
print(list(cv.get_feature_names_out()))
print(cv.transform(reviews).toarray())

# 3. A bigram can appear more than once
cv = CountVectorizer(ngram_range=(2, 2)).fit(["free money free money now"])
row = cv.transform(["free money free money now"]).toarray()[0]
print({str(w): int(n) for w, n in zip(cv.get_feature_names_out(), row)})

# 4. How fast the vocabulary grows
corpus = ["win free money now", "free money for you", "call me now please"]
for r in [(1, 1), (1, 2), (1, 3)]:
    print(r, len(CountVectorizer(ngram_range=r).fit(corpus).get_feature_names_out()), "columns")
```

**Output:**

```text
['we', 'love', 'machine', 'learning', 'we love', 'love machine', 'machine learning', 'we love machine', 'love machine learning']
['movie was', 'not good', 'the movie', 'was good', 'was not']
[[1 0 1 1 0]
 [1 1 1 0 1]]
{'free money': 2, 'money free': 1, 'money now': 1}
(1, 1) 9 columns
(1, 2) 17 columns
(1, 3) 23 columns
```

Every number matches the hand calculations above.

## Four flavours of bag of words

You will meet these names later, so here they are side by side:

| Variant | What each number means | Where it's used |
|---|---|---|
| Count BoW | How many times the word appears | Multinomial Naive Bayes (this series) |
| Binary BoW | 1 if the word appears at all, otherwise 0 | Bernoulli Naive Bayes |
| TF-IDF | A count that is turned down for words found almost everywhere | Search engines and many text models (Part 3) |
| n-grams | Also counts runs of n words, like "not good" | Keeping a little word order |

> **Key idea:** A bag of words throws away grammar and order, but keeps *which words* appear and *how often*. For questions like "spam or not?", that is usually enough.

<!-- -->

> **Recap:**
>
> - Computers need numbers, so we turn each message into a row of counts.
> - **Tokenise:** lower-case the text and cut it into words (tokens).
> - **Vocabulary:** the list of every different word in the training messages; its size is \|V\|.
> - **Bag of words:** for each message, count how often each vocabulary word appears.
> - A bag forgets word order; counting **bigrams** (word pairs) brings some of it back.
> - A sentence with L words has **L − n + 1** n-grams; n-grams help catch phrases like "not good", but add many more columns.

## Full code

The script below does everything in this post, in order: the preprocessing steps by hand, a bag of words built from scratch, the same thing with scikit-learn, the one-letter-word watch-out, and single words vs word pairs.

> **In plain English:** If our hand-made table and scikit-learn's table come out identical, we have proved we understand exactly what scikit-learn does inside.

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

Our hand-made table and scikit-learn's table are identical. You now know exactly what `CountVectorizer` does behind the scenes: lower-case, cut into tokens, build the vocabulary, count.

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
