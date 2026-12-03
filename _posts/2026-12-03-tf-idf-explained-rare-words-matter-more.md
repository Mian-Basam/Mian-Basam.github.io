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

## TF (term frequency), step by step

TF answers one simple question: **how many times does this word appear in this one message?**

> tf(w, message) = number of times the word w appears in the message

<!-- -->

> **Picture it:** You're reading a friend's text message. If they write "sorry" four times, you can tell the message is mostly an apology. Words that are **repeated** usually tell you what the message is about. TF measures exactly that.

### TF example 1: Counting TF by hand

Message: **"free money free money free"**

1. Cut it into words: free, money, free, money, free (5 words).
2. Count each different word:

> **Example:**
>
> | Word | Appears | TF |
> |---|---|---|
> | free | free, ·, free, ·, free | **3** |
> | money | ·, money, ·, money, · | **2** |

So tf(free) = 3 and tf(money) = 2. "free" is the main topic of this message.

> **Key idea:** TF looks at **one message only**. It doesn't care about any other message. (That's IDF's job, below.)

### TF example 2: TF in our four messages

Look back at the four messages above. In every one of them, each word appears **just once**:

- Message 1, "win a free phone now": tf(win) = tf(free) = tf(phone) = tf(now) = **1**
- Message 3, "pizza party at home tonight": every word has tf = **1**

When all TFs are 1, TF can't tell the words apart, so the whole job of picking the important words falls on IDF. That's why the worked example below is mostly about IDF, and why TF-IDF example 3 further down uses messages with repeated words.

### TF example 3: A problem with raw counts: long messages

Raw counts favour long messages. Compare:

- A short message: **"free money"** (2 words). "free" appears 1 time.
- A long 21-word email about lunch and a meeting that mentions "free" once.

Both get tf(free) = 1. But in the short message, "free" is half of everything said; in the email it's a tiny detail. One fix is to divide by the message length:

> relative tf = (times the word appears) / (total words in the message)

<!-- -->

> **Example:**
>
> | Message | Count of "free" | Total words | Relative TF |
> |---|---|---|---|
> | "free money" | 1 | 2 | 1 / 2 = **0.50** |
> | the 21-word email | 1 | 21 | 1 / 21 = **0.05** |

Now the short message, where "free" really matters, scores 10 times higher.

> **In plain English:** scikit-learn doesn't divide by length here. It uses raw counts and fixes the length problem in a different way, at the very end, by **scaling each row to length 1** (you'll see this step below). Both approaches aim at the same goal: long messages shouldn't win just for being long.

### TF example 4: Does 10 times mean 10 times more important?

If a word appears 10 times, is it really 10 times more important than a word that appears once? Usually not. A common fix is to "soften" big counts with a log:

> log-scaled tf = 1 + ln(count)

<!-- -->

> **Example:**
>
> | Count | 1 + ln(count) |
> |---|---|
> | 1 | 1 + 0 = **1.000** |
> | 2 | 1 + 0.693 = **1.693** |
> | 3 | 1 + 1.099 = **2.099** |
> | 10 | 1 + 2.303 = **3.303** |

Going from 1 to 10 repeats now only raises the score from 1 to about 3.3. In scikit-learn, you switch this on with `TfidfVectorizer(sublinear_tf=True)`.

### The three kinds of TF side by side

| Kind | Formula | "free" in "free money free money free" | Used when |
|---|---|---|---|
| Raw count | count | **3** | The default (textbook and scikit-learn) |
| Relative | count / total words | 3 / 5 = **0.6** | Messages have very different lengths |
| Log-scaled | 1 + ln(count) | 1 + ln 3 = **2.099** | Some words repeat a lot |

> **Watch out:** In the rest of this post, TF means the **raw count**, as in the textbook and scikit-learn's default.

<!-- -->

> **Quick check:** What is the raw TF and the relative TF of "pizza" in "pizza pizza party"? *(Raw TF = 2. Relative TF = 2 / 3 = 0.667.)*

#### Check the TF numbers in Python

```python
import math
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Raw term frequency = how many times each word appears in ONE message
msg = "free money free money free"
print("raw tf:", dict(Counter(msg.split())))

# 2. Relative tf = count / total words (fair for short vs long messages)
short = "free money"
long_ = "hi team the free lunch is today and the meeting is moved to room four see you all there thanks bye"
for m in [short, long_]:
    words = m.split()
    print(f"{len(words):2} words -> tf(free) = {words.count('free')}/{len(words)} = {words.count('free') / len(words):.2f}")

# 3. Log-scaled tf = 1 + ln(count): 10 repeats are not 10x as important
for c in [1, 2, 3, 10]:
    print(f"count {c:2} -> 1 + ln({c}) = {1 + math.log(c):.3f}")

# 4. scikit-learn: raw counts by default, log-scaled with sublinear_tf=True (no idf, no scaling)
for sub in [False, True]:
    v = TfidfVectorizer(use_idf=False, norm=None, sublinear_tf=sub).fit([msg])
    print("sublinear_tf =", sub, {str(w): round(float(x), 3) for w, x in zip(v.get_feature_names_out(), v.transform([msg]).toarray()[0])})
```

**Output:**

```text
raw tf: {'free': 3, 'money': 2}
 2 words -> tf(free) = 1/2 = 0.50
21 words -> tf(free) = 1/21 = 0.05
count  1 -> 1 + ln(1) = 1.000
count  2 -> 1 + ln(2) = 1.693
count  3 -> 1 + ln(3) = 2.099
count 10 -> 1 + ln(10) = 3.303
sublinear_tf = False {'free': 3.0, 'money': 2.0}
sublinear_tf = True {'free': 2.099, 'money': 1.693}
```

## IDF (inverse document frequency), step by step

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

## TF-IDF example 1: putting TF and IDF together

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
    (² means "multiply the number by itself", e.g. 1.916² = 1.916 × 1.916 = 3.672, and √ means "square root", the number that multiplied by itself gives the value: √11.910 = 3.451 because 3.451 × 3.451 ≈ 11.910.)
3. **Divide each by the length:** 1.916 / 3.451 = **0.555** and 1.511 / 3.451 = **0.438**

These are exactly the numbers scikit-learn prints.

![TF-IDF weights]({{ "/assets/images/text-classification-bayesian-networks/03-tfidf-weights.png" | relative_url }})
*Every kept word appears once in message 1, but the words that are rarer across the 4 messages get a higher weight.*

> **Key idea:** TF says "this word is important **here**". IDF says "this word is unusual **in general**". Multiply them, and words that are both present and distinctive stand out.

## More worked examples, step by step

One example is never enough to make an idea stick. Here are several more, all using the same four messages (N = 4). Try each one with a calculator before reading the answer.

First, a reference table you'll use in every example:

| Word | In how many messages (df) | Textbook idf = ln(4 / df) | scikit-learn idf = ln(5 / (1 + df)) + 1 |
|---|---|---|---|
| free, now, pizza, tonight | 2 | ln 2 = **0.693** | ln(5/3) + 1 = **1.511** |
| win, phone, party, at, home, call, me | 1 | ln 4 = **1.386** | ln(5/2) + 1 = **1.916** |

> **New word: TF-IDF score**
> For one word in one message: **TF-IDF = (how many times the word is in this message) × (its idf)**. In this section "TF-IDF" means the textbook version unless we say scikit-learn.

### TF-IDF example 2: The TF-IDF of every word in every message

Every word appears only once in its message (TF = 1), so each score is just the word's idf:

> **Example:**
>
> | Message | TF-IDF of each word |
> |---|---|
> | 1. win a free phone now | win **1.386** · phone **1.386** · free 0.693 · now 0.693 |
> | 2. free pizza tonight | free 0.693 · pizza 0.693 · tonight 0.693 |
> | 3. pizza party at home tonight | party **1.386** · at **1.386** · home **1.386** · pizza 0.693 · tonight 0.693 |
> | 4. call me now | call **1.386** · me **1.386** · now 0.693 |

<!-- -->

> **In plain English:** In each message, the bold words are the ones found nowhere else. They are what makes that message different from the others, so they get the highest scores.

<!-- -->

> **Watch out:** In message 3, "at" scores high (1.386) only because it happens to appear in one of our four messages. IDF only knows about the messages you give it. In a real collection of thousands of messages, "at" would be everywhere and its score would drop close to 0. Bigger collections give more sensible weights.

### TF-IDF example 3: When the count (TF) matters

So far every TF was 1. Now let's score two **new** messages, using the idf values learned from our four messages.

**Message: "free free free pizza"**

1. Count: free = 3, pizza = 1.
2. Look up idf: free = 0.693, pizza = 0.693 (both appear in 2 of the 4 messages).
3. Multiply:
    - free: 3 × 0.693 = **2.079**
    - pizza: 1 × 0.693 = **0.693**

"free" scores three times higher simply because it appears three times. That's the **TF** part doing its job.

**Message: "win free free"**

1. Count: win = 1, free = 2.
2. Look up idf: win = 1.386 (rare), free = 0.693 (common).
3. Multiply:
    - win: 1 × 1.386 = **1.386**
    - free: 2 × 0.693 = **1.386**

> **Key idea:** A tie! Using a common word **twice** gives the same score as using a rare word **once**. TF and IDF pull in opposite directions, and TF-IDF balances them.

### TF-IDF example 4: A word that's in every message

Imagine a fifth word, "hello", that appears in **all 4** messages (df = 4).

- Textbook: idf = ln(4/4) = ln 1 = **0**, so its TF-IDF is **0** no matter how many times it appears. 10 × 0 = 0.
- scikit-learn: idf = ln(5/5) + 1 = 0 + 1 = **1**. It's never zero, but it's the **lowest** possible weight.

> **In plain English:** A word that's everywhere tells you nothing about which message you're looking at, so it gets no (or the least) weight.

### TF-IDF example 5: scikit-learn when all words are equally rare

Message 2, **"free pizza tonight"**. All three words have df = 2, so they all get the same scikit-learn idf of **1.511**.

1. **Raw scores:** free = pizza = tonight = 1 × 1.511 = 1.511
2. **Length of the row:** √(1.511² + 1.511² + 1.511²) = √(2.283 × 3) = √6.85 = **2.617**
3. **Divide each by the length:** 1.511 / 2.617 = **0.577**

All three words get **0.577**. When no word is rarer than another, they share the weight equally.

### TF-IDF example 6: scikit-learn on a message with mixed words

Message 3, **"pizza party at home tonight"**.

1. **Raw scores (TF = 1, so just the idf):**
    - party, at, home (df = 1): **1.916** each
    - pizza, tonight (df = 2): **1.511** each
2. **Square each one:** 1.916² = 3.672 and 1.511² = 2.283
3. **Add the squares:** 3 × 3.672 + 2 × 2.283 = 11.016 + 4.566 = **15.582**
4. **Length** = √15.582 = **3.947**
5. **Divide each raw score by the length:**
    - party, at, home: 1.916 / 3.947 = **0.485**
    - pizza, tonight: 1.511 / 3.947 = **0.383**

> **New word: Length of a row (normalising)**
> Square every number, add them up, take the square root. Dividing by this "length" makes every row the same overall size (1), so long and short messages can be compared fairly.

<!-- -->

> **Quick check:** With the textbook formula, what are the TF-IDF scores for "pizza pizza tonight"? *(pizza: 2 × 0.693 = 1.386; tonight: 1 × 0.693 = 0.693.)*

## TF-IDF with word pairs (n-grams)

In Part 2 we saw that **bigrams** (pairs of neighbouring words) keep a little word order. TF-IDF works on them in exactly the same way: a bigram is just one more "word" with its own count and its own idf.

Let's redo message 1, **"win a free phone now"**, with single words **and** bigrams, as `TfidfVectorizer(ngram_range=(1, 2))` does.

**Step 1: List the pieces.** "a" is dropped (one letter), so the words are win, free, phone, now, and the bigrams are formed from those: "win free", "free phone", "phone now". That's **7 pieces**.

**Step 2: Find each piece's df.** Each bigram appears only in message 1 (df = 1). The words keep their df from before.

| Piece | df | scikit-learn idf |
|---|---|---|
| win, phone | 1 | 1.916 |
| free, now | 2 | 1.511 |
| win free, free phone, phone now | 1 | 1.916 |

**Step 3: Add the squares.** Five pieces have 1.916 and two have 1.511:

5 × 3.672 + 2 × 2.283 = 18.360 + 4.566 = **22.926**

**Step 4: Length** = √22.926 = **4.788**

**Step 5: Divide.**

- win, phone, win free, free phone, phone now: 1.916 / 4.788 = **0.400**
- free, now: 1.511 / 4.788 = **0.316**

> **Key idea:** Compare with single words only, where "win" was **0.555**. With bigrams it drops to **0.400**. Nothing is wrong: the row now has 7 pieces instead of 4, and they all share the same total length of 1, so each piece gets a smaller share.

<!-- -->

> **Example:** Message 3 with bigrams gets 9 pieces. The rare ones (party, at, home, and all four bigrams "pizza party", "party at", "at home", "home tonight") each get **0.348**, and the common words pizza and tonight get **0.275**.

### Check it yourself in Python

```python
import math
from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["win a free phone now", "free pizza tonight",
        "pizza party at home tonight", "call me now"]
N = len(docs)
df = {"free": 2, "pizza": 2, "tonight": 2, "now": 2, "win": 1, "phone": 1,
      "party": 1, "at": 1, "home": 1, "call": 1, "me": 1}

# Textbook TF-IDF = count x ln(N / df)
for msg, counts in [("free free free pizza", {"free": 3, "pizza": 1}),
                    ("win free free", {"win": 1, "free": 2})]:
    print(msg, {w: round(c * math.log(N / df[w]), 3) for w, c in counts.items()})

# scikit-learn, single words and then single words + word pairs
for rng in [(1, 1), (1, 2)]:
    tfidf = TfidfVectorizer(ngram_range=rng).fit(docs)
    for i in [0, 2]:
        row = tfidf.transform([docs[i]]).toarray()[0]
        print(rng, docs[i], {str(w): round(float(v), 3)
              for w, v in zip(tfidf.get_feature_names_out(), row) if v > 0})
```

**Output:**

```text
free free free pizza {'free': 2.079, 'pizza': 0.693}
win free free {'win': 1.386, 'free': 1.386}
(1, 1) win a free phone now {'free': 0.438, 'now': 0.438, 'phone': 0.555, 'win': 0.555}
(1, 1) pizza party at home tonight {'at': 0.485, 'home': 0.485, 'party': 0.485, 'pizza': 0.383, 'tonight': 0.383}
(1, 2) win a free phone now {'free': 0.316, 'free phone': 0.4, 'now': 0.316, 'phone': 0.4, 'phone now': 0.4, 'win': 0.4, 'win free': 0.4}
(1, 2) pizza party at home tonight {'at': 0.348, 'at home': 0.348, 'home': 0.348, 'home tonight': 0.348, 'party': 0.348, 'party at': 0.348, 'pizza': 0.275, 'pizza party': 0.348, 'tonight': 0.275}
```

Every number matches the hand calculations above.

## When should you use it?

TF-IDF is the default in search engines and many text models. For **Multinomial Naive Bayes** (Parts 4 to 8) we usually feed plain **counts** instead, because that model is built around counting words. Still, TF-IDF is well worth knowing, and it often helps other models such as logistic regression.

> **Quick check:** Using the textbook formula, what is idf("pizza") for the four messages above? *(It appears in 2 messages: ln(4/2) = 0.693.)*

<!-- -->

> **Recap:**
>
> - **TF** = how often a word appears in this one message. Variants: raw count (default), count ÷ message length, or 1 + ln(count).
> - **IDF** = how rare the word is across all messages; idf = ln(N / df).
> - A word in every message gets IDF 0; a word in only one message gets the biggest IDF.
> - scikit-learn adds smoothing and scales each row to length 1, and we can reproduce its numbers by hand.
> - TF-IDF = count × idf: a common word used twice can score the same as a rare word used once.
> - Bigrams are treated like extra words; with more pieces in a row, each piece's scaled weight gets smaller.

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
