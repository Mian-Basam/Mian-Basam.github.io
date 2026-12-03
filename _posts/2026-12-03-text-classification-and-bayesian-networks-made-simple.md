---
layout: post
title: "Text Classification and Bayesian Networks, Made Simple (Part 1: The Big Picture)"
date: 2026-12-03 10:01:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, bayesian-networks, nlp, python]
description: A beginner-friendly roadmap to text classification with Naive Bayes and reasoning with Bayesian networks. No maths background needed, with everyday examples, pictures and a 30-line Python preview.
series: text-classification-bayesian-networks
---

How does your phone know that "WIN a FREE phone NOW" is spam, but "meeting at 10 tomorrow" is not? And how could a computer look at one clue, like *you were late to class*, and work out the most likely reason?

Both questions have the same answer: **counting, plus one simple rule about updating your beliefs, called Bayes' rule.** This 13-part series explains the whole story from zero. No heavy maths, lots of pictures, and every number is worked out by hand and then checked with Python.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`01_big_picture.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/01_big_picture.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 1 of 13

<!-- -->

> **Before you start:** You need no machine learning or statistics background. If you know what a percentage is ("50% of messages are spam"), you are ready. Some Python helps for the code, but every idea is explained in words first.
>
> **You will learn:** what the whole series covers, the one idea that everything rests on (Bayes' rule), and what a complete working example looks like.

## What this series covers

The series has two halves.

![Series roadmap]({{ "/assets/images/text-classification-bayesian-networks/01-series-roadmap.png" | relative_url }})
*The 13 parts at a glance. The first half teaches a computer to read; the second teaches it to reason about causes.*

**Half 1: Teach a computer to read (Parts 2 to 8).** We turn messages into numbers by counting words, then sort them into groups with a method called **Naive Bayes**. This is the classic spam filter. Along the way we fix two practical problems: numbers so tiny that a computer rounds them to zero, and words the computer has never seen before.

**Half 2: Reason about causes (Parts 9 to 13).** We meet **Bayesian networks**: simple diagrams of what causes what. They let a computer go *backwards* from a clue ("I'm late") to its likely cause ("was there a traffic jam?").

> **New word: Text classification**
> Putting a piece of text into one of a few groups (called **classes**). "Spam or not spam" is text classification. So is "is this review positive or negative?".

## The one idea underneath everything: Bayes' rule

Everything in this series rests on one idea. Let's meet it with an everyday story first, then the formula.

> **Picture it:** A doctor hears that a patient has a **fever**. Before hearing that, flu was not especially likely; it's one of many possible illnesses. But a fever fits flu very well. So after hearing "fever", the doctor's belief in flu goes **up**. The doctor combined *what they believed before* with *how well the clue fits*.

That is all Bayes' rule says:

> **new belief ∝ how well the clue fits × old belief**
>
> P(c \| x) ∝ P(x \| c) · P(c)

Don't let the symbols scare you. Let's read them one at a time.

> **New word: P( )**
> P means "probability", a number from 0 (impossible) to 1 (certain). P(spam) = 0.5 means "50% chance of spam".

<!-- -->

> **New word: The bar "\|"**
> Read "\|" as **"given"**. P(fever \| flu) means "the chance of a fever, **given** that the person has flu".

![Bayes' rule in one picture]({{ "/assets/images/text-classification-bayesian-networks/01-bayes-rule.png" | relative_url }})
*Old belief times how well the clue fits gives the new belief.*

| Symbol | Name | Plain meaning | Spam example |
|---|---|---|---|
| P(c) | prior | How common the class is *before* you look at the message | Half of all messages are spam |
| P(x \| c) | likelihood | If the class were c, how likely is this message? | Spam messages often say "free" |
| P(c \| x) | posterior | What we believe *after* reading the message | This one is 98.6% spam |

> **New word: ∝ (proportional to)**
> It means "goes up and down together with". In practice: work out the right-hand side for every class, then divide each result by their total so they add up to 1 (100%).

<!-- -->

> **Example:** Imagine 2 classes, spam and normal, and after multiplying we get spam = 0.03 and normal = 0.01. Total = 0.04. So P(spam) = 0.03 / 0.04 = **75%** and P(normal) = 0.01 / 0.04 = **25%**. That's the "divide by the total" step.

## A quick look at Naive Bayes

**Naive Bayes** is Bayes' rule applied to many clues at once, for example every word in a message. It makes one simplifying ("naive") assumption: once you know the class, **the clues don't affect each other**. That lets us simply multiply one small probability per word:

> ŷ = argmax over c of P(c) · Π P(xⱼ \| c)

<!-- -->

> **New word: ŷ and xⱼ**
> **ŷ** (say "y-hat") is the model's **guess** for the class. **x₁, x₂, x₃, …** are the clues, for example the words of a message, and **xⱼ** just means "clue number j". So P(xⱼ \| c) is "how likely is this word, if the message is in class c?"

<!-- -->

> **In plain English:** For each class (spam, normal), start with how common it is, then multiply in how typical each word is for that class. The class with the biggest result wins. **argmax** just means "the one that gives the biggest value", and **Π** means "multiply all of these together".

Training this model is nothing more than **counting** words. But counting has one weakness: if a word was never seen in a class, its count is zero, and multiplying by zero wipes out everything. Fixing that is Part 6.

## What you will be able to do by the end

1. Turn text into numbers by counting words (bag of words).
2. Explain how Naive Bayes sorts messages, and why programs add "logs" instead of multiplying.
3. Fix the "zero count" problem with Laplace smoothing.
4. Classify a message **by hand**, with pen and paper.
5. Draw a Bayesian network (circles and arrows) and write down its probabilities.
6. Answer questions like "I'm late; was there a traffic jam?" and explain the surprising effect called **explaining away**.

## The whole series in one minute

> **Key idea:** Count the words in a message. For each class, add up how typical each word is for that class, plus how common the class is. Add one to every count so no word is ever "impossible". The highest score wins.
>
> A **Bayesian network** takes this further: draw an arrow for each "this affects that", give each circle a small table of probabilities, and multiply the tables together.

## The everyday data we'll use

Every example uses tiny, friendly data so you can check every number with a pen:

- **Short phone messages** (spam vs normal) for the spam filter.
- **A Food vs Sports quiz**: "pizza burger pizza" is Food, "goal match pizza" is Sports.
- **A "late to class" story** with three yes/no facts: Overslept, Traffic jam, Late.

## Set up Python once

If you want to run the code, install these free libraries with one command:

{% raw %}
```bash
pip install numpy pandas scikit-learn matplotlib pgmpy
```
{% endraw %}

> **In plain English:** Type this into a **terminal** (Command Prompt or PowerShell on Windows, Terminal on Mac). `pip` is Python's tool for installing libraries (ready-made code). **numpy** and **pandas** handle numbers and tables, **scikit-learn** is the most popular machine learning library for Python, **matplotlib** draws charts, and **pgmpy** builds Bayesian networks.

pgmpy 1.0 and later needs Python 3.10 or newer. Any editor works: VS Code, Jupyter Notebook or Spyder.

> **Recap:**
>
> - **Text classification** means putting text into groups, like spam vs normal.
> - **Bayes' rule:** new belief ∝ how well the clue fits × old belief.
> - **Naive Bayes** applies Bayes' rule word by word, and training is just counting.
> - **Bayesian networks** are diagrams of causes that let a computer reason backwards from clues.

## Full code: a 30-line preview

This preview runs both halves of the series. Don't worry if parts look new; each piece gets its own post.

> **In plain English:** The first half trains a tiny spam filter on 4 messages and tests it on 2 new ones. The second half asks: "If you are late, how likely is it that there was a traffic jam?"

{% raw %}
```python
"""
Part 1 - The big picture.
A 30-line preview of everything in this series:
  half 1: turn messages into word counts and classify them with Naive Bayes
  half 2: describe "what causes what" with a tiny Bayesian network
Run:  python 01_big_picture.py
"""
from itertools import product

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------- Half 1: text classification ----------
messages = ["win a free phone now", "free money claim now",      # spam
            "meeting at 10 tomorrow", "see you at the meeting"]  # normal
labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()            # text -> word counts (bag of words)
X = vectorizer.fit_transform(messages)
model = MultinomialNB(alpha=1.0)          # Naive Bayes with Laplace smoothing
model.fit(X, labels)

new = ["free phone money", "meeting tomorrow"]
for text, label in zip(new, model.predict(vectorizer.transform(new))):
    print(f"{text!r:22} -> {label}")

# ---------- Half 2: a Bayesian network ----------
# Overslept (O) and Traffic jam (T) can each make you Late (L).
P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.80,
       (True, False): 0.90, (True, True): 0.99}

def joint(o, t, late=True):
    p = P_L[(o, t)]
    return P_O[o] * P_T[t] * (p if late else 1 - p)

p_late = sum(joint(o, t) for o, t in product([True, False], repeat=2))
p_traffic_and_late = sum(joint(o, True) for o in [True, False])
print("P(traffic jam | you are late) =", round(p_traffic_and_late / p_late, 3))
```
{% endraw %}

**Output:**

{% raw %}
```text
'free phone money'     -> spam
'meeting tomorrow'     -> ham
P(traffic jam | you are late) = 0.603
```
{% endraw %}

The first two lines show a tiny spam filter at work (**ham** is the usual nickname for a normal, non-spam message). The last line says: if you are late, there is about a **60%** chance there was a traffic jam, up from **20%** before you knew you were late. By Part 10 you'll be able to compute that 0.603 by hand.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. **Text Classification and Bayesian Networks, Made Simple** (you are here)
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
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

[Next: Part 2]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }}) →
