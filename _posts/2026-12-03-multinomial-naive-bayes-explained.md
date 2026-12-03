---
layout: post
title: "Multinomial Naive Bayes Explained Simply (Part 4)"
date: 2026-12-03 10:04:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, text-classification, python]
description: The story behind Multinomial Naive Bayes, the two kinds of numbers it learns (priors and word likelihoods) and the scoring rule it uses to classify a message, coded from scratch.
series: text-classification-bayesian-networks
---

We can now turn a message into word counts. Next we need a model that looks at those counts and says "Food" or "Sports", "spam" or "normal". The classic choice for text is **Multinomial Naive Bayes**. It is fast, needs very little data, and its training step is nothing more than counting.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`04_multinomial_naive_bayes.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/04_multinomial_naive_bayes.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 4 of 13

## The story the model tells

Every model makes assumptions about how the data was created. Multinomial Naive Bayes imagines a very simple (and honestly silly) story of how a message is written:

1. First, a **class** is chosen (Food or Sports), with probability **P(c)**.
2. Then **every word is pulled independently** from that class's own bag of words, with probability **P(w \| c)**. Order is ignored.

![The story behind Multinomial Naive Bayes]({{ "/assets/images/text-classification-bayesian-networks/04-nb-story.png" | relative_url }})
*Real writers don't work like this, but the story works surprisingly well for classifying.*

Nobody writes like this. But the story is good enough to tell *which bag the words most likely came from*, and that is all we need.

## The two kinds of numbers it learns

We'll use a tiny training set:

| # | Words | Class |
|---|---|---|
| 1 | pizza burger pizza | Food |
| 2 | pizza pizza pasta | Food |
| 3 | pizza fries | Food |
| 4 | goal match pizza | Sports |

**1. The prior, P(c):** the fraction of training messages in class c.

- P(Food) = 3/4 = 0.75
- P(Sports) = 1/4 = 0.25

**2. The likelihood, P(w \| c):** for each word, how often it shows up in class c.

> P(w \| c) = (times w appears in class-c messages) / (total words in class-c messages)

The Food messages contain 3 + 3 + 2 = **8 words**, and "pizza" is 5 of them, so P(pizza \| Food) = 5/8. The Sports message has 3 words, so P(pizza \| Sports) = 1/3.

![Word likelihoods by class]({{ "/assets/images/text-classification-bayesian-networks/04-nb-likelihoods.png" | relative_url }})
*Training is just counting. Notice the zeros: "goal" never appears in Food. We fix that in Part 6.*

> **Watch out:** P(w \| c) divides by the **total number of words** in class c, **not** the number of messages. Multinomial NB counts word *occurrences*. Dividing by 3 messages would give P(pizza \| Food) = 5/3, which is bigger than 1 and impossible.

## The scoring rule

To classify a new message, compute a score for every class and pick the biggest:

> ŷ = argmax over c of [ log P(c) + Σ over words in the message of count(w) · log P(w \| c) ]

In plain words:

1. **Start** with how common the class is: log P(c).
2. For **every word** in the message, **add** how typical it is of the class: log P(w \| c).
3. A word that appears 3 times is added **3 times**.
4. **argmax** means "pick the class with the largest total".

Why logs and adding, instead of multiplying probabilities? That is the whole topic of Part 5. For now, think of it as "the same thing, but safer for computers".

### A tiny worked example

Classify "pizza pizza" (both words seen in training):

- Food: ln 0.75 + 2 × ln(5/8) = −0.288 − 0.940 = **−1.228**
- Sports: ln 0.25 + 2 × ln(1/3) = −1.386 − 2.197 = **−3.584**

−1.228 is larger (closer to 0), so the prediction is **Food**. That makes sense: pizza is far more typical of Food.

> **Key idea:** Multinomial Naive Bayes = "how common is this class?" plus "how typical is each word of this class?", added up in logs. Highest total wins.

## Why "naive"?

The model assumes words are independent once you know the class: seeing "free" doesn't change the chance of seeing "money" in spam. That's obviously false for real language, which is why it's called naive. Yet the *ranking* of classes is often still right, which is what classification needs.

## Full code

The script trains by counting, prints the priors and likelihoods, then scores "pizza pizza" with the rule above.

{% raw %}
```python
"""
Part 4 - Multinomial Naive Bayes: the two kinds of numbers it learns.
  prior       P(c)     = messages in class c / all messages
  likelihood  P(w | c) = times w appears in class c / total words in class c
and the scoring rule
  score(c) = log P(c) + sum over words of count(w) * log P(w | c)
(No smoothing yet - that is Part 6. Here the test message only uses seen words.)
Run:  python 04_multinomial_naive_bayes.py
"""
import math
from collections import Counter

train = [("pizza burger pizza", "Food"),
         ("pizza pizza pasta", "Food"),
         ("pizza fries", "Food"),
         ("goal match pizza", "Sports")]
classes = ["Food", "Sports"]

# ---------- Training = counting ----------
prior = {c: sum(label == c for _, label in train) / len(train) for c in classes}
word_counts = {c: Counter() for c in classes}
for text, label in train:
    word_counts[label].update(text.split())
total_words = {c: sum(word_counts[c].values()) for c in classes}

print("Priors P(c):", prior)
print("Total words per class:", total_words, " <- divide by WORDS, not messages")
for c in classes:
    probs = {w: f"{n}/{total_words[c]} = {n / total_words[c]:.3f}" for w, n in word_counts[c].items()}
    print(f"P(w | {c}):", probs)
print()


# ---------- Scoring = adding logs ----------
def score(text, c):
    s = math.log(prior[c])                                 # how common the class is
    for w, n in Counter(text.split()).items():
        s += n * math.log(word_counts[c][w] / total_words[c])  # how typical each word is, n times
    return s


test = "pizza pizza"
scores = {c: score(test, c) for c in classes}
print(f"Test message: {test!r}")
for c, s in scores.items():
    print(f"  score({c}) = {s:.3f}")
print("Prediction (argmax):", max(scores, key=scores.get))
```
{% endraw %}

**Output:**

{% raw %}
```text
Priors P(c): {'Food': 0.75, 'Sports': 0.25}
Total words per class: {'Food': 8, 'Sports': 3}  <- divide by WORDS, not messages
P(w | Food): {'pizza': '5/8 = 0.625', 'burger': '1/8 = 0.125', 'pasta': '1/8 = 0.125', 'fries': '1/8 = 0.125'}
P(w | Sports): {'goal': '1/3 = 0.333', 'match': '1/3 = 0.333', 'pizza': '1/3 = 0.333'}

Test message: 'pizza pizza'
  score(Food) = -1.228
  score(Sports) = -3.584
Prediction (argmax): Food
```
{% endraw %}

Try changing the test message to "pizza goal". You'll get an error from `math.log(0)`, because "goal" never appeared in Food. That crash is exactly the zero-count problem we solve in Part 6.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. **Multinomial Naive Bayes Explained Simply** (you are here)
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 3]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }}) · [Next: Part 5]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }}) →
