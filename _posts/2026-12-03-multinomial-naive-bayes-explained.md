---
layout: post
title: "Multinomial Naive Bayes Explained Simply (Part 4)"
date: 2026-12-03 10:04:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, text-classification, python]
description: A beginner-friendly explanation of Multinomial Naive Bayes - the story behind it, the two kinds of numbers it learns by counting, and the simple scoring rule it uses to classify a message, coded from scratch.
series: text-classification-bayesian-networks
---

We can now turn a message into word counts. Next we need a model that looks at those counts and says "Food" or "Sports", "spam" or "normal". The classic choice for text is **Multinomial Naive Bayes**. It's fast, needs very little data, and its "training" is nothing more than counting.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`04_multinomial_naive_bayes.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/04_multinomial_naive_bayes.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 4 of 13

<!-- -->

> **Before you start:** You should know what a **bag of words** is (Part 2): a message turned into word counts. It also helps to have read the Bayes' rule section of Part 1, but this post explains everything you need again.
>
> **You will learn:** the simple "story" this model believes about how messages are written, the two kinds of numbers it learns, and how it scores a new message.

<!-- -->

> **New word: Model**
> In machine learning, a model is a recipe that learns from examples and then makes guesses about new cases. Here, the model learns from labelled messages and then guesses the label of a new message.

## The story the model tells

Every model makes some assumption about how the data came to be. Multinomial Naive Bayes imagines a very simple, honestly silly, story of how a message is written:

1. First, a **class** is chosen (Food or Sports), with probability **P(c)**.
2. Then **every word is pulled out independently** from that class's own bag of words, with probability **P(w \| c)**. Order is ignored.

![The story behind Multinomial Naive Bayes]({{ "/assets/images/text-classification-bayesian-networks/04-nb-story.png" | relative_url }})
*Real writers don't work like this, but the story works surprisingly well for classifying.*

> **Picture it:** Imagine two bags of word tiles: a Food bag (lots of "pizza", some "burger", "pasta", "fries") and a Sports bag (mostly "goal", "match"). Someone secretly picks a bag and pulls out a few tiles. You see the tiles: "pizza, pizza, burger". Which bag did they probably come from? That guessing game is exactly what this model plays.

## Our tiny training set

We'll learn from four short, labelled messages:

| # | Words | Class |
|---|---|---|
| 1 | pizza burger pizza | Food |
| 2 | pizza pizza pasta | Food |
| 3 | pizza fries | Food |
| 4 | goal match pizza | Sports |

> **New word: Training data**
> Examples where we already know the right answer (the class). The model learns by counting things in them.

## The two kinds of numbers it learns

### 1. The prior, P(c): how common is each class?

Just the fraction of training messages in each class.

> **Example:**
>
> - 3 of the 4 messages are Food, so P(Food) = 3/4 = **0.75**
> - 1 of the 4 messages is Sports, so P(Sports) = 1/4 = **0.25**

### 2. The likelihood, P(w \| c): how typical is each word of each class?

For each word, how often does it show up in that class's messages?

> P(w \| c) = (times w appears in class-c messages) / (total words in class-c messages)

<!-- -->

> **Example:** Count every word in all the Food messages: 3 + 3 + 2 = **8 words**. "pizza" is 5 of them. So P(pizza \| Food) = 5/8 = **0.625**.
>
> The Sports message has 3 words and "pizza" is 1 of them, so P(pizza \| Sports) = 1/3 = **0.333**.

![Word likelihoods by class]({{ "/assets/images/text-classification-bayesian-networks/04-nb-likelihoods.png" | relative_url }})
*Training is just counting. Notice the zeros: "goal" never appears in Food. We'll fix that in Part 6.*

> **Watch out:** P(w \| c) divides by the **total number of words** in class c, **not** the number of messages. Dividing by 3 messages would give P(pizza \| Food) = 5/3, which is bigger than 1. A probability can never be bigger than 1, so that's impossible.

## The scoring rule: how a new message is classified

To classify a new message, the model computes a **score** for every class and picks the biggest:

> ŷ = argmax over c of [ log P(c) + Σ over words in the message of count(w) · log P(w \| c) ]

That looks scary, so let's read it slowly. **ŷ** (say "y-hat") just means "the class we predict". Here is the rest in plain steps:

> **In plain English:**
>
> 1. **Start** with how common the class is: log P(c).
> 2. For **every word** in the message, **add** how typical that word is of the class: log P(w \| c).
> 3. A word that appears 3 times is added **3 times**.
> 4. **argmax** means: pick the class with the **largest** total.

Why "log" and adding, instead of multiplying the probabilities? That's the whole topic of Part 5. For now, think of it as "the same thing, but safer for computers". (Σ just means "add all of these up".)

### A tiny worked example

Let's classify the message **"pizza pizza"**. Both words were seen in training, so we can use the numbers above. (ln is the natural log; your calculator has it.)

> **Example:**
>
> - **Food score:** ln 0.75 + 2 × ln(5/8) = −0.288 − 0.940 = **−1.228**
> - **Sports score:** ln 0.25 + 2 × ln(1/3) = −1.386 − 2.197 = **−3.584**
>
> −1.228 is larger (closer to 0) than −3.584, so the prediction is **Food**. That makes sense: pizza is far more typical of Food.

<!-- -->

> **Watch out:** Log scores are negative numbers. "Larger" means **closer to zero**. So −1.2 beats −3.6.

<!-- -->

> **Key idea:** Multinomial Naive Bayes = "how common is this class?" plus "how typical is each word of this class?", added up in logs. The highest total wins.

## Why is it called "naive"?

The model assumes words are **independent** once you know the class: seeing "free" in a spam message doesn't change the chance of also seeing "money". That's obviously false for real language, which is why it's called naive. But the *ranking* of classes usually still comes out right, and ranking is all classification needs.

> **Quick check:** Using P(Food) = 0.75 and P(pizza \| Food) = 5/8, what is the Food score for the one-word message "pizza"? *(ln 0.75 + ln 0.625 = −0.288 − 0.470 = −0.758.)*

<!-- -->

> **Recap:**
>
> - **Prior P(c):** fraction of training messages in each class.
> - **Likelihood P(w \| c):** how often a word appears in a class, divided by the **total words** in that class.
> - **Score:** log prior + the log likelihood of every word (repeated words count again). Highest score wins.
> - It's "naive" because it treats words as independent, and it still works well.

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

Try changing the test message to "pizza goal". You'll get an error from `math.log(0)`, because "goal" never appeared in Food. That crash is exactly the "zero-count problem" we solve in Part 6.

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
