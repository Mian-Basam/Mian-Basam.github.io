---
layout: post
title: "Naive Bayes Step by Step: A Full Worked Example by Hand (Part 7)"
date: 2026-12-03 10:07:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, worked-example, python, scikit-learn]
description: Classify "pizza pizza pizza goal match" with Multinomial Naive Bayes in five pen-and-paper steps a beginner can follow, see how smoothing changes the answer, and verify everything with Python and scikit-learn.
series: text-classification-bayesian-networks
---

Time to put Parts 2 to 6 together. We'll classify one message completely by hand, in five small steps, the way you'd do it in an exam. Then we'll check every number with Python.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`07_full_example_by_hand.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/07_full_example_by_hand.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 7 of 13

<!-- -->

> **Before you start:** This post uses ideas from earlier parts: **priors** and **likelihoods** (Part 4), **logs** (Part 5) and **Laplace smoothing** (Part 6). Each step below reminds you what it means, so you can follow along even if you've forgotten.
>
> **You will need:** a pen, paper, and a calculator (your phone's calculator is fine).

**The question:** using the Food/Sports training data and Laplace smoothing (α = 1), is **"pizza pizza pizza goal match"** about Food or Sports?

| # | Words | Class |
|---|---|---|
| 1 | pizza burger pizza | Food |
| 2 | pizza pizza pasta | Food |
| 3 | pizza fries | Food |
| 4 | goal match pizza | Sports |

> **Try it:** Do each step on paper *before* reading the answer. That's the fastest way to really learn this.

## Step 1: Priors (how common is each class?)

> **In plain English:** Before reading the message at all, how likely is each class? Just count the training messages.

3 of the 4 messages are Food and 1 is Sports:

> P(Food) = 3/4, P(Sports) = 1/4

## Step 2: Vocabulary (how many different words?)

List every different word in the training data:

{pizza, burger, pasta, fries, goal, match} → **\|V\| = 6**

## Step 3: Word totals (count the words in each class)

- The Food messages contain 3 + 3 + 2 = **8 words**. "pizza" appears **5** times; "goal" and "match" appear **0** times.
- The Sports message has **3 words**: goal, match and pizza, once each.

## Step 4: Smoothed likelihoods (how typical is each word?)

> **In plain English:** For each word in our message, how typical is it of Food, and of Sports? We use Laplace smoothing (add 1 to the count, add \|V\| = 6 to the total) so no word gets a zero.

Using P(w \| c) = (count + 1) / (total + 6):

| Word | P(word \| Food) | P(word \| Sports) |
|---|---|---|
| pizza | (5 + 1) / (8 + 6) = 6/14 = 3/7 = **0.4286** | (1 + 1) / (3 + 6) = 2/9 = **0.2222** |
| goal | (0 + 1) / 14 = 1/14 = **0.0714** | (1 + 1) / 9 = 2/9 = **0.2222** |
| match | (0 + 1) / 14 = 1/14 = **0.0714** | (1 + 1) / 9 = 2/9 = **0.2222** |

## Step 5: Scores (multiply everything together)

> **In plain English:** For each class, multiply the prior by the likelihood of every word in the message. A word that appears 3 times is multiplied in 3 times.

The message has pizza × 3, goal × 1, match × 1.

- **Food:** 3/4 × (3/7)³ × 1/14 × 1/14 = 0.75 × 0.07872 × 0.005102 = **0.000301**
- **Sports:** 1/4 × (2/9)³ × 2/9 × 2/9 = 0.25 × (2/9)⁵ = 0.25 × 0.000542 = **0.000135**

**Prediction: Food.** Three "pizza"s outweigh "goal match".

> **New word: Posterior**
> The probability of a class *after* seeing the message. To get it, divide each score by the total of all scores, so they add up to 1.

<!-- -->

> P(Food \| message) = 0.000301 / (0.000301 + 0.000135) = **0.690**

So the model is about **69%** sure the message is about Food.

### The same calculation in logs (what code really does)

As we saw in Part 5, computers add logs instead of multiplying, to avoid tiny numbers vanishing:

- Food: ln 0.75 + 3 ln(3/7) + 2 ln(1/14) = −0.288 − 2.542 − 5.278 = **−8.108**
- Sports: ln 0.25 + 5 ln(2/9) = −1.386 − 7.520 = **−8.907**

−8.108 is larger (closer to zero), so Food wins, exactly as before.

![Log score breakdown]({{ "/assets/images/text-classification-bayesian-networks/07-log-score-breakdown.png" | relative_url }})
*Each coloured piece is one part of the log score. Sports loses mainly because of its small prior and the weaker evidence from "pizza".*

> **Key idea:** Sports actually scores *better* on "goal" and "match" (−1.50 each, vs −2.64 each for Food). But Food wins it back on the prior, and mostly on the three strong "pizza"s. Every word is a small vote; the total decides.

## What if we don't smooth?

Without smoothing, P(goal \| Food) = 0/8 = 0, so the Food score is 0 whatever else the message says. Sports scores 1/4 × (1/3)³ × 1/3 × 1/3 = 0.00103, so the answer is **forced** to Sports.

So smoothing doesn't just avoid crashes; it can **change the answer**. Here is P(Food) for many values of α:

![P(Food) vs alpha]({{ "/assets/images/text-classification-bayesian-networks/07-alpha-curve.png" | relative_url }})
*With almost no smoothing the model is sure of Sports; from about α = 0.6 upwards it predicts Food.*

> **Key idea:** α is a real setting of the model, not a small detail. In practice you pick it by testing several values and keeping the one that works best (a method called **cross-validation**, used in Part 8).

## Your turn

> **Exercise:** Classify **"goal match match"** with the same model.
>
> *Hint:* For Sports, both "goal" and "match" have P = 2/9. For Food, both have 1/14. Multiply in the priors. *(The answer is Sports; the code below confirms it.)*

<!-- -->

> **Recap:**
>
> 1. **Priors:** count the classes (3/4 Food, 1/4 Sports).
> 2. **Vocabulary:** count the different words (\|V\| = 6).
> 3. **Totals:** count the words in each class (8 and 3).
> 4. **Likelihoods:** (count + 1) / (total + \|V\|) for each word.
> 5. **Scores:** multiply (or add logs); the biggest wins. Divide by the total to get percentages.

## Full code

The script follows the same five steps and prints each one, shows how α moves the answer, checks the result against scikit-learn's `MultinomialNB`, and solves the exercise.

{% raw %}
```python
"""
Part 7 - A full Multinomial Naive Bayes example, step by step.
Classifies "pizza pizza pizza goal match" exactly the way you would on paper,
prints every step, then checks the answer against scikit-learn.
Run:  python 07_full_example_by_hand.py
"""
import math
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

docs = [("pizza burger pizza".split(), "Food"),
        ("pizza pizza pasta".split(), "Food"),
        ("pizza fries".split(), "Food"),
        ("goal match pizza".split(), "Sports")]
classes = ["Food", "Sports"]

# Step 1: priors
prior = {c: sum(k == c for _, k in docs) / len(docs) for c in classes}
# Step 2: vocabulary
vocab = {w for words, _ in docs for w in words}
# Step 3: word totals per class
word_counts = {c: Counter() for c in classes}
for words, c in docs:
    word_counts[c].update(words)
total_words = {c: sum(word_counts[c].values()) for c in classes}


# Step 4: smoothed likelihoods
def p_word(w, c, alpha=1):
    return (word_counts[c][w] + alpha) / (total_words[c] + alpha * len(vocab))


# Step 5: log scores + argmax
def predict(text, alpha=1):
    scores = {}
    for c in classes:
        s = math.log(prior[c])
        for w in text.split():
            if w in vocab:                       # unknown words are ignored
                s += math.log(p_word(w, c, alpha))
        scores[c] = s
    return max(scores, key=scores.get), scores


def posterior(scores):
    """Turn log scores into probabilities that add up to 1."""
    m = max(scores.values())
    e = {c: math.exp(s - m) for c, s in scores.items()}
    z = sum(e.values())
    return {c: v / z for c, v in e.items()}


test = "pizza pizza pizza goal match"
print("Step 1  priors        :", prior)
print("Step 2  vocabulary    :", sorted(vocab), "|V| =", len(vocab))
print("Step 3  word totals   :", total_words)
print("Step 4  likelihoods   :")
for w in ["pizza", "goal", "match"]:
    print(f"          P({w}|Food) = {p_word(w, 'Food'):.4f}   P({w}|Sports) = {p_word(w, 'Sports'):.4f}")
label, scores = predict(test)
print("Step 5  log scores    :", {c: round(s, 3) for c, s in scores.items()})
print("Prediction            :", label)
print("P(class | message)    :", {c: round(p, 3) for c, p in posterior(scores).items()})
print()

# ---------- How alpha changes the answer ----------
print("alpha   P(Food | message)   prediction")
for alpha in [0.01, 0.1, 0.3, 0.6, 1.0, 2.0]:
    lbl, sc = predict(test, alpha)
    print(f"{alpha:<7} {posterior(sc)['Food']:<19.3f} {lbl}")
print()

# ---------- Check with scikit-learn ----------
texts = [" ".join(words) for words, _ in docs]
labels = [c for _, c in docs]
cv = CountVectorizer()
X = cv.fit_transform(texts)
nb = MultinomialNB(alpha=1.0).fit(X, labels)
proba = nb.predict_proba(cv.transform([test]))[0]
print("scikit-learn:", nb.predict(cv.transform([test]))[0],
      {str(c): round(float(p), 3) for c, p in zip(nb.classes_, proba)})

# ---------- Exercise: try it yourself ----------
print("\nExercise 'goal match match':", predict("goal match match")[0])
```
{% endraw %}

**Output:**

{% raw %}
```text
Step 1  priors        : {'Food': 0.75, 'Sports': 0.25}
Step 2  vocabulary    : ['burger', 'fries', 'goal', 'match', 'pasta', 'pizza'] |V| = 6
Step 3  word totals   : {'Food': 8, 'Sports': 3}
Step 4  likelihoods   :
          P(pizza|Food) = 0.4286   P(pizza|Sports) = 0.2222
          P(goal|Food) = 0.0714   P(goal|Sports) = 0.2222
          P(match|Food) = 0.0714   P(match|Sports) = 0.2222
Step 5  log scores    : {'Food': -8.108, 'Sports': -8.907}
Prediction            : Food
P(class | message)    : {'Food': 0.69, 'Sports': 0.31}

alpha   P(Food | message)   prediction
0.01    0.000               Sports
0.1     0.031               Sports
0.3     0.234               Sports
0.6     0.519               Food
1.0     0.690               Food
2.0     0.801               Food

scikit-learn: Food {'Food': 0.69, 'Sports': 0.31}

Exercise 'goal match match': Sports
```
{% endraw %}

Our from-scratch code and scikit-learn agree to three decimals: Food, with probability 0.69.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. **Naive Bayes Step by Step: A Full Worked Example by Hand** (you are here)
8. [Build a Spam Filter With Naive Bayes in Python]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }})
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 6]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }}) · [Next: Part 8]({{ '/blog/build-a-spam-filter-with-naive-bayes/' | relative_url }}) →
