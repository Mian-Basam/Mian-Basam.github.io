---
layout: post
title: "Build a Spam Filter With Naive Bayes in Python (Part 8)"
date: 2026-12-03 10:08:00 +0500
categories: [Machine Learning]
tags: [machine-learning, naive-bayes, spam-filter, scikit-learn, python]
description: Build a working spam filter step by step with CountVectorizer and MultinomialNB, check one prediction by hand, see which words it finds spammy, and compare the Naive Bayes family. Beginner friendly.
series: text-classification-bayesian-networks
---

Everything so far was warm-up. Now we build the real thing: a **spam filter** that reads short messages, says "spam" or "normal", gives a percentage, and even tells us which words it finds suspicious.

<!--more-->

> 📦 **Full source code:** every script in this series is on GitHub at [technical-blog-code/text-classification-bayesian-networks](https://github.com/Mian-Basam/technical-blog-code/tree/main/text-classification-bayesian-networks). This post's script is [`08_spam_filter.py`](https://github.com/Mian-Basam/technical-blog-code/blob/main/text-classification-bayesian-networks/08_spam_filter.py).
>
> 📚 **Series:** Text Classification and Bayesian Networks, Made Simple · Part 8 of 13

<!-- -->

> **Before you start:** This post puts together everything from Parts 2 to 7: counting words (bag of words), Naive Bayes, and Laplace smoothing. If you've read Part 7, you already know every calculation used here.
>
> **You will learn:** how to build a complete spam filter in about 50 lines of Python, how to check it by hand, how to measure how good it is, and how to see what it has learned.

<!-- -->

> **New word: Spam and ham**
> **Spam** is unwanted junk messages. People in the field jokingly call normal, wanted messages **"ham"**.

## The data

16 short messages: 8 spam and 8 normal.

| Spam | Normal (ham) |
|---|---|
| win a free phone now | meeting at 10 tomorrow |
| claim your free prize money | project deadline moved to monday |
| cheap loans win cash today | please review the report |
| urgent you have won the lottery | lunch at the cafe today |
| win money fast click here | can you send the notes |
| free gift card claim now | class is cancelled tomorrow |
| you won cash prize click the link | call me when you reach home |
| get rich fast free money | see you at the meeting |

## The plan, in four boxes

![Spam filter pipeline]({{ "/assets/images/text-classification-bayesian-networks/08-spam-pipeline.png" | relative_url }})
*Messages → word counts → Naive Bayes → probabilities.*

> **New word: Pipeline**
> A chain of steps where the output of one step goes into the next. Here: first count the words, then feed the counts to Naive Bayes. scikit-learn's `make_pipeline` glues the steps together into one object.

Why a pipeline? It guarantees the **vocabulary is built from the training messages only**. Test messages must stay unseen, otherwise we'd be cheating (Part 13 explains this mistake, called "leakage").

## Check it by hand first: is "win free money" spam?

Before trusting the computer, let's do one prediction ourselves.

After cutting all 16 messages into words:

- the vocabulary has **\|V\| = 52** different words,
- the 8 spam messages contain **42** words in total,
- the 8 normal messages contain **38** words in total,
- the priors are 8/16 = **0.5** each.

Now the smoothed likelihoods, using (count + 1) / (total + \|V\|):

| Word | Count spam / normal | P(word \| spam) | P(word \| normal) |
|---|---|---|---|
| win | 3 / 0 | (3 + 1) / (42 + 52) = 4/94 = 0.0426 | (0 + 1) / (38 + 52) = 1/90 = 0.0111 |
| free | 4 / 0 | 5/94 = 0.0532 | 1/90 = 0.0111 |
| money | 3 / 0 | 4/94 = 0.0426 | 1/90 = 0.0111 |

Multiply everything for each class:

> **Example:**
>
> - spam: 0.5 × 0.0426 × 0.0532 × 0.0426 = **4.82 × 10⁻⁵** (that is 0.0000482)
> - normal: 0.5 × 0.0111 × 0.0111 × 0.0111 = **6.86 × 10⁻⁷** (that is 0.000000686)
>
> Divide by the total: P(spam) = 4.82 × 10⁻⁵ / (4.82 × 10⁻⁵ + 6.86 × 10⁻⁷) = **0.986**, so **98.6% spam**.

That's exactly what scikit-learn prints. Notice how Laplace smoothing (Part 6) quietly saves us here: "win" never appears in a normal message, but its probability is 1/90, not 0.

## How good is it?

To know if a model is good, we must test it on messages it hasn't trained on. But we only have 16 messages, so we can't spare many for testing.

> **New word: Cross-validation**
> A fair way to test with little data. Split the data into 4 groups. Train on 3 groups (12 messages) and test on the 4th (4 messages). Repeat 4 times, so every message gets tested once, then average the results. This is called **4-fold cross-validation**.

<!-- -->

> **New word: Accuracy**
> The fraction of messages the model labels correctly. 15 right out of 16 gives 15 / 16 = 0.9375 ≈ **0.94**, or 94%.

Result: **0.94 accuracy**, meaning 15 of the 16 messages were classified correctly.

Then we train on all 16 messages and try some it has never seen:

![P(spam) for new messages]({{ "/assets/images/text-classification-bayesian-networks/08-spam-new-messages.png" | relative_url }})
*P(spam) for four messages the filter has never seen.*

> **Watch out:** "you won a free lecture" is flagged as spam (90.8%). Fair enough: "won" and "free" are classic spam words, and the model has never seen "lecture". Small training sets make funny mistakes like this.

## What did the filter learn?

We can ask the model, for each word: how much more likely is it in spam than in normal messages?

> ln P(word \| spam) − ln P(word \| normal)

<!-- -->

> **In plain English:** A **positive** number means the word pushes the message toward spam. A **negative** number pushes it toward normal. The bigger the number, the stronger the push.

![Spammy and normal words]({{ "/assets/images/text-classification-bayesian-networks/08-spam-words.png" | relative_url }})
*The words that push most strongly toward spam (red) or normal (green).*

> **Key idea:** Look at "at": it's the most "normal" word only because it happened to appear in three normal messages and no spam. With just 16 messages, luck matters a lot. Real spam filters learn from millions of emails.

## The Naive Bayes family

Multinomial Naive Bayes has some relatives. You'll see these names in libraries:

| Variant | What it looks at | Typical use |
|---|---|---|
| Multinomial NB | Word counts | Text classification (the default choice) |
| Bernoulli NB | Word present or absent | Short texts; also notices words that are *missing* |
| Gaussian NB | Measurements (decimals) | Numeric data, like flower sizes |
| Categorical NB | Categories | Tables like "Weather: sunny / rainy" |
| Complement NB | Word counts | Text where one class is much bigger than the other |

On our 16 messages, all three text variants (Multinomial, Complement, Bernoulli) score 0.94. With so little data, one message is worth 6 percentage points, so don't read much into small differences.

**Where this is used in real life:** spam filtering, sentiment analysis (is this review good or bad?), news topic classification, language detection, and sorting Urdu or English text.

> **Recap:**
>
> - A **pipeline** chains "count words" and "Naive Bayes" into one model, and keeps test messages unseen.
> - We checked "win free money" by hand and got **98.6% spam**, matching scikit-learn.
> - **Cross-validation** tests fairly with little data: accuracy 0.94.
> - We can read the model's mind: words like "free", "win", "money" push toward spam.

## Full code

The script hand-checks "win free money", builds the pipeline, cross-validates it, predicts new messages, lists the spammiest and most normal words, and compares the Naive Bayes family.

{% raw %}
```python
"""
Part 8 - Build a spam filter with Multinomial Naive Bayes.
1. 16 short messages (8 spam, 8 ham)
2. Hand-check P(spam | "win free money")
3. Train a scikit-learn pipeline, cross-validate, predict new messages
4. See which words the model thinks are spammy
5. Compare members of the Naive Bayes family
Run:  python 08_spam_filter.py
"""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

spam = ["win a free phone now", "claim your free prize money", "cheap loans win cash today",
        "urgent you have won the lottery", "win money fast click here",
        "free gift card claim now", "you won cash prize click the link",
        "get rich fast free money"]
ham = ["meeting at 10 tomorrow", "project deadline moved to monday",
       "please review the report", "lunch at the cafe today", "can you send the notes",
       "class is cancelled tomorrow", "call me when you reach home", "see you at the meeting"]
df = pd.DataFrame({"text": spam + ham, "label": ["spam"] * 8 + ["ham"] * 8})

# ---------- 1. Hand check ----------
cv = CountVectorizer().fit(df["text"])
analyse = cv.build_analyzer()
V = len(cv.vocabulary_)
spam_words = [w for t in spam for w in analyse(t)]
ham_words = [w for t in ham for w in analyse(t)]
print(f"|V| = {V}, spam words = {len(spam_words)}, ham words = {len(ham_words)}")

p_spam, p_ham = 0.5, 0.5
for w in "win free money".split():
    ps = (spam_words.count(w) + 1) / (len(spam_words) + V)
    ph = (ham_words.count(w) + 1) / (len(ham_words) + V)
    print(f"  {w:6} spam {spam_words.count(w)}/{len(spam_words)} -> {ps:.4f}   "
          f"ham {ham_words.count(w)}/{len(ham_words)} -> {ph:.4f}")
    p_spam *= ps
    p_ham *= ph
print(f"P(spam | 'win free money') by hand = {p_spam / (p_spam + p_ham):.3f}\n")

# ---------- 2. The real pipeline ----------
model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
print("4-fold cross-validation accuracy:",
      cross_val_score(model, df["text"], df["label"], cv=4).mean())

model.fit(df["text"], df["label"])
tests = ["win free money", "send the report before the meeting",
         "you won a free lecture", "claim your prize tomorrow"]
for text, (p_h, p_s) in zip(tests, model.predict_proba(tests)):   # columns: ham, spam
    label = "spam" if p_s > 0.5 else "ham"
    print(f"  {text!r:38} -> {label:4}  P(spam)={p_s:.3f}")
print()

# ---------- 3. What did it learn? ----------
nb = model.named_steps["multinomialnb"]
words = model.named_steps["countvectorizer"].get_feature_names_out()
ratio = pd.Series(nb.feature_log_prob_[1] - nb.feature_log_prob_[0], index=words)
print("Most spammy words :", ratio.sort_values(ascending=False).head(5).round(2).to_dict())
print("Most normal words :", ratio.sort_values().head(5).round(2).to_dict())
print()

# ---------- 4. The Naive Bayes family ----------
for name, clf in [("Multinomial", MultinomialNB()), ("Complement", ComplementNB()),
                  ("Bernoulli", BernoulliNB())]:
    pipe = make_pipeline(CountVectorizer(), clf)
    print(f"{name:12} NB  CV accuracy = {cross_val_score(pipe, df['text'], df['label'], cv=4).mean():.2f}")
```
{% endraw %}

**Output:**

{% raw %}
```text
|V| = 52, spam words = 42, ham words = 38
  win    spam 3/42 -> 0.0426   ham 0/38 -> 0.0111
  free   spam 4/42 -> 0.0532   ham 0/38 -> 0.0111
  money  spam 3/42 -> 0.0426   ham 0/38 -> 0.0111
P(spam | 'win free money') by hand = 0.986

4-fold cross-validation accuracy: 0.9375
  'win free money'                       -> spam  P(spam)=0.986
  'send the report before the meeting'   -> ham   P(spam)=0.024
  'you won a free lecture'               -> spam  P(spam)=0.908
  'claim your prize tomorrow'            -> spam  P(spam)=0.834

Most spammy words : {'free': 1.57, 'money': 1.34, 'win': 1.34, 'claim': 1.06, 'fast': 1.06}
Most normal words : {'at': -1.43, 'meeting': -1.14, 'tomorrow': -1.14, 'cafe': -0.74, 'can': -0.74}

Multinomial  NB  CV accuracy = 0.94
Complement   NB  CV accuracy = 0.94
Bernoulli    NB  CV accuracy = 0.94
```
{% endraw %}

That's a complete, working text classifier in about 50 lines, and you can explain every number it prints. Next, we move to the second half of the series: Bayesian networks.

---

**Series: Text Classification and Bayesian Networks, Made Simple**

1. [Text Classification and Bayesian Networks, Made Simple]({{ '/blog/text-classification-and-bayesian-networks-made-simple/' | relative_url }})
2. [Bag of Words: Turning Text Into Numbers]({{ '/blog/bag-of-words-turning-text-into-numbers/' | relative_url }})
3. [TF-IDF Explained: Why Rare Words Matter More]({{ '/blog/tf-idf-explained-rare-words-matter-more/' | relative_url }})
4. [Multinomial Naive Bayes Explained Simply]({{ '/blog/multinomial-naive-bayes-explained/' | relative_url }})
5. [Why Naive Bayes Adds Logs Instead of Multiplying]({{ '/blog/why-naive-bayes-adds-logs-instead-of-multiplying/' | relative_url }})
6. [Laplace Smoothing and the Zero-Count Problem in Naive Bayes]({{ '/blog/laplace-smoothing-and-the-zero-count-problem/' | relative_url }})
7. [Naive Bayes Step by Step: A Full Worked Example by Hand]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }})
8. **Build a Spam Filter With Naive Bayes in Python** (you are here)
9. [Why Do We Need Bayesian Networks?]({{ '/blog/why-bayesian-networks/' | relative_url }})
10. [Bayesian Networks: DAGs, CPTs and Inference by Enumeration]({{ '/blog/bayesian-networks-dags-cpts-and-inference/' | relative_url }})
11. [Explaining Away: How Bayesian Networks Reason About Competing Causes]({{ '/blog/explaining-away-in-bayesian-networks/' | relative_url }})
12. [Hands-On: Bayesian Networks in Python With pgmpy]({{ '/blog/bayesian-networks-in-python-with-pgmpy/' | relative_url }})
13. [Naive Bayes and Bayesian Networks: 6 Common Mistakes and How to Fix Them]({{ '/blog/naive-bayes-and-bayesian-networks-common-mistakes/' | relative_url }})

← [Previous: Part 7]({{ '/blog/naive-bayes-full-worked-example-by-hand/' | relative_url }}) · [Next: Part 9]({{ '/blog/why-bayesian-networks/' | relative_url }}) →
