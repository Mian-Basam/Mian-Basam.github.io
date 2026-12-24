---
layout: post
title: "How I Stopped an Online Store From Overselling"
date: 2026-12-24
categories: [Software Architecture]
tags: [nodejs, express, mongodb, performance, load-testing]
description: A beginner-friendly case study - test an online store with many buyers at once, find out why it sells items it does not have, and fix it with one small database change. Real before and after numbers included.
---

My demo store had 100 items in stock. In a test with many buyers at once, it sold **487**.

Every line of code looked reasonable, and every test passed. The bug only appeared when people bought at the same moment. In this post we'll see why it happens, work through it by hand, and fix it with one small change.

<!--more-->

> 📦 **Full source code:** the store, the tests and the load test are on GitHub at [Mian-Basam/Ecommerce](https://github.com/Mian-Basam/Ecommerce). The full results are in the [architecture and performance review](https://github.com/Mian-Basam/Ecommerce/blob/main/docs/architecture-review.md).

<!-- -->

> **Before you start:** You don't need to know MongoDB. Reading a little JavaScript helps, but every step is explained in words.
>
> **You will learn:** what a race condition is, how to fix one, what an index does, and why you should measure before and after a change.

## The bug: check first, change later

Here is what the store did when someone placed an order:

1. Read how many items are left.
2. If there are enough, continue.
3. Save the order.
4. Reduce the stock.

```js
const product = await Product.findById(id);
if (product.stock < quantity) {
  return res.status(400).json({ message: "Not enough stock" });
}
// ...save the order...
await Product.updateOne({ _id: id }, { $inc: { stock: -quantity } });
```

With one buyer, this is correct. Now imagine **one item left** and two buyers, Ali and Sara.

| Step | Who | What happens | Stock |
|---|---|---|---|
| 1 | Ali | Reads the stock and sees 1 | 1 |
| 2 | Sara | Reads the stock and sees 1 | 1 |
| 3 | Ali | 1 is enough, so the order is saved | 1 |
| 4 | Sara | 1 is enough, so the order is saved | 1 |
| 5 | Ali | Stock goes down by 1 | 0 |
| 6 | Sara | Stock goes down by 1 | **-1** |

One item, two happy customers, and one difficult email to write.

> **New word: Race condition**
> A bug where the result depends on who gets there first. The code is fine when things happen one at a time, and wrong when they overlap.

<!-- -->

> **Picture it:** Two people look into the same fridge, see the last slice of cake, and both walk away to get a plate. Each of them checked. Neither of them took it.

## Proving it with a test

I wrote a small script that sends 50 orders at the same moment for a product with 10 in stock. It repeats this 10 times, so 100 items are available in total.

**Result: 487 items sold.** That is 387 orders the store could not deliver.

## The fix: check and change in one step

The problem is the gap between checking and changing. So we remove the gap, and ask the database to do both together:

```js
const result = await Product.updateOne(
  { _id: id, stock: { $gte: quantity } }, // only if enough is left
  { $inc: { stock: -quantity } }          // take it
);
const gotIt = result.modifiedCount === 1;
```

`$gte` means "greater than or equal to". In words: *find this product, but only if enough is left, and take the items now.*

MongoDB changes one document at a time, so nobody can get in between. If Ali takes the last item, Sara's update finds nothing to change. `modifiedCount` is 0, and we tell her it is sold out.

> **New word: Atomic**
> Something that happens completely or not at all, with no visible halfway point.

### What if the cart has several items?

Say a cart has a lipstick and a mirror. We take the lipstick, and then the mirror turns out to be sold out. The order must fail, so the lipstick has to go **back** on the shelf:

```js
if (reserved.length < items.length) {
  await release(reserved); // put back what we took
  throw new CheckoutError("An item in your cart just sold out");
}
```

**Result after the fix: exactly 100 sold, in every run.**

### What this does not solve

If the server crashes after taking the stock but before saving the order, those items stay reserved. A database **transaction** would cover that case. MongoDB needs a more advanced setup for transactions, so I chose the simpler fix and wrote the limit down.

## While I was there: slow pages

The same test showed that some pages were slow with a lot of data. The product list took up to half a second.

The reason was simple. To show the 20 newest products, the database read all 20,000 and sorted them, every time.

> **New word: Index**
> A sorted list the database keeps next to your data, like the index at the back of a book. Instead of reading every page, it jumps straight to the right one.

One line fixes it:

```js
productSchema.index({ createdAt: -1, _id: -1 }); // newest first
```

| 95% of requests finished within | Before | After |
|---|---|---|
| Product list | 508.7 ms | **38.7 ms** |
| Product page | 394.8 ms | **68.5 ms** |
| Order history | 334.2 ms | **61.7 ms** |

## The part that went wrong

My new index also made something **slower**. A search with no results went from 150 ms to 449 ms.

Why? The database now followed the index from top to bottom and fetched each product separately, hoping to find 20 matches. There were none, so it fetched all 20,000 one by one. Reading them all in order would have been quicker.

I told searches to skip the index, and they went back to about their old speed. I only noticed because I measured search too, even though I hadn't meant to change it.

## Try it yourself

You need Node.js and a running MongoDB.

```bash
git clone https://github.com/Mian-Basam/Ecommerce.git
cd Ecommerce/Ecommerce/shop-online-backend
npm ci
npm run bench
```

Your times will be different from mine. The number to look for is **0 oversold**.

## Summary

> - "Check, then change" breaks when two people do it at once.
> - Let the database check and change in **one step**.
> - If a later step fails, **put back** what you took.
> - An **index** helps the database skip the data it doesn't need.
> - Measure before and after, including the parts you didn't mean to change.

---

**Get the code:** see the [pull request with the overselling fix](https://github.com/Mian-Basam/Ecommerce/pull/6), or read the [full review](https://github.com/Mian-Basam/Ecommerce/blob/main/docs/architecture-review.md) with all four fixes.
