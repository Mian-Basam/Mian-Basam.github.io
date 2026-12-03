---
layout: post
title: "React 19: Understanding Actions and useActionState"
date: 2026-11-13
categories: [React and Next.js]
tags: [react, react-19, forms, hooks]
description: A beginner-friendly guide to React 19 Actions, useActionState, useFormStatus and useOptimistic, with simple before-and-after examples of handling a form.
---

For years, handling a form in React meant writing the same code again and again: a piece of state for each input, another for "is it loading?", another for errors, a submit handler, a `try/catch/finally`... and then doing it all again in the next form.

React 19 adds **Actions**, a built-in way to handle "send something to the server" tasks, plus three helpers that remove most of that repeated code: `useActionState`, `useFormStatus` and `useOptimistic`. Let's see what they do by improving one real form, step by step.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/react19-actions-demo](https://github.com/Mian-Basam/technical-blog-code/tree/main/react19-actions-demo).

<!-- -->

> **Before you start:** You should know basic JavaScript (functions, `async`/`await`) and the very basics of React: components and JSX. The React terms used here (state, hooks, controlled inputs) are explained as we go.
>
> **You will learn:** what an Action is, and how three new hooks make forms shorter, simpler and nicer to use.

## A few React words first

> **New word: State**
> Data a component remembers between screen updates, like "what the user typed" or "is the form submitting?". When state changes, React redraws the component.

<!-- -->

> **New word: Hook**
> A special React function whose name starts with `use` (like `useState`) that gives a component extra powers, such as remembering state.

<!-- -->

> **New word: Controlled input**
> An input box whose value is stored in React state and updated on every keystroke. "Uncontrolled" means the browser keeps the value itself, and you just read it when the form is submitted.

## The "before" version

Here's a typical newsletter signup form written the old way (before React 19):

```jsx
function SignupForm() {
  const [email, setEmail] = useState("");
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(false);
  const [isPending, setIsPending] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setIsPending(true);
    setError(null);
    try {
      await subscribe(email);
      setSuccess(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsPending(false);
    }
  }

  return (
    <form onSubmit={handleSubmit}>
      <input value={email} onChange={(e) => setEmail(e.target.value)} />
      <button disabled={isPending}>Subscribe</button>
      {error && <p className="error">{error}</p>}
      {success && <p>Thanks for subscribing!</p>}
    </form>
  );
}
```

> **In plain English:** We keep four pieces of state (the email, an error, a success flag, a loading flag), and the submit handler juggles all of them by hand. That's a lot of code just to send one email address.

## What is an Action?

> **New word: Action**
> In React 19, an Action is a function that does some work, often sending data to a server, and React tracks it for you. The most visible change: a `<form>` can now take a function directly as its `action`.

```jsx
<form action={someFunction}>
```

When the form is submitted, React:

- calls `someFunction` with a `FormData` object (all the form's values),
- keeps track of "is it still running?" for you,
- clears the inputs after a successful submit.

No `preventDefault()`, and no need to store every input in state.

> **Picture it:** Before, you were the restaurant manager doing everything yourself: taking orders, timing the kitchen, clearing tables. With Actions, you just write the recipe (the function), and React acts as the manager.

## useActionState: an Action plus its result

`useActionState` connects an Action to a piece of state that holds what the Action returned:

```jsx
const [state, formAction, isPending] = useActionState(actionFn, initialState);
```

> **In plain English:**
>
> - `actionFn(previousState, formData)` runs when the form is submitted and **returns the next state** (for example, an error message or "success").
> - `state` is whatever the action returned last (or `initialState` at the start).
> - `formAction` is what you give to `<form action={...}>`.
> - `isPending` is `true` while the action is running.

Here's the same signup form, rewritten:

```jsx
import { useActionState } from "react";

async function subscribeAction(previousState, formData) {
  const email = formData.get("email");
  if (!email.includes("@")) {
    return { error: "Please enter a valid email.", success: false };
  }
  try {
    await subscribe(email);
    return { error: null, success: true };
  } catch (err) {
    return { error: err.message, success: false };
  }
}

function SignupForm() {
  const [state, formAction, isPending] = useActionState(subscribeAction, {
    error: null,
    success: false,
  });

  return (
    <form action={formAction}>
      <input name="email" type="email" />
      <button disabled={isPending}>
        {isPending ? "Subscribing..." : "Subscribe"}
      </button>
      {state.error && <p className="error">{state.error}</p>}
      {state.success && <p>Thanks for subscribing!</p>}
    </form>
  );
}
```

What changed:

- The input is **uncontrolled**: we read it from `formData` using its `name="email"`.
- The loading flag comes for free from `isPending`.
- The action **returns** errors instead of setting them. All the logic now lives in one plain function that you can test without drawing anything on screen.

> **Example:** The user types "hello" (no @) and clicks Subscribe. `subscribeAction` returns `{ error: "Please enter a valid email.", success: false }`. React stores that as `state`, and the form shows the error. No `setError` needed.

## useFormStatus: a reusable submit button

Many apps have one shared `<SubmitButton>` component used in every form. Passing `isPending` into it everywhere gets tiring. `useFormStatus` (imported from `react-dom`) lets a component **inside** a form ask "is my form submitting?":

```jsx
import { useFormStatus } from "react-dom";

function SubmitButton({ children }) {
  const { pending } = useFormStatus();
  return (
    <button type="submit" disabled={pending}>
      {pending ? "Working..." : children}
    </button>
  );
}
```

Now any form can use `<SubmitButton>Save</SubmitButton>` and the button automatically shows "Working..." while the form submits.

> **Watch out:** `useFormStatus` only works in a component that sits **inside** the `<form>`. Calling it in the same component that draws the form won't work.

## useOptimistic: show the result instantly

Some actions should *feel* instant, like sending a chat message or liking a post. `useOptimistic` shows the expected result immediately, while the real request is still running.

> **New word: Optimistic update**
> Showing the result you *expect* straight away, assuming the server will say yes, and fixing it if it doesn't.

```jsx
import { useOptimistic, useState } from "react";

function Messages({ initialMessages }) {
  const [messages, setMessages] = useState(initialMessages);
  const [optimisticMessages, addOptimistic] = useOptimistic(
    messages,
    (current, newText) => [...current, { text: newText, sending: true }]
  );

  async function sendAction(formData) {
    const text = formData.get("message");
    addOptimistic(text);              // shows immediately
    const saved = await sendMessage(text);
    setMessages((prev) => [...prev, saved]); // real data replaces it
  }

  return (
    <>
      <ul>
        {optimisticMessages.map((m, i) => (
          <li key={i} className={m.sending ? "muted" : ""}>
            {m.text} {m.sending && <small>(sending...)</small>}
          </li>
        ))}
      </ul>
      <form action={sendAction}>
        <input name="message" />
        <button>Send</button>
      </form>
    </>
  );
}
```

> **In plain English:** When you click Send, the message appears in the list straight away, marked "(sending...)". When the server confirms, the real saved message replaces it. If sending fails, the temporary message disappears by itself, because the real list never changed.

## Actions outside forms

Actions aren't only for forms. You can run one from a button click with `useTransition`, which in React 19 accepts `async` functions:

```jsx
const [isPending, startTransition] = useTransition();

function handleDelete() {
  startTransition(async () => {
    await deleteItem(id);
    router.refresh();
  });
}
```

> **Example:** Clicking "Delete" runs `handleDelete`. While `deleteItem` is running, `isPending` is `true`, so you could grey out the button. Afterwards, `router.refresh()` reloads the page's data so the deleted item disappears.

## Actions with Next.js Server Actions

> **New word: Next.js**
> A popular framework built on top of React for making full websites. Its **App Router** is the modern way of organising pages in a Next.js project.

In Next.js (App Router), a function file marked with `"use server"` runs **on the server**, but you can hand it straight to `useActionState` from your form:

> **New word: Server Action**
> A function that lives and runs on the server, but that your page can call as if it were a normal function. Next.js handles the network request for you.

```jsx
// app/actions.js
"use server";

export async function subscribeAction(previousState, formData) {
  const email = formData.get("email");
  await db.subscriber.create({ data: { email } });
  return { success: true, error: null };
}
```

```jsx
// app/signup-form.jsx
"use client";
import { useActionState } from "react";
import { subscribeAction } from "./actions";

export function SignupForm() {
  const [state, formAction, isPending] = useActionState(subscribeAction, {
    success: false,
    error: null,
  });
  // ...same JSX as before
}
```

No separate API route, no `fetch` call, and the form even works before JavaScript has finished loading.

## Summary

| Hook | Import from | Use it for |
|---|---|---|
| `useActionState` | `react` | The result and loading state of an action |
| `useFormStatus` | `react-dom` | Loading state inside components that sit in a form |
| `useOptimistic` | `react` | Showing the expected result before the server confirms |

> **Quick check:** Which hook would you use to show a "Saving..." label on a shared submit button? *(`useFormStatus`.)*

<!-- -->

> **Recap:**
>
> - An **Action** is a function React runs and tracks for you; forms accept it directly.
> - **useActionState** gives you the action's result and an `isPending` flag.
> - **useFormStatus** lets child components know if their form is submitting.
> - **useOptimistic** shows the expected result instantly.
> - The big shift: write one function that **returns the next state**, and let React handle the loading and resetting.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/react19-actions-demo) and follow its README to run it locally.
