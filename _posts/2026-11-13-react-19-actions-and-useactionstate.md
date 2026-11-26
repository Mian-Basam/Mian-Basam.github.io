---
layout: post
title: "React 19: Understanding Actions and useActionState"
date: 2026-11-13
categories: [React and Next.js]
tags: [react, react-19, forms, hooks]
description: A practical guide to React 19 Actions, useActionState, useFormStatus and useOptimistic, with before-and-after examples of form handling.
---

For years, handling a form in React meant the same boilerplate: a `useState` for each field, another for `isLoading`, another for `error`, an `onSubmit` handler that calls `preventDefault()`, a `try/catch/finally`... and then doing it all again in the next form.

React 19 introduces **Actions**, a built-in way to handle async mutations, along with three hooks that remove most of that boilerplate: `useActionState`, `useFormStatus` and `useOptimistic`. Let's see what they do by refactoring a real form.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/react19-actions-demo](https://github.com/Mian-Basam/technical-blog-code/tree/main/react19-actions-demo).

## The "before" version

Here's a typical newsletter signup form written the pre-React 19 way:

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

Four pieces of state and a handler, just to submit one field.

## What is an Action?

In React 19, an **Action** is any function that runs inside a transition, including async functions. The most visible change is that `<form>` now accepts a function as its `action` prop:

```jsx
<form action={someFunction}>
```

When the form is submitted, React calls `someFunction` with a `FormData` object, handles the pending state for you, and resets uncontrolled inputs after a successful submission. No `preventDefault()`, no controlled inputs required.

## useActionState

`useActionState` connects an Action to a piece of state that holds its result:

```jsx
const [state, formAction, isPending] = useActionState(actionFn, initialState);
```

- `actionFn(previousState, formData)` runs on submit and **returns the next state**.
- `state` is whatever the action last returned (or `initialState`).
- `formAction` is what you pass to `<form action>`.
- `isPending` is `true` while the action is running.

Here's the same signup form rewritten:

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

Notice what changed:

- The input is **uncontrolled**; we read it from `formData` using its `name`.
- Loading state comes for free from `isPending`.
- The action **returns** errors instead of setting them. All the logic lives in one plain async function you can unit test without rendering anything.

The action also receives `previousState`, which is handy for things like counters or appending to a list of messages.

## useFormStatus: pending state in child components

Design systems usually have a reusable `<SubmitButton>`. Passing `isPending` down through props gets tedious. `useFormStatus` (imported from `react-dom`) lets any component read the status of the **parent form**:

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

Now any form can use `<SubmitButton>Save</SubmitButton>` and it just works. One gotcha: `useFormStatus` only reads the status of a `<form>` that **contains** the component. Calling it in the same component that renders the form won't work.

## useOptimistic: instant feedback

Some actions should feel instant, like sending a chat message or liking a post. `useOptimistic` shows a temporary value while the action runs, then automatically falls back to the real state when it finishes.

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

If `sendMessage` throws, the optimistic item disappears on its own because the underlying `messages` state never changed.

## Actions outside forms

Actions aren't limited to forms. You can run one from a button click with `useTransition`, which now accepts async functions:

```jsx
const [isPending, startTransition] = useTransition();

function handleDelete() {
  startTransition(async () => {
    await deleteItem(id);
    router.refresh();
  });
}
```

## Using Actions with Next.js Server Actions

In Next.js (App Router), a function marked with `"use server"` is a **Server Action**. It runs on the server but can be passed straight into `useActionState`:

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

No API route, no `fetch`, and the form even works before JavaScript loads (progressive enhancement).

## Summary

| Hook | Import from | Use it for |
|---|---|---|
| `useActionState` | `react` | Result + pending state of an action |
| `useFormStatus` | `react-dom` | Pending state inside child components of a form |
| `useOptimistic` | `react` | Showing the expected result before the server confirms |

Actions don't add new capabilities so much as remove repetition. The mental model shifts from "manage loading, error and data state by hand" to "write a function that returns the next state, and let React handle the rest."

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/react19-actions-demo) and follow its README to run it locally.
