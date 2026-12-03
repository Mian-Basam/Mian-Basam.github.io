---
layout: post
title: "Building an AI Assistant Using Python and FastAPI"
date: 2026-11-10
categories: [Artificial Intelligence]
tags: [python, fastapi, llm, openai]
description: A beginner-friendly, step-by-step guide to building your own ChatGPT-style assistant as a web API with FastAPI and an LLM, including chat memory, streaming replies and simple safety checks.
---

Most "AI assistant" demos are a single script that sends one question and prints one answer. Real apps need a bit more: a web address other apps can talk to, a memory of the conversation, replies that appear word by word, and sensible behaviour when something goes wrong.

In this tutorial we'll build exactly that with **FastAPI** and the **OpenAI Python library**, one small step at a time. By the end you'll have:

- A `/chat` address that remembers the conversation
- A `/chat/stream` address that sends the reply word by word as it's written
- Settings kept outside the code, so they're easy to change
- Friendly error messages instead of scary crashes

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/fastapi-ai-assistant](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-ai-assistant).

<!-- -->

> **Before you start:** You need Python 3.10+ installed and an OpenAI API key (from platform.openai.com). Basic Python (variables, functions, dictionaries) is enough. Every web and AI term is explained when it first appears.
>
> **You will learn:** what an API and an endpoint are, how to talk to an AI model from Python, how chat "memory" really works, and how to stream replies.

## The big picture first

> **Picture it:** Think of a restaurant. The **kitchen** (the AI model at OpenAI) cooks the answers. Customers (websites, mobile apps) can't walk into the kitchen. They talk to a **waiter** who takes the order, passes it to the kitchen, and brings back the food. Our FastAPI app is that waiter.

<!-- -->

> **New word: API**
> An API (Application Programming Interface) is a way for programs to talk to each other. A **web API** is a program that listens on a web address and answers requests, usually with data instead of web pages.

<!-- -->

> **New word: Endpoint**
> One specific address in an API that does one job, like `/chat` (send a message) or `/health` (is the server alive?).

<!-- -->

> **New word: LLM**
> A Large Language Model, like the one behind ChatGPT. You send it text, it sends back text.

## Project setup

First, create a **virtual environment** (a private folder for this project's Python packages, so they don't clash with other projects), then install what we need:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" openai pydantic-settings
```

> **In plain English:** `fastapi` builds the API, `uvicorn` runs it as a web server, `openai` talks to the AI model, and `pydantic-settings` reads our settings.

Then give your program your secret OpenAI key:

```bash
export OPENAI_API_KEY="sk-..."
```

> **New word: Environment variable**
> A named value stored in your terminal session (or computer), outside your code. Perfect for secrets like API keys, so they never end up in your code or on GitHub.

<!-- -->

> **Watch out:** Never paste your real API key into your code or share it. Anyone with the key can use your OpenAI account and run up your bill.

The whole project fits in two files:

```text
assistant/
├── config.py
└── main.py
```

## Step 1: Settings in one place

If you write the model name or the assistant's instructions directly inside your code, changing them later means hunting through files. Instead, we keep all settings in one small class. The `pydantic-settings` library fills it from environment variables (or a `.env` file) and checks them when the app starts.

```python
# config.py
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    openai_api_key: str
    model: str = "gpt-4o-mini"
    max_history: int = 20
    system_prompt: str = (
        "You are a concise, friendly technical assistant. "
        "Prefer short answers with code examples when relevant."
    )


settings = Settings()
```

> **In plain English:** "Our app has four settings: the API key (required), which model to use, how many past messages to remember, and the assistant's personality instructions."

<!-- -->

> **New word: System prompt**
> Hidden instructions sent to the AI before the conversation, telling it how to behave ("You are a concise, friendly technical assistant...").

If `OPENAI_API_KEY` is missing, the app refuses to start and shows a clear error. That's much better than failing later, in front of a user.

## Step 2: Describe what goes in and what comes out

> **New word: JSON**
> A simple text format for sending data between programs. It looks like a Python dictionary: `{"session_id": "demo", "message": "Hello!"}`.

FastAPI uses small Pydantic "models" (here, simple classes) to describe the data each endpoint accepts and returns. It then checks incoming data automatically.

```python
# main.py
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
```

> **Example:** A request must look like `{"session_id": "demo", "message": "Hello!"}`. If someone forgets `message`, or sends a 10,000-character message, FastAPI rejects it automatically with a clear error, before our code even runs.

The `max_length` on `message` is a cheap first line of defence against someone pasting a whole novel and burning through your AI budget.

## Step 3: Conversation memory

Here's something that surprises most beginners:

> **Key idea:** The AI model has **no memory**. Every request is brand new to it. To "remember" a conversation, *we* must send the whole conversation so far with every new message.

<!-- -->

> **Picture it:** Imagine talking to someone who forgets everything every few seconds. To keep the chat going, you hand them a written transcript of the conversation each time you speak. That's exactly how chat memory works.

We'll store each conversation in a Python dictionary, keyed by a `session_id` (an ID for each conversation). To keep costs down, we only keep the most recent `max_history` messages.

```python
from collections import defaultdict

from config import settings

# session_id -> list of {"role": ..., "content": ...}
conversations: dict[str, list[dict]] = defaultdict(list)


def build_messages(session_id: str, user_message: str) -> list[dict]:
    history = conversations[session_id]
    history.append({"role": "user", "content": user_message})
    del history[:-settings.max_history]  # keep only the most recent turns
    return [{"role": "system", "content": settings.system_prompt}, *history]


def remember_reply(session_id: str, reply: str) -> None:
    conversations[session_id].append({"role": "assistant", "content": reply})
```

> **In plain English:**
>
> - `build_messages` adds the new user message to the history, cuts it down to the latest messages, and puts the system prompt at the front.
> - `remember_reply` saves the AI's answer to the history, so it's included next time.

<!-- -->

> **Watch out:** A Python dictionary lives in the computer's memory. If the server restarts, all conversations are lost, and if you run several copies of the server, they don't share it. For a real product, store history in a database such as Redis.

## Step 4: The chat endpoint

Now the main endpoint. We use `AsyncOpenAI`, the "async" version of the library, so that while one user waits for the AI, the server can keep serving other users.

> **New word: async / await**
> A Python feature that lets a program do other work while it waits for something slow, like a reply from the internet. `await` means "wait for this, but let other tasks run meanwhile".

```python
from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, APIError

app = FastAPI(title="AI Assistant")
client = AsyncOpenAI(api_key=settings.openai_api_key)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    messages = build_messages(req.session_id, req.message)
    try:
        completion = await client.chat.completions.create(
            model=settings.model,
            messages=messages,
            temperature=0.4,
        )
    except APIError as exc:
        # Log the real error server-side; return a safe message to the client.
        print(f"LLM error: {exc}")
        raise HTTPException(status_code=502, detail="The AI service is unavailable.")

    reply = completion.choices[0].message.content or ""
    remember_reply(req.session_id, reply)
    return ChatResponse(session_id=req.session_id, reply=reply)
```

> **In plain English:**
>
> 1. Build the message list (system prompt + history + new message).
> 2. Send it to the AI model.
> 3. If the AI service fails, log the real error for us, and send the user a polite message instead (error code 502, which means "the service behind me failed").
> 4. Save the reply to memory and send it back.

Start the server:

```bash
uvicorn main:app --reload
```

(`--reload` restarts the server automatically whenever you save a file.)

Your API is now running at `http://localhost:8000`. **localhost** means "this computer", and **8000** is the **port**: think of it as the door number the server listens at.

Now try a two-message conversation. `curl` is a command-line tool that sends web requests:

```bash
curl -s localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "What is a Python decorator?"}'

curl -s localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Show me one that times a function."}'
```

> **Example:** The second message says "Show me **one**...". The AI knows "one" means "a Python decorator" because our app sent the first question and answer along with it. That's the memory from Step 3 working.

## Step 5: Streaming replies word by word

Long answers can take several seconds. Instead of making the user stare at a spinner, we can send the reply **piece by piece** as the AI writes it, just like ChatGPT does.

> **New word: Streaming**
> Sending data in small pieces as soon as each piece is ready, instead of waiting for the whole thing.

FastAPI's `StreamingResponse` sends pieces from a **generator** (a function that hands out values one at a time using `yield`), and the OpenAI library gives us pieces when we pass `stream=True`.

```python
from fastapi.responses import StreamingResponse


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    messages = build_messages(req.session_id, req.message)

    async def token_generator():
        parts: list[str] = []
        try:
            stream = await client.chat.completions.create(
                model=settings.model,
                messages=messages,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    parts.append(text)
                    yield text
        except APIError:
            yield "\n[The AI service is unavailable. Please try again.]"
        finally:
            if parts:
                remember_reply(req.session_id, "".join(parts))

    return StreamingResponse(token_generator(), media_type="text/plain")
```

Test it with `curl -N` (the `-N` flag tells curl to show text as soon as it arrives):

```bash
curl -N localhost:8000/chat/stream -H "Content-Type: application/json" \
  -d '{"session_id": "demo2", "message": "Explain async/await in 5 bullet points."}'
```

> **In plain English:** The `finally` block always runs at the end, even if the user closes the connection halfway through. So whatever part of the reply was sent still gets saved to memory.

## Step 6: A reset button and a health check

Two small endpoints that make the API easier to run:

```python
@app.delete("/chat/{session_id}", status_code=204)
async def reset(session_id: str) -> None:
    conversations.pop(session_id, None)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": settings.model}
```

- `DELETE /chat/{session_id}` forgets a conversation (like a "new chat" button).
- `GET /health` lets you (or a monitoring tool) check the server is alive.

Now open `http://localhost:8000/docs` in your browser. FastAPI has built an interactive page that documents every endpoint and lets you try them, with zero extra work.

> **Quick check:** Why must we send the earlier messages with every request? *(Because the AI model has no memory; each request is new to it.)*

<!-- -->

> **Recap:**
>
> - Our FastAPI app is the "waiter" between users and the AI model.
> - Settings and secrets live outside the code, in environment variables.
> - Pydantic models check incoming data automatically.
> - The AI has no memory, so **we** store each conversation and resend it.
> - Streaming sends the reply word by word; errors get a friendly message.

## Where to go next

You now have a solid foundation. Natural next steps:

1. **Save history in Redis** with an expiry time, so idle conversations clean themselves up.
2. **Add a login or API key** so only your apps can use it.
3. **Limit requests** per user to control cost.
4. **Add tools** (function calling) so the assistant can look things up in your own data.
5. **Package it with Docker**; see my post on [Docker Compose]({% post_url 2026-11-16-docker-compose-explained-with-practical-examples %}).

The key idea to take away: the AI model is only one part of an AI assistant. The API, the memory and the error handling around it are what make it usable in real life.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-ai-assistant) and follow its README to run it locally.
