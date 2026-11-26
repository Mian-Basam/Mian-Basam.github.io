---
layout: post
title: "Building an AI Assistant Using Python and FastAPI"
date: 2026-11-10
categories: [Artificial Intelligence]
tags: [python, fastapi, llm, openai]
description: Build a conversational AI assistant API with FastAPI and an LLM, including chat memory, streaming responses and basic production safeguards.
---

Most "AI assistant" demos are a single script that sends one prompt and prints one answer. Real products need more: an HTTP API other apps can call, conversation memory, streaming so users aren't staring at a spinner, and guardrails for when the model or network misbehaves.

In this tutorial, we'll build exactly that with **FastAPI** and the **OpenAI Python SDK**. By the end you'll have:

- A `/chat` endpoint that remembers the conversation
- A `/chat/stream` endpoint that streams tokens as they're generated
- Configuration through environment variables
- Error handling that doesn't leak stack traces to clients

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/fastapi-ai-assistant](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-ai-assistant).

## Project setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" openai pydantic-settings
```

Then set your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

Our project will be small enough to fit in two files:

```text
assistant/
├── config.py
└── main.py
```

## Step 1: Configuration

Hardcoding model names and prompts makes them painful to change later. `pydantic-settings` reads values from environment variables (or a `.env` file) and validates them at startup.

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

If `OPENAI_API_KEY` is missing, the app fails immediately with a clear validation error instead of failing on the first user request.

## Step 2: Request and response models

FastAPI uses Pydantic models to validate input and document the API automatically.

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

The `max_length` on `message` is a cheap first line of defense against someone pasting a novel into your token budget.

## Step 3: Conversation memory

LLM APIs are stateless: every request must include the conversation so far. We'll keep history in a dictionary keyed by `session_id`, trimmed to the last `max_history` messages.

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

> **Production note:** an in-memory dict disappears on restart and isn't shared across workers. Swap it for Redis or a database table once you run more than one process.

## Step 4: The chat endpoint

Now the core endpoint. We use `AsyncOpenAI` so a slow model call doesn't block other requests.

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

Run it:

```bash
uvicorn main:app --reload
```

And try a two-turn conversation:

```bash
curl -s localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "What is a Python decorator?"}'

curl -s localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Show me one that times a function."}'
```

The second answer knows what "one" refers to because the first exchange was sent along with it.

## Step 5: Streaming responses

For longer answers, streaming makes the assistant feel dramatically faster. FastAPI's `StreamingResponse` accepts an async generator, and the OpenAI SDK yields chunks when you pass `stream=True`.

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

Test it with `curl -N` (the `-N` flag disables buffering so you see tokens arrive):

```bash
curl -N localhost:8000/chat/stream -H "Content-Type: application/json" \
  -d '{"session_id": "demo2", "message": "Explain async/await in 5 bullet points."}'
```

The `finally` block saves the full reply to history even if the client disconnects halfway through.

## Step 6: A reset endpoint and a health check

Two small endpoints that make the API easier to operate:

```python
@app.delete("/chat/{session_id}", status_code=204)
async def reset(session_id: str) -> None:
    conversations.pop(session_id, None)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": settings.model}
```

Open `http://localhost:8000/docs` and you'll find interactive Swagger documentation for every endpoint, generated from the Pydantic models with zero extra work.

## Where to go next

You now have a solid foundation. Natural next steps:

1. **Persist history** in Redis with a TTL so idle sessions expire.
2. **Add authentication** with an API key header via a FastAPI dependency.
3. **Rate-limit** per session to control cost.
4. **Add tools** (function calling) so the assistant can query your own data.
5. **Containerize** it with Docker; see my post on [Docker Compose]({% post_url 2026-11-16-docker-compose-explained-with-practical-examples %}).

The key idea to take away: the model is only one part of an AI assistant. The API design, memory management and failure handling around it are what make it usable in production.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-ai-assistant) and follow its README to run it locally.
