---
layout: post
title: "REST API Development With FastAPI"
date: 2026-11-24
categories: [Python Development]
tags: [python, fastapi, rest-api, pydantic, testing]
description: Build a complete REST API with FastAPI, covering resource design, Pydantic validation, status codes, error handling, pagination, dependency injection and automated tests.
---

FastAPI has become one of the most popular ways to build APIs in Python, and for good reason: it's fast, it validates requests automatically, and it generates interactive documentation from your code.

In this tutorial, we'll build a complete **REST API for managing books**, and along the way cover the things that separate a toy API from a real one: proper status codes, validation, error handling, pagination, dependency injection and tests.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/fastapi-books-api](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-books-api).

## REST in one minute

A REST API exposes **resources** (nouns) at URLs and uses **HTTP methods** (verbs) to act on them:

| Method | URL | Action | Success code |
|---|---|---|---|
| `GET` | `/books` | List books | 200 OK |
| `POST` | `/books` | Create a book | 201 Created |
| `GET` | `/books/{id}` | Get one book | 200 OK |
| `PATCH` | `/books/{id}` | Update some fields | 200 OK |
| `DELETE` | `/books/{id}` | Delete a book | 204 No Content |

That table is our spec. Let's implement it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install fastapi "uvicorn[standard]" pytest httpx
```

## Step 1: Schemas with Pydantic

A common mistake is using one model for everything. Clients shouldn't send an `id` when creating a book, and partial updates need every field to be optional. So we define separate schemas for each purpose:

```python
# schemas.py
from pydantic import BaseModel, Field


class BookCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    author: str = Field(..., min_length=1, max_length=100)
    year: int = Field(..., ge=1450, le=2100)
    isbn: str | None = Field(default=None, pattern=r"^\d{10}(\d{3})?$")


class BookUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    author: str | None = Field(default=None, min_length=1, max_length=100)
    year: int | None = Field(default=None, ge=1450, le=2100)
    isbn: str | None = Field(default=None, pattern=r"^\d{10}(\d{3})?$")


class Book(BookCreate):
    id: int


class BookPage(BaseModel):
    items: list[Book]
    total: int
    limit: int
    offset: int
```

If a client sends `"year": "soon"` or an empty title, FastAPI rejects the request with a **422** response that explains exactly which field failed and why, before your code runs.

## Step 2: A repository layer

Keeping storage behind a small class means we can swap the in-memory version for a real database later without touching the endpoints.

```python
# repository.py
from schemas import Book, BookCreate, BookUpdate


class BookRepository:
    def __init__(self) -> None:
        self._books: dict[int, Book] = {}
        self._next_id = 1

    def list(self, limit: int, offset: int, author: str | None) -> tuple[list[Book], int]:
        books = list(self._books.values())
        if author:
            books = [b for b in books if author.lower() in b.author.lower()]
        return books[offset : offset + limit], len(books)

    def get(self, book_id: int) -> Book | None:
        return self._books.get(book_id)

    def create(self, data: BookCreate) -> Book:
        book = Book(id=self._next_id, **data.model_dump())
        self._books[book.id] = book
        self._next_id += 1
        return book

    def update(self, book_id: int, data: BookUpdate) -> Book | None:
        book = self._books.get(book_id)
        if book is None:
            return None
        changes = data.model_dump(exclude_unset=True)
        updated = book.model_copy(update=changes)
        self._books[book_id] = updated
        return updated

    def delete(self, book_id: int) -> bool:
        return self._books.pop(book_id, None) is not None
```

`model_dump(exclude_unset=True)` is the key to a correct `PATCH`: it includes only the fields the client actually sent, so omitted fields keep their existing values.

## Step 3: Dependency injection

FastAPI's `Depends` lets endpoints declare what they need instead of reaching for globals. This pays off in tests, where we can substitute a fresh repository.

```python
# main.py
from fastapi import Depends, FastAPI, HTTPException, Query, status

from repository import BookRepository
from schemas import Book, BookCreate, BookPage, BookUpdate

app = FastAPI(title="Books API", version="1.0.0")
_repo = BookRepository()


def get_repo() -> BookRepository:
    return _repo


def get_book_or_404(book_id: int, repo: BookRepository = Depends(get_repo)) -> Book:
    book = repo.get(book_id)
    if book is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Book {book_id} not found")
    return book
```

`get_book_or_404` is a dependency built on another dependency. Any endpoint that needs an existing book gets the 404 handling for free.

## Step 4: The endpoints

```python
@app.get("/books", response_model=BookPage)
def list_books(
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    author: str | None = None,
    repo: BookRepository = Depends(get_repo),
):
    items, total = repo.list(limit, offset, author)
    return BookPage(items=items, total=total, limit=limit, offset=offset)


@app.post("/books", response_model=Book, status_code=status.HTTP_201_CREATED)
def create_book(data: BookCreate, repo: BookRepository = Depends(get_repo)):
    return repo.create(data)


@app.get("/books/{book_id}", response_model=Book)
def get_book(book: Book = Depends(get_book_or_404)):
    return book


@app.patch("/books/{book_id}", response_model=Book)
def update_book(
    data: BookUpdate,
    book: Book = Depends(get_book_or_404),
    repo: BookRepository = Depends(get_repo),
):
    return repo.update(book.id, data)


@app.delete("/books/{book_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_book(book: Book = Depends(get_book_or_404), repo: BookRepository = Depends(get_repo)):
    repo.delete(book.id)
```

A few details worth calling out:

- **`Query(10, ge=1, le=100)`** caps page size so nobody can request a million rows.
- **`status_code=201`** on create and **204** on delete follow HTTP conventions that client libraries rely on.
- **`response_model`** filters the output to the declared fields, so internal data never leaks by accident.

Run the server and open the docs:

```bash
uvicorn main:app --reload
# visit http://localhost:8000/docs
```

## Step 5: Try it

```bash
curl -s -X POST localhost:8000/books -H "Content-Type: application/json" \
  -d '{"title": "Clean Code", "author": "Robert C. Martin", "year": 2008}'

curl -s "localhost:8000/books?author=martin&limit=5"

curl -s -X PATCH localhost:8000/books/1 -H "Content-Type: application/json" \
  -d '{"year": 2009}'

curl -s -o /dev/null -w "%{http_code}\n" -X DELETE localhost:8000/books/1   # 204
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/books/1             # 404
```

## Step 6: Automated tests

`TestClient` lets you call the API in-process, and `dependency_overrides` gives every test a clean repository:

```python
# test_main.py
import pytest
from fastapi.testclient import TestClient

from main import app, get_repo
from repository import BookRepository


@pytest.fixture
def client():
    repo = BookRepository()
    app.dependency_overrides[get_repo] = lambda: repo
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_create_and_get_book(client):
    res = client.post("/books", json={"title": "Dune", "author": "Frank Herbert", "year": 1965})
    assert res.status_code == 201
    book_id = res.json()["id"]

    res = client.get(f"/books/{book_id}")
    assert res.status_code == 200
    assert res.json()["title"] == "Dune"


def test_validation_error(client):
    res = client.post("/books", json={"title": "", "author": "X", "year": 3000})
    assert res.status_code == 422


def test_patch_only_changes_sent_fields(client):
    book_id = client.post(
        "/books", json={"title": "Dune", "author": "Frank Herbert", "year": 1965}
    ).json()["id"]
    res = client.patch(f"/books/{book_id}", json={"year": 1966})
    assert res.json() == {
        "id": book_id, "title": "Dune", "author": "Frank Herbert", "year": 1966, "isbn": None
    }


def test_missing_book_returns_404(client):
    assert client.get("/books/999").status_code == 404
    assert client.delete("/books/999").status_code == 404
```

```bash
pytest -q
```

## Next steps

This API follows the same structure you'd use in production. To take it further:

1. Replace `BookRepository` with a **SQLModel** or **SQLAlchemy** implementation backed by PostgreSQL.
2. Add **authentication** with OAuth2 and JWT via FastAPI's security utilities.
3. **Version** the API (`/v1/books`) with `APIRouter` before external clients depend on it.
4. Run it alongside its database with [Docker Compose]({% post_url 2026-11-16-docker-compose-explained-with-practical-examples %}).

The patterns here, separate schemas per operation, a repository layer, dependencies for shared logic and tests with overrides, scale from a weekend project to a large codebase without needing to change shape.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-books-api) and follow its README to run it locally.
