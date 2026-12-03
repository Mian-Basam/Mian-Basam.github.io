---
layout: post
title: "REST API Development With FastAPI"
date: 2026-11-24
categories: [Python Development]
tags: [python, fastapi, rest-api, pydantic, testing]
description: A beginner-friendly, step-by-step guide to building a complete REST API for books with FastAPI - what REST means, checking input with Pydantic, status codes, error handling, pages of results, dependencies and automated tests.
---

FastAPI has become one of the most popular ways to build APIs in Python, and for good reason: it's fast, it checks incoming data for you automatically, and it creates interactive documentation straight from your code.

In this tutorial we'll build a complete **API for managing a list of books**, one step at a time. Along the way we'll cover the things that turn a toy API into a real one: correct status codes, input checking, error handling, pages of results, dependencies and tests.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/fastapi-books-api](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-books-api).

<!-- -->

> **Before you start:** You need Python 3.10+ and basic Python knowledge (functions, classes, dictionaries). No web development experience needed: every web term is explained the first time it appears.
>
> **You will learn:** what REST is, how to build create, read, update and delete endpoints, how to validate input, and how to test your API automatically.

## First, some web basics

> **New word: API**
> A way for programs to talk to each other. A **web API** listens at web addresses (URLs) and answers requests with data, usually in a format called **JSON**.

<!-- -->

> **New word: Endpoint**
> One address + action in your API, like "GET `/books`" (list books).

<!-- -->

> **Picture it:** Think of a library front desk. You don't walk into the storage room yourself. You ask the librarian: "show me all books", "add this book", "change this book's year", "remove this book". The librarian (our API) does it and tells you what happened.

## REST in one minute

> **New word: REST**
> A popular, simple style for designing web APIs. Your data is organised as **resources** (nouns, like "books"), and you act on them with standard **HTTP methods** (verbs). **HTTP** is the language browsers and servers use to talk to each other on the web.

| Method (verb) | URL | What it does | Success code |
|---|---|---|---|
| `GET` | `/books` | List books | 200 OK |
| `POST` | `/books` | Add a new book | 201 Created |
| `GET` | `/books/{id}` | Get one book | 200 OK |
| `PATCH` | `/books/{id}` | Change some details of a book | 200 OK |
| `DELETE` | `/books/{id}` | Remove a book | 204 No Content |

> **New word: Status code**
> A number the API sends back to say how things went. 200s mean success, 400s mean "you (the client) made a mistake" (404 = not found, 422 = invalid data), and 500s mean "the server had a problem".

That table is our plan. Let's build it.

## Setup

Create a virtual environment (a private folder for this project's packages) and install FastAPI, a server to run it, and testing tools:

```bash
python -m venv .venv
source .venv/bin/activate
pip install fastapi "uvicorn[standard]" pytest httpx
```

## Step 1: Describe the data (schemas)

> **New word: Schema**
> A description of what data should look like: which fields, what types, what limits. We write schemas with a library called **Pydantic**.

A common beginner mistake is using one schema for everything. But the data looks different in different situations:

- When **adding** a book, the client shouldn't send an `id` (we create it).
- When **changing** a book, every field must be optional (you may only change the year).
- When **returning** a book, we include the `id`.

So we write one schema for each situation:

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

> **In plain English:**
>
> - `BookCreate`: a title (1 to 200 characters), an author, a year between 1450 and 2100, and an optional ISBN.
> - `BookUpdate`: the same fields, but all optional.
> - `Book`: everything in `BookCreate`, plus an `id`.
> - `BookPage`: one page of results, plus the total count.

<!-- -->

> **Example:** If someone sends `"year": "soon"` or an empty title, FastAPI rejects it automatically with status **422** and a message saying exactly which field is wrong, before your code even runs.

## Step 2: A storage class (the repository)

We keep all the "save and load books" code in one small class, called a **repository**. Right now it stores books in a Python dictionary in memory. Later you can swap it for a real database without touching anything else.

> **Picture it:** The repository is the library's storage room. The front desk (endpoints) never needs to know whether books are on shelves or in a warehouse; it just asks the storage room.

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

> **In plain English:** `list` returns one page of books (optionally filtered by author), `get` finds one book, `create` adds a book with the next ID, `update` changes a book, and `delete` removes it.

<!-- -->

> **Key idea:** `model_dump(exclude_unset=True)` keeps only the fields the client actually sent. So if you send just `{"year": 2009}`, only the year changes and the title and author stay as they were. That's what makes `PATCH` work correctly.

## Step 3: Dependencies

> **New word: Dependency**
> Something an endpoint needs in order to work, like "the repository" or "an existing book". In FastAPI, you declare it with `Depends(...)` and FastAPI provides it automatically.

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

> **In plain English:**
>
> - `get_repo` hands out the repository.
> - `get_book_or_404` looks up a book by ID, and if it doesn't exist, stops right there with a **404 Not Found** error.

<!-- -->

> **Key idea:** Any endpoint that needs an existing book just asks for `get_book_or_404`, and gets the "not found" check for free. Write it once, use it everywhere. It also makes testing easy, as we'll see in Step 6.

## Step 4: The endpoints

Now the five endpoints from our plan:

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

A few details worth pointing out:

- **`Query(10, ge=1, le=100)`**: by default return 10 books per page, and never more than 100, so nobody can ask for a million at once.
- **`status_code=201`** for adding and **204** for deleting follow the standard HTTP rules that other programs expect.
- **`response_model`** makes sure only the fields we listed are sent back, so internal data never leaks out by accident.

> **New word: Pagination**
> Splitting a long list into pages. `limit` is "how many per page" and `offset` is "how many to skip". `limit=10, offset=20` means "books 21 to 30".

Start the server and open the automatic documentation in your browser:

```bash
uvicorn main:app --reload
# visit http://localhost:8000/docs
```

The `/docs` page lists every endpoint and lets you try each one with a "Try it out" button.

## Step 5: Try it

`curl` is a command-line tool for sending web requests. Here we add a book, search for it, change its year, delete it, then check it's really gone. In `/books?author=martin&limit=5`, everything after `?` is a **query parameter**: extra options for the request, here "only books by Martin, at most 5".

```bash
curl -s -X POST localhost:8000/books -H "Content-Type: application/json" \
  -d '{"title": "Clean Code", "author": "Robert C. Martin", "year": 2008}'

curl -s "localhost:8000/books?author=martin&limit=5"

curl -s -X PATCH localhost:8000/books/1 -H "Content-Type: application/json" \
  -d '{"year": 2009}'

curl -s -o /dev/null -w "%{http_code}\n" -X DELETE localhost:8000/books/1   # 204
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/books/1             # 404
```

> **Example:** The last two lines print only the status code: **204** (deleted successfully), then **404** (that book no longer exists).

## Step 6: Automated tests

> **New word: Automated test**
> A small program that checks your code works, and that you can re-run any time with one command. If you break something later, the tests tell you immediately.

`TestClient` calls the API directly, without starting a real server. And `dependency_overrides` gives each test a brand-new, empty repository, so tests never affect each other:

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

> **In plain English:** `@pytest.fixture` marks a helper that prepares something for each test, here a fresh `client` with an empty repository. Each `test_...` function is one test, and `assert` means "this must be true, otherwise the test fails". The four tests check that: adding then fetching a book works; bad data is rejected with 422; `PATCH` only changes the fields you send; and missing books return 404.

Run all the tests:

```bash
pytest -q
```

> **Quick check:** Which status code should your API return after successfully **adding** a book? *(201 Created.)*

<!-- -->

> **Recap:**
>
> - **REST:** resources (books) at URLs, acted on with HTTP verbs (GET, POST, PATCH, DELETE).
> - **Schemas** describe and check data; use a different one for create, update and response.
> - A **repository** hides how data is stored.
> - **Dependencies** (`Depends`) share common logic, like "find the book or return 404".
> - **Tests** with `TestClient` and `dependency_overrides` check everything automatically.

## Next steps

This API follows the same structure you'd use in a real product. To take it further:

1. Replace `BookRepository` with a real database (for example **SQLModel** or **SQLAlchemy** with PostgreSQL).
2. Add **login and permissions** (authentication), using FastAPI's built-in security tools.
3. Add a **version number** to your URLs (`/v1/books`) before other people start relying on your API.
4. Run it together with its database using [Docker Compose]({% post_url 2026-11-16-docker-compose-explained-with-practical-examples %}).

These patterns (separate schemas, a repository, shared dependencies and tests) work just as well for a weekend project as for a large codebase.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/fastapi-books-api) and follow its README to run it locally.
