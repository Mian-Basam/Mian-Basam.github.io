---
layout: post
title: "Docker Compose Explained With Practical Examples"
date: 2026-11-16
categories: [Docker and DevOps]
tags: [docker, docker-compose, devops, postgres, redis]
description: A beginner-friendly guide to Docker Compose - build a small app with a web API, a PostgreSQL database and a Redis cache, and learn networks, volumes, health checks, environment variables and profiles step by step.
---

Running one container with `docker run` is easy. But a real app usually has several parts: a web API, a database, a cache, maybe a background worker. Starting them all by hand, with the right settings and in the right order, quickly becomes a mess.

**Docker Compose** fixes this. You describe your whole app in one simple text file, then start everything with one command. In this post we'll build that file step by step and explain every line.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/docker-compose-demo](https://github.com/Mian-Basam/technical-blog-code/tree/main/docker-compose-demo).

<!-- -->

> **Before you start:** You need Docker Desktop (or Docker Engine) installed. You don't need to know Docker well; the key words are explained below. Basic terminal use (typing commands) is enough.
>
> **You will learn:** what images, containers and Compose are, how containers talk to each other, how to keep secrets and data safe, and the everyday commands.

## A few Docker words first

> **New word: Container**
> A small, sealed box that holds one program plus everything it needs to run (the right Python version, libraries, settings). It runs the same way on every computer.

<!-- -->

> **New word: Image**
> The recipe or template a container is made from. "postgres:16" is an image for the PostgreSQL 16 database. A container is a running copy of an image.

<!-- -->

> **New word: Docker Compose**
> A tool that reads one file (`compose.yaml`) describing *all* the containers your app needs, and starts, connects and stops them together.

<!-- -->

> **Picture it:** If each container is one musician, Docker Compose is the **conductor** with the sheet music. One file tells every musician when to start and how to play together.

## The application

We'll run a small Python web API that:

- stores data in **PostgreSQL** (a database),
- remembers recent results in **Redis** (a fast cache),
- rebuilds automatically from your local code.

Here's the folder layout:

```text
project/
├── app/
│   ├── main.py
│   └── requirements.txt
├── Dockerfile
├── compose.yaml
└── .env
```

The `Dockerfile` is the recipe for our API's image:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

> **In plain English:** "Start from a small Python 3.12 image, copy in our list of libraries and install them, copy in our code, and run the API on port 8000."

## Step 1: The smallest useful Compose file

> **New word: YAML**
> The simple text format Compose files are written in. It uses `name: value` pairs, and **indentation (spaces) shows what belongs to what**. A list item starts with `-`.

<!-- -->

> **Watch out:** In YAML, spaces matter. Use spaces (not tabs), and keep items that belong together lined up at the same indentation.

```yaml
# compose.yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"

  db:
    image: postgres:16
    environment:
      POSTGRES_PASSWORD: example
```

> **In plain English:** "Our app has two services. `api` is built from the Dockerfile in this folder and is reachable on port 8000. `db` uses the ready-made PostgreSQL 16 image with the password `example`."

<!-- -->

> **New word: Service**
> One part of your app in Compose, like `api` or `db`. Each service becomes a container.

Two things to notice:

1. **There's no `version:` line.** Modern Compose ignores it, so you can leave it out.
2. **`build` vs `image`:** `api` is *built* from our own Dockerfile; `db` uses a *ready-made* image downloaded from Docker Hub.

Start everything with one command:

```bash
docker compose up --build
```

(`--build` means "rebuild my images first, in case the code changed".)

## Step 2: Containers can talk to each other by name

Compose puts all the services on a private network, and each service can reach the others using its **service name** as the address. So inside the `api` container, the database's address is simply `db`:

```python
DATABASE_URL = "postgresql://postgres:example@db:5432/postgres"
```

> **Example:** In `...@db:5432/...`, `db` is the service name and `5432` is PostgreSQL's usual port. No IP addresses needed.

<!-- -->

> **New word: Port mapping**
> `"8000:8000"` means "connect port 8000 on **my computer** to port 8000 **inside the container**", so your browser can reach the API.

You only need `ports:` for things you want to open from **your own computer**. The database doesn't need one at all, because only the API talks to it.

## Step 3: Keep passwords out of the file

If you type passwords straight into `compose.yaml`, they'll end up on GitHub when you commit. Instead, put them in a separate `.env` file, and add `.env` to `.gitignore` so Git ignores it:

```bash
# .env
POSTGRES_USER=app
POSTGRES_PASSWORD=change-me
POSTGRES_DB=appdb
```

Compose reads `.env` automatically and fills in every `${VARIABLE}` it finds:

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      DATABASE_URL: postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}
      REDIS_URL: redis://cache:6379/0

  db:
    image: postgres:16
    env_file: .env
```

> **Example:** `${POSTGRES_USER}` becomes `app`, so the API's database address becomes `postgresql://app:change-me@db:5432/appdb`.

`env_file: .env` hands every variable in the file to the database container, which is exactly how the Postgres image expects to receive its username and password.

## Step 4: Volumes, so data survives

Containers are disposable: delete one and everything inside it is gone. If you run `docker compose down` and then `up` again, the database would start **empty**, unless its data lives in a **volume**.

> **New word: Volume**
> A storage area managed by Docker that lives **outside** the container, so data survives when the container is deleted or recreated.

<!-- -->

> **Picture it:** The container is a hotel room; the volume is your own suitcase. Checking out of the room doesn't throw away your suitcase.

```yaml
services:
  db:
    image: postgres:16
    env_file: .env
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

There are two kinds of storage you'll use all the time:

| Type | Example | Use it for |
|---|---|---|
| Named volume | `pgdata:/var/lib/postgresql/data` | Database files and anything that must be kept |
| Bind mount | `./app:/app` | Sharing your code folder with the container, so edits show up instantly while developing |

## Step 5: Start things in the right order

`depends_on` tells Compose "start the database before the API". But on its own it only waits for the database container to **start**, not until the database is **ready** to accept connections. Postgres takes a few seconds to get ready, so the API often crashes on the first try.

The fix is a **health check**: a small test Compose runs repeatedly to see if a service is really ready.

```yaml
services:
  api:
    build: .
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_started

  db:
    image: postgres:16
    env_file: .env
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 5s
      timeout: 3s
      retries: 10
```

> **In plain English:** "Every 5 seconds, run `pg_isready` inside the database container (up to 10 tries). Only start the API once that check passes."

The `$$` means "leave this `$` for the container to fill in", so the variable is read **inside the container**, not on your computer.

## The complete file

Putting it all together, with Redis added and your code shared live with the container:

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      DATABASE_URL: postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}
      REDIS_URL: redis://cache:6379/0
    volumes:
      - ./app:/app
    command: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_started
    restart: unless-stopped

  db:
    image: postgres:16
    env_file: .env
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 5s
      timeout: 3s
      retries: 10

  cache:
    image: redis:7-alpine

  adminer:
    image: adminer
    ports:
      - "8080:8080"
    profiles: ["tools"]

volumes:
  pgdata:
```

The `adminer` service (a simple web page for browsing the database) has a **profile**, so it only starts when you ask for it:

```bash
docker compose --profile tools up
```

> **New word: Profile**
> A label that marks a service as optional. Services with a profile only start when you name that profile, which is handy for extra tools you don't need every day.

## Commands you'll use every day

```bash
docker compose up -d            # start in the background
docker compose ps               # what's running and its health
docker compose logs -f api      # follow logs for one service
docker compose exec db psql -U app appdb   # open a shell in a running container
docker compose up -d --build api           # rebuild and restart just the API
docker compose down             # stop and remove containers (keeps volumes)
docker compose down -v          # ...and delete volumes too (careful!)
```

> **Watch out:** `docker compose down -v` also deletes your volumes, which means **your database data is gone**. Use plain `down` unless you really want a fresh start.

## Development vs production

A common pattern is two files: a base `compose.yaml`, and a `compose.override.yaml` that Compose merges in automatically on your laptop. Put development-only settings (code sharing, auto-reload, debug ports) in the override file. On the production server, run with only the base file:

```bash
docker compose -f compose.yaml up -d
```

> **Quick check:** Inside the `api` container, what address do you use to reach the database? *(Its service name: `db`.)*

<!-- -->

> **Recap:**
>
> - One `compose.yaml` describes your whole app; `docker compose up` starts it all.
> - Services find each other **by name** on a private network.
> - Keep passwords in `.env`, not in the YAML.
> - **Named volumes** keep data; **bind mounts** share code while developing.
> - Pair `depends_on` with **health checks** so services start in a safe order.
> - **Profiles** keep optional tools in the file without always starting them.

Once your app runs cleanly in Compose, you're most of the way to deploying it, whether that's on a single server or translated to Kubernetes later.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/docker-compose-demo) and follow its README to run it locally.
