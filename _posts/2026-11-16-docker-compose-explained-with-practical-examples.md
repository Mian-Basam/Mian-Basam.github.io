---
layout: post
title: "Docker Compose Explained With Practical Examples"
date: 2026-11-16
categories: [Docker and DevOps]
tags: [docker, docker-compose, devops, postgres, redis]
description: Learn Docker Compose by building a multi-container app with a web API, PostgreSQL and Redis, covering networks, volumes, health checks, environment variables and profiles.
---

Running one container with `docker run` is easy. Running an API, a database, a cache and a background worker, all wired together with the right ports, volumes and startup order, is where shell scripts full of `docker run` flags start to fall apart.

**Docker Compose** solves this by describing your whole application in a single YAML file. In this post, we'll build up a realistic `compose.yaml` step by step and explain every piece along the way.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/docker-compose-demo](https://github.com/Mian-Basam/technical-blog-code/tree/main/docker-compose-demo).

## The application

We'll run a small Python web API that:

- stores data in **PostgreSQL**
- caches results in **Redis**
- is rebuilt automatically from local source code

```text
project/
├── app/
│   ├── main.py
│   └── requirements.txt
├── Dockerfile
├── compose.yaml
└── .env
```

The `Dockerfile` for the API is a standard Python image:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Step 1: The smallest useful Compose file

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

Two things to notice:

1. **There's no `version:` key.** Modern Compose (the `docker compose` plugin) ignores it, so you can leave it out.
2. **Each entry under `services` becomes a container.** `api` is built from our Dockerfile; `db` uses a published image.

Start everything with:

```bash
docker compose up --build
```

## Step 2: Networking for free

Compose creates a private network for the project, and every service is reachable by its **service name**. Inside the `api` container, the database host is simply `db`:

```python
DATABASE_URL = "postgresql://postgres:example@db:5432/postgres"
```

You only need `ports:` for things you want to reach from **your machine**. The database doesn't need a published port at all unless you want to connect to it with a local GUI tool.

## Step 3: Environment variables and secrets

Hardcoding passwords in `compose.yaml` means committing them to Git. Instead, put them in a `.env` file (and add `.env` to `.gitignore`):

```bash
# .env
POSTGRES_USER=app
POSTGRES_PASSWORD=change-me
POSTGRES_DB=appdb
```

Compose automatically reads `.env` from the project directory and substitutes `${VARIABLE}` references:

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

`env_file` passes every variable in the file into the container, which is exactly what the Postgres image expects.

## Step 4: Volumes so data survives

Containers are disposable. If you run `docker compose down` and `up` again, the database starts empty, unless its data lives in a **volume**:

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

There are two kinds of mounts you'll use constantly:

| Type | Example | Use for |
|---|---|---|
| Named volume | `pgdata:/var/lib/postgresql/data` | Database files and persistent state |
| Bind mount | `./app:/app` | Live-reloading your source code in development |

## Step 5: Startup order with health checks

`depends_on` alone only waits for a container to **start**, not for Postgres to be ready to accept connections. That's why apps often crash on the first `docker compose up`. The fix is a health check plus a condition:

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

The `$$` escapes the dollar sign so the variable is expanded **inside the container** rather than by Compose on your machine.

## The complete file

Putting it all together, with Redis added and a development bind mount:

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

The `adminer` service has a **profile**, so it only starts when you ask for it:

```bash
docker compose --profile tools up
```

Profiles are a clean way to keep optional tooling (database GUIs, mail catchers, load generators) in the same file without starting it every time.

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

## Development vs. production

A common pattern is a base `compose.yaml` plus a `compose.override.yaml` that Compose merges in automatically. Put development-only settings (bind mounts, `--reload`, debug ports) in the override file, and production runs with only the base:

```bash
docker compose -f compose.yaml up -d
```

## Key takeaways

- One `compose.yaml` describes your entire stack, and services find each other by name.
- Keep secrets in `.env`, not in the YAML.
- Use **named volumes** for data and **bind mounts** for code.
- Pair `depends_on` with **health checks** to avoid race conditions at startup.
- Use **profiles** for optional services.

Once your app runs cleanly in Compose, you're most of the way to deploying it, whether that's on a single VM or translated into Kubernetes manifests later.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/docker-compose-demo) and follow its README to run it locally.
