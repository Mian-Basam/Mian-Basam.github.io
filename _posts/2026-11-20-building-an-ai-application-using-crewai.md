---
layout: post
title: "Building an AI Application Using CrewAI"
date: 2026-11-20
categories: [Artificial Intelligence]
tags: [python, crewai, ai-agents, llm]
description: A beginner-friendly guide to building a small "team" of AI agents with CrewAI - a researcher that searches the web and a writer that turns the research into a blog post - explaining agents, tasks, tools and crews step by step.
---

One AI prompt can write a decent paragraph. But ask it to research a topic, check the facts, plan a post *and* write it, all in one go, and quality drops quickly. The AI is juggling too many jobs at once.

**Multi-agent frameworks** split that work between several AI "workers", each with one focused job. **CrewAI** is one of the easiest to start with: you describe your workers and their jobs in plain Python, and it passes the work between them.

In this tutorial we'll build a small app where a **researcher** searches the web about a topic, and a **writer** turns that research into a blog post.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/crewai-research-writer](https://github.com/Mian-Basam/technical-blog-code/tree/main/crewai-research-writer).

<!-- -->

> **Before you start:** You need Python 3.10+ and an OpenAI API key. Basic Python (variables, lists, functions) is enough. All AI terms are explained as we go.
>
> **You will learn:** what an AI agent is, how to give agents roles and tasks, how one agent hands work to another, and how to add a reviewer.

## The idea in one picture

> **Picture it:** Think of a small newspaper team. A **researcher** finds the facts and writes notes. A **writer** turns those notes into an article. An **editor** checks the article. Each person is good at one thing, and the work flows from one to the next. CrewAI lets you build this team out of AI.

<!-- -->

> **New word: LLM**
> A Large Language Model, the kind of AI behind ChatGPT. You give it text instructions; it gives you text back.

<!-- -->

> **New word: Agent**
> An LLM given a specific **role** ("researcher"), a **goal**, and a **backstory** that shapes how it behaves. It can also be given **tools**.

## The four building blocks

| Concept | What it is | Newspaper version |
|---|---|---|
| **Agent** | An LLM with a role, a goal and a backstory | A team member |
| **Task** | One piece of work, with a description and the expected result | An assignment |
| **Tool** | Something an agent can use, like web search | A phone or the internet |
| **Crew** | The team of agents working through the tasks | The whole newsroom |

The simplest way of working is **sequential**: tasks run one after another, and each task can see the results of earlier ones.

## Setup

CrewAI needs Python 3.10 or newer. Create a virtual environment (a private folder for this project's packages) and install CrewAI:

```bash
python -m venv .venv
source .venv/bin/activate
pip install crewai crewai-tools
```

We'll use an OpenAI model for the agents, and the Serper API for web search (it has a free plan). Set both keys as environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export SERPER_API_KEY="..."
```

> **Watch out:** Never paste real API keys into your code or share them. Anyone with your key can use your account.

## Step 1: Create the agents

The more specific an agent's description, the better it behaves. "Researcher" is vague. "Senior technical researcher who checks claims against official sources" gives the AI a clear standard to aim for.

```python
# crew_app.py
from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool

llm = LLM(model="gpt-4o-mini", temperature=0.3)
search_tool = SerperDevTool()

researcher = Agent(
    role="Senior Technical Researcher",
    goal="Find accurate, current and well-sourced information about {topic}",
    backstory=(
        "You are a meticulous researcher who has spent years evaluating "
        "developer tools. You prefer official documentation and primary "
        "sources, and you always note where each fact came from."
    ),
    tools=[search_tool],
    llm=llm,
    verbose=True,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Turn research into a clear, engaging blog post about {topic}",
    backstory=(
        "You are a former computer science lecturer who now writes for "
        "developers. You explain ideas with concrete examples and never "
        "invent facts that aren't in the research you were given."
    ),
    llm=llm,
    verbose=True,
)
```

> **In plain English:**
>
> - `llm` picks the AI model. A low **temperature** (0.3) makes answers more focused and less random.
> - The **researcher** gets the search tool so it can look things up.
> - The **writer** has no tools: its only job is to write from the research it receives.

The `{topic}` placeholders are filled in when we start the crew, so the same agents work for any subject.

> **Key idea:** Only give each agent the tools it really needs. Fewer tools keep it focused and make its behaviour easier to predict.

## Step 2: Create the tasks

Each task needs two things: a `description` (what to do) and an `expected_output` (what "done" looks like).

```python
research_task = Task(
    description=(
        "Research {topic}. Cover what it is, the problem it solves, "
        "key features, a simple usage example and notable limitations. "
        "Use web search and prefer official sources."
    ),
    expected_output=(
        "A structured research brief with 5-8 bullet-point findings, "
        "each followed by its source URL."
    ),
    agent=researcher,
)

writing_task = Task(
    description=(
        "Using the research brief, write a beginner-friendly blog post "
        "about {topic}. Include an introduction, 3-4 sections with "
        "headings, one code example if relevant, and a short conclusion."
    ),
    expected_output="A complete blog post in Markdown, 600-900 words.",
    agent=writer,
    context=[research_task],
    output_file="output/post.md",
)
```

> **In plain English:** "Researcher: find 5 to 8 facts about the topic, each with its source. Writer: use those facts to write a 600 to 900 word beginner-friendly post, and save it to `output/post.md`."
>
> **Markdown** is a simple way to format text with symbols, like `# Title` for a heading and `**bold**` for bold text. It's what this blog is written in.

<!-- -->

> **Key idea:** `expected_output` is your most powerful control over quality. Be as specific as a teacher setting an assignment: length, sections, format.

The line `context=[research_task]` is what connects the two agents: it hands the researcher's notes to the writer.

## Step 3: Build the crew and run it

```python
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "Python's asyncio library"})
    print("\n=== FINAL POST ===\n")
    print(result.raw)
```

> **In plain English:** "Make a team of the researcher and writer, do the research task and then the writing task, in that order. Start it with the topic 'Python's asyncio library' and print the final post."

Run it:

```bash
python crew_app.py
```

Because `verbose=True`, you'll see each agent "thinking" out loud: the searches the researcher runs, and the moment the work is handed to the writer. The finished post is saved in `output/post.md`.

## Step 4: Add a reviewer

Agents really shine when you add a quality check. A third agent, an **editor**, can compare the draft with the research and fix anything that isn't supported:

```python
editor = Agent(
    role="Technical Editor",
    goal="Make sure the post about {topic} is accurate, clear and well structured",
    backstory=(
        "You are a strict editor. You cross-check every claim in a draft "
        "against the research brief and remove anything unsupported."
    ),
    llm=llm,
)

editing_task = Task(
    description=(
        "Review the draft blog post against the research brief. Fix "
        "factual errors, remove unsupported claims, tighten wordy "
        "sentences and keep the Markdown formatting."
    ),
    expected_output="The final, edited blog post in Markdown.",
    agent=editor,
    context=[research_task, writing_task],
    output_file="output/post-final.md",
)
```

> **Example:** If the writer claims "asyncio is 10× faster than threads" but the research brief never said that, the editor removes the claim.

Add `editor` to the crew's `agents` list and `editing_task` to its `tasks` list, and you have a three-step pipeline: research → write → review.

## Tips for reliable crews

- **Write expected outputs like a checklist.** Word counts, sections and formats all help.
- **Give each agent as few tools as possible.** More tools mean more chances to wander off.
- **Use a lower temperature** for research and editing, and a slightly higher one for creative writing.
- **Pass context explicitly** with `context=[...]`, so it's obvious which task depends on which.
- **Watch your costs.** Every agent step is one or more paid AI calls. Start with a small model, and upgrade only the agents that need it.

## When should you use several agents?

Multi-agent setups shine when a job naturally splits into stages that need different skills: research, writing and reviewing; or sorting, investigating and reporting. For one simple job ("summarise this", "translate that"), a single well-written prompt is simpler, cheaper and faster.

> **Quick check:** Which line passes the researcher's notes to the writer? *(`context=[research_task]` in the writing task.)*

<!-- -->

> **Recap:**
>
> - An **agent** is an AI with a role, goal, backstory and (optionally) tools.
> - A **task** is one assignment with a clear expected result.
> - A **crew** runs the tasks in order; `context` hands results from one task to the next.
> - Adding an **editor** agent improves quality by checking the draft against the research.
> - Start with two agents, and add more only when they fix a real problem.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/crewai-research-writer) and follow its README to run it locally.
