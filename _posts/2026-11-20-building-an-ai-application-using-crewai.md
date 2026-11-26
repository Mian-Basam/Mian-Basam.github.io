---
layout: post
title: "Building an AI Application Using CrewAI"
date: 2026-11-20
categories: [Artificial Intelligence]
tags: [python, crewai, ai-agents, llm]
description: Build a multi-agent research-and-writing app with CrewAI, covering agents, tasks, tools, task context and sequential processes.
---

A single LLM prompt can write a decent paragraph. But ask it to research a topic, check facts, outline a post and write it, all in one go, and quality drops fast. The model is juggling too many jobs at once.

**Multi-agent frameworks** split that work across specialized agents, each with a focused role. **CrewAI** is one of the most approachable: you describe agents and tasks in plain Python, and it handles passing work between them.

In this tutorial, we'll build a small app where a **researcher** agent gathers information on a topic and a **writer** agent turns it into a blog post.

<!--more-->

> 📦 **Full source code:** the complete, runnable project for this tutorial is on GitHub at [technical-blog-code/crewai-research-writer](https://github.com/Mian-Basam/technical-blog-code/tree/main/crewai-research-writer).

## Core concepts

CrewAI has four building blocks:

| Concept | What it is |
|---|---|
| **Agent** | An LLM with a role, a goal and a backstory that shapes its behavior |
| **Task** | A specific piece of work with a description and an expected output |
| **Tool** | A capability an agent can use, like web search or reading a file |
| **Crew** | A team of agents working through tasks using a **process** |

The simplest process is **sequential**: tasks run in order, and each task can see the output of earlier ones.

## Setup

CrewAI requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install crewai crewai-tools
```

We'll use an OpenAI model for the agents and the Serper API for web search (it has a free tier):

```bash
export OPENAI_API_KEY="sk-..."
export SERPER_API_KEY="..."
```

## Step 1: Define the agents

Good agent definitions are specific. "Researcher" is vague; "Senior technical researcher who verifies claims against primary sources" gives the model a clear standard to work toward.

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

The `{topic}` placeholders get filled in when we start the crew, so the same agents work for any subject.

Notice that only the researcher has the search tool. Limiting tools per agent keeps each one focused and makes its behavior easier to predict.

## Step 2: Define the tasks

Each task needs a `description` (what to do) and an `expected_output` (what "done" looks like). The expected output matters more than it looks: it's the main lever you have over format and quality.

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

The `context=[research_task]` line is what connects the two agents: the writer receives the researcher's brief as input. `output_file` saves the final result to disk.

## Step 3: Assemble and run the crew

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

Run it:

```bash
python crew_app.py
```

With `verbose=True` you'll see each agent's reasoning, the search queries the researcher runs, and the handoff to the writer. The finished post lands in `output/post.md`.

## Step 4: Add a reviewer

The real power of agents shows when you add a quality check. A third agent can review the draft against the research and fix anything unsupported:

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

Add `editor` and `editing_task` to the crew's lists, and you have a three-stage pipeline: research, write, review.

## Tips for reliable crews

- **Write expected outputs like acceptance criteria.** Word counts, sections and formats all help.
- **Give each agent the fewest tools it needs.** More tools mean more chances to wander.
- **Use a lower temperature** for research and editing, and a slightly higher one for creative writing.
- **Pass context explicitly** with `context=[...]` rather than relying on task order alone, so dependencies are obvious when you read the code.
- **Watch costs.** Every agent step is one or more LLM calls. Start with a small model and upgrade only the agents that need it.

## When to use multi-agent systems

Multi-agent setups shine when a job naturally breaks into stages with different skills, such as research, drafting and review, or triage, investigation and reporting. For a single, well-defined transformation (summarize this, translate that), a single well-written prompt is simpler, cheaper and faster.

CrewAI makes the multi-agent case easy to try. Start with two agents, get the handoff working, then add roles only when you can point to a quality problem they solve.

---

**Get the code:** clone the [complete project on GitHub](https://github.com/Mian-Basam/technical-blog-code/tree/main/crewai-research-writer) and follow its README to run it locally.
