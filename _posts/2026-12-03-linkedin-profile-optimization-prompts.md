---
layout: post
title: "LinkedIn Profile Optimization Prompts"
date: 2026-12-03
categories: [Career Growth]
tags: [linkedin, prompts, ai, career, personal-branding]
description: Seven copy-paste AI prompts to audit and rewrite your LinkedIn headline, About, Experience and skills, plus a reusable context block that keeps the output grounded in your real achievements.
---

Most people rewrite their LinkedIn profile once, get bored halfway through, and leave a headline that says "Software Engineer at Company". AI assistants like Claude can do the heavy lifting, but only if you give them the right context and the right constraints. Otherwise you get buzzword soup and invented metrics.

Below is the set of prompts I use. They share one **Context Block** so every answer stays grounded in your real experience, and each prompt has rules that stop the model from making things up.

<!--more-->

## How to use

1. Fill in the Context Block once with your details.
2. Paste the Context Block above any prompt below, then send it to Claude.
3. Recommended order: **1 → 2 → 5 → 3 → 6 → 7 → 4**.

<div class="prompt-flow" style="margin:1.5em 0;padding:16px;border:1px solid #e5e7eb;border-radius:12px;background:#f9fafb;font-family:inherit;">
<div style="font-weight:600;font-size:15px;margin-bottom:10px;color:#111827;">The workflow at a glance</div>
<div style="text-align:center;padding:8px 12px;border-radius:8px;background:#111827;color:#fff;font-size:14px;margin-bottom:6px;">MY CONTEXT block</div>
<div style="text-align:center;color:#6b7280;font-size:13px;margin-bottom:8px;">pasted above every prompt &#8595;</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;">
<div style="border:2px solid #2563eb;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#2563eb;margin-bottom:6px;">Step 1 · Diagnose</div>
<div style="font-size:13px;color:#111827;background:#2563eb14;border-left:3px solid #2563eb;padding:4px 6px;margin:4px 0;border-radius:4px;">1 · Full Profile Audit</div>
<div style="font-size:13px;color:#111827;background:#2563eb14;border-left:3px solid #2563eb;padding:4px 6px;margin:4px 0;border-radius:4px;">2 · Keyword Optimization</div>
</div>
<div style="border:2px solid #7c3aed;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#7c3aed;margin-bottom:6px;">Step 2 · Position</div>
<div style="font-size:13px;color:#111827;background:#7c3aed14;border-left:3px solid #7c3aed;padding:4px 6px;margin:4px 0;border-radius:4px;">5 · Headline</div>
<div style="font-size:13px;color:#111827;background:#7c3aed14;border-left:3px solid #7c3aed;padding:4px 6px;margin:4px 0;border-radius:4px;">3 · Unique Value Proposition</div>
</div>
<div style="border:2px solid #059669;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#059669;margin-bottom:6px;">Step 3 · Write</div>
<div style="font-size:13px;color:#111827;background:#05966914;border-left:3px solid #059669;padding:4px 6px;margin:4px 0;border-radius:4px;">6 · About Section</div>
<div style="font-size:13px;color:#111827;background:#05966914;border-left:3px solid #059669;padding:4px 6px;margin:4px 0;border-radius:4px;">7 · Experience Section</div>
</div>
<div style="border:2px solid #d97706;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#d97706;margin-bottom:6px;">Step 4 · Speak</div>
<div style="font-size:13px;color:#111827;background:#d9770614;border-left:3px solid #d97706;padding:4px 6px;margin:4px 0;border-radius:4px;">4 · 30-Second Pitch</div>
</div>
</div></div>

## Step 0: Context Block (paste above every prompt)

```
MY CONTEXT
- Target role(s): [e.g., Senior Software Engineer, Engineering Manager]
- Target industry/companies: [e.g., EdTech, product companies, remote US roles]
- Years of experience: [X]
- Top 3 strengths: [ ]
- Proof points (real numbers only): [e.g., cut build time 40%, led team of 5]
- Tone: [e.g., confident but not salesy]
- Current profile: [PASTE FULL PROFILE TEXT]
```

## 1. Full Profile Audit

```
Act as a LinkedIn profile strategist who has reviewed thousands of profiles for technical recruiters.

Using MY CONTEXT, audit my profile and return:
1. A score out of 10 for each section (Headline, About, Experience, Skills, Featured), with one line on why.
2. The 3 highest-impact fixes, ranked.
3. Exact rewrites for each section, ready to paste.
4. The 10–15 keywords recruiters for my target role would search, and where each should appear.

Rules: Do not invent metrics, employers or achievements. If a section needs numbers I didn't give, use a placeholder like [X%] and tell me what to measure. Avoid buzzwords: "passionate", "results-driven", "dynamic", "guru", "ninja".
```

## 2. Keyword Optimization

```
Act as a recruiter-search (LinkedIn Recruiter) SEO specialist.

Using MY CONTEXT:
1. List the 15 keywords and phrases recruiters most likely use to find someone for my target role. Group them as: job titles, hard skills, tools, domain terms.
2. Show which ones are already in my profile and which are missing.
3. Rewrite only the sentences that need changes so the missing keywords fit naturally. Show each as Before → After.
4. Recommend my top 5 pinned skills.

Rules: Use each keyword at most twice across the profile. Every sentence has to read naturally to a human first.
```

## 3. Unique Value Proposition

```
Act as a personal branding strategist.

Using MY CONTEXT, write 5 different Unique Value Propositions I can use as the opening line of my About section. Each must:
- Be under 25 words
- Say who I help, what result I deliver, and what makes me different
- Fit within the first 2 lines LinkedIn shows before "see more"

Use a different angle for each one: outcome-led, expertise-led, story-led, contrarian, niche-specialist.
Then say which one you'd pick for my target role, and why.
```

## 4. 30-Second Pitch

```
Act as a career storyteller and pitch coach.

Using MY CONTEXT, write a 30-second spoken pitch (75–85 words) with this structure:
Hook (who I am and what I do) → Proof (one specific achievement) → Value (what I bring next) → Close (what I'm looking for).

Give me 2 versions:
A) Conversational, for networking and video intros
B) Polished, for interviews

It should sound natural when said out loud: short sentences, no jargon stacking. Bold the one line I should emphasize most.
```

## 5. Headline

```
Act as a LinkedIn personal branding expert.

Using MY CONTEXT, write 5 headline options. Each must be under 220 characters. Make sure the most important keywords are in the first 60 characters, since that's what search results and mobile show.

Use a different formula for each:
1. Role | Specialty | Proof point
2. I help [who] achieve [result] through [how]
3. Role + top 3 skills/tools
4. Role at Company | Past credibility | Focus area
5. Something creative but still searchable

For each, add one line on who it appeals to. Then recommend one.
```

## 6. About Section

```
Act as a top-tier LinkedIn copywriter.

Using MY CONTEXT, rewrite my About section in 200–260 words, first person:
- Lines 1–2: a hook that makes someone click "see more" (no "Hi, I'm...")
- Para 2: what I do and the problems I solve
- Para 3: 2–3 specific achievements with numbers
- Para 4: how I work / what makes me different
- A "Core skills:" line with 8–10 keywords
- Closing line: what I'm open to and how to reach me

Tone: warm, clear, confident. Short paragraphs, easy to skim on mobile.
Rules: Only use facts I gave you. Mark anything missing with [placeholder].
```

## 7. Experience Section

```
Act as a resume and LinkedIn optimization specialist.

Using MY CONTEXT, rewrite each role in my Experience section as:
- A one-line summary of scope (team size, product, users, budget)
- 3–5 bullets in this format: Action verb + what I did + measurable result + skill/tool used
- A "Skills:" line with 4–6 relevant keywords

Rules:
- Put the most impressive outcome first in each role
- Each bullet must be 1–2 lines and start with a different strong verb
- Don't make up numbers. If a bullet has no metric, add [metric?] and suggest what I could measure (time saved, % growth, users, revenue, team size)
- Recent roles get more detail; roles older than 7 years get 2 bullets max

After the rewrite, list any questions whose answers would make the bullets stronger.
```

## Wrapping up

The trick isn't any single prompt. It's the shared context plus the "don't invent anything" rules. Run the audit first, fix keywords and the headline next, and leave the spoken pitch for last, once the written profile is solid.
