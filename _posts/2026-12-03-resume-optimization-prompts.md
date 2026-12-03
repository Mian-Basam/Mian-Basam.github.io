---
layout: post
title: "Resume Optimization Prompts"
date: 2026-12-03
categories: [Career Growth]
tags: [resume, ats, prompts, ai, career, job-search]
description: Seven copy-paste AI prompts, explained for complete beginners, to check, tailor and tighten your resume for a specific job and for ATS software, plus a fill-in context block that keeps every rewrite truthful.
---

A resume usually has two readers. First, an **Applicant Tracking System (ATS)**, software that scans resumes for keywords before any human sees them. Then a **recruiter**, who decides in about six seconds whether to keep reading. AI assistants like Claude can help you pass both, but only if you give them the job description, your real numbers, and strict rules against making things up.

These prompts are a companion to my [LinkedIn Profile Optimization Prompts](/blog/linkedin-profile-optimization-prompts/). They share one **Resume Context Block**, so every answer is tailored to the job you're actually applying for.

<!--more-->

> **Before you start:** You need your current resume (as text you can copy), the job advert you're applying to, and access to an AI chat assistant such as Claude. No technical knowledge needed.
>
> **You will learn:** what an ATS is, how to fill in the Resume Context Block, what each of the 7 prompts does, and the best order to use them in.

## A few words first

> **New word: ATS (Applicant Tracking System)**
> Software many companies use to collect and filter resumes. It reads your resume as plain text and looks for the skills and job titles in the job description. Tables, columns and icons can confuse it.

<!-- -->

> **New word: Job description (JD)**
> The job advert: the text listing what the company wants. It's your best guide to which words to use.

<!-- -->

> **New word: Prompt**
> The instructions you type into an AI assistant. A good prompt says who the AI should act as, what you want, and the rules to follow.

<!-- -->

> **Picture it:** Your resume is a key, and each job is a different lock. One generic key rarely opens every lock. These prompts help you cut a key that fits **this** lock, without pretending to be a key you're not.

## How to use these prompts

1. Fill in the Resume Context Block **once** with your details and the job description.
2. Copy the block, paste it into the AI chat, paste **one** prompt below it, and send.
3. Read the answer carefully, keep what's true and fits you, and edit the rest.
4. Work through the prompts in this order: **R1 → R2 → R4 → R3 → R5 → R6 → R7**.

<div class="prompt-flow" style="margin:1.5em 0;padding:16px;border:1px solid #e5e7eb;border-radius:12px;background:#f9fafb;font-family:inherit;">
<div style="font-weight:600;font-size:15px;margin-bottom:10px;color:#111827;">The workflow at a glance</div>
<div style="text-align:center;padding:8px 12px;border-radius:8px;background:#111827;color:#fff;font-size:14px;margin-bottom:6px;">MY RESUME CONTEXT block</div>
<div style="text-align:center;color:#6b7280;font-size:13px;margin-bottom:8px;">pasted above every prompt &#8595;</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;">
<div style="border:2px solid #2563eb;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#2563eb;margin-bottom:6px;">Step 1 · Diagnose</div>
<div style="font-size:13px;color:#111827;background:#2563eb14;border-left:3px solid #2563eb;padding:4px 6px;margin:4px 0;border-radius:4px;">R1 · Audit &amp; ATS Match</div>
</div>
<div style="border:2px solid #7c3aed;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#7c3aed;margin-bottom:6px;">Step 2 · Tailor</div>
<div style="font-size:13px;color:#111827;background:#7c3aed14;border-left:3px solid #7c3aed;padding:4px 6px;margin:4px 0;border-radius:4px;">R2 · Tailor to the Job</div>
</div>
<div style="border:2px solid #059669;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#059669;margin-bottom:6px;">Step 3 · Rewrite</div>
<div style="font-size:13px;color:#111827;background:#05966914;border-left:3px solid #059669;padding:4px 6px;margin:4px 0;border-radius:4px;">R4 · Experience Bullets</div>
<div style="font-size:13px;color:#111827;background:#05966914;border-left:3px solid #059669;padding:4px 6px;margin:4px 0;border-radius:4px;">R3 · Professional Summary</div>
<div style="font-size:13px;color:#111827;background:#05966914;border-left:3px solid #059669;padding:4px 6px;margin:4px 0;border-radius:4px;">R5 · Skills for ATS</div>
</div>
<div style="border:2px solid #d97706;border-radius:10px;background:#fff;padding:8px;">
<div style="font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#d97706;margin-bottom:6px;">Step 4 · Polish</div>
<div style="font-size:13px;color:#111827;background:#d9770614;border-left:3px solid #d97706;padding:4px 6px;margin:4px 0;border-radius:4px;">R6 · Condense</div>
<div style="font-size:13px;color:#111827;background:#d9770614;border-left:3px solid #d97706;padding:4px 6px;margin:4px 0;border-radius:4px;">R7 · Proofread</div>
</div>
</div></div>

> **In plain English:** First diagnose what's wrong (R1), then aim the resume at the job (R2), then rewrite the content (bullets, summary, skills), and finally trim and proofread.

## The Resume Context Block (paste above every resume prompt)

Replace everything in [square brackets] with your own details.

```
MY RESUME CONTEXT
- Target role: [e.g., Senior Software Engineer]
- Target company (if any): [ ]
- Job description: [PASTE FULL JOB DESCRIPTION, or write "general"]
- Years of experience: [X]
- Location / remote preference: [ ]
- Proof points (real numbers only): [e.g., reduced API latency 35%, mentored 4 engineers]
- Current resume: [PASTE FULL RESUME TEXT]
```

> **Example:** Here's how a fictional junior developer, "Sara", might fill it in:
>
> - Target role: Junior Frontend Developer
> - Target company: (an EdTech startup)
> - Job description: (the full job advert pasted here)
> - Years of experience: 1
> - Location / remote preference: remote
> - Proof points: built a booking app used by 300 students; cut page load time from 4s to 1.5s
> - Current resume: (her full resume text pasted here)

<!-- -->

> **Watch out:** Only use **real** numbers. Recruiters often ask about every number on your resume in the interview. The prompts tell the AI to write [metric?] instead of inventing one, so you'll see what's worth measuring.

## R1. Resume Audit and ATS Match

**What it does:** compares your resume with the job description and gives you a match score out of 100, the missing keywords, your 5 biggest weaknesses, anything that could confuse an ATS, and what a recruiter notices in 6 seconds. It **only diagnoses**; it doesn't rewrite yet.

```
Act as a senior technical recruiter and ATS (Applicant Tracking System) expert.

Using MY RESUME CONTEXT, review my resume against the job description and return:
1. A match score out of 100, with a one-line explanation.
2. Missing keywords and skills from the job description, grouped as: must-have, nice-to-have.
3. The 5 biggest weaknesses, ranked by impact (e.g., vague bullets, missing metrics, poor order, too long).
4. Anything that could break ATS parsing (tables, columns, icons, headers/footers, unusual section names).
5. What a recruiter would notice in a 6-second scan, good and bad.

Rules: Be direct and specific. Do not rewrite yet; diagnose only.
```

> **Example:** The AI might say: "Match score 62/100. Missing must-have keywords: *TypeScript*, *unit testing*. Your skills are in a two-column table, which many ATS tools can't read; use a simple list instead."

## R2. Tailor Resume to a Specific Job

**What it does:** reorders and rewords your resume so the most relevant experience comes first, using the job description's exact words for skills you **really** have. Anything you're missing is listed separately as "Gaps to address" instead of being faked.

```
Act as a resume strategist who tailors resumes for specific roles.

Using MY RESUME CONTEXT, tailor my resume to this job description:
1. Reorder sections and bullets so the most relevant experience comes first.
2. Mirror the job description's exact wording for skills and tools I genuinely have.
3. Cut or shorten anything irrelevant to this role.
4. Return the full tailored resume, ready to paste.
5. After it, list every change you made in a short table: Section | Change | Why.

Rules: Never add skills, tools or experience I didn't mention. If the job asks for something I lack, list it separately as "Gaps to address" instead of faking it.
```

> **In plain English:** If the job says "REST APIs" and your resume says "web services" for the same thing, the AI switches to "REST APIs" so the ATS finds it. If the job wants something you don't have, it tells you honestly.

## R3. Professional Summary

> **New word: Professional summary**
> The 3 or 4 lines at the top of your resume that sum up who you are and what you bring. It's the first thing a recruiter reads.

**What it does:** writes 3 versions (focused on achievements, skills or leadership) and recommends one.

```
Act as an executive resume writer.

Using MY RESUME CONTEXT, write 3 versions of a professional summary for the top of my resume. Each must:
- Be 3–4 lines (50–70 words)
- Open with my title and years of experience
- Include 1 quantified achievement and 3–4 keywords from the job description
- End with the value I bring to this specific role

Versions: A) Achievement-led  B) Skills-led  C) Leadership-led
Recommend one and say why.

Rules: No first person ("I"), no clichés ("hardworking", "team player", "go-getter", "results-driven").
```

> **Example:** "Frontend developer with 1 year of experience building React apps, including a booking system used by 300 students. Skilled in JavaScript, responsive design and REST APIs. Ready to help an EdTech team ship fast, accessible features."

## R4. Rewrite Experience Bullets

**What it does:** rewrites each bullet point using the **XYZ formula**: "Accomplished **X**, as measured by **Y**, by doing **Z**". It shows each bullet before and after.

> **New word: XYZ formula**
> A simple pattern for strong bullet points: **what** you achieved (X), **how much** (Y, a number), and **how** you did it (Z).

```
Act as a resume writer who specializes in achievement-based bullets.

Using MY RESUME CONTEXT, rewrite every bullet in my Experience section using the XYZ formula:
"Accomplished [X], as measured by [Y], by doing [Z]."

For each role:
- 3–5 bullets, most impressive first
- Each bullet 1–2 lines, starting with a different strong action verb (Led, Built, Reduced, Launched, Automated...)
- Weave in keywords from the job description where they are true
- Show Before → After for each bullet

Rules: Never invent numbers. Where a metric is missing, write [metric?] and suggest what I could measure (time saved, % improvement, users, revenue, cost, team size). Older roles (7+ years) get 2 bullets max.
```

> **Example:** **Before:** "Worked on the website." → **After:** "Cut page load time from 4s to 1.5s (X, Y) by lazy-loading images and splitting the React bundle (Z)."

## R5. Skills Section for ATS

**What it does:** groups your skills into clear categories, puts the job's required skills first using the job's exact spelling, removes outdated or obvious ones (like "MS Word"), and flags any skill you list but never prove in your experience.

```
Act as an ATS optimization specialist.

Using MY RESUME CONTEXT, build my Skills section:
1. Group skills into 3–5 categories (e.g., Languages, Frameworks, Cloud & DevOps, Tools, Methods).
2. Put the skills named in the job description first in each group, using the job description's exact spelling.
3. Remove outdated, generic or obvious skills (e.g., MS Word, "communication").
4. Flag any skill in the job description that I list but never show evidence of in my Experience section, and suggest where to prove it.

Rules: Plain text only, no rating bars or icons. Only skills I actually have.
```

> **In plain English:** If you list "Docker" but none of your jobs mention using it, the AI suggests where to add proof. Recruiters trust skills they can see in action.

## R6. Condense to One or Two Pages

**What it does:** shortens your resume to the length you choose without losing impact. Weak or repeated points go first, every number and job keyword stays, and you get a list of what was removed in case you want something back.

```
Act as a resume editor.

Using MY RESUME CONTEXT, shorten my resume to [1 / 2] pages without losing impact:
1. Cut weak, repeated or irrelevant bullets first.
2. Tighten wording: remove filler words, merge similar bullets.
3. Shorten or drop old roles, coursework and outdated projects.
4. Keep every number and every keyword from the job description.

Return the condensed resume, then a list of what you removed so I can put back anything important.
```

> **Quick check:** What should never be removed when shortening? *(Your numbers and the keywords from the job description.)*

## R7. Final Proofread and Consistency Check

**What it does:** checks spelling, grammar, tenses (past tense for old jobs, present tense for your current one), consistent dates and formatting, repeated words, unclear jargon, and missing contact details. Then it gives you the corrected resume.

```
Act as a meticulous resume proofreader.

Check my final resume for:
- Spelling, grammar and punctuation errors
- Tense consistency (past tense for past roles, present tense for the current role)
- Consistent date formats, bullet styles and capitalization
- Repeated action verbs or phrases
- Any unclear acronyms or jargon a recruiter may not know
- Missing contact details (email, phone, LinkedIn, GitHub/portfolio)

Return a numbered list of issues as: Location | Problem | Fix. Then give the corrected resume.

My resume: [PASTE FINAL RESUME]
```

## Wrapping up

Diagnose before you rewrite: run the audit (R1) first, aim the resume at the job (R2), then fix the bullets, summary and skills. Shorten and proofread last, once the content is right. And keep the "never invent" rules in every prompt, because a recruiter can ask you about every number on the page.

> **Recap:**
>
> - An **ATS** scans for keywords before a human reads your resume, so use the job's exact words for skills you really have.
> - Fill the **Resume Context Block** once with real details and the job advert.
> - Follow the order **R1 → R2 → R4 → R3 → R5 → R6 → R7**.
> - Use the **XYZ formula** for bullets, and never accept invented numbers.
