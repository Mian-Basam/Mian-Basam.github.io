---
layout: post
title: "Resume Optimization Prompts"
date: 2026-12-03
categories: [Career Growth]
tags: [resume, ats, prompts, ai, career, job-search]
description: Seven copy-paste AI prompts to audit, tailor and tighten your resume for a specific job and ATS, plus a reusable context block that keeps every rewrite truthful.
---

A resume usually gets two readers: an Applicant Tracking System (ATS) that filters on keywords, and a recruiter who decides in about six seconds. AI assistants like Claude can help with both, but only if you give them the job description, your real numbers, and strict rules against making things up.

These prompts are a companion to my [LinkedIn Profile Optimization Prompts](/blog/linkedin-profile-optimization-prompts/). They share one **Resume Context Block**, so every answer is tailored to the role you're actually applying for.

<!--more-->

## How to use

1. Fill in the Resume Context Block once with your details.
2. Paste the Resume Context Block above any resume prompt below, then send it to Claude.
3. Recommended order: **R1 → R2 → R4 → R3 → R5 → R6 → R7**.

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

## Resume Context Block (paste above every resume prompt)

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

## R1. Resume Audit and ATS Match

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

## R2. Tailor Resume to a Specific Job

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

## R3. Professional Summary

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

## R4. Rewrite Experience Bullets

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

## R5. Skills Section for ATS

```
Act as an ATS optimization specialist.

Using MY RESUME CONTEXT, build my Skills section:
1. Group skills into 3–5 categories (e.g., Languages, Frameworks, Cloud & DevOps, Tools, Methods).
2. Put the skills named in the job description first in each group, using the job description's exact spelling.
3. Remove outdated, generic or obvious skills (e.g., MS Word, "communication").
4. Flag any skill in the job description that I list but never show evidence of in my Experience section, and suggest where to prove it.

Rules: Plain text only, no rating bars or icons. Only skills I actually have.
```

## R6. Condense to One or Two Pages

```
Act as a resume editor.

Using MY RESUME CONTEXT, shorten my resume to [1 / 2] pages without losing impact:
1. Cut weak, repeated or irrelevant bullets first.
2. Tighten wording: remove filler words, merge similar bullets.
3. Shorten or drop old roles, coursework and outdated projects.
4. Keep every number and every keyword from the job description.

Return the condensed resume, then a list of what you removed so I can put back anything important.
```

## R7. Final Proofread and Consistency Check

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

Diagnose before you rewrite: run the audit (R1) first, tailor to the job (R2), then fix bullets, summary and skills. Condense and proofread last, once the content is right. And keep the "never invent" rules in every prompt, because a recruiter will ask about every number on the page.
