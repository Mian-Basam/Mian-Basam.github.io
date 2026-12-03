<div align="center">

# Mian Basam Ahmad: Technical Blog

### Code-first tutorials on AI, Python, React/Next.js, Docker and software engineering

![Jekyll](https://img.shields.io/badge/Jekyll-Minima-CC0000?style=for-the-badge&logo=jekyll&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-Live-222222?style=for-the-badge&logo=githubpages&logoColor=white)
![Topics](https://img.shields.io/badge/Topics-AI_%C2%B7_Python_%C2%B7_DevOps-0EA5E9?style=for-the-badge)

<p><a href="https://mian-basam.github.io"><b>Read the blog →</b></a></p>

</div>

---

## Overview

Source for **https://mian-basam.github.io**, a technical writing portfolio built with Jekyll (Minima theme) and hosted on GitHub Pages.

## Adding a post

Create a file in `_posts/` named `YYYY-MM-DD-your-title.md`:

```markdown
---
layout: post
title: "Your Post Title"
date: 2026-12-01
categories: [Artificial Intelligence]   # keep the brackets so multi-word names stay one category
tags: [python, llm]
description: One-sentence summary used for SEO and previews.
---

Your content here.
```

Commit to `main`; GitHub Pages rebuilds the site in a minute or two.

Categories in use: Artificial Intelligence, Machine Learning, Python Development, React and Next.js, Docker and DevOps, Software Engineering, Career Growth.

### Series posts

Add `series: <key>` to a post's front matter, where `<key>` is defined in `_data/series.yml` (title, tagline, description, hub URL, sections). Parts are ordered by `date`, so give each part a distinct time. The series hub lives in `series/<key>.md` with `layout: series`.

## Theme

A custom theme on top of Minima: `_layouts/`, `_includes/`, `assets/css/site.css` and `assets/js/site.js`. It adds light/dark mode, post cards with topic filters, series hub pages with progress navigation, an auto-built table of contents, callout styling for **Key idea / Watch out / Picture it / Try it** blockquotes, formula blocks, copy buttons on code, and client-side search (`/search/`, backed by `search.json`).

---

<div align="center">

**Built by [Mian Basam Ahmad](https://github.com/Mian-Basam)** · Software Engineer & Tech Lead

[![Blog](https://img.shields.io/badge/Blog-mian--basam.github.io-222222?style=flat-square&logo=githubpages&logoColor=white)](https://mian-basam.github.io) [![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mian-basam-ahmad-68b997147/) [![GitHub](https://img.shields.io/badge/GitHub-Mian--Basam-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/Mian-Basam)

<sub>If this project helped you, consider giving it a ⭐</sub>

</div>
