---
layout: page
title: Topics
lead: Every article, grouped by topic.
permalink: /categories/
---

<div class="topic-jump">
{%- assign sorted = site.categories | sort -%}
{%- for category in sorted -%}
  <a class="chip" href="#{{ category[0] | slugify }}">{{ category[0] }} <span class="chip-count">{{ category[1].size }}</span></a>
{%- endfor -%}
</div>

{% for category in sorted %}
<section class="topic-section" id="{{ category[0] | slugify }}">
  <h2 class="section-title"><span class="dot dot-{{ category[0] | slugify }}"></span>{{ category[0] }}</h2>
  <ul class="topic-list">
    {%- assign items = category[1] | sort: "date" -%}
    {%- if category[1].first.series == nil -%}{%- assign items = category[1] -%}{%- endif -%}
    {%- for post in items -%}
    <li>
      <a href="{{ post.url | relative_url }}">{{ post.title }}</a>
      <span class="topic-date">{{ post.date | date: "%b %-d, %Y" }}</span>
    </li>
    {%- endfor -%}
  </ul>
</section>
{% endfor %}
