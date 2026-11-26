---
layout: page
title: Categories
permalink: /categories/
---

{% assign sorted = site.categories | sort %}
{% for category in sorted %}
<h2 id="{{ category[0] | slugify }}">{{ category[0] }}</h2>
<ul>
  {% for post in category[1] %}
  <li><a href="{{ post.url | relative_url }}">{{ post.title }}</a> <small>· {{ post.date | date: "%b %-d, %Y" }}</small></li>
  {% endfor %}
</ul>
{% endfor %}
