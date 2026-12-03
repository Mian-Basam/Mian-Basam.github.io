(function () {
  'use strict';
  var root = document.documentElement;

  /* ---------- Theme toggle ---------- */
  function currentTheme() {
    var t = root.getAttribute('data-theme');
    if (t) return t;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  document.querySelectorAll('.theme-toggle').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var next = currentTheme() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('theme', next); } catch (e) {}
    });
  });

  /* ---------- Mobile menu ---------- */
  var menuBtn = document.querySelector('.menu-toggle');
  var nav = document.querySelector('.site-nav');
  if (menuBtn && nav) {
    menuBtn.addEventListener('click', function () {
      var open = nav.classList.toggle('is-open');
      menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

  /* ---------- Home: topic filter ---------- */
  var grid = document.getElementById('post-grid');
  if (grid) {
    var chips = document.querySelectorAll('.chips .chip');
    var empty = document.querySelector('.empty-note');
    chips.forEach(function (chip) {
      chip.addEventListener('click', function () {
        var f = chip.getAttribute('data-filter');
        chips.forEach(function (c) { c.classList.toggle('is-active', c === chip); });
        var shown = 0;
        grid.querySelectorAll('.card').forEach(function (card) {
          var match = f === 'all' || card.getAttribute('data-category') === f;
          card.classList.toggle('is-hidden', !match);
          if (match) shown++;
        });
        if (empty) empty.hidden = shown > 0;
      });
    });
  }

  var content = document.querySelector('.post .post-content');
  if (content) enhancePost(content);

  function slug(text) {
    return text.toLowerCase().replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-');
  }

  function enhancePost(content) {
    /* Hide the hand-written series list at the end of series posts (the layout shows its own). */
    if (document.querySelector('.post.in-series')) {
      content.querySelectorAll('p').forEach(function (p) {
        if (/^Series:\s/.test(p.textContent.trim()) && p.querySelector('strong')) {
          var hr = p.previousElementSibling;
          var list = p.nextElementSibling;
          var nav = list && list.nextElementSibling;
          if (hr && hr.tagName === 'HR') hr.remove();
          if (list && list.tagName === 'OL') list.remove();
          if (nav && nav.tagName === 'P' && /(Previous|Next): Part/.test(nav.textContent)) nav.remove();
          p.remove();
        }
      });
    }

    /* Figures: an image followed by an italic caption becomes <figure> + <figcaption> */
    content.querySelectorAll('p > img').forEach(function (img) {
      var p = img.parentElement;
      var em = p.querySelector('em');
      var next = p.nextElementSibling;
      if (!em && next && next.tagName === 'P' && next.children.length === 1 && next.firstElementChild.tagName === 'EM' &&
          next.textContent.trim() === next.firstElementChild.textContent.trim()) { em = next.firstElementChild; }
      var fig = document.createElement('figure');
      fig.className = 'post-figure';
      p.parentNode.insertBefore(fig, p);
      fig.appendChild(img);
      if (em) {
        var cap = document.createElement('figcaption');
        cap.innerHTML = em.innerHTML;
        fig.appendChild(cap);
        var host = em.parentElement;
        em.remove();
        if (host && host !== p && !host.textContent.trim()) host.remove();
      }
      if (!p.textContent.trim() && !p.querySelector('img')) p.remove();
    });

    /* Callouts and formula blocks */
    var kinds = [
      [/^key idea/i, 'callout-key'],
      [/^watch out/i, 'callout-warn'],
      [/^picture it/i, 'callout-pic'],
      [/^try it/i, 'callout-try'],
      [/^exercise/i, 'callout-try'],
      [/^before you start/i, 'callout-pre'],
      [/^new words?\b/i, 'callout-term'],
      [/^in plain english/i, 'callout-plain'],
      [/^example/i, 'callout-ex'],
      [/^recap/i, 'callout-recap'],
      [/^quick check/i, 'callout-try']
    ];
    content.querySelectorAll('blockquote').forEach(function (bq) {
      var first = bq.querySelector('p');
      var strong = first && first.firstElementChild && first.firstElementChild.tagName === 'STRONG' &&
        first.textContent.trim().indexOf(first.firstElementChild.textContent.trim()) === 0 ? first.firstElementChild : null;
      var text = bq.textContent.trim();
      if (/^📦/.test(text)) { bq.classList.add('callout', 'callout-src'); return; }
      if (strong) {
        for (var i = 0; i < kinds.length; i++) {
          if (kinds[i][0].test(strong.textContent.trim())) { bq.classList.add('callout', kinds[i][1]); return; }
        }
      }
      var looksMath = /[=∝≈Σ∏Π×·|]|argmax|ln |log /.test(text);
      if (looksMath && text.length < 220 && !bq.querySelector('ul,ol,pre,table')) bq.classList.add('formula');
    });

    /* Wrap tables for horizontal scroll */
    content.querySelectorAll('table').forEach(function (t) {
      if (t.parentElement.classList.contains('table-wrap')) return;
      var w = document.createElement('div');
      w.className = 'table-wrap';
      t.parentNode.insertBefore(w, t);
      w.appendChild(t);
    });

    /* Code blocks: language label + copy button */
    content.querySelectorAll('div.highlighter-rouge').forEach(function (block) {
      var pre = block.querySelector('pre');
      if (!pre) return;
      var m = block.className.match(/language-(\w+)/);
      if (m && m[1] !== 'plaintext') {
        var lang = document.createElement('span');
        lang.className = 'code-lang';
        lang.textContent = m[1] === 'text' ? 'output' : m[1];
        block.appendChild(lang);
      }
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy-btn';
      btn.textContent = 'Copy';
      btn.addEventListener('click', function () {
        var code = pre.innerText.replace(/\n$/, '');
        var done = function () {
          btn.textContent = 'Copied';
          btn.classList.add('is-done');
          setTimeout(function () { btn.textContent = 'Copy'; btn.classList.remove('is-done'); }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(code).then(done, function () {});
        } else {
          var ta = document.createElement('textarea');
          ta.value = code; document.body.appendChild(ta); ta.select();
          try { document.execCommand('copy'); done(); } catch (e) {}
          ta.remove();
        }
      });
      block.appendChild(btn);
    });

    /* Headings: ids, anchors, table of contents */
    var heads = content.querySelectorAll('h2, h3');
    var toc = document.querySelector('.toc');
    var list = toc && toc.querySelector('.toc-list');
    var links = [];
    heads.forEach(function (h) {
      if (!h.id) h.id = slug(h.textContent);
      var a = document.createElement('a');
      a.className = 'anchor'; a.href = '#' + h.id; a.setAttribute('aria-label', 'Link to this section'); a.textContent = '#';
      h.appendChild(a);
      if (list) {
        var li = document.createElement('li');
        li.className = 'toc-' + h.tagName.toLowerCase();
        var link = document.createElement('a');
        link.href = '#' + h.id;
        link.textContent = h.textContent.replace(/#$/, '').trim();
        li.appendChild(link); list.appendChild(li);
        links.push({ el: h, link: link });
      }
    });
    if (toc && links.length >= 3) {
      toc.hidden = false;
      var onScroll = function () {
        var y = window.scrollY + 120, active = links[0];
        for (var i = 0; i < links.length; i++) { if (links[i].el.offsetTop <= y) active = links[i]; }
        links.forEach(function (l) { l.link.classList.toggle('is-active', l === active); });
      };
      window.addEventListener('scroll', onScroll, { passive: true });
      onScroll();
    }

    /* Reading progress bar */
    var bar = document.createElement('div');
    bar.className = 'read-progress';
    document.body.appendChild(bar);
    var art = document.querySelector('.post-body');
    window.addEventListener('scroll', function () {
      var r = art.getBoundingClientRect();
      var total = r.height - window.innerHeight;
      var p = total > 0 ? Math.min(1, Math.max(0, -r.top / total)) : 1;
      bar.style.width = (p * 100) + '%';
    }, { passive: true });
  }

  /* ---------- Search ---------- */
  var input = document.getElementById('search-input');
  if (input) {
    var results = document.getElementById('search-results');
    var status = document.getElementById('search-status');
    var base = document.querySelector('link[rel="stylesheet"][href*="site.css"]').getAttribute('href').replace(/assets\/css\/site\.css.*$/, '');
    var index = null;
    var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
    var highlight = function (s, terms) {
      var out = esc(s);
      terms.forEach(function (t) {
        if (t.length < 2) return;
        out = out.replace(new RegExp('(' + t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>');
      });
      return out;
    };
    var run = function () {
      var q = input.value.trim().toLowerCase();
      if (!index) return;
      if (!q) { results.innerHTML = ''; status.textContent = index.length + ' articles. Start typing to search.'; return; }
      var terms = q.split(/\s+/);
      var hits = index.map(function (p) {
        var title = p.title.toLowerCase(), body = (p.description + ' ' + p.body + ' ' + (p.tags || []).join(' ') + ' ' + p.category).toLowerCase();
        var score = 0;
        for (var i = 0; i < terms.length; i++) {
          var t = terms[i];
          var inT = title.indexOf(t) > -1, inB = body.indexOf(t) > -1;
          if (!inT && !inB) return null;
          score += (inT ? 10 : 0) + (inB ? 1 : 0);
        }
        return { p: p, score: score };
      }).filter(Boolean).sort(function (a, b) { return b.score - a.score; });
      status.textContent = hits.length + (hits.length === 1 ? ' result' : ' results');
      results.innerHTML = hits.map(function (h) {
        return '<article class="search-hit"><span class="pill">' + esc(h.p.category || '') + '</span>' +
          '<h3><a href="' + esc(h.p.url) + '">' + highlight(h.p.title, terms) + '</a></h3>' +
          '<p>' + highlight(h.p.description || '', terms) + '</p></article>';
      }).join('');
    };
    fetch(base + 'search.json').then(function (r) { return r.json(); }).then(function (data) {
      index = data;
      var params = new URLSearchParams(location.search);
      if (params.get('q')) input.value = params.get('q');
      run();
    }).catch(function () { status.textContent = 'Search is unavailable right now.'; });
    input.addEventListener('input', run);
    input.focus();
  }
})();
