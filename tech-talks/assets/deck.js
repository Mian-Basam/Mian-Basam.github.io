(() => {
  const $ = id => document.getElementById(id);
  const body = document.body, deck = $('deck'), root = document.documentElement;
  const slides = [...document.querySelectorAll('.slide')];
  const sections = [...document.querySelectorAll('[data-go]')];
  let cur = 0, mode = 'show', ready = false;

  function fit() {
    let w, h = Infinity;
    if (mode === 'grid') w = slides[0].clientWidth;
    else { w = deck.clientWidth; h = deck.clientHeight; }
    root.style.setProperty('--s', Math.min(w / 1280, h / 720));
  }

  function paint() {
    slides.forEach((s, i) => s.classList.toggle('on', i === cur));
    body.style.backgroundColor = mode === 'show' ? slides[cur].dataset.bg : '';
    $('count').textContent = `${cur + 1} / ${slides.length}`;
    $('prev').disabled = cur === 0;
    $('next').disabled = cur === slides.length - 1 && !slides[cur].querySelector('.step:not(.seen)');
    sections.forEach(b => {
      const a = +b.dataset.go, z = +b.dataset.end, n = cur + 1, now = n >= a && n <= z;
      b.classList.toggle('now', now);
      now ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current');
      b.style.setProperty('--p', Math.max(0, Math.min(1, (n - a + 1) / (z - a + 1))) * 100 + '%');
    });
    history.replaceState(null, '', '#' + (cur + 1));
  }

  // Click builds: elements with data-step stay hidden until their turn
  const steps = s => [...s.querySelectorAll('.step')];
  const reveal = (s, all) => steps(s).forEach(e => e.classList.toggle('seen', all));
  function next() {
    const left = mode === 'show' ? steps(slides[cur]).filter(e => !e.classList.contains('seen')) : [];
    if (left.length) {
      const n = Math.min(...left.map(e => +e.dataset.step));
      left.forEach(e => +e.dataset.step === n && e.classList.add('seen'));
      paint();
    } else if (cur < slides.length - 1) { reveal(slides[cur + 1], false); go(cur + 1); }
  }
  function prev() {
    const seen = mode === 'show' ? steps(slides[cur]).filter(e => e.classList.contains('seen')) : [];
    if (seen.length) {
      const n = Math.max(...seen.map(e => +e.dataset.step));
      seen.forEach(e => +e.dataset.step === n && e.classList.remove('seen'));
      paint();
    } else if (cur > 0) { reveal(slides[cur - 1], true); go(cur - 1); }
  }

  function go(i, scroll = true) {
    cur = Math.max(0, Math.min(slides.length - 1, i));
    paint();
    if (scroll && mode !== 'show') slides[cur].scrollIntoView({ block: mode === 'text' ? 'start' : 'nearest' });
  }

  function setMode(m) {
    mode = m;
    body.classList.toggle('grid', m === 'grid');
    body.classList.toggle('text', m === 'text');
    body.classList.toggle('play', m === 'show');
    body.classList.toggle('show', m === 'show');
    $('grid').setAttribute('aria-pressed', m === 'grid');
    $('text').setAttribute('aria-pressed', m === 'text');
    fit();
    go(cur);
  }
  const toggle = m => setMode(mode === m ? 'show' : m);
  const full = () => document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.();

  $('prev').onclick = prev;
  $('next').onclick = next;
  $('grid').onclick = () => toggle('grid');
  $('text').onclick = () => toggle('text');
  $('full').onclick = full;
  $('pdf').onclick = () => print();
  if (!root.requestFullscreen) $('full').hidden = true, $('full').style.display = 'none';
  sections.forEach(b => b.onclick = () => go(b.dataset.go - 1));
  slides.forEach((s, i) => s.addEventListener('click', () => { if (mode === 'grid') { cur = i; setMode('show'); } }));

  addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key, onControl = e.target.closest?.('button,a');
    if (e.target.closest?.('input')) return;   // sliders keep their own arrow keys
    if (k === 'o' || k === 'O') toggle('grid');
    else if (k === 'r' || k === 'R') toggle('text');
    else if (k === 'f' || k === 'F') full();
    else if (k === 'Escape' && mode !== 'show') setMode('show');
    else if (k === 'Enter' && mode === 'grid' && !onControl) setMode('show');
    else if (mode === 'text') return;
    else if (k === 'ArrowRight' || k === 'PageDown' || (k === ' ' && !e.shiftKey && !onControl)) next();
    else if (k === 'ArrowLeft' || k === 'PageUp' || (k === ' ' && e.shiftKey && !onControl)) prev();
    else if (k === 'Home') go(0);
    else if (k === 'End') go(slides.length - 1);
    else return;
    e.preventDefault();
  });

  let x0, y0;
  deck.addEventListener('touchstart', e => { x0 = e.touches.length === 1 ? e.touches[0].clientX : null; y0 = e.touches[0].clientY; }, { passive: true });
  deck.addEventListener('touchend', e => {
    if (mode !== 'show' || x0 == null || e.target.closest?.('input')) return;
    const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
    if (Math.abs(dx) > 45 && Math.abs(dx) > 1.5 * Math.abs(dy)) dx < 0 ? next() : prev();
  });

  // Keep the counter in step while scrolling the reading view
  deck.addEventListener('scroll', () => {
    if (mode !== 'text' || !ready) return;
    let i = slides.findIndex(s => s.getBoundingClientRect().bottom > 80);
    if (deck.scrollTop + deck.clientHeight >= deck.scrollHeight - 2) i = slides.length - 1;
    if (i >= 0 && i !== cur) go(i, false);
  }, { passive: true });

  // Quizzes: pick an answer to see which one is right, and why
  document.querySelectorAll('.quiz').forEach(q => q.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b || q.classList.contains('done')) return;
    b.classList.add('pick');
    q.classList.add('done');
  }));
  // Moving dots inside diagrams stay still for people who ask for less motion
  if (matchMedia('(prefers-reduced-motion:reduce)').matches) document.querySelectorAll('svg').forEach(v => v.pauseAnimations?.());

  addEventListener('resize', fit);
  addEventListener('hashchange', () => { const n = parseInt(location.hash.slice(1), 10); if (n) go(n - 1); });
  cur = Math.max(0, Math.min(slides.length - 1, (parseInt(location.hash.slice(1), 10) || 1) - 1));
  // Phones held upright start in the reading view, where text is a comfortable size
  setMode(matchMedia('(max-width:600px) and (orientation:portrait)').matches ? 'text' : 'show');
  // Line the reading view up again once the fonts have settled the layout
  document.fonts.ready.then(() => { go(cur); requestAnimationFrame(() => { ready = true; }); });
})();
