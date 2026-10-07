// Step 6b: playback sync for the replay page. app.py inlines this file into the page head, after window.FT.
//
// While the audio plays, the word being spoken is highlighted, every chart's cursor (shapes[0]) sits at that word's
// start, and the Now line shows the word's time. It all runs in the browser, so playback sends nothing to the server.
// User decisions (2026-10-06): a requestAnimationFrame loop while playing that acts only when the word changes, with
// timeupdate and seeked as a backstop (rAF stops in hidden tabs, and a paused seek has no frames); the live time goes
// in the Now line; the transcript follows the word in the two-column layout until the reader scrolls it, and a "Back to
// the current word" button, a play or any seek turns following back on; when the cursor runs past a chart's right edge
// during playback the chart turns the page (same width, cursor 10% in, price axis refitted); data-t has 3 decimals so
// the cursor's UTC equals the word's UTC to the ms.
//
// The pure helpers at the top are exported for tests/test_sync_js.py (run under node); the rest needs a page, which
// tests/sync_page.js fakes for the same tests.
(function () {
  'use strict';

  // The last index k with ts[k] <= t (ts ascending), or -1 before the first word. `hint` is the current index: during
  // playback the answer is almost always it or the next one, so most frames skip the binary search.
  function wordAt(ts, t, hint) {
    const n = ts.length;
    if (hint >= -1 && hint < n) {
      for (let k = hint; k <= hint + 1 && k < n; k++) {
        if ((k < 0 || ts[k] <= t) && (k + 1 >= n || t < ts[k + 1])) return k;
      }
    }
    let lo = 0, hi = n - 1, k = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] <= t) { k = mid; lo = mid + 1; } else hi = mid - 1;
    }
    return k;
  }

  const pad2 = (v) => String(v).padStart(2, '0');

  // A Plotly x value: New York wall clock as a naive "YYYY-MM-DDTHH:MM:SS.mmm" string, as app.xts writes them.
  // wallMs is UTC ms plus FT.et_offset_ms.
  function isoWall(wallMs) {
    return new Date(wallMs).toISOString().slice(0, 23);
  }

  // HH:MM:SS.mmm, as app.utc_clock prints it (the ms are exact: utcMs is an integer).
  function utcClock(utcMs) {
    return new Date(utcMs).toISOString().slice(11, 23);
  }

  // "2:40:05 PM", as app.et prints it (seconds truncated).
  function etClock(wallMs) {
    const d = new Date(wallMs), h = d.getUTCHours();
    return `${h % 12 || 12}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())} ${h < 12 ? 'AM' : 'PM'}`;
  }

  // A date-axis value back to wall-clock ms. Plotly rewrites ranges as "YYYY-MM-DD HH:MM:SS.ssss" and trims trailing
  // zeros, so parse by hand rather than trust Date.parse with a space or a 4-digit fraction.
  function parseWall(s) {
    const m = /^(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d)(?::(\d\d)(?::(\d\d)(\.\d+)?)?)?)?$/.exec(String(s).trim());
    if (!m) return NaN;
    const frac = m[7] ? Math.round(parseFloat(m[7]) * 1000) : 0;
    return Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] || 0), +(m[5] || 0), +(m[6] || 0)) + frac;
  }

  // The first index i with xs[i] > x (xs ascending; same-format ISO strings sort by time).
  function upperBound(xs, x) {
    let lo = 0, hi = xs.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= x) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  // The y range that shows every bid and ask over [x0, x1], padded like app.patch: the quote standing at x0 plus every
  // change up to x1 (the step lines keep only changes, so their extremes are the quotes' extremes).
  function yRange(ask, bid, x0, x1, padY, minSpan) {
    let lo = Infinity, hi = -Infinity;
    for (const [tr, isAsk] of [[ask, true], [bid, false]]) {
      const i0 = Math.max(upperBound(tr.x, x0) - 1, 0), i1 = upperBound(tr.x, x1);
      for (let i = i0; i < i1; i++) {
        if (isAsk) hi = Math.max(hi, tr.y[i]); else lo = Math.min(lo, tr.y[i]);
      }
    }
    if (!isFinite(lo) || !isFinite(hi)) return null;
    let y0 = lo - padY, y1 = hi + padY;
    if (y1 - y0 < minSpan) {
      const mid = (y0 + y1) / 2;
      y0 = mid - minSpan / 2;
      y1 = mid + minSpan / 2;
    }
    return [Math.round(y0 * 1e4) / 1e4, Math.round(y1 * 1e4) / 1e4];
  }

  // Turn the page: when playback carries the cursor from inside the x range [r0, r1] past its right edge, the new range
  // (same width, cursor 10% in); otherwise null. A seek or a click never turns it (the click's own zoom comes from
  // Python a moment later), and a cursor that was already off-screen (the reader zoomed elsewhere) is left alone.
  function turnPage(r0, r1, prev, cur, natural) {
    if (!natural || prev === null || !(r1 > r0) || prev > r1 || cur <= r1) return null;
    const w = r1 - r0, lead = w / 10;
    return [cur - lead, cur - lead + w];
  }

  // Playback rather than a seek: the audio clock moved forward by at most NATURAL_MS since the previous tick, with no
  // seek under way. It looks at the audio clock, not at the gap between two words' starts: a 3 s pause between words is
  // still playback, and judging by the gap left the cursor off the chart for good (review finding, 2026-10-06).
  const NATURAL_MS = 2000;  // a throttled hidden tab still ticks about once a second
  function isPlayback(prevT, t, seeking) {
    return !seeking && prevT !== null && t >= prevT && (t - prevT) * 1000 <= NATURAL_MS;
  }

  // The highlight looks this far ahead of currentTime. data-t can sit up to 1 ms after a word's own start (an anchor
  // with a sub-ms part), and a seek can land a few microseconds short; without it, a click on an answer could light up
  // the word before its first one. 2 ms early can't be heard.
  const EARLY_S = 0.002;

  const helpers = { wordAt, isoWall, utcClock, etClock, parseWall, upperBound, yRange, turnPage, isPlayback, EARLY_S };
  if (typeof module === 'object' && module.exports) module.exports = helpers;
  if (typeof window === 'undefined' || !window.FT) return;

  // ------------------------------------------------------------------ the page

  const FT = window.FT;
  const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
  let audio, spans, ts, ms, labels, col, nowEl, pill, narrow;
  let cur = -1, raf = 0, jumping = false, following = true, scrolling = null, lastT = null, lastDown = null;
  let quietUntil = 0;  // until then, scrolls of the column are the page's own (a chip click's scrollIntoView, a resize)
  const drawn = {};  // per chart: the word index its cursor shows, and that word's wall ms (null: hidden)

  function graph(sym) {  // the Plotly div, once plotly.js (loaded asynchronously) has drawn it
    const el = getElement(FT.plots[sym]);
    return el && el.Plotly && el.$el && el.$el._fullLayout ? el : null;
  }

  function draw(sym, natural) {
    const el = graph(sym);
    if (!el) return;
    const gd = el.$el, prev = drawn[sym];
    if (cur < 0) {
      el.Plotly.relayout(gd, { 'shapes[0].visible': false });
      drawn[sym] = { k: cur, wall: null };
      return;
    }
    const wall = FT.air_t0_ms + ms[cur] + FT.et_offset_ms, x = isoWall(wall);
    const p = { 'shapes[0].x0': x, 'shapes[0].x1': x, 'shapes[0].visible': true };
    const range = gd.layout.xaxis.range || [];
    const page = turnPage(parseWall(range[0]), parseWall(range[1]), prev ? prev.wall : null, wall,
                          natural && prev && prev.k >= 0 && prev.k < cur);
    if (page) {
      p['xaxis.range'] = page.map(isoWall);
      const y = yRange(gd.data[FT.band[0]], gd.data[FT.band[1]], p['xaxis.range'][0], p['xaxis.range'][1],
                       FT.y_pad, FT.y_min);
      if (y) p['yaxis.range'] = y;
    }
    el.Plotly.relayout(gd, p);
    drawn[sym] = { k: cur, wall };
  }

  function say() {
    if (cur < 0) {
      nowEl.textContent = 'Now: —';
      return;
    }
    const utc = FT.air_t0_ms + ms[cur], label = labels[cur] ? `${labels[cur]} · ` : '';
    nowEl.textContent = `Now: ${label}${etClock(utc + FT.et_offset_ms)} ET ${FT.u_text} · ${utcClock(utc)} UTC`;
  }

  function setPill() {  // shown while the reader has stopped following; its arrow points to where the word is
    pill.hidden = following || audio.paused || narrow.matches;
    if (pill.hidden || cur < 0) return;
    const above = spans[cur].getBoundingClientRect().bottom < col.getBoundingClientRect().top + col.clientTop;
    const label = `${above ? '↑' : '↓'} Back to the current word`;
    if (pill.textContent !== label) pill.textContent = label;
  }

  // Keep the word in view in the two-column layout. After a seek to a turn's first word, align that turn (its card)
  // with the top, as a chip click's own scrollIntoView does, so the two don't fight; otherwise put the word a third of
  // the way down. One smooth scroll at a time: a new one every word restarts it, and it never lands (seen live,
  // 2026-10-06). On a phone the transcript sits above the charts, so it never scrolls there.
  function follow(force) {
    if (!following || narrow.matches || cur < 0) return;
    const w = spans[cur], cr = col.getBoundingClientRect(), wr = w.getBoundingClientRect();
    const top = cr.top + col.clientTop, bottom = top + col.clientHeight;
    if (!force && wr.top >= top + 8 && wr.bottom <= bottom - 56) return;  // in view, clear of the button
    const flying = scrolling && performance.now() < scrolling.until && Math.abs(col.scrollTop - scrolling.target) > 2;
    if (!force && !jumping && flying) return;  // let the scroll in flight land first
    const box = w.closest('[data-now]');
    let target = col.scrollTop + wr.top - top - col.clientHeight / 3;
    if (jumping && box && box.querySelector('.w[data-t]') === w) {
      target = col.scrollTop + (w.closest('.answer') || box).getBoundingClientRect().top - top;
    }
    target = Math.round(Math.max(0, Math.min(target, col.scrollHeight - col.clientHeight)));
    if (flying && Math.abs(target - scrolling.target) <= 2) return;  // already on its way there
    scrolling = { target, until: performance.now() + 2000 };  // a smooth scroll lands well within 2 s
    col.scrollTo({ top: target, behavior: 'smooth' });
  }

  function pageScrolling() {  // a scroll of the column the page itself is making, not the reader
    const now = performance.now();
    if (now < quietUntil) return true;
    // our own scroll: under way, or landing on its target (should a smooth scroll ever outlast its 2 s)
    return scrolling !== null && (now < scrolling.until || Math.abs(col.scrollTop - scrolling.target) <= 2);
  }

  function update() {
    const t = audio.currentTime, k = wordAt(ts, t + EARLY_S, cur);
    const step = !jumping && isPlayback(lastT, t, audio.seeking);  // audio.seeking: set before 'seeking' fires
    lastT = t;
    const stale = Object.keys(FT.plots).some((s) => !drawn[s] || drawn[s].k !== k);
    if (k === cur && !stale) return;
    const natural = step && k > cur;
    if (k !== cur) {
      if (cur >= 0) spans[cur].classList.remove('now');
      if (k >= 0) spans[k].classList.add('now');
      cur = k;
      say();
      follow(false);
      if (!pill.hidden) setPill();
    }
    for (const sym of Object.keys(FT.plots)) {
      if (!drawn[sym] || drawn[sym].k !== cur) draw(sym, natural);
    }
  }

  function loop() {
    raf = 0;
    if (audio.paused) return;
    update();
    raf = requestAnimationFrame(loop);
  }

  function userScrolled() {
    if (!following || narrow.matches) return;  // the stacked layout never follows, so there is nothing to stop
    following = false;
    scrolling = null;  // the reader took over: a scroll of ours still marked in flight must not block the button
    setPill();
  }

  // A scroll key scrolls what holds the focus (Chromium starts there and climbs), so it moves the transcript only when
  // the focus is inside it, for instance on a "Play answer" button just clicked (Quasar leaves focus on it). With the
  // focus on the body, the last place pressed stands in. Space and Enter press a button instead; form fields keep their
  // keys (review findings, 2026-10-06: judging by the key's target missed the common case and caught the charts' keys).
  function keyScrolls(e) {
    if (!SCROLL_KEYS.has(e.key) || e.altKey || e.ctrlKey || e.metaKey) return false;
    const t = e.target === document.body || e.target === document.documentElement ? lastDown : e.target;
    if (!t || !col.contains(t)) return false;
    if (t.closest('input, textarea, select, audio, [contenteditable]')) return false;
    return !(e.key === ' ' && t.closest('button, summary, a'));
  }

  function start() {
    audio = getHtmlElement(FT.audio);
    spans = Array.from(document.querySelectorAll('.w[data-t]'));
    nowEl = document.querySelector(`#c${FT.now} .ft-now`);
    pill = document.querySelector('.ft-follow');
    if (!audio || !spans.length || !nowEl || !pill) return false;
    ts = spans.map((s) => parseFloat(s.dataset.t));
    ms = ts.map((t) => Math.round(t * 1000));  // data-t has 3 decimals, so this is the exact ms
    // a word outside any turn gets no label rather than stopping the whole sync (app.py puts every word in one)
    labels = spans.map((s) => { const box = s.closest('[data-now]'); return box ? box.dataset.now : ''; });
    col = spans[0].closest('.ft-col');
    narrow = window.matchMedia(FT.narrow);

    audio.addEventListener('play', () => {
      following = true;
      setPill();
      if (!raf) raf = requestAnimationFrame(loop);
    });
    audio.addEventListener('pause', () => { update(); setPill(); });
    audio.addEventListener('seeking', () => {
      jumping = true;  // no step counts as playback until 'seeked' (lastT then restarts from the new time)
      following = true;
      quietUntil = performance.now() + 2500;  // a chip click's scrollIntoView comes from Python up to ~0.8 s later
      setPill();
    });
    audio.addEventListener('seeked', () => {
      update();
      jumping = false;
    });
    audio.addEventListener('timeupdate', update);  // the backstop: still fires in a hidden tab, about 4 times a second
    col.addEventListener('wheel', userScrolled, { passive: true });
    col.addEventListener('touchmove', userScrolled, { passive: true });
    // a press on the column's scrollbar (clientWidth leaves the scrollbar out); not one on its padding or between turns
    col.addEventListener('pointerdown', (e) => { if (e.target === col && e.offsetX >= col.clientWidth) userScrolled(); });
    // Any other scroll of the column is the reader's, however they made it (Tab to a button further down, find in page,
    // middle-click autoscroll): the inputs above catch the usual ones at once, even while a scroll of ours is under way;
    // this catches the rest (code review, 2026-10-06).
    col.addEventListener('scroll', () => {
      if (!pageScrolling()) userScrolled();
      if (!pill.hidden) setPill();
    }, { passive: true });
    window.addEventListener('resize', () => { quietUntil = performance.now() + 1000; });  // the column may reflow
    document.addEventListener('pointerdown', (e) => { lastDown = e.target; }, true);
    document.addEventListener('keydown', (e) => { if (keyScrolls(e)) userScrolled(); });
    pill.addEventListener('click', () => {
      following = true;
      setPill();
      follow(true);
    });
    narrow.addEventListener('change', setPill);
    update();
    return true;
  }

  function init(tries) {  // NiceGUI mounts the page's elements after this script runs
    if (!start()) {
      if (tries > 0) setTimeout(() => init(tries - 1), 100);
      return;
    }
    let left = 120;  // plotly.js loads asynchronously: once each chart exists, set its cursor even while paused
    const wait = setInterval(() => {
      if (Object.keys(FT.plots).every((s) => drawn[s]) || --left < 0) clearInterval(wait);
      else update();
    }, 250);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => init(300));
  else init(300);
  window.FT_sync = { early_s: EARLY_S, state: () => ({ cur, following, jumping, drawn: JSON.parse(JSON.stringify(drawn)) }) };
})();
