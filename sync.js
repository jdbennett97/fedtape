// Playback sync for the replay page (Step 6b): the word highlight, the Now line and the transcript's following. app.py
// inlines this file into the page head, after window.FT and before onechart.js.
//
// While the audio plays, the word being spoken is highlighted and the Now line shows its time. It all runs in the
// browser, so playback sends nothing to the server. User decisions (2026-10-06): a requestAnimationFrame loop while
// playing that acts only when the word changes, with timeupdate and seeked as a backstop (rAF stops in hidden tabs, and
// a paused seek has no frames); the live time goes in the Now line; the transcript follows the word in the two-column
// layout until the reader scrolls it, and a "Back to the current word" button, a play or any seek turns following back
// on; data-t has 3 decimals so a word's time here equals its UTC to the ms.
//
// The charts are onechart.js's. It hears of the word through the hook (Step 9): each time the highlighted word changes,
// and only then, this file sends one 'fedtape:word' event to the document, after the highlight and the Now line have
// moved. Its detail is { wall, label }, the word's time as New York wall-clock ms (what the chart's axis is in) and what
// its turn is called ('' for none), or null when no word is highlighted any more (before the first one). A listener that
// starts later asks FT_sync.word() for the same thing once. An event rather than a list of callbacks because the document
// is there whichever of the two scripts runs first, and because an error in a listener is reported by the browser and
// stays there: thrown into update() it would end the playback loop, and the highlight with it.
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

  // HH:MM:SS.mmm (the ms are exact: utcMs is an integer).
  function utcClock(utcMs) {
    return new Date(utcMs).toISOString().slice(11, 23);
  }

  // "2:40:05 PM", as app.et prints it (seconds truncated).
  function etClock(wallMs) {
    const d = new Date(wallMs), h = d.getUTCHours();
    return `${h % 12 || 12}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())} ${h < 12 ? 'AM' : 'PM'}`;
  }

  // The highlight looks this far ahead of currentTime. data-t can sit up to 1 ms after a word's own start (an anchor
  // with a sub-ms part), and a seek can land a few microseconds short; without it, a click on an answer could light up
  // the word before its first one. 2 ms early can't be heard.
  const EARLY_S = 0.002;

  const helpers = { wordAt, utcClock, etClock };
  if (typeof module === 'object' && module.exports) module.exports = helpers;
  if (typeof window === 'undefined' || !window.FT) return;

  // ------------------------------------------------------------------ the page

  const FT = window.FT;
  const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
  let audio, spans, ts, ms, labels, col, nowEl, pill, narrow;
  let cur = -1, raf = 0, jumping = false, following = true, scrolling = null, lastDown = null;
  let quietUntil = 0;  // until then, scrolls of the column are the page's own (a seek's, a resize's)

  function say() {
    if (cur < 0) {
      nowEl.textContent = 'Now: —';
      return;
    }
    const utc = FT.air_t0_ms + ms[cur], label = labels[cur] ? `${labels[cur]} · ` : '';
    nowEl.textContent = `Now: ${label}${etClock(utc + FT.et_offset_ms)} ET ${FT.u_text} · ${utcClock(utc)} UTC`;
  }

  function word() {  // the highlighted word as the hook's listeners get it
    return cur < 0 ? null : { wall: FT.air_t0_ms + ms[cur] + FT.et_offset_ms, label: labels[cur] };
  }

  function setPill() {  // shown while the reader has stopped following; its arrow points to where the word is
    pill.hidden = following || audio.paused || narrow.matches;
    if (pill.hidden || cur < 0) return;
    const above = spans[cur].getBoundingClientRect().bottom < col.getBoundingClientRect().top + col.clientTop;
    const label = `${above ? '↑' : '↓'} Back to the current word`;
    if (pill.textContent !== label) pill.textContent = label;
  }

  // Keep the word in view in the two-column layout. After a seek to a turn's first word, align that turn (its card)
  // with the top; otherwise put the word a third of the way down. One smooth scroll at a time: a new one every word
  // restarts it, and it never lands (seen live, 2026-10-06). On a phone the whole page is one column, so it never
  // scrolls there.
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
    const k = wordAt(ts, audio.currentTime + EARLY_S, cur);
    if (k === cur) return;
    if (cur >= 0) spans[cur].classList.remove('now');
    if (k >= 0) spans[k].classList.add('now');
    cur = k;
    say();
    follow(false);
    if (!pill.hidden) setPill();
    document.dispatchEvent(new CustomEvent('fedtape:word', { detail: word() }));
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
  // the focus is inside it, for instance on an answer's play button just clicked. With the focus on the body, the last
  // place pressed stands in. Space and Enter press a button instead; form fields keep their keys (review findings,
  // 2026-10-06: judging by the key's target missed the common case and caught the keys of the chart's column).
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
      jumping = true;  // until 'seeked': a seek to a turn's first word aligns that turn with the top (follow)
      following = true;
      quietUntil = performance.now() + 2500;  // the scroll this seek causes is the page's, not the reader's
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
    if (!start() && tries > 0) setTimeout(() => init(tries - 1), 100);
  }
  window.FT_sync = { early_s: EARLY_S, word, state: () => ({ cur, following, jumping }) };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => init(300));
  else init(300);
})();
