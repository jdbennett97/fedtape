// A fake page for sync.js's browser half, run under node by tests/test_sync_js.py: just enough DOM, audio element
// and requestAnimationFrame for sync.js to start and run. Each scenario loads sync.js afresh into a new page and
// reports what happened; the Python side decides what should have. (Adapted from the Step 6b review's mutation tester:
// without it, no test ran this half of sync.js, and 13 one-line breakages of it went unnoticed.)
// argv[2] = sync.js; stdin = {ft, words: [{t, label}], far}.
'use strict';
const fs = require('fs');
const SYNC = process.argv[2];
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const LINE = 20, COL_TOP = 100, COL_H = 200, COL_W = 300;  // every word on its own 20 px line; 10 lines in view
let clock = 0;  // performance.now(), moved on by hand (sync.js times its own scrolls and quiet windows with it)
Object.defineProperty(global, 'performance', { value: { now: () => clock }, configurable: true, writable: true });

class Node {
  constructor(tag, { cls = [], attrs = {}, dataset = {} } = {}) {
    this.tag = tag;
    this.cls = new Set(cls);
    this.attrs = attrs;
    this.dataset = dataset;
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.classList = { add: (c) => this.cls.add(c), remove: (c) => this.cls.delete(c), contains: (c) => this.cls.has(c) };
  }
  append(...kids) {
    for (const k of kids) { k.parent = this; this.children.push(k); }
    return this;
  }
  addEventListener(type, f) { (this.listeners[type] = this.listeners[type] || []).push(f); }
  fire(type, e = {}) { for (const f of this.listeners[type] || []) f(Object.assign({ target: this, key: '' }, e)); }
  matches(sel) { return sel.split(',').some((s) => matchOne(this, s.trim())); }
  closest(sel) {
    for (let n = this; n; n = n.parent) if (n.matches(sel)) return n;
    return null;
  }
  querySelector(sel) {
    for (const k of this.children) {
      if (k.matches(sel)) return k;
      const d = k.querySelector(sel);
      if (d) return d;
    }
    return null;
  }
  contains(n) {
    for (; n; n = n.parent) if (n === this) return true;
    return false;
  }
}

function matchOne(node, s) {  // tag, .class and [attr] compounds: all sync.js asks for
  const m = /^([a-z]+)?((?:\.[\w-]+)*)((?:\[[\w-]+\])*)$/.exec(s);
  if (!m) throw new Error(`fake page: unsupported selector ${s}`);
  if (m[1] && node.tag !== m[1]) return false;
  for (const c of m[2].match(/\.[\w-]+/g) || []) if (!node.cls.has(c.slice(1))) return false;
  for (const a of m[3].match(/\[[\w-]+\]/g) || []) {
    const name = a.slice(1, -1);
    const key = name.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase());
    if (name.startsWith('data-') ? node.dataset[key] === undefined : !(name in node.attrs)) return false;
  }
  return true;
}

function load({ narrow = false, orphan = false } = {}) {
  const ft = input.ft;
  const raf = [], events = [], docListeners = {}, winListeners = {};
  const html = new Node('html'), body = new Node('body'), layout = new Node('div', { cls: ['q-layout'] });
  const col = new Node('div', { cls: ['ft-col'] }), side = new Node('div', { cls: ['ft-col', 'ft1-side'] });
  html.append(body.append(layout.append(col, side)));
  Object.assign(col, {
    clientTop: 0, clientHeight: COL_H, clientWidth: COL_W, scrollTop: 0, scrollHeight: input.words.length * LINE + 400,
    scrolls: [],
    getBoundingClientRect: () => ({ top: COL_TOP, bottom: COL_TOP + COL_H }),
    scrollTo(o) { this.scrolls.push(o.top); this.scrollTop = o.top; this.fire('scroll'); },  // as a browser does
  });
  const spans = [], boxes = {};
  input.words.forEach((w, i) => {
    const span = new Node('span', { cls: ['w'], dataset: { t: w.t } });
    span.getBoundingClientRect = () => { const top = COL_TOP + i * LINE - col.scrollTop; return { top, bottom: top + 16 }; };
    spans.push(span);
    if (orphan && i === input.words.length - 1) {  // a word outside any turn (no data-now)
      col.append(span);
      return;
    }
    let box = boxes[w.label];
    if (!box) {  // a turn: answers are cards with a play button (a click leaves the focus on it)
      box = boxes[w.label] = new Node('div', { cls: ['a-body'], dataset: { now: w.label } });
      if (/^(Answer|Opening)/.test(w.label)) {
        const button = new Node('button', { cls: ['ft1-play'] });
        const card = new Node('div', { cls: ['answer'] }).append(button, box);
        card.getBoundingClientRect = () => { const r = box.getBoundingClientRect(); return { top: r.top - 30, bottom: r.bottom }; };
        col.append(card);
      } else col.append(box);
      box.getBoundingClientRect = () => box.querySelector('.w[data-t]').getBoundingClientRect();
    }
    box.append(span);
  });
  const nowEl = new Node('span', { cls: ['ft-now'] });
  nowEl.textContent = 'Now: —';
  const pill = new Node('button', { cls: ['ft-follow'] });
  Object.assign(pill, { hidden: true, textContent: '↓ Back to the current word' });
  col.append(pill);
  const media = { matches: narrow, addEventListener() {} };
  const audio = new Node('audio');
  Object.assign(audio, { currentTime: 0, paused: true, seeking: false });
  global.window = { FT: ft, matchMedia: () => media,
                    addEventListener: (t, f) => { (winListeners[t] = winListeners[t] || []).push(f); } };
  global.document = {
    readyState: 'complete', body, documentElement: html,
    addEventListener: (t, f) => { (docListeners[t] = docListeners[t] || []).push(f); },
    dispatchEvent: (e) => { for (const f of docListeners[e.type] || []) f(e); },
    querySelectorAll: (s) => (s === '.w[data-t]' ? spans : []),
    querySelector: (s) => (s === `#c${ft.now} .ft-now` ? nowEl : s === '.ft-follow' ? pill : null),
  };
  global.getHtmlElement = (id) => (id === ft.audio ? audio : null);
  global.requestAnimationFrame = (cb) => { raf.push(cb); return raf.length; };
  const lit = () => spans.map((s, i) => (s.cls.has('now') ? i : -1)).filter((i) => i >= 0);
  // a listener of the word hook, as onechart.js is: what it is sent, and what it finds on the page at that moment
  document.addEventListener('fedtape:word', (e) => {
    events.push({ detail: e.detail, word: window.FT_sync.word(), lit: lit(), now: nowEl.textContent });
  });
  delete require.cache[require.resolve(SYNC)];
  require(SYNC);

  const p = { audio, col, side, body, spans, nowEl, pill, raf, events, lit };
  p.state = () => window.FT_sync.state();
  p.seek = (t) => {  // as the media element does it: seeking is set at once, the events follow
    audio.seeking = true;
    audio.currentTime = t;
    audio.fire('seeking');
    audio.seeking = false;
    audio.fire('seeked');
  };
  p.play = () => { audio.paused = false; audio.fire('play'); };
  p.pause = () => { audio.paused = true; audio.fire('pause'); };
  p.frame = (t) => { audio.currentTime = t; raf.splice(0).forEach((cb) => cb(0)); };
  p.key = (key, target, mods = {}) => (docListeners.keydown || []).forEach((f) => f(Object.assign({ key, target }, mods)));
  p.press = (target, offsetX = 0) => {  // capture on the document first, then the column if the press is inside it
    (docListeners.pointerdown || []).forEach((f) => f({ target, offsetX }));
    if (col.contains(target)) col.fire('pointerdown', { target, offsetX });
  };
  p.scrollCol = (top) => { col.scrollTop = top; col.fire('scroll'); };  // a scroll with no input event behind it
  p.advance = (ms) => { clock += ms; };
  p.resize = () => (winListeners.resize || []).forEach((f) => f({}));
  return p;
}

const t = (k) => parseFloat(input.words[k].t);
const FAR = input.far;
const out = {};

// 1. on load (before the first word): no word, so nothing to announce, and the Now line is empty
let p = load();
out.load = { now: p.nowEl.textContent, lit: p.lit(), events: p.events.slice(), word: window.FT_sync.word() };

// 2. a paused seek to every word shows that word and announces it
out.seeks = input.words.map((w, k) => {
  p.events.length = 0;
  p.seek(t(k));
  return { lit: p.lit(), now: p.nowEl.textContent, events: p.events.slice() };
});

// 3. a seek that lands a hair short of a word still lights it (EARLY_S); 3 ms short doesn't
const first = input.words.findIndex((w) => w.label === 'Answer 1');
p = load();
p.seek(t(first) - 0.0005);
const short = p.lit();
p.seek(t(first) - 0.003);
out.slack = { first, half_ms_short: short, three_ms_short: p.lit() };

// 4. the hook: one event per change of word. Nothing inside a word, whichever event or frame looks; one event with no
// word on going back before the first one, and nothing more while it stays there; playback sends one per word
p = load();
p.seek(t(5));
p.seek(t(5) + 0.1);
p.audio.fire('timeupdate');
p.play();
p.frame(t(5) + 0.2);
p.pause();
const within = p.events.length;
p.events.length = 0;
p.seek(0);
const before = { events: p.events.slice(), lit: p.lit(), now: p.nowEl.textContent };
p.events.length = 0;
p.seek(0.1);
const still = p.events.length;
p.events.length = 0;
p.play();
for (let k = 0; k < 4; k++) for (const d of [0, 0.15, 0.3]) p.frame(t(k) + d);
out.hook = { within, before, still, played: p.events.map((e) => e.lit[0]) };

// 5. the loop runs while playing and stops once paused
p = load();
p.play();
p.frame(t(1));
const playing = p.raf.length;
p.pause();
p.frame(t(2));
out.loop = { playing, paused: p.raf.length };

// 6. follow: scroll to a word out of view; a wheel stops it and shows the button; pause hides it; a seek resumes
p = load();
p.play();
p.frame(t(FAR));
const scrolledTo = p.col.scrolls.slice();
const followingAfterOwnScroll = p.state().following;  // its own scroll's events don't count as the reader's
p.col.fire('wheel');
const afterWheel = { following: p.state().following, pill_hidden: p.pill.hidden, arrow: p.pill.textContent };
p.scrollCol((FAR + 3) * LINE + 10);  // the reader scrolls on just past the word: it's above the view
const arrowAbove = p.pill.textContent;
p.frame(t(input.words.length - 1));  // the next words come back down below the top of the view
const arrowAfterWordMoves = p.pill.textContent;
const scrolledAfterWheel = p.col.scrolls.length - scrolledTo.length;
p.pause();
const pausedPillHidden = p.pill.hidden;
p.seek(t(3));
out.follow = { scrolled_to: scrolledTo, following_after_own_scroll: followingAfterOwnScroll, after_wheel: afterWheel,
               arrow_when_above: arrowAbove,
               arrow_after_word_moves: arrowAfterWordMoves,
               scrolled_after_wheel: scrolledAfterWheel, paused_pill_hidden: pausedPillHidden,
               following_after_seek: p.state().following };

// 7. after a seek to a turn's first word, its card is aligned with the top
p = load();
p.seek(t(first));
out.seek_aligns_card = p.col.scrolls;

// 8. the button brings the word back and hides
p = load();
p.play();
p.frame(t(FAR));
p.col.fire('wheel');
p.scrollCol(0);
p.pill.fire('click');
out.button = { following: p.state().following, pill_hidden: p.pill.hidden, scrolls: p.col.scrolls.length };

// 9. keys: a scroll key counts only when it scrolls the transcript (focus inside it); Space on a button presses it
const keyCase = (fn) => { const q = load(); q.play(); q.frame(t(FAR)); fn(q); return q.state().following; };
const button = (q) => q.col.querySelector('.ft1-play');
out.keys = {
  arrow_on_play_button: keyCase((q) => q.key('ArrowDown', button(q))),
  pagedown_on_word: keyCase((q) => q.key('PageDown', q.spans[5])),
  space_on_play_button: keyCase((q) => q.key(' ', button(q))),
  arrow_beside_it: keyCase((q) => q.key('ArrowDown', q.side)),
  ctrl_arrow_on_word: keyCase((q) => q.key('ArrowDown', q.spans[5], { ctrlKey: true })),
  letter_on_word: keyCase((q) => q.key('a', q.spans[5])),
  body_after_press_in_column: keyCase((q) => { q.press(q.spans[5], 10); q.key('End', q.body); }),
  body_after_press_beside_it: keyCase((q) => { q.press(q.side, 10); q.key('End', q.body); }),
};

// 10. a press on the column's scrollbar stops following; one on its padding or between turns doesn't
out.press = {
  scrollbar: keyCase((q) => q.press(q.col, COL_W + 5)),
  padding: keyCase((q) => q.press(q.col, 6)),
  word: keyCase((q) => q.press(q.spans[5], 6)),
};

// 11. the stacked (phone) layout never scrolls the transcript, and its scrolls never stop "following"
p = load({ narrow: true });
p.play();
p.frame(t(FAR));
p.col.fire('wheel');
out.narrow = { scrolls: p.col.scrolls.length, following: p.state().following, pill_hidden: p.pill.hidden };

// 12. timeupdate alone (no animation frames: a hidden tab) still moves the highlight
p = load();
p.audio.paused = false;
p.audio.currentTime = t(10);
p.audio.fire('timeupdate');
out.timeupdate = p.lit();

// 13. a scroll with no input behind it (Tab to a button further down, find in page) is the reader's, unless the page
// is making one itself: its own follow scroll, whatever a seek causes in the next 2.5 s, or a resize
const scrollCase = (fn) => { const q = load(); q.play(); q.frame(t(FAR)); fn(q); return q.state().following; };
out.scroll_events = {
  later_with_no_input: scrollCase((q) => { q.advance(5000); q.scrollCol(300); }),
  during_own_follow_scroll: scrollCase((q) => { q.advance(500); q.scrollCol(300); }),
  own_scroll_landing_late: scrollCase((q) => { q.advance(2500); q.scrollCol(q.col.scrolls[0]); }),
  // (a seek to a word already in view, so no follow scroll of ours covers the time)
  just_after_a_seek: scrollCase((q) => { q.advance(5000); q.seek(t(FAR - 1)); q.advance(800); q.scrollCol(100); }),
  well_after_a_seek: scrollCase((q) => { q.advance(5000); q.seek(t(FAR - 1)); q.advance(3000); q.scrollCol(100); }),
  just_after_a_resize: scrollCase((q) => { q.advance(5000); q.resize(); q.advance(200); q.scrollCol(100); }),
};
p = load();
p.play();
p.frame(t(FAR));
p.advance(5000);
p.scrollCol(300);
out.scroll_events.button_shown = !p.pill.hidden;

// 14. a word outside any turn (no data-now): the sync still starts, and the Now line just leaves the label out
p = load({ orphan: true });
p.seek(t(input.words.length - 1));
out.orphan = { lit: p.lit(), now: p.nowEl.textContent };

process.stdout.write(JSON.stringify(out));
process.exit(0);
