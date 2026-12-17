// A fake page for onechart.js's browser half, run under node by tests/test_onechart.py: a small DOM parsed from the
// HTML app.py really writes (so a class or attribute the two disagree on fails here), an audio element, a Plotly
// that applies what it is told to a figure, and the highlighted word. onechart.js is loaded once into that page, the
// steps on stdin are played, and what the page shows after each is reported; the Python side decides what should have
// happened. The word comes from a stand-in for sync.js (its event and FT_sync.word(), moved by the 'word' step), or,
// with argv[3], from the real sync.js: then only the audio is moved. (tests/sync_page.js does the same for sync.js alone.)
// argv[2] = onechart.js, argv[3] = sync.js or nothing; stdin = {ft, ft1, html, figure, narrow, late, at, plot_px, steps};
// stdout = [snapshot after start, one per step]. late: the chart isn't mounted when the script first looks (as on a cold
// load). at: where the audio already is by then. plot_px: the plot area's width.
'use strict';
const fs = require('fs');
const path = require('path');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const SYNC = process.argv[3];
const SVG_NS = 'http://www.w3.org/2000/svg', HTML_NS = 'http://www.w3.org/1999/xhtml';
const VOID = new Set(['input', 'br', 'hr', 'img', 'meta', 'link']);
const clone = (v) => (v === undefined ? v : JSON.parse(JSON.stringify(v)));
const kebab = (k) => String(k).replace(/[A-Z]/g, (c) => '-' + c.toLowerCase());
const decode = (s) => s.replace(/&(amp|lt|gt|quot|#x27|#39);/g, (_, e) => ({ amp: '&', lt: '<', gt: '>', quot: '"' }[e] || "'"));

class El {
  constructor(tag, attrs = {}) {
    this.tagName = tag;
    this.attrs = attrs;
    this.kids = [];  // elements and strings
    this.parent = null;
    this.listeners = {};
    this.style = {};
    this.scrolls = 0;
    this.box = { left: 0, top: 0, width: 0, height: 0 };
    this.ns = null;  // set by createElementNS
    this.checked = false;
    this.open = false;
    const el = this;
    this.classList = {
      contains: (c) => el.classes.includes(c),
      add: (c) => { if (!el.classes.includes(c)) el.attrs.class = el.classes.concat(c).join(' '); },
      remove: (c) => { el.attrs.class = el.classes.filter((v) => v !== c).join(' '); },
      toggle: (c, force) => {
        const on = force === undefined ? !el.classes.includes(c) : !!force;
        if (on) el.classList.add(c); else el.classList.remove(c);
        return on;
      },
    };
    this.dataset = new Proxy({}, {
      get: (_, k) => el.attrs['data-' + kebab(k)],
      set: (_, k, v) => { el.attrs['data-' + kebab(k)] = String(v); return true; },
    });
  }
  get classes() { return (this.attrs.class || '').split(/\s+/).filter(Boolean); }
  get className() { return this.attrs.class || ''; }
  set className(v) { this.attrs.class = String(v); }
  get hidden() { return 'hidden' in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ''; else delete this.attrs.hidden; }
  get title() { return this.attrs.title || ''; }
  set title(v) { this.attrs.title = String(v); }
  get children() { return this.kids.filter((k) => k instanceof El); }
  get namespaceURI() {
    if (this.ns) return this.ns;
    for (let n = this; n; n = n.parent) if (n.tagName === 'svg') return SVG_NS;
    return HTML_NS;
  }
  get textContent() { return this.kids.map((k) => (k instanceof El ? k.textContent : k)).join(''); }
  set textContent(v) { this.kids = v === '' ? [] : [String(v)]; }
  set innerHTML(html) {
    this.kids = [];
    for (const n of parse(html)) this.append(n);
  }
  append(n) {
    if (n instanceof El) n.parent = this;
    this.kids.push(n);
  }
  replaceChildren(...nodes) {
    this.kids = [];
    for (const n of nodes) this.append(n);
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener(type, f) { (this.listeners[type] = this.listeners[type] || []).push(f); }
  fire(type, props = {}) {  // every event bubbles here; onechart.js's listeners sit on the element itself or above it
    const e = Object.assign({ target: this, clientX: 0, clientY: 0 }, props);
    for (let n = this; n; n = n.parent) for (const f of n.listeners[type] || []) f(e);
  }
  matches(sel) {  // a list of selectors, each of one compound or of several with spaces between (any ancestor)
    return sel.split(',').some((s) => {
      const parts = s.trim().split(/\s+/);
      if (!matchOne(this, parts.pop())) return false;
      let n = this.parent;
      for (; parts.length && n; n = n.parent) if (matchOne(n, parts[parts.length - 1])) parts.pop();
      return !parts.length;
    });
  }
  contains(n) {
    for (; n; n = n.parent) if (n === this) return true;
    return false;
  }
  closest(sel) {
    for (let n = this; n; n = n.parent) if (n.matches(sel)) return n;
    return null;
  }
  querySelectorAll(sel, out = []) {
    for (const k of this.children) {
      if (k.matches(sel)) out.push(k);
      k.querySelectorAll(sel, out);
    }
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  scrollIntoView() { this.scrolls++; }
  getBoundingClientRect() { return this.box; }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

function matchOne(el, sel) {  // tag, #id, .class, [attr] and [attr="value"] compounds: all the two scripts ask for
  const m = /^([a-zA-Z][\w-]*)?(?:#([\w-]+))?((?:\.[\w-]+)*)((?:\[[\w-]+(?:="[^"]*")?\])*)$/.exec(sel.trim());
  if (!m) throw new Error(`fake page: unsupported selector ${sel}`);
  if (m[1] && el.tagName !== m[1]) return false;
  if (m[2] && el.attrs.id !== m[2]) return false;
  for (const c of m[3].match(/\.[\w-]+/g) || []) if (!el.classes.includes(c.slice(1))) return false;
  for (const a of m[4].match(/\[[\w-]+(?:="[^"]*")?\]/g) || []) {
    const [, name, , value] = /^\[([\w-]+)(="([^"]*)")?\]$/.exec(a);
    if (!(name in el.attrs) || (value !== undefined && el.attrs[name] !== value)) return false;
  }
  return true;
}

function parse(html) {  // the HTML Python's f-strings write: tags, quoted attributes, the five escapes
  const root = new El('#fragment'), stack = [root];
  const re = /<(\/)?([a-zA-Z][\w-]*)((?:\s+[^\s"'<>\/=]+(?:=(?:"[^"]*"|'[^']*'))?)*)\s*(\/)?>|([^<]+)/g;
  let m, at = 0;
  while ((m = re.exec(html))) {
    if (m.index !== at) throw new Error(`fake page: cannot parse HTML at ${at}: ${html.slice(at, at + 60)}`);
    at = re.lastIndex;
    const top = stack[stack.length - 1];
    if (m[5] !== undefined) top.append(decode(m[5]));
    else if (m[1]) {
      if (stack.length < 2 || top.tagName !== m[2]) throw new Error(`fake page: </${m[2]}> closes <${top.tagName}>`);
      stack.pop();
    } else {
      const attrs = {};
      for (const a of m[3].matchAll(/([^\s"'<>\/=]+)(?:=(?:"([^"]*)"|'([^']*)'))?/g)) {
        attrs[a[1]] = decode(a[2] !== undefined ? a[2] : a[3] !== undefined ? a[3] : '');
      }
      const el = new El(m[2], attrs);
      top.append(el);
      if (!m[4] && !VOID.has(m[2])) stack.push(el);
    }
  }
  if (at !== html.length || stack.length !== 1) throw new Error(`fake page: unclosed <${stack[stack.length - 1].tagName}>`);
  for (const k of root.kids) if (k instanceof El) k.parent = null;
  return root.kids;
}

// ---------------------------------------------------------------- the page

const body = new El('body');
body.innerHTML = input.html;
const $ = (sel) => body.querySelector(sel);
const strip = $('.ft1-strip'), side = $('.ft1-side');
strip.box = { left: 40, top: 60, width: 500, height: 56 };  // not the strip's own 1000 units: the click must scale
const words = body.querySelectorAll('.w').map((el) => ({ el, t: parseFloat(el.dataset.t) }));
const log = [];  // Plotly calls since the last snapshot
let warns = 0;
console.warn = () => { warns++; };

const ms = (s) => Date.parse(String(s).replace(' ', 'T') + 'Z');
const GD_LEFT = 100, X_OFFSET = 48, X_LENGTH = input.plot_px || 600;
const gd = new El('div', { class: 'js-plotly-plot' });
gd.data = clone(input.figure.data);
gd.layout = clone(input.figure.layout);
gd.box = { left: GD_LEFT, top: 150, width: 700, height: 330 };
gd._fullLayout = { xaxis: { _offset: X_OFFSET, _length: X_LENGTH,
                            p2c: (px) => ms(gd.layout.xaxis.range[0]) + px / X_LENGTH *
                              (ms(gd.layout.xaxis.range[1]) - ms(gd.layout.xaxis.range[0])) } };
gd.handlers = {};
gd.on = (name, f) => { (gd.handlers[name] = gd.handlers[name] || []).push(f); };
gd.emit = (name, e) => { for (const f of gd.handlers[name] || []) f(e); };

function setPath(obj, key, value) {  // 'shapes[1].x0', 'line.width', 'xaxis.range'
  const keys = key.replace(/\[(\d+)\]/g, '.$1').split('.');
  let o = obj;
  for (let i = 0; i < keys.length - 1; i++) {
    if (o[keys[i]] === undefined) o[keys[i]] = /^\d+$/.test(keys[i + 1]) ? [] : {};
    o = o[keys[i]];
  }
  o[keys[keys.length - 1]] = clone(value);
}
function restyle(upd, idx) {
  for (const key of Object.keys(upd)) idx.forEach((k, j) => setPath(gd.data[k], key, upd[key][j]));
}
function relayout(p) {
  for (const key of Object.keys(p)) setPath(gd.layout, key, p[key]);
}
const Plotly = {
  restyle(g, upd, idx) {
    log.push({ call: 'restyle', keys: Object.keys(upd) });
    restyle(upd, idx);
    return Promise.resolve(g);
  },
  relayout(g, p) {  // the real one reports every relayout, ours included
    log.push({ call: 'relayout', keys: Object.keys(p) });
    relayout(p);
    g.emit('plotly_relayout', p);
    return Promise.resolve(g);
  },
  update(g, tr, lay, idx) {
    log.push({ call: 'update', keys: Object.keys(lay) });
    restyle(tr, idx);
    relayout(lay);
    return Promise.resolve(g);
  },
};

const audio = {  // setting currentTime is a seek; its events come once the step that did it is over, as a browser's do
  time: 0, pending: [], listeners: {}, paused: true, seeking: false, plays: 0, playedFrom: null,
  fail: null,
  get currentTime() { return this.time; },
  set currentTime(t) { this.time = t; this.pending.push('seeking', 'seeked'); },
  addEventListener(type, f) { (this.listeners[type] = this.listeners[type] || []).push(f); },
  events() { for (const type of this.pending.splice(0)) for (const f of this.listeners[type] || []) f({ target: this }); },
  play() {
    this.plays++;
    this.playedFrom = this.time;
    if (this.fail) return Promise.reject(Object.assign(new Error(this.fail), { name: this.fail }));
    this.paused = false;
    this.pending.push('play');
    return Promise.resolve();
  },
  pause() { this.paused = true; this.pending.push('pause'); },
};
const media = { matches: !!input.narrow, addEventListener() {} };
const frames = [], onDocument = {};
global.window = { FT: input.ft, FT1: input.ft1, matchMedia: () => media, addEventListener() {} };
global.document = { readyState: 'complete', body, querySelector: $, querySelectorAll: (s) => body.querySelectorAll(s),
                    addEventListener(type, f) { (onDocument[type] = onDocument[type] || []).push(f); },
                    dispatchEvent(e) { for (const f of onDocument[e.type] || []) f(e); },
                    createElementNS: (ns, tag) => Object.assign(new El(tag), { ns }) };
let asked = 0;
global.getElement = (id) => {  // late: first not mounted, then mounted but not drawn (no _fullLayout), then ready
  if (id !== input.ft1.plot) return null;
  if (!input.late) return { Plotly, $el: gd };
  asked++;
  if (asked === 1) return null;
  return asked === 2 ? { Plotly, $el: new El('div') } : { Plotly, $el: gd };
};
// Anything that would reach a server is recorded: the page must send nothing (NiceGUI's own emitEvent and
// runMethod, and the browser's ways out)
const sent = [];
const trap = (name) => (...args) => { sent.push(name); return name === 'fetch' ? Promise.reject(new Error('sent')) : undefined; };
for (const name of ['fetch', 'emitEvent', 'runMethod', 'XMLHttpRequest', 'WebSocket', 'EventSource']) global[name] = trap(name);
Object.defineProperty(globalThis, 'navigator', { value: { sendBeacon: trap('sendBeacon') }, configurable: true });
global.window.socket = { emit: trap('socket.emit') };
global.getHtmlElement = (id) => (id === input.ft.audio ? audio : null);
global.requestAnimationFrame = (f) => frames.push(f);

// What sync.js does when the highlighted word changes, as far as onechart.js can tell: the last word that has started by
// audio time t is the word (none for null), and one event says so when it isn't the word it was.
let word = null, at = -1;
function setWord(t) {
  let k = -1;
  if (t !== null) {
    let lo = 0, hi = words.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (words[mid].t <= t) lo = mid + 1; else hi = mid;
    }
    k = lo - 1;
    audio.currentTime = t;
  }
  if (k === at) return;
  at = k;
  word = k < 0 ? null : { wall: input.ft.air_t0_ms + Math.round(words[k].t * 1000) + input.ft.et_offset_ms,
                          label: words[k].el.closest('[data-now]').dataset.now };
  document.dispatchEvent(new CustomEvent('fedtape:word', { detail: word }));
}

const LINE = 20, COL_H = 200, col = $('.ft-col');  // for the real sync.js: every word on its own line, 10 in view
Object.assign(col, { clientTop: 0, clientHeight: COL_H, scrollTop: 0, scrollHeight: words.length * LINE,
                     scrollTo(o) { this.scrollTop = o.top; } });
col.box = { top: 0, bottom: COL_H };
words.forEach((w, k) => {
  w.el.getBoundingClientRect = () => ({ top: k * LINE - col.scrollTop, bottom: k * LINE - col.scrollTop + 16 });
});
for (const card of body.querySelectorAll('.answer')) {  // a card starts one line above its first word (its header)
  const first = card.querySelector('.w');
  card.getBoundingClientRect = () => ({ top: first.getBoundingClientRect().top - LINE });
}

const rowOf = (sym) => $(`.ft1-row[data-sym="${sym}"]`);
const chartX = (wall) => {
  const r0 = ms(gd.layout.xaxis.range[0]), r1 = ms(gd.layout.xaxis.range[1]);
  return GD_LEFT + X_OFFSET + (wall - r0) / (r1 - r0) * X_LENGTH;
};
const plotlyTime = (wall) => new Date(wall).toISOString().slice(0, 23).replace('T', ' ') + '0';  // as a zoom reports
let extra = null;

function run(step) {
  const [name, a, b] = step;
  if (name === 'play') return $(`.ft1-play[data-i="${a}"]`).querySelector('i').fire('click');  // on the icon inside
  if (name === 'tick') {
    const box = rowOf(a).querySelector('input');
    box.checked = b;
    return box.fire('change');
  }
  if (name === 'name') return rowOf(a).querySelector('.ft1-name').querySelector('b').fire('click');
  if (name === 'enter') return rowOf(a).fire('mouseenter');
  if (name === 'leave') return rowOf(a).fire('mouseleave');
  if (name === 'follow') return $('.ft1-follow').fire('click');
  if (name === 'zero') return $('.ft1-zero').querySelector(`button[data-zero="${a}"]`).fire('click');
  if (name === 'zero_label') return $('.ft1-zero').querySelector('span').fire('click');  // beside the buttons
  if (name === 'strip') {
    const v = input.ft1.view;
    return strip.fire('click', { clientX: strip.box.left + (a - v[0]) / (v[1] - v[0]) * strip.box.width });
  }
  if (name === 'chart') return gd.fire('click', { clientX: chartX(a) });
  if (name === 'chart_px') return gd.fire('click', { clientX: a });
  if (name === 'move') {  // several moves inside one frame: only the last is shown
    for (const wall of [].concat(a)) gd.fire('mousemove', { clientX: chartX(wall) });
    extra = { frames: frames.length };
    return frames.splice(0).forEach((f) => f());
  }
  if (name === 'move_px') {  // a raw x, for places outside the plot area
    gd.fire('mousemove', { clientX: a });
    return frames.splice(0).forEach((f) => f());
  }
  if (name === 'leave_chart') return gd.fire('mouseleave');
  if (name === 'zoom') {  // a drag-zoom: Plotly has set the range and reports its two ends
    gd.layout.xaxis.range = [plotlyTime(a), plotlyTime(b)];
    return gd.emit('plotly_relayout', { 'xaxis.range[0]': plotlyTime(a), 'xaxis.range[1]': plotlyTime(b) });
  }
  if (name === 'dbl') return gd.emit('plotly_doubleclick');
  if (name === 'word') return setWord(a);
  if (name === 'seek') { audio.currentTime = a; return null; }  // the player's own scrubber
  if (name === 'frame') {  // playback reaches a: no events, just the next animation frame
    audio.time = a;
    return frames.splice(0).forEach((f) => f());
  }
  if (name === 'pause') return audio.pause();
  if (name === 'audio') return Object.assign(audio, a);
  if (name === 'narrow') { media.matches = a; return null; }
  if (name === 'help') return $('.ft1-help').fire('click');
  if (name === 'close') return $('.ft1-dialog').querySelector('.ft1-close').fire('click');
  if (name === 'api') return global.window.FT1_page[a](...(b || []));
  if (name === 'strip_d') {  // the strip's lines as drawn
    extra = {};
    for (const p of $('.ft1-slines').children) extra[p.dataset.sym] = p.getAttribute('d');
    return null;
  }
  if (name === 'probe') {  // every drawn line's value standing at each of the x strings, and the cells' tooltips
    const lines = {}, titles = {};
    global.window.FT1_page.state().slots.forEach((sym, k) => {
      if (!sym) return;
      const xs = gd.data[k].x, ys = gd.data[k].y;
      lines[sym] = a.map((x) => {
        let i = -1;
        while (i + 1 < xs.length && xs[i + 1] <= x) i++;
        return ys[Math.max(i, 0)];
      });
    });
    for (const sym of input.ft1.symbols) titles[sym] = rowOf(sym).querySelectorAll('.hz').map((c) => c.title);
    extra = { lines, titles };
    return null;
  }
  throw new Error(`fake page: unknown step ${name}`);
}

function lit() {  // what the real sync.js shows: the highlighted words, its Now line, and whether the word is in view
  const on = words.filter((w) => w.el.classList.contains('now')), r = on.length ? on[0].el.getBoundingClientRect() : null;
  return { lit: on.map((w) => w.el.dataset.t), now: $('.ft-now').textContent, in_view: r && r.top >= 0 && r.bottom <= COL_H };
}

function snap() {
  const rows = {};
  for (const sym of input.ft1.symbols) {
    const r = rowOf(sym), hz = {};
    for (const c of r.querySelectorAll('.hz')) hz[c.dataset.h] = [c.textContent, c.classes.filter((v) => v !== 'n' && v !== 'hz').join(' ')];
    rows[sym] = { on: r.classList.contains('on'), focus: r.classList.contains('focus'),
                  checked: r.querySelector('input').checked, sw: r.querySelector('.ft1-sw').style.background || '',
                  sf: r.querySelector('.sf').textContent, pt: r.querySelector('.pt').textContent, hz };
  }
  const lay = gd.layout, card = $('.ft1-detail').querySelector('.mv-card');
  const out = {
    state: global.window.FT1_page.state(), what: $('.ft1-what').textContent, sub: $('.ft1-sub').textContent,
    follow_hidden: $('.ft1-follow').hidden, pt_title: $('[data-pt]').title, sent: sent.slice(),
    zero: $('.ft1-zero').querySelectorAll('button').map((b) => [b.dataset.zero, b.getAttribute('aria-pressed'),
                                                                b.classList.contains('on')]), now: $('.ft1-now').textContent, pt_head: $('[data-pt]').textContent,
    rows,
    x: lay.xaxis.range, y: lay.yaxis.range, tickmode: lay.xaxis.tickmode, ticktext: lay.xaxis.ticktext,
    tickvals: lay.xaxis.tickvals,
    shapes: lay.shapes.slice(0, 7).map((s) => ({ visible: s.visible, x0: s.x0, x1: s.x1, y0: s.y0, y1: s.y1,
                                                  color: s.line.color })),
    data: gd.data.map((t) => ({ visible: t.visible, n: t.x.length, opacity: t.opacity, width: t.line.width })),
    strip: { paths: $('.ft1-slines').children.map((p) => [p.dataset.sym, p.getAttribute('stroke'), +p.getAttribute('opacity'),
                                                           p.tagName, p.namespaceURI === SVG_NS, p.getAttribute('d').length]),
             win: [+$('.ft1-swin').getAttribute('x'), +$('.ft1-swin').getAttribute('width')],
             cur: [+$('.ft1-scur').getAttribute('x1'), +$('.ft1-scur').getAttribute('x2'),
                   $('.ft1-scur').getAttribute('visibility')] },
    audio: { t: audio.currentTime, plays: audio.plays, paused: audio.paused }, played_from: audio.playedFrom,
    notes: { cap: $('[data-cap]').hidden, audio: $('[data-audio]').hidden }, warns,
    detail: { hidden: $('.ft1-detail').hidden, sym: card ? card.dataset.sym : null,
              text: $('.ft1-detail').textContent },
    selected: body.querySelectorAll('.answer.selected').map((c) => +c.dataset.i),
    sync: SYNC ? lit() : null, scrolls: side.scrolls, dialog: $('.ft1-dialog').open, calls: log.splice(0), extra,
  };
  extra = null;
  return clone(out);
}

(async () => {
  if (SYNC) {
    audio.time = input.at || 0;
    require(path.resolve(SYNC));
  } else {
    global.window.FT_sync = { word: () => word };
    if (input.at) setWord(input.at);
  }
  require(path.resolve(process.argv[2]));
  for (let k = 0; k < 40 && !global.window.FT1_page.state().range; k++) await new Promise((r) => setTimeout(r, 50));
  if (!global.window.FT1_page.state().range) throw new Error('fake page: onechart.js did not start');
  const out = [Object.assign(snap(), { words: words.length, asked })];
  for (const step of input.steps) {
    run(step);
    audio.events();
    await new Promise((r) => setImmediate(r));  // let audio.play()'s then-callbacks run
    out.push(snap());
  }
  process.stdout.write(JSON.stringify(out));
})().catch((e) => {
  console.error(e.stack);
  process.exit(1);
});
