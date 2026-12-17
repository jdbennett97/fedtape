// The replay page's one chart, its table and its timeline strip (Step 8). app.py inlines this file into the page head,
// after window.FT1 (the model: answers, each security's midpoint steps, the table's cells) and after sync.js.
//
// One chart holds every ticked security as its change, in basis points, since a zero the reader picks ("Zero at").
// The start of the press conference (the default: user decision 2026-12-16): nothing jumps from one answer to the
// next, a line's height at an answer's first word is its "so far", and what it does from there is the table's number.
// Or the first word of the answer shown: a line's height h seconds on is the table's number for h itself. The view is
// ONE answer either way. A thin strip above it is the whole press conference (no numbers: for finding your way). The
// chart follows the audio to the answer on air until the reader zooms by hand; "Back to the current word" follows
// again. Ticking a box, clicking a name and pointing at the chart all happen here, so nothing goes to the server. User
// decisions (2026-12-15): a colour is handed out when a box is ticked (the lowest free one) and kept until it is
// unticked; at most FT1.cap lines. (Later that day): the strip, following, "so far".
//
// sync.js owns the word highlight, its own Now line and the transcript's following, and announces each change of the
// highlighted word with a 'fedtape:word' event (its header says why an event). This file moves the chart's cursor
// (shapes[0]) and the strip's to that word. The chart is drawn long after sync.js starts, so the word at that moment is
// asked for once, with FT_sync.word().
//
// The pure helpers at the top are exported for tests/test_onechart.py (run under node).
(function () {
  'use strict';

  // The first index i with ts[i] > t (ts ascending).
  function upper(ts, t) {
    let lo = 0, hi = ts.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] <= t) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  // The value standing at t on a step line: the last point at or before t (the first point when t is before them
  // all, null when there are none).
  function standing(ts, ys, t) {
    return ys.length ? ys[Math.max(upper(ts, t) - 1, 0)] : null;
  }

  // A price as its change from `base` in basis points.
  function bp(price, base) {
    return (price / base - 1) * 1e4;
  }

  // The same to 2 decimals: what the chart draws.
  function toBp(price, base) {
    return Math.round(bp(price, base) * 100) / 100;
  }

  function rebase(prices, base) {
    return prices.map((v) => toBp(v, base));
  }

  // "+2.5", "−1.2", "0.0": as app.signed prints a move. An exact half of the last digit (x.25, x.75: the only ones a
  // float holds exactly) goes to the even digit, as Python's format does; toFixed alone would take it up (review
  // 2026-12-16).
  function fmtBp(v) {
    const a = Math.abs(v), q = a * 4;
    let s = a.toFixed(1);
    if (Number.isInteger(q) && q % 2 === 1) {
      const n = Math.floor(a * 10);
      s = ((n % 2 ? n + 1 : n) / 10).toFixed(1);
    }
    return s === '0.0' ? s : (v > 0 ? '+' : '−') + s;
  }

  // A change of v bp measured from the price `base`, as its change from the price `zero` (to 2 decimals, as drawn).
  function shiftBp(v, base, zero) {
    return toBp(base * (1 + v / 1e4), zero);
  }

  // The y range that shows every line over [a, b] (the value standing at a plus every change up to b), zero and the
  // `extra` values, padded, and at least minSpan tall. With `free`, zero is not kept in view: lines that have all
  // drifted 30 bp from it would be left with half the chart.
  function yFit(lines, a, b, extra, pad, minSpan, free) {
    let lo = free ? Infinity : 0, hi = free ? -Infinity : 0;
    for (const ln of lines) {
      const i1 = upper(ln.t, b);
      for (let i = Math.max(upper(ln.t, a) - 1, 0); i < i1; i++) {
        if (ln.y[i] < lo) lo = ln.y[i];
        if (ln.y[i] > hi) hi = ln.y[i];
      }
    }
    for (const v of extra) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo > hi) lo = hi = 0;  // nothing drawn
    lo -= pad;
    hi += pad;
    if (hi - lo < minSpan) {
      const mid = (lo + hi) / 2;
      lo = mid - minSpan / 2;
      hi = mid + minSpan / 2;
    }
    return [Math.round(lo * 100) / 100, Math.round(hi * 100) / 100];
  }

  // Which security holds each colour (null: free), after ticking or unticking one. Ticking takes the lowest free
  // colour; the others keep theirs. null when every colour is taken.
  function tickSlots(slots, sym, on) {
    const k = slots.indexOf(sym), out = slots.slice();
    if (on) {
      if (k >= 0) return out;
      const free = out.indexOf(null);
      if (free < 0) return null;
      out[free] = sym;
    } else if (k >= 0) out[k] = null;
    return out;
  }

  // The colours when the page opens: every security ticked, in order, up to the cap.
  function firstSlots(symbols, cap) {
    const out = new Array(cap).fill(null);
    for (let k = 0; k < cap && k < symbols.length; k++) out[k] = symbols[k];
    return out;
  }

  // The answer the chart shows while it follows the audio: the last one whose first word has aired (the first, before
  // any has). So a reporter's question is watched on the answer before it. The picked answer (`hold`) also counts from
  // `slack` ms before its first word, because playing it starts the audio a moment early.
  function answerOnAir(answers, wall, hold, slack) {
    let i = 0;
    for (let k = 0; k < answers.length; k++) {
      if (answers[k].t0 <= wall || (k === hold && answers[k].t0 - slack <= wall)) i = k;
    }
    return i;
  }

  // The index of the answer on air at x, or -1.
  function answerAt(answers, x) {
    for (let i = 0; i < answers.length; i++) if (x >= answers[i].t0 && x <= answers[i].end) return i;
    return -1;
  }

  // A Plotly x value: wall-clock ms as the naive ISO string app.iso writes.
  function iso(wall) {
    return new Date(wall).toISOString().slice(0, 23);
  }

  // A date-axis value back to wall-clock ms. Plotly rewrites ranges as "YYYY-MM-DD HH:MM:SS.ssss" and trims trailing
  // zeros, so parse by hand rather than trust Date.parse with a space or a 4-digit fraction.
  function parseWall(s) {
    const m = /^(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d)(?::(\d\d)(?::(\d\d)(\.\d+)?)?)?)?$/.exec(String(s).trim());
    if (!m) return NaN;
    const frac = m[7] ? Math.round(parseFloat(m[7]) * 1000) : 0;
    return Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] || 0), +(m[5] || 0), +(m[6] || 0)) + frac;
  }

  // "2:40:05 PM", as app.et prints it.
  function etClock(wall) {
    const d = new Date(wall), h = d.getUTCHours(), p = (v) => String(v).padStart(2, '0');
    return `${h % 12 || 12}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())} ${h < 12 ? 'AM' : 'PM'}`;
  }

  // Seconds after the first word as an axis label: "0 s" (the first word itself: the dark band marks it), "+10 s",
  // "+1 min", "−10 s".
  function relLabel(s) {
    if (s === 0) return '0 s';
    const sign = s < 0 ? '−' : '+', a = Math.abs(s);
    return a >= 60 && a % 60 === 0 ? `${sign}${a / 60} min` : `${sign}${a} s`;
  }

  // The x ticks of an answer's view: each horizon before its first word (the end of the question: review
  // 2026-12-16), the first word, each horizon after it, then every whole minute up to `end`. `zero` is the first
  // word's place in the list.
  function relTicks(t0, horizons, end) {
    const before = horizons.map((h) => -h).reverse(), secs = [...before, 0, ...horizons];
    for (let s = Math.ceil((Math.max(0, ...horizons) + 1) / 60) * 60; t0 + s * 1000 <= end; s += 60) secs.push(s);
    return { vals: secs.map((s) => t0 + s * 1000), text: secs.map(relLabel), zero: before.length };
  }

  // Tick labels with room to be read: working outwards from the label at `anchor` (always kept), one that would come
  // within gapPx of the last label kept is left blank (its tick and grid line stay). A label is centred on its tick
  // and about charPx wide a character. On a phone the first word and +10 s are under 20 px apart.
  function spacedLabels(vals, text, pxPerMs, charPx, gapPx, anchor) {
    const out = text.slice(), a = anchor || 0;
    const mid = (k) => (vals[k] - vals[a]) * pxPerMs, half = (k) => text[k].length * charPx / 2;
    let edge = -Infinity;  // the right end of the last label kept
    for (let k = a; k < text.length; k++) {
      if (mid(k) - half(k) < edge + gapPx) out[k] = ''; else edge = mid(k) + half(k);
    }
    edge = a < text.length ? -half(a) : 0;  // then leftwards: the left end of the last label kept
    for (let k = a - 1; k >= 0; k--) {
      if (mid(k) + half(k) > edge - gapPx) out[k] = ''; else edge = mid(k) - half(k);
    }
    return out;
  }

  // Where the chart should look while it follows the word at `cur`, or null to stay put. [h0, h1] is the answer's own
  // view and [r0, r1] the one showing. Staying put needs the same answer and the word in view; otherwise the answer's
  // own view when the word is in it, else a view as wide with the word 10% in (a long answer turns its pages).
  function followRange(h0, h1, r0, r1, same, cur) {
    if (same && cur >= r0 && cur <= r1) return null;
    if (cur >= h0 && cur <= h1) return [h0, h1];
    const w = h1 - h0;
    return [cur - w / 10, cur - w / 10 + w];
  }

  // A time as an x in the strip's own units (0 to `width` across [v0, v1]), to 2 decimals; as app.strip_html's.
  function stripX(wall, v0, v1, width) {
    return Math.round((wall - v0) / (v1 - v0) * width * 100) / 100;
  }

  // A step line as an SVG path in the strip's units: x across [v0, v1], y from `lo` at the bottom to `hi` at the top
  // with a 6% margin. Points that land on the same tenth of a unit as the one before are left out.
  function stripPath(ts, ys, v0, v1, lo, hi, width, height) {
    const r1 = (v) => Math.round(v * 10) / 10;
    const fy = (v) => r1(hi > lo ? height * (0.94 - (v - lo) / (hi - lo) * 0.88) : height / 2);
    let d = '', px = null, py = null;
    for (let i = 0; i < ts.length; i++) {
      const x = r1((ts[i] - v0) / (v1 - v0) * width), y = fy(ys[i]);
      if (px === null) d = `M${x} ${y}`;
      else {
        if (x !== px) d += `H${x}`;
        if (y !== py) d += `V${y}`;
      }
      px = x;
      py = y;
    }
    return d;
  }

  const helpers = { upper, standing, bp, toBp, rebase, shiftBp, fmtBp, yFit, tickSlots, firstSlots, answerOnAir, answerAt, iso,
                    parseWall, etClock, relLabel, relTicks, spacedLabels, followRange, stripX, stripPath };
  if (typeof module === 'object' && module.exports) module.exports = helpers;
  if (typeof window === 'undefined' || !window.FT1) return;

  // ------------------------------------------------------------------ the page

  const M = window.FT1, F = window.FT;
  const WHISKER0 = 3;  // shapes[3..]: the clicked security's range at each horizon (app.figure's slots)
  const SW = 1000, SH = 100;  // the strip's units (app.STRIP_W, STRIP_H)
  const LABEL_CHAR = 7, LABEL_GAP = 3;  // a 12 px tick label's width a character, and the least gap between two
  const S = {}, row = {};  // per security: its series (wall ms, x strings, prices) and its table row's elements
  // i: the answer shown. follow: the chart goes where the audio goes. hold: the answer last picked by hand.
  // zero: what the lines are measured from, 'start' (of the press conference) or 'answer' (the shown one's first word).
  const st = { i: 0, slots: new Array(M.cap).fill(null), focus: null, hover: null, lines: [], range: null,
               cursor: null, follow: true, hold: null, strip: null, zero: M.zero };
  let gd, P, audio, col, side, whatEl, subEl, followEl, tableEl, detailEl, nowEl, ptHead, capNote, audioNote, narrow,
      stripEl, sLines, sWin, sCur, zeroEl;
  let mouseX = null;  // where the mouse is over the chart (clientX), null when it isn't

  const ans = () => M.answers[st.i];
  const home = (i) => [M.answers[i].t0 - M.lead_s * 1000, M.answers[i].t0 + M.tail_s * 1000];
  const drawn = (sym) => sym !== null && st.slots.indexOf(sym) >= 0;
  const emphasised = () => (drawn(st.hover) ? st.hover : drawn(st.focus) ? st.focus : null);
  const sx = (wall) => stripX(wall, M.view[0], M.view[1], SW);

  // A security's price at the shown answer's first word: the moves' own base, so the table and the line agree.
  function firstOf(sym) {
    const b = M.base[sym][st.i];
    return b !== null ? b : standing(S[sym].t, S[sym].mid, ans().t0);
  }

  // The price a security's line is measured from: its midpoint when the press conference began, or at the answer's
  // first word.
  function baseOf(sym) {
    return st.zero === 'start' ? S[sym].began : firstOf(sym);
  }

  function emphasis() {  // the line pointed at or clicked stands out; with neither, all are equal
    const em = emphasised();
    return { opacity: st.slots.map((sym) => (em && sym !== em ? 0.25 : 1)),
             'line.width': st.slots.map((sym) => (em && sym === em ? 3 : 2)) };
  }

  function traces() {  // every colour slot's line, rebased to the answer shown; also remembered for fitY
    st.lines = [];
    const x = [], y = [], visible = [];
    for (const sym of st.slots) {
      const base = sym ? baseOf(sym) : null;
      if (!base) {
        x.push([]); y.push([]); visible.push(false);
        continue;
      }
      const ys = rebase(S[sym].mid, base);
      st.lines.push({ sym, t: S[sym].t, y: ys });
      x.push(S[sym].x); y.push(ys); visible.push(true);
    }
    return Object.assign({ x, y, visible }, emphasis());
  }

  // The clicked security's cells that have a range, as {h, lo, hi} on the chart's own zero (a cell's range is
  // measured from the answer's first word).
  function whiskers() {
    if (!drawn(st.focus)) return [];
    const first = firstOf(st.focus), zero = baseOf(st.focus);
    const y = (v) => (st.zero === 'start' ? shiftBp(v, first, zero) : v);
    return M.moves[st.focus][st.i].filter((c) => c.lo !== null).slice(0, M.whiskers)
      .map((c) => ({ h: c.h, lo: y(c.lo), hi: y(c.hi) }));
  }

  function fitY(range) {
    const extra = [];
    for (const c of whiskers()) extra.push(c.lo, c.hi);
    return yFit(st.lines, range[0], range[1], extra, M.pad, M.min_span, st.zero === 'start');
  }

  function tickText(ticks, range) {  // the labels there is room for at this zoom
    return spacedLabels(ticks.vals, ticks.text, gd._fullLayout.xaxis._length / (range[1] - range[0]),
                        LABEL_CHAR, LABEL_GAP, ticks.zero);
  }

  function layout(range) {
    const a = ans(), ticks = relTicks(a.t0, M.horizons, M.view[1]);
    const p = {
      'xaxis.range': range.map(iso), 'yaxis.range': fitY(range),
      'shapes[1].x0': iso(a.t0), 'shapes[1].x1': iso(a.end), 'shapes[1].visible': true,
      'shapes[2].x0': iso(a.t0 - M.u_ms), 'shapes[2].x1': iso(a.t0 + M.u_ms), 'shapes[2].visible': true,
      'xaxis.tickmode': 'array', 'xaxis.tickvals': ticks.vals.map(iso), 'xaxis.ticktext': tickText(ticks, range),
    };
    const cells = whiskers(), color = M.palette[st.slots.indexOf(st.focus)];
    for (let k = 0; k < M.whiskers; k++) {
      const c = cells[k], key = `shapes[${WHISKER0 + k}]`;
      if (!c) {
        p[`${key}.visible`] = false;
        continue;
      }
      const x = iso(a.t0 + c.h * 1000);
      Object.assign(p, { [`${key}.x0`]: x, [`${key}.x1`]: x, [`${key}.y0`]: c.lo, [`${key}.y1`]: c.hi,
                         [`${key}.line.color`]: color, [`${key}.visible`]: true });
    }
    return p;
  }

  // The strip: every ticked security over the whole press conference, as its change since it began. Redrawn only when
  // the ticked set changes; the line pointed at or clicked stands out here too.
  function drawStrip() {
    const key = st.slots.join('|');
    if (key !== st.strip) {
      st.strip = key;
      const lines = [];
      let hi = 0, lo = 0;  // bp since the start, over every line drawn
      st.slots.forEach((sym, k) => {
        const base = sym ? S[sym].began : null;
        if (!base) return;
        const y = rebase(S[sym].mid, base);
        for (const v of y) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        lines.push({ sym, k, y });
      });
      hi += (hi - lo) * 0.35;  // headroom: the answers' tags sit along the top
      sLines.replaceChildren(...lines.map((l) => {
        const path = document.createElementNS(sLines.namespaceURI, 'path');
        path.dataset.sym = l.sym;
        path.setAttribute('stroke', M.palette[l.k]);
        path.setAttribute('d', stripPath(S[l.sym].t, l.y, M.view[0], M.view[1], lo, hi, SW, SH));
        return path;
      }));
    }
    const em = emphasised();
    for (const path of sLines.children) path.setAttribute('opacity', em && path.dataset.sym !== em ? 0.25 : 1);
  }

  function stripWindow() {  // the stretch of the press conference the chart is showing
    const a = Math.min(Math.max(sx(st.range[0]), 0), SW), b = Math.min(Math.max(sx(st.range[1]), 0), SW);
    sWin.setAttribute('x', a);
    sWin.setAttribute('width', Math.max(b - a, 2));
  }

  function redraw(range) {  // the lines and the layout in one pass
    const tr = traces();  // first: fitY reads st.lines
    st.range = range;
    stripWindow();
    return P.update(gd, tr, layout(range), st.slots.map((_, k) => k)).then(repoint);
  }

  function pan(range, more) {  // the same answer, another stretch of it
    st.range = range;
    stripWindow();
    return P.relayout(gd, Object.assign({ 'xaxis.range': range.map(iso), 'yaxis.range': fitY(range) }, more))
      .then(repoint);
  }

  function header() {
    const a = ans();
    whatEl.textContent = a.label + (a.asker ? ` · to ${a.asker}` : '');
    subEl.textContent = st.zero === 'start'
      ? `Change since the start of the press conference (${M.began_et} ET), in basis points. This answer's first `
        + `word: ${a.et} ET ${M.u_text}`
      : `Change since its first word (${a.et} ET ${M.u_text}), in basis points`;
    followEl.hidden = st.follow;
    ptHead.title = `Each line's height at the time under the mouse: its change since ${M.zeros[st.zero]}`;
    for (const b of zeroEl.querySelectorAll('button')) {
      b.classList.toggle('on', b.dataset.zero === st.zero);
      b.setAttribute('aria-pressed', b.dataset.zero === st.zero ? 'true' : 'false');
    }
  }

  function fillTable() {
    for (const sym of M.symbols) {
      const r = row[sym], k = st.slots.indexOf(sym), far = M.so_far[sym][st.i];
      r.el.classList.toggle('on', k >= 0);
      r.el.classList.toggle('focus', st.focus === sym);
      r.box.checked = k >= 0;
      r.sw.style.background = k >= 0 ? M.palette[k] : '';
      r.sf.textContent = far === null ? '—' : fmtBp(far);
      for (const c of M.moves[sym][st.i]) {
        const el = r.hz[c.h];
        if (!el) continue;
        el.textContent = c.text;
        el.title = c.tip;
        el.className = 'n hz' + (c.grey ? ' grey' : c.flag ? ' flag' : c.faint ? ' faint' : '');
      }
    }
  }

  function detail() {  // the clicked security's moves card (app.py's own, with the ranges in cents)
    detailEl.hidden = st.focus === null;
    detailEl.innerHTML = st.focus === null ? '' : M.cards[st.focus][st.i];
  }

  function mark() {  // the shown answer's card in the transcript
    for (const c of col.querySelectorAll('.answer.selected')) c.classList.remove('selected');
    const card = col.querySelector(`.answer[data-i="${st.i}"]`);
    if (card) card.classList.add('selected');
  }

  function refresh(range) {
    header();
    fillTable();
    detail();
    mark();
    drawStrip();
    return redraw(range);
  }

  function show(i, range) {  // answer i on the chart and in the table
    st.i = i;
    return refresh(range);
  }

  function seek(t) {  // play from t seconds into the recording
    audio.currentTime = t;
    audio.play().then(() => { audioNote.hidden = true; }, (err) => {
      if (err.name === 'AbortError') return;  // cut short by the next click
      console.warn('fedtape: audio did not start', err);
      audioNote.hidden = false;
    });
  }

  // Pick an answer. With play, the audio starts at its first word (first, inside the click itself, so the redraw
  // doesn't keep it waiting) and the chart goes on following it; without, the chart shows the answer and stays there.
  function select(i, play) {
    st.follow = !!play;
    if (play) {
      st.hold = i;
      seek(M.answers[i].t_start);
      if (narrow.matches) side.scrollIntoView({ block: 'start', behavior: 'smooth' });  // stacked: the chart is on top
    }
    return show(i, home(i));
  }

  function resume() {  // follow the audio again: the answer on air, with the word playing in view
    st.follow = true;
    if (st.cursor === null) return show(st.i, home(st.i));
    const i = answerOnAir(M.answers, st.cursor, st.hold, M.hold_ms), h = home(i);
    return show(i, followRange(h[0], h[1], 0, 0, false, st.cursor));
  }

  function tick(sym, on) {
    const next = tickSlots(st.slots, sym, on);
    capNote.hidden = next !== null;
    if (next === null) {  // every colour is taken: say so and leave the box unticked
      row[sym].box.checked = false;
      return null;
    }
    st.slots = next;
    if (!on && st.focus === sym) st.focus = null;
    return refresh(st.range);
  }

  function focus(sym) {  // click a name: its line stands out, its ranges are drawn, its card is shown; again: undone
    if (st.focus === sym) st.focus = null;
    else {
      if (!drawn(sym)) {
        const next = tickSlots(st.slots, sym, true);
        capNote.hidden = next !== null;
        if (next === null) return null;
        st.slots = next;
      }
      st.focus = sym;
    }
    return refresh(st.range);
  }

  function setZero(zero) {  // measure the lines from somewhere else: the same answer, the same stretch of it
    if (zero === st.zero || (zero !== 'start' && zero !== 'answer')) return null;
    st.zero = zero;
    return refresh(st.range);
  }

  function hover(sym) {
    if (st.hover === sym) return;
    st.hover = sym;
    drawStrip();
    P.restyle(gd, emphasis(), st.slots.map((_, k) => k));
  }

  function wallAt(e) {  // the time under the mouse, or null outside the plot area
    const xa = gd._fullLayout.xaxis, px = e.clientX - gd.getBoundingClientRect().left - xa._offset;
    return px < 0 || px > xa._length ? null : Math.round(xa.p2c(px));
  }

  // Every line's height at the time pointed at (so measured from the chart's zero), in the table's last column. Its
  // heading says "at", so it can't be read as one of the horizon columns beside it (review 2026-12-16).
  function pointer(wall) {
    ptHead.textContent = wall === null ? 'pointer' : `at ${relLabel(Math.round((wall - ans().t0) / 1000))}`;
    for (const sym of M.symbols) {
      const base = wall === null ? null : baseOf(sym);
      row[sym].pt.textContent = base ? fmtBp(bp(standing(S[sym].t, S[sym].mid, wall), base)) : '–';
    }
  }

  // The pointer column again, for where the mouse is now: the chart can move under a mouse that doesn't (review
  // 2026-12-16).
  function repoint() {
    pointer(mouseX === null ? null : wallAt({ clientX: mouseX }));
  }

  function toOpening() {  // the opening statement's own view, unless that is what is showing
    const h = home(0);
    return st.i === 0 && st.range[0] === h[0] && st.range[1] === h[1] ? null : show(0, h);
  }

  // sync.js moved the highlight to `w` ({ wall, label }, null for no word): both cursors and the short Now line go to
  // it, and a chart that is following goes to the answer on air (or turns the page of a long one).
  function onWord(w) {
    const wall = w ? w.wall : null;
    if (wall === st.cursor) return;  // already there: at the start, when no word has been spoken yet
    st.cursor = wall;
    if (wall === null) {
      nowEl.textContent = '';
      sCur.setAttribute('visibility', 'hidden');
      P.relayout(gd, { 'shapes[0].visible': false });
      // nothing is highlighted before the first word: a chart that is following has no word to go to
      if (st.follow && st.range && audio.currentTime < M.answers[0].t_start) toOpening();
      return;
    }
    nowEl.textContent = `${w.label ? w.label + ' · ' : ''}${etClock(wall)} ET`;
    sCur.setAttribute('x1', sx(wall));
    sCur.setAttribute('x2', sx(wall));
    sCur.setAttribute('visibility', 'visible');
    const x = iso(wall), p = { 'shapes[0].x0': x, 'shapes[0].x1': x, 'shapes[0].visible': true };
    if (st.follow && st.range) {
      const i = answerOnAir(M.answers, wall, st.hold, M.hold_ms), h = home(i);
      const range = followRange(h[0], h[1], st.range[0], st.range[1], i === st.i, wall);
      if (range && i === st.i) return pan(range, p);
      if (range) {
        P.relayout(gd, p);
        return show(i, range);
      }
    }
    return P.relayout(gd, p);
  }

  function start() {
    const el = typeof getElement === 'function' ? getElement(M.plot) : null;
    audio = typeof getHtmlElement === 'function' ? getHtmlElement(F.audio) : null;
    col = document.querySelector('.ft-col');
    side = document.querySelector('.ft1-side');
    tableEl = document.querySelector('.ft1-table');
    stripEl = document.querySelector('.ft1-strip');
    if (!el || !el.Plotly || !el.$el || !el.$el._fullLayout || !audio || !col || !side || !tableEl || !stripEl) {
      return false;
    }
    gd = el.$el;
    P = el.Plotly;
    whatEl = side.querySelector('.ft1-what');
    subEl = side.querySelector('.ft1-sub');
    followEl = side.querySelector('.ft1-follow');
    zeroEl = side.querySelector('.ft1-zero');
    detailEl = side.querySelector('.ft1-detail');
    capNote = side.querySelector('[data-cap]');
    audioNote = side.querySelector('[data-audio]');
    sLines = stripEl.querySelector('.ft1-slines');
    sWin = stripEl.querySelector('.ft1-swin');
    sCur = stripEl.querySelector('.ft1-scur');
    ptHead = tableEl.querySelector('[data-pt]');
    nowEl = document.querySelector('.ft1-now');
    narrow = window.matchMedia(F.narrow);
    for (const sym of M.symbols) {
      const t = M.series[sym].t.map((v) => v + M.t_ref);
      S[sym] = { t, x: t.map(iso), mid: M.series[sym].mid };
      S[sym].began = standing(t, S[sym].mid, M.on_air[0]);  // its midpoint when the press conference went on air
      const r = tableEl.querySelector(`.ft1-row[data-sym="${sym}"]`), hz = {};
      for (const c of r.querySelectorAll('.hz')) hz[c.dataset.h] = c;
      row[sym] = { el: r, box: r.querySelector('input'), sw: r.querySelector('.ft1-sw'), hz,
                   sf: r.querySelector('.sf'), pt: r.querySelector('.pt') };
      row[sym].box.addEventListener('change', (e) => tick(sym, e.target.checked));
      r.querySelector('.ft1-name').addEventListener('click', () => focus(sym));
      r.addEventListener('mouseenter', () => hover(sym));
      r.addEventListener('mouseleave', () => hover(null));
    }
    st.slots = firstSlots(M.symbols, M.cap);

    col.addEventListener('click', (e) => {
      const b = e.target.closest('.ft1-play');
      if (b) select(+b.dataset.i, true);
    });
    followEl.addEventListener('click', resume);
    zeroEl.addEventListener('click', (e) => {
      const b = e.target.closest('[data-zero]');
      if (b) setZero(b.dataset.zero);
    });
    // The strip is a timeline: a click on an answer plays it from its first word, a click anywhere else plays from
    // that moment. Either way the chart follows.
    stripEl.addEventListener('click', (e) => {
      const box = stripEl.getBoundingClientRect();
      const wall = Math.round(M.view[0] + (e.clientX - box.left) / box.width * (M.view[1] - M.view[0]));
      const i = answerAt(M.answers, wall);
      if (i >= 0) return select(i, true);
      st.follow = true;
      st.hold = null;
      header();
      seek(Math.max((wall - F.et_offset_ms - F.air_t0_ms) / 1000, 0));
      // before the first word no word will be highlighted for the chart to follow (review 2026-12-16)
      return wall < M.answers[0].t0 ? toOpening() : null;
    });
    // Plotly re-sends a click it didn't turn into a zoom: one on another answer's band picks that answer
    gd.addEventListener('click', (e) => {
      const wall = wallAt(e), i = wall === null ? -1 : answerAt(M.answers, wall);
      if (i >= 0 && i !== st.i) select(i, true);
    });
    let queued = false;
    gd.addEventListener('mousemove', (e) => {
      mouseX = e.clientX;
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; repoint(); });
    });
    gd.addEventListener('mouseleave', () => { mouseX = null; repoint(); });
    // The reader's own zoom (ours sets 'xaxis.range' whole): the chart stays where they put it, so following stops
    gd.on('plotly_relayout', (e) => {
      if (!('xaxis.range[0]' in e)) return;
      st.range = [parseWall(e['xaxis.range[0]']), parseWall(e['xaxis.range[1]'])];
      st.follow = false;
      followEl.hidden = false;
      stripWindow();
      P.relayout(gd, { 'yaxis.range': fitY(st.range),
                       'xaxis.ticktext': tickText(relTicks(ans().t0, M.horizons, M.view[1]), st.range) })
        .then(repoint);
    });
    gd.on('plotly_doubleclick', resume);
    const dialog = document.querySelector('.ft1-dialog');
    document.querySelector('.ft1-help').addEventListener('click', () => dialog.showModal());
    dialog.querySelector('.ft1-close').addEventListener('click', () => dialog.close());
    document.addEventListener('fedtape:word', (e) => onWord(e.detail));
    show(0, home(0));  // the opening statement, until the audio says otherwise
    onWord(window.FT_sync.word());
    return true;
  }

  function init(tries) {  // NiceGUI mounts the page's elements, and plotly.js draws the chart, after this script runs
    if (!start() && tries > 0) setTimeout(() => init(tries - 1), 100);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => init(300));
  else init(300);
  window.FT1_page = { select, resume, tick, focus, zero: setZero,
                      state: () => ({ i: st.i, slots: st.slots.slice(), focus: st.focus, range: st.range,
                                      cursor: st.cursor, follow: st.follow, lines: st.lines.map((l) => l.sym),
                                      zero: st.zero }) };
})();
