// Gate 8 live check for the replay page (app.py). Open http://127.0.0.1:8080/, click the page once (so the browser
// lets audio play), then paste this into the console. It drives the real page with the real Plotly and the
// real audio (tests/test_onechart.py runs the same code on a fake page, tests/onechart_page.js) and returns what it
// saw; `errors` must be empty. It takes about half a minute.
//   0. "Zero at" the start of the press conference (the default): on every answer each line crosses the first word at
//      the table's "so far" and changes from there by the table's cell; then the switch, by its button
//   1. zero at the answer's first word, every answer: its view, its strips, "so far", and for every security drawn the
//      LINE at each horizon reads the table's cell; the timeline strip's window sits where the chart is looking
//   2. colours: unticking frees one colour and the others keep theirs; ticking takes the lowest free one; the strip
//      draws the same securities in the same colours
//   3. clicking a name: that line stands out, its ranges are drawn, its card is shown
//   4. play an answer: the audio starts at its first word, the chart stays on it, both cursors sit on the word
//   5. following: the chart goes to the answer on air, stays on it through the next question, stops when the reader
//      zooms, and "Back to the current word" follows again; a long answer turns its pages
//   6. a click on the strip plays from there
//   7. review 2026-12-16: the time axis has ticks before the first word; the pointer column is read again when the
//      chart moves under a still mouse; a strip click before the first word sends a following chart to the opening
(async () => {
  const P = window.FT1_page, M = window.FT1, F = window.FT, gd = document.querySelector('.js-plotly-plot');
  const Plotly = getElement(M.plot).Plotly;
  const audio = document.querySelector('audio'), out = { errors: [], cells: 0, worst_bp: 0 };
  const strip = document.querySelector('.ft1-strip'), win = strip.querySelector('.ft1-swin');
  const cur = strip.querySelector('.ft1-scur'), followEl = document.querySelector('.ft1-follow');
  const bad = (m) => { if (out.errors.length < 20) out.errors.push(m); };
  const iso = (w) => new Date(w).toISOString().slice(0, 23);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const num = (s) => parseFloat(s.replace('−', '-').replace(/[()]/g, ''));
  const fmt = (v) => { const s = Math.abs(v).toFixed(1); return s === '0.0' ? s : (v > 0 ? '+' : '−') + s; };
  const row = (sym) => document.querySelector(`.ft1-row[data-sym="${sym}"]`);
  const sx = (w) => Math.round((w - M.view[0]) / (M.view[1] - M.view[0]) * 1000 * 100) / 100;
  const home = (i) => [M.answers[i].t0 - M.lead_s * 1000, M.answers[i].t0 + M.tail_s * 1000];
  const audioAt = (wall) => (wall - F.et_offset_ms - F.air_t0_ms) / 1000;
  const range = () => JSON.stringify(gd.layout.xaxis.range);
  const wordWall = () => {
    const w = document.querySelector('.w.now');
    return w ? F.air_t0_ms + Math.round(parseFloat(w.dataset.t) * 1000) + F.et_offset_ms : null;
  };
  const lineAt = (k, x) => {  // the drawn line's value standing at x (x strings sort by time)
    const xs = gd.data[k].x, ys = gd.data[k].y;
    let i = -1;
    while (i + 1 < xs.length && xs[i + 1] <= x) i++;
    return ys[Math.max(i, 0)];
  };
  audio.muted = true;
  audio.pause();
  const zeroBtn = (z) => document.querySelector(`.ft1-zero button[data-zero="${z}"]`);
  out.start = { i: P.state().i, follow: P.state().follow, slots: P.state().slots, zero: P.state().zero };
  if (out.start.zero !== M.zero || zeroBtn(M.zero).getAttribute('aria-pressed') !== 'true') bad('zero: not the default');

  out.worst_from_start_bp = 0;  // 0: measured from the start of the press conference (the default)
  if (P.state().zero !== 'start') zeroBtn('start').click();
  for (let i = 0; i < M.answers.length; i++) {
    await P.select(i, false);
    const a = M.answers[i], s = P.state();
    if (gd.layout.xaxis.range[0] !== iso(home(i)[0])) bad(`from the start, answer ${i}: x range`);
    for (const sym of M.symbols) {
      const k = s.slots.indexOf(sym);
      if (k < 0) continue;
      const at0 = lineAt(k, iso(a.t0));
      if (Math.abs(at0 - M.so_far[sym][i]) > 0.0051) bad(`from the start, answer ${i} ${sym}: the line is not at "so far" at the first word`);
      for (const c of M.moves[sym][i]) {
        if (c.lo === null) continue;
        const gap = Math.abs(lineAt(k, iso(a.t0 + c.h * 1000)) - at0 - num(c.text));
        out.worst_from_start_bp = Math.max(out.worst_from_start_bp, Math.round(gap * 1000) / 1000);
        if (gap > 0.12) bad(`from the start, answer ${i} ${sym} +${c.h}: the line's change is not the cell`);
      }
    }
  }
  const last = gd.layout.yaxis.range;
  if (!(last[1] < 0)) bad('from the start: zero is kept in view on the closing remark');
  zeroBtn('answer').click();  // the other zero, by its button: sections 1 to 3 read the lines against the cells
  await sleep(100);
  if (P.state().zero !== 'answer' || zeroBtn('answer').getAttribute('aria-pressed') !== 'true') bad('zero: the switch');
  if (document.querySelector('.ft1-sub').textContent.indexOf('Change since its first word') !== 0) bad('zero: the line under the title');

  for (let i = 0; i < M.answers.length; i++) {  // 1
    await P.select(i, false);
    const a = M.answers[i], s = P.state();
    if (range() !== JSON.stringify(home(i).map(iso))) bad(`answer ${i}: x range`);
    if (s.follow || followEl.hidden) bad(`answer ${i}: shown without playing, yet following`);
    if (+win.getAttribute('x') !== sx(home(i)[0])) bad(`answer ${i}: strip window`);
    const sh = gd.layout.shapes;
    if (!(sh[1].visible && sh[1].x0 === iso(a.t0) && sh[1].x1 === iso(a.end))) bad(`answer ${i}: band`);
    if (!(sh[2].visible && sh[2].x0 === iso(a.t0 - M.u_ms) && sh[2].x1 === iso(a.t0 + M.u_ms))) bad(`answer ${i}: strip`);
    if (document.querySelectorAll('.answer.selected').length !== 1) bad(`answer ${i}: selected card`);
    for (const sym of M.symbols) {
      const k = s.slots.indexOf(sym), far = M.so_far[sym][i];
      if (row(sym).querySelector('.sf').textContent !== (far === null ? '—' : fmt(far))) bad(`answer ${i} ${sym}: so far`);
      M.moves[sym][i].forEach((c) => {
        const el = row(sym).querySelector(`.hz[data-h="${c.h}"]`);
        if (el.textContent !== c.text || el.title !== c.tip) bad(`answer ${i} ${sym} +${c.h}: cell`);
        if (k < 0 || c.lo === null) return;
        const gap = Math.abs(lineAt(k, iso(a.t0 + c.h * 1000)) - num(c.text));
        out.cells++;
        out.worst_bp = Math.max(out.worst_bp, Math.round(gap * 1000) / 1000);
        if (gap > 0.056) bad(`answer ${i} ${sym} +${c.h}: line ${lineAt(k, iso(a.t0 + c.h * 1000))} vs cell ${c.text}`);
      });
      if (k >= 0 && Math.abs(lineAt(k, iso(a.t0))) > 1e-9) bad(`answer ${i} ${sym}: the line isn't 0 at the first word`);
    }
  }

  const [s0, s1, s2] = M.symbols;  // 2
  const paths = () => [...strip.querySelectorAll('.ft1-slines path')].map((p) => `${p.dataset.sym} ${p.getAttribute('stroke')}`);
  const wanted = () => P.state().slots.map((sym, k) => (sym ? `${sym} ${M.palette[k]}` : null)).filter(Boolean);
  if (JSON.stringify(paths()) !== JSON.stringify(wanted())) bad('strip: lines at the start');
  await P.tick(s1, false);
  let sl = P.state().slots;
  if (sl[0] !== s0 || sl[1] !== null || sl[2] !== s2) bad('untick moved another colour');
  if (gd.data[1].visible !== false || gd.data[0].visible !== true) bad('untick: lines');
  if (row(s1).querySelector('input').checked || row(s1).classList.contains('on')) bad('untick: row');
  if (JSON.stringify(paths()) !== JSON.stringify(wanted())) bad('strip: lines after an untick');
  await P.tick(s0, false);
  await P.tick(s1, true);
  sl = P.state().slots;
  if (sl[0] !== s1 || sl[1] !== null || sl[2] !== s2) bad('tick did not take the lowest free colour');
  if (row(s1).querySelector('.ft1-sw').style.background === row(s2).querySelector('.ft1-sw').style.background) bad('two rows share a colour');
  await P.tick(s0, true);
  if (JSON.stringify(paths()) !== JSON.stringify(wanted())) bad('strip: lines after ticking');
  out.slots_after = P.state().slots;

  await P.focus(s2);  // 3
  const k2 = P.state().slots.indexOf(s2), detail = document.querySelector('.ft1-detail');
  if (gd.data[k2].line.width !== 3 || gd.data[k2].opacity !== 1) bad('focus: the line does not stand out');
  if (gd.data.some((t, k) => t.visible && k !== k2 && t.opacity !== 0.25)) bad('focus: the others are not dimmed');
  if (detail.hidden || detail.querySelector('.mv-card').dataset.sym !== s2) bad('focus: card');
  out.whiskers = gd.layout.shapes.slice(3, 3 + M.whiskers).filter((w) => w.visible).length;
  if (out.whiskers !== M.moves[s2][M.answers.length - 1].filter((c) => c.lo !== null).length) bad('focus: whiskers');
  await P.focus(s2);
  if (!detail.hidden || gd.data[k2].line.width !== 2) bad('focus: clicking again did not undo it');
  zeroBtn('start').click();  // back to the default for the rest: playing and following don't depend on the zero
  await sleep(100);
  if (P.state().zero !== 'start') bad('zero: back to the start');

  await P.select(5, true);  // 4
  await sleep(1500);
  const a5 = M.answers[5];
  out.play = { paused: audio.paused, t: audio.currentTime, now: document.querySelector('.ft1-now').textContent,
               i: P.state().i, follow: P.state().follow };
  if (audio.paused || audio.currentTime < a5.t_start || audio.currentTime > a5.t_start + 3) bad('play: audio');
  if (P.state().i !== 5 || !P.state().follow || !followEl.hidden) bad('play: the chart left the picked answer');
  if (range() !== JSON.stringify(home(5).map(iso))) bad('play: x range');
  if (wordWall() === null || gd.layout.shapes[0].x0 !== iso(wordWall()) || !gd.layout.shapes[0].visible) bad('play: cursor');
  if (cur.getAttribute('visibility') !== 'visible' || +cur.getAttribute('x1') !== sx(wordWall())) bad('play: strip cursor');
  if (!out.play.now.startsWith(a5.label + ' · ')) bad('play: Now line');

  audio.currentTime = M.answers[7].t_start + 20;  // 5: the audio moves on, as the player's own scrubber would
  await sleep(1500);
  if (P.state().i !== 7 || range() !== JSON.stringify(home(7).map(iso))) bad('follow: not on the answer on air');
  if (document.querySelector('.ft1-what').textContent.indexOf(M.answers[7].label) !== 0) bad('follow: title');
  audio.currentTime = audioAt(M.answers[8].t0 - 4000);  // the question before answer 8
  await sleep(1500);
  const r7 = gd.layout.xaxis.range.slice(), w7 = iso(wordWall());
  out.question = { i: P.state().i, range: r7, word: w7 };
  if (P.state().i !== 7 || !(r7[0] <= w7 && w7 <= r7[1])) bad('follow: a question is not watched on the answer before it');
  const z0 = M.answers[7].t0, zoom = [iso(z0), iso(z0 + 30000)];
  await Plotly.relayout(gd, { 'xaxis.range[0]': zoom[0], 'xaxis.range[1]': zoom[1] });  // as a drag-zoom reports itself
  if (P.state().follow || followEl.hidden) bad('zoom: still following');
  audio.currentTime = M.answers[10].t_start + 5;
  await sleep(1500);
  if (P.state().i !== 7 || range() !== JSON.stringify(zoom)) bad('zoom: the chart moved while the reader had it');
  followEl.click();
  await sleep(300);
  if (P.state().i !== 10 || !P.state().follow || !followEl.hidden) bad('back to the current word: not following');
  if (range() !== JSON.stringify(home(10).map(iso))) bad('back to the current word: x range');
  await P.select(0, true);
  await sleep(500);
  audio.currentTime = M.answers[0].t_start + 132.5;
  await sleep(6000);
  const r0 = gd.layout.xaxis.range.slice(), w0 = iso(wordWall());
  out.page = { i: P.state().i, range: r0, word: w0, width_s: (Date.parse(r0[1] + 'Z') - Date.parse(r0[0] + 'Z')) / 1000 };
  if (P.state().i !== 0 || r0[0] === iso(home(0)[0]) || !(r0[0] <= w0 && w0 <= r0[1])) bad('long answer: no page turn');
  if (out.page.width_s !== M.lead_s + M.tail_s) bad('long answer: the page changed width');

  const box = strip.getBoundingClientRect(), a12 = M.answers[12];  // 6
  const xOf = (wall) => box.left + (wall - M.view[0]) / (M.view[1] - M.view[0]) * box.width;
  strip.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: xOf((a12.t0 + a12.end) / 2), clientY: box.top + 10 }));
  await sleep(1500);
  out.strip_click = { i: P.state().i, t: audio.currentTime, want: a12.t_start };
  if (P.state().i !== 12 || audio.currentTime < a12.t_start || audio.currentTime > a12.t_start + 3) bad('strip: click on an answer');
  const a3 = M.answers[3], q = a3.t0 - 8000;  // in the question before answer 3 (a strip pixel is about 3 s)
  strip.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: xOf(q), clientY: box.top + 10 }));
  await sleep(1500);
  out.strip_seek = { i: P.state().i, t: audio.currentTime, want: audioAt(q) };
  if (audio.currentTime < audioAt(q) - 1.5 || audio.currentTime > audioAt(q) + 3.5 || P.state().i !== 2) bad('strip: click between answers');
  audio.pause();

  await P.select(5, false);  // 7
  await sleep(300);
  const tt = gd.layout.xaxis.ticktext, z = tt.indexOf('0 s');
  out.ticks = tt.slice(0, 9);
  if (z !== 4 || tt[2] !== '−30 s' || gd.layout.xaxis.tickvals[3] !== iso(M.answers[5].t0 - 10000)) bad('ticks before the first word');
  const ptHead = document.querySelector('[data-pt]'), gbox = gd.getBoundingClientRect();
  const xa = () => gd._fullLayout.xaxis;  // read afresh: a redraw makes a new axis
  const pts = () => M.symbols.map((sym) => row(sym).querySelector('.pt').textContent).join(' ');
  const cx = gbox.left + xa()._offset + xa().c2p(M.answers[5].t0 + 30000);
  gd.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: cx, clientY: gbox.top + 100 }));
  // the column is drawn on the next animation frame, and a hidden or throttled tab has about one a second
  for (let k = 0; k < 50 && ptHead.textContent === 'pointer'; k++) await sleep(100);
  const p5 = pts(), h5 = ptHead.textContent;
  await P.select(6, false);  // the chart moves; the mouse doesn't
  await sleep(300);
  out.pointer = { at5: [h5, p5], at6: [ptHead.textContent, pts()], title: ptHead.title };
  const want6 = M.symbols.map((sym) => {
    const k = P.state().slots.indexOf(sym);
    return k < 0 ? null : fmt(lineAt(k, iso(Math.round(xa().p2c(cx - gbox.left - xa()._offset)))));
  });
  M.symbols.forEach((sym, n) => {
    if (want6[n] !== null && row(sym).querySelector('.pt').textContent !== want6[n]) bad(`pointer after a move: ${sym}`);
  });
  if (h5 !== 'at +30 s' || ptHead.textContent !== 'at +30 s' || p5 === pts()) bad('pointer column: heading or stale numbers');
  if (!ptHead.title.endsWith('since the start of the press conference')) bad('pointer heading: tooltip');
  gd.dispatchEvent(new MouseEvent('mouseleave', { bubbles: false }));
  await sleep(100);
  if (ptHead.textContent !== 'pointer') bad('pointer column: not cleared when the mouse left');

  const z10 = M.answers[10].t0;
  await P.select(10, false);
  await Plotly.relayout(gd, { 'xaxis.range[0]': iso(z10), 'xaxis.range[1]': iso(z10 + 20000) });
  await sleep(200);
  if (P.state().follow) bad('before the first word: the zoom did not stop following');
  strip.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: xOf(M.view[0] + 20000), clientY: box.top + 10 }));
  await sleep(800);
  audio.pause();
  out.before_first_word = { i: P.state().i, follow: P.state().follow, button_hidden: followEl.hidden, t: audio.currentTime };
  if (P.state().i !== 0 || !P.state().follow || !followEl.hidden || range() !== JSON.stringify(home(0).map(iso))) {
    bad('strip click before the first word: the chart is not on the opening statement');
  }
  return out;
})();
