// Gate 6b live check for the replay page (app.py, sync.js and onechart.js). Paste into the browser console (or the in-app browser's
// JS tool, prefixed with `await`) AFTER one real click on the page: browsers only allow play() after a user gesture.
// It recomputes everything from the page itself (data-t, data-now, window.FT), independently of the scripts' own code.
//  1. Seeks: for every chair answer, pause and seek to its first word and to 6 random points inside it; each time the
//     highlighted word must be the one at currentTime (its data-t <= currentTime < the next word's), the chart's
//     cursor and the timeline strip's must sit at that word's time, and the Now lines must print its label and ET
//     (sync.js's own, not displayed, its UTC too: Gate 6b-1's "the cursor UTC equals that word's UTC time").
//  2. Playback: play 3 answers for PLAY_S seconds each, sampling every 50 ms: is the highlight on the word at
//     currentTime (if not, how late is it), and do the cursors and the Now lines agree with the highlight? Meanwhile every
//     websocket frame in either direction is logged, then 30 s more of playback with no click (Gate 6b-2: none over
//     10 kB during playback; nothing on this page sends anything, so there should be no message at all).
//  3. Page turn: play the opening statement across the right edge of its answer view; the chart must turn the page.
//  4. Follow: a wheel on the transcript during playback stops following and shows the button; the button brings the
//     word back into view; a scroll key on an answer's play button stops following, one in the chart's column doesn't.
// "Highlighted" means sync.js's rule: the last word whose data-t <= currentTime + FT_sync.early_s (2 ms).
// Timings in a hidden or throttled tab (the in-app browser pane) are upper bounds. It runs about 3 minutes: in the
// in-app browser's JS tool (45 s per call) start it as `window.__gate6b = <this script>`, then `await window.__gate6b`.
(async () => {
  const PLAY_S = 15, PICKS = ['Answer 3', 'Answer 10', 'Answer 13'];
  const audio = getHtmlElement(window.FT.audio);
  const wasMuted = audio.muted;
  audio.muted = true;  // it plays a few minutes of audio in bits; muting doesn't change the timing
  try {  // whatever happens, the audio is unmuted at the end
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const once = (type, ms) => new Promise((resolve) => {
      const f = () => { audio.removeEventListener(type, f); resolve(true); };
      audio.addEventListener(type, f);
      setTimeout(() => { audio.removeEventListener(type, f); resolve(false); }, ms);
    });
    const spans = Array.from(document.querySelectorAll('.w[data-t]'));
    const ts = spans.map((s) => parseFloat(s.dataset.t));
    const early = window.FT_sync.early_s;  // sync.js lights a word this far (2 ms) ahead: a seek can land a hair short
    const at = (t) => { let lo = 0, hi = ts.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (ts[m] <= t + early) { k = m; lo = m + 1; } else hi = m - 1; } return k; };
    const fps = await new Promise((r) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 < 1000) requestAnimationFrame(f); else r(n); }; requestAnimationFrame(f); });
    const tab = { visible: document.visibilityState, focused: document.hasFocus(), animation_frames_per_s: fps };  // timings are upper bounds unless visible at ~60
    const expect = (k) => {  // what the page should show for word k, recomputed here
      const ms = window.FT.air_t0_ms + Math.round(ts[k] * 1000), wall = new Date(ms + window.FT.et_offset_ms);
      const h = wall.getUTCHours(), p2 = (v) => String(v).padStart(2, '0');
      return { utc: new Date(ms).toISOString().slice(11, 23), x: wall.toISOString().slice(0, 23),
               et: `${h % 12 || 12}:${p2(wall.getUTCMinutes())}:${p2(wall.getUTCSeconds())} ${h < 12 ? 'AM' : 'PM'}`,
               label: spans[k].closest('[data-now]').dataset.now };
    };
    const M = window.FT1, el = getElement(M.plot), gd = el.$el, strip = document.querySelector('.ft1-scur');
    const cursor = () => gd.layout.shapes[0];
    const stripX = (x) => (Date.parse(x + 'Z') - M.view[0]) / (M.view[1] - M.view[0]) * 1000;  // the strip is 1000 units wide
    const nowText = (which) => document.querySelector(`#c${window.FT.now} .${which}`).textContent;
    const name = (card) => card.querySelector('.ft1-play').lastChild.textContent;  // after the icon
    const shown = () => { const on = document.querySelectorAll('.w.now'); return on.length === 1 ? spans.indexOf(on[0]) : (on.length ? -2 : -1); };
    const agree = (k) => {  // both cursors and both Now lines show word k
      const c = cursor(), seen = strip.getAttribute('visibility') === 'visible';
      if (k < 0) return !c.visible && !seen && nowText('ft-now') === 'Now: —' && nowText('ft1-now') === '';
      const e = expect(k);
      return c.visible && c.x0 === e.x && c.x1 === e.x && seen && Math.abs(strip.getAttribute('x1') - stripX(e.x)) < 0.006
        && nowText('ft-now') === `Now: ${e.label} · ${e.et} ET ${window.FT.u_text} · ${e.utc} UTC`
        && nowText('ft1-now') === `${e.label} · ${e.et} ET`;
    };

    // 1. seeks
    const cards = Array.from(document.querySelectorAll('.answer'));
    const seeks = [];
    let seed = 6;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (const card of cards) {
      const words = Array.from(card.querySelectorAll('.a-body .w[data-t]')).map((s) => spans.indexOf(s));
      const first = words[0], last = words[words.length - 1];
      const lastEnd = last + 1 < ts.length ? ts[last + 1] : ts[last] + 1;
      const points = [ts[first]];
      for (let i = 0; i < 6; i++) points.push(ts[first] + rnd() * (lastEnd - ts[first]));
      for (const t of points) {
        audio.pause();
        const done = once('seeked', 3000);
        audio.currentTime = t;
        await done;
        await wait(40);
        const k = at(audio.currentTime), got = shown();
        seeks.push({ answer: name(card), t: +audio.currentTime.toFixed(3),
                     word: k, highlight_ok: got === k, rule_ok: ts[k] <= audio.currentTime + early && (k + 1 === ts.length || audio.currentTime + early < ts[k + 1]),
                     cursor_and_now_ok: agree(k), utc: k >= 0 ? expect(k).utc : null });
      }
    }
    const seekFails = seeks.filter((s) => !(s.highlight_ok && s.rule_ok && s.cursor_and_now_ok));

    // 2. playback, with every websocket frame logged
    const engine = window.socket.io.engine, frames = [];
    let lastClick = null;
    const size = (p) => (typeof p.data === 'string' ? p.data.length : p.data && p.data.byteLength) || 0;
    const log = (dir) => (p) => frames.push({ dir, type: p.type, bytes: size(p), at: performance.now(),
      after_click_ms: lastClick === null ? null : Math.round(performance.now() - lastClick),
      head: typeof p.data === 'string' ? p.data.slice(0, 60) : null });
    const onIn = log('in'), onOut = log('out');
    engine.on('packet', onIn);
    engine.on('packetCreate', onOut);
    const plays = [];
    for (const label of PICKS) {
      const card = cards.find((c) => name(c) === label);
      audio.pause();
      await wait(300);
      const clickAt = performance.now();
      lastClick = clickAt;
      card.querySelector('.ft1-play').click();
      await once('playing', 3000);
      const samples = [];
      while (performance.now() - clickAt < PLAY_S * 1000) {
        await wait(50);
        if (audio.paused) break;
        const t = audio.currentTime, k = at(t), got = shown();
        // late by the time since the word after the one shown began (1 word behind or several)
        const late = got === k ? 0 : got >= -1 && got < k ? Math.round((t - ts[got + 1]) * 1000) : null;
        samples.push({ ok: got === k, late_ms: late, agree: agree(got) });
      }
      const late = samples.filter((s) => !s.ok).map((s) => s.late_ms);
      plays.push({ answer: label, samples: samples.length, highlight_on_time: samples.length - late.length,
                   max_late_ms: late.length ? (late.includes(null) ? 'ahead or doubled' : Math.max(...late)) : 0,
                   cursor_and_now_agree: samples.filter((s) => s.agree).length, click_at: clickAt });
    }
    // and 30 s of playback with no click at all: the clean measure of what playback itself sends
    audio.pause();
    await wait(3000);
    lastClick = null;
    const quietFrom = frames.length;
    audio.play();
    await wait(30000);
    audio.pause();
    engine.off('packet', onIn);
    engine.off('packetCreate', onOut);
    const messages = frames.filter((f) => f.type === 'message');
    const quiet = frames.slice(quietFrom);
    plays.forEach((p) => delete p.click_at);

    // 3. page turn: from 130 s after the opening statement's first word (its view ends at +135 s), play 12 s
    const opening = cards[0], first = spans.indexOf(opening.querySelector('.a-body .w[data-t]'));
    opening.querySelector('.ft1-play').click();
    await wait(1000);
    audio.pause();
    const before = gd.layout.xaxis.range.slice();
    const done = once('seeked', 3000);
    audio.currentTime = ts[first] + 130;
    await done;
    audio.play();
    await wait(12000);
    audio.pause();
    await wait(100);
    const after = gd.layout.xaxis.range.slice(), cur = cursor().x0;
    const ms = (s) => Date.parse(String(s).replace(' ', 'T').slice(0, 23) + 'Z');
    const turned = after[0] !== before[0] && ms(after[0]) <= ms(cur) && ms(cur) <= ms(after[1])
      && Math.abs((ms(after[1]) - ms(after[0])) - (ms(before[1]) - ms(before[0]))) <= 2;

    // 4. follow (two-column layout only)
    let followCheck = 'skipped: stacked layout';
    if (!window.matchMedia(window.FT.narrow).matches) {
      const col = spans[0].closest('.ft-col'), pill = document.querySelector('.ft-follow');
      audio.play();
      await wait(1500);
      col.dispatchEvent(new WheelEvent('wheel', { deltaY: 400, bubbles: true }));
      col.scrollTop = 0;
      await wait(500);
      const stopped = window.FT_sync.state().following === false && !pill.hidden;
      pill.click();
      await wait(2500);
      const k = shown(), r = spans[k].getBoundingClientRect(), c = col.getBoundingClientRect();
      // keys: PageDown on an answer's play button (focus stays there after a click) scrolls the transcript, so it stops
      // following; ArrowDown in the chart's column doesn't (dispatched keys don't scroll, but sync.js judges the target)
      const back = window.FT_sync.state().following, hiddenAgain = pill.hidden;  // before the keys stop it again
      document.querySelector('.ft1-chart').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
      const chartKeyIgnored = window.FT_sync.state().following === true;
      col.querySelector('.ft1-play').dispatchEvent(new KeyboardEvent('keydown', { key: 'PageDown', bubbles: true }));
      const buttonKeyStops = window.FT_sync.state().following === false;
      followCheck = { stops_on_wheel_and_shows_button: stopped, button_brings_word_back: back && r.top >= c.top && r.bottom <= c.bottom,
                      button_hidden_again: hiddenAgain, chart_key_ignored: chartKeyIgnored, play_button_key_stops: buttonKeyStops };
      audio.pause();
    }

    // the cost of one cursor move on the chart, as onechart.js makes it (Gate 6b's budget: per word, not per frame)
    const t0 = performance.now(), x0 = cursor().x0;
    for (let i = 0; i < 20; i++) await el.Plotly.relayout(gd, { 'shapes[0].x0': x0, 'shapes[0].x1': x0 });
    const relayoutMs = +((performance.now() - t0) / 20).toFixed(1);

    return {
      seeks: { checked: seeks.length, passed: seeks.length - seekFails.length, fails: seekFails.slice(0, 10) },
      playback: plays,
      websocket: {  // engine.io frames: 'message' carries NiceGUI's traffic, 'ping'/'pong' are its empty keep-alives
        frames: frames.length, max_frame_bytes: Math.max(0, ...frames.map((f) => f.bytes)),
        messages: messages.map(({ dir, bytes, after_click_ms, head }) => ({ dir, bytes, after_click_ms, head })),
        playback_only: { seconds: 30, frames: quiet.length, messages: quiet.filter((f) => f.type === 'message').length,
                         types: [...new Set(quiet.map((f) => f.type))] },
      },
      tab,
      page_turn: { turned, before, after, cursor: cur },
      follow: followCheck,
      cursor_relayout_ms: relayoutMs,
    };
  } finally {
    audio.muted = wasMuted;
  }
})();
