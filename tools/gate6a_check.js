// Gate 6a live check for the replay page (app.py). Paste into the browser console (or the in-app browser's JS tool,
// prefixed with `await`) AFTER one real click anywhere on the page: browsers only allow play() after a user gesture.
// For every chair answer it clicks "Play answer", waits for playback, and records where playback started relative to
// the answer's first word (the first word span's data-t) and how long the click took to start the audio. Then it lists
// every resource the page loaded and whether any came from another origin. Gate 6a: start within 1 s of the first word,
// no network calls.
(async () => {
  const audio = getHtmlElement(window.FT.audio);
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const once = (type, ms) => new Promise((resolve) => {
    const f = () => { audio.removeEventListener(type, f); resolve(performance.now()); };
    audio.addEventListener(type, f);
    setTimeout(() => { audio.removeEventListener(type, f); resolve(null); }, ms);
  });
  const rows = [];
  for (const button of document.querySelectorAll('.answer button')) {
    const card = button.closest('.answer');
    const first = +card.querySelector('.a-body .w[data-t]').dataset.t;
    audio.pause();
    await wait(150);
    const started = performance.now();
    const playing = once('playing', 3000);
    button.click();
    const at = await playing;
    const t = audio.currentTime;
    await wait(300);
    rows.push({
      answer: card.querySelector('.a-head').innerText.split(' · ')[0],
      first_word_s: first,
      started_at_s: +t.toFixed(3),
      offset_s: +(t - first).toFixed(3),
      latency_ms: at === null ? null : Math.round(at - started),
      advancing: audio.currentTime > t,
    });
  }
  audio.pause();
  const resources = [performance.getEntriesByType('navigation')[0], ...performance.getEntriesByType('resource')];
  const external = resources.map((r) => r.name).filter((u) => new URL(u).origin !== location.origin);
  // a pass: playback started at the first word (within 1 s), within 1 s of the click, and kept going
  const ok = rows.filter((r) => r.latency_ms !== null && r.latency_ms < 1000 && Math.abs(r.offset_s) < 1 && r.advancing);
  return {
    answers: rows.length,
    passed: ok.length,
    max_abs_offset_s: Math.max(...rows.map((r) => Math.abs(r.offset_s))),
    max_latency_ms: Math.max(...rows.map((r) => r.latency_ms ?? Infinity)),
    resources: resources.length,
    external,
    rows,
  };
})();
