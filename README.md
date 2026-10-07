# fedtape

FOMC press-conference words pinned to second-level market moves. Analysis and education only — not investment advice.

v0: the Sep 16, 2026 press conference, TLT (long-term Treasuries) and IEF (mid-term Treasuries). Plan and gates: [data/plans/fedtape-v0-plan.md](data/plans/fedtape-v0-plan.md) (earlier versions in `data/plans/archive/`).

Setup: `uv sync`, then copy `.env.example` to `.env` and fill in keys. Run anything that needs keys with `uv run --env-file .env ...`.

Tests: `uv run pytest`. CI runs them on every PR and push to main, but `data/raw` and `data/derived` aren't in git, so the tests that need the real files skip there; run them locally before each PR. Mutation testing (do the tests fail when the code breaks?): `uv run python tools/mutate.py` runs every one-line mutant in `tools/mutants.py` against copies outside the repo, about 6 minutes; add mutants for new code as you write its tests.

Replay page: `uv run python app.py`, then open http://127.0.0.1:8080. It reads `data/derived/<date>/` and the raw `audio.wav`, and makes no network calls. Click any answer to hear it from its first word and see what each fund's price did 10, 30, 60 and 120 s later. During playback the word being spoken is highlighted, a cursor on each chart marks it, and the Now line shows its time (ET and UTC); all of that runs in the browser (`sync.js`). Its tests (`tests/test_sync_js.py`) run under node and skip if node isn't installed; the live check is `tools/gate6b_check.js`.

Known limits (v0):
- Prices are IEX-only (one exchange), from IEX HIST. Data provided for free by IEX. By accessing or using IEX Historical Data, you agree to the [IEX Historical Data Terms of Use](https://www.iex.io/legal/hist-data-terms).
- The main price is the midpoint of IEX's own best bid and offer, not the national best bid and offer (NBBO). It equals the NBBO midpoint whenever IEX's spread is 1 cent (95.6% of the time the Sep 16 press conference was on air), unless the NBBO is locked or crossed; moves where IEX's spread is wider are flagged `wide`. Price-eligible IEX trades are shown alongside (`bars.py`).
- IEX serves HIST files only for the trailing twelve months, so keep `data/raw/<date>/` backed up: `fetch` can't get the Sep 16 file after about Sep 2027.
- The IEX decode stops reading at 4:00:10 PM ET by IEX's own clock (`read_until_utc_ns` in `iex_decode_stats.json`; the capture file's clock runs 37 s ahead), so a trade break IEX sends later that day is not applied. Breaks are rare (none in the window on Sep 16).

On Windows with Smart App Control on, create the environment with Python's standard launcher first, then let uv fill it
(uv's own launcher is unique per path, has no reputation, and gets blocked):

```
<uv's python 3.11>\python.exe -m venv .venv --without-pip
uv sync
```
