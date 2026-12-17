# fedtape

FOMC press-conference words pinned to second-level market moves. Analysis and education only — not investment advice.

v0 covers one event: the Federal Reserve's Sep 16, 2026 press conference (Chairman Warsh), against six bond funds.

| Fund | What it holds |
|---|---|
| SHY | 1–3 year Treasuries: the short end of the curve, the part most sensitive to Fed policy |
| IEF | 7–10 year Treasuries |
| TLT | 20+ year Treasuries |
| TIP | Inflation-protected Treasuries (TIPS) |
| LQD | Investment-grade corporate bonds |
| HYG | High-yield corporate bonds |

All six are iShares ETFs.

Every word of the official transcript gets a time in the Fed's audio. That audio time is tied to UTC through the clocks TV networks showed on screen while they aired the press conference. Each of the chair's 18 answers then shows what each fund's price did 10, 30, 60 and 120 seconds after the answer's first word, with the range those moves could take if the clock is off by up to its uncertainty.

The replay page plays the press conference next to one price chart. Every fund is a line on that chart, drawn as its change in basis points since the press conference began (or since the first word of the answer shown), so funds at different prices can be compared. A table beside it gives each fund's change after the answer on screen, and a timeline strip shows the whole press conference. The word being spoken is highlighted in the transcript, a cursor follows it on the chart and the strip, and the chart moves to the answer on air. Clicking an answer plays it from its first word.

Twenty seconds of the page, with sound, from the answer to Nick Timiraos at 2:52 PM ET. The Chair says "Inflation is the problem", and over those twenty seconds all six funds fall, TLT by 8.6 basis points. The vertical line on the chart is the word being spoken.

https://github.com/user-attachments/assets/93952174-21a2-4c2d-9a8c-0f564c0901f5


## Quick start

1. `uv sync` (Python 3.11; on Windows with Smart App Control on, see [Windows note](#windows-smart-app-control)).
2. Put the raw files in `data/raw/2026-09-16/` (see [Raw inputs](#raw-inputs)).
3. `uv run python build.py`

`build.py` checks every raw file against `data/raw/2026-09-16/MANIFEST.json` (size and sha256) and stops if any is missing, changed or unlisted. It then rebuilds `data/derived/2026-09-16/` step by step, which takes 15–20 minutes, almost all of it decoding the IEX file for the six funds. It writes `build_summary.json`: row counts, the chair's match rate, the anchor and every move to 4 decimals. It compares that summary with the committed reference, [data/summary/2026-09-16.json](data/summary/2026-09-16.json), made from the original build, and lists any difference. If everything matches, it starts the page at http://127.0.0.1:8080.

Other commands:

- `uv run python build.py check` checks the raw files only.
- `uv run python build.py --no-app` rebuilds and compares without starting the page.
- `uv run python app.py` serves the page from an existing build.

The page reads only `data/derived/<date>/` and the raw `audio.wav`, and makes no network calls.

## Raw inputs

`data/raw/` and `data/derived/` are git-ignored, for licensing and size. The repo tracks only `MANIFEST.json`, which holds each raw file's sha256, size, source and fetch time, and the public-domain transcript PDF.

| File | What it is | Where it comes from |
|---|---|---|
| `FOMCpresconf20260916.pdf` | Official transcript (public domain) | Tracked in git; `uv run python fetch.py transcript 2026-09-16` re-downloads it |
| `20260916_IEXTP1_TOPS1.6.pcap.gz` | IEX HIST TOPS 1.6 feed for the day, 13.4 GB | `uv run python fetch.py iex 2026-09-16`, free with no key. IEX serves HIST files only for the trailing 12 months, so until about Sep 2027 |
| `audio.wav`, `audio.clock.csv` | The federalreserve.gov player's audio, captured by WASAPI loopback (`record.py`), and its per-chunk clock log | A copy of the raw folder only. A new capture would be a different file, and the readings below are tied to this one |
| `anchor_readings.json` | Hand readings of the networks' on-screen clocks and of five landmark words ([tools/READING.md](tools/READING.md)) | A copy only |
| `headline_bounds.json` | X posts and Newsquawk headline times, used as a cross-check | A copy only |
| `youtube_start_test.json` | YouTube Data API live start and end times (Gate 0) | A copy, or `uv run --env-file .env pytest tests/test_youtube_start_time.py` with your own `YOUTUBE_API_KEY` in `.env` |
| `words.parquet`, `run.json`, `spotcheck.json` | The cached Whisper transcription, its settings, and the Gate 2 listening check | A copy only. Whisper (`transcribe.py`, ~17 min on CPU) isn't bit-for-bit reproducible across machines, so the build uses the logged words, as it does the hand readings |

`fetch.py` can replace the transcript and the IEX file, and their hashes must still match the manifest. Every file marked "a copy" above is attached to the GitHub release [`data-2026-09-16`](../../releases/tag/data-2026-09-16):

```
gh release download data-2026-09-16 --dir data/raw/2026-09-16
```

The release holds everything `build.py` needs except the IEX file, which `fetch.py` downloads.

## How it works

1. **Transcript** (`transcript.py`): the Fed's PDF, split into 54 turns. 18 of them are the chair's, tagged chair, moderator or reporter.
2. **Word timings** (`transcribe.py`): faster-whisper `medium.en`, int8 on CPU, with word timestamps.
3. **Official words pinned to the audio** (`align.py`): `difflib` aligns the official words with Whisper's. 98.1% of the chair's 3,308 words match, and the chair's word error rate is 2.3%. Unmatched words are interpolated between their matched neighbours.
4. **Clock anchor** (`anchor.py`): audio time to UTC. See below.
5. **Prices** (`iex.py`, `bars.py`): a stdlib decoder reads IEX's trades and quote updates straight from the compressed feed. It builds 1-second bars and the moves after each answer. Prices are handled in integer 1/10,000 dollars, so the moves are exact.
6. **Replay page** (`app.py`, `sync.js`, `onechart.js`): NiceGUI and Plotly. `app.py` builds the page once; after that everything runs in the browser. `sync.js` follows the audio (the highlighted word, the transcript) and announces each new word; `onechart.js` draws the chart, the table and the strip, and moves them to that word.

## The clock anchor

The Fed's audio is a recording, so its time 0 has to be tied to UTC from outside.

**Why not the Fed's own video.** The Fed posts the press conference afterwards as an upload: the federalreserve.gov player (Brightcove video 6405157968112) and its YouTube copy `ELU3u2Ny7r0`. The upload has no live timestamps. YouTube returns no `liveStreamingDetails` for it, and its HLS playlist carries no program date-time. The Fed's YouTube channel hasn't streamed a press conference live since Jul 30, 2025. Even then, YouTube's own start time was 24 s off for that stream. So the Fed's video is the audio source and nothing more.

**What anchored it.** It is anchored by three networks' live airings, through the clock each showed on screen:

| Network | Recording | On-screen clock |
|---|---|---|
| C-SPAN | YouTube live VOD `r6tix5NqUK4` (C-SPAN3) | "h:mm PM ET" |
| CNBC | Internet Archive TV News `CNBC_20260916_180000_Power_Lunch` | "h:mmP EASTERN" (rotating time zones) |
| FOX Business | Internet Archive TV News `FBC_20260916_180000_Making_Money_With_Charles_Payne` | "h:mm PM ET" |

**The convention.** For each network:

- At least 2 minute flips were read by hand. A flip is the first frame showing a new minute, and the flips fix where the network's clock reads :00.
- The onsets of 5 landmark words were read, each said only once: "good day", "cherry pick", "academically", "dutifully" and "benefits of it". The same onsets were read the same way in `audio.wav`.
- Each landmark then gives the UTC, on that network's clock, at which audio time 0 aired. The network's value is the median of its 5 landmarks.

The anchor is the median of the three networks. YouTube was read by hand only, since its terms bar automated access. The Archive clips were streamed into a local reader page (`tools/reader.html`) that steps frame by frame.

**Result.** Audio time 0 aired at **18:30:21.913 UTC ± 1.451 s**, so "Good day." aired at 2:30:35.76 PM ET. The networks' values are 1.13 s apart: FOX Business 21.513, C-SPAN 21.913, CNBC 22.645. The ±1.451 s is a written sum, not a statistical interval:

| Component | Seconds |
|---|---|
| Clock resolution (the widest flip interval's half-width) | 0.045 |
| Landmark reading | 0.15 |
| Within-network landmark spread (half the largest) | 0.19 |
| Cross-network spread (half of max − min) | 0.57 |
| Clock allowance: on-screen clocks and the recordings' audio/video sync can't be checked against UTC after the fact | 0.5 |

**Air time, not room time.** These are the times the networks aired each word, the earliest public delivery that can be measured. The chair said each word earlier, by an unknown room-to-network delay, assumed to be 0.2–3 s. So room time is known only to a window, 18:30:17.46–18:30:23.16 UTC for audio time 0, and it is never used to judge moves.

**Cross-checks.** No headline time contradicts the anchor. All 28 X posts, timed by their post IDs, came after the earliest possible room time of the phrase they quote; the tightest came 16.8 s after air time. The 20 Newsquawk feed times are only reported. C-SPAN's YouTube end time agrees with its on-screen clock to within 1.5–2.5 s, but its start time is 16.5 s off. That is why YouTube's timestamps are only a cross-check.

Moves at horizons shorter than twice the uncertainty (2.9 s) would be greyed out as below the anchor's resolution. None of v0's horizons (10–120 s) is.

## Prices

All prices are IEX-only and come from IEX HIST: one exchange's own data, not the consolidated tape.

- **The main line is the midpoint of IEX's own best bid and offer, not the national best bid and offer (NBBO).** The national best bid can't be below IEX's bid, nor the national best offer above IEX's offer. So whenever IEX's spread is 1 cent, the IEX midpoint equals the NBBO midpoint, unless the NBBO is locked or crossed, which IEX data can't show. A move is flagged `wide` when IEX's spread at either end was over 1 cent.
- **Each move carries an anchor range**: the smallest and largest move as the answer's start shifts across ±1.451 s.
- **A move is flagged when its window runs into a later turn** (34 of 72 per fund).
- **The chart draws the quote midpoint only.** IEX's trades are sparse, so most trade-based moves would be stale (last trade over 5 s old at one end). That is why the midpoint is the line. The build still works out each move from trades too, where odd lots and extended-hours trades don't count. The bid-ask band and the individual trades are not drawn on the chart yet; they come in a later step.

| Fund | IEX spread 1 cent (share of 1-second bar closes on air) | `wide` moves | Quote unchanged over 5 s | Trade line stale |
|---|---|---|---|---|
| TLT | 95.6% | 2 of 72 | 0 | 57 of 72 |
| IEF | 96.8% | 3 | 0 | 70 |
| SHY | 96.6% | 2 | 13 | 71 |
| TIP | 77.0% | 27 | 0 | 72 |
| LQD | 89.9% | 10 | 0 | 48 |
| HYG | 96.3% | 12 | 0 | 61 |

All six had a valid IEX quote at every second on air.

- **SHY's quote changes rarely.** At 13 of its moves, SHY's quote hadn't changed for over 5 s at one end. That is a quiet quote, not missing data: IEX sends a quote only when its best bid or offer changes, and the Sep 16 decode had no missing IEX messages. During SHY's longest quiet stretch on air (19.7 s), LQD's quote updated 471 times on the same feed. The page shows these moves with a grey note, not a warning, but only because the decode proved no messages were missing and the quotes at both ends were valid; otherwise they would be shown as stale.
- **One cent is a coarser step for SHY than for TLT** in yield terms, because SHY's prices react to rates roughly 8 times less.
- **TIP's spread was often 2 cents**, so a third of its moves are `wide`. Its IEX trades are the sparsest of the six: the median gap between trades from 2:30 to 3:05 PM was 5.3 s, over Gate 1's 5 s limit. It is kept under a written exception, since its quote, the main line, was valid throughout.

The chart is labelled "IEX-only prices: IEX quote midpoint (lines)".

## What v0 does not claim

- **Cause.** A move after an answer is what the price did, not what the answer did. Prices also move on other news, order flow and the market's own drift, and nearly half the windows run into the next question.
- **The national market.** Prices come from one exchange (IEX). The midpoint equals the NBBO midpoint only under the 1-cent condition above. Trades are IEX's fills only.
- **When the chair spoke.** Times are air times on three networks' clocks. Room time is known only to a ~5.7 s window.
- **Sub-second word timing.** Whisper's word times are good to roughly half a second, and 6.4% of word clips are mostly pause. Unmatched words (1.9% of the chair's) are interpolated. Their listening spot check (Gate 3) was deferred and hasn't been done.
- **A clock checked against UTC.** The 0.5 s clock allowance is an assumption. Three networks agreeing bounds only their relative error.
- **Statistics.** This is one press conference and six funds. Nothing here is a significance test or a trading signal.
- **Everything after 4:00:10 PM ET.** The IEX decode stops at 4:00:10 PM ET by IEX's own clock, so a trade break IEX sent later that day isn't applied. There were none in the window on Sep 16.

## Development

- **Tests:** `uv run pytest`. CI runs them on every PR and push to main, but the raw and derived files aren't in git, so tests that need them skip there. Run them locally before each PR.
- **Mutation testing:** `uv run python tools/mutate.py` checks that the tests fail when the code breaks. It runs every one-line mutant in `tools/mutants.py` against copies outside the repo, which takes about 5 minutes. Add mutants for new code as you write its tests.
- **Browser script tests:** `tests/test_sync_js.py` and `tests/test_onechart.py` run `sync.js` and `onechart.js` under node on fake pages, each alone and then both together, and skip if node isn't installed. The live checks, pasted into the browser's console on the running page, are `tools/gate6a_check.js` (playing an answer), `tools/gate6b_check.js` (playback sync) and `tools/gate8_check.js` (the chart and the table).
- **Live recorder:** `record.py` captures audio with QueryPerformanceCounter timing tied to NIST (`clock.py`). It is ready for a live press conference.
- **Keys:** only the YouTube start-time test needs one. Copy `.env.example` to `.env`, fill it in, and run with `uv run --env-file .env ...`.

### Windows: Smart App Control

On Windows with Smart App Control on, uv's own launcher is unique per path, has no reputation, and gets blocked. Create the environment with Python's standard launcher first, then let uv fill it:

```
<uv's python 3.11>\python.exe -m venv .venv --without-pip
uv sync
```

## Credits and licensing

- **Transcript and audio: Board of Governors of the Federal Reserve System, public domain.** The transcript is at https://www.federalreserve.gov/mediacenter/files/FOMCpresconf20260916.pdf. The audio is from the press conference video in the federalreserve.gov player.
- **Prices:** [Data provided for free by IEX. By accessing or using IEX Historical Data, you agree to the IEX Historical Data Terms of Use.](https://www.iex.io/legal/hist-data-terms) Every price and move in this repo, on the page and in the demo clip comes from IEX HIST only.
- Network clocks were read from C-SPAN's YouTube VOD and from Internet Archive TV News recordings, for research. No network video or audio is redistributed here.
- **Code:** MIT, see [LICENSE](LICENSE). The licence covers the code in this repo, not the IEX data it reads.
- Not investment advice.
