# fedtape

FOMC press-conference words pinned to second-level market moves. Analysis and education only — not investment advice.

v0: the Sep 16, 2026 press conference, TLT only. Plan and gates: [data/plans/fedtape-v0-plan.md](data/plans/fedtape-v0-plan.md) (earlier versions in `data/plans/archive/`).

Setup: `uv sync`, then copy `.env.example` to `.env` and fill in keys. Run anything that needs keys with `uv run --env-file .env ...`.

Known limits (v0):
- Prices are IEX-only (one exchange), from IEX HIST. Data provided for free by IEX. By accessing or using IEX Historical Data, you agree to the [IEX Historical Data Terms of Use](https://www.iex.io/legal/hist-data-terms).
- The IEX decode stops reading at 4:00:10 PM ET (`read_until_utc_ns` in `iex_decode_stats.json`), so a trade break IEX sends later that day is not applied. Breaks are rare (none in the window on Sep 16).

On Windows with Smart App Control on, create the environment with Python's standard launcher first, then let uv fill it
(uv's own launcher is unique per path, has no reputation, and gets blocked):

```
<uv's python 3.11>\python.exe -m venv .venv --without-pip
uv sync
```
