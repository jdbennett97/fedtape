# Step 4 readings

About an hour with headphones. You read two kinds of things:
- **Clock flips:** the first video frame that shows a new minute on a network's on-screen clock. If the change takes a few frames (a fade or slide), mark the **first frame where any change appears**, even if the new digit isn't fully drawn yet: that frame is nearest the real tick, and `anchor.py` treats the marked frame as when the clock passed :00. Step back until the digit looks exactly like the old minute, then forward one. Do it the same way everywhere, and note a network's fade in `notes`.
- **Landmark onsets:** the instant each of 5 words starts:
  - "good day" (audio ≈ 13.5 s)
  - "cherry pick" (≈ 519.7 s)
  - "academically" (≈ 917.5 s)
  - "dutifully" (≈ 1,490.8 s)
  - "benefits of it" (≈ 1,724.8 s)

Read each onset the same way everywhere: play at 0.25×, stop where the word begins, and step back and forth until you're sure. The same judgment on both sides cancels out.

| What | Where | Readings |
|---|---|---|
| audio.wav | `tools/reader.html` | 5 onsets |
| CNBC (Internet Archive) | `tools/reader.html` | 4 flips + 5 onsets |
| FOX Business (Internet Archive) | `tools/reader.html` | 4 flips + 5 onsets |
| C-SPAN (YouTube) | the YouTube player, by hand | 3 flips + 5 onsets |

## Start the reader
```
uv run python -m http.server 8765 --bind 127.0.0.1 --directory tools
```
Then open <http://localhost:8765/reader.html>. Archive clips are streamed from archive.org and never saved.
- Keys: `←`/`→` step one frame (10 ms for audio.wav), `Space` plays or pauses, `F` marks a flip, `L` marks an onset.
- Keep the reader window on screen: frame times only arrive while the page is visible.
- The readout shows the displayed frame's own time, not the player's position, so flips are exact to the frame within a clip. (A clip's start snaps by up to a frame; `anchor.py` allows for it.)
- Marks go to what is **loaded**, not to what the menus show, and the speed you pick stays across Loads. After typing in a box, press `Enter` to get the keys back. Ctrl/Alt/Cmd shortcuts are never read as marks.

## 1. audio.wav (reader)
1. Source **audio.wav**, then choose `data/raw/2026-09-16/audio.wav` in the file box.
2. For each "onset of …" task:
   - Click **Load** (it opens 4 s before the word).
   - Play at **0.25×** and pause when the word starts.
   - Step with `←`/`→`, then press `L`.

## 2. CNBC and FOX Business (reader)
- **Flips.** For each "flip to 2:31 / 2:45 / 2:55 / 2:59 PM" task (2:59 checks the recording near the last landmark):
  1. **Load**, then step with `→` until the clock shows the new minute.
  2. Type what it shows in **Clock shows**, with its zone, for example `2:31 PM ET`, then press `Enter`.
     - CNBC's clock rotates Eastern / Central / Pacific. Type the zone it shows, for example `1:31 PM CT`.
  3. Press `F`. Marking the same minute again replaces the earlier reading.
- **Onsets.** Same as audio.wav. Each window is 80 s long, centered on a rough guess, so listen for the word.

## 3. C-SPAN (YouTube player, by hand)
Watch only. No scripts, extensions or recording: YouTube's Terms bar automated access.
1. Open <https://www.youtube.com/watch?v=r6tix5NqUK4&t=170>.
2. Right-click the video and turn on **Stats for nerds**. Its `t:` value is the position to 0.01 s. It can take a second or two to update.
3. **Flips.** The clock is in two places: top right ("WASHINGTON, DC / FEDERAL RESERVE / 2:30 PM") and bottom right ("LIVE ■ 2:30 PM ET", alternating with PT).
   1. Pause just before the minute changes.
   2. Step one frame with `.` (and `,` to go back) until the first frame showing the new minute.
   3. Write down `t:` and the minute with its zone, like `2:31 PM ET` (the lower bug shows ET or PT).

   Do 2:31 (near t ≈ 175.5), 2:33 (≈ 295.5) and 2:58 (≈ 1,795.5). After every seek, check that the picture actually moved before reading: the player can keep showing a stale frame.
4. **Onsets.**
   1. Set the speed to 0.25× (gear icon).
   2. Pause at each word's start and write down `t:`.

   Rough positions: good day ≈ 153, cherry pick ≈ 659, academically ≈ 1,057, dutifully ≈ 1,630, benefits of it ≈ 1,864.

## 4. Put it together
- Paste the reader's JSON into `data/raw/2026-09-16/anchor_readings.json`, under `audio` and `networks`, and add the C-SPAN numbers by hand. Or paste everything into the chat and Claude will merge it.
- The file's `flips` entries look like `{"p": 175.53, "shows": "2:31 PM ET"}`, and `landmarks` like `{"good day": 153.2, ...}`.
- Then run:
  ```
  uv run python anchor.py
  ```
  It prints the anchor, its uncertainty and every Gate 4 check, and writes `data/derived/2026-09-16/anchor.json`.
