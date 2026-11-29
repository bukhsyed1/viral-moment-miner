# Viral Moment Miner — Design Notes

Evidence-based design. Every claim below was either measured on the
test track ("No Hall Will Take Me", Vexa Vertex, 3:46.7, 22 050 Hz mono
WAV, 9.6 MB) on 2026-11-29, or is cited to a maintained open-source
source that was actually read.

## 1. What "viral" means here — and what it does not

No checklist guarantees virality. The algorithm amplifies retention,
replays and shares. This skill therefore scores *proxies* that are
measurable from the audio file itself, and is explicit that they are
proxies:

- a quotable lyric line (short, repeatable, one clear meaning),
- a repeated line/section (the chorus — repetition is what makes a
  15 s clip recognisable),
- an energy jump into the window (the ear notices a change),
- a strong opening (the hook lands in the first 1–3 s),
- a drop / riff entry (phonk, techno, hard rock).

External validation (is this hook/keyword actually searched, did a
same-genre Short with this opening overperform?) is a *second* step,
done with vidIQ after candidates exist. vidIQ cannot analyse audio
inside a file — its tools are `vidiq_keyword_research`,
`vidiq_outliers`, `vidiq_instagram_tiktok_outlier_search`,
`vidiq_video_transcript`, `vidiq_channel_videos` / `vidiq_video_stats`
(see `/opt/hatch/connectors/vidiq_mcp/CONNECTOR.md`). It has no tool
that takes a WAV/MP3 and returns timestamps.

## 2. Word-level transcription — the load-bearing step

Boundary safety lives or dies on word timestamps. Segment-level
transcripts (start/end per sentence) are not enough: a 9-second
segment can hide two lyric lines, and cutting at its edge can still
land mid-phrase.

**Chosen tool: faster-whisper** (`word_timestamps=True`).
- Open source, CTranslate2, up to ~4× faster than reference Whisper
  at the same accuracy, int8 CPU inference — no GPU needed.
- Word timestamps come from the decoder's cross-attention pattern,
  run through dynamic time warping (the same approach OpenAI Whisper
  uses). They are good to roughly ±0.2–0.3 s for sung vocals, which is
  why the script adds a 0.20 s lead-in / 0.25 s tail and never lets
  those cross a neighbouring word.
- Alternative: **WhisperX** (github.com/m-bain/whisperX) — same
  faster-whisper backend, plus a wav2vec2 forced-alignment pass that
  gives tighter word timings (karaoke-grade). Heavier to install
  (alignment model per language, optional pyannote diarization with a
  Hugging Face token). Recommended as an *optional upgrade* when
  ±0.1 s boundaries matter; not required for v1.
- The bundled helper `/opt/muse/assets/audio/transcribe_chunks.py`
  already does chunked, resumable transcription (60 s chunks, 2 s
  overlap, word stitching, `complete.json` receipt). This skill's
  script reuses its design (60 s chunks, 5 s overlap) but with one
  critical change — see below.

### 2a. Measured failure: `vad_filter=True` destroys music transcription

Test, 2026-11-29, whisper-small, `transcribe_chunks.py` (which hardcodes
`vad_filter=True`):

| Run | Result |
|---|---|
| `vad_filter=True`, 60 s chunks | 2 segments total, last word at 19.42 s of a 226.7 s song; chunks 2–4 empty |
| `vad_filter=False`, same model, 30 s slices | Full lyrics: opening "No hall will take me in…" at ~2.9 s, verse at 60–90 s, climax "Every God forgets, I have not fallen yet…" at 170–200 s |

Root cause: Silero VAD (built into faster-whisper's `vad_filter`)
classifies sustained sung vocals over music as non-speech and strips
them before the model ever sees them. **The script therefore always
passes `vad_filter=False`.** Do not turn it back on for songs.

### 2b. Measured failure: faster-whisper 1.2.1 + PyAV 19

Passing a file path to `model.transcribe()` crashes:

```
TypeError: open() got an unexpected keyword argument 'metadata_errors'
  File ".../faster_whisper/audio.py", line 46, in decode_audio
```

(PyAV 19.0.0, Sept 2026, broke the call faster-whisper 1.2.1 makes;
the fix is merged upstream but was not on PyPI as of Nov 2026.)
Workaround used in the script: decode with the `ffmpeg` binary to
16 kHz mono s16le PCM and pass a numpy array to `transcribe()`.
Alternative fix: pin `av<19` in `requirements.txt` (documented there).

### 2c. Chunking on a small VM

Test VM: 1.5 shared CPUs, 6 GB RAM. whisper-small int8, 1 CPU thread:
a 30 s slice transcribed in well under real time (the three-slice
probe finished in ~35 s wall including model load). Full-song
transcription in 60 s chunks is therefore practical; the script
prints progress per chunk and keeps memory bounded by decoding one
chunk at a time. Larger models (medium/large) are not recommended on
this class of machine.

## 3. Lyric-line grouping (phrase boundaries)

Words are grouped into lines PRIMARILY on Whisper segment ends.
Measured 2026-11-29 (v1 bug, then fix): gap-only grouping merged
whole verses into single 28 s "lines" — singing is continuous, so
word gaps between lyric lines are ~0.0 s. Whisper segments, by
contrast, ARE the lyric lines: typically 5–6 words, ~2.2 s each
(e.g. "No hall will take me in" 2.92–12.38 s is two segments,
"On, on, through the snow" 115.00–117.20 s is one). Fallbacks: a
word gap > 0.9 s, or a line running past 30 s (safety cap). A
segment end is a usable cut point even when the acoustic gap after
it is ~0.0 s — the segment boundary itself is the phrase break.
Two corrections found in testing: (a) Whisper sometimes SPLITS a
phrase across segments (a lone "go" starts a segment) — 1-word
orphan lines are merged into the previous line; (b) Whisper
sometimes MERGES two lyric lines into one 23-word segment — long
lines are split at punctuation (comma / full stop / exclamation =
breath), only when both pieces are >= 3 words.

Written lyrics, when supplied (`--lyrics`), are used only to flag
transcription diffs (per `verify_generated_song_takes`): changed words,
missing lines, uncertain lines. They never override timestamps.

## 4. Audio features (librosa)

- **RMS energy** per 0.5 s (`librosa.feature.rms`) — energy jump into
  a window = mean RMS in window vs the 5 s before it.
- **Onset density** (`librosa.onset.onset_strength`) — percussive /
  riff activity; the "drop" signal for phonk/techno/hard-rock.
- **Structure (optional, v2):** chroma self-similarity matrix +
  Foote novelty kernel (checkerboard kernel along the SSM diagonal;
  peaks = section boundaries) and recurrence/agglomerative
  segmentation (`librosa.segment.recurrence_matrix`,
  `librosa.segment.agglomerative`). This is the classic MIR approach
  (Foote 2000; McFee et al., librosa, SciPy 2015) and the approach
  used by Brizm's song-structure docs and the musloop project:
  repeated sections appear as off-diagonal blocks in the SSM; the
  most-repeated cluster is the chorus. v1 scores repetition from
  *lyric* repetition instead (cheaper, and lyrics are already
  transcribed); SSM/novelty is the documented upgrade path, not a
  v1 dependency — it needs the full track in memory and is the first
  thing to add if lyric repetition proves too weak for instrumental
  lanes (techno/phonk).
- If librosa is missing, the script still runs: energy/drop scores
  are set to a neutral 0.5 and the report says so. It never invents
  energy numbers.

## 5. Scoring — per genre, not one pop score

### Duration picker (v1.2.0)

The user picks the length before a run: **2 / 5 / 10 / 15 / 30 / 45 s,
or any custom 2–60 s**. In chat the agent asks with options; on the
command line `--duration 10`, `--durations 5,10,30`, or
`--ask-duration` for an interactive prompt. No flag = the default
`[5, 10, 15, 30, 45]`. The chosen targets are recorded in
`candidates.json` (`targets_s`) and in `report.md`.

The targets are *targets*, not exact cuts: windows grow by whole
lyric lines, so a 30 s ask returns whole lines totalling about 30 s,
and a 2 s ask returns the shortest clean line (usually 4–6 s) —
never a mid-line cut to hit the number.

Weights sum to 1.0 per genre (see `GENRE_PROFILES` in `mine.py`):

| Genre | Quot. | Repet. | Energy | Opening | Drop |
|---|---|---|---|---|---|
| viking / dark-fantasy | .30 | .25 | .15 | .15 | .15 |
| dark-country | .35 | .20 | .10 | .20 | .15 |
| dark-jazz | .35 | .15 | .10 | .20 | .20 |
| hard-rock | .25 | .20 | .25 | .15 | .15 |
| phonk | .20 | .20 | .20 | .15 | .25 |
| techno | .15 | .25 | .20 | .15 | .25 |
| deep-house | .25 | .25 | .15 | .15 | .20 |
| generic | .30 | .20 | .20 | .15 | .15 |

Components:

- **Quotability** (0–1): line is 3–10 words (+0.15), ≤6 words (+0.05),
  repeated elsewhere (+0.15), contains the song title (+0.15),
  contains a distinctive image word (+0.05). Caps at 1.0. (Rule
  inherited from `short_form_music_promos`: one quotable caption
  line under ~10 words, one clear meaning.)
- **Repetition**: the most-repeated line in the window, count/3 capped
  at 1.0. A chorus line sung 3× scores 1.0.
- **Energy jump**: window RMS vs the 5 s before, scaled to 0–1.
- **Opening**: 1.0 if the window starts the song, 0.85 if it starts
  in the first 15 s, else 0.5. (First 1–3 s decide retention;
  `going-viral`.)
- **Drop**: window onset strength vs track mean.
- **Length penalty**: score × (1 − 0.04·log₂(duration/10)). A 15 s
  window at the same raw score beats a 30 s one — smaller is better,
  per the user's standing preference.

### 5a. Viral Score 0–100, grade and verdict (v1.1.0)

`score_100 = round(score × 100)`, where `score` is the weighted 0–1
score above after the length penalty. The 0–1 `score` is kept in
`candidates.json` unchanged for compatibility.

`breakdown_pts` gives each component in points (weight × component ×
100 × length factor), so the five points add to `score_100` within
rounding (±0.5 — each point is rounded to 0.1) — e.g.
a Viking window scoring 82 might read quotability 28 pts, repetition
25, energy 10, opening 13, drop 6.

Grades, calibrated on the test track (best 82, next 73–75, opening 80):

| score_100 | Grade | Verdict |
|---|---|---|
| 80–100 | A | Strong hook — cut this first |
| 70–79 | B | Good hook — strong pick |
| 60–69 | C | Usable — test it, trust your ear |
| 50–59 | D | Weak — only if nothing better |
| 0–49 | F | Skip |

Do not re-calibrate the thresholds per song — a fixed scale is what
makes scores comparable across tracks. Do not wait for a 95: scores
cluster in the 70s–80s by construction, and 80+ is already rare.

## 6. Boundary-safe snapping (the hard rule, implemented)

For each lyric-line start, for each target in [5, 10, 15, 30, 45]:

1. Grow by whole lines until the target duration is reached.
2. If the last line overshoots the target by >40%, drop back one line.
3. **Reject** if the window is < 4 s (no clean line fits).
4. **Reject** if the gap after the end line is < 0.15 s (the next line
   runs straight on — ending here would cut mid-phrase).
5. Cut start = line start − 0.20 s lead-in, floored at previous
   word end + 0.05 s. Cut end = line end + 0.25 s tail, capped at
   next line start − 0.05 s. If cut end ≤ cut start, reject.
6. Deduplicate: same lyric start → keep the highest score; overlap
   > 60% with a kept candidate → drop the lower score.
7. Rank, keep top 4 — with a diversity rule: no two kept candidates
   may start within 15 s of each other, so the 4 picks come from
   different parts of the song instead of 3 slices of one repeated
   chant (found in testing: the climax chant repeats every ~5 s).
   Plus an opening-chorus rule (added after the final test run): if
   no kept candidate starts on the song's first lyric line, the
   opening window (from line 0, closest to 15 s) is appended as an
   extra UNRANKED candidate. On the test track the opening chorus scored just below
   the top 4 because the intro is quieter — hiding it would have
   hidden the most obvious pick.
   BUG FOUND WHILE ADDING THIS RULE (2026-11-29, unit test): the
   candidate loop started with `j = i`, so for the opening line
   (`i == 0`) `lines[j-1]` wrapped to the LAST line (Python negative
   index) and the opening line never generated any candidate at all.
   Fixed to `j = i + 1`. This is why the opening chorus was missing
   from every run before the fix — not a scoring issue at all.

Rejections are counted and sampled in `candidates.json`
(`rejected_count`, `rejected_sample`) — a run that rejects many
windows is telling you the song has long unbroken phrases, not that
the script is broken.

## 7. What this skill does NOT do

- It does not predict virality. It ranks *measurable proxies* and
  hands a human 4 clean options. The human's ear and vidIQ trend
  data make the final call.
- It does not build the video, write captions, or publish. That is
  `short_form_music_promos` + the publishing connectors, after the
  user picks one candidate.
- It does not use any paid API. faster-whisper, librosa, ffmpeg are
  free/open-source. No account, no key, no upload of the song to a
  third party (transcription is local).

## Sources actually read (2026-11-29)

- faster-whisper / WhisperX: word timestamps via cross-attention DTW;
  WhisperX adds wav2vec2 forced alignment; PyAV 19 incompatibility
  with faster-whisper 1.2.1 — github.com/m-bain/whisperX,
  sumguy.com/faster-whisper-vs-whisperx.
- librosa structure segmentation: chroma self-similarity, Foote
  novelty kernel, `librosa.segment.recurrence_matrix` /
  `agglomerative` — McFee et al. (SciPy 2015); Brizm song-structure
  docs (developers.brizm.dev/technology/song-structure); musloop
  (github.com/Siziff/musloop); ruptures music-segmentation notebook.
- Hook/clip detection in the wild: PitchPlus "Star Moment" and
  Klipzo — both score 15–30 s windows on energy / beat / vocal
  presence and cut on beats; both are closed/proprietary, which is
  why this skill re-implements the *open* parts (transcription +
  energy + repetition + boundary snapping) and leaves the
  proprietary "virality model" out.
- Existing skills in this workspace: `short_form_music_promos`,
  `verify_generated_song_takes`, `hook-mining`, `going-viral`,
  `viral-hook-writer`, `transcribe-recordings`
  (`/opt/muse/skills/transcribe-recordings/SKILL.md`).
- vidIQ connector: `/opt/hatch/connectors/vidiq_mcp/CONNECTOR.md`.
