---
name: viral-moment-miner
description: >
  Find boundary-safe viral moments in a song file (WAV / MP3 / MP4) and rank
  them as cut-ready Shorts clips. Use when the user says "find the viral
  part", "cut the hook", "viral moments from this song", "which part should
  I clip", or hands over a song file and wants 5 / 10 / 15 / 30 / 45-second
  candidates. Never starts or ends mid-sentence, mid-phrase or mid-riff:
  every candidate starts on a lyric-line start and ends on a lyric-line end,
  verified against a word-level transcription. Smaller is preferred;
  15 s is the default target, 30 s only if 15 s would cut a lyric mid-line.
license: MIT
metadata:
  author: Nebula Audio USA
  version: "1.2.0"
  category: music
---

# Viral Moment Miner

Find the viral part of a song — and cut it where a human would cut it.

## When to use

- The user gives you a song file (WAV, MP3, or MP4) and asks for the viral
  moment / hook / clip.
- The user wants several candidates per track (default: 4) so they can pick.
- The user wants 5 / 10 / 15 / 30 / 45-second options, smaller preferred.

Local models: this skill runs fully locally — the script needs no LLM
and makes no network/API calls. A local LLM (Ollama / LM Studio via
its OpenAI-compatible endpoint, or via LiteLLM) can drive it the same
way: copy this folder into that agent's skills folder and ask it the
same way. See README.md — "Use it with a local model".

## Ask the duration first

Before running the script, ask the user how long the clip should be —
unless they already said it. Offer the choices, plus a custom box:

- **2 s, 5 s, 10 s, 15 s, 30 s, 45 s** — or type any custom length (2–60 s)
- In chat, use reply options for the preset lengths and let them type a
  custom number as a normal reply.
- Then pass their answer to the script: `--duration 10` for one length,
  `--durations 5,10,30` for several, or `--ask-duration` if the script
  itself should prompt on the command line.

Honest limit to tell them: a clip is never cut mid-line to hit an exact
number. A full lyric line is usually 2–6 s, so a 2 s request will
usually come back as the shortest clean line (about 4–6 s), and a
30 s request comes back as whole lines adding up to about 30 s.
Shorter is still preferred by default — 15 s when they say "you pick".

## When NOT to use

- Text hooks only, with no audio file — use `viral-hook-writer` instead.
- Strategy for why a reel should go viral — use `going-viral`.
- Building the finished Short (B-roll, captions, scheduling) — use
  `short_form_music_promos` after the user picks a candidate here.
- Verifying a Suno take against its intended lyrics — use
  `verify_generated_song_takes`.

## Hard rules (non-negotiable)

1. **Never start or end mid-sentence, mid-phrase, or mid-riff.** Every
   candidate starts at a natural beginning (song start, chorus start, or
   the start of a sung line) and ends at a lyric-line / musical-phrase
   boundary. Cut at a lyric-line boundary after a transcription check.
2. **Require a sung lyric in each candidate.** Reject a window that is
   mostly instrumental even when its energy score is high. (Phonk /
   techno exception, see Genre scoring: an instrumental drop window may
   be listed only if it starts/ends on a clean bar/downbeat, and it
   always ranks below a sung-lyric window.)
3. **A complete, coherent musical thought.** The clip must make sense on
   its own — a listener who never hears the full song must understand it.
4. **Actual song audio only.** No placeholder music, no wrong background
   music, ever.
5. **Lead with the strongest lyric in the first 1–3 seconds.**
6. **Smaller is better.** Prefer 15 s; use 30 s only if 15 s would cut a
   lyric mid-line; 45 s only if the phrase genuinely needs it.
7. **Never claim a boundary you did not measure.** If transcription
   fails, or a window has no clean boundary within tolerance, REJECT it
   and say so — do not silently trim it mid-phrase.

## Pipeline

```
song.wav/mp3/mp4
  → ffprobe (duration, streams)
  → word-level transcription, faster-whisper, word_timestamps=True,
    60 s chunks, 5 s overlap, vad_filter=False  (see DESIGN.md §2 —
    VAD drops sung vocals in music)
  → group words into lyric lines (gap > 0.9 s = line break)
  → audio features (librosa): RMS energy, onset density, novelty
  → score windows per GENRE profile (lyric quotability + repetition
    + energy jump + opening strength + drop)
  → snap start/end to lyric-line boundaries; REJECT if no clean boundary
  → deduplicate overlapping candidates, rank top 4, prefer shorter
  → output candidates.json + report.md (+ optional ffmpeg-cut clips)
```

## Usage

```bash
# 1. Install (once)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# needs: ffmpeg + ffprobe on PATH, a CTranslate2 Whisper model
# (e.g. whisper-small) — see README.md

# 2. Mine one track (Viking / dark-fantasy example)
# Ask the duration first (see above), then pass it in:
python scripts/mine.py song.wav --genre viking --title "No Hall Will Take Me" \
  --out out/no-hall --cut-top 2 --duration 10
# One length: --duration 10 · several: --durations 5,10,30
# Interactive prompt: --ask-duration (2 / 5 / 10 / 15 / 30 / 45 s, or custom 2–60 s)
# No --duration flag = default targets 5, 10, 15, 30, 45 s.

# 3. Other lanes — scoring differs, do not use one generic score
python scripts/mine.py track.wav --genre phonk   --out out/track
python scripts/mine.py track.wav --genre techno  --out out/track
python scripts/mine.py track.wav --genre dark-country --out out/track

# 4. If you already have word timestamps (no re-transcription)
python scripts/mine.py song.wav --no-transcribe --transcript words.json --genre viking
```

Genres: `viking`, `dark-fantasy`, `dark-country`, `dark-jazz`,
`hard-rock`, `phonk`, `techno`, `deep-house`, `generic` (fallback only).

## Output

- `candidates.json` — ranked candidates: start/end/duration, lyrics,
  **Viral Score 0–100 + grade + verdict**, score + breakdown, boundary reason, rejected-window count + reasons.
- `report.md` — the same, human-readable.
- `clips/` — only with `--cut-top N`: ffmpeg-cut WAVs of the top N.

Present the top 4 to the user as a table (start–end, duration, lyric,
**Viral Score /100 + grade**) and ask them to pick ONE before building a Short. Build only
that window first. If no ranked candidate starts on the song's very first lyric line,
the script also appends the opening-chorus window as an extra,
UNRANKED candidate — the song's opening is the most obvious pick and
must not be hidden by a lower energy score.

## Viral Score — 0 to 100 (added v1.1.0)

Every candidate gets one easy number, not just a 0–1 decimal:

- **Viral Score = weighted 0–1 score × 100, rounded.** The old `score`
  (0–1) is still in `candidates.json` for compatibility.
- **Breakdown in points:** each component's weighted share in points,
  summing to the Viral Score — e.g. for Viking, quotability is worth
  up to 30 pts, repetition 25, energy 15, opening 15, drop 15.
- **Grade + verdict:**

| Viral Score | Grade | Verdict |
|---|---|---|
| 80–100 | A | Strong hook — cut this first |
| 70–79 | B | Good hook — strong pick |
| 60–69 | C | Usable — test it, trust your ear |
| 50–59 | D | Weak — only if nothing better |
| 0–49 | F | Skip |

Calibrated on No Hall Will Take Me (2026-11-29): best window 82/A,
next three 73–75/B, opening 80/A. Scores cluster in the 70s–80s, so
80+ is already strong — do not wait for a 95. The score is a proxy
for quotability + repetition + energy + opening + drop (see DESIGN.md
§5), not a guarantee of virality. The human's ear makes the final call.

## Genre scoring (summary — full weights in DESIGN.md §5)

| Lane | What wins |
|---|---|
| Viking / dark-fantasy | Chantable chorus, title line repeated, quotable line ≤10 words |
| Dark country / dark jazz | Story line, vocal phrasing — loudness is a weak signal |
| Hard rock | Riff + vocal entry together, energy jump, onset density |
| Phonk | The DROP (808 + cowbell entry); sung lyric still outranks instrumental |
| Techno | Drop / kick entry, loop repetition |
| Deep house | Vocal hook over the groove; groove alone must be a clean 4/8-bar loop |

## vidIQ — what it can and cannot do

vidIQ is already connected in Muse, but it **cannot analyse audio
inside a file**. Use it only AFTER candidates exist, for:

- `vidiq_keyword_research` — is the hook phrase / genre keyword searched?
- `vidiq_outliers` / `vidiq_instagram_tiktok_outlier_search` — what
  same-genre Shorts overperformed, and what did their first 3 seconds do?
- `vidiq_video_transcript` — what did a proven competitor clip actually say?

Never use vidIQ as a substitute for transcription or boundary detection.

## Reused rules (do not duplicate them)

- `short_form_music_promos` — transcribe before picking a hook; require
  a sung lyric; reject instrumental-only windows; captions from the
  transcription, not the written lyrics alone; quotable line under
  ~10 words; hook inside the first 3 seconds; test 2–3 snippets per song.
- `verify_generated_song_takes` — measure vocal start from sung words,
  never from waveform amplitude; diff transcription against written
  lyrics; report pass/fail per check with the measured time/line.
- `transcribe-recordings` — chunked, resumable transcription; 60 s
  chunks with overlap; never present a partial transcript as complete.
- `hook-mining` / `viral-hook-writer` / `going-viral` — text hooks and
  strategy only; they cannot hear a song.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Candidates start mid-word | word timestamps missing / segment-level transcript used | Re-run with `--transcribe`; segment-level transcripts are rejected by the script |
| Only the opening is transcribed | `vad_filter=True` (Silero VAD drops sung vocals) | The script sets `vad_filter=False` — do not turn it back on |
| `av.open() … metadata_errors` crash | faster-whisper 1.2.1 + PyAV 19 | Script decodes via ffmpeg to numpy, bypassing PyAV; or pin `av<19` |
| All candidates are the loudest part | librosa missing, or genre left as `generic` | Install librosa; pass the real `--genre` |
| A candidate ends mid-riff (phonk/techno) | No lyric boundary in that window | It is REJECTED by the script — pick the next ranked candidate, do not force it |
| Transcription returns 0 words | Instrumental track, or model failed | No candidates are emitted; say so plainly, do not guess |

## Verification (do this before showing clips to the user)

1. Re-transcribe each cut clip; confirm its first word is the first
   word of the claimed lyric line and its last word is the last word.
2. Confirm the claimed duration with `ffprobe` on the cut file.
3. Confirm the lyric is complete — no line cut in half, no word clipped.
4. Report pass/fail per clip, with timestamps. Never claim a clip is
   verified if you only checked the JSON.
